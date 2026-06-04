"""
One-time pass to classify every persona into an archetype.

Run:
  # Heuristic-only — fast, no API calls, low confidence
  python -m scripts.classify_persona_archetypes --heuristic-only

  # Full LLM classifier (recommended)
  python -m scripts.classify_persona_archetypes --concurrency 16

  # Re-classify only personas missing/low-confidence
  python -m scripts.classify_persona_archetypes --redo low

Writes personas/<pid>/archetype.json. Idempotent — skips personas that
already have a record unless --redo is set.

The classifier also resolves and stores `audience_size` per persona by
looking up the persona's primary cross-platform handle in the sources
registry. Used downstream for follower-tier engagement calibration.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from world_context import config, storage  # noqa: E402
from world_context.personas import archetypes  # noqa: E402
from world_context.personas.generate import PERSONA_DIR  # noqa: E402


config.load_env()


# ── Audience-size resolution ──────────────────────────────────────────────────

_audience_cache: dict[str, int | None] = {}
_audience_lock = Lock()


def _resolve_audience(handle: str, platform: str) -> int | None:
    """Lookup the persona's source row in the registry to get audience_size."""
    if not handle:
        return None
    sid = f"{platform}:{handle}".lower()
    with _audience_lock:
        if sid in _audience_cache:
            return _audience_cache[sid]
    try:
        with storage.connect(read_only=True) as con:
            row = con.execute(
                "SELECT audience_size FROM sources WHERE LOWER(source_id) = ?",
                [sid],
            ).fetchone()
        n = int(row[0]) if row and row[0] is not None and int(row[0]) >= 0 else None
    except Exception:
        n = None
    with _audience_lock:
        _audience_cache[sid] = n
    return n


def _persona_primary_audience(persona_id: str) -> tuple[int | None, str | None]:
    """Try to resolve the persona's audience_size from members.json. We pick
    the persona's first known handle on a platform we have audience data for.

    Returns (audience_size_or_None, platform).
    """
    members_path = PERSONA_DIR / persona_id / "members.json"
    if not members_path.exists():
        return (None, None)
    try:
        members = json.loads(members_path.read_text())
    except Exception:
        return (None, None)
    # Try each member's known_handles in order; first one with a registry hit wins.
    for m in members or []:
        kh = m.get("known_handles", {}) or {}
        for plat, handle in kh.items():
            n = _resolve_audience(handle, plat)
            if n is not None:
                return (n, plat)
    # Last resort — first member's first platform, no audience data
    if members:
        first = members[0]
        kh = first.get("known_handles", {}) or {}
        if kh:
            plat = next(iter(kh))
            return (None, plat)
    return (None, None)


# ── Per-persona work ──────────────────────────────────────────────────────────

_stats = {
    "done": 0, "skipped_existing": 0, "errors": 0,
    "by_archetype": {},
    "heuristic_only": 0,
}
_stats_lock = Lock()


def _bump_archetype(ar_id: str):
    with _stats_lock:
        _stats["by_archetype"][ar_id] = _stats["by_archetype"].get(ar_id, 0) + 1


def _load_persona_for_classify(persona_id: str) -> tuple[str, list[str], list[str]]:
    """Return (persona_md, target_medium_samples, elsewhere_samples)."""
    pdir = PERSONA_DIR / persona_id
    persona_md = (pdir / "persona.md").read_text() if (pdir / "persona.md").exists() else ""
    target: list[str] = []
    elsewhere: list[str] = []
    samples_path = pdir / "samples.jsonl"
    if samples_path.exists():
        for line in samples_path.read_text().splitlines():
            if not line.strip():
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            text = (d.get("body") or d.get("title") or "").strip()
            if len(text) < 30:
                continue
            sid = d.get("source_id", "") or ""
            plat = d.get("platform") or (sid.split(":", 1)[0] if ":" in sid else sid)
            if plat == "twitter":
                target.append(text)
            else:
                elsewhere.append(text)
    return persona_md, target, elsewhere


def process_one(persona_id: str, *,
                heuristic_only: bool, model: str) -> dict:
    pdir = PERSONA_DIR / persona_id
    if not pdir.is_dir():
        with _stats_lock:
            _stats["errors"] += 1
        return {"persona_id": persona_id, "error": "missing dir"}

    persona_md, target, elsewhere = _load_persona_for_classify(persona_id)

    if heuristic_only:
        ar_id, conf = archetypes.heuristic_classify(target + elsewhere, persona_md)
        rec = {
            "archetype": ar_id,
            "confidence": conf,
            "rationale": "heuristic-only mode",
            "classifier_model": "heuristic",
        }
        with _stats_lock:
            _stats["heuristic_only"] += 1
    else:
        rec = archetypes.classify_with_llm(
            persona_id=persona_id,
            persona_md=persona_md,
            target_medium_samples=target,
            elsewhere_samples=elsewhere,
            model=model,
        )

    audience_size, primary_platform = _persona_primary_audience(persona_id)
    rec["audience_size"] = audience_size
    rec["primary_platform"] = primary_platform
    rec["follower_tier"] = archetypes.follower_tier_for(audience_size)
    rec["classified_at"] = datetime.now(timezone.utc).isoformat()
    archetypes.save(persona_id, rec)

    _bump_archetype(rec["archetype"])
    with _stats_lock:
        _stats["done"] += 1
    return {"persona_id": persona_id, "archetype": rec["archetype"],
            "confidence": rec["confidence"], "tier": rec["follower_tier"]}


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heuristic-only", action="store_true",
                    help="Skip the LLM classifier; use the cheap regex heuristic only")
    ap.add_argument("--model", default="claude-haiku-4-5-20251001",
                    help="LLM classifier model")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None,
                    help="Process only N personas (for testing)")
    ap.add_argument("--redo", choices=["all", "low"], default=None,
                    help="Re-classify; 'all' = every persona, 'low' = only low-confidence ones")
    args = ap.parse_args()

    persona_dirs = sorted(d for d in PERSONA_DIR.iterdir()
                          if d.is_dir() and d.name.startswith("p_"))
    if args.limit:
        persona_dirs = persona_dirs[: args.limit]

    todo: list[str] = []
    for d in persona_dirs:
        rec = archetypes.load(d.name)
        if rec is None:
            todo.append(d.name)
        elif args.redo == "all":
            todo.append(d.name)
        elif args.redo == "low" and rec.get("confidence") == "low":
            todo.append(d.name)
        else:
            with _stats_lock:
                _stats["skipped_existing"] += 1

    print(f"Personas: {len(persona_dirs):,} total, {len(todo):,} to classify, "
          f"{_stats['skipped_existing']:,} already done", flush=True)
    if not todo:
        print("Nothing to do.")
        return

    print(f"  mode: {'heuristic' if args.heuristic_only else f'LLM ({args.model})'}, "
          f"concurrency={args.concurrency}", flush=True)

    t0 = time.time()
    last_print = [time.time()]

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = {
            pool.submit(process_one, pid,
                        heuristic_only=args.heuristic_only,
                        model=args.model): pid
            for pid in todo
        }
        for fut in as_completed(futures):
            pid = futures[fut]
            try:
                fut.result()
            except Exception as e:
                with _stats_lock:
                    _stats["errors"] += 1
                print(f"  ⚠ {pid}: {type(e).__name__}: {e!r}"[:160], flush=True)
            if time.time() - last_print[0] > 10:
                done = _stats["done"] + _stats["errors"]
                rate = done / max(time.time() - t0, 0.1)
                print(f"  [{done:,}/{len(todo):,}] {rate:.1f}/s "
                      f"({(time.time() - t0):.0f}s elapsed)", flush=True)
                last_print[0] = time.time()

    elapsed = time.time() - t0
    print(f"\n=== DONE — {elapsed:.0f}s wall ===", flush=True)
    print(f"  classified: {_stats['done']:,}")
    print(f"  errors:     {_stats['errors']:,}")
    print(f"  by archetype:")
    total = sum(_stats["by_archetype"].values()) or 1
    for ar_id in sorted(_stats["by_archetype"], key=lambda k: -_stats["by_archetype"][k]):
        n = _stats["by_archetype"][ar_id]
        print(f"    {ar_id:20s} {n:>5,}  ({100*n/total:.1f}%)")


if __name__ == "__main__":
    main()
