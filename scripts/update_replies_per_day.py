"""Update interactions_per_day.replies from the per-persona reply_corpus.jsonl.

The original `interactions_per_day.replies` was computed as
`posts_per_day_observed × reply_rate` where reply_rate came from the OLD
samples.jsonl (which xquik-stripped replies → near-zero reply_rate). After
the 2026-05-17 reply-corpus scrape we have 100 actual replies per persona
with `createdAt` timestamps, so we can derive the empirical replies/day rate
directly from the span of that corpus.

Result: `interactions_per_day.replies` becomes a real, empirical-derived
Poisson lambda for the Phase B reply-budget allocator. Personas who reply
heavily on real Twitter get higher budgets; quiet repliers stay quiet.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from statistics import median

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PERSONA_DIR = PROJECT_ROOT / "personas_twitter"


def _parse_ts(s: str) -> datetime | None:
    if not s:
        return None
    try:
        return datetime.strptime(s, "%a %b %d %H:%M:%S %z %Y")
    except Exception:
        try:
            return datetime.fromisoformat(s.replace("Z", "+00:00"))
        except Exception:
            return None


def compute_replies_per_day(reply_corpus_path: Path) -> float | None:
    """From the persona's reply_corpus.jsonl timestamps, derive
    replies/day = n_replies / (max_ts - min_ts) in days.
    """
    if not reply_corpus_path.exists():
        return None
    timestamps: list[datetime] = []
    n = 0
    for line in reply_corpus_path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            d = json.loads(line)
        except Exception:
            continue
        ts = _parse_ts(d.get("createdAt", ""))
        if ts:
            timestamps.append(ts)
        n += 1
    if n == 0 or len(timestamps) < 2:
        return None
    timestamps.sort()
    span_seconds = (timestamps[-1] - timestamps[0]).total_seconds()
    span_days = max(1.0, span_seconds / 86400)
    return round(n / span_days, 3)


def update_persona(persona_id: str, persona_dir: Path,
                    dry_run: bool = False) -> dict:
    pdir = persona_dir / persona_id
    rc_path = pdir / "reply_corpus.jsonl"
    fp_path = pdir / "engagement_fingerprint.json"
    if not rc_path.exists():
        return {"persona_id": persona_id, "error": "no reply_corpus.jsonl"}
    if not fp_path.exists():
        return {"persona_id": persona_id, "error": "no engagement_fingerprint.json"}

    new_rate = compute_replies_per_day(rc_path)
    if new_rate is None:
        return {"persona_id": persona_id, "error": "no usable timestamps"}

    fp = json.loads(fp_path.read_text())
    ipd = fp.get("interactions_per_day") or {}
    old_rate = ipd.get("replies", 0)
    ipd["replies"] = new_rate
    fp["interactions_per_day"] = ipd
    # Also store the source so it's auditable
    fp["replies_per_day_source"] = "reply_corpus.jsonl"
    if not dry_run:
        fp_path.write_text(json.dumps(fp, indent=2))
    return {"persona_id": persona_id, "old": old_rate, "new": new_rate}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--persona-dir", default=str(DEFAULT_PERSONA_DIR))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    pdir = Path(args.persona_dir)
    pids = sorted([p.name for p in pdir.iterdir()
                    if p.is_dir() and p.name.startswith("p_")
                    and (p / "reply_corpus.jsonl").exists()])
    print(f"Updating interactions_per_day.replies for {len(pids)} personas"
          f" (dry_run={args.dry_run})")
    updated = 0
    rates_new = []
    for pid in pids:
        res = update_persona(pid, pdir, dry_run=args.dry_run)
        if res.get("error"):
            print(f"  {pid}: ERR {res['error']}")
            continue
        rates_new.append(res["new"])
        print(f"  {pid}: replies/day  {res['old']} → {res['new']}")
        updated += 1
    if rates_new:
        print(f"\nDONE — {updated}/{len(pids)} personas updated")
        print(f"new replies/day stats: median={median(rates_new):.2f} "
              f"min={min(rates_new):.2f} max={max(rates_new):.2f}")


if __name__ == "__main__":
    main()
