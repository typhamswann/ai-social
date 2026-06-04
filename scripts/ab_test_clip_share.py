"""A/B test: re-run friction on the run50_v4 (persona, item) pairs that
produced clip_share decisions, with the new pipeline (CLIP CARD +
attribution + sibling insights + clip_share exemplars), and print a
side-by-side comparison.

Usage:
  python scripts/ab_test_clip_share.py                       # all 23 pairs
  python scripts/ab_test_clip_share.py --pairs 5             # cap N
  python scripts/ab_test_clip_share.py --model claude-sonnet-4-6
  python scripts/ab_test_clip_share.py --out diff.md         # write report

Prerequisites:
  - Phase A backfill applied to the 23 insight items
  - Phase B friction prompt updates merged
  - Phase C clip_share exemplars in platform_voice_corpus
"""

from __future__ import annotations
import argparse
import json
import sys
import textwrap
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from world_context import config, storage  # noqa: E402
from world_context.engagement import friction as eng_friction  # noqa: E402
from world_context.engagement.run import _load_persona_bundle  # noqa: E402
from world_context.sim import voice_corpus, platform_identity as pid  # noqa: E402

RUN_PATH = ROOT / "data" / "engagement" / "2026-05-07_cohort_run50_v4"


def _load_old_pairs() -> list[dict]:
    """Pull (persona_id, item_id, old_draft, voice_check) triples for every
    clip_share DRAFT in run50_v4."""
    out = []
    for fp in sorted(RUN_PATH.glob("p_*.jsonl")):
        pid_ = fp.stem
        for line in fp.read_text().splitlines():
            try: d = json.loads(line)
            except Exception: continue
            if (d.get("post_genre") or "").lower() != "clip_share": continue
            if d.get("post_decision") != "DRAFT": continue
            out.append({
                "persona_id": pid_,
                "item_id": d["item_id"],
                "old_draft": (d.get("post_draft") or "").strip(),
                "old_shape": d.get("post_shape"),
                "old_voice_check": d.get("voice_check_verdict"),
                "old_lex": d.get("lexical_audit", {}),
            })
    return out


def _load_item(con, item_id: str) -> dict | None:
    r = con.execute(
        """SELECT item_id, source_id, parent_item_id, title, body, url, metrics
           FROM items WHERE item_id = ?""", [item_id]).fetchone()
    if not r: return None
    m = r[6]
    if isinstance(m, str):
        try: m = json.loads(m)
        except Exception: m = {}
    return {
        "item_id": r[0], "source_id": r[1], "parent_item_id": r[2],
        "title": r[3] or "", "body": r[4] or "", "url": r[5] or "",
        "metrics": m or {},
    }


def _run_new(persona_bundle: dict, item: dict, *, model: str) -> dict:
    """Drive the friction prompt with the new clip_share path. Returns a
    small status dict the report can render."""
    persona_md = persona_bundle.get("persona_md", "")
    title = persona_bundle.get("title", "an online persona")
    target_medium = persona_bundle.get("target_medium_samples", [])
    elsewhere = persona_bundle.get("elsewhere_samples", [])

    # Pull genre-matched exemplars (Phase C: now populated for clip_share)
    rows = voice_corpus.get_platform_voice_exemplars(
        n=10 if not target_medium else 8,
        topical_clusters=None,
        genre="clip_share",
        seed=17,
    )
    platform_exemplars = voice_corpus.render_exemplars_for_prompt(rows)

    fd = eng_friction.run_friction_prompt(
        persona_md=persona_md,
        persona_title=title,
        elsewhere_samples=elsewhere,
        target_medium_samples=target_medium,
        platform_exemplars=platform_exemplars,
        item=item,
        genre_id="clip_share",
        archetype_anchors_block="",
        register_directive=None,
        stance_memory_block="",
        cluster_context_block="",
        fact_pool_block="",
        today_events_block="",
        named_cast_block="",
        frame="C",
        model=model,
    )
    draft_text = (fd.reason_or_draft or "").strip() if fd.decision == "DRAFT" else ""
    return {
        "decision": fd.decision,
        "draft": draft_text,
        "reason": fd.reason_or_draft if fd.decision == "PASS" else "",
        "shape": fd.shape,
        "raw_response": fd.raw_response,
        "input_tokens": fd.input_tokens,
        "output_tokens": fd.output_tokens,
        "n_exemplars": len(rows),
    }


def _format_pair(idx: int, pair: dict, item: dict, new: dict, *, show_raw: bool = False) -> str:
    m = item.get("metrics") or {}
    attribution = m.get("attribution") or {}
    show = m.get("show_name") or attribution.get("show_clean_name") or ""
    speaker = attribution.get("named_speaker") or "(unidentified)"
    role = attribution.get("speaker_role") or "?"
    siblings = m.get("sibling_insights") or []

    lines = [
        f"\n=== {idx}. persona={pair['persona_id']}  item={pair['item_id'][:14]} ===",
        f"  Show: {show!r}",
        f"  Episode: {item.get('title','')[:90]!r}",
        f"  Speaker: {speaker} ({role})",
        f"  Sibling insights available: {len(siblings)}",
        "",
        f"  OLD (run50_v4)  shape={pair['old_shape']}",
        f"    {pair['old_draft'] or '(empty)'}",
        "",
        f"  NEW             shape={new.get('shape')}  decision={new.get('decision')}  exemplars={new.get('n_exemplars')}",
    ]
    if new.get("decision") == "PASS":
        nd = f"PASS — {(new.get('reason') or '')[:240]}"
    else:
        nd = new.get("draft", "") or "(empty)"
    for ln in textwrap.wrap(nd, width=110):
        lines.append(f"    {ln}")
    if show_raw and new.get("raw_response"):
        lines.append("")
        lines.append("  RAW MODEL RESPONSE:")
        for ln in (new["raw_response"] or "").splitlines()[:20]:
            lines.append(f"    | {ln}")
    return "\n".join(lines)


def _diff_summary(rows: list[dict]) -> str:
    n = len(rows)
    n_old_draft = sum(1 for r in rows if r["pair"]["old_draft"])
    n_new_draft = sum(1 for r in rows if (r["new"].get("draft") or "").strip())
    n_new_pass = sum(1 for r in rows if r["new"].get("decision") == "PASS")
    shapes_old = {}; shapes_new = {}
    for r in rows:
        s_old = r["pair"]["old_shape"] or "?"
        s_new = r["new"].get("shape") or "?"
        shapes_old[s_old] = shapes_old.get(s_old, 0) + 1
        shapes_new[s_new] = shapes_new.get(s_new, 0) + 1

    n_named_speaker = sum(
        1 for r in rows
        if (r["item"].get("metrics") or {}).get("attribution", {}).get("named_speaker")
    )
    # Naive heuristic: does the new draft mention the speaker's name verbatim?
    n_attrib_used = 0
    for r in rows:
        speaker = (
            (r["item"].get("metrics") or {}).get("attribution", {}).get("named_speaker") or ""
        )
        draft = (r["new"].get("draft") or "")
        if speaker and any(t for t in speaker.split() if len(t) >= 4 and t in draft):
            n_attrib_used += 1

    lines = [
        f"Pairs: {n}",
        f"Old draft non-empty: {n_old_draft}/{n}",
        f"New draft non-empty: {n_new_draft}/{n}",
        f"New PASS: {n_new_pass}/{n}",
        f"Items with named speaker available: {n_named_speaker}/{n}",
        f"New drafts that name the speaker: {n_attrib_used}/{n_named_speaker} (of those eligible)",
        "",
        "Old shape distribution: " + ", ".join(f"{k}={v}" for k, v in sorted(shapes_old.items())),
        "New shape distribution: " + ", ".join(f"{k}={v}" for k, v in sorted(shapes_new.items())),
    ]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=None,
                    help="Cap on number of (persona, item) pairs")
    ap.add_argument("--model", default="claude-sonnet-4-6",
                    help="Top-tier friction model. Default matches run50_v4.")
    ap.add_argument("--out", default=None,
                    help="Write the full report to this path (default: stdout)")
    ap.add_argument("--show-raw", action="store_true",
                    help="Include raw model responses in the per-pair diff")
    args = ap.parse_args()
    config.load_env()

    pairs = _load_old_pairs()
    if args.pairs:
        pairs = pairs[: args.pairs]
    print(f"Re-running {len(pairs)} clip_share friction calls with the new pipeline")
    print(f"Model: {args.model}")
    print()

    persona_cache: dict[str, dict] = {}
    rows: list[dict] = []

    with storage.connect(read_only=True) as con:
        for idx, pair in enumerate(pairs, 1):
            pid_ = pair["persona_id"]
            iid = pair["item_id"]
            if pid_ not in persona_cache:
                try:
                    persona_cache[pid_] = _load_persona_bundle(pid_)
                except Exception as e:
                    print(f"  skip {pid_}: persona load failed: {e!r}")
                    continue
            persona = persona_cache[pid_]
            item = _load_item(con, iid)
            if not item:
                print(f"  skip: item {iid[:14]} not found")
                continue

            try:
                new = _run_new(persona, item, model=args.model)
            except Exception as e:
                print(f"  [{idx}/{len(pairs)}] {pid_} {iid[:14]}: ERROR {e!r}")
                continue

            rows.append({"pair": pair, "item": item, "new": new})
            preview = (new.get("draft") or "")[:80]
            print(f"  [{idx}/{len(pairs)}] {pid_} {iid[:14]}: {new.get('decision')} "
                  f"[{new.get('shape')}] {preview!r}")

    summary = _diff_summary(rows)
    body_parts = [
        "# clip_share A/B test — run50_v4 vs new pipeline",
        f"_generated: {datetime.now(timezone.utc).isoformat(timespec='seconds')}_",
        "",
        "## Summary",
        "",
        summary,
        "",
        "## Pair-by-pair diff",
    ]
    for i, r in enumerate(rows, 1):
        body_parts.append(_format_pair(i, r["pair"], r["item"], r["new"], show_raw=args.show_raw))
    report = "\n".join(body_parts)

    print()
    print("=" * 72)
    print(summary)

    if args.out:
        Path(args.out).write_text(report)
        print(f"\nFull report written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
