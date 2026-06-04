"""Phase B.5 — Generate OP self-replies after Phase B materialization.

For each persona who has posts with depth-1 replies in the sim window, sample
their `op_self_reply_rate` and (if hit) generate a depth-2 self-reply.

Writes to data/engagement{,_twitter}/<date>{_cohort_<label>}/platform__self_reply__<persona_id>.jsonl
which the existing webapp materializer picks up as a standard Phase B output.

Usage:
    PERSONA_DIR=personas_twitter PYTHONPATH=. \
      python scripts/run_op_self_replies.py --date 2026-05-17 --cohort multidate_v1

Cost: ~$0.03-0.05 per self-reply via Opus (caching amortizes). For a cohort
with 50 personas / 3 dates and a 10% rate, expect ~15 self-replies = ~$0.50.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from world_context import storage
from world_context.engagement import self_reply, prompt_logging
from world_context.engagement.run import _load_persona_bundle


def _find_eligible_personas(sim_date: str, cohort: str | None,
                            window_days: int = 3) -> list[str]:
    """Find personas who posted in the window AND received ≥1 depth-1 reply."""
    from datetime import datetime, timedelta
    try:
        end = datetime.fromisoformat(sim_date)
    except Exception:
        end = None
    start = (end - timedelta(days=window_days - 1)).strftime("%Y-%m-%d") if end else sim_date

    sql = (
        "SELECT DISTINCT p.persona_id "
        "FROM platform_posts p "
        "INNER JOIN platform_posts r "
        "  ON r.parent_post_id = p.post_id "
        "  AND r.item_type = 'reply' "
        "  AND r.depth = 1 "
        "WHERE p.item_type = 'post' "
        "  AND p.depth = 0 "
        "  AND p.sim_date BETWEEN ? AND ? "
    )
    params: list = [start, sim_date]
    if cohort:
        sql += "  AND json_extract_string(p.metrics, '$.cohort') = ? "
        params.append(cohort)
    with storage.connect(read_only=True) as con:
        rows = con.execute(sql, params).fetchall()
    return [r[0] for r in rows]


def _process_persona(persona_id: str, sim_date: str, cohort: str | None,
                     out_dir: Path, cheap_model: str) -> dict:
    try:
        bundle = _load_persona_bundle(persona_id, sim_date=sim_date)
    except Exception as e:
        return {"persona_id": persona_id, "error": f"bundle: {e!r}"[:200]}
    with prompt_logging.set_log_context(
        persona_id=persona_id, sim_date=sim_date, cohort=(cohort or ""),
    ):
        actions = self_reply.generate_op_self_replies(
            persona_id=persona_id, sim_date=sim_date, bundle=bundle,
            cohort=cohort, cheap_model=cheap_model,
        )
    if not actions:
        return {"persona_id": persona_id, "n_self_replies": 0}
    out_path = out_dir / f"platform__self_reply__{persona_id}.jsonl"
    with out_path.open("w") as f:
        for a in actions:
            f.write(json.dumps(a, default=str) + "\n")
    return {"persona_id": persona_id, "n_self_replies": len(actions),
            "out_path": str(out_path)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True, help="sim_date YYYY-MM-DD")
    ap.add_argument("--cohort", default=None)
    ap.add_argument("--cheap-model", default="claude-haiku-4-5-20251001",
                    help="Model arg passed to run_reply_router. "
                         "USE_OPUS_FOR_REPLIES=1 in env will override to Opus.")
    ap.add_argument("--engagement-dir", default=None,
                    help="Override ENGAGEMENT_DIR env")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--personas", default=None,
                    help="Comma-separated persona IDs to restrict to (debug)")
    args = ap.parse_args()

    eng_dir_env = args.engagement_dir or os.environ.get("ENGAGEMENT_DIR") \
        or str(PROJECT_ROOT / "data" / "engagement")
    eng_dir = Path(eng_dir_env)
    out_dir = eng_dir / (f"{args.date}_cohort_{args.cohort}" if args.cohort else args.date)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.personas:
        personas = [p.strip() for p in args.personas.split(",") if p.strip()]
    else:
        personas = _find_eligible_personas(args.date, args.cohort)
    print(f"[op-self-reply] {len(personas)} eligible personas for {args.date}"
          f" cohort={args.cohort!r}")
    if not personas:
        print("  no eligible personas — exiting")
        return

    n_total = 0
    n_drafts = 0
    with cf.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futs = {
            pool.submit(_process_persona, pid, args.date, args.cohort,
                         out_dir, args.cheap_model): pid
            for pid in personas
        }
        for fut in cf.as_completed(futs):
            pid = futs[fut]
            try:
                r = fut.result()
            except Exception as e:
                print(f"  {pid}: ERR {e!r}")
                continue
            n_total += 1
            if r.get("n_self_replies"):
                n_drafts += r["n_self_replies"]
                print(f"  {pid}: {r['n_self_replies']} self-replies → {r.get('out_path')}")
    print(f"[op-self-reply] DONE — {n_drafts} self-replies across "
          f"{n_total}/{len(personas)} personas")


if __name__ == "__main__":
    main()
