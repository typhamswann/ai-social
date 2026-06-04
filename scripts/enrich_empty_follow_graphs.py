"""One-off enrichment for personas whose follow_graph has empty `weights`.

These are personas whose corpus regex (RT/reply/mention scan) surfaced no
Twitter targets — typically because:
  - Their samples.jsonl contains non-Twitter content (Substack/podcast/etc)
  - Their Twitter samples have no RT/reply prefixes and few @-mentions
  - Their corpus is small and noisy

For each, calls follow_graph.enrich_with_follows() which fetches the persona's
explicit Twitter follow list via the powerai Apify actor and merges into the
graph as `follow_targets`. Then rebuilds the follow_graph so the new
follow_targets join the weights dict.

Cost: ~$0.001/persona × 264 = ~$0.27 one-time. Sequential by design (the
adapter sleeps between calls to avoid Apify rate limits).

Run:
    PERSONA_DIR=personas_twitter \
        python scripts/enrich_empty_follow_graphs.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from world_context.personas import follow_graph as fg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool-dir", default=None,
                    help="Override pool root (default: $PERSONA_DIR or personas_twitter)")
    ap.add_argument("--max-follows", type=int, default=60,
                    help="Cap on follows fetched per persona (default 60)")
    ap.add_argument("--limit", type=int, default=None,
                    help="Cap personas to process (None = all empty-graph personas)")
    args = ap.parse_args()

    pool = Path(args.pool_dir or os.environ.get("PERSONA_DIR", "personas_twitter"))
    if not pool.is_dir():
        raise SystemExit(f"pool dir not found: {pool}")
    fg.PERSONA_DIR = pool

    # Find empty-graph personas
    empty_pids: list[str] = []
    for d in sorted(pool.iterdir()):
        if not d.is_dir() or not d.name.startswith("p_"):
            continue
        p = d / "follow_graph.json"
        if not p.exists():
            continue
        try:
            g = json.loads(p.read_text())
        except Exception:
            continue
        if not (g.get("weights") or {}):
            empty_pids.append(d.name)

    print(f"Empty-graph personas in {pool}: {len(empty_pids)}")
    if not empty_pids:
        print("Nothing to do.")
        return
    if args.limit:
        empty_pids = empty_pids[: args.limit]
        print(f"  (capped to first {args.limit})")

    # Enrich each
    print(f"\n── Phase 1: enrich_with_follows for {len(empty_pids)} personas ──")
    t0 = time.time()
    summary = fg.enrich_all_with_follows(empty_pids, max_n=args.max_follows, verbose=False)
    print(f"Enrichment summary: {summary} in {time.time()-t0:.0f}s")

    # Rebuild follow_graphs to recompute weights from new follow_targets
    print(f"\n── Phase 2: rebuild follow_graphs (weights = RT/reply/mention/follow combo) ──")
    t0 = time.time()
    rebuild = fg.build_all(empty_pids, verbose=False)
    print(f"Rebuild summary: {rebuild} in {time.time()-t0:.0f}s")

    # Final coverage
    new_with_weights = 0
    still_empty = 0
    for pid in empty_pids:
        try:
            g = json.loads((pool / pid / "follow_graph.json").read_text())
        except Exception:
            still_empty += 1
            continue
        if g.get("weights"):
            new_with_weights += 1
        else:
            still_empty += 1

    print(f"\n=== Done ===")
    print(f"  was empty:                       {len(empty_pids)}")
    print(f"  now have non-empty weights:      {new_with_weights}")
    print(f"  still empty (private/suspended): {still_empty}")


if __name__ == "__main__":
    main()
