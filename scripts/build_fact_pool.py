"""
Build/refresh the fact_pool table.

Run:
  # Incremental — adds facts from items captured in last 14 days that aren't
  # already in fact_pool
  python -m scripts.build_fact_pool

  # Full rebuild (wipes existing first)
  python -m scripts.build_fact_pool --rebuild --window-days 30
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from world_context.sim import fact_pool  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window-days", type=int, default=14)
    ap.add_argument("--max-items", type=int, default=50_000)
    ap.add_argument("--rebuild", action="store_true",
                    help="Wipe existing fact_pool first")
    args = ap.parse_args()

    print(f"Building fact_pool — window={args.window_days}d, "
          f"max_items={args.max_items}, rebuild={args.rebuild}")
    result = fact_pool.build_for_window(
        window_days=args.window_days,
        max_items=args.max_items,
        wipe_existing=args.rebuild,
    )
    print(json.dumps(result, indent=2))
    print()
    print("Stats:")
    print(json.dumps(fact_pool.stats(), indent=2, default=str))


if __name__ == "__main__":
    main()
