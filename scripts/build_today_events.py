"""
Build today_events for a date.

Run daily:
  python -m scripts.build_today_events             # uses today (UTC)
  python -m scripts.build_today_events --date 2026-04-30
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from world_context.sim import today_events  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=None,
                    help="ISO date (UTC). Defaults to now.")
    ap.add_argument("--headlines-per-cluster", type=int, default=3)
    ap.add_argument("--min-items-24h", type=int, default=5)
    args = ap.parse_args()

    if args.date:
        sim_date = datetime.fromisoformat(args.date).replace(tzinfo=timezone.utc)
    else:
        sim_date = datetime.now(timezone.utc)

    print(f"Building today_events for {sim_date.strftime('%Y-%m-%d')}")
    result = today_events.build_for_date(
        sim_date,
        headlines_per_cluster=args.headlines_per_cluster,
        min_items_24h=args.min_items_24h,
    )
    print(json.dumps(result, indent=2))
    print()
    print("Recent rollups:")
    print(json.dumps(today_events.stats(), indent=2, default=str))


if __name__ == "__main__":
    main()
