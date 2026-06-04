"""
Backfill: rebuild all stream files for a given sim_date under current HEAD code.

Use this after changing the stream scorer (e.g. ENGAGEMENT_LOG_CAP) so existing
stream files reflect the new scoring. Engagement runs read stream files; they
do NOT re-score on the fly. So a code change to build.py only affects the
NEXT stream build — pre-existing stream files keep their old scoring until
this is run.

Usage:
  python scripts/backfill_streams.py --date 2026-05-10
  python scripts/backfill_streams.py --date 2026-05-10 --workers 4
  python scripts/backfill_streams.py --date 2026-05-10 --personas world_models/_50_random.txt
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _rebuild_one(args):
    """Top-level so it picks via multiprocessing."""
    pid, date_iso = args
    from datetime import datetime, timezone
    from world_context import storage
    import world_context.streams.build as bm
    sim_date = datetime.fromisoformat(date_iso).replace(tzinfo=timezone.utc)
    try:
        with storage.connect(read_only=True) as con:
            out = bm.build_stream(con, pid, sim_date=sim_date, write=True)
        return {"pid": pid, "n_items": out.get("n_items", 0)}
    except Exception as e:
        return {"pid": pid, "error": repr(e)[:200]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True,
                    help="sim_date (YYYY-MM-DD) — rebuilds streams/<date>/<pid>.jsonl")
    ap.add_argument("--personas", default=None,
                    help="optional path to persona-id list (one per line); "
                         "defaults to ALL streams in streams/<date>/")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None,
                    help="optional: only rebuild first N personas (for testing)")
    args = ap.parse_args()

    stream_dir = ROOT / "streams" / args.date
    if not stream_dir.exists():
        print(f"no stream dir: {stream_dir}")
        sys.exit(1)

    if args.personas:
        pids = [l.strip() for l in open(args.personas) if l.strip()]
    else:
        pids = sorted(p.stem for p in stream_dir.glob("p_*.jsonl"))
    if args.limit:
        pids = pids[:args.limit]

    # sim_date noon UTC so the captured-window math is sensible
    iso = datetime.fromisoformat(args.date).replace(
        tzinfo=timezone.utc, hour=18
    ).isoformat()

    print(f"backfilling {len(pids)} streams for sim_date={args.date}, "
          f"workers={args.workers}")
    t0 = time.time()
    ok = 0
    err = 0
    last_print = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(_rebuild_one, (pid, iso)): pid for pid in pids}
        for i, fut in enumerate(as_completed(futs)):
            r = fut.result()
            if "error" in r:
                err += 1
                print(f"  ✗ {r['pid']}: {r['error']}")
            else:
                ok += 1
            if time.time() - last_print > 15:
                rate = (ok + err) / max(time.time() - t0, 0.1)
                eta = (len(pids) - ok - err) / max(rate, 0.1)
                print(f"  progress: {ok+err}/{len(pids)} "
                      f"({rate:.1f}/s, eta {eta:.0f}s, err={err})")
                last_print = time.time()
    print(f"\ndone — ok={ok} err={err} wall={time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
