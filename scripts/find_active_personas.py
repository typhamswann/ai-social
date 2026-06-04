"""
Build streams for every persona in personas/, count items, find ones with
substantive content for a given sim_date. Writes the top-N persona IDs
(sorted by stream size) to data/eval/active_personas.txt for the sim to consume.

Pure read-only — no DB writes. Uses ProcessPoolExecutor for parallel builds.
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path


def _build_one(args):
    pid, sim_date_iso, n = args
    from world_context import storage
    from world_context.streams.build import build_stream
    sim_dt = datetime.fromisoformat(sim_date_iso).replace(tzinfo=timezone.utc)
    try:
        with storage.connect(read_only=True) as con:
            res = build_stream(con, pid, sim_date=sim_dt, n=n)
        return pid, res.get("n_items", 0)
    except Exception as e:
        return pid, -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=datetime.now(timezone.utc).strftime("%Y-%m-%d"))
    ap.add_argument("--n", type=int, default=100, help="stream items target per persona")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--top-n", type=int, default=30, help="how many active personas to write")
    ap.add_argument("--min-items", type=int, default=50, help="minimum stream size to qualify as active")
    ap.add_argument("--out", default="data/eval/active_personas.txt")
    args = ap.parse_args()

    # Honor PERSONA_DIR env var so this works on the Twitter pool / other pools
    import os
    persona_root = Path(os.environ.get("PERSONA_DIR", "personas"))
    persona_dirs = sorted(
        d.name for d in persona_root.iterdir()
        if d.is_dir() and (d / "persona.md").exists()
    )
    print(f"Probing {len(persona_dirs)} personas for sim_date={args.date}, recency=default")

    args_list = [(pid, args.date, args.n) for pid in persona_dirs]
    results = []
    t0 = time.time()

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(_build_one, a) for a in args_list]
        done = 0
        for fut in as_completed(futures):
            pid, n_items = fut.result()
            results.append((pid, n_items))
            done += 1
            if done % 200 == 0 or done == len(args_list):
                elapsed = time.time() - t0
                rate = done / max(elapsed, 0.1)
                print(f"  {done}/{len(args_list)} ({rate:.0f}/s, {elapsed:.0f}s elapsed)")

    results.sort(key=lambda x: -x[1])

    n_at = sum(1 for _, n in results if n >= args.n)
    n_50 = sum(1 for _, n in results if n >= 50)
    n_10 = sum(1 for _, n in results if n >= 10)
    n_1 = sum(1 for _, n in results if n >= 1)
    n_err = sum(1 for _, n in results if n < 0)
    print()
    print(f"Stream-size distribution:")
    print(f"  full ({args.n}+ items): {n_at}")
    print(f"  ≥50 items:              {n_50}")
    print(f"  ≥10 items:              {n_10}")
    print(f"  ≥1 item:                {n_1}")
    print(f"  errors / 0 items:       {len(results) - n_1}")
    print(f"  build errors:           {n_err}")

    top = [pid for pid, n in results if n >= args.min_items][:args.top_n]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(top))
    print(f"\nWrote {len(top)} active persona IDs to {args.out}")
    for pid, n in results[:min(15, args.top_n)]:
        print(f"  {pid}: {n} items")


if __name__ == "__main__":
    main()
