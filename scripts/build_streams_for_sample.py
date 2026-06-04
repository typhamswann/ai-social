"""Build streams for just the 50 sampled personas (sequentially, no
ProcessPoolExecutor). Cheap and fast since it's only 50 personas."""
from __future__ import annotations

import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from world_context import storage
from world_context.streams.build import build_stream


def main():
    sample = (ROOT / "data/eval/sample_50_run.txt").read_text().split()
    sim_date = datetime(2026, 5, 6, tzinfo=timezone.utc)
    n_target = 100

    print(f"Building streams for {len(sample)} personas, sim_date=2026-05-06")
    t0 = time.time()
    results = []
    with storage.connect(read_only=True) as con:
        for i, pid in enumerate(sample, 1):
            try:
                res = build_stream(con, pid, sim_date=sim_date, n=n_target)
                n_items = res.get("n_items", 0)
            except Exception as e:
                print(f"  [{i}/50] {pid} ERROR: {e!r}")
                results.append((pid, -1))
                continue
            results.append((pid, n_items))
            if i % 5 == 0 or i == len(sample):
                el = time.time() - t0
                print(f"  [{i}/50] {el:.0f}s elapsed, {i/max(el,0.1):.1f}/s")

    pos = [n for _, n in results if n > 0]
    print()
    print(f"Done in {time.time()-t0:.0f}s")
    print(f"  full (≥{n_target}): {sum(1 for n in pos if n >= n_target)}")
    print(f"  ≥50:                {sum(1 for n in pos if n >= 50)}")
    print(f"  ≥10:                {sum(1 for n in pos if n >= 10)}")
    print(f"  ≥1:                 {len(pos)}")
    print(f"  errors / 0:         {len(results) - len(pos)}")


if __name__ == "__main__":
    main()
