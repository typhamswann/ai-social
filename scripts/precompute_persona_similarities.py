"""
Precompute top-K most-similar items per persona, single-process, numpy-based.

Why this exists: doing list_cosine_similarity inside DuckDB per-worker (the path
in streams/build.py:_pull_candidates_by_similarity) duplicates the 1.5 GB
embedding table per worker. With ProcessPoolExecutor at 8 workers that OOMs
the machine.

This script:
  1. Loads item embeddings ONCE into a numpy array (only items in recency window
     — typically ~50-200K rows × 512 floats × 4 bytes ≈ 100-400 MB)
  2. For each persona with persona_embedding.json, computes cosine similarity
     via matrix-vector multiply
  3. Writes top-K item_ids per persona to:
       data/sim_index/<sim_date>/<persona_id>.json
  4. Stream build (when similarity is enabled) reads this file instead of
     issuing a DuckDB embedding-similarity query.

Memory: peak ~500-700 MB constant. Wall time: ~3-5 min for 1699 personas.

Run:
  python scripts/precompute_persona_similarities.py --date 2026-04-27 [--top-k 300]
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from world_context import storage


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=datetime.now(timezone.utc).strftime("%Y-%m-%d"))
    ap.add_argument("--recency-h", type=int, default=24,
                    help="published_at AND captured_at window — items must "
                         "fall inside both. 24h enforces today's-run-only.")
    ap.add_argument("--top-k", type=int, default=300,
                    help="how many top-similar items to store per persona")
    ap.add_argument("--min-similarity", type=float, default=0.20,
                    help="filter floor — items below this aren't stored")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    sim_dt = datetime.fromisoformat(args.date).replace(tzinfo=timezone.utc)
    cutoff = sim_dt - timedelta(hours=args.recency_h)
    out_dir = Path(args.out_dir or f"data/sim_index/{args.date}")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load item embeddings + metadata in window. Single connection, one pass.
    print(f"Loading items+embeddings for sim_date={args.date}, recency={args.recency_h}h …")
    t0 = time.time()
    with storage.connect(read_only=True) as con:
        # Set memory limit defensively (DuckDB defaults to unlimited)
        try:
            con.execute("SET memory_limit = '4GB'")
        except Exception:
            pass
        # Filter on BOTH published_at and captured_at. Without the
        # captured_at gate, items that were freshly re-embedded but
        # captured in earlier runs leak into the similarity index even
        # though they fail the stream-build freshness gate downstream
        # — wasting precompute budget and crowding out today's items.
        rows = con.execute(
            """
            SELECT i.item_id, e.embedding
            FROM items i JOIN item_embeddings e ON i.item_id = e.item_id
            WHERE i.published_at IS NOT NULL
              AND i.published_at >= ?
              AND i.captured_at >= ?
            """,
            [cutoff, cutoff],
        ).fetchall()
    print(f"  fetched {len(rows)} item embeddings in {time.time() - t0:.1f}s")

    if not rows:
        print("No items in window. Exiting.")
        return

    # 2. Stack into a (N, D) numpy array. This is the only big memory footprint.
    print("Stacking into numpy array …")
    t0 = time.time()
    item_ids = np.array([r[0] for r in rows], dtype=object)
    # r[1] is a list-of-floats from DuckDB. np.array eats this fine.
    embeddings = np.array([list(r[1]) for r in rows], dtype=np.float32)
    del rows  # free the python list
    print(f"  embeddings: shape={embeddings.shape}, "
          f"size={embeddings.nbytes / 1024 / 1024:.0f} MB, "
          f"build time={time.time() - t0:.1f}s")

    # Voyage embeddings are L2-normalized; verify and normalize defensively.
    sample_norms = np.linalg.norm(embeddings[:100], axis=1)
    if not np.allclose(sample_norms, 1.0, atol=0.05):
        print(f"  embeddings not L2-normalized (sample norms in [{sample_norms.min():.3f}, "
              f"{sample_norms.max():.3f}]); normalizing in place …")
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        embeddings /= norms

    # 3. Iterate personas. Cosine sim = dot product on normalized vectors.
    #    Includes BOTH the legacy /personas/ pool AND /personas_twitter/
    #    (the production twitter pool) — both share data/sim_index/ output.
    pool_roots = [Path("personas"), Path("personas_twitter")]
    persona_dirs: list[Path] = []
    seen_ids: set[str] = set()
    for root in pool_roots:
        if not root.is_dir():
            continue
        for d in sorted(root.iterdir()):
            if not d.is_dir() or d.name in seen_ids:
                continue
            if (d / "persona_embedding.json").exists():
                persona_dirs.append(d)
                seen_ids.add(d.name)
    print(f"Computing top-{args.top_k} similarities for {len(persona_dirs)} personas …")
    t0 = time.time()
    n_written = 0
    n_skipped = 0
    sim_distribution = []

    for i, pd in enumerate(persona_dirs):
        try:
            pe = np.array(json.loads((pd / "persona_embedding.json").read_text()),
                          dtype=np.float32)
        except Exception as e:
            n_skipped += 1
            continue
        pe_norm = pe / max(np.linalg.norm(pe), 1e-8)

        sims = embeddings @ pe_norm  # (N,) — cosine similarity if both normalized
        # Clip negatives, take top-K
        k = min(args.top_k, len(sims))
        top_idx = np.argpartition(-sims, k - 1)[:k]
        # Sort the top-K by similarity desc
        top_idx = top_idx[np.argsort(-sims[top_idx])]
        top_sims = sims[top_idx]
        # Filter below min_similarity
        keep = top_sims >= args.min_similarity
        top_idx = top_idx[keep]
        top_sims = top_sims[keep]

        out = {
            "persona_id": pd.name,
            "sim_date": args.date,
            "max_sim": float(sims.max()) if len(sims) else 0.0,
            "n_above_0.20": int((sims >= 0.20).sum()),
            "n_above_0.30": int((sims >= 0.30).sum()),
            "n_above_0.40": int((sims >= 0.40).sum()),
            "items": [
                {"item_id": str(item_ids[idx]), "similarity": float(s)}
                for idx, s in zip(top_idx, top_sims)
            ],
        }
        (out_dir / f"{pd.name}.json").write_text(json.dumps(out, separators=(",", ":")))
        n_written += 1
        sim_distribution.append(out["n_above_0.30"])

        if (i + 1) % 200 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / max(elapsed, 0.1)
            eta = (len(persona_dirs) - (i + 1)) / max(rate, 0.1)
            print(f"  {i + 1}/{len(persona_dirs)} ({rate:.0f}/s, ETA {eta:.0f}s)")

    elapsed = time.time() - t0
    print(f"\nDone. Wrote {n_written} sim-index files to {out_dir}/ in {elapsed:.0f}s "
          f"({n_skipped} skipped)")
    print(f"\nDistribution of (similar items above 0.30) across personas:")
    arr = np.array(sim_distribution)
    print(f"  min={arr.min()}, p25={np.percentile(arr, 25):.0f}, "
          f"p50={np.percentile(arr, 50):.0f}, p75={np.percentile(arr, 75):.0f}, "
          f"p90={np.percentile(arr, 90):.0f}, max={arr.max()}")
    print(f"  personas with ≥10 similar items: {(arr >= 10).sum()}")
    print(f"  personas with ≥30 similar items: {(arr >= 30).sum()}")
    print(f"  personas with ≥100 similar items: {(arr >= 100).sum()}")


if __name__ == "__main__":
    main()
