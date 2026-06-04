"""
Fast windowed clustering: TruncatedSVD + MiniBatchKMeans over recent items.

Replaces the UMAP+HDBSCAN flow for the daily pipeline use case where we need:
  - 100K–500K item window, captured in last ~3 days
  - fast (~1–2 minute) turnaround
  - even cluster sizes (~5K–20K each is fine; we don't need long-tail micro-clusters)

The topic_dist machinery just needs a cluster_id label on each stream-eligible
item — it doesn't care about HDBSCAN's noise-cluster discipline.

KEY: with --source-mean-center, subtract the per-source centroid from each
item embedding BEFORE SVD+KMeans. Otherwise prolific sources (a podcast that
dumped 200 episodes today, a substack that runs deep on one topic) collapse
into single-source clusters and topic_affinity just re-amplifies subscription
bias.

Usage:
  python scripts/cluster_recent_kmeans.py --days 3 --n-clusters 64 --source-mean-center
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from world_context import storage


def load_items(con, since: datetime, until: datetime | None):
    where = "i.captured_at >= ?"
    params: list = [since]
    if until is not None:
        where += " AND i.captured_at < ?"
        params.append(until)
    rows = con.execute(
        f"""
        SELECT i.item_id, i.source_id, ie.embedding
        FROM item_embeddings ie
        JOIN items i USING(item_id)
        WHERE {where}
        """,
        params,
    ).fetchall()
    ids = [r[0] for r in rows]
    sids = [r[1] for r in rows]
    vecs = np.array([r[2] for r in rows], dtype=np.float32)
    return ids, sids, vecs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=float, default=3.0)
    ap.add_argument("--since", type=str, default=None)
    ap.add_argument("--until", type=str, default=None)
    ap.add_argument("--svd-dim", type=int, default=50)
    ap.add_argument("--n-clusters", type=int, default=64)
    ap.add_argument("--minibatch-size", type=int, default=4096)
    ap.add_argument("--source-mean-center", action="store_true",
                    help="subtract per-source centroid before clustering")
    ap.add_argument("--source-mean-strength", type=float, default=1.0,
                    help="0=disabled, 1=full centroid subtraction, "
                         "<1 partial (keeps some source signal)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.since:
        since = datetime.fromisoformat(args.since).replace(tzinfo=timezone.utc)
    else:
        since = datetime.now(timezone.utc) - timedelta(days=args.days)
    until = (datetime.fromisoformat(args.until).replace(tzinfo=timezone.utc)
             if args.until else None)
    print(f"window: captured_at >= {since.isoformat()}"
          + (f" and < {until.isoformat()}" if until else ""))

    storage.init_schema()
    t0 = time.time()
    with storage.connect() as con:
        try:
            con.execute("SET memory_limit = '8GB'")
        except Exception:
            pass
        ids, source_ids, vectors = load_items(con, since, until)
        print(f"  loaded {len(ids):,} items in {time.time()-t0:.1f}s "
              f"(embeddings: {vectors.nbytes/1024/1024:.0f} MB, shape {vectors.shape})")

        if not ids:
            print("no items in window; exit")
            return

        # L2-normalize defensively
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        vectors = vectors / norms

        if args.source_mean_center and args.source_mean_strength > 0:
            print(f"source-mean-centering (strength={args.source_mean_strength}) …")
            t1 = time.time()
            # Group indices by source
            idx_by_source: dict[str, list[int]] = defaultdict(list)
            for i, sid in enumerate(source_ids):
                idx_by_source[sid or "__none__"].append(i)
            # Subtract per-source centroid (only for sources with >=3 items;
            # otherwise leave them — single-item "sources" give a zero centroid
            # which is harmless but wasteful)
            for sid, idxs in idx_by_source.items():
                if len(idxs) < 3:
                    continue
                centroid = vectors[idxs].mean(axis=0)
                vectors[idxs] -= args.source_mean_strength * centroid
            # Re-normalize
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            vectors = vectors / norms
            print(f"  done in {time.time()-t1:.1f}s "
                  f"({len(idx_by_source)} sources processed)")

        # SVD reduction
        from sklearn.decomposition import TruncatedSVD
        target = min(args.svd_dim, vectors.shape[1] - 1)
        print(f"reducing {vectors.shape[1]}d -> {target}d via TruncatedSVD …")
        t1 = time.time()
        reduced = TruncatedSVD(n_components=target,
                               random_state=42).fit_transform(vectors)
        print(f"  done in {time.time()-t1:.1f}s")

        # MiniBatchKMeans
        from sklearn.cluster import MiniBatchKMeans
        print(f"MiniBatchKMeans(n_clusters={args.n_clusters}) …")
        t2 = time.time()
        km = MiniBatchKMeans(
            n_clusters=args.n_clusters,
            batch_size=args.minibatch_size,
            n_init="auto",
            max_iter=50,
            random_state=42,
        )
        labels = km.fit_predict(reduced)
        print(f"  done in {time.time()-t2:.1f}s")
        sizes = Counter(int(l) for l in labels)
        print(f"  cluster sizes (top 10):  "
              + "  ".join(f"c{c}={n}" for c, n in sizes.most_common(10)))

        # Diversity check: top sources per top cluster
        if args.source_mean_center:
            print("\n  diversity sanity (top 5 clusters: top 5 sources, n unique sources):")
            for cid, _ in sizes.most_common(5):
                src_in_cluster = Counter(source_ids[i] for i in range(len(ids))
                                          if labels[i] == cid)
                top5 = src_in_cluster.most_common(5)
                n_unique = len(src_in_cluster)
                print(f"    c{cid}: {n_unique} unique sources, "
                      f"top: " + " ".join(f"{(s or '?')[:24]}={n}" for s, n in top5))

        if args.dry_run:
            print("\ndry-run: not writing topic_tags")
            return

        # Write topic_tags back
        print("\nwriting topic_tags back to items …")
        t3 = time.time()
        by_cluster: dict[int, list[str]] = defaultdict(list)
        for iid, cid in zip(ids, labels):
            by_cluster[int(cid)].append(iid)

        n_updated = 0
        for cid, item_ids in by_cluster.items():
            tags = json.dumps({"cluster_ids": [cid], "labels": []})
            for batch in (item_ids[i:i+1000]
                          for i in range(0, len(item_ids), 1000)):
                ph = ",".join(["?"] * len(batch))
                con.execute(
                    f"UPDATE items SET topic_tags = ? WHERE item_id IN ({ph})",
                    [tags] + batch,
                )
                n_updated += len(batch)
        con.commit()
        print(f"  updated {n_updated:,} items in {time.time()-t3:.1f}s")

        from world_context.config import EVAL_DIR
        EVAL_DIR.mkdir(parents=True, exist_ok=True)
        (EVAL_DIR / "clusters_recent_kmeans.json").write_text(json.dumps({
            "ts": datetime.now(timezone.utc).isoformat(),
            "since": since.isoformat(),
            "until": until.isoformat() if until else None,
            "n_items": len(ids),
            "n_clusters": args.n_clusters,
            "svd_dim": target,
            "source_mean_center": args.source_mean_center,
            "source_mean_strength": args.source_mean_strength,
            "cluster_sizes": dict(sizes),
        }, indent=2))


if __name__ == "__main__":
    main()
