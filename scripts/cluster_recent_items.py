"""
Scoped clustering refresh.

Why this exists: world_context.cluster (HDBSCAN) is not in the daily pipeline.
Last full run: 2026-04-25 over 73K items. Since then, 3.2M items have been
captured with no cluster_ids assigned. The topic_affinity term in stream
scoring (and the 50%-per-topic diversity cap) depends on items having
cluster_ids — without them it degrades to a 0.05 noise-floor multiplier
that doesn't differentiate.

This is a SCOPED runner. It clusters items captured in a date window,
writes cluster_ids back to items.topic_tags, and lets us refresh just the
stream-eligible portion of the pool without re-running over the full 1.5M
embedded items (which would OOM at ~3GB embeddings + UMAP overhead on the
17GB machine).

Strategy:
  1. Load items captured in [start, end] WITH embeddings (typical: 100-200K)
  2. UMAP reduce to 50d
  3. HDBSCAN cluster
  4. Cerebras / Gemini-Flash labels for top clusters
  5. UPDATE items.topic_tags with new {cluster_ids, labels}

For items OUTSIDE the window, existing topic_tags are LEFT UNTOUCHED.
The April-25 cluster_ids on old items remain — but those items aren't
stream-eligible anymore so they don't pollute scoring.

Default window: items captured in last 14 days (covers stream window +
sim_index window + a buffer for persona topic_dist backfill).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from world_context import storage
from world_context.cluster import (
    _reduce_dim, _run_hdbscan, _label_clusters,
)


def load_items_in_window(con, since: datetime, until: datetime | None = None):
    """Returns (item_ids, embeddings, meta=[(title, body_snippet, source_id)])."""
    if until:
        rows = con.execute(
            """
            SELECT i.item_id, e.embedding, i.title, i.body, i.source_id
            FROM items i
            JOIN item_embeddings e ON e.item_id = i.item_id
            WHERE i.captured_at >= ? AND i.captured_at < ?
            """,
            [since.replace(tzinfo=None), until.replace(tzinfo=None)],
        ).fetchall()
    else:
        rows = con.execute(
            """
            SELECT i.item_id, e.embedding, i.title, i.body, i.source_id
            FROM items i
            JOIN item_embeddings e ON e.item_id = i.item_id
            WHERE i.captured_at >= ?
            """,
            [since.replace(tzinfo=None)],
        ).fetchall()
    ids = [r[0] for r in rows]
    if not ids:
        return [], np.zeros((0, 0)), []
    vectors = np.array([list(r[1]) for r in rows], dtype=np.float32)
    meta = [(r[2], (r[3] or "")[:300], r[4]) for r in rows]
    return ids, vectors, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=None,
                    help="cluster items captured in last N days")
    ap.add_argument("--since", type=str, default=None,
                    help="cluster items captured >= this ISO timestamp "
                         "(e.g. 2026-05-05T12:00 — overrides --days)")
    ap.add_argument("--until", type=str, default=None,
                    help="optional upper bound on captured_at")
    ap.add_argument("--min-cluster-size", type=int, default=50)
    ap.add_argument("--dim", type=int, default=50)
    ap.add_argument("--label", action="store_true",
                    help="label clusters via Cerebras/Gemini (otherwise heuristic)")
    ap.add_argument("--dry-run", action="store_true",
                    help="don't write cluster_ids back; just report stats")
    args = ap.parse_args()

    if args.since:
        since = datetime.fromisoformat(args.since).replace(tzinfo=timezone.utc)
    elif args.days:
        since = datetime.now(timezone.utc) - timedelta(days=args.days)
    else:
        since = datetime.now(timezone.utc) - timedelta(days=1)
    until = datetime.fromisoformat(args.until).replace(tzinfo=timezone.utc) if args.until else None
    print(f"clustering items captured >= {since.isoformat()}"
          + (f" and < {until.isoformat()}" if until else ""))

    storage.init_schema()
    t0 = time.time()
    with storage.connect() as con:
        try:
            con.execute("SET memory_limit = '8GB'")
        except Exception:
            pass
        ids, vectors, meta = load_items_in_window(con, since, until)
        print(f"  loaded {len(ids):,} items in {time.time()-t0:.1f}s")
        if not ids:
            print("no items in window. exit.")
            return
        print(f"  embeddings: shape={vectors.shape} "
              f"({vectors.nbytes/1024/1024:.0f} MB)")

        # L2-normalize defensively
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        vectors = vectors / norms

        print(f"reducing to {args.dim}d via UMAP …")
        t0 = time.time()
        reduced = _reduce_dim(vectors, target_dim=args.dim)
        print(f"  done in {time.time()-t0:.1f}s")

        print(f"HDBSCAN(min_cluster_size={args.min_cluster_size}) …")
        t0 = time.time()
        labels = _run_hdbscan(reduced, min_cluster_size=args.min_cluster_size)
        print(f"  done in {time.time()-t0:.1f}s")
        n_clusters = len({int(l) for l in labels if l != -1})
        n_noise = int((labels == -1).sum())
        sizes = Counter(int(l) for l in labels if l != -1)
        print(f"  found {n_clusters} clusters; "
              f"{n_noise:,} noise items ({n_noise/len(labels)*100:.1f}%)")
        print(f"  top 12 clusters by size:")
        for cid, count in sizes.most_common(12):
            print(f"    cluster {cid}: {count:,}")

        cluster_labels: dict[int, str] = {}
        if args.label and n_clusters > 0:
            print("labeling clusters…")
            cluster_labels = _label_clusters(meta, labels, samples_per_cluster=8)
            for cid, lab in list(cluster_labels.items())[:12]:
                print(f"    '{lab}' (cluster {cid}, {sizes[cid]:,} items)")

        if args.dry_run:
            print("\ndry-run: not writing topic_tags")
            return

        print("\nwriting topic_tags back to items …")
        t0 = time.time()
        # Batch updates for performance: build (cluster_id, item_id) pairs
        # grouped by cluster, then issue per-cluster UPDATE statements.
        from collections import defaultdict
        by_cluster: dict[int, list[str]] = defaultdict(list)
        for item_id, cluster_id in zip(ids, labels):
            by_cluster[int(cluster_id)].append(item_id)

        n_updated = 0
        for cid, item_ids in by_cluster.items():
            if cid == -1:
                tags = json.dumps({"cluster_ids": [], "labels": []})
            else:
                tags = json.dumps({
                    "cluster_ids": [cid],
                    "labels": [cluster_labels[cid]] if cid in cluster_labels else [],
                })
            # Batch the UPDATE in chunks to avoid huge IN clauses
            for batch in (item_ids[i:i+1000] for i in range(0, len(item_ids), 1000)):
                placeholders = ",".join(["?"] * len(batch))
                con.execute(
                    f"UPDATE items SET topic_tags = ? WHERE item_id IN ({placeholders})",
                    [tags] + batch,
                )
                n_updated += len(batch)
        con.commit()
        print(f"  updated {n_updated:,} items in {time.time()-t0:.1f}s")

        # Side-output: extend data/eval/clusters.json with this run
        from world_context.config import EVAL_DIR
        EVAL_DIR.mkdir(parents=True, exist_ok=True)
        out = EVAL_DIR / "clusters_recent.json"
        out.write_text(json.dumps({
            "computed_at": datetime.now(timezone.utc).isoformat(),
            "scope": f"items captured >= {since.isoformat()}",
            "n_items": len(ids),
            "n_clusters": n_clusters,
            "n_noise": n_noise,
            "sizes": dict(sizes),
            "labels": cluster_labels,
        }, indent=2, default=str))
        print(f"  wrote {out}")


if __name__ == "__main__":
    main()
