"""
Targeted clustering — cluster ONLY the items that appear in sim_indexes for
a given persona set. Fast (low-thousands of items) and addresses the immediate
need: get cluster_ids onto items that personas would actually score against.

This is a tactical fix to prove the topic_affinity revival hypothesis. The
long-term fix is to add cluster.py (or a centroid-assignment step) to the
daily pipeline so all newly-captured items get cluster_ids automatically.

Usage:
  python scripts/cluster_simindex_items.py --date 2026-05-07 --personas data/eval/run50_v5_personas.txt
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from world_context import storage
from world_context.cluster import _reduce_dim, _run_hdbscan, _label_clusters


def collect_simindex_item_ids(date: str, persona_ids: list[str]) -> set[str]:
    sim_dir = ROOT / f"data/sim_index/{date}"
    out: set[str] = set()
    for pid in persona_ids:
        p = sim_dir / f"{pid}.json"
        if not p.exists():
            continue
        items = json.loads(p.read_text()).get("items", [])
        for it in items:
            iid = it.get("item_id")
            if iid:
                out.add(iid)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True)
    ap.add_argument("--personas", help="path to persona-ids file (one per line); default = all sim_index")
    ap.add_argument("--min-cluster-size", type=int, default=20)
    ap.add_argument("--dim", type=int, default=50)
    ap.add_argument("--label", action="store_true",
                    help="label via Cerebras/Gemini (default = heuristic)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.personas:
        pids = [ln.strip() for ln in Path(args.personas).read_text().splitlines() if ln.strip()]
    else:
        sim_dir = ROOT / f"data/sim_index/{args.date}"
        pids = [p.stem for p in sorted(sim_dir.glob("p_*.json"))]
    print(f"collecting sim_index items for {len(pids)} personas (date={args.date})")
    item_ids = collect_simindex_item_ids(args.date, pids)
    print(f"  unique items across all personas' sim_indexes: {len(item_ids):,}")

    storage.init_schema()
    t0 = time.time()
    with storage.connect() as con:
        # Pull embeddings + meta for those items
        ph = ",".join(["?"] * len(item_ids))
        rows = con.execute(
            f"""
            SELECT i.item_id, e.embedding, i.title, i.body, i.source_id
            FROM items i JOIN item_embeddings e ON e.item_id = i.item_id
            WHERE i.item_id IN ({ph})
            """,
            list(item_ids),
        ).fetchall()
        print(f"  loaded {len(rows):,} items+embeddings in {time.time()-t0:.1f}s")
        if not rows:
            print("no rows. exit.")
            return

        ids = [r[0] for r in rows]
        vectors = np.array([list(r[1]) for r in rows], dtype=np.float32)
        meta = [(r[2], (r[3] or "")[:300], r[4]) for r in rows]

        # L2-normalize
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        vectors = vectors / norms

        print(f"reducing to {args.dim}d …")
        t0 = time.time()
        reduced = _reduce_dim(vectors, target_dim=args.dim)
        print(f"  done in {time.time()-t0:.1f}s")

        print(f"HDBSCAN(min_cluster_size={args.min_cluster_size}) …")
        t0 = time.time()
        labels = _run_hdbscan(reduced, min_cluster_size=args.min_cluster_size)
        n_clusters = len({int(l) for l in labels if l != -1})
        n_noise = int((labels == -1).sum())
        sizes = Counter(int(l) for l in labels if l != -1)
        print(f"  found {n_clusters} clusters; "
              f"{n_noise:,} noise ({n_noise/len(labels)*100:.1f}%) in {time.time()-t0:.1f}s")
        for cid, count in sizes.most_common(15):
            print(f"    cluster {cid}: {count}")

        cluster_labels: dict[int, str] = {}
        if args.label and n_clusters > 0:
            print("labeling …")
            cluster_labels = _label_clusters(meta, labels, samples_per_cluster=8)
            for cid, lab in list(cluster_labels.items())[:10]:
                print(f"  '{lab}' (cluster {cid}, {sizes[cid]} items)")

        if args.dry_run:
            print("\ndry-run; not writing topic_tags")
            return

        print("\nwriting topic_tags …")
        t0 = time.time()
        by_cluster: dict[int, list[str]] = defaultdict(list)
        for item_id, cluster_id in zip(ids, labels):
            by_cluster[int(cluster_id)].append(item_id)

        n_updated = 0
        for cid, item_ids_in in by_cluster.items():
            if cid == -1:
                tags = json.dumps({"cluster_ids": [], "labels": []})
            else:
                tags = json.dumps({
                    "cluster_ids": [cid],
                    "labels": [cluster_labels[cid]] if cid in cluster_labels else [],
                })
            for batch in (item_ids_in[i:i+1000] for i in range(0, len(item_ids_in), 1000)):
                ph2 = ",".join(["?"] * len(batch))
                con.execute(
                    f"UPDATE items SET topic_tags = ? WHERE item_id IN ({ph2})",
                    [tags] + batch,
                )
                n_updated += len(batch)
        con.commit()
        print(f"  updated {n_updated:,} items in {time.time()-t0:.1f}s")

        out = ROOT / "data/eval/clusters_simindex.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({
            "computed_at": datetime.now(timezone.utc).isoformat(),
            "scope": f"sim_index items for {len(pids)} personas, date={args.date}",
            "n_items": len(ids),
            "n_clusters": n_clusters,
            "n_noise": n_noise,
            "sizes": dict(sizes),
            "labels": cluster_labels,
        }, indent=2, default=str))
        print(f"  wrote {out}")


if __name__ == "__main__":
    main()
