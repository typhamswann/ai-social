"""
Backfill persona topic_dist from sim_index + items.topic_tags.

Why this exists: 4,986 of 6,006 personas have empty topic_dist.json. The
generate.py chain (items.cluster_ids → candidate_authors.topic_distribution
→ topic_dist.json) only fired correctly for personas built on items that
had cluster_ids populated at generation time — which is roughly the
2026-04-25-and-earlier window when cluster.py last ran globally. Personas
built since then have empty topic_dist, which means the topic_affinity
term in stream-build returns the 0.05 noise floor for every item.

This is a SIDE-CHANNEL backfill that uses the persona similarity index as
a topic-fingerprint signal:

  1. For each persona, read data/sim_index/<date>/<pid>.json (top-K most
     similar items by cosine to the persona embedding)
  2. For each item, look up cluster_ids in items.topic_tags
  3. Aggregate cluster_ids weighted by similarity → topic_dist
  4. Write personas/<pid>/topic_dist.json

This depends on cluster_ids being populated on items in the sim_index window.
Run scripts/cluster_recent_items.py first to ensure this.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parent.parent


def load_sim_index(persona_id: str, date: str) -> list[dict]:
    p = ROOT / f"data/sim_index/{date}/{persona_id}.json"
    if not p.exists():
        return []
    return json.loads(p.read_text()).get("items", [])


def cluster_ids_for_items(con, item_ids: list[str]) -> dict[str, list[int]]:
    """Returns item_id -> [cluster_id]. Items with no clusters omitted."""
    if not item_ids:
        return {}
    out: dict[str, list[int]] = {}
    # Batch the query in chunks of 1000
    for batch in (item_ids[i:i+1000] for i in range(0, len(item_ids), 1000)):
        ph = ",".join(["?"] * len(batch))
        rows = con.execute(
            f"SELECT item_id, topic_tags FROM items WHERE item_id IN ({ph})",
            batch,
        ).fetchall()
        for iid, tt in rows:
            if not tt:
                continue
            try:
                tags = json.loads(tt)
                cids = tags.get("cluster_ids", [])
                if cids:
                    out[iid] = [int(c) for c in cids]
            except Exception:
                continue
    return out


def derive_topic_dist(persona_id: str, date: str, con,
                       top_k: int = 300, min_similarity: float = 0.30):
    """Return (dist, n_with_cluster, n_kept) where dist={cluster_id: weighted_count}."""
    sim_items = load_sim_index(persona_id, date)
    if not sim_items:
        return None
    keep = [(s["item_id"], float(s.get("similarity", 0.0)))
            for s in sim_items[:top_k]
            if s.get("similarity", 0.0) >= min_similarity]
    if not keep:
        return None
    item_ids = [k[0] for k in keep]
    clusters_by_id = cluster_ids_for_items(con, item_ids)

    dist: Counter[int] = Counter()
    n_with_cluster = 0
    for iid, sim in keep:
        cids = clusters_by_id.get(iid, [])
        if not cids:
            continue
        n_with_cluster += 1
        weight_per = sim / len(cids)
        for cid in cids:
            dist[cid] += weight_per
    return dict(dist), n_with_cluster, len(keep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default="2026-05-07",
                    help="sim_date (used to read data/sim_index/<date>/)")
    ap.add_argument("--top-k", type=int, default=300)
    ap.add_argument("--min-similarity", type=float, default=0.30)
    ap.add_argument("--personas", nargs="*", default=None,
                    help="optional: list of persona_ids; default = all w/ sim_index for date")
    ap.add_argument("--dry-run", action="store_true",
                    help="don't write topic_dist.json; just report stats")
    args = ap.parse_args()

    sim_dir = ROOT / f"data/sim_index/{args.date}"
    if not sim_dir.exists():
        print(f"sim_index dir missing: {sim_dir}")
        return

    if args.personas:
        pids = list(args.personas)
    else:
        pids = [p.stem for p in sorted(sim_dir.glob("p_*.json"))]
    print(f"backfilling topic_dist for {len(pids)} personas (date={args.date})")

    con = duckdb.connect(str(ROOT / "data/world_context.duckdb"), read_only=True)
    written = 0
    empty = 0
    cluster_hit_counts = []
    for pid in pids:
        result = derive_topic_dist(pid, args.date, con,
                                    top_k=args.top_k,
                                    min_similarity=args.min_similarity)
        if not result:
            continue
        dist, n_with, n_keep = result
        cluster_hit_counts.append((pid, n_with, n_keep))
        if not dist:
            empty += 1
            continue
        if not args.dry_run:
            out_path = ROOT / f"personas/{pid}/topic_dist.json"
            out_path.write_text(json.dumps({str(k): float(v) for k, v in dist.items()},
                                            indent=2))
            written += 1

    print(f"\nresults:")
    print(f"  personas with non-empty topic_dist: {sum(1 for _,n,_ in cluster_hit_counts if n>0)}")
    print(f"  total processed: {len(cluster_hit_counts)}")
    print(f"  written: {written}  (empty: {empty})")

    # Distribution of cluster hits per persona (debug)
    if cluster_hit_counts:
        n_with_pcts = [n_with/n_keep for _, n_with, n_keep in cluster_hit_counts if n_keep > 0]
        if n_with_pcts:
            avg = sum(n_with_pcts)/len(n_with_pcts)
            print(f"  avg cluster-hit rate per persona: {avg*100:.1f}% of sim_index items had cluster_ids")
            top5 = sorted(cluster_hit_counts, key=lambda x: -x[1])[:5]
            print(f"  top-5 personas by # clustered items in sim_index:")
            for pid, n_with, n_keep in top5:
                print(f"    {pid}: {n_with}/{n_keep}")


if __name__ == "__main__":
    main()
