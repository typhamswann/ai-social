"""
Build source_dist.json for every persona using Approach C:

  affinity (cosine) ranking against source centroids
    + power-law shape (2 anchors / 8 regulars / 12 tail)
    + common news floor (HN — slimmed — + NYT + BBC + WaPo)
    + mainstream floor (Substack/RSS/podcast/etc. that surface less than HN)
    + broadcast Twitter floor (top principals/brands/journalists by score)
    + 1 outside-affinity serendipity source per persona

Stream-eligibility = broadcast-shape platforms + source_role='broadcast'
Twitter accounts (the 168 promoted via discover_broadcast_twitter).

Idempotent. Writes personas/<id>/source_dist.json (backing up the
prior version to source_dist.json.pre_layer2 once).

Run:
  python -m scripts.build_source_dists
  python -m scripts.build_source_dists --dry-run  # preview only
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter
from pathlib import Path

import numpy as np

from world_context import storage


# Stream-eligible platforms = exactly the platforms that get fresh items in
# scripts/discovery_daily.sh. Anything not refreshed daily is excluded so personas
# don't see stale content.
#
# Daily-refreshed (per discovery_daily.sh):
#   rss, substack, web, yc, hf_papers, github, podcast, polymarket, kalshi, news.
# Plus twitter (broadcast role only) — handled via the source_role='broadcast' OR
# clause in load_eligible_sources_with_centroids().
#
# Notably EXCLUDED (despite having items in the DB):
#   hn:* feeds   — only refreshed via URL-follower into web sources, not by name
#   bluesky      — no daily ingest
#   mastodon     — no daily ingest
#   stackexchange, arxiv, reddit, lesswrong, eaforum, devto, youtube,
#   manifold, vc_co — no daily ingest
BROADCAST_PLATFORMS = (
    "rss", "substack", "podcast", "github", "yc", "vc_portfolio",
    "news", "hf_papers", "web", "polymarket", "kalshi",
)

# Common news floor — picked from the daily-refreshed set. NYT/BBC/WaPo
# are anchor mainstream feeds present in every persona's stream so all
# personas see the day's headline news regardless of affinity.
COMMON_FLOOR_SOURCE_IDS = [
    "rss:rss.nytimes.com/nyt_homepage",
    "rss:feeds.bbci.co.uk/news/rss.xml",
    "rss:feeds.washingtonpost.com/rss/world",
]


# Mainstream floor — surfaces the Frame-B-eligible long-tail that
# personas' affinity ranking otherwise misses. Restricted to daily-refreshed
# platforms so items are fresh. Picks HIGH-VELOCITY sources so each persona
# has fresh items to react to daily.
MAINSTREAM_FLOOR_QUERY = """
    SELECT source_id FROM sources
    WHERE platform IN ('substack', 'rss', 'podcast', 'github', 'yc',
                        'vc_portfolio', 'news', 'hf_papers', 'web')
      AND status = 'active'
      AND source_id IN (
          SELECT source_id FROM items
          WHERE captured_at >= NOW() - INTERVAL 7 DAY
          GROUP BY 1 HAVING COUNT(*) >= 3
      )
    ORDER BY (
        SELECT COUNT(*) FROM items WHERE source_id = sources.source_id
          AND captured_at >= NOW() - INTERVAL 7 DAY
    ) DESC
    LIMIT 80
"""

# Broadcast Twitter floor — every persona gets a sample of broadcast
# Twitter principals/brands/journalists in their stream. Frame-B QT
# of these (sama, OpenAI, dwarkesh_sp, etc.) is the modal "tweet with
# source included" form on real Twitter.
BROADCAST_TWITTER_FLOOR_QUERY = """
    SELECT source_id FROM sources
    WHERE source_role = 'broadcast' AND platform = 'twitter'
      AND status = 'active'
    ORDER BY COALESCE(discovery_score, 0) DESC
    LIMIT 60
"""

MAINSTREAM_FLOOR_WEIGHT = 1.5
BROADCAST_TWITTER_FLOOR_WEIGHT = 2.0
N_MAINSTREAM_FLOOR_PER_PERSONA = 8     # ~8 mainstream sources sampled per persona
N_BROADCAST_TWITTER_PER_PERSONA = 6    # ~6 broadcast Twitter sources per persona


def load_eligible_sources_with_centroids(con, *, min_items_14d: int = 3,
                                          max_items_per_source: int = 50):
    """Compute one centroid embedding per stream-eligible alive source.

    Eligibility:
      - Platform IN BROADCAST_PLATFORMS (RSS, HN, Substack, podcast, etc.), OR
      - source_role = 'broadcast' (Twitter accounts promoted via the
        broadcast-twitter discovery pipeline — principals, brands, aggregators,
        journalists, anons). These are stream-eligible regardless of platform
        because they were specifically vetted as broadcast-shape; persona-side
        self-cleanup still strips a persona's own handle from their stream.
    """
    placeholders = ",".join(["?"] * len(BROADCAST_PLATFORMS))
    rows = con.execute(f"""
        SELECT s.source_id, s.platform, s.display_name, s.topical_cluster,
               COUNT(i.item_id) AS n_recent
        FROM sources s
        LEFT JOIN items i ON s.source_id = i.source_id
          AND i.captured_at >= NOW() - INTERVAL 14 DAY
        WHERE (s.platform IN ({placeholders}) OR s.source_role = 'broadcast')
          AND s.status='active'
        GROUP BY s.source_id, s.platform, s.display_name, s.topical_cluster
        HAVING COUNT(i.item_id) >= ?
    """, list(BROADCAST_PLATFORMS) + [min_items_14d]).fetchall()

    sources = [{"source_id": r[0], "platform": r[1], "display_name": r[2],
                "topical_cluster": r[3], "n_recent": r[4]} for r in rows]
    if not sources:
        return [], np.zeros((0, 1024), dtype=np.float32)

    # Bulk-fetch the most recent N embeddings per source in a single query
    # using a window function. Replaces 6,000+ point queries with one scan.
    src_ids = [s["source_id"] for s in sources]
    src_placeholders = ",".join(["?"] * len(src_ids))
    print(f"  bulk-fetching ≤{max_items_per_source} embeddings each for "
          f"{len(src_ids)} sources…", flush=True)
    rows = con.execute(f"""
        WITH ranked AS (
            SELECT i.source_id, e.embedding,
                   ROW_NUMBER() OVER (PARTITION BY i.source_id
                                      ORDER BY i.captured_at DESC) AS rn
            FROM item_embeddings e
            JOIN items i ON e.item_id = i.item_id
            WHERE i.source_id IN ({src_placeholders})
        )
        SELECT source_id, embedding FROM ranked WHERE rn <= ?
    """, src_ids + [max_items_per_source]).fetchall()
    print(f"  {len(rows):,} embeddings loaded", flush=True)

    by_src: dict[str, list] = {}
    for sid, emb in rows:
        by_src.setdefault(sid, []).append(emb)

    keep = []
    centroids = []
    for s in sources:
        embs = by_src.get(s["source_id"])
        if not embs:
            continue
        vecs = np.array(embs, dtype=np.float32)
        c = vecs.mean(axis=0)
        c /= max(np.linalg.norm(c), 1e-9)
        centroids.append(c)
        keep.append(s)

    return keep, np.stack(centroids)


def load_floor_candidates(con) -> tuple[list[str], list[str]]:
    """Resolve mainstream + broadcast-Twitter floor candidate source_ids.

    Each persona is later seeded with a SAMPLE from these pools so that
    the network as a whole has variety (not every persona pulls the same
    8 mainstream + 6 broadcast Twitter sources).
    """
    mainstream = [r[0] for r in con.execute(MAINSTREAM_FLOOR_QUERY).fetchall()]
    twitter = [r[0] for r in con.execute(BROADCAST_TWITTER_FLOOR_QUERY).fetchall()]
    return mainstream, twitter


def build_one_source_dist(persona_emb: np.ndarray, sources, centroids,
                           by_id: dict, rng: random.Random,
                           *, n_anchor: int = 2, n_regular: int = 8,
                           n_tail: int = 12,
                           anchor_w: float = 8.0, regular_w: float = 2.0,
                           tail_w: float = 0.5,
                           floor_w: float = 1.0,
                           serendipity_w: float = 0.3,
                           mainstream_floor: list[str] | None = None,
                           broadcast_twitter_floor: list[str] | None = None,
                           ) -> dict[str, float]:
    """Approach C — power-law + common floor + serendipity + mainstream/broadcast-twitter floors."""
    p = persona_emb / max(np.linalg.norm(persona_emb), 1e-9)
    aff = centroids @ p
    ranked = np.argsort(-aff)

    out: dict[str, float] = {}

    # 2 anchors — top-2 deterministic
    for i in ranked[:n_anchor]:
        out[sources[int(i)]["source_id"]] = anchor_w

    # 8 regulars — random sample from positions 2..21
    pool_reg = [int(i) for i in ranked[n_anchor:n_anchor + 20]
                if sources[int(i)]["source_id"] not in out]
    for i in rng.sample(pool_reg, min(n_regular, len(pool_reg))):
        out[sources[i]["source_id"]] = regular_w

    # 12 tail — random sample from positions 22..121
    pool_tail = [int(i) for i in ranked[n_anchor + 20:n_anchor + 20 + 100]
                 if sources[int(i)]["source_id"] not in out]
    for i in rng.sample(pool_tail, min(n_tail, len(pool_tail))):
        out[sources[i]["source_id"]] = tail_w

    # Common news floor (only for sources that exist + are alive)
    for sid in COMMON_FLOOR_SOURCE_IDS:
        if sid in by_id:
            out[sid] = max(out.get(sid, 0.0), floor_w)

    # Mainstream floor — sample N high-velocity Frame-B-eligible sources
    # (Substack, RSS, podcasts, news, github, hf_papers, etc.). Only seed
    # ones that exist in by_id (i.e. have centroids → are stream-eligible).
    if mainstream_floor:
        avail = [sid for sid in mainstream_floor if sid in by_id]
        for sid in rng.sample(avail, min(N_MAINSTREAM_FLOOR_PER_PERSONA, len(avail))):
            out[sid] = max(out.get(sid, 0.0), MAINSTREAM_FLOOR_WEIGHT)

    # Broadcast Twitter floor — sample N broadcast-promoted Twitter
    # principals/brands/journalists. These are ALSO Frame-B-eligible
    # because sources_linkability promoted broadcast Twitter to
    # tweet_role='mainstream' so they render as embed cards.
    if broadcast_twitter_floor:
        avail = [sid for sid in broadcast_twitter_floor if sid in by_id]
        for sid in rng.sample(avail, min(N_BROADCAST_TWITTER_PER_PERSONA, len(avail))):
            out[sid] = max(out.get(sid, 0.0), BROADCAST_TWITTER_FLOOR_WEIGHT)

    # Serendipity: 1 random source from beyond top-100
    bottom_pool = [int(i) for i in ranked[100:300]]  # bound to keep something stream-eligible
    if bottom_pool:
        i = int(rng.choice(bottom_pool))
        sid = sources[i]["source_id"]
        if sid not in out:
            out[sid] = serendipity_w

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true",
                    help="Don't write; just summarize what would be written")
    ap.add_argument("--limit", type=int, default=None,
                    help="Process only N personas (for testing)")
    args = ap.parse_args()

    print("Loading eligible sources + centroids…", flush=True)
    with storage.connect(read_only=True) as con:
        sources, centroids = load_eligible_sources_with_centroids(con)
        mainstream_floor, broadcast_twitter_floor = load_floor_candidates(con)
    by_id = {s["source_id"]: s for s in sources}
    print(f"  {len(sources):,} stream-eligible sources with centroids", flush=True)
    print(f"  mainstream floor candidates: {len(mainstream_floor):,} "
          f"(sampling {N_MAINSTREAM_FLOOR_PER_PERSONA} per persona)", flush=True)
    print(f"  broadcast-twitter floor candidates: {len(broadcast_twitter_floor):,} "
          f"(sampling {N_BROADCAST_TWITTER_PER_PERSONA} per persona)", flush=True)

    # Honor PERSONA_DIR env var so this script can target a non-default pool
    # (e.g. personas_twitter/).
    import os
    persona_root = Path(os.environ.get("PERSONA_DIR", "personas"))
    persona_dirs = sorted(d for d in persona_root.iterdir()
                          if d.is_dir() and d.name.startswith("p_"))
    if args.limit:
        persona_dirs = persona_dirs[:args.limit]
    print(f"  processing {len(persona_dirs):,} personas", flush=True)

    n_with_emb = 0; n_no_emb = 0
    n_written = 0; n_dry = 0
    plat_share_total: Counter = Counter()
    n_sources_per_persona = []

    for pdir in persona_dirs:
        emb_path = pdir / "persona_embedding.json"
        if not emb_path.exists():
            n_no_emb += 1
            continue
        n_with_emb += 1
        try:
            emb = np.array(json.loads(emb_path.read_text()), dtype=np.float32)
        except Exception:
            n_no_emb += 1
            continue

        rng = random.Random(int.from_bytes(pdir.name.encode(), "big") & 0xFFFFFFFF)
        sd = build_one_source_dist(emb, sources, centroids, by_id, rng,
                                   mainstream_floor=mainstream_floor,
                                   broadcast_twitter_floor=broadcast_twitter_floor)
        n_sources_per_persona.append(len(sd))

        # Tally platform share for the network-level summary
        total = sum(sd.values()) or 1
        for sid, w in sd.items():
            s = by_id.get(sid, {})
            plat_share_total[s.get("platform", "?")] += w / total

        if args.dry_run:
            n_dry += 1
            if n_dry <= 3:
                print(f"\n  [dry-run sample {n_dry}] {pdir.name} ({len(sd)} sources):")
                for sid, w in sorted(sd.items(), key=lambda kv: -kv[1])[:6]:
                    s = by_id.get(sid, {})
                    print(f"    {w:>5.1f}  {s.get('platform','?')+':'+(s.get('display_name','') or sid)}")
        else:
            sd_path = pdir / "source_dist.json"
            backup = pdir / "source_dist.json.pre_layer2"
            if sd_path.exists() and not backup.exists():
                shutil.copy(sd_path, backup)
            sd_path.write_text(json.dumps(sd, indent=2))
            n_written += 1

    print(f"\nDone.")
    print(f"  personas with embedding: {n_with_emb:,}")
    print(f"  personas without embedding (skipped): {n_no_emb:,}")
    if args.dry_run:
        print(f"  would write: {n_dry:,}")
    else:
        print(f"  wrote: {n_written:,}")
    if n_sources_per_persona:
        print(f"  sources per persona: "
              f"min={min(n_sources_per_persona)}, "
              f"median={sorted(n_sources_per_persona)[len(n_sources_per_persona)//2]}, "
              f"max={max(n_sources_per_persona)}")
    print(f"\n  network-level platform share (avg across personas):")
    for plat, share in plat_share_total.most_common():
        avg = 100 * share / max(n_with_emb, 1)
        print(f"    {plat:18s} {avg:.1f}%")


if __name__ == "__main__":
    main()
