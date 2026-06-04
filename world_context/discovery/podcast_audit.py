"""
Audit + tier the podcast pool.

Produces a per-source scorecard with quality signals — median body length,
transcript-source fraction, item recency, daily-publish rate, cluster, and a
tier classification (T1 high-signal / T2 baseline / T3 noise).

The tier drives downstream priorities: T1 gets paid Whisper budget + first-pass
insight extraction; T2 stays as RSS show notes only; T3 deprioritized
entirely from insight extraction.

Run:
  python -m world_context.discovery.podcast_audit             # print top/bottom
  python -m world_context.discovery.podcast_audit --csv data/eval/podcast_tiers.csv
  python -m world_context.discovery.podcast_audit --apply     # write tier into ingest_config
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from pathlib import Path

from .. import storage


# Hand-curated allowlist of high-signal podcasts by name substring (case-insensitive).
# Anything matching here gets pulled up to T1 regardless of stats. Captures shows we
# care about even if they publish infrequently.
T1_NAME_ALLOWLIST = [
    # AI / ML primary + interview
    "dwarkesh", "lex fridman", "no priors", "latent space", "cognitive revolution",
    "machine learning street talk", "training data",  # Sequoia Training Data
    "ai + a16z", "the gradient", "interconnects", "mlst",
    "hard fork", "decoder with nilay", "this week in startups",
    # Markets / VC / Tech-business
    "acquired", "stratechery", "sharp tech", "all-in", "bg2",
    "invest like the best", "patrick o'shaughnessy", "the logan bartlett",
    "20vc", "the twenty minute vc", "founders fund", "cheeky pint",
    "grit capital", "odd lots", "forward guidance", "bankless",
    "the colin and samir show", "this week in tech (audio)",
    # Defense / policy / intel
    "war on the rocks", "net assessment", "lawfare", "chinatalk",
    "the foreign affairs interview", "rand inquiry", "horns of a dilemma",
    "geopolitics decanted", "the russia contingency", "the eurofile",
    "the ezra klein show", "plain english with derek thompson",
    "the daily", "the gist",
    # Biotech / health / longevity
    "endpoints news", "mendelspod", "in the pipeline", "biotech 2050",
    "the peter attia drive", "huberman lab", "the drive with peter attia",
    "found my fitness",
    # Science / hard science
    "sean carroll", "mindscape", "the joe walker podcast", "conversations with tyler",
    "econtalk", "the curious task",
    # Engineering / software
    "software engineering daily", "changelog", "go time", "syntax",
    "the stack overflow podcast", "the changelog", "the cloudcast",
    # Reporting / longform
    "search engine", "this american life", "radiolab", "99% invisible",
    "the rest is politics", "the rest is history", "revisionist history",
    "freakonomics radio",
]


# Hand-curated denylist: high-volume daily news/talk-radio/horoscope/affirmation
# noise that drowns insight extraction. Matched on name substring.
T3_NAME_DENYLIST = [
    # Daily political talk radio (high volume, low signal-per-episode for our pool)
    "clay travis", "buck sexton", "glenn beck", "charlie kirk", "jesse kelly",
    "bill o'reilly", "bannon", "war room", "dan bongino", "the dan bongino",
    "meidastouch", "the meidastouch", "rachel maddow", "ben shapiro",
    "the ben shapiro", "sean hannity", "mark levin",
    # Daily horoscope / affirmation / motivation
    "daily horoscope", "daily motivat", "daily affirmation", "daily stoic",
    "today's horoscope", "morning motivation", "positivity", "good morning",
    # Crime/true-crime daily output (volume)
    "crime junkie", "crime stories", "morbid", "true crime", "national park after",
    # Sports daily
    "locked on", "espn daily", "the rich eisen", "pat mcafee",
    # Local news
    "wral", "fox news rundown",
    # Per-day religious sermons
    "joel osteen", "whoa that's good", "live free with josh",
    # ASMR / sleep / kids audio
    "asmr", "sleep with me", "calm", "stories for kids", "kids story",
    # Audiobook chapter pods
    "vintage sci-fi", "lost sci-fi", "audiobook",
]


# Clusters considered "primary" for stream-diversity scoring. Bonus on quality.
PRIMARY_CLUSTERS = {
    "ai_ml", "markets_macro", "geopolitics", "hard_science", "software_eng",
    "health_longevity", "niche_professional",
}


@dataclass
class PodcastStats:
    source_id: str
    display_name: str
    cluster: str | None
    n_episodes: int
    n_recent_30d: int
    n_recent_7d: int
    publish_rate_per_day_30d: float
    median_body: int
    p90_body: int
    max_body: int
    pct_body_over_5k: float       # % of episodes with body >= 5000 chars (real depth)
    pct_body_over_20k: float
    pct_transcripts: float        # % via direct/whisper/yt_transcript
    last_pub: datetime | None
    iTunes_genre: str | None = None
    discovery_strategy: str | None = None
    tier: str = "T2"
    tier_reason: str = ""
    quality_score: float = 0.0


def _name_in(name: str, terms: list[str]) -> str | None:
    n = (name or "").lower()
    for term in terms:
        if term in n:
            return term
    return None


def collect_stats() -> list[PodcastStats]:
    with storage.connect(read_only=True) as con:
        rows = con.execute(
            """
            SELECT
              s.source_id,
              COALESCE(s.display_name, s.source_id) AS display_name,
              s.topical_cluster,
              s.discovery_path,
              s.ingest_config,
              COUNT(i.item_id) AS n_episodes,
              SUM(CASE WHEN i.published_at > now() - INTERVAL 30 DAY THEN 1 ELSE 0 END) AS n_30d,
              SUM(CASE WHEN i.published_at > now() - INTERVAL 7 DAY THEN 1 ELSE 0 END) AS n_7d,
              MEDIAN(LENGTH(i.body))::INT AS med_body,
              QUANTILE_CONT(LENGTH(i.body), 0.9)::INT AS p90_body,
              MAX(LENGTH(i.body)) AS max_body,
              SUM(CASE WHEN LENGTH(i.body) >= 5000 THEN 1 ELSE 0 END) AS over_5k,
              SUM(CASE WHEN LENGTH(i.body) >= 20000 THEN 1 ELSE 0 END) AS over_20k,
              SUM(CASE WHEN json_extract_string(i.provenance, '$.adapter')
                  IN ('podcast_direct', 'podcast_whisper_local', 'podcast_html',
                      'youtube_transcript', 'yt_transcript') THEN 1 ELSE 0 END) AS n_transcripts,
              MAX(i.published_at) AS last_pub
            FROM sources s
            LEFT JOIN items i ON i.source_id = s.source_id AND i.item_type = 'episode_note'
            WHERE s.platform = 'podcast'
            GROUP BY s.source_id, s.display_name, s.topical_cluster, s.discovery_path, s.ingest_config
            """
        ).fetchall()

    out: list[PodcastStats] = []
    for r in rows:
        n_ep = int(r[5] or 0)
        n_30d = int(r[6] or 0)
        rate_30d = n_30d / 30.0
        cluster = r[2]
        try:
            disc = json.loads(r[3]) if r[3] else {}
        except Exception:
            disc = {}
        strat = disc.get("strategy") if isinstance(disc, dict) else None
        out.append(PodcastStats(
            source_id=r[0],
            display_name=r[1] or r[0],
            cluster=cluster,
            n_episodes=n_ep,
            n_recent_30d=n_30d,
            n_recent_7d=int(r[7] or 0),
            publish_rate_per_day_30d=rate_30d,
            median_body=int(r[8] or 0),
            p90_body=int(r[9] or 0),
            max_body=int(r[10] or 0),
            pct_body_over_5k=(int(r[11] or 0) / n_ep * 100) if n_ep else 0.0,
            pct_body_over_20k=(int(r[12] or 0) / n_ep * 100) if n_ep else 0.0,
            pct_transcripts=(int(r[13] or 0) / n_ep * 100) if n_ep else 0.0,
            last_pub=r[14],
            discovery_strategy=strat,
        ))
    return out


def assign_tier(s: PodcastStats) -> tuple[str, str, float]:
    """Decide T1/T2/T3. Returns (tier, reason, quality_score 0-1)."""
    name = s.display_name or ""

    # Hard allowlist beats everything
    hit = _name_in(name, T1_NAME_ALLOWLIST)
    if hit:
        return "T1", f"allowlist:{hit}", 1.0

    # Hard denylist beats stats
    hit = _name_in(name, T3_NAME_DENYLIST)
    if hit:
        return "T3", f"denylist:{hit}", 0.0

    # Quality score components (each 0-1)
    body_score = min(s.median_body / 3000.0, 1.0)            # ≥3000 chars median = full credit
    depth_score = min(s.pct_body_over_5k / 50.0, 1.0)        # ≥50% of eps over 5k = full credit
    transcript_score = min(s.pct_transcripts / 30.0, 1.0)    # ≥30% transcripts = full credit
    cluster_bonus = 1.0 if s.cluster in PRIMARY_CLUSTERS else 0.5 if s.cluster else 0.2

    # Volume penalty: punishes sources publishing >3 episodes/day (talk-radio territory)
    vol_penalty = 1.0
    if s.publish_rate_per_day_30d > 3.0:
        vol_penalty = 0.3
    elif s.publish_rate_per_day_30d > 1.5:
        vol_penalty = 0.7

    quality = (
        0.35 * body_score +
        0.25 * depth_score +
        0.15 * transcript_score +
        0.25 * cluster_bonus
    ) * vol_penalty

    # Tier thresholds
    if quality >= 0.65:
        tier = "T1"
        reason = f"score={quality:.2f} (body={s.median_body},depth={s.pct_body_over_5k:.0f}%)"
    elif quality >= 0.30:
        tier = "T2"
        reason = f"score={quality:.2f}"
    else:
        tier = "T3"
        reason = f"score={quality:.2f} (low-signal)"

    # Stats-based deny: zero recent activity = T3 even if name matches partial
    if s.n_recent_30d == 0 and s.n_episodes > 0:
        tier = "T3"
        reason = "no items in last 30d"
    elif s.n_episodes == 0:
        tier = "T3"
        reason = "no items ever"

    return tier, reason, round(quality, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", help="Write full scorecard to CSV")
    ap.add_argument("--apply", action="store_true", help="Write tier into sources.ingest_config")
    ap.add_argument("--top", type=int, default=30, help="Show top N T1 podcasts")
    ap.add_argument("--bottom", type=int, default=20, help="Show bottom T3 podcasts (highest volume)")
    args = ap.parse_args()

    print("Collecting stats…", flush=True)
    stats = collect_stats()
    print(f"  {len(stats)} podcast sources")

    for s in stats:
        s.tier, s.tier_reason, s.quality_score = assign_tier(s)

    by_tier = {"T1": 0, "T2": 0, "T3": 0}
    for s in stats:
        by_tier[s.tier] += 1
    print()
    print("=== TIER DISTRIBUTION ===")
    for t in ("T1", "T2", "T3"):
        print(f"  {t}: {by_tier[t]:>5} sources")

    # Items in each tier
    items_by_tier = {"T1": 0, "T2": 0, "T3": 0}
    for s in stats:
        items_by_tier[s.tier] += s.n_episodes
    print()
    print("=== ITEM SHARE BY TIER ===")
    total = sum(items_by_tier.values())
    for t in ("T1", "T2", "T3"):
        pct = items_by_tier[t] / total * 100 if total else 0
        print(f"  {t}: {items_by_tier[t]:>7,} items  ({pct:5.1f}%)")

    print()
    print("=== TOP T1 PODCASTS BY QUALITY × VOLUME ===")
    t1 = [s for s in stats if s.tier == "T1"]
    t1.sort(key=lambda x: (x.quality_score, x.n_episodes), reverse=True)
    for s in t1[: args.top]:
        print(f"  q={s.quality_score:.2f} | {s.display_name[:55]:<55} | "
              f"n={s.n_episodes:>5} | med_body={s.median_body:>5} | "
              f"depth={s.pct_body_over_5k:4.0f}% | transcripts={s.pct_transcripts:4.0f}% | "
              f"cluster={s.cluster or '-'}")

    print()
    print("=== T3 NOISE — TOP HIGH-VOLUME ===")
    t3 = [s for s in stats if s.tier == "T3" and s.n_episodes > 100]
    t3.sort(key=lambda x: x.n_episodes, reverse=True)
    for s in t3[: args.bottom]:
        print(f"  {s.display_name[:55]:<55} | n={s.n_episodes:>5} | "
              f"rate={s.publish_rate_per_day_30d:.1f}/d | reason={s.tier_reason}")

    print()
    print("=== T1 ALLOWLIST MISSING (declared in T1_NAME_ALLOWLIST but not in pool) ===")
    pool_lower = " ".join((s.display_name or "").lower() for s in stats)
    missing = []
    for term in T1_NAME_ALLOWLIST:
        if term not in pool_lower:
            missing.append(term)
    for term in missing:
        print(f"  • {term}")

    if args.csv:
        outpath = Path(args.csv)
        outpath.parent.mkdir(parents=True, exist_ok=True)
        with outpath.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow([
                "source_id", "display_name", "tier", "quality_score", "tier_reason",
                "cluster", "n_episodes", "n_recent_30d", "publish_rate_30d",
                "median_body", "p90_body", "pct_body_over_5k", "pct_body_over_20k",
                "pct_transcripts", "last_pub", "discovery_strategy",
            ])
            for s in sorted(stats, key=lambda x: (x.tier, -x.quality_score, -x.n_episodes)):
                w.writerow([
                    s.source_id, s.display_name, s.tier, s.quality_score, s.tier_reason,
                    s.cluster or "", s.n_episodes, s.n_recent_30d,
                    f"{s.publish_rate_per_day_30d:.2f}",
                    s.median_body, s.p90_body,
                    f"{s.pct_body_over_5k:.1f}", f"{s.pct_body_over_20k:.1f}",
                    f"{s.pct_transcripts:.1f}",
                    s.last_pub.isoformat() if s.last_pub else "",
                    s.discovery_strategy or "",
                ])
        print(f"\n  wrote {outpath}")

    if args.apply:
        # Write tier into sources.ingest_config[\"tier\"] (preserve other config)
        from .. import storage as st
        n_updated = 0
        with st.connect() as con:
            for s in stats:
                row = con.execute(
                    "SELECT ingest_config FROM sources WHERE source_id=?", [s.source_id]
                ).fetchone()
                cfg = {}
                if row and row[0]:
                    try:
                        cfg = json.loads(row[0])
                        if not isinstance(cfg, dict):
                            cfg = {}
                    except Exception:
                        cfg = {}
                cfg["tier"] = s.tier
                cfg["quality_score"] = s.quality_score
                cfg["tier_reason"] = s.tier_reason
                con.execute(
                    "UPDATE sources SET ingest_config=? WHERE source_id=?",
                    [json.dumps(cfg), s.source_id],
                )
                n_updated += 1
            con.commit()
        print(f"\n  applied tier to {n_updated} sources (ingest_config.tier)")


if __name__ == "__main__":
    main()
