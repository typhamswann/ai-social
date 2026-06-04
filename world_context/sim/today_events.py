"""
Today events — daily "what's hot this week" rollup per cluster.

A persona writing a take should know what conversation it's joining. The
single-trigger context window currently leaves them blind: they see ONE
item, not "the week's top 3 stories on this topic." This module produces
that rollup once a day.

Output shape (per cluster):

  cluster_id, label, n_items_24h, top_headlines: [
    {item_id, source_id, title, url, published_at, engagement_score}
  ]

Storage: DuckDB table `today_events` keyed by (sim_date, topic_cluster).
Retrieval: get_today_events(cluster_ids) returns rolled-up headlines.

Refreshed daily by scripts/build_today_events.py. The build is idempotent
per (date, cluster) — re-running the same date overwrites.
"""

from __future__ import annotations

import html
import json
import math
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from .. import storage


_HTML_TAG_RE = re.compile(r"<[a-zA-Z/][^>]*>")


def _clean_title(title: str | None) -> str:
    if not title:
        return ""
    s = _HTML_TAG_RE.sub(" ", title)
    s = html.unescape(s)
    return re.sub(r"\s+", " ", s).strip()


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS today_events (
    rollup_id        TEXT PRIMARY KEY,        -- '<sim_date>:<cluster_id>'
    sim_date         DATE NOT NULL,
    topic_cluster    INTEGER NOT NULL,
    cluster_label    TEXT,
    n_items_24h      INTEGER,
    n_items_72h      INTEGER,
    headlines_json   TEXT NOT NULL,            -- JSON list of headline dicts
    built_at         TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS today_events_date_idx ON today_events(sim_date);
CREATE INDEX IF NOT EXISTS today_events_cluster_idx ON today_events(topic_cluster);
"""


def init_schema() -> None:
    with storage.connect() as con:
        con.execute(SCHEMA_SQL)
        con.commit()


def _engagement_score(metrics_json: str | None) -> float:
    """log(1 + e) over the most-meaningful counter we can find. Mirrors
    streams/build.py so the ranking is consistent across the system."""
    if not metrics_json:
        return 0.0
    try:
        m = json.loads(metrics_json)
    except Exception:
        return 0.0
    e = (
        m.get("score") or m.get("favoriteCount") or m.get("likeCount")
        or m.get("upvotes") or m.get("favorites") or m.get("points")
        or m.get("retweetCount") or m.get("retweets")
        or m.get("num_comments") or m.get("descendants")
        or 0
    )
    try:
        return math.log1p(max(int(e), 0))
    except Exception:
        return 0.0


# ── Build ────────────────────────────────────────────────────────────────────

def build_for_date(sim_date: datetime | None = None, *,
                    headlines_per_cluster: int = 3,
                    min_items_24h: int = 5) -> dict:
    """Build today_events for a given sim_date (defaults to now-UTC).

    For each topic cluster with ≥min_items_24h items captured in the last
    24 hours, take the top-N headlines by engagement_score × recency.
    """
    init_schema()
    now = sim_date or datetime.now(timezone.utc)
    date_str = now.strftime("%Y-%m-%d")

    cutoff_24h = (now - timedelta(hours=24)).replace(tzinfo=None)
    cutoff_72h = (now - timedelta(hours=72)).replace(tzinfo=None)

    n_clusters_built = 0
    n_clusters_skipped = 0
    n_headlines_total = 0

    with storage.connect() as con:
        # Pull recent items with cluster tags.
        rows = con.execute(
            """SELECT i.item_id, i.source_id, i.title, i.url, i.body,
                       i.published_at, i.captured_at, i.metrics, i.topic_tags
               FROM items i
               WHERE i.captured_at >= ?
                 AND i.topic_tags LIKE '%cluster_ids%'
                 AND i.topic_tags NOT LIKE '%"cluster_ids":[]%'
               ORDER BY i.published_at DESC""",
            [cutoff_72h],
        ).fetchall()

        # Group by primary cluster
        by_cluster: dict[int, list[dict]] = {}
        labels_by_cluster: dict[int, str] = {}
        for r in rows:
            item_id, source_id, title, url, body, pub, cap, metrics, tags = r
            try:
                td = json.loads(tags or "{}")
                cluster_ids = [int(c) for c in td.get("cluster_ids", [])]
                labels = td.get("labels", []) or []
            except Exception:
                continue
            if not cluster_ids:
                continue
            primary = cluster_ids[0]
            if primary not in labels_by_cluster and labels:
                labels_by_cluster[primary] = labels[0]
            by_cluster.setdefault(primary, []).append({
                "item_id": item_id, "source_id": source_id,
                "title": title, "url": url,
                "body_snippet": (body or "")[:200],
                "published_at": pub, "captured_at": cap,
                "engagement_score": _engagement_score(metrics),
                "is_24h": cap is not None and cap >= cutoff_24h,
            })

        for cluster_id, items in by_cluster.items():
            n_24h = sum(1 for it in items if it["is_24h"])
            n_72h = len(items)
            if n_24h < min_items_24h:
                n_clusters_skipped += 1
                continue

            # Score: engagement × recency-decay (12h halflife). Title-only items
            # (RSS) tend to score lower because they have weaker engagement
            # signals — that's correct.
            for it in items:
                pub = it["published_at"]
                age_h = 24
                if pub is not None:
                    if hasattr(pub, "tzinfo") and pub.tzinfo is None:
                        pub = pub.replace(tzinfo=timezone.utc)
                    age_h = max(0.0, (now - pub).total_seconds() / 3600.0)
                rec = 0.5 ** (age_h / 12.0)
                it["score"] = it["engagement_score"] * (1 + rec)

            items.sort(key=lambda it: -it["score"])
            # Diversification: at most 1 headline per source AND dedup by
            # cleaned-title-prefix (avoids "Who's afraid of X" appearing twice
            # because two sources reposted the same essay).
            picked: list[dict] = []
            seen_sources: set[str] = set()
            seen_title_keys: set[str] = set()
            for it in items:
                src = it["source_id"]
                title_key = _clean_title(it["title"])[:60].lower()
                if src in seen_sources:
                    continue
                if title_key and title_key in seen_title_keys:
                    continue
                picked.append(it)
                seen_sources.add(src)
                if title_key:
                    seen_title_keys.add(title_key)
                if len(picked) >= headlines_per_cluster:
                    break

            headlines = []
            for it in picked:
                headlines.append({
                    "item_id": it["item_id"],
                    "source_id": it["source_id"],
                    "title": _clean_title(it["title"]),
                    "url": it["url"],
                    "published_at": it["published_at"].isoformat() if it["published_at"] else None,
                    "engagement": round(it["engagement_score"], 2),
                })

            rollup_id = f"{date_str}:{cluster_id}"
            con.execute(
                """INSERT INTO today_events(
                    rollup_id, sim_date, topic_cluster, cluster_label,
                    n_items_24h, n_items_72h, headlines_json, built_at
                   ) VALUES (?,?,?,?,?,?,?,now())
                   ON CONFLICT(rollup_id) DO UPDATE SET
                     n_items_24h = excluded.n_items_24h,
                     n_items_72h = excluded.n_items_72h,
                     headlines_json = excluded.headlines_json,
                     built_at = now()""",
                [rollup_id, date_str, cluster_id,
                 labels_by_cluster.get(cluster_id),
                 n_24h, n_72h, json.dumps(headlines)],
            )
            n_clusters_built += 1
            n_headlines_total += len(headlines)
        con.commit()

    return {
        "sim_date": date_str,
        "n_clusters_built": n_clusters_built,
        "n_clusters_skipped": n_clusters_skipped,
        "n_headlines_total": n_headlines_total,
    }


# ── Retrieval ────────────────────────────────────────────────────────────────

@dataclass
class TodayEventCluster:
    cluster_id: int
    label: str
    n_items_24h: int
    n_items_72h: int
    headlines: list[dict]


def get_today_events(
    cluster_ids: list[int], *,
    sim_date: datetime | None = None,
    fallback_days: int = 2,
) -> list[TodayEventCluster]:
    """Return rollups for the given clusters on the given date.

    If no rollup exists for sim_date, falls back to the most recent rollup
    within `fallback_days`. Empty list if nothing fresh.
    """
    if not cluster_ids:
        return []
    now = sim_date or datetime.now(timezone.utc)
    target_date = now.strftime("%Y-%m-%d")
    earliest = (now - timedelta(days=fallback_days)).strftime("%Y-%m-%d")

    placeholders = ",".join(["?"] * len(cluster_ids))
    with storage.connect(read_only=True) as con:
        rows = con.execute(
            f"""SELECT topic_cluster, cluster_label, n_items_24h, n_items_72h,
                       headlines_json, sim_date
                FROM today_events
                WHERE topic_cluster IN ({placeholders})
                  AND sim_date >= ?
                  AND sim_date <= ?
                ORDER BY sim_date DESC""",
            list(cluster_ids) + [earliest, target_date],
        ).fetchall()

    # Per cluster, pick the most recent rollup
    seen: set[int] = set()
    out: list[TodayEventCluster] = []
    for r in rows:
        cid = int(r[0])
        if cid in seen:
            continue
        try:
            headlines = json.loads(r[4]) if r[4] else []
        except Exception:
            headlines = []
        out.append(TodayEventCluster(
            cluster_id=cid, label=r[1] or f"cluster {cid}",
            n_items_24h=r[2] or 0, n_items_72h=r[3] or 0,
            headlines=headlines,
        ))
        seen.add(cid)
    return out


def render_today_events_block(rollups: list[TodayEventCluster]) -> str:
    """Format today_events rollups for prompt injection."""
    if not rollups:
        return ""
    parts = ["TODAY'S CONVERSATION — what your topic clusters have been doing",
             "in the last 24-72 hours, top headlines per cluster. This is the",
             "conversation you'd be joining if you posted now."]
    for r in rollups:
        parts.append(f"\n[{r.label} — {r.n_items_24h} items in last 24h]")
        for h in r.headlines:
            src = h.get("source_id", "")
            src_short = src.split(":", 1)[1] if ":" in src else src
            title = (h.get("title") or "")[:140]
            parts.append(f"  • {title}  ({src_short})")
    return "\n".join(parts)


def stats() -> dict:
    with storage.connect(read_only=True) as con:
        rows = con.execute(
            "SELECT sim_date, COUNT(*) AS n, SUM(n_items_24h) AS items "
            "FROM today_events GROUP BY 1 ORDER BY 1 DESC LIMIT 7"
        ).fetchall()
        n_total = con.execute("SELECT COUNT(*) FROM today_events").fetchone()[0]
    return {
        "n_total_rollups": n_total,
        "by_date": [(str(r[0]), r[1], r[2]) for r in rows],
    }
