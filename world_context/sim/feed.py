"""
Stage 5.2 — Per-persona platform feed composition.

Composition (master plan §8.1):
  50%  follow-graph     — posts by personas they follow, weighted by recency × engagement
  25%  engagement cascade — posts where ≥K similar personas have engaged
  15%  topic affinity    — posts in their top-3 topic clusters (any author)
  10%  discovery         — random outside their bubble; slight bias toward viral momentum

The output is a ranked feed of `platform_posts.post_id`. Personas then run the
engagement-decision loop over this feed (Stage 4) — closing the simulation cycle.
"""

from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone

import duckdb
import numpy as np

from .. import storage
from ..personas.generate import PERSONA_DIR


SLOT_WEIGHTS = {
    "follow_graph": 0.50,
    "cascade":      0.25,
    "topic":        0.15,
    "discovery":    0.10,
}


def _load_persona_topic_weights(persona_id: str, n_topics: int = 64) -> np.ndarray:
    td_path = PERSONA_DIR / persona_id / "topic_dist.json"
    if not td_path.exists():
        return np.zeros(n_topics, dtype=np.float32)
    td = json.loads(td_path.read_text())
    total = sum(td.values()) or 1
    vec = np.zeros(n_topics, dtype=np.float32)
    for k, v in td.items():
        cid = int(k)
        if 0 <= cid < n_topics:
            vec[cid] = v / total
    return vec


def _follow_graph_slot(con, persona_id: str, recency_h: int, n: int) -> list[dict]:
    """Posts by personas the target follows, ranked by recency × engagement."""
    cutoff = datetime.now(timezone.utc) - timedelta(hours=recency_h)
    rows = con.execute(
        """
        SELECT p.post_id, p.persona_id, p.published_at, p.body, p.metrics, p.triggered_by_item_id
        FROM platform_posts p
        WHERE p.persona_id IN (SELECT followee_id FROM follow_graph WHERE follower_id = ?)
          AND p.published_at >= ?
        ORDER BY p.published_at DESC
        """, [persona_id, cutoff],
    ).fetchall()
    out = []
    now = datetime.now(timezone.utc)
    for r in rows:
        post_id, pid, pub, body, metrics, _ = r
        recency = _recency_decay(pub, now)
        eng = _eng_score(metrics)
        out.append({"post_id": post_id, "persona_id": pid, "published_at": pub,
                    "body": body, "score": recency * (1 + eng), "slot": "follow_graph"})
    out.sort(key=lambda x: -x["score"])
    return out[:n]


def _cascade_slot(con, persona_id: str, persona_topic: np.ndarray, k_threshold: int, n: int) -> list[dict]:
    """Posts that ≥K similar personas have engaged with (cosine > 0.5 in interest space).

    Similarity is precomputed by passing `_similar_personas` from caller — but here we
    just look at any post whose engagement count is ≥K and rank by recency × momentum.
    """
    # DuckDB doesn't allow alias-references to subquery columns in ORDER BY,
    # so we wrap in a CTE.
    rows = con.execute(
        """
        WITH p_with_eng AS (
            SELECT p.post_id, p.persona_id, p.published_at, p.body, p.metrics,
                   (SELECT COUNT(*) FROM engagement_log e WHERE e.post_id = p.post_id) AS n_eng
            FROM platform_posts p
            WHERE p.persona_id != ?
        )
        SELECT * FROM p_with_eng ORDER BY n_eng DESC LIMIT 200
        """, [persona_id],
    ).fetchall()
    out = []
    now = datetime.now(timezone.utc)
    for r in rows:
        post_id, pid, pub, body, metrics, n_eng = r
        if (n_eng or 0) < k_threshold:
            continue
        recency = _recency_decay(pub, now)
        eng = _eng_score(metrics) + math.log1p(n_eng)
        out.append({"post_id": post_id, "persona_id": pid, "published_at": pub,
                    "body": body, "score": recency * (1 + eng), "slot": "cascade",
                    "cascade_count": n_eng})
    out.sort(key=lambda x: -x["score"])
    return out[:n]


def _topic_slot(con, persona_id: str, persona_topic: np.ndarray, recency_h: int, n: int) -> list[dict]:
    """Posts in the persona's top-3 topic clusters from any author."""
    top_topics = np.argsort(-persona_topic)[:3].tolist()
    if not top_topics:
        return []
    rows = con.execute(
        """
        SELECT post_id, persona_id, published_at, body, metrics, triggered_by_item_id
        FROM platform_posts
        WHERE persona_id != ? AND published_at >= ?
        ORDER BY published_at DESC
        LIMIT 500
        """, [persona_id, datetime.now(timezone.utc) - timedelta(hours=recency_h)],
    ).fetchall()
    out = []
    now = datetime.now(timezone.utc)
    for r in rows:
        post_id, pid, pub, body, metrics, trig_id = r
        # Check the triggering item's topic; if not available, skip
        topic_match = False
        if trig_id:
            t = con.execute("SELECT topic_tags FROM items WHERE item_id = ?", [trig_id]).fetchone()
            if t and t[0]:
                try:
                    tags = json.loads(t[0])
                    for cid in tags.get("cluster_ids", []):
                        if int(cid) in top_topics:
                            topic_match = True
                            break
                except Exception:
                    pass
        if not topic_match:
            continue
        recency = _recency_decay(pub, now)
        eng = _eng_score(metrics)
        out.append({"post_id": post_id, "persona_id": pid, "published_at": pub,
                    "body": body, "score": recency * (1 + eng), "slot": "topic"})
    out.sort(key=lambda x: -x["score"])
    return out[:n]


def _discovery_slot(con, persona_id: str, n: int, viral_bias: float = 1.5) -> list[dict]:
    """Random posts outside the persona's bubble; slight viral bias."""
    # DuckDB doesn't allow alias-references to subquery columns in ORDER BY;
    # wrap in a CTE so the n_eng column is selectable in the outer ORDER BY.
    rows = con.execute(
        """
        WITH p_with_eng AS (
            SELECT p.post_id, p.persona_id, p.published_at, p.body, p.metrics,
                   (SELECT COUNT(*) FROM engagement_log e WHERE e.post_id = p.post_id) AS n_eng
            FROM platform_posts p
            WHERE p.persona_id != ?
              AND p.persona_id NOT IN (SELECT followee_id FROM follow_graph WHERE follower_id = ?)
        )
        SELECT * FROM p_with_eng
        ORDER BY random() * (1 + COALESCE(n_eng, 0)) DESC
        LIMIT ?
        """, [persona_id, persona_id, n * 3],
    ).fetchall()
    sample = random.sample(rows, k=min(n, len(rows))) if rows else []
    return [{"post_id": r[0], "persona_id": r[1], "published_at": r[2],
             "body": r[3], "score": viral_bias * (r[5] or 1), "slot": "discovery"} for r in sample]


def _recency_decay(pub, now: datetime, halflife_h: float = 6.0) -> float:
    if not pub:
        return 0.1
    if isinstance(pub, str):
        try:
            pub = datetime.fromisoformat(pub.replace("Z", "+00:00"))
        except Exception:
            return 0.1
    if pub.tzinfo is None:
        pub = pub.replace(tzinfo=timezone.utc)
    age_h = max(0.0, (now - pub).total_seconds() / 3600.0)
    return 0.5 ** (age_h / halflife_h)


def _eng_score(metrics_json: str | None) -> float:
    if not metrics_json:
        return 0.0
    try:
        m = json.loads(metrics_json)
    except Exception:
        return 0.0
    e = m.get("upvotes", 0) + m.get("replies", 0) + m.get("reposts", 0)
    return math.log1p(max(int(e), 0))


def compose_feed(persona_id: str, *, total_n: int = 100, recency_h: int = 24,
                 cascade_threshold: int = 3) -> list[dict]:
    """Build a ranked, blended feed of `total_n` posts for the persona."""
    storage.init_schema()
    persona_topic = _load_persona_topic_weights(persona_id)
    with storage.connect(read_only=True) as con:
        slots: dict[str, list[dict]] = {}
        slots["follow_graph"] = _follow_graph_slot(con, persona_id, recency_h, int(total_n * SLOT_WEIGHTS["follow_graph"] * 1.5))
        slots["cascade"]      = _cascade_slot(con, persona_id, persona_topic, cascade_threshold, int(total_n * SLOT_WEIGHTS["cascade"] * 1.5))
        slots["topic"]        = _topic_slot(con, persona_id, persona_topic, recency_h, int(total_n * SLOT_WEIGHTS["topic"] * 1.5))
        slots["discovery"]    = _discovery_slot(con, persona_id, int(total_n * SLOT_WEIGHTS["discovery"] * 1.5))

    # Quota-fill: take floor(n * weight) from each slot, then top-up from any if short
    out: list[dict] = []
    seen: set[str] = set()
    for slot_name, weight in SLOT_WEIGHTS.items():
        quota = max(1, int(total_n * weight))
        for it in slots.get(slot_name, []):
            if it["post_id"] in seen:
                continue
            out.append(it)
            seen.add(it["post_id"])
            if sum(1 for x in out if x["slot"] == slot_name) >= quota:
                break
    # Fill remaining capacity from any slot
    if len(out) < total_n:
        for slot_name in SLOT_WEIGHTS:
            for it in slots.get(slot_name, []):
                if it["post_id"] in seen:
                    continue
                out.append(it)
                seen.add(it["post_id"])
                if len(out) >= total_n:
                    break
            if len(out) >= total_n:
                break
    return out[:total_n]
