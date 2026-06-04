"""
Stage 5.3 — Engagement cascade model (master plan §8.2).

When a post is published, it enters its author's followers' feeds (Stage 5.2). When a
follower engages (upvote / reply / repost), the post's reach extends to *their*
followers, with a multiplier per action class. Threshold-gated: a post only enters
non-follower feeds via the cascade slot once cascade_count ≥ K.

This module is the bookkeeping engine — it doesn't generate engagement (that's Stage
4's decision module); it just propagates already-recorded engagement through the
follow graph and keeps platform_posts.metrics up to date.

Multipliers (master plan §8.2):
  repost > reply > upvote
  We materialize this by adding 'effective_reach' rather than fanning out to every
  follower of every engager (which doesn't scale). Effective reach = sum of multipliers
  weighted by engager-similarity to the author.
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone

import duckdb

from .. import storage


ACTION_MULTIPLIERS = {
    # Change 4: quote-with-framing is the strongest cascade signal — it's the
    # action most associated with virality on real platforms because it surfaces
    # the original post to the quoter's full follower base AND adds a framing
    # layer that drives further engagement.
    "quote":   1.2,
    "repost":  1.0,
    "reply":   0.4,
    "upvote":  0.1,
    "save":    0.0,    # save is private; doesn't propagate
}


def update_post_metrics(con: duckdb.DuckDBPyConnection, post_id: str) -> dict:
    """Recompute metrics for one post.

    Upvote/repost/save come from engagement_log. Reply and quote counts come
    from platform_posts (where they live as first-class rows linked via
    parent_post_id) — engagement_log doesn't get a row when materialize.py
    inserts a reply/quote post, so counting from engagement_log misses them.
    """
    rows = con.execute(
        "SELECT action, COUNT(*) FROM engagement_log WHERE post_id = ? GROUP BY action",
        [post_id],
    ).fetchall()
    counts = {r[0]: r[1] for r in rows}
    upvotes = counts.get("upvote", 0)
    reposts = counts.get("repost", 0)
    saves = counts.get("save", 0)

    # replies + quotes are first-class platform_posts. Filter on item_type so
    # thread continuations (item_type='post' with parent_post_id set) don't
    # count as replies.
    rq = con.execute(
        "SELECT item_type, COUNT(*) FROM platform_posts "
        "WHERE parent_post_id = ? AND item_type IN ('reply','quote') "
        "GROUP BY item_type",
        [post_id],
    ).fetchall()
    rq_counts = {r[0]: r[1] for r in rq}
    replies = rq_counts.get("reply", 0)
    quotes = rq_counts.get("quote", 0)

    raw_cascade_score = (
        upvotes * ACTION_MULTIPLIERS["upvote"]
        + replies * ACTION_MULTIPLIERS["reply"]
        + reposts * ACTION_MULTIPLIERS["repost"]
        + quotes  * ACTION_MULTIPLIERS["quote"]
    )

    # MERGE — never overwrite the whole metrics JSON. The metrics blob also
    # carries cohort, genre, frame, media, thread_part, thread_position, etc.,
    # which materialize.py wrote at insert time. Replacing the JSON wipes all
    # of that and breaks cohort tabs / genre filters / thread rendering.
    existing_row = con.execute(
        "SELECT metrics, persona_id FROM platform_posts WHERE post_id = ?", [post_id],
    ).fetchone()
    try:
        existing = json.loads(existing_row[0]) if existing_row and existing_row[0] else {}
    except Exception:
        existing = {}
    persona_id_for_mult = existing_row[1] if existing_row else None

    # Archetype × genre engagement multiplier (2026-05-12 fingerprint
    # redesign). A clip_share from a video_publisher gets a 4× cascade
    # boost; a clip_share from an essay_writer gets a 0.3× damp. Matches
    # real-Twitter dynamics where content specialists outperform on
    # their lane and underperform off it.
    arch_genre_mult = 1.0
    try:
        from ..personas import engagement_fingerprint as _eng_fp
        fp = _eng_fp.load(persona_id_for_mult) if persona_id_for_mult else None
        archetype = (fp or {}).get("content_archetype")
        genre = existing.get("genre")
        if archetype and genre:
            arch_genre_mult = _eng_fp.predict_engagement_multiplier(archetype, genre)
    except Exception:
        pass
    cascade_score = raw_cascade_score * arch_genre_mult

    update_blob = {
        "upvotes": upvotes, "replies": replies, "reposts": reposts,
        "quotes": quotes, "saves": saves,
        "cascade_score": cascade_score,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    if arch_genre_mult != 1.0:
        update_blob["archetype_genre_multiplier"] = round(arch_genre_mult, 2)
    existing.update(update_blob)
    con.execute("UPDATE platform_posts SET metrics = ? WHERE post_id = ?", [json.dumps(existing), post_id])
    return existing


def update_all_metrics(con: duckdb.DuckDBPyConnection | None = None) -> dict:
    """Refresh metrics for every platform_post."""
    own = False
    if con is None:
        own = True
        con = storage.connect().__enter__()
    try:
        post_ids = [r[0] for r in con.execute("SELECT post_id FROM platform_posts").fetchall()]
        for pid in post_ids:
            update_post_metrics(con, pid)
        con.commit()
        return {"posts_updated": len(post_ids)}
    finally:
        if own:
            con.close()


def record_engagement(con: duckdb.DuckDBPyConnection, *, persona_id: str, post_id: str,
                      action: str, sim_date: str) -> None:
    """Insert a row into engagement_log + refresh the post's cascade_score."""
    import hashlib
    eid = hashlib.sha1(f"{persona_id}::{post_id}::{action}".encode()).hexdigest()[:24]
    con.execute(
        "INSERT INTO engagement_log(engagement_id, persona_id, post_id, action, sim_date) "
        "VALUES (?,?,?,?,?) ON CONFLICT(engagement_id) DO NOTHING",
        [eid, persona_id, post_id, action, sim_date],
    )
    update_post_metrics(con, post_id)
