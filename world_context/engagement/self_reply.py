"""OP self-reply pathway — Phase B.5 in the engagement pipeline.

After Phase B has produced depth-1 replies under personas' depth-0 posts,
this module gives each OP a chance to RESPOND to those replies (depth-2
self-reply) — extending their thread, clarifying a misreading, conceding a
point, or amplifying a friend's reply.

Real Twitter pattern (calibration-grounded — see `reply_chain_calibration.py`):
  - ~10% of OPs self-reply on a popular post within 24h (population prior).
  - Per-persona rate via `engagement_fingerprint.op_self_reply_rate` when set.
  - Targets the highest-engagement depth-1 reply (the "top reply" attention
    sink) by default; with secondary probability picks a different reply
    from the thread.
  - Register shifts heavily: extension, clarification, agree-and-add, NOT
    fresh-response-to-stranger.

This module is a SEPARATE engagement decision from Phase B's feed-walking.
The OP isn't seeing their own reply in a feed — they're explicitly checking
how their post landed and deciding whether to follow up. That motivation
drives a different prompt frame (handled in `reply_router` via the
`is_op_self_reply=True` flag).

Usage:
    from world_context.engagement.self_reply import generate_op_self_replies
    actions = generate_op_self_replies(
        persona_id="p_01c61c138d77", sim_date="2026-05-17",
        bundle=loaded_persona_bundle, cohort="multidate_v1",
        cheap_model="claude-haiku-4-5-20251001",
    )

Each action dict has the same shape as Phase B actions, so the materializer
picks them up transparently and writes them to platform_posts as depth-2
replies with `is_op_self_reply=true` flagged in metrics.
"""
from __future__ import annotations

import json
import math
import os
import random
from typing import Any

from .. import storage
from ..personas import archetypes as persona_archetypes
from ..personas import engagement_fingerprint as _eng_fp
from ..sim import follow_graph
from . import reply_chain_calibration as _rcc
from . import reply_router


def _get_own_posts_with_replies(persona_id: str, sim_date: str,
                                  cohort: str | None,
                                  window_days: int = 3) -> list[dict]:
    """Find the persona's depth-0 posts that have at least one depth-1 reply
    in the sim window. Returns the post rows enriched with their reply count.
    """
    from datetime import datetime, timedelta
    try:
        end = datetime.fromisoformat(sim_date)
    except Exception:
        end = None
    start = (end - timedelta(days=window_days - 1)).strftime("%Y-%m-%d") if end else sim_date

    sql = (
        "SELECT p.post_id, p.body, p.sim_date, p.metrics, "
        "  COUNT(r.post_id) AS n_replies "
        "FROM platform_posts p "
        "LEFT JOIN platform_posts r "
        "  ON r.parent_post_id = p.post_id "
        "  AND r.item_type = 'reply' "
        "  AND r.depth = 1 "
        "WHERE p.persona_id = ? "
        "  AND p.item_type = 'post' "
        "  AND p.depth = 0 "
        "  AND p.sim_date BETWEEN ? AND ? "
        "GROUP BY p.post_id, p.body, p.sim_date, p.metrics "
        "HAVING n_replies >= 1"
    )
    params = [persona_id, start, sim_date]
    if cohort:
        # Filter by cohort on the post row
        sql = sql.replace(
            "WHERE p.persona_id",
            "WHERE json_extract_string(p.metrics, '$.cohort') = ? AND p.persona_id"
        )
        params.insert(0, cohort)

    with storage.connect(read_only=True) as con:
        rows = con.execute(sql, params).fetchall()
        cols = [d[0] for d in con.description]
        return [dict(zip(cols, r)) for r in rows]


def _get_top_replies_for_post(post_id: str, top_k: int = 3) -> list[dict]:
    """Fetch the top depth-1 replies under a post, ranked by upvotes desc
    (with `published_at` as tiebreaker)."""
    sql = (
        "SELECT post_id, persona_id, body, parent_post_id, depth, "
        "  conversation_id, root_author_persona_id, metrics, published_at "
        "FROM platform_posts "
        "WHERE parent_post_id = ? "
        "  AND item_type = 'reply' "
        "ORDER BY CAST(COALESCE(json_extract_string(metrics, '$.upvotes'), '0') AS INTEGER) DESC, "
        "         published_at ASC "
        "LIMIT ?"
    )
    with storage.connect(read_only=True) as con:
        rows = con.execute(sql, [post_id, top_k]).fetchall()
        cols = [d[0] for d in con.description]
        return [dict(zip(cols, r)) for r in rows]


def _resolve_op_self_reply_rate(fingerprint: dict | None) -> float:
    """Lookup per-persona rate; fall back to the population prior.

    The empirical data in `reply_chain_calibration` had 0% sample rate
    because no scraped conversations had self-replies — so we use the
    population prior (0.10) until per-persona data lands.
    """
    if fingerprint:
        v = fingerprint.get("op_self_reply_rate")
        if isinstance(v, (int, float)) and v >= 0:
            return float(v)
    return _rcc.OP_SELF_REPLY_RATE_DEFAULT


def _seeded_rng(persona_id: str, sim_date: str) -> random.Random:
    return random.Random(f"{persona_id}:{sim_date}:self_reply")


def _pick_target_reply(replies: list[dict], rng: random.Random) -> dict | None:
    """Choose which depth-1 reply the OP follows up on.

    Heuristic:
      - 60% top reply (the attention-sink — "respond to the most-liked
        critique" is the dominant real-Twitter behavior)
      - 30% one of the next 2 high-engagement replies (responding to a
        friend or to a specific sharp take, not the top)
      - 10% PASS (the OP looks at the thread and decides nothing earns a
        follow-up — this is an extra OP-side filter on top of the rate)
    """
    if not replies:
        return None
    r = rng.random()
    if r < 0.10:
        return None
    if r < 0.70 or len(replies) == 1:
        return replies[0]
    # Pick one of the next two
    idx = rng.randint(1, min(2, len(replies) - 1))
    return replies[idx]


def generate_op_self_replies(*, persona_id: str, sim_date: str,
                              bundle: dict, cohort: str | None = None,
                              cheap_model: str = "claude-haiku-4-5-20251001",
                              reply_tone: str | None = None,
                              rng: random.Random | None = None) -> list[dict]:
    """For each of the persona's recent posts that received replies, decide
    whether to OP-self-reply and generate the draft.

    Returns a list of action dicts in the same shape as Phase B output:
        {item_id: <parent_post_id>, persona_id, reply_draft, reply_submode,
         is_op_self_reply: True, ...}

    The materializer reads these and writes them as depth-2 reply rows.
    """
    rng = rng or _seeded_rng(persona_id, sim_date)
    fingerprint = bundle.get("engagement_fingerprint") or {}
    rate = _resolve_op_self_reply_rate(fingerprint)
    title = bundle.get("title") or "an online persona"
    persona_md = bundle.get("persona_md", "")
    target_medium_samples = bundle.get("target_medium_samples", [])
    elsewhere_samples = bundle.get("elsewhere_samples", [])
    archetype_id = bundle.get("archetype_id")
    life_world_block = bundle.get("life_world_block", "")
    life_density = bundle.get("life_signal_density") or "medium"

    own_posts = _get_own_posts_with_replies(persona_id, sim_date, cohort)
    actions: list[dict] = []
    for op in own_posts:
        if rng.random() > rate:
            continue
        replies = _get_top_replies_for_post(op["post_id"], top_k=3)
        target = _pick_target_reply(replies, rng)
        if not target:
            continue

        # Build the ancestor chain (root post → none for depth-2 since the
        # target reply's parent IS the root). At depth-2 the chain is just
        # the root.
        target_persona_id = target.get("persona_id") or ""
        target_handle = follow_graph.get_persona_handle(target_persona_id) \
            if target_persona_id else ""
        rr_item = {
            "body": target["body"] or "",
            "body_snippet": target["body"] or "",
            "author_handle": target_handle or target_persona_id,
            "title": "",
        }
        ancestor_chain = [{
            "post_id": op["post_id"],
            "persona_id": persona_id,
            "body": op["body"] or "",
            "depth": 0,
            "author_handle": follow_graph.get_persona_handle(persona_id),
        }]
        # Treat target's author as a reply_target for OP-self-reply: someone
        # who engaged enough to reply to your post is by definition someone
        # you're conversing with right now.
        op_relationship = {"kind": "reply_target", "reply_count": 1}

        rr = reply_router.run_reply_router(
            persona_title=title,
            persona_archetype_id=archetype_id,
            item=rr_item,
            model=cheap_model,
            persona_md=persona_md,
            target_medium_samples=target_medium_samples,
            elsewhere_samples=elsewhere_samples,
            op_archetype_id=(persona_archetypes.load(target_persona_id) or {}).get("archetype")
                if target_persona_id else None,
            life_world_block=life_world_block,
            life_signal_density=life_density,
            op_relationship=op_relationship,
            fingerprint=fingerprint,
            persona_id=persona_id,
            reply_tone=reply_tone,
            thread_depth=2,
            ancestor_chain=ancestor_chain,
            is_op_self_reply=True,
        )
        # We package an action whether DRAFT or PASS — PASS rows are useful
        # for telemetry but we only write DRAFTs to the JSONL.
        if rr.decision == "DRAFT" and rr.draft:
            actions.append({
                "persona_id": persona_id,
                "item_id": target["post_id"],   # the depth-1 reply being replied to
                "reply_draft": rr.draft,
                "reply_submode": rr.submode,
                "reply_why": rr.why,
                "is_op_self_reply": True,
                "self_reply_root_post_id": op["post_id"],
                "self_reply_target_persona_id": target_persona_id,
                # Match Phase B's action shape so the materializer accepts it
                "post_decision": None,
                "post_draft": None,
                "post_genre": None,
                "post_frame": None,
                "thread_tail_drafts": [],
                "media": None,
                "voice_check_verdict": None,
                "lexical_audit": None,
                "quote_decision": None,
                "quote_draft": None,
                "quote_genre": None,
                "quoted_post_id": None,
                "triggered_by_item_id": op["post_id"],
                "upvote": False,
                "repost": False,
                "save": False,
                "notes": [
                    f"OP-self-reply via self_reply.py (rate={rate:.2f}, "
                    f"submode={rr.submode}, depth=2)",
                ],
            })
    return actions


__all__ = ["generate_op_self_replies"]
