"""
Read every data/engagement/<date>/<persona_id>.jsonl produced by the engagement loop
and persist the drafts (top-level posts + replies) into the platform_posts +
engagement_log tables. Also bootstraps the follow graph.

Run: python -m webapp.materialize
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from world_context import storage  # noqa: E402
from world_context.sim import schema as sim_schema  # noqa: E402
from world_context.sim import follow_graph as sim_follow  # noqa: E402
from world_context.sim import cascade as sim_cascade  # noqa: E402


ENG_DIR = Path(os.environ["ENGAGEMENT_DIR"]) if os.environ.get("ENGAGEMENT_DIR") else ROOT / "data" / "engagement"
PERSONA_DIR = Path(os.environ["PERSONA_DIR"]) if os.environ.get("PERSONA_DIR") else ROOT / "personas"


def _make_post_id(persona_id: str, item_id: str, kind: str) -> str:
    return hashlib.sha1(f"{kind}::{persona_id}::{item_id}".encode()).hexdigest()[:24]


def _lookup_parent_cohort(con, parent_post_id: str) -> str | None:
    """Read metrics.cohort off a parent platform_post. Used to propagate the
    cohort label onto cross-persona replies/quotes so cohort tabs include
    them, not just the original posts."""
    if not parent_post_id:
        return None
    r = con.execute(
        "SELECT json_extract_string(metrics, '$.cohort') FROM platform_posts "
        "WHERE post_id = ?",
        [parent_post_id],
    ).fetchone()
    return r[0] if r and r[0] else None


def _reply_chain_fields(con, parent_post_id: str) -> tuple[int, str | None, str | None]:
    """Compute (depth, conversation_id, root_author_persona_id) for a new reply.

    Reads the parent row. If the parent is itself a reply, depth = parent.depth
    + 1, conversation_id = parent.conversation_id (root of the chain), and
    root_author_persona_id flows down unchanged. If the parent is a top-level
    post (depth 0 or unset), this becomes depth=1, conversation_id =
    parent_post_id, root_author = parent.persona_id.

    Returns (1, None, None) when the parent row isn't in platform_posts yet —
    this can happen on out-of-order materialization passes and is corrected
    by the backfill helper below.
    """
    if not parent_post_id:
        return 0, None, None
    r = con.execute(
        "SELECT depth, conversation_id, root_author_persona_id, persona_id "
        "FROM platform_posts WHERE post_id = ?",
        [parent_post_id],
    ).fetchone()
    if not r:
        return 1, parent_post_id, None
    parent_depth, parent_conv, parent_root_author, parent_persona = r
    parent_depth = int(parent_depth or 0)
    if parent_depth == 0:
        # Parent is the conversation root
        return 1, parent_post_id, parent_persona
    return (parent_depth + 1,
            parent_conv or parent_post_id,
            parent_root_author or parent_persona)


def backfill_reply_chain_fields(con) -> dict:
    """One-shot backfill: walk parent_post_id chains for any reply/quote rows
    where depth/conversation_id/root_author_persona_id are NULL or zero.

    Iterates until no more rows update (handles chains in any insertion order).
    Returns counters for observability.
    """
    # First, make sure every top-level post has depth=0 and a self-conversation
    con.execute(
        "UPDATE platform_posts SET depth = 0, conversation_id = post_id, "
        "root_author_persona_id = persona_id "
        "WHERE item_type IN ('post','repost') "
        "AND (depth IS NULL OR conversation_id IS NULL OR root_author_persona_id IS NULL)"
    )
    n_updated_total = 0
    for _ in range(20):  # bounded iterations — chains rarely exceed 5 in sim
        # For replies/quotes whose chain fields are missing, look up the parent
        # and copy/derive. Self-join on parent_post_id.
        result = con.execute(
            """
            UPDATE platform_posts AS c
            SET depth = CASE WHEN p.depth = 0 THEN 1 ELSE p.depth + 1 END,
                conversation_id = COALESCE(p.conversation_id, p.post_id),
                root_author_persona_id = COALESCE(p.root_author_persona_id, p.persona_id)
            FROM platform_posts AS p
            WHERE c.parent_post_id = p.post_id
              AND c.item_type IN ('reply','quote')
              AND p.depth IS NOT NULL
              AND p.conversation_id IS NOT NULL
              AND (c.depth IS NULL OR c.conversation_id IS NULL OR c.root_author_persona_id IS NULL)
            """
        )
        try:
            n_updated = result.rowcount if hasattr(result, "rowcount") else None
        except Exception:
            n_updated = None
        if n_updated is None:
            # DuckDB sometimes doesn't surface rowcount; check by counting NULLs
            n_remaining = con.execute(
                "SELECT COUNT(*) FROM platform_posts WHERE item_type IN ('reply','quote') "
                "AND (depth IS NULL OR conversation_id IS NULL)"
            ).fetchone()[0]
            if n_remaining == 0:
                break
            continue
        if n_updated == 0:
            break
        n_updated_total += n_updated
    n_remaining = con.execute(
        "SELECT COUNT(*) FROM platform_posts WHERE item_type IN ('reply','quote') "
        "AND (depth IS NULL OR conversation_id IS NULL)"
    ).fetchone()[0]
    return {"rows_updated": n_updated_total, "rows_still_orphan": n_remaining}


def _author_id_from_persona_id(con, persona_id: str) -> tuple[str, str, str] | None:
    """Resolve persona_id → (canonical_handle, primary_platform, author_id)."""
    members_path = PERSONA_DIR / persona_id / "members.json"
    if not members_path.exists():
        return None
    members = json.loads(members_path.read_text())
    if not members:
        return None
    m = members[0]
    return m.get("handle", ""), list(m.get("known_handles", {}).keys())[:1] or [""], m.get("author_id", "")


def materialize() -> dict:
    sim_schema.init_sim_schema()
    n_posts = n_replies = n_engagements = 0
    skipped_dates = []

    n_xp_replies = n_xp_quotes = 0   # Phase B cross-persona artifacts
    n_thread_parts = 0               # Phase A thread continuation tweets
    with storage.connect() as con:
        # Clear prior platform_posts to keep idempotent (we identify by stable post_id)
        # but use ON CONFLICT to allow re-running
        for date_dir in sorted(ENG_DIR.iterdir() if ENG_DIR.exists() else []):
            if not date_dir.is_dir():
                continue
            sim_date = date_dir.name
            # Cohort dirs are named "<date>_cohort_<label>" — split into a
            # valid sim_date and stash the cohort label on metrics.cohort
            # so the webapp can filter on it. Using sim_date directly fails
            # because the column is DATE-typed and would silently truncate
            # the suffix.
            cohort_label: str | None = None
            if "_cohort_" in sim_date:
                base_date, _, cohort_label = sim_date.partition("_cohort_")
                sim_date = base_date
            for jsonl in date_dir.glob("*.jsonl"):
                persona_id = jsonl.stem
                # Phase B JSONLs are named platform__<pid>.jsonl — strip prefix.
                is_phase_b = False
                if persona_id.startswith("platform__"):
                    persona_id = persona_id[len("platform__"):]
                    is_phase_b = True
                # Optional batch tag suffix: <pid>__<tag> (e.g. ...__a2 for the
                # Phase A2 QT backfill output; ...__b2 for re-run Phase B).
                # Strip everything after the second underscore so the persona
                # resolution still works. (Real persona IDs are p_ + 12 hex.)
                if "__" in persona_id:
                    persona_id = persona_id.split("__", 1)[0]
                resolved = _author_id_from_persona_id(con, persona_id)
                if not resolved:
                    continue
                handle, plat_list, author_id = resolved
                primary_platform = plat_list[0] if plat_list else ""

                for line in jsonl.read_text().splitlines():
                    if not line.strip():
                        continue
                    try:
                        a = json.loads(line)
                    except Exception:
                        continue

                    item_id = a.get("item_id") or ""
                    triggered_item = item_id

                    # 1. Top-level posts
                    if a.get("post_decision") == "DRAFT" and a.get("post_draft"):
                        post_id = _make_post_id(persona_id, item_id, "post")
                        body = a["post_draft"]
                        tail_drafts = a.get("thread_tail_drafts") or []
                        is_thread_head = (
                            a.get("post_genre") == "thread" and bool(tail_drafts)
                        )
                        head_metrics = {
                            "upvotes": 0, "replies": 0, "reposts": 0,
                            "saves": 0, "cascade_score": 0.0,
                            "genre": a.get("post_genre"),
                            "frame": a.get("post_frame"),
                        }
                        if cohort_label:
                            head_metrics["cohort"] = cohort_label
                        # Surface attached media (chart_post / meme_post / clip_share)
                        # into metrics.media so the webapp template renders it.
                        if a.get("media"):
                            head_metrics["media"] = a["media"]
                        if is_thread_head:
                            # Total posts in the thread = head + surviving tails
                            head_metrics["thread_position"] = {
                                "i": 1, "n": 1 + len(tail_drafts)
                            }
                            head_metrics["thread_head_id"] = post_id
                        metrics = json.dumps(head_metrics)
                        # Top-level post = conversation root: depth=0, the post
                        # is its own conversation_id, and root_author == author.
                        con.execute(
                            """INSERT INTO platform_posts(
                                post_id, persona_id, sim_date, item_type, body,
                                triggered_by_item_id, voice_check, lexical_audit, metrics,
                                depth, conversation_id, root_author_persona_id
                            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
                            ON CONFLICT(post_id) DO UPDATE SET
                                body=excluded.body, metrics=excluded.metrics,
                                depth=excluded.depth,
                                conversation_id=excluded.conversation_id,
                                root_author_persona_id=excluded.root_author_persona_id""",
                            [post_id, persona_id, sim_date, "post", body, triggered_item,
                             a.get("voice_check_verdict"),
                             json.dumps(a.get("lexical_audit") or {}), metrics,
                             0, post_id, persona_id],
                        )
                        n_posts += 1

                        # 1b. Thread continuations — chain via parent_post_id
                        # so the existing post-detail thread view (which walks
                        # parent_post_id) renders the full thread automatically.
                        # Each tail tweet:
                        #   - item_type='post' (NOT 'reply' — keeps Phase B
                        #     reply-routing logic clean)
                        #   - parent_post_id = previous tweet in the chain
                        #   - metrics.thread_part=true so timeline filters it out
                        #     and Phase B engagement skips it
                        if tail_drafts:
                            n_total = 1 + len(tail_drafts)
                            parent_id = post_id
                            for idx, tail_body in enumerate(tail_drafts, start=2):
                                tail_post_id = _make_post_id(
                                    persona_id, item_id, f"thread_part_{idx}"
                                )
                                tail_metrics = json.dumps({
                                    "upvotes": 0, "replies": 0, "reposts": 0,
                                    "saves": 0, "cascade_score": 0.0,
                                    "genre": "thread",
                                    "frame": "C",
                                    "thread_part": True,
                                    "thread_head_id": post_id,
                                    "thread_position": {"i": idx, "n": n_total},
                                })
                                # Stagger published_at by ~60s so the chain
                                # orders chronologically. Computed off the
                                # current timestamp; absolute time isn't
                                # stored on the JSONL row.
                                tail_published = (
                                    datetime.now(timezone.utc)
                                    + timedelta(seconds=60 * (idx - 1))
                                ).replace(tzinfo=None)
                                con.execute(
                                    """INSERT INTO platform_posts(
                                        post_id, persona_id, sim_date, item_type, body,
                                        triggered_by_item_id, parent_post_id,
                                        published_at, voice_check, lexical_audit, metrics
                                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?)
                                    ON CONFLICT(post_id) DO UPDATE SET
                                      body=excluded.body, metrics=excluded.metrics""",
                                    [tail_post_id, persona_id, sim_date, "post", tail_body,
                                     triggered_item, parent_id, tail_published,
                                     a.get("voice_check_verdict"),
                                     json.dumps(a.get("lexical_audit") or {}),
                                     tail_metrics],
                                )
                                parent_id = tail_post_id
                                n_thread_parts += 1

                    # 2. Cross-persona replies (Phase B only — replies to
                    # platform_posts authored by other personas). For Phase
                    # A JSONLs, reply_draft is conceptually invalid and gets
                    # skipped. For Phase B JSONLs, parent_post_id IS the
                    # platform_post being replied to (a.item_id holds it).
                    if a.get("reply_draft") and is_phase_b:
                        parent_post_id = a.get("item_id")    # the platform post id
                        rid = _make_post_id(persona_id, parent_post_id, "reply")
                        body = a["reply_draft"]
                        # Inherit parent's cohort so this reply shows up under
                        # the same cohort tab as the post it's replying to.
                        parent_cohort = _lookup_parent_cohort(con, parent_post_id)
                        reply_metrics = {"upvotes": 0, "replies": 0, "reposts": 0,
                                         "saves": 0, "cascade_score": 0.0,
                                         "submode": a.get("reply_submode")}
                        if parent_cohort:
                            reply_metrics["cohort"] = parent_cohort
                        metrics = json.dumps(reply_metrics)
                        # Compute reply-chain fields from the parent row. If
                        # the parent is itself a reply, depth = parent.depth + 1
                        # and conversation_id flows down unchanged. If the parent
                        # is a top-level post (depth=0), this becomes depth=1
                        # with conversation_id = parent.post_id.
                        depth, conv_id, root_author = _reply_chain_fields(
                            con, parent_post_id,
                        )
                        con.execute(
                            """INSERT INTO platform_posts(
                                post_id, persona_id, sim_date, item_type, body,
                                parent_post_id, voice_check, lexical_audit, metrics,
                                depth, conversation_id, root_author_persona_id
                            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
                            ON CONFLICT(post_id) DO UPDATE SET
                                body=excluded.body, metrics=excluded.metrics,
                                depth=excluded.depth,
                                conversation_id=excluded.conversation_id,
                                root_author_persona_id=excluded.root_author_persona_id""",
                            [rid, persona_id, sim_date, "reply", body, parent_post_id,
                             a.get("voice_check_verdict"),
                             json.dumps(a.get("lexical_audit") or {}), metrics,
                             depth, conv_id, root_author],
                        )
                        n_xp_replies += 1
                    # Defensive: Phase A reply_drafts get skipped (wrong layer)

                    # 2b. Cross-persona quote-tweets (Phase B only)
                    if a.get("quote_decision") == "DRAFT" and a.get("quote_draft") and is_phase_b:
                        parent_post_id = a.get("quoted_post_id") or a.get("item_id")
                        qid = _make_post_id(persona_id, parent_post_id, "quote")
                        body = a["quote_draft"]
                        parent_cohort = _lookup_parent_cohort(con, parent_post_id)
                        quote_metrics = {"upvotes": 0, "replies": 0, "reposts": 0,
                                         "saves": 0, "cascade_score": 0.0,
                                         "genre": a.get("quote_genre")}
                        if parent_cohort:
                            quote_metrics["cohort"] = parent_cohort
                        metrics = json.dumps(quote_metrics)
                        con.execute(
                            """INSERT INTO platform_posts(
                                post_id, persona_id, sim_date, item_type, body,
                                parent_post_id, voice_check, lexical_audit, metrics
                            ) VALUES (?,?,?,?,?,?,?,?,?)
                            ON CONFLICT(post_id) DO UPDATE SET body=excluded.body, metrics=excluded.metrics""",
                            [qid, persona_id, sim_date, "quote", body, parent_post_id,
                             a.get("voice_check_verdict"),
                             json.dumps(a.get("lexical_audit") or {}), metrics],
                        )
                        n_xp_quotes += 1

                    # 3. Engagement actions (upvote, repost, save) — record into engagement_log
                    for action in ("upvote", "repost", "save"):
                        if not a.get(action):
                            continue
                        # The "post_id" target here is the world-context item, conceptually.
                        # We store it as the item_id (since there's no prior platform_post
                        # for outside-world items — those live in `items`).
                        eid = hashlib.sha1(
                            f"{persona_id}::{item_id}::{action}".encode()
                        ).hexdigest()[:24]
                        con.execute(
                            """INSERT INTO engagement_log(engagement_id, persona_id, post_id, action, sim_date)
                               VALUES (?,?,?,?,?) ON CONFLICT(engagement_id) DO NOTHING""",
                            [eid, persona_id, item_id, action, sim_date],
                        )
                        n_engagements += 1
        con.commit()

        print(f"Materialized: {n_posts} posts ({n_thread_parts} thread continuations) + "
              f"{n_xp_replies} cross-persona replies + {n_xp_quotes} cross-persona quotes + "
              f"{n_engagements} engagements")

        # Backfill reply-chain fields (depth, conversation_id, root_author).
        # Idempotent — only touches rows where the fields are still NULL/unset.
        # Runs every materialize pass to catch out-of-order inserts and any
        # rows from before the 2026-05-17 reply-chain schema migration.
        backfill_result = backfill_reply_chain_fields(con)
        if backfill_result["rows_updated"] or backfill_result["rows_still_orphan"]:
            print(f"  reply-chain backfill: {backfill_result}")

        # Refresh platform_posts.metrics from engagement_log so the webapp
        # shows likes/replies/repost counts. Without this, every post displays
        # 0s — the JSON is hardcoded to zero at insert time.
        print("Refreshing post metrics from engagement_log…")
        metrics_result = sim_cascade.update_all_metrics(con)
        print(f"  refreshed {metrics_result['posts_updated']} posts")

    # Bootstrap follow graph (idempotent)
    print("Bootstrapping follow graph…")
    fg = sim_follow.build_follow_graph()
    print(f"  follow graph: {fg}")

    return {"posts": n_posts, "replies": n_replies, "engagements": n_engagements}


if __name__ == "__main__":
    materialize()
