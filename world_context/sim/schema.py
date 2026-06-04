"""
Stage 5 schema — adds platform_posts, follow_graph, engagement_log to the DuckDB store.

These are SEPARATE from the world_context items table. items are external content
the personas consumed; platform_posts are what personas themselves produced on the
simulated platform.
"""

from __future__ import annotations

import duckdb

from .. import storage


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS platform_posts (
    post_id              TEXT PRIMARY KEY,
    persona_id           TEXT NOT NULL,
    sim_date             DATE,
    published_at         TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    parent_post_id       TEXT,                   -- for replies / quotes
    item_type            TEXT,                   -- post | reply | repost | quote
    body                 TEXT,
    triggered_by_item_id TEXT,                   -- the world-context item that triggered this post
    voice_check          TEXT,                   -- match | off
    lexical_audit        TEXT,                   -- JSON of audit details
    metrics              TEXT,                   -- JSON: {upvotes, replies, reposts, views} as engagement accumulates
    -- Reply-chain dynamics (2026-05-17 follow-on-reply system):
    -- depth: 0 for originals, 1 for direct replies, 2+ for replies-to-replies.
    -- conversation_id: post_id of the chain root (depth=0).
    -- root_author_persona_id: persona_id of the conversation root's author —
    -- enables fast OP-self-reply lookup ("is this persona the OP?").
    depth                  INTEGER DEFAULT 0,
    conversation_id        TEXT,
    root_author_persona_id TEXT
);

CREATE INDEX IF NOT EXISTS platform_posts_persona_idx ON platform_posts(persona_id);
CREATE INDEX IF NOT EXISTS platform_posts_pub_idx ON platform_posts(published_at);
-- Reply-chain indexes (conversation_id, parent_post_id) are created
-- separately AFTER the ALTER TABLE migration in init_sim_schema() because
-- the columns may not exist on legacy tables when SCHEMA_SQL runs.

CREATE TABLE IF NOT EXISTS follow_graph (
    follower_id          TEXT NOT NULL,
    followee_id          TEXT NOT NULL,
    weight               DOUBLE,                  -- interest-overlap based; ∈ (0,1]
    created_at           TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (follower_id, followee_id)
);

CREATE INDEX IF NOT EXISTS follow_graph_follower_idx ON follow_graph(follower_id);
CREATE INDEX IF NOT EXISTS follow_graph_followee_idx ON follow_graph(followee_id);

CREATE TABLE IF NOT EXISTS engagement_log (
    engagement_id        TEXT PRIMARY KEY,        -- hash(persona_id, post_id, action)
    persona_id           TEXT NOT NULL,           -- who engaged
    post_id              TEXT NOT NULL,           -- target
    action               TEXT NOT NULL,           -- upvote | repost | reply | save
    sim_date             DATE,
    occurred_at          TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS engagement_log_post_idx ON engagement_log(post_id);
CREATE INDEX IF NOT EXISTS engagement_log_persona_idx ON engagement_log(persona_id);
"""


def init_sim_schema() -> None:
    storage.init_schema()
    with storage.connect() as con:
        con.execute(SCHEMA_SQL)
        # Online migration: add reply-chain columns to existing platform_posts
        # tables (CREATE IF NOT EXISTS skips the columns for existing tables).
        # DuckDB's ALTER TABLE ADD COLUMN IF NOT EXISTS is supported.
        for col_ddl in (
            "ALTER TABLE platform_posts ADD COLUMN IF NOT EXISTS depth INTEGER DEFAULT 0",
            "ALTER TABLE platform_posts ADD COLUMN IF NOT EXISTS conversation_id TEXT",
            "ALTER TABLE platform_posts ADD COLUMN IF NOT EXISTS root_author_persona_id TEXT",
        ):
            try:
                con.execute(col_ddl)
            except Exception as e:
                # Older DuckDB without IF NOT EXISTS — best-effort fallback
                # using a separate existence check via PRAGMA.
                col = col_ddl.split("ADD COLUMN IF NOT EXISTS")[1].split()[0]
                existing = {r[1] for r in con.execute(
                    "PRAGMA table_info('platform_posts')"
                ).fetchall()}
                if col not in existing:
                    raise
        con.execute(
            "CREATE INDEX IF NOT EXISTS platform_posts_conv_idx "
            "ON platform_posts(conversation_id)"
        )
        con.execute(
            "CREATE INDEX IF NOT EXISTS platform_posts_parent_idx "
            "ON platform_posts(parent_post_id)"
        )
        con.commit()
