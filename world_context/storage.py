"""
DuckDB-backed storage for the world context pool.

Tables (see 00-MASTER-PLAN.md §3):
  sources          — the source registry
  items            — every captured post/comment/article/paper/market event
  authors          — cross-source author resolution
  links            — outbound link graph between items
  cost_ledger      — per-Apify-call cost log (estimated + actual)
  ingest_runs      — per-adapter-run audit (depth-check results, item counts)

The schema is designed for analytical queries: per-persona slices, recency × topic,
diversity metrics. Embeddings are stored as FLOAT[3072] for OpenAI text-embedding-3-large.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import duckdb

from .config import DUCKDB_PATH, DATA_DIR


SCHEMA_VERSION = 1


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_meta (
    version INTEGER PRIMARY KEY,
    applied_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS sources (
    source_id          TEXT PRIMARY KEY,
    platform           TEXT NOT NULL,
    native_handle      TEXT NOT NULL,
    display_name       TEXT,
    topical_cluster    TEXT,                -- one of the 12 clusters
    topical_seed_tags  TEXT,                -- JSON array
    is_primary         BOOLEAN,             -- primary source (paper, market, primary blog) vs aggregator
    audience_size      BIGINT,              -- subs/followers/approx; -1 if unknown
    discovery_path     TEXT,                -- JSON: {strategy: "seed"|"network_expansion"|"cross_link", from: source_id|null, ...}
    ingest_config      TEXT,                -- JSON: actor_id, params, depth target, etc.
    freshness_target_h INTEGER,
    last_ingested_at   TIMESTAMP,
    status             TEXT DEFAULT 'active',  -- active | paused | failing | retired | candidate
    admitted_at        TIMESTAMP,
    notes              TEXT,
    tweet_role         TEXT                 -- mainstream | forum | external_social ; see sources_linkability.py
);

-- For databases that pre-date tweet_role, add it lazily. DuckDB ≥0.9 supports IF NOT EXISTS.
ALTER TABLE sources ADD COLUMN IF NOT EXISTS tweet_role TEXT;

-- Source-role taxonomy (item #2 of the realism overhaul).
--   NULL / 'discourse_seed' — historical default. The source is a persona-
--                             harvesting seed (used to BUILD personas) and
--                             is NOT stream-eligible; individual social-
--                             media users on Twitter/Bluesky/Mastodon.
--   'broadcast'             — high-signal account whose posts flow into
--                             every relevant persona's daily stream.
--                             Discovered + classified by the broadcast-
--                             twitter discovery pipeline; see
--                             world_context/discovery/broadcast_twitter.py.
-- sub_role narrows the type of broadcast (one of: principal | brand |
-- aggregator | journalist | anon). Excluded: builder, microcelebrity —
-- those archetypes' value-prop is lived experience, which agents cannot
-- honestly imitate.
ALTER TABLE sources ADD COLUMN IF NOT EXISTS source_role TEXT;
ALTER TABLE sources ADD COLUMN IF NOT EXISTS sub_role TEXT;
ALTER TABLE sources ADD COLUMN IF NOT EXISTS discovery_score DOUBLE;

CREATE TABLE IF NOT EXISTS items (
    item_id          TEXT PRIMARY KEY,
    source_id        TEXT NOT NULL,
    native_id        TEXT,
    parent_item_id   TEXT,
    item_type        TEXT,                  -- post | comment | article | paper | market | market_event | video | episode_note
    author_handle    TEXT,
    author_id        TEXT,                  -- nullable; filled when cross-source resolution succeeds
    title            TEXT,
    body             TEXT,
    url              TEXT,
    published_at     TIMESTAMP,
    -- captured_at: last time the ingest pipeline encountered this item
    -- (re-fetched from its source). Bumped on every re-encounter via the
    -- _persist_items UPDATE branch.
    captured_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    -- first_seen_at: when the item was FIRST inserted into this database.
    -- NEVER updated after INSERT. Use this for analytics like "items
    -- ingested today" rather than captured_at.
    first_seen_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    metrics          TEXT,                  -- JSON
    links_out        TEXT,                  -- JSON array of urls
    topic_tags       TEXT,                  -- JSON: {cluster_ids: [...], labels: [...]}
    embedding        FLOAT[],               -- variable-length to avoid DuckDB FLOAT[3072] index bug
    provenance       TEXT                   -- JSON: actor_id, run_id, fetch_strategy, depth_check_passed.
                                            -- Set on first INSERT and PRESERVED across re-encounters.
);

CREATE INDEX IF NOT EXISTS items_source_published_idx ON items(source_id, published_at);
CREATE INDEX IF NOT EXISTS items_published_idx ON items(published_at);
CREATE INDEX IF NOT EXISTS items_author_idx ON items(author_id);

CREATE TABLE IF NOT EXISTS authors (
    author_id          TEXT PRIMARY KEY,
    canonical_handle   TEXT,
    known_handles      TEXT,                 -- JSON: {twitter: ..., reddit: ..., substack: ..., hn: ..., bluesky: ...}
    discovery_path     TEXT,                 -- JSON
    posting_volume_30d TEXT                  -- JSON: per-platform counts
);

CREATE TABLE IF NOT EXISTS links (
    link_id          TEXT PRIMARY KEY,       -- hash(src_item_id, dst_url)
    src_item_id      TEXT NOT NULL,
    dst_url          TEXT NOT NULL,
    dst_item_id      TEXT,
    link_kind        TEXT                    -- citation | quote | embed
);

CREATE INDEX IF NOT EXISTS links_dst_url_idx ON links(dst_url);
CREATE INDEX IF NOT EXISTS links_src_idx ON links(src_item_id);

CREATE TABLE IF NOT EXISTS cost_ledger (
    call_id          TEXT PRIMARY KEY,
    occurred_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    actor_id         TEXT,
    tool_id          TEXT,
    source_id        TEXT,
    input_summary    TEXT,                  -- JSON, truncated
    estimated_usd    DOUBLE,
    actual_usd       DOUBLE,
    cap_usd          DOUBLE,
    accepted         BOOLEAN,
    apify_run_id     TEXT,
    items_returned   INTEGER,
    duration_s       DOUBLE,
    notes            TEXT
);

CREATE TABLE IF NOT EXISTS ingest_runs (
    run_id              TEXT PRIMARY KEY,
    source_id           TEXT NOT NULL,
    started_at          TIMESTAMP,
    completed_at        TIMESTAMP,
    status              TEXT,               -- success | partial | failed
    items_captured      INTEGER,
    depth_check_passed  BOOLEAN,
    depth_check_detail  TEXT,                -- JSON
    error               TEXT,
    cost_call_ids       TEXT                 -- JSON array of cost_ledger.call_id
);
"""


def init_schema(db_path: Path = DUCKDB_PATH) -> None:
    """Create the schema if it doesn't exist. Idempotent."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db_path))
    try:
        con.execute(SCHEMA_SQL)
        # Record schema version
        con.execute(
            "INSERT INTO schema_meta(version) VALUES (?) ON CONFLICT DO NOTHING",
            [SCHEMA_VERSION],
        )
        con.commit()
    finally:
        con.close()


@contextmanager
def connect(db_path: Path = DUCKDB_PATH, read_only: bool = False) -> Iterator[duckdb.DuckDBPyConnection]:
    """Context-managed DuckDB connection. Initialises schema if missing."""
    if not db_path.exists():
        init_schema(db_path)
    con = duckdb.connect(str(db_path), read_only=read_only)
    try:
        yield con
    finally:
        con.close()


# Convenience helpers ---------------------------------------------------------------


def upsert_source(con: duckdb.DuckDBPyConnection, source: dict) -> None:
    """Insert or update a source. Caller passes a dict matching the sources columns;
    JSON fields can be Python objects and we'll serialize them."""
    row = dict(source)
    for k in ("topical_seed_tags", "discovery_path", "ingest_config"):
        if k in row and not isinstance(row[k], str):
            row[k] = json.dumps(row[k]) if row[k] is not None else None

    cols = list(row.keys())
    placeholders = ", ".join(["?"] * len(cols))
    col_list = ", ".join(cols)
    update_set = ", ".join(f"{c}=excluded.{c}" for c in cols if c != "source_id")

    con.execute(
        f"""
        INSERT INTO sources({col_list}) VALUES ({placeholders})
        ON CONFLICT(source_id) DO UPDATE SET {update_set}
        """,
        [row[c] for c in cols],
    )


def get_source(con: duckdb.DuckDBPyConnection, source_id: str) -> dict | None:
    res = con.execute("SELECT * FROM sources WHERE source_id = ?", [source_id]).fetchone()
    if not res:
        return None
    cols = [d[0] for d in con.description]
    return dict(zip(cols, res))


def list_sources(con: duckdb.DuckDBPyConnection, status: str | None = "active") -> list[dict]:
    if status:
        res = con.execute("SELECT * FROM sources WHERE status = ? ORDER BY topical_cluster, source_id", [status]).fetchall()
    else:
        res = con.execute("SELECT * FROM sources ORDER BY topical_cluster, source_id").fetchall()
    cols = [d[0] for d in con.description]
    return [dict(zip(cols, r)) for r in res]
