"""
Ingest orchestrator — runs adapters across all active sources, persists items, logs
ingest_runs (with depth-check results), and surfaces failures loudly.

Two modes:
  - `full`: runs every active source's adapter once
  - `incremental`: only sources whose `last_ingested_at` is older than freshness_target

Scheduling-aware but not schedule-driven — this module is invoked by a cron / by the
user. The actual scheduling lives in a thin shell wrapper (out of scope for v1).

Usage:
    python -m world_context.ingest --mode incremental
    python -m world_context.ingest --mode full --platforms reddit,hn,arxiv
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import urlparse, urlunparse

import duckdb

from . import storage, registry
from .adapters import route_for_platform
from .adapters.base import FetchResult


# Default HTTP-fetch parallelism for run_ingest. The per-source loop is
# network-bound (feedparser + HTTP), so threading scales well up to where
# remote feeds start rate-limiting. 16 is conservative and matches what
# yc_company_blogs.py uses.
DEFAULT_INGEST_CONCURRENCY = 16


def _canonical_url(url: str | None) -> str | None:
    """Cheap, conservative URL canonicalization for cross-source dedupe.

    Lowercases host, strips leading www., drops fragment + trailing slash.
    Leaves query params intact (some sites use ?id=N as the article id).
    Returns None for missing / unparseable URLs (those skip URL dedupe).
    """
    if not url:
        return None
    try:
        p = urlparse(url.strip())
        if not p.scheme or not p.netloc:
            return None
        host = p.netloc.lower()
        if host.startswith("www."):
            host = host[4:]
        path = p.path.rstrip("/")
        return urlunparse((p.scheme.lower(), host, path, p.params, p.query, ""))
    except Exception:
        return None


def _due_for_refresh(source: dict, mode: str) -> bool:
    if mode == "full":
        return True
    last = source.get("last_ingested_at")
    if not last:
        return True
    target_h = source.get("freshness_target_h") or 24
    if isinstance(last, str):
        try:
            last = datetime.fromisoformat(last)
        except Exception:
            return True
    if last.tzinfo is None:
        last = last.replace(tzinfo=timezone.utc)
    return datetime.now(timezone.utc) - last > timedelta(hours=target_h)


def _persist_items(con: duckdb.DuckDBPyConnection, items: list, source_id: str) -> int:
    """Persist items with item_id dedupe within the batch.

    DuckDB's `ON CONFLICT DO UPDATE` raises a fatal internal error when the same item_id
    appears twice in the same transaction (observed with pinned-post duplicates from
    Apify actors). We dedupe in Python to keep that off DuckDB's plate.
    """
    seen: set[str] = set()
    n = 0
    # Pre-check which item_ids already exist to avoid the ON CONFLICT DO UPDATE
    # path which can fatally crash DuckDB on duplicate-key INTERNAL errors.
    candidate_ids = []
    rows_data = []
    for it in items:
        row = it.to_db_row()
        if row["item_id"] in seen:
            continue
        seen.add(row["item_id"])
        candidate_ids.append(row["item_id"])
        rows_data.append(row)
    existing_ids: set[str] = set()
    if candidate_ids:
        # Batch existence check
        marks = ", ".join(["?"] * len(candidate_ids))
        existing_ids = {r[0] for r in con.execute(
            f"SELECT item_id FROM items WHERE item_id IN ({marks})", candidate_ids
        ).fetchall()}
    # Cross-source URL dedupe: a single article syndicated by multiple RSS
    # section feeds (e.g. NYT HomePage + NYT Business + NYT World) emits
    # distinct item_ids with byte-identical `<link>` strings. Restricted to
    # cross-source matches (source_id != current) so podcast adapters that
    # reuse a show-homepage URL across episodes are unaffected.
    raw_urls = [r.get("url") for r in rows_data if r.get("url")]
    existing_urls: set[str] = set()
    if raw_urls:
        marks = ", ".join(["?"] * len(raw_urls))
        existing_urls = {r[0] for r in con.execute(
            f"SELECT url FROM items WHERE url IN ({marks}) AND source_id != ?",
            raw_urls + [source_id],
        ).fetchall()}
    for row in rows_data:
        try:
            if row["item_id"] in existing_ids:
                # UPDATE volatile fields. Specifically NOT touched on
                # re-encounter:
                #   - first_seen_at  (analytic ground-truth: when the
                #                     row was first inserted; immutable)
                #   - provenance      (records the FIRST ingest's adapter
                #                     metadata. Overwriting it loses the
                #                     historical record.)
                # captured_at IS updated — that field's semantics is
                # "last time the ingest pipeline saw this item in its
                # source", which IS the right thing to bump on re-encounter.
                #
                # body is updated CONDITIONALLY — only when the new body is
                # not significantly shorter than the existing one. Several
                # post-ingest enrichers (podcast_transcript_harvest,
                # podcast_namespace_transcript, podcast_yt_caption,
                # substack_insights) replace the original RSS body with a
                # full transcript or extracted insights. Letting the next
                # plain RSS re-fetch overwrite that with show notes destroys
                # a lot of work. The 0.5 ratio is conservative — small
                # adapter-side body revisions still propagate, but a
                # 50k-char transcript can't be replaced by a 4k-char show
                # notes blob.
                con.execute(
                    """UPDATE items SET
                        body = CASE
                            WHEN LENGTH(?) >= LENGTH(body) * 0.5 THEN ?
                            ELSE body
                        END,
                        metrics = CASE
                            WHEN LENGTH(?) >= LENGTH(body) * 0.5 THEN ?
                            ELSE metrics  -- preserve transcript_chars / show_notes
                        END,
                        links_out = ?,
                        topic_tags = COALESCE(topic_tags, NULL),
                        url = CASE
                            WHEN COALESCE(?, '') != '' THEN ?
                            ELSE url
                        END,
                        captured_at = CURRENT_TIMESTAMP
                       WHERE item_id = ?""",
                    [row["body"], row["body"],
                     row["body"], row["metrics"],
                     row["links_out"],
                     row.get("url"), row.get("url"),
                     row["item_id"]],
                )
            else:
                # URL dedupe: skip if the same article URL is already in items
                # under a *different* source (cross-source RSS syndication).
                row_url = row.get("url")
                if row_url and row_url in existing_urls:
                    continue
                # Build INSERT with first_seen_at = CURRENT_TIMESTAMP
                # explicitly so the row is self-documenting at insert time.
                base_cols = list(row.keys())
                base_placeholders = ", ".join(["?"] * len(base_cols))
                con.execute(
                    f"INSERT INTO items({', '.join(base_cols)}, first_seen_at) "
                    f"VALUES ({base_placeholders}, CURRENT_TIMESTAMP)",
                    [row[c] for c in base_cols],
                )
            n += 1
        except Exception as e:
            print(f"[ingest] persist failure for item in {source_id}: {e!r}")
    con.commit()
    return n


def _log_run(
    con: duckdb.DuckDBPyConnection,
    *,
    source_id: str,
    started_at: datetime,
    completed_at: datetime,
    status: str,
    items_captured: int,
    fetch: FetchResult | None,
    error: str | None,
) -> None:
    run_id = uuid.uuid4().hex
    depth_passed = bool(fetch.depth_check.passed) if fetch else False
    depth_detail = json.dumps(fetch.depth_check.to_dict()) if fetch else None
    cost_call_ids = json.dumps(fetch.cost_call_ids) if fetch else "[]"
    con.execute(
        """
        INSERT INTO ingest_runs(run_id, source_id, started_at, completed_at, status,
                                items_captured, depth_check_passed, depth_check_detail,
                                error, cost_call_ids)
        VALUES (?,?,?,?,?,?,?,?,?,?)
        """,
        [run_id, source_id, started_at, completed_at, status, items_captured,
         depth_passed, depth_detail, error, cost_call_ids],
    )
    con.commit()


def _fetch_one_source(*, source: dict, mode: str,
                       since_ts: datetime | None,
                       depth_target: int | None) -> dict:
    """Run the (network-bound) adapter.fetch() for a single source.

    Pure-function form so a ThreadPoolExecutor can run many of these in
    parallel. Returns a dict the main thread feeds into the serial DB
    write phase. Does NOT touch the DB."""
    if not _due_for_refresh(source, mode):
        return {"source": source, "skipped": True, "reason": "not due"}
    adapter_cls = route_for_platform(source["platform"])
    if not adapter_cls:
        return {"source": source, "skipped": True, "reason": "no adapter"}
    adapter = adapter_cls()
    t0 = datetime.now(timezone.utc)
    try:
        if depth_target is not None:
            fetch = adapter.fetch(source, since_ts, depth_target=depth_target)
        else:
            fetch = adapter.fetch(source, since_ts)
        return {"source": source, "fetch": fetch, "t0": t0, "error": None}
    except Exception as e:
        return {"source": source, "fetch": None, "t0": t0, "error": repr(e)}


def run_ingest(*, mode: str = "incremental", platforms: list[str] | None = None,
               source_role: str | None = None,
               since_ts: datetime | None = None, max_sources: int | None = None,
               depth_target: int | None = None,
               concurrency: int = DEFAULT_INGEST_CONCURRENCY,
               verbose: bool = True) -> dict[str, Any]:
    """Run adapters across active sources, parallelizing the HTTP-fetch.

    Architecture: each source's adapter.fetch() runs on a thread-pool
    worker (network-bound, scales linearly with concurrency). The main
    thread serializes _persist_items() + ingest_runs writes through the
    single DuckDB connection (DuckDB is single-writer; cross-thread DB
    use is unsafe).

    Output ordering is finish-order, not submit-order — feeds that
    return faster print first. Functionality is otherwise identical to
    the previous serial loop."""
    storage.init_schema()
    summary = {"sources_attempted": 0, "sources_succeeded": 0, "sources_failed": 0,
               "items_captured": 0, "depth_failures": 0}
    with storage.connect() as con:
        sources = storage.list_sources(con, status="active")
        if platforms:
            sources = [s for s in sources if s["platform"] in platforms]
        if source_role:
            sources = [s for s in sources if s.get("source_role") == source_role]
        if max_sources:
            sources = sources[:max_sources]

        # ── Phase 1: parallel HTTP fetch ─────────────────────────────
        # Each worker handles _due_for_refresh + adapter routing + HTTP
        # in isolation. No DB writes here.
        with ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
            futures = [
                ex.submit(_fetch_one_source, source=s, mode=mode,
                          since_ts=since_ts, depth_target=depth_target)
                for s in sources
            ]
            # ── Phase 2: serial DB write (main thread) ───────────────
            for fut in as_completed(futures):
                r = fut.result()
                source = r["source"]
                if r.get("skipped"):
                    if verbose and r.get("reason") == "no adapter":
                        print(f"[skip] no adapter for {source['source_id']}")
                    continue
                t0 = r["t0"]
                t1 = datetime.now(timezone.utc)
                summary["sources_attempted"] += 1
                if r["error"] is not None:
                    summary["sources_failed"] += 1
                    _log_run(con, source_id=source["source_id"], started_at=t0,
                             completed_at=t1, status="failed", items_captured=0,
                             fetch=None, error=r["error"])
                    if verbose:
                        print(f"  ✗ {source['source_id']:36s}  ERROR: {r['error']}")
                    continue
                fetch = r["fetch"]
                try:
                    items_n = _persist_items(con, fetch.items, source["source_id"])
                    con.execute(
                        "UPDATE sources SET last_ingested_at=? WHERE source_id=?",
                        [t1, source["source_id"]],
                    )
                    con.commit()
                except Exception as e:
                    summary["sources_failed"] += 1
                    _log_run(con, source_id=source["source_id"], started_at=t0,
                             completed_at=t1, status="failed", items_captured=0,
                             fetch=None, error=f"persist failed: {e!r}")
                    if verbose:
                        print(f"  ✗ {source['source_id']:36s}  PERSIST ERROR: {e!r}")
                    continue
                status = "success" if fetch.depth_check.passed else "partial"
                _log_run(con, source_id=source["source_id"], started_at=t0,
                         completed_at=t1, status=status, items_captured=items_n,
                         fetch=fetch, error=fetch.error)
                summary["sources_succeeded"] += 1
                summary["items_captured"] += items_n
                if not fetch.depth_check.passed:
                    summary["depth_failures"] += 1
                if verbose:
                    flag = "✓" if fetch.depth_check.passed else "⚠"
                    print(f"  {flag} {source['source_id']:36s}  items={items_n:>4d}  {fetch.depth_check.reason}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run world-context ingest")
    parser.add_argument("--mode", choices=("full", "incremental"), default="incremental")
    parser.add_argument("--platforms", default=None, help="Comma-separated subset, e.g. 'hn,arxiv'")
    parser.add_argument("--source-role", default=None,
                        help="Optional source_role filter (e.g. 'broadcast' to scope to broadcast-tagged sources)")
    parser.add_argument("--max-sources", type=int, default=None)
    parser.add_argument("--depth-target", type=int, default=None,
                        help="Per-source items-per-fetch cap (e.g. 15 for Twitter broadcast daily)")
    parser.add_argument("--since", default=None, help="ISO8601 minimum published_at")
    parser.add_argument("--concurrency", type=int, default=DEFAULT_INGEST_CONCURRENCY,
                        help=f"Parallel HTTP fetches (default: {DEFAULT_INGEST_CONCURRENCY}). "
                             "Set to 1 to disable parallelism.")
    args = parser.parse_args()
    platforms = args.platforms.split(",") if args.platforms else None
    since_ts = datetime.fromisoformat(args.since) if args.since else None
    summary = run_ingest(mode=args.mode, platforms=platforms,
                         source_role=args.source_role,
                         since_ts=since_ts, max_sources=args.max_sources,
                         depth_target=args.depth_target,
                         concurrency=args.concurrency)
    print()
    print(f"sources_attempted: {summary['sources_attempted']}")
    print(f"sources_succeeded: {summary['sources_succeeded']}  (depth-failures: {summary['depth_failures']})")
    print(f"sources_failed:    {summary['sources_failed']}")
    print(f"items_captured:    {summary['items_captured']}")


if __name__ == "__main__":
    main()
