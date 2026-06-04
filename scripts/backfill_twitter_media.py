"""Backfill items.metrics.media_attachments for Twitter sources whose tweets
are currently surfaced as Frame B parent items in platform_posts.

Why a focused backfill instead of a full --platforms twitter ingest:
  - There are 273 admitted Twitter sources but only ~60 distinct handles
    surface as link-card parents on the webapp right now. Those are the
    ones whose missing media is user-visible.
  - Default depth_target=500 across 273 sources would be ~$40 on Apify;
    this script targets ~60 sources at depth 200 → ~$3-4 typical.

The Twitter adapter (world_context/adapters/twitter.py) was just updated to
extract `media_attachments` into items.metrics. _persist_items()'s UPDATE
branch overwrites metrics on re-encounter, so a re-fetch populates media for
existing items in place.

Run:
  .venv/bin/python -m scripts.backfill_twitter_media [--depth 200] [--dry-run]
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from world_context import storage  # noqa: E402
from world_context.ingest import _persist_items, _log_run  # noqa: E402
from world_context.adapters.twitter import TwitterAdapter  # noqa: E402


def _surfaced_twitter_source_ids() -> list[str]:
    """Source IDs whose tweets show up as parent_items in platform_posts."""
    with storage.connect(read_only=True) as con:
        rows = con.execute(
            """
            SELECT DISTINCT s.source_id
            FROM platform_posts p
            JOIN items i ON i.item_id = p.triggered_by_item_id
            JOIN sources s ON s.source_id = i.source_id
            WHERE s.platform = 'twitter'
            """
        ).fetchall()
    return [r[0] for r in rows]


def _last_daily_run_twitter_source_ids() -> tuple[list[str], str]:
    """Source IDs touched by the most recent BULK twitter ingest run.

    Picks the latest UTC day with ≥30 distinct twitter sources, EXCLUDING
    today (today's runs are usually this backfill itself, not the daily cron).
    Returns (source_ids, day_iso)."""
    with storage.connect(read_only=True) as con:
        rows = con.execute(
            """
            SELECT DATE_TRUNC('day', ir.started_at) AS d,
                   COUNT(DISTINCT ir.source_id) AS n
            FROM ingest_runs ir
            JOIN sources s ON s.source_id = ir.source_id
            WHERE s.platform = 'twitter'
              AND DATE_TRUNC('day', ir.started_at) < DATE_TRUNC('day', CURRENT_TIMESTAMP)
            GROUP BY d
            HAVING COUNT(DISTINCT ir.source_id) >= 30
            ORDER BY d DESC
            LIMIT 1
            """
        ).fetchall()
        if not rows:
            return [], ""
        day = rows[0][0]
        ids = con.execute(
            """
            SELECT DISTINCT ir.source_id
            FROM ingest_runs ir
            JOIN sources s ON s.source_id = ir.source_id
            WHERE s.platform = 'twitter'
              AND DATE_TRUNC('day', ir.started_at) = ?
            """,
            [day],
        ).fetchall()
    return [r[0] for r in ids], day.isoformat()[:10]


def _fetch_source(adapter: TwitterAdapter, source: dict, depth: int) -> dict:
    t0 = datetime.now(timezone.utc)
    try:
        fetch = adapter.fetch(source, None, depth_target=depth)
        return {"source": source, "fetch": fetch, "t0": t0, "error": None}
    except Exception as e:
        return {"source": source, "fetch": None, "t0": t0, "error": repr(e)}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--depth", type=int, default=200,
                   help="Tweets per source (default 200)")
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--scope", choices=("last-daily-run", "surfaced"),
                   default="last-daily-run",
                   help="last-daily-run: sources touched by the most recent "
                        "bulk daily ingest (≥30 sources). surfaced: sources "
                        "whose tweets currently appear as Frame B parents.")
    p.add_argument("--dry-run", action="store_true",
                   help="Print the source list and exit; no API calls")
    args = p.parse_args()

    if args.scope == "last-daily-run":
        ids, day = _last_daily_run_twitter_source_ids()
        target_ids = set(ids)
        print(f"Scope: last-daily-run  ({day or 'no prior bulk run found'})")
    else:
        target_ids = set(_surfaced_twitter_source_ids())
        print("Scope: surfaced (Frame B parent items)")
    if not target_ids:
        print("No twitter sources matched the chosen scope — nothing to backfill.")
        return 0

    with storage.connect() as con:
        all_sources = storage.list_sources(con, status="active")
    sources = [s for s in all_sources
               if s["platform"] == "twitter" and s["source_id"] in target_ids]

    print(f"Target sources: {len(sources)} (matched from {len(target_ids)} candidates)")
    for s in sources[:10]:
        print(f"  {s['source_id']:36s}  @{s.get('native_handle')}")
    if len(sources) > 10:
        print(f"  … +{len(sources) - 10} more")
    est = len(sources) * args.depth * 0.0003
    print(f"Depth: {args.depth}/source · concurrency: {args.concurrency} · "
          f"est. Apify cost (danek actor): ~${est:.2f}")

    if args.dry_run:
        print("\nDry run — no fetches performed.")
        return 0

    adapter = TwitterAdapter(tweets_per_call=args.depth)
    n_ok = n_err = n_items = n_with_media = 0
    pre_media_count = _count_items_with_media()

    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as ex:
        futures = [ex.submit(_fetch_source, adapter, s, args.depth) for s in sources]
        with storage.connect() as con:
            for fut in as_completed(futures):
                r = fut.result()
                src = r["source"]
                t0 = r["t0"]
                t1 = datetime.now(timezone.utc)
                if r["error"]:
                    n_err += 1
                    _log_run(con, source_id=src["source_id"], started_at=t0,
                             completed_at=t1, status="failed",
                             items_captured=0, fetch=None, error=r["error"])
                    print(f"  ✗ {src['source_id']:36s}  ERROR: {r['error']}")
                    continue
                fetch = r["fetch"]
                items = fetch.items or []
                n_local_media = sum(
                    1 for it in items
                    if (getattr(it, "metrics", None) or {}).get("media_attachments")
                )
                try:
                    n = _persist_items(con, items, src["source_id"])
                    con.execute(
                        "UPDATE sources SET last_ingested_at=? WHERE source_id=?",
                        [t1, src["source_id"]],
                    )
                    con.commit()
                except Exception as e:
                    n_err += 1
                    _log_run(con, source_id=src["source_id"], started_at=t0,
                             completed_at=t1, status="failed",
                             items_captured=0, fetch=None, error=f"persist: {e!r}")
                    print(f"  ✗ {src['source_id']:36s}  PERSIST ERROR: {e!r}")
                    continue
                _log_run(con, source_id=src["source_id"], started_at=t0,
                         completed_at=t1,
                         status=("success" if fetch.depth_check.passed else "partial"),
                         items_captured=n, fetch=fetch, error=fetch.error)
                n_ok += 1
                n_items += n
                n_with_media += n_local_media
                print(f"  ✓ {src['source_id']:36s}  "
                      f"items={n:>4d}  with_media={n_local_media:>3d}")

    post_media_count = _count_items_with_media()
    print(f"\nDone. ok={n_ok}  err={n_err}  items_persisted={n_items}  "
          f"items_with_media_in_batch={n_with_media}")
    print(f"items.metrics.media_attachments rows: "
          f"{pre_media_count} → {post_media_count} "
          f"(+{post_media_count - pre_media_count})")
    return 0


def _count_items_with_media() -> int:
    with storage.connect(read_only=True) as con:
        return con.execute(
            "SELECT COUNT(*) FROM items WHERE metrics LIKE '%media_attachments%'"
        ).fetchone()[0]


if __name__ == "__main__":
    sys.exit(main())
