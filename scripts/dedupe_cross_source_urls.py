"""
Backfill: delete cross-source RSS URL duplicates from the items table.

Multiple section feeds for the same outlet (NYT HomePage + NYT Business +
NYT World) emit byte-identical `<link>` strings for the same article — three
distinct item_ids but identical content. The ingest path now skips these
on insert; this script cleans up the existing pile.

DuckDB's ART index has been observed to corrupt on bulk DELETEs against
indexed columns, so we open a fresh connection per URL and commit
immediately. Slow but rock-solid.

Run: python scripts/dedupe_cross_source_urls.py [--dry-run]
"""
from __future__ import annotations

import argparse

import duckdb

from world_context.storage import DUCKDB_PATH


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    # Phase 1: list duplicated RSS URLs (read-only)
    con = duckdb.connect(str(DUCKDB_PATH), read_only=True)
    rows = con.execute(
        """
        SELECT i.url
        FROM items i JOIN sources s USING(source_id)
        WHERE i.url IS NOT NULL AND i.url != ''
          AND s.platform = 'rss'
        GROUP BY 1
        HAVING COUNT(*) >= 2
        """
    ).fetchall()
    con.close()
    urls = [r[0] for r in rows]
    print(f"  Duplicate RSS URLs: {len(urls):,}")

    if args.dry_run:
        print("(dry-run — no deletes)")
        return

    # Phase 2: per-URL delete with fresh connection each time
    n_deleted = 0
    n_processed = 0
    for url in urls:
        try:
            con = duckdb.connect(str(DUCKDB_PATH))
            try:
                # Find item_ids for this URL among RSS sources, ordered by
                # captured_at ascending — keep the first, delete the rest.
                ids = con.execute(
                    """
                    SELECT i.item_id FROM items i JOIN sources s USING(source_id)
                    WHERE i.url = ? AND s.platform = 'rss'
                    ORDER BY i.captured_at, i.item_id
                    """,
                    [url],
                ).fetchall()
                if len(ids) < 2:
                    continue
                to_delete = [r[0] for r in ids[1:]]
                marks = ", ".join(["?"] * len(to_delete))
                con.execute(
                    f"DELETE FROM items WHERE item_id IN ({marks})", to_delete
                )
                con.execute("CHECKPOINT")
                n_deleted += len(to_delete)
            finally:
                con.close()
        except Exception as e:
            print(f"  ✗ {url[:80]}: {type(e).__name__}: {str(e)[:80]}")
            # If the index is corrupted again, attempt a checkpoint via a
            # fresh connection then move on
            try:
                con2 = duckdb.connect(str(DUCKDB_PATH))
                con2.execute("CHECKPOINT")
                con2.close()
            except Exception:
                pass
        n_processed += 1
        if n_processed % 25 == 0:
            print(f"  …{n_processed}/{len(urls)} URLs processed, "
                  f"{n_deleted} dupes deleted")

    print(f"\nDeleted {n_deleted:,} duplicate items.")

    # Phase 3: final sanity count
    con = duckdb.connect(str(DUCKDB_PATH), read_only=True)
    remaining = con.execute(
        """
        SELECT COUNT(*) FROM (
          SELECT i.url FROM items i JOIN sources s USING(source_id)
          WHERE s.platform = 'rss' AND i.url IS NOT NULL AND i.url != ''
          GROUP BY 1 HAVING COUNT(*) >= 2
        )
        """
    ).fetchone()[0]
    con.close()
    print(f"Remaining duplicate RSS URLs: {remaining}")


if __name__ == "__main__":
    main()
