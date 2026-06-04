"""
Backfill published_at on items where it's NULL by re-fetching the URL and
parsing the HTML for a publication date.

Targets items from these adapters (where we know we lack dates):
  - yc_company_blogs
  - vc_portfolio_scraper
  - blog_scraper
  - hn_url_follower

For each, fetch the URL, extract the publish date via _html_extract.
If a date is found, UPDATE the row. If not, fall back to captured_at
(so the item becomes visible to streams as "discovered today").

Run:
  python scripts/backfill_published_at.py [--limit 5000] [--dry-run]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from datetime import datetime, timezone

import httpx

from world_context import storage
from world_context.discovery._html_extract import extract_published_at


HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; ai-social-research/0.1)"}


async def fetch_one(client: httpx.AsyncClient, url: str) -> str | None:
    try:
        r = await client.get(url, headers=HEADERS, follow_redirects=True, timeout=15)
        if r.status_code == 200 and "html" in r.headers.get("content-type", "").lower():
            return r.text
    except Exception:
        pass
    return None


async def backfill(limit: int, concurrency: int, dry_run: bool):
    # Pull rows that need backfill
    with storage.connect(read_only=True) as con:
        rows = con.execute(
            """
            SELECT item_id, url, captured_at, provenance
            FROM items
            WHERE published_at IS NULL
              AND url IS NOT NULL AND LENGTH(url) > 10
              AND (provenance LIKE '%yc_company_blogs%'
                   OR provenance LIKE '%vc_portfolio_scraper%'
                   OR provenance LIKE '%blog_scraper%'
                   OR provenance LIKE '%hn_url_follower%')
            LIMIT ?
            """, [limit]
        ).fetchall()
    print(f"Items needing backfill: {len(rows)}")
    if not rows:
        return

    sem = asyncio.Semaphore(concurrency)
    t0 = time.time()
    extracted_dates = []
    fallback_captured = []
    failures = 0
    done = 0

    async with httpx.AsyncClient(timeout=20,
                                  limits=httpx.Limits(max_connections=64)) as client:
        async def one(item_id, url, captured_at, prov):
            nonlocal failures, done
            async with sem:
                html = await fetch_one(client, url)
            done += 1
            if done % 100 == 0:
                rate = done / max(time.time() - t0, 0.1)
                print(f"  {done}/{len(rows)} ({rate:.0f}/s, "
                      f"extracted={len(extracted_dates)}, fallback={len(fallback_captured)}, "
                      f"failures={failures})", flush=True)
            if not html:
                failures += 1
                return
            pub = extract_published_at(html)
            if pub:
                extracted_dates.append((item_id, pub))
            else:
                # Fall back to captured_at — at least this gets the item into streams
                fallback_captured.append((item_id, captured_at))

        await asyncio.gather(*[one(r[0], r[1], r[2], r[3]) for r in rows])

    print()
    print(f"Backfill complete in {time.time() - t0:.0f}s")
    print(f"  Real dates extracted from HTML: {len(extracted_dates)}")
    print(f"  Fall back to captured_at:        {len(fallback_captured)}")
    print(f"  Failed (404 / unreachable):      {failures}")

    if dry_run:
        print("(dry-run; no DB changes)")
        return

    # Apply updates
    with storage.connect() as con:
        for item_id, pub in extracted_dates:
            con.execute(
                "UPDATE items SET published_at = ? WHERE item_id = ?",
                [pub, item_id],
            )
        for item_id, cap in fallback_captured:
            # Use captured_at as fallback (ensures it lands in stream's recency window)
            con.execute(
                "UPDATE items SET published_at = ? WHERE item_id = ?",
                [cap, item_id],
            )
        con.commit()
    print(f"  Updated {len(extracted_dates) + len(fallback_captured)} rows.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=5000)
    ap.add_argument("--concurrency", type=int, default=20)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    asyncio.run(backfill(args.limit, args.concurrency, args.dry_run))


if __name__ == "__main__":
    main()
