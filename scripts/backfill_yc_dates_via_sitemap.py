"""
Re-date YC company-blog items that currently use the captured_at fallback.

Most YC startups run Next.js / React blogs that render their dates client-side
— so the HTML extractor never finds them and the scraper falls back to
`captured_at`. The result is ~1,600 items that look like 'today' to the stream
selector but are often years old.

This script fixes that:
  1. Find all items where source_id LIKE 'yc:%' and published_at == captured_at
  2. Group by domain, fetch each domain's sitemap.xml (cached)
  3. For each item, look up its URL in the sitemap → real lastmod date
  4. Items with no sitemap match get pushed to a far-past sentinel
     (captured_at - 365d) so they exit the stream's recency window but
     remain available via similarity retrieval.

Cost: $0. Wall: ~5-10 min for ~1,150 unique domains at concurrency=16.
"""
from __future__ import annotations

import asyncio
import json
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from urllib.parse import urlparse

import httpx

from world_context import storage
from world_context.discovery._sitemap import fetch_sitemap_dates, lookup_url


SENTINEL_DAYS = 365
CONCURRENCY = 16


def _load_targets() -> list[tuple[str, str, str, datetime]]:
    """Return list of (item_id, url, source_id, captured_at) tuples for all
    items where published_at == captured_at (the fallback signal) for source
    families known to suffer from the Next.js / client-rendered date bug."""
    with storage.connect(read_only=True) as con:
        rows = con.execute(
            """
            SELECT item_id, url, source_id, captured_at
            FROM items
            WHERE (
                source_id LIKE 'yc:%'
                OR source_id LIKE 'vc_co:%'
                OR source_id LIKE 'vc_portfolio:%'
                OR source_id LIKE 'web_blog:%'
            )
              AND published_at = captured_at
              AND url IS NOT NULL
            ORDER BY captured_at DESC
            """
        ).fetchall()
    return [(r[0], r[1], r[2], r[3]) for r in rows]


async def _resolve_one(client: httpx.AsyncClient, url: str,
                        domain_locks: dict[str, asyncio.Lock]) -> datetime | None:
    """Look up `url` in its domain's sitemap. Returns None if not found."""
    try:
        domain = urlparse(url).netloc.lower().replace("www.", "")
    except Exception:
        return None
    if not domain:
        return None
    sitemap_map = await fetch_sitemap_dates(client, domain)
    return lookup_url(sitemap_map, url)


async def main_async() -> None:
    targets = _load_targets()
    print(f"Loaded {len(targets):,} fallback YC items to re-date")

    # Group by domain for sitemap-fetch efficiency reporting
    by_domain: dict[str, int] = defaultdict(int)
    for _, url, _, _ in targets:
        try:
            d = urlparse(url).netloc.lower().replace("www.", "")
            by_domain[d] += 1
        except Exception:
            pass
    print(f"Spread across {len(by_domain):,} unique domains "
          f"(avg {len(targets)/max(len(by_domain),1):.1f} items/domain)")

    sem = asyncio.Semaphore(CONCURRENCY)
    domain_locks: dict[str, asyncio.Lock] = {}

    resolved: dict[str, datetime] = {}  # item_id → real_date
    sentinel: dict[str, datetime] = {}  # item_id → captured_at - 365d
    fail_count = [0]
    t0 = time.time()
    done = [0]

    async with httpx.AsyncClient(
        timeout=20,
        limits=httpx.Limits(max_connections=64, max_keepalive_connections=32),
    ) as client:
        async def one(item_id, url, captured_at):
            async with sem:
                try:
                    dt = await _resolve_one(client, url, domain_locks)
                except Exception:
                    dt = None
            if dt:
                resolved[item_id] = dt
            else:
                # Push to far-past so it exits the recency window
                if isinstance(captured_at, datetime):
                    sentinel[item_id] = captured_at - timedelta(days=SENTINEL_DAYS)
                else:
                    sentinel[item_id] = datetime.now(timezone.utc) - timedelta(days=SENTINEL_DAYS)
                fail_count[0] += 1
            done[0] += 1
            if done[0] % 200 == 0:
                rate = done[0] / max(time.time() - t0, 0.1)
                print(f"  {done[0]:,}/{len(targets):,} "
                      f"({rate:.0f}/s, resolved={len(resolved)}, sentinel={fail_count[0]})",
                      flush=True)

        await asyncio.gather(*[one(iid, u, cap) for iid, u, _, cap in targets])

    print(f"\n  Resolved via sitemap:  {len(resolved):,}")
    print(f"  Pushed to sentinel:    {len(sentinel):,}")

    # Apply updates
    print("\nApplying updates to DB…")
    n_updated = 0
    with storage.connect() as con:
        for item_id, dt in resolved.items():
            con.execute(
                "UPDATE items SET published_at = ? WHERE item_id = ?",
                [dt, item_id],
            )
            n_updated += 1
        for item_id, dt in sentinel.items():
            con.execute(
                "UPDATE items SET published_at = ? WHERE item_id = ?",
                [dt, item_id],
            )
            n_updated += 1
        con.commit()
    print(f"  Updated {n_updated:,} rows")

    # Spot-check distribution
    print("\nNew published_at distribution for re-dated items:")
    with storage.connect(read_only=True) as con:
        rows = con.execute(
            f"""
            SELECT
                CASE
                    WHEN DATE(published_at) >= DATE(CURRENT_TIMESTAMP) - INTERVAL '7 days' THEN '<= 7 days old'
                    WHEN DATE(published_at) >= DATE(CURRENT_TIMESTAMP) - INTERVAL '30 days' THEN '8-30 days'
                    WHEN DATE(published_at) >= DATE(CURRENT_TIMESTAMP) - INTERVAL '90 days' THEN '31-90 days'
                    WHEN DATE(published_at) >= DATE(CURRENT_TIMESTAMP) - INTERVAL '365 days' THEN '91-365 days'
                    ELSE '> 1 year (incl. sentinel)'
                END AS bucket,
                COUNT(*) AS n
            FROM items
            WHERE item_id = ANY(?)
            GROUP BY 1 ORDER BY 2 DESC
            """,
            [list(resolved.keys()) + list(sentinel.keys())],
        ).fetchall()
    for b, n in rows:
        print(f"  {b:<28} {n:>5}")


if __name__ == "__main__":
    asyncio.run(main_async())
