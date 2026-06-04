"""
Backfill: re-render titles for multi-option Kalshi swing items so each
sub-market's qualifier (yes_sub_title) is in the title string.

Many Kalshi events publish N sub-markets that all share a `title` (e.g.
"When will OpenAI IPO?") with the differentiator in `yes_sub_title`
("Before May 1, 2027"). The original swing emitter only used `title`, so the
LLM saw indistinguishable items. The detector now appends `yes_sub_title`,
but pre-fix items still have the bare title.

This script:
  1. Pulls all kalshi:* items
  2. Looks each ticker up in a single bulk-fetch of open Kalshi markets
  3. If the live market has a yes_sub_title not present in the stored title,
     rewrites the title (and matching prefix in body) accordingly.

Run: python scripts/backfill_kalshi_multi_option_titles.py
"""
from __future__ import annotations

import asyncio
import re
from urllib.parse import urlparse

import httpx

from world_context import storage
from world_context.discovery.polymarket_backward_swings import (
    fetch_kalshi_high_signal_markets,
)


def _ticker_from_url(url: str) -> str | None:
    if not url:
        return None
    try:
        path = urlparse(url).path
        # kalshi market URL: /markets/<TICKER>
        m = re.search(r"/markets/([A-Za-z0-9._-]+)", path)
        return m.group(1) if m else None
    except Exception:
        return None


async def main_async() -> None:
    # 1. Pull existing kalshi items
    with storage.connect(read_only=True) as con:
        rows = con.execute(
            """
            SELECT item_id, title, body, url
            FROM items
            WHERE source_id LIKE 'kalshi%' AND url IS NOT NULL
            """
        ).fetchall()
    print(f"Loaded {len(rows)} existing Kalshi items")

    # 2. Bulk-fetch live Kalshi markets so we can look up ticker → yes_sub_title
    async with httpx.AsyncClient(timeout=30) as client:
        markets = await fetch_kalshi_high_signal_markets(client, max_events=5000)
    by_ticker: dict[str, dict] = {m.get("ticker"): m for m in markets if m.get("ticker")}
    print(f"Live Kalshi markets indexed by ticker: {len(by_ticker):,}")

    # 3. Walk items, decide which need a rewrite
    updates: list[tuple[str, str, str]] = []  # (item_id, new_title, new_body)
    skipped_no_match = 0
    for item_id, title, body, url in rows:
        ticker = _ticker_from_url(url)
        if not ticker:
            continue
        m = by_ticker.get(ticker)
        if not m:
            skipped_no_match += 1
            continue
        base_title = (m.get("title") or "").strip()
        sub = (m.get("yes_sub_title") or "").strip()
        if not base_title:
            continue
        # Render the new title using the same logic the detector now uses
        if sub and sub.lower() not in base_title.lower():
            new_title = f"{base_title} — {sub}"
        else:
            new_title = base_title
        if new_title == title:
            continue
        # Body string also embeds the title in quotes — replace the first
        # occurrence to keep things consistent.
        new_body = body
        if title and f'"{title}"' in body:
            new_body = body.replace(f'"{title}"', f'"{new_title}"', 1)
        updates.append((item_id, new_title, new_body))

    print(f"\n{len(updates)} items will be rewritten "
          f"(skipped {skipped_no_match} with no live ticker match)")
    for iid, nt, _nb in updates[:8]:
        print(f"  {iid[:16]} → {nt[:100]}")
    if len(updates) > 8:
        print(f"  …and {len(updates) - 8} more")

    if not updates:
        print("nothing to do.")
        return

    with storage.connect() as con:
        for item_id, new_title, new_body in updates:
            con.execute(
                "UPDATE items SET title = ?, body = ? WHERE item_id = ?",
                [new_title, new_body, item_id],
            )
        con.commit()
    print(f"\nUpdated {len(updates)} rows.")


if __name__ == "__main__":
    asyncio.run(main_async())
