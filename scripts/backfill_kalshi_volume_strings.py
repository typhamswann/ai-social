"""
Backfill: rewrite the body string for existing Kalshi swing items so they
don't say "$0 of liquidity". Kalshi uses an orderbook (not AMM), so
`liquidity_dollars` is ~always 0; the real "is alive" signals are
`volume_24h_fp` (USD traded last 24h) and `open_interest_fp` (open USD).

For each item we re-fetch its market by ticker, read the float-precision
volume / open-interest fields, and re-render the body using the new emitter
formula. Also stashes `open_interest` into metrics for downstream queries.

Run: python scripts/backfill_kalshi_volume_strings.py
"""
from __future__ import annotations

import asyncio
import json
import re
from urllib.parse import urlparse

import httpx

from world_context import storage
from world_context.discovery.polymarket_backward_swings import (
    fetch_kalshi_high_signal_markets, _safe_float,
)


def _ticker_from_url(url: str) -> str | None:
    if not url:
        return None
    try:
        path = urlparse(url).path
        m = re.search(r"/markets/([A-Za-z0-9._-]+)", path)
        return m.group(1) if m else None
    except Exception:
        return None


def _render_kalshi_body(title: str, prob_prev: float, prob_now: float,
                         delta: float, vol_24h: float, open_interest: float) -> str:
    direction = "up" if delta > 0 else "down"
    head = (
        f'Kalshi: "{title}" moved '
        f'{int(prob_prev*100)}% → {int(prob_now*100)}% '
        f'({direction} {abs(int(delta*100))}pp in 24h)'
    )
    if vol_24h >= 100:
        tail = f' on ${int(vol_24h):,} of 24h volume.'
    elif open_interest >= 100:
        tail = f' with ${int(open_interest):,} of open interest.'
    elif open_interest > 0 or vol_24h > 0:
        tail = f' on a thin market (${int(max(vol_24h, open_interest)):,} reported).'
    else:
        tail = '.'
    return head + tail


async def main_async() -> None:
    with storage.connect(read_only=True) as con:
        rows = con.execute(
            """
            SELECT item_id, title, body, url, metrics
            FROM items
            WHERE source_id LIKE 'kalshi%' AND url IS NOT NULL
            """
        ).fetchall()
    print(f"Loaded {len(rows)} existing Kalshi items")

    async with httpx.AsyncClient(timeout=30) as client:
        markets = await fetch_kalshi_high_signal_markets(client, max_events=5000)
    by_ticker = {m.get("ticker"): m for m in markets if m.get("ticker")}
    print(f"Live Kalshi markets indexed: {len(by_ticker):,}")

    updates: list[tuple[str, str, str]] = []
    skipped_no_match = 0
    for item_id, title, body, url, metrics_raw in rows:
        ticker = _ticker_from_url(url)
        if not ticker or ticker not in by_ticker:
            skipped_no_match += 1
            continue
        m = by_ticker[ticker]
        try:
            metrics = json.loads(metrics_raw) if isinstance(metrics_raw, str) else (metrics_raw or {})
        except Exception:
            metrics = {}
        prob_prev = float(metrics.get("prob_prev") or 0)
        prob_now = float(metrics.get("prob_now") or 0)
        if prob_prev == 0 and prob_now == 0:
            continue  # nothing to render off
        delta = prob_now - prob_prev
        vol_24h = _safe_float(m.get("volume_24h_fp")) or 0
        oi = _safe_float(m.get("open_interest_fp")) or 0

        new_body = _render_kalshi_body(title, prob_prev, prob_now, delta, vol_24h, oi)
        if new_body == body:
            continue
        # Refresh metrics with the live volume + open_interest
        metrics["volume_24h"] = vol_24h
        metrics["open_interest"] = oi
        new_metrics = json.dumps(metrics)
        updates.append((item_id, new_body, new_metrics))

    print(f"\n{len(updates)} items will be rewritten "
          f"(skipped {skipped_no_match} with no live ticker match)")
    for iid, nb, _ in updates[:6]:
        print(f"  {iid[:16]}  {nb[:120]}")
    if len(updates) > 6:
        print(f"  …and {len(updates) - 6} more")

    if not updates:
        print("nothing to do.")
        return

    with storage.connect() as con:
        for item_id, new_body, new_metrics in updates:
            con.execute(
                "UPDATE items SET body = ?, metrics = ? WHERE item_id = ?",
                [new_body, new_metrics, item_id],
            )
        con.commit()
    print(f"\nUpdated {len(updates)} rows.")


if __name__ == "__main__":
    asyncio.run(main_async())
