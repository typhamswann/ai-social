"""
Prediction-market adapters — Polymarket, Manifold, Kalshi.

These are primary sources: each market is a live data point that real people stake real
(or play) money on. Comments on markets often reflect very informed opinion.

Each adapter pulls the most recently active markets (≥ X volume in last 24h) plus their
comments where available.

Polymarket: gamma-api.polymarket.com (REST) + comments via /comments/{market_id}
Manifold:   api.manifold.markets (REST) + comments via /v0/comments
Kalshi:     trading-api.kalshi.com (REST), no public comments

For seed `<platform>:_root_` we pull whole-platform recent activity. For specific
markets we'd use the slug as native_handle.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import httpx

from .base import Adapter, DepthCheck, FetchResult, ItemType, NormalizedItem
from ..links import extract_links


# ── Polymarket ──────────────────────────────────────────────────────────────────

class PolymarketAdapter(Adapter):
    platform = "polymarket"

    def fetch(self, source: dict, since_ts: datetime | None = None, *, depth_target: int | None = None) -> FetchResult:
        with httpx.Client(timeout=30) as client:
            # Recent active markets
            r = client.get(
                "https://gamma-api.polymarket.com/markets",
                params={"limit": 50, "active": "true", "closed": "false", "order": "volume24hr", "ascending": "false"},
            )
            r.raise_for_status()
            markets = r.json() or []

        items: list[NormalizedItem] = []
        for m in markets:
            mid = str(m.get("id"))
            published = _parse(m.get("createdAt"))
            if since_ts and published and published < since_ts:
                continue
            body = (m.get("description") or "").strip()
            items.append(NormalizedItem(
                item_id=NormalizedItem.make_id(source["source_id"], mid),
                source_id=source["source_id"],
                native_id=mid,
                item_type=ItemType.MARKET,
                title=m.get("question"),
                body=body,
                url=f"https://polymarket.com/event/{m.get('slug', mid)}",
                published_at=published,
                metrics={
                    "volume24hr": _safe_float(m.get("volume24hr")),
                    "liquidity": _safe_float(m.get("liquidity")),
                    "outcomePrices": m.get("outcomePrices"),
                    "endDate": m.get("endDate"),
                },
                links_out=extract_links(body),
                provenance={"adapter": "polymarket", "fetched_at": _now_iso()},
            ))

        passed = len(items) >= 25
        return FetchResult(
            items=items,
            depth_check=DepthCheck(
                passed=passed,
                reason=f"captured {len(items)} active Polymarket markets",
                expected_min=25,
                actual=len(items),
            ),
        )


# ── Manifold ────────────────────────────────────────────────────────────────────

class ManifoldAdapter(Adapter):
    platform = "manifold"

    def fetch(self, source: dict, since_ts: datetime | None = None, *, depth_target: int | None = None) -> FetchResult:
        with httpx.Client(timeout=30) as client:
            r = client.get("https://api.manifold.markets/v0/markets", params={"limit": 100, "sort": "last-bet-time"})
            r.raise_for_status()
            markets = r.json() or []

        items: list[NormalizedItem] = []
        for m in markets:
            mid = m.get("id")
            if not mid:
                continue
            published = _parse_unix(m.get("createdTime"))
            if since_ts and published and published < since_ts:
                continue
            mbody = (m.get("textDescription") or "").strip()
            items.append(NormalizedItem(
                item_id=NormalizedItem.make_id(source["source_id"], mid),
                source_id=source["source_id"],
                native_id=mid,
                item_type=ItemType.MARKET,
                author_handle=m.get("creatorUsername"),
                title=m.get("question"),
                body=mbody,
                url=m.get("url", ""),
                published_at=published,
                metrics={
                    "probability": m.get("probability"),
                    "volume": m.get("volume"),
                    "uniqueBettorCount": m.get("uniqueBettorCount"),
                    "closeTime": m.get("closeTime"),
                },
                links_out=extract_links(mbody),
                provenance={"adapter": "manifold", "fetched_at": _now_iso()},
            ))

        passed = len(items) >= 50
        return FetchResult(
            items=items,
            depth_check=DepthCheck(
                passed=passed,
                reason=f"captured {len(items)} Manifold markets",
                expected_min=50,
                actual=len(items),
            ),
        )


# ── Kalshi ──────────────────────────────────────────────────────────────────────

class KalshiAdapter(Adapter):
    """Kalshi adapter — uses /events with nested markets.

    The /markets endpoint returns raw market legs which on Kalshi includes giant
    MULTIGAME parlays whose titles are comma-concatenated and uninformative. The
    /events endpoint groups markets into the user-facing "events" with categories
    (Elections, Climate, Science and Technology, World, etc.) and human titles.
    """
    platform = "kalshi"

    def fetch(self, source: dict, since_ts: datetime | None = None, *, depth_target: int | None = None) -> FetchResult:
        items: list[NormalizedItem] = []
        with httpx.Client(timeout=30) as client:
            cursor: str | None = None
            pages = 0
            while pages < 5:                              # cap pagination
                params = {"status": "open", "limit": 200, "with_nested_markets": "true"}
                if cursor:
                    params["cursor"] = cursor
                r = client.get("https://api.elections.kalshi.com/trade-api/v2/events", params=params)
                try:
                    r.raise_for_status()
                except httpx.HTTPStatusError:
                    break
                data = r.json()
                events = data.get("events", [])
                if not events:
                    break
                for e in events:
                    et = e.get("event_ticker") or e.get("ticker")
                    if not et:
                        continue
                    body = (e.get("subtitle") or e.get("mutually_exclusive") or "").strip() if isinstance(e.get("subtitle"), str) else ""
                    sub_markets = e.get("markets") or []
                    # Roll up market-level metrics for the event row
                    total_volume = sum(m.get("volume") or 0 for m in sub_markets)
                    items.append(NormalizedItem(
                        item_id=NormalizedItem.make_id(source["source_id"], et),
                        source_id=source["source_id"],
                        native_id=et,
                        item_type=ItemType.MARKET,
                        title=e.get("title"),
                        body=body,
                        url=f"https://kalshi.com/markets/{et}",
                        published_at=None,
                        metrics={
                            "category": e.get("category"),
                            "market_count": len(sub_markets),
                            "total_volume": total_volume,
                            "series_ticker": e.get("series_ticker"),
                        },
                        provenance={"adapter": "kalshi", "endpoint": "events", "fetched_at": _now_iso()},
                    ))
                cursor = data.get("cursor")
                if not cursor:
                    break
                pages += 1

        passed = len(items) >= 30
        return FetchResult(
            items=items,
            depth_check=DepthCheck(
                passed=passed,
                reason=f"captured {len(items)} Kalshi events",
                expected_min=30,
                actual=len(items),
            ),
        )


# ── helpers ─────────────────────────────────────────────────────────────────────

def _parse(s: str | None) -> datetime | None:
    if not s:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except Exception:
        return None


def _parse_unix(ms: int | None) -> datetime | None:
    if not ms:
        return None
    try:
        return datetime.fromtimestamp(ms / 1000, tz=timezone.utc)
    except Exception:
        return None


def _safe_float(v: Any) -> float | None:
    try:
        return float(v) if v is not None else None
    except Exception:
        return None


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()
