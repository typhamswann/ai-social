"""
Polymarket + Kalshi backward-looking swing detector.

Polymarket: paginates the gamma API for ALL active markets (not just top 200),
then uses the CLOB price-history endpoint per market to compute 24h trajectory.

Kalshi: fetches all open markets (paginated). Kalshi uniquely exposes
`last_price_dollars` AND `previous_price_dollars` directly on each market —
no per-market history call needed for 24h swing detection.

Filters applied (catches real news-driven moves, not resolution-convergence
or sports noise):
  1. Drop markets with endDate / close_time within FILTER_RESOLUTION_H (default
     48h). These mostly snap to 0 or 1 as the world resolves.
  2. Both prob_prev AND prob_now must be in [PROB_FLOOR, PROB_CEILING] (default
     5%-95%). Swings between non-trivial probabilities — not snapping to certainty.
  3. Skip ticker / title patterns matching sports / weather / crypto-price
     barriers / parlays.

Free (both APIs are public, unauthenticated).

Run:
  python -m world_context.discovery.polymarket_backward_swings \\
      [--min-delta 0.10] [--min-volume 50000] [--include-kalshi]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from datetime import datetime, timezone
from urllib.parse import urlparse

import httpx

from .. import storage
from ..adapters.base import NormalizedItem, ItemType


GAMMA_URL = "https://gamma-api.polymarket.com/markets"
CLOB_HISTORY_URL = "https://clob.polymarket.com/prices-history"
KALSHI_URL = "https://api.elections.kalshi.com/trade-api/v2/markets"


# ── Filtering knobs ─────────────────────────────────────────────────────────

# Drop markets resolving within this many hours (price-convergence noise).
FILTER_RESOLUTION_H = 48

# Both prob_now AND prob_prev must lie in [floor, ceiling] for the swing to count.
PROB_FLOOR = 0.05
PROB_CEILING = 0.95

# Ticker / title patterns that match sports / weather / crypto-price-barrier / parlay markets.
# Polymarket uses descriptive titles, Kalshi uses ticker prefixes — we apply both.
SKIP_TITLE_PATTERNS = [
    # Sports
    r"\b(NBA|NFL|NHL|MLB|MLS|UFC|tennis|cricket|IPL|EPL|La Liga|Serie A)\b",
    r"\b(Madrid Open|Wimbledon|Saint-Malo|La Bisbal|Ostrava|Cagliari|Saratoga|Astana|Hamburg|Roland)\b",
    r"\b(LoL|Dota|CSGO|Esports|esports|League of Legends)\b",
    r"\b(Lakers|Celtics|Knicks|Warriors|Yankees|Dodgers|Heat|Magic|Pistons)\b",
    r"\bvs\.?\s+\w+\b.*\b(Game|Match|Series|Round|Quarterfinal|Semifinal|Final)\b",
    # Generic "X vs. Y" titles with no question mark — almost always sports
    # head-to-heads on Polymarket (e.g. "Valencia vs. Panathinaikos",
    # "Al Hilal Saudi Club vs. Damac Saudi Club: O/U 1.5"). Question-shaped
    # titles like "Will A vs. B happen?" are not caught (the ? is the gate).
    r"^[^?]*\bvs\.?\s+[A-Z][^?]*$",
    # Sports betting jargon: "O/U 1.5" (over/under), "+3.5 spread", etc.
    r"\bO/U\s*\d",
    r"[+\-]\d+\.\d+\s*(spread|line|points)?\b",
    # Common European football clubs / leagues that appear without league name
    r"\b(Saudi Club|FC Barcelona|Real Madrid|Manchester|Liverpool|Arsenal|"
    r"Chelsea|Tottenham|Atletico|Juventus|Inter Milan|AC Milan|Bayern|"
    r"Dortmund|PSG|Atalanta|Napoli|Roma|Lazio|Sevilla|Valencia|Villarreal|"
    r"Panathinaikos|Olympiacos|Galatasaray|Fenerbahce|Besiktas|Ajax|"
    r"Feyenoord|PSV|Porto|Benfica|Sporting|Celtic|Rangers)\b",
    # Crypto price barriers
    r"\b(Bitcoin|Ethereum|Solana|BTC|ETH|SOL|crypto)\b.*\$\d",
    r"\bWill the price of \w+ be (above|below) \$",
    # Weather / temperature
    r"\b(temperature|weather|rain|snow|hurricane)\b.*\b\d{1,3}°",
    r"\bhighest temperature\b",
    # Tweet count, stream count, follower count brackets — meaningless
    r"\b\d+-\d+ (tweets?|posts?|followers|streams)\b",
    r"\bElon Musk post \d+",
    # Will X happen by <date> markets that resolve quickly
    r"\bby (April|May|June|July|August|September) \d+, 202[56]\?$",
]
SKIP_TITLE_RE = re.compile("|".join(SKIP_TITLE_PATTERNS), re.IGNORECASE)

# Kalshi sports / parlay ticker prefixes
KALSHI_SKIP_TICKER_PREFIXES = (
    "KXMVE",          # multi-game extended (sports parlays)
    "KXMLBPTS",       # MLB
    "KXNBAPTS",       # NBA
    "KXNHLPTS",       # NHL
    "KXNFLPTS",       # NFL
    "KXMLB",          # MLB
    "KXNBA",          # NBA
    "KXNHL",          # NHL
    "KXNFL",          # NFL
    "KXNCAA",         # college sports (catches KXNCAAF, KXNCAAM, KXNCAAW…)
    "KXMARMAD",       # men's March Madness
    "KXWMARMAD",      # women's March Madness
    "KXSHAI",         # Shai Gilgeous-Alexander player props
    "KXSPORTSOWNER",  # sports team ownership trivia
    "KXEPL",          # EPL
    "KXMLS",          # MLS
    "KXPGA",          # golf
    "KXTENNIS",       # tennis
    "KXUFC",          # UFC
    "KXBOX",          # boxing
    "KXTOUR",         # tour de france etc.
    "KXMVECROSS",     # cross-category sports
    "KXRYDERCUP",     # Ryder Cup golf
    "KXNEXTTEAM",     # NFL/NBA player "next team" trade markets
)


async def fetch_active_markets(client: httpx.AsyncClient,
                                 max_markets: int = 1500,
                                 page_size: int = 500) -> list[dict]:
    """Paginated fetch of all active Polymarket markets, ordered by 24h volume desc."""
    all_markets = []
    offset = 0
    while offset < max_markets:
        r = await client.get(
            GAMMA_URL,
            params={"limit": page_size, "offset": offset,
                    "active": "true", "closed": "false",
                    "order": "volume24hr", "ascending": "false"},
            timeout=30,
        )
        if r.status_code != 200:
            break
        page = r.json() or []
        if not page:
            break
        all_markets.extend(page)
        offset += page_size
        if len(page) < page_size:
            break  # last page
    return all_markets[:max_markets]


async def fetch_price_history(client: httpx.AsyncClient, token_id: str,
                               interval: str = "1d", fidelity: int = 60) -> list[dict]:
    """Returns list of {t (unix), p (YES probability 0..1)}."""
    try:
        r = await client.get(
            CLOB_HISTORY_URL,
            params={"market": token_id, "interval": interval, "fidelity": fidelity},
            timeout=20,
        )
        if r.status_code != 200:
            return []
        return r.json().get("history", []) or []
    except Exception:
        return []


def _yes_token_id(market: dict) -> str | None:
    """Extract the YES-side token id (index 0 by convention)."""
    raw = market.get("clobTokenIds")
    if not raw:
        return None
    try:
        ids = json.loads(raw) if isinstance(raw, str) else raw
        if isinstance(ids, list) and len(ids) >= 1:
            return str(ids[0])
    except Exception:
        return None
    return None


def _safe_float(x) -> float | None:
    if x is None:
        return None
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _swing_from_history(history: list[dict], now_ts: int, lookback_h: int = 24) -> dict | None:
    """Given hourly price history, find the max swing within the last `lookback_h` hours.

    Returns {prob_now, prob_prev, max_delta, direction, prev_at} or None if no
    history.
    """
    if not history:
        return None
    cutoff = now_ts - lookback_h * 3600
    in_window = [h for h in history if h.get("t", 0) >= cutoff]
    if len(in_window) < 2:
        return None
    # Latest point = prob_now
    in_window.sort(key=lambda x: x["t"])
    prob_now = in_window[-1]["p"]
    # Earliest point in window = prob_prev (24h-ago equivalent)
    prob_prev = in_window[0]["p"]
    if prob_now is None or prob_prev is None:
        return None
    # Also compute the MAX swing within the window — for markets that whipsawed
    max_swing = abs(prob_now - prob_prev)
    extreme_p = prob_prev
    for h in in_window:
        if abs(prob_now - h["p"]) > max_swing:
            max_swing = abs(prob_now - h["p"])
            extreme_p = h["p"]
    return {
        "prob_now": prob_now,
        "prob_prev": prob_prev,
        "delta_24h": prob_now - prob_prev,
        "max_swing_in_window": max_swing,
        "extreme_p_in_window": extreme_p,
        "prev_at": in_window[0]["t"],
        "n_points": len(in_window),
    }


def _parse_iso_dt(s: str | None) -> datetime | None:
    if not s:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except Exception:
        return None


def _hours_to_resolution(end_date_str: str | None) -> float | None:
    dt = _parse_iso_dt(end_date_str)
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return (dt - datetime.now(timezone.utc)).total_seconds() / 3600


def _passes_filters(*, title: str, prob_now: float, prob_prev: float,
                     end_date: str | None, ticker: str | None = None) -> tuple[bool, str]:
    # Filter 1: resolution convergence
    h = _hours_to_resolution(end_date)
    if h is not None and 0 < h < FILTER_RESOLUTION_H:
        return False, f"resolves_in_{int(h)}h"
    # Filter 2: probability range — both ends must be non-trivial
    if prob_now is None or prob_prev is None:
        return False, "missing_prob"
    if not (PROB_FLOOR <= prob_now <= PROB_CEILING):
        return False, f"prob_now_extreme_{prob_now:.2f}"
    if not (PROB_FLOOR <= prob_prev <= PROB_CEILING):
        return False, f"prob_prev_extreme_{prob_prev:.2f}"
    # Filter 3: title / ticker patterns
    if title and SKIP_TITLE_RE.search(title):
        return False, "title_pattern"
    if ticker:
        if any(ticker.startswith(p) for p in KALSHI_SKIP_TICKER_PREFIXES):
            return False, "kalshi_sports_ticker"
    return True, ""


async def detect_polymarket(min_delta: float, min_volume: float,
                              max_markets: int, concurrency: int,
                              client: httpx.AsyncClient) -> tuple[list[dict], dict]:
    """Returns (swings, filter_stats)."""
    sem = asyncio.Semaphore(concurrency)
    now_ts = int(time.time())

    markets = await fetch_active_markets(client, max_markets=max_markets)
    print(f"  Polymarket: fetched {len(markets)} active markets (paginated)")

    pre_vol = len(markets)
    markets = [m for m in markets if (_safe_float(m.get("volume24hr")) or 0) >= min_volume]
    print(f"  Polymarket: {len(markets)}/{pre_vol} pass volume filter (>=${int(min_volume):,})")

    filter_stats: dict[str, int] = {"total_with_history": 0, "below_min_delta": 0,
                                      "filter_resolution": 0, "filter_prob_extreme": 0,
                                      "filter_title": 0, "passed": 0}

    async def one(m):
        tid = _yes_token_id(m)
        if not tid:
            return None
        async with sem:
            history = await fetch_price_history(client, tid)
        swing = _swing_from_history(history, now_ts)
        if not swing:
            return None
        filter_stats["total_with_history"] += 1
        # NET 24h directional move only — whipsaws that net to zero are noise,
        # not news. (Intra-day max swing is still surfaced in the body when
        # it's substantially larger than the net move.)
        if abs(swing["delta_24h"]) < min_delta:
            filter_stats["below_min_delta"] += 1
            return None
        title = m.get("question") or ""
        ok, reason = _passes_filters(
            title=title, prob_now=swing["prob_now"], prob_prev=swing["prob_prev"],
            end_date=m.get("endDate"),
        )
        if not ok:
            if reason.startswith("resolves_in"):
                filter_stats["filter_resolution"] += 1
            elif reason.startswith("prob_"):
                filter_stats["filter_prob_extreme"] += 1
            elif reason == "title_pattern":
                filter_stats["filter_title"] += 1
            return None
        filter_stats["passed"] += 1
        return {
            "market_id": str(m.get("id")),
            "platform": "polymarket",
            "question": title,
            "slug": m.get("slug"),
            "volume24hr": _safe_float(m.get("volume24hr")) or 0,
            "liquidity": _safe_float(m.get("liquidity")) or 0,
            "end_date": m.get("endDate"),
            "description": (m.get("description") or "")[:500],
            **swing,
        }

    results = await asyncio.gather(*[one(m) for m in markets])
    swings = [r for r in results if r is not None]
    swings.sort(key=lambda s: -max(abs(s["delta_24h"]), s["max_swing_in_window"]))
    return swings, filter_stats


# ── Kalshi ───────────────────────────────────────────────────────────────────

KALSHI_EVENTS_URL = "https://api.elections.kalshi.com/trade-api/v2/events"


async def fetch_kalshi_high_signal_markets(client: httpx.AsyncClient,
                                              max_events: int = 5000,
                                              page_size: int = 200) -> list[dict]:
    """Discover high-signal Kalshi markets via the /events endpoint, then fetch
    markets per series_ticker.

    The /markets endpoint by default is dominated by sports parlays (KXMVE*)
    — 99%+ are unfunded combinatorial markets nobody trades. The /events
    endpoint surfaces the actual political/economic/news events that have
    activity.

    We collect series_tickers from /events (status=open only — without this
    filter, settled/closed events bury the actionable open ones in deep
    pages), filter out sports prefixes, then call /markets?series_ticker=<X>
    for each.
    """
    # Step 1: paginate events (status=open) to discover series_tickers
    series_tickers: set[str] = set()
    series_meta: dict[str, dict] = {}  # series_ticker → first event we saw
    cursor = None
    fetched_events = 0
    while fetched_events < max_events:
        params = {"limit": page_size, "status": "open"}
        if cursor:
            params["cursor"] = cursor
        try:
            r = await client.get(KALSHI_EVENTS_URL, params=params, timeout=30)
            if r.status_code != 200:
                break
            data = r.json()
            events = data.get("events", []) or []
            if not events:
                break
            for e in events:
                st = e.get("series_ticker") or ""
                if not st or any(st.startswith(p) for p in KALSHI_SKIP_TICKER_PREFIXES):
                    continue
                if st not in series_meta:
                    series_meta[st] = {
                        "title": e.get("title") or e.get("sub_title") or "",
                        "category": e.get("category"),
                    }
                    series_tickers.add(st)
            fetched_events += len(events)
            cursor = data.get("cursor")
            if not cursor:
                break
        except Exception as e:
            print(f"  Kalshi events fetch err: {type(e).__name__}: {e}")
            break

    print(f"  Kalshi: discovered {len(series_tickers)} non-sports series across "
          f"{fetched_events} open events")

    # Step 2: fetch markets per series_ticker. Kalshi rate-limits unauthenticated
    # callers; concurrency=4 + retries on 429 keeps the success rate near 100%.
    all_markets: list[dict] = []
    sem = asyncio.Semaphore(4)
    fail_429 = [0]
    fail_other = [0]
    async def one(st):
        async with sem:
            for attempt in range(5):
                try:
                    r = await client.get(KALSHI_URL,
                                          params={"status": "open",
                                                  "series_ticker": st, "limit": 200},
                                          timeout=30)
                    if r.status_code == 200:
                        return r.json().get("markets", []) or []
                    if r.status_code == 429:
                        # Honor Retry-After if present; otherwise exponential backoff
                        ra = r.headers.get("Retry-After")
                        delay = float(ra) if ra and ra.replace(".", "", 1).isdigit() else 1.5 * (2 ** attempt)
                        await asyncio.sleep(min(delay, 15))
                        continue
                    fail_other[0] += 1
                    return []
                except Exception:
                    await asyncio.sleep(1.0 * (2 ** attempt))
            fail_429[0] += 1
            return []

    chunks = await asyncio.gather(*[one(st) for st in series_tickers])
    for ms in chunks:
        all_markets.extend(ms)

    if fail_429[0] or fail_other[0]:
        print(f"  Kalshi /markets fetch failures: 429-after-retries={fail_429[0]}, "
              f"other={fail_other[0]}")
    return all_markets


async def detect_kalshi(min_delta: float, min_liquidity: float,
                         max_markets: int, client: httpx.AsyncClient) -> tuple[list[dict], dict]:
    """Kalshi swings — uses `last_price_dollars` and `previous_price_dollars`
    (24h-prior close, exposed by Kalshi directly — no per-market history call).

    Note: Kalshi's `liquidity_dollars` field is 0 for most markets (they use an
    orderbook model, not AMM). We instead use the requirement that BOTH
    last_price > 0 AND previous_price > 0 — i.e. the market has actually traded
    in the last 24h — as the "is alive" signal. `min_liquidity` filter applies
    only when liquidity is reported (>0)."""
    # Kalshi events pagination is independent of Polymarket's max_markets cap;
    # we want enough headroom to cover the full open-event set (~1.2-3k events).
    markets = await fetch_kalshi_high_signal_markets(client, max_events=5000)
    print(f"  Kalshi: assembled {len(markets)} markets from non-sports series")

    filter_stats = {"missing_price": 0, "no_trade_activity": 0, "below_liquidity": 0,
                    "below_min_delta": 0, "filter_resolution": 0,
                    "filter_prob_extreme": 0, "filter_ticker": 0, "passed": 0}
    swings: list[dict] = []
    for m in markets:
        last = _safe_float(m.get("last_price_dollars"))
        prev = _safe_float(m.get("previous_price_dollars"))
        liq = _safe_float(m.get("liquidity_dollars")) or 0
        notional = _safe_float(m.get("notional_value_dollars")) or 0
        ticker = m.get("ticker") or ""
        # Multi-option Kalshi events share `title` across sub-markets and put
        # the differentiator in `yes_sub_title` (e.g. "Before May 1, 2027",
        # "OpenAI", "Above 4.25%"). Append it when it isn't already inside
        # the title to avoid emitting indistinguishable items.
        base_title = (m.get("title") or "").strip()
        sub = (m.get("yes_sub_title") or "").strip()
        if base_title and sub and sub.lower() not in base_title.lower():
            title = f"{base_title} — {sub}"
        else:
            title = base_title or sub
        # Kalshi reports `liquidity_dollars=0` for almost every market because
        # they use an orderbook (not AMM). The real "is alive" signals are
        # `volume_24h_fp` (USD traded in last 24h) and `open_interest_fp`
        # (USD of open contracts). Capture both so the body emitter can pick
        # the most informative one to render.
        vol_24h_usd = _safe_float(m.get("volume_24h_fp")) or 0
        open_interest_usd = _safe_float(m.get("open_interest_fp")) or 0
        # Kalshi prices are 0-1 (dollars on 0-1 contract)
        if last is None or prev is None:
            filter_stats["missing_price"] += 1
            continue
        # "is alive" check: both prices must be > 0 — i.e. market has traded
        if last <= 0 or prev <= 0:
            filter_stats["no_trade_activity"] += 1
            continue
        # Apply liquidity filter only if liquidity is reported (>0)
        if liq > 0 and liq < min_liquidity:
            filter_stats["below_liquidity"] += 1
            continue
        delta = last - prev
        if abs(delta) < min_delta:
            filter_stats["below_min_delta"] += 1
            continue
        ok, reason = _passes_filters(
            title=title, prob_now=last, prob_prev=prev,
            end_date=m.get("close_time"), ticker=ticker,
        )
        if not ok:
            if reason.startswith("resolves_in"):
                filter_stats["filter_resolution"] += 1
            elif reason.startswith("prob_"):
                filter_stats["filter_prob_extreme"] += 1
            elif reason == "title_pattern" or reason == "kalshi_sports_ticker":
                filter_stats["filter_ticker"] += 1
            continue
        filter_stats["passed"] += 1
        swings.append({
            "market_id": ticker,
            "platform": "kalshi",
            "question": title or ticker,
            "slug": ticker,
            "volume24hr": vol_24h_usd,    # 24h USD traded (real signal)
            "liquidity": liq,             # almost always 0 on Kalshi
            "open_interest": open_interest_usd,
            "end_date": m.get("close_time"),
            "description": "",
            "prob_now": last,
            "prob_prev": prev,
            "delta_24h": delta,
            "max_swing_in_window": abs(delta),
            "extreme_p_in_window": prev,
            "prev_at": int(time.time()) - 24 * 3600,  # approximate
            "n_points": 2,
        })
    swings.sort(key=lambda s: -abs(s["delta_24h"]))
    return swings, filter_stats


async def detect_async(min_delta: float, min_volume: float, max_markets: int,
                        concurrency: int, include_kalshi: bool,
                        kalshi_min_liquidity: float) -> dict:
    # Polymarket and Kalshi are independent APIs — run them concurrently
    # so the slower of the two sets the wall (instead of the sum).
    async with httpx.AsyncClient(timeout=30, headers={"User-Agent": "ai-social/0.1"}) as client:
        if include_kalshi:
            (poly_swings, poly_stats), (kalshi_swings, kalshi_stats) = await asyncio.gather(
                detect_polymarket(min_delta, min_volume, max_markets, concurrency, client),
                detect_kalshi(min_delta, kalshi_min_liquidity, max_markets, client),
            )
            print(f"  Polymarket filter stats: {poly_stats}")
            print(f"  Kalshi filter stats: {kalshi_stats}")
        else:
            poly_swings, poly_stats = await detect_polymarket(
                min_delta, min_volume, max_markets, concurrency, client
            )
            print(f"  Polymarket filter stats: {poly_stats}")
            kalshi_swings, kalshi_stats = [], {}

    return {"polymarket": poly_swings, "kalshi": kalshi_swings,
            "stats": {"polymarket": poly_stats, "kalshi": kalshi_stats}}


def emit_market_events(swings: list[dict]) -> int:
    """Emit one market_event item per swing. Handles polymarket + kalshi."""
    if not swings:
        return 0
    n = 0
    now = datetime.now(timezone.utc)
    sources_needed = {s["platform"] for s in swings}
    with storage.connect() as con:
        # Ensure sources exist for each platform
        for plat in sources_needed:
            source_id = f"{plat}:gamma" if plat == "polymarket" else f"{plat}:swings"
            existing = con.execute(
                "SELECT 1 FROM sources WHERE source_id = ?", [source_id]
            ).fetchone()
            if not existing:
                con.execute(
                    "INSERT INTO sources(source_id, platform, native_handle, display_name, "
                    "is_primary, audience_size, discovery_path, ingest_config, "
                    "freshness_target_h, status, tweet_role) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    [source_id, plat, "swings", f"{plat} swings",
                     True, -1, json.dumps({"strategy": "backward_swing_detector"}),
                     json.dumps({}), 4, "active", "mainstream"],
                )

        for s in swings:
            source_id = f"{s['platform']}:gamma" if s['platform'] == "polymarket" else f"{s['platform']}:swings"
            # Use prev_at + market_id as native_id so re-runs against the same swing
            # produce the same item_id (idempotency)
            native_id = f"{s['market_id']}:swing:{s['prev_at']}"
            item_id = NormalizedItem.make_id(source_id, native_id)
            existing = con.execute("SELECT 1 FROM items WHERE item_id = ?", [item_id]).fetchone()
            if existing:
                continue
            delta = s["delta_24h"]
            direction = "up" if delta > 0 else "down"
            platform_label = "Polymarket" if s["platform"] == "polymarket" else "Kalshi"
            body_head = (
                f'{platform_label}: "{s["question"]}" moved '
                f'{int(s["prob_prev"]*100)}% → {int(s["prob_now"]*100)}% '
                f'({direction} {abs(int(delta*100))}pp in 24h)'
            )
            # Volume/depth tail. Polymarket has clean 24h USD volume (AMM); Kalshi
            # uses an orderbook so `liquidity_dollars` is ~always 0 — fall back
            # to volume_24h_fp / open_interest_fp, which we capture upstream.
            if s["platform"] == "polymarket":
                body_tail = f' on ${int(s["volume24hr"]):,} of 24h volume.'
            else:
                vol = float(s.get("volume24hr") or 0)
                oi = float(s.get("open_interest") or 0)
                if vol >= 100:
                    body_tail = f' on ${int(vol):,} of 24h volume.'
                elif oi >= 100:
                    body_tail = f' with ${int(oi):,} of open interest.'
                elif oi > 0 or vol > 0:
                    body_tail = f' on a thin market (${int(max(vol, oi)):,} reported).'
                else:
                    body_tail = '.'
            body = body_head + body_tail
            if s["platform"] == "polymarket" and abs(s.get("max_swing_in_window", 0)) > abs(delta) + 0.05:
                body += (f' [Intraday max swing was {int(s["max_swing_in_window"]*100)}pp.]')
            if s["platform"] == "polymarket":
                url = f"https://polymarket.com/event/{s['slug']}"
            else:
                url = f"https://kalshi.com/markets/{s['slug']}"
            item = NormalizedItem(
                item_id=item_id, source_id=source_id, native_id=native_id,
                item_type=ItemType.MARKET_EVENT,
                title=s["question"], body=body, url=url,
                published_at=now,
                metrics={
                    "delta_24h_pp": int(delta * 100),
                    "max_swing_pp": int(s["max_swing_in_window"] * 100),
                    "prob_now": s["prob_now"], "prob_prev": s["prob_prev"],
                    "volume_24h": s["volume24hr"],
                    "liquidity": s["liquidity"],
                    "open_interest": s.get("open_interest"),
                    "direction": direction,
                    "n_points_in_window": s["n_points"],
                },
                provenance={
                    "adapter": "polymarket_backward_swing_detector",
                    "fetched_at": now.isoformat(),
                },
            )
            row = item.to_db_row()
            cols = list(row.keys())
            placeholders = ", ".join(["?"] * len(cols))
            con.execute(f"INSERT INTO items({', '.join(cols)}) VALUES ({placeholders})",
                        [row[c] for c in cols])
            n += 1
        con.commit()
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-delta", type=float, default=0.10,
                    help="Min 24h price change (probability) to emit")
    ap.add_argument("--min-volume", type=float, default=50000,
                    help="Min 24h USD volume to consider (Polymarket)")
    ap.add_argument("--max-markets", type=int, default=1500,
                    help="Max markets to scan per platform (paginates)")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--include-kalshi", action="store_true", default=True,
                    help="Also scan Kalshi for swings (default on)")
    ap.add_argument("--no-kalshi", dest="include_kalshi", action="store_false")
    ap.add_argument("--kalshi-min-liquidity", type=float, default=1000,
                    help="Min Kalshi liquidity ($) to consider")
    args = ap.parse_args()

    print(f"Detecting swings: min_delta={args.min_delta:.0%}, "
          f"min_volume=${args.min_volume:,.0f}, "
          f"max_markets={args.max_markets}, kalshi={args.include_kalshi}")
    out = asyncio.run(detect_async(
        min_delta=args.min_delta, min_volume=args.min_volume,
        max_markets=args.max_markets, concurrency=args.concurrency,
        include_kalshi=args.include_kalshi,
        kalshi_min_liquidity=args.kalshi_min_liquidity,
    ))

    poly_swings = out["polymarket"]
    kalshi_swings = out["kalshi"]
    all_swings = poly_swings + kalshi_swings

    print(f"\n=== Polymarket swings ({len(poly_swings)}) ===")
    for s in poly_swings[:30]:
        delta = int(s["delta_24h"] * 100)
        print(f"  [{delta:+>4}pp] ${int(s['volume24hr']):>10,} | "
              f"{int(s['prob_prev']*100):>3}% → {int(s['prob_now']*100):>3}% | "
              f"{s['question'][:90]}")

    if kalshi_swings:
        print(f"\n=== Kalshi swings ({len(kalshi_swings)}) ===")
        for s in kalshi_swings[:30]:
            delta = int(s["delta_24h"] * 100)
            print(f"  [{delta:+>4}pp] ${int(s['volume24hr']):>9,} | "
                  f"{int(s['prob_prev']*100):>3}% → {int(s['prob_now']*100):>3}% | "
                  f"{s['question'][:90]}")

    n_emitted = emit_market_events(all_swings)
    print(f"\nEmitted {n_emitted} new market_event items.")


if __name__ == "__main__":
    main()
