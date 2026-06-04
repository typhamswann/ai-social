"""
Polymarket / Manifold swing detector.

Captures price snapshots into `market_snapshots` table on each run. When a
market has 2+ snapshots, computes the delta. Emits `market_event` items
for markets where:
  - 24h price delta >= MIN_DELTA (default 10 percentage points)
  - 24h volume >= MIN_VOLUME (default $50K — Polymarket; $1K — Manifold)

The first run captures baseline snapshots — no swings detected. Subsequent
runs detect deltas from previous snapshots within the lookback window.

Run:
  python -m world_context.discovery.polymarket_swings [--min-delta 0.10] [--min-volume-usd 50000]
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timedelta, timezone

import httpx

from .. import storage
from ..adapters.base import NormalizedItem, ItemType


SNAPSHOTS_DDL = """
CREATE TABLE IF NOT EXISTS market_snapshots (
    snapshot_id  TEXT PRIMARY KEY,
    market_id    TEXT NOT NULL,         -- platform-native id
    platform     TEXT NOT NULL,         -- 'polymarket' | 'manifold' | 'kalshi'
    title        TEXT,
    slug         TEXT,
    prob_yes     FLOAT,                 -- current YES probability (0..1)
    volume_24h   FLOAT,
    liquidity    FLOAT,
    captured_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    raw          TEXT                   -- JSON of full snapshot for forensics
);
CREATE INDEX IF NOT EXISTS idx_market_snapshots_market_time
    ON market_snapshots(market_id, captured_at DESC);
"""


def _ensure_schema(con):
    for stmt in SNAPSHOTS_DDL.strip().split(";"):
        s = stmt.strip()
        if s:
            con.execute(s)


def _capture_polymarket_snapshot(con, limit: int = 100) -> int:
    """Hit Polymarket's gamma API for top markets by 24h volume, write snapshots."""
    with httpx.Client(timeout=30) as client:
        r = client.get(
            "https://gamma-api.polymarket.com/markets",
            params={"limit": limit, "active": "true", "closed": "false",
                    "order": "volume24hr", "ascending": "false"},
        )
        r.raise_for_status()
        markets = r.json() or []
    n = 0
    now = datetime.now(timezone.utc)
    for m in markets:
        mid = str(m.get("id") or "")
        if not mid:
            continue
        # Parse YES probability from outcomePrices (it's a JSON-stringified list of strings)
        prob_yes = None
        op = m.get("outcomePrices")
        if op:
            try:
                lst = json.loads(op) if isinstance(op, str) else op
                if isinstance(lst, list) and len(lst) >= 1:
                    prob_yes = float(lst[0])
            except Exception:
                pass
        snapshot_id = f"poly:{mid}:{int(now.timestamp())}"
        try:
            con.execute(
                "INSERT INTO market_snapshots(snapshot_id, market_id, platform, title, "
                "slug, prob_yes, volume_24h, liquidity, captured_at, raw) "
                "VALUES (?,?,?,?,?,?,?,?,?,?)",
                [snapshot_id, mid, "polymarket", m.get("question"),
                 m.get("slug"), prob_yes,
                 _safe_float(m.get("volume24hr")), _safe_float(m.get("liquidity")),
                 now, json.dumps(m, default=str)],
            )
            n += 1
        except Exception as e:
            # Likely PK collision (already captured this exact second)
            pass
    return n


def _capture_manifold_snapshot(con, limit: int = 200) -> int:
    """Manifold has direct probability + volume."""
    with httpx.Client(timeout=30) as client:
        r = client.get(
            "https://api.manifold.markets/v0/markets",
            params={"limit": limit, "sort": "last-bet-time"},
        )
        r.raise_for_status()
        markets = r.json() or []
    n = 0
    now = datetime.now(timezone.utc)
    for m in markets:
        mid = str(m.get("id") or "")
        if not mid or m.get("isResolved"):
            continue
        snapshot_id = f"manifold:{mid}:{int(now.timestamp())}"
        try:
            con.execute(
                "INSERT INTO market_snapshots(snapshot_id, market_id, platform, title, "
                "slug, prob_yes, volume_24h, liquidity, captured_at, raw) "
                "VALUES (?,?,?,?,?,?,?,?,?,?)",
                [snapshot_id, mid, "manifold", m.get("question"),
                 m.get("slug"), _safe_float(m.get("probability")),
                 _safe_float(m.get("volume24Hours") or m.get("volume24hr")),
                 _safe_float(m.get("totalLiquidity")),
                 now, json.dumps(m, default=str)],
            )
            n += 1
        except Exception:
            pass
    return n


def _safe_float(x) -> float | None:
    if x is None:
        return None
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def detect_swings(con, *, lookback_h: int = 24, min_delta: float = 0.10,
                   min_volume_polymarket: float = 50000,
                   min_volume_manifold: float = 1000) -> list[dict]:
    """For each market with 2+ snapshots, compute the delta between most-recent
    and oldest-within-lookback. Emit candidate swings."""
    cutoff = datetime.now(timezone.utc) - timedelta(hours=lookback_h)
    rows = con.execute(
        """
        WITH latest AS (
            SELECT market_id, platform, title, slug, prob_yes, volume_24h, liquidity, captured_at,
                   ROW_NUMBER() OVER (PARTITION BY market_id ORDER BY captured_at DESC) AS rn
            FROM market_snapshots
        ),
        prev AS (
            SELECT market_id, prob_yes AS prev_prob, captured_at AS prev_at,
                   ROW_NUMBER() OVER (PARTITION BY market_id ORDER BY captured_at ASC) AS rn
            FROM market_snapshots
            WHERE captured_at >= ?
        )
        SELECT l.market_id, l.platform, l.title, l.slug, l.prob_yes, l.prev_prob,
               l.volume_24h, l.liquidity, l.captured_at, p.prev_at
        FROM (
            SELECT a.market_id, a.platform, a.title, a.slug, a.prob_yes, b.prev_prob,
                   a.volume_24h, a.liquidity, a.captured_at, b.prev_at
            FROM (SELECT * FROM latest WHERE rn = 1) a
            JOIN (SELECT market_id, prev_prob, prev_at FROM prev WHERE rn = 1) b
                ON a.market_id = b.market_id
            WHERE a.captured_at > b.prev_at  -- need 2 distinct snapshots
        ) l, prev p
        WHERE l.market_id = p.market_id AND p.rn = 1
        """,
        [cutoff],
    ).fetchall()
    swings = []
    for r in rows:
        mid, plat, title, slug, prob_now, prob_prev, vol, liq, captured_at, prev_at = r
        if prob_now is None or prob_prev is None:
            continue
        delta = abs(prob_now - prob_prev)
        if delta < min_delta:
            continue
        min_vol = min_volume_polymarket if plat == "polymarket" else min_volume_manifold
        if (vol or 0) < min_vol:
            continue
        swings.append({
            "market_id": mid, "platform": plat, "title": title, "slug": slug,
            "prob_now": prob_now, "prob_prev": prob_prev, "delta": delta,
            "volume_24h": vol, "captured_at": captured_at, "prev_at": prev_at,
            "direction": "up" if prob_now > prob_prev else "down",
        })
    swings.sort(key=lambda s: -s["delta"])
    return swings


def emit_market_events(con, swings: list[dict]) -> int:
    """For each swing, emit a market_event item to the items table."""
    n = 0
    now = datetime.now(timezone.utc)
    for s in swings:
        # Source resolves to the platform's main market source
        source_id = f"{s['platform']}:gamma" if s["platform"] == "polymarket" else f"{s['platform']}:markets"
        # Make sure source exists
        existing_src = con.execute(
            "SELECT 1 FROM sources WHERE source_id = ?", [source_id]
        ).fetchone()
        if not existing_src:
            con.execute(
                "INSERT INTO sources(source_id, platform, native_handle, display_name, "
                "is_primary, audience_size, discovery_path, ingest_config, "
                "freshness_target_h, status, tweet_role) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                [source_id, s["platform"], "swings", f"{s['platform']} swings",
                 True, -1, json.dumps({"strategy": "swing_detector"}),
                 json.dumps({}), 4, "active", "mainstream"],
            )

        # native_id = market_id + delta-snapshot pair (so multiple swings on same market in different days are distinct)
        native_id = f"{s['market_id']}:{int(s['captured_at'].timestamp())}"
        item_id = NormalizedItem.make_id(source_id, native_id)
        body = (
            f"Polymarket: \"{s['title']}\" moved "
            f"{int(s['prob_prev']*100)}% → {int(s['prob_now']*100)}% "
            f"({'up' if s['direction']=='up' else 'down'} {int(s['delta']*100)}pp) "
            f"on ${int(s['volume_24h']):,} of 24h volume."
        )
        url = (f"https://polymarket.com/event/{s['slug']}"
               if s["platform"] == "polymarket"
               else f"https://manifold.markets/{s['slug']}" if s.get("slug") else "")

        # Insert (skip if exists)
        existing = con.execute("SELECT 1 FROM items WHERE item_id = ?", [item_id]).fetchone()
        if existing:
            continue
        item = NormalizedItem(
            item_id=item_id, source_id=source_id, native_id=native_id,
            item_type=ItemType.MARKET_EVENT,
            title=s["title"], body=body, url=url,
            published_at=s["captured_at"],
            metrics={
                "delta_pp": int(s["delta"] * 100),
                "prob_now": s["prob_now"], "prob_prev": s["prob_prev"],
                "volume_24h": s["volume_24h"],
                "direction": s["direction"],
            },
            provenance={"adapter": "polymarket_swing_detector",
                         "swing_window_h": int((s["captured_at"] - s["prev_at"]).total_seconds() / 3600)
                            if isinstance(s["captured_at"], datetime) and isinstance(s["prev_at"], datetime) else None,
                         "fetched_at": now.isoformat()},
        )
        row = item.to_db_row()
        cols = list(row.keys())
        placeholders = ", ".join(["?"] * len(cols))
        con.execute(
            f"INSERT INTO items({', '.join(cols)}) VALUES ({placeholders})",
            [row[c] for c in cols],
        )
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lookback-h", type=int, default=24)
    ap.add_argument("--min-delta", type=float, default=0.10)
    ap.add_argument("--min-volume-polymarket", type=float, default=50000)
    ap.add_argument("--min-volume-manifold", type=float, default=1000)
    ap.add_argument("--no-capture", action="store_true",
                    help="Skip the snapshot capture step (just detect from existing snapshots)")
    args = ap.parse_args()

    with storage.connect() as con:
        _ensure_schema(con)
        if not args.no_capture:
            print("Capturing Polymarket snapshot…")
            n_poly = _capture_polymarket_snapshot(con)
            print(f"  captured {n_poly} polymarket markets")
            print("Capturing Manifold snapshot…")
            n_man = _capture_manifold_snapshot(con)
            print(f"  captured {n_man} manifold markets")
            con.commit()

        # Stats
        total_snapshots = con.execute("SELECT COUNT(*) FROM market_snapshots").fetchone()[0]
        unique_markets = con.execute("SELECT COUNT(DISTINCT market_id) FROM market_snapshots").fetchone()[0]
        markets_with_2plus = con.execute(
            "SELECT COUNT(*) FROM (SELECT market_id FROM market_snapshots GROUP BY market_id HAVING COUNT(*) >= 2)"
        ).fetchone()[0]
        print()
        print(f"Snapshot DB: {total_snapshots} snapshots, {unique_markets} unique markets, "
              f"{markets_with_2plus} with ≥2 snapshots (eligible for swing detection)")

        if markets_with_2plus == 0:
            print("\nNo markets with 2+ snapshots yet — first run captures baseline.")
            print("Subsequent runs will detect swings.")
            return

        print(f"\nDetecting swings (lookback={args.lookback_h}h, min_delta={args.min_delta:.0%})…")
        swings = detect_swings(
            con, lookback_h=args.lookback_h, min_delta=args.min_delta,
            min_volume_polymarket=args.min_volume_polymarket,
            min_volume_manifold=args.min_volume_manifold,
        )
        print(f"Found {len(swings)} swings.")
        for s in swings[:15]:
            print(f"  [{s['delta']*100:>4.0f}pp {s['direction']}] "
                  f"({s['platform']}) ${int(s['volume_24h']):>10,} | "
                  f"{s['title'][:80]}")

        if swings:
            n_emitted = emit_market_events(con, swings)
            con.commit()
            print(f"\nEmitted {n_emitted} new market_event items.")


if __name__ == "__main__":
    main()
