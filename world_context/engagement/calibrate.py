"""
Stage 4.3 — Per-persona engagement-rate calibration.

Real users have wildly different posting/engagement frequencies. We learn each persona's
base rates from their cluster members' actual platform behavior:

  - posting_rate    = posts per day
  - engagement_ratio = comments-per-post (or replies-per-post on Twitter)
  - silence_pattern  = histogram of inter-post gaps

These calibrations feed the engagement loop's day-cap (a persona that posted once
yesterday won't post 30 times today).

Master plan §7.3 default ranges (when we can't calibrate):
  upvote_rate   3-8% per stream item
  reply_rate    0.5-2%
  repost_rate   0.5-3%
  post_rate     0.1-1%
  daily cap     30 posts/day
"""

from __future__ import annotations

import json
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import duckdb

from .. import storage
from ..personas.generate import PERSONA_DIR


DEFAULT_RATES = {
    "upvote_rate": 0.05,
    "repost_rate": 0.015,
    "reply_rate": 0.01,
    "post_rate": 0.005,
    "daily_post_cap": 30,
}


def calibrate_persona(con: duckdb.DuckDBPyConnection, persona_id: str) -> dict:
    pdir = PERSONA_DIR / persona_id
    if not (pdir / "members.json").exists():
        return DEFAULT_RATES
    members = json.loads((pdir / "members.json").read_text())

    # Pull each member's items + dates → compute posting_rate per platform
    posts_per_day_per_member: list[float] = []
    for m in members:
        kh = m.get("known_handles", {})
        for plat, h in kh.items():
            r = con.execute(
                """
                SELECT i.published_at FROM items i
                JOIN sources s ON i.source_id = s.source_id
                WHERE s.platform = ? AND lower(i.author_handle) = lower(?)
                  AND i.published_at IS NOT NULL
                ORDER BY i.published_at
                """,
                [plat, h],
            ).fetchall()
            if len(r) < 5:
                continue
            dates = [row[0] for row in r if row[0]]
            if not dates:
                continue
            span_days = max((dates[-1] - dates[0]).total_seconds() / 86400.0, 1.0)
            posts_per_day_per_member.append(len(dates) / span_days)

    median_ppd = statistics.median(posts_per_day_per_member) if posts_per_day_per_member else 1.0
    # Convert posts-per-day → post_rate per stream item, assuming stream_size=100
    post_rate = max(0.001, min(0.05, median_ppd / 100.0))
    daily_cap = max(1, int(median_ppd * 1.5))   # 1.5× their median day; the friction prompt does the rest

    rates = dict(DEFAULT_RATES)
    rates["post_rate"] = post_rate
    rates["daily_post_cap"] = daily_cap
    rates["calibration_n_members_used"] = len(posts_per_day_per_member)
    rates["calibration_median_posts_per_day"] = median_ppd
    return rates


def calibrate_all() -> dict[str, dict]:
    storage.init_schema()
    out = {}
    persona_ids = sorted(p.name for p in PERSONA_DIR.iterdir() if p.is_dir())
    print(f"Calibrating {len(persona_ids)} personas…")
    with storage.connect(read_only=True) as con:
        for pid in persona_ids:
            rates = calibrate_persona(con, pid)
            (PERSONA_DIR / pid / "engagement_rates.json").write_text(
                json.dumps(rates, indent=2, default=str)
            )
            out[pid] = rates
            print(f"  {pid}: posts/day≈{rates.get('calibration_median_posts_per_day', 0):.2f}, "
                  f"daily_cap={rates['daily_post_cap']}, post_rate={rates['post_rate']:.4f}")
    return out


def main() -> None:
    calibrate_all()


if __name__ == "__main__":
    main()
