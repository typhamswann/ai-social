"""
Probe each Apify-paid adapter with a tiny live call.

Per-call cap: $0.50 (well under the $2 default). Cumulative budget for this script: <$5.

Goal: catch actor schema/normalization issues with as little spend as possible BEFORE
running the full Phase 2 ingest.

Run: `python -m world_context._probe_paid`
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

from . import config, storage
from .adapters.reddit import RedditAdapter
from .adapters.twitter import TwitterAdapter
from .apify_runner import ApifyRunner


config.load_env()


def hr(label: str) -> None:
    print(f"\n== {label} " + "=" * (60 - len(label)))


def show_result(items, depth, *, max_show: int = 3) -> None:
    print(f"   items={len(items)}  passed={depth.passed}  reason={depth.reason}")
    for it in items[:max_show]:
        title = (it.title or "")[:80]
        body = (it.body or "")[:120].replace("\n", " ")
        author = it.author_handle or "?"
        kind = it.item_type
        print(f"   ─ {kind} by {author!r}: {title!r} | {body!r}")


def main() -> None:
    runner = ApifyRunner()
    print("Cumulative actual cost will be reported at the end.\n")

    # ── Reddit subreddit posts: r/rust with small caps ────────────────────────
    hr("Reddit subreddit posts via trudax (r/rust)")
    adapter = RedditAdapter(runner=runner, posts_per_call=8)
    src = {
        "source_id": "reddit:rust", "platform": "reddit", "native_handle": "rust",
        "ingest_config": {},
    }
    fetch = adapter.fetch(src)
    show_result(fetch.items, fetch.depth_check)

    # ── Reddit user activity: a real active user ──────────────────────────────
    hr("Reddit user activity (potatopeeler scraper, u/spez)")
    subs, calls = adapter.list_user_subreddits("spez", max_posts=10)
    print(f"   found {len(subs)} distinct subs for u/spez: {subs[:8]}")

    # ── Twitter timeline ──────────────────────────────────────────────────────
    hr("Twitter timeline (danek/twitter-timeline-ppr via @patio11)")
    twit = TwitterAdapter(runner=runner, tweets_per_call=20)
    tsrc = {
        "source_id": "twitter:patio11", "platform": "twitter", "native_handle": "patio11",
        "ingest_config": {},
    }
    fetch = twit.fetch(tsrc)
    show_result(fetch.items, fetch.depth_check)

    # ── Twitter following expansion ──────────────────────────────────────────
    hr("Twitter following expansion (@karpathy)")
    karp_src = {"source_id": "twitter:karpathy", "platform": "twitter", "native_handle": "karpathy"}
    handles, calls = twit.list_following(karp_src, max_n=25)
    print(f"   found {len(handles)} following: {handles[:8]}")

    # ── Cost summary ─────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    with storage.connect(read_only=True) as con:
        rows = con.execute(
            "SELECT actor_id, accepted, estimated_usd, actual_usd, items_returned, notes "
            "FROM cost_ledger WHERE occurred_at > now() - INTERVAL 10 MINUTE ORDER BY occurred_at"
        ).fetchall()
        total_actual = 0.0
        for r in rows:
            actor, acc, est, act, n, notes = r
            total_actual += act or 0
            print(f"   {actor[:50]:50s} acc={acc} est=${est:.4f} act=${act:.4f} n={n}")
        print(f"\n   Total actual cost this probe: ${total_actual:.4f}")


if __name__ == "__main__":
    main()
