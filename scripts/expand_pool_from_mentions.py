"""Expand the Twitter candidate-author pool by mining @mentions from existing
tweets — free discovery, no Apify follows-scraper.

We already have ~85K tweet bodies in the items table. Across them, ~26K unique
handles get @mentioned that aren't yet in our pool. Mining these costs $0
(SQL only) and yields ~10× more candidates per dollar than powerai/twitter-
following-scraper.

Pipeline:
  1. SQL-extract @mentions from items.body for all twitter items
  2. Filter: drop brands (regex), drop already-known handles, dedupe
  3. Rank by mention frequency (proxy for centrality), take top N
  4. Scrape new handles via xquik/x-tweet-scraper (parallel; single DB writer
     to avoid contention — same pattern as expand_twitter_pool_via_follows.py)
  5. Upsert candidate_authors for handles with ≥30 items

Usage:
    PERSONA_DIR=personas_twitter \\
      .venv/bin/python scripts/expand_pool_from_mentions.py \\
        --target-new-eligible 9600 \\
        --min-mention-freq 2 \\
        --tweets-per-handle 60 \\
        --scrape-concurrency 12
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import duckdb

from world_context import config, storage
from world_context.adapters.twitter import TwitterAdapter
from world_context.apify_runner import ApifyRunner
from world_context.personas import generate as gen
from world_context import apify_runner as _ar

# Disable cost_ledger writes — single-process DuckDB writer can't race the
# many concurrent xquik workers. Untracked spend is ~xquik avg per call.
_ar.ApifyRunner._log_call = lambda *a, **kw: None

from scripts.twitter_pool_build import (
    _ensure_source_row, _existing_item_count, _persist_items,
    upsert_candidate_author,
)


# Brand / company / channel / bot patterns to drop from mention candidates.
# These show up in real tweets but never produce useful persona docs.
_BRAND_RE = re.compile(
    r"^(youtube|youtu|netflix|hulu|spotify|apple|appletv|amazon|prime|primevideo|"
    r"disney|disneyplus|hbo|hbomax|paramount|peacock|max|"
    r"cnn|bbc|nytimes|nyt|reuters|ap|apnews|washingtonpost|wsj|ft|guardian|theguardian|"
    r"economist|bloomberg|cnbc|foxnews|msnbc|abc|nbc|cbs|aljazeera|skynews|"
    r"rtenews|rte_news|bbcsport|bbcnews|bbcsounds|"
    r"github|gitlab|stackoverflow|stackexchange|medium|substack|reddit|"
    r"google|gmail|chrome|microsoft|msft|outlook|teams|skype|"
    r"facebook|instagram|meta|whatsapp|threads|tiktok|snapchat|linkedin|"
    r"twitter|x|xcom|elonmusk|tesla|spacex|"
    r"openai|chatgpt|anthropic|claude|gemini|grok|perplexity|"
    r"twitch|discord|tumblr|pinterest|imgur|patreon|"
    r"shopify|stripe|paypal|venmo|cashapp|"
    r"uber|lyft|airbnb|doordash|grubhub|"
    r"steam|playstation|xbox|nintendo|"
    r"nasa|esa|noaa|fbi|cia|whitehouse|"
    r"munsterrugby|leinsterrugby|connachtrugby|ulsterrugby|"
    r"chesscom|chesscom_in|aicfchess|fidechess)$",
    re.IGNORECASE,
)

# Generic handle pattern (Twitter handles are 1-15 chars, alphanumeric+underscore)
_MENTION_RE = re.compile(r"(?<![A-Za-z0-9_])@([A-Za-z0-9_]{2,15})")


def mine_mentions(con) -> dict[str, int]:
    """Return {handle: mention_count} across all twitter tweet bodies. Lower-cased."""
    rows = con.execute(
        """
        SELECT i.body
        FROM items i JOIN sources s ON i.source_id = s.source_id
        WHERE s.platform = 'twitter' AND i.body LIKE '%@%'
        """
    ).fetchall()
    freq: dict[str, int] = {}
    for (body,) in rows:
        for h in _MENTION_RE.findall(body or ""):
            hl = h.lower()
            freq[hl] = freq.get(hl, 0) + 1
    return freq


def existing_handle_set(con) -> set[str]:
    """Handles we already have a source row for (don't re-discover)."""
    return {
        r[0].split(":", 1)[1].lower()
        for r in con.execute(
            "SELECT source_id FROM sources WHERE platform='twitter'"
        ).fetchall()
    }


def scrape_handle_worker(handle: str, n_tweets: int) -> tuple:
    """Scrape one handle via xquik (no DB access). Returns (handle, items_or_None, status)."""
    adapter = TwitterAdapter(tweets_per_call=n_tweets)
    fake_source = {
        "source_id": f"twitter:{handle.lower()}",
        "native_handle": handle,
        "platform": "twitter",
        "ingest_config": {},
    }
    try:
        result = adapter.fetch(fake_source, depth_target=n_tweets)
    except Exception as e:
        return handle, None, f"fetch error: {type(e).__name__}: {e}"
    if not result.items:
        return handle, None, "0 items"
    return handle, result.items, f"fetched {len(result.items)}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--target-new-eligible", type=int, default=9600,
                   help="Target net-new candidate_authors with >=30 items. "
                        "Pass rate ~87%, so we scrape ~target/0.87.")
    p.add_argument("--min-mention-freq", type=int, default=2,
                   help="Minimum mention count across corpus to be considered. "
                        "freq=1 includes a lot of noise; freq>=2 has implicit "
                        "cross-author signal.")
    p.add_argument("--tweets-per-handle", type=int, default=60)
    p.add_argument("--scrape-concurrency", type=int, default=12)
    p.add_argument("--persona-dir", default=str(gen.PERSONA_DIR))
    p.add_argument("--dry-run", action="store_true",
                   help="Print candidate stats only; don't scrape.")
    args = p.parse_args()

    config.load_env()
    print(f"=== twitter pool expansion via @mentions ===")
    print(f"  target net-new eligible: {args.target_new_eligible}")
    print(f"  min mention frequency:   {args.min_mention_freq}")
    print(f"  tweets per scrape:       {args.tweets_per_handle}")
    print(f"  scrape concurrency:      {args.scrape_concurrency}")
    print()

    # 1. Mine mentions
    print("Mining @mentions from items.body…")
    t0 = time.time()
    with storage.connect(read_only=True) as con:
        freq = mine_mentions(con)
        known = existing_handle_set(con)
    print(f"  unique mentioned handles: {len(freq):,}  "
          f"(scan took {time.time()-t0:.1f}s)")

    # 2. Filter
    new_handles_with_freq: list[tuple[str, int]] = []
    for h, c in freq.items():
        if c < args.min_mention_freq:
            continue
        if h in known:
            continue
        if _BRAND_RE.match(h):
            continue
        new_handles_with_freq.append((h, c))
    new_handles_with_freq.sort(key=lambda kv: -kv[1])
    print(f"  after filter (freq>={args.min_mention_freq}, "
          f"not-known, not-brand): {len(new_handles_with_freq):,}")

    # 3. Take top N (~target / pass-rate, with a small buffer)
    pass_rate = 0.87  # empirical from previous expansion run
    n_to_scrape = int(args.target_new_eligible / pass_rate) + 50
    n_to_scrape = min(n_to_scrape, len(new_handles_with_freq))
    picks = new_handles_with_freq[:n_to_scrape]
    est_cost = n_to_scrape * 0.0017  # xquik avg per call
    print(f"  picking top {n_to_scrape} by mention frequency "
          f"(est xquik cost: ${est_cost:.2f})")
    print(f"  top 10:")
    for h, c in picks[:10]:
        print(f"    @{h:<22}  mention_count={c}")

    if args.dry_run:
        print("\n--dry-run set; stopping.")
        return

    if not picks:
        print("nothing to scrape.")
        return

    # 4. Scrape via xquik (parallel workers, single-thread DB writer)
    print()
    print(f"Scraping {len(picks)} handles via xquik "
          f"(concurrency={args.scrape_concurrency}, DB writes serial)…")
    t0 = time.time()
    n_persisted = n_empty = n_failed = n_fetched = 0

    with storage.connect() as con:
        # Pre-insert source rows for everything (cheap, ON CONFLICT NOOP)
        for h, _ in picks:
            _ensure_source_row(con, h)

        with ThreadPoolExecutor(max_workers=args.scrape_concurrency) as pool:
            futs = {pool.submit(scrape_handle_worker, h, args.tweets_per_handle): h
                    for h, _ in picks}
            for i, fut in enumerate(as_completed(futs), 1):
                handle = futs[fut]
                try:
                    h, items, status = fut.result()
                except Exception as e:
                    n_failed += 1
                    continue
                if items is None:
                    if "0 items" in status:
                        n_empty += 1
                    else:
                        n_failed += 1
                else:
                    n_new = _persist_items(con, items)
                    n_fetched += len(items)
                    n_persisted += 1
                if i % 100 == 0 or i == len(picks):
                    print(f"  ✓ {i}/{len(picks)}  persisted={n_persisted} "
                          f"empty={n_empty} fail={n_failed} "
                          f"elapsed={time.time()-t0:.0f}s", flush=True)

    print(f"\n  scrape results: persisted={n_persisted}, "
          f"empty={n_empty}, failed={n_failed}, total_tweets={n_fetched}")
    print(f"  est apify spend this run: ${n_persisted * 0.0017:.2f} "
          f"(xquik avg per successful call; failures often $0)")

    # 5. Upsert candidate_authors for handles with >=30 items
    print()
    print("Upserting candidate_authors for handles with >=30 items…")
    n_upserted = 0
    with storage.connect() as con:
        for h, _ in picks:
            existing = _existing_item_count(con, h)
            if existing < 30:
                continue
            upsert_candidate_author(con, h)
            n_upserted += 1
    print(f"  upserted {n_upserted} candidate_authors rows")

    print()
    print(f"=== expansion complete: {n_upserted} new eligible authors ===")
    print(f"  effective pass rate: {n_upserted}/{n_persisted} = "
          f"{n_upserted / max(1, n_persisted):.0%}")


if __name__ == "__main__":
    main()
