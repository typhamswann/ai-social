"""Expand the Twitter candidate-author pool by harvesting follows from existing
personas, then scraping their timelines.

Pipeline:
  1. Read every persona in $PERSONA_DIR/<pid>/members.json to get its Twitter handle
  2. For each handle, call powerai/twitter-following-scraper (Apify) to fetch
     up to N followed accounts. Cost: ~$0.13/call.
  3. Union the harvested handles, drop ones already known (in `sources` /
     `candidate_authors` or already a persona member).
  4. For each net-new handle, scrape ~60 tweets via xquik/x-tweet-scraper
     (Apify). Cost: ~$0.002/handle.
  5. Upsert into `candidate_authors` so the existing persona generator picks
     them up on the next run.

Usage:
    PERSONA_DIR=personas_twitter .venv/bin/python \\
        scripts/expand_twitter_pool_via_follows.py \\
        --follows-per-persona 60 \\
        --max-new-handles 800 \\
        --tweets-per-handle 60 \\
        --scrape-concurrency 12

The script is resume-safe: rerunning skips handles already covered.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from world_context import config, storage
from world_context.adapters.twitter import TwitterAdapter
from world_context.apify_runner import ApifyRunner
from world_context.personas import generate as gen
from world_context import apify_runner as _ar

# Disable cost_ledger writes during this expansion run. Each ApifyRunner call
# normally opens its own DuckDB write connection to insert a cost-ledger row.
# With many concurrent workers this contends with the main thread's
# items/sources writes and hangs DuckDB. We forgo per-call ledger entries for
# this run (~$2-3 of untracked xquik scrapes) to keep the run reliable.
_ar.ApifyRunner._log_call = lambda *a, **kw: None

# Re-use the helper functions from twitter_pool_build (item persistence + author upsert).
from scripts.twitter_pool_build import (
    _ensure_source_row, _existing_item_count, _persist_items,
    upsert_candidate_author, _stable_author_id,
)


def harvest_follows(persona_handles: list[str], max_per: int) -> dict[str, list[str]]:
    """Return {persona_handle: [followed_handles]} for each input handle, in parallel."""
    runner = ApifyRunner()

    def one(h: str) -> tuple[str, list[str]]:
        result = runner.run_tool(
            actor_id="powerai/twitter-following-scraper",
            input_params={"screenname": h, "maxResults": max(60, max_per)},
            cap_usd=1.0, source_id=f"pool_expand:{h}",
        )
        if not result.accepted:
            return h, []
        out: list[str] = []
        for r in result.items:
            u = r.get("username") or r.get("screen_name") or r.get("handle")
            if u:
                out.append(u.lstrip("@").lower())
        return h, out

    follows: dict[str, list[str]] = {}
    print(f"Harvesting follows for {len(persona_handles)} personas (powerai, ~$0.13/call)…")
    with ThreadPoolExecutor(max_workers=4) as pool:
        # powerai's $1 cap per call and Apify-runner internal sequencing makes
        # 4 concurrent the practical sweet spot; bumping higher hits rate limits.
        futs = {pool.submit(one, h): h for h in persona_handles}
        for i, fut in enumerate(as_completed(futs), 1):
            h, lst = fut.result()
            follows[h] = lst
            if i % 5 == 0 or i == len(persona_handles):
                print(f"  ✓ {i}/{len(persona_handles)}", flush=True)
    return follows


def scrape_handle_worker(handle: str, n_tweets: int) -> tuple:
    """Scrape one handle (no DB access). Returns (handle, items_or_None, status).
    Items are NormalizedItem objects; caller persists them serially under a
    single DB connection to avoid DuckDB lock contention."""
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
    p.add_argument("--follows-per-persona", type=int, default=60)
    p.add_argument("--max-source-personas", type=int, default=40,
                   help="Cap on how many existing personas to harvest follows from. "
                        "powerai is ~$0.13/call so this directly bounds discovery cost.")
    p.add_argument("--max-new-handles", type=int, default=800)
    p.add_argument("--tweets-per-handle", type=int, default=60)
    p.add_argument("--scrape-concurrency", type=int, default=12)
    p.add_argument("--persona-dir", default=str(gen.PERSONA_DIR))
    args = p.parse_args()

    config.load_env()
    pool_dir = Path(args.persona_dir)
    print(f"=== twitter pool expansion ===")
    print(f"  persona dir:           {pool_dir}")
    print(f"  follows per persona:   {args.follows_per_persona}")
    print(f"  cap on new handles:    {args.max_new_handles}")
    print(f"  scrape concurrency:    {args.scrape_concurrency}")

    # 1. Gather existing persona handles
    persona_handles: list[str] = []
    for d in pool_dir.iterdir():
        if not d.is_dir():
            continue
        mp = d / "members.json"
        if not mp.exists():
            continue
        try:
            members = json.loads(mp.read_text())
            for m in members:
                kh = m.get("known_handles") or {}
                for plat, h in kh.items():
                    if plat == "twitter" and h:
                        persona_handles.append(h)
        except Exception:
            continue
    persona_handles = sorted(set(h.lower() for h in persona_handles))
    print(f"  existing persona handles: {len(persona_handles)}")
    if args.max_source_personas and len(persona_handles) > args.max_source_personas:
        # Pick deterministically — sorted set above gives a stable order.
        # Skipping every Nth picks a spread rather than just the first N (which
        # would cluster by alphabetical bias).
        step = len(persona_handles) / args.max_source_personas
        picks = [persona_handles[int(i * step)] for i in range(args.max_source_personas)]
        persona_handles = picks
        print(f"  capped to --max-source-personas={args.max_source_personas}: {len(persona_handles)}")

    # 2. Existing-handle set (sources + candidate_authors known_handles + persona members)
    with storage.connect(read_only=True) as con:
        src_handles = {r[0].split(":", 1)[1].lower() for r in con.execute(
            "SELECT source_id FROM sources WHERE platform='twitter'"
        ).fetchall()}
        ca_handles: set[str] = set()
        for r in con.execute(
            "SELECT canonical_handle, known_handles FROM candidate_authors WHERE primary_platform='twitter'"
        ).fetchall():
            if r[0]:
                ca_handles.add(r[0].lower())
            try:
                kh = json.loads(r[1] or "{}")
                for plat, h in (kh or {}).items():
                    if plat == "twitter" and h:
                        ca_handles.add(h.lower())
            except Exception:
                pass
    skip = set(persona_handles) | src_handles | ca_handles
    print(f"  known-handle skip set: {len(skip)} (sources {len(src_handles)} + ca {len(ca_handles)} + personas {len(persona_handles)})")

    # 3. Harvest follows — cache to avoid re-paying powerai on resume.
    print()
    cache_dir = Path("data/training/expansion_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Cache key reflects the source-persona set + per-persona cap so different
    # configurations don't collide.
    key = f"follows__n{len(persona_handles)}__per{args.follows_per_persona}.json"
    cache_path = cache_dir / key
    if cache_path.exists():
        print(f"  using cached follows from {cache_path}")
        follows = json.loads(cache_path.read_text())
    else:
        follows = harvest_follows(persona_handles, max_per=args.follows_per_persona)
        cache_path.write_text(json.dumps(follows))
        print(f"  cached follows to {cache_path}")
    # Compute frequency: # of distinct personas who follow each candidate
    freq: dict[str, int] = {}
    for src, lst in follows.items():
        for h in lst:
            if h not in skip:
                freq[h] = freq.get(h, 0) + 1
    # Sort by frequency desc so most-followed (across personas) handles go first
    ranked = sorted(freq.items(), key=lambda kv: -kv[1])
    new_handles = [h for h, _ in ranked][: args.max_new_handles]
    print()
    print(f"  unique follow targets:     {sum(len(v) for v in follows.values())} total, "
          f"{len(freq)} unique-not-already-known")
    print(f"  picking top {len(new_handles)} by cross-persona follow frequency")
    # Surface top-10 to gut-check
    print(f"  top 10 by follow frequency:")
    for h, n in ranked[:10]:
        print(f"    @{h:<22}  followed by {n}/{len(persona_handles)} personas")

    if not new_handles:
        print("Nothing new to scrape. Done.")
        return

    # 4. Scrape new handles in parallel via xquik. Workers ONLY fetch from
    #    Apify — no DB access. A single main-thread writer persists items
    #    + upserts candidate_authors. Prevents DuckDB lock contention.
    print()
    print(f"Scraping {len(new_handles)} new handles (xquik, ~$0.002/handle, "
          f"concurrency={args.scrape_concurrency}, DB writes serial)…")

    # Skip handles that already have enough items (resume-safe).
    with storage.connect(read_only=True) as con:
        to_scrape = []
        for h in new_handles:
            if _existing_item_count(con, h) >= 30:
                continue
            to_scrape.append(h)
    skipped_existing = len(new_handles) - len(to_scrape)
    print(f"  skipping {skipped_existing} handles that already have >=30 items "
          f"(resume); fetching {len(to_scrape)}")

    t0 = time.time()
    n_fetched_items = 0
    n_persisted = 0
    n_failed = 0
    n_empty = 0
    handles_with_items: list[str] = []

    with storage.connect() as con:
        # Pre-insert source rows for everything (cheap, INSERT … ON CONFLICT NOOP)
        for h in to_scrape:
            _ensure_source_row(con, h)

        with ThreadPoolExecutor(max_workers=args.scrape_concurrency) as pool:
            futs = {pool.submit(scrape_handle_worker, h, args.tweets_per_handle): h
                    for h in to_scrape}
            for i, fut in enumerate(as_completed(futs), 1):
                handle = futs[fut]
                try:
                    h, items, status = fut.result()
                except Exception as e:
                    n_failed += 1
                    if i % 25 == 0 or i == len(to_scrape):
                        print(f"  ✓ {i}/{len(to_scrape)}  persisted={n_persisted} "
                              f"empty={n_empty} fail={n_failed} "
                              f"elapsed={time.time()-t0:.0f}s", flush=True)
                    continue
                if items is None:
                    if "0 items" in status:
                        n_empty += 1
                    else:
                        n_failed += 1
                else:
                    n_new = _persist_items(con, items)
                    n_fetched_items += len(items)
                    n_persisted += 1
                    handles_with_items.append(handle)
                if i % 25 == 0 or i == len(to_scrape):
                    print(f"  ✓ {i}/{len(to_scrape)}  persisted={n_persisted} "
                          f"empty={n_empty} fail={n_failed} "
                          f"elapsed={time.time()-t0:.0f}s", flush=True)

    print(f"\n  scrape results: persisted={n_persisted}, "
          f"empty={n_empty}, failed={n_failed}, "
          f"total_tweets={n_fetched_items}")

    # 5. Upsert candidate_authors for handles that now have enough items.
    print()
    print("Upserting candidate_authors for handles with >=30 items…")
    n_upserted = 0
    # Include the already-existing handles we skipped at scrape time, since some
    # may not yet have a candidate_authors row.
    candidate_handles = handles_with_items + new_handles
    seen: set[str] = set()
    with storage.connect() as con:
        for h in candidate_handles:
            hl = h.lower()
            if hl in seen:
                continue
            seen.add(hl)
            existing = _existing_item_count(con, h)
            if existing < 30:
                continue
            aid = upsert_candidate_author(con, h)
            n_upserted += 1
    print(f"  upserted {n_upserted} candidate_authors rows")

    print()
    print(f"=== expansion complete: {n_upserted} new eligible authors ready for persona generation ===")


if __name__ == "__main__":
    main()
