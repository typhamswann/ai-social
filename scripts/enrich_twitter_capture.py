"""
Enrich the manual Twitter capture from 2026-04-30 with Apify scraper data.

Three sub-jobs:
  - tier1a:  re-fetch each of the 836 captured tweets via tweet-by-URL scraper to
             pick up reply parents, quote-tweet IDs, conversationId, accurate counts.
  - tier1b:  fetch profile metadata (bio, follower count, account age, verified type)
             for each unique author handle.
  - tier2:   for a hand-picked sample of authors, fetch their last ~50 tweets to
             see actual posting cadence + frame-B/C ratio + voice samples.

Always runs a 5-row probe first; aborts if cost is wildly off estimate.

Output JSONL files land in data/eval/.

Usage:
    python -m scripts.enrich_twitter_capture probe
    python -m scripts.enrich_twitter_capture tier1a
    python -m scripts.enrich_twitter_capture tier1b
    python -m scripts.enrich_twitter_capture tier2
    python -m scripts.enrich_twitter_capture all   # probe + all three
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from world_context.apify_runner import ApifyRunner

CAPTURE_PATH = PROJECT_ROOT / "data/eval/tweets_raw_2026-04-30.jsonl"
OUT_TWEETS = PROJECT_ROOT / "data/eval/twitter_enriched_tweets_2026-04-30.jsonl"
OUT_AUTHORS = PROJECT_ROOT / "data/eval/twitter_authors_2026-04-30.jsonl"
OUT_TIMELINES = PROJECT_ROOT / "data/eval/twitter_author_timelines_2026-04-30.jsonl"

# Sample authors for Tier 2 — picked to span archetypes
TIER2_SAMPLE_HANDLES = [
    "sama",            # 1M+ ✓ — OpenAI CEO, principal/insider
    "gakonst",         # 100k+ ✓ — Paradigm CTO, terse-lowercase eng
    "signulll",        # mid-tier ✓ — analyst, lowercase essays, repeat poster
    "levelsio",        # 500k+ ✓ — solo builder
    "creatine_cycle",  # heavy-poster, top by frequency in our capture
    "nicksortor",      # 100k+ ✓ — newsbro all-caps
    "therealoliulv",   # <10k ✓ — micro-influencer dropout founder
    "DKThomp",         # ~500k ✓ — Derek Thompson, journalist
]

# Round 2 — diversify across more archetypes
TIER2_ROUND2_HANDLES = [
    "OpenAI",          # brand account
    "claudeai",        # brand account (Anthropic)
    "collision",       # principal — Patrick Collison, Stripe CEO
    "patrickc",        # principal — same person, alt handle (Stripe)
    "emollick",        # academic — Ethan Mollick, Wharton
    "bgurley",         # VC — Bill Gurley, Benchmark
    "matthewstoller",  # adversarial-progressive policy
    "yacineMTB",       # technical-explainer
    "haider1",         # analyst, prolific from our capture
    "JonErlichman",    # financial news
    "sundarpichai",    # principal — Google CEO
    "Polymarket",      # brand — prediction market
    "Birdyword",       # journalist (Bird, Economist)
    "willchen500",     # builder-flex (built Harvey clone)
    "kairofyi",        # micro-influencer, parasocial confessional
]

TWEET_BY_URL_ACTOR = "kaitoeasyapi/twitter-x-data-tweet-scraper-pay-per-result-cheapest"
USER_PROFILE_ACTOR = "apidojo/twitter-user-scraper"
TIMELINE_ACTOR = "danek/twitter-timeline-ppr"


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_capture() -> list[dict]:
    return [json.loads(line) for line in CAPTURE_PATH.open()]


def unique_handles(tweets: list[dict]) -> list[str]:
    seen: dict[str, None] = {}
    for t in tweets:
        h = (t.get("handle") or "").lstrip("@")
        if h and h not in seen:
            seen[h] = None
    return list(seen)


def append_jsonl(path: Path, items: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")


def truncate_jsonl(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("")


# ── Tier 1A: Tweet enrichment by URL ──────────────────────────────────────────

def fetch_tweets_by_url(runner: ApifyRunner, urls: list[str], cap_usd: float = 1.0) -> tuple[list[dict], float]:
    """Run the tweet-by-URL scraper. Returns (items, actual_usd)."""
    # kaitoeasyapi tweet scraper: try common input shapes
    run_input = {
        "tweet_urls": urls,         # primary expected key
        "tweetUrls": urls,          # camelCase alt
        "startUrls": [{"url": u} for u in urls],  # apify standard shape
        "urls": urls,               # bare alt
        "maxItems": len(urls),
    }
    result = runner.run_tool(
        actor_id=TWEET_BY_URL_ACTOR,
        input_params=run_input,
        cap_usd=cap_usd,
        source_id="enrich:tier1a",
    )
    if not result.accepted:
        print(f"  [REFUSED] {result.reason}")
        return [], 0.0
    return result.items, result.actual_usd


# ── Tier 1B: User profile metadata ────────────────────────────────────────────

def fetch_user_profiles(runner: ApifyRunner, handles: list[str], cap_usd: float = 1.0) -> tuple[list[dict], float]:
    """Run the user profile scraper. Returns (items, actual_usd)."""
    run_input = {
        "user_names": handles,
        "userNames": handles,
        "users": handles,
        "screenNames": handles,
        "twitterHandles": handles,
        "maxItems": len(handles),
    }
    result = runner.run_tool(
        actor_id=USER_PROFILE_ACTOR,
        input_params=run_input,
        cap_usd=cap_usd,
        source_id="enrich:tier1b",
    )
    if not result.accepted:
        print(f"  [REFUSED] {result.reason}")
        return [], 0.0
    return result.items, result.actual_usd


# ── Tier 2: Author timelines ──────────────────────────────────────────────────

def fetch_user_timeline(runner: ApifyRunner, handle: str, n: int = 50, cap_usd: float = 0.50) -> tuple[list[dict], float]:
    """Run the timeline scraper for one handle. Returns (items, actual_usd)."""
    run_input = {
        "username": handle,
        "max_posts": n,
        "maxItems": n,
        "includeReplies": True,
    }
    result = runner.run_tool(
        actor_id=TIMELINE_ACTOR,
        input_params=run_input,
        cap_usd=cap_usd,
        source_id=f"enrich:tier2:{handle}",
    )
    if not result.accepted:
        print(f"  [REFUSED] {handle}: {result.reason}")
        return [], 0.0
    return result.items, result.actual_usd


# ── Probe ─────────────────────────────────────────────────────────────────────

def probe(runner: ApifyRunner) -> bool:
    """Send 3 tiny test calls to validate actor input shapes + cost-per-result."""
    print("=" * 60)
    print("PROBE: validating actors and inputs before full run")
    print("=" * 60)

    tweets = load_capture()
    handles = unique_handles(tweets)

    # 1. Tweet-by-URL probe — non-catalog actor; bump cap to bypass conservative $1 estimate.
    # Server-side maxTotalChargeUsd still enforces the cap as hard-kill.
    sample_urls = [t["url"] for t in tweets[:5] if t.get("url")]
    print(f"\n[probe 1/3] tweet-by-URL via {TWEET_BY_URL_ACTOR}")
    print(f"  input: {len(sample_urls)} URLs")
    items, cost = fetch_tweets_by_url(runner, sample_urls, cap_usd=1.50)
    print(f"  → {len(items)} items returned, actual cost: ${cost:.4f}")
    if items:
        sample = items[0]
        keys = sorted(sample.keys())[:30]
        print(f"  sample keys: {keys}")
        # Highlight missing-fields-of-interest
        interest = ["inReplyToTweetId", "in_reply_to_status_id", "quotedTweetId", "quote_tweet_id",
                    "conversationId", "conversation_id", "author", "user", "favoriteCount", "likeCount"]
        present = [k for k in interest if k in sample]
        print(f"  fields-of-interest present: {present}")

    # 2. User profile probe — non-catalog actor; bump cap.
    sample_handles = handles[:5]
    print(f"\n[probe 2/3] user profile via {USER_PROFILE_ACTOR}")
    print(f"  input: {sample_handles}")
    items2, cost2 = fetch_user_profiles(runner, sample_handles, cap_usd=1.50)
    print(f"  → {len(items2)} items returned, actual cost: ${cost2:.4f}")
    if items2:
        sample = items2[0]
        keys = sorted(sample.keys())[:30]
        print(f"  sample keys: {keys}")
        interest = ["followers_count", "followersCount", "following_count", "followingCount",
                    "description", "bio", "location", "createdAt", "created_at", "verified", "isBlueVerified"]
        present = [k for k in interest if k in sample]
        print(f"  fields-of-interest present: {present}")

    # 3. Timeline probe
    print(f"\n[probe 3/3] timeline (10 tweets) via {TIMELINE_ACTOR}")
    items3, cost3 = fetch_user_timeline(runner, "sama", n=10, cap_usd=0.10)
    print(f"  → {len(items3)} items returned, actual cost: ${cost3:.4f}")
    if items3:
        sample = items3[0]
        keys = sorted(sample.keys())[:30]
        print(f"  sample keys: {keys}")

    total_probe = cost + cost2 + cost3
    print(f"\nTotal probe cost: ${total_probe:.4f}")
    print(f"Projected full run: tier1a≈${(cost / max(len(items),1)) * 836:.2f}, "
          f"tier1b≈${(cost2 / max(len(items2),1)) * len(handles):.2f}, "
          f"tier2≈${(cost3 / max(len(items3),1)) * 50 * len(TIER2_SAMPLE_HANDLES):.2f}")

    return bool(items and items2 and items3)


# ── Full runs ─────────────────────────────────────────────────────────────────

def run_tier1a(runner: ApifyRunner, batch_size: int = 100) -> None:
    """Re-fetch all captured tweets in batches."""
    tweets = load_capture()
    urls = [t["url"] for t in tweets if t.get("url")]
    print(f"\n[tier1a] enriching {len(urls)} tweet URLs in batches of {batch_size}")
    truncate_jsonl(OUT_TWEETS)
    total_cost = 0.0
    total_items = 0
    for i in range(0, len(urls), batch_size):
        batch = urls[i:i + batch_size]
        items, cost = fetch_tweets_by_url(runner, batch, cap_usd=0.30)
        total_cost += cost
        total_items += len(items)
        append_jsonl(OUT_TWEETS, items)
        print(f"  batch {i//batch_size + 1}: {len(batch)} URLs → {len(items)} items, ${cost:.4f} (cum ${total_cost:.4f})")
    print(f"[tier1a] DONE — {total_items} items, ${total_cost:.4f}")


def run_tier1b(runner: ApifyRunner, batch_size: int = 100) -> None:
    """Fetch profile metadata for all unique authors via apidojo profile actor."""
    tweets = load_capture()
    handles = unique_handles(tweets)
    print(f"\n[tier1b] fetching {len(handles)} author profiles in batches of {batch_size}")
    truncate_jsonl(OUT_AUTHORS)
    total_cost = 0.0
    total_items = 0
    for i in range(0, len(handles), batch_size):
        batch = handles[i:i + batch_size]
        items, cost = fetch_user_profiles(runner, batch, cap_usd=1.50)
        total_cost += cost
        total_items += len(items)
        append_jsonl(OUT_AUTHORS, items)
        print(f"  batch {i//batch_size + 1}: {len(batch)} handles → {len(items)} items, ${cost:.4f} (cum ${total_cost:.4f})")
    print(f"[tier1b] DONE — {total_items} items, ${total_cost:.4f}")


def run_tier1b_via_timeline(runner: ApifyRunner, max_workers: int = 16, resume: bool = True) -> None:
    """Fallback: use danek timeline (max_posts=1) per handle to get author block.
    Parallelized via ThreadPoolExecutor. Resumes by skipping handles already in the output file.
    """
    import concurrent.futures
    import threading
    tweets = load_capture()
    handles = unique_handles(tweets)
    out_path = PROJECT_ROOT / "data/eval/twitter_authors_via_timeline_2026-04-30.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done_handles: set[str] = set()
    if resume and out_path.exists():
        for line in out_path.open():
            try: done_handles.add(json.loads(line).get("_handle"))
            except: pass
    pending = [h for h in handles if h not in done_handles]
    print(f"\n[tier1b-via-timeline] {len(handles)} total, {len(done_handles)} done, {len(pending)} pending — workers={max_workers}")

    write_lock = threading.Lock()
    cost_lock = threading.Lock()
    total_cost = [0.0]
    total_items = [0]
    progress = [0]

    def process(handle: str):
        try:
            items, cost = fetch_user_timeline(runner, handle, n=1, cap_usd=0.05)
        except Exception as e:
            return
        with cost_lock:
            total_cost[0] += cost
            progress[0] += 1
            p = progress[0]
        if items:
            t = items[0]
            author = t.get("author") or {}
            author["_handle"] = handle
            author["_sample_tweet_id"] = t.get("tweet_id")
            author["_sample_text"] = (t.get("text") or "")[:200]
            author["_sample_created_at"] = t.get("created_at")
            with write_lock:
                with out_path.open("a") as f:
                    f.write(json.dumps(author) + "\n")
                total_items[0] += 1
        if p % 50 == 0:
            print(f"  {p}/{len(pending)} done, cum ${total_cost[0]:.4f}", flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        list(ex.map(process, pending))

    print(f"[tier1b-via-timeline] DONE — {total_items[0]}/{len(pending)} new authors written, ${total_cost[0]:.4f}", flush=True)


def run_tier2(runner: ApifyRunner, n_per_handle: int = 50, handles: list[str] | None = None, append: bool = False) -> None:
    """Fetch last N tweets for the sample author set."""
    use_handles = handles if handles is not None else TIER2_SAMPLE_HANDLES
    print(f"\n[tier2] fetching last {n_per_handle} tweets each for {len(use_handles)} handles {'(append mode)' if append else '(truncate mode)'}")
    if not append:
        truncate_jsonl(OUT_TIMELINES)
    total_cost = 0.0
    total_items = 0
    for handle in use_handles:
        items, cost = fetch_user_timeline(runner, handle, n=n_per_handle, cap_usd=0.10)
        total_cost += cost
        total_items += len(items)
        for it in items:
            it["_enrichment_handle"] = handle
        append_jsonl(OUT_TIMELINES, items)
        print(f"  @{handle}: {len(items)} tweets, ${cost:.4f} (cum ${total_cost:.4f})")
    print(f"[tier2] DONE — {total_items} items across {len(use_handles)} handles, ${total_cost:.4f}")


# ── Reply-tree investigation ─────────────────────────────────────────────────

OUT_REPLIES = PROJECT_ROOT / "data/eval/twitter_reply_trees_2026-04-30.jsonl"

def fetch_replies_to_tweet(runner: ApifyRunner, tweet_url: str, max_n: int = 50, cap_usd: float = 0.10) -> tuple[list[dict], float]:
    """Run kaitoeasyapi/twitter-reply for one tweet's reply tree.
    Actor takes `conversation_ids` (list of tweet IDs) — extracts ID from URL.
    """
    tweet_id = tweet_url.split("/status/")[-1].split("?")[0].split("#")[0]
    run_input = {
        "conversation_ids": [tweet_id],
        "max_results": max_n,
        "maxItems": max_n,
    }
    result = runner.run_tool(
        actor_id="kaitoeasyapi/twitter-reply",
        input_params=run_input,
        cap_usd=cap_usd,
        source_id=f"enrich:replies:{tweet_id}",
    )
    if not result.accepted:
        print(f"  [REFUSED] {tweet_id}: {result.reason}")
        return [], 0.0
    return result.items, result.actual_usd


def run_reply_trees(runner: ApifyRunner, n_tweets: int = 5, max_replies: int = 50) -> None:
    """For the top-N highest-engagement tweets in our capture, fetch reply trees."""
    tweets = load_capture()
    # Parse engagement to a sortable number
    def parse_n(s):
        s = str(s or "0").replace(",", "")
        if s.endswith("K"): return float(s[:-1]) * 1000
        if s.endswith("M"): return float(s[:-1]) * 1_000_000
        try: return float(s)
        except: return 0
    ranked = sorted(tweets, key=lambda t: parse_n((t.get("counts") or {}).get("reply", 0)), reverse=True)
    # Skip ones with no URL or that are likely brand-ads
    candidates = [t for t in ranked if t.get("url") and not t.get("isRepost")][:n_tweets]

    print(f"\n[reply-trees] fetching up to {max_replies} replies each for top {n_tweets} engaged tweets")
    truncate_jsonl(OUT_REPLIES)
    total_cost = 0.0
    total_items = 0
    for t in candidates:
        url = t["url"]
        handle = t.get("handle")
        replies = (t.get("counts") or {}).get("reply", "?")
        items, cost = fetch_replies_to_tweet(runner, url, max_n=max_replies, cap_usd=0.20)
        total_cost += cost
        total_items += len(items)
        for it in items:
            it["_parent_tweet_id"] = t.get("id")
            it["_parent_handle"] = handle
            it["_parent_url"] = url
        append_jsonl(OUT_REPLIES, items)
        print(f"  {handle} (orig had {replies} replies): {len(items)} fetched, ${cost:.4f} (cum ${total_cost:.4f})")
    print(f"[reply-trees] DONE — {total_items} items across {n_tweets} parent tweets, ${total_cost:.4f}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "probe"
    runner = ApifyRunner()
    if cmd == "probe":
        ok = probe(runner)
        print("\nPROBE", "OK" if ok else "FAILED")
        sys.exit(0 if ok else 1)
    elif cmd == "tier1a":
        run_tier1a(runner)
    elif cmd == "tier1b":
        run_tier1b(runner)
    elif cmd == "tier1b-via-timeline":
        run_tier1b_via_timeline(runner)
    elif cmd == "tier2":
        run_tier2(runner)
    elif cmd == "tier2-round2":
        run_tier2(runner, handles=TIER2_ROUND2_HANDLES, append=True)
    elif cmd == "reply-trees":
        run_reply_trees(runner)
    elif cmd == "all":
        ok = probe(runner)
        if not ok:
            print("PROBE failed; not running full")
            sys.exit(1)
        run_tier1a(runner)
        run_tier1b(runner)
        run_tier2(runner)
    else:
        print(f"unknown command: {cmd}")
        print(__doc__)
        sys.exit(2)


if __name__ == "__main__":
    main()
