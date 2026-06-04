"""Per-persona reply-corpus scrape.

Pulls each twitter-only persona's last N replies via xquik/x-tweet-scraper
with `from:HANDLE filter:replies` search, plus the parent tweet body for each
reply (so the classifier sees the conversational context, not just the reply).

Output: per-persona `personas_twitter/<persona_id>/reply_corpus.jsonl` with one
row per reply:
  {
    "id":            reply tweet id,
    "text":          reply body,
    "createdAt":     iso timestamp,
    "inReplyToId":   parent tweet id (the persona was directly replying to this),
    "inReplyToUsername": parent author handle,
    "conversationId": root tweet id of the whole chain,
    "isQuote":       bool,
    "likeCount":     int,  # etc.
    "parent_text":   the parent tweet body (fetched separately), null on miss
    "parent_author": parent tweet author handle, null on miss
  }

This is the data input for `reply_corpus_analyzer.py`, which classifies each
row into a submode + embodied flag and computes per-persona distributions.

Cost model (per persona):
  - xquik reply pull: ~$0.00-0.005 for 100 replies (the bakeoff showed
    xquik billing at $0 for n=20 — likely free at small scale, or absorbed
    into platform fees. Budget $0.05 worst case.)
  - parent fetch via kaitoeasyapi tweet-by-id: ~$0.02 for 50 parent samples
    (~$0.0004 per tweet). We sample, not pull all parents.
  - Total: <$0.10/persona × 50 personas = <$5
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from world_context.apify_runner import ApifyRunner


PERSONA_DIR_DEFAULT = PROJECT_ROOT / "personas_twitter"


def _twitter_handle_for_persona(pdir: Path, persona_id: str) -> str | None:
    members_path = pdir / persona_id / "members.json"
    if not members_path.exists():
        return None
    try:
        members = json.loads(members_path.read_text())
        for m in members:
            kh = m.get("known_handles") or {}
            if "twitter" in kh:
                return kh["twitter"]
    except Exception:
        pass
    return None


def fetch_persona_replies(runner: ApifyRunner, handle: str, n: int = 100,
                           cap_usd: float = 0.10) -> tuple[list[dict], float]:
    """Pull the last N replies a user made via xquik search."""
    result = runner.run_tool(
        actor_id="xquik/x-tweet-scraper",
        input_params={
            "twitterContent": f"from:{handle} filter:replies",
            "maxItems": n,
            "queryType": "Latest",
        },
        cap_usd=cap_usd,
        source_id=f"persona_reply_corpus:{handle}",
    )
    if not result.accepted:
        return [], 0.0
    # Filter out platform-notice rows (KaitoEasy-style "API pricing reminder"
    # blobs) defensively; xquik shouldn't produce them but be safe.
    items = [it for it in result.items
              if isinstance(it.get("text"), str)
              and not it["text"].startswith("From KaitoEasyAPI")
              and not it["text"].startswith("From Apify")]
    return items, result.actual_usd


def fetch_parent_tweets(runner: ApifyRunner, tweet_ids: list[str],
                         cap_usd: float = 0.10) -> tuple[dict[str, dict], float]:
    """Fetch tweet bodies for a list of tweet IDs (the parents being replied to).

    Uses kaitoeasyapi/twitter-x-data-tweet-scraper-pay-per-result-cheapest
    with tweet-by-id input. Returns a dict keyed by tweet_id.
    """
    if not tweet_ids:
        return {}, 0.0
    # The kaitoeasyapi scraper accepts startUrls — URLs to specific tweets.
    start_urls = [{"url": f"https://twitter.com/i/web/status/{tid}"}
                   for tid in tweet_ids]
    result = runner.run_tool(
        actor_id="kaitoeasyapi/twitter-x-data-tweet-scraper-pay-per-result-cheapest",
        input_params={"startUrls": start_urls,
                       "maxItems": len(tweet_ids)},
        cap_usd=cap_usd,
        source_id=f"persona_reply_parents:{tweet_ids[0][:8]}",
    )
    if not result.accepted:
        return {}, 0.0
    by_id: dict[str, dict] = {}
    for it in result.items:
        if isinstance(it.get("text"), str) and it["text"].startswith("From KaitoEasyAPI"):
            continue
        tid = str(it.get("id") or "")
        if tid:
            by_id[tid] = it
    return by_id, result.actual_usd


def process_persona(runner: ApifyRunner, persona_id: str, handle: str,
                     pdir: Path, n: int, sample_parents: int) -> dict:
    out_path = pdir / persona_id / "reply_corpus.jsonl"
    replies, c1 = fetch_persona_replies(runner, handle, n=n)
    if not replies:
        return {"persona_id": persona_id, "handle": handle,
                "n_replies": 0, "cost_usd": c1, "out_path": None,
                "error": "no replies returned"}

    # Sample a subset for parent fetching — cap cost
    parents_to_fetch: list[str] = []
    for r in replies[:sample_parents]:
        tid = str(r.get("inReplyToId") or "").strip()
        if tid:
            parents_to_fetch.append(tid)
    parent_bodies, c2 = fetch_parent_tweets(runner, parents_to_fetch)

    # Write each reply with parent_text/parent_author when available
    rows = []
    for r in replies:
        parent_id = str(r.get("inReplyToId") or "")
        p = parent_bodies.get(parent_id) if parent_id else None
        parent_text = None
        parent_author = None
        if p:
            parent_text = p.get("text") or p.get("fullText")
            a = p.get("author") or {}
            if isinstance(a, dict):
                parent_author = a.get("userName") or a.get("screenName") \
                    or a.get("screen_name") or a.get("username")
        author_obj = r.get("author") or {}
        author_handle = (author_obj.get("userName")
                          or author_obj.get("screenName")
                          or author_obj.get("username") or handle) \
            if isinstance(author_obj, dict) else handle
        rows.append({
            "id":                 r.get("id"),
            "text":               r.get("text") or r.get("fullText") or "",
            "createdAt":          r.get("createdAt"),
            "inReplyToId":        parent_id or None,
            "inReplyToUsername":  r.get("inReplyToUsername"),
            "inReplyToUserId":    r.get("inReplyToUserId"),
            "conversationId":     r.get("conversationId"),
            "isQuoteStatus":      bool(r.get("isQuoteStatus")),
            "isReply":            bool(r.get("isReply")),
            "likeCount":          int(r.get("likeCount") or 0),
            "replyCount":         int(r.get("replyCount") or 0),
            "retweetCount":       int(r.get("retweetCount") or 0),
            "quoteCount":         int(r.get("quoteCount") or 0),
            "author_handle":      author_handle,
            "parent_text":        parent_text,
            "parent_author":      parent_author,
        })

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, default=str) + "\n")
    return {
        "persona_id": persona_id, "handle": handle,
        "n_replies": len(rows),
        "n_with_parent": sum(1 for r in rows if r["parent_text"]),
        "cost_usd": round(c1 + c2, 4),
        "out_path": str(out_path),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--personas", nargs="+", default=None,
                    help="Persona IDs to process (default: all in PERSONA_DIR)")
    ap.add_argument("--persona-dir", default=str(PERSONA_DIR_DEFAULT))
    ap.add_argument("--n", type=int, default=100, help="replies per persona")
    ap.add_argument("--sample-parents", type=int, default=50,
                    help="how many reply-parents to fetch per persona (for context)")
    ap.add_argument("--limit", type=int, default=None,
                    help="cap total personas processed")
    args = ap.parse_args()

    pdir = Path(args.persona_dir)
    if args.personas:
        pids = args.personas
    else:
        pids = sorted([p.name for p in pdir.iterdir()
                        if p.is_dir() and p.name.startswith("p_")])
    if args.limit:
        pids = pids[:args.limit]

    runner = ApifyRunner()
    total_cost = 0.0
    n_ok = 0
    n_skip = 0
    print(f"Processing {len(pids)} personas, target n={args.n} replies each")
    for pid in pids:
        handle = _twitter_handle_for_persona(pdir, pid)
        if not handle:
            print(f"  {pid}: SKIP — no twitter handle")
            n_skip += 1
            continue
        try:
            res = process_persona(runner, pid, handle, pdir, args.n,
                                    args.sample_parents)
        except Exception as e:
            print(f"  {pid} @{handle}: ERR {e!r}")
            continue
        total_cost += res.get("cost_usd", 0.0)
        if res.get("n_replies"):
            n_ok += 1
            print(f"  {pid} @{handle:20s}: {res['n_replies']:>3} replies "
                  f"({res.get('n_with_parent',0)} w/ parent) "
                  f"${res['cost_usd']:.4f} (cum ${total_cost:.4f})")
        else:
            print(f"  {pid} @{handle}: 0 replies returned ({res.get('error','')})")
        # tiny pause to avoid hammering the API
        time.sleep(0.5)
    print(f"\nDONE — {n_ok}/{len(pids)-n_skip} personas with reply corpus, "
          f"${total_cost:.4f} total spend")


if __name__ == "__main__":
    main()
