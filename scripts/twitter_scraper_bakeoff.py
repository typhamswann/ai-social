"""
Bakeoff: compare cheap Twitter timeline scrapers against danek (current default).

For each (actor, handle) pair, run a small timeline pull, record:
  - actual_usd  (from Apify run details, after a brief reconciliation wait)
  - duration_s
  - items_returned
  - latest / oldest published_at (recency-window coverage)
  - composition (replies / retweets / quotes)
  - field coverage (which standard fields each item has)

Outputs JSON to data/eval/twitter_scraper_bakeoff.json and prints a summary table.

Candidates tested:
  - danek/twitter-timeline-ppr           (current baseline, $0.30/1K)
  - xquik/x-tweet-scraper                ($0.15/1K, OPs-only via advanced search)
  - fastcrawler/...v2                    ($0.20/1K + $0.001/run, search-based)

Skipped:
  - kaitoeasyapi/...cheapest             returns fake "mock_tweet" data on bad input
  - igolaizola/x-twitter-scraper-ppe     $1 minimum per run kills per-handle pattern
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from world_context.config import settings, load_env  # noqa: E402

load_env()
TOKEN = settings().apify_token
assert TOKEN, "No APIFY token"

# (actor_id, input_template)  — the input shape that matches danek's "OPs-mostly + native RTs"
# composition, modulo each actor's quirks.
CANDIDATES = [
    ("danek/twitter-timeline-ppr",
     lambda h, n: {"username": h, "max_posts": n}),

    # xquik uses search-based input. The -filter:replies operator strips replies,
    # giving us OPs + quote-tweets (xquik's search mode can't return native RTs).
    ("xquik/x-tweet-scraper",
     lambda h, n: {"twitterContent": f"from:{h} -filter:replies",
                   "maxItems": n, "queryType": "Latest"}),

    ("fastcrawler/tweet-x-twitter-scraper-0-2-1k-pay-per-result-v2",
     lambda h, n: {"searchTerms": [f"from:{h} -filter:replies"],
                   "maxItems": n, "sortBy": "Latest"}),
]

# Standard fields we care about for ingest/normalize
WANTED_FIELDS = {
    "id":        ("id", "tweet_id", "tweetId", "id_str", "conversationId"),
    "text":      ("text", "fullText", "full_text", "content"),
    "created":   ("created_at", "createdAt", "createdAtUnix", "timestamp"),
    "url":       ("url", "twitterUrl", "permalink", "tweetUrl"),
    "author":    ("author", "user", "screen_name", "screenname", "username", "user_screen_name"),
    "likes":     ("favorites", "favoriteCount", "likeCount", "likes"),
    "retweets":  ("retweets", "retweetCount", "retweet_count"),
    "replies":   ("replies", "replyCount", "reply_count", "comments"),
    "views":     ("views", "viewCount"),
    "lang":      ("lang", "language"),
    "media":     ("media", "extended_entities", "entities", "images"),
    "isReply":   ("inReplyToUserId", "inReplyTo", "in_reply_to_user_id", "isReply", "replyingTo"),
}


def has_any(d: dict, keys: tuple[str, ...]) -> bool:
    if not isinstance(d, dict):
        return False
    for k in keys:
        if k == "author":
            a = d.get("author") or d.get("user")
            if isinstance(a, dict) and any(a.get(x) for x in ("screen_name", "userName", "username")):
                return True
            if isinstance(d.get(k), str):
                return True
        elif k in d and d[k] not in (None, "", [], {}):
            return True
    return False


def parse_ts(v):
    if v is None: return None
    if isinstance(v, (int, float)):
        try: return datetime.fromtimestamp(v / 1000 if v > 1e12 else v, tz=timezone.utc)
        except Exception: return None
    if isinstance(v, str):
        try: return datetime.fromisoformat(v.replace("Z", "+00:00"))
        except Exception:
            try: return datetime.strptime(v, "%a %b %d %H:%M:%S %z %Y")
            except Exception: return None
    return None


def get_ts(item: dict):
    for k in WANTED_FIELDS["created"]:
        if k in item:
            t = parse_ts(item[k])
            if t: return t
    return None


def classify(item: dict) -> str:
    if item.get("type") == "mock_tweet": return "mock"
    if (item.get("isReply") or item.get("inReplyToUserId") or item.get("inReplyToId")
        or item.get("in_reply_to_user_id") or item.get("replyingTo")):
        return "reply"
    if item.get("isRetweet") or item.get("retweeted_tweet") or item.get("retweetedBy"):
        return "retweet"
    if item.get("isQuoteStatus") or item.get("quoted_tweet") or item.get("quoted"):
        return "quote"
    return "op"


def run_one(actor: str, input_fn, handle: str, n: int, cap_usd: float = 1.5):
    aid = actor.replace("/", "~")
    inp = input_fn(handle, n)
    t0 = time.monotonic()

    started = httpx.post(
        f"https://api.apify.com/v2/acts/{aid}/runs",
        params={"token": TOKEN, "maxTotalChargeUsd": cap_usd, "timeout": 240},
        json=inp, timeout=60.0,
    )
    if started.status_code >= 400:
        return {"actor": actor, "handle": handle,
                "error": f"start HTTP {started.status_code}: {started.text[:200]}"}

    run_id = started.json()["data"]["id"]
    wait = 1.0
    final = None
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        r = httpx.get(f"https://api.apify.com/v2/actor-runs/{run_id}",
                      params={"token": TOKEN}, timeout=30.0)
        d = r.json()["data"]
        if d["status"] in ("SUCCEEDED", "FAILED", "ABORTED", "TIMED-OUT"):
            final = d; break
        time.sleep(wait); wait = min(wait * 1.5, 8.0)

    duration = time.monotonic() - t0
    if not final:
        return {"actor": actor, "handle": handle, "error": "polling timed out",
                "duration_s": duration}

    actual = float(final.get("usageTotalUsd") or 0.0)
    status = final["status"]
    items: list[dict] = []
    if final.get("defaultDatasetId"):
        try:
            rr = httpx.get(
                f"https://api.apify.com/v2/datasets/{final['defaultDatasetId']}/items",
                params={"token": TOKEN, "format": "json", "clean": "true"},
                timeout=60.0,
            )
            if rr.status_code < 400:
                payload = rr.json()
                items = payload if isinstance(payload, list) else []
        except Exception as e:
            items = []

    composition = {"op": 0, "reply": 0, "retweet": 0, "quote": 0, "mock": 0}
    for it in items:
        composition[classify(it)] += 1

    field_cov = {}
    sample = items[:5]
    for k, ks in WANTED_FIELDS.items():
        hits = sum(1 for it in sample if has_any(it, ks))
        field_cov[k] = f"{hits}/{len(sample)}" if sample else "0/0"

    timestamps = [get_ts(it) for it in items if get_ts(it)]
    latest = max(timestamps).isoformat() if timestamps else None
    oldest = min(timestamps).isoformat() if timestamps else None

    return {
        "actor": actor,
        "handle": handle,
        "status": status,
        "run_id": run_id,
        "items_returned": len(items),
        "actual_usd": actual,
        "duration_s": round(duration, 1),
        "latest": latest,
        "oldest": oldest,
        "composition": composition,
        "field_coverage": field_cov,
    }


def reconcile_costs(rows: list[dict], wait_s: int = 30):
    """Re-fetch actor-run usage after a brief wait — Apify usage events can lag."""
    print(f"\nwaiting {wait_s}s for Apify cost reconciliation…", flush=True)
    time.sleep(wait_s)
    for row in rows:
        rid = row.get("run_id")
        if not rid: continue
        try:
            r = httpx.get(f"https://api.apify.com/v2/actor-runs/{rid}",
                          params={"token": TOKEN}, timeout=30.0)
            row["actual_usd"] = float(r.json()["data"].get("usageTotalUsd") or row.get("actual_usd") or 0.0)
        except Exception as e:
            print(f"  reconcile failed for {rid}: {e!r}")


def aggregate(rows: list[dict]) -> dict:
    """Aggregate rows per-actor."""
    by_actor: dict[str, dict] = {}
    for r in rows:
        a = r["actor"]
        agg = by_actor.setdefault(a, {
            "actor": a,
            "n_runs": 0, "n_errors": 0, "n_failed": 0,
            "items_total": 0, "cost_total_usd": 0.0,
            "duration_total_s": 0.0,
            "comp_total": {"op": 0, "reply": 0, "retweet": 0, "quote": 0, "mock": 0},
            "per_handle": {},
        })
        agg["n_runs"] += 1
        if r.get("error"):
            agg["n_errors"] += 1
            agg["per_handle"][r["handle"]] = {"err": r["error"][:80]}
            continue
        if r["status"] != "SUCCEEDED":
            agg["n_failed"] += 1
        agg["items_total"] += r["items_returned"]
        agg["cost_total_usd"] += r["actual_usd"]
        agg["duration_total_s"] += r["duration_s"]
        for k, v in r["composition"].items():
            agg["comp_total"][k] += v
        agg["per_handle"][r["handle"]] = {
            "n": r["items_returned"], "usd": r["actual_usd"],
            "comp": r["composition"], "status": r["status"],
        }
    for a, agg in by_actor.items():
        n = max(agg["items_total"], 1)
        agg["cost_per_1k_actual"] = round(agg["cost_total_usd"] * 1000 / n, 4)
    return by_actor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--handles", nargs="+", required=True,
                    help="space-separated list of X handles to test")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--cap-usd", type=float, default=1.5)
    ap.add_argument("--out", default="data/eval/twitter_scraper_bakeoff.json")
    args = ap.parse_args()

    all_rows = []
    for handle in args.handles:
        for actor, inp in CANDIDATES:
            print(f"\n— {actor:60} @{handle} (n={args.n})", flush=True)
            try:
                res = run_one(actor, inp, handle, args.n, args.cap_usd)
            except Exception as e:
                res = {"actor": actor, "handle": handle, "error": f"runner crash: {e!r}"}
            all_rows.append(res)
            if "error" in res:
                print(f"   ERROR: {res['error']}")
            else:
                comp = res["composition"]
                print(f"   {res['status']:9} items={res['items_returned']:>3} "
                      f"usd=${res['actual_usd']:.4f}  dur={res['duration_s']:>5.1f}s  "
                      f"op={comp['op']}/r={comp['reply']}/rt={comp['retweet']}/q={comp['quote']}/m={comp['mock']}")

    reconcile_costs(all_rows, wait_s=45)

    agg = aggregate(all_rows)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "handles": args.handles, "n_requested": args.n,
        "rows": all_rows, "aggregate": agg,
        "at": datetime.now(timezone.utc).isoformat(),
    }, indent=2, default=str))

    print("\n" + "=" * 100)
    print("AGGREGATE  (across {} handles, n={} per call)".format(len(args.handles), args.n))
    print("=" * 100)
    print(f"{'actor':60}  {'runs':>4}  {'err':>3}  {'fail':>4}  {'items':>5}  {'cost':>8}  {'$/1K':>7}  {'comp (op/r/rt/q/m)'}")
    for a, ag in agg.items():
        comp = ag["comp_total"]
        print(f"{a:60}  {ag['n_runs']:>4}  {ag['n_errors']:>3}  {ag['n_failed']:>4}  "
              f"{ag['items_total']:>5}  ${ag['cost_total_usd']:>6.4f}  "
              f"${ag['cost_per_1k_actual']:>5.3f}  "
              f"{comp['op']}/{comp['reply']}/{comp['retweet']}/{comp['quote']}/{comp['mock']}")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
