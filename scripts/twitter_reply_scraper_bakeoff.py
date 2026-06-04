"""Bakeoff: which Apify actor reliably returns a USER's own REPLY timeline.

Our current scrapers strip replies (verified in twitter_scraper_bakeoff.json:
all three actors returned 0% replies for the standard handle queries). We need
per-persona reply corpora to drive the empirical reply-distribution
architecture. This script tests candidate actors with `from:USER filter:replies`
(positive filter — note the missing minus) and reports:
  - items_returned (we want non-zero)
  - reply_rate (we want close to 100% — these are *all* replies)
  - field coverage for reply metadata: inReplyToId, conversationId,
    inReplyToUsername (needed downstream)

Outputs JSON to data/eval/twitter_reply_scraper_bakeoff.json and a print summary.

Candidates:
  - xquik/x-tweet-scraper                ($0.15/1K)
  - fastcrawler/tweet-x-twitter-scraper  ($0.20/1K + $0.001/run)
  - kaitoeasyapi/...cheapest             ($0.40/1K, returns mocks on bad input)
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

# Note the positive filter — `filter:replies` not `-filter:replies`. That gives
# us ONLY the user's replies.
CANDIDATES = [
    ("xquik/x-tweet-scraper",
     lambda h, n: {"twitterContent": f"from:{h} filter:replies",
                   "maxItems": n, "queryType": "Latest"}),
    ("fastcrawler/tweet-x-twitter-scraper-0-2-1k-pay-per-result-v2",
     lambda h, n: {"searchTerms": [f"from:{h} filter:replies"],
                   "maxItems": n, "sortBy": "Latest"}),
    # kaitoeasyapi cheapest scraper — try the search input shape
    ("kaitoeasyapi/twitter-x-data-tweet-scraper-pay-per-result-cheapest",
     lambda h, n: {"searchQueries": [f"from:{h} filter:replies"],
                   "maxItems": n}),
]


# Fields needed downstream for per-persona reply analysis. Coverage check
# requires the reply-chain pointers, not just text.
REPLY_FIELDS = {
    "id":                 ("id", "tweet_id", "tweetId", "id_str"),
    "text":               ("text", "fullText", "full_text", "content"),
    "inReplyToId":        ("inReplyToId", "in_reply_to_status_id_str",
                            "in_reply_to_status_id", "replyToId"),
    "conversationId":     ("conversationId", "conversation_id"),
    "inReplyToUsername":  ("inReplyToUsername", "in_reply_to_screen_name",
                            "replyToUsername"),
    "inReplyToUserId":    ("inReplyToUserId", "in_reply_to_user_id_str",
                            "in_reply_to_user_id"),
    "createdAt":          ("createdAt", "created_at", "timestamp"),
    "author":             ("author", "user"),
    "metrics":            ("retweetCount", "replyCount", "likeCount"),
}


def has_field(d: dict, keys: tuple[str, ...]) -> bool:
    if not isinstance(d, dict):
        return False
    for k in keys:
        if k == "author":
            a = d.get("author") or d.get("user")
            if isinstance(a, dict) and any(a.get(x) for x in
                                            ("screen_name", "userName",
                                             "username", "screenName")):
                return True
        elif k == "metrics":
            for kk in keys:
                if d.get(kk) not in (None, "", 0, "0"):
                    return True
        elif k in d and d[k] not in (None, "", [], {}):
            return True
    return False


def classify_reply(d: dict) -> bool:
    """Is this row actually a reply (not an OP / RT / quote)?"""
    if d.get("isReply") is True:
        return True
    for k in ("inReplyToId", "in_reply_to_status_id", "in_reply_to_status_id_str",
               "inReplyToStatusId"):
        if d.get(k):
            return True
    text = d.get("text") or d.get("fullText") or ""
    if text.startswith("@"):
        return True
    return False


def run_one(actor: str, input_fn, handle: str, n: int, cap_usd: float = 0.50):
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
            final = d
            break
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
        except Exception:
            items = []
    # Filter out KaitoEasy notice rows (their "API pricing reminder" string)
    items = [it for it in items if not (isinstance(it.get("text"), str)
                                          and it["text"].startswith(
                                              "From KaitoEasyAPI"))]
    n_reply = sum(1 for it in items if classify_reply(it))
    field_cov = {k: 0 for k in REPLY_FIELDS}
    sample = items[:10]
    for k, ks in REPLY_FIELDS.items():
        hits = sum(1 for it in sample if has_field(it, ks))
        field_cov[k] = f"{hits}/{len(sample)}" if sample else "0/0"
    first_text = (items[0].get("text", "")[:120] if items else "")
    return {
        "actor": actor, "handle": handle, "status": status,
        "items_returned": len(items),
        "n_reply": n_reply,
        "reply_rate": round(n_reply / max(1, len(items)), 3),
        "actual_usd": actual, "duration_s": round(duration, 1),
        "field_coverage": field_cov,
        "sample_text": first_text,
        "sample_keys": sorted(list(items[0].keys()))[:25] if items else [],
        "run_id": run_id,
    }


def reconcile_costs(rows: list[dict], wait_s: int = 30):
    print(f"\nwaiting {wait_s}s for Apify cost reconciliation…", flush=True)
    time.sleep(wait_s)
    for row in rows:
        rid = row.get("run_id")
        if not rid:
            continue
        try:
            r = httpx.get(f"https://api.apify.com/v2/actor-runs/{rid}",
                          params={"token": TOKEN}, timeout=30.0)
            row["actual_usd"] = float(r.json()["data"].get("usageTotalUsd")
                                         or row.get("actual_usd") or 0.0)
        except Exception as e:
            print(f"  reconcile failed for {rid}: {e!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--handles", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--cap-usd", type=float, default=0.30)
    ap.add_argument("--out", default="data/eval/twitter_reply_scraper_bakeoff.json")
    args = ap.parse_args()
    all_rows = []
    for handle in args.handles:
        for actor, inp in CANDIDATES:
            print(f"\n— {actor:60s} @{handle} (n={args.n})", flush=True)
            try:
                res = run_one(actor, inp, handle, args.n, args.cap_usd)
            except Exception as e:
                res = {"actor": actor, "handle": handle,
                        "error": f"runner crash: {e!r}"}
            all_rows.append(res)
            if "error" in res:
                print(f"   ERROR: {res['error']}")
            else:
                print(f"   {res['status']:9} items={res['items_returned']:>3}"
                      f" n_reply={res['n_reply']:>3} reply_rate={res['reply_rate']:.0%}"
                      f" cost=${res['actual_usd']:.4f}"
                      f"  parents covered: inReplyToId={res['field_coverage']['inReplyToId']}")
                if res.get("sample_text"):
                    print(f"   sample: {res['sample_text']!r}")
    reconcile_costs(all_rows, wait_s=20)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "handles": args.handles, "n_requested": args.n,
        "rows": all_rows,
        "at": datetime.now(timezone.utc).isoformat(),
    }, indent=2, default=str))
    print("\n" + "=" * 80)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
