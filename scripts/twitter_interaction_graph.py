"""
Twitter expansion via interaction-graph mining (RT/reply patterns are higher
signal than mere @-mentions).

Strategy:
  1. Parse all existing 41k+ Twitter items for:
     - "RT @X:" patterns at the start of body (retweets — top signal)
     - "@X" at very start of body (replies — strong signal)
     - General @-mentions inside body (already captured before)
  2. Aggregate edge weights: RT × 3, reply × 2, mention × 1.
  3. Filter: candidates not already in sources.
  4. Admit top N by aggregated weight.
  5. Ingest with strict budget cap.

Uses the cheapest catalog actor (danek/twitter-timeline-ppr at $0.0003/tweet).
Default budget: $5.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter, defaultdict

from world_context import storage
from world_context.config import FRESHNESS_TARGET_H


JUNK_HANDLES = {
    "twitter", "x", "youtube", "home", "search", "i", "intent", "share",
    "claudeai", "thread", "you", "us", "them", "we", "the", "a", "an",
    "explore", "messages", "notifications", "compose",
}


def mine_interaction_graph(min_weight: int = 5) -> list[tuple[str, float, dict]]:
    """Mine Twitter items for RT/reply/mention edges. Returns sorted candidate list:
    [(handle, weight, breakdown), ...]
    """
    weights: dict[str, dict[str, int]] = defaultdict(lambda: {"rt": 0, "reply": 0, "mention": 0})
    rt_re = re.compile(r"^RT @([A-Za-z][\w_]{2,15}):", re.MULTILINE)
    reply_start_re = re.compile(r"^@([A-Za-z][\w_]{2,15})\b", re.MULTILINE)
    mention_re = re.compile(r"(?<![\w@])@([A-Za-z][\w_]{2,15})\b")

    with storage.connect(read_only=True) as con:
        existing = {r[0].split(":", 1)[1].lower() for r in con.execute(
            "SELECT source_id FROM sources WHERE platform='twitter'"
        ).fetchall()}
        rows = con.execute(
            "SELECT i.body FROM items i JOIN sources s USING(source_id) "
            "WHERE s.platform='twitter' AND i.body IS NOT NULL AND length(i.body) > 5 "
            "LIMIT 100000"
        ).fetchall()

    for (b,) in rows:
        if not b:
            continue
        # RT at start
        for m in rt_re.findall(b):
            h = m.lower()
            if h in JUNK_HANDLES or h in existing:
                continue
            weights[h]["rt"] += 1
        # Reply (@X at start, but not RT @X)
        # Quick test: if body starts with "@X" but NOT "RT @"
        if not b.lstrip().startswith("RT @"):
            for m in reply_start_re.findall(b[:100]):  # only first 100 chars
                h = m.lower()
                if h in JUNK_HANDLES or h in existing:
                    continue
                weights[h]["reply"] += 1
        # General @-mention (anywhere)
        for m in mention_re.findall(b):
            h = m.lower()
            if h in JUNK_HANDLES or h in existing:
                continue
            weights[h]["mention"] += 1

    # Score: RT × 3, reply × 2, mention × 1
    scored = []
    for h, w in weights.items():
        score = w["rt"] * 3 + w["reply"] * 2 + w["mention"] * 1
        if score >= min_weight:
            scored.append((h, score, dict(w)))
    scored.sort(key=lambda x: -x[1])
    return scored


def admit(handles: list[tuple[str, float, dict]]) -> int:
    n = 0
    with storage.connect() as con:
        for h, score, breakdown in handles:
            sid = f"twitter:{h}"
            try:
                con.execute(
                    "INSERT INTO sources(source_id, platform, native_handle, display_name, "
                    "topical_cluster, is_primary, audience_size, discovery_path, ingest_config, "
                    "freshness_target_h, status, tweet_role) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    [sid, "twitter", h, f"@{h}", None, False, -1,
                     json.dumps({
                         "strategy": "twitter_interaction_graph",
                         "score": score,
                         "rt": breakdown["rt"],
                         "reply": breakdown["reply"],
                         "mention": breakdown["mention"],
                     }),
                     json.dumps({}),
                     FRESHNESS_TARGET_H.get("twitter", 1),
                     "active", "external_social"],
                )
                n += 1
            except Exception:
                pass
        con.commit()
    return n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--budget", type=float, default=5.0)
    parser.add_argument("--max-handles", type=int, default=200)
    parser.add_argument("--min-weight", type=int, default=10)
    parser.add_argument("--tweets-per-handle", type=int, default=80)
    parser.add_argument("--admit-only", action="store_true")
    args = parser.parse_args()

    print(f"=== Twitter interaction-graph expansion (budget=${args.budget}) ===\n")
    print("Mining RT/reply/mention edges...")
    candidates = mine_interaction_graph(min_weight=args.min_weight)
    print(f"Found {len(candidates)} candidates with score >= {args.min_weight}")
    candidates = candidates[:args.max_handles]
    print(f"Top {len(candidates)} by weight:")
    for h, s, b in candidates[:15]:
        print(f"  {h:25s} score={s:>5d}  rt={b['rt']:>3d} reply={b['reply']:>3d} mention={b['mention']:>3d}")
    print("...")
    n_admitted = admit(candidates)
    print(f"\nAdmitted {n_admitted} new Twitter sources\n")

    if args.admit_only:
        return

    # Ingest with budget cap
    from world_context.adapters.twitter import TwitterAdapter
    from world_context import apify_runner as ar
    from world_context.ingest import _persist_items

    runner = ar.ApifyRunner()
    adapter = TwitterAdapter(runner=runner, tweets_per_call=args.tweets_per_handle)

    spent = 0.0
    persisted = 0
    attempted = 0
    for h, score, breakdown in candidates:
        if spent >= args.budget:
            print(f"\n!! Budget cap reached: ${spent:.2f}")
            break
        sid = f"twitter:{h}"
        with storage.connect(read_only=True) as con:
            row = con.execute("SELECT * FROM sources WHERE source_id=?", [sid]).fetchone()
            if not row:
                continue
            cols = [d[0] for d in con.description]
            src = dict(zip(cols, row))
        print(f"  ingesting @{h:20s} score={score:>4} spent=${spent:.2f}", flush=True, end="")
        try:
            t0 = time.time()
            res = adapter.fetch(src)
            with storage.connect() as con:
                n_p = _persist_items(con, res.items, sid)
                con.execute("UPDATE sources SET last_ingested_at=CURRENT_TIMESTAMP WHERE source_id=?", [sid])
                con.commit()
            with storage.connect(read_only=True) as con:
                cost_rows = con.execute(
                    f"SELECT actual_usd FROM cost_ledger WHERE call_id IN ({', '.join(['?']*len(res.cost_call_ids))})",
                    res.cost_call_ids,
                ).fetchall() if res.cost_call_ids else []
            call_cost = sum(c[0] or 0 for c in cost_rows)
            spent += call_cost
            persisted += n_p
            attempted += 1
            print(f"  -> {n_p:>3d} items, ${call_cost:.3f}", flush=True)
        except Exception as e:
            print(f"  ✗ err: {str(e)[:60]}", flush=True)
        time.sleep(0.3)

    print(f"\n=== DONE. {attempted} attempted, {persisted} items persisted, ${spent:.2f}/{args.budget} spent ===")


if __name__ == "__main__":
    main()
