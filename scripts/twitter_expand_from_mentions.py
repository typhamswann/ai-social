"""
Admit Twitter handles mined from existing items, then ingest tweets via the
cheapest catalog actor (danek/twitter-timeline-ppr at $0.0003/tweet).

Hard budget cap: $20 by default (well under $30 ceiling). Stops on cap.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter

from world_context import storage
from world_context.config import FRESHNESS_TARGET_H


def mine_handles_from_items(min_mentions: int = 3, max_handles: int = 400) -> list[tuple[str, int]]:
    """Return top-N candidate handles ordered by mention count, excluding ones
    already in the sources table."""
    handles = Counter()
    junk = {
        "twitter", "x", "youtube", "home", "search", "i", "intent", "share",
        "claudeai", "thread", "you", "us", "them", "we",
    }
    with storage.connect(read_only=True) as con:
        rows = con.execute(
            "SELECT body FROM items WHERE body LIKE '%@%' OR body LIKE '%twitter.com%' "
            "OR body LIKE '%x.com%' LIMIT 200000"
        ).fetchall()
        for (b,) in rows:
            if not b: continue
            for m in re.finditer(r"https?://(?:www\.)?(?:twitter|x)\.com/([\w_]{2,15})/?(?:\?|$|\s|/status)", b):
                h = m.group(1).lower()
                if h not in junk:
                    handles[h] += 1
            for m in re.finditer(r"(?<![\w@])@([a-zA-Z][\w_]{2,15})\b", b):
                h = m.group(1).lower()
                if h not in junk:
                    handles[h] += 1
        existing = {r[0].split(":", 1)[1].lower() for r in con.execute(
            "SELECT source_id FROM sources WHERE platform='twitter'"
        ).fetchall()}
    candidates = [(h, n) for h, n in handles.most_common(max_handles * 2)
                  if h not in existing and n >= min_mentions]
    # Filter: skip handles that look like noise (3+ digit suffixes likely temp accounts)
    filtered = []
    for h, n in candidates:
        if re.match(r"^[a-z]+\d{4,}$", h):  # word + 4+ digits
            continue
        filtered.append((h, n))
        if len(filtered) >= max_handles:
            break
    return filtered


def admit_handles(handles: list[tuple[str, int]]) -> int:
    n = 0
    with storage.connect() as con:
        for h, mentions in handles:
            sid = f"twitter:{h}"
            try:
                con.execute(
                    "INSERT INTO sources(source_id, platform, native_handle, display_name, "
                    "topical_cluster, is_primary, audience_size, discovery_path, ingest_config, "
                    "freshness_target_h, status, tweet_role) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    [sid, "twitter", h, f"@{h}", None, False, -1,
                     json.dumps({"strategy": "items_mention_mining", "mentions": mentions}),
                     json.dumps({}),
                     FRESHNESS_TARGET_H.get("twitter", 1),
                     "active",
                     "external_social"],
                )
                n += 1
            except Exception:
                pass
        con.commit()
    return n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--budget", type=float, default=20.0)
    parser.add_argument("--per-call-cap", type=float, default=0.10)
    parser.add_argument("--max-handles", type=int, default=300)
    parser.add_argument("--min-mentions", type=int, default=3)
    parser.add_argument("--tweets-per-handle", type=int, default=80)
    parser.add_argument("--admit-only", action="store_true")
    args = parser.parse_args()

    print(f"=== Twitter handle expansion (budget=${args.budget}, per-call=${args.per_call_cap}) ===\n")
    print(f"Mining candidate handles from items.body...")
    candidates = mine_handles_from_items(min_mentions=args.min_mentions, max_handles=args.max_handles)
    print(f"Found {len(candidates)} candidates (>={args.min_mentions} mentions, not already in sources)")
    if not candidates:
        return
    n_admitted = admit_handles(candidates)
    print(f"Admitted {n_admitted} new Twitter sources\n")
    if args.admit_only:
        return

    # Ingest each via Twitter adapter with budget cap
    from world_context.adapters.twitter import TwitterAdapter
    from world_context import apify_runner as ar
    from world_context.ingest import _persist_items

    runner = ar.ApifyRunner()
    adapter = TwitterAdapter(runner=runner, tweets_per_call=args.tweets_per_handle)

    spent_usd = 0.0
    total_persisted = 0
    n_attempted = 0
    for h, mentions in candidates:
        if spent_usd >= args.budget:
            print(f"\n!! Budget cap reached: ${spent_usd:.2f} >= ${args.budget:.2f}; stopping")
            break
        sid = f"twitter:{h}"
        with storage.connect(read_only=True) as con:
            src_row = con.execute(
                "SELECT * FROM sources WHERE source_id = ?", [sid]
            ).fetchone()
            if src_row:
                cols = [d[0] for d in con.description]
                src = dict(zip(cols, src_row))
            else:
                continue
        print(f"  ingesting @{h:20s} (mentions={mentions:>3d}, spent=${spent_usd:.2f})", flush=True, end="")
        try:
            t0 = time.time()
            res = adapter.fetch(src)
            with storage.connect() as con:
                n_p = _persist_items(con, res.items, sid)
                con.execute("UPDATE sources SET last_ingested_at=CURRENT_TIMESTAMP WHERE source_id=?", [sid])
                con.commit()
            # Cost lookup
            with storage.connect(read_only=True) as con:
                cost_rows = con.execute(
                    f"SELECT actual_usd FROM cost_ledger WHERE call_id IN ({', '.join(['?']*len(res.cost_call_ids))})",
                    res.cost_call_ids,
                ).fetchall() if res.cost_call_ids else []
            call_cost = sum(c[0] or 0 for c in cost_rows)
            spent_usd += call_cost
            total_persisted += n_p
            n_attempted += 1
            print(f"  -> {n_p:>3d} items, ${call_cost:.3f} ({time.time()-t0:.1f}s)", flush=True)
        except Exception as e:
            print(f"  ✗ err: {str(e)[:80]}", flush=True)
        time.sleep(0.3)

    print(f"\n=== DONE. {n_attempted} handles attempted, {total_persisted} items persisted, "
          f"spent ${spent_usd:.2f} of ${args.budget:.2f} budget ===")


if __name__ == "__main__":
    main()
