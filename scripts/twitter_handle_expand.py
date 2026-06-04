"""
Admit Twitter handles discovered from Substack /about pages, then run the
existing Twitter adapter against them with a strict budget cap.

Budget: defaults to $20 (can be raised with --budget). Per-call cap: $0.50.
Uses the cheapest catalog actor (danek/twitter-timeline-ppr at $0.0003/tweet).
"""
from __future__ import annotations

import argparse
import json
import time

from world_context import storage
from world_context.config import FRESHNESS_TARGET_H


def admit_twitter_handles_from_substack_about(min_only: bool = True) -> int:
    """Admit twitter:<handle> sources for every Twitter handle found on a
    Substack /about page that we don't already have."""
    with storage.connect(read_only=True) as con:
        rows = con.execute(
            "SELECT DISTINCT handle FROM cross_platform_handles "
            "WHERE platform='twitter' "
        ).fetchall()
    handles = sorted({h[0].lower() for h in rows})
    print(f"Found {len(handles)} unique Twitter handles in cross_platform_handles")
    with storage.connect(read_only=True) as con:
        existing = {r[0].split(":", 1)[1].lower() for r in con.execute(
            "SELECT source_id FROM sources WHERE platform='twitter'"
        ).fetchall()}
    new_handles = [h for h in handles if h not in existing]
    print(f"  {len(existing)} Twitter sources already admitted; {len(new_handles)} are new")
    if not new_handles:
        return 0
    n = 0
    with storage.connect() as con:
        for h in new_handles:
            sid = f"twitter:{h}"
            try:
                con.execute(
                    "INSERT INTO sources(source_id, platform, native_handle, display_name, "
                    "topical_cluster, is_primary, audience_size, discovery_path, ingest_config, "
                    "freshness_target_h, status, tweet_role) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    [sid, "twitter", h, f"@{h}", None, False, -1,
                     json.dumps({"strategy": "substack_about_handle"}),
                     json.dumps({}),
                     FRESHNESS_TARGET_H.get("twitter", 1),
                     "active",
                     "external_social"],
                )
                n += 1
            except Exception as e:
                # source already exists with different case
                pass
        con.commit()
    return n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--budget", type=float, default=20.0,
                        help="Total budget for this run (USD)")
    parser.add_argument("--per-call-cap", type=float, default=0.50)
    parser.add_argument("--admit-only", action="store_true",
                        help="Just admit handles, don't ingest")
    parser.add_argument("--max-sources", type=int, default=None)
    parser.add_argument("--tweets-per-handle", type=int, default=80)
    args = parser.parse_args()

    n_new = admit_twitter_handles_from_substack_about()
    print(f"\nAdmitted {n_new} new Twitter sources")
    if args.admit_only:
        return

    # Run the existing Twitter adapter against the new handles, with budget cap.
    from world_context.adapters.twitter import TwitterAdapter
    from world_context import apify_runner as ar
    from world_context.adapters.base import route_for_platform

    runner = ar.ApifyRunner(default_cap_usd=args.per_call_cap)
    adapter = TwitterAdapter(runner=runner, tweets_per_call=args.tweets_per_handle)

    # Find newly admitted twitter sources (recent admitted_at OR no items yet)
    with storage.connect(read_only=True) as con:
        all_sources = [dict(zip([d[0] for d in con.description], r)) for r in
                       con.execute(
                           "SELECT s.* FROM sources s "
                           "LEFT JOIN items i ON i.source_id = s.source_id "
                           "WHERE s.platform='twitter' AND s.status='active' "
                           "GROUP BY s.source_id, s.platform, s.native_handle, s.display_name, "
                           "         s.topical_cluster, s.topical_seed_tags, s.is_primary, "
                           "         s.audience_size, s.discovery_path, s.ingest_config, "
                           "         s.freshness_target_h, s.last_ingested_at, s.status, "
                           "         s.admitted_at, s.notes, s.tweet_role "
                           "HAVING COUNT(i.item_id) = 0 "
                           "ORDER BY s.source_id"
                       ).fetchall()]

    if args.max_sources:
        all_sources = all_sources[:args.max_sources]
    print(f"\nTargeting {len(all_sources)} Twitter sources without existing items")

    spent_usd = 0.0
    n_ingested = 0
    for src in all_sources:
        if spent_usd >= args.budget:
            print(f"\n!! Budget cap reached: ${spent_usd:.2f} >= ${args.budget:.2f}; stopping")
            break
        print(f"  ingesting {src['source_id']}  (spent so far: ${spent_usd:.2f})", flush=True)
        try:
            t0 = time.time()
            res = adapter.fetch(src)
            n_items = len(res.items)
            # Persist
            from world_context.ingest import _persist_items
            with storage.connect() as con:
                n_persisted = _persist_items(con, res.items, src["source_id"])
            # Look up actual cost from cost_ledger
            with storage.connect(read_only=True) as con:
                cost_rows = con.execute(
                    "SELECT actual_usd FROM cost_ledger WHERE call_id IN "
                    f"({', '.join(['?']*len(res.cost_call_ids))})",
                    res.cost_call_ids,
                ).fetchall() if res.cost_call_ids else []
            call_cost = sum(c[0] or 0 for c in cost_rows)
            spent_usd += call_cost
            n_ingested += n_persisted
            print(f"    -> {n_persisted} items, cost ${call_cost:.3f} ({time.time()-t0:.1f}s)", flush=True)
        except Exception as e:
            print(f"    ✗ err: {e!r}")
        time.sleep(0.3)

    print(f"\n=== Twitter expansion done. Persisted {n_ingested} items, spent ${spent_usd:.2f} ===")


if __name__ == "__main__":
    main()
