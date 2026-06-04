"""
Post-mass-run analysis: rebuild candidate_authors from updated items, then
compute the deliverable metrics.

Outputs:
  - data/twitter_backfill_analyze.json — structured result
  - stdout — human-readable summary

Metrics:
  - candidate_authors total before/after (before from data/twitter_backfill_pre_baseline.txt)
  - cross-platform unified count (>1 platform in known_handles)
  - personas with twitter ≥5 AND another-platform ≥5 (the deliverable bar)
  - new twitter sources, new twitter items
  - top 30 newly-unified authors (sample for manual review)
"""
from __future__ import annotations

import json
from pathlib import Path

from world_context import storage
from world_context.personas.authors import build_candidates


REPORT = Path("data/twitter_backfill_analyze.json")


def main() -> None:
    storage.init_schema()
    with storage.connect() as con:
        # 1) Rebuild candidate_authors from current items
        candidates = build_candidates(con, verbose=True)
        print()

        # 2) Items / sources counters
        n_tw_sources = con.execute(
            "SELECT COUNT(*) FROM sources WHERE platform='twitter'"
        ).fetchone()[0]
        n_tw_backfill = con.execute(
            "SELECT COUNT(*) FROM sources WHERE platform='twitter' AND topical_cluster='(stage2_backfill)'"
        ).fetchone()[0]
        n_tw_items = con.execute(
            "SELECT COUNT(*) FROM items i JOIN sources s ON i.source_id=s.source_id "
            "WHERE s.platform='twitter'"
        ).fetchone()[0]
        n_tw_items_backfill = con.execute(
            "SELECT COUNT(*) FROM items i JOIN sources s ON i.source_id=s.source_id "
            "WHERE s.platform='twitter' AND s.topical_cluster='(stage2_backfill)'"
        ).fetchone()[0]
        n_distinct_tw_authors = con.execute(
            "SELECT COUNT(DISTINCT lower(author_handle)) FROM items i "
            "JOIN sources s ON i.source_id=s.source_id "
            "WHERE s.platform='twitter' AND author_handle IS NOT NULL"
        ).fetchone()[0]

        # 3) Cross-platform analysis
        rows = con.execute(
            "SELECT canonical_handle, primary_platform, known_handles, item_breakdown "
            "FROM candidate_authors"
        ).fetchall()

        multi = []
        five_plus_dual = []
        twitter_plus_other = []   # any persona with twitter≥1 AND other≥1, regardless of bar
        for handle, pp, kh, ib in rows:
            khd = json.loads(kh)
            ibd = json.loads(ib)
            if len(khd) > 1:
                multi.append((handle, pp, khd, ibd))
            tw = ibd.get("twitter", 0)
            if tw >= 1:
                others_max = max((v for k, v in ibd.items() if k != "twitter"), default=0)
                if others_max >= 1:
                    twitter_plus_other.append((handle, pp, khd, ibd))
                if tw >= 5 and others_max >= 5:
                    five_plus_dual.append((handle, pp, khd, ibd))

        # 4) Summarize
        out = {
            "candidate_authors_total": len(candidates),
            "twitter_sources_total": n_tw_sources,
            "twitter_sources_from_backfill": n_tw_backfill,
            "twitter_items_total": n_tw_items,
            "twitter_items_from_backfill": n_tw_items_backfill,
            "distinct_twitter_author_handles_in_items": n_distinct_tw_authors,
            "multi_platform_unified_count": len(multi),
            "twitter_plus_other_unified_count": len(twitter_plus_other),
            "twitter5_other5_unified_count": len(five_plus_dual),
            "multi_platform_sample": [
                {"handle": h, "primary": p, "platforms": list(k.keys()), "items": ib}
                for (h, p, k, ib) in multi[:60]
            ],
            "twitter5_other5_full": [
                {"handle": h, "primary": p, "platforms": list(k.keys()), "items": ib}
                for (h, p, k, ib) in five_plus_dual
            ],
        }
        REPORT.write_text(json.dumps(out, indent=1))

        print(f"candidate_authors total       : {out['candidate_authors_total']}")
        print(f"twitter sources total         : {out['twitter_sources_total']} "
              f"(from backfill: {out['twitter_sources_from_backfill']})")
        print(f"twitter items total           : {out['twitter_items_total']} "
              f"(from backfill: {out['twitter_items_from_backfill']})")
        print(f"distinct twitter author lower : {out['distinct_twitter_author_handles_in_items']}")
        print(f"multi-platform unified        : {out['multi_platform_unified_count']}")
        print(f"  twitter + other (any count) : {out['twitter_plus_other_unified_count']}")
        print(f"  twitter≥5 AND other≥5       : {out['twitter5_other5_unified_count']}  ◀ deliverable bar")
        print()
        if multi:
            print("multi-platform unified (sample top 30 by total items):")
            multi_sorted = sorted(multi, key=lambda x: -sum(x[3].values()))[:30]
            for h, p, k, ib in multi_sorted:
                print(f"  {h:30s} primary={p:8s} platforms={list(k.keys())} items={ib}")
        print()
        print(f"report → {REPORT}")


if __name__ == "__main__":
    main()
