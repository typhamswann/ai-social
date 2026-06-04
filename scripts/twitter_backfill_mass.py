"""
Stage 2 backfill MASS-RUN: try same-handle Twitter resolution for the surviving
candidate pool (HN/Reddit/Substack-only personas), persist the matches into
items + sources, and stop hard at a configurable USD budget.

Pre-requisite: data/twitter_backfill_candidates.json (built by the survey step) and
ideally a probe run report so we have an empirically-anchored cost estimate.

For each candidate:
  - skip if a source `twitter:<handle>` already exists in the DB (don't re-spend)
  - call danek/twitter-timeline-ppr with `max_posts=N` (default 100) via apify_runner.run_tool
  - require ≥3 returned tweets AND modal author (case-insensitive) == queried handle —
    else skip (mark unverifiable in the report)
  - upsert a sources row for twitter:<handle>, normalize tweets via TwitterAdapter._normalize
  - persist items with the same dedupe pattern as ingest._persist_items

Hard guardrails:
  - per-call cap_usd: 0.10 (≈ 333 returned tweets max)
  - global budget cap: configurable via --budget; the run halts before any call that
    would push cumulative spend over budget

NOT mass-run-by-default — the script must be invoked with --commit to actually
run; --dry-run prints the plan and stops.
"""
from __future__ import annotations

import argparse
import json
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from world_context import storage
from world_context.adapters.twitter import TwitterAdapter
from world_context.apify_runner import ApifyRunner
from world_context.config import FRESHNESS_TARGET_H


CANDIDATES_FILE = Path("data/twitter_backfill_candidates.json")
RUN_REPORT_FILE = Path("data/twitter_backfill_mass.json")


def _modal_author(items: list[dict]) -> tuple[str | None, str | None, int, int]:
    """Return (modal_author_lc, modal_author_canonical_case, count_for_modal, total_items)."""
    counter: Counter[str] = Counter()
    canonical: dict[str, str] = {}
    for it in items:
        if not isinstance(it, dict):
            continue
        author_obj = it.get("author") if isinstance(it.get("author"), dict) else {}
        h = (
            author_obj.get("screen_name")
            or author_obj.get("userName")
            or author_obj.get("username")
            or it.get("username")
            or it.get("user_screen_name")
            or it.get("screenname")
        )
        if h:
            hl = h.lower().lstrip("@")
            counter[hl] += 1
            canonical.setdefault(hl, h.lstrip("@"))
    if not counter:
        return None, None, 0, len(items)
    h, n = counter.most_common(1)[0]
    return h, canonical.get(h, h), n, len(items)


def _existing_twitter_handles(con) -> set[str]:
    rows = con.execute(
        "SELECT lower(native_handle) FROM sources WHERE platform='twitter'"
    ).fetchall()
    return {r[0] for r in rows}


def _upsert_source(con, *, candidate_lc: str, canonical_case: str, persona: str,
                   src_plat: str, src_handle: str) -> str:
    """Insert (or no-op update) a sources row for the new twitter handle."""
    source_id = f"twitter:{candidate_lc}"
    discovery_path = json.dumps({
        "strategy": "stage2_handle_backfill",
        "from_persona": persona,
        "from_platform": src_plat,
        "from_handle": src_handle,
    })
    ingest_config = json.dumps({"actor_id": "danek/twitter-timeline-ppr",
                                "max_posts": 100, "backfill": True})
    con.execute(
        """
        INSERT INTO sources(source_id, platform, native_handle, display_name,
                            topical_cluster, topical_seed_tags, is_primary,
                            audience_size, discovery_path, ingest_config,
                            freshness_target_h, last_ingested_at, status, admitted_at)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        ON CONFLICT(source_id) DO UPDATE SET
            last_ingested_at=excluded.last_ingested_at,
            status=excluded.status
        """,
        [
            source_id, "twitter", canonical_case, f"@{canonical_case}",
            "(stage2_backfill)", json.dumps(["stage2_backfill"]), False,
            -1, discovery_path, ingest_config,
            FRESHNESS_TARGET_H.get("twitter", 1),
            datetime.now(timezone.utc), "active", datetime.now(timezone.utc),
        ],
    )
    con.commit()
    return source_id


def _persist_items(con, items: list, source_id: str) -> int:
    """Same pattern as ingest._persist_items — dedupe in Python before INSERT."""
    seen: set[str] = set()
    n = 0
    for it in items:
        row = it.to_db_row()
        if row["item_id"] in seen:
            continue
        seen.add(row["item_id"])
        cols = list(row.keys())
        placeholders = ", ".join(["?"] * len(cols))
        vals = [row[c] for c in cols]
        try:
            con.execute(
                f"INSERT INTO items({', '.join(cols)}) VALUES ({placeholders}) "
                f"ON CONFLICT(item_id) DO UPDATE SET "
                f"{', '.join(f'{c}=excluded.{c}' for c in cols if c != 'item_id')}",
                vals,
            )
            n += 1
        except Exception as e:
            print(f"[mass] persist failure for item in {source_id}: {e!r}")
    con.commit()
    return n


def _log_ingest_run(con, *, source_id: str, items_n: int, depth_passed: bool,
                    notes: str, call_id: str | None, t0, t1) -> None:
    run_id = uuid.uuid4().hex
    detail = json.dumps({"reason": notes, "actual": items_n})
    con.execute(
        """
        INSERT INTO ingest_runs(run_id, source_id, started_at, completed_at, status,
                                items_captured, depth_check_passed, depth_check_detail,
                                error, cost_call_ids)
        VALUES (?,?,?,?,?,?,?,?,?,?)
        """,
        [run_id, source_id, t0, t1, "success" if depth_passed else "partial",
         items_n, depth_passed, detail, None,
         json.dumps([call_id] if call_id else [])],
    )
    con.commit()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-posts", type=int, default=100,
                        help="danek max_posts per call. cost ceiling = N × $0.0003.")
    parser.add_argument("--cap-usd", type=float, default=0.10,
                        help="hard kill per call (server-side maxTotalChargeUsd).")
    parser.add_argument("--budget", type=float, default=15.0,
                        help="global USD budget; halt before any call that would exceed it.")
    parser.add_argument("--limit", type=int, default=None,
                        help="optional cap on number of candidates attempted (for partial runs).")
    parser.add_argument("--source-platforms", default="hn,substack,reddit",
                        help="comma-list of source-platforms whose candidates we attempt.")
    parser.add_argument("--exclude-probed-failures", action="store_true",
                        help="if a probe report exists, skip handles that probed empty.")
    parser.add_argument("--commit", action="store_true",
                        help="actually run; without this, prints the plan only.")
    args = parser.parse_args()

    cands = json.loads(CANDIDATES_FILE.read_text())["candidates"]
    plats = set(args.source_platforms.split(","))
    pool = [c for c in cands if c[1] in plats]

    excluded_lc: set[str] = set()
    probe_report = Path("data/twitter_backfill_probe.json")
    if args.exclude_probed_failures and probe_report.exists():
        rep = json.loads(probe_report.read_text())
        for r in rep.get("results", []):
            if not r.get("match"):
                excluded_lc.add(r["twitter_candidate"])

    # Skip handles for which we already have a twitter:<handle> source row.
    with storage.connect(read_only=True) as con:
        already = _existing_twitter_handles(con)

    plan: list[tuple] = []
    skipped_existing = 0
    skipped_probed = 0
    for (persona, src_plat, src_handle, candidate_lc) in pool:
        if candidate_lc in already:
            skipped_existing += 1
            continue
        if candidate_lc in excluded_lc:
            skipped_probed += 1
            continue
        plan.append((persona, src_plat, src_handle, candidate_lc))
    if args.limit:
        plan = plan[: args.limit]

    cost_ceiling = len(plan) * args.max_posts * 0.0003
    print(f"candidates in pool: {len(pool)}")
    print(f"  skipped (already have twitter:<handle> source): {skipped_existing}")
    print(f"  skipped (probed and didn't match): {skipped_probed}")
    print(f"  to attempt: {len(plan)}")
    print(f"  per-call max cost: ${args.max_posts * 0.0003:.4f} ({args.max_posts} × $0.0003)")
    print(f"  cost ceiling (every call returns max items): ${cost_ceiling:.2f}")
    print(f"  global budget: ${args.budget:.2f}")
    if not args.commit:
        print("DRY RUN — pass --commit to execute.")
        return

    runner = ApifyRunner()
    adapter = TwitterAdapter()

    matches = []
    rejects = []
    spent = 0.0
    items_total = 0
    t_start = time.monotonic()

    with storage.connect() as con:
        for i, (persona, src_plat, src_handle, candidate_lc) in enumerate(plan, 1):
            if spent + args.cap_usd > args.budget:
                print(f"[BUDGET HALT] spent ${spent:.4f} + per-call cap ${args.cap_usd:.4f} "
                      f"would exceed budget ${args.budget:.2f}; stopping at {i-1}/{len(plan)}")
                break

            print(f"[{i:03d}/{len(plan)}] twitter:{candidate_lc:24s} "
                  f"(from {src_plat}:{src_handle:24s}) … ", end="", flush=True)
            run_input = {
                "username": candidate_lc,
                "max_posts": args.max_posts,
                "handles": [candidate_lc],
                "screenname": candidate_lc,
                "twitterHandles": [candidate_lc],
                "maxItems": args.max_posts,
                "maxResults": args.max_posts,
                "max": args.max_posts,
                "tweetsDesired": args.max_posts,
                "includeReplies": True,
                "onlyImage": False,
            }
            t0 = datetime.now(timezone.utc)
            result = runner.run_tool(
                actor_id="danek/twitter-timeline-ppr",
                input_params=run_input,
                cap_usd=args.cap_usd,
                source_id=f"twitter:{candidate_lc}",
            )
            t1 = datetime.now(timezone.utc)
            spent += result.actual_usd

            modal_lc, modal_canon, modal_n, total = _modal_author(result.items if result.accepted else [])
            verified = (
                result.accepted
                and total >= 3
                and modal_lc == candidate_lc
                and modal_n >= 3
            )

            entry = {
                "persona": persona,
                "src_platform": src_plat,
                "src_handle": src_handle,
                "twitter_candidate": candidate_lc,
                "items_returned": total,
                "modal_author_lc": modal_lc,
                "modal_author_n": modal_n,
                "verified_match": verified,
                "actual_usd": result.actual_usd,
                "estimated_usd": result.estimated_usd,
                "accepted": result.accepted,
                "reason": result.reason,
                "call_id": result.call_id,
            }

            if not verified:
                rejects.append(entry)
                flag = "·" if total > 0 else "·empty"
                print(f"{flag} items={total} modal={modal_lc}({modal_n}) cost=${result.actual_usd:.4f} "
                      f"spent=${spent:.4f}")
                continue

            # Upsert source + persist items
            source_id = _upsert_source(
                con, candidate_lc=candidate_lc, canonical_case=modal_canon or candidate_lc,
                persona=persona, src_plat=src_plat, src_handle=src_handle,
            )
            # Build a fake source dict for adapter normalization
            src_dict = {"source_id": source_id}
            normalized = adapter._normalize(src_dict, result.items, since_ts=None)
            items_n = _persist_items(con, normalized, source_id)
            _log_ingest_run(
                con, source_id=source_id, items_n=items_n, depth_passed=items_n >= 25,
                notes=f"backfill: modal_author={modal_lc} n_modal={modal_n} total={total}",
                call_id=result.call_id, t0=t0, t1=t1,
            )
            items_total += items_n
            matches.append({**entry, "items_persisted": items_n, "source_id": source_id})
            print(f"✓ items={total}/{items_n} modal={modal_lc}({modal_n}) cost=${result.actual_usd:.4f} "
                  f"spent=${spent:.4f}")

    elapsed = time.monotonic() - t_start
    out = {
        "args": vars(args),
        "attempted": len(matches) + len(rejects),
        "matches": len(matches),
        "rejects": len(rejects),
        "items_persisted_total": items_total,
        "spent_usd": spent,
        "elapsed_s": elapsed,
        "match_records": matches,
        "reject_records": rejects,
    }
    RUN_REPORT_FILE.write_text(json.dumps(out, indent=1))

    print()
    print(f"attempted={out['attempted']}  matches={out['matches']}  rejects={out['rejects']}")
    print(f"items_persisted={items_total}  spent_usd=${spent:.4f}  elapsed={elapsed:.1f}s")
    print(f"report → {RUN_REPORT_FILE}")


if __name__ == "__main__":
    main()
