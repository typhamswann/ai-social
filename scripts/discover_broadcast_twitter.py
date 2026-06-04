"""
Promote/discover broadcast Twitter sources.

Runs the dynamic-discovery pipeline:

  1. Mine the interaction graph from existing Twitter items in the world pool.
  2. Score candidates by cross-source amplification + cluster coherence.
  3. For top-N, fetch profile + recent tweets via Apify (only NEW handles —
     existing sources can use their already-stored items as the sample).
  4. LLM-classify sub_role (principal | brand | aggregator | journalist | anon)
     or REJECT (builder | microcelebrity | sports_narrow | spam | etc.).
  5. Promote existing rows / admit new rows to source_role='broadcast'.

Run:
  # Mine + classify existing top-200 amplified handles
  python -m scripts.discover_broadcast_twitter --top-n 200 --no-fetch-profiles
  # Full pipeline including Apify profile fetch (cost ~$0.005/handle)
  python -m scripts.discover_broadcast_twitter --top-n 200 --budget-usd 5
  # Dry-run preview, no DB writes
  python -m scripts.discover_broadcast_twitter --top-n 50 --dry-run
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from world_context import config, storage  # noqa: E402
from world_context.discovery import broadcast_twitter as bt  # noqa: E402


config.load_env()


_stats = {
    "promoted": 0, "inserted": 0, "rejected": 0,
    "skipped_existing": 0, "errors": 0, "by_sub_role": {},
}
_stats_lock = Lock()
_apify_total_usd = [0.0]


def _bump_sub_role(sub_role: str):
    with _stats_lock:
        _stats["by_sub_role"][sub_role] = _stats["by_sub_role"].get(sub_role, 0) + 1


def _existing_sample_tweets(handle: str, n: int = 8) -> list[str]:
    """For handles already in the world pool, build the classifier's sample
    block from existing items.

    Filters out RTs and bare-reply tweets — those are not representative of
    the account's own voice. (Without this filter, accounts whose samples
    happen to be RT-heavy get misclassified as 'aggregator' even when their
    own original posts are clearly principal/anon/journalist-shaped.)
    """
    sid = f"twitter:{handle}"
    with storage.connect(read_only=True) as con:
        rows = con.execute(
            "SELECT body, metrics FROM items WHERE source_id = ? AND body IS NOT NULL "
            "  AND (metrics IS NULL OR json_extract_string(metrics, '$.isRetweet') != 'true') "
            "  AND (metrics IS NULL OR json_extract_string(metrics, '$.isReply') != 'true') "
            "  AND body NOT LIKE 'RT @%' "
            "ORDER BY published_at DESC LIMIT ?",
            [sid, n * 2],   # over-fetch to cover edge cases
        ).fetchall()
    out: list[str] = []
    for body, metrics in rows:
        if not body:
            continue
        # Belt-and-suspenders: drop bodies starting with @ (replies that
        # slipped past the metrics filter).
        if body.lstrip().startswith("@"):
            continue
        out.append(body)
        if len(out) >= n:
            break
    return out


def _existing_profile(handle: str) -> dict | None:
    """Build a profile dict from already-stored data (no Apify call)."""
    sid = f"twitter:{handle}"
    with storage.connect(read_only=True) as con:
        row = con.execute(
            "SELECT display_name, audience_size, notes FROM sources WHERE source_id = ?",
            [sid],
        ).fetchone()
    if not row:
        return None
    name, audience, notes = row
    return {
        "handle": handle,
        "bio": (notes or "")[:400],
        "name": name or handle,
        "audience_size": audience if audience and audience > 0 else None,
        "verified": False,
        "sample_tweets": _existing_sample_tweets(handle, n=8),
    }


def _profile_is_thin(profile: dict) -> bool:
    """A profile is 'thin' when the classifier has too little to work with —
    no recent original tweets AND empty bio. Famous accounts can still be
    classified by handle/name via LLM prior knowledge; lesser-known accounts
    will get bad classifications without an Apify-fetched profile."""
    if not profile:
        return True
    n_tweets = len(profile.get("sample_tweets") or [])
    bio = (profile.get("bio") or "").strip()
    return n_tweets == 0 and len(bio) < 20


def process_one(candidate: bt.BroadcastCandidate, *, fetch_profiles: bool,
                 budget_usd: float, classifier_model: str,
                 dry_run: bool) -> dict:
    handle = candidate.handle

    # Profile resolution:
    #   1. In-pool sources start with existing-data profile (free).
    #   2. If the existing profile is THIN (no original tweets, empty bio)
    #      and Apify fetch is enabled, fetch profile to give the classifier
    #      enough to work with. Famous accounts can be classified from handle
    #      alone via LLM prior knowledge — but lesser-known ones can't.
    #   3. New (not-in-pool) candidates always go to Apify when enabled.
    profile = None
    if candidate.in_pool:
        profile = _existing_profile(handle)

    needs_fetch = (profile is None) or (
        candidate.in_pool and _profile_is_thin(profile)
    )

    if needs_fetch and fetch_profiles:
        with _stats_lock:
            within_budget = _apify_total_usd[0] < budget_usd
        if within_budget:
            fresh = bt.fetch_profile_bundle(handle, sample_n=8, cap_usd=0.05)
            if fresh is not None:
                with _stats_lock:
                    # rough estimate — actor costs $0.0003/result × 8 = $0.0024
                    _apify_total_usd[0] += 0.005
                # Merge: fresh wins on tweets/bio/audience; keep candidate hints.
                if profile is None:
                    profile = fresh
                else:
                    if fresh.get("sample_tweets"):
                        profile["sample_tweets"] = fresh["sample_tweets"]
                    if fresh.get("bio"):
                        profile["bio"] = fresh["bio"]
                    if fresh.get("audience_size"):
                        profile["audience_size"] = fresh["audience_size"]
                    if fresh.get("name") and len(fresh["name"]) > len(profile.get("name") or ""):
                        profile["name"] = fresh["name"]
                    profile["verified"] = profile.get("verified") or fresh.get("verified")

    if profile is None:
        # Fallback: classify from amplification metadata only — high reject rate
        profile = {
            "handle": handle, "bio": "", "name": handle,
            "audience_size": None, "verified": False, "sample_tweets": [],
        }

    classification = bt.classify_sub_role(profile, model=classifier_model)
    sub_role = classification["sub_role"]
    _bump_sub_role(sub_role)

    if sub_role in bt.REJECT_SUB_ROLES:
        with _stats_lock:
            _stats["rejected"] += 1
        return {"handle": handle, "status": "rejected", "sub_role": sub_role,
                "rationale": classification.get("rationale")}

    status = bt.promote_or_admit(
        candidate=candidate, profile=profile,
        classification=classification, dry_run=dry_run,
    )
    with _stats_lock:
        _stats[status] = _stats.get(status, 0) + 1
    return {"handle": handle, "status": status, "sub_role": sub_role,
            "audience": profile.get("audience_size"),
            "rationale": classification.get("rationale")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top-n", type=int, default=200,
                    help="How many candidates (highest-scored) to classify")
    ap.add_argument("--min-distinct-amplifiers", type=int, default=4)
    ap.add_argument("--min-total-amplification", type=float, default=10.0)
    ap.add_argument("--item-scan-limit", type=int, default=200_000)
    ap.add_argument("--no-fetch-profiles", action="store_true",
                    help="Skip Apify profile fetches; classify only from "
                         "already-stored data (existing sources)")
    ap.add_argument("--budget-usd", type=float, default=5.0,
                    help="Cap on Apify spend")
    ap.add_argument("--classifier-model", default="claude-haiku-4-5-20251001")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    print("Mining interaction graph…", flush=True)
    cands = bt.mine_interaction_graph(
        min_distinct_amplifiers=args.min_distinct_amplifiers,
        min_total_amplification=args.min_total_amplification,
        item_scan_limit=args.item_scan_limit,
    )
    bt.score_candidates(cands)
    cands.sort(key=lambda c: -c.score)
    cands = cands[: args.top_n]
    print(f"  {len(cands):,} candidates pass thresholds; "
          f"top-{args.top_n} chosen", flush=True)
    n_in_pool = sum(1 for c in cands if c.in_pool)
    print(f"  {n_in_pool:,} are already in the source registry, "
          f"{len(cands) - n_in_pool:,} are new", flush=True)
    print(f"  classifier: {args.classifier_model}, "
          f"fetch_profiles={not args.no_fetch_profiles}, "
          f"budget=${args.budget_usd:.2f}", flush=True)
    if args.dry_run:
        print("  ** DRY RUN — no DB writes **", flush=True)

    # Show top-20 candidates before we run the classifier
    print("\nTop 20 candidates by score:")
    for c in cands[:20]:
        marker = " IN_POOL" if c.in_pool else ""
        cluster = c.inferred_topical_cluster or "?"
        print(f"  {c.handle:<25s} score={c.score:>6.2f}  "
              f"amp={c.n_distinct_amplifiers:>3d}  "
              f"weighted={c.total_amplification:>5.1f}  "
              f"cluster={cluster:<18s}{marker}")
    print()

    t0 = time.time()
    last_print = [time.time()]

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = {
            pool.submit(process_one, c,
                        fetch_profiles=not args.no_fetch_profiles,
                        budget_usd=args.budget_usd,
                        classifier_model=args.classifier_model,
                        dry_run=args.dry_run): c
            for c in cands
        }
        for fut in as_completed(futures):
            cand = futures[fut]
            try:
                r = fut.result()
                status = r.get("status", "?")
                sub_role = r.get("sub_role", "?")
                rat = (r.get("rationale") or "")[:90]
                print(f"  {cand.handle:<25s} {status:<18s} {sub_role:<15s}  {rat}",
                       flush=True)
            except Exception as e:
                with _stats_lock:
                    _stats["errors"] += 1
                print(f"  {cand.handle:<25s} ERROR  {type(e).__name__}: {e!r}"[:160],
                       flush=True)
            if time.time() - last_print[0] > 10:
                done = sum([_stats["promoted"], _stats["inserted"], _stats["rejected"],
                            _stats["skipped_existing"], _stats["errors"]])
                rate = done / max(time.time() - t0, 0.1)
                print(f"  ... [{done}/{len(cands)}] {rate:.1f}/s", flush=True)
                last_print[0] = time.time()

    elapsed = time.time() - t0
    print(f"\n=== DONE — {elapsed:.0f}s wall ===", flush=True)
    print(f"  promoted (existing → broadcast): {_stats['promoted']:,}")
    print(f"  inserted (new):                  {_stats['inserted']:,}")
    print(f"  skipped (already broadcast):     {_stats['skipped_existing']:,}")
    print(f"  rejected:                        {_stats['rejected']:,}")
    print(f"  errors:                          {_stats['errors']:,}")
    print(f"  apify spend (estimate):          ${_apify_total_usd[0]:.2f}")
    print(f"  by sub_role:")
    total = sum(_stats["by_sub_role"].values()) or 1
    for sr in sorted(_stats["by_sub_role"], key=lambda k: -_stats["by_sub_role"][k]):
        n = _stats["by_sub_role"][sr]
        print(f"    {sr:20s} {n:>5,}  ({100*n/total:.1f}%)")
    print()
    print("Final broadcast-source distribution:")
    print(json.dumps(bt.stats(), indent=2))


if __name__ == "__main__":
    main()
