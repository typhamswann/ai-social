"""
Stage 2 backfill probe: try same-handle Twitter resolution for HN/Reddit/Substack-only
personas, on a small sample. Goal — estimate the match rate before scaling.

Uses world_context.apify_runner with danek/twitter-timeline-ppr (catalog actor,
$0.0003/result). Tight per-call cap so even if every handle resolves we stay tiny.

Match definition (probe-only — kept simple):
  - returned ≥ 1 tweet
  - the modal author screen_name (case-insensitive) of returned tweets equals the
    queried handle (case-insensitive); guards against re-route / partial-match noise.

The probe writes a JSON report (no items persisted to the items table — that's the
mass-run's job) and prints a summary.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path

from world_context.apify_runner import ApifyRunner


CANDIDATES_FILE = Path("data/twitter_backfill_candidates.json")
PROBE_REPORT_FILE = Path("data/twitter_backfill_probe.json")


def _modal_author(items: list[dict]) -> tuple[str | None, int, int]:
    """Return (modal_author_handle_lc, count_for_modal, total_items)."""
    counter: Counter[str] = Counter()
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
            counter[h.lower().lstrip("@")] += 1
    if not counter:
        return None, 0, len(items)
    h, n = counter.most_common(1)[0]
    return h, n, len(items)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=30, help="probe sample size")
    parser.add_argument("--max-posts", type=int, default=50,
                        help="danek max_posts per call (cost ≈ N × $0.0003)")
    parser.add_argument("--cap-usd", type=float, default=0.05, help="hard kill per call")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--source-platforms", default="hn",
                        help="comma-list of source-platforms to probe (default 'hn'; "
                             "options: hn,substack,reddit). substack/reddit candidate "
                             "pools are tiny so default is hn-only.")
    args = parser.parse_args()

    cands = json.loads(CANDIDATES_FILE.read_text())["candidates"]
    plats = set(args.source_platforms.split(","))
    pool = [c for c in cands if c[1] in plats]
    print(f"candidate pool (source-platforms={plats}): {len(pool)}")

    rng = random.Random(args.seed)
    sample = rng.sample(pool, k=min(args.n, len(pool)))

    runner = ApifyRunner()

    results: list[dict] = []
    total_actual = 0.0
    t0 = time.monotonic()
    for i, (persona, src_plat, src_handle, candidate_lc) in enumerate(sample, 1):
        print(f"[{i:02d}/{len(sample)}] probing twitter:{candidate_lc} (from {src_plat}:{src_handle}) … ",
              end="", flush=True)
        run_input = {
            "username": candidate_lc,
            "max_posts": args.max_posts,
            # Multi-actor superset (harmless for danek):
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
        result = runner.run_tool(
            actor_id="danek/twitter-timeline-ppr",
            input_params=run_input,
            cap_usd=args.cap_usd,
            source_id=f"probe:twitter:{candidate_lc}",
        )
        modal, modal_n, total = _modal_author(result.items if result.accepted else [])
        match = (
            result.accepted
            and total >= 1
            and modal is not None
            and modal == candidate_lc
        )
        results.append({
            "persona": persona,
            "src_platform": src_plat,
            "src_handle": src_handle,
            "twitter_candidate": candidate_lc,
            "accepted": result.accepted,
            "items_returned": total,
            "modal_author_lc": modal,
            "modal_author_count": modal_n,
            "match": match,
            "actual_usd": result.actual_usd,
            "estimated_usd": result.estimated_usd,
            "reason": result.reason,
        })
        total_actual += result.actual_usd
        flag = "✓" if match else ("·" if result.accepted else "✗")
        print(f"{flag} items={total} modal={modal}({modal_n}) cost=${result.actual_usd:.4f}")

    elapsed = time.monotonic() - t0

    matches = sum(1 for r in results if r["match"])
    accepted = sum(1 for r in results if r["accepted"])
    nonempty = sum(1 for r in results if r["items_returned"] > 0)
    out = {
        "args": vars(args),
        "n_probed": len(results),
        "accepted": accepted,
        "nonempty_returns": nonempty,
        "match_count": matches,
        "match_rate_pct": 100.0 * matches / len(results) if results else 0.0,
        "total_actual_usd": total_actual,
        "elapsed_s": elapsed,
        "results": results,
    }
    PROBE_REPORT_FILE.write_text(json.dumps(out, indent=1))

    print()
    print(f"probed={len(results)}  accepted={accepted}  nonempty={nonempty}  "
          f"matches={matches}  rate={out['match_rate_pct']:.1f}%")
    print(f"total spend ${total_actual:.4f}  elapsed {elapsed:.1f}s")
    print(f"report → {PROBE_REPORT_FILE}")


if __name__ == "__main__":
    main()
