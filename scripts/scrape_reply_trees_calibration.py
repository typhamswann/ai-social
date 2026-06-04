"""Targeted reply-tree scrape for Stage-0 calibration.

The original 5-conversation corpus (`data/eval/twitter_reply_trees_2026-04-30.jsonl`)
is shape-narrow: 0% OP self-reply rate across all 5, ~33% orphan rate from the
Apify 201-cap, and 4 of 5 are founder/brand posts. This script fetches a
diverse set of additional conversations whose authors are known self-repliers
or whose post shape (technical rant, policy debate, open question) generates
deeper argument chains.

Output is APPENDED to `data/eval/twitter_reply_trees_calibration.jsonl`
(separate from the original file so we don't lose existing data).

Cost: ~$0.20 per conversation × N = ~$1-$2 total at Apify's per-actor rates.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from world_context.apify_runner import ApifyRunner

OUT_PATH = PROJECT_ROOT / "data/eval/twitter_reply_trees_calibration.jsonl"


# Targets: handle/url + shape label so we know what conversation type each row came from.
# Shapes chosen to fill gaps in the original corpus:
#   - tech_rant: long argument chains, OP frequently re-engages
#   - policy_debate: deep multi-clause replies, tribal pile-on
#   - observation_humor: emoji_quip + joke_piggyback dominate, shallow chains
#   - correction_post: terse_correction chains, dunk-on-dunk dynamics
#   - brand_launch_alt: alternative brand launch (Google vs OpenAI from original)
#   - community_question: substantive Q&A, OP-self-reply confirms / clarifies
TARGETS: list[dict] = [
    {"handle": "VictorTaelin", "url": "https://x.com/VictorTaelin/status/2049838637983162711",
     "shape": "tech_rant",
     "note": "AI dev frustration (520 replies) — high re-engagement, argument chains"},
    {"handle": "Birdyword", "url": "https://x.com/Birdyword/status/2049932291393081620",
     "shape": "policy_debate",
     "note": "Data centre NIMBY (516 replies) — long deep argument chains"},
    {"handle": "tszzl", "url": "https://x.com/tszzl/status/2049654624148418863",
     "shape": "observation_humor",
     "note": "Laptop-ajar observation (449 replies) — joke_piggyback shitpost replies"},
    {"handle": "thdxr", "url": "https://x.com/thdxr/status/2049694348095148410",
     "shape": "correction_post",
     "note": "Anthropic-misinformation correction (353 replies) — dunk-on-dunk chains"},
    {"handle": "sundarpichai", "url": "https://x.com/sundarpichai/status/2049519281600373159",
     "shape": "brand_launch_alt",
     "note": "Gemini in Workspace launch (545 replies) — brand-vs-OpenAI comparison"},
    {"handle": "aryanlabde", "url": "https://x.com/aryanlabde/status/2049730300356518009",
     "shape": "community_question",
     "note": "Open question to community (383 replies) — Q&A and OP self-reply"},
]


def fetch_one(runner: ApifyRunner, target: dict, max_replies: int = 200,
              cap_usd: float = 0.30) -> tuple[list[dict], float]:
    tweet_id = target["url"].split("/status/")[-1].split("?")[0].split("#")[0]
    result = runner.run_tool(
        actor_id="kaitoeasyapi/twitter-reply",
        input_params={
            "conversation_ids": [tweet_id],
            "max_results": max_replies,
            "maxItems": max_replies,
        },
        cap_usd=cap_usd,
        source_id=f"calibration:replies:{tweet_id}",
    )
    if not result.accepted:
        print(f"  [REFUSED] @{target['handle']}: {result.reason}")
        return [], 0.0
    # Annotate every row with shape + handle so downstream analysis can slice
    for it in result.items:
        it["_parent_tweet_id"] = tweet_id
        it["_parent_handle"] = "@" + target["handle"]
        it["_parent_url"] = target["url"]
        it["_shape"] = target["shape"]
        it["_shape_note"] = target["note"]
    return result.items, result.actual_usd


def main() -> None:
    runner = ApifyRunner()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    print(f"Fetching {len(TARGETS)} conversations to {OUT_PATH}")
    print("Targets:")
    for t in TARGETS:
        print(f"  @{t['handle']:18s}  shape={t['shape']:20s}  {t['note']}")

    total_cost = 0.0
    total_items = 0
    n_ok = 0
    with OUT_PATH.open("a") as f:
        for t in TARGETS:
            items, cost = fetch_one(runner, t)
            total_cost += cost
            total_items += len(items)
            if items:
                n_ok += 1
            for it in items:
                f.write(json.dumps(it) + "\n")
            print(f"  @{t['handle']:18s}  {len(items)} items, ${cost:.4f} (cum ${total_cost:.4f})")

    print(f"\nDONE — {n_ok}/{len(TARGETS)} conversations, {total_items} items, ${total_cost:.4f}")


if __name__ == "__main__":
    main()
