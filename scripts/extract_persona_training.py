"""Convert data/training/prompts__generate_persona.jsonl into a clean
fine-tuning JSONL with OpenAI chat-format messages.

Input:  data/training/prompts__generate_persona.jsonl  (per-call log written by
        world_context.engagement.prompt_logging.log_call)
Output: data/training/persona_pairs.jsonl              (one row per training pair)

Output row schema:
    {
      "messages": [
        {"role": "system", "content": "<PERSONA_SYSTEM_BLOCK>"},
        {"role": "user",   "content": "<per-author user content>"},
        {"role": "assistant", "content": "<generated persona.md>"}
      ],
      "meta": {
        "persona_id": "...",
        "model": "claude-sonnet-4-6",
        "cohort": "persona_distill_v1",
        "handle": "...",
        "input_tokens": 6825,
        "output_tokens": 4409,
        "prompt_hash": "<sha1>",
        "ts": "..."
      }
    }

Quality filters:
  - Dedup by prompt_hash (latest entry wins)
  - Drop responses shorter than --min-response-chars (default 4000 — well-formed
    persona.md is ~10K chars; <4K is almost certainly a truncated / error response)
  - Drop responses missing required section markers (e.g. "## VOICE" or similar)
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


# Markers a well-formed persona.md typically contains. Tunable per actual outputs.
REQUIRED_MARKERS = [
    "##",  # at least one section header
]


def load_log(path: Path) -> list[dict]:
    out: list[dict] = []
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except Exception:
            continue
    return out


def dedup_by_prompt_hash(rows: list[dict]) -> list[dict]:
    """Keep the latest entry per prompt_hash."""
    seen: dict[str, dict] = {}
    for r in rows:
        h = r.get("prompt_hash") or ""
        if not h:
            continue
        # latest wins (rows are appended in order)
        seen[h] = r
    return list(seen.values())


def quality_filter(rows: list[dict], min_chars: int) -> tuple[list[dict], dict]:
    out: list[dict] = []
    stats = defaultdict(int)
    stats["total"] = len(rows)
    for r in rows:
        resp = r.get("response") or ""
        if len(resp) < min_chars:
            stats["dropped_too_short"] += 1
            continue
        if not all(m in resp for m in REQUIRED_MARKERS):
            stats["dropped_missing_markers"] += 1
            continue
        msgs = r.get("messages") or []
        if len(msgs) != 2 or msgs[0].get("role") != "system" or msgs[1].get("role") != "user":
            stats["dropped_bad_messages"] += 1
            continue
        out.append(r)
        stats["kept"] += 1
    return out, dict(stats)


def to_training_row(r: dict) -> dict:
    msgs = r["messages"]
    extra = r.get("extra") or {}
    return {
        "messages": [
            msgs[0],                                  # system (PERSONA_SYSTEM_BLOCK)
            msgs[1],                                  # user  (per-author content)
            {"role": "assistant", "content": r["response"]},
        ],
        "meta": {
            "persona_id": r.get("persona_id"),
            "model": r.get("model"),
            "cohort": r.get("cohort"),
            "handle": extra.get("handle"),
            "primary_platform": extra.get("primary_platform"),
            "n_samples": extra.get("n_samples"),
            "total_items": extra.get("total_items"),
            "input_tokens": extra.get("input_tokens"),
            "output_tokens": extra.get("output_tokens"),
            "prompt_hash": r.get("prompt_hash"),
            "ts": r.get("ts"),
            "code_commit": r.get("code_commit"),
        },
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="in_path",
                   default="data/training/prompts__generate_persona.jsonl")
    p.add_argument("--out", default="data/training/persona_pairs.jsonl")
    p.add_argument("--min-response-chars", type=int, default=4000)
    p.add_argument("--cohorts", nargs="*", default=None,
                   help="Optional cohort allowlist. Default: include all cohorts.")
    args = p.parse_args()

    in_path = Path(args.in_path)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows = load_log(in_path)
    print(f"loaded {len(rows)} log entries from {in_path}")
    if not rows:
        print("(nothing to do)")
        return

    if args.cohorts:
        n_pre = len(rows)
        rows = [r for r in rows if r.get("cohort") in set(args.cohorts)]
        print(f"  cohort filter: kept {len(rows)}/{n_pre} (cohorts={args.cohorts})")

    rows = dedup_by_prompt_hash(rows)
    print(f"  after dedup by prompt_hash: {len(rows)}")

    kept, stats = quality_filter(rows, min_chars=args.min_response_chars)
    print(f"  quality filter: {stats}")

    # Distribution summary so we can sanity-check diversity
    cohorts = defaultdict(int)
    platforms = defaultdict(int)
    out_lens: list[int] = []
    for r in kept:
        cohorts[r.get("cohort") or "?"] += 1
        platforms[(r.get("extra") or {}).get("primary_platform") or "?"] += 1
        out_lens.append(len(r.get("response") or ""))
    print(f"  by cohort:   {dict(cohorts)}")
    print(f"  by platform: {dict(platforms)}")
    if out_lens:
        out_lens.sort()
        med = out_lens[len(out_lens) // 2]
        print(f"  response chars: min={out_lens[0]} median={med} max={out_lens[-1]} "
              f"mean={sum(out_lens)//len(out_lens)}")

    with out_path.open("w") as f:
        for r in kept:
            f.write(json.dumps(to_training_row(r), default=str) + "\n")
    print(f"\nwrote {len(kept)} training rows to {out_path}")


if __name__ == "__main__":
    main()
