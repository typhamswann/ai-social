"""Build a synthetic cohort engagement dir from LoRA batch inference output.

Reads:
  data/training/lora_demo/batch_meta.jsonl   — per-prompt (persona_id, sim_date, opus_response)
  data/training/lora_demo/batch_out.jsonl    — LoRA responses (one per prompt id)

Writes a synthetic cohort dir at:
  data/engagement_twitter/<sim_date>_cohort_qwen_lora_demo/<persona_id>.jsonl

Each engagement record has only the fields materialize.py reads. PASS responses
are skipped (no post_draft). DRAFT/other responses with a recoverable body
become a post_decision=DRAFT record.
"""
from __future__ import annotations

import argparse, json, os, re
from collections import defaultdict
from pathlib import Path


def extract_body(response: str) -> str | None:
    """Return the post body or None if it looks like a PASS."""
    if not response: return None
    text = response.strip()
    first = text.split("\n", 1)[0].strip().upper()
    if first.startswith("PASS"):
        return None
    # Strip 'DRAFT' or 'SHAPE: X\nDRAFT' prefix
    text = re.sub(r"^DRAFT\b[ \t]*\n?", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^SHAPE:[^\n]+\n+DRAFT[ \t]*\n?", "", text, flags=re.IGNORECASE)
    # If the LoRA wrote reasoning before a draft, pull just the last
    # non-reasoning chunk. Heuristic: take the LAST paragraph if it's
    # tweet-shaped (<= 300 chars and no "I would" / "I'd" reasoning).
    chunks = [c.strip() for c in re.split(r"\n\s*\n", text) if c.strip()]
    if not chunks: return None
    last = chunks[-1]
    # Reject if the last paragraph still reads as reasoning
    reasoning_markers = ("Looking at", "I need to", "My persona",
                          "META:", "let me", "I would", "I'd ", "I should")
    if any(m in last for m in reasoning_markers) and len(last) > 280:
        return None
    return last[:500].strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta-path", default="data/training/lora_demo/batch_meta.jsonl")
    ap.add_argument("--out-path", default="data/training/lora_demo/batch_out.jsonl")
    ap.add_argument("--cohort", default="qwen_lora_demo")
    ap.add_argument("--engagement-dir", default="data/engagement_twitter")
    args = ap.parse_args()

    meta = {r["id"]: r for r in (json.loads(l) for l in open(args.meta_path))}
    print(f"meta rows: {len(meta)}")
    out_rows = {r["id"]: r for r in (json.loads(l) for l in open(args.out_path))}
    print(f"out rows: {len(out_rows)}")

    # Group records by (sim_date, persona_id) so each file is per-persona
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    n_pass = 0; n_draft = 0
    for rid, m in meta.items():
        o = out_rows.get(rid)
        if not o: continue
        response = o["response"]
        body = extract_body(response)
        is_draft = body is not None
        if is_draft: n_draft += 1
        else: n_pass += 1

        rec = {
            "item_id": rid,
            "triage_relevant": True,  # cohort B-loop's metric; not relevant here
            "upvote": False, "repost": False, "save": False,
            "reply_draft": None, "reply_submode": None,
            "post_decision": "DRAFT" if is_draft else "PASS",
            "post_draft": body or None,
            "post_genre": "take",  # default for demo; refined upstream normally
            "post_frame": "C",
            "post_shape": None,
            "thread_tail_drafts": [],
            "thread_tail_diag": {},
            "quote_decision": None, "quote_draft": None,
            "quote_genre": None, "quoted_post_id": None,
            "voice_check_verdict": None,
            "lexical_audit": None,
            "notes": [f"qwen_lora_demo: response={response[:160]!r}"],
            "top_input_tokens": 0, "top_output_tokens": 0,
            "top_cache_creation_tokens": 0, "top_cache_read_tokens": 0,
            "media_spec": None, "media": None,
        }
        grouped[(m["sim_date"], m["persona_id"])].append(rec)

    # Pick the most-represented sim_date as the cohort folder name (one
    # cohort dir per (date, label) by convention).
    from collections import Counter
    date_counts = Counter(date for (date, _pid) in grouped.keys())
    print(f"sim_date breakdown: {dict(date_counts)}")

    # Write one cohort dir per sim_date so all dates show up cleanly
    n_files = 0
    for (date, persona_id), recs in grouped.items():
        cohort_dir = Path(args.engagement_dir) / f"{date}_cohort_{args.cohort}"
        cohort_dir.mkdir(parents=True, exist_ok=True)
        out = cohort_dir / f"{persona_id}.jsonl"
        with out.open("w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        n_files += 1
    print(f"wrote {n_files} persona files  drafts={n_draft}  passes={n_pass}")
    print(f"cohort label: {args.cohort}")


if __name__ == "__main__":
    main()
