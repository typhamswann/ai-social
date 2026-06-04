"""Reshape data/training/profile_pairs.jsonl into the train/val format
expected by train_*_lora_modal.py:

  in:   {"messages": [system, user, assistant], "meta": {...}}
  out:  {"persona_id": <pid>, "cohort": "opus_profiles", "messages": [system, user], "response": "<assistant content>"}

Also drops broken records (unicode replacement chars in the assistant content)
and does a deterministic 90/10 train/val split.

Output: data/training/opus_profiles/{train,val}.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent.parent
SRC = WORKSPACE / "data" / "training" / "profile_pairs.jsonl"
OUT_DIR = WORKSPACE / "data" / "training" / "opus_profiles"


def is_broken(text: str) -> bool:
    """Drop records where Opus emitted broken unicode (replacement chars,
    mojibake) — those will teach the student bad output habits."""
    if not text:
        return True
    if "�" in text:                # unicode replacement char
        return True
    if text.count("½") > 3:        # bunched mojibake artifacts
        return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(SRC))
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--val-frac", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    src = Path(args.src)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = []
    n_skipped_broken = 0
    n_skipped_shape = 0
    with src.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            msgs = r.get("messages") or []
            if len(msgs) != 3 or msgs[-1].get("role") != "assistant":
                n_skipped_shape += 1
                continue
            response = msgs[-1].get("content") or ""
            if is_broken(response):
                n_skipped_broken += 1
                continue
            meta = r.get("meta") or {}
            records.append({
                "persona_id": meta.get("pid"),
                "cohort": "opus_profiles",
                "content_archetype": meta.get("content_archetype"),
                "engagement_persona": meta.get("engagement_persona"),
                "messages": msgs[:2],   # system + user
                "response": response,
            })

    rng = random.Random(args.seed)
    rng.shuffle(records)
    n_val = max(1, int(len(records) * args.val_frac))
    val = records[:n_val]
    train = records[n_val:]

    train_path = out_dir / "train.jsonl"
    val_path = out_dir / "val.jsonl"
    with train_path.open("w") as f:
        for r in train:
            f.write(json.dumps(r) + "\n")
    with val_path.open("w") as f:
        for r in val:
            f.write(json.dumps(r) + "\n")

    print(f"src records:         {len(records) + n_skipped_broken + n_skipped_shape}")
    print(f"  skipped (shape):   {n_skipped_shape}")
    print(f"  skipped (broken):  {n_skipped_broken}")
    print(f"  kept:              {len(records)}")
    print(f"split:")
    print(f"  train:  {len(train)} → {train_path}")
    print(f"  val:    {len(val)} → {val_path}")


if __name__ == "__main__":
    main()
