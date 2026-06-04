"""
Expand the post-fix sim by running the engagement step (Stage 4) for personas
that haven't been processed yet today. Each persona's output goes to its own
data/engagement/<date>/<pid>.jsonl file — no DB writes here, so safe to run
in parallel with resume_sim_day.py (which DOES write to the DB).

Usage: python -m scripts.expand_engagement --date 2026-04-25 --n 8
"""
from __future__ import annotations

import argparse
import functools
import json
import time
from pathlib import Path

# Same monkey-patch as run_sim_day_new.py.
from world_context.engagement import decisions

_orig_decide = decisions.decide
@functools.wraps(_orig_decide)
def _decide_with_deepseek(item, persona, *,
                           cheap_model="deepseek-chat",
                           top_model="deepseek-chat",
                           consider_post=True):
    return _orig_decide(item, persona,
                        cheap_model=cheap_model,
                        top_model=top_model,
                        consider_post=consider_post)
decisions.decide = _decide_with_deepseek


from world_context.personas.generate import PERSONA_DIR
from world_context.streams.build import build_stream
from world_context.engagement.run import run_for_persona
from world_context import storage
from datetime import datetime, timezone


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="2026-04-25")
    parser.add_argument("--n", type=int, default=8, help="how many extra personas to process")
    parser.add_argument("--stream-n", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=0.15)
    args = parser.parse_args()

    sim_date = args.date
    eng_dir = Path(f"data/engagement/{sim_date}")
    eng_dir.mkdir(parents=True, exist_ok=True)

    # Skip personas already processed today (recent mtime).
    cutoff = time.time() - 24 * 3600
    already_done = {
        p.stem for p in eng_dir.glob("*.jsonl") if p.stat().st_mtime >= cutoff
    }
    print(f"already done today: {len(already_done)}")

    all_personas = sorted(
        p.name for p in PERSONA_DIR.iterdir()
        if p.is_dir() and (p / "persona.md").exists()
    )
    new_personas = [p for p in all_personas if p not in already_done][:args.n]
    print(f"will process {len(new_personas)} new personas:\n  {new_personas}\n")

    # Build streams for these personas (read-only DB op)
    print("[1] Build streams for new personas...")
    sim_dt = datetime.fromisoformat(sim_date).replace(tzinfo=timezone.utc)
    with storage.connect(read_only=True) as con:
        for pid in new_personas:
            try:
                build_stream(con, pid, sim_date=sim_dt, n=args.stream_n)
            except Exception as e:
                print(f"   ✗ stream {pid}: {e!r}")

    # Engagement decisions
    print("\n[2] Engagement decisions...")
    for pid in new_personas:
        t0 = time.time()
        try:
            res = run_for_persona(pid, sim_date,
                                   consider_post_top_p=args.top_p,
                                   item_limit=args.stream_n)
            elapsed = time.time() - t0
            counts = res.get("counts", {})
            print(f"   {pid} ({elapsed:.0f}s): {counts}")
        except Exception as e:
            print(f"   ✗ engagement {pid}: {e!r}")
    print("\nDone. Engagement output written to data/engagement/2026-04-25/")
    print("Next: re-run resume_sim_day.py to persist drafts + cycle-2 + feed.")


if __name__ == "__main__":
    main()
