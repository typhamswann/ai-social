"""
One-shot wrapper that runs world_context.sim.run.run_sim_day with defaults
adjusted for the current environment:

  - decisions.decide / decide_on_platform_post default to deepseek-chat.
    The existing defaults (claude-sonnet-4-6) fall back to gemini-2.5-pro
    when no Anthropic API key is set, and gemini-2.5-pro burns the entire
    output budget on 'thoughts' for these prompts (returns empty content).
    DeepSeek-chat is what the calibration runs used; same for cycle 2.

  - friction prompt is patched the same way (it has its own model param).

  - engagement.run.run_for_persona doesn't accept a model param, so we
    monkey-patch the defaults at function-default level — every call inside
    the run will pick up the new defaults.
"""
from __future__ import annotations

import argparse
import functools
import json
import time
from datetime import datetime, timezone

# Patch BEFORE importing sim.run so the from-imports inside sim.run pick up
# our patched functions (otherwise the references are bound to originals).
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

_orig_dop = decisions.decide_on_platform_post
@functools.wraps(_orig_dop)
def _dop_with_deepseek(post, persona, *,
                       cheap_model="deepseek-chat",
                       top_model="deepseek-chat",
                       consider_quote=True):
    return _orig_dop(post, persona,
                     cheap_model=cheap_model,
                     top_model=top_model,
                     consider_quote=consider_quote)
decisions.decide_on_platform_post = _dop_with_deepseek

# Now import sim.run AFTER the patches so any from-imports get the patched
# functions. (sim.run does `from .decisions import decide_on_platform_post`,
# which after the patch returns our wrapper.)
import importlib
import world_context.sim.run as sim_run
importlib.reload(sim_run)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="2026-04-25")
    parser.add_argument("--n-personas", type=int, default=20)
    parser.add_argument("--stream-n", type=int, default=80)
    parser.add_argument("--top-p", type=float, default=0.12)
    parser.add_argument("--feed-top-n", type=int, default=12)
    parser.add_argument("--no-feed-quote", action="store_true")
    args = parser.parse_args()

    print(f"=== full sim run (deepseek-chat) ===")
    print(f"  date: {args.date}")
    print(f"  personas: {args.n_personas}")
    print(f"  stream items per persona: {args.stream_n}")
    print(f"  top_p (friction): {args.top_p}")
    print(f"  cycle-2 feed top-n: {args.feed_top_n}")
    print()

    t0 = time.time()
    out = sim_run.run_sim_day(
        sim_date=args.date,
        n_personas=args.n_personas,
        stream_n=args.stream_n,
        top_p=args.top_p,
        bootstrap_follow_graph=False,
        feed_top_n=args.feed_top_n,
        feed_consider_quote=not args.no_feed_quote,
    )
    t = time.time() - t0
    print(f"\n=== sim_day complete in {t/60:.1f} min ===")
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
