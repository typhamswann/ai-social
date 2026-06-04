"""
Parallel engagement runner — N personas × 100-item streams with the
recommended hybrid model config (DeepSeek-chat for triage/engagement/reply/
voice-check, DeepSeek-reasoner for friction/post draft).

Two layers of concurrency:
  - persona-level: many personas processed concurrently
  - item-level: within each persona, many items triaged concurrently

Both layers use ThreadPoolExecutor since the underlying API calls are HTTP I/O
bound. The DeepSeek API tolerates 50+ concurrent connections comfortably.

Output: data/engagement/<date>/<persona_id>.jsonl, same shape as the
sequential runner. Compatible with webapp/materialize.py downstream.

Run:
  python -m scripts.run_engagement_parallel \
      --personas data/eval/active_personas.txt --n 150 \
      --persona-concurrency 20 --item-concurrency 8 \
      --date 2026-04-30
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from world_context import config, storage
from world_context.engagement import run as eng_run
from world_context.engagement import decisions as eng_decisions
from world_context.engagement.run import _load_persona_bundle, STREAM_DIR, ENGAGEMENT_DIR


# Pin Anthropic key (so we know we'd have it, but we'll use DeepSeek anyway)
config.load_env()
_anth = eng_decisions._maybe_anthropic_key()
if _anth:
    os.environ["ANTHROPIC_API_KEY"] = _anth


# Hybrid model config — overridable from CLI.
# Default: DeepSeek-chat for cheap tier, Sonnet 4.6 for top tier (friction +
# voice_check) with prompt caching on Sonnet's two system blocks.
CHEAP_MODEL = "deepseek-chat"
TOP_MODEL = "claude-sonnet-4-6"
VOICE_MODEL = "claude-sonnet-4-6"


# Stats (thread-safe via Lock)
_stats_lock = Lock()
_stats = {"personas_done": 0, "personas_failed": 0,
          "n_items": 0, "n_relevant": 0, "n_upvote": 0,
          "n_reply": 0, "n_post_draft": 0, "n_post_pass": 0,
          "n_errors": 0,
          # Sonnet token accounting
          "top_input_tokens": 0,
          "top_output_tokens": 0,
          "top_cache_creation_tokens": 0,
          "top_cache_read_tokens": 0}


def _bump(key: str, n: int = 1):
    with _stats_lock:
        _stats[key] += n


def process_one_item(item: dict, bundle: dict, consider_post: bool) -> dict | None:
    """Run decisions.decide() on one item; returns the action dict (or None on error)."""
    try:
        action = eng_decisions.decide(
            item, bundle,
            cheap_model=CHEAP_MODEL,
            top_model=TOP_MODEL,
            voice_model=VOICE_MODEL,
            consider_post=consider_post,
        )
        # Aggregate Sonnet token usage across the run
        if action.top_input_tokens or action.top_cache_read_tokens:
            with _stats_lock:
                _stats["top_input_tokens"] += action.top_input_tokens
                _stats["top_output_tokens"] += action.top_output_tokens
                _stats["top_cache_creation_tokens"] += action.top_cache_creation_tokens
                _stats["top_cache_read_tokens"] += action.top_cache_read_tokens
        return action.__dict__
    except Exception as e:
        _bump("n_errors")
        return {"item_id": item.get("item_id", ""), "error": f"{type(e).__name__}: {e!r}"[:200]}


def process_one_persona(persona_id: str, date: str, item_concurrency: int,
                         ambient_draws: int = 2,
                         budgeted: bool = False,
                         daily_post_budget: int | None = None,
                         skip_buckets: set[str] | None = None,
                         only_buckets: set[str] | None = None,
                         out_tag: str = "",
                         cohort_label: str = "") -> dict:
    """Run engagement on all 100 items of one persona's stream, with
    item-level concurrency. Writes data/engagement/<date>/<pid>.jsonl.

    Two modes:

      budgeted=False (legacy): iterate top-20% of stream by score, run
        decide() per item with archetype-weighted genre selection.
        Ambient pass runs with `ambient_draws` attempts regardless of
        persona.

      budgeted=True (Phase 4): use decide_for_persona_budgeted which
        allocates `daily_post_budget` across reactive + ambient by the
        persona's documented reactive_ambient_split, then further
        allocates reactive across source pools by their
        post_origin_dist. Ambient n derived from the same split.
    """
    t0 = time.time()
    try:
        bundle = _load_persona_bundle(persona_id, sim_date=date)
    except Exception as e:
        _bump("personas_failed")
        return {"persona_id": persona_id, "error": f"persona load: {type(e).__name__}: {e!r}"[:200]}

    stream_path = STREAM_DIR / date / f"{persona_id}.jsonl"
    if not stream_path.exists():
        _bump("personas_failed")
        return {"persona_id": persona_id, "blocked": "no stream"}

    items = [json.loads(l) for l in stream_path.read_text().splitlines() if l.strip()]
    if not items:
        _bump("personas_failed")
        return {"persona_id": persona_id, "blocked": "empty stream"}

    # ── Budgeted (Phase 4) path ──
    if budgeted:
        if cohort_label:
            out_dir = ENGAGEMENT_DIR / f"{date}_cohort_{cohort_label}"
        else:
            out_dir = ENGAGEMENT_DIR / date
        out_dir.mkdir(parents=True, exist_ok=True)
        suffix = f"__{out_tag}" if out_tag else ""
        out_path = out_dir / f"{persona_id}{suffix}.jsonl"
        # If only_buckets is set and budget is 0, skip — no work to do.
        if only_buckets and daily_post_budget == 0:
            _bump("personas_done")
            return {"persona_id": persona_id, "items": 0, "relevant": 0,
                    "upvote": 0, "reply": 0, "post_draft": 0, "post_pass": 0,
                    "wall_s": 0, "skipped": "backfill=0"}
        # Training-data logging context — populated when TRAINING_LOG=1.
        from world_context.engagement import prompt_logging as _plog
        log_cm = _plog.set_log_context(
            persona_id=persona_id, sim_date=date, cohort=cohort_label or "",
        )
        try:
            with log_cm:
                actions = eng_decisions.decide_for_persona_budgeted(
                    bundle, items,
                    sim_date=date,
                    daily_post_budget=daily_post_budget,
                    cheap_model=CHEAP_MODEL,
                    top_model=TOP_MODEL,
                    voice_model=VOICE_MODEL,
                    skip_buckets=skip_buckets,
                    only_buckets=only_buckets,
                )
        except Exception as e:
            _bump("personas_failed")
            return {"persona_id": persona_id, "error": f"budgeted err: {type(e).__name__}: {e!r}"[:200]}
        # Aggregate Sonnet token usage
        for a in actions:
            if a.top_input_tokens or a.top_cache_read_tokens:
                with _stats_lock:
                    _stats["top_input_tokens"] += a.top_input_tokens
                    _stats["top_output_tokens"] += a.top_output_tokens
                    _stats["top_cache_creation_tokens"] += a.top_cache_creation_tokens
                    _stats["top_cache_read_tokens"] += a.top_cache_read_tokens
        action_dicts = [a.__dict__ for a in actions]
        n_relevant = sum(1 for a in action_dicts if a.get("triage_relevant"))
        n_post_draft = sum(1 for a in action_dicts
                           if a.get("post_decision") == "DRAFT" and a.get("post_draft"))
        n_post_pass = sum(1 for a in action_dicts if a.get("post_decision") == "PASS")
        _bump("n_items", len(action_dicts))
        _bump("n_relevant", n_relevant)
        _bump("n_post_draft", n_post_draft)
        _bump("n_post_pass", n_post_pass)
        with out_path.open("w") as fh:
            for a in action_dicts:
                fh.write(json.dumps(a, default=str) + "\n")
        elapsed = time.time() - t0
        _bump("personas_done")
        return {
            "persona_id": persona_id, "items": len(action_dicts),
            "relevant": n_relevant, "upvote": 0, "reply": 0,
            "post_draft": n_post_draft, "post_pass": n_post_pass,
            "wall_s": round(elapsed, 1),
        }

    # Sort by score desc; top 20% gets consider_post=True
    items.sort(key=lambda x: x.get("score", 0), reverse=True)
    top_p_count = max(1, int(len(items) * 0.2))

    # Media-slot reservation. The top-20% rule is purely score-based, so
    # personas whose clip-eligible items happen to lose the recency/topic
    # competition never get a clip_share shot — even when one is in the
    # stream. Lift the highest-ranked clip-eligible and chart-eligible items
    # into the consider_post pool unconditionally so genre selection runs on
    # them. (Item-level genre ranking still has to pick the media genre, and
    # friction still has to PASS — this just guarantees a candidate slot.)
    consider_idx: set[int] = set(range(top_p_count))
    for i, it in enumerate(items):
        if i in consider_idx:
            continue
        if it.get("clip_eligible"):
            consider_idx.add(i)
            break  # one media slot per persona is enough
    for i, it in enumerate(items):
        if i in consider_idx:
            continue
        # chart_post fires on prediction-market swings — match the gate in
        # world_context/sim/genres.py: source_id startswith polymarket:/kalshi:
        # AND item_type == 'market_event'.
        sid = (it.get("source_id") or "")
        if it.get("item_type") == "market_event" and (
            sid.startswith("polymarket:") or sid.startswith("kalshi:")
        ):
            consider_idx.add(i)
            break

    out_dir = ENGAGEMENT_DIR / date
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{persona_id}.jsonl"

    actions: list[dict] = []

    # Item-level concurrency (within this persona)
    with ThreadPoolExecutor(max_workers=item_concurrency) as item_pool:
        futures = []
        for i, item in enumerate(items):
            consider_post = i in consider_idx
            futures.append(item_pool.submit(process_one_item, item, bundle, consider_post))
        for fut in as_completed(futures):
            r = fut.result()
            if r is not None:
                actions.append(r)

    # Ambient pass (2026-05-11 realism overhaul) — experience-genre posts
    # firing without a stream-item trigger. Low-life-signal personas
    # no-op inside decide_ambient. Aggregated tokens are picked up into
    # the run stats via the same lock.
    ambient_actions: list[dict] = []
    n_ambient_draft = 0
    n_ambient_pass = 0
    if ambient_draws > 0:
        try:
            ambient_ea = eng_decisions.decide_ambient(
                bundle, sim_date=date, n=ambient_draws,
                top_model=TOP_MODEL,
                voice_model=VOICE_MODEL,
                cheap_model=CHEAP_MODEL,
            )
            for ea in ambient_ea:
                if ea.top_input_tokens or ea.top_cache_read_tokens:
                    with _stats_lock:
                        _stats["top_input_tokens"] += ea.top_input_tokens
                        _stats["top_output_tokens"] += ea.top_output_tokens
                        _stats["top_cache_creation_tokens"] += ea.top_cache_creation_tokens
                        _stats["top_cache_read_tokens"] += ea.top_cache_read_tokens
                d = ea.__dict__
                ambient_actions.append(d)
                if d.get("post_decision") == "DRAFT" and d.get("post_draft"):
                    n_ambient_draft += 1
                elif d.get("post_decision") == "PASS":
                    n_ambient_pass += 1
        except Exception as e:
            _bump("n_errors")

    # Counts
    n_relevant = sum(1 for a in actions if a.get("triage_relevant"))
    n_upvote = sum(1 for a in actions if a.get("upvote"))
    n_reply = sum(1 for a in actions if a.get("reply_draft"))
    n_post_draft = sum(1 for a in actions if a.get("post_decision") == "DRAFT" and a.get("post_draft"))
    n_post_pass = sum(1 for a in actions if a.get("post_decision") == "PASS")
    n_post_draft += n_ambient_draft
    n_post_pass += n_ambient_pass

    _bump("n_items", len(actions))
    _bump("n_relevant", n_relevant)
    _bump("n_upvote", n_upvote)
    _bump("n_reply", n_reply)
    _bump("n_post_draft", n_post_draft)
    _bump("n_post_pass", n_post_pass)

    # Persist (reactive actions + ambient actions in one JSONL)
    with out_path.open("w") as fh:
        for a in actions:
            fh.write(json.dumps(a, default=str) + "\n")
        for a in ambient_actions:
            fh.write(json.dumps(a, default=str) + "\n")

    elapsed = time.time() - t0
    _bump("personas_done")
    return {
        "persona_id": persona_id,
        "items": len(items),
        "relevant": n_relevant,
        "upvote": n_upvote,
        "reply": n_reply,
        "post_draft": n_post_draft,
        "post_pass": n_post_pass,
        "wall_s": round(elapsed, 1),
    }


def pick_personas(persona_file: Path | None, n: int, date: str) -> list[str]:
    """Pick personas with non-empty streams. Prioritize active_personas.txt
    if provided, then fill with random sampling from streamed personas."""
    streamed = {p.stem for p in (STREAM_DIR / date).glob("*.jsonl")}
    print(f"  available streams for {date}: {len(streamed)}")

    chosen: list[str] = []
    if persona_file and persona_file.exists():
        priority = [l.strip() for l in persona_file.read_text().splitlines() if l.strip()]
        for pid in priority:
            if pid in streamed and pid not in chosen:
                chosen.append(pid)
            if len(chosen) >= n: break

    if len(chosen) < n:
        remaining = sorted(streamed - set(chosen))
        random.seed(42)
        random.shuffle(remaining)
        chosen.extend(remaining[: n - len(chosen)])

    return chosen[:n]


def main():
    global TOP_MODEL, VOICE_MODEL, CHEAP_MODEL
    ap = argparse.ArgumentParser()
    ap.add_argument("--personas", type=Path, default=Path("data/eval/active_personas.txt"))
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--date", default=None)
    ap.add_argument("--persona-concurrency", type=int, default=20)
    ap.add_argument("--item-concurrency", type=int, default=8)
    ap.add_argument("--top-model", default=TOP_MODEL,
                    help=f"Friction + voice_check model. Default: {TOP_MODEL}. "
                         "Recognizes claude-* (Anthropic), gpt-*/o1-*/o3-* (OpenAI).")
    ap.add_argument("--cheap-model", default=CHEAP_MODEL,
                    help=f"Triage/engagement/reply/audit model. Default: {CHEAP_MODEL}.")
    ap.add_argument("--voice-model", default=None,
                    help=f"Voice-check model override (default: --top-model).")
    ap.add_argument("--ambient", type=int, default=2,
                    help="Ambient (no-trigger) experience-genre draws per persona.")
    ap.add_argument("--budgeted", action="store_true",
                    help="Use the source-bucketed budget allocator (Phase 4): "
                         "splits reactive/ambient + per-source-pool slots by "
                         "the persona's documented post_origin_dist + "
                         "reactive_ambient_split. Replaces the top-20% + "
                         "--ambient N flow.")
    ap.add_argument("--post-budget", type=int, default=0,
                    help="Fixed daily post-attempt budget per persona when "
                         "--budgeted is set. Default 0 means: Poisson-sample "
                         "from each persona's empirical posts_per_day_observed "
                         "on their fingerprint (the realistic path). Pass an "
                         "int > 0 to override with a uniform ceiling.")
    ap.add_argument("--skip-buckets", default="",
                    help="Comma-separated origin buckets to exclude from "
                         "allocation (e.g. 'quote_tweet,reply' for Phase A1 "
                         "so QTs route through Phase B's cohort feed).")
    ap.add_argument("--only-buckets", default="",
                    help="Comma-separated origin buckets to allocate the "
                         "entire budget to (Phase A2 backfill, e.g. "
                         "'quote_tweet' with --backfill-from-cohort).")
    ap.add_argument("--backfill-from-cohort", default="",
                    help="Cohort label whose Phase B output we read to compute "
                         "per-persona QT shortfall (expected QT slots from "
                         "compute_today_budget MINUS cross-persona QTs already "
                         "produced in Phase B). The shortfall becomes that "
                         "persona's --post-budget for this A2 backfill run.")
    ap.add_argument("--backfill-max-per-persona", type=int, default=1,
                    help="Cap on A2 cloud-QT backfill per persona (default 1). "
                         "Cohort-QT should be the dominant QT source and "
                         "cloud-QT a small gap-filler — without this cap a "
                         "power-QT persona with 5-7 expected slots produces "
                         "5-7 cloud-QT posts (lots of twitter screenshots).")
    ap.add_argument("--out-tag", default="",
                    help="Suffix on output filename: data/.../<pid>__<tag>.jsonl. "
                         "Used to keep A2 backfill output separate from A1.")
    args = ap.parse_args()

    # Override module globals so process_one_item picks them up.
    TOP_MODEL = args.top_model
    VOICE_MODEL = args.voice_model or args.top_model
    CHEAP_MODEL = args.cheap_model

    date = args.date or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    print(f"Engagement run — date={date}")
    print(f"  models: cheap={CHEAP_MODEL}, top={TOP_MODEL}, voice={VOICE_MODEL}")
    print(f"  concurrency: persona={args.persona_concurrency}, item={args.item_concurrency}")

    personas = pick_personas(args.personas, args.n, date)
    print(f"  selected {len(personas)} personas")
    if not personas:
        sys.exit(1)

    # Reset trigger-saturation counters for this run (item-level cross-persona
    # cap that prevents N personas from all writing on the same item).
    eng_decisions.reset_item_draft_counts()

    t0 = time.time()
    progress_lock = Lock()
    last_print = [time.time()]

    # Parse bucket-filter flags (comma-separated).
    skip_set = {b.strip() for b in args.skip_buckets.split(",") if b.strip()} or None
    only_set = {b.strip() for b in args.only_buckets.split(",") if b.strip()} or None
    if skip_set:
        print(f"  skip buckets:   {sorted(skip_set)}")
    if only_set:
        print(f"  only buckets:   {sorted(only_set)}")

    # Backfill mode — compute per-persona QT shortfall from Phase B output.
    per_persona_budgets: dict[str, int] = {}
    if args.backfill_from_cohort:
        cohort_dir = ENGAGEMENT_DIR / f"{date}_cohort_{args.backfill_from_cohort}"
        if not cohort_dir.exists():
            print(f"  ERR: --backfill-from-cohort {args.backfill_from_cohort!r}: "
                  f"dir {cohort_dir} not found. Run A1 + B1 first.")
            sys.exit(1)
        print(f"  backfill cohort: {args.backfill_from_cohort}")
        for pid in personas:
            # Count cross-persona QTs already produced for this persona in Phase B.
            pb_file = cohort_dir / f"platform__{pid}.jsonl"
            n_pb_qts = 0
            if pb_file.exists():
                for line in pb_file.read_text().splitlines():
                    try:
                        r = json.loads(line)
                    except Exception:
                        continue
                    if r.get("quote_decision") == "DRAFT" and r.get("quote_draft"):
                        n_pb_qts += 1
            # Expected QT slots = the quote_tweet allocation from today's
            # Poisson draw (same seed as A1 used).
            try:
                bundle = _load_persona_bundle(pid, sim_date=date)
            except Exception:
                continue
            expected = eng_decisions.compute_today_budget(bundle, date)
            expected_qts = expected["reactive_slots"].get("quote_tweet", 0)
            raw_shortfall = max(0, expected_qts - n_pb_qts)
            # Cap per-persona A2 backfill so cloud-QT remains a small
            # gap-filler rather than dominating the QT bucket.
            shortfall = min(args.backfill_max_per_persona, raw_shortfall)
            per_persona_budgets[pid] = shortfall
        n_to_backfill = sum(1 for v in per_persona_budgets.values() if v > 0)
        n_slots = sum(per_persona_budgets.values())
        print(f"  backfill: {n_to_backfill}/{len(personas)} personas, "
              f"{n_slots} QT slots total")

    # Persona-level concurrency
    with ThreadPoolExecutor(max_workers=args.persona_concurrency) as pool:
        # post_budget == 0 (default) → None → Poisson-from-fingerprint per persona.
        # Pass an int > 0 to force a uniform ceiling (legacy/debug).
        # In backfill mode, the per-persona shortfall overrides everything.
        def _budget_for(pid: str) -> int | None:
            if per_persona_budgets:
                return per_persona_budgets.get(pid, 0)
            return args.post_budget if args.post_budget > 0 else None
        # In backfill mode, write to the cohort dir so materialize picks
        # the A2 output up with the right cohort tag automatically.
        cohort_tag = args.backfill_from_cohort or ""
        futures = {pool.submit(process_one_persona, pid, date,
                               args.item_concurrency, args.ambient,
                               args.budgeted, _budget_for(pid),
                               skip_set, only_set, args.out_tag,
                               cohort_tag): pid for pid in personas}
        for fut in as_completed(futures):
            pid = futures[fut]
            try:
                r = fut.result()
            except Exception as e:
                r = {"persona_id": pid, "error": repr(e)[:200]}
            with progress_lock:
                done = _stats["personas_done"]
                failed = _stats["personas_failed"]
                if time.time() - last_print[0] > 15:
                    elapsed = time.time() - t0
                    rate = (done + failed) / max(elapsed, 0.1)
                    print(f"  [{done + failed}/{len(personas)}] "
                          f"({rate:.1f}/s, {elapsed:.0f}s elapsed)  "
                          f"items={_stats['n_items']:,} "
                          f"posts={_stats['n_post_draft']} "
                          f"replies={_stats['n_reply']}", flush=True)
                    last_print[0] = time.time()

    elapsed = time.time() - t0
    print()
    print(f"=== DONE — {elapsed:.0f}s wall ===")
    print(f"  personas: {_stats['personas_done']} done, {_stats['personas_failed']} failed")
    print(f"  items processed: {_stats['n_items']:,}")
    print(f"  triage_relevant: {_stats['n_relevant']:,} "
          f"({100*_stats['n_relevant']/max(_stats['n_items'],1):.1f}%)")
    print(f"  upvotes:         {_stats['n_upvote']:,} "
          f"({100*_stats['n_upvote']/max(_stats['n_items'],1):.2f}%)")
    print(f"  replies:         {_stats['n_reply']:,} "
          f"({100*_stats['n_reply']/max(_stats['n_items'],1):.2f}%)")
    print(f"  post_drafts:     {_stats['n_post_draft']:,} "
          f"({100*_stats['n_post_draft']/max(_stats['n_items'],1):.2f}%)")
    print(f"  post_pass:       {_stats['n_post_pass']:,}")
    print(f"  errors:          {_stats['n_errors']:,}")
    print()

    # ── Cost report — Sonnet (top tier) + DeepSeek (cheap tier estimate) ──
    # Sonnet 4.6 pricing (per 1M tokens):
    #   input: $3, output: $15, cache write: $3.75 (1.25× input), cache read: $0.30 (0.1× input)
    s_in = _stats["top_input_tokens"]
    s_out = _stats["top_output_tokens"]
    s_cw = _stats["top_cache_creation_tokens"]
    s_cr = _stats["top_cache_read_tokens"]
    sonnet_cost = (
        s_in / 1_000_000 * 3.0
        + s_out / 1_000_000 * 15.0
        + s_cw / 1_000_000 * 3.75
        + s_cr / 1_000_000 * 0.30
    )
    print(f"  Sonnet 4.6 (friction + voice_check):")
    print(f"    input tokens (uncached):     {s_in:>11,}")
    print(f"    output tokens:               {s_out:>11,}")
    print(f"    cache-write tokens:          {s_cw:>11,}  (× $3.75/M)")
    print(f"    cache-read tokens:           {s_cr:>11,}  (× $0.30/M)")
    print(f"    sonnet subtotal:             ${sonnet_cost:>10,.2f}")
    print()
    # DeepSeek-chat (cheap tier) cost estimate from typical token volumes —
    # we don't track individually, so this is an estimate.
    n_items = _stats["n_items"]
    n_relevant = _stats["n_relevant"]
    n_reply_considered = int(0.85 * n_relevant)
    cheap_in = n_items * 1150 + n_relevant * 1300 + n_reply_considered * 1700
    cheap_out = n_items * 30 + n_relevant * 80 + n_reply_considered * 150
    cheap_cost = cheap_in / 1_000_000 * 0.14 + cheap_out / 1_000_000 * 0.28
    print(f"  DeepSeek-chat (triage/engagement/reply, estimate):")
    print(f"    estimated input tokens:      {cheap_in:>11,}")
    print(f"    estimated output tokens:     {cheap_out:>11,}")
    print(f"    cheap subtotal (estimate):   ${cheap_cost:>10,.2f}")
    print()
    print(f"  TOTAL RUN COST (estimate):    ${sonnet_cost + cheap_cost:>10,.2f}")
    print()
    print(f"  output dir: {ENGAGEMENT_DIR / date}/")


if __name__ == "__main__":
    main()
