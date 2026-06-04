"""
Phase B engagement — cross-persona responses to fellow-persona platform_posts.

Runs AFTER Phase A (run_engagement_parallel.py + materialize.py have populated
platform_posts for the day). For each persona, walks their feed (recent posts
from accounts they follow), runs decide_on_platform_post() on each — produces
replies (via reply_router) + QTs (via quote-friction) + engagement actions.

Outputs to data/engagement/<date>/platform__<persona_id>.jsonl (note the
"platform__" prefix to distinguish from Phase A's outside-world JSONLs).

The webapp materializer reads both flavors and writes platform_posts +
engagement_log accordingly.

Run:
  python -m scripts.run_platform_engagement --date 2026-04-27 --n 100
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from world_context import config, storage  # noqa: E402
from world_context.engagement import decisions as eng_decisions  # noqa: E402
from world_context.engagement.run import _load_persona_bundle, ENGAGEMENT_DIR  # noqa: E402
from world_context.sim import follow_graph  # noqa: E402


config.load_env()
_anth = eng_decisions._maybe_anthropic_key()
if _anth:
    import os
    os.environ["ANTHROPIC_API_KEY"] = _anth


CHEAP_MODEL = "deepseek-chat"
TOP_MODEL = "claude-sonnet-4-6"
OUT_TAG: str | None = None  # if set, JSONLs are named platform__<pid>__<tag>.jsonl
COHORT: str | None = None   # if set, feed + output are scoped to this cohort label
COHORT_PERSONAS: list[str] = []  # populated when COHORT is set; used as feed seed
BUDGETED: bool = False      # Option C: enable per-persona interaction budgets
POPULARITY_ALPHA: float = 0.0  # Option C: log boost on upvote prob by parent upvotes
SIM_DATE: str = ""           # current sim date (set in main, used for Poisson seed)


_stats_lock = Lock()
_stats = {
    "personas_done": 0, "personas_failed": 0,
    "n_feed_items": 0, "n_relevant": 0,
    "n_upvote": 0, "n_repost": 0, "n_save": 0,
    "n_reply": 0, "n_quote": 0,
    "n_errors": 0,
    "top_input_tokens": 0,
    "top_output_tokens": 0,
    "top_cache_creation_tokens": 0,
    "top_cache_read_tokens": 0,
}


def _bump(key: str, n: int = 1):
    with _stats_lock:
        _stats[key] += n


def process_one_post(post: dict, bundle: dict,
                      *, consider_quote: bool = True,
                      consider_reply: bool = True,
                      reply_tone: str | None = None,
                      popularity_alpha: float = 0.0) -> dict | None:
    """Run decide_on_platform_post() on one platform_post."""
    try:
        # Decorate post with author handle (resolved from members.json)
        if "persona_handle" not in post:
            post["persona_handle"] = follow_graph.get_persona_handle(post["persona_id"])
        action = eng_decisions.decide_on_platform_post(
            post, bundle,
            cheap_model=CHEAP_MODEL,
            top_model=TOP_MODEL,
            consider_quote=consider_quote,
            consider_reply=consider_reply,
            popularity_alpha=popularity_alpha,
            reply_tone=reply_tone,
        )
        if action.top_input_tokens or action.top_cache_read_tokens:
            with _stats_lock:
                _stats["top_input_tokens"] += action.top_input_tokens
                _stats["top_output_tokens"] += action.top_output_tokens
                _stats["top_cache_creation_tokens"] += action.top_cache_creation_tokens
                _stats["top_cache_read_tokens"] += action.top_cache_read_tokens
        return action.__dict__
    except Exception as e:
        _bump("n_errors")
        return {"item_id": post.get("post_id", ""),
                "error": f"{type(e).__name__}: {e!r}"[:200]}


def process_one_persona(follower_id: str, date: str,
                          item_concurrency: int = 4,
                          max_feed_items: int = 30) -> dict:
    t0 = time.time()
    try:
        bundle = _load_persona_bundle(follower_id)
    except Exception as e:
        _bump("personas_failed")
        return {"persona_id": follower_id, "error": f"persona load: {e!r}"[:200]}

    # Get this persona's feed: under cohort isolation, the feed is restricted
    # to posts by other cohort members (with metrics.cohort = COHORT). Without
    # cohort, fall back to the global follow graph.
    if COHORT:
        feed = follow_graph.get_feed_for_persona(
            follower_id, sim_date=date,
            n_followees=max(50, len(COHORT_PERSONAS)),
            n_posts_per_followee=2,
            cohort=COHORT,
            followees_override=COHORT_PERSONAS,
        )
    else:
        feed = follow_graph.get_feed_for_persona(
            follower_id, sim_date=date,
            n_followees=30, n_posts_per_followee=2,
        )
    # Cap to max_feed_items so cost stays bounded.
    feed = feed[:max_feed_items]
    if not feed:
        _bump("personas_done")
        return {"persona_id": follower_id, "feed_empty": True}

    # Output dir: under cohort isolation, write to <date>_cohort_<label>/
    # so webapp.materialize parses the cohort tag onto the resulting
    # replies/quotes (its directory-name parser does the same for posts).
    if COHORT:
        out_dir = ENGAGEMENT_DIR / f"{date}_cohort_{COHORT}"
    else:
        out_dir = ENGAGEMENT_DIR / date
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"__{OUT_TAG}" if OUT_TAG else ""
    out_path = out_dir / f"platform__{follower_id}{suffix}.jsonl"

    actions: list[dict] = []

    if BUDGETED:
        # ── Per-persona interaction budget (Option C) ──
        # Poisson-sample today's budget for each interaction type from the
        # persona's empirical rates on the fingerprint. Walk feed sequentially
        # (NOT in parallel — budgets are stateful) and gate each item's
        # decisions on remaining budget. Same per-(persona, date) seed as the
        # post-side allocator so the same persona's behavior is reproducible.
        import math as _math
        import random as _rand_mod
        fp = bundle.get("engagement_fingerprint") or {}
        ipd = fp.get("interactions_per_day") or {}
        seed_key = f"{follower_id}:{SIM_DATE}:phaseB"
        rng = _rand_mod.Random(seed_key)
        def _poisson(lam: float) -> int:
            if lam <= 0:
                return 0
            L = _math.exp(-lam); k = 0; p = 1.0
            while p > L and k < 200:
                k += 1; p *= rng.random()
            return k - 1
        # Cap each lambda — corpus-derived rates are noisy + capping prevents
        # power-user tails from monopolizing cohort interactions.
        budget_likes   = _poisson(min(20.0, float(ipd.get("likes")   or 0)))
        budget_replies = _poisson(min(3.0,  float(ipd.get("replies") or 0)))
        budget_qts     = _poisson(min(3.0,  float(ipd.get("qts")     or 0)))
        budget_reposts = _poisson(min(2.0,  float(ipd.get("reposts") or 0)))

        # Sample today's reply tone from the persona's empirical distribution.
        tone_dist = fp.get("reply_tone_dist") or {}
        # Same seed → reproducible tone for this persona today.
        weighted = [(t, w) for t, w in tone_dist.items() if w > 0]
        if weighted:
            r = rng.random()
            acc = 0.0
            today_tone = weighted[0][0]
            tot = sum(w for _, w in weighted)
            for t, w in weighted:
                acc += w / tot
                if r <= acc:
                    today_tone = t
                    break
        else:
            today_tone = None

        for p in feed:
            consider_q = budget_qts > 0
            consider_r = budget_replies > 0
            r = process_one_post(
                p, bundle,
                consider_quote=consider_q,
                consider_reply=consider_r,
                reply_tone=today_tone,
                popularity_alpha=POPULARITY_ALPHA,
            )
            if r is None:
                continue
            # Enforce budgets — clear actions that exceed remaining budget.
            if r.get("upvote") and budget_likes > 0:
                budget_likes -= 1
            elif r.get("upvote"):
                r["upvote"] = False
                r.setdefault("notes", []).append("budget: likes exhausted")
            if r.get("repost") and budget_reposts > 0:
                budget_reposts -= 1
            elif r.get("repost"):
                r["repost"] = False
                r.setdefault("notes", []).append("budget: reposts exhausted")
            if r.get("reply_draft") and budget_replies > 0:
                budget_replies -= 1
            elif r.get("reply_draft"):
                r["reply_draft"] = None
                r["reply_submode"] = None
                r.setdefault("notes", []).append("budget: replies exhausted")
            if r.get("quote_draft") and budget_qts > 0:
                budget_qts -= 1
            elif r.get("quote_draft"):
                r["quote_draft"] = None
                r["quote_decision"] = "PASS"
                r.setdefault("notes", []).append("budget: qts exhausted")
            actions.append(r)
            # Early-exit when ALL budgets exhausted — saves remaining items'
            # cheap-tier triage calls.
            if (budget_likes <= 0 and budget_replies <= 0
                    and budget_qts <= 0 and budget_reposts <= 0):
                break
    else:
        with ThreadPoolExecutor(max_workers=item_concurrency) as pool:
            futs = [pool.submit(process_one_post, p, bundle,
                                 popularity_alpha=POPULARITY_ALPHA) for p in feed]
            for fut in as_completed(futs):
                r = fut.result()
                if r is not None:
                    actions.append(r)

    with out_path.open("w") as fh:
        for a in actions:
            fh.write(json.dumps(a, default=str) + "\n")

    n_relevant = sum(1 for a in actions if a.get("triage_relevant"))
    n_upvote = sum(1 for a in actions if a.get("upvote"))
    n_repost = sum(1 for a in actions if a.get("repost"))
    n_save = sum(1 for a in actions if a.get("save"))
    n_reply = sum(1 for a in actions if a.get("reply_draft"))
    n_quote = sum(1 for a in actions
                   if a.get("quote_decision") == "DRAFT" and a.get("quote_draft"))

    _bump("n_feed_items", len(actions))
    _bump("n_relevant", n_relevant)
    _bump("n_upvote", n_upvote)
    _bump("n_repost", n_repost)
    _bump("n_save", n_save)
    _bump("n_reply", n_reply)
    _bump("n_quote", n_quote)
    _bump("personas_done")

    return {"persona_id": follower_id, "feed_size": len(actions),
            "relevant": n_relevant, "upvote": n_upvote, "repost": n_repost,
            "save": n_save, "reply": n_reply, "quote": n_quote,
            "wall_s": round(time.time() - t0, 1)}


def main():
    global TOP_MODEL, CHEAP_MODEL, OUT_TAG, COHORT, COHORT_PERSONAS
    global BUDGETED, POPULARITY_ALPHA, SIM_DATE
    ap = argparse.ArgumentParser()
    ap.add_argument("--personas", type=Path,
                    default=Path("data/eval/active_personas.txt"))
    ap.add_argument("--n", type=int, default=100,
                    help="How many personas to process")
    ap.add_argument("--date", default=None,
                    help="sim_date (YYYY-MM-DD) — defaults to today (UTC)")
    ap.add_argument("--persona-concurrency", type=int, default=12)
    ap.add_argument("--item-concurrency", type=int, default=4,
                    help="Concurrency within one persona's feed")
    ap.add_argument("--max-feed-items", type=int, default=25,
                    help="Cap on feed items per persona (bounds cost)")
    ap.add_argument("--top-model", default=TOP_MODEL,
                    help=f"Quote-friction + voice-check model. Default: {TOP_MODEL}.")
    ap.add_argument("--cheap-model", default=CHEAP_MODEL,
                    help=f"Triage / engagement / reply model. Default: {CHEAP_MODEL}.")
    ap.add_argument("--out-tag", default=None,
                    help="If set, JSONLs are written to platform__<pid>__<tag>.jsonl. "
                         "Use to avoid clobbering when running comparisons.")
    ap.add_argument("--cohort", default=None,
                    help="Run a cohort-isolated Phase B. Personas come from "
                         "data/engagement/<date>_cohort_<label>/ (the Phase A "
                         "cohort dir), feeds are restricted to posts with "
                         "metrics.cohort=<label>, and output JSONLs land in "
                         "<date>_cohort_<label>/ so materialize tags the "
                         "resulting replies/quotes with the same cohort.")
    ap.add_argument("--budgeted", action="store_true",
                    help="Per-persona interaction budgets (Option C). Each "
                         "persona's daily likes/replies/qts/reposts are "
                         "Poisson-sampled from interactions_per_day on the "
                         "fingerprint. Feed is walked sequentially with the "
                         "persona's sampled reply_tone for the day; "
                         "decisions cap at the budgets.")
    ap.add_argument("--popularity-alpha", type=float, default=0.0,
                    help="Coefficient α on log(1+parent_upvotes) boost for the "
                         "upvote decision (Option C, platform power-law). "
                         "α=0 → no boost. α=0.7 → strong heavy-tail. Default "
                         "0; set to 0.7 for B2 where B1 upvote counts are "
                         "already materialized.")
    args = ap.parse_args()

    TOP_MODEL = args.top_model
    CHEAP_MODEL = args.cheap_model
    OUT_TAG = args.out_tag
    COHORT = args.cohort
    BUDGETED = bool(args.budgeted)
    POPULARITY_ALPHA = float(args.popularity_alpha)

    date = args.date or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    SIM_DATE = date
    print(f"=== Phase B platform engagement — {date} ===")
    print(f"  models: cheap={CHEAP_MODEL}, top={TOP_MODEL}")
    if BUDGETED:
        print(f"  budgeted: ON — per-persona Poisson budgets per interaction type")
    if POPULARITY_ALPHA > 0:
        print(f"  popularity α: {POPULARITY_ALPHA} — likes power-law boost on upvote decision")

    # Cohort isolation: derive persona list from the Phase A cohort dir
    # (each .jsonl filename is a persona id), and use that same set as the
    # follow-graph override so the cohort is the universe.
    if COHORT:
        cohort_dir = ENGAGEMENT_DIR / f"{date}_cohort_{COHORT}"
        if not cohort_dir.exists():
            print(f"  ERR: cohort dir {cohort_dir} not found. "
                  f"Run Phase A for this cohort first.")
            return
        # Strip __<tag> suffix from output filenames (A2 backfill etc.) and
        # skip platform__ Phase B output files. Dedupe to one entry per
        # actual persona.
        seen: set[str] = set()
        cohort_personas: list[str] = []
        for p in sorted(cohort_dir.glob("p_*.jsonl")):
            stem = p.stem
            if "__" in stem:
                stem = stem.split("__", 1)[0]
            if stem not in seen:
                seen.add(stem)
                cohort_personas.append(stem)
        if not cohort_personas:
            print(f"  ERR: cohort dir {cohort_dir} has no Phase A persona files.")
            return
        COHORT_PERSONAS[:] = cohort_personas
        personas = cohort_personas[: args.n] if args.n else cohort_personas
        print(f"  COHORT MODE: {COHORT}  ({len(cohort_personas)} cohort personas, "
              f"processing {len(personas)})")
    else:
        # Pick personas — same priority logic as Phase A
        if args.personas and args.personas.exists():
            all_personas = [l.strip() for l in args.personas.read_text().splitlines()
                             if l.strip()]
        else:
            all_personas = [d.name for d in Path("personas").iterdir()
                             if d.is_dir() and d.name.startswith("p_")]
        personas = all_personas[: args.n]
    print(f"  processing {len(personas)} personas, max {args.max_feed_items} feed items each")

    # Sanity check: are there platform_posts for this date+cohort to respond to?
    with storage.connect(read_only=True) as con:
        if COHORT:
            n_posts = con.execute(
                "SELECT COUNT(*) FROM platform_posts WHERE sim_date = ? "
                "AND item_type='post' "
                "AND json_extract_string(metrics, '$.cohort') = ?",
                [date, COHORT],
            ).fetchone()[0]
            print(f"  platform_posts in cohort {COHORT!r} for {date}: {n_posts}")
        else:
            n_posts = con.execute(
                "SELECT COUNT(*) FROM platform_posts WHERE sim_date = ? AND item_type='post'",
                [date],
            ).fetchone()[0]
            print(f"  platform_posts available for {date}: {n_posts}")
    if n_posts == 0:
        print("  WARN: no posts for this date/cohort. Run Phase A + materialize first.")
        return

    # Reset Phase A's per-item draft counter (different scope here)
    eng_decisions.reset_item_draft_counts()
    # Reset Phase B's per-persona QT cap + per-parent QT saturation counters
    eng_decisions.reset_qt_counters()

    t0 = time.time()
    last_print = [time.time()]

    with ThreadPoolExecutor(max_workers=args.persona_concurrency) as pool:
        futs = {pool.submit(process_one_persona, pid, date,
                              item_concurrency=args.item_concurrency,
                              max_feed_items=args.max_feed_items): pid
                for pid in personas}
        for fut in as_completed(futs):
            pid = futs[fut]
            try:
                _ = fut.result()
            except Exception as e:
                print(f"  ⚠ {pid}: {type(e).__name__}: {e!r}"[:160], flush=True)
            with _stats_lock:
                done = _stats["personas_done"]
                failed = _stats["personas_failed"]
            if time.time() - last_print[0] > 15:
                elapsed = time.time() - t0
                rate = (done + failed) / max(elapsed, 0.1)
                print(f"  [{done + failed}/{len(personas)}] "
                      f"({rate:.2f}/s, {elapsed:.0f}s)  "
                      f"feed={_stats['n_feed_items']:,}  "
                      f"replies={_stats['n_reply']}  "
                      f"quotes={_stats['n_quote']}  "
                      f"upvotes={_stats['n_upvote']}", flush=True)
                last_print[0] = time.time()

    elapsed = time.time() - t0
    print(f"\n=== DONE — {elapsed:.0f}s wall ===")
    print(f"  personas: {_stats['personas_done']} done, {_stats['personas_failed']} failed")
    print(f"  feed items considered: {_stats['n_feed_items']:,}")
    print(f"  triage relevant:       {_stats['n_relevant']:,} "
          f"({100*_stats['n_relevant']/max(_stats['n_feed_items'],1):.1f}%)")
    print(f"  upvotes:               {_stats['n_upvote']:,}")
    print(f"  reposts:               {_stats['n_repost']:,}")
    print(f"  saves:                 {_stats['n_save']:,}")
    print(f"  replies (cross-persona): {_stats['n_reply']:,}")
    print(f"  quotes (cross-persona):  {_stats['n_quote']:,}")
    print(f"  errors:                {_stats['n_errors']:,}")

    s_in = _stats["top_input_tokens"]
    s_out = _stats["top_output_tokens"]
    s_cw = _stats["top_cache_creation_tokens"]
    s_cr = _stats["top_cache_read_tokens"]
    sonnet_cost = (s_in/1e6*3.0 + s_out/1e6*15.0 +
                    s_cw/1e6*3.75 + s_cr/1e6*0.30)
    print(f"\n  Sonnet (quote-friction): ${sonnet_cost:.2f}")
    # Cheap-tier estimate
    n_relevant = _stats["n_relevant"]
    cheap_in = _stats["n_feed_items"] * 600 + n_relevant * 1000 + n_relevant * 1500
    cheap_out = _stats["n_feed_items"] * 30 + n_relevant * 80 + n_relevant * 150
    cheap_cost = cheap_in/1e6 * 0.14 + cheap_out/1e6 * 0.28
    print(f"  DeepSeek (triage/eng/reply): ~${cheap_cost:.2f}")
    print(f"  TOTAL (estimate): ${sonnet_cost + cheap_cost:.2f}")


if __name__ == "__main__":
    main()
