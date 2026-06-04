"""
Parallel sim-day runner.

Same pipeline as world_context.sim.run.run_sim_day, but with the two LLM-heavy
steps (engagement-on-stream and cycle-2-on-platform-feed) parallelized across
personas via ProcessPoolExecutor.

Each worker:
  - re-applies the DeepSeek monkey-patch (decisions module is per-process)
  - opens its own DuckDB connection (DuckDB is not process-safe)
  - runs one persona's work, returns (persona_id, payload)

Quality is identical to the sequential version — every persona's run is fully
independent. The only effect of parallelism is wall time.

Usage:
  python scripts/run_sim_day_parallel.py --date 2026-04-27 --n-personas 10 \
      --workers 4 --top-p 0.1
"""
from __future__ import annotations

import argparse
import functools
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path


def _patch_deepseek_in_process():
    """Monkey-patch decide / decide_on_platform_post / friction to use deepseek-chat.
    Must be called inside each worker process (the patch lives at module scope)."""
    from world_context.engagement import decisions

    if getattr(decisions, "_deepseek_patched", False):
        return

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
    decisions._deepseek_patched = True


# ── Worker functions (run inside ProcessPoolExecutor) ────────────────────────

def _worker_build_stream(args):
    """Stage 3: build outside-world stream for one persona."""
    persona_id, sim_date_iso, n = args
    _patch_deepseek_in_process()
    from world_context import storage
    from world_context.streams.build import build_stream
    sim_dt = datetime.fromisoformat(sim_date_iso).replace(tzinfo=timezone.utc)
    try:
        with storage.connect(read_only=True) as con:
            res = build_stream(con, persona_id, sim_date=sim_dt, n=n)
        return persona_id, {"ok": True, "result": res}
    except Exception as e:
        return persona_id, {"ok": False, "error": f"{type(e).__name__}: {e}"}


def _worker_engagement(args):
    """Stage 4 (cycle 1): engagement decisions over one persona's stream."""
    persona_id, sim_date, top_p = args
    _patch_deepseek_in_process()
    from world_context.engagement.run import run_for_persona
    try:
        t0 = time.time()
        res = run_for_persona(persona_id, sim_date, consider_post_top_p=top_p)
        return persona_id, {"ok": True, "result": res, "wall_s": round(time.time() - t0, 1)}
    except Exception as e:
        return persona_id, {"ok": False, "error": f"{type(e).__name__}: {e}"}


def _worker_cycle2(args):
    """Stage 5 (cycle 2): engagement decisions over one persona's platform feed.
    Returns the actions/drafts buffered for batch-write in the parent."""
    engager_id, feed_items, sim_date, feed_consider_quote, op_meta_map = args
    _patch_deepseek_in_process()
    from world_context.engagement.run import _load_persona_bundle
    from world_context.engagement.decisions import decide_on_platform_post

    try:
        engager_bundle = _load_persona_bundle(engager_id)
    except Exception as e:
        return engager_id, {"ok": False, "error": f"load_persona: {e}"}

    engager_persona = {
        "persona_id": engager_id,
        "persona_md": engager_bundle["persona_md"],
        "persona_blurb": engager_bundle["persona_md"][:1500],
        "title": engager_bundle["title"],
        "target_medium_samples": engager_bundle["target_medium_samples"],
        "elsewhere_samples": engager_bundle["elsewhere_samples"],
    }

    counts = {"feed_items_seen": 0, "triage_relevant": 0, "upvote": 0,
              "repost": 0, "save": 0, "quote_drafts": 0, "quote_pass": 0,
              "voice_off": 0, "errors": 0}
    cheap_actions = []
    quote_drafts = []

    for fi in feed_items:
        counts["feed_items_seen"] += 1
        op_id = fi.get("persona_id")
        if not op_id or op_id == engager_id:
            continue
        op_handle, op_title = op_meta_map.get(op_id, (op_id, op_id))
        post_for_decide = {
            "post_id":               fi.get("post_id"),
            "persona_id":            op_id,
            "persona_handle":        op_handle,
            "persona_title":         op_title,
            "body":                  fi.get("body"),
            "item_type":             "post",
            "triggered_by_item_id":  fi.get("triggered_by_item_id"),
        }
        try:
            action = decide_on_platform_post(post_for_decide, engager_persona,
                                             consider_quote=feed_consider_quote)
        except Exception:
            counts["errors"] += 1
            continue
        if action.triage_relevant: counts["triage_relevant"] += 1
        if action.upvote:
            counts["upvote"] += 1
            cheap_actions.append({"engager_id": engager_id, "post_id": fi.get("post_id"), "action": "upvote"})
        if action.repost:
            counts["repost"] += 1
            cheap_actions.append({"engager_id": engager_id, "post_id": fi.get("post_id"), "action": "repost"})
        if action.save:
            counts["save"] += 1
            cheap_actions.append({"engager_id": engager_id, "post_id": fi.get("post_id"), "action": "save"})
        if action.quote_decision == "DRAFT" and action.quote_draft:
            counts["quote_drafts"] += 1
            quote_drafts.append({
                "engager_id":      engager_id,
                "quoted_post_id":  fi.get("post_id"),
                "body":            action.quote_draft,
                "voice_check":     action.voice_check_verdict,
                "lexical_audit":   action.lexical_audit,
                "genre":           action.quote_genre,
            })
        elif action.quote_decision == "PASS":
            counts["quote_pass"] += 1
        if action.voice_check_verdict == "off":
            counts["voice_off"] += 1
    return engager_id, {"ok": True, "counts": counts, "cheap_actions": cheap_actions,
                        "quote_drafts": quote_drafts}


# ── Orchestrator ──────────────────────────────────────────────────────────────

def run_parallel_sim_day(*, sim_date: str, n_personas: int | None,
                         stream_n: int, top_p: float, feed_top_n: int,
                         feed_consider_quote: bool, workers: int,
                         persona_ids_file: str | None = None):
    # Patch in main process too (for any sequential decide() calls)
    _patch_deepseek_in_process()

    from world_context import storage
    from world_context.sim import schema, feed as sim_feed, cascade
    from world_context.sim import eval as sim_eval
    from world_context.sim.run import _persist_post, _persona_handle, _persona_title
    from world_context.personas.generate import PERSONA_DIR

    schema.init_sim_schema()
    if persona_ids_file:
        ids = [l.strip() for l in Path(persona_ids_file).read_text().splitlines() if l.strip()]
        on_disk = {p.name for p in PERSONA_DIR.iterdir() if p.is_dir() and (p / "persona.md").exists()}
        persona_ids = [pid for pid in ids if pid in on_disk]
        print(f"Loaded {len(persona_ids)}/{len(ids)} persona IDs from {persona_ids_file}")
        # When the user supplies an explicit list, n_personas defaults to "all of them"
        if n_personas:
            persona_ids = persona_ids[:n_personas]
    else:
        persona_ids = sorted(p.name for p in PERSONA_DIR.iterdir()
                             if p.is_dir() and (p / "persona.md").exists())
        if n_personas:
            persona_ids = persona_ids[:n_personas]
    if not persona_ids:
        return {"blocked": "no personas — run Stage 2 first"}

    print(f"=== PARALLEL SIM DAY {sim_date} — {len(persona_ids)} personas, {workers} workers ===")

    # 1. Build streams (parallel)
    print(f"\n[1] Build outside-world streams (parallel, {workers} workers)…")
    t0 = time.time()
    stream_args = [(pid, sim_date, stream_n) for pid in persona_ids]
    n_stream_ok = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(_worker_build_stream, a) for a in stream_args]):
            pid, payload = fut.result()
            if payload["ok"]:
                n_stream_ok += 1
            else:
                print(f"   ✗ stream {pid}: {payload.get('error')}")
    print(f"   {n_stream_ok}/{len(persona_ids)} streams built in {time.time()-t0:.0f}s")

    # 2. Engagement decisions (parallel) — heaviest LLM step
    print(f"\n[2] Engagement decisions over streams (parallel, {workers} workers)…")
    t0 = time.time()
    eng_args = [(pid, sim_date, top_p) for pid in persona_ids]
    drafts_by_persona: dict[str, list[dict]] = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_worker_engagement, a) for a in eng_args]
        for fut in as_completed(futures):
            pid, payload = fut.result()
            if not payload["ok"]:
                print(f"   ✗ engagement {pid}: {payload.get('error')}")
                continue
            counts = payload["result"].get("counts", {})
            print(f"   {pid}: {counts} ({payload['wall_s']}s)")
            # Read DRAFTs from JSONL
            eng_path = Path(f"data/engagement/{sim_date}/{pid}.jsonl")
            if eng_path.exists():
                drafts = []
                for line in eng_path.read_text().splitlines():
                    if line.strip():
                        a = json.loads(line)
                        if a.get("post_decision") == "DRAFT" and a.get("post_draft"):
                            drafts.append(a)
                drafts_by_persona[pid] = drafts
    print(f"   step-2 wall: {time.time()-t0:.0f}s")

    # 3. Persist drafts (sequential, fast)
    print("\n[3] Persist drafts to platform_posts…")
    n_persisted = 0
    with storage.connect() as con:
        for pid, drafts in drafts_by_persona.items():
            for d in drafts:
                _persist_post(
                    con, persona_id=pid, sim_date=sim_date,
                    body=d["post_draft"], triggered_by_item_id=d.get("item_id", ""),
                    voice_check=d.get("voice_check_verdict"),
                    lexical_audit=d.get("lexical_audit"),
                )
                n_persisted += 1
        con.commit()
    print(f"   persisted {n_persisted} platform posts")

    # 4. Compose platform feeds (sequential — fast SQL)
    print("\n[4] Compose platform feeds…")
    t0 = time.time()
    feeds_by_persona: dict[str, list[dict]] = {}
    for pid in persona_ids:
        feeds_by_persona[pid] = sim_feed.compose_feed(pid, total_n=stream_n)
    print(f"   compose wall: {time.time()-t0:.0f}s")

    # Pre-compute OP meta map (handle, title) for all personas — passed to workers
    op_meta_map = {pid: (_persona_handle(pid), _persona_title(pid)) for pid in persona_ids}

    # 5. Cycle-2 engagement (parallel)
    print(f"\n[5] Cycle-2 engagement over feeds (parallel, {workers} workers, top-{feed_top_n} per persona)…")
    t0 = time.time()
    cycle2_counts = {"feed_items_seen": 0, "triage_relevant": 0, "upvote": 0,
                     "repost": 0, "save": 0, "quote_drafts": 0, "quote_pass": 0,
                     "voice_off": 0, "errors": 0}
    all_cheap_actions = []
    all_quote_drafts = []

    cycle2_args = [(eid, feeds_by_persona.get(eid, [])[:feed_top_n], sim_date,
                     feed_consider_quote, op_meta_map) for eid in persona_ids
                    if feeds_by_persona.get(eid)]

    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_worker_cycle2, a) for a in cycle2_args]
        for fut in as_completed(futures):
            eid, payload = fut.result()
            if not payload["ok"]:
                print(f"   ✗ cycle2 {eid}: {payload.get('error')}")
                cycle2_counts["errors"] += 1
                continue
            for k, v in payload["counts"].items():
                cycle2_counts[k] = cycle2_counts.get(k, 0) + v
            all_cheap_actions.extend(payload["cheap_actions"])
            all_quote_drafts.extend(payload["quote_drafts"])
    print(f"   cycle-2 wall: {time.time()-t0:.0f}s")
    print(f"   {cycle2_counts}")
    print(f"   recording {len(all_cheap_actions)} cheap actions + persisting {len(all_quote_drafts)} quote drafts…")

    if all_cheap_actions or all_quote_drafts:
        with storage.connect() as con:
            for c in all_cheap_actions:
                cascade.record_engagement(
                    con, persona_id=c["engager_id"], post_id=c["post_id"],
                    action=c["action"], sim_date=sim_date,
                )
            for q in all_quote_drafts:
                _persist_post(
                    con, persona_id=q["engager_id"], sim_date=sim_date,
                    body=q["body"], triggered_by_item_id="",
                    voice_check=q["voice_check"], lexical_audit=q["lexical_audit"],
                    item_type="quote", parent_post_id=q["quoted_post_id"],
                    post_genre=q["genre"],
                )
                cascade.record_engagement(
                    con, persona_id=q["engager_id"], post_id=q["quoted_post_id"],
                    action="quote", sim_date=sim_date,
                )
            con.commit()

    # 6. Refresh metrics
    print("\n[6] Refresh post metrics…")
    cascade.update_all_metrics()

    # 7. Eval
    print("\n[7] Platform eval…")
    eval_out = sim_eval.run_all(feeds_by_persona=feeds_by_persona, sim_date=sim_date)
    return {"sim_date": sim_date, "n_personas": len(persona_ids),
            "drafts_persisted": n_persisted,
            "cycle2": cycle2_counts, "eval": eval_out}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default=datetime.now(timezone.utc).strftime("%Y-%m-%d"))
    parser.add_argument("--n-personas", type=int, default=None,
                        help="Cap personas. Default: all from --persona-ids-file, else 10")
    parser.add_argument("--stream-n", type=int, default=100)
    parser.add_argument("--top-p", type=float, default=0.1)
    parser.add_argument("--feed-top-n", type=int, default=20)
    parser.add_argument("--no-feed-quote", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--persona-ids-file", default=None,
                        help="Optional file with one persona_id per line; takes precedence over --n-personas's alphabetical sort")
    args = parser.parse_args()

    # Apply default if no IDs file supplied
    n_personas = args.n_personas if args.n_personas is not None else (None if args.persona_ids_file else 10)
    print(f"=== parallel sim-day (deepseek-chat, {args.workers} workers) ===")
    print(f"  date: {args.date}")
    print(f"  personas cap: {n_personas if n_personas else 'all'}")
    print(f"  stream items per persona: {args.stream_n}")
    print(f"  top_p (friction): {args.top_p}")
    print()

    t0 = time.time()
    out = run_parallel_sim_day(
        sim_date=args.date, n_personas=n_personas,
        stream_n=args.stream_n, top_p=args.top_p,
        feed_top_n=args.feed_top_n,
        feed_consider_quote=not args.no_feed_quote,
        workers=args.workers,
        persona_ids_file=args.persona_ids_file,
    )
    t = time.time() - t0
    print(f"\n=== sim_day complete in {t/60:.1f} min ===")
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
