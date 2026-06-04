"""
Resume sim_day from step [4] (compose feeds + cycle-2 engagement) using the
engagement-decision JSONLs already written to data/engagement/<date>/.

Used after the sim_day crashed in step 4 (DuckDB feed.py bug, now fixed) —
re-running steps [1-3] would duplicate cost on already-completed engagement work.
"""
from __future__ import annotations

import argparse
import functools
import json
import time
from pathlib import Path

# Same monkey-patch as run_sim_day_new.py — must happen before importing sim.run.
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

import importlib
import world_context.sim.run as sim_run
importlib.reload(sim_run)

from world_context import storage
from world_context.engagement.run import _load_persona_bundle
from world_context.sim import (
    feed, cascade, eval as sim_eval, follow_graph,
)
from world_context.sim.run import _persist_post, _persona_handle, _persona_title


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="2026-04-25")
    parser.add_argument("--feed-top-n", type=int, default=10)
    args = parser.parse_args()

    sim_date = args.date
    eng_dir = Path(f"data/engagement/{sim_date}")

    # Persona set = those with engagement files NEWER than the run_sim_day_new.py
    # script itself. That script is the post-fix runner; only files written
    # after it was created can be from the new pipeline.
    runner_path = Path("scripts/run_sim_day_new.py")
    cutoff = runner_path.stat().st_mtime if runner_path.exists() else 0
    persona_ids = sorted(
        p.stem for p in eng_dir.glob("*.jsonl") if p.stat().st_mtime >= cutoff
    )
    print(f"=== resume_sim_day {sim_date} ({len(persona_ids)} personas) ===")
    print(f"  feed_top_n: {args.feed_top_n}\n")

    # Persist all drafts from engagement output. _persist_post uses an upsert
    # keyed on hash(persona_id, sim_date, item_type, trigger_item_id) so this
    # is idempotent — re-running is safe and only adds new drafts.
    print(f"\n[3-resume] Persisting drafts from engagement output...")
    with storage.connect() as con:
        n_existing = con.execute(
            "SELECT COUNT(*) FROM platform_posts WHERE sim_date = ?", [sim_date],
        ).fetchone()[0]
        n_attempted = 0
        for pid in persona_ids:
            eng_path = eng_dir / f"{pid}.jsonl"
            if not eng_path.exists():
                continue
            for line in eng_path.read_text().splitlines():
                if not line.strip():
                    continue
                a = json.loads(line)
                if a.get("post_decision") == "DRAFT" and a.get("post_draft"):
                    _persist_post(
                        con, persona_id=pid, sim_date=sim_date,
                        body=a["post_draft"],
                        triggered_by_item_id=a.get("item_id", ""),
                        voice_check=a.get("voice_check_verdict"),
                        lexical_audit=a.get("lexical_audit"),
                    )
                    n_attempted += 1
        con.commit()
        n_after = con.execute(
            "SELECT COUNT(*) FROM platform_posts WHERE sim_date = ?", [sim_date],
        ).fetchone()[0]
    print(f"  attempted upserts: {n_attempted} | platform_posts before/after: {n_existing}/{n_after}")

    # [4] Compose feeds
    print("\n[4] Compose platform feeds…")
    feeds_by_persona = {}
    for pid in persona_ids:
        try:
            feeds_by_persona[pid] = feed.compose_feed(pid, total_n=50)
        except Exception as e:
            print(f"   ✗ feed {pid}: {e!r}")
    print(f"   composed feeds for {len(feeds_by_persona)} personas")

    # [5] Cycle-2 engagement
    print(f"\n[5] Cycle-2 engagement (top-{args.feed_top_n} per persona)…")
    cycle2_counts = {
        "feed_items_seen": 0, "triage_relevant": 0, "upvote": 0, "repost": 0,
        "save": 0, "quote_drafts": 0, "quote_pass": 0, "voice_off": 0, "errors": 0,
    }
    quote_drafts = []
    cheap_actions = []
    op_handle_cache = {}
    op_title_cache = {}

    def _op_meta(pid):
        if pid not in op_handle_cache:
            op_handle_cache[pid] = _persona_handle(pid)
            op_title_cache[pid] = _persona_title(pid)
        return op_handle_cache[pid], op_title_cache[pid]

    for engager_id in persona_ids:
        feed_items = feeds_by_persona.get(engager_id, [])[:args.feed_top_n]
        if not feed_items:
            continue
        try:
            engager_bundle = _load_persona_bundle(engager_id)
        except Exception as e:
            cycle2_counts["errors"] += 1
            continue
        engager_persona = {
            "persona_id": engager_id,
            "persona_md": engager_bundle["persona_md"],
            "persona_blurb": engager_bundle["persona_md"][:1500],
            "title": engager_bundle["title"],
            "target_medium_samples": engager_bundle["target_medium_samples"],
            "elsewhere_samples": engager_bundle["elsewhere_samples"],
        }
        for fi in feed_items:
            cycle2_counts["feed_items_seen"] += 1
            op_id = fi.get("persona_id")
            if not op_id or op_id == engager_id:
                continue
            op_handle, op_title = _op_meta(op_id)
            post_for_decide = {
                "post_id": fi.get("post_id"), "persona_id": op_id,
                "persona_handle": op_handle, "persona_title": op_title,
                "body": fi.get("body"), "item_type": "post",
                "triggered_by_item_id": fi.get("triggered_by_item_id"),
            }
            try:
                action = decisions.decide_on_platform_post(post_for_decide, engager_persona)
            except Exception as e:
                cycle2_counts["errors"] += 1
                continue
            if action.triage_relevant: cycle2_counts["triage_relevant"] += 1
            if action.upvote:
                cycle2_counts["upvote"] += 1
                cheap_actions.append({"engager_id": engager_id, "post_id": fi["post_id"], "action": "upvote"})
            if action.repost:
                cycle2_counts["repost"] += 1
                cheap_actions.append({"engager_id": engager_id, "post_id": fi["post_id"], "action": "repost"})
            if action.save:
                cycle2_counts["save"] += 1
                cheap_actions.append({"engager_id": engager_id, "post_id": fi["post_id"], "action": "save"})
            if action.quote_decision == "DRAFT" and action.quote_draft:
                cycle2_counts["quote_drafts"] += 1
                quote_drafts.append({
                    "engager_id": engager_id, "quoted_post_id": fi["post_id"],
                    "body": action.quote_draft, "voice_check": action.voice_check_verdict,
                    "lexical_audit": action.lexical_audit, "genre": action.quote_genre,
                })
            elif action.quote_decision == "PASS":
                cycle2_counts["quote_pass"] += 1
            if action.voice_check_verdict == "off":
                cycle2_counts["voice_off"] += 1

    print(f"  cycle2 summary: {cycle2_counts}")

    print(f"\n  recording {len(cheap_actions)} actions + {len(quote_drafts)} quotes…")
    with storage.connect() as con:
        for c in cheap_actions:
            cascade.record_engagement(
                con, persona_id=c["engager_id"], post_id=c["post_id"],
                action=c["action"], sim_date=sim_date,
            )
        for q in quote_drafts:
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

    print("\n[6] Refresh post metrics…")
    try:
        cascade.update_all_metrics()
    except Exception as e:
        # cascade.update_all_metrics has a known pre-existing connection issue
        # when run after a fresh write. Non-fatal — metrics are cosmetic for
        # the cascade_score field; the actual engagement_log is already in DB.
        print(f"   (metrics-refresh skipped: {e!r})")

    print("\n[7] Eval…")
    eval_out = sim_eval.run_all(feeds_by_persona=feeds_by_persona, sim_date=sim_date)
    print(json.dumps({"sim_date": sim_date, "cycle2": cycle2_counts, "eval": eval_out},
                     indent=2, default=str))


if __name__ == "__main__":
    main()
