"""
Stage 5 orchestrator — runs one sim-day end-to-end.

Pipeline:
  1. Build streams for every persona (Stage 3) — outside-world consumption
  2. For each persona: run engagement decisions over their stream (Stage 4) → maybe-post
  3. Persist drafts that passed friction + voice-check + lexical-audit into platform_posts
  4. Build a follow graph (one-time bootstrap on first run; refreshed weekly)
  5. Compose the platform feed for each persona (Stage 5.2)
  6. Run engagement decisions over the platform feed (cycle 2)
  7. Update post metrics from engagement_log
  8. Run platform-level eval

Cost note: this is the most expensive part of the system — 100s of LLM calls per
persona-day. We default to a small persona set + small stream + low top_p when running.

Run: python -m world_context.sim.run [--date YYYY-MM-DD] [--n-personas N] [--top-p 0.1]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from .. import config, storage
from ..personas.generate import PERSONA_DIR
from ..streams.run import build_stream as _stream_build  # avoid arg name collision
from ..streams.build import build_stream
from ..engagement.run import run_for_persona as engagement_run, _load_persona_bundle
from ..engagement.decisions import decide_on_platform_post
from . import schema, follow_graph, feed, cascade, eval as sim_eval


def _persona_handle(persona_id: str) -> str:
    """Return a friendly target-medium handle for a persona — used to label the
    OP in cycle-2 prompts. For single-author personas this is recognizable
    (e.g. 'bcherny'); for multi-author clusters we just take the first known
    handle. Falls back to persona_id."""
    pdir = PERSONA_DIR / persona_id
    f = pdir / "members.json"
    if not f.exists():
        return persona_id
    try:
        members = json.loads(f.read_text())
    except Exception:
        return persona_id
    if not isinstance(members, list):
        return persona_id
    for m in members:
        kh = (m or {}).get("known_handles") or {}
        if isinstance(kh, dict):
            for plat in ("twitter", "hn", "reddit", "substack", "bluesky"):
                if kh.get(plat):
                    return kh[plat]
        if (m or {}).get("handle"):
            return m["handle"]
    return persona_id


def _persona_title(persona_id: str) -> str:
    pdir = PERSONA_DIR / persona_id
    f = pdir / "persona.md"
    if not f.exists():
        return persona_id
    for line in f.read_text().splitlines():
        if line.startswith("# Persona"):
            return line.replace("# Persona", "").lstrip(" —").strip() or persona_id
    return persona_id


def _persist_post(con, *, persona_id: str, sim_date: str, body: str,
                  triggered_by_item_id: str, voice_check: str | None,
                  lexical_audit: dict | None,
                  item_type: str = "post",
                  parent_post_id: str | None = None,
                  post_genre: str | None = None) -> str:
    """Insert a platform_post. Supports originating posts and derivative quotes
    (item_type='quote' with parent_post_id linking the quoted post)."""
    seed = triggered_by_item_id or parent_post_id or body[:80]
    post_id = hashlib.sha1(
        f"{persona_id}::{sim_date}::{item_type}::{seed}".encode()
    ).hexdigest()[:24]
    metrics = json.dumps({
        "upvotes": 0, "replies": 0, "reposts": 0, "quotes": 0, "saves": 0,
        "cascade_score": 0.0,
    })
    con.execute(
        """INSERT INTO platform_posts(post_id, persona_id, sim_date, item_type, body,
                                       triggered_by_item_id, parent_post_id,
                                       voice_check, lexical_audit, metrics)
           VALUES (?,?,?,?,?,?,?,?,?,?)
           ON CONFLICT(post_id) DO UPDATE SET body = excluded.body""",
        [post_id, persona_id, sim_date, item_type, body, triggered_by_item_id,
         parent_post_id, voice_check, json.dumps(lexical_audit or {}), metrics],
    )
    return post_id


def run_sim_day(*, sim_date: str, n_personas: int | None = None,
                stream_n: int = 100, top_p: float = 0.1,
                bootstrap_follow_graph: bool = False,
                feed_top_n: int = 20,
                feed_consider_quote: bool = True) -> dict:
    schema.init_sim_schema()
    persona_ids = sorted(p.name for p in PERSONA_DIR.iterdir() if p.is_dir() and (p / "persona.md").exists())
    if n_personas:
        persona_ids = persona_ids[:n_personas]
    if not persona_ids:
        return {"blocked": "no personas — run Stage 2 first"}

    print(f"=== SIM DAY {sim_date} — {len(persona_ids)} personas ===")

    if bootstrap_follow_graph:
        print("\n[0] Bootstrap follow graph…")
        follow_graph.build_follow_graph()

    # 1. Build streams
    print("\n[1] Build outside-world streams…")
    sim_dt = datetime.fromisoformat(sim_date).replace(tzinfo=timezone.utc)
    with storage.connect(read_only=True) as con:
        for pid in persona_ids:
            try:
                build_stream(con, pid, sim_date=sim_dt, n=stream_n)
            except Exception as e:
                print(f"   ✗ stream {pid}: {e!r}")

    # 2. Engagement decisions over outside streams + persist any post drafts
    print("\n[2] Engagement decisions over streams…")
    drafts_by_persona: dict[str, list[dict]] = {}
    for pid in persona_ids:
        try:
            res = engagement_run(pid, sim_date, consider_post_top_p=top_p)
            print(f"   {pid}: {res.get('counts', {})}")
            # Read back the engagement output to find DRAFTs
            eng_path = Path(f"data/engagement/{sim_date}/{pid}.jsonl")
            if eng_path.exists():
                drafts = []
                for line in eng_path.read_text().splitlines():
                    if not line.strip():
                        continue
                    a = json.loads(line)
                    if a.get("post_decision") == "DRAFT" and a.get("post_draft"):
                        drafts.append(a)
                drafts_by_persona[pid] = drafts
        except Exception as e:
            print(f"   ✗ engagement {pid}: {e!r}")

    # 3. Persist drafts as platform_posts
    print("\n[3] Persist drafts to platform_posts…")
    n_persisted = 0
    with storage.connect() as con:
        for pid, drafts in drafts_by_persona.items():
            for d in drafts:
                _persist_post(
                    con, persona_id=pid, sim_date=sim_date,
                    body=d["post_draft"],
                    triggered_by_item_id=d.get("item_id", ""),
                    voice_check=d.get("voice_check_verdict"),
                    lexical_audit=d.get("lexical_audit"),
                )
                n_persisted += 1
        con.commit()
    print(f"   persisted {n_persisted} platform posts")

    # 4. Compose platform feed for each persona
    print("\n[4] Compose platform feeds…")
    feeds_by_persona: dict[str, list[dict]] = {}
    for pid in persona_ids:
        feeds_by_persona[pid] = feed.compose_feed(pid, total_n=stream_n)

    # 5. Run engagement over platform feed (cycle 2) — record into engagement_log
    #    and persist any quote-with-framing drafts as new platform_posts.
    print(f"\n[5] Cycle-2 engagement over platform feeds (top-{feed_top_n} per persona)…")
    cycle2_counts = {
        "feed_items_seen":   0,
        "triage_relevant":   0,
        "upvote":            0,
        "repost":            0,
        "save":              0,
        "quote_drafts":      0,
        "quote_pass":        0,
        "voice_off":         0,
        "errors":            0,
    }
    quote_drafts: list[dict] = []  # buffered, persisted at end
    cheap_actions: list[dict] = []  # {engager_id, post_id, action} — buffered at end

    # Cache OP metadata so we don't re-read members.json per item
    op_handle_cache: dict[str, str] = {}
    op_title_cache: dict[str, str] = {}

    def _op_meta(pid: str) -> tuple[str, str]:
        if pid not in op_handle_cache:
            op_handle_cache[pid] = _persona_handle(pid)
            op_title_cache[pid] = _persona_title(pid)
        return op_handle_cache[pid], op_title_cache[pid]

    for engager_id in persona_ids:
        feed_items = feeds_by_persona.get(engager_id, [])[:feed_top_n]
        if not feed_items:
            continue
        try:
            engager_bundle = _load_persona_bundle(engager_id)
        except Exception as e:
            cycle2_counts["errors"] += 1
            print(f"   ✗ load engager {engager_id}: {e!r}")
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
                continue  # don't engage with your own posts
            op_handle, op_title = _op_meta(op_id)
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
                action = decide_on_platform_post(
                    post_for_decide, engager_persona,
                    consider_quote=feed_consider_quote,
                )
            except Exception as e:
                cycle2_counts["errors"] += 1
                continue

            if action.triage_relevant: cycle2_counts["triage_relevant"] += 1
            if action.upvote:
                cycle2_counts["upvote"] += 1
                cheap_actions.append({"engager_id": engager_id, "post_id": fi.get("post_id"), "action": "upvote"})
            if action.repost:
                cycle2_counts["repost"] += 1
                cheap_actions.append({"engager_id": engager_id, "post_id": fi.get("post_id"), "action": "repost"})
            if action.save:
                cycle2_counts["save"] += 1
                cheap_actions.append({"engager_id": engager_id, "post_id": fi.get("post_id"), "action": "save"})

            if action.quote_decision == "DRAFT" and action.quote_draft:
                cycle2_counts["quote_drafts"] += 1
                quote_drafts.append({
                    "engager_id":      engager_id,
                    "quoted_post_id":  fi.get("post_id"),
                    "body":            action.quote_draft,
                    "voice_check":     action.voice_check_verdict,
                    "lexical_audit":   action.lexical_audit,
                    "genre":           action.quote_genre,
                })
            elif action.quote_decision == "PASS":
                cycle2_counts["quote_pass"] += 1
            if action.voice_check_verdict == "off":
                cycle2_counts["voice_off"] += 1

            # Cheap engagement actions go straight into engagement_log; we batch
            # the writes into a single connection at end-of-loop to avoid lock thrash.

    # Batch-write cheap engagements + quote drafts under a single write connection.
    print(f"   feed-engagement summary: {cycle2_counts}")
    if cycle2_counts["feed_items_seen"]:
        print(f"   recording {len(cheap_actions)} cheap actions + persisting {len(quote_drafts)} quote drafts…")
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

    # 6. Refresh post metrics
    print("\n[6] Refresh post metrics…")
    cascade.update_all_metrics()

    # 7. Eval
    print("\n[7] Platform eval…")
    eval_out = sim_eval.run_all(feeds_by_persona=feeds_by_persona, sim_date=sim_date)
    return {"sim_date": sim_date, "n_personas": len(persona_ids),
            "drafts_persisted": n_persisted,
            "cycle2": cycle2_counts,
            "eval": eval_out}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default=None)
    parser.add_argument("--n-personas", type=int, default=None)
    parser.add_argument("--stream-n", type=int, default=100)
    parser.add_argument("--top-p", type=float, default=0.1)
    parser.add_argument("--bootstrap-follow-graph", action="store_true")
    parser.add_argument("--feed-top-n", type=int, default=20,
                        help="Per-persona cap on feed items processed in cycle 2")
    parser.add_argument("--no-feed-quote", action="store_true",
                        help="Disable quote-with-framing in cycle 2 (cheap actions only)")
    args = parser.parse_args()
    sim_date = args.date or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    out = run_sim_day(sim_date=sim_date, n_personas=args.n_personas,
                      stream_n=args.stream_n, top_p=args.top_p,
                      bootstrap_follow_graph=args.bootstrap_follow_graph,
                      feed_top_n=args.feed_top_n,
                      feed_consider_quote=not args.no_feed_quote)
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
