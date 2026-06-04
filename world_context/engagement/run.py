"""
Stage 4 orchestrator — for one persona on one date, run the decision flow over their
stream and produce {actions, drafts}.

Output: data/engagement/<date>/<persona_id>.jsonl, one row per item with the action.

Run: python -m world_context.engagement.run --persona p001 --date 2026-04-25
"""

from __future__ import annotations

import argparse
import json
import os
import random
from datetime import datetime, timezone
from pathlib import Path

from ..personas.generate import PERSONA_DIR, extract_life_world, life_signal_density
from ..personas import archetypes as persona_archetypes
from ..personas import follow_graph as _follow_graph
from ..personas import engagement_fingerprint as _eng_fp
from ..personas import genre_voice as _genre_voice
from ..discovery import timeline_cloud as _timeline_cloud
from ..streams.build import STREAM_DIR
from . import decisions, calibrate


ENGAGEMENT_DIR = Path(os.environ.get("ENGAGEMENT_DIR", "data/engagement"))


TARGET_MEDIUM_PLATFORM = "twitter"  # the platform whose voice samples are the medium anchor


def _load_persona_bundle(persona_id: str, sim_date: str | None = None) -> dict:
    pdir = PERSONA_DIR / persona_id
    persona_md = (pdir / "persona.md").read_text() if (pdir / "persona.md").exists() else ""
    samples_path = pdir / "samples.jsonl"

    # Split samples by source platform so the friction prompt + voice check can
    # condition on target-medium voice (Twitter samples) separately from elsewhere
    # voice (HN, Reddit, Substack, etc.).
    target_medium_samples: list[str] = []
    elsewhere_samples: list[str] = []
    if samples_path.exists():
        for line in samples_path.read_text().splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            text = (d.get("body") or d.get("title") or "").strip()
            if len(text) <= 30:
                continue
            plat = d.get("platform")
            if not plat:
                sid = d.get("source_id", "")
                plat = sid.split(":", 1)[0] if ":" in sid else sid
            if plat == TARGET_MEDIUM_PLATFORM:
                target_medium_samples.append(text)
            else:
                elsewhere_samples.append(text)

    rates_path = pdir / "engagement_rates.json"
    rates = json.loads(rates_path.read_text()) if rates_path.exists() else calibrate.DEFAULT_RATES
    # Try to extract a 2-5 word title from persona.md's first heading
    title = "an online persona"
    for line in persona_md.splitlines():
        if line.startswith("# Persona"):
            title = line.replace("# Persona", "").lstrip(" —").strip() or title
            break

    # Archetype: routes friction prompts, biases genre distribution, and feeds
    # follower-tier engagement calibration. Falls back to 'generalist' silently
    # if archetype.json is missing — the system works without it but produces
    # less differentiated output.
    archetype_record = persona_archetypes.load(persona_id) or {}
    archetype_id = archetype_record.get("archetype") or persona_archetypes.DEFAULT_ARCHETYPE_ID
    follower_tier = archetype_record.get("follower_tier") or persona_archetypes.follower_tier_for(
        archetype_record.get("audience_size")
    )

    # Life-world: parsed once from persona.md and cached on the bundle. Used
    # downstream by friction.py to inject the LIFE-WORLD block for experience-
    # genre drafts, and by decisions.py to gate which genres can fire for this
    # persona (life_signal_density=low → experience family is dropped).
    life_world_block_text = extract_life_world(persona_md)
    life_density = life_signal_density(persona_md)

    # Timeline cloud: optional per-persona snapshot of recent posts from
    # accounts they RT/reply-to/follow. Refreshed daily by the discovery
    # pipeline. Empty when sim_date is None or the cloud file is missing.
    follow_graph_record = _follow_graph.load(persona_id) or {}
    cloud_items: list[dict] = []
    if sim_date:
        cloud_items = _timeline_cloud.load(persona_id, sim_date)

    return {
        "persona_id": persona_id,
        "persona_md": persona_md,
        "title": title,
        # New medium-split fields:
        "target_medium_samples": target_medium_samples,
        "elsewhere_samples": elsewhere_samples,
        # Backwards-compat flat list for any caller that still expects it:
        "style_samples": target_medium_samples + elsewhere_samples,
        "rates": rates,
        # Archetype + follower tier (item #1 of the realism overhaul)
        "archetype_id": archetype_id,
        "follower_tier": follower_tier,
        "audience_size": archetype_record.get("audience_size"),
        # Life-world (2026-05-11 realism overhaul)
        "life_world_block": life_world_block_text,
        "life_signal_density": life_density,
        # Timeline cloud (2026-05-12 ambient-grounding feature) — recent
        # posts from accounts the persona RTs/replies-to/follows. Used by
        # decide_ambient to ground the AMBIENT PASS in feed-aware context
        # instead of pure life-world. Empty list when no cloud file.
        "timeline_cloud": cloud_items,
        "follow_graph": follow_graph_record,
        # Engagement-style fingerprint (2026-05-12 engagement redesign) —
        # how this persona behaves on real Twitter (RT rate / reply rate /
        # avg lengths / most-engaged-with accounts). Used by
        # decide_on_platform_post to make engagement decisions in-character
        # against fellow-persona posts, and by reply_router to bias submode
        # selection toward the persona's documented reply length / register.
        "engagement_fingerprint": _eng_fp.load(persona_id) or {},
        # Per-genre voice samples (2026-05-12 v4) — the persona's own
        # prior posts bucketed by simulator genre. Used by friction.py
        # to inject "YOUR PRIOR <GENRE> POSTS" so the model matches the
        # persona's link-share / clip-share / chart-share tone instead
        # of falling back to the generic genre template.
        "genre_voice": _genre_voice.load(persona_id) or {},
    }


def run_for_persona(persona_id: str, date: str, *,
                    consider_post_top_p: float = 0.2,
                    item_limit: int | None = None,
                    ambient_draws: int = 2) -> dict:
    """Process the persona's stream for the given date.

    `consider_post_top_p`: only run the (expensive) post-friction prompt on items in
    the top-p fraction by stream score, since most items would be PASSed anyway.

    `ambient_draws`: number of experience-genre AMBIENT posts to attempt for
    this persona (no stream-item trigger). Real Twitter has ~5-15% ambient
    posts; with 1-3 draws/day and friction passing ~30-50%, this matches
    the empirical rate. Low-life-signal personas skip ambient generation
    automatically inside decide_ambient().
    """
    bundle = _load_persona_bundle(persona_id, sim_date=date)
    stream_path = STREAM_DIR / date / f"{persona_id}.jsonl"
    if not stream_path.exists():
        return {"persona_id": persona_id, "blocked": f"no stream at {stream_path}"}
    items = [json.loads(l) for l in stream_path.read_text().splitlines() if l.strip()]
    if item_limit:
        items = items[:item_limit]

    # Sort by score (descending) and mark top-p for post consideration
    items.sort(key=lambda x: x.get("score", 0), reverse=True)
    top_p_count = max(1, int(len(items) * consider_post_top_p))

    out_dir = ENGAGEMENT_DIR / date
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{persona_id}.jsonl"

    counts = {"total": len(items), "relevant": 0, "upvote": 0, "repost": 0,
              "save": 0, "reply": 0, "post_draft": 0, "post_pass": 0,
              "voice_check_off": 0, "lexical_fail": 0, "errors": 0,
              "ambient_attempted": 0, "ambient_draft": 0, "ambient_pass": 0}

    with out_path.open("w") as fh:
        for i, item in enumerate(items):
            consider_post = i < top_p_count
            try:
                action = decisions.decide(item, bundle, consider_post=consider_post)
            except Exception as e:
                counts["errors"] += 1
                continue
            if action.triage_relevant:
                counts["relevant"] += 1
            if action.upvote: counts["upvote"] += 1
            if action.repost: counts["repost"] += 1
            if action.save: counts["save"] += 1
            if action.reply_draft: counts["reply"] += 1
            if action.post_decision == "DRAFT" and action.post_draft:
                counts["post_draft"] += 1
            elif action.post_decision == "PASS":
                counts["post_pass"] += 1
            if action.voice_check_verdict == "off":
                counts["voice_check_off"] += 1
            if action.lexical_audit and not action.lexical_audit.get("passed", True):
                counts["lexical_fail"] += 1
            fh.write(json.dumps(action.__dict__, default=str) + "\n")

        # Ambient pass — experience genres firing without a stream trigger.
        # Runs after reactive items so it doesn't compete with the trigger-
        # saturation guard. Low-life-signal personas no-op inside decide_ambient.
        if ambient_draws > 0:
            try:
                ambient_actions = decisions.decide_ambient(
                    bundle, sim_date=date, n=ambient_draws,
                )
                for action in ambient_actions:
                    counts["ambient_attempted"] += 1
                    if action.post_decision == "DRAFT" and action.post_draft:
                        counts["ambient_draft"] += 1
                        counts["post_draft"] += 1
                    elif action.post_decision == "PASS":
                        counts["ambient_pass"] += 1
                        counts["post_pass"] += 1
                    fh.write(json.dumps(action.__dict__, default=str) + "\n")
            except Exception as e:
                counts["errors"] += 1

    return {"persona_id": persona_id, "date": date, "counts": counts, "path": str(out_path)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--persona", required=True)
    parser.add_argument("--date", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--top-p", type=float, default=0.2,
                        help="Fraction of stream items to consider for top-level post (most expensive step)")
    parser.add_argument("--ambient", type=int, default=2,
                        help="Number of ambient (no-trigger) experience-genre draws to attempt per persona-day")
    args = parser.parse_args()
    date = args.date or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    out = run_for_persona(args.persona, date, consider_post_top_p=args.top_p,
                          item_limit=args.limit, ambient_draws=args.ambient)
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
