"""
Stage 4.1 — Per-item 4-step decision flow (master plan §7.1).

For each item in a persona's stream:

  1. Triage          (cheap)   — is this even relevant to me? ~85% end here.
  2. Engagement     (cheap)    — would I upvote / repost / save?
  3. Reply          (cheap+)   — would I reply? Default no.
  4. Post           (top-tier) — would I post a top-level item? friction prompt.

Decisions 2/3/4 fire independently — an item can produce {0, 1, or several} of
{upvote, reply, post}. The output is a list of EngagementAction per item.

Calibration: each persona has empirical engagement rates. We use the cheap-model
output as a probability and threshold against the persona's own rate to keep volumes
realistic.
"""

from __future__ import annotations

import json
import os
import random
import re
from dataclasses import dataclass, field
from typing import Any

from .. import config, sources_linkability
from ..sim import (voice_corpus, platform_identity as pid, translation_anchors,
                    genres, stance_memory, fact_pool, today_events,
                    cluster_context as cluster_context_mod,
                    named_cast as named_cast_mod)
from ..personas import archetypes as persona_archetypes
from .friction import (
    run_friction_prompt, run_quote_friction, run_voice_check, lexical_audit,
    _frame_for_genre,
)


# In-process cache: persona_id → PersonaGenreDistribution. Computing the
# distribution requires either classifier calls (≤30 LLM calls per twitter-
# anchor persona) or a single inference call (per HN-only persona). Either way
# we don't want to redo it per item.
_genre_dist_cache: dict[str, genres.PersonaGenreDistribution] = {}


# ── Trigger saturation guard (post-run fix #3) ────────────────────────────────
#
# The 100-persona run produced 11 different drafts on the SAME prediction-
# markets item (19% of all posts on one topic). The CONTEXT BUNDLE was
# supposed to detect "this is one of many recent items saying the same
# thing" and PASS — but each persona sees only their own stream slice and
# can't know that 10 other personas in this run are about to write a take
# on the same trigger.
#
# This counter coordinates across personas: after MAX_DRAFTS_PER_ITEM
# personas have produced a top-level draft on an item, subsequent personas
# auto-PASS the post step on that item (engagement step still runs).
#
# Single-process thread-safe. Multi-process runs would need shared state.
import threading
_ITEM_DRAFT_LOCK = threading.Lock()
_ITEM_DRAFT_COUNTS: dict[str, int] = {}
MAX_DRAFTS_PER_ITEM = 3


def _can_post_on_item(item_id: str) -> tuple[bool, int]:
    """Return (allowed, current_count). Allowed = current < MAX_DRAFTS_PER_ITEM."""
    if not item_id:
        return True, 0
    with _ITEM_DRAFT_LOCK:
        n = _ITEM_DRAFT_COUNTS.get(item_id, 0)
    return n < MAX_DRAFTS_PER_ITEM, n


def _record_draft_on_item(item_id: str) -> None:
    if not item_id:
        return
    with _ITEM_DRAFT_LOCK:
        _ITEM_DRAFT_COUNTS[item_id] = _ITEM_DRAFT_COUNTS.get(item_id, 0) + 1


def reset_item_draft_counts() -> None:
    """Clear the per-item draft counter — call between runs / dates."""
    with _ITEM_DRAFT_LOCK:
        _ITEM_DRAFT_COUNTS.clear()


# ── Per-persona QT cap + per-parent QT saturation ─────────────────────────────
#
# Realism fix (item #5 of QT overhaul, 2026-05-09): the prior tier-aware QT
# attempt rate fires per-item independently, so a persona could end up QT'ing
# 5 things in one day. Real macro accounts QT ~1-3/day; sub_1k accounts ~0.
# Also: real Twitter QT distribution is *much* more varied per-parent — when
# we observed 8 of 33 QTs in run_50_v5 all hitting the same parent post with
# variants of the same observation, that's an ARTIFACT of every persona
# having independent dice. In real life, by the time the 4th person sees a
# parent, it already has 30 QTs and the marginal value of another is low.
#
# Both counters are process-local; multi-process runs would need shared state.
_QT_LOCK = threading.Lock()
_PERSONA_QT_COUNTS: dict[str, int] = {}      # persona_id → drafted QT count
_PARENT_QT_COUNTS: dict[str, int] = {}        # post_id   → drafted QT count
_PARENT_REPLY_COUNTS: dict[str, int] = {}     # post_id   → drafted reply count

# Per-persona daily QT cap by follower tier. Calibrated against real macro
# account behaviour (1-3 QTs/day).
_PERSONA_QT_CAP_BY_TIER = {
    "sub_1k": 1,
    "micro":  2,
    "mid":    2,
    "macro":  3,
    "mega":   4,
}


def _persona_qt_cap_reached(persona_id: str, tier: str) -> tuple[bool, int]:
    if not persona_id:
        return False, 0
    cap = _PERSONA_QT_CAP_BY_TIER.get(tier, 2)
    with _QT_LOCK:
        n = _PERSONA_QT_COUNTS.get(persona_id, 0)
    return n >= cap, n


def _parent_qt_saturation(post_id: str) -> int:
    """Return prior QT count on this parent post (this process / run)."""
    if not post_id:
        return 0
    with _QT_LOCK:
        return _PARENT_QT_COUNTS.get(post_id, 0)


def _parent_reply_saturation(post_id: str) -> int:
    """Return prior reply count on this parent post (this process / run).

    Used to mirror QT saturation on the reply path: when a parent has
    accumulated several replies in this run, the cheap model is much
    likelier to converge on the same observation as previous personas
    (we observed 3 personas drafting near-identical lines on @AmenZwa
    in iter5). Saturating the attempt rate is a soft fix — most
    convergent drafts come from the most-replied parents, so capping
    those naturally reduces dup output without hard-blocking the long
    tail of less-popular parents.
    """
    if not post_id:
        return 0
    with _QT_LOCK:
        return _PARENT_REPLY_COUNTS.get(post_id, 0)


def _conversation_reply_saturation(conversation_id: str) -> int:
    """Return prior reply count for the WHOLE conversation (sum across all
    depths in this run). Used by the dual-effect saturation logic at depth
    2+: a thread with many replies attracts MORE attention to its hot
    sub-threads (pile-on bonus on the surfaced reply) but reduces overall
    fresh-engagement appetite (per-conversation cap). See callsite in
    decide_on_platform_post.
    """
    if not conversation_id:
        return 0
    with _QT_LOCK:
        # Sum across all parents in this conversation. We track per-parent
        # counts in _PARENT_REPLY_COUNTS; the conversation total is a sum
        # of replies whose parent is anywhere in the chain. Approximated
        # here by reading the DB once (called rarely, per-feed-item).
        try:
            from .. import storage
            with storage.connect(read_only=True) as con:
                n = con.execute(
                    "SELECT COUNT(*) FROM platform_posts "
                    "WHERE conversation_id = ? AND item_type = 'reply'",
                    [conversation_id],
                ).fetchone()[0]
            return int(n or 0)
        except Exception:
            return 0


def _record_qt_drafted(persona_id: str, post_id: str) -> None:
    if not persona_id and not post_id:
        return
    with _QT_LOCK:
        if persona_id:
            _PERSONA_QT_COUNTS[persona_id] = _PERSONA_QT_COUNTS.get(persona_id, 0) + 1
        if post_id:
            _PARENT_QT_COUNTS[post_id] = _PARENT_QT_COUNTS.get(post_id, 0) + 1


def _record_reply_drafted(post_id: str) -> None:
    if not post_id:
        return
    with _QT_LOCK:
        _PARENT_REPLY_COUNTS[post_id] = _PARENT_REPLY_COUNTS.get(post_id, 0) + 1


def _load_ancestor_chain(post: dict, max_chain: int = 4) -> list[dict]:
    """Walk parent_post_id back to depth-0 (or up to `max_chain` ancestors).

    Returns the chain from ROOT → IMMEDIATE PARENT of `post`. Each entry is
    {post_id, persona_id, body, depth, author_handle}. Used by Stage 3 to
    render the THREAD CONTEXT block in the reply prompt so the model sees
    the conversational lineage, not just the immediate parent.

    Note: `post` itself (the item the persona is replying TO) is NOT in
    the returned chain — the user message renders it separately as the
    PARENT POST. The chain shows what came BEFORE the parent.
    """
    parent_id = post.get("parent_post_id")
    if not parent_id:
        return []
    chain: list[dict] = []
    seen = set()
    cur = parent_id
    from .. import storage
    from ..sim import follow_graph as _fg
    with storage.connect(read_only=True) as con:
        while cur and len(chain) < max_chain and cur not in seen:
            seen.add(cur)
            row = con.execute(
                "SELECT post_id, persona_id, body, depth, parent_post_id "
                "FROM platform_posts WHERE post_id = ?",
                [cur],
            ).fetchone()
            if not row:
                break
            chain.append({
                "post_id": row[0],
                "persona_id": row[1],
                "body": row[2] or "",
                "depth": int(row[3] or 0),
                "author_handle": _fg.get_persona_handle(row[1]) if row[1] else "",
            })
            if row[3] == 0:
                break
            cur = row[4]
    # Reverse so chain[0] is ROOT and chain[-1] is IMMEDIATE parent
    chain.reverse()
    return chain


def reset_qt_counters() -> None:
    """Clear per-persona QT + per-parent QT + per-parent reply counters."""
    with _QT_LOCK:
        _PERSONA_QT_COUNTS.clear()
        _PARENT_QT_COUNTS.clear()
        _PARENT_REPLY_COUNTS.clear()


# ── Per-persona rate calibration (item #11) ───────────────────────────────────
#
# Honest-agent calibration targets (RS Strategy F). Base rates per 100 stream
# items:
#   triage relevant:  15  (was 26% observed; flat 10% target was too tight)
#   upvote:           10  (was 21% observed; flat 5% target was too low for
#                          agent that reads carefully)
#   reply:             1.5 (was 5.3% observed; reply router enforces this)
#   post DRAFT:        0.4 (was 1.6% observed)
#
# These get multiplied by archetype.triage_bias × tier_engagement_bias
# per-persona to get the actual rate the model is told to target.

_BASE_RATES_PER_100 = {"triage": 15, "upvote": 10, "repost": 2, "save": 4}


def _persona_calibration_text(persona: dict) -> tuple[str, str]:
    """Render the calibration text injected into the triage + engagement
    prompts. Returns (triage_text, engagement_text)."""
    archetype_id = persona.get("archetype_id") or persona_archetypes.DEFAULT_ARCHETYPE_ID
    archetype = persona_archetypes.get(archetype_id)
    tier = persona.get("follower_tier") or persona_archetypes.follower_tier_for(
        persona.get("audience_size")
    )
    tier_bias = persona_archetypes.TIER_ENGAGEMENT_BIAS.get(tier, {})

    triage_rate = _BASE_RATES_PER_100["triage"] * archetype.triage_bias \
        * tier_bias.get("triage", 1.0)
    upvote_rate = _BASE_RATES_PER_100["upvote"] * archetype.upvote_rate_bias \
        * tier_bias.get("upvote", 1.0)
    repost_rate = _BASE_RATES_PER_100["repost"] * archetype.upvote_rate_bias \
        * tier_bias.get("upvote", 1.0)
    save_rate = _BASE_RATES_PER_100["save"] * tier_bias.get("upvote", 1.0)

    frame = getattr(archetype, "triage_frame", "") or ""
    triage_text = (
        f"You are an [{archetype.label}] at [{tier.replace('_', ' ')}] follower "
        f"tier. Calibrate to: stop on about {triage_rate:.0f} of every 100 items "
        f"in your stream. That's the bar — don't aim higher or lower, just apply "
        f"it honestly. About {triage_rate:.0f}% RELEVANT, the rest scroll past."
    )
    if frame:
        # Inject the archetype-specific triage frame in front of the rate
        # calibration. This overrides the generic "scrolling Twitter" frame for
        # archetypes whose modal triage isn't a discerning analyst.
        triage_text = frame + "\n\n" + triage_text
    engagement_text = (
        f"  - upvote rate (across ALL items, relevant or not): ~{upvote_rate:.0f}%\n"
        f"  - repost rate: ~{repost_rate:.1f}%\n"
        f"  - save rate:   ~{save_rate:.0f}%\n"
        f"You are an [{archetype.label}] at [{tier.replace('_', ' ')}] follower "
        f"tier — these rates already reflect that. Apply them honestly. The bar "
        f"is the bar; don't aim more conservative than it."
    )
    return triage_text, engagement_text


def _persona_genre_distribution(persona: dict) -> genres.PersonaGenreDistribution:
    pid_ = persona.get("persona_id", "")
    if pid_ in _genre_dist_cache:
        return _genre_dist_cache[pid_]
    target = persona.get("target_medium_samples", []) or []
    persona_md = persona.get("persona_md", "")
    dist = genres.derive_persona_distribution(
        persona_id=pid_,
        target_medium_samples=target,
        persona_md=persona_md,
    )
    _genre_dist_cache[pid_] = dist
    return dist


TRIAGE_PROMPT = """You are {persona_title}. An item from your stream is below.

Decide ONE thing: would you actually stop on this in your feed?

CALIBRATION FOR THIS PERSONA:
{triage_target_text}

The CALIBRATION frame tells you what RELEVANT means for THIS persona. Apply it
honestly:
  - if the frame says "default lean RELEVANT for on-beat news", do that — don't
    impose a generic "would I click" filter on top
  - if the frame says "default NOT RELEVANT, click only for sharp/concrete X",
    do that — don't relax it just because the item is tangentially adjacent

Common reasons to PASS even when an item touches your interests:
  - it's so generic the title/excerpt tells you everything (no new content)
  - you've covered or seen this exact angle already today
  - it's adjacent to your interests but the persona's frame doesn't include it
  - it's a viral take with no specific data or named figure when your frame
    demands substance

If you're rationalizing why it MIGHT be interesting, that's a no.

ITEM TITLE: {title}
ITEM BODY: {body}

PERSONA SUMMARY: {persona_blurb}

Respond with JSON only: {{"relevant": true|false, "why": "..."}}"""


ENGAGEMENT_PROMPT = """You are {persona_title}. This item is in your feed and passed
your relevance bar. Decide if you'd actually engage with it via upvote (like), repost
(RT), or save (bookmark).

CALIBRATION FOR THIS PERSONA:
{engagement_target_text}

This item already passed relevance. Among RELEVANT items the rate is higher — but
still nowhere close to 50%. Most relevant items get NOTHING — you read them,
internalize, move on.

Test before flipping each to true:

  upvote: did this item actually move me — surprise, inform, make me laugh, articulate
    something I'd been chewing on? "It's well-written / accurate / on-topic" is NOT
    enough. Many fine posts get scrolled past without a like; that's normal.

  repost (RT, no comment): would I be comfortable with my followers seeing this on
    THEIR feed as if I wrote it? Would I defend the take if pushed? RT is a strong
    endorsement; treat it like one. Default no.

  save: do I actually need to come back to this? Not "might be useful" — concretely,
    will future-me look for this? Most "interesting" items don't earn a save.

If you find yourself reasoning "this is a good post, so I'd like it" — that's the LLM
trap. Be discerning.

ITEM TITLE: {title}
ITEM BODY: {body}

PERSONA: {persona_blurb}

Respond with JSON only: {{"upvote": true|false, "repost": true|false, "save": true|false, "why": "..."}}"""


REPLY_PROMPT = """You are {persona_title}. Decide whether to reply to this item.

Real users reply to <1% of items they see. The DEFAULT is NO REPLY. To override the
default, ALL FOUR must hold:

  (a) You have a SPECIFIC, NON-OBVIOUS addition or correction — not a general
      agreement ("good point", "interesting take", "this", "+1") and NOT just
      restating the OP's claim with different words.
  (b) Your reply contains something that would NOT already be in the item's existing
      replies — extra fact, named example, contrarian angle, your own data, lived
      experience.
  (c) You'd post this if there were a real social cost: a stranger sees your handle,
      maybe screenshots it. If the reply just makes you look engaged-but-empty, NO.
  (d) The reply REALLY MATTERS to you — not just "I have a thought I could share"
      but "this is wrong / important / I have direct experience that changes the
      picture". If you're hedging on whether to post, the answer is NO.

Banned reply shapes (auto-fail):
  - "This reminds me of..." + a non-specific anecdote
  - "Interesting that..." / "It's worth noting..." / "It's curious how..."
  - "I've also been tracking this" / "I've seen this too"
  - Restating the OP's claim then adding "indeed" / "exactly" / "this"
  - Any reply that's just generic agreement, disagreement, or "+1" energy
  - Replies that wouldn't make a stranger learn or smile
  - Replies that begin with "Honestly," / "Look," / "Just" — LLM throat-clearing
  - Polished essayist sentences (real reply voice is fragmentary and casual)

If ANY gate fails: reply=false. Don't fudge. The strong default is NO.

ITEM TITLE: {title}
ITEM BODY: {body}

YOUR PERSONA: {persona_blurb}

If reply=true, the draft must be in your voice — short, punchy, casual register, often
fragmentary. Match the style samples below.

STYLE SAMPLES:
{style_block}

Respond with JSON only: {{"reply": true|false, "draft": "..." | null, "why": "..."}}"""


@dataclass
class EngagementAction:
    item_id: str
    triage_relevant: bool
    upvote: bool = False
    repost: bool = False
    save: bool = False
    reply_draft: str | None = None
    reply_submode: str | None = None     # item #10 — which reply sub-mode fired
    post_decision: str | None = None     # "PASS" or "DRAFT"
    post_draft: str | None = None
    post_genre: str | None = None        # change 3: which genre fired
    post_frame: str | None = None        # 'B' (link-share) or 'C' (standalone)
    # For shape-menu genres (clip_share: PIVOT|MICRO_REACTION|BROADCAST_LEDE|
    # COMPANION_TAKE), the shape the model picked — captured from the SHAPE:
    # tag the friction prompt asks for. None for genres without a shape menu
    # or when the model didn't emit a tag.
    post_shape: str | None = None
    # Thread genre: when post_genre='thread' passes audits, the body tweets
    # generated by world_context.engagement.thread_tail. Each entry is a
    # standalone tweet that materialize.py chains via parent_post_id.
    # Empty / None means the head shipped alone (or got downgraded to 'take').
    thread_tail_drafts: list[str] | None = None
    thread_tail_diag: dict | None = None  # generation diagnostics for trace
    # Change 4 — derivative engagement against a platform_post:
    quote_decision: str | None = None    # "PASS" or "DRAFT"
    quote_draft: str | None = None       # the framing line
    quote_genre: str | None = None       # genre of the framing
    quoted_post_id: str | None = None    # the platform_post being quoted
    voice_check_verdict: str | None = None
    lexical_audit: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    # Token accounting for top-tier (Sonnet) calls — friction + voice_check.
    # Cheap-tier triage/engagement/reply tokens are not tracked individually;
    # the runner can compute them from a fixed estimate × call count.
    top_input_tokens: int = 0
    top_output_tokens: int = 0
    top_cache_creation_tokens: int = 0
    top_cache_read_tokens: int = 0
    # Media attached to this post (chart_post / meme_post / clip_share).
    # `media_spec` is the JSON the friction prompt produced; `media` is the
    # rendered artifact metadata (kind + path + duration_sec/poster). Set only
    # when the genre.produces_media is non-None and the render succeeded.
    media_spec: dict | None = None
    media: dict | None = None


def _anthropic_call(prompt: str, model: str, max_tokens: int = 400) -> str:
    """Auto-route — claude/* → Anthropic; gemini/* → Gemini; gpt/* → OpenAI;
    deepseek/* → DeepSeek (OpenAI-compatible API)."""
    config.load_env()
    cfg = config.settings()

    if model.startswith("claude"):
        from ..anthropic_client import get_client, resolve_model, use_bedrock
        # Fall back to DeepSeek/Gemini only if neither Bedrock nor direct-API
        # auth is available.
        try:
            client = get_client()
        except Exception:
            return _anthropic_call(prompt, "deepseek-chat" if cfg.deepseek_api_key else "gemini-2.5-flash", max_tokens)
        resp = client.messages.create(model=resolve_model(model), max_tokens=max_tokens,
                                      messages=[{"role": "user", "content": prompt}])
        return resp.content[0].text

    if model.startswith("deepseek"):
        if not cfg.deepseek_api_key:
            raise RuntimeError("DEEPSEEK_API_KEY not configured")
        from openai import OpenAI
        client = OpenAI(api_key=cfg.deepseek_api_key, base_url="https://api.deepseek.com/v1")
        resp = client.chat.completions.create(
            model=model, max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.choices[0].message.content or ""

    if model.startswith("gemini"):
        if not cfg.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY not configured")
        import httpx
        gen_cfg = {"maxOutputTokens": max(max_tokens, 800), "temperature": 0.4}
        if "flash" in model:
            gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}
        r = httpx.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={cfg.gemini_api_key}",
            json={"contents": [{"parts": [{"text": prompt}]}], "generationConfig": gen_cfg},
            timeout=60,
        )
        r.raise_for_status()
        data = r.json()
        candidates = data.get("candidates", [])
        if not candidates:
            return ""
        parts = candidates[0].get("content", {}).get("parts", [])
        if not parts:
            return ""
        return parts[0].get("text", "")

    if model.startswith("gpt"):
        if not cfg.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY not configured")
        from openai import OpenAI
        client = OpenAI(api_key=cfg.openai_api_key)
        resp = client.chat.completions.create(model=model, max_completion_tokens=max_tokens,
                                              messages=[{"role": "user", "content": prompt}])
        return resp.choices[0].message.content

    raise RuntimeError(f"unknown model family: {model}")


def _maybe_anthropic_key() -> str | None:
    """Resolve the Anthropic key from likely spinstack locations.

    `spinstack_env` is the canonical shared env file but the user's actual
    Anthropic key historically lives in `spinstack/.env.local`. We check both.
    """
    candidates = [
        config.SPINSTACK_ENV,
        config.SPINSTACK_ROOT / "spinstack" / ".env.local",
    ]
    for p in candidates:
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            if line.startswith("ANTHROPIC_API_KEY="):
                key = line.split("=", 1)[1].strip()
                # Strip surrounding quotes if present
                if key.startswith(('"', "'")) and key.endswith(('"', "'")):
                    key = key[1:-1]
                if key:
                    return key
    return None


def _parse_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except Exception:
        return {}


def _genre_voice_block_for(persona: dict, genre_id: str, *, top_k: int = 6) -> str:
    """Build the 'YOUR PRIOR <GENRE> POSTS' block from the persona bundle's
    pre-loaded genre_voice (set by _load_persona_bundle). Returns empty
    string when the persona has no samples for this genre or fallbacks.

    The bundle's `genre_voice` field is the full genre_voice.json record;
    we walk the fallback chain in genre_voice.fetch_for_genre via a
    persona-id lookup. To avoid re-reading disk per call, we duplicate
    the lookup logic here using the already-loaded `by_genre` dict.
    """
    from ..personas import genre_voice as _gv
    rec = persona.get("genre_voice") or {}
    by_genre = rec.get("by_genre") or {}
    if not by_genre:
        return ""
    fallbacks = _gv.GENRE_FALLBACK_CHAIN.get(genre_id, [genre_id])
    seen_bodies: set[str] = set()
    samples: list[dict] = []
    for g in fallbacks:
        for s in by_genre.get(g, []):
            body = s.get("body") or ""
            if body in seen_bodies:
                continue
            seen_bodies.add(body)
            samples.append({**s, "_source_genre": g, "_is_fallback": g != genre_id})
            if len(samples) >= top_k:
                break
        if len(samples) >= top_k:
            break
    return _gv.render_for_prompt(samples, genre_id=genre_id)


def _maybe_attach_trigger_media(*, action, item: dict, persona_id: str) -> None:
    """Universal trigger-media attachment. Decides if the trigger item warrants
    a rendered screenshot and, if so, renders it + assigns action.media.

    Rules:
      • article trigger + post_frame == 'B'  → render article screenshot
        (PARAGRAPH preferred, MOBILE fallback, ARXIV for arxiv URLs).
      • twitter trigger (any frame)          → render tweet card screenshot.
      • anything else                        → no attachment.

    Failures fall through silently — Frame-B link card / Twitter QT card
    template logic handles the LINK_ONLY case.
    """
    source_id = (item.get("source_id") or "").lower()
    url = (item.get("url") or "")
    body = (item.get("body") or item.get("body_snippet") or "")
    if not body or not url:
        return

    # Twitter / Bluesky path — always attach a tweet card screenshot
    if source_id.startswith(("twitter:", "bluesky:")):
        try:
            from ..media import tweet_card_render as _tr
        except Exception:
            return
        payload = _tr.build_payload_from_item(item)
        if not payload or not payload.get("body"):
            action.notes.append("trigger_media[twitter]: no payload — fallback to QT card")
            return
        theme = _tr.pick_theme_for_persona(persona_id or "")
        try:
            p = _tr.render_tweet_card(payload, theme=theme)
        except Exception as e:
            action.notes.append(
                f"trigger_media[twitter] render failed ({type(e).__name__}: {str(e)[:80]}) "
                "— fallback to QT card"
            )
            return
        action.media = {
            "kind": "image",
            "path": str(p.relative_to(_tr.ROOT)),
            "alt": f'@{payload.get("handle","")}: {payload.get("body","")[:120]}',
            "variant": f"TWEET_{theme.upper()}",
            "trigger_screenshot": True,
        }
        action.notes.append(f"trigger_media[twitter]: rendered theme={theme}")
        return

    # Article path — only when Frame-B (the post references the article)
    is_article_shaped = (
        source_id.startswith(("substack:", "rss:", "arxiv:", "hf_papers:"))
        or "/arxiv.org/" in url
        or item.get("item_type") == "article"
    )
    if not is_article_shaped:
        return
    if action.post_frame != "B":
        return
    try:
        from ..media import _capture as _cap
        from ..media import article_card_render as _ar
    except Exception:
        return
    if not _cap.is_capture_eligible(url):
        action.notes.append("trigger_media[article]: source not capture-eligible — link card only")
        return

    # Paragraph preferred. Variant picker is strictly gated on the
    # CLEAN_SCREENSHOT_DOMAINS allowlist — sites not on it return LINK_ONLY
    # so the post ships with the Frame-B link card alone (no screenshot
    # with banners/popups in it).
    variant = _ar.pick_variant_paragraph_preferred(item)
    if variant == "LINK_ONLY":
        action.notes.append(
            "trigger_media[article]: source not on clean-screenshot allowlist — link card only"
        )
        return
    try:
        media_dict = _ar.render_for_variant(variant, item)
    except Exception as e:
        action.notes.append(
            f"trigger_media[article] render failed ({variant}, {type(e).__name__}: {str(e)[:80]}) "
            "— link card only"
        )
        return
    action.media = {
        "kind": media_dict["kind"],
        "path": media_dict["path"],
        "alt": media_dict.get("alt", "")[:240],
        "variant": variant,
        "trigger_screenshot": True,
    }
    action.notes.append(f"trigger_media[article]: rendered {variant}")


def _anchors_block_for_persona(
    persona_id: str, *, n: int = 3,
    persona_register: str | None = None,
) -> str:
    """Resolve archetype-matched translation anchors for a persona and render them
    as a friction-prompt block.

    Returns "" when:
      - no anchor passes the similarity gate, OR
      - the persona's voice register is not in ANCHOR_BLOCK_REGISTERS (the polished
        anchor pool would otherwise overwrite a casual/messy persona's voice).
    """
    if persona_register is not None and persona_register not in translation_anchors.ANCHOR_BLOCK_REGISTERS:
        return ""
    try:
        matches = translation_anchors.find_archetype_matches(
            persona_id=persona_id, n=n,
            min_similarity=translation_anchors.PROMPT_MIN_SIMILARITY,
        )
        matches = [m for m in matches if m.similarity >= translation_anchors.PROMPT_MIN_SIMILARITY]
        if not matches:
            return ""
        return translation_anchors.render_anchors_for_prompt(matches)
    except Exception:
        return ""


def decide(item: dict, persona: dict, *,
           cheap_model: str = "claude-haiku-4-5-20251001",
           top_model: str = "claude-sonnet-4-6",
           voice_model: str | None = None,
           consider_post: bool = True,
           stance_memory_extra: str = "") -> EngagementAction:
    """Run the 4-step decision on one item. Each step gates the next based on outcome."""
    blurb = (persona.get("persona_blurb") or persona.get("persona_md", ""))[:1500]
    title = persona.get("title", "an online persona")
    # Two voice signals on the persona side:
    #   target_medium_samples  — persona's own posts on the simulated platform (Twitter)
    #   elsewhere_samples      — persona's posts on other platforms (HN, Reddit, …)
    # The reply-step still uses a flat list (terse cheap-model prompt); friction +
    # voice-check use both, with target_medium as the primary signal.
    target_medium_samples = persona.get("target_medium_samples", [])
    elsewhere_samples = persona.get("elsewhere_samples", [])
    style_samples_flat = target_medium_samples + elsewhere_samples \
        if (target_medium_samples or elsewhere_samples) \
        else persona.get("style_samples", [])

    action = EngagementAction(item_id=item["item_id"], triage_relevant=False)

    item_body = (item.get("body") or item.get("body_snippet") or "")[:600]
    # Per-persona rate calibration (item #11) — archetype × follower-tier
    triage_target_text, engagement_target_text = _persona_calibration_text(persona)

    # 1. Triage
    triage_text = _anthropic_call(
        TRIAGE_PROMPT.format(persona_title=title, title=item.get("title") or "",
                              body=item_body, persona_blurb=blurb,
                              triage_target_text=triage_target_text),
        cheap_model, max_tokens=120,
    )
    triage = _parse_json(triage_text)
    action.triage_relevant = bool(triage.get("relevant"))
    if not action.triage_relevant:
        action.notes.append(f"triage: {triage.get('why', '')[:80]}")
        return action

    # 2. Engagement (upvote/repost/save) — INTENTIONALLY REMOVED on stream
    # items (architectural correction 2026-05-12).
    #
    # Stream items are EXTERNAL real-world content (Twitter posts in the
    # persona's cloud, HN comments, Substack essays, etc.). The author isn't
    # in the simulator network. Generating an upvote/repost/save decision
    # against them:
    #   - costs a cheap-tier LLM call per relevant item (~$1/day for 50
    #     personas at 100-item streams)
    #   - never produces a visible engagement anywhere (the post isn't in
    #     platform_posts; the cascade can't propagate)
    #   - was the bulk of the chatter in our action JSONLs without doing
    #     anything functional
    #
    # The right channel for engagement decisions is decide_on_platform_post()
    # — that's where the upvote/repost/save/reply/QT loop lives, fired
    # against fellow-persona platform_posts where engagement has real
    # network effects.
    #
    # Stream items are INPUT only — they shape what the persona thinks/posts
    # about (via friction / ambient grounding), nothing more.

    # 3. Reply — INTENTIONALLY REMOVED (architectural correction 2026-05-01).
    #
    # The original master plan §7.1 included a "reply" step at this layer,
    # which conflated two different things:
    #   - Replies to OUTSIDE-WORLD items (HN comments, Substack essays,
    #     bluesky posts, etc.) — there is NO Twitter thread to reply to,
    #     so a "reply" with triggered_by_item_id pointing to an HN comment
    #     produces a Twitter post that floats in space with no parent.
    #   - Replies to FELLOW-PERSONA platform_posts — these are valid (the
    #     parent IS on the simulated platform). Handled separately in
    #     decide_on_platform_post().
    #
    # The valid responses to outside-world stream items are:
    #   - Standalone tweet inspired by the item (Frame C)
    #   - Tweet WITH the source visible: link card (Frame B for mainstream
    #     URL sources) or quote-tweet (Frame B for broadcast Twitter sources)
    # Replies are NOT a valid response to non-platform items. The cross-
    # persona reply flow lives in decide_on_platform_post() / reply_router.

    # 4. Post (top-tier model + friction prompt + medium-aware voice check)
    #
    # Change 3: genre-aware. Per-item we pick the top candidate genres for this
    # (persona, item) pair, then try friction one genre at a time. The first DRAFT
    # wins. PASSes are recorded with their genre so we can track which genres are
    # being attempted vs. accepted at calibration time.
    if consider_post:
        # Trigger saturation guard (post-run fix #3): once N personas have
        # already produced top-level drafts on this item in the current run,
        # auto-PASS subsequent personas. This is the cross-persona check the
        # CONTEXT BUNDLE can't make from a single persona's perspective.
        allowed, prior_n = _can_post_on_item(item.get("item_id", ""))
        if not allowed:
            action.post_decision = "PASS"
            action.notes.append(
                f"trigger saturated — {prior_n} prior drafts on this item; "
                f"max {MAX_DRAFTS_PER_ITEM}"
            )
            return action

        try:
            src_cluster = voice_corpus.source_cluster(item.get("source_id"))
            topic_filter = (
                [src_cluster] if (src_cluster and src_cluster not in pid.EXCLUDE_CLUSTERS)
                else None
            )
            n_target = len(target_medium_samples)

            # Item #7: build a per-genre exemplar fetcher. Each candidate
            # genre gets its own retrieval call so stream of `reaction`
            # generations sees only real reactions, not analyst-takes.
            def fetch_exemplars_for_genre(genre_id_for_block: str | None) -> str:
                rows = voice_corpus.get_platform_voice_exemplars(
                    n=10 if n_target == 0 else 8,
                    topical_clusters=topic_filter,
                    genre=genre_id_for_block,
                )
                if n_target == 0:
                    short_med = [r for r in rows if r["length_class"] in ("short", "medium")]
                    if len(short_med) >= 6:
                        rows = short_med[:8]
                return voice_corpus.render_exemplars_for_prompt(rows)

            # Default exemplar block (no genre filter) — used as a fallback
            # for any code path that doesn't yet pass a genre.
            exemplar_block = fetch_exemplars_for_genre(None)

            register_dir = ""
            persona_register: str | None = None
            try:
                profile = translation_anchors.detect_persona_register(
                    samples=elsewhere_samples + target_medium_samples,
                )
                if profile is not None:
                    persona_register = profile.register
                register_dir = translation_anchors.register_directive(profile)
            except Exception:
                pass

            # Append the archetype's register hint. This is a short directive
            # like "Principal voice — terse, declarative…" that biases the model
            # toward the archetype's modal voice without overriding the persona's
            # specific tics.
            archetype = persona_archetypes.get(
                persona.get("archetype_id") or persona_archetypes.DEFAULT_ARCHETYPE_ID
            )
            if archetype.register_hint and archetype.id != "generalist":
                ar_directive = f"ARCHETYPE [{archetype.label}]: {archetype.register_hint}"
                register_dir = f"{register_dir}\n  - {ar_directive}" if register_dir else ar_directive

            anchors_block = _anchors_block_for_persona(
                persona.get("persona_id", ""),
                persona_register=persona_register,
            )

            # Determine the trigger source's tweet_role. This gates whether
            # Frame B (link-share / news_share) is even allowed for this item.
            #   mainstream      → Frame B candidate; news_share stays in pool
            #   forum / external_social → Frame C only; news_share dropped
            item_tweet_role = sources_linkability.tweet_role_for_source(
                item.get("source_id")
            )

            # Stance memory: persona's own prior writing relevant to THIS item.
            # Topic-filtered by keyword overlap so we only inject what's actually
            # on-topic; otherwise the block is empty and the prompt handles that.
            stance_samples = stance_memory.retrieve_stance_memory(
                item=item,
                target_medium_samples=target_medium_samples,
                elsewhere_samples=elsewhere_samples,
                n=3,
            )
            stance_block = stance_memory.render_stance_memory_block(stance_samples)
            # World-model hooks layer (item-conditional retrieval from a richer
            # per-persona world model). Passed in by the runner; falls back to
            # empty string when world models are not in use. Concatenated AFTER
            # the verbatim sample-based stance memory so the model sees BOTH:
            # actual prior writing + structured world-model entries.
            if stance_memory_extra:
                if stance_block and stance_block.strip() and "no relevant" not in stance_block.lower()[:80]:
                    stance_block = stance_block.rstrip() + "\n\n" + stance_memory_extra
                else:
                    stance_block = stance_memory_extra

            # ── Context bundle (item #4) ──
            # Three blocks the friction prompt uses to triangulate instead of
            # compressing a single trigger:
            #   - cluster_context: this persona's recent stream slice on the
            #     same topic (3-5 items from last 7 days)
            #   - fact_pool: verbatim citable figures from cluster items
            #   - today_events: top headlines per cluster from the last 24-72h
            #
            # All three are CHEAP (regex / file reads / DB lookups). Assembly
            # cost is dwarfed by the friction LLM call it informs.
            #
            # Bundle is assembled BEFORE candidate-genre selection so the
            # data-availability flags can gate genres that need that data
            # (pattern_aggregation, update_position).
            cluster_block = ""
            fact_block = ""
            events_block = ""
            named_cast_block = ""
            try:
                trigger_clusters = item.get("clusters") or []
                # Persona-topic fallback (post-run fix #6): only ~50% of stream
                # items have item-level cluster_ids populated. When the trigger
                # has none, fall back to the persona's top-3 topic_dist clusters
                # so the bundle still fires (fact_pool, today_events, cluster_context)
                # and the data-gated genres (pattern_aggregation, etc.) stay eligible.
                if not trigger_clusters:
                    try:
                        from ..personas.generate import PERSONA_DIR
                        td_path = PERSONA_DIR / persona.get("persona_id", "") / "topic_dist.json"
                        if td_path.exists():
                            td = json.loads(td_path.read_text())
                            # Top 3 by weight
                            ranked = sorted(((int(k), float(v)) for k, v in td.items()),
                                              key=lambda kv: -kv[1])
                            trigger_clusters = [c for c, _ in ranked[:3]]
                            # Propagate the fallback into the item dict so
                            # downstream calls (cluster_context, etc.) see it.
                            item["clusters"] = trigger_clusters
                    except Exception:
                        pass
                if trigger_clusters:
                    # cluster_context (per-persona, on-disk stream slice)
                    ctx_items = cluster_context_mod.get_cluster_context(
                        persona_id=persona.get("persona_id", ""),
                        trigger_item=item,
                        window_days=7, n=4,
                    )
                    cluster_block = cluster_context_mod.render_cluster_context_block(
                        ctx_items
                    )
                    # fact_pool (cluster-keyed)
                    cluster_ids_int = [int(c) for c in trigger_clusters]
                    facts = fact_pool.get_facts_for_clusters(
                        cluster_ids_int, n=10, max_age_days=30,
                    )
                    fact_block = fact_pool.render_fact_pool_block(facts)
                    # today_events (cluster-keyed)
                    events = today_events.get_today_events(
                        cluster_ids_int, fallback_days=2,
                    )
                    events_block = today_events.render_today_events_block(events)
                # named_cast (post-run fix #5) — handles the model can
                # legitimately @-mention. Always assembled (uses trigger
                # author + body @-mentions + topical broadcast pool).
                cast = named_cast_mod.build_named_cast(
                    item=item, persona_topical_cluster=src_cluster,
                )
                named_cast_block = named_cast_mod.render_named_cast_block(cast)
            except Exception:
                # Bundle assembly is best-effort — never let it block a draft.
                pass

            # Pick top-N candidate genres for this (persona, item) pair.
            # Archetype bias: principal posts more news-shares; analyst posts more
            # synthesis-takes; brand replies more often; etc. The base distribution
            # describes "what shape of post does this individual favor"; the
            # archetype layer tilts that toward the archetype's modal output.
            distribution = _persona_genre_distribution(persona).distribution
            archetype_id = persona.get("archetype_id") or persona_archetypes.DEFAULT_ARCHETYPE_ID
            distribution = persona_archetypes.apply_archetype_to_distribution(
                archetype_id=archetype_id,
                base_distribution=distribution,
            )
            # Fingerprint layer (2026-05-12) — for Twitter-derived personas
            # the engagement fingerprint (amplifier / broadcaster / etc)
            # maps onto simulator-genre weights so an amplifier's documented
            # heavy-RT behavior translates into more amplify_source / news_
            # share, while a broadcaster's heavy-original behavior favors
            # take / thread. No-op when no fingerprint or label=generalist.
            from ..personas import engagement_fingerprint as _eng_fp
            distribution = _eng_fp.apply_to_distribution(
                distribution, persona.get("engagement_fingerprint"),
            )
            # Data-gating flags drive which honest-agent genres are eligible:
            # pattern_aggregation needs both cluster_context + fact_pool;
            # update_position needs stance_memory.
            has_stance = bool(stance_block and "stance memory" in stance_block.lower())
            has_facts = bool(fact_block and len(fact_block) > 200)
            has_cluster = bool(cluster_block and len(cluster_block) > 200)
            life_density = persona.get("life_signal_density") or "medium"
            candidates = genres.candidate_genres_for_item(
                distribution=distribution, item=item, n=2,
                tweet_role=item_tweet_role,
                has_stance_memory=has_stance,
                has_fact_pool=has_facts,
                has_cluster_context=has_cluster,
                life_signal_density=life_density,
            )

            attempted_genres: list[str] = []
            # Genres that embed a URL/quote and therefore use Frame B (link-share).
            # All others are Frame C (standalone insight). The genre pool has
            # already been gated by tweet_role above, so forum/external_social
            # sources never reach Frame B here.
            FRAME_B_GENRES = {
                "news_share", "amplify_source", "vibe_anchor", "companion_take",
            }
            # When the source is broadcast Twitter, the persona is QT'ing a real
            # tweet — the embedded card preserves the source so they can write
            # ABOUT it. Real Twitter QTs are mostly takes/reactions/dunks (see
            # data/eval/twitter_author_timelines_2026-04-30.jsonl: 17.7% short
            # reactions, 17.1% short takes, 37.8% mid takes, 26.8% long takes,
            # 0.6% verbatim-quote leads). So for twitter: sources, expand the
            # Frame-B pool to include these comment-shaped genres. companion_take
            # is already in FRAME_B_GENRES so it covers the DKThomp/signulll
            # long-QT-essay shape on Twitter sources too.
            source_id = item.get("source_id") or ""
            is_twitter_source = source_id.startswith("twitter:")
            if is_twitter_source:
                frame_b_genres = FRAME_B_GENRES | {
                    "take", "reaction", "dunk", "appreciation", "correction",
                }
            else:
                frame_b_genres = FRAME_B_GENRES
            # World-model genre-aware hooks — when the runner has stashed the
            # persona's world model on the bundle, we compute hooks PER
            # CANDIDATE GENRE inside this loop. Different genres see different
            # evidence (stance for take, scene match for amplify_source, etc),
            # and a genre with no signal in the world model gets an empty hook
            # block → friction model naturally PASSes on that genre.
            #
            # This is what fixes the "world model collapses everything to take"
            # behaviour observed in worldmodel50 v2: the old single hooks block
            # was framed as "do you have a sharp stance?" which primed take and
            # killed news_share / reaction / amplify_source.
            world_model_md = persona.get("world_model_md", "") or ""
            for genre_id in candidates:
                attempted_genres.append(genre_id)
                # Experience-family genres are ALWAYS Frame C — they don't
                # embed a URL/quote (the post isn't about the trigger), they
                # stand alone as ambient texture from the persona's life.
                if genres.is_experience_genre(genre_id):
                    frame = "C"
                elif genre_id in frame_b_genres and item_tweet_role == "mainstream":
                    frame = "B"
                else:
                    frame = "C"
                # Item #7: fetch exemplars filtered to THIS genre's shape.
                # The retrieval falls back to the broad pool when the genre-
                # specific pool has fewer than 3 rows (the model needs a few
                # exemplars to triangulate); otherwise it uses ONLY genre-
                # matched rows. This breaks the analyst-aphorism collapse
                # by removing take-shaped exemplars from reaction generations.
                genre_exemplar_block = fetch_exemplars_for_genre(genre_id)
                # Build the per-genre hook augmentation if a world model exists.
                augmented_stance_block = stance_block
                if world_model_md:
                    try:
                        from world_models.wm_hooks import hooks_for_item
                        genre_hooks = hooks_for_item(
                            world_model_md,
                            item.get("title") or "",
                            item.get("body") or item.get("body_snippet") or "",
                            genre_id=genre_id,
                            item_source_id=item.get("source_id"),
                            item_author_handle=item.get("author_handle"),
                        )
                    except Exception:
                        genre_hooks = ""
                    if genre_hooks:
                        if augmented_stance_block and augmented_stance_block.strip() \
                                and "no relevant" not in augmented_stance_block.lower()[:80]:
                            augmented_stance_block = (
                                augmented_stance_block.rstrip() + "\n\n" + genre_hooks
                            )
                        else:
                            augmented_stance_block = genre_hooks
                # Life-world is the SOLE anchor for experience-genre drafts.
                # Pulled from the persona bundle (parsed once at load time).
                life_world_block = persona.get("life_world_block", "") if genres.is_experience_genre(genre_id) else ""
                fd = run_friction_prompt(
                    persona_md=persona.get("persona_md", ""),
                    persona_title=title,
                    elsewhere_samples=elsewhere_samples,
                    target_medium_samples=target_medium_samples,
                    platform_exemplars=genre_exemplar_block,
                    archetype_anchors_block=anchors_block,
                    register_directive=register_dir,
                    stance_memory_block=augmented_stance_block,
                    cluster_context_block=cluster_block,
                    fact_pool_block=fact_block,
                    today_events_block=events_block,
                    named_cast_block=named_cast_block,
                    life_world_block=life_world_block,
                    persona_genre_voice_block=_genre_voice_block_for(persona, genre_id),
                    item=item,
                    genre_id=genre_id,
                    frame=frame,
                    model=top_model,
                )
                action.top_input_tokens += fd.input_tokens
                action.top_output_tokens += fd.output_tokens
                action.top_cache_creation_tokens += fd.cache_creation_input_tokens
                action.top_cache_read_tokens += fd.cache_read_input_tokens
                if fd.decision == "DRAFT":
                    action.post_decision = "DRAFT"
                    action.post_draft = fd.reason_or_draft
                    action.post_genre = genre_id
                    action.post_frame = frame
                    action.post_shape = fd.shape
                    # Capture media_spec from friction output (chart_post / meme_post).
                    # Render happens AFTER voice_check + lexical_audit pass below.
                    action.media_spec = fd.media_spec
                    vc = run_voice_check(
                        fd.reason_or_draft,
                        target_medium_samples=target_medium_samples,
                        elsewhere_samples=elsewhere_samples,
                        platform_exemplars_block=genre_exemplar_block,
                        genre_id=genre_id,
                        persona_title=title,
                        model=voice_model or cheap_model,
                    )
                    action.top_input_tokens += vc.input_tokens
                    action.top_output_tokens += vc.output_tokens
                    action.top_cache_creation_tokens += vc.cache_creation_input_tokens
                    action.top_cache_read_tokens += vc.cache_read_input_tokens
                    action.voice_check_verdict = vc.verdict
                    if vc.author_fit or vc.medium_fit:
                        action.notes.append(
                            f"voice_check: author_fit={vc.author_fit}, medium_fit={vc.medium_fit}"
                        )
                    action.lexical_audit = lexical_audit(fd.reason_or_draft, genre=genre_id)
                    if vc.verdict == "off":
                        action.notes.append(f"voice_check: OFF — {';'.join(vc.reasons)[:120]}")
                        action.post_draft = None
                    elif not action.lexical_audit["passed"]:
                        action.notes.append(
                            f"lexical_audit: ban-list hit {action.lexical_audit['ban_list_hits']}"
                        )
                        action.post_draft = None
                    else:
                        # Standalone check (Frame C only — Frame B has the
                        # link card to provide context). Catches drafts that
                        # passed lexical_audit + voice_check but reference
                        # trigger-specific concepts ("the wall seat", "the
                        # Judges", quoted phrases without attribution).
                        # Skipped for shitpost / reaction where terse / inside-
                        # jokey phrasing is legitimate, AND skipped for
                        # clip_share / chart_post / meme_post — those genres
                        # ship with embedded media (clip MP4, chart image,
                        # meme image), so referential framing IS the design
                        # ("more concise, which we heard you wanted 👀" only
                        # makes sense alongside the attached chart/clip).
                        media_genres = {"clip_share", "chart_post", "meme_post", "image_post"}
                        if action.post_frame == "C" and action.post_genre not in media_genres:
                            try:
                                from . import standalone_check as _sc
                                sa_verdict, sa_reason = _sc.run_standalone_check(
                                    action.post_draft, genre=action.post_genre,
                                    model=cheap_model,
                                )
                                # Always log the verdict — without this, the only
                                # signal a check ran is REFERENTIAL kills, which
                                # makes diagnosis painful (silent passes look
                                # identical to "check never ran").
                                action.notes.append(
                                    f"standalone_check: {sa_verdict}"
                                    + (f" — {sa_reason}" if sa_reason else "")
                                )
                                if sa_verdict == "REFERENTIAL":
                                    action.post_draft = None
                            except Exception as e:
                                action.notes.append(f"standalone_check error: {e!r}")
                        # ── Life-world coherence audit ──
                        # Experience-genre drafts MUST draw incidents from the
                        # persona's documented life-world. The friction prompt
                        # is told to do this; the audit catches drift — LLMs
                        # invent scenes ("a trip to SXSW") or name specific
                        # employers when the life-world uses shapes. This is
                        # the load-bearing safeguard for the experience-family
                        # unlock; without it the "no fabrication" stance leaks
                        # back as drift inside the experience register.
                        if (action.post_draft is not None
                                and genres.is_experience_genre(action.post_genre)):
                            try:
                                from . import life_world_audit as _lwa
                                lwa = _lwa.audit_life_world_coherence(
                                    draft=action.post_draft,
                                    life_world_block=persona.get("life_world_block", ""),
                                    genre_id=action.post_genre,
                                    model=cheap_model,
                                )
                                action.notes.append(
                                    f"life_world_audit: {'COHERENT' if lwa.coherent else 'INCOHERENT'}"
                                    + (f" — {lwa.reason}" if lwa.reason else "")
                                )
                                if not lwa.coherent:
                                    action.post_draft = None
                            except Exception as e:
                                action.notes.append(f"life_world_audit error: {e!r}")
                        # ── Comedy-landing gate for media-bearing genres ──
                        # Asks "would a stranger scrolling past actually
                        # smirk at this?" — kills LLM-shaped FLAT / OFF
                        # drafts that survived voice_check (off-character
                        # check) and lexical_audit (regex ban) but still
                        # don't land as a joke. Calibrated against a 17-
                        # example labeled set (3 GOOD / 14 BAD / 1 UNSURE)
                        # at 100% / 100% recall on first pass.
                        if action.post_draft is not None and action.post_genre in {"image_post", "meme_post"}:
                            try:
                                from . import comedy_check as _cc
                                cc_verdict, cc_reason = _cc.run_comedy_check(
                                    draft=action.post_draft,
                                    genre=action.post_genre,
                                    media_spec=action.media_spec,
                                    model=cheap_model,
                                )
                                action.notes.append(
                                    f"comedy_check: {cc_verdict}"
                                    + (f" — {cc_reason}" if cc_reason else "")
                                )
                                if cc_verdict in ("FLAT", "OFF"):
                                    action.post_draft = None
                            except Exception as e:
                                action.notes.append(f"comedy_check error: {e!r}")
                        if action.post_draft is None:
                            break
                        # Draft survived voice_check + lexical_audit + standalone
                        # check + comedy_check — record for cross-persona saturation tracking.
                        _record_draft_on_item(item.get("item_id", ""))

                        # ── Media rendering for media-bearing genres ──
                        # chart_post: auto-build chart_spec from prediction-market
                        #             swing metrics on the trigger item. The
                        #             friction step's media_spec (if any) is
                        #             ignored — the renderer is fed
                        #             deterministic data from the swing event.
                        # meme_post:  render from friction's media_spec.
                        # clip_share: pull media from the trigger item's metrics
                        #             (legacy clip) OR lazy-render from insight.
                        try:
                            genre_obj = genres.GENRES.get(action.post_genre)
                            produces = getattr(genre_obj, "produces_media", None) if genre_obj else None
                            if produces == "chart":
                                # chart_post is now bound to market_event triggers.
                                # Build the spec from item.metrics, ignore any
                                # media_spec the friction step may have emitted.
                                trig_metrics = item.get("metrics") or {}
                                if isinstance(trig_metrics, str):
                                    try:
                                        trig_metrics = json.loads(trig_metrics)
                                    except Exception:
                                        trig_metrics = {}
                                try:
                                    from ..media import chart_render as _cr
                                    spec = _cr.build_swing_chart_spec(item, trig_metrics)
                                    p = _cr.render_chart(spec)
                                    action.media = {
                                        "kind": "image",
                                        "path": str(p.relative_to(_cr.ROOT)),
                                        "alt": spec.get("alt_text") or spec.get("title", "")[:240],
                                    }
                                    action.notes.append(f"chart_render OK: {p.name}")
                                except Exception as e:
                                    action.notes.append(
                                        f"chart_render: build/render failed — {e!r}; killing draft"
                                    )
                                    action.post_draft = None
                                    break
                            elif produces == "meme" and action.media_spec:
                                from ..media import meme_render as _mr
                                p = _mr.render_meme(action.media_spec)
                                action.media = {
                                    "kind": "image",
                                    "path": str(p.relative_to(_mr.ROOT)),
                                    "alt": (action.media_spec.get("alt_text") or "meme")[:240],
                                }
                                action.notes.append(
                                    f"meme_render OK: {action.media_spec.get('template_id')}"
                                )
                            elif produces == "meme":
                                action.notes.append("meme_render: no media_spec; killing draft")
                                action.post_draft = None
                                break
                            elif produces == "image" and action.media_spec:
                                from ..media import image_render as _ir
                                try:
                                    p = _ir.render_image(action.media_spec)
                                except _ir.ImageRenderError as e:
                                    action.notes.append(
                                        f"image_render: {e}; killing draft"
                                    )
                                    action.post_draft = None
                                    break
                                action.media = {
                                    "kind": "image",
                                    "path": str(p.relative_to(_ir.ROOT)),
                                    "alt": (action.media_spec.get("alt_text") or "image")[:240],
                                }
                                action.notes.append(
                                    f"image_render OK: {action.media_spec.get('archetype')}"
                                )
                            elif produces == "image":
                                action.notes.append("image_render: no media_spec; killing draft")
                                action.post_draft = None
                                break
                            elif produces == "clip_attached":
                                # Two paths:
                                #   (a) Legacy clip-derivative item (eagerly
                                #       rendered upstream): copy metrics.media.
                                #   (b) Insight item (cleaner architecture):
                                #       lazy-render the clip on demand from
                                #       (parent_episode_id, insight_id).
                                trig_metrics = item.get("metrics") or {}
                                if isinstance(trig_metrics, str):
                                    try:
                                        trig_metrics = json.loads(trig_metrics)
                                    except Exception:
                                        trig_metrics = {}
                                trig_media = trig_metrics.get("media")
                                if trig_media and trig_media.get("path"):
                                    action.media = {
                                        "kind": trig_media.get("kind", "video_clip"),
                                        "path": trig_media["path"],
                                        "duration_sec": trig_media.get("duration_sec"),
                                        "poster": trig_media.get("poster"),
                                    }
                                    action.notes.append("clip_attached: copied from trigger (legacy)")
                                elif trig_metrics.get("is_extracted_insight"):
                                    parent_id = item.get("parent_item_id")
                                    insight_id = item.get("item_id")
                                    if not parent_id:
                                        action.notes.append(
                                            "clip_attached: insight has no parent_item_id; killing draft"
                                        )
                                        action.post_draft = None
                                        break
                                    try:
                                        from ..discovery.podcast_clip_extractor import (
                                            render_clip_for_insight as _render_clip,
                                        )
                                        rr = _render_clip(parent_id, insight_id)
                                    except Exception as e:
                                        rr = {"ok": False, "error": f"render exc: {e!r}"[:120]}
                                    if rr.get("ok"):
                                        media_source = rr.get("media_source") or "audio"
                                        action.media = {
                                            "kind": "video_clip",
                                            "path": rr["media_path"],
                                            "duration_sec": rr.get("duration_sec"),
                                            "source": media_source,
                                            "yt_video_id": rr.get("yt_video_id"),
                                            "poster": None,
                                        }
                                        # When source=audio and we tried YT video first,
                                        # surface why YT fell through — was silent before.
                                        vfail = rr.get('video_fail_reason')
                                        vfail_note = (
                                            f", yt_skipped={vfail}"
                                            if (media_source == "audio" and vfail)
                                            else ""
                                        )
                                        action.notes.append(
                                            f"clip_attached: lazy-rendered "
                                            f"({rr.get('wall_s')}s, "
                                            f"cache={rr.get('from_cache')}, "
                                            f"source={media_source}{vfail_note})"
                                        )
                                    else:
                                        action.notes.append(
                                            f"clip_attached: lazy render failed — "
                                            f"{rr.get('error', '?')}; killing draft"
                                        )
                                        action.post_draft = None
                                        break
                                else:
                                    action.notes.append(
                                        "clip_attached: trigger has no media and is "
                                        "not a clippable insight; killing draft"
                                    )
                                    action.post_draft = None
                                    break
                        except Exception as e:
                            action.notes.append(f"media render error: {e!r}")
                            # Don't kill the draft on a render error for
                            # text-genre fallback safety — but do for the
                            # producing genres (text alone wouldn't make sense).
                            if produces in ("chart", "meme", "image", "clip_attached"):
                                action.post_draft = None
                                break

                        # ── UNIVERSAL TRIGGER-MEDIA ATTACHMENT ──
                        # Regardless of which GENRE fired (take, reaction,
                        # news_share, amplify_source, companion_take, etc.),
                        # if the trigger is an article on a capture-eligible
                        # domain OR a real Twitter post, attach a screenshot
                        # of the trigger as the post's media. The screenshot
                        # is NOT a genre — it's how Frame-B (and tweet-
                        # triggered) posts are RENDERED.
                        #
                        # Rules:
                        #   - skipped if the genre already attached its own
                        #     media (clip_share / chart_post / meme_post)
                        #   - article triggers: only when post_frame=='B'
                        #     (Frame-C standalone takes don't reference the
                        #     trigger so don't need the screenshot)
                        #   - twitter triggers: always (take/reaction on a
                        #     tweet is a reaction TO that tweet — show it)
                        #   - capture failures fall through silently to
                        #     LINK_ONLY (Frame-B link card / Twitter QT card
                        #     handles it)
                        if action.post_draft and not action.media:
                            try:
                                _maybe_attach_trigger_media(
                                    action=action,
                                    item=item,
                                    persona_id=persona.get("persona_id", ""),
                                )
                            except Exception as e:
                                action.notes.append(
                                    f"trigger_media: skipped — {type(e).__name__}: {str(e)[:120]}"
                                )

                        # Thread genre: extend with body tweets. If all body
                        # tweets fail audit, maybe_extend_thread() downgrades
                        # the genre to 'take' and strips the trailing 🧵 so
                        # the head doesn't ship as a "lonely thread marker".
                        if action.post_genre == "thread":
                            try:
                                from . import thread_tail as _tt
                                bundle_for_tt = {
                                    "title": title,
                                    "target_medium_samples": target_medium_samples,
                                    "persona_md": persona.get("persona_md", ""),
                                }
                                action.thread_tail_diag = _tt.maybe_extend_thread(
                                    action, action.post_draft, bundle_for_tt,
                                    n_body=4,
                                )
                                if action.thread_tail_diag.get("downgraded"):
                                    action.notes.append(
                                        "thread_tail: all body tweets failed audit; "
                                        "downgraded to 'take'"
                                    )
                                else:
                                    action.notes.append(
                                        f"thread_tail: shipped {action.thread_tail_diag['n_surviving']}"
                                        f"/{action.thread_tail_diag['n_generated']} body tweets"
                                    )
                            except Exception as e:
                                action.notes.append(f"thread_tail error: {e!r}")
                    break  # first DRAFT wins; don't keep trying other genres
                else:
                    action.notes.append(f"friction[{genre_id}]: {fd.reason_or_draft[:80]}")
            else:
                # No genre fired — record as PASS with the genres we tried
                action.post_decision = "PASS"

            if attempted_genres and not action.post_genre:
                action.notes.insert(0, f"genres tried: {','.join(attempted_genres)}")

        except Exception as e:
            action.notes.append(f"friction error: {e!r}")

    return action


# ── Stage 5: engagement on platform-feed posts (change 4) ──────────────────────

PLATFORM_TRIAGE_PROMPT = """You are {persona_title}. You see this post in your
platform feed (written by another user, not by you).

{fingerprint_block}

POST: {body}
ORIGINAL POSTER: @{original_author}{original_descriptor}

YOUR PERSONA SUMMARY: {persona_blurb}

Decide whether this post is even relevant to your interests and worldview enough to
consider engagement (upvote/repost/reply/quote). Most posts in your feed are
irrelevant noise — even when they're well-written.

Use the fingerprint + relationship block above as your prior:
  • A post by someone you actively reply-to or RT is more likely to be relevant.
  • A post by a stranger you don't follow is much more likely to be skipped.
  • The topic should match the kinds of things you engage with (not just
    things you've vaguely read about).

Respond with JSON only: {{"relevant": true|false, "why": "..."}}"""


PLATFORM_ENGAGEMENT_PROMPT = """You are {persona_title}. You found this platform post
relevant. Now decide cheap engagement actions WITHOUT writing your own framing —
would you upvote, repost (verbatim share, no comment), or save it?

The decision should reflect how YOU specifically engage on Twitter — not generic
"would a reasonable person like this". The fingerprint + relationship block
below describes your documented behavior; let that drive the call.

{fingerprint_block}

POST: {body}
ORIGINAL POSTER: @{original_author}{original_descriptor}

PERSONA: {persona_blurb}

Decision rules of thumb (informed by the fingerprint above — adjust):
  upvote: if the OP is a reply-target or RT-target of yours AND the post matches
    the topical register you engage with, upvote is plausible (~25-40%). If
    the OP is just a "follow_only" or a stranger, upvote rate drops sharply
    (~1-5%). Almost never on strangers unless the post is genuinely arresting.
  repost (RT, no comment): only when the OP is in your RT-target list AND the
    post is short/sharp/quotable. Otherwise default no.
  save: rare. Save only if you'd reach back for this concretely — not "this
    is interesting" but "I need this later".

If the relationship is STRANGER and the post doesn't strongly match your
documented interests, default ALL THREE to false — that's the real-Twitter rate
for accounts you don't follow.

Respond with JSON only:
{{"upvote": true|false, "repost": true|false, "save": true|false, "why": "..."}}"""


# We deliberately skip a separate "reply to platform post" cheap-step here. Replies
# in the simulation are short responses; the bar is similar to change-1's reply
# logic. For the change-4 calibration we focus on the high-leverage action: the
# quote-with-framing. A future pass can add platform-feed replies if needed.


def _render_stance_memory_for_qt(samples) -> str:
    """Compact stance-memory block for the QT path — 120c per snippet, tagged
    explicitly as 'POSITION ONLY, not a rhythm/length guide'. Substack-essay-
    shaped stance memories were biasing 80-140c QT framings toward essay
    rhythm; this constrains the model to read them as topical position only.
    """
    if not samples:
        return ""
    parts = ["YOUR PRIOR POSITION ON THIS TOPIC (from your own writing — POSITION ONLY,",
             "NOT a model for the QT framing's length, rhythm, or register; the framing",
             "must still be tweet-shaped):"]
    for i, s in enumerate(samples):
        body_clean = s.body.strip()
        if len(body_clean) > 120:
            body_clean = body_clean[:120].rsplit(" ", 1)[0] + " […]"
        platform_tag = f"[{s.platform}]" if s.platform else "[other]"
        parts.append(f"  {i+1}. {platform_tag} {body_clean}")
    return "\n".join(parts)


def decide_on_platform_post(
    post: dict,
    persona: dict,
    *,
    cheap_model: str = "claude-haiku-4-5-20251001",
    top_model: str = "claude-sonnet-4-6",
    consider_quote: bool = True,
    consider_reply: bool = True,
    popularity_alpha: float = 0.0,
    reply_tone: str | None = None,
) -> EngagementAction:
    """Engage with another persona's platform_post.

    This is the CROSS-PERSONA response surface — replies, QTs, and engagement
    actions targeted at posts authored by other personas in the simulation.
    Distinct from decide() which handles outside-world stream items.

    Flow:
      1. Triage — is this post even relevant to me? (cheap)
      2. Cheap engagement — upvote / repost (no-comment) / save? (cheap)
      3. Reply — short cross-persona reply via reply_router sub-modes
         (emoji_quip, joke_piggyback, product_question, terse_correction,
         substantive). MOST RESPONSES TO TWEETS ARE REPLIES, not QTs.
      4. Quote-with-framing — top-tier; QT only when persona has a sharp
         framing layer the original doesn't already contain.

    `post` should carry: post_id, persona_id (the OP), body, item_type, optionally
        triggered_by_item_id, triggered_by_title, persona_title (OP's title).
    """
    blurb = (persona.get("persona_blurb") or persona.get("persona_md", ""))[:1500]
    title = persona.get("title", "an online persona")
    target_medium_samples = persona.get("target_medium_samples", [])
    elsewhere_samples = persona.get("elsewhere_samples", [])

    # 2026-05-12 redesign: engagement decisions are now fingerprint-aware.
    # We compute the persona's relationship to the OP from their follow_graph
    # ONCE and reuse it across triage / engagement / reply / QT.
    #
    # The OP here is always another simulator persona (this function only
    # ever fires on platform_posts), so `op_is_platform_peer=True` — that
    # means "stranger" gets upgraded to "platform_peer" by default, since
    # the simulator's feed algorithm decided to surface this post. Real-
    # Twitter strangers (no follow_graph link) aren't fully ignored; they
    # behave like an algorithmic-feed discovery.
    from ..personas import engagement_fingerprint as _eng_fp
    fingerprint = persona.get("engagement_fingerprint") or {}
    follow_graph_record = persona.get("follow_graph") or {}
    op_handle_for_rel = post.get("persona_handle") or post.get("persona_id") or ""
    relationship = _eng_fp.relationship_to(
        op_handle_for_rel, follow_graph_record, op_is_platform_peer=True,
    )
    fingerprint_block = _eng_fp.render_fingerprint_block(
        fingerprint, relationship, op_handle_for_rel,
    ) or "(no engagement fingerprint available for this persona)"

    action = EngagementAction(item_id=post.get("post_id", ""), triage_relevant=False)
    action.quoted_post_id = post.get("post_id")

    body = (post.get("body") or "")[:1200]
    original_author = post.get("persona_handle") or post.get("persona_id") or "another user"
    original_descriptor = ""
    if post.get("persona_title"):
        original_descriptor = f" ({post['persona_title']})"

    if not body:
        return action

    # Deterministic short-circuit (no LLM call): only fires on TRUE strangers
    # (not in follow_graph AND not flagged as a platform peer — which in
    # practice means external-source items routed through this code path,
    # which doesn't currently happen). Platform peers proceed to the LLM
    # call because the simulator's feed algorithm decided to surface the
    # post — that's signal.
    import random as _rand
    is_stranger = (relationship.get("kind") == "stranger")
    if is_stranger and not fingerprint.get("engages_with_strangers", False):
        if _rand.random() > 0.02:
            action.notes.append("platform-triage: stranger short-circuit (no engagement)")
            return action

    # 1. Triage (fingerprint-aware prompt)
    triage_prompt = PLATFORM_TRIAGE_PROMPT.format(
        persona_title=title, body=body,
        original_author=original_author,
        original_descriptor=original_descriptor,
        persona_blurb=blurb,
        fingerprint_block=fingerprint_block,
    )
    if os.environ.get("USE_BERT_CLASSIFIERS") == "1":
        from . import bert_classifiers
        try:
            triage = bert_classifiers.predict_triage(triage_prompt)
        except Exception as e:
            action.notes.append(f"triage bert err: {e!r}")
            return action
    else:
        try:
            triage_text = _anthropic_call(triage_prompt, cheap_model, max_tokens=120)
        except Exception as e:
            action.notes.append(f"triage err: {e!r}")
            return action
        triage = _parse_json(triage_text)
    action.triage_relevant = bool(triage.get("relevant"))
    if not action.triage_relevant:
        action.notes.append(f"platform-triage: {triage.get('why', '')[:80]}")
        return action

    # 2. Cheap engagement — fingerprint-aware. Short-circuit only on TRUE
    # strangers (not platform peers, where the LLM call provides real
    # value because the algorithm-surfaced content might still match the
    # persona's interests).
    rel_kind = relationship.get("kind")
    if rel_kind == "stranger":
        action.upvote = (_rand.random() < 0.03)
        action.repost = False
        action.save = (_rand.random() < 0.005)
        action.notes.append("platform-eng: stranger deterministic prior")
    else:
        eng_prompt = PLATFORM_ENGAGEMENT_PROMPT.format(
            persona_title=title, body=body,
            original_author=original_author,
            original_descriptor=original_descriptor,
            persona_blurb=blurb,
            fingerprint_block=fingerprint_block,
        )
        if os.environ.get("USE_BERT_CLASSIFIERS") == "1":
            from . import bert_classifiers
            try:
                eng = bert_classifiers.predict_engagement(
                    eng_prompt, relationship_kind=rel_kind,
                )
            except Exception as e:
                action.notes.append(f"platform-eng bert err: {e!r}")
                eng = {}
        else:
            try:
                eng_text = _anthropic_call(eng_prompt, cheap_model, max_tokens=200)
            except Exception as e:
                action.notes.append(f"platform-eng err: {e!r}")
                eng_text = "{}"
            eng = _parse_json(eng_text)
        action.upvote = bool(eng.get("upvote"))
        action.repost = bool(eng.get("repost"))
        action.save = bool(eng.get("save"))

    # Popularity multiplier (Option C, platform-level power-law for likes).
    # When the LLM says "no upvote", give it a second chance proportional to
    # the post's existing upvote count: final_p = 0.05 * (1 + α·log(1+upv)).
    # When the LLM says "upvote", keep it — popularity only ADDS likes to
    # already-popular posts, never removes them from unpopular ones.
    if popularity_alpha > 0 and not action.upvote:
        import math as _math
        parent_upvotes = 0
        post_metrics = post.get("metrics")
        if isinstance(post_metrics, str):
            try:
                post_metrics = json.loads(post_metrics)
            except Exception:
                post_metrics = {}
        if isinstance(post_metrics, dict):
            try:
                parent_upvotes = int(post_metrics.get("upvotes") or 0)
            except Exception:
                parent_upvotes = 0
        if parent_upvotes > 0:
            base = 0.05
            boost = 1.0 + popularity_alpha * _math.log(1 + parent_upvotes)
            prob = min(1.0, base * boost)
            if _rand.random() < prob:
                action.upvote = True
                action.notes.append(
                    f"popularity-boost: upvotes={parent_upvotes}, "
                    f"p={prob:.3f}"
                )

    # 3. Reply via sub-mode router — cross-persona replies are valid (the
    # parent IS on the simulated platform). This is the OPPOSITE of the
    # outside-world flow in decide(), where replies make no sense.
    if consider_reply:
        from . import reply_router

        # Parent-reply saturation gate (added 2026-05-09 mirroring QT path):
        # iter5 audit showed 3 personas drafting near-identical lines on the
        # same @AmenZwa parent. Real Twitter parents do get many replies, but
        # the cheap-model convergence on identical observations is unrealistic.
        # We skip the router roll entirely with a probability that grows with
        # prior reply count on this parent.
        parent_post_id_for_reply = post.get("post_id", "")
        prior_reply_count = _parent_reply_saturation(parent_post_id_for_reply)
        # Soft cap: 0 prior → 1.0×, 2 prior → ~0.7×, 4 prior → ~0.5×, 6+ → ~0.3×
        # Looser than QT saturation (which uses 0.7 instead of 0.5) because
        # popular parents legitimately get more replies than QTs.
        reply_saturation_modifier = 1.0 / (1.0 + 0.5 * prior_reply_count)

        # Stage 7 — dual-effect chain saturation (depth-2+):
        # (a) A surfaced reply that has accumulated MANY children itself
        #     attracts MORE engagement (pile-on bonus). Real Twitter: when a
        #     reply is going viral under the OP, more people pile on. We
        #     boost the modifier by ×1.25 when prior_reply_count on the
        #     surfaced reply >= 3.
        # (b) The CONVERSATION as a whole gets saturated past a threshold:
        #     once a thread has >20 total replies in this run, fresh entry
        #     gets harder (modifier × 0.7) because there's a Schelling
        #     point feeling of "everything that could be said has been."
        post_depth_for_sat = int(post.get("depth") or 0)
        if post_depth_for_sat >= 1:
            children_count = _parent_reply_saturation(post.get("post_id", ""))
            if children_count >= 3:
                reply_saturation_modifier *= 1.25
            conv_id = post.get("conversation_id")
            conv_total = _conversation_reply_saturation(conv_id) if conv_id else 0
            if conv_total > 20:
                reply_saturation_modifier *= 0.7

        import random as _rand
        if _rand.random() > reply_saturation_modifier:
            action.notes.append(
                f"reply skipped: parent saturation "
                f"(prior_replies={prior_reply_count}, mod={reply_saturation_modifier:.2f})"
            )
        else:
            # Wrap the platform post into the item-shape reply_router expects.
            rr_item = {
                "body": body,
                "body_snippet": body,
                "author_handle": original_author,
                "title": "",
            }
            # Look up the OP's archetype so the router can gate
            # product_question (only fires when OP is brand or principal).
            op_persona_id = post.get("persona_id")
            op_archetype_id = None
            if op_persona_id:
                op_rec = persona_archetypes.load(op_persona_id) or {}
                op_archetype_id = op_rec.get("archetype")

            # Reply-chain context (2026-05-17 follow-on-reply system):
            # If the surfaced post is itself a reply (depth >= 1), the new
            # reply we're about to draft lives at depth+1. We also load the
            # ancestor chain (immediate parent → root) so the prompt can
            # show the model the conversational context, not just the
            # immediate parent.
            post_depth = int(post.get("depth") or 0)
            new_reply_depth = post_depth + 1
            ancestor_chain = _load_ancestor_chain(post) if post_depth >= 1 else None
            # OP-self-reply detection: if the persona we're replying AS is
            # the conversation root's author, this is OP responding to their
            # own thread. Use a different motivation gate downstream.
            is_op_self_reply = (
                post.get("root_author_persona_id") == persona.get("persona_id")
            )
            # Stage 6 — motivation classifier. Only fires at depth-2+ (when
            # the surfaced post is a reply, not a top-level post). The
            # classifier returns one of: engager_of_engager, tribe_defense,
            # quote_snipe, drive_by — drives submode/tone/PASS shaping in
            # pick_submode + can override the daily reply_tone.
            reply_motivation_label = None
            effective_reply_tone = reply_tone
            if post_depth >= 1 and not is_op_self_reply:
                from . import reply_motivation as _rm
                reply_motivation_label = _rm.classify_reply_motivation(
                    post=post,
                    persona_id=persona.get("persona_id", ""),
                    follow_graph_record=follow_graph_record,
                )
                # When a motivation strongly implies a tone (tribe_defense →
                # contrarian, quote_snipe → snarky), override the daily tone.
                # Engager_of_engager and drive_by leave the persona's tone
                # unchanged.
                tone_override = _rm.motivation_tone_override(reply_motivation_label)
                if tone_override:
                    effective_reply_tone = tone_override
            rr = reply_router.run_reply_router(
                persona_title=title,
                persona_archetype_id=persona.get("archetype_id"),
                item=rr_item,
                model=cheap_model,
                persona_md=persona.get("persona_md", ""),
                target_medium_samples=target_medium_samples,
                elsewhere_samples=elsewhere_samples,
                op_archetype_id=op_archetype_id,
                life_world_block=persona.get("life_world_block", ""),
                life_signal_density=persona.get("life_signal_density") or "medium",
                op_relationship=relationship,
                fingerprint=fingerprint,
                persona_id=persona.get("persona_id"),
                reply_tone=effective_reply_tone,
                thread_depth=new_reply_depth,
                ancestor_chain=ancestor_chain,
                is_op_self_reply=is_op_self_reply,
                reply_motivation=reply_motivation_label,
            )
            if rr.decision == "DRAFT" and rr.draft:
                action.reply_draft = rr.draft
                action.reply_submode = rr.submode
                action.notes.append(f"reply[{rr.submode}]: {rr.why[:80]}")
                _record_reply_drafted(parent_post_id_for_reply)
            elif rr.submode is not None:
                action.notes.append(f"reply[{rr.submode}] PASS: {rr.why[:80]}")

    # 4. Quote-with-framing (top-tier).
    #
    # Real Twitter: replies are 10-50× more common than QTs. The QT path was
    # always-attempting when consider_quote=True, producing 192 QTs vs 66
    # replies in our 100-persona run. Two corrections:
    #   (a) If the persona ALREADY DRAFTED a reply, skip QT — engaging the
    #       same post with both reply AND QT is unusual on real Twitter.
    #   (b) Even when no reply, apply a baseline ~70% PASS for QT — mirrors
    #       reply_router's pass_weight, makes QT genuinely rare.
    if not consider_quote:
        return action
    if action.reply_draft:
        action.notes.append("QT skipped: already replied to this post")
        return action

    # Motivated QT-vs-reply gate (item #10 of realism overhaul) —
    # replace pure random with a follower-tier-aware heuristic.
    # On real Twitter, QT vs reply has motivation: people QT when they want
    # their followers to see the parent + their take (so QT is more useful
    # the bigger the persona's audience and the smaller the OP's). They reply
    # when they want to talk TO the OP. Approximation:
    #   - persona's own follower tier scales QT attempt rate (bigger audience
    #     → more reason to QT vs. reply)
    #   - OP being already-large (mega/macro) reduces QT (their post already
    #     reaches; the persona's QT adds little visibility)
    #   - parent body looking dunk-bait (named-entity, opinionated stat)
    #     boosts QT
    import random as _rand
    persona_tier = persona.get("follower_tier") or "micro"
    op_persona_id_for_tier = post.get("persona_id")
    op_tier = "micro"
    if op_persona_id_for_tier:
        op_rec = persona_archetypes.load(op_persona_id_for_tier) or {}
        op_tier = op_rec.get("follower_tier") or persona_archetypes.follower_tier_for(
            op_rec.get("audience_size")
        )

    # Hard caps (item #5, 2026-05-09):
    #   - per-persona daily QT cap (real macros do 1-3/day)
    #   - per-parent QT saturation downweight (when 8 personas already QT'd
    #     the same post with similar takes, the 9th is artifact noise)
    persona_id_for_cap = persona.get("persona_id") or persona.get("pid", "")
    capped, current_qt_count = _persona_qt_cap_reached(persona_id_for_cap, persona_tier)
    if capped:
        action.notes.append(
            f"QT skipped: persona daily cap reached ({current_qt_count} drafted, "
            f"tier={persona_tier})"
        )
        return action
    parent_post_id = post.get("post_id", "")
    parent_qt_count = _parent_qt_saturation(parent_post_id)
    # Parent saturation downweight: 0 prior → no change, 2 prior → ×0.5,
    # 4 prior → ×0.25, 6+ prior → ×0.1. Real Twitter QT inflow tapers
    # similarly because the marginal new-take signal drops.
    parent_saturation_modifier = max(0.1, 1.0 / (1.0 + 0.7 * parent_qt_count))

    # Base QT-attempt rate by persona's own tier (calibrated against the cohort
    # observation that QT was producing ~31% of attempts; we want ~25% baseline,
    # then up/down by op_tier).
    tier_base = {"sub_1k": 0.15, "micro": 0.25, "mid": 0.30,
                 "macro": 0.35, "mega": 0.40}.get(persona_tier, 0.20)
    op_modifier = {"sub_1k": 1.4, "micro": 1.2, "mid": 1.0,
                   "macro": 0.7, "mega": 0.5}.get(op_tier, 1.0)
    body_lower = body.lower()
    item_modifier = 1.0
    if any(c.isdigit() for c in body) or any(k in body_lower for k in (
        "the real", "is just", "is not", "imo", "honestly", "i'll bet", "i bet",
    )):
        # Opinionated / dunk-bait — more reason to QT
        item_modifier = 1.3
    qt_attempt_rate = min(0.75, tier_base * op_modifier * item_modifier
                            * parent_saturation_modifier)
    if _rand.random() > qt_attempt_rate:
        action.notes.append(
            f"QT skipped: tier-aware PASS (persona_tier={persona_tier} "
            f"op_tier={op_tier} parent_qt_count={parent_qt_count} "
            f"rate={qt_attempt_rate:.2f})"
        )
        return action

    try:
        # Build voice-signal blocks (same as originating decide())
        # Quote framings work in any cluster; use topic-agnostic exemplars and
        # bias toward short/medium length since framings are short.
        # NOTE: this generic exemplar block is now only used as fallback inside
        # the per-genre loop below. Each candidate genre fetches its own
        # genre-stratified exemplars so a `dunk` framing sees real dunks, not
        # the generic Tech-Twitter wide bag (which biases toward analyst-take
        # register and produces essay-shape QTs).
        n_target = len(target_medium_samples)
        exemplar_rows = voice_corpus.get_platform_voice_exemplars(
            n=10 if n_target == 0 else 8,
            topical_clusters=None,
        )
        if n_target == 0:
            short_med = [r for r in exemplar_rows if r["length_class"] in ("short", "medium")]
            if len(short_med) >= 6:
                exemplar_rows = short_med[:8]
        exemplar_block = voice_corpus.render_exemplars_for_prompt(exemplar_rows)

        register_dir = ""
        persona_register: str | None = None
        try:
            profile = translation_anchors.detect_persona_register(
                samples=elsewhere_samples + target_medium_samples,
            )
            if profile is not None:
                persona_register = profile.register
            register_dir = translation_anchors.register_directive(profile)
        except Exception:
            pass

        # Archetype hint for QT framings (parallel to the originating-decide path).
        archetype = persona_archetypes.get(
            persona.get("archetype_id") or persona_archetypes.DEFAULT_ARCHETYPE_ID
        )
        if archetype.register_hint and archetype.id != "generalist":
            ar_directive = f"ARCHETYPE [{archetype.label}]: {archetype.register_hint}"
            register_dir = f"{register_dir}\n  - {ar_directive}" if register_dir else ar_directive

        anchors_block = _anchors_block_for_persona(
            persona.get("persona_id", ""),
            persona_register=persona_register,
        )

        # Genre selection for the framing layer.
        # We use the persona's distribution but RESTRICT to genres that make sense
        # as a quote framing (news_share doesn't, since the QT itself surfaces the
        # original; thread heads also don't make sense as quote framings).
        distribution = _persona_genre_distribution(persona).distribution
        distribution = persona_archetypes.apply_archetype_to_distribution(
            archetype_id=archetype.id,
            base_distribution=distribution,
        )
        framing_genre_pool = {
            gid: w for gid, w in distribution.items()
            if gid in ("reaction", "take", "dunk", "shitpost", "appreciation", "sincere_question")
        }
        # QT-genre rebalancing (item #9 of realism overhaul) — calibrated against
        # the real Twitter QT distribution. In the cohort_run50_v5 run,
        # sincere_question was 24% of QT drafts vs ~10% in real data; dunks were
        # under-produced (2/29) for shitposter/anon archetypes that dunk a lot.
        # 0.6× lands sincere_question at ~10% rather than ~0%.
        framing_genre_pool["sincere_question"] = framing_genre_pool.get("sincere_question", 0.0) * 0.6
        framing_genre_pool["take"] = framing_genre_pool.get("take", 0.0) * 1.2
        framing_genre_pool["reaction"] = framing_genre_pool.get("reaction", 0.0) * 1.2
        if archetype.id in ("shitposter", "anon_intellectual"):
            framing_genre_pool["dunk"] = framing_genre_pool.get("dunk", 0.0) * 2.0
            framing_genre_pool["shitpost"] = framing_genre_pool.get("shitpost", 0.0) * 1.5
        if archetype.id == "brand":
            framing_genre_pool["appreciation"] = framing_genre_pool.get("appreciation", 0.0) * 1.5
            framing_genre_pool["dunk"] = framing_genre_pool.get("dunk", 0.0) * 0.3

        # Item-shape boosts for the QUOTED post — short post leans reaction;
        # opinionated post leans take/dunk.
        body_lower = body.lower()
        if len(body) < 120:
            framing_genre_pool["reaction"] = framing_genre_pool.get("reaction", 0.0) * 1.4
        if any(k in body_lower for k in ("imo", "honestly", "the real", "is just", "is not")):
            framing_genre_pool["take"] = framing_genre_pool.get("take", 0.0) * 1.2
            framing_genre_pool["dunk"] = framing_genre_pool.get("dunk", 0.0) * 1.2
        ranked = sorted(framing_genre_pool.items(), key=lambda kv: kv[1], reverse=True)
        candidate_framings = [gid for gid, _ in ranked[:2]]

        # Stance memory for the QUOTE flow: search the persona's prior writing
        # relevant to the QUOTED POST'S topic (not the persona's own item).
        # Item #8 of realism overhaul — cap snippets at ~120c and tag them as
        # POSITION ONLY (not rhythm guide). Substack-essay-shaped stance
        # memories were leaking essay rhythm into 80-140c QT framings.
        stance_samples = stance_memory.retrieve_stance_memory(
            item={"title": "", "body": body},  # use quoted body as the topic anchor
            target_medium_samples=target_medium_samples,
            elsewhere_samples=elsewhere_samples,
            n=2,
        )
        stance_block = _render_stance_memory_for_qt(stance_samples)

        for genre_id in candidate_framings:
            # Per-genre exemplar retrieval (item #2 of realism overhaul) — pull
            # real corpus posts tagged with this exact genre so the model's
            # "what should this look like" anchor is shape-matched. Falls back
            # to the generic exemplar_block when the genre pool is too thin.
            genre_rows = voice_corpus.get_platform_voice_exemplars(
                n=8, topical_clusters=None, genre=genre_id,
            )
            if len(genre_rows) >= 4:
                genre_exemplar_block = voice_corpus.render_exemplars_for_prompt(genre_rows)
            else:
                genre_exemplar_block = exemplar_block
            try:
                fd = run_quote_friction(
                    persona_md=persona.get("persona_md", ""),
                    persona_title=title,
                    elsewhere_samples=elsewhere_samples,
                    target_medium_samples=target_medium_samples,
                    platform_exemplars=genre_exemplar_block,
                    quoted_post=post,
                    genre_id=genre_id,
                    archetype_anchors_block=anchors_block,
                    register_directive=register_dir,
                    stance_memory_block=stance_block,
                    model=top_model,
                )
            except Exception as e:
                action.notes.append(f"quote-friction[{genre_id}] err: {e!r}")
                continue
            # Capture top-tier token usage so cost reporting works.
            action.top_input_tokens += fd.input_tokens
            action.top_output_tokens += fd.output_tokens
            action.top_cache_creation_tokens += fd.cache_creation_input_tokens
            action.top_cache_read_tokens += fd.cache_read_input_tokens
            if fd.decision == "DRAFT":
                action.quote_decision = "DRAFT"
                action.quote_draft = fd.reason_or_draft
                action.quote_genre = genre_id
                vc = run_voice_check(
                    fd.reason_or_draft,
                    target_medium_samples=target_medium_samples,
                    elsewhere_samples=elsewhere_samples,
                    platform_exemplars_block=genre_exemplar_block,
                    genre_id=genre_id,
                    model=cheap_model,
                )
                action.voice_check_verdict = vc.verdict
                action.lexical_audit = lexical_audit(fd.reason_or_draft, genre=genre_id)
                if vc.verdict == "off":
                    action.notes.append(f"quote voice_check: OFF — {';'.join(vc.reasons)[:120]}")
                    action.quote_draft = None
                elif not action.lexical_audit["passed"]:
                    action.notes.append(
                        f"quote lexical_audit: ban-list hit {action.lexical_audit['ban_list_hits']}"
                    )
                    action.quote_draft = None
                else:
                    # QT survived all filters — record for the persona-cap and
                    # parent-saturation counters so subsequent personas seeing
                    # this same parent see a higher saturation count.
                    _record_qt_drafted(persona_id_for_cap, parent_post_id)
                break
            else:
                action.notes.append(f"quote-friction[{genre_id}]: {fd.reason_or_draft[:80]}")
        else:
            action.quote_decision = "PASS"

    except Exception as e:
        action.notes.append(f"quote step err: {e!r}")

    return action


# ── Ambient post generator (2026-05-11 realism overhaul) ──────────────────────
#
# Real Twitter is full of "ambient" posts that aren't reactive to anything
# specific — "good morning", "headed to the gym", "kid said something funny
# today". These don't pass through triage / engagement (there's no trigger
# item to be relevant to); they fire from the persona's life-world directly.
#
# The ambient path:
#   1. Skip triage/engagement/reply
#   2. Bypass the 3-friction-gate prior (gates are for analytic posts)
#   3. Use only experience-family genres (mundane_observation,
#      lived_anecdote, witnessed_thing, household_log, vibe_log,
#      career_moment) — NOT personal_reaction (that requires a stream item
#      to react to with life-world flavor)
#   4. Anchor entirely in the persona's life-world block
#
# Calibration: real Twitter has ~5-15% of posts as ambient (no detectable
# trigger). At ~5K personas × 1-3 ambient draws/day with friction passing
# 30-50% of those, ambient ships ~2-7K posts/day across the network.

_AMBIENT_TRIGGER_ITEM_PREFIX = "ambient"


def _ambient_synthetic_item(persona_id: str, sim_date: str, idx: int) -> dict:
    """Construct a synthetic 'item' for the ambient pass. The friction prompt
    needs SOMETHING in `item` (title/body/source_id are read by frame logic),
    so we supply a sentinel item that the prompt's is_ambient=True path will
    suppress in the user-text intro section.
    """
    return {
        "item_id": f"{_AMBIENT_TRIGGER_ITEM_PREFIX}:{persona_id}:{sim_date}:{idx}",
        "source_id": "ambient:internal",
        "title": "",
        "body": "",
        "body_snippet": "",
        "score": 0.0,
        "metrics": {},
    }


def decide_ambient(persona: dict, *, sim_date: str, n: int = 2,
                   top_model: str = "claude-sonnet-4-6",
                   voice_model: str | None = None,
                   cheap_model: str = "claude-haiku-4-5-20251001") -> list[EngagementAction]:
    """Generate up to n ambient experience posts for this persona.

    Returns a list of EngagementAction (most often shorter than n — many
    ambient passes legitimately PASS).

    Eligibility:
      - With timeline cloud present: any persona is eligible. Low-life-
        signal personas only get the analytic ambient pool (take /
        sincere_question / reaction); the cloud supplies their topics.
      - Without timeline cloud: only life_signal_density ∈ {medium, high}
        personas run, and only on the experience family.
    """
    from . import life_world_audit as _lwa_mod  # noqa
    from ..discovery import timeline_cloud as _tc

    life_density = persona.get("life_signal_density") or "medium"
    life_world_block = persona.get("life_world_block", "")
    cloud_items = persona.get("timeline_cloud") or []
    has_cloud = bool(cloud_items)

    # Eligibility gate. Without a cloud, fall back to original behavior:
    # low-density / empty-life-world personas don't run.
    if not has_cloud:
        if life_density == "low" or not life_world_block:
            return []

    title = persona.get("title", "an online persona")
    persona_md = persona.get("persona_md", "")
    target_medium_samples = persona.get("target_medium_samples", [])
    elsewhere_samples = persona.get("elsewhere_samples", [])
    archetype_id = persona.get("archetype_id") or persona_archetypes.DEFAULT_ARCHETYPE_ID

    # Pick ambient genres for this persona. Ambient pool excludes
    # personal_reaction (needs a trigger) — leaves the pure-texture genres.
    base_distribution = _persona_genre_distribution(persona).distribution
    distribution = persona_archetypes.apply_archetype_to_distribution(
        archetype_id=archetype_id,
        base_distribution=base_distribution,
    )
    actions: list[EngagementAction] = []
    persona_id = persona.get("persona_id", "")

    # Pre-render the timeline-cloud block ONCE if present (sample + format).
    # The same cloud sample is used across all `n` ambient draws — they're
    # the same persona reading the same feed today.
    cloud_block_text = ""
    if has_cloud:
        sampled = _tc.sample(cloud_items, k=30, per_author_cap=2)
        cloud_block_text = _tc.render_for_prompt(
            sampled, follow_graph=persona.get("follow_graph") or {},
        )

    for idx in range(n):
        item = _ambient_synthetic_item(persona_id, sim_date, idx)
        action = EngagementAction(item_id=item["item_id"], triage_relevant=True)
        # Per-pass: pick one ambient genre weighted by persona distribution.
        candidates = genres.candidate_genres_for_item(
            distribution=distribution, item=item, n=1,
            tweet_role="mainstream",
            has_stance_memory=False,
            has_fact_pool=False,
            has_cluster_context=False,
            life_signal_density=life_density,
            is_ambient=True,
            has_timeline_cloud=has_cloud,
        )
        if not candidates:
            action.post_decision = "PASS"
            action.notes.append("ambient: no eligible experience genres for this persona")
            actions.append(action)
            continue
        genre_id = candidates[0]
        try:
            from . import voice_corpus  # local import to avoid circular
            exemplar_block = voice_corpus.render_exemplars_for_prompt(
                item, topic_filter=None, genre=genre_id,
            )
        except Exception:
            exemplar_block = ""
        try:
            fd = run_friction_prompt(
                persona_md=persona_md,
                persona_title=title,
                elsewhere_samples=elsewhere_samples,
                target_medium_samples=target_medium_samples,
                platform_exemplars=exemplar_block,
                archetype_anchors_block="",
                register_directive="",
                stance_memory_block="",
                cluster_context_block="",
                fact_pool_block="",
                today_events_block="",
                named_cast_block="",
                life_world_block=life_world_block,
                timeline_cloud_block=cloud_block_text,
                persona_genre_voice_block=_genre_voice_block_for(persona, genre_id),
                is_ambient=True,
                item=item,
                genre_id=genre_id,
                frame="C",
                model=top_model,
            )
        except Exception as e:
            action.notes.append(f"ambient friction err: {e!r}")
            actions.append(action)
            continue
        action.top_input_tokens += fd.input_tokens
        action.top_output_tokens += fd.output_tokens
        action.top_cache_creation_tokens += fd.cache_creation_input_tokens
        action.top_cache_read_tokens += fd.cache_read_input_tokens
        if fd.decision == "DRAFT":
            action.post_decision = "DRAFT"
            action.post_draft = fd.reason_or_draft
            action.post_genre = genre_id
            action.post_frame = "C"
            vc = run_voice_check(
                fd.reason_or_draft,
                target_medium_samples=target_medium_samples,
                elsewhere_samples=elsewhere_samples,
                platform_exemplars_block=exemplar_block,
                genre_id=genre_id,
                persona_title=title,
                model=voice_model or cheap_model,
            )
            action.top_input_tokens += vc.input_tokens
            action.top_output_tokens += vc.output_tokens
            action.voice_check_verdict = vc.verdict
            action.lexical_audit = lexical_audit(fd.reason_or_draft, genre=genre_id)
            if vc.verdict == "off":
                action.notes.append(f"ambient voice_check: OFF — {';'.join(vc.reasons)[:120]}")
                action.post_draft = None
            elif not action.lexical_audit.get("passed", True):
                action.notes.append(
                    f"ambient lexical_audit: ban-list hit {action.lexical_audit.get('ban_list_hits', [])}"
                )
                action.post_draft = None
            else:
                # Life-world coherence audit — same guardrail as the reactive
                # path. Ambient drafts only fire on experience genres so the
                # audit is always relevant.
                try:
                    from . import life_world_audit as _lwa
                    lwa = _lwa.audit_life_world_coherence(
                        draft=action.post_draft,
                        life_world_block=life_world_block,
                        genre_id=genre_id,
                        model=cheap_model,
                    )
                    action.notes.append(
                        f"ambient life_world_audit: {'COHERENT' if lwa.coherent else 'INCOHERENT'}"
                        + (f" — {lwa.reason}" if lwa.reason else "")
                    )
                    if not lwa.coherent:
                        action.post_draft = None
                except Exception as e:
                    action.notes.append(f"ambient life_world_audit err: {e!r}")
        else:
            action.post_decision = "PASS"
            action.notes.append(f"ambient friction[{genre_id}]: {fd.reason_or_draft[:80]}")
        actions.append(action)

    return actions


# ── Source-bucketed budget allocator (2026-05-12 v6) ──────────────────────────
#
# Real Twitter users post in a distribution that matches their documented
# behavior on each content type. A video-publisher persona who posts 80%
# podcast clips on real Twitter should produce 80% clip_share output in
# the simulator. The OLD flow (decide() per-item with archetype weights)
# only biased genre selection per item — it didn't ENFORCE that the
# persona's daily portfolio matches their post_origin_dist.
#
# decide_for_persona_budgeted() takes:
#   - persona bundle (with engagement_fingerprint + genre_voice loaded)
#   - the persona's full stream (items tagged with source_pool)
#   - a daily post budget (default 8 attempts; can be persona-specific)
#
# Allocates the budget across (reactive vs ambient) × (source pool), then
# iterates items within each pool in score order, running friction with
# the pool's default genre. First DRAFT wins the slot; PASS → try next.
# Cost-capped at N attempts per slot.
#
# Ambient buckets (image_or_meme, standalone_text, vibe_log, etc.) go
# through decide_ambient with the n derived from the persona's split.


# Map persona's post_origin_dist buckets → stream source_pool + simulator genre
ORIGIN_TO_POOL_AND_GENRE: dict[str, tuple[str, str]] = {
    # Reactive buckets — pull items from the corresponding source_pool
    "quote_tweet":     ("cloud",    "take"),         # QT a cloud tweet — genre is take/reaction on Twitter sources
    "reply":           ("cloud",    "take"),         # replies routed via Phase B's reply_router
    "podcast_clip":    ("podcasts", "clip_share"),
    "chart_share":     ("charts",   "chart_post"),
    "article_share":   ("articles", "amplify_source"),
    # Ambient buckets — no stream pool; generated via decide_ambient
    "image_or_meme":   ("ambient",  "meme_post"),
    "standalone_text": ("ambient",  "take"),
}


def _allocate_slots(budget: int, dist: dict[str, float]) -> dict[str, int]:
    """Allocate `budget` integer slots across buckets weighted by dist.
    Sum of returned values == budget (or ≤ budget if dist is empty).

    Uses largest-remainder rounding so the allocation is exact even when
    the budget is small and the distribution has fractional shares.
    """
    if not dist or budget <= 0:
        return {}
    total_weight = sum(dist.values()) or 1.0
    raw = {k: (v / total_weight) * budget for k, v in dist.items()}
    floored = {k: int(v) for k, v in raw.items()}
    n_assigned = sum(floored.values())
    remainder = budget - n_assigned
    # Distribute remainder by largest fractional part
    fractional = sorted(
        ((raw[k] - floored[k], k) for k in raw),
        reverse=True,
    )
    for i in range(remainder):
        _, k = fractional[i % len(fractional)]
        floored[k] = floored[k] + 1
    return floored


def _poisson_sample(lam: float, *, rng: random.Random | None = None) -> int:
    """Knuth Poisson sampler. Used to draw a per-day post count from the
    persona's empirical posts_per_day_observed. Realistic long tail:
    most days produce 0-2 around a mean of ~1.5, rare days produce 6+.
    """
    if lam <= 0:
        return 0
    rng = rng or random
    import math
    L = math.exp(-lam)
    k = 0
    p = 1.0
    while p > L and k < 200:  # 200 is far above any sensible posts/day
        k += 1
        p *= rng.random()
    return k - 1


def compute_today_budget(persona: dict, sim_date: str,
                          *, rate_cap: float = 4.0) -> dict:
    """Reproduce the per-(persona, day) Poisson budget draw and the per-bucket
    slot allocation that decide_for_persona_budgeted would do. Exposed so the
    backfill flow (Phase A2) can compute "how many QT slots SHOULD this persona
    have produced today?" using the same seed.

    Returns: {
        "daily_post_budget": int,
        "reactive_slots":  dict[origin_bucket → int],
        "ambient_slots":   dict[origin_bucket → int],
    }
    """
    fp = persona.get("engagement_fingerprint") or {}
    lam_raw = float(fp.get("posts_per_day_observed") or 0.0)
    lam = min(rate_cap, lam_raw)
    seed_key = f"{persona.get('persona_id','?')}:{sim_date}"
    rng = random.Random(seed_key)
    daily_budget = _poisson_sample(lam, rng=rng)
    ra_split = fp.get("reactive_ambient_split") or {"reactive": 0.7, "ambient": 0.3}
    origin_dist = fp.get("post_origin_dist") or {}
    n_reactive = max(0, round(daily_budget * ra_split.get("reactive", 0.7)))
    n_ambient = max(0, daily_budget - n_reactive)
    reactive_origins = {k: v for k, v in origin_dist.items()
                         if ORIGIN_TO_POOL_AND_GENRE.get(k, ("", ""))[0] != "ambient"}
    ambient_origins = {k: v for k, v in origin_dist.items()
                        if ORIGIN_TO_POOL_AND_GENRE.get(k, ("", ""))[0] == "ambient"}
    return {
        "daily_post_budget": daily_budget,
        "reactive_slots": _allocate_slots(n_reactive, reactive_origins),
        "ambient_slots":  _allocate_slots(n_ambient, ambient_origins),
    }


def decide_for_persona_budgeted(
    persona: dict,
    stream_items: list[dict],
    *,
    sim_date: str,
    daily_post_budget: int | None = None,
    max_attempts_per_slot: int = 2,
    cheap_model: str = "claude-haiku-4-5-20251001",
    top_model: str = "claude-sonnet-4-6",
    voice_model: str | None = None,
    rate_cap: float = 4.0,
    skip_buckets: set[str] | None = None,
    only_buckets: set[str] | None = None,
) -> list[EngagementAction]:
    """Source-bucketed engagement: compute a per-pool budget from the
    persona's documented post_origin_dist + reactive_ambient_split,
    then iterate each pool's items in score order to fill each slot.

    `daily_post_budget`:
      - None (default): Poisson-sample today's budget from the persona's
        empirical `posts_per_day_observed` on their engagement_fingerprint.
        Realistic long tail (most personas: 0-3 posts; rare days: more).
      - int: use as a fixed ceiling for every persona (legacy behavior).
    `max_attempts_per_slot`:
      Per slot, try this many items before giving up. Default 2 — a real
      user posts on the first compelling thing they see, not after 6
      attempts to find one. Higher values produce overposting.
    `rate_cap`:
      Caps the Poisson lambda (i.e. the persona's *mean* rate), not the
      draw. Our corpus is biased toward power-posters (Apify returns the
      most-recent 200 items, which for active accounts is ~20 days of
      posts → 10/day). Capping lambda at 4 prevents that tail from
      driving cohort-mean output. Individual high-volume days can still
      exceed the cap via the Poisson tail.
    `skip_buckets`:
      Origin buckets to exclude from this run (e.g. {"quote_tweet", "reply"}
      in Phase A1 so QTs route through Phase B's cohort feed instead of
      Phase A's cloud pool). Remaining buckets' weights get renormalized
      so the total budget stays the same.
    `only_buckets`:
      Inverse of skip — restrict allocation to these buckets only
      (e.g. {"quote_tweet"} in Phase A2 backfill, where `daily_post_budget`
      is the per-persona QT shortfall computed from Phase B output).
      When set, ra_split is bypassed and the budget is allocated entirely
      to the named buckets (matched to reactive/ambient by their genre map).

    Returns a flat list of EngagementActions (some PASS, some DRAFT).
    """
    fingerprint = persona.get("engagement_fingerprint") or {}
    ra_split = fingerprint.get("reactive_ambient_split") or {"reactive": 0.7, "ambient": 0.3}
    origin_dist = fingerprint.get("post_origin_dist") or {}

    # Lever 1 — derive today's budget from the persona's empirical rate
    # via Poisson(lambda=posts_per_day_observed) unless explicitly overridden.
    if daily_post_budget is None:
        lam_raw = float(fingerprint.get("posts_per_day_observed") or 0.0)
        lam = min(rate_cap, lam_raw)  # compress power-user tail
        # Seed per (persona_id, sim_date) so same day → same draw, but
        # different days produce different volumes — that's the realism.
        seed_key = f"{persona.get('persona_id','?')}:{sim_date}"
        rng = random.Random(seed_key)
        daily_post_budget = _poisson_sample(lam, rng=rng)

    # Apply skip / only filtering to origin_dist before allocation
    if skip_buckets:
        origin_dist = {k: v for k, v in origin_dist.items() if k not in skip_buckets}
    if only_buckets:
        origin_dist = {k: v for k, v in origin_dist.items() if k in only_buckets}

    reactive_origins = {k: v for k, v in origin_dist.items()
                         if ORIGIN_TO_POOL_AND_GENRE.get(k, ("", ""))[0] != "ambient"}
    ambient_origins = {k: v for k, v in origin_dist.items()
                        if ORIGIN_TO_POOL_AND_GENRE.get(k, ("", ""))[0] == "ambient"}

    if only_buckets:
        # Backfill mode: bypass ra_split. Allocate the entire budget to the
        # named buckets, splitting between reactive and ambient by their
        # documented weight within the filtered set.
        if reactive_origins and not ambient_origins:
            n_reactive_total, n_ambient_total = daily_post_budget, 0
        elif ambient_origins and not reactive_origins:
            n_reactive_total, n_ambient_total = 0, daily_post_budget
        else:
            r_weight = sum(reactive_origins.values())
            a_weight = sum(ambient_origins.values())
            tot = r_weight + a_weight or 1.0
            n_reactive_total = round(daily_post_budget * (r_weight / tot))
            n_ambient_total = daily_post_budget - n_reactive_total
    else:
        n_reactive_total = max(0, round(daily_post_budget * ra_split.get("reactive", 0.7)))
        n_ambient_total = max(0, daily_post_budget - n_reactive_total)

    # Per-pool slot allocations
    reactive_slots = _allocate_slots(n_reactive_total, reactive_origins)
    ambient_slots = _allocate_slots(n_ambient_total, ambient_origins)

    # Group stream items by source_pool, sorted by score desc
    by_pool: dict[str, list[dict]] = {}
    for it in stream_items:
        pool = it.get("source_pool") or "cloud"
        by_pool.setdefault(pool, []).append(it)
    for pool, items in by_pool.items():
        items.sort(key=lambda r: -float(r.get("score") or 0))

    actions: list[EngagementAction] = []

    # ── Reactive iteration: walk each origin bucket, fill slots ──
    for origin_bucket, n_slots in sorted(reactive_slots.items(), key=lambda kv: -kv[1]):
        if n_slots <= 0:
            continue
        pool_name, default_genre = ORIGIN_TO_POOL_AND_GENRE.get(origin_bucket, ("cloud", "take"))
        pool_items = by_pool.get(pool_name, [])
        if not pool_items:
            continue
        # For each slot in this bucket, try up to max_attempts_per_slot items
        item_idx = 0
        for slot_n in range(n_slots):
            slot_filled = False
            attempts_in_slot = 0
            while item_idx < len(pool_items) and attempts_in_slot < max_attempts_per_slot:
                item = pool_items[item_idx]
                item_idx += 1
                attempts_in_slot += 1
                # Use decide() but lock the genre to the pool's default by
                # constructing a synthetic single-genre persona distribution.
                # Simpler: call run_friction_prompt directly with the chosen
                # genre, mirroring what decide() does internally.
                action = _run_friction_for_item(
                    persona=persona,
                    item=item,
                    genre_id=default_genre,
                    origin_bucket=origin_bucket,
                    pool_name=pool_name,
                    cheap_model=cheap_model,
                    top_model=top_model,
                    voice_model=voice_model,
                )
                actions.append(action)
                if action.post_decision == "DRAFT" and action.post_draft:
                    slot_filled = True
                    break
            if not slot_filled:
                # Note the unfilled slot for diagnostics
                actions.append(_make_unfilled_slot_note(origin_bucket, pool_name, n_slots, slot_n))

    # ── Ambient iteration: split n_ambient_total across ambient origins ──
    if n_ambient_total > 0:
        # decide_ambient already supports n; we call it once with the
        # combined ambient count. The genre selection within decide_ambient
        # uses the persona's distribution, which will lean toward
        # standalone_text / image_or_meme as the fingerprint indicates.
        try:
            ambient_actions = decide_ambient(
                persona, sim_date=sim_date, n=n_ambient_total,
                top_model=top_model, voice_model=voice_model, cheap_model=cheap_model,
            )
            actions.extend(ambient_actions)
        except Exception as e:
            placeholder = EngagementAction(item_id=f"ambient_err:{persona.get('persona_id','?')}",
                                            triage_relevant=False)
            placeholder.notes.append(f"ambient batch err: {e!r}")
            actions.append(placeholder)

    return actions


def _make_unfilled_slot_note(origin_bucket: str, pool_name: str,
                              total_slots: int, slot_n: int) -> EngagementAction:
    a = EngagementAction(
        item_id=f"unfilled:{origin_bucket}:{slot_n}",
        triage_relevant=False,
    )
    a.post_decision = "PASS"
    a.notes.append(
        f"slot unfilled ({origin_bucket} → pool={pool_name}, "
        f"slot {slot_n+1}/{total_slots})"
    )
    return a


def _run_friction_for_item(
    *, persona: dict, item: dict, genre_id: str,
    origin_bucket: str, pool_name: str,
    cheap_model: str, top_model: str, voice_model: str | None,
) -> EngagementAction:
    """Run the friction prompt for a single (item, genre) pair with all
    the bells (voice check, lexical audit, life-world audit, standalone
    check, comedy check, trigger-media attachment). Mirrors the inner
    loop of decide() but with the genre pre-selected by the source-pool
    allocator instead of candidate_genres_for_item."""
    from ..sim import voice_corpus
    from .friction import run_friction_prompt
    from . import life_world_audit as _lwa

    title = persona.get("title", "an online persona")
    persona_md = persona.get("persona_md", "")
    target_medium_samples = persona.get("target_medium_samples", [])
    elsewhere_samples = persona.get("elsewhere_samples", [])
    persona_id = persona.get("persona_id", "")

    action = EngagementAction(item_id=item.get("item_id", ""), triage_relevant=True)
    action.post_genre = genre_id

    # Frame routing — articles + podcasts + charts use Frame B (the source
    # is shown). Cloud (twitter QT) uses Frame B too on twitter sources.
    # Everything else defaults to C.
    source_id = (item.get("source_id") or "").lower()
    if pool_name == "cloud" and source_id.startswith("twitter:"):
        frame = "B"
    elif pool_name in {"articles", "podcasts", "charts"}:
        frame = "B"
    else:
        frame = "C"
    action.post_frame = frame

    # Per-genre voice block (Phase 5 — automatic via existing helper)
    voice_block = _genre_voice_block_for(persona, genre_id, top_k=6)

    # Topic / fact / cluster / events / cast bundles — same as decide()
    src_cluster = voice_corpus.source_cluster(item.get("source_id"))
    topic_filter = [src_cluster] if src_cluster else None
    n_target = len(target_medium_samples)
    try:
        exemplar_block = voice_corpus.render_exemplars_for_prompt(
            item, topic_filter=topic_filter, n=8, genre=genre_id,
        )
    except Exception:
        exemplar_block = ""

    # Run friction — single attempt per item (slot loop handles re-tries
    # via different items, not retries on the same item).
    try:
        fd = run_friction_prompt(
            persona_md=persona_md, persona_title=title,
            elsewhere_samples=elsewhere_samples,
            target_medium_samples=target_medium_samples,
            platform_exemplars=exemplar_block,
            archetype_anchors_block="",
            register_directive="",
            stance_memory_block="",
            cluster_context_block="",
            fact_pool_block="",
            today_events_block="",
            named_cast_block="",
            life_world_block=persona.get("life_world_block", ""),
            timeline_cloud_block="",
            persona_genre_voice_block=voice_block,
            item=item,
            genre_id=genre_id,
            frame=frame,
            model=top_model,
        )
    except Exception as e:
        action.post_decision = "PASS"
        action.notes.append(f"friction err: {e!r}")
        return action

    action.top_input_tokens += fd.input_tokens
    action.top_output_tokens += fd.output_tokens
    action.top_cache_creation_tokens += fd.cache_creation_input_tokens
    action.top_cache_read_tokens += fd.cache_read_input_tokens

    if fd.decision != "DRAFT" or not fd.reason_or_draft:
        action.post_decision = "PASS"
        action.notes.append(f"friction[{genre_id}]: {fd.reason_or_draft[:80]}")
        return action

    action.post_decision = "DRAFT"
    action.post_draft = fd.reason_or_draft
    action.post_shape = fd.shape
    action.media_spec = fd.media_spec

    # Voice check
    try:
        vc = run_voice_check(
            fd.reason_or_draft,
            target_medium_samples=target_medium_samples,
            elsewhere_samples=elsewhere_samples,
            platform_exemplars_block=exemplar_block,
            genre_id=genre_id,
            persona_title=title,
            model=voice_model or cheap_model,
        )
        action.voice_check_verdict = vc.verdict
        if vc.verdict == "off":
            action.notes.append(f"voice_check: OFF — {';'.join(vc.reasons)[:120]}")
            action.post_draft = None
            return action
    except Exception:
        pass

    # Lexical audit
    action.lexical_audit = lexical_audit(fd.reason_or_draft, genre=genre_id)
    if not action.lexical_audit.get("passed", True):
        action.notes.append(
            f"lexical_audit: ban-list hit {action.lexical_audit.get('ban_list_hits', [])}"
        )
        action.post_draft = None
        return action

    # Life-world audit for experience genres
    from ..sim import genres as _genres
    if _genres.is_experience_genre(genre_id):
        try:
            lwa = _lwa.audit_life_world_coherence(
                draft=action.post_draft,
                life_world_block=persona.get("life_world_block", ""),
                genre_id=genre_id,
                model=cheap_model,
            )
            action.notes.append(
                f"life_world_audit: {'COHERENT' if lwa.coherent else 'INCOHERENT'}"
                + (f" — {lwa.reason}" if lwa.reason else "")
            )
            if not lwa.coherent:
                action.post_draft = None
                return action
        except Exception as e:
            action.notes.append(f"life_world_audit err: {e!r}")

    # Trigger-media attachment (Frame B mostly)
    if action.post_draft and not action.media:
        try:
            _maybe_attach_trigger_media(
                action=action, item=item, persona_id=persona_id,
            )
        except Exception:
            pass

    action.notes.append(f"slot[{origin_bucket}→{pool_name}]: filled")
    return action
