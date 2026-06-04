"""
Stage 4.2 — The friction prompt + voice generation + voice-check + ban-list.

The friction prompt is the core anti-doing-bias mechanism (master plan §7.2). Posting
is socially expensive by default; THREE gates must ALL fire to override that:

  (a) The persona has a sharp, specific stance not already obvious from the item.
  (b) Given their public stances on this topic, they would lose face by staying silent.
  (c) Posting adds information their followers wouldn't already know.

If even one fails: PASS. Otherwise: DRAFT.

Voice = Identity × Medium × Context (change 1 of the Stage 4-5 refactor). The
generator therefore conditions on three voice signals, not one:

  1. PERSONA: who the user is (full multi-platform doc).
  2. YOUR VOICE ON THIS PLATFORM: target-medium anchor — the persona's own posts on
     the simulated platform (e.g. their Twitter samples) if available. This is the
     primary voice signal when present.
  3. YOUR VOICE ELSEWHERE: the persona's writing on other platforms (HN, Reddit,
     Substack). Useful for personality + stances; the model is explicitly told NOT
     to inherit medium register from this block (else HN-comments-on-Twitter).
  4. HOW CONTENT WORKS ON THIS PLATFORM: curated exemplars from
     platform_voice_corpus, topic-matched to the item. Defines the medium.

If (2) is empty (persona has no target-medium history), the prompt makes that
explicit and instructs the model to derive medium register from (4).

Voice-check (separate cheap-model pass) compares the draft against medium-anchored
samples when available, otherwise against platform exemplars; the question it asks
is "could THIS person plausibly post this on THIS platform" — both halves matter.

Lexical audit: deterministic regex over ban-list + burstiness check vs. samples.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .. import config
from ..sim import platform_identity as pid
from ..sim import genres as _genres


def _persona_md_chars() -> int:
    """How many characters of persona_md to include in friction prompts.

    Default 4000. Override via env var for world-model A/B testing.
    """
    try:
        return int(os.environ.get("FRICTION_PERSONA_MD_CHARS", "4000"))
    except Exception:
        return 4000


# ── Anthropic prompt-cache helpers ─────────────────────────────────────────────
#
# Sonnet 4.6 calls use prompt caching to avoid re-paying for the large stable
# prefix on every friction draft. Two cache breakpoints:
#
#   system[0] — GLOBAL stable: anti-pattern block + writing-rules header.
#               Identical across every friction call on every persona.
#   system[1] — PER-PERSONA stable: persona doc + voice samples + archetype.
#               Identical across all friction calls for ONE persona within a
#               5-min window. Sample selection is deterministic per-persona
#               so the block is byte-stable across calls.
#
# Per-call content (item, genre, frame intro, exemplars, stance memory) is
# sent as the user message, never cached.

_GLOBAL_WRITING_HEADER_TMPL = """PLATFORM: {platform_description}

{anti_pattern_block}

GENERAL WRITING RULES (apply to every draft you produce):

  - Voice = Identity × Medium. Take WHO you are from the persona doc + samples
    above. Take HOW posts work HERE from the platform examples in each call.
  - SINGLE THOUGHT RULE (default — overridden by some genres). Default to ONE
    clause. If a genre's MULTI-CLAUSE OVERRIDE notice appears in the per-call
    user message, that genre is allowed multi-clause output; otherwise prefer
    one clause. If you're writing two complete sentences, ask whether the
    second one is doing real work or just balancing the first.
  - LENGTH IS PERMISSION, NOT REQUIREMENT. The genre length band is a budget,
    not a target. Real reactions are often 1-5 words ("huh", "called it",
    "lol of course"); real news_share framings are often under 30 chars.
    Going much shorter than the floor is fine when the genre demands brevity;
    going over the ceiling is only allowed when every clause carries new
    information density.

  - BIFURCATED FIRST-PERSON RULE (default — see EXPERIENCE-GENRE OVERRIDE
    in per-call user message for the relaxed variant). Two distinct uses of "I":
      ALLOWED — EPISTEMIC: "I think", "I keep noticing", "I'd bet", "I'm not
      sure", "I want to flag", "I argued [in stance memory]", "I now think".
      These describe positions, not lived events. Honest for an agent.
      FORBIDDEN — EMBODIED: "I went to", "I built", "I shipped", "I met",
      "I felt", "I saw [in person]", "I'm 22 and...", "today I noticed
      [in my life]". These claim physical experience this persona cannot
      honestly have. Even if a genre asks for first-person, it is the
      epistemic kind only.
    EXCEPTION — when the per-call user message includes an EXPERIENCE-GENRE
    OVERRIDE block, the EMBODIED ban is conditionally relaxed for that
    draft: embodied first-person becomes allowed PROVIDED it draws from a
    documented scene/anchor in the LIFE-WORLD block. See that block in
    each call. Embodied claims outside the documented life-world remain
    forbidden in all genres.

  - Do NOT open with "Honestly," / "Look," / "I'll be the first to admit" /
    "It's striking how" / "What I find interesting" — LLM-flavored throat-
    clearing.
  - Do NOT close with shrug-aphorisms ("nothing new under the sun", "shocker",
    "classic", "we'll see", "🤷", "go figure").
  - Do NOT use the LLM-ism ban list:
        {ban_list_summary}
  - Drafts that exhibit LLM patterns will be killed by an automated audit
    before publication, so revising until it passes is wasted work — get it
    right on the first draft, or PASS.

Output exactly one of:
  PASS
  <single sentence why>
or:
  DRAFT
  <your post>
"""


def _hash_persona(persona_md: str, persona_title: str) -> str:
    """Deterministic seed for per-persona random sampling so the cached block
    is byte-stable across friction calls within a session."""
    h = hashlib.md5()
    h.update(persona_title.encode("utf-8", errors="ignore"))
    h.update(b"\x00")
    h.update(persona_md[:1000].encode("utf-8", errors="ignore"))
    return h.hexdigest()


def _build_global_block() -> str:
    """The cacheable global-stable system block. Same content for every call."""
    ban_list_summary = ", ".join(
        [p.strip("\\b").replace("\\b", "") for p in LLM_ISMS[:10]]
    ) + ", …"
    return _GLOBAL_WRITING_HEADER_TMPL.format(
        platform_description=pid.PLATFORM_DESCRIPTION,
        anti_pattern_block=_ANTI_PATTERN_BLOCK,
        ban_list_summary=ban_list_summary,
    )


def _build_persona_block(*, persona_title: str, persona_md: str,
                         elsewhere_samples: list[str],
                         target_medium_samples: list[str],
                         archetype_anchors_block: str,
                         register_directive: str) -> str:
    """The cacheable per-persona system block. Sample selection is
    deterministic per-persona so the string is byte-stable across calls."""
    seed = _hash_persona(persona_md, persona_title)
    rng = random.Random(seed)
    elsewhere_pick = rng.sample(elsewhere_samples, k=min(2, len(elsewhere_samples))) \
        if elsewhere_samples else []
    target_pick = rng.sample(target_medium_samples, k=min(8, len(target_medium_samples))) \
        if target_medium_samples else []

    elsewhere_block = _format_samples_block(elsewhere_pick, label="elsewhere", max_chars=250)
    target_block = _format_samples_block(target_pick, label=pid.SIMULATED_PLATFORM_NAME)
    has_target = bool(target_pick)

    target_intro = (
        f"You have {len(target_medium_samples)} sample(s) on {pid.SIMULATED_PLATFORM_NAME}; "
        f"{len(target_pick)} are shown here. THESE ARE THE PRIMARY VOICE SIGNAL — match them first."
        if has_target else
        f"NONE-AVAILABLE — this persona has no posts yet on {pid.SIMULATED_PLATFORM_NAME}. "
        f"The platform examples in each call are now your ONLY source for medium shape; lean on them."
    )
    medium_directive = (
        "The target-medium samples above show how THIS person posts on this platform. "
        "Match their shape (length, sentence count, register, tics) first; the platform "
        "examples in each call are corroboration."
        if has_target else
        "Because the persona has no target-medium samples, you MUST take the medium shape "
        "(length, cadence, register, structure) from the platform examples in each call. "
        "Do NOT infer medium shape from the elsewhere samples — different platforms."
    )
    if register_directive:
        medium_directive = medium_directive + "\n  - " + register_directive

    archetype_block_text = archetype_anchors_block or (
        "(no archetype-matched anchors above similarity threshold — fall back to the "
        "platform examples in each call for medium calibration)"
    )

    return (
        f"You are {persona_title}, posting on {pid.SIMULATED_PLATFORM_NAME}.\n\n"
        f"PERSONA — who you are (background, stances, expertise, taste):\n{persona_md[:_persona_md_chars()]}\n\n"
        f"YOUR VOICE ON {pid.SIMULATED_PLATFORM_NAME.upper()} — your own past posts on this platform.\n"
        f"{target_intro}\n{target_block}\n\n"
        f"YOUR VOICE ELSEWHERE — your writing on other platforms (HN comments, Reddit threads,\n"
        f"Substack essays, etc.). These tell you the person's PERSONALITY, stances, register,\n"
        f"diction, and tics. They DO NOT tell you the medium shape — those samples are from\n"
        f"different platforms. If you copy their LENGTH, SENTENCE STRUCTURE, or PARAGRAPHING\n"
        f"here, the post will read as out of place.\n{elsewhere_block}\n\n"
        f"ARCHETYPE-ON-{pid.SIMULATED_PLATFORM_NAME.upper()} — real {pid.SIMULATED_PLATFORM_NAME} posts from\n"
        f"public accounts whose interest profile matches yours most closely. Use these to\n"
        f"calibrate length, structure, register, and what 'your kind of person' sounds like\n"
        f"posting here. Do not imitate any one of them — triangulate.\n{archetype_block_text}\n\n"
        f"MEDIUM DIRECTIVE: {medium_directive}\n"
    )


def _resolve_item_body_for_prompt(item: dict, *, max_chars: int = 1200) -> str:
    """Pick the richest available body text for the friction prompt.

    For clip items, prefer `metrics.clip_full_context` (the full insight
    bundle — TITLE + SUMMARY + CLAIM, ~1500 chars) over the short clip body
    (~200 chars: TITLE + QUOTE + CONTEXT). The clip is the rendered version
    of an underlying insight; the friction prompt deserves the same rich
    context an insight post would get, plus implicit knowledge that the
    audience will see a video card."""
    metrics = item.get("metrics")
    if isinstance(metrics, str) and metrics:
        try:
            metrics = json.loads(metrics)
        except Exception:
            metrics = {}
    elif not isinstance(metrics, dict):
        metrics = {}
    if metrics.get("is_extracted_clip"):
        ctx = metrics.get("clip_full_context")
        if ctx:
            return str(ctx)[:max_chars]
    body = item.get("body") or item.get("body_snippet") or ""
    return str(body)[:max_chars]


def _item_metrics(item: dict) -> dict:
    """Return item.metrics as a dict (or {}). Tolerates JSON string storage."""
    m = item.get("metrics")
    if isinstance(m, str) and m:
        try: m = json.loads(m)
        except Exception: m = {}
    elif not isinstance(m, dict):
        m = {}
    return m or {}


def _is_clip_share_eligible(item: dict) -> bool:
    """True if the item is a clip-derivative or an extracted-insight that the
    lazy clip-renderer can turn into a video clip at engagement time."""
    m = _item_metrics(item)
    return bool(m.get("is_extracted_clip") or m.get("is_extracted_insight"))


def _build_clip_card_block(item: dict) -> str:
    """Render the CLIP CARD block for the friction prompt. Empty string when
    the item isn't clip-eligible. Reads structured `metrics.attribution`,
    `metrics.show_name`, `metrics.episode_summary`, `metrics.sibling_insights`,
    `metrics.hook_text` / `metrics.source_quote` to build a payload the model
    can lean on without inventing speakers or co-host claims.

    The block is structured so the model can quote attribution facts without
    paraphrasing or guessing — and so the rules in the genre directive
    ('lead with the speaker name when CLIP CARD names one') have a concrete
    referent to point at."""
    m = _item_metrics(item)
    if not (m.get("is_extracted_clip") or m.get("is_extracted_insight")):
        return ""

    attribution = m.get("attribution") or {}
    show = (m.get("show_name") or attribution.get("show_clean_name")
            or m.get("parent_episode_title", "")).strip()
    show_clean = (attribution.get("show_clean_name") or show).strip()
    episode_title = m.get("parent_episode_title") or item.get("title") or ""
    speaker = (attribution.get("named_speaker") or "").strip()
    role = attribution.get("speaker_role") or "unknown"
    hosts = attribution.get("host_names") or []
    guests = attribution.get("guest_names") or []

    # The verbatim audio that will play in the clip — different keys
    # depending on whether this is an insight or a clip-derivative item.
    hook = (m.get("hook_text") or m.get("source_quote") or "").strip()

    siblings = m.get("sibling_insights") or []
    episode_summary = (m.get("episode_summary") or "").strip()

    lines = [
        "──────────────────────────────────────────────────────────────────────────",
        "CLIP CARD — what your audience sees and hears (NOT a tweet they wrote;",
        "this is the rendered media card that will be attached to your post):",
        "",
        f"  SHOW: {show_clean or '(unknown show)'}",
        f"  EPISODE: {episode_title[:160] or '(unknown episode)'}",
    ]
    if hosts:
        lines.append(f"  HOST(S): {', '.join(hosts[:3])}")
    if guests:
        lines.append(f"  GUEST(S): {', '.join(guests[:3])}")
    if speaker:
        lines.append(f"  SPEAKER ON THIS QUOTE: {speaker} ({role})")
    else:
        lines.append("  SPEAKER ON THIS QUOTE: not identified — do NOT invent a name.")
    if hook:
        lines.append("")
        lines.append(f'  VERBATIM AUDIO (~30–50s, captions burned in): "{hook[:380]}"')

    if episode_summary:
        lines.append("")
        lines.append("  CONVERSATION CONTEXT (the episode the clip came from):")
        lines.append(f"  {episode_summary[:600]}")

    if siblings:
        lines.append("")
        lines.append("  OTHER POINTS RAISED IN THE SAME EPISODE (not in the clip,")
        lines.append("  available for your framing if relevant):")
        for s in siblings[:4]:
            cl = (s.get("claim") or "").strip()
            if not cl: continue
            lines.append(f"    • {cl[:240]}")

    lines.extend([
        "",
        "RULES THE CLIP CARD IMPOSES ON YOUR DRAFT:",
        "  - The audience CAN hear the speaker. You may quote ≤12 words verbatim",
        "    in ATTRIBUTED_LEDE shape only, with the speaker named.",
        "  - You are a CONSUMER of this clip. You did NOT host the show, did NOT",
        "    interview the guest, did NOT attend the recording. NEVER write 'we",
        "    discussed', 'I had X on', 'I asked X', or any first-person claim",
        "    of involvement — those are creator-side framings and auto-fail.",
        "  - When SPEAKER is named above, use third-person attribution to lead",
        "    your post: '<name> says/argues/explains/traces/maps...'. This",
        "    matches how real Tech-Twitter consumer-side clip-shares read.",
        "  - When SPEAKER is 'not identified', do NOT invent one. Use a PIVOT",
        "    that names the claim itself, with no fabricated attribution.",
        "  - Names you use MUST appear above. Do not invent Twitter @-handles.",
        "──────────────────────────────────────────────────────────────────────────",
    ])
    return "\n".join(lines)


_EXPERIENCE_FAMILY_OVERRIDE_BLOCK = """\
════════════════════════════════════════════════════════════════════════════
EXPERIENCE-GENRE OVERRIDE — read this before applying the global rules:

This genre is in the EXPERIENCE FAMILY (mundane_observation, lived_anecdote,
personal_reaction, witnessed_thing, career_moment, household_log, vibe_log).
For these genres SOME global rules are CONDITIONALLY relaxed; others stay.

RELAXED FOR EXPERIENCE GENRES:
  - BIFURCATED FIRST-PERSON RULE is partially lifted. Embodied first-person
    ("I went / I built / I felt / my kid / our place") is ALLOWED here —
    but ONLY when the incident draws on a documented scene/anchor in the
    LIFE-WORLD block below. Embodied claims OUTSIDE the documented life-
    world remain forbidden.
  - The THREE FRICTION GATES (sharp specific stance / silence-cost /
    adds-new-info) do NOT apply. Experience posts add no information by
    design; their realism comes from being in-character texture.
  - FRAME-C "tweet must be ABOUT A TOPIC, NOT ABOUT THE TRIGGER" rule is
    suspended — experience posts can be ambient (about your day) and do
    not need to be about the stream item. The trigger may have nudged
    the moment, or may be unrelated; either is fine.

WHAT STAYS BANNED IN EXPERIENCE GENRES:
  - Anecdote-as-evidence: incidents used as load-bearing premises in an
    argument ("we shipped X last quarter, which proves Y"). Strip the
    "which proves" or PASS. The texture stands alone.
  - Naming a real specific employer/school/client. The LIFE-WORLD uses
    SHAPES ("a mid-sized fintech"); preserve them in the post.
  - Inventing scenes/anchors NOT in the LIFE-WORLD. If the persona's
    life-world has no kids, no household_log about kids. If no commute,
    no witnessed_thing on the subway. Coherence is the load-bearing
    guardrail; it will be audited downstream.
  - Builder-flex shape ("just shipped X, took N hours") unless the
    life-world explicitly identifies the persona as an indie/solo
    founder. Big-co PMs do not post like indie hackers.
  - LLM-tells: the compression-pivot family, the "X isn't Y. It's Z"
    shape, the "X — Y, anyway" shrug close, the "honestly," opener. The
    full ban list still applies.

If the LIFE-WORLD block below is empty or marks life_signal_density=low,
PASS — this persona has no honest pathway to the experience register.
════════════════════════════════════════════════════════════════════════════
"""


def _build_per_call_user_text(*, frame: str, item: dict, genre, platform_exemplars: str,
                              stance_memory_block: str,
                              cluster_context_block: str = "",
                              fact_pool_block: str = "",
                              today_events_block: str = "",
                              named_cast_block: str = "",
                              chosen_meme_template: str | None = None,
                              life_world_block: str = "",
                              timeline_cloud_block: str = "",
                              persona_genre_voice_block: str = "",
                              is_ambient: bool = False) -> str:
    """The per-call user message — item + genre + frame-specific intro +
    platform exemplars + stance memory + context bundle + output spec.

    The context bundle (cluster_context, fact_pool, today_events) is
    item #4 of the realism overhaul: it gives the model real material to
    triangulate against instead of forcing single-trigger compression."""
    g_min, g_max = genre.length_band
    item_title = item.get("title") or ""
    item_body = _resolve_item_body_for_prompt(item, max_chars=1200)
    item_source = item.get("source_id") or ""
    item_url = item.get("url") or ""

    if frame == "B":
        # Frame B covers two source-shape variants:
        #   - Article/blog/podcast/paper sources: URL renders as a LINK CARD
        #     (title + source + image)
        #   - Broadcast Twitter sources (sama, OpenAI, karpathy, etc.): URL
        #     renders as an EMBEDDED TWEET (author handle + tweet text)
        # The friction logic is the same; the model just needs to know
        # which kind of card the audience will see.
        is_twitter_qt = item_source.startswith("twitter:")
        if is_twitter_qt:
            twitter_handle = item_source.split(":", 1)[1] if ":" in item_source else "this account"
            card_descr = (
                f"The URL embeds @{twitter_handle}'s tweet (the audience sees the "
                f"original tweet's text + author handle attached). Your framing is "
                f"a QUOTE-LAYER on top of @{twitter_handle}'s tweet."
            )
            trigger_label = f"THE QUOTED TWEET (by @{twitter_handle})"
        else:
            card_descr = (
                "The URL renders as a link card with the article's title, "
                "source, and image attached, so your audience already SEES "
                "what the article is. Your framing is a FLAG, not a summary."
            )
            trigger_label = "THE TRIGGER ARTICLE"
        intro = (
            f"You're considering writing a LINK-SHARE tweet. {card_descr}\n\n"
            f"{trigger_label}:\n"
            f"TITLE: {item_title}\n"
            f"SOURCE: {item_source}\n"
            f"URL: {item_url}\n"
            f"EXCERPT: {item_body}\n\n"
            f"FRAME-B SPECIFIC BAR (in addition to genre bar below):\n"
            f"  1. SHORT BY DEFAULT, but the framing must STAND ALONE. A stranger seeing your\n"
            f"     framing without the link card must still get a complete thought. 'called it'\n"
            f"     and 'huh' don't survive that test — they need the card to mean anything.\n"
            f"  2. NO ARTICLE-SUMMARY VOICE. If your framing line could be the article's own\n"
            f"     subtitle, you've over-summarized.\n"
            f"  3. NO RECOMMENDER PHRASES — 'worth a read', 'worth watching', 'the part worth\n"
            f"     X', '[Author] on why Y'.\n"
            f"  4. NO HEADLINE-PARAPHRASE OPENING. Don't start with proper-noun + past-tense\n"
            f"     verb that reads like a Reuters lede.\n"
            f"  5. The URL goes in the post automatically. Do NOT paste the URL into your draft.\n"
        )
    else:
        descriptor = _source_descriptor(item_source)
        # clip_share exception: when the trigger is a clip-eligible item AND
        # the active genre is clip_share, the audience CAN hear the audio.
        # The default Frame-C rules ("don't quote from it / don't refer back")
        # are written for items the audience can't see — they actively
        # mis-fit clip_share. We swap in clip-share-aware framing.
        is_clip_share = (
            getattr(genre, "id", "") == "clip_share"
            and _is_clip_share_eligible(item)
        )
        if is_clip_share:
            intro = (
                f"You're considering writing a CLIP-SHARE tweet. A 30-50s podcast\n"
                f"clip will be attached to your post — captions burned in, audio\n"
                f"playing for anyone who taps. The audience CAN hear what's said\n"
                f"and CAN see the show/episode card. Your post is a SHORT FRAMING\n"
                f"LAYER on top of that clip.\n\n"
                f"The clip came from {item_source}{descriptor}. Structured details\n"
                f"about the speaker, host, episode, and conversation context appear\n"
                f"in the CLIP CARD block below — read it carefully and lean on it.\n\n"
                f"INSIGHT BUNDLE (the underlying claim/quote the clip carries —\n"
                f"this is your input; the audience will hear the verbatim audio,\n"
                f"not this prose summary):\n"
                f"TITLE: {item_title}\n"
                f"BODY: {item_body}\n\n"
                f"CLIP-SHARE FRAME RULES (override the generic Frame-C rules\n"
                f"because the audience here CAN see/hear the trigger):\n"
                f"  (a) Third-person attribution is ALLOWED and encouraged when\n"
                f"      the CLIP CARD names a speaker. Lead with their name.\n"
                f"  (b) ≤12-word verbatim quotes (in '\"\"' marks, attributed to\n"
                f"      the named speaker) are allowed in ATTRIBUTED_LEDE shape.\n"
                f"  (c) PRONOUN ANTECEDENTS pointing into the clip ARE OK because\n"
                f"      the audience can see/hear the clip — but only AFTER you\n"
                f"      name the speaker or claim once.\n"
                f"  (d) NO first-person 'I'/'we' claims of involvement. The persona\n"
                f"      is a CONSUMER, not the host or guest. NEVER 'we discussed',\n"
                f"      'I had X on', 'on this episode we'.\n"
                f"  (e) NO chapter timestamp lists. Only show creators post those.\n"
                f"  (f) NO recommender phrases ('worth a listen', 'must-listen').\n"
            )
        else:
            is_media_genre = getattr(genre, "id", "") in {"image_post", "meme_post"}
            if is_media_genre:
                # Media genres are exempt from the strictest Frame-C rules
                # (no proper-noun openers, no pronoun antecedents in the
                # item, no naming the topic). Memes name targets and react
                # to current events — that's the form. The remaining rule
                # is anti-RECAP: don't paraphrase the article body.
                intro = (
                    f"You read this item earlier today. The audience did not read it,\n"
                    f"but it's nudging your thinking — and you're considering a meme\n"
                    f"about the topic it raised.\n\n"
                    f"The item came from {item_source}{descriptor}.\n\n"
                    f"WHAT YOU READ (input — use as a stance trigger, not a script to recap):\n"
                    f"TITLE: {item_title}\n"
                    f"BODY: {item_body}\n\n"
                    f"FRAME-C RULES FOR MEDIA GENRES (relaxed from the text-post version):\n"
                    f"  • NAMING THE TARGET IS FINE. Memes can mention Trump, OpenAI, vibe\n"
                    f"    coding, the labs, agentic AI, Claude, Anthropic, sama, elon, etc.\n"
                    f"    Universal targets are part of the form.\n"
                    f"  • REFERENCING THE TOPIC IS FINE. Memes are reactions to current\n"
                    f"    events. The image+caption combo is the joke; pretending you read\n"
                    f"    nothing is hostile to the genre.\n"
                    f"  • WHAT IS STILL FORBIDDEN: paraphrasing the article's content as\n"
                    f"    your tweet ('Bloomberg reports X said Y…'), pulling unattributed\n"
                    f"    quoted phrases the reader can't place, or framings that read as\n"
                    f"    'here's what happened in the article'.\n"
                    f"  • Apply the GENRE-SPECIFIC RULES below for the actual joke shape.\n"
                )
            else:
                intro = (
                    f"You read this item earlier today. It's input that may have nudged your\n"
                    f"thinking, BUT YOUR AUDIENCE DID NOT READ IT. They will see your tweet floating\n"
                    f"in their feed with no antecedent. Your tweet has to make sense on its own.\n\n"
                    f"The item came from {item_source}{descriptor}.\n\n"
                    f"WHAT YOU READ (input only — do not respond to this as if it were a tweet your\n"
                    f"audience saw; do not summarize it; do not quote from it; do not refer back to it):\n"
                    f"TITLE: {item_title}\n"
                    f"BODY: {item_body}\n\n"
                    f"FRAME-C HARD RULES — your tweet must be ABOUT A TOPIC, NOT ABOUT THE TRIGGER.\n"
                    f"  (a) NO ARTICLE-SHAPED OPENERS. If it starts with proper-noun + past-tense verb,\n"
                    f"      you're writing about the article. Lead with your opinion or observation.\n"
                    f"  (b) NO SUMMARY-LIKE CLAUSES. Anything that only makes sense to someone who'd\n"
                    f"      read the trigger fails the standalone test.\n"
                    f"  (c) NO PRONOUN ANTECEDENTS that live in the item. 'this', 'that', 'the X' must\n"
                    f"      refer to something a stranger could reconstruct from the tweet alone.\n"
                    f"  (d) NO READ-AND-RECAP shape — if it sounds like a 'gist' summary, PASS.\n"
                )

    # ── Context bundle (item #4) ──
    # The model needs real material to triangulate against, not just one
    # trigger. We surface (in order):
    #   - today_events: what conversation the persona is joining (cluster-level
    #     headlines from the last 24-72h)
    #   - cluster_context: the persona's own recent stream slice on this topic
    #     — these are the items the persona has actually been reading
    #   - fact_pool: extracted citable figures/dates from cluster items, so
    #     the model can reference real numbers instead of inventing aphorisms
    bundle_blocks = []
    if today_events_block:
        bundle_blocks.append(today_events_block)
    if cluster_context_block:
        bundle_blocks.append(cluster_context_block)
    if fact_pool_block:
        bundle_blocks.append(fact_pool_block)
    if named_cast_block:
        bundle_blocks.append(named_cast_block)
    context_bundle = "\n\n".join(bundle_blocks)
    if context_bundle:
        bundle_section = (
            "────────────────────────────────────────────────────────────────────────────────\n"
            "CONTEXT BUNDLE — what the conversation has been doing on this topic, the\n"
            "specific items YOU have been reading, and the verbatim figures available to\n"
            "cite. Use this material:\n"
            "  - If a real pattern exists across the cluster_context items + the trigger\n"
            "    + the fact_pool, you can SYNTHESIZE: name the pattern with concrete\n"
            "    numbers/dates from the fact_pool. This is your strongest move.\n"
            "  - If the trigger is one of many recent items saying the same thing, that's\n"
            "    a sign the take is already obvious — PASS instead of restating.\n"
            "  - If you cite a number/date/named entity, take it VERBATIM from the\n"
            "    fact_pool — never invent or paraphrase a figure.\n"
            "  - The cluster_context shows what's been in YOUR feed; never claim to have\n"
            "    'just seen' or 'witnessed' something; you read it, that's the limit.\n\n"
            f"{context_bundle}\n\n"
            "────────────────────────────────────────────────────────────────────────────────\n\n"
        )
    else:
        bundle_section = ""

    # ── Per-genre rule overrides (item #6) ──
    # Each genre carries `must_contain_rules` — a multi-line block of
    # genre-specific HARD RULES that override or supplement the global
    # writing rules. We inject this prominently right after the genre's
    # generation_directive so the model encounters it before the bar text.
    genre_rules = getattr(genre, "must_contain_rules", "") or ""
    genre_rules_section = (
        f"GENRE-SPECIFIC HARD RULES for {genre.id.upper()}:\n{genre_rules}\n\n"
        if genre_rules.strip() else ""
    )
    # Multi-clause notice — if the genre is one whose structure REQUIRES
    # multi-clause output (pattern_aggregation, update_position, thread),
    # explicitly note that the global SINGLE-THOUGHT default is suspended.
    multi_clause_notice = ""
    if getattr(genre, "allow_multi_clause", False):
        multi_clause_notice = (
            "MULTI-CLAUSE OVERRIDE: this genre requires multi-clause structure. "
            "The global SINGLE-THOUGHT RULE is suspended for this draft. Use as "
            "many clauses / lines as the genre needs — but every clause must carry "
            "real information.\n\n"
        )

    # ── Media output spec (chart_post / meme_post / clip_share) ──
    # For genres that attach media to the post, the friction prompt's output
    # spec is extended: in addition to PASS / DRAFT + body text, the model
    # must emit a MEDIA_SPEC JSON block describing what to render.
    produces = getattr(genre, "produces_media", None)
    media_section = ""
    output_spec = (
        "Output exactly one of:\n"
        "  PASS\n"
        "  <single sentence why>\n"
        "or:\n"
        "  DRAFT\n"
        "  <your post>\n"
    )
    if produces == "chart":
        media_section = (
            "────────────────────────────────────────────────────────────────────────────────\n"
            "CHART SPEC — your DRAFT must include a MEDIA_SPEC JSON block describing the\n"
            "chart to render. Schema:\n"
            "{\n"
            "  \"kind\": \"chart\",\n"
            "  \"chart_kind\": \"line\" | \"bar\" | \"diptych_compare\",\n"
            "  \"title\": \"<deadpan one-line title>\",\n"
            "  \"subtitle\": \"<optional one-line context>\",\n"
            "  \"series\": [\n"
            "    {\"label\": \"...\", \"x\": [...], \"y\": [...],\n"
            "     \"x_kind\": \"date\" | \"category\" | \"number\"}\n"
            "  ],\n"
            "  \"y_format\": \"percent\" | \"number\" | \"dollars\",\n"
            "  \"annotation\": {\"text\": \"...\", \"x\": \"...\", \"y\": ...},   // optional\n"
            "  \"source\": \"<source citation>\"\n"
            "}\n"
            "\n"
            "Hard rules for the chart:\n"
            "  - Every number/date/entity in `series` MUST appear VERBATIM in the FACT\n"
            "    POOL or trigger excerpt above. Do not invent.\n"
            "  - Title is deadpan — NO 'shows', 'highlights', 'reveals', 'illustrates'.\n"
            "    State the trend or punchline; don't recap.\n"
            "  - For dates use ISO format YYYY-MM-DD.\n"
            "────────────────────────────────────────────────────────────────────────────────\n\n"
        )
        output_spec = (
            "Output exactly one of:\n"
            "  PASS\n"
            "  <single sentence why>\n"
            "or:\n"
            "  DRAFT\n"
            "  <your framing line — can be empty>\n"
            "  MEDIA_SPEC:\n"
            "  <JSON object as specified above>\n"
        )
    elif produces == "meme":
        # Two-stage flow: stage 1 (cheap picker) selects a template_id and
        # passes it via `chosen_meme_template`. Stage 2 (this call) writes
        # captions for THAT template only — using its FULL voice_notes.
        # When the picker hasn't run (chosen_meme_template is None), fall
        # back to showing the condensed catalog so the model can still pick
        # in-call.
        try:
            from ..media.meme_render import (
                TEMPLATES as _MEME_TEMPLATES,
                template_catalog_for_prompt,
                render_template_voice_notes,
            )
        except Exception:
            _MEME_TEMPLATES = {}
            template_catalog_for_prompt = lambda: "(catalog unavailable)"
            render_template_voice_notes = lambda _id: ""

        if chosen_meme_template and chosen_meme_template in _MEME_TEMPLATES:
            # Stage 2 — full voice_notes for the chosen template only.
            full_voice_notes = render_template_voice_notes(chosen_meme_template)
            slot_names = ", ".join(_MEME_TEMPLATES[chosen_meme_template].boxes.keys())
            media_section = (
                "────────────────────────────────────────────────────────────────────────────────\n"
                f"MEME SPEC — TEMPLATE PRE-SELECTED: {chosen_meme_template}\n"
                "\n"
                "A meme picker (stage 1) has already chosen the template "
                f"'{chosen_meme_template}' as the best structural fit for this "
                "trigger and persona. Your job NOW is to write captions that\n"
                "follow this template's specific shape rules below. Do NOT switch\n"
                "templates — the picker has done that step.\n"
                "\n"
                "Read the FULL VOICE NOTES below carefully. They include the\n"
                "exact joke shape, worked examples to rhyme with, and AVOID\n"
                "patterns that kill the joke. Your captions should match the\n"
                "WORKED EXAMPLES in shape, length, and concreteness.\n"
                "\n"
                f"FULL VOICE NOTES FOR {chosen_meme_template}:\n"
                f"{full_voice_notes}\n"
                "\n"
                "────────────────────────────────────────────────────────────────────────────────\n"
                "SUBTLETY HEURISTICS — push past the OBVIOUS read of the trigger.\n"
                "\n"
                "Most LLM-generated memes pick the most-obvious framing of the\n"
                "trigger, which makes the joke fall flat. The funniest memes pick\n"
                "the SECOND or THIRD-order angle — the specific weird detail or\n"
                "the implication a real person would notice on a re-read.\n"
                "\n"
                "Before finalizing your captions, run these checks:\n"
                "\n"
                "  (1) IS THIS THE MOST-OBVIOUS FRAMING? — If the trigger is\n"
                "      'X sued Y', the obvious meme is 'X sued Y / Y sued X'.\n"
                "      That joke is template-shaped but NOT funny — it's just\n"
                "      mirror-symmetry. Look for the SUBTLER detail: a quoted\n"
                "      phrase from the article, an absurd procedural moment,\n"
                "      a specific number, a behavior nobody else has named.\n"
                "      Example contrast (Pointing Spider-Men):\n"
                "        OBVIOUS:  left 'Elon suing OpenAI'  / right 'OpenAI suing Elon'\n"
                "        SUBTLER:  left 'OpenAI safety team' / right 'OpenAI sales team'\n"
                "                  (both are pitching investors on the same model)\n"
                "\n"
                "  (2) GENERIC NOUN OR SPECIFIC THING? — Replace generic terms\n"
                "      with specific named things wherever possible.\n"
                "        OBVIOUS:  'AI lawsuits' / 'billionaires suing billionaires'\n"
                "        SUBTLER:  'Anthropic's careers page' / 'ex-OpenAI alignment\n"
                "                  researchers, ex-OpenAI alignment researchers everywhere'\n"
                "\n"
                "  (3) DOES IT LAND ON THE FIRST READ, OR REQUIRE A HALF-BEAT?\n"
                "      The funnier joke usually requires a half-second pause for\n"
                "      the reader to connect the dots. Captions that announce\n"
                "      themselves are the obvious joke. Compression that respects\n"
                "      the reader is the subtler joke.\n"
                "\n"
                "  (4) COULD THE CAPTIONS APPLY TO ANY SIMILAR TRIGGER? — If yes,\n"
                "      you're being generic. Tie the captions to a SPECIFIC detail\n"
                "      that ONLY this trigger has — a number, a name, a procedural\n"
                "      moment, a quoted phrase.\n"
                "        OBVIOUS:  'shipping a security disaster'\n"
                "        SUBTLER:  'committing .env.production to git'\n"
                "\n"
                "  (5) IS THE JOKE LIVE OR DEAD? — Live: the reader thinks 'oh I\n"
                "      hadn't thought about it that way'. Dead: the reader thinks\n"
                "      'yeah obviously'. Aim for live.\n"
                "\n"
                "  (6) SUBTLETY ≠ NON-SEQUITUR. The template's structural rule\n"
                "      still applies — push for the second-order angle, but the\n"
                "      caption shape must STILL satisfy the template:\n"
                "        - Drake / Buff Doge / Tuxedo Winnie / Distracted-BF →\n"
                "          the two/three slots must still be the kind of\n"
                "          contrast the template demands (preference, decline,\n"
                "          relabel, betrayal). Don't pair unrelated nouns just\n"
                "          to be surprising.\n"
                "        - Pointing Spider-Men / Same Picture →\n"
                "          the two labels MUST be FUNCTIONALLY EQUIVALENT in\n"
                "          some specific way the reader can articulate. If the\n"
                "          two labels are just 'two things from the same news\n"
                "          story', that's not the joke — that's a non-sequitur.\n"
                "          Example fail: left 'OpenAI's safety research' / right\n"
                "          'Elon's child support lawyer' — they're both from\n"
                "          the lawsuit, but they aren't equivalent; the reader\n"
                "          can't say WHY they're the same, so it lands as random.\n"
                "        - Two Buttons → both options must be PROBLEMS (the\n"
                "          guy is sweating). Pairing 'good thing / bad thing'\n"
                "          breaks the template.\n"
                "        - Roll Safe → the bottom must be the absurd 'if you\n"
                "          simply Y' clause. Without that shape it's just two\n"
                "          observations.\n"
                "        - Anakin/Padmé → Padmé's two lines MUST be identical.\n"
                "        - Gru's Plan → step 4 MUST be verbatim repeat of step 3.\n"
                "      If subtlety would force you to break the template's\n"
                "      shape: rewrite the captions to satisfy the shape, OR\n"
                "      acknowledge this template doesn't fit and PASS.\n"
                "\n"
                "It is OK if a slightly-subtler version takes one beat to land —\n"
                "the comedy_check downstream looks for landing, not for instant\n"
                "reading. A draft that rewards the second look beats a draft that\n"
                "exhausts itself on the first.\n"
                "\n"
                "If after pushing for subtlety the only joke you can produce is\n"
                "a basic mirror or a generic noun — that's a sign the trigger\n"
                "isn't actually meme-fertile for this persona. PASS.\n"
                "────────────────────────────────────────────────────────────────────────────────\n"
                "\n"
                "Schema (template_id is FIXED — do not change it):\n"
                "{\n"
                "  \"kind\": \"meme\",\n"
                f"  \"template_id\": \"{chosen_meme_template}\",\n"
                f"  \"captions\": {{ {slot_names} }}   // ALL required slots\n"
                "}\n"
                "\n"
                "Hard rules:\n"
                f"  - template_id MUST be \"{chosen_meme_template}\".\n"
                "  - Captions must follow the template's voice notes above\n"
                "    (length, shape, structure).\n"
                "  - The downstream comedy_check kills drafts that don't land —\n"
                "    you don't need to be 100% sure, write the strongest version\n"
                "    you can.\n"
                "  - Output PASS ONLY if the topic genuinely doesn't have a\n"
                "    joke for this persona. If you can write SOME captions that\n"
                "    follow the template, DRAFT — let the comedy_check decide.\n"
                "────────────────────────────────────────────────────────────────────────────────\n\n"
            )
        else:
            # Fallback (no pre-selected template — use condensed catalog).
            tmpl_block = template_catalog_for_prompt()
            media_section = (
                "────────────────────────────────────────────────────────────────────────────────\n"
                "MEME SPEC — your DRAFT must include a MEDIA_SPEC JSON block naming a\n"
                "template_id from the supported library and supplying captions for every\n"
                "required slot.\n"
                "\n"
                "Pick the template whose STRUCTURAL SHAPE matches the joke shape a real\n"
                "person would make about this trigger. The catalog shows each template's\n"
                "shape in one line; your captions must follow that shape.\n"
                "\n"
                f"AVAILABLE TEMPLATES:\n{tmpl_block}\n"
                "\n"
                "Schema:\n"
                "{\n"
                "  \"kind\": \"meme\",\n"
                "  \"template_id\": \"<one of the ids above>\",\n"
                "  \"captions\": {\"<slot_name>\": \"<text>\", ...}   // ALL required slots\n"
                "}\n"
                "\n"
                "Hard rules:\n"
                "  - Use the template only if its structural opposition fits the joke.\n"
                "  - Captions must follow the template's typical caption shape and length.\n"
                "  - Do NOT explain the joke in the framing line.\n"
                "  - The downstream comedy_check will kill weak drafts; write the strongest\n"
                "    version you can.\n"
                "────────────────────────────────────────────────────────────────────────────────\n\n"
            )
        output_spec = (
            "Output exactly one of:\n"
            "  PASS\n"
            "  <single sentence why>\n"
            "or:\n"
            "  DRAFT\n"
            "  <your framing line — can be empty>\n"
            "  MEDIA_SPEC:\n"
            "  <JSON object as specified above>\n"
        )
    elif produces == "clip_attached":
        # Clip-share has no MEDIA_SPEC for the model to fill in — the clip is
        # pre-rendered (or lazy-rendered after this prompt finishes). The
        # important payload here is the CLIP CARD block, which is appended
        # to the user_text via _build_clip_card_block at assembly time below.
        media_section = (
            "────────────────────────────────────────────────────────────────────────────────\n"
            "CLIP-ATTACHED OUTPUT — your draft is the FRAMING LAYER on top of a\n"
            "podcast video clip. The clip card has already been resolved (see the\n"
            "CLIP CARD block above): show, episode, host, guest, named speaker if\n"
            "any, the verbatim audio that will play, and other points raised in\n"
            "the same conversation. You do NOT emit a MEDIA_SPEC — the renderer\n"
            "ships the clip independently.\n"
            "\n"
            "Hard rules already loaded by the genre directive — read it carefully.\n"
            "Most important:\n"
            "  - You are a CONSUMER of this clip, not the host or guest. Never\n"
            "    claim involvement in the conversation.\n"
            "  - When the CLIP CARD names a speaker, ATTRIBUTED_LEDE is the\n"
            "    strongest move (third-person attribution).\n"
            "  - When the CLIP CARD says SPEAKER not identified, use a PIVOT\n"
            "    that names the claim. Do NOT invent a speaker.\n"
            "────────────────────────────────────────────────────────────────────────────────\n\n"
        )
    # NOTE: produces == "article_card" / "tweet_image" blocks lived here briefly
    # (2026-05-11) when article_share + tweet_screenshot were standalone genres.
    # Those genres were removed in favor of universal trigger-media attachment
    # in decisions.py — the screenshot is rendered AFTER the friction step,
    # attached to whatever genre fired (take, reaction, news_share, etc.).
    # No friction-prompt-side guidance needed because the genre's own
    # generation_directive already covers framing.
    elif produces == "image":
        try:
            from ..media.image_render import style_catalog_for_prompt
            arch_block = style_catalog_for_prompt()
        except Exception:
            arch_block = "(archetype catalog unavailable)"
        # Inline list of canonical meme templates that already exist in the
        # deterministic meme_post pipeline. Gemini renders these poorly; if
        # the joke shape fits any of them, the friction model should PASS
        # this image_post draft so meme_post (or the next genre attempt)
        # can run instead.
        try:
            from ..media.meme_render import TEMPLATES as _MEME_TEMPLATES
            _do_not_recreate = ", ".join(t.label for t in _MEME_TEMPLATES.values())
        except Exception:
            _do_not_recreate = (
                "Drake, This is Fine, Distracted Boyfriend, Two Buttons, "
                "Anakin/Padme, Buff Doge vs Cheems, Surprised Pikachu, "
                "Galaxy Brain, Pointing Spider-Men, Stonks, Top Gear "
                "two-photo, Spy Kids face-touch, Waiting Skeleton"
            )
        media_section = (
            "────────────────────────────────────────────────────────────────────────────────\n"
            "IMAGE SPEC — your DRAFT must include a MEDIA_SPEC JSON block with archetype\n"
            "= ABSURD_SCENE and a concrete `concept` describing what to render. The image\n"
            "will be generated by Gemini 2.5 Flash Image.\n"
            "\n"
            "image_post is a TWO-LAYER joke: a framing tweet with a stance, plus a\n"
            "deadpan straight-face image that literalizes a phrase from the framing.\n"
            "The framing carries the OPINION; the image carries the LITERALIZATION.\n"
            "Both layers contribute. The reader laughs because the absurd photo just\n"
            "calmly proves the framing's point.\n"
            "\n"
            "FRAME-C / image_post EXCEPTION: image_post drafts MAY name the topic the\n"
            "trigger raised (Trump, OpenAI, vibe coding, agentic AI, the labs) — the\n"
            "Frame-C 'do not refer back to the trigger' rule is about ESSAY SUMMARIES,\n"
            "not about referencing universal entities. Naming a target is normal for\n"
            "memes; what's forbidden is restating the trigger article's content.\n"
            "\n"
            "DO NOT RECREATE CANONICAL MEME TEMPLATES — Gemini renders these poorly\n"
            "and the deterministic meme_post pipeline already handles them properly.\n"
            "If your joke's shape fits any of the templates listed below, PASS this\n"
            "image_post draft. The persona's next genre attempt can route to meme_post\n"
            "if appropriate.\n"
            "\n"
            f"FORBIDDEN TEMPLATE SHAPES (handled by meme_post, NOT image_post):\n"
            f"{_do_not_recreate}\n"
            "Also avoid: Top Gear two-photo (Clarkson 'this is brilliant…'), Spy Kids\n"
            "face-touch, Galaxy Brain glow-up, distracted-boyfriend poses, generic\n"
            "'two-panel reaction meme' framings — Gemini cannot render these legibly.\n"
            "ALSO FORBIDDEN: side-by-side / before-after / left-vs-right diptychs.\n"
            "These were the COMPARISON archetype, removed 2026-05-08 because they\n"
            "consistently produced illustrated essays, not jokes.\n"
            "\n"
            f"AVAILABLE ARCHETYPE:\n{arch_block}\n"
            "\n"
            "Schema:\n"
            "{\n"
            "  \"kind\": \"image\",\n"
            "  \"archetype\": \"ABSURD_SCENE\",\n"
            "  \"concept\": \"<≤40-word render description — see archetype voice notes>\",\n"
            "  \"alt_text\": \"<one-line alt text for accessibility>\"\n"
            "}\n"
            "\n"
            "Hard rules:\n"
            "  - Framing tweet must be a real-Twitter-shaped LINE with a verb and\n"
            "    a stance / observation / vivid analogy. Not a noun-phrase header.\n"
            "  - `concept` must be ≤ 40 words. ONE photoreal scene, ONE absurd\n"
            "    twist, NO on-image text. Specify subjects, materials, lighting.\n"
            "  - FORBIDDEN framing shapes:\n"
            "      ✗ '[topic] explained' / '[topic] visualized'\n"
            "      ✗ '[topic] rn' / '[topic] right now' (when used alone as the\n"
            "         entire framing — these are topic labels, not stances)\n"
            "      ✗ '[topic] vs [topic]' (COMPARISON failure mode)\n"
            "      ✗ a literal description of what's in the image\n"
            "      ✗ caption text — should read as a real Twitter post\n"
            "  - Naming the target topic is FINE (Trump, OpenAI, vibe coding,\n"
            "    the labs, agentic AI). Don't write coy euphemisms.\n"
            "  - If the joke would be served by a canonical meme template (see\n"
            "    forbidden list above), PASS instead — do not impersonate templates.\n"
            "  - The downstream comedy_check evaluates whether the draft actually\n"
            "    lands. You don't need to be sure it's perfect — just write the\n"
            "    best version you can; the gate will kill it if it's flat.\n"
            "  - If you can't write a concrete concept, PASS — vague concepts render badly.\n"
            "────────────────────────────────────────────────────────────────────────────────\n\n"
        )
        output_spec = (
            "Output exactly one of:\n"
            "  PASS\n"
            "  <single sentence why>\n"
            "or:\n"
            "  DRAFT\n"
            "  <your framing line — can be empty>\n"
            "  MEDIA_SPEC:\n"
            "  <JSON object as specified above>\n"
        )

    # Clip-share specific: render the CLIP CARD block (speaker/host/show +
    # sibling insights). Appears right before the genre directive so the
    # directive's references to "the CLIP CARD" have a concrete antecedent.
    clip_card_section = ""
    if getattr(genre, "id", "") == "clip_share":
        clip_card = _build_clip_card_block(item)
        if clip_card:
            clip_card_section = clip_card + "\n\n"

    # ── Experience-family override + life-world block ──
    # Experience genres relax the BIFURCATED FIRST-PERSON RULE and the
    # three-gate friction prior. They route their grounding through the
    # life-world (persona's documented occupation, recurring scenes,
    # household anchors) instead of stance memory. The override + life-
    # world block appear together so the model sees the relaxation and
    # the new grounding source in the same view.
    is_experience = _genres.is_experience_genre(getattr(genre, "id", None))
    experience_section = ""
    life_world_section = ""
    if is_experience:
        experience_section = _EXPERIENCE_FAMILY_OVERRIDE_BLOCK + "\n"
        if life_world_block:
            life_world_section = (
                "────────────────────────────────────────────────────────────────────────────────\n"
                "LIFE-WORLD — the persona's documented occupation, recurring scenes, household\n"
                "anchors, and lived-texture bugbears. THIS IS THE SOLE ANCHOR for experience-\n"
                "genre posts. Construct incidents ONLY from scenes/anchors visible below.\n"
                "Anything outside this block that you treat as 'their life' is fabrication and\n"
                "will fail the downstream coherence audit.\n\n"
                f"{life_world_block}\n"
                "────────────────────────────────────────────────────────────────────────────────\n\n"
            )
        else:
            life_world_section = (
                "────────────────────────────────────────────────────────────────────────────────\n"
                "LIFE-WORLD — (empty)\n\n"
                "This persona's persona.md has no life-world section, or it parsed empty. The\n"
                "honest pathway to an experience post is to PASS. Output PASS with reason\n"
                "'no life-world signal for this experience genre'.\n"
                "────────────────────────────────────────────────────────────────────────────────\n\n"
            )

    # Ambient pass: no real trigger. The intro block printed by the Frame-B/
    # Frame-C builder above still references the trigger; for ambient passes
    # we replace the intro entirely. With a timeline cloud present, framing
    # shifts from "pure life-world" to "what's in your feed today × your
    # life-world."
    ambient_section = ""
    timeline_cloud_section = ""
    if is_ambient:
        if timeline_cloud_block:
            ambient_section = (
                "AMBIENT PASS — no specific reply target. You've been scrolling\n"
                "Twitter today and the TIMELINE CLOUD below is what's been bouncing\n"
                "around your head: recent posts from accounts you actually RT /\n"
                "reply-to / follow. Write the kind of post that emerges naturally\n"
                "from absorbing all of it — NOT a direct reply to any one tweet.\n"
                "\n"
                "Most ambient posts work in one of three shapes:\n"
                "  (a) TOPIC-RESONANCE + LIFE-WORLD INCIDENT — a tweet in the cloud\n"
                "      reminded you of something from your documented scenes.\n"
                "      Bridge the two: 'everyone arguing about X today, reminds me\n"
                "      of [scene from life-world]'.\n"
                "  (b) FEED-AWARE STANDALONE — a quiet take, observation, or\n"
                "      question on something that's clearly been chewed on across\n"
                "      your network today. Doesn't reference a specific tweet;\n"
                "      the cloud just supplied the topic.\n"
                "  (c) PURE LIFE-WORLD TEXTURE — no feed connection at all, just\n"
                "      an ambient slice of your day from the life-world.\n"
                "\n"
                "Pick whichever fits naturally. If shapes (a) or (b), you may use\n"
                "a TOPIC the cloud surfaced even if it isn't in your stance memory\n"
                "— your network is talking about it, that's enough grounding.\n"
                "But:\n"
                "  • You still cannot fabricate INCIDENTS outside the life-world\n"
                "  • You still cannot name real specific employers/clients\n"
                "  • The cloud supplies topics + register, NOT events you've\n"
                "    witnessed\n"
                "\n"
            )
            timeline_cloud_section = (
                "────────────────────────────────────────────────────────────────────────────────\n"
                "TIMELINE CLOUD — accounts you actually RT/reply-to/follow, recent posts:\n"
                "\n"
                f"{timeline_cloud_block}\n"
                "────────────────────────────────────────────────────────────────────────────────\n\n"
            )
        else:
            ambient_section = (
                "AMBIENT PASS — there is no specific stream-item trigger for this draft.\n"
                "You're writing an in-character ambient post drawn from your life-world.\n"
                "Pick ONE scene/anchor from the LIFE-WORLD block and write the kind of\n"
                "post you'd make about it — short, deadpan, in your voice. The trigger-\n"
                "specific intro above is empty; ignore Frame-B/Frame-C trigger framing.\n\n"
            )
        # Strip the no-longer-relevant trigger intro for ambient passes.
        intro = ""

    return (
        f"{intro}\n"
        f"{ambient_section}"
        f"{timeline_cloud_section}"
        f"{clip_card_section}"
        f"{experience_section}"
        f"{life_world_section}"
        f"GENRE: {genre.label} ({genre.id})\n"
        f"{genre.generation_directive}\n\n"
        f"{genre_rules_section}"
        f"GENRE BAR ({genre.bar.upper()}):\n"
        f"{genre.bar_description}\n\n"
        f"LENGTH BUDGET FOR GENRE {genre.id.upper()}: {g_min}–{g_max} characters.\n\n"
        f"{multi_clause_notice}"
        f"{stance_memory_block or '(no relevant stance memory on this topic — you have no prior public position to reconcile with)'}\n\n"
        f"{bundle_section}"
        f"{media_section}"
        # Per-genre voice block (2026-05-12 v4) — the persona's OWN prior
        # posts in this genre, retrieved from genre_voice.json. Placed
        # BEFORE the generic platform_exemplars so the model anchors on
        # the persona's idiosyncratic voice first; the curated corpus is
        # the fallback. Empty when the persona has zero prior posts in
        # this genre or any of its fallback genres.
        f"{(persona_genre_voice_block + chr(10) + chr(10)) if persona_genre_voice_block else ''}"
        f"HOW POSTS WORK ON {pid.SIMULATED_PLATFORM_NAME.upper()} — real high-quality posts on this platform,\n"
        f"selected for similarity to the topic at hand. These DEFINE the medium: length, cadence,\n"
        f"register, what counts as a complete thought. Your post must sit inside this medium.\n"
        f"{platform_exemplars or '(no platform exemplars available)'}\n\n"
        f"Apply the bar honestly. The DEFAULT outcome is PASS.\n\n"
        f"{output_spec}"
    )


def _call_anthropic_cached(model: str, global_block: str, persona_block: str,
                           user_text: str, max_tokens: int = 600) -> tuple[str, dict]:
    """Issue an Anthropic call with cache_control breakpoints on the two
    system blocks. Returns (text, usage_dict).

    Routes through world_context.anthropic_client.get_client() so Bedrock vs
    direct-API is decided centrally. Caching is identical on both backends:
    Bedrock supports the same `cache_control: ephemeral` structure with the
    same usage fields (cache_creation_input_tokens / cache_read_input_tokens).
    """
    from ..anthropic_client import get_client, resolve_model
    client = get_client()
    resp = client.messages.create(
        model=resolve_model(model),
        max_tokens=max_tokens,
        system=[
            {"type": "text", "text": global_block, "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": persona_block, "cache_control": {"type": "ephemeral"}},
        ],
        messages=[{"role": "user", "content": user_text}],
    )
    text = resp.content[0].text.strip() if resp.content else ""
    u = resp.usage
    usage = {
        "input_tokens": getattr(u, "input_tokens", 0) or 0,
        "output_tokens": getattr(u, "output_tokens", 0) or 0,
        "cache_creation_input_tokens": getattr(u, "cache_creation_input_tokens", 0) or 0,
        "cache_read_input_tokens": getattr(u, "cache_read_input_tokens", 0) or 0,
    }
    return text, usage


def _call_openai_cached(model: str, global_block: str, persona_block: str,
                         user_text: str, max_tokens: int = 600) -> tuple[str, dict]:
    """Issue an OpenAI call with the two system blocks concatenated.

    OpenAI prompt caching is automatic for prompts ≥1024 tokens with
    matching prefixes — no explicit cache_control markers needed. We put
    the global block first (most stable) so it caches across all personas.

    Returns (text, usage_dict). The Anthropic-shaped fields are filled so
    the caller's bookkeeping works:
      input_tokens             ← prompt_tokens - cached_tokens (uncached)
      output_tokens            ← completion_tokens (incl. reasoning_tokens)
      cache_creation_input_tokens ← always 0 (no explicit creation event)
      cache_read_input_tokens     ← cached_tokens
    """
    from openai import OpenAI
    from .. import config
    config.load_env()
    client = OpenAI(api_key=config.settings().openai_api_key)
    # gpt-5.x family uses max_completion_tokens; older 4.x uses max_tokens.
    is_gpt5 = model.startswith("gpt-5") or model.startswith("o1") or model.startswith("o3")
    kwargs = {
        "model": model,
        "messages": [
            {"role": "system", "content": global_block + "\n\n" + persona_block},
            {"role": "user", "content": user_text},
        ],
    }
    # Generous output budget: gpt-5 burns reasoning tokens against the same
    # cap, so a 600-token cap can leave 0 visible-output tokens. Use 4× for
    # gpt-5* to give reasoning headroom.
    if is_gpt5:
        kwargs["max_completion_tokens"] = max(max_tokens * 4, 2000)
    else:
        kwargs["max_tokens"] = max_tokens
    resp = client.chat.completions.create(**kwargs)
    text = (resp.choices[0].message.content or "").strip() if resp.choices else ""
    u = resp.usage
    cached = getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", 0) or 0
    prompt_in = getattr(u, "prompt_tokens", 0) or 0
    completion = getattr(u, "completion_tokens", 0) or 0
    usage = {
        "input_tokens": max(0, prompt_in - cached),
        "output_tokens": completion,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": cached,
    }
    return text, usage


def _call_with_cache(model: str, global_block: str, persona_block: str,
                       user_text: str, max_tokens: int = 600,
                       _log_call_site: str = "friction") -> tuple[str, dict]:
    """Provider-routed cached call. Routes by model-name prefix.

    Optional opt-in prompt logging for fine-tune training data: when
    TRAINING_LOG=1 in the environment, appends the (messages, response) tuple
    to data/training/prompts__<call_site>.jsonl. No-op otherwise.
    """
    # Cheap-path: route post-drafting friction through the trained LoRA.
    # Only intercept the actual post-drafting call site ("friction" /
    # "quote_friction"). Voice-check, comedy-check, and other audits have
    # their own routing in their own modules.
    if (os.environ.get("USE_LORA_FRICTION") == "1"
            and _log_call_site in ("friction", "quote_friction")):
        try:
            from . import lora_friction
            text, usage = lora_friction.call_lora_friction(
                global_block, persona_block, user_text,
                max_new_tokens=max(max_tokens, 600),  # LoRA needs room for <think>
            )
            usage["model"] = "lora-" + lora_friction.__name__
        except Exception as e:
            # Fall through to Anthropic on inference failure (model not
            # deployed, network blip, etc.) — keeps the pipeline resilient.
            text = ""
            usage = None
            print(f"[lora_friction] fallback to Anthropic: {e!r}", flush=True)
        if text:
            # Still log the prompt for analysis when LoRA path was used
            from . import prompt_logging
            if prompt_logging.is_enabled():
                ctx = prompt_logging.get_context()
                prompt_logging.log_call(
                    call_site=_log_call_site + "_lora", model="lora",
                    messages=[
                        {"role": "system", "content": global_block},
                        {"role": "system", "content": persona_block},
                        {"role": "user", "content": user_text},
                    ],
                    response=text,
                    persona_id=ctx.get("persona_id", ""),
                    item_id=ctx.get("item_id", ""),
                    sim_date=ctx.get("sim_date", ""),
                    cohort=ctx.get("cohort", ""),
                    extra={"usage": usage},
                )
            return text, usage
    if model.startswith("gpt-") or model.startswith("o1") or model.startswith("o3"):
        text, usage = _call_openai_cached(model, global_block, persona_block, user_text, max_tokens)
    else:
        text, usage = _call_anthropic_cached(model, global_block, persona_block, user_text, max_tokens)
    # Opt-in training-data logging
    from . import prompt_logging
    if prompt_logging.is_enabled():
        ctx = prompt_logging.get_context()
        prompt_logging.log_call(
            call_site=_log_call_site, model=model,
            messages=[
                {"role": "system", "content": global_block},
                {"role": "system", "content": persona_block},
                {"role": "user", "content": user_text},
            ],
            response=text,
            persona_id=ctx.get("persona_id", ""),
            item_id=ctx.get("item_id", ""),
            sim_date=ctx.get("sim_date", ""),
            cohort=ctx.get("cohort", ""),
            extra={"usage": usage},
        )
    return text, usage


# Voice-detection lives in voice_audit.py. We re-export the lexical ban-list and
# structural pattern tables for backward compatibility (trace_post.py reads them
# directly to render the audit panel in the trace UI).
from . import voice_audit as _voice_audit
LLM_ISMS = _voice_audit.LLM_ISMS
LLM_ISMS_RE = _voice_audit.LLM_ISMS_RE
STRUCTURAL_PATTERNS = _voice_audit.STRUCTURAL_PATTERNS
STRUCTURAL_PATTERNS_COMPILED = _voice_audit.STRUCTURAL_PATTERNS_COMPILED


# Anti-pattern guidance — concrete contrastive examples shown to the model so it
# knows what LLM-shaped output looks like AND why it gets killed by the audit.
# These are appended to both Frame-B and Frame-C prompts via _FRICTION_TAIL.
#
# Re-tuned 2026-04-30 after audit of 100-persona run: the dominant failure mode
# was "review prose" (declarative summary of an article the audience can't see),
# closely followed by aphoristic compression. The block below leans hard on
# both, with concrete observed-in-the-wild bad examples and contrastive good
# rewrites pulled from real Twitter.
_ANTI_PATTERN_BLOCK = """
TWITTER VOICE — write a TWEET, not a REVIEW.

The biggest failure mode isn't grammar — it's WRITING ABOUT something the
audience can't see. Real tweets are either (a) a fragment that flags
something to a friend who can guess the context, or (b) an opinion stated
directly, with the topic implied. They are NEVER a polished sentence
opening "X did Y" / "X's Z is the part worth W" / "the lesson here is…".
That voice belongs in a newsletter, not on Twitter. The platform exemplars
in each call show the real distribution; match THEIR shape.

Two ✗ examples — only the patterns that aren't already caught by the
deterministic lexical audit (so naming more here would mostly plant the
templates the audit already kills):

  ✗ "SUSE's security review of Plasma Login Manager found essentially no
     separation between root and the plasmalogin service user. May 12 fix
     incoming."
     (HEADLINE PARAPHRASE — proper-noun + past-tense verb opener, reads
      like Reuters. If the article already says this, your tweet adds
      nothing — link without comment, or PASS.)

  ✗ "vibe coding is a fun demo but the bottleneck is still figuring out
     what you actually want. and then debugging the code it wrote."
     (REVIEW-PROSE STRUCTURE — fun-but-actually-Y three-clause balance.
      Reads written-for-a-blog. The lexical audit catches the closer
      aphorisms but not this overall shape — you have to feel it.)

If you find yourself writing a polished sentence that summarizes or
critiques the trigger, STOP. That's review prose. The right output for
Frame B is usually a 3-15 word fragment; the right output for Frame C is a
direct opinion that does not name the trigger at all. If the only thing
you can produce is review prose, output PASS.

The full LLM-tell ban list runs as a deterministic regex audit AFTER your
draft. Trying to dance around it is wasted work. The audit catches:
"the real [story/cost/etc]", "X isn't Y. It's Z.", "X = Y + Z", "X is a
fast way to Y", italics-with-asterisks, "[Author] on why X", proper-noun
headline openers, shrug aphorisms ("nothing new under the sun", "shocker",
etc), "X. Then Y." 2-clause pivots, and ~30 more. Get it right on the
first draft or PASS.
"""


# Shared tail (persona doc + voice signals + medium signals + writing instructions).
# Both Frame-B and Frame-C friction prompts append this verbatim — only the head
# (frame-specific item presentation + bar text) differs.
_FRICTION_TAIL = """
────────────────────────────────────────────────────────────────────────────────
PERSONA — who you are (background, stances, expertise, taste):
{persona_md}

{stance_memory_block}

────────────────────────────────────────────────────────────────────────────────
YOUR VOICE ON {platform_name_upper} — your own past posts on this platform.
{target_medium_block_intro}
{target_medium_samples}

────────────────────────────────────────────────────────────────────────────────
YOUR VOICE ELSEWHERE — your writing on other platforms (HN comments, Reddit threads,
Substack essays, etc.). These tell you the person's PERSONALITY, stances, register,
diction, and tics. They DO NOT tell you the medium shape — those samples are from
different platforms with different conventions. If you copy their LENGTH, SENTENCE
STRUCTURE, or PARAGRAPHING here, the post will read as out of place on {platform_name}.
{elsewhere_samples}

────────────────────────────────────────────────────────────────────────────────
ARCHETYPE-ON-{platform_name_upper} — real {platform_name} posts from public accounts whose
overall interest profile and posting topics match yours most closely (matched on
topic-cluster overlap with your past writing). These are NOT the same person as you,
but they are the closest empirical translation of your archetype onto this platform.
Use these to calibrate length, structure, register, and what "your kind of person"
sounds like when posting here. Do not imitate any one of them — triangulate.
{archetype_anchors_block}

────────────────────────────────────────────────────────────────────────────────
HOW POSTS WORK ON {platform_name_upper} — real high-quality posts on this platform,
selected for similarity to the topic at hand. These DEFINE the medium: length,
cadence, register, what counts as a complete thought, what gets cut, when emoji or
@-handles or one-liner punchlines fire, when a longer take is earned. Your post
must sit inside this medium.
{platform_exemplars}

────────────────────────────────────────────────────────────────────────────────
{anti_pattern_block}

────────────────────────────────────────────────────────────────────────────────
WRITING INSTRUCTIONS:

  - Voice = Identity × Medium. Take WHO you are from the persona + elsewhere samples.
    Take HOW posts work HERE from the platform examples (and from your own
    target-platform samples if any).
  - {medium_register_directive}
  - LENGTH BUDGET FOR GENRE {genre_id_upper}: {genre_min_chars}–{genre_max_chars} characters.
    The floor is permissive — going much shorter than the floor is fine when the genre
    demands brevity (real reactions are often ~20-30 chars). Going over the ceiling is
    only allowed if every clause carries new information density — never as setup
    or padding. The biggest failure mode is OVER-WRITING; if in doubt, cut.
  - SINGLE THOUGHT RULE. Default to ONE clause. If you're writing two complete
    sentences, ask whether the second one is doing real work or just balancing the
    first ("X did Y. Then Z." / "X is true. But Y." / "X happened. The real story
    is Y."). If the second sentence is a pivot, cut it — keep the part with content.
  - Do NOT write in multi-paragraph essay form unless the genre is THREAD and the
    content earns the length.
  - Do NOT open with "Honestly," / "Look," / "I'll be the first to admit" / "It's
    striking how" / "What I find interesting" — LLM-flavored throat-clearing.
  - Do NOT close with shrug-aphorisms ("nothing new under the sun", "shocker",
    "classic", "we'll see", "🤷", "go figure"). They mark drafts where the model
    ran out of actual content.
  - Do NOT use the LLM-ism ban list:
        {ban_list_summary}
  - If the right move is a 5-word reaction, write a 5-word reaction. Length is
    permission, not requirement.
  - Apply the TWITTER VOICE rules above. Drafts that exhibit those LLM patterns
    will be killed by an automated audit before publication, so revising the
    output until it passes is wasted work — get it right on the first draft, or PASS.
  - DO NOT include scratchpad, self-critique, or revision text in your output.
    Never write "Wait —", "Let me redo", "Let me reassess", or "review prose".
    Never output a second "DRAFT" marker after the first. If you decide your
    first attempt is bad, output PASS instead — silent revision is forbidden.

Output exactly one of:
  PASS
  <single sentence which gate failed>
or
  DRAFT
  <your post — NO scratchpad, NO revisions, NO meta-commentary>
"""


# Frame B: link-share. URL is shown to the model and will be embedded in the
# tweet. Used only for sources whose tweet_role == 'mainstream' (Substack,
# news, papers, GitHub, prediction markets, YouTube). Genre is news_share.
#
# This prompt is the load-bearing fix for the "review prose" failure mode.
# Real Twitter link-shares are mostly 3-15 word fragments. The link card does
# the work of conveying what the article is. The framing line is a flag —
# a short reaction, a quoted phrase, a person/entity tag, or just an emoji —
# NOT a standalone sentence summarizing the article for the reader.
FRAME_B_FRICTION_PROMPT = """You are {persona_title}, posting on {platform_name}.

PLATFORM: {platform_description}

You're considering writing a link-share tweet. The URL is going to render
as a link card with the article's title, source, and image attached. So your
audience already SEES what the article is. Your framing is a FLAG, not a
summary — what makes you actually post the link instead of just reading and
moving on?

THE TRIGGER ARTICLE:
TITLE: {item_title}
SOURCE: {item_source}
URL: {item_url}
EXCERPT: {item_body}

GENRE: {genre_label} ({genre_id})
{genre_generation_directive}

GENRE BAR ({genre_bar_tier}):
{genre_bar_description}

──────────────────────────────────────────────────────────────────────────
HOW REAL LINK-SHARES WORK ON THIS PLATFORM:

Real Twitter link-shares are short. The full distribution is:
  - 50% of them are under 60 characters
  - 80% are under 150 characters
  - long framings (200+ chars) almost always come from accounts pointing at
    their OWN work (newsletter, paper, podcast) — not from someone else's

Concrete shapes that work:

  (a) Pure flag (1-5 words):
        "Progress!" + link
        "Falcon lands for the 600th time!"
        "Quelle:"
        "Read the full visual guide here:"
        "huh"
        "called it"
        "absolutely correct"

  (b) Quoted phrase from the article (the article does the talking):
        Pull a striking phrase from the excerpt, quote it as-is, link below.
        "'There is something unique about the threats against POTUS...'" + link

  (c) Concrete one-line news with no commentary:
        "Wow Tim Cook is leaving, John Ternus will replace him"
        "Allbirds, the shoe brand, now says it's an AI compute company."
        "OpenAI also pass $1T on Ventuals, like Anthropic did before."

  (d) Personal-stake reaction (the writer is in the tweet):
        "regret to inform you that GPT-5.5 is still buns at frontend"
        "this is how your email finds me"
        "I am so sad for this kid"

  (e) People-tag pull (when the article is by/about a person you follow):
        "michael nielsen with a fun problem on extracting explanations from
         large models" + link

What link-shares DO NOT look like (these all read as essayist's review prose):

  ✗ Polished declarative sentences summarizing the article's thesis
  ✗ "[Author] on why [topic]. Worth your time."
  ✗ "[Entity] [past-tense verb]ed [thing]. The lesson here is..."
  ✗ "X is the part worth [reading / watching / clicking]"
  ✗ Two-sentence balanced setup-and-pivot
  ✗ Anything that reads like it could appear in a newsletter footer

──────────────────────────────────────────────────────────────────────────
FRAME-B SPECIFIC BAR (in addition to genre bar):

  1. SHORT BY DEFAULT. Aim for under 100 characters of framing text. If you
     find yourself writing more than one sentence, you're writing a review.
     Cut to the shortest version that still has personality.

  2. NO ARTICLE-SUMMARY VOICE. If your framing line could be the article's
     own subtitle, you've over-summarized. The framing should be something
     a reader could only get from YOU, not from the link card.

  3. NO RECOMMENDER PHRASES. "worth a read", "worth watching", "the part
     worth X", "[Author] on why Y" — kill these on sight.

  4. NO HEADLINE-PARAPHRASE OPENING. Don't start with a proper-noun + past-
     tense verb that reads like a Reuters lede. Start with your reaction
     instead: "lol", "wow", "huh", "looks like", "oh interesting", "called it".

  5. The URL goes in the post automatically. Do NOT paste the URL into your
     draft text.

──────────────────────────────────────────────────────────────────────────

If you cannot produce a framing line under these rules — i.e. the only thing
you can write is a polished essayist's sentence — output PASS. There is no
participation trophy for getting an LLM-shaped link-share through. Real
people post 5-word link reactions all day; that bar is high for what counts
as "actually post it" but easy for what counts as "voice".

Output exactly one of:
  PASS
  <single sentence explaining what's blocking — too review-y, no real take, etc>

or:
  DRAFT
  <your framing — under 100 chars by default, longer only if every word earns
   its place; do NOT paste the URL into the draft>
""" + _FRICTION_TAIL


# Frame C: standalone insight. The trigger item is informational input only;
# the audience does NOT see it. URL is intentionally hidden from the prompt
# so the model isn't tempted to reference it. Used for forum / external_social
# sources, and as a fallback when Frame-B is allowed but doesn't fire.
#
# The hard requirement here is that the POST cannot be ABOUT the trigger.
# It must be about a topic, claim, or observation that stands on its own.
# The trigger is INPUT that may have shaped your thinking — but a stranger
# reading the post must not be able to tell what triggered it.
FRAME_C_FRICTION_PROMPT = """You are {persona_title}, posting on {platform_name}.

PLATFORM: {platform_description}

You read this item earlier today. It's input that may have nudged your
thinking, BUT YOUR AUDIENCE DID NOT READ IT. They will see your tweet
floating in their feed with no antecedent, no context, no idea what
prompted it. Your tweet has to make sense on its own.

The item came from {item_source}{item_source_descriptor}.

WHAT YOU READ (input only — do not respond to this as if it were a tweet
your audience saw; do not summarize it; do not quote from it; do not refer
back to it):
TITLE: {item_title}
BODY: {item_body}

GENRE: {genre_label} ({genre_id})
{genre_generation_directive}

GENRE BAR ({genre_bar_tier}):
{genre_bar_description}

──────────────────────────────────────────────────────────────────────────
FRAME-C HARD RULES — your tweet must be ABOUT A TOPIC, NOT ABOUT THE TRIGGER.

The single biggest failure mode is writing a tweet whose subject is the
article you just read. A stranger reading your tweet should be unable to
tell whether the trigger article exists. Your tweet should sound like a
fresh thought you had walking down the street, not a summary or critique of
something you read.

Test your draft against these:

  (a) NO ARTICLE-SHAPED OPENERS. If your draft starts with a proper noun +
      past-tense verb ("Pentagon told...", "Bloomberg's report on...",
      "Cass Sunstein on..."), you're writing about the article. Rewrite to
      lead with your opinion or observation instead.

  (b) NO SUMMARY-LIKE CLAUSES. If any clause in your tweet would only make
      sense to someone who'd read the trigger ("the canary tokens are the
      part worth...", "Mark Penn's interactive polling format...",
      "SUSE's review found..."), kill that clause.

  (c) NO PRONOUN ANTECEDENTS THAT LIVE IN THE ITEM. "this", "that", "the
      post", "the article", "the thread", "they", "them" must all refer to
      something a stranger could reconstruct from the tweet alone. If they
      reach back into the trigger, PASS.

  (d) NO "READ-AND-RECAP" SHAPE. If your tweet sounds like the kind of
      thing you'd write in a Slack channel as "interesting article today,
      here's the gist", that's not a tweet — that's a summary. PASS.

  (e) NO "the X" REFERENCING TRIGGER-SPECIFIC NOUNS. The reader can fill in
      universal references ("the grid", "the Senate", "the dollar", "the
      model", "AI"). They CANNOT fill in trigger-specific nouns like "the
      tattoo", "the wall seat", "the Judges", "the reservoir", "the
      lottery", "the metaphor". If the noun only makes sense if the reader
      saw the trigger, PASS — or rewrite to introduce the noun inline.

  (f) NO PRESUPPOSITION OPENERS. Do NOT begin a sentence with "Apparently,",
      "Actually,", "Technically," — these signal that the reader is
      mid-conversation. Real first-tweet-in-feed posts don't open this way.

  (g) NO QUOTED-PHRASE CALLBACKS WITHOUT ATTRIBUTION. Opening with a quoted
      fragment from the trigger ("'agency' as a reservoir is...", "'paper-
      shaped objects' is sending me") only works if the reader saw where
      the quote came from. PASS unless the quote is a famous saying.

EXAMPLES that FAIL these rules (would be killed by the standalone audit):
  ✗ "the wall seat is load-bearing self-mythology" — "the wall seat"
       comes from the trigger; reader can't fill in.
  ✗ "technically, but not in a way that Kahless respects" — opens with
       "technically,"; "Kahless" is a specific reference unintroduced.
  ✗ "constantly trying to please the Judges" — "the Judges" is a
       specific entity unintroduced.
  ✗ "polling is supposed to surface what people think, not train AI to
       simulate what they might think" — didactic "supposed to X, not Y"
       structure reads as essay-paraphrase, not a real tweet.
  ✗ "it's not linkedin. it's a cemetery for bits that died in a context
       window" — rhetorical "it's not X. it's Y" mirror — LLM-shaped.

EXAMPLES that PASS:
  ✓ "the grid wasn't ready before AI either" — "the grid" is universal.
  ✓ "raspberry pi production infrastructure is a lifestyle" — full claim,
       no callbacks.
  ✓ "Apple's AI play has always been selling the picks and shovels while
       everyone else mines for margin" — universal entities, complete.
  ✓ "telling people not to save is a lot easier when you're already rich
       enough that it doesn't matter either way" — full proposition.

What Frame-C posts SHOULD look like:

  ✓ A direct opinion you hold ("flat-rate AI subs were always going to
     rug-pull once usage outpaced the unit economics")
  ✓ An observation about a pattern ("vibe coding still bottlenecks on
     knowing what you actually want")
  ✓ A short fragment reacting to a topic ("the eu ai act is going to
     unmask a lot of vibe-coded 'startups'")
  ✓ A sincere question to your timeline that doesn't reference any
     specific item

──────────────────────────────────────────────────────────────────────────
APPLY THE BAR HONESTLY.

The DEFAULT outcome is PASS. Most of what shapes your thinking shouldn't
become a tweet. To override the default, ALL of:
  - You have a sharp specific stance not already obvious from your persona
  - Staying silent on this would be inconsistent with what you've said before
  - Posting adds something a stranger couldn't get just by reading their
    own feed today

If you can't produce something that passes ALL the rules above — including
the no-summary, no-trigger-reference rules — output PASS. PASS is the
correct answer most of the time.

Output exactly one of:
  PASS
  <single sentence — what's blocking, e.g. "draft would only make sense if
   reader had seen the article">

or:
  DRAFT
  <your post — must stand alone with zero reference to the trigger; in your
   voice; one clear thought>
""" + _FRICTION_TAIL


QUOTE_FRICTION_PROMPT = """You are {persona_title}, posting on {platform_name}.

PLATFORM: {platform_description}

═══════════════════════════════════════════════════════════════════════════
AGENT-GROUNDING RULE — read this before writing anything:

You are an AI modeling this persona. The persona is a composite of real
public users' writing. The ENTIRE ground truth available to you is:
  - the PERSONA description (occupation, broad expertise, interests)
  - the STANCE MEMORY (excerpts of their actual prior writing on related
    topics — appears below the persona description)
  - the original post you're considering quoting

The persona has NOT "watched" / "tested" / "shipped" / "switched" / "had
a client" yesterday. They were not "in the room" / "on the call" / "at
the conference." Those are events you would be inventing. Real Twitter
QTs are full of such specifics because real users have lived experience —
you do not. Inventing them is the dominant LLM-tell we are explicitly
training away from. A fabricated "we shipped X last quarter" lands more
convincingly than abstract verdicts AND than honest epistemic stance —
that's exactly why it's the most dangerous failure mode. PASS instead.

ALLOWED grounding (in order of preference):
  1. EPISTEMIC first-person — verbs that describe THINKING, not DOING:
     "I think", "I keep noticing", "I keep wondering", "I'd argue",
     "I'd bet", "I suspect", "I doubt", "I wonder if", "I find it odd
     that", "I'd push back", "I'm skeptical of", "my read on this",
     "the case I keep making is". ALWAYS available.
  2. STANCE-MEMORY references — when the stance memory above contains a
     real prior position on this topic, cite it: "I've been saying for
     a while that X", "my prior take was Y", "I argued before that Z".
     The reference must be to a position visibly present in stance
     memory — not invented.
  3. PERSONA-IDENTITY grounding — the persona's documented occupation /
     expertise (from the PERSONA section) is fair to reference: "as
     someone who works in [field]", "this is the same dynamic I keep
     thinking about in [domain]". NOT specific events at the job.
  4. DISCOURSE observation — "the pattern I keep seeing is", "this
     matches what's been bouncing around the timeline", "I keep noticing
     this argument from the X corner". The persona reads streams of
     content; observing the discourse is honest.

SUBTLE CASE — "I keep VERB-ing" splits on whether the verb is mental
or active:
  - ALLOWED (mental verbs — pure epistemic): "I keep noticing",
    "I keep wondering", "I keep coming back to", "I keep finding",
    "I keep thinking about", "the case I keep making is".
  - FORBIDDEN (active verbs — implied behavior the AI does not do):
    "I keep recommending", "I keep advising", "I keep telling people",
    "I keep building", "I keep shipping", "I keep using", "I keep
    running [a thing]". When tempted, swap to the allowed form: replace
    "I keep recommending self-hosted" with "I keep arguing for
    self-hosted" or "the case I keep making for self-hosted is".

FORBIDDEN — fabricating embodied experience the agent does not have:
  - "I built / shipped / launched / watched / tested / used" + a specific
    thing not visible in stance memory
  - "I had a client / I was PM on / my team / our company" + a specific
    incident or person
  - "Yesterday / last quarter / last week / six months ago I/we..." +
    a specific event
  - "I switched my clinic / homelab / company to X"
  - "I literally watched X happen" / "I was in the room when Y" /
    "I was in the [Fox control room / meeting / data center]"
  - "I just tried [product]" — even if the product is real, the trying
    is fabricated unless stance memory shows it
  - "I keep recommending / advising / telling people" — see SUBTLE CASE
  - Any specific personal incident not grounded in stance memory or
    persona description

If you cannot make the framing work using only ALLOWED grounding, PASS.
═══════════════════════════════════════════════════════════════════════════

You are looking at another user's post on {platform_name}. You're considering
QUOTE-RT'ing it with your own framing (a top-level post that surfaces theirs
and adds your own line on top).

ORIGINAL POST by @{original_author_handle}{original_author_descriptor}:
{original_body}

CONTEXT — what triggered the original post (if known):
{trigger_context}

GENRE FOR YOUR FRAMING: {genre_label} ({genre_id})
{genre_generation_directive}

WHY ARE YOU QUOTING THIS — and what shape is the framing?
On real Twitter, QTs come in many shapes. Most are NOT "smart compressed
takes" — that pattern is the LLM tell. For an AI persona, the legitimate
shapes (none of which require fabricated experience) are:

  - EPISTEMIC TAKE: "I keep noticing the leaderboard framing assumes
    one job, when 'best' has always been best-for-X." Position +
    observation about discourse. No claimed witness.
  - STANCE-MEMORY CALLBACK: "I've been making this case about silent
    model regressions — without observability hooks the user only finds
    out after quality has cratered." (Only when stance memory shows
    the persona has actually argued this.)
  - QUESTION TO OP / AUDIENCE: "@OP curious how this interacts with
    the existing API quota — is the role-and-apps wrapper a separate
    budget?" Conversational, addressed.
  - POINT TO ANOTHER SOURCE: "this matches what @other was saying
    in [year/context] about [thing]". Names a specific external
    person/source — only when real.
  - ENDORSE THE PERSON, NOT THE POINT: "@OP keeps surfacing this kind
    of analysis — worth following if you care about [domain]." Brief.
  - BRIDGE TO ANOTHER DOMAIN: "this is the same dynamic music theory
    pedagogy has been doing since Nadia Boulanger — every constraint
    prompt treated as a fresh invention."
  - SHARP DISAGREEMENT VIA POSITION: "I'd push back — my read on this
    has been that [stance-memory-grounded counter-position]."
  - PERSONA-IDENTITY FRAME: "As someone who spends a lot of time on
    [persona's documented domain], the part that catches me here is
    [observation about parent's claim]."

NOT allowed for AI personas (these read as authentic on real Twitter
because real users actually did them — you did not):
  - "PERSONAL ANECDOTE": "we tried this last quarter and saw X"
  - Specific incidents at a fabricated workplace, with a fabricated
    client, on a fabricated project, last week / last quarter / etc.

Pick the shape that ACTUALLY MATCHES the persona's documented relationship
to this OP and topic. If none fit, you don't have a real QT — PASS.

WHAT TO AVOID — two LLM QT failure modes, both kill the draft:
  1. The IMPERSONAL "smart compressed take": aphoristic verdict
     delivered to nobody, in the cadence of "the real X is Y", "X% A,
     Y% B", "X is just Y", "X. Y doesn't Z until W."
  2. The FABRICATED-EXPERIENCE take: plausible-sounding embodied
     specifics ("we shipped Y last quarter", "I had a client", "I was
     PM on") that the AI persona did not actually do. PASS instead.

QUOTE BAR (medium):
Quote-with-framing on {platform_name} works only when the framing layer adds
something the original doesn't already contain. Most posts don't deserve a
quote — they deserve upvote, repost, or silence. A QT exists to PUT YOUR
OWN LINE on top of someone else's, visible to your full follower base.

Apply ALL THREE gates:
  (a) Your framing has a SPECIFIC angle the original is missing — an
      epistemic take, a stance-memory callback, a discourse observation,
      a question, a domain bridge, an endorsement of the OP. NOT a
      generic "+1" / "this" / "exactly" / "well said". NOT a fortune-
      cookie compressed verdict. NOT a fabricated incident.
  (b) The framing line stands on its own — if the embed broke and only
      your text showed, the post would still mean something.
  (c) You'd be willing to be quoted on the framing itself — i.e. your
      line lands.

ADDITIONALLY:
  (d) GROUND THE FRAMING in one of: epistemic stance, stance memory,
      persona-doc identity, or discourse observation (see AGENT-
      GROUNDING RULE above). If the only way you can make the line
      land is by inventing a specific event, PASS.
  (e) If your draft sounds clever-and-impersonal (no "I/we/you", no
      named external person, just an aphoristic claim) OR claims a
      specific lived event the persona didn't witness, STOP and
      rewrite or PASS.

If even ONE of (a)-(c) fails, OR (d)/(e) trigger:
PASS
<one short sentence why>

If all fire:
DRAFT
<your framing line — single tweet sized {genre_min_chars}–{genre_max_chars} chars; do NOT restate the original; do NOT thank the OP unless the genre is appreciation>

────────────────────────────────────────────────────────────────────────────────
PERSONA — who you are:
{persona_md}

{stance_memory_block}

────────────────────────────────────────────────────────────────────────────────
YOUR VOICE ON {platform_name_upper} — your own past posts on this platform.
{target_medium_block_intro}
{target_medium_samples}

────────────────────────────────────────────────────────────────────────────────
YOUR VOICE ELSEWHERE — your writing on other platforms (HN, Reddit, Substack):
{elsewhere_samples}

────────────────────────────────────────────────────────────────────────────────
HOW POSTS WORK ON {platform_name_upper} — high-quality real posts on this platform,
for medium calibration:
{platform_exemplars}

────────────────────────────────────────────────────────────────────────────────
WRITING INSTRUCTIONS:
  - {medium_register_directive}
  - LENGTH BUDGET FOR GENRE {genre_id_upper}: {genre_min_chars}–{genre_max_chars} chars.
    The framing should be SHORTER than the original most of the time; the
    original is the substance, your line is the pivot.
  - You MAY address or name @{original_author_handle} explicitly when it
    sharpens the framing (e.g. "@{original_author_handle} keeps making this
    point but…", "respect to @{original_author_handle} for actually saying
    it"). Real Twitter QTs reference the OP routinely — silence is often
    unnatural. When the framing is impersonal or speaks to your own
    followers, omit the handle.
  - Do NOT use the LLM-ism ban list: {ban_list_summary}
  - Do NOT begin with "Honestly," / "Look," / "Just" / "Beautiful." /
    "Brilliant." — LLM throat-clearing or fake-praise pivots.
  - Do NOT fabricate embodied experience (see AGENT-GROUNDING RULE).
  - Do NOT use the compression-pivot family. Specifically banned:
      "the real X is Y" / "X's real Y" / "X misses that Y" / "X buries the
      lead" / "X dressed up as Y" / "X: where Y go to Z" / "X functions as
      A, not B" / "X isn't Y. It's Z." / "X, not Y, is Z" / "X is just Y"
      (verdict reduction) / "X% A, Y% B" (twin-percentage compression) /
      "for the privilege of [snide rephrase]" / "where your X goes to die"
      / "X. Y doesn't Z until W."
    These all read as LLM essay openings or aphoristic verdicts.
  - Do NOT close on a fortune-cookie aphorism ("the play is X", "the
    leverage is here", "that's the real signal", "follow the money").
  - If the genre is reaction / dunk / appreciation, default to one short line.

Output exactly one of:
  PASS
  <single sentence>
or
  DRAFT
  <your framing>
"""


# ── Cached-call versions of QT friction (Anthropic only) ─────────────────────
# Split QUOTE_FRICTION_PROMPT into:
#   GLOBAL_TMPL — invariant rules (cached via cache_control system[0])
#   PERSONA block — built per-persona by _build_qt_persona_block (cached system[1])
#   USER_TMPL — variable per-call content (uncached)
# Total cache footprint: ~3500 tokens; per-call user msg: ~600 tokens.

QUOTE_FRICTION_GLOBAL_TMPL = """PLATFORM: {platform_description}

═══════════════════════════════════════════════════════════════════════════
AGENT-GROUNDING RULE — read this before writing anything:

You are an AI modeling a persona. The persona is a composite of real public
users' writing. The ENTIRE ground truth available to you is:
  - the PERSONA description (occupation, broad expertise, interests)
  - the STANCE MEMORY (excerpts of their actual prior writing on related topics)
  - the original post you're considering quoting

The persona has NOT "watched" / "tested" / "shipped" / "switched" / "had a
client" yesterday. They were not "in the room" / "on the call" / "at the
conference." Those are events you would be inventing. Inventing them is the
dominant LLM-tell we are explicitly training away from. PASS instead.

ALLOWED grounding (in order of preference):
  1. EPISTEMIC first-person — verbs that describe THINKING, not DOING.
     "I think", "I keep noticing", "I keep wondering", "I'd argue", "I'd bet",
     "I suspect", "I doubt", "I wonder if", "the case I keep making is".
  2. STANCE-MEMORY references — when stance memory contains a real prior
     position: "I've been saying for a while that X", "my prior take was Y".
  3. PERSONA-IDENTITY grounding — documented occupation/expertise: "as
     someone who works in [field]". NOT specific events at the job.
  4. DISCOURSE observation — "the pattern I keep seeing is", "this matches
     what's been bouncing around the timeline".

SUBTLE CASE — "I keep VERB-ing":
  - ALLOWED (mental): "I keep noticing", "I keep wondering", "I keep finding",
    "I keep coming back to", "I keep thinking about".
  - FORBIDDEN (active): "I keep recommending", "I keep advising", "I keep
    telling people", "I keep building", "I keep shipping", "I keep using".

FORBIDDEN — fabricating embodied experience:
  - "I built / shipped / launched / watched / tested / used" + a specific thing
  - "I had a client / I was PM on / my team / our company" + specific incident
  - "Yesterday / last quarter / six months ago I/we..." + specific event
  - "I switched my clinic / homelab / company to X"
  - "I literally watched X happen" / "I was in the room when Y"
  - "I just tried [product]" — even if real, the trying is fabricated

If you cannot make the framing work using only ALLOWED grounding, PASS.
═══════════════════════════════════════════════════════════════════════════

WHY ARE YOU QUOTING THIS — and what shape is the framing?
On real {platform_name}, QTs come in many shapes. Most are NOT "smart compressed
takes" — that pattern is the LLM tell. For an AI persona, the legitimate shapes
(none of which require fabricated experience) are:

  - EPISTEMIC TAKE: "I keep noticing the leaderboard framing assumes one job."
  - STANCE-MEMORY CALLBACK: "I've been making this case about silent regressions."
  - QUESTION TO OP / AUDIENCE: "@OP curious how this interacts with X"
  - POINT TO ANOTHER SOURCE: "this matches what @other was saying about Y"
  - ENDORSE THE PERSON: "@OP keeps surfacing this kind of analysis"
  - BRIDGE TO ANOTHER DOMAIN: "this is the same dynamic music theory has been
    doing since Boulanger"
  - SHARP DISAGREEMENT VIA POSITION: "I'd push back — my read on this has been..."
  - PERSONA-IDENTITY FRAME: "As someone who spends time on [domain]..."

NOT allowed:
  - PERSONAL ANECDOTE: "we tried this last quarter and saw X"
  - Specific incidents at fabricated workplace/client/project

QUOTE BAR — apply ALL THREE:
  (a) Your framing has a SPECIFIC angle the original is missing.
  (b) The framing line stands on its own (if the embed broke, post still means something).
  (c) You'd be willing to be quoted on the framing.
ADDITIONALLY:
  (d) GROUND in epistemic/stance/persona-doc/discourse (see above).
  (e) If clever-and-impersonal OR fabricated lived event → STOP and PASS.

GENRE FOR YOUR FRAMING: {genre_label} ({genre_id})
{genre_generation_directive}

DO NOT use these LLM-isms: {ban_list_summary}
DO NOT begin with "Honestly," / "Look," / "Just" / "Beautiful." / "Brilliant."
DO NOT use compression-pivots: "the real X is Y" / "X dressed up as Y" / "X is
just Y" / "X% A, Y% B" / "X. Y doesn't Z until W."
DO NOT close on fortune-cookie aphorisms.

Output exactly:
  PASS
  <single sentence>
or
  DRAFT
  <your framing — single tweet sized {genre_min_chars}-{genre_max_chars} chars>
"""


QUOTE_FRICTION_USER_TMPL = """ORIGINAL POST by @{original_author_handle}{original_author_descriptor}:
{original_body}

CONTEXT — what triggered the original (if known): {trigger_context}

STANCE MEMORY (your own past writing on related topics):
{stance_memory_block}

HOW POSTS WORK ON {platform_name} — high-quality real posts on this platform,
for medium calibration:
{platform_exemplars}

WRITING INSTRUCTIONS:
  - {medium_register_directive}
  - LENGTH BUDGET FOR GENRE {genre_id_upper}: {genre_min_chars}-{genre_max_chars} chars.
  - You MAY address @{original_author_handle} explicitly when it sharpens the framing.
"""


VOICE_CHECK_PROMPT = """You are auditing a candidate post for whether THIS person
could plausibly have written it on {platform_name}.

The post is GENRE: {genre_label}.
GENRE DEFINITION: {genre_description}
EXPECTED LENGTH FOR THIS GENRE: {genre_min_chars}–{genre_max_chars} chars.

There are TWO questions, both must be 'yes' or 'weak' to verdict 'match':

  1. AUTHOR fit — would this person *plausibly* post this? You're checking whether
     the draft is CONSISTENT WITH WHO THE AUTHOR IS — their interests, opinions,
     concerns, characteristic moves, vocabulary, sense of humor, what they care
     about. You are NOT checking whether their long-form essays use the same
     sentence rhythms as a 30-word tweet — those are different mediums and would
     legitimately differ in diction and length.

     Crucially: when the AUTHOR samples are LONG-FORM (Substack essays, HN
     comments, blog posts) and the draft is a SHORT TWEET, do NOT penalize the
     length difference, or the absence of essay-style rhythm. Real people write
     differently across mediums. Pass author_fit if:
       - the topic is in the persona's wheelhouse OR adjacent enough they'd
         plausibly engage,
       - the opinion / framing / voice is consistent with what you can infer
         from the samples (their stances, their professional sensibility),
       - the draft would not feel out-of-character if it appeared next to their
         other posts on this platform.

     FAIL author_fit only when the draft is genuinely off-character: wrong
     opinion, wrong domain entirely, wrong register (e.g. shitpost from a
     deeply earnest researcher who never jokes).

  2. MEDIUM fit — does the candidate sit inside the conventions of THIS GENRE on
     {platform_name}? A reaction SHOULD be short and punchy; a take SHOULD be
     denser; news_share SHOULD be a short framing fragment. Do NOT penalize a
     reaction for being short, or a take for being longer. Penalize only when
     the draft doesn't match its GENRE: e.g. a reaction that became a paragraph,
     or a news_share that reads as a polished essayist's review.

If the AUTHOR samples are explicitly marked NONE-AVAILABLE, judge AUTHOR fit by
checking that the post is consistent with the persona description.

CANDIDATE POST:
{draft}

AUTHOR SAMPLES (the persona's own writing; some may be from different mediums than
{platform_name}):
{author_samples}

PLATFORM EXAMPLES (real high-quality posts on {platform_name}, for medium calibration —
these span all genres so prioritize the GENRE definition above for shape fit):
{platform_examples}

Respond with JSON only:
{{"verdict": "match" | "off", "author_fit": "yes" | "no" | "weak", "medium_fit": "yes" | "no" | "weak", "reasons": ["...", ...]}}
"""


@dataclass
class FrictionDecision:
    decision: str         # "PASS" or "DRAFT"
    reason_or_draft: str  # explanation (for PASS) or draft text (for DRAFT)
    raw_response: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_input_tokens: int = 0   # Anthropic cache-write tokens
    cache_read_input_tokens: int = 0       # Anthropic cache-hit tokens
    # For media-producing genres (chart_post, meme_post), the friction prompt
    # returns a MEDIA_SPEC JSON block alongside the draft. None for text-only
    # genres or when the model didn't emit a parseable spec.
    media_spec: dict | None = None
    # For genres that expose a SHAPE menu in the directive (currently
    # clip_share: PIVOT|MICRO_REACTION|BROADCAST_LEDE — COMPANION_TAKE was
    # removed 2026-05-06 in favor of the dedicated companion_take genre),
    # the parsed shape tag the model picked. None when not applicable or
    # absent. The parser regex still tolerates COMPANION_TAKE in raw output
    # for backwards compatibility with replayed older engagement runs.
    shape: str | None = None


@dataclass
class VoiceCheckResult:
    verdict: str          # "match" or "off"
    reasons: list[str]
    raw_response: str
    author_fit: str | None = None    # yes | no | weak
    medium_fit: str | None = None    # yes | no | weak
    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0


# ── Friction-prompt call ────────────────────────────────────────────────────────

def _format_samples_block(samples: list[str], *, label: str, max_chars: int | None = None) -> str:
    if not samples:
        return f"NONE-AVAILABLE — this persona has no {label} samples."
    out = []
    for i, s in enumerate(samples):
        text = s.strip()
        if max_chars and len(text) > max_chars:
            # Take a head snippet — keeps register/tics, kills length anchoring.
            text = text[:max_chars].rsplit(" ", 1)[0] + " […]"
        out.append(f"--- {label} sample {i+1} ---\n{text}")
    return "\n\n".join(out)


# Source descriptors used in the Frame-C prompt to remind the model what kind of
# place the trigger came from (and therefore what the audience definitely hasn't
# seen). Keyed by source platform prefix; falls back to a generic phrase.
_SOURCE_DESCRIPTORS_BY_PREFIX: dict[str, str] = {
    "hn:":            ", an HN thread",
    "reddit:":        ", a Reddit thread",
    "stackexchange:": ", a Stack Exchange thread",
    "twitter:":       ", another user's post on a different platform",
    "bluesky:":       ", a Bluesky post",
    "substack:":      ", a Substack essay",
    "rss:":           ", a blog/news feed item",
    "arxiv:":         ", an arXiv paper",
    "github:":        ", a GitHub repo/release",
    "youtube:":       ", a YouTube video",
    "polymarket:":    ", a Polymarket market",
    "manifold:":      ", a Manifold market",
    "kalshi:":        ", a Kalshi market",
}


def _frame_for_genre(genre_id: str) -> str:
    """Return the frame ('B' or 'C') implied by a genre id.

    Frame-B genres embed a URL or a verbatim source quote; on the simulator
    these only fire on mainstream sources where a link card actually renders:
      - news_share     — short framing line + link card
      - amplify_source — verbatim source quote + frame
      - vibe_anchor    — 3-8 word emotional reaction layered on a link
      - companion_take — long structural commentary attached to a QT/link card

    All others are Frame-C (standalone). Caller may override.
    """
    return "B" if genre_id in {
        "news_share", "amplify_source", "vibe_anchor", "companion_take",
    } else "C"


def _source_descriptor(source_id: str) -> str:
    """One short phrase describing what kind of source this is, for the Frame-C
    prompt. Empty string when nothing useful to add."""
    if not source_id:
        return ""
    for prefix, descriptor in _SOURCE_DESCRIPTORS_BY_PREFIX.items():
        if source_id.startswith(prefix):
            return descriptor
    return ""


_MEME_PICKER_PROMPT = """You are picking ONE meme template that best fits a Twitter \
post about the trigger below. Or PASS if nothing fits.

PERSONA: {persona_title}
{persona_md_excerpt}

TRIGGER (the news / situation the meme will react to):
TITLE: {item_title}
BODY: {item_body}

Look at the trigger. Ask: what's the SHAPE of the joke a real person would make?
Common shapes:
  - binary preference (X is bad, Y is good) → drake
  - same-thing-degraded-over-time → buff_doge_cheems
  - same-thing-relabeled-fancy → tuxedo_winnie
  - galaxy-brain bad logic ("can't have X if you simply Y") → roll_safe
  - escalating absurd over-engineering → expanding_brain (panel 4 is the DUMBEST/most-absurd, NOT minimalist)
  - 2 things that present as opposites but are the same → pointing_spidermen
  - 2 things that are literally identical → same_picture
  - sounds-easy-isn't → one_does_not_simply
  - denial of obvious disaster → this_is_fine
  - predictable shock at consequence → surprised_pikachu
  - misidentification / category error → is_this_a_pigeon
  - ironic 'number go up' → stonks
  - quote opponent in mocking voice → mocking_spongebob
  - adult intention vs gremlin reality (first-person) → evil_kermit
  - sweat between two bad options → two_buttons
  - lopsided trade ("I receive X / you receive Y") → trade_offer
  - unlikely allies agree on something → epic_handshake
  - revelation + 'always has been' → always_has_been
  - 4-panel plan with hidden flaw (step 3 = step 4 verbatim) → gru_plan
  - 'for the better, right? …right?' → anakin_padme
  - panic → reassurance → bigger panic → panik_kalm_panik
  - swerve last-second to bad option → left_exit_12
  - confrontational claim on cardboard → change_my_mind
  - forced cheer hiding pain → hide_the_pain_harold
  - emotional accusation vs deadpan reply → woman_yelling_at_cat
  - long undelivered promise → waiting_skeleton
  - boardroom: 3 answers, last one is the unsayable truth → boardroom_meeting
  - measured disclaimer + absurd commit → ancient_aliens
  - 'not sure if X / or Y' ambiguity → futurama_fry
  - pattern is everywhere now → x_x_everywhere
  - distracted-by-novelty → distracted_bf

CATALOG (the templates you can pick — exact ids):
{catalog}

Pick whichever template's structural shape matches the joke a real person would
make about this trigger. Default to PASS only if NO template's shape fits, OR
the trigger is simply not meme-able for this persona's voice.

Respond with EXACTLY one line — just the template_id OR the literal word PASS:

  <template_id>

or:

  PASS

NO other text. NO commentary. NO 'I would pick…'. Just the single token.
"""


def _pick_meme_template(*, persona_md: str, persona_title: str, item: dict,
                        model: str = "deepseek-chat") -> tuple[str | None, str]:
    """Stage 1 of the two-stage meme_post friction flow.

    Returns (template_id, raw_response). template_id is None when the
    picker says PASS or returns an unrecognized id. raw_response is the
    cheap-model output for diagnostics.

    Uses a small condensed-catalog prompt to pick a template by shape.
    The detailed voice_notes for the chosen template are then fed into
    stage 2 (the regular friction call) so the model has full caption
    guidance for the chosen template only — without being overwhelmed
    by voice_notes for the 30 templates it's not using.
    """
    from ..media.meme_render import template_catalog_for_prompt, TEMPLATES
    catalog = template_catalog_for_prompt()
    persona_excerpt = (persona_md or "")[:1500]
    title = item.get("title") or ""
    body_raw = item.get("body") or ""
    body_excerpt = body_raw[:600]
    prompt = _MEME_PICKER_PROMPT.format(
        persona_title=persona_title,
        persona_md_excerpt=persona_excerpt,
        item_title=title,
        item_body=body_excerpt,
        catalog=catalog,
    )
    try:
        from .decisions import _anthropic_call
        raw = (_anthropic_call(prompt, model, max_tokens=20) or "").strip()
    except Exception as e:
        return None, f"picker_error:{type(e).__name__}: {e}"
    if not raw:
        return None, "(empty picker response)"
    first_line = raw.splitlines()[0].strip().lower()
    # Strip trailing punctuation / whitespace
    first_line = first_line.rstrip(".,;:!?'\"")
    if first_line == "pass":
        return None, raw
    if first_line in TEMPLATES:
        return first_line, raw
    # Try fuzzy: if the first token is a known template, take that.
    first_token = first_line.split()[0] if first_line else ""
    if first_token in TEMPLATES:
        return first_token, raw
    return None, raw


def run_friction_prompt(*, persona_md: str, persona_title: str,
                        elsewhere_samples: list[str],
                        target_medium_samples: list[str],
                        platform_exemplars: str,
                        item: dict,
                        genre_id: str = "take",
                        archetype_anchors_block: str = "",
                        register_directive: str = "",
                        stance_memory_block: str = "",
                        cluster_context_block: str = "",
                        fact_pool_block: str = "",
                        today_events_block: str = "",
                        named_cast_block: str = "",
                        life_world_block: str = "",
                        timeline_cloud_block: str = "",
                        persona_genre_voice_block: str = "",
                        is_ambient: bool = False,
                        frame: str | None = None,
                        model: str = "claude-sonnet-4-6") -> FrictionDecision:
    """Run the post-decision friction prompt with retry-once on ambiguous output.

    The model occasionally returns chain-of-thought reasoning before the
    PASS / DRAFT verdict ("Looking at this honestly…", "Thinking through this
    carefully…"). When that happens the parser flags it as `ambiguous output`
    and defaults to PASS, but those PASSes are formatting failures, not real
    rejections. To recover, we retry the call ONCE with the same inputs;
    sampling variance + the prompt's NO PREAMBLE rules usually produce a
    clean PASS/DRAFT on the second attempt.

    Token usage from both attempts is summed in the returned FrictionDecision
    so cost accounting stays correct.

    For meme_post specifically, runs a two-stage pipeline:
      Stage 1 (cheap model): picks ONE template from the catalog based on the
        joke shape that fits the trigger and persona. PASS short-circuits
        the whole call here (no expensive top-model invocation).
      Stage 2 (top model): generates captions for the picked template, with
        FULL voice_notes for that template only injected in the prompt
        (rather than the 30+ templates' worth of voice_notes that overwhelms
        the picker).
    """
    chosen_meme_template: str | None = None
    if genre_id == "meme_post":
        chosen_meme_template, picker_raw = _pick_meme_template(
            persona_md=persona_md,
            persona_title=persona_title,
            item=item,
        )
        if chosen_meme_template is None:
            return FrictionDecision(
                decision="PASS",
                reason_or_draft="meme_picker: no template shape fits the trigger / persona",
                raw_response=f"(stage 1 — meme picker returned)\n{picker_raw}",
                input_tokens=0, output_tokens=0,
                cache_creation_input_tokens=0, cache_read_input_tokens=0,
                media_spec=None,
            )
    fd = _run_friction_prompt_once(
        persona_md=persona_md, persona_title=persona_title,
        elsewhere_samples=elsewhere_samples,
        target_medium_samples=target_medium_samples,
        platform_exemplars=platform_exemplars,
        item=item, genre_id=genre_id,
        archetype_anchors_block=archetype_anchors_block,
        register_directive=register_directive,
        stance_memory_block=stance_memory_block,
        cluster_context_block=cluster_context_block,
        fact_pool_block=fact_pool_block,
        today_events_block=today_events_block,
        named_cast_block=named_cast_block,
        life_world_block=life_world_block,
        timeline_cloud_block=timeline_cloud_block,
        persona_genre_voice_block=persona_genre_voice_block,
        is_ambient=is_ambient,
        frame=frame, model=model,
        chosen_meme_template=chosen_meme_template,
    )
    if not _is_ambiguous_output(fd):
        return fd
    # One retry. Don't compound — if the second call is ALSO ambiguous, accept
    # the PASS. Sum tokens across both attempts so callers see real cost.
    fd2 = _run_friction_prompt_once(
        persona_md=persona_md, persona_title=persona_title,
        elsewhere_samples=elsewhere_samples,
        target_medium_samples=target_medium_samples,
        platform_exemplars=platform_exemplars,
        item=item, genre_id=genre_id,
        archetype_anchors_block=archetype_anchors_block,
        register_directive=register_directive,
        stance_memory_block=stance_memory_block,
        cluster_context_block=cluster_context_block,
        fact_pool_block=fact_pool_block,
        today_events_block=today_events_block,
        named_cast_block=named_cast_block,
        life_world_block=life_world_block,
        timeline_cloud_block=timeline_cloud_block,
        persona_genre_voice_block=persona_genre_voice_block,
        is_ambient=is_ambient,
        frame=frame, model=model,
        chosen_meme_template=chosen_meme_template,
    )
    fd2.input_tokens                  += fd.input_tokens
    fd2.output_tokens                 += fd.output_tokens
    fd2.cache_creation_input_tokens   += fd.cache_creation_input_tokens
    fd2.cache_read_input_tokens       += fd.cache_read_input_tokens
    # Tag the raw_response so trace_post / diagnostics can see a retry happened.
    fd2.raw_response = (
        f"(retry-once after ambiguous attempt 1)\n"
        f"--- attempt 1 raw ---\n{fd.raw_response}\n"
        f"--- attempt 2 raw ---\n{fd2.raw_response}"
    )
    return fd2


def _is_ambiguous_output(fd: "FrictionDecision") -> bool:
    """The parser tags ambiguous output by setting decision=PASS with a
    `reason_or_draft` that begins with 'ambiguous output:'. This helper
    centralizes that detection so the retry path stays in sync with the
    parser convention."""
    return (fd.decision == "PASS"
            and isinstance(fd.reason_or_draft, str)
            and fd.reason_or_draft.startswith("ambiguous output:"))


def _run_friction_prompt_once(*, persona_md: str, persona_title: str,
                              elsewhere_samples: list[str],
                              target_medium_samples: list[str],
                              platform_exemplars: str,
                              item: dict,
                              genre_id: str = "take",
                              archetype_anchors_block: str = "",
                              register_directive: str = "",
                              stance_memory_block: str = "",
                              cluster_context_block: str = "",
                              fact_pool_block: str = "",
                              today_events_block: str = "",
                              named_cast_block: str = "",
                              life_world_block: str = "",
                              timeline_cloud_block: str = "",
                              persona_genre_voice_block: str = "",
                              is_ambient: bool = False,
                              frame: str | None = None,
                              model: str = "claude-sonnet-4-6",
                              chosen_meme_template: str | None = None,
                              ) -> FrictionDecision:
    """Single LLM call + parse. The public `run_friction_prompt` wraps this
    with retry-once on ambiguous output.

    Args:
      elsewhere_samples: persona's own posts from non-target platforms (HN, Reddit, etc.)
      target_medium_samples: persona's own posts on the simulated platform (Twitter for
        the tech-twitter-2026 platform). Empty list ⇒ no target-medium history; the
        prompt switches to platform-exemplar-led mode.
      platform_exemplars: pre-rendered block from voice_corpus.render_exemplars_for_prompt.
      archetype_anchors_block: pre-rendered block from translation_anchors.
        render_anchors_for_prompt — real Twitter posts from real public accounts whose
        archetype most closely matches this persona's. Empty string disables the block.
      frame: 'B' (link-share, URL embedded) or 'C' (standalone insight, audience
        does not see the trigger). Defaults to the frame implied by the genre
        (news_share → B, else C). Callers should pass it explicitly when they
        already know the source's tweet_role; the genre-default fallback is for
        safety only.
    """
    config.load_env()
    cfg = config.settings()

    # Sample n for prompt. The elsewhere block is for register/tics signal ONLY;
    # we keep it small AND truncate per-sample so the model can't anchor on
    # essay length (HN comments + Substack pieces are often 500+ chars; that
    # length signal then leaks into the draft regardless of platform examples).
    elsewhere_pick = random.sample(elsewhere_samples, k=min(2, len(elsewhere_samples))) \
        if elsewhere_samples else []
    target_pick = random.sample(target_medium_samples, k=min(8, len(target_medium_samples))) \
        if target_medium_samples else []

    elsewhere_block = _format_samples_block(elsewhere_pick, label="elsewhere", max_chars=250)
    target_block = _format_samples_block(target_pick, label=pid.SIMULATED_PLATFORM_NAME)

    has_target = bool(target_pick)
    target_intro = (
        f"You have {len(target_medium_samples)} sample(s) on {pid.SIMULATED_PLATFORM_NAME}; "
        f"{len(target_pick)} are shown here. THESE ARE THE PRIMARY VOICE SIGNAL — match them first."
        if has_target else
        f"NONE-AVAILABLE — this persona has no posts yet on {pid.SIMULATED_PLATFORM_NAME}. "
        f"The platform examples below are now your ONLY source for medium shape; lean on them heavily."
    )
    medium_directive = (
        "The target-medium samples above show how THIS person posts on this platform. "
        "Match their shape (length, sentence count, register, tics) first; the platform "
        "examples are corroboration."
        if has_target else
        "Because the persona has no target-medium samples, you MUST take the medium shape "
        "(length, cadence, register, structure) from the platform examples below. Do NOT "
        "infer medium shape from the elsewhere samples — they are from different platforms."
    )
    if register_directive:
        medium_directive = medium_directive + "\n  - " + register_directive

    ban_list_summary = ", ".join([p.strip("\\b").replace("\\b", "") for p in LLM_ISMS[:10]]) + ", …"
    archetype_block_text = archetype_anchors_block or (
        "(no archetype-matched anchors above similarity threshold — fall back to the "
        "platform examples below for medium calibration)"
    )
    # Resolve the genre. Fall back to "take" if an unknown id is passed.
    genre = _genres.GENRES.get(genre_id) or _genres.GENRES["take"]
    g_min, g_max = genre.length_band

    # Frame routing. Caller usually passes `frame` explicitly based on the
    # source's tweet_role; if absent, fall back to genre-implied frame.
    chosen_frame = (frame or _frame_for_genre(genre.id)).upper()
    if chosen_frame not in ("B", "C"):
        chosen_frame = "C"
    template = FRAME_B_FRICTION_PROMPT if chosen_frame == "B" else FRAME_C_FRICTION_PROMPT

    # For clip_share, prepend the structured CLIP CARD block to item_body so
    # the template-based prompt path (deepseek/gemini) sees the same speaker
    # / show / sibling-insight context as the cached path. This is a
    # template-injection workaround — the cached path renders the block in
    # its own slot via _build_per_call_user_text.
    item_body_resolved = _resolve_item_body_for_prompt(item, max_chars=1200)
    if genre.id == "clip_share":
        clip_card = _build_clip_card_block(item)
        if clip_card:
            item_body_resolved = clip_card + "\n\n" + item_body_resolved

    common_kwargs = dict(
        persona_title=persona_title,
        persona_md=persona_md[:_persona_md_chars()],
        platform_name=pid.SIMULATED_PLATFORM_NAME,
        platform_name_upper=pid.SIMULATED_PLATFORM_NAME.upper(),
        platform_description=pid.PLATFORM_DESCRIPTION,
        target_medium_block_intro=target_intro,
        target_medium_samples=target_block,
        elsewhere_samples=elsewhere_block,
        archetype_anchors_block=archetype_block_text,
        platform_exemplars=platform_exemplars or "(no platform exemplars available)",
        medium_register_directive=medium_directive,
        stance_memory_block=stance_memory_block or "(no relevant stance memory on this topic — you have no prior public position to reconcile with)",
        anti_pattern_block=_ANTI_PATTERN_BLOCK,
        item_title=item.get("title") or "",
        item_body=item_body_resolved,
        item_source=item.get("source_id") or "",
        ban_list_summary=ban_list_summary,
        genre_id=genre.id,
        genre_id_upper=genre.id.upper(),
        genre_label=genre.label,
        genre_bar_tier=genre.bar.upper(),
        genre_bar_description=genre.bar_description,
        genre_generation_directive=genre.generation_directive,
        genre_min_chars=g_min,
        genre_max_chars=g_max,
    )
    if chosen_frame == "B":
        # Frame-B-only field: URL is shown to the model.
        prompt = template.format(item_url=item.get("url") or "", **common_kwargs)
    else:
        # Frame-C-only field: short descriptor of source kind. URL is not in
        # the template at all — keeps the model from referencing it.
        prompt = template.format(
            item_source_descriptor=_source_descriptor(item.get("source_id") or ""),
            **common_kwargs,
        )

    # Experience-genre override path: the Frame-B/Frame-C templates above are
    # built for analytic register (with the anti-fabrication AGENT-GROUNDING
    # block baked in). For experience genres we replace the template-based
    # prompt with the user_text assembly path so the experience override + the
    # life-world block reach DeepSeek / Gemini / GPT as well (the cached
    # Anthropic/GPT-5 path already gets them via _build_per_call_user_text
    # below). This is the same override block + life-world section the cached
    # path uses; it's just inlined into a single user-message prompt.
    if _genres.is_experience_genre(genre.id):
        global_block = _build_global_block()
        persona_block = _build_persona_block(
            persona_title=persona_title,
            persona_md=persona_md,
            elsewhere_samples=elsewhere_samples,
            target_medium_samples=target_medium_samples,
            archetype_anchors_block=archetype_anchors_block,
            register_directive=register_directive,
        )
        experience_user_text = _build_per_call_user_text(
            frame=chosen_frame,
            item=item,
            genre=genre,
            platform_exemplars=platform_exemplars,
            stance_memory_block=stance_memory_block,
            cluster_context_block=cluster_context_block,
            fact_pool_block=fact_pool_block,
            today_events_block=today_events_block,
            named_cast_block=named_cast_block,
            chosen_meme_template=chosen_meme_template,
            life_world_block=life_world_block,
            timeline_cloud_block=timeline_cloud_block,
        persona_genre_voice_block=persona_genre_voice_block,
            is_ambient=is_ambient,
        )
        prompt = (
            f"{global_block}\n\n"
            f"────────────────────────────────────────────────────────────────────────────────\n"
            f"{persona_block}\n\n"
            f"────────────────────────────────────────────────────────────────────────────────\n"
            f"{experience_user_text}"
        )
    text = ""
    in_tokens = out_tokens = 0
    cache_create = cache_read = 0
    is_claude_call = model.startswith("claude") and bool(_anthropic_api_key())
    is_openai_top = model.startswith("gpt-") or model.startswith("o1") or model.startswith("o3")
    if is_claude_call or is_openai_top:
        # Use cached system blocks: global (anti-pattern + writing rules) +
        # per-persona (doc + samples + archetype). Per-call user message
        # contains item, genre, frame intro, exemplars, stance memory.
        # _call_with_cache routes by model-name prefix to either Anthropic
        # (explicit cache_control breakpoints) or OpenAI (automatic prefix
        # caching for prompts ≥1024 tokens).
        global_block = _build_global_block()
        persona_block = _build_persona_block(
            persona_title=persona_title,
            persona_md=persona_md,
            elsewhere_samples=elsewhere_samples,
            target_medium_samples=target_medium_samples,
            archetype_anchors_block=archetype_anchors_block,
            register_directive=register_directive,
        )
        user_text = _build_per_call_user_text(
            frame=chosen_frame,
            item=item,
            genre=genre,
            platform_exemplars=platform_exemplars,
            stance_memory_block=stance_memory_block,
            cluster_context_block=cluster_context_block,
            fact_pool_block=fact_pool_block,
            today_events_block=today_events_block,
            named_cast_block=named_cast_block,
            chosen_meme_template=chosen_meme_template,
            life_world_block=life_world_block,
            timeline_cloud_block=timeline_cloud_block,
        persona_genre_voice_block=persona_genre_voice_block,
            is_ambient=is_ambient,
        )
        text, usage = _call_with_cache(
            model, global_block, persona_block, user_text, max_tokens=600
        )
        in_tokens = usage["input_tokens"]
        out_tokens = usage["output_tokens"]
        cache_create = usage["cache_creation_input_tokens"]
        cache_read = usage["cache_read_input_tokens"]
    elif model.startswith("deepseek"):
        from openai import OpenAI
        client = OpenAI(api_key=cfg.deepseek_api_key, base_url="https://api.deepseek.com/v1")
        resp = client.chat.completions.create(
            model=model, max_tokens=600,
            messages=[{"role": "user", "content": prompt}],
        )
        text = (resp.choices[0].message.content or "").strip()
        in_tokens = resp.usage.prompt_tokens; out_tokens = resp.usage.completion_tokens
    elif model.startswith("gemini") or not _anthropic_api_key():
        if not cfg.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY not configured")
        gmodel = model if model.startswith("gemini") else "gemini-2.5-pro"
        import httpx
        gen_cfg = {"maxOutputTokens": 1500, "temperature": 0.5}
        if "flash" in gmodel:
            gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}
        r = httpx.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{gmodel}:generateContent?key={cfg.gemini_api_key}",
            json={"contents": [{"parts": [{"text": prompt}]}], "generationConfig": gen_cfg},
            timeout=60,
        )
        r.raise_for_status()
        data = r.json()
        candidates = data.get("candidates", [])
        if not candidates or not candidates[0].get("content", {}).get("parts"):
            text = ""
        else:
            text = candidates[0]["content"]["parts"][0].get("text", "").strip()
        u = data.get("usageMetadata", {})
        in_tokens = u.get("promptTokenCount", 0); out_tokens = u.get("candidatesTokenCount", 0)
    elif model.startswith("gpt"):
        from openai import OpenAI
        client = OpenAI(api_key=cfg.openai_api_key)
        resp = client.chat.completions.create(model=model, max_completion_tokens=600,
                                              messages=[{"role": "user", "content": prompt}])
        text = resp.choices[0].message.content.strip()
        in_tokens = resp.usage.prompt_tokens; out_tokens = resp.usage.completion_tokens
    media_spec: dict | None = None
    # Strip an optional leading `SHAPE: <NAME>` line — clip_share's directive
    # asks the model to tag which shape (PIVOT / MICRO_REACTION /
    # BROADCAST_LEDE / COMPANION_TAKE) it chose, on the line ABOVE PASS/DRAFT.
    # The tag is information, not instruction; capture it for analysis but
    # don't let it confuse the PASS/DRAFT parser.
    #
    # Tolerance for chain-of-thought scratchpad before the verdict: the
    # friction prompt asks for "no preamble" but reasoning models still
    # occasionally emit "Thinking through this carefully" / "Looking at this
    # honestly" before the actual decision. We search for SHAPE/PASS/DRAFT
    # anywhere and split there — using the LAST match guards against
    # multi-attempt scratchpad ("Wait, let me reconsider. SHAPE: PIVOT…").
    shape: str | None = None
    # ATTRIBUTED_LEDE is the renamed/expanded BROADCAST_LEDE — both accepted
    # for backwards compatibility (older runs may still emit BROADCAST_LEDE).
    _shape_re = re.compile(
        r"(?:^|\n)\s*SHAPE\s*:\s*(PIVOT|MICRO_REACTION|BROADCAST_LEDE|ATTRIBUTED_LEDE|COMPANION_TAKE)\b[^\n]*\n+",
        flags=re.IGNORECASE,
    )
    _shape_matches = list(_shape_re.finditer(text))
    if _shape_matches:
        m = _shape_matches[-1]
        shape = m.group(1).upper()
        text = text[m.end():]
    # If text doesn't start with PASS/DRAFT, try to find a verdict marker
    # later in the text and trim any preceding scratchpad.
    if not (text.upper().startswith("PASS") or text.upper().startswith("DRAFT")):
        verdict_re = re.compile(r"(?:^|\n)\s*(PASS|DRAFT)\b", flags=re.IGNORECASE)
        verdict_matches = list(verdict_re.finditer(text))
        if verdict_matches:
            m = verdict_matches[-1]
            text = text[m.start():].lstrip()
    if text.upper().startswith("PASS"):
        decision = "PASS"
        rest = text[4:].lstrip(":\n").strip()
    elif text.upper().startswith("DRAFT"):
        decision = "DRAFT"
        rest = text[5:].lstrip(":\n").strip()
        # Split off MEDIA_SPEC if present. Format we asked for:
        #   <framing line>
        #   MEDIA_SPEC:
        #   { ... }
        # Also handles the empty-framing case (model puts MEDIA_SPEC at the
        # very start of the body, no leading newline) and the ```json ...
        # ``` markdown-fence wrapping that the model often adds despite our
        # plain-text instructions.
        spec_split = re.split(
            r"(?:^|\n)\s*MEDIA[_\s]?SPEC\s*:?\s*\n?",
            rest, maxsplit=1, flags=re.IGNORECASE,
        )
        if len(spec_split) == 2:
            rest, raw_spec = spec_split
            rest = rest.strip()
            # Strip ```json fences so the JSON regex finds the object.
            raw_spec = re.sub(r"```(?:json)?\s*", "", raw_spec, flags=re.IGNORECASE)
            raw_spec = raw_spec.replace("```", "")
            jm = re.search(r"\{.*\}", raw_spec, re.DOTALL)
            if jm:
                try:
                    media_spec = json.loads(jm.group(0))
                except Exception:
                    media_spec = None
        rest = _strip_scratchpad(rest)
        # Body-leak check for meme_post: the friction model occasionally
        # writes template-pick reasoning into the framing line ("pointing_
        # spidermen works here", "let me use drake") instead of into the
        # MEDIA_SPEC. Catch those and downgrade the draft to PASS so we don't
        # ship a tweet that reads like CoT scratchpad.
        if media_spec and (media_spec.get("kind") == "meme"):
            try:
                from ..media.meme_render import body_leak_reason as _meme_leak
                leak = _meme_leak(rest)
            except Exception:
                leak = None
            if leak:
                decision = "PASS"
                rest = f"meme body leak — {leak}"
                media_spec = None
    else:
        decision = "PASS"  # default to PASS on ambiguous output
        rest = "ambiguous output: " + text[:200]
    return FrictionDecision(
        decision=decision, reason_or_draft=rest, raw_response=text,
        input_tokens=in_tokens, output_tokens=out_tokens,
        cache_creation_input_tokens=cache_create,
        cache_read_input_tokens=cache_read,
        media_spec=media_spec,
        shape=shape,
    )


# Match a literal DRAFT marker that boundaries a revision: standalone line OR
# end-of-clause + DRAFT + start of new content. The friction prompt occasionally
# produces multiple DRAFT markers when the model self-revises (against
# instructions). Real tweets never contain "DRAFT" as a standalone token, so
# stripping at the LAST inner DRAFT marker is safe and correct.
_INNER_DRAFT_MARKER_RE = re.compile(
    r"(?:^|\n|\.\s+)\s*DRAFT\b[:\s\n]+",
    re.IGNORECASE,
)


def _strip_scratchpad(rest: str) -> str:
    """Strip leaked friction-prompt scratchpad from a parsed DRAFT body.

    The friction prompt occasionally produces:

      <first attempt>
      Wait — that's review prose. Let me redo.
      DRAFT
      <final attempt>

    The naive parser took everything after the FIRST DRAFT marker, leaking
    the scratchpad into the post body. This finds any inner DRAFT markers
    (standalone-line or end-of-clause inline) and returns only what comes
    after the LAST one. If the body contains scratchpad markers like
    "Wait —" / "Let me redo" but no inner DRAFT, the body is returned
    unchanged — voice_audit.audit() catches it as a ban-list hit so the
    draft is killed before publication.
    """
    if not rest:
        return ""
    matches = list(_INNER_DRAFT_MARKER_RE.finditer(rest))
    if not matches:
        return rest.strip()
    return rest[matches[-1].end():].strip()


# ── Quote-with-framing friction (change 4) ────────────────────────────────────

def _build_qt_global_block(genre, ban_list_summary: str) -> str:
    """QT-specific global system block — invariant across all QT calls.
    Contains the agent-grounding rule, QT shape catalog, bar/format spec.
    Cached via cache_control on the system message."""
    g_min, g_max = genre.length_band
    # Pre-render the body of QUOTE_FRICTION_PROMPT minus the persona-specific
    # and per-call sections (which go to system[1] persona block + user msg).
    return QUOTE_FRICTION_GLOBAL_TMPL.format(
        platform_name=pid.SIMULATED_PLATFORM_NAME,
        platform_name_upper=pid.SIMULATED_PLATFORM_NAME.upper(),
        platform_description=pid.PLATFORM_DESCRIPTION,
        ban_list_summary=ban_list_summary,
        genre_id=genre.id,
        genre_id_upper=genre.id.upper(),
        genre_label=genre.label,
        genre_generation_directive=genre.generation_directive,
        genre_min_chars=g_min,
        genre_max_chars=g_max,
    )


def _build_qt_persona_block(persona_title: str, persona_md: str,
                              target_medium_samples: list[str],
                              elsewhere_samples: list[str]) -> str:
    """QT-specific persona system block — STABLE per persona across calls.
    Sample selection is deterministic by persona_md+title hash (mirrors the
    main friction prompt's _build_persona_block) so the same persona always
    sees the same cached prefix → cache_read fires."""
    seed = _hash_persona(persona_md, persona_title)
    rng = random.Random(seed)
    elsewhere_pick = rng.sample(elsewhere_samples, k=min(2, len(elsewhere_samples))) \
        if elsewhere_samples else []
    target_pick = rng.sample(target_medium_samples, k=min(8, len(target_medium_samples))) \
        if target_medium_samples else []
    elsewhere_block = _format_samples_block(elsewhere_pick, label="elsewhere", max_chars=250)
    target_block = _format_samples_block(target_pick, label=pid.SIMULATED_PLATFORM_NAME)
    has_target = bool(target_pick)
    target_intro = (
        f"You have {len(target_medium_samples)} sample(s) on {pid.SIMULATED_PLATFORM_NAME}; "
        f"{len(target_pick)} are shown."
        if has_target else
        f"NONE-AVAILABLE — this persona has no posts yet on {pid.SIMULATED_PLATFORM_NAME}. "
        f"Lean on platform examples below for medium shape."
    )
    return (
        f"You are {persona_title}, posting on {pid.SIMULATED_PLATFORM_NAME}.\n\n"
        f"PERSONA — who you are:\n{persona_md[:_persona_md_chars()]}\n\n"
        f"YOUR VOICE ON {pid.SIMULATED_PLATFORM_NAME.upper()} — your own past posts on this platform.\n"
        f"{target_intro}\n{target_block}\n\n"
        f"YOUR VOICE ELSEWHERE — your writing on other platforms (HN, Reddit, Substack):\n"
        f"{elsewhere_block}\n"
    )


def run_quote_friction(*, persona_md: str, persona_title: str,
                       elsewhere_samples: list[str],
                       target_medium_samples: list[str],
                       platform_exemplars: str,
                       quoted_post: dict,
                       genre_id: str = "reaction",
                       archetype_anchors_block: str = "",
                       register_directive: str = "",
                       stance_memory_block: str = "",
                       model: str = "claude-sonnet-4-6") -> FrictionDecision:
    """Friction prompt for quote-with-framing — derivative content.

    For Claude models: routes through `_call_with_cache` with two cached
    system blocks (QT global rules + per-persona block). The variable
    per-call content (original post, stance memory, platform exemplars,
    medium directive) goes in the user message. Cache hits fire when the
    same persona makes ≥2 QT calls within the 5-min Anthropic cache TTL.
    """
    config.load_env()
    cfg = config.settings()

    if genre_id == "news_share":
        genre_id = "reaction"
    genre = _genres.GENRES.get(genre_id) or _genres.GENRES["reaction"]
    g_min, g_max = genre.length_band

    medium_directive = (
        "Use your own past posts (above) for register and tics; the platform examples "
        "for medium shape."
        if target_medium_samples else
        "Take medium shape (length, cadence, register) from the platform examples below."
    )
    if register_directive:
        medium_directive = medium_directive + "\n  - " + register_directive

    ban_list_summary = ", ".join([p.strip("\\b").replace("\\b", "") for p in LLM_ISMS[:10]]) + ", …"

    # Pull the original author's display info. We never expose the underlying
    # persona_id; we use a friendly handle if present. Slugify the handle so
    # @-mentions in the QT framing render as Twitter-style (no spaces, no FQ
    # Mastodon server portion, no dots).
    raw_author_handle = quoted_post.get("author_handle") or quoted_post.get("persona_handle") or "another user"
    from .reply_router import _slugify_handle
    original_author = _slugify_handle(raw_author_handle) or raw_author_handle
    original_author_descriptor = ""
    if quoted_post.get("persona_title"):
        original_author_descriptor = f" ({quoted_post['persona_title']})"

    trigger_context = ""
    if quoted_post.get("triggered_by_title"):
        trigger_context = f"original was triggered by: {quoted_post['triggered_by_title']!r}"

    # Cached path (Anthropic): split into two cached system blocks + variable user msg.
    is_claude_call = model.startswith("claude") and _anthropic_api_key()
    if is_claude_call:
        global_block = _build_qt_global_block(genre, ban_list_summary)
        persona_block = _build_qt_persona_block(
            persona_title=persona_title, persona_md=persona_md,
            target_medium_samples=target_medium_samples,
            elsewhere_samples=elsewhere_samples,
        )
        user_text = QUOTE_FRICTION_USER_TMPL.format(
            platform_name=pid.SIMULATED_PLATFORM_NAME,
            original_author_handle=original_author,
            original_author_descriptor=original_author_descriptor,
            original_body=(quoted_post.get("body") or "")[:1200],
            trigger_context=trigger_context or "(none)",
            stance_memory_block=stance_memory_block or "(no relevant stance memory on this topic)",
            platform_exemplars=platform_exemplars or "(no platform exemplars available)",
            medium_register_directive=medium_directive,
            genre_id_upper=genre.id.upper(),
            genre_min_chars=g_min,
            genre_max_chars=g_max,
        )
        try:
            text, usage = _call_with_cache(
                model, global_block, persona_block, user_text, max_tokens=600,
            )
        except Exception as e:
            return FrictionDecision(
                decision="PASS", reason_or_draft=f"cached qt err: {e!r}", raw_response="",
                input_tokens=0, output_tokens=0,
            )
        in_tokens = usage["input_tokens"]
        out_tokens = usage["output_tokens"]
        cache_creation = usage["cache_creation_input_tokens"]
        cache_read = usage["cache_read_input_tokens"]
        if text.upper().startswith("PASS"):
            decision = "PASS"; rest = text[4:].lstrip(":\n").strip()
        elif text.upper().startswith("DRAFT"):
            decision = "DRAFT"; rest = text[5:].lstrip(":\n").strip()
        else:
            decision = "PASS"; rest = "ambiguous output: " + text[:200]
        return FrictionDecision(
            decision=decision, reason_or_draft=rest, raw_response=text,
            input_tokens=in_tokens, output_tokens=out_tokens,
            cache_creation_input_tokens=cache_creation,
            cache_read_input_tokens=cache_read,
        )

    # Non-Claude path: build the legacy single-prompt format and route through
    # the appropriate provider. No caching available.
    elsewhere_pick = random.sample(elsewhere_samples, k=min(2, len(elsewhere_samples))) \
        if elsewhere_samples else []
    target_pick = random.sample(target_medium_samples, k=min(8, len(target_medium_samples))) \
        if target_medium_samples else []
    elsewhere_block = _format_samples_block(elsewhere_pick, label="elsewhere", max_chars=250)
    target_block = _format_samples_block(target_pick, label=pid.SIMULATED_PLATFORM_NAME)
    has_target = bool(target_pick)
    target_intro = (
        f"You have {len(target_medium_samples)} sample(s) on {pid.SIMULATED_PLATFORM_NAME}; "
        f"{len(target_pick)} are shown."
        if has_target else
        f"NONE-AVAILABLE — this persona has no posts yet on {pid.SIMULATED_PLATFORM_NAME}. "
        f"Lean on platform examples below for medium shape."
    )
    prompt = QUOTE_FRICTION_PROMPT.format(
        persona_title=persona_title,
        persona_md=persona_md[:_persona_md_chars()],
        platform_name=pid.SIMULATED_PLATFORM_NAME,
        platform_name_upper=pid.SIMULATED_PLATFORM_NAME.upper(),
        platform_description=pid.PLATFORM_DESCRIPTION,
        original_author_handle=original_author,
        original_author_descriptor=original_author_descriptor,
        original_body=(quoted_post.get("body") or "")[:1200],
        trigger_context=trigger_context or "(none)",
        target_medium_block_intro=target_intro,
        target_medium_samples=target_block,
        elsewhere_samples=elsewhere_block,
        platform_exemplars=platform_exemplars or "(no platform exemplars available)",
        medium_register_directive=medium_directive,
        stance_memory_block=stance_memory_block or "(no relevant stance memory on this topic)",
        ban_list_summary=ban_list_summary,
        genre_id=genre.id,
        genre_id_upper=genre.id.upper(),
        genre_label=genre.label,
        genre_generation_directive=genre.generation_directive,
        genre_min_chars=g_min,
        genre_max_chars=g_max,
    )

    text = ""
    in_tokens = out_tokens = 0
    if model.startswith("deepseek"):
        from openai import OpenAI
        client = OpenAI(api_key=cfg.deepseek_api_key, base_url="https://api.deepseek.com/v1")
        resp = client.chat.completions.create(
            model=model, max_tokens=600,
            messages=[{"role": "user", "content": prompt}],
        )
        text = (resp.choices[0].message.content or "").strip()
        in_tokens = resp.usage.prompt_tokens; out_tokens = resp.usage.completion_tokens
    elif model.startswith("gemini") or not _anthropic_api_key():
        if not cfg.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY not configured")
        gmodel = model if model.startswith("gemini") else "gemini-2.5-pro"
        import httpx
        gen_cfg = {"maxOutputTokens": 1500, "temperature": 0.5}
        if "flash" in gmodel:
            gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}
        r = httpx.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{gmodel}:generateContent?key={cfg.gemini_api_key}",
            json={"contents": [{"parts": [{"text": prompt}]}], "generationConfig": gen_cfg},
            timeout=60,
        )
        r.raise_for_status()
        data = r.json()
        cands = data.get("candidates", [])
        if cands and cands[0].get("content", {}).get("parts"):
            text = cands[0]["content"]["parts"][0].get("text", "").strip()
        u = data.get("usageMetadata", {})
        in_tokens = u.get("promptTokenCount", 0); out_tokens = u.get("candidatesTokenCount", 0)
    elif model.startswith("gpt"):
        from openai import OpenAI
        client = OpenAI(api_key=cfg.openai_api_key)
        resp = client.chat.completions.create(model=model, max_completion_tokens=600,
                                              messages=[{"role": "user", "content": prompt}])
        text = (resp.choices[0].message.content or "").strip()
        in_tokens = resp.usage.prompt_tokens; out_tokens = resp.usage.completion_tokens

    if text.upper().startswith("PASS"):
        decision = "PASS"
        rest = text[4:].lstrip(":\n").strip()
    elif text.upper().startswith("DRAFT"):
        decision = "DRAFT"
        rest = text[5:].lstrip(":\n").strip()
    else:
        decision = "PASS"
        rest = "ambiguous output: " + text[:200]
    return FrictionDecision(
        decision=decision, reason_or_draft=rest, raw_response=text,
        input_tokens=in_tokens, output_tokens=out_tokens,
    )


# ── Voice check ────────────────────────────────────────────────────────────────

def _parse_voice_check(text: str) -> VoiceCheckResult:
    m = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not m:
        return VoiceCheckResult(verdict="match", reasons=["no json"], raw_response=text or "")
    try:
        data = json.loads(m.group(0))
    except Exception as e:
        return VoiceCheckResult(verdict="match", reasons=[f"parse err: {e!r}"], raw_response=text or "")
    return VoiceCheckResult(
        verdict=data.get("verdict", "match"),
        reasons=data.get("reasons", []),
        raw_response=text or "",
        author_fit=data.get("author_fit"),
        medium_fit=data.get("medium_fit"),
    )


# Voice-check global system block — invariant across all calls. Same content
# whether the model is Sonnet, Haiku, etc. — just used as the cached prefix
# for Sonnet via cache_control.
_VOICE_CHECK_SYSTEM_GLOBAL = f"""You audit candidate posts on {pid.SIMULATED_PLATFORM_NAME} for whether
the persona could plausibly have written them.

You ask TWO questions; verdict is 'match' only when neither is 'no':

  1. AUTHOR fit — would this person *plausibly* post this? You're checking whether
     the draft is CONSISTENT WITH WHO THE AUTHOR IS — their interests, opinions,
     concerns, characteristic moves, vocabulary, sense of humor, what they care
     about. You are NOT checking whether their long-form essays use the same
     sentence rhythms as a 30-word tweet — those are different mediums and would
     legitimately differ in diction and length.

     When the AUTHOR samples are LONG-FORM (Substack essays, HN comments, blog
     posts) and the draft is a SHORT TWEET, do NOT penalize length difference or
     the absence of essay-style rhythm. Pass author_fit if:
       - the topic is in the persona's wheelhouse OR adjacent enough they'd
         plausibly engage,
       - the opinion / framing / voice is consistent with what the samples imply
         (their stances, their professional sensibility),
       - the draft would not feel out-of-character among their other posts here.

     FAIL author_fit only when the draft is genuinely off-character: wrong
     opinion, wrong domain entirely, wrong register (e.g. shitpost from a
     deeply earnest researcher who never jokes).

  2. MEDIUM fit — does the candidate sit inside the conventions of the GENRE
     specified in the user message on {pid.SIMULATED_PLATFORM_NAME}? A reaction SHOULD be
     short and punchy; a take SHOULD be denser; news_share SHOULD be a short
     framing fragment. Do NOT penalize a reaction for being short or a take for
     being longer. Penalize only when the draft doesn't match its GENRE: e.g. a
     reaction that became a paragraph, or a news_share that reads as essayist's
     review prose.

If the AUTHOR samples are explicitly marked NONE-AVAILABLE, judge AUTHOR fit by
checking that the post is consistent with the persona description.

Respond with JSON only:
{{"verdict": "match" | "off", "author_fit": "yes" | "no" | "weak", "medium_fit": "yes" | "no" | "weak", "reasons": ["..."]}}
"""


def _build_voice_check_persona_block(*, persona_title: str | None,
                                     target_medium_samples: list[str],
                                     elsewhere_samples: list[str]) -> str:
    """Cacheable per-persona block for voice-check. Sample selection is
    deterministic per-persona so the string is byte-stable across calls."""
    seed_basis = (persona_title or "") + "::" + "::".join(target_medium_samples[:1] + elsewhere_samples[:1])
    rng = random.Random(hashlib.md5(seed_basis.encode("utf-8", errors="ignore")).hexdigest())
    target = list(target_medium_samples or [])
    elsewhere = list(elsewhere_samples or [])
    rng.shuffle(target)
    rng.shuffle(elsewhere)
    take_target = target[:min(8, len(target))]
    need_more = max(0, 10 - len(take_target))
    take_elsewhere = elsewhere[:need_more]
    if not take_target and not take_elsewhere:
        author_block = "NONE-AVAILABLE"
    else:
        labelled = []
        for s in take_target:
            labelled.append(f"--- target-medium sample ---\n{s}")
        for s in take_elsewhere:
            labelled.append(f"--- elsewhere sample ---\n{s}")
        author_block = "\n\n".join(labelled)
    return f"AUTHOR SAMPLES (the persona's own writing; some may be from different mediums):\n{author_block}"


def run_voice_check(draft: str, *,
                    target_medium_samples: list[str] | None = None,
                    elsewhere_samples: list[str] | None = None,
                    platform_exemplars_block: str = "",
                    genre_id: str = "take",
                    persona_title: str | None = None,
                    model: str = "claude-haiku-4-5-20251001") -> VoiceCheckResult:
    """Voice-check is medium-aware.

    For Claude models: uses cached system blocks (global rules + per-persona
    author samples) so repeat calls within a 5-min window pay only for the
    per-call user message.
    """
    config.load_env()
    cfg = config.settings()

    target = list(target_medium_samples or [])
    elsewhere = list(elsewhere_samples or [])
    genre = _genres.GENRES.get(genre_id) or _genres.GENRES["take"]
    g_min, g_max = genre.length_band

    # Per-call user message: genre + draft + platform examples
    user_text = (
        f"GENRE for this draft: {genre.label}\n"
        f"GENRE DEFINITION: {genre.classifier_description}\n"
        f"EXPECTED LENGTH FOR THIS GENRE: {g_min}–{g_max} chars.\n\n"
        f"CANDIDATE POST:\n{draft}\n\n"
        f"PLATFORM EXAMPLES (real high-quality posts on {pid.SIMULATED_PLATFORM_NAME}, for medium\n"
        f"calibration — these span all genres so prioritize the GENRE definition for shape):\n"
        f"{platform_exemplars_block or '(no platform exemplars)'}\n"
    )

    # BERT short-circuit (cheap path). Builds the persona block first so BERT
    # sees the same author samples + genre + draft the LLM would have.
    if os.environ.get("USE_BERT_CLASSIFIERS") == "1":
        try:
            from . import bert_classifiers
            persona_block = _build_voice_check_persona_block(
                persona_title=persona_title,
                target_medium_samples=target,
                elsewhere_samples=elsewhere,
            )
            out = bert_classifiers.predict_voice_check(
                candidate_user_text=user_text, persona_block=persona_block,
            )
            return VoiceCheckResult(
                verdict=out["verdict"],
                reasons=out.get("reasons", []),
                raw_response="bert",
            )
        except Exception as e:
            # Fall through to LLM on any inference failure (rare; keeps the
            # cheap path safe even when a model file is missing).
            pass

    # Top-tier path with prompt caching (Claude OR OpenAI gpt-5.x).
    is_claude_call = model.startswith("claude") and _anthropic_api_key()
    is_openai_top = model.startswith("gpt-") or model.startswith("o1") or model.startswith("o3")
    if is_claude_call or is_openai_top:
        global_block = _VOICE_CHECK_SYSTEM_GLOBAL
        persona_block = _build_voice_check_persona_block(
            persona_title=persona_title,
            target_medium_samples=target,
            elsewhere_samples=elsewhere,
        )
        try:
            text, usage = _call_with_cache(
                model, global_block, persona_block, user_text, max_tokens=400
            )
        except Exception as e:
            return VoiceCheckResult(verdict="match", reasons=[f"top-tier err: {e!r}"], raw_response="")
        result = _parse_voice_check(text)
        result.input_tokens = usage["input_tokens"]
        result.output_tokens = usage["output_tokens"]
        result.cache_creation_input_tokens = usage["cache_creation_input_tokens"]
        result.cache_read_input_tokens = usage["cache_read_input_tokens"]
        return result

    # Legacy single-prompt path for non-Anthropic models
    random.shuffle(target)
    random.shuffle(elsewhere)
    take_target = target[:min(8, len(target))]
    need_more = max(0, 10 - len(take_target))
    take_elsewhere = elsewhere[:need_more]
    if not take_target and not take_elsewhere:
        author_block = "NONE-AVAILABLE"
    else:
        labelled = []
        for s in take_target:
            labelled.append(f"--- target-medium sample ---\n{s}")
        for s in take_elsewhere:
            labelled.append(f"--- elsewhere sample ---\n{s}")
        author_block = "\n\n".join(labelled)

    prompt = VOICE_CHECK_PROMPT.format(
        platform_name=pid.SIMULATED_PLATFORM_NAME,
        draft=draft,
        author_samples=author_block,
        platform_examples=platform_exemplars_block or "(no platform exemplars)",
        genre_label=genre.label,
        genre_description=genre.classifier_description,
        genre_min_chars=g_min,
        genre_max_chars=g_max,
    )
    if model.startswith("deepseek"):
        from openai import OpenAI
        client = OpenAI(api_key=cfg.deepseek_api_key, base_url="https://api.deepseek.com/v1")
        resp = client.chat.completions.create(
            model=model, max_tokens=400,
            messages=[{"role": "user", "content": prompt}],
        )
        return _parse_voice_check(resp.choices[0].message.content or "")

    if model.startswith("gemini") or (not _anthropic_api_key() and not model.startswith("gpt")):
        if not cfg.gemini_api_key:
            return VoiceCheckResult(verdict="match", reasons=["no API key"], raw_response="")
        gmodel = model if model.startswith("gemini") else "gemini-2.5-flash"
        import httpx
        gen_cfg = {"maxOutputTokens": 800, "temperature": 0.2}
        if "flash" in gmodel:
            gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}
        r = httpx.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{gmodel}:generateContent?key={cfg.gemini_api_key}",
            json={"contents": [{"parts": [{"text": prompt}]}], "generationConfig": gen_cfg},
            timeout=30,
        )
        r.raise_for_status()
        data = r.json()
        candidates = data.get("candidates", [])
        if not candidates or not candidates[0].get("content", {}).get("parts"):
            return VoiceCheckResult(verdict="match", reasons=["empty response"], raw_response="")
        return _parse_voice_check(candidates[0]["content"]["parts"][0].get("text", ""))

    return VoiceCheckResult(verdict="match", reasons=["no API key — skipped"], raw_response="")


# ── Lexical audit (deterministic, no LLM) ──────────────────────────────────────

def lexical_audit(draft: str, *, genre: str | None = None) -> dict:
    """Comprehensive voice audit. Delegates to voice_audit.audit().

    Args:
      draft: the candidate post text.
      genre: optional genre id — lets the audit skip rules that don't apply
        (item #9). E.g. `pattern_aggregation` legitimately uses multi-clause
        list structure that aphoristic_density would otherwise flag.

    Returns a dict with:
      passed              — False if any tier-1 (lexical/structural/shape)
                            high-severity hit fires OR tier-2 compression
                            score crosses threshold.
      ban_list_hits       — LLM_ISMS hits (tier 1A)
      structural_hits     — sentence-level pattern hits (tier 1B); medium-
                            severity hits are recorded but don't fail
      shape_hits          — surface-shape pattern hits (tier 1C: italics, etc.)
      compression_score   — composite tier-2 score in [0, 1] (post-relaxation)
      compression_signals — list of contributing signals (post-relaxation)
      metrics             — raw structural metrics (sentence count, em-dashes, …)
      burstiness          — sentence-length variance
    """
    return _voice_audit.audit(draft, genre=genre)


# ── helpers ────────────────────────────────────────────────────────────────────

def _anthropic_api_key() -> str | None:
    if os.environ.get("ANTHROPIC_API_KEY"):
        return os.environ["ANTHROPIC_API_KEY"]
    # Canonical spinstack_env first, then the .env.local fallback that
    # actually holds the user's key in this project (matches the resolver
    # in decisions._maybe_anthropic_key).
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
                if key.startswith(('"', "'")) and key.endswith(('"', "'")):
                    key = key[1:-1]
                if key:
                    return key
    return None
