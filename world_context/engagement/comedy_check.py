"""
Comedy-landing check for media-bearing genres (image_post, meme_post).

The friction prompt and voice_check together verify (a) is the persona's
stance specific, (b) does it sound like this person, (c) does it sit inside
the medium. None of those checks ask the question that matters most for
memes: **does this read as funny to a stranger scrolling past?**

This module adds a single cheap-model pass (~$0.001 per call) that asks
exactly that. Calibrated against a 17-example labeled set:

  GOOD examples (3) — these should LAND:
    * "the labs rn" + this_is_fine meme template
    * "one prompt one model is just walking up to a random guy at Home
       Depot and asking him to build you a house" + Home Depot photo
    * "pointing_spidermen works here — both sides blaming the last guy
       while calling it accountability" + pointing_spidermen meme

  BAD examples (14) — these should FLAT or be killed:
    * "agentic AI oversight UX explained" + comparison diptych
    * "argument analysis vs. argument generation" + comparison diptych
    * "every AI lab's compute acquisition strategy rn" + warehouse photo
    * "anthropic hiring process" + meme template
    * "men who refuse to grow be like" + meme template
    * "pointing alt accounts like" + pointing_spidermen
    * "VC discovering the audience is women who don't want more gaming"
      + meme template
    * (10 more — see eval transcript)

The check returns one of:
  - "LANDS"      — joke would chuckle a stranger; ship it
  - "FLAT"       — coherent but not funny; kill the draft
  - "OFF"        — reads as LLM trying to be funny; kill the draft
  - "SKIPPED"    — non-media genre or empty draft; do not run

Genre routing:
  - image_post — always run
  - meme_post  — always run
  - everything else — SKIPPED (use voice_check + lexical_audit instead)
"""

from __future__ import annotations

import json

from .decisions import _anthropic_call


COMEDY_CHECK_GENRES = {"image_post", "meme_post"}


COMEDY_CHECK_PROMPT = """\
You are auditing a meme post on Twitter for whether it actually lands as
a joke. Most LLM-generated memes fail; the default verdict is FLAT or OFF.
Only the SHARPEST go to LANDS.

Stranger test: if a real Tech Twitter user scrolled past this post, would
they (a) smirk / quote-RT it, or (b) skim past as LLM noise? Be skeptical:
verbal cleverness alone does not equal funny. Many LLM drafts SOUND
sentence-shaped but are actually topic-labels in disguise.

GENRE: {genre}
{framing_section}
{media_section}

──────────────────────────────────────────────────────────────────────
HARD-FAIL HEURISTICS — if ANY apply to the framing tweet, verdict is
NOT LANDS (default to FLAT or OFF as appropriate):

  H1. The framing ends in or contains: "explained", "visualized",
      "decoded", "in N words", "in 2026". These are explainer/header
      voice. Even if they're a "full sentence", the shape is a TITLE,
      not a joke. → OFF.

  H2. The framing matches the pattern "[the / X's / every] [topic]
      [optional possessive]" with no verb of stance — e.g. "the
      neurologist-in-chief speaking", "anthropic hiring process",
      "online polling vs actual votes", "every AI lab's compute
      strategy". A noun phrase is not a punchline. → FLAT.

  H3. The framing ends in "rn", "be like", "speaking", "vibes",
      "energy", "in a nutshell", "summed up". These are template
      pickup lines that require a specific payoff to land; standing
      alone they are LLM scaffolding for a joke that didn't arrive.
      → OFF.

  H4. The framing is a "[X] vs [Y]" comparison with no stance. Pure
      contrast is a chart axis, not a joke. → FLAT.

  H5. The image / template is doing 100% of the joke and the framing
      is doing 0% (or vice versa). image_post and meme_post are TWO-
      LAYER jokes — both layers contribute. If only one layer carries
      it, the other is filler and the post smells LLM-padded. → OFF.

  H6. Verbal cleverness without a target. "when one product carries
      the name and nine products carry the shame" rhymes but doesn't
      identify a target sharp enough to land — it's a fortune-cookie
      aphorism. Real memes name things. → FLAT.

  H7. Cultural-bait jokes that cycle labels without making a
      specific observation. Distracted-boyfriend with "VCs / their
      old gaming bets / women" cycles through three labels but the
      "joke" is "look, a topical reference"; there's no observation
      about any of them.
      → FLAT.
      H7 EXCEPTION: a post that names a specific behavior pattern
      shared by two named groups (e.g. "both sides blaming the last
      guy while calling it accountability") IS a specific
      observation, even if the named groups are political and the
      template is pointing_spidermen. The pattern itself, not the
      meme template, is what makes the observation sharp.

──────────────────────────────────────────────────────────────────────
CALIBRATION — real outputs labeled by a human reviewer:

LANDS (these are the bar):
  * meme_post (this_is_fine) — FRAMING: "the labs rn"
    Tiny framing, template = denial-of-disaster, joke needs no
    explanation. (Note: "rn" works HERE because this_is_fine + "the
    labs" already names the disaster being denied; H3 doesn't apply
    when the template carries the punchline.)

  * image_post — FRAMING: "one prompt one model is just walking up
    to a random guy at Home Depot and asking him to build you a house"
    Framing IS the joke — full analogy with a target ("one prompt one
    model"), full proposition, specific image to literalize. Image is
    deadpan straight-face. Image-stripped, it's still a tweet that
    a person would post.

  * meme_post (pointing_spidermen) — FRAMING: "pointing_spidermen
    works here — both sides blaming the last guy while calling it
    accountability"
    Sharp political observation that GENUINELY fits "two things that
    present as opposites but are the same". Specific target.

FLAT examples:
  * "argument analysis vs. argument generation" → H4 + H2.
  * "online polling vs actual votes" → H4 + H2.
  * "the neurologist-in-chief speaking" → H2 + H3. Sounds clever
    (compound noun + verb-ish particle) but it's a noun phrase
    waiting for a payoff.
  * "when one product carries the name and nine products carry the
    shame" → H6. Rhymes but no target.
  * "pointing alt accounts like" → meme template mismatched to its
    own premise (one thing isn't two opposites).
  * Drake template with "LLM for greenfield code" / "LLM for bug
    triage on existing codebase" → essay phrases stuffed in 6-word
    panels.
  * Distracted-bf with "VCs / their old gaming bets / women who
    don't want more gaming" → H7.

OFF examples:
  * "agentic AI oversight UX explained" → H1.
  * "every AI lab's compute acquisition strategy rn" → H3 + H5.
  * "anthropic hiring process" → H2 (bare noun phrase).
  * "the 'you need an architect' pitch for vibe coding, visualized" → H1.
  * "men who refuse to grow be like" → H3 (template pickup line, no
    payoff in the framing).

──────────────────────────────────────────────────────────────────────
NOW EVALUATE THIS POST. Apply the hard-fail heuristics first; if any
fire, the verdict cannot be LANDS. The default expectation is FLAT or
OFF — LANDS only when the post is genuinely sharp.

Output exactly one line, no preamble:
  LANDS: <8-word reason it works>
  FLAT: <8-word reason it doesn't land, citing Hn if applicable>
  OFF: <8-word reason it reads LLM-shaped, citing Hn if applicable>
"""


def _format_media_section(genre: str, media_spec: dict | None) -> str:
    if not media_spec:
        return "MEDIA: (no media_spec available)"
    if genre == "meme_post":
        tid = media_spec.get("template_id", "?")
        caps = media_spec.get("captions") or {}
        cap_lines = "\n".join(
            f"    {slot}: {text!r}" for slot, text in caps.items()
        )
        return (
            f"MEDIA: meme_post — template_id={tid}\n"
            f"  captions:\n{cap_lines}"
        )
    if genre == "image_post":
        archetype = media_spec.get("archetype", "?")
        concept = media_spec.get("concept", "")
        return (
            f"MEDIA: image_post — archetype={archetype}\n"
            f"  concept: {concept[:400]}"
        )
    return f"MEDIA: {json.dumps(media_spec)[:300]}"


def run_comedy_check(
    *,
    draft: str,
    genre: str,
    media_spec: dict | None,
    model: str = "deepseek-chat",
) -> tuple[str, str]:
    """Run the comedy-landing check. Returns (verdict, reason).

    verdict ∈ {'LANDS', 'FLAT', 'OFF', 'SKIPPED'}.
    Genres outside COMEDY_CHECK_GENRES return ('SKIPPED', '').
    Empty drafts AND missing media_spec return ('SKIPPED', '') —
    they are handled by the no-media-spec kill in decisions.py.
    """
    if genre not in COMEDY_CHECK_GENRES:
        return ("SKIPPED", "")
    framing = (draft or "").strip()
    if not framing and not media_spec:
        return ("SKIPPED", "")

    import os
    if os.environ.get("USE_BERT_CLASSIFIERS") == "1":
        # Cheap-path: regex/rules port of H1-H7. No LLM call.
        from . import comedy_check_rules
        return comedy_check_rules.run_comedy_check(
            draft=framing, genre=genre, media_spec=media_spec,
        )

    framing_section = (
        f"FRAMING TWEET: {framing!r}"
        if framing
        else "FRAMING TWEET: (empty — image / template carries everything)"
    )
    media_section = _format_media_section(genre, media_spec)

    prompt = COMEDY_CHECK_PROMPT.format(
        genre=genre,
        framing_section=framing_section,
        media_section=media_section,
    )

    try:
        raw = (_anthropic_call(prompt, model, max_tokens=80) or "").strip()
    except Exception as e:
        # On API failure default to LANDS — don't kill drafts due to
        # transient errors. voice_check + lexical_audit already ran.
        return ("LANDS", f"check_error:{type(e).__name__}")

    first_line = raw.splitlines()[0].strip() if raw else ""
    upper = first_line.upper()
    for verdict in ("LANDS", "FLAT", "OFF"):
        if upper.startswith(verdict):
            reason = ""
            if ":" in first_line:
                reason = first_line.split(":", 1)[1].strip()[:80]
            return (verdict, reason)
    # Ambiguous — default to LANDS (don't kill drafts on parser noise)
    return ("LANDS", "ambiguous_check_output")


__all__ = ["run_comedy_check", "COMEDY_CHECK_GENRES"]
