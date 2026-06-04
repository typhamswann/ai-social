"""
Reply re-architecture (item #10) — sub-mode router for replies.

Background: prior runs collapsed almost all replies into one shape — a 200-
500 char essay opening "The real X is Y." Real Twitter replies are 25-120
characters and live in five distinct registers:

  pure_react          — agreement / signal-boost / one-emoji ("🎯", "exactly",
                         "100%", "called it", "🔥"). ~30% of real replies.
  joke      — one-line riff on the parent ("imagine being THIS
                         guy"). ~15%. Humor-register personas.
  question    — "can you also do X?" / "does this work with Y?".
                         ~20%. Personas using the product.
  counter    — counter-fact + brief context, civil. ~15%. Personas
                         with specific opposing data.
  extend         — the current essay-style reply. ~10%, capped per day.

The router picks ONE sub-mode per (persona, item) pair based on archetype +
item shape, then runs a short cheap-model prompt with a HARD length cap. The
extend sub-mode keeps the original 4-gate criteria; the other four have
much weaker gates.

Output: a Reply or None. PASS is the strong default — most items don't earn
any reply.
"""

from __future__ import annotations

import json
import os
import random
import re
from dataclasses import dataclass

from .. import config
from ..personas import archetypes as persona_archetypes


# ── Sub-mode definitions ──────────────────────────────────────────────────────
#
# Architecture (2026-05-17 refactor — bring reply prompt quality to parity
# with friction.py post drafting):
#
#   system[0] — GLOBAL block:
#       Platform identity + AGENT-GROUNDING rule + general LLM-tic ban list.
#       Identical across every reply call. Cached via Anthropic
#       cache_control: ephemeral.
#
#   system[1] — PER-PERSONA block:
#       persona.md, 8 target-medium samples, 2 elsewhere samples, engagement
#       fingerprint, life-world block. Byte-stable per persona. Cached.
#
#   user message — PER-CALL:
#       Submode guidance (decide criteria + examples + bans for THIS submode),
#       parent post + OP handle, OP-relationship label, today's reply-tone hint,
#       stance memory (only for counter), prior-reply voice samples
#       (only when persona has any in this length tier), output JSON spec.
#
# This replaces the prior single-prompt design where each submode template
# carried its own copy of AGENT-GROUNDING (~95 lines) and the per-call
# context was crammed into one user message with no persona doc, no voice
# samples, and no fingerprint.

@dataclass(frozen=True)
class SubMode:
    id: str
    label: str
    length_cap: int
    short_description: str       # 1 line for the router prompt
    # Submode-specific guidance — decide criteria, examples, banned shapes.
    # Does NOT include AGENT-GROUNDING (in global block), persona context
    # (in persona block), parent body / OP handle / stance memory / output
    # spec (all assembled by _build_reply_user_text per call).
    prompt_template: str
    relative_share: float         # used as a sampling weight when archetype-eligible


# ── Shared agent-grounding rule ───────────────────────────────────────────────
#
# This block is injected at the top of every non-emoji submode prompt AND the
# QT prompt in friction.py. It encodes the hard constraint: AI personas have
# NO lived experience. They model REAL public users via persona doc + stance
# memory + the parent post + their feed — that's the entire ground truth.
#
# Rationale: prior iter1-4 first-person directives told the model to "ground
# in personal stake" and listed embodied examples ("I worked on X", "we tried
# Y"). The cheap model heard "make it concrete and embodied" and started
# fabricating specific incidents (clinic switches, Fox control rooms, Mozilla
# work history) that AREN'T anywhere in the persona's documented context.
# Real users CAN say "I tried codex last week" because they did; AI personas
# CANNOT — that's invention. We separate epistemic first-person ("I think /
# I keep noticing") which is always available from embodied first-person
# ("I shipped / yesterday I / had a client") which requires explicit support
# in stance memory or persona description.
#
# Lifted from the existing companion_take genre directive (genres.py) which
# already encoded this distinction correctly for posts. Now applied uniformly.
_AGENT_GROUNDING_BLOCK = """\
═══════════════════════════════════════════════════════════════════════════
AGENT-GROUNDING RULE — read this before writing anything:

You are an AI modeling this persona. The persona is a composite of real
public users' writing. The ENTIRE ground truth available to you is:
  - the PERSONA description (occupation, broad expertise, interests)
  - the STANCE MEMORY (excerpts of their actual prior writing on related
    topics — appears below the persona description when relevant)
  - the parent post you're responding to

The persona has NOT "watched" / "tested" / "shipped" / "switched" / "had
a client" yesterday. They were not "in the room" / "on the call" / "at
the conference." Those are events you would be inventing. Real Twitter
replies are full of such specifics because real users have lived
experience — you do not. Inventing them is the dominant LLM-tell we are
explicitly training away from.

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
     expertise (from the PERSONA section) is fair game: "as someone who
     works in [their documented field]", "this is the same dynamic I
     keep thinking about in [their documented domain]". NOT specific
     events at the job — just the ongoing intellectual frame.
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
    running [a thing]". These imply ongoing actions / interlocutors /
    artifacts. When tempted, swap to the allowed form: replace "I keep
    recommending self-hosted" with "I keep arguing for self-hosted" or
    "the case I keep making for self-hosted is".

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
    is fabricated unless stance memory shows the persona has tried it
  - "I keep recommending / advising / telling people" — see SUBTLE CASE
  - Any specific personal incident that is not directly grounded in
    stance memory or the persona description

If you cannot make the reply work using ONLY allowed grounding, PASS.
A PASS is always better than a fabricated incident. The "I worked on X"
/ "we shipped Y last quarter" register lands convincingly on real
Twitter precisely because real users actually did those things; for
an AI persona that didn't, it is the worst form of LLM-tell — plausible
but false. PASS instead.

EXCEPTION — LIFE-WORLD GROUNDED TEXTURE (2026-05-11 realism update):
When the per-call user message includes a LIFE-WORLD block describing
the persona's documented occupation, recurring scenes, and household
anchors, embodied first-person texture is CONDITIONALLY allowed under
these rules:
  - the incident must draw from a scene/anchor visible in the LIFE-WORLD
    block (you cannot invent scenes — "I was at SXSW today" fails if
    no conference signal exists in the persona's documented life);
  - the incident is TEXTURE, not load-bearing evidence in an argument
    (no "which proves" / "which is why X is wrong" pivots);
  - real employers / coworkers / clients / schools are NEVER named —
    use the SHAPES the life-world specifies ("a mid-sized fintech",
    "a research lab attached to a top-5 CS dept");
  - the `personal` submode is the channel for this register; analytic
    submodes (counter, extend) STILL forbid embodied claims as evidence
    even when a life-world is present.
If no LIFE-WORLD block appears in the call, embodied first-person stays
fully banned. The life-world is the SOLE source of legitimate texture.
═══════════════════════════════════════════════════════════════════════════
"""


_SUBMODES: tuple[SubMode, ...] = (
    SubMode(
        id="pure_react",
        label="Pure emotional reaction (emoji / 1-2 word generic)",
        length_cap=30,
        short_description=(
            "Pure emoji or 1-2 word emotional fragment. ZERO propositional "
            "content — could fit literally any tweet. The strict minority of "
            "real replies; if a noun/claim/name appears, it's NOT this submode."
        ),
        relative_share=0.08,
        prompt_template=(
            "SUBMODE — PURE_REACT. A pure emotional reaction. Single emoji or\n"
            "1-2 word reaction that names NOTHING SPECIFIC. The whole intent is\n"
            "to broadcast a feeling — 'oof', 'I felt that', 'unreal' — not to\n"
            "add information, agree with a claim, or praise the post.\n\n"
            "Length cap: {length_cap} chars (almost always 1-15c in real use).\n\n"
            "Decide: does the parent post hit a clear emotional note (wince /\n"
            "shock / sympathy / shared exhaustion / dark laugh)? If yes, a\n"
            "pure emoji or single-word reaction MIGHT land. If the parent is\n"
            "an analytic claim, a question, or an observation that invites a\n"
            "response — DO NOT pick this submode. Use AGREE_AFFIRM, EXTEND,\n"
            "or COUNTER instead. Default is PASS.\n\n"
            "VALID SHAPES (these are the ONLY things that count):\n"
            "{example_pool}\n\n"
            "BANNED — these are NOT pure_react and must go elsewhere:\n"
            "  - Any reply that NAMES a specific entity/fact/concept\n"
            "    ('Mormon artist', 'Cornell', 'DeepSeek is solid') — that's\n"
            "    AGREE_AFFIRM, not pure_react.\n"
            "  - Praise-of-post words ('Goated', 'Banger', 'Goals',\n"
            "    'love this') — that's APPRECIATE, not pure_react.\n"
            "  - Symbolic-coding emojis (📉 for a number going down, 🛸 for\n"
            "    UFO content, 🤌 for critique) — those read as the model\n"
            "    labeling the topic, not having a feeling.\n"
            "  - 🎯 alone — overused LLM-tic. PASS if tempted.\n\n"
            "Pure-emoji is fine here — do NOT add an @-mention prefix; the\n"
            "platform attaches the threading automatically."
        ),
    ),
    SubMode(
        id="agree_affirm",
        label="Agreement / affirmation (often by naming a supporting entity)",
        length_cap=200,
        short_description=(
            "Confirms / seconds the parent's claim. Often does this by naming "
            "a specific entity, fact, or pattern that supports the parent. "
            "Size-agnostic — 1 word to several clauses. The reply makes the "
            "parent author nod."
        ),
        relative_share=0.18,
        prompt_template=(
            "SUBMODE — AGREE_AFFIRM. The reply CONFIRMS the parent's claim.\n"
            "Often does this by naming a specific entity, fact, person, or\n"
            "pattern that supports what the parent said. Length cap:\n"
            "{length_cap} chars. Can be one word ('exactly') or several\n"
            "clauses ('yep — and Cornell, plus the X case').\n\n"
            "Decide: is the parent making a claim you (this persona, given\n"
            "their documented stances) would agree with? Can you EITHER (a)\n"
            "name a specific supporting entity / fact / pattern, OR (b)\n"
            "second the claim in your own voice without adding contradictory\n"
            "content? Default is NO if the parent isn't naturally claim-shaped\n"
            "(if it's a question or pure observation, use a different submode).\n\n"
            "REAL-TWITTER SHAPES that work:\n"
            "  - SHORT NAMING: 'Mormon artist' / 'Cornell' / 'The book of John'\n"
            "    — naming a specific entity that supports the parent's frame.\n"
            "  - SHORT AGREEMENT: 'exactly' / 'yep' / '100%' / 'this' /\n"
            "    'true' / 'Yes. Odds don\\'t apply to individuals.'\n"
            "  - EXTENDED AGREEMENT: '@user agreed — the framing keeps\n"
            "    misfiring' / 'true. and the IAM problem is worse than the\n"
            "    model problem' / 'yeah the Mormon-artist framing makes sense\n"
            "    because [reason]'\n"
            "  - SHARED FRAME: 'this is the one' / 'the case I keep making'\n\n"
            "KEY DISTINCTION:\n"
            "  - AGREE_AFFIRM confirms the CLAIM ('true', 'exactly', 'Cornell')\n"
            "  - APPRECIATE praises the POST ('Banger', 'Goated', 'Goals')\n"
            "  - EXTEND adds a NEW dimension beyond the parent ('and X also')\n"
            "  If you find yourself adding a new specific thought, that's\n"
            "  EXTEND. If you're recognizing the post quality, that's\n"
            "  APPRECIATE. If you're confirming the claim itself, this one.\n\n"
            "REGISTER: epistemic when extended ('I think', 'I keep noticing'\n"
            "are welcome), neutral when terse. Embodied first-person is NOT\n"
            "allowed here — analytic submodes keep the bifurcated rule.\n\n"
            "BANNED:\n"
            "  - APHORISTIC verdicts that don't address the parent ('the real\n"
            "    X is Y' / 'X isn\\'t Y, it\\'s Z' compression pivots)\n"
            "  - 'Honestly,' / 'Look,' / 'Just' / 'Actually,' openers\n"
            "  - Fabricated supporting incidents ('we tried X', 'I built Y')\n"
            "  - 'great take', 'well said', 'love this' — those are\n"
            "    APPRECIATE, not AGREE_AFFIRM."
        ),
    ),
    SubMode(
        id="appreciate",
        label="Praise / receipt / signal-boost for the post-as-post",
        length_cap=80,
        short_description=(
            "Praise the POST AS POST — quality, novelty, the artifact itself — "
            "rather than affirming the claim. 'Goated', 'Banger', 'Saved', "
            "'Sending this to my team'. Distinct from AGREE_AFFIRM."
        ),
        relative_share=0.05,
        prompt_template=(
            "SUBMODE — APPRECIATE. Praise / receipt / signal-boost for the\n"
            "POST AS A POST, not for the underlying claim. The reply is about\n"
            "post quality / the poster / saving-for-later — not about\n"
            "extending or affirming the argument. Length cap: {length_cap}\n"
            "chars (usually 5-30c).\n\n"
            "Decide: does the parent feel SHARABLE / quotable / worth keeping?\n"
            "Is your reaction more 'good post' than 'good point'? If yes,\n"
            "APPRECIATE. If your reaction is more 'this is true because X',\n"
            "use AGREE_AFFIRM. Default NO if you can't tell the difference.\n\n"
            "REAL-TWITTER SHAPES:\n"
            "  - 'Goated' / 'Banger' / 'Goals'\n"
            "  - 'very good' / 'great take' (when it's about the POST QUALITY)\n"
            "  - 'Saved' / 'Sending this to my team' / 'screenshotting'\n"
            "  - 'love this' / 'wow' / 'this is rich'\n"
            "  - 'Thanks for sharing' / 'reading this twice'\n\n"
            "BANNED:\n"
            "  - Generic claim-agreement ('exactly', 'yep', 'true') — those are\n"
            "    AGREE_AFFIRM, even when short. APPRECIATE is specifically\n"
            "    about THE POST, not the claim.\n"
            "  - Adding any new specific thought — that becomes EXTEND.\n"
            "  - Embodied first-person ('this saved me', 'I needed this')\n"
            "    when the embodiment is invented (you didn't actually 'need\n"
            "    this' as the AI persona) — see AGENT-GROUNDING.\n"
        ),
    ),
    SubMode(
        id="extend",
        label="Extend — add a new specific dimension / observation / sub-claim",
        length_cap=260,
        short_description=(
            "Adds a NEW specific dimension that goes BEYOND the parent without "
            "contradicting it. The modal good-Twitter-reply shape. Names a "
            "specific thing from the parent and pivots to a new angle."
        ),
        relative_share=0.38,
        prompt_template=(
            "SUBMODE — EXTEND. Add a new specific dimension, observation,\n"
            "sub-claim, or implication that goes BEYOND the parent without\n"
            "contradicting it. The modal real-Twitter reply shape. Length\n"
            "cap: {length_cap} chars (target band: 60-220c).\n\n"
            "Almost always names a specific thing from the parent (a number,\n"
            "named entity, claim, phrase) and pivots to a new angle. The\n"
            "register is EPISTEMIC + STANCE-GROUNDED — articulating a\n"
            "position, naming a pattern in the discourse, or asking an\n"
            "implicit question that opens a new direction.\n\n"
            "Decide: do you have ONE concrete thing to add that:\n"
            "  (a) names a specific entity / number / phrase from the parent,\n"
            "  (b) is grounded in EPISTEMIC stance (what you think) OR stance\n"
            "      memory (what you've previously written) OR persona-doc\n"
            "      identity (your documented domain) — NOT a fabricated\n"
            "      specific incident, AND\n"
            "  (c) reads as conversational — talking to the OP, not\n"
            "      delivering a thesis to your followers.\n"
            "Default NO if any fail.\n\n"
            "REAL-TWITTER SHAPES that work:\n"
            "  - SPECIFIC OBSERVATION: '@zeeg 30GB per process is wild — I\n"
            "    keep wondering if anyone\\'s modeled what the observability\n"
            "    bill looks like at 100 concurrent devs'\n"
            "  - DISCOURSE PATTERN: '@swyx the labs have distribution locked\n"
            "    down through their consumer apps — the alpha is in vertical\n"
            "    saas wrapping their apis'\n"
            "  - EPISTEMIC EXTENSION: '@OpenAI The framing shift from\n"
            "    \"developer tool\" to \"everyday productivity tool\" is the\n"
            "    real adoption story'\n"
            "  - QUESTION-THAT-EXTENDS: '@OpenAI does this work alongside\n"
            "    the existing API quota?' (asks but in a way that opens a\n"
            "    new dimension — though if it ENDS in '?' it should be\n"
            "    submode QUESTION, not EXTEND)\n\n"
            "BANNED — these creep in at this length:\n"
            "  - FABRICATED EXPERIENCE. 'I switched my clinic last quarter',\n"
            "    'we had a client', 'I was PM on' — embodied claims without\n"
            "    stance-memory support. See AGENT-GROUNDING.\n"
            "  - APHORISTIC IMPERSONAL VERDICTS. 'those 340% gains are just\n"
            "    the cost of doing business', '$1T is just aws margin times\n"
            "    30x' — fortune-cookie closures without addressing the OP.\n"
            "  - COMPRESSION PIVOTS: 'the real X is Y' / 'X misses that Y' /\n"
            "    'X buries the lead' / 'X dressed up as Y' / 'X functions as\n"
            "    A, not B'.\n"
            "  - 'X isn\\'t Y. It\\'s Z.' / 'X, not Y' / 'not X — Y' pivot.\n"
            "  - 'X is just Y' verdict reductions.\n"
            "  - 'X% A, Y% B' twin-percentage compression.\n"
            "  - APHORISTIC closes ('the leverage is here', 'the play is X').\n"
            "  - 'Honestly,' / 'Look,' / 'Just' / 'Actually,' openers."
        ),
    ),
    SubMode(
        id="counter",
        label="Civil pushback / counter-claim",
        length_cap=240,
        short_description=(
            "Pushes back on a specific claim in the parent. Civil disagreement, "
            "in-tribe register. Names what's wrong, may offer the alternative. "
            "Includes terse 'No' / 'Actually X' shapes."
        ),
        relative_share=0.08,
        prompt_template=(
            "SUBMODE — COUNTER. Civil pushback on a specific claim in the\n"
            "parent. Names what's wrong, optionally offers the alternative.\n"
            "In-tribe register: same goals, different reading. Length cap:\n"
            "{length_cap} chars.\n\n"
            "Decide: does the parent make a SPECIFIC claim you actually\n"
            "disagree with — not just adjacent to the topic, but a real\n"
            "factual or analytic disagreement? Default NO if the parent is\n"
            "open-ended or you're just looking for something contrarian to\n"
            "say. The persona's stance memory (when present in user message)\n"
            "is the right anchor for what they'd actually push back on.\n\n"
            "REAL-TWITTER SHAPES:\n"
            "  - SHORT COUNTER: '@user No' / 'Different read on this' /\n"
            "    'Actually X. The Y framing buries the cost'\n"
            "  - EPISTEMIC PUSHBACK: '@rauchg I doubt prompt variance explains\n"
            "    a 30% latency drop — that\\'s architecture showing through'\n"
            "  - SUBSTANTIVE COUNTER: '@ethanhowell I\\'d push back — the lag\n"
            "    isn\\'t API parity, it\\'s security review cycles. Consumer\n"
            "    GitHub ships breaking changes weekly; Enterprise customers\n"
            "    expect feature stability for 18+ months'\n"
            "  - STANCE-MEMORY CALLBACK (when stance memory is provided):\n"
            "    'I\\'ve been arguing for a while that X — the parent\\'s read\n"
            "    misses that' — only if the stance memory really supports it.\n\n"
            "REGISTER: epistemic first-person required ('I\\'d push back',\n"
            "'I keep finding', 'my read on this'). Embodied first-person is\n"
            "FORBIDDEN unless stance memory supports it directly.\n\n"
            "BANNED:\n"
            "  - Fabricated experience: 'we tried X', 'I tested Y', 'last\n"
            "    quarter our team measured Z' unless stance memory supports.\n"
            "  - Compression-pivot family ('the real X is Y', 'X misses that\n"
            "    Y', 'X isn\\'t Y. It\\'s Z.', 'X is just Y')\n"
            "  - Twin-percentage compression ('X% A, Y% B')\n"
            "  - 'Actually,' / 'Um,' / 'No,' / 'Honestly,' / 'Look,' / 'Just'\n"
            "    openers (only bare 'No' as a one-word reply is fine, not\n"
            "    'Actually,' as a sentence opener)\n"
            "  - Lecture format ('It\\'s worth noting that…')\n"
            "  - Standalone aphoristic verdicts that don't address the OP"
        ),
    ),
    SubMode(
        id="personal",
        label="Personal / life-textured reply (LIFE-WORLD grounded)",
        length_cap=240,
        short_description=(
            "Connects the parent to the persona's own life / identity / "
            "experience. 'As someone who...', 'my commute does this', 'I "
            "keep getting...' Requires non-empty LIFE-WORLD block."
        ),
        relative_share=0.05,
        prompt_template=(
            "SUBMODE — PERSONAL. Connect the parent to the persona's own\n"
            "life / identity / experience. The reply lives in their\n"
            "first-person world. Length cap: {length_cap} chars.\n\n"
            "RULES (per the EXCEPTION in AGENT-GROUNDING):\n"
            "  - The personal hook MUST draw on a scene/anchor visible in\n"
            "    your LIFE-WORLD block (rendered in the persona system\n"
            "    message above). If the LIFE-WORLD is empty or has no\n"
            "    relevant scene, PASS — pick a different submode.\n"
            "  - The texture is FLAVOR or a small concrete experience — it\n"
            "    cannot be load-bearing evidence ('which proves your take is\n"
            "    wrong'). Strip such pivots or PASS.\n"
            "  - Embodied first-person ('I/my/we') is ALLOWED here when\n"
            "    grounded in life-world. Outside it, still forbidden.\n"
            "  - Do NOT name a real specific employer, school, client, or\n"
            "    coworker. Use the SHAPES the life-world specifies.\n"
            "  - Specific numbers / dates / quoted-conversations that aren't\n"
            "    in the life-world remain banned ('40M impressions',\n"
            "    'called me last week' invent specifics on top of the shape).\n\n"
            "REAL-TWITTER SHAPES:\n"
            "  - SCENE-ANCHORED: '@OP as someone whose kid is this age, this\n"
            "    is unfortunately accurate' / '@OP my commute does this to\n"
            "    me at least twice a month' / '@OP standups have ruined me\n"
            "    for the kind of free thinking you\\'re describing'\n"
            "  - DOCUMENTED-DOMAIN: '@user as someone who spends a lot of\n"
            "    time thinking about [persona\\'s documented domain], the\n"
            "    part that catches me here is [specific observation]'\n"
            "  - SELF-DEPRECATING TEXTURE: '@OP this is why I keep getting\n"
            "    rejected from openai events — the agent said no before the\n"
            "    human even saw my name'\n\n"
            "BANNED (still active here):\n"
            "  - 'I built / shipped / launched / tested' + specific incident\n"
            "    used as evidence in an argument\n"
            "  - 'last quarter we / yesterday I' + a specific event with an\n"
            "    argument hung on it\n"
            "  - 'I had a client / my team / our company' + specific incident\n"
            "  - Compression-pivot templates ('the real X is Y')\n"
            "  - Moralizing coda ('which is why', 'this is what X gets wrong')"
        ),
    ),
    SubMode(
        id="joke",
        label="Humor riff / piggyback joke",
        length_cap=120,
        short_description=(
            "Humor riff piggybacking on the parent. One-liner, meme reference, "
            "sarcasm/dunk, or pun. Intent is to make the reader laugh."
        ),
        relative_share=0.08,
        prompt_template=(
            "SUBMODE — JOKE. A humor riff piggybacking on the parent. Could\n"
            "be a one-line joke, a meme reference, a sarcasm/dunk, or a pun.\n"
            "The intent is to make the reader laugh, NOT to add information,\n"
            "push back substantively, or affirm the claim. Length cap:\n"
            "{length_cap} chars.\n\n"
            "Decide: is there an actually funny one-liner riff here? Most\n"
            "posts don't earn one. Default NO. Bad jokes are worse than no\n"
            "joke. If you can't write one that's actually funny, PASS — no\n"
            "participation trophy for forced humor.\n\n"
            "REAL-TWITTER SHAPES (these don't claim lived experience —\n"
            "they're observation, meme reference, or a joke about the topic):\n"
            "  - DEADPAN BUDGET LINE: '@BenjaminDEKR technically within\n"
            "    nonprofit budget'\n"
            "  - METAPHOR REVERSAL: '@zeeg datadog sees that bill and starts\n"
            "    crying tears of joy'\n"
            "  - ONE-LINER ESCALATION: '@sama cant wait for GPT-6.7-Goblin\n"
            "    next year' / '@sama Pick me 5.5, I\\'ll be your goblin King'\n"
            "  - MEME REFERENCE: 'we are so back' / 'aged like milk' /\n"
            "    'imagine being THIS guy'\n"
            "  - DRY PUN: '@TheYonkk nature\\'s twizzlers'\n"
            "  - SARCASTIC FRAMING: '@krishnanrohit the questions ARE the\n"
            "    skill and nobody\\'s training for that'\n\n"
            "BANNED — LLM-tweet-tells AND fabricated-experience:\n"
            "  - 'the real [story/cost/etc]' — take template, not a joke\n"
            "  - 'X isn\\'t Y. It\\'s Z.' / 'X, not Y' — compression aphorism\n"
            "  - 'X is just Y' — verdict reduction\n"
            "  - 'X: where Y go to die' — fate-template\n"
            "  - 'Honestly,' / 'Look,' / 'I\\'ll be the first to admit' — LLM\n"
            "    throat-clearing\n"
            "  - 'I built / I tried / I switched / yesterday I / last quarter\n"
            "    we' — fabricated lived experience\n"
            "  - 'with extra steps' — overused meme\n"
            "  - Anything that reads as a stand-alone fortune-cookie observation\n"
            "    rather than a riff to the poster."
        ),
    ),
    SubMode(
        id="question",
        label="Genuine question to OP",
        length_cap=140,
        short_description=(
            "Genuine ask to the OP. Product/feature questions, clarification "
            "asks ('say more?'), or curiosity probes. Ends in '?'."
        ),
        relative_share=0.10,
        prompt_template=(
            "SUBMODE — QUESTION. A genuine ask to the OP. Could be a product\n"
            "/ feature question, a clarification ask ('say more?'), or a\n"
            "curiosity probe. Length cap: {length_cap} chars, ends in '?'.\n\n"
            "Decide: do you have a SPECIFIC question that:\n"
            "  - isn't already answered by the post,\n"
            "  - is a real thing you want to know (not a rhetorical hot take),\n"
            "  - the OP could plausibly answer,\n"
            "  - has stakes via the persona's documented identity / interest\n"
            "    (NOT a fabricated 'I tried it last week' framing).\n"
            "Default NO if any fail.\n\n"
            "Bias toward questions the persona's documented expertise would\n"
            "naturally raise. Don't claim you've tried the product unless\n"
            "stance memory shows you have.\n\n"
            "REAL-TWITTER SHAPES:\n"
            "  - PRODUCT/FEATURE: '@OpenAI Why can\\'t Codex help you release\n"
            "    the Windows version at the same time?'\n"
            "  - CONFIG/INTEGRATION: '@OpenAI does this work alongside the\n"
            "    existing API quota or is it a separate budget?'\n"
            "  - CLARIFY: '@user wait, what eval set?' / '@user say more on\n"
            "    this?' / '@user is the X case in scope?'\n"
            "  - GENUINE CURIOSITY: '@user how does this interact with Y?' /\n"
            "    '@user when you say A, do you mean B?'\n"
            "  - SPECULATION-WITH-MARK: '@sama codex feels like it\\'s mogging\n"
            "    claude recently? or just biased vibes?'\n\n"
            "BANNED:\n"
            "  - 'curious to hear more', 'what\\'s your take on Y?' — generic\n"
            "  - 'I just tried [product]' / 'I\\'m running [thing]' framings\n"
            "    — fabricated experience\n"
            "  - Interview-question energy — if the question reads like an\n"
            "    interviewer\\'s prompt rather than a real user\\'s blocker,\n"
            "    PASS"
        ),
    ),
)

SUBMODES: dict[str, SubMode] = {s.id: s for s in _SUBMODES}


# ── Per-submode dynamic example pools ─────────────────────────────────────────
#
# Sampled per-call into the prompt. Keeps the model from converging on the
# named example ("🎯" was 7/17 pure_react drafts in the 100-persona run when
# it was the only emoji shown).

_EMOJI_QUIP_POOL: tuple[str, ...] = (
    # Pure emoji — EMOTIONAL register only. Symbolic-correspondence emojis
    # (📉 to a chart-down number, 🛸 to anything UFO-coded, 🤌 as critique)
    # were dropped 2026-05-09 — they read as the model commenting symbolically
    # on the topic, not as the user reacting emotionally. Real emoji-quip
    # use is "I felt that" not "let me visually summarize the post".
    "🔥", "👀", "❤️", "😂", "🤣", "🥹", "🙏",
    "✨", "💀", "💯", "🫡", "👏", "🫠",
    "😭", "😩", "😤", "😮‍💨", "🥲", "🫥", "😬", "🤔",
    # Short text fragments — agreement / tribe-flag
    "exactly", "100%", "called it", "this rules",
    "agreed", "based", "yep", "facts",
    "lol of course", "obviously", "ofc", "sad but true",
    "absolutely", "true",
    # Lowercase fragment register
    "this is the one", "no notes", "huh",
    "wild", "ouch", "rip", "say it louder",
    "felt", "we are so back", "we're so back",
    # Slightly longer affirm
    "as it should be", "totally", "pretty much",
)


def _sample_emoji_pool(seed_basis: str, k: int = 8) -> str:
    """Return a small newline-separated example block, deterministic per
    (persona_title + parent body) so two calls on the same pair are stable
    but two different parents get different anchors. Excludes 🎯 entirely
    after the cohort_run50_v5 tic — we are training away from it."""
    import hashlib
    h = hashlib.md5(seed_basis.encode("utf-8", errors="ignore")).hexdigest()
    rng = random.Random(int(h, 16))
    pool = list(_EMOJI_QUIP_POOL)
    rng.shuffle(pool)
    picks = pool[:k]
    return "\n".join(f"  - {p!r}" for p in picks)


# ── System / persona / user block builders ────────────────────────────────────
#
# These three builders produce the messages used by `_call_cheap_model_cached`:
#
#   system[0] — GLOBAL: invariant across every reply call. Holds platform
#               identity, the agent-grounding rule, the general anti-LLM-tics
#               ban list, and the output-spec reminder. Cached.
#   system[1] — PER-PERSONA: persona.md + voice samples + engagement
#               fingerprint + life-world. Byte-stable across a session's
#               worth of calls for one persona. Cached.
#   user     — PER-CALL: submode guidance, parent post, OP handle, OP
#               relationship, reply-tone hint, stance memory (when relevant),
#               prior-reply voice samples (length-tier specific). Uncached.
#
# The split mirrors `friction.py:_build_global_block` / `_build_persona_block`
# so the post-drafting and reply-drafting prompts have comparable structure
# and quality.

def _persona_md_chars_for_reply() -> int:
    """Persona-md budget for the reply persona block. Default 4000 chars
    (≈1000 tokens) — same as friction.py's default."""
    try:
        return int(os.environ.get("REPLY_PERSONA_MD_CHARS", "4000"))
    except Exception:
        return 4000


def _hash_persona(persona_md: str, persona_title: str) -> str:
    """Deterministic seed for per-persona sample selection — keeps the
    persona block byte-stable across calls within a session, which lets the
    Anthropic prompt cache hit on the second call."""
    import hashlib
    h = hashlib.md5()
    h.update(persona_title.encode("utf-8", errors="ignore"))
    h.update(b"\x00")
    h.update(persona_md[:1000].encode("utf-8", errors="ignore"))
    return h.hexdigest()


def _format_samples_block(samples: list[str], *, label: str,
                          max_chars: int | None = None) -> str:
    """Same shape as friction.py:_format_samples_block — labeled samples with
    optional head-truncation so register/tics survive but length anchoring
    doesn't bleed into the draft."""
    if not samples:
        return f"NONE-AVAILABLE — this persona has no {label} samples."
    out = []
    for i, s in enumerate(samples):
        text = (s or "").strip()
        if not text:
            continue
        if max_chars and len(text) > max_chars:
            text = text[:max_chars].rsplit(" ", 1)[0] + " […]"
        out.append(f"--- {label} sample {i+1} ---\n{text}")
    return "\n\n".join(out) if out else f"NONE-AVAILABLE — this persona has no {label} samples."


_REPLY_LLM_TIC_BANS = (
    "honestly,, let's dive in, here's the thing, the truth is, that said,, "
    "in essence,, it's worth noting, delve into, navigating the, in the realm "
    "of, at the end of the day, …"
)


_REPLY_ANTI_PATTERN_BLOCK = """\
═══════════════════════════════════════════════════════════════════════════
TWITTER REPLY VOICE — write a REPLY, not an ESSAY.

Real reply median length: 30-60 characters (not counting the @-handle).
If your draft is over 100 characters, you're probably writing essay prose.
If you wrote one clause and want to add "because Y" / "— which is why Z" /
"this maps to W", STOP. Real Twitter replies end at the punchline. The
second clause is essayist tic.

THE BIG SIX DO-NOTs — these are the dominant LLM-reply tells and they kill
the draft. Re-write or PASS.

  1. EM-DASH OVERUSE. "X — and Y" / "X is wild — I keep wondering Y" /
     "exactly — the bottleneck...". Real Twitter rarely uses em-dashes;
     periods, commas, "and", or no punctuation are the natural connectors.
     Unless the persona's own samples (in the system block) clearly use
     em-dashes, DO NOT use them.

  2. "I KEEP WONDERING IF X" / "I keep coming back to this". LLM-stock
     epistemic opener. Real Twitter says "I think", "I doubt", "I bet",
     or skips the meta entirely and just states the take.

  3. "X IS DOING [A LOT OF] WORK" / "X is doing the heavy lifting" /
     "the part doing X". Repeat-offender phrase across LLM drafts; almost
     never used naturally in real reply corpora.

  4. EXPLANATORY CLAUSE AFTER THE PUNCHLINE.
     ✗ "Mormon artist — which is doing so much work in this thread"
     ✓ "Mormon artist."
     ✗ "exactly — the bottleneck is always the infrastructure layer
        you don't own"
     ✓ "exactly. the bottleneck is the infrastructure layer you don't own"
     Cut the dash + clause. Stop at the punchline. The second clause is
     where LLM voice shows.

  5. GENERIC-SUBSTANTIVE ESSAYIST OPENER. "the X is the part that...",
     "the question is whether...", "the real story is..." — these read
     as newsletter prose. Replies are conversational; if you find yourself
     writing a thesis statement, STOP.

  6. POLISHED CAPITALIZATION / PUNCTUATION when the persona's actual
     register is lowercase + casual. Half of real replies start lowercase,
     use comma splices, drop periods. Match the persona's actual register
     (shown in the persona system block).

ALSO STILL BANNED (these are LLM-tells from the broader audit):
  - "Honestly," / "Look," / "Just" / "Actually," openers (throat-clearing)
  - "It's worth noting that…" / "in essence" / "in the realm of"
  - "the real X is Y" / "X isn't Y. It's Z." / "X, not Y" — compression pivots
  - "X is just Y" verdict reductions
  - "X% A, Y% B" twin-percentage compression
  - "where X goes to die" / "X: where Y go to Z" fate-template
  - "with extra steps" — overused meme
  - "X dressed up as Y" / "X buries the lead" / "X misses that Y"
  - "the kind of [adjective] [noun] that [verb]" essay-shape
  - Shrug-closers ("nothing new under the sun", "shocker", "classic",
    "we'll see", "🤷", "go figure")
  - "— a double-edged sword / game-changer / paradigm shift"

If your draft fits ANY of these, the post-filter audit kills it before
publication. Re-drafting wastes tokens. Get it right on the first draft,
or PASS.

THE TWO POSITIVE PRESSURES — apply these:

  - STOP EARLY. The punchline IS the reply. Don't append a clause that
    "completes the thought." Real replies are happy fragments. If the
    persona is reading their own draft and could say "ok and?" — you've
    written one clause too many.

  - MATCH THE PERSONA'S REAL REGISTER. The persona block above shows
    their actual past replies (when available) AND their voice signals
    (slang rate, lowercase-first rate, em-dash rate, inline-emoji rate).
    Honor those. A persona who lowercases 70% of their replies should
    not be drafting "Exactly — the bottleneck is..."; they should be
    drafting "exactly. the bottleneck is."
═══════════════════════════════════════════════════════════════════════════
"""


def _build_reply_global_block() -> str:
    """System[0] — invariant across every reply call.

    Carries platform identity, the agent-grounding rule (lifted from
    `_AGENT_GROUNDING_BLOCK` so we don't duplicate the ~95 lines per submode
    anymore), the reply-specific anti-pattern block (the dominant LLM-reply
    tics — em-dash overuse, "I keep wondering", explanatory clauses, etc.),
    and the JSON output spec reminder. Same content for every persona /
    every parent → cacheable as a stable system-message prefix.
    """
    from ..sim import platform_identity as pid
    return (
        f"PLATFORM: {pid.PLATFORM_DESCRIPTION}\n\n"
        "You are an AI persona drafting a REPLY to another user's post on\n"
        f"{pid.SIMULATED_PLATFORM_NAME}. Real Twitter replies are short,\n"
        "conversational, often lowercase, full of slang, and frequently\n"
        "weirder than they are polished. The submode for THIS call appears\n"
        "in the per-call user message below.\n\n"
        + _AGENT_GROUNDING_BLOCK +
        "\n"
        + _REPLY_ANTI_PATTERN_BLOCK +
        "\n"
        "OUTPUT FORMAT — every call ends with exactly this JSON object, no\n"
        "prose around it:\n"
        "  {\"reply\": true|false, \"draft\": \"<the reply text>\" | null,\n"
        "   \"why\": \"<one phrase explaining the decision>\"}\n"
        "PASS is encoded as {\"reply\": false, \"draft\": null, \"why\": \"…\"}.\n"
        "The DEFAULT outcome is PASS — most parents don't earn a reply.\n"
    )


def _build_reply_persona_block(*, persona_title: str, persona_md: str,
                               target_medium_samples: list[str] | None,
                               elsewhere_samples: list[str] | None,
                               engagement_fingerprint: dict | None,
                               life_world_block: str = "") -> str:
    """System[1] — per-persona stable block.

    Mirrors `friction.py:_build_persona_block`: persona doc + voice samples
    + fingerprint + life-world. Sample picks are deterministic per persona
    so the block is byte-stable across calls within a session.
    """
    from ..sim import platform_identity as pid
    from ..personas import engagement_fingerprint as _eng_fp

    persona_md = persona_md or ""
    seed = _hash_persona(persona_md, persona_title or "")
    rng_local = random.Random(seed)
    target_samples = target_medium_samples or []
    elsewhere = elsewhere_samples or []

    target_pick = (
        rng_local.sample(target_samples, k=min(8, len(target_samples)))
        if target_samples else []
    )
    elsewhere_pick = (
        rng_local.sample(elsewhere, k=min(2, len(elsewhere)))
        if elsewhere else []
    )

    target_block = _format_samples_block(target_pick, label=pid.SIMULATED_PLATFORM_NAME)
    elsewhere_block = _format_samples_block(elsewhere_pick, label="elsewhere", max_chars=250)
    has_target = bool(target_pick)
    target_intro = (
        f"You have {len(target_samples)} sample(s) on {pid.SIMULATED_PLATFORM_NAME}; "
        f"{len(target_pick)} are shown. THESE ARE THE PRIMARY VOICE SIGNAL — match\n"
        f"their register/length/tics first when replying."
        if has_target else
        f"NONE-AVAILABLE — this persona has no posts yet on {pid.SIMULATED_PLATFORM_NAME}.\n"
        f"Use the elsewhere samples below for register/tics and lean on the submode\n"
        f"length cap for shape."
    )
    fp_block = ""
    if engagement_fingerprint:
        # render_fingerprint_block accepts rel=None and skips the OP-relationship
        # section. We want fingerprint here but the relationship lives in the
        # per-call user message (varies by parent author).
        fp_text = _eng_fp.render_fingerprint_block(
            engagement_fingerprint, rel={}, op_handle=None,
        )
        if fp_text:
            fp_block = f"\n\n{fp_text}"

    life_block = ""
    if life_world_block:
        life_block = (
            "\n\nYOUR LIFE-WORLD (documented scenes / occupation / household\n"
            "anchors — the SOLE source of legitimate embodied first-person\n"
            "texture, and only under the personal submode; see\n"
            "AGENT-GROUNDING):\n"
            f"{life_world_block}"
        )

    persona_md_chunk = persona_md[: _persona_md_chars_for_reply()].strip()
    if not persona_md_chunk:
        persona_md_chunk = "(no persona document available — rely on title + samples)"

    # ── Voice signals block ──────────────────────────────────────────────
    # Per-persona empirical voice signals computed by
    # `scripts/enrich_reply_voice_signals.py` from the persona's real
    # reply corpus. These are the load-bearing anchors for making the
    # simulator's drafts match the persona's actual reply register
    # (length, slang use, lowercase first, em-dash use, inline emoji).
    voice_signals_block = ""
    if engagement_fingerprint:
        vs = (engagement_fingerprint.get("reply_voice_signals") or {})
        if vs:
            d1_p75 = vs.get("empirical_max_reply_chars_d1")
            d1_median = vs.get("empirical_median_reply_chars_d1")
            slang = vs.get("slang_signal") or 0
            lower = vs.get("lowercase_first_rate") or 0
            em_dash = vs.get("em_dash_rate") or 0
            inline_emoji = vs.get("inline_emoji_rate") or 0
            lines = ["", "YOUR REPLY VOICE SIGNALS (empirical from your real reply corpus):"]
            if d1_median is not None and d1_p75 is not None:
                lines.append(
                    f"  - Length: median {d1_median}c, p75 {d1_p75}c "
                    f"(NOT counting @-handle). If your draft exceeds {d1_p75}c, "
                    f"you're writing longer than this persona actually does — STOP and trim."
                )
            slang_label = ("frequent" if slang >= 0.10
                             else "occasional" if slang >= 0.04
                             else "rare")
            lines.append(
                f"  - Casual slang ('bro', 'lol', 'lmao', 'wtf', 'nah'): {slang:.0%} of replies → {slang_label}. "
                + ("USE this register where it fits — your real voice has it."
                    if slang >= 0.05 else
                    "Your real voice rarely uses internet slang; don't insert it artificially.")
            )
            lower_label = ("mostly lowercase" if lower >= 0.50
                            else "often lowercase" if lower >= 0.20
                            else "mostly capitalized")
            lines.append(
                f"  - Lowercase-first start: {lower:.0%} → {lower_label}. "
                + ("Write replies starting lowercase by default."
                    if lower >= 0.40 else
                    "Capitalize sentence starts normally."
                    if lower < 0.15 else
                    "Mix — match the register of the parent and stance.")
            )
            em_dash_label = ("avoids" if em_dash <= 0.03
                              else "occasional" if em_dash <= 0.10
                              else "uses")
            lines.append(
                f"  - Em-dash usage: {em_dash:.0%} of replies → {em_dash_label}. "
                + ("DO NOT use em-dashes ( — ). This persona doesn't use them; using one is an LLM tell."
                    if em_dash <= 0.03 else
                    "Em-dashes are OK in moderation — match the persona's natural rate."
                    if em_dash > 0.10 else
                    "Use em-dashes very sparingly; this persona rarely does.")
            )
            if inline_emoji >= 0.05:
                lines.append(
                    f"  - Inline emoji-with-text: {inline_emoji:.0%} of replies → uses them. "
                    f"Drop a relevant emoji inside the reply when it fits."
                )
            voice_signals_block = "\n".join(lines) + "\n"

    return (
        f"You are {persona_title}, replying on {pid.SIMULATED_PLATFORM_NAME}.\n\n"
        f"PERSONA — who you are (background, stances, expertise, taste):\n"
        f"{persona_md_chunk}\n\n"
        f"YOUR VOICE ON {pid.SIMULATED_PLATFORM_NAME.upper()} — your own past posts on\n"
        f"this platform. {target_intro}\n{target_block}\n\n"
        f"YOUR VOICE ELSEWHERE — your writing on other platforms (HN comments,\n"
        f"Substack essays, Reddit threads). These show your PERSONALITY, stances,\n"
        f"register, diction, and tics — NOT the medium shape (different platforms\n"
        f"have different lengths/structures).\n{elsewhere_block}"
        f"{voice_signals_block}"
        f"{fp_block}"
        f"{life_block}\n\n"
        f"VOICE DIRECTIVE: match the target-medium samples above first (when\n"
        f"present); fall back to the elsewhere samples for register/tics only,\n"
        f"never for length. Real Twitter replies are SHORT and conversational —\n"
        f"median 30-60c. The submode length cap is a ceiling, NOT a target.\n"
        f"Honor the voice signals above — they're computed from this persona's\n"
        f"actual reply corpus."
    )


# OP-relationship descriptions for the per-call user block. Kept terse — the
# router already used `relationship` for submode weighting; this block tells
# the MODEL who the OP is to it.
_OP_REL_DESCRIPTIONS: dict[str, str] = {
    "reply_target":  "REPLY-TARGET — an account you actually converse with "
                     "in your documented history. Conversational, can be\n"
                     "  longer; you already know them.",
    "rt_target":     "RT-TARGET — an account you amplify but don't usually\n"
                     "  reply to at length. Lean short / agreeing.",
    "follow_only":   "FOLLOW-ONLY — they're in your follow list but you\n"
                     "  rarely engage. Mere-exposure register; keep it terse.",
    "platform_peer": "PLATFORM PEER — algorithm-surfaced, not in your real\n"
                     "  follow graph. Treat as a recommended-feed discovery;\n"
                     "  light engagement only when the content lands.",
    "stranger":      "STRANGER — not in your follow graph at all. On real\n"
                     "  Twitter you almost never reply to strangers; ship a\n"
                     "  reply only if the parent is genuinely compelling.",
}

_REPLY_TONE_HINTS: dict[str, str] = {
    "agreeing":        "Tone today: AGREEING. Validate the parent's point\n"
                       "  briefly, no pushback.",
    "snarky":          "Tone today: SNARKY. Light mocking or dismissive edge\n"
                       "  — a barb, not a slogan.",
    "contrarian":      "Tone today: CONTRARIAN. Push back substantively on\n"
                       "  the parent's framing — name what's wrong, not just\n"
                       "  that you disagree.",
    "concrete_add":    "Tone today: CONCRETE ADD. Add ONE specific fact,\n"
                       "  detail, or counterpoint not already in the parent.\n"
                       "  Ground it in stance memory or your documented\n"
                       "  domain — do not fabricate.",
    "asking_question": "Tone today: GENUINE QUESTION. Ask a sincere\n"
                       "  clarifying/follow-up question — not rhetorical.",
}


def _format_ancestor_chain_block(ancestor_chain: list[dict], thread_depth: int,
                                  op_handle: str, is_op_self_reply: bool) -> str:
    """Render the THREAD CONTEXT block for the reply user-message.

    Shape:
        THREAD CONTEXT (you're replying at depth {d}):
          ROOT @sama: <root body>
            └ @user2: <reply body>
              ↳ @user3 (you're replying here): <parent body>

    Only emitted when thread_depth >= 2. At depth 1 the parent IS the root,
    so the existing PARENT POST block is sufficient context.

    Bodies are truncated to ~200c so the user-message budget stays bounded.
    When `is_op_self_reply=True`, an extra line flags that the persona is
    the conversation root's author — register shifts toward extension /
    clarification (handled in run_reply_router via the OP-self-reply branch).
    """
    if thread_depth < 2 or not ancestor_chain:
        return ""

    def _trunc(s: str, n: int = 200) -> str:
        s = (s or "").strip().replace("\n", " ")
        if len(s) > n:
            s = s[: n - 1] + "…"
        return s

    lines = [f"THREAD CONTEXT (you're replying at depth {thread_depth}):"]
    indent = "  "
    for i, a in enumerate(ancestor_chain):
        prefix = indent + ("ROOT " if a["depth"] == 0 else "└ ")
        handle = a.get("author_handle") or a.get("persona_id") or "(unknown)"
        body = _trunc(a.get("body") or "", 220 if i == 0 else 180)
        lines.append(f"{prefix}@{handle}: {body}")
        indent += "  "
    # The IMMEDIATE parent is the actual PARENT POST that gets rendered
    # separately. Add a pointer line that says "you're replying here" right
    # after the chain.
    lines.append(f"{indent}↳ you are replying here (depth={thread_depth})")

    if is_op_self_reply:
        lines.append("")
        lines.append(
            "OP-SELF-REPLY: you're the original poster following up on your\n"
            "own thread. The register shifts: this is your continuation, not\n"
            "a response to a stranger. Plausible registers — extending your\n"
            "point, clarifying a misread reply, responding to the top reply\n"
            "with a concession or hardening of position, agreeing-and-adding\n"
            "to a friend who replied. Address the immediate parent if it's a\n"
            "reply (not the air); drop the @-prefix if it would just be\n"
            "@yourself.\n\n"
            "CRITICAL — the AGENT-GROUNDING RULE STILL APPLIES at full force.\n"
            "'You're the OP' does NOT mean you can invent specific incidents:\n"
            "  - NOT allowed: 'a guy called me last week', 'my customer X just\n"
            "    told me Y', 'a friend in [specific place] sent me [specific\n"
            "    thing] last [time]', 'just got off a call with [name]',\n"
            "    'we just signed [client]', 'I was at [event] yesterday'.\n"
            "  - ALLOWED: extending an argument you already made in the ROOT,\n"
            "    adding an epistemic clarification ('I should have been\n"
            "    clearer — the claim was X, not Y'), pointing at a pattern\n"
            "    you have ALREADY referenced or that lives in your documented\n"
            "    persona / life-world block.\n"
            "If the natural continuation requires inventing a specific\n"
            "person/event/transaction the persona doesn't have on the record,\n"
            "PASS instead. Real OPs continuing their thread mostly RESTATE\n"
            "AND REFRAME the original claim; only minority continuations\n"
            "introduce new specific evidence, and when they do it's usually\n"
            "shape-only ('a founder I know') not detailed-fabricated."
        )
    else:
        lines.append("")
        lines.append(
            "The conversation has moved from the ROOT topic to the more\n"
            "specific sub-claim @{}'s reply made. Your reply addresses that\n"
            "specific sub-claim — NOT the original ROOT post.".format(
                ancestor_chain[-1].get("author_handle") or "the parent"
            )
        )
    return "\n".join(lines)


def _build_reply_user_text(*, submode: SubMode, parent_body: str,
                           op_handle: str, op_handle_raw: str,
                           op_relationship: dict | None,
                           reply_tone: str | None,
                           stance_block: str = "",
                           prior_reply_samples_block: str = "",
                           example_pool: str = "",
                           thread_depth: int = 1,
                           ancestor_chain: list[dict] | None = None,
                           is_op_self_reply: bool = False,
                           persona_register_examples: list[str] | None = None,
                           persona_length_cap: int | None = None) -> str:
    """Per-call user message — submode guidance + parent + per-call context.

    The submode template's `{length_cap}` / `{example_pool}` slots are filled
    here. Parent body, OP handle, OP-relationship label, today's reply tone,
    stance memory, prior-reply voice samples, and thread context (when
    depth >= 2) are all per-call so they live in the user message
    (uncached) rather than persona/global.

    Args:
      thread_depth: depth at which this NEW reply will land. 1 = direct
        reply to a top-level post; 2+ = reply-to-reply.
      ancestor_chain: list of ancestor rows (root → immediate parent) when
        thread_depth >= 2. Each dict has post_id, persona_id, body, depth,
        author_handle. Rendered into the THREAD CONTEXT block.
      is_op_self_reply: True when the persona is the conversation root's
        author — shifts the prompt register toward extension/clarification.
      persona_register_examples: this persona's actual real replies of
        THIS submode shape (from `engagement_fingerprint.reply_register_examples`).
        Most load-bearing voice anchor — the model matches their actual
        phrasing, length, punctuation, capitalization.
      persona_length_cap: empirical p75 of this persona's depth-1 reply
        length (from `reply_voice_signals.empirical_max_reply_chars_d1`).
        When present and tighter than the submode's default, overrides it.
    """
    # Effective length cap: prefer the persona's empirical p75 when it's
    # tighter than the submode's default. A persona who never replies
    # over 45c shouldn't get a 240c cap just because the submode allows it.
    effective_cap = submode.length_cap
    if persona_length_cap and persona_length_cap > 0:
        effective_cap = min(effective_cap, max(20, int(persona_length_cap * 1.2)))
    fmt_kwargs: dict[str, str | int] = {
        "length_cap": effective_cap,
    }
    if "{example_pool}" in submode.prompt_template:
        fmt_kwargs["example_pool"] = example_pool
    guidance = submode.prompt_template.format(**fmt_kwargs)

    sections: list[str] = []

    # Thread context (depth 2+ only). Placed FIRST so the model anchors on
    # the conversational lineage before reading the submode template — the
    # submode is about HOW to reply, but the chain is about WHAT you're
    # actually responding to.
    if thread_depth >= 2 and ancestor_chain:
        ctx_block = _format_ancestor_chain_block(
            ancestor_chain, thread_depth, op_handle, is_op_self_reply,
        )
        if ctx_block:
            sections.append(ctx_block)

    # Persona's actual real replies of THIS submode shape. The single most
    # load-bearing voice anchor — these are sentences the persona actually
    # wrote on real Twitter at this intent. The model is told to MATCH the
    # length / capitalization / punctuation / register of these, not generate
    # generic-substantive prose. Empty when the persona has no examples for
    # this submode in their corpus.
    if persona_register_examples:
        lines = [
            f"YOUR ACTUAL {submode.id.upper()} REPLIES FROM REAL TWITTER —",
            "these are sentences you wrote. Match their LENGTH, capitalization,",
            "punctuation, slang, and shape. Not the content; the shape.",
        ]
        for ex in persona_register_examples[:6]:
            clean = (ex or "").replace("\n", " ").strip()
            if clean:
                lines.append(f"  • {clean!r}")
        lines.append("")
        lines.append(
            "Your draft should fit INSIDE the shape distribution of these "
            "examples. If your draft is markedly longer, more polished, or "
            "more essay-prose-shaped than the shortest example above, "
            "you're writing AI prose. STOP and PASS or trim."
        )
        sections.append("\n".join(lines))

    # Prior-reply voice samples — most-specific signal of the persona's reply
    # tone at THIS length tier. Placed early so it anchors before generic
    # submode template. Empty when the persona has no prior replies bucketed
    # at this length tier.
    if prior_reply_samples_block:
        sections.append(prior_reply_samples_block)

    # Today's reply-tone hint — sampled per-call from the persona's
    # reply_tone_dist. Skipped for pure_react (single-token replies don't
    # carry tone meaningfully).
    if reply_tone and submode.id != "pure_react":
        hint = _REPLY_TONE_HINTS.get(reply_tone)
        if hint:
            sections.append(hint)

    sections.append(guidance)

    # Parent post — the item the persona is directly responding to. At
    # thread_depth >= 2 this is the IMMEDIATE parent (a reply), not the root.
    if thread_depth >= 2:
        parent_label = f"PARENT POST (you're replying to this — depth {thread_depth-1} reply):"
    else:
        parent_label = "PARENT POST:"
    parent_block_lines = [f"{parent_label} {parent_body}"]
    if op_handle:
        parent_block_lines.append(f"BY: @{op_handle}")
    elif op_handle_raw:
        parent_block_lines.append(f"BY: @{op_handle_raw}")
    # OP-relationship label — varies per parent so it can't sit in the persona
    # block. Tells the model how the persona knows (or doesn't know) this OP.
    if op_relationship:
        kind = op_relationship.get("kind") or "stranger"
        desc = _OP_REL_DESCRIPTIONS.get(kind)
        if desc:
            parent_block_lines.append(f"RELATIONSHIP TO OP: {desc}")
    sections.append("\n".join(parent_block_lines))

    # Stance memory — only the counter submode uses it (router gates
    # the submode on stance hit). Passed through verbatim from
    # `stance_memory.render_stance_memory_block`.
    if stance_block:
        sections.append(stance_block)

    # Address-the-OP reminder — every non-emoji submode begins the reply with
    # @op_handle. The OP here is the IMMEDIATE parent author (correct for
    # depth-2+ — you address the person you're directly replying to, not the
    # thread root).
    #
    # OP-self-reply exception: if the persona is the conversation root's
    # author replying to a reply on their own post, dropping the @-prefix
    # often reads more natural (it's their own thread continuation, not a
    # response addressed at the replier).
    if op_handle and submode.id != "pure_react" and not is_op_self_reply:
        sections.append(
            f"Begin your reply with @{op_handle} — the platform shows replies\n"
            f"as addressed to the OP; without the handle the draft reads as a\n"
            f"standalone post under their tweet, which is unnatural."
        )
    elif is_op_self_reply and submode.id != "pure_react":
        sections.append(
            "OP-self-reply note: the @-prefix is OPTIONAL here. Drop it for\n"
            "a thread-continuation register ('actually, the part I missed...');\n"
            f"keep it ('@{op_handle} fair point — ...') when you're directly\n"
            "acknowledging the replier."
        )

    # ── FINAL DRAFT PRESSURE — the "stop at punchline" + length reminder ──
    # Placed RIGHT BEFORE the output JSON spec so it's the last thing the
    # model reads. Specifically targeted at the dominant LLM-reply tics
    # surfaced in qualitative review: trailing explanatory clauses,
    # em-dash overuse, length inflation, and essayist register.
    stop_lines = [
        "BEFORE YOU OUTPUT — final draft pressure:",
        f"  - The length ceiling on this submode is {effective_cap}c "
        + ("(your persona's empirical p75 — drafting over this is "
            "writing longer than this persona actually does)."
            if persona_length_cap and effective_cap <= persona_length_cap * 1.3
            else "(submode default)."),
        "  - STOP AT THE PUNCHLINE. If you wrote one clause and want to "
        "append 'because Y' / '— which is why Z' / 'this maps to W' / "
        "'and that's doing the heavy lifting' — STOP. That second clause "
        "is essayist tic, not Twitter. Real replies end at the punchline.",
        "  - Em-dash check: count the em-dashes in your draft. If > 0 and "
        "your persona's em_dash_rate is < 5% (shown in the persona block), "
        "DELETE them. Use a period, comma, or just nothing.",
        "  - Read the draft once. Does it sound like Twitter or like a "
        "Substack reply? If Substack, PASS.",
    ]
    sections.append("\n".join(stop_lines))

    sections.append(
        "Respond JSON only: {\"reply\": true|false, \"draft\": \"...\" | null, "
        "\"why\": \"<one phrase>\"}"
    )

    return "\n\n".join(sections)


# ── Sub-mode routing ──────────────────────────────────────────────────────────
#
# Per-archetype eligibility weights — multiplied by the sub-mode's
# relative_share to pick which sub-mode (or PASS) applies for a given
# (persona, item).

# Intent-based archetype bias table (Stage 6, 2026-05-17 refactor).
# Thin-data fallback only — per-persona empirical reply_submode_dist_depth1
# is the primary driver. Each archetype has 8 keys covering the full intent
# taxonomy (pure_react, agree_affirm, appreciate, extend, counter, personal,
# joke, question). EXTEND is the modal real-Twitter shape; analysts /
# journalists get the highest EXTEND weight, brands get the highest
# APPRECIATE weight, shitposters get the highest JOKE weight.
_ARCHETYPE_SUBMODE_BIAS: dict[str, dict[str, float]] = {
    "analyst":           {"pure_react": 0.5, "agree_affirm": 1.0,
                          "appreciate": 0.5, "extend": 1.8, "counter": 1.5,
                          "personal": 0.5, "joke": 0.4, "question": 1.0},
    "anon_intellectual": {"pure_react": 0.4, "agree_affirm": 1.0,
                          "appreciate": 0.4, "extend": 1.5, "counter": 1.3,
                          "personal": 0.8, "joke": 1.2, "question": 0.7},
    "principal":         {"pure_react": 1.2, "agree_affirm": 1.2,
                          "appreciate": 1.3, "extend": 1.0, "counter": 0.6,
                          "personal": 0.2, "joke": 0.3, "question": 0.7},
    "journalist":        {"pure_react": 0.6, "agree_affirm": 1.1,
                          "appreciate": 0.7, "extend": 1.5, "counter": 1.4,
                          "personal": 0.5, "joke": 0.6, "question": 1.2},
    "news_amplifier":    {"pure_react": 1.5, "agree_affirm": 1.4,
                          "appreciate": 1.2, "extend": 0.8, "counter": 0.5,
                          "personal": 0.3, "joke": 0.6, "question": 0.5},
    "brand":             {"pure_react": 1.4, "agree_affirm": 1.0,
                          "appreciate": 1.5, "extend": 0.5, "counter": 0.4,
                          "personal": 0.0, "joke": 0.4, "question": 1.6},
    "shitposter":        {"pure_react": 1.4, "agree_affirm": 1.2,
                          "appreciate": 0.8, "extend": 0.9, "counter": 0.5,
                          "personal": 1.5, "joke": 2.5, "question": 0.6},
    "generalist":        {"pure_react": 0.9, "agree_affirm": 1.0,
                          "appreciate": 0.7, "extend": 1.5, "counter": 1.0,
                          "personal": 1.0, "joke": 1.0, "question": 1.0},
}


def pick_submode(*, archetype_id: str | None, item: dict,
                  rng: random.Random | None = None,
                  has_stance_hit: bool = False,
                  op_archetype_id: str | None = None,
                  life_signal_density: str = "medium",
                  op_relationship: dict | None = None,
                  fingerprint: dict | None = None,
                  thread_depth: int = 1,
                  is_op_self_reply: bool = False,
                  reply_motivation: str | None = None) -> str | None:
    """Return the chosen sub-mode id, or None for PASS-without-trying.

    The router weights each sub-mode by `relative_share × archetype_bias`,
    then sprinkles in a baseline PASS probability (~30%) so most items don't
    even get attempted. Item-shape signals can also adjust:
      - parent body contains '?' → boost question
      - parent body has a number/figure → boost counter
      - very short parent body → boost pure_react (low-effort responses)
      - parent has a specific named entity / number → boost extend

    Hard gates (zero out a submode):
      - counter → only if the persona has a stance-memory hit
        (otherwise the model fabricates counter-facts to satisfy the gate).
      - question → only if the OP archetype is brand or principal
        (i.e. they actually shipped a product the persona could ask about).
      - personal → only if the persona's life_signal_density is medium
        or high (low-density personas have no documented scenes to draw on).

    Thread-depth shaping (2026-05-17 follow-on-reply system):
      - At depth 2+, multiply each submode weight by
        `reply_chain_calibration.submode_depth_multiplier(s, depth)` so the
        marginal distribution tracks the Opus-classified real-reply targets
        per depth (e.g. depth 2 collapses question/counter,
        boosts joke, keeps extend at ~12%).
      - Boost the PASS weight by REPLY_ATTEMPT_PASS_MULTIPLIER_BY_DEPTH to
        match the ~96.5% drive-by / ~3.5% re-engagement split observed in
        real reply trees (most authors don't return to a conversation).
      - is_op_self_reply OVERRIDES the depth-PASS bump: the OP coming back
        to their own thread is a different motivation (extension / clarif-
        ication) and shouldn't be suppressed.
    """
    rng = rng or random.Random()

    body = (item.get("body") or item.get("body_snippet") or "").lower()

    # ── PRIMARY weights: per-persona empirical reply_submode_dist ─────────
    # When fingerprint carries the empirical distribution (computed by
    # `reply_corpus_analyzer.py` on the persona's real reply corpus, ≥30
    # samples), use it as the base weight. Captures real differentiation:
    # e.g. Boaz writes 30% extend replies; @war24182236 writes 49%
    # pure_react; the hardcoded `relative_share × _ARCHETYPE_SUBMODE_BIAS`
    # table is BLIND to that variation.
    #
    # Falls back to the population-prior table when the persona has
    # insufficient reply data. The fallback is marked clearly as a thin-
    # data path and intended to be retired when all personas have corpora.
    weights: dict[str, float] = {}
    persona_dist = None
    persona_dist_source = "none"
    n_samples = 0
    if fingerprint:
        n_samples = int(fingerprint.get("reply_corpus_n_samples") or 0)
        ctx_counts = fingerprint.get("reply_context_counts") or {}
        # Prefer the DEPTH-CONDITIONED distribution that matches this call's
        # context. Depth-1 cold (replying to a fresh root post) and depth-2+
        # (replying inside a chain) have very different empirical mixes —
        # mixing them inflates pure_react at depth-1 (URL-only self-threads
        # and "@friend 💯" in-conv replies pollute the overall bucket).
        if thread_depth >= 2 or is_op_self_reply:
            deeper = fingerprint.get("reply_submode_dist_deeper")
            n_deeper = int(ctx_counts.get("deeper") or 0)
            if isinstance(deeper, dict) and n_deeper >= 15 \
                    and any(v > 0 for v in deeper.values()):
                persona_dist = deeper
                persona_dist_source = f"deeper(n={n_deeper})"
        else:
            d1 = fingerprint.get("reply_submode_dist_depth1")
            n_d1 = int(ctx_counts.get("depth1_cold") or 0)
            if isinstance(d1, dict) and n_d1 >= 10 \
                    and any(v > 0 for v in d1.values()):
                persona_dist = d1
                persona_dist_source = f"depth1_cold(n={n_d1})"
        # Fall back to the overall distribution when the depth-conditioned
        # bucket is too thin to be reliable (some personas barely have any
        # cold depth-1 replies in their 100-sample corpus).
        if persona_dist is None:
            overall = fingerprint.get("reply_submode_dist")
            if isinstance(overall, dict) and n_samples >= 30 \
                    and any(v > 0 for v in overall.values()):
                persona_dist = overall
                persona_dist_source = f"overall(n={n_samples})"

    if persona_dist:
        # Use the persona's empirical share directly. Add a tiny floor (0.5%)
        # so a submode the persona never used in 100 replies isn't completely
        # zeroed (item-shape / OP-relationship signals may legitimately
        # surface it once in a while), but the floor is small enough to not
        # distort the distribution.
        for sm in _SUBMODES:
            base = float(persona_dist.get(sm.id) or 0.0)
            weights[sm.id] = max(base, 0.005)
    else:
        # Thin-data fallback: archetype-bias × relative_share. The legacy
        # path. Marked clearly for replacement once per-persona reply
        # corpora are populated across the full persona pool.
        bias = _ARCHETYPE_SUBMODE_BIAS.get(
            archetype_id or persona_archetypes.DEFAULT_ARCHETYPE_ID,
            _ARCHETYPE_SUBMODE_BIAS["generalist"],
        )
        for sm in _SUBMODES:
            weights[sm.id] = sm.relative_share * bias.get(sm.id, 1.0)
    # Item-shape adjustments (parent body signals)
    if "?" in body:
        weights["question"] = weights.get("question", 0.0) * 1.5
    if any(c.isdigit() for c in body):
        weights["counter"] = weights.get("counter", 0.0) * 1.2
        weights["extend"] = weights.get("extend", 0.0) * 1.3
        weights["agree_affirm"] = weights.get("agree_affirm", 0.0) * 1.1
    if len(body) < 80:
        weights["pure_react"] = weights.get("pure_react", 0.0) * 1.3
        weights["agree_affirm"] = weights.get("agree_affirm", 0.0) * 1.2
        weights["appreciate"] = weights.get("appreciate", 0.0) * 1.2
    if len(body) > 200:
        # Long parents invite a longer reply with one concrete addition
        weights["extend"] = weights.get("extend", 0.0) * 1.3
        weights["counter"] = weights.get("counter", 0.0) * 1.2
    if "@" in body:                      # parent already names someone
        weights["extend"] = weights.get("extend", 0.0) * 1.1

    # Hard gates — drop submode entirely when prerequisites unmet.
    if not has_stance_hit:
        # counter is now used for civil pushback; without stance memory
        # support the model would fabricate counter-facts. Keep a soft floor
        # (×0.3) rather than zeroing entirely so short "No" / "Different read"
        # replies remain possible from epistemic-only stance.
        weights["counter"] = weights.get("counter", 0.0) * 0.3
    if op_archetype_id not in {"brand", "principal"}:
        # question still fires for non-brand OPs but at reduced rate (you
        # rarely ask features-questions of an analyst/journalist OP).
        weights["question"] = weights.get("question", 0.0) * 0.4
    if life_signal_density == "low":
        # Low-life-signal personas have no documented scenes; personal replies
        # would have to fabricate them. Drop entirely.
        weights["personal"] = 0.0
    elif life_signal_density == "high":
        weights["personal"] = weights.get("personal", 0.0) * 1.5

    # Relationship-to-OP gating (2026-05-12 engagement redesign).
    # On real Twitter your reply behavior depends sharply on who the OP is:
    #   reply_target   — heavy weight; long-form / extended replies plausible
    #   rt_target      — moderate; short reactions / appreciation, less essay
    #   follow_only    — light; mostly pure_react / agree_affirm / appreciate
    #   platform_peer  — algorithm-surfaced; replies happen but bias terse
    #   stranger       — almost never reply at all; everything bias-PASS
    if op_relationship is not None:
        kind = op_relationship.get("kind") or "stranger"
        if kind == "stranger":
            for k in list(weights.keys()):
                weights[k] *= 0.2
        elif kind == "platform_peer":
            for k in list(weights.keys()):
                weights[k] *= 0.6
            weights["pure_react"] = weights.get("pure_react", 0.0) * 1.2
            weights["agree_affirm"] = weights.get("agree_affirm", 0.0) * 1.2
            weights["counter"] = weights.get("counter", 0.0) * 0.7
        elif kind == "follow_only":
            # Mere exposure — favor terse / appreciation responses.
            weights["counter"] = 0.0
            weights["extend"] = weights.get("extend", 0.0) * 0.6
            weights["pure_react"] = weights.get("pure_react", 0.0) * 1.4
            weights["agree_affirm"] = weights.get("agree_affirm", 0.0) * 1.3
            weights["appreciate"] = weights.get("appreciate", 0.0) * 1.3
        elif kind == "rt_target":
            # Endorsement relationship — short reactions + amplifications.
            weights["pure_react"] = weights.get("pure_react", 0.0) * 1.3
            weights["appreciate"] = weights.get("appreciate", 0.0) * 1.3
            weights["agree_affirm"] = weights.get("agree_affirm", 0.0) * 1.2
            weights["counter"] = weights.get("counter", 0.0) * 0.6
        elif kind == "reply_target":
            # Active conversation partner — extend / counter plausible,
            # short fragments less so.
            weights["extend"] = weights.get("extend", 0.0) * 1.5
            weights["counter"] = weights.get("counter", 0.0) * 1.3
            weights["personal"] = weights.get("personal", 0.0) * 1.2
            weights["pure_react"] = weights.get("pure_react", 0.0) * 0.7

    # Fingerprint-driven length-tier shaping. Personas whose documented
    # avg_reply_chars is short prefer terse submodes; long-replier personas
    # admit more extend / counter.
    if fingerprint:
        avg_reply = int(fingerprint.get("avg_reply_chars") or 0)
        if avg_reply and avg_reply < 60:
            weights["pure_react"] = weights.get("pure_react", 0.0) * 1.2
            weights["agree_affirm"] = weights.get("agree_affirm", 0.0) * 1.2
            weights["extend"] = weights.get("extend", 0.0) * 0.6
        elif avg_reply and avg_reply > 180:
            weights["extend"] = weights.get("extend", 0.0) * 1.4
            weights["counter"] = weights.get("counter", 0.0) * 1.2
            weights["pure_react"] = weights.get("pure_react", 0.0) * 0.5

    # Depth-aware submode shaping (2026-05-17). At depth 1 multipliers are
    # all 1.0 (no-op); at depth 2+ the calibration shifts weights to track
    # the Opus-classified real-reply submode distribution per depth.
    if thread_depth >= 2:
        from . import reply_chain_calibration as _rcc
        for k in list(weights.keys()):
            weights[k] *= _rcc.submode_depth_multiplier(k, thread_depth)

    # Motivation-aware submode shaping (Stage 6, 2026-05-17). When the
    # surfaced post is a reply, decide_on_platform_post classifies WHY the
    # persona might respond (engager_of_engager / tribe_defense / quote_snipe
    # / drive_by). The motivation reshapes submode weights — e.g. tribe-
    # defense favors counter, quote-snipe favors short+joke. At
    # depth=1 no motivation classification is applied (regular reply path).
    if reply_motivation and thread_depth >= 2:
        from . import reply_motivation as _rm
        for k in list(weights.keys()):
            weights[k] *= _rm.motivation_submode_multiplier(reply_motivation, k)

    # Baseline PASS probability — most items don't earn a reply at all.
    pass_weight = sum(weights.values()) * 2.5  # ~70% pass rate before item gates

    # Depth-bumped PASS — at depth 2+, most authors don't return to a
    # conversation. Real data: 96.5% drive-by, 3.5% re-engagement. The
    # multiplier compounds onto pass_weight so depth-2 ~halves the engage
    # rate, depth-3 thirds it, depth-4 fifths it. OP-self-reply bypasses
    # this bump because the OP returning to their own thread is its own
    # motivated behavior, not generic re-engagement.
    if thread_depth >= 2 and not is_op_self_reply:
        from . import reply_chain_calibration as _rcc
        pass_weight *= _rcc.REPLY_ATTEMPT_PASS_MULTIPLIER_BY_DEPTH.get(
            min(thread_depth, 5), 1.0,
        )

    # Motivation-bumped PASS — drive_by gets ×1.5 PASS bump (further
    # suppressing depth-2 replies from random feed discovery), while
    # engager_of_engager gets ×0.4 (they're already in the conversation).
    if reply_motivation and thread_depth >= 2:
        from . import reply_motivation as _rm
        pass_weight *= _rm.motivation_pass_multiplier(reply_motivation)

    keys = list(weights.keys()) + ["__PASS__"]
    vals = list(weights.values()) + [pass_weight]
    total = sum(vals) or 1.0
    r = rng.random() * total
    acc = 0.0
    for k, v in zip(keys, vals):
        acc += v
        if r <= acc:
            return None if k == "__PASS__" else k
    return None


# ── Driver — runs ONE sub-mode against an item, returns a reply or PASS ──────

@dataclass
class ReplyResult:
    submode: str | None             # None ⇒ router-PASS (didn't attempt)
    decision: str                    # "DRAFT" or "PASS"
    draft: str | None
    why: str
    length_cap: int


# Quote class — straight ' or curly ’ (LLMs emit both). Used in patterns
# below to catch isn't / it's / X's regardless of which form the model used.
_Q = r"['’]"

_BANNED_OPENER_RE = re.compile(
    rf"^\s*(?:Honestly,|Look,|Just\b|Actually,|It{_Q}?s worth noting|"
    rf"At the end of the day|Crucially,|Ultimately,|To be clear,)",
    re.IGNORECASE,
)
# Both "the real X" and "X's real Y" — possessive form was the slip in the
# 100-persona-run extend replies (Truecaller's real moat, Microsoft's
# real chokehold, etc.).
_BANNED_PIVOT_RE = re.compile(
    rf"\b(?:the real|\w+{_Q}s real) (?:story|cost|product|problem|reason|"
    r"question|game|risk|test|issue|threat|trick|catch|move|kicker|tell|"
    r"win|tax|bottleneck|value|pain|magic|pivot|signal|takeaway|lesson|"
    r"chokehold|moat|edge|trap|trade|deal|battle|fight|war|joke|"
    r"punchline|insight|scoop|opportunity|play|leverage|advantage)\b",
    re.IGNORECASE,
)
# Sibling pivot family added 2026-05-09 — same compression intent, different
# syntax. The model migrated to these after the_real_X ban landed:
#   "the framing misses that...", "the punters miss that..."
#   "X buries the lead/point"
#   "X dressed up as Y"
#   "benchmark leaderboard: where models go to answer questions nobody asked"
#   "coT: where the real audience is the model's own internal monologue"
_BANNED_PIVOT_FAMILY_RE = re.compile(
    r"(?:"
    # X misses/miss that Y — requires the subject to be a noun phrase, not a
    # personal pronoun. Real false positives:
    #   "I miss that band" / "you miss that hint" / "errors does it miss that a SME catches"
    # The pivot template is impersonal-noun-subject ("the framing misses",
    # "the punters miss", "the analyst misses"); we exclude pronouns and "it".
    r"(?<!\bI )(?<!\byou )(?<!\bwe )(?<!\bthey )(?<!\bhe )(?<!\bshe )(?<!\bit )"
    r"\b(?:misses|miss|missed) (?:that|how) (?:the |a |an )?\w"
    r"|\bburies (?:the |a )(?:lead|lede|point|punchline|story)\b"        # buries the lead
    r"|\bdressed up as (?:a |an |the )?\w"                                # dressed up as
    r"|:\s*where\s+(?:the |a |an )?\w+(?:\s+\w+){0,3}\s+(?:go|goes|comes|come|is|are)\s+to\b"  # X: where Y go to Z
    r"|:\s*where\s+the\s+real\s+\w"                                       # X: where the real Y is Z
    r")",
    re.IGNORECASE,
)
# Comma-separated isn't pivot — also catches the "X's real Y isn't Z, it's W"
# possessive form when the possessive_real_X regex doesn't fire on its own.
_BANNED_COMMA_PIVOT_RE = re.compile(
    rf"\b(?:isn{_Q}?t|aren{_Q}?t|wasn{_Q}?t)\b[^,.\n!?]{{1,80}},\s*it{_Q}?s\b",
    re.IGNORECASE,
)
# Verdict-reduction "X is just Y" — added 2026-05-09 after audit of run_50_v5
# replies. The model migrated to bare "is just" after the more specific bans
# ("is just elaborate", "is just corporate-speak for") landed. We do NOT ban
# *every* "is just" (false positives on real casual speech like "it's just me");
# we ban only when "is just" is followed by an abstract noun phrase that
# functions as a verdict (the cost of doing business, aws margin times 30x,
# an asset-liability mismatch). Heuristic: "is just" followed by 2-7 words
# ending in a noun-y pattern AND the subject is not a personal pronoun.
_BANNED_IS_JUST_VERDICT_RE = re.compile(
    # Aphoristic "X is just Y" where the SUBJECT is a quantitative figure
    # (a percentage, dollar amount, or multiplier). Real human "is just"
    # ("gemini is just the obvious choice", "i'm just tired") is left alone.
    r"(?:\d{1,4}%|\$\d{1,4}[.,]?\d*[bmtkBMTK]?|\b\d{1,4}x\b|\d{1,4}\s*x\b)"
    r"[^.!?\n]{0,40}\s(?:is|are|was|were)\s+just\s+",
    re.IGNORECASE,
)
# Twin-percentage "X% A, Y% B" compression — pure aphorism. Real Twitter
# does this only as a deliberate joke-reduction; LLMs as a default verdict.
_BANNED_TWIN_PCT_RE = re.compile(
    r"\b\d{1,3}%\s+\w[\w\s-]{0,20},\s*\d{1,3}%\s+\w",
    re.IGNORECASE,
)
# "for the privilege of [snide rephrase]" — fake-respect-then-pivot
_BANNED_PRIVILEGE_RE = re.compile(
    r"\bfor\s+the\s+privilege\s+of\b",
    re.IGNORECASE,
)
# "where (your )?X goes to die" — fate-template (without colon prefix; the
# colon form is already in BANNED_PIVOT_FAMILY)
_BANNED_GOES_TO_DIE_RE = re.compile(
    r"\bwhere\s+(?:your|the|my|our)?\s*\w+(?:\s+\w+){0,3}\s+goes\s+to\s+die\b",
    re.IGNORECASE,
)
# Single-word fake-praise opener ("Beautiful." / "Brilliant." / "Cute.") that
# leads into a sarcastic flip. Real users do say "Beautiful." sincerely, but
# almost never as a single-word opener followed by a long compression-clause.
# Heuristic: opener + period + sentence-with-compression-shape ("for the
# privilege of...", "A whole $XB...").
_BANNED_FAKE_PRAISE_OPENER_RE = re.compile(
    r"^(?:Beautiful|Brilliant|Cute|Lovely|Fantastic|Marvelous|Wonderful|"
    r"Charming|Adorable)\.\s+(?:A\s+whole\s+|For\s+the\s+|What\s+a\s+|"
    r"Imagine\s+|Just\s+\$|Only\s+\$|Yet\s+another\s+)",
    re.IGNORECASE,
)
# em-dash "X isn't Y — it's Z" form
_BANNED_DASH_PIVOT_RE = re.compile(
    rf"\b(?:isn{_Q}?t|aren{_Q}?t|wasn{_Q}?t)\b[^—\n]{{1,80}}[—–]\s*it{_Q}?s\b",
    re.IGNORECASE,
)
# "X is/that's not Y, [it/that]'s Z" — the same compression-pivot family but
# the LEADING clause uses "is/that's not Y" instead of "isn't". Iter1 missed
# "That's not a bug, that's the architecture" via this gap. Symmetric with
# voice_audit's `not_X_its_Y`.
_BANNED_NOT_X_ITS_Y_RE = re.compile(
    rf"\b(?:it{_Q}?s|that{_Q}?s|this is)\s+not\s+(?:a |an |the |just )?\w[^,.\n!?]{{1,60}},\s*"
    rf"(?:it{_Q}?s|that{_Q}?s|this is)\b",
    re.IGNORECASE,
)
# "X is Y, not Z." — closing-aphorism reverse: "that's a productivity tax,
# not a saving". Symmetric with voice_audit `was_X_not_Y_close`. Triggers
# when "is/are/was/were Y, not Z" terminates a sentence. Includes contracted
# forms ('s, 're) so "that's a tax, not a saving" matches.
_BANNED_X_NOT_Y_CLOSE_RE = re.compile(
    rf"(?:\b(?:is|are|was|were)|{_Q}s|{_Q}re)\s+(?:a |an |the )?[^,.\n!?]{{2,40}},\s+not\s+"
    rf"(?:a |an |the )?[^,.\n!?]{{2,40}}\.?\s*(?:$|\"|'|\)|\])",
    re.IGNORECASE,
)
# Markdown italics in body — *word* / *phrase*. Real Twitter doesn't render
# these as italics; they're markdown bleed-through from LLM essay register.
_BANNED_ITALICS_RE = re.compile(
    r"(?<!\w)\*[^*\s][^*\n]{0,60}[^*\s]\*(?!\w)"
)
# ── Synced from voice_audit.py ─────────────────────────────────────────────
# voice_audit's STRUCTURAL_PATTERNS run on QT outputs but not on replies.
# These specific patterns showed up in iter5 replies and are 0-FP validated
# against the real corpus (per voice_audit's existing comments). Porting
# them here so the reply post-filter catches them too.
_BANNED_DOING_HEAVY_LIFTING_RE = re.compile(
    r"\bis doing (?:a lot of|the heavy|all the) work\b"
    r"|\bis doing a lot of heavy lifting\b"
    r"|\bis doing more work than\b"
    r"|\bload-bearing\b",
    re.IGNORECASE,
)
_BANNED_KIND_OF_X_THAT_RE = re.compile(
    r"\bis the kind of \w+(?:\s+\w+){0,3}\s+that\b",
    re.IGNORECASE,
)
# "with extra steps" meme — heavily LLM-leaning even though humans use it
_BANNED_EXTRA_STEPS_RE = re.compile(
    r"\bwith extra steps\b",
    re.IGNORECASE,
)


def _post_filter_draft(draft: str, length_cap: int) -> tuple[str | None, str | None]:
    """Apply hard filters to a candidate reply. Returns (kept_or_None, reason).

    Drops:
      - over-length drafts (measured AFTER stripping leading @-mention chain,
        since real Twitter doesn't include the @-handle in the visible-reply
        length; that's how persona empirical length signals were computed)
      - banned-opener LLM throat-clearing
      - banned-pivot 'the real X is Y' (the analysis docs' canonical fail)
      - empty / whitespace-only
    """
    if not draft or not draft.strip():
        return None, "empty draft"
    text = draft.strip()
    # Measure length on the @-mention-stripped body, matching how
    # `enrich_reply_voice_signals.py` computes empirical_max_reply_chars_d1.
    body_only = re.sub(r"^(?:@\w+\s+)+", "", text)
    if len(body_only) > length_cap + 20:    # tiny tolerance for an off-by-one wording
        return None, f"over length ({len(body_only)}c body > {length_cap}c cap)"
    if _BANNED_OPENER_RE.match(text):
        return None, "banned LLM opener"
    if _BANNED_PIVOT_RE.search(text):
        return None, "'the real X' / 'X's real Y' compression pivot"
    if _BANNED_PIVOT_FAMILY_RE.search(text):
        return None, "sibling pivot family (misses-that / buries-the-lead / dressed-up-as / where-X-go-to)"
    if _BANNED_COMMA_PIVOT_RE.search(text):
        return None, "'isn't X, it's Y' (comma) compression pivot"
    if _BANNED_DASH_PIVOT_RE.search(text):
        return None, "'isn't X — it's Y' (em-dash) compression pivot"
    if _BANNED_NOT_X_ITS_Y_RE.search(text):
        return None, "'that's not X, that's Y' compression pivot"
    if _BANNED_X_NOT_Y_CLOSE_RE.search(text):
        return None, "'X is Y, not Z' closing-aphorism pivot"
    if _BANNED_ITALICS_RE.search(text):
        return None, "markdown italics (real Twitter doesn't render *italics*)"
    if _BANNED_DOING_HEAVY_LIFTING_RE.search(text):
        return None, "'X is doing a lot of work / heavy lifting / load-bearing' LLM-tell"
    if _BANNED_KIND_OF_X_THAT_RE.search(text):
        return None, "'X is the kind of Y that…' essayist framing"
    if _BANNED_EXTRA_STEPS_RE.search(text):
        return None, "'with extra steps' meme — heavily LLM-leaning"
    if _BANNED_IS_JUST_VERDICT_RE.search(text):
        return None, "'X is just Y' verdict reduction"
    if _BANNED_TWIN_PCT_RE.search(text):
        return None, "'X% A, Y% B' twin-percentage compression"
    if _BANNED_PRIVILEGE_RE.search(text):
        return None, "'for the privilege of' fake-respect pivot"
    if _BANNED_GOES_TO_DIE_RE.search(text):
        return None, "'where X goes to die' fate-template"
    if _BANNED_FAKE_PRAISE_OPENER_RE.search(text):
        return None, "single-word fake-praise opener ('Beautiful.', 'Brilliant.')"
    return text, None


def _call_cheap_model(*, global_block: str, persona_block: str,
                       user_text: str, model: str,
                       max_tokens: int = 240) -> str:
    """Issue the reply-router LLM call with three-block split.

    For Anthropic / Bedrock models, system blocks are sent with
    cache_control: ephemeral so the global + persona prefix caches across
    calls within a 5-minute window (large savings on multi-call sessions
    against the same persona).

    For DeepSeek and Gemini (no Anthropic-style cache_control), the three
    blocks are concatenated into a single prompt. DeepSeek's automatic
    prefix caching handles the savings transparently when prompts share a
    common prefix.

    Env overrides:
      USE_OPUS_FOR_REPLIES=1  — swap model to claude-opus-4-1 for this call
                                (used to collect Opus-quality reply data for
                                fine-tuning a small open-source replier later)
      TRAINING_LOG=1          — append the (system, persona, user) split +
                                response to data/training/prompts__reply.jsonl
    """
    # Optional Opus override for training-data collection runs
    if os.environ.get("USE_OPUS_FOR_REPLIES") == "1":
        model = os.environ.get("OPUS_REPLY_MODEL", "claude-opus-4-1-20250805")
    # ── LoRA short-circuit ────────────────────────────────────────────
    # When USE_LORA_REPLY=1 (and not in Opus-collection mode), route the
    # 3-block message to the Qwen 14B reply LoRA on Modal. Same prompt
    # shape the LoRA was trained on (verified byte-identical against
    # data/training/opus_replies/). Falls through to model-routed call
    # if the Modal lookup or generate raises.
    if (os.environ.get("USE_LORA_REPLY") == "1"
            and os.environ.get("USE_OPUS_FOR_REPLIES") != "1"):
        try:
            from . import lora_reply
            text, _ = lora_reply.call_lora_reply(
                messages=[
                    {"role": "system", "content": global_block},
                    {"role": "system", "content": persona_block},
                    {"role": "user",   "content": user_text},
                ],
                max_new_tokens=max_tokens,
            )
            return text
        except Exception as e:
            print(f"[lora_reply] fallback to {model}: {e!r}", flush=True)
    config.load_env()
    cfg = config.settings()

    if model.startswith("claude"):
        # When ANTHROPIC_API_KEY isn't set, the anthropic_client falls back
        # to Bedrock if Bedrock creds are configured. We only swap providers
        # entirely if neither is available.
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        bedrock_ok = bool(os.environ.get("AWS_ACCESS_KEY_ID")
                          or os.environ.get("AWS_PROFILE")
                          or os.environ.get("AWS_REGION"))
        if not api_key and not bedrock_ok:
            if cfg.deepseek_api_key:
                model = "deepseek-chat"
            elif cfg.gemini_api_key:
                model = "gemini-2.5-flash"
            else:
                return ""

    text = ""
    if model.startswith("claude"):
        from ..anthropic_client import get_client, resolve_model
        client = get_client()
        resp = client.messages.create(
            model=resolve_model(model),
            max_tokens=max_tokens,
            timeout=90.0,
            system=[
                {"type": "text", "text": global_block,
                 "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": persona_block,
                 "cache_control": {"type": "ephemeral"}},
            ],
            messages=[{"role": "user", "content": user_text}],
        )
        text = resp.content[0].text or "" if resp.content else ""
    elif model.startswith("deepseek"):
        from openai import OpenAI
        client = OpenAI(api_key=cfg.deepseek_api_key,
                         base_url="https://api.deepseek.com/v1")
        resp = client.chat.completions.create(
            model=model, max_tokens=max_tokens,
            messages=[
                {"role": "system", "content": global_block + "\n\n" + persona_block},
                {"role": "user", "content": user_text},
            ],
        )
        text = resp.choices[0].message.content or ""
    elif model.startswith("gemini"):
        import httpx
        prompt = (
            f"{global_block}\n\n{persona_block}\n\n{user_text}"
        )
        gen_cfg = {"maxOutputTokens": max(max_tokens, 400), "temperature": 0.4}
        if "flash" in model:
            gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}
        r = httpx.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={cfg.gemini_api_key}",
            json={"contents": [{"parts": [{"text": prompt}]}], "generationConfig": gen_cfg},
            timeout=30,
        )
        r.raise_for_status()
        cands = r.json().get("candidates", [])
        if cands and cands[0].get("content", {}).get("parts"):
            text = cands[0]["content"]["parts"][0].get("text", "") or ""

    # Optional prompt-logging for training-data collection runs.
    # Capture the FULL message split so the training data preserves the
    # system/persona/user structure the cheap fine-tuned model will see at
    # inference time. Skip non-opus calls to avoid polluting the log with
    # low-signal data — we only want top-tier replies as targets.
    try:
        from . import prompt_logging
        if prompt_logging.is_enabled() and text and "opus" in model.lower():
            ctx = prompt_logging.get_context()
            prompt_logging.log_call(
                call_site="reply", model=model,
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
                extra={},
            )
    except Exception:
        pass
    return text


def _parse_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except Exception:
        return {}


def run_reply_router(*, persona_title: str, persona_archetype_id: str | None,
                      item: dict, model: str = "claude-haiku-4-5-20251001",
                      seed: int | None = None,
                      persona_md: str = "",
                      target_medium_samples: list[str] | None = None,
                      elsewhere_samples: list[str] | None = None,
                      op_archetype_id: str | None = None,
                      life_world_block: str = "",
                      life_signal_density: str = "medium",
                      op_relationship: dict | None = None,
                      fingerprint: dict | None = None,
                      persona_id: str | None = None,
                      reply_tone: str | None = None,
                      thread_depth: int = 1,
                      ancestor_chain: list[dict] | None = None,
                      is_op_self_reply: bool = False,
                      reply_motivation: str | None = None) -> ReplyResult:
    """End-to-end reply decision: pick a sub-mode, run its prompt, post-filter.

    Args:
      persona_md: persona.md body — fed into the cached per-persona system
        block so the model conditions on the persona's documented identity,
        not just their title. Empty string falls back to title-only context.
      target_medium_samples / elsewhere_samples: persona's own writing. Used
        BOTH for the cached voice-sample block AND for stance memory retrieval
        (which gates the counter submode).
      op_archetype_id: the parent post author's archetype, used to gate
        question (only fires when OP is brand or principal — i.e.
        someone who plausibly shipped a product).
      thread_depth: depth at which the NEW reply will land (1 = direct reply
        to a top-level post; 2+ = reply-to-reply). Drives depth-aware
        submode weight shifting in pick_submode and the thread-context
        block in the user message.
      ancestor_chain: list of ancestor rows (root → immediate parent of
        item) for depth-2+ replies. When provided, rendered into the
        THREAD CONTEXT block in the user message.
      is_op_self_reply: True when the persona is the conversation root's
        author following up on their own thread.

    Returns a ReplyResult. `submode = None` means the router itself PASSed
    (most items don't earn a reply attempt). `decision = 'PASS'` means the
    sub-mode prompt PASSed or post-filter killed the draft.
    """
    rng = random.Random(seed) if seed is not None else random.Random()

    # Stance memory retrieval — gates counter, also injected into the
    # user message when that submode is selected.
    from ..sim import stance_memory
    stance_samples = stance_memory.retrieve_stance_memory(
        item=item,
        target_medium_samples=target_medium_samples,
        elsewhere_samples=elsewhere_samples,
        n=2,
    )
    has_stance_hit = bool(stance_samples)

    # personal submode gates: it requires a non-empty life-world block AND
    # life_signal_density != low. If both fail, treat as low so pick_submode
    # zeroes it out cleanly.
    effective_life_density = life_signal_density if life_world_block else "low"
    submode_id = pick_submode(
        archetype_id=persona_archetype_id, item=item, rng=rng,
        has_stance_hit=has_stance_hit,
        op_archetype_id=op_archetype_id,
        life_signal_density=effective_life_density,
        op_relationship=op_relationship,
        fingerprint=fingerprint,
        thread_depth=thread_depth,
        is_op_self_reply=is_op_self_reply,
        reply_motivation=reply_motivation,
    )
    if submode_id is None:
        return ReplyResult(submode=None, decision="PASS", draft=None,
                            why="router PASS", length_cap=0)

    sm = SUBMODES[submode_id]
    body = (item.get("body") or item.get("body_snippet") or "")[:600]
    raw_handle = item.get("author_handle") or ""
    op_handle = _slugify_handle(raw_handle)

    # Per-call slots that flow into the user message
    example_pool = ""
    if "{example_pool}" in sm.prompt_template:
        example_pool = _sample_emoji_pool(
            seed_basis=f"{persona_title}::{body[:120]}",
        )

    stance_block = ""
    if submode_id == "counter":
        stance_block = stance_memory.render_stance_memory_block(stance_samples) \
            or "(no relevant stance memory — should not happen given the gate)"

    # Prior-reply voice samples — most-specific signal of the persona's reply
    # tone at THIS length tier. Empty when the persona has no prior replies
    # bucketed at this length tier (current Twitter pool has thin reply
    # coverage because xquik strips replies; this layer matters more once
    # the scraper preserves them).
    prior_reply_samples_block = ""
    if persona_id and submode_id != "pure_react":
        try:
            from ..personas import genre_voice as _gv
            reply_samples = _gv.fetch_for_reply_length(
                persona_id, length_cap=sm.length_cap, top_k=4,
            )
            if reply_samples:
                lines = [
                    f"YOUR PRIOR REPLIES (length tier ≈{sm.length_cap}c) — match",
                    f"this tone / structure / length first; the submode template",
                    f"below is fallback:",
                ]
                for s in reply_samples:
                    body_clean = (s.get("body") or "").strip().replace("\n", " ")
                    if len(body_clean) > 180:
                        body_clean = body_clean[:177] + "…"
                    lines.append(f"  • {body_clean!r}")
                prior_reply_samples_block = "\n".join(lines)
        except Exception:
            pass

    # Three-block message split — global + per-persona system blocks + the
    # per-call user message. Both system blocks are cacheable (Anthropic /
    # Bedrock cache_control: ephemeral).
    global_block = _build_reply_global_block()
    persona_block = _build_reply_persona_block(
        persona_title=persona_title,
        persona_md=persona_md,
        target_medium_samples=target_medium_samples,
        elsewhere_samples=elsewhere_samples,
        engagement_fingerprint=fingerprint,
        life_world_block=life_world_block,
    )

    # Voice-anchor inputs to the user message:
    # 1. The persona's actual real replies of THIS submode shape, pulled
    #    from `fingerprint.reply_register_examples[submode_id]`. The model
    #    matches their phrasing, length, and register — not generic prose.
    # 2. The persona's empirical depth-1 length p75 from voice signals.
    #    Overrides the submode default when tighter.
    persona_register_examples = None
    persona_length_cap = None
    if fingerprint:
        ex_map = fingerprint.get("reply_register_examples") or {}
        persona_register_examples = ex_map.get(submode_id) or []
        vs = fingerprint.get("reply_voice_signals") or {}
        persona_length_cap = vs.get("empirical_max_reply_chars_d1")

    user_text = _build_reply_user_text(
        submode=sm,
        parent_body=body,
        op_handle=op_handle,
        op_handle_raw=raw_handle,
        op_relationship=op_relationship,
        reply_tone=reply_tone,
        stance_block=stance_block,
        prior_reply_samples_block=prior_reply_samples_block,
        example_pool=example_pool,
        thread_depth=thread_depth,
        ancestor_chain=ancestor_chain,
        is_op_self_reply=is_op_self_reply,
        persona_register_examples=persona_register_examples,
        persona_length_cap=persona_length_cap,
    )

    text = _call_cheap_model(
        global_block=global_block, persona_block=persona_block,
        user_text=user_text, model=model,
    )
    parsed = _parse_json(text)
    if not parsed.get("reply") or not parsed.get("draft"):
        return ReplyResult(submode=submode_id, decision="PASS", draft=None,
                            why=parsed.get("why", "submode PASS")[:160],
                            length_cap=sm.length_cap)

    draft = (parsed.get("draft") or "").strip()

    # @-prefix injection — non-emoji submodes always begin with @<op_handle>
    # because that's how Twitter replies actually look. Real reply data shows
    # ~80%+ of replies are addressed; without the handle our drafts read as
    # standalone posts dropped under another tweet, which is unnatural.
    # Exemptions:
    #   - pure_react: pure emoji reactions don't need the handle
    #   - OP-self-reply: thread-continuation register often drops the @
    #     (real Twitter OPs replying to their own thread are mixed on this)
    if op_handle and submode_id != "pure_react" and not is_op_self_reply:
        draft = _ensure_at_prefix(draft, op_handle)

    kept, reject_reason = _post_filter_draft(draft, sm.length_cap)
    if kept is None:
        return ReplyResult(submode=submode_id, decision="PASS", draft=None,
                            why=f"post-filter killed: {reject_reason}",
                            length_cap=sm.length_cap)
    return ReplyResult(submode=submode_id, decision="DRAFT", draft=kept,
                        why=parsed.get("why", "")[:160],
                        length_cap=sm.length_cap)


def _slugify_handle(handle: str) -> str:
    """Reduce a raw handle into a Twitter-shaped one for @-mentions.

    Real handles in our personas vary:
      - 'sama'                  → 'sama'             (already clean)
      - 'AmenZwa@mathstodon.xyz' → 'AmenZwa'         (Mastodon FQ → user)
      - 'Kelly Stonelake'        → 'KellyStonelake'  (spaced real name → camel)
      - 'foo bar baz'            → 'foobarbaz'       (multi-space)
      - 'foo.bar'                → 'foobar'          (dots stripped — no hyphens
                                                      in Twitter handles)

    Strips after first '@' so 'user@host' becomes 'user'. Removes spaces and
    non-handle-safe chars. Twitter handles allow letters, digits, underscore.
    """
    if not handle:
        return handle
    h = handle.split("@", 1)[0]                # drop FQ Mastodon server part
    # Twitter allows [A-Za-z0-9_]; strip everything else
    h = re.sub(r"[^A-Za-z0-9_]+", "", h)
    return h


def _ensure_at_prefix(draft: str, handle: str) -> str:
    """Ensure the draft begins with @<slugified handle>. Idempotent.

    Detection accepts both the slug form (@user) and the FQ form a model
    might emit (@user@server.tld), so we don't double-prefix when the model
    already addressed the OP using the FQ Mastodon handle.

    Cases:
      - draft already starts with @handle (any case, slug or FQ) → no-op
      - draft starts with @other_handle but not handle → prepend "@handle "
      - draft starts with no @ → prepend "@handle "
    """
    if not handle or not draft:
        return draft
    text = draft.lstrip()
    slug = _slugify_handle(handle)
    if not slug:
        return text
    # Look for any leading @-mention(s); accepts FQ Mastodon (@user@host)
    leading = re.match(r"^((?:@[A-Za-z0-9_]+(?:@[\w.\-]+)?\s+)+)", text)
    leading_chain = leading.group(1) if leading else ""
    slug_lower = slug.lower()
    # Match either '@slug ' or '@slug@host '
    if re.search(rf"@{re.escape(slug)}(?:@|\s|$)", leading_chain, re.IGNORECASE):
        return text
    if leading_chain:
        return f"@{slug} {text}"
    return f"@{slug} {text}"
