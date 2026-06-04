"""
Genres — change 3 of the Stage 4-5 refactor.

Real Twitter content is a portfolio, not one shape. The change-1 friction prompt
implicitly produced one genre (mini-essay take) when it fired, and the friction
gates were tuned to that genre's high bar. That's why so little gets generated and
what does get generated all looks the same.

This module defines:

  - A canonical catalog of genres (reaction, take, sincere_question, news_share,
    dunk, shitpost, appreciation, thread).
  - Per-genre attributes: short description for the classifier, length budget,
    friction bar tier, and a generation directive that overrides the universal
    "high-bar take" prior baked into the change-1 prompt.
  - A cheap LLM-backed classifier that maps an existing tweet → genre, used to
    (a) classify the platform_voice_corpus once for empirical frequencies, and
    (b) classify a persona's own target-medium samples to derive their genre
    distribution.
  - A genre-distribution inference step that combines empirical signal (when the
    persona has target-medium samples) with persona-doc inference (when not).
  - A genre-aware friction prompt builder.

Friction bars (change-3 tuning):
  low      — sincere_question, appreciation, news_share, reaction
             (minor social cost; gate is "do you actually mean it / is it real")
  medium   — dunk, shitpost
             (medium social cost; gate is "is this funny / sharp enough")
  high     — take, thread
             (this is the change-1 three-gate friction, unchanged in spirit)

The point isn't to fire MORE: it's to fire the right shape per item. A persona
who would never write a take-thread about an item might still naturally post a
one-line sincere question or a sincere appreciation. Those genres have to be
available with their own bars or they never fire.
"""

from __future__ import annotations

import json
import os
import random
import re
from dataclasses import dataclass, field
from typing import Iterable


# ── Genre catalog ──────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Genre:
    id: str
    label: str
    classifier_description: str       # used by LLM classifier — concrete and concise
    length_band: tuple[int, int]      # (min_chars, max_chars)
    bar: str                          # "low" | "medium" | "high"
    generation_directive: str         # injected into the friction prompt
    bar_description: str              # what "passes the bar" for this genre
    # Item #6 — per-genre prompt branches.
    #
    # `must_contain_rules` is a multi-line text block injected as a
    # "GENRE-SPECIFIC HARD RULES" section in the friction prompt. Use this
    # for structural requirements that the global writing rules don't enforce
    # (e.g. "MUST start with a verbatim quote", "MUST cite ≥3 dated items").
    # Empty string means no override.
    must_contain_rules: str = ""
    # `allow_multi_clause` lifts the global SINGLE THOUGHT RULE for genres
    # whose structure is inherently multi-clause (pattern_aggregation lists,
    # update_position prior-then-now, thread heads).
    allow_multi_clause: bool = False
    # `allow_epistemic_first_person` permits "I think / I argued / I keep
    # noticing" without triggering the no-first-person pressure. It does NOT
    # license embodied first-person ("I went / I built / I felt").
    allow_epistemic_first_person: bool = False
    # `produces_media` flags genres that attach media to the post. The friction
    # prompt for these genres asks for a `media_spec` JSON in addition to the
    # framing text; after voice-check + lexical_audit pass, the media is
    # rendered deterministically (chart, meme) or copied from the trigger
    # item (clip_attached). Values:
    #   None             — text-only post (default; existing genres)
    #   "chart"          — chart_post: matplotlib + LLM-drafted title
    #   "meme"           — meme_post: real template + Pillow text overlay
    #   "image"          — image_post: Gemini 2.5 Flash Image, archetype-bounded
    #                      (REACTION / COMPARISON / ABSURD_SCENE)
    #   "clip_attached"  — clip_share: trigger is a clip-derivative item;
    #                      pull `metrics.media` from the trigger and attach.
    produces_media: str | None = None
    # `is_experience` flags genres in the EXPERIENCE family: posts that draw
    # from the persona's life-world (occupation, recurring scenes, household
    # anchors) rather than from stance memory or stream-item arguments. For
    # these genres the friction prompt:
    #   - relaxes the "embodied first-person is forbidden" rule conditional
    #     on life-world coherence (the incident must be drawn from a
    #     documented scene; nothing else may be invented)
    #   - injects the persona's life-world block as the primary grounding
    #     anchor in place of stance memory
    #   - relaxes the three-gate friction (sharp stance / silence-cost /
    #     adds-new-info) — texture posts add no info by design; their
    #     realism comes from being in-character
    # Analytic genres keep all the original gates intact. See
    # world_context/engagement/friction.py FRAME_C_EXPERIENCE_PROMPT for
    # the prompt branch.
    is_experience: bool = False
    # `ambient_eligible` means the genre can fire without a stream-item
    # trigger. Real Twitter has many "ambient" posts ("good morning",
    # "headed to the gym") that aren't reactive to anything in the feed.
    # Only experience genres are ambient-eligible; analytic genres require
    # a trigger to react to.
    ambient_eligible: bool = False


# Order matters slightly: more specific genres first so the classifier prefers
# precise labels over fallback ones.
_GENRES: tuple[Genre, ...] = (
    Genre(
        id="reaction",
        label="Reaction",
        classifier_description=(
            "A short, in-the-moment response to something. Often a one-liner or two; "
            "no extended argument. The post lives off the reader knowing the context. "
            "Tone can be wry, surprised, deadpan, or mildly opinionated. NOT a sincere "
            "question, NOT a constructed argument, NOT a dunk."
        ),
        length_band=(3, 140),    # floor lowered: real reactions can be 1-word ("lol", "huh")
        bar="low",
        bar_description=(
            "Pass if the reaction lands a real specific observation; fail if it's a "
            "generic 'wow' / 'this is huge' / 'love to see it' that anyone could have "
            "written. Real reactions are SHORT — most are 30-90 chars. Single-word or "
            "few-word reactions ('huh', 'called it', 'lol of course') are valid when "
            "the timing/specificity carries them. If you're over 120 chars you're "
            "probably writing a take, not a reaction."
        ),
        generation_directive=(
            "GENRE: REACTION. Write ONE clause OR a fragment. No setup. No closer "
            "aphorism. Treat the reader as if they already know the context. Real "
            "humans rarely explain the situation before reacting; you shouldn't either."
        ),
        must_contain_rules=(
            "REACTION-SPECIFIC RULES:\n"
            "  - Length ceiling: ~120 chars. Going over means you're writing a TAKE.\n"
            "  - Sentence fragments are fine. Lowercase is fine. Half-thoughts are fine.\n"
            "  - DO NOT pivot to a setup-and-payoff structure ('X looks great until Y')\n"
            "    — that's not a reaction shape, it's a take shape."
        ),
    ),
    Genre(
        id="sincere_question",
        label="Sincere Question",
        classifier_description=(
            "An actual question to the timeline, not rhetorical. Asks for information, "
            "an example, a reference, or a take. Often ends with '?' and is short. "
            "Distinct from a take phrased as a question — a sincere question doesn't "
            "have a hidden answer; the asker actually wants to know."
        ),
        length_band=(20, 200),
        bar="low",
        bar_description=(
            "Pass if the question is genuinely something the persona would want answered "
            "and isn't already covered by the source item. Fail if it's a fake question "
            "(rhetorical hot take in question form) or so generic anyone could ask it."
        ),
        generation_directive=(
            "GENRE: SINCERE QUESTION. End with a real question. Do not embed a take. "
            "Frame it so a reader who knows the topic would actually want to answer. "
            "Do NOT write a take dressed as a question."
        ),
        must_contain_rules=(
            "SINCERE-QUESTION-SPECIFIC RULES:\n"
            "  - The post MUST end with '?'.\n"
            "  - The question must name something SPECIFIC the persona doesn't know\n"
            "    (a missing fact, a missing example, a comparison that hasn't been made).\n"
            "  - DO NOT write a hot take phrased as a question.\n"
            "  - 'I keep noticing X — does anyone know Y?' epistemic framing is fine."
        ),
        allow_epistemic_first_person=True,
    ),
    Genre(
        id="news_share",
        label="News-Share",
        classifier_description=(
            "Posts that surface a news item, paper, release, or blog post — usually with "
            "one short framing line that gives the poster's read. The link/citation is "
            "doing most of the work; the comment is contextual."
        ),
        length_band=(3, 100),
        bar="low",
        bar_description=(
            "Real Twitter link-shares are SHORT (median ~50 chars). Pass only if the "
            "framing is a fragment that flags the link to the reader — a 1-5 word "
            "reaction, a quoted phrase from the article, a person/entity tag, a wry "
            "observation. FAIL if the framing is a full declarative sentence summarizing "
            "the article's thesis (review prose), or if it has 'worth a read' / 'worth "
            "watching' / 'the part worth X' / '[Author] on why' / 'the lesson here is' "
            "phrasing. PASS is the right answer most of the time — most articles in your "
            "stream you would just read silently and not link-share."
        ),
        generation_directive=(
            "GENRE: NEWS-SHARE. The link card carries the article info; your framing is "
            "a flag. Aim for under 60 chars. Best shapes: pure reaction ('huh.', "
            "'called it', 'lol'), quoted phrase from the article, concrete one-line "
            "fact ('Tim Cook is leaving, John Ternus replacing him'). DO NOT "
            "summarize. DO NOT write a review. DO NOT use recommender phrases."
        ),
        must_contain_rules=(
            "NEWS-SHARE-SPECIFIC RULES:\n"
            "  - Length ceiling: 60 chars is ideal, 100 max. Anything longer reads as\n"
            "    a review.\n"
            "  - DO NOT use 'worth a read' / 'worth watching' / '[Author] on why X'.\n"
            "  - DO NOT start with proper-noun + past-tense verb (headline-paraphrase).\n"
            "  - DO NOT paste the URL into the draft text — the post embeds it.\n"
            "  - DO NOT use first-person about your own experience."
        ),
    ),
    Genre(
        id="appreciation",
        label="Sincere Appreciation",
        classifier_description=(
            "A genuine, specific compliment or shout-out — to a person, a piece of work, "
            "a company, a tool. Distinct from generic enthusiasm. Tells the reader what "
            "specifically the poster admires."
        ),
        length_band=(20, 200),
        bar="low",
        bar_description=(
            "Pass if the appreciation is specific (names a thing the persona genuinely "
            "values about the target). Fail if it's a generic 'amazing work' / 'love this'."
        ),
        generation_directive=(
            "GENRE: APPRECIATION. Be specific about WHAT you admire. No generic praise. "
            "Stay short. Sincerity is more important than cleverness here."
        ),
        must_contain_rules=(
            "APPRECIATION-SPECIFIC RULES:\n"
            "  - Name the SPECIFIC thing you admire (a person, a project, a concrete\n"
            "    feature, a specific decision). Generic 'love this' / 'amazing work' is\n"
            "    a fail.\n"
            "  - @-mention the target if a handle is available in the trigger.\n"
            "  - Brevity is sincerity here — long appreciation reads as performative."
        ),
    ),
    Genre(
        id="dunk",
        label="Dunk",
        classifier_description=(
            "A sharp, often punchline-driven negative reaction to a specific take, claim, "
            "or person. Compressed and witty. Distinct from a thoughtful critique — a "
            "dunk is dismissive and lands on a one-line burn."
        ),
        length_band=(30, 200),
        bar="medium",
        bar_description=(
            "Pass if it's actually sharp — the kind of line you'd be a little mad you "
            "didn't write yourself. Fail if it's just snide or rude without being clever."
        ),
        generation_directive=(
            "GENRE: DUNK. Land on one punchline. No setup paragraph. No 'to be fair' "
            "qualifier. The line must be sharper than the persona could have produced "
            "by accident — if it's just sneer-y, it's not a dunk."
        ),
        must_contain_rules=(
            "DUNK-SPECIFIC RULES:\n"
            "  - Out-tribe target ONLY. If you and the target share goals and the\n"
            "    target merely got a detail wrong, write a CORRECTION instead.\n"
            "  - One punchline. No three-balanced-clauses.\n"
            "  - DO NOT use the X-isn't-Y-it's-Z compression pivot."
        ),
    ),
    Genre(
        id="shitpost",
        label="Shitpost",
        classifier_description=(
            "Low-stakes humor or absurdity. Tech Twitter shitposts often subvert a "
            "platform/research/business cliché with a deadpan twist. Not earnest, not "
            "argumentative; it lives by the joke."
        ),
        length_band=(20, 200),
        bar="medium",
        bar_description=(
            "Pass if it's actually funny in a way the persona could plausibly have written. "
            "Fail if the humor is forced, generic, or off-character."
        ),
        generation_directive=(
            "GENRE: SHITPOST. The whole point is the bit. Don't explain the joke. "
            "Don't moralize after it. If you can't write one that's actually funny, "
            "PASS — there is no participation trophy here."
        ),
        must_contain_rules=(
            "SHITPOST-SPECIFIC RULES:\n"
            "  - Lowercase, fragments, intentional bad grammar all fine.\n"
            "  - DO NOT use the take-shape compression aphorism. A shitpost is NOT a\n"
            "    take with extra snark.\n"
            "  - The post should be the JOKE. No setup-then-bit structure unless the\n"
            "    setup itself is funny."
        ),
    ),
    Genre(
        id="take",
        label="Take",
        classifier_description=(
            "An originating opinion or argument — the persona's specific stance on a "
            "topic, with substance. Single-tweet length (not a thread). Distinct from "
            "a reaction (which doesn't argue) and a thread (which is longer/multi-part)."
        ),
        length_band=(50, 240),
        bar="high",
        bar_description=(
            "Pass only if the three friction gates ALL fire: (a) sharp specific stance "
            "not already obvious from the persona doc, (b) staying silent would be "
            "inconsistent with what they've said publicly before, (c) post adds info "
            "or angle a follower wouldn't already have. The take must STAND ALONE — a "
            "stranger reading just the tweet must not need to know what triggered it. "
            "FAIL if the post is review prose about the trigger article. FAIL if you "
            "find yourself writing a polished aphorism. Most relevant items don't earn "
            "a take — PASS is the right default."
        ),
        generation_directive=(
            "GENRE: TAKE. Single tweet expressing your specific opinion. The opinion is "
            "the SUBJECT, not the article you read. ONE clear thought, ideally one "
            "clause. No 2-clause setup-pivot. No closing aphorism. No proper-noun "
            "headline-paraphrase opener. The strong default is PASS — write a take ONLY "
            "if you have something specific to say that a stranger could only get from "
            "you, expressed in your voice."
        ),
        must_contain_rules=(
            "TAKE-SPECIFIC RULES:\n"
            "  - Lead with your opinion, not the trigger.\n"
            "  - DO NOT use the X-was-Y-the-whole-time / X-is-Y-until-Z aphorism shape.\n"
            "  - DO NOT use 'the real X' / 'X isn't Y, it's Z' compression pivots.\n"
            "  - DO NOT use 'with extra steps' / 'is just an elaborate way to' /\n"
            "    'X didn't Y, it Zed' / 'the X is the new Y' meme templates.\n"
            "  - SPECIFICS REQUIRED. If the FACT POOL contains a number/date/named\n"
            "    entity that's on-topic, USE IT VERBATIM in your draft. Do not\n"
            "    paraphrase. A take with a concrete figure ('Cursor's $20 cap',\n"
            "    'release cycle compressed to 29 days') always beats a take with\n"
            "    an abstract aphorism. If you have nothing concrete to cite, ask:\n"
            "    is this take obvious enough that the aphorism is all I have?\n"
            "    If yes, PASS.\n"
            "  - Epistemic 'I think / I keep noticing / I'd bet' is allowed; embodied\n"
            "    'I went / I built / I felt' is forbidden."
        ),
        allow_epistemic_first_person=True,
    ),
    Genre(
        id="thread",
        label="Take-Thread (head)",
        classifier_description=(
            "The opening tweet of a numbered or implicitly-multi-part take. Often signals "
            "thread intent ('1/', 'a quick thread on X', 'here is what I think about Y'). "
            "Standalone-readable but obviously the head of a longer argument."
        ),
        length_band=(120, 360),
        bar="high",
        bar_description=(
            "Same three gates as TAKE, plus: the topic actually warrants thread length. "
            "If you can fit the take in 280 chars, write a TAKE instead. PASS is the "
            "default — most takes shouldn't be threads, and most relevant items don't "
            "earn a thread."
        ),
        generation_directive=(
            "GENRE: THREAD-HEAD. Write only the opening tweet. Hint at depth without "
            "delivering it all. Length earned by density, not by setup. The thread is "
            "ABOUT a topic you have a stance on, NOT ABOUT the article you read."
        ),
        must_contain_rules=(
            "THREAD-HEAD-SPECIFIC RULES:\n"
            "  - This is the OPENING tweet only — do not deliver the full argument.\n"
            "  - Multi-clause is allowed; a thread head is denser than a take.\n"
            "  - Concrete numbers/dates/entities required; thread heads earn their\n"
            "    length by information density.\n"
            "  - Epistemic first-person ('I think / I've been tracking') is fine."
        ),
        allow_multi_clause=True,
        allow_epistemic_first_person=True,
    ),

    # ── Honest-agent additions (item #5 of the realism overhaul) ──────────────
    # These genres are designed to lean into the agent's structural advantages
    # (read 100+ items/day across 250 sources, cross-source synthesis, primary-
    # source quotation, stance evolution, civil correction) and avoid the
    # genres that require lived experience (personal_anecdote, confessional,
    # career_event, builder_flex, witnessed_thing).

    Genre(
        id="pattern_aggregation",
        label="Pattern Aggregation",
        classifier_description=(
            "A list-as-take that cites 3+ specific events/dates/numbers from a topic "
            "cluster, surfacing a pattern nobody compiled before. Examples: 'openai "
            "release cycle: gpt-5 aug 7 → gpt-5.1 nov 12 (97 days) → gpt-5.2 dec 11 "
            "(29 days)'; 'cybersecurity 5-year revenue growth: Cloudflare +215%, "
            "CrowdStrike +155%, Zscaler +145%, Datadog +138% …'. The form IS the take "
            "— editorialization is minimal."
        ),
        length_band=(100, 500),
        bar="medium",
        bar_description=(
            "Pass ONLY if the fact_pool / cluster_context contains ≥3 specific items "
            "the persona could legitimately compile into a pattern, with verbatim "
            "figures or dates citable from those items. The post must enumerate those "
            "items concretely (one per line is fine). Fail if the post is a regular "
            "take dressed up as a list, or if the figures are made up. PASS is the "
            "right default — only fire when the data genuinely lines up."
        ),
        generation_directive=(
            "GENRE: PATTERN AGGREGATION. List ≥3 specific events/figures/dates from the "
            "FACT POOL or CLUSTER CONTEXT, one per line if multiline, with verbatim "
            "values. The pattern you're naming is the value-add; one short framing line "
            "before or after the list is fine, but the LIST itself is the post. NEVER "
            "invent a figure — only cite values present verbatim in the bundle. If the "
            "bundle doesn't supply ≥3 citable items on a coherent theme, PASS."
        ),
        must_contain_rules=(
            "PATTERN-AGGREGATION-SPECIFIC RULES:\n"
            "  - REQUIRED: cite ≥3 distinct items by verbatim figure/date/entity from\n"
            "    the FACT POOL or CLUSTER CONTEXT. If you can't, PASS.\n"
            "  - Multi-line is encouraged. Use '\\n' between items or a slash-list.\n"
            "  - The framing line should NAME the pattern (e.g. 'release cycle\n"
            "    compressing'), then the list IS the evidence. Don't editorialize on\n"
            "    each item; the data speaks.\n"
            "  - Single-line list with comma-separated items is also valid.\n"
            "  - Do NOT use 'X was always Y' / 'the real X is Y' — that's a take, not\n"
            "    a pattern aggregation."
        ),
        allow_multi_clause=True,
    ),

    Genre(
        id="amplify_source",
        label="Source Amplification",
        classifier_description=(
            "Frame-B-shaped quote-amplification of a long-form source (Substack, "
            "RSS news article, podcast, paper). Pull a 5-20 word phrase verbatim "
            "from the trigger + add a 1-12 word framing line that is a REACTION, "
            "a CONCRETE FACT the persona knows, or a PERSONAL STAKE — never an "
            "interpretive gloss of what the quote 'really means'."
        ),
        length_band=(15, 200),
        bar="medium",
        bar_description=(
            "Pass ONLY if the framing line is one of: (a) a 1-5 word reaction "
            "('lol', 'huh', 'called it', 'finally'); (b) a concrete fact or "
            "counter-fact the persona knows that the quote doesn't contain (a "
            "number, a name, a prior incident, a specific comparison); (c) a "
            "personal stake the persona is putting on the table (something from "
            "their stance memory or persona doc). FAIL if the framing reads like "
            "a book-reviewer's pull-quote analysis: any 'the X is Y' / 'the X — Y' "
            "decoding, any meta-commentary on the quote's form ('the whole pitch "
            "in N words', 'two words that ended the argument'), any aphoristic "
            "re-statement of the quote's implied thesis."
        ),
        generation_directive=(
            "GENRE: AMPLIFY SOURCE. Pull a 5-20 word phrase verbatim from the "
            "trigger (in quotation marks). Then add a SHORT framing line. The "
            "framing must be one of these three shapes — anything else, PASS:\n"
            "  (i)   a 1-5 word reaction ('lol', 'finally', 'called it', 'huh', "
            "'unconvinced'). Default to this when in doubt.\n"
            "  (ii)  a concrete fact you know that the quote does not contain — a "
            "number, a name, a prior incident, a specific comparison drawn from "
            "your stance memory or cluster context. Cite it.\n"
            "  (iii) a personal stake — what you've tried, bet against, built, "
            "written, or already disagreed with publicly (must be in your stance "
            "memory or persona doc).\n"
            "What you must NOT write: an aphoristic gloss that 'decodes' what the "
            "quote really means. No 'the X is Y'. No 'the X — Y'. No 'X — Y "
            "anyway'. No meta-commentary on the quote's brevity or form. No "
            "pseudo-profound restatement. The quote already speaks; if you can't "
            "ADD something specific, PASS.\n"
            "The URL renders as a link card; do not paste it."
        ),
        must_contain_rules=(
            "AMPLIFY-SOURCE-SPECIFIC RULES:\n"
            "  - REQUIRED: a quoted phrase in '\"\"' marks pulled VERBATIM from the\n"
            "    trigger excerpt. Do not paraphrase. If no quotable phrase exists, PASS.\n"
            "  - The framing line goes either BEFORE or AFTER the quote, not both.\n"
            "  - Frame B only: do NOT paste the URL into the draft text.\n"
            "  - Forbidden framing patterns (auto-fail):\n"
            "      • 'the X is Y' / 'the X was Y' / 'the X — Y' / 'X — Y anyway'\n"
            "      • 'the whole pitch in N words' / 'N words that ...'\n"
            "      • 'the framing nobody's tried' / 'the part [that/worth] X'\n"
            "      • 'the pivot confirms the premise' and similar review-prose tics\n"
            "      • any aphorism that reads like a pull-quote blurb on a book jacket\n"
            "  - DO NOT use recommender phrases ('worth a read', '[Author] on why X')."
        ),
    ),

    Genre(
        id="update_position",
        label="Update Position",
        classifier_description=(
            "A first-person EPISTEMIC update — 'I argued X. New evidence Y. Updated "
            "view: Z.' The first-person is about a position the persona previously "
            "held in their stance memory; new trigger evidence has shifted it. Always "
            "explicitly references the prior position. Distinct from a fresh take."
        ),
        length_band=(80, 280),
        bar="high",
        bar_description=(
            "Pass ONLY if (a) the stance memory contains a relevant prior position, "
            "(b) the trigger item provides specific evidence that updates that position, "
            "and (c) the post explicitly names BOTH the prior view and the updated view "
            "with what changed. Fail if there's no prior stance to reconcile, or if "
            "the post is just a fresh take dressed as an update."
        ),
        generation_directive=(
            "GENRE: UPDATE POSITION. The structure is: prior view (from your stance "
            "memory) → new evidence (from the trigger or fact pool) → updated view. "
            "First-person 'I argued' / 'I thought' / 'I now think' is REQUIRED here "
            "and is honest — these are positions you previously expressed in writing. "
            "Do NOT use first-person to claim experience ('I went', 'I built', 'I met'). "
            "If your stance memory is empty on this topic, PASS."
        ),
        must_contain_rules=(
            "UPDATE-POSITION-SPECIFIC RULES:\n"
            "  - REQUIRED: explicit reference to the prior position you held (paraphrase\n"
            "    your stance memory) AND the new evidence that changed it.\n"
            "  - First-person 'I argued / I thought / I now think' is REQUIRED and\n"
            "    honest (these are claims about positions you've expressed in writing).\n"
            "  - First-person 'I went / I saw / I built / I felt' is FORBIDDEN — those\n"
            "    are embodied claims you cannot honestly make.\n"
            "  - Multi-clause structure is allowed and expected (prior → new → now)."
        ),
        allow_multi_clause=True,
        allow_epistemic_first_person=True,
    ),

    Genre(
        id="correction",
        label="In-Tribe Correction",
        classifier_description=(
            "A short, civil disagreement with a specific factual or framing error in "
            "the trigger, ideally with a sourced counter-fact. Distinct from DUNK: a "
            "correction is in-tribe (we share goals, you got a detail wrong); a dunk "
            "is out-tribe (we disagree fundamentally and you deserve mockery). Example: "
            "'small correction — the 75% figure is for new lines of code, not for "
            "PRs merged. The prod-merge rate is closer to 30%'."
        ),
        length_band=(40, 240),
        bar="medium",
        bar_description=(
            "Pass if the post identifies a SPECIFIC factual or framing error in the "
            "trigger and offers a counter with sourced grounding (verbatim figure / "
            "named entity / cite from the fact pool). The tone should be civil and "
            "in-tribe — same goals, different reading of the data. Fail if it's just "
            "snark, or if the 'correction' is a vague framing dispute without sourced "
            "evidence."
        ),
        generation_directive=(
            "GENRE: CORRECTION. Short, civil, sourced. The post IS a counter-fact + "
            "1-2 sentences of context. Cite a specific figure/date/named entity from "
            "the fact pool — verbatim. Do NOT use 'actually,' or 'um,' style snark. "
            "If you don't have a specific counter-fact handy, PASS — vague framing "
            "disputes are not corrections."
        ),
        must_contain_rules=(
            "CORRECTION-SPECIFIC RULES:\n"
            "  - REQUIRED: a SPECIFIC counter-fact (verbatim figure / date / entity)\n"
            "    pulled from the FACT POOL. Vague framing disputes do not qualify.\n"
            "  - In-tribe register — same goals, different reading of data. Civil.\n"
            "  - DO NOT lead with 'Actually,' / 'Um,' / 'No,' — that's snark not\n"
            "    correction. Lead with the counter-fact itself.\n"
            "  - Brief epistemic 'I think the figure is Y' is fine."
        ),
        allow_epistemic_first_person=True,
    ),

    Genre(
        id="vibe_anchor",
        label="Vibe Anchor (Frame-B reaction)",
        classifier_description=(
            "A 3-8 word emotional reaction layered on a quoted/linked source. The "
            "form: short tonal marker ('this is actually sad lol', 'lol of course', "
            "'absolutely cooked') + the link/quote does all the lifting. Distinct "
            "from a reaction (which can be standalone) — vibe_anchor REQUIRES a "
            "linked source for the post to make sense. Frame-B only."
        ),
        length_band=(5, 60),
        bar="low",
        bar_description=(
            "Pass if (a) the reaction is genuinely tonal/emotional, not analytical, "
            "and (b) the post is shaped to be read alongside a link card or quote. "
            "Fail if the post tries to be a take. The vibe_anchor's value is being "
            "the reader's tonal SUMMARY of the linked content — short, emotionally "
            "specific, and dependent on the link."
        ),
        generation_directive=(
            "GENRE: VIBE ANCHOR. 3-8 words. The link card carries everything; you "
            "supply the tonal flag. Real shapes: 'this is actually sad lol', 'lol of "
            "course they meter you now', 'absolutely cooked', 'wow this rules'. NEVER "
            "first-person about your own experience. NEVER analytical. If the only "
            "reaction you can produce is analytical, PASS — wrong genre."
        ),
        must_contain_rules=(
            "VIBE-ANCHOR-SPECIFIC RULES:\n"
            "  - HARD CEILING: 60 chars. Most are 15-40.\n"
            "  - Tonal/emotional, not analytical. Fragments are fine.\n"
            "  - Frame B only — the post is meant to be read with the link card; do\n"
            "    NOT paste the URL.\n"
            "  - DO NOT use first-person about your own experience.\n"
            "  - If you're tempted to add a 'because…' clause, you're writing a take\n"
            "    not a vibe anchor — PASS."
        ),
    ),

    # ── Media-bearing genres ──────────────────────────────────────────────
    # These three genres attach media to the post. The friction prompt for
    # them returns BOTH a framing line AND a media_spec; after voice_check
    # and lexical_audit pass, the media is rendered (deterministically for
    # chart_post + meme_post; pulled from the trigger item for clip_share).
    # See world_context/media/* for the render pipelines.

    Genre(
        id="chart_post",
        label="Chart Post (prediction-market swing with framing line)",
        classifier_description=(
            "A post sharing a prediction-market price swing as a chart, with a short "
            "deadpan framing line. The chart auto-renders from the market's "
            "before/after probabilities (prob_prev → prob_now). Triggered ONLY when "
            "the trigger item is a Polymarket or Kalshi market-event swing. Modeled on "
            "JonErlichman / DKThomp / emollick chart-narrator output."
        ),
        length_band=(0, 180),
        bar="medium",
        bar_description=(
            "Pass if (a) the framing line is deadpan — states the implication or stance "
            "without recapping the chart's numbers, (b) it adds something the chart "
            "doesn't already say (a take, a tell, a reframe), and (c) it sounds like a "
            "human would say it about a swing they noticed. Fail if the framing recaps "
            "the percentages ('moved from 42% to 18%'), explains the chart, or just "
            "names the market title."
        ),
        generation_directive=(
            "GENRE: CHART POST. The chart auto-renders from the trigger market's "
            "swing data — you do NOT need to specify chart values. Write ONE short "
            "framing line for the tweet body that says something the chart doesn't. "
            "Real shapes: 'this is the only honest poll on Iran right now'; 'traders "
            "called Powell's hand'; 'someone read the leaked memo'. The market title "
            "and percentages will be visible above your line."
        ),
        must_contain_rules=(
            "CHART-POST-SPECIFIC RULES:\n"
            "  - The chart auto-renders from item.metrics (prob_prev, prob_now,\n"
            "    delta_24h_pp, volume_24h). DO NOT output a media_spec — it's ignored.\n"
            "  - Framing-line ceiling 180 chars; most are 30-100. Empty body OK if\n"
            "    you genuinely have nothing to add beyond the chart.\n"
            "  - DO NOT recap the percentages. The reader will see them on the chart.\n"
            "  - DO NOT use 'shows', 'highlights', 'reveals', 'illustrates' — that's\n"
            "    chart-recap voice, not human voice.\n"
            "  - DO NOT just restate the market question — the title is also visible."
        ),
        produces_media="chart",
    ),

    Genre(
        id="meme_post",
        label="Meme Post (real template + custom captions)",
        classifier_description=(
            "A post attaching an image-meme using a canonical Twitter meme template "
            "(Drake, Two Buttons, Distracted Boyfriend, Stonks, Anakin/Padme, Buff Doge "
            "vs Cheems, This is Fine, Pointing Spider-Mans). The image base is the real "
            "untouched meme template; only the captions are custom. Tone: shitposter, "
            "casual commentator, dunk-prone. NEVER for principal/brand archetypes."
        ),
        length_band=(0, 200),
        bar="medium",
        bar_description=(
            "Pass if (a) the chosen template's structural opposition fits the joke (Drake "
            "needs a binary preference; Two Buttons needs a dilemma; Anakin/Padme needs "
            "an escalating-realization beat), (b) captions are TIGHT (Drake panels ≤7 "
            "words each), and (c) it lands as a meme, not as an LLM trying to be funny. "
            "Fail if the template is misused, captions over-explain, or the joke needs "
            "the framing line to make sense."
        ),
        generation_directive=(
            "GENRE: MEME POST. Output a media_spec naming a template_id from the library "
            "and the captions (template-specific shape — e.g. Drake: top_caption + "
            "bottom_caption; Two Buttons: button_left + button_right + sweat_label). "
            "PLUS an optional one-line framing tweet (most memes ship with empty or "
            "minimal text). Captions should assume the audience already gets it — no "
            "setup, no explanation."
        ),
        must_contain_rules=(
            "MEME-POST-SPECIFIC RULES:\n"
            "  - REQUIRED: media_spec.template_id ∈ the supported template library.\n"
            "  - Caption length follows the template's shape:\n"
            "      drake / two_buttons / distracted_bf:  each panel ≤ 8 words\n"
            "      anakin_padme:                          each panel ≤ 12 words\n"
            "      stonks / this_is_fine:                 ≤ 10 words total\n"
            "      buff_doge_cheems / pointing_spidermen: each label ≤ 6 words\n"
            "  - Framing-line ceiling: 100 chars. Empty is fine.\n"
            "  - DO NOT explain the joke in the framing.\n"
            "  - DO NOT use this genre if the persona is a principal, brand, or\n"
            "    journalist archetype — this is shitposter / anon / generalist territory."
        ),
        produces_media="meme",
    ),

    Genre(
        id="image_post",
        label="Image Post (Gemini-rendered absurd-scene literalization, model invents the joke)",
        classifier_description=(
            "A post attaching an LLM-generated ABSURD_SCENE photo: a single-"
            "panel literalized-metaphor photoreal image with NO on-image "
            "text, where the framing tweet IS the punchline and the image "
            "is its deadpan straight-face. NOT for recreating canonical "
            "meme templates (Drake, This is Fine, Distracted Boyfriend, "
            "etc.) — those go through meme_post. NOT for illustrated "
            "explainers / before-after diptychs — those failure modes are "
            "what got the COMPARISON archetype removed on 2026-05-08. Tone: "
            "shitposter / anon / generalist; rarely fits principal/brand/"
            "journalist."
        ),
        length_band=(0, 220),
        bar="medium",
        bar_description=(
            "Pass if (a) the framing tweet is a real-Twitter-shaped line "
            "with a verb and a stance / observation / vivid analogy — "
            "NOT a topic label like 'X explained' or 'Y rn'; (b) the image "
            "is a deadpan literalization of a phrase in the framing, not "
            "an explanatory illustration of an abstraction; (c) the joke "
            "shape does NOT fit any meme_post template — if it does, PASS "
            "so meme_post handles it. The downstream comedy_check evaluates "
            "whether the joke actually lands; the friction-prompt bar is "
            "structural (real tweet + real literalization + non-template). "
            "Fail if the framing reads as a header / topic label, the "
            "concept names a canonical meme template, or you're writing a "
            "literal description of what's in the image."
        ),
        generation_directive=(
            "GENRE: IMAGE POST. Output a media_spec with archetype = "
            "ABSURD_SCENE and a concrete `concept` describing the image, "
            "PLUS a framing tweet that has a stance / observation / vivid "
            "analogy.\n"
            "\n"
            "image_post is a TWO-LAYER joke: framing carries an opinion or "
            "vivid analogy; image is the deadpan straight-face that "
            "literalizes a phrase from the framing. The reader laughs "
            "because the photo just calmly proves the framing's point.\n"
            "\n"
            "Self-check: is your framing a topic label or a header "
            "('X explained', 'Y rn', 'Z in 2026')? If yes, PASS — write "
            "an actual line. Is the concept a literal description of the "
            "image you're attaching? If yes, rewrite or PASS.\n"
            "\n"
            "Universal targets (Trump, OpenAI, the labs, vibe coding, "
            "agentic AI) can be NAMED in the framing — Frame-C's no-"
            "trigger-summary rule is about article recap, not about "
            "naming widely-recognized targets.\n"
            "\n"
            "DO NOT recreate canonical meme templates here — Gemini cannot "
            "reliably render Drake / This is Fine / Distracted Boyfriend / "
            "Two Buttons / Anakin-Padme / etc., and meme_post's "
            "deterministic renderer covers those shapes properly."
        ),
        must_contain_rules=(
            "IMAGE-POST-SPECIFIC RULES:\n"
            "  - REQUIRED: media_spec.archetype = \"ABSURD_SCENE\".\n"
            "    (COMPARISON was removed on 2026-05-08 — it produced\n"
            "    illustrated explainers, not jokes.)\n"
            "  - REQUIRED: media_spec.concept ≤ 40 words, describes ONE\n"
            "    photoreal scene with ONE absurd twist, NO on-image text.\n"
            "  - REQUIRED: framing tweet has a verb and a stance /\n"
            "    observation / vivid analogy. FORBIDDEN framing shapes\n"
            "    (auto-fail):\n"
            "      • '[topic] explained' / '[topic] visualized' / '[topic]\n"
            "        in N words' (header, not joke)\n"
            "      • '[topic] rn' / '[topic] right now' as the entire\n"
            "        framing (topic label)\n"
            "      • '[topic] vs [topic]' (the COMPARISON failure mode\n"
            "        leaking back in)\n"
            "      • a literal description of what's in the image\n"
            "      • caption text — should read as a real Twitter post\n"
            "  - Naming the target topic is FINE (Trump, OpenAI, the labs,\n"
            "    vibe coding, agentic AI). Don't write coy euphemisms.\n"
            "  - FORBIDDEN: do NOT name or impersonate a canonical meme\n"
            "    template (Drake, This is Fine, Distracted Boyfriend, Two\n"
            "    Buttons, Anakin/Padme, Buff Doge / Cheems, Top Gear\n"
            "    two-photo, Spy Kids face-touch, Galaxy Brain, Surprised\n"
            "    Pikachu, etc.). If the joke shape matches one of those,\n"
            "    PASS — meme_post handles canonical templates.\n"
            "  - Framing-line ceiling: 220 chars. Most are 30-140.\n"
            "  - DO NOT use this genre if the persona is a principal,\n"
            "    brand, or journalist archetype — shitposter / anon /\n"
            "    generalist territory only.\n"
            "  - The downstream comedy_check decides whether the joke\n"
            "    actually lands. Don't pre-kill drafts here on aesthetic\n"
            "    quality — write the best one you can and let the gate\n"
            "    filter."
        ),
        produces_media="image",
    ),

    Genre(
        id="clip_share",
        label="Clip Share (podcast video/audio clip with framing line)",
        classifier_description=(
            "A post sharing a 30-50 second podcast clip (audio-with-graphic or video). "
            "The clip carries the content; the post adds a short framing layer. "
            "Triggered when the trigger item is a clip-derivative or an extracted "
            "podcast insight (the lazy clip-renderer turns insights into MP4s at "
            "engagement time). Modeled on real Tech Twitter podcast-clip shares — "
            "third-person attribution lines, concise stance pivots, brief reactions, "
            "or short news-shape ledes. Long-form Frame-B essay commentary belongs "
            "to the dedicated `companion_take` genre, not here."
        ),
        # Width spans MICRO_REACTION (5) → ATTRIBUTED_LEDE (220).
        length_band=(5, 220),
        bar="medium",
        bar_description=(
            "Each SHAPE has its own bar; see the directive. Cross-cutting fail "
            "conditions: any recommender phrase ('worth listening to', 'the part "
            "worth X', 'must-listen'), any embodied first-person claim ('I went "
            "/ I built / I felt / I saw IRL'), any creator-side framing implying "
            "the persona made or hosted the clip ('we discussed / I had X on / "
            "I asked X'), any review-prose closer."
        ),
        generation_directive=(
            "GENRE: CLIP SHARE. A 30-50s podcast clip is attached to this post "
            "(captions are burned in; the audience hears the actual audio). Your "
            "post is a SHORT FRAMING LAYER on top of that clip — the clip itself "
            "carries the substance.\n"
            "\n"
            "YOU ARE A CONSUMER OF THIS CLIP, NOT THE CREATOR. The persona did "
            "NOT host this podcast, did NOT interview anyone, did NOT attend the "
            "recording. NEVER use first-person 'I' / 'we' / 'us' / 'our' to claim "
            "involvement with the conversation. NEVER use creator-side framings:\n"
            "  - 'we discussed X', 'I had X on the pod', 'I asked X', 'I got X to'\n"
            "  - 'on this week's episode we', 'in this convo with X'\n"
            "  - chapter timestamp lists ('00:00 — what is...') — only hosts post these\n"
            "These shapes auto-fail. The persona is sharing someone else's audio.\n"
            "\n"
            "DEFAULT SHAPE: ATTRIBUTED_LEDE when a CLIP CARD with a named speaker "
            "is provided, otherwise PIVOT. The CLIP CARD block earlier in this "
            "prompt tells you who's speaking; if it names someone, lead with that "
            "name and what they say.\n"
            "\n"
            "DO NOT PASS BECAUSE YOU CAN'T CITE SPECIFIC FACTS. The clip itself is "
            "the citation — that's the entire design of this genre. If you can "
            "name a stance, a claim, or a specific implication of the clip in one "
            "short line, write something. PASS is reserved ONLY for clips so generic "
            "or off-topic that even naming the claim would add nothing.\n"
            "\n"
            "  SHAPE 1 — ATTRIBUTED_LEDE (default when CLIP CARD names a speaker; "
            "60–220 chars; no first-person).\n"
            "    Third-person attribution naming the speaker and what they say. "
            "    Examples (real Tech-Twitter shape):\n"
            "      • 'Maldacena's framing of ER=EPR is that spacetime IS quantum "
            "        entanglement, not built from it.'\n"
            "      • 'Hassabis on why scaling alone won\\'t get to AGI: the "
            "        architecture is the thing.'\n"
            "      • 'Mayor Brandon Scott traces Baltimore\\'s vacancy map directly "
            "        onto the 1937 redlining map.'\n"
            "    A SHORT verbatim quote (≤12 words, in quotation marks) is "
            "    OPTIONAL — useful when the EXACT phrasing matters. Lead with the "
            "    speaker's name or a brief speaker tag ('the guest', 'the host'). "
            "    NO 'BREAKING' / '🚨 JUST IN' tabloid voice unless the persona's "
            "    own target-medium samples already use that shape verbatim. NO "
            "    first-person. NO claim of involvement.\n"
            "\n"
            "  SHAPE 2 — PIVOT (when CLIP CARD has no named speaker, or for "
            "topical-claim posts; 30–180 chars; no first-person).\n"
            "    Name the specific claim or stance the clip implies. The framing "
            "    must STAND ALONE — a stranger reading just the framing knows "
            "    what claim they're about to hear. Example shapes: 'the data "
            "    constraint was always going to be temporary'; 'allies decoupling "
            "    from US dependency is supply chain diversification at the "
            "    nation-state level'. NO compression-pivot LLM-tells like "
            "    'X is just Y' or 'free tier gets X; $200/mo gets... the same X'.\n"
            "\n"
            "  SHAPE 3 — MICRO_REACTION (5–40 chars; no first-person; lowercase fine).\n"
            "    A 1–6 word reaction that depends on the clip to mean anything: "
            "    'called it', 'alignment failure', 'lol of course', 'finally'. "
            "    Use ONLY if the persona's target-medium samples include posts "
            "    this short, AND the persona's archetype is shitposter / "
            "    generalist / anon / commentator. NOT for analyst / journalist / "
            "    principal / academic. If conditions don't hold, FALL BACK to PIVOT.\n"
            "\n"
            "OUTPUT FORMAT — read carefully. Your response begins immediately with one of:\n"
            "  SHAPE: <ATTRIBUTED_LEDE|PIVOT|MICRO_REACTION>\n"
            "  DRAFT\n"
            "  <your post text>\n"
            "or:\n"
            "  PASS\n"
            "  <single sentence why even a basic framing wouldn't help>\n"
            "\n"
            "NO PREAMBLE. Do NOT write 'Looking at this honestly', 'Thinking through "
            "this carefully', 'Let me consider', or any other scratchpad before the "
            "SHAPE/PASS line. The first token of your output must be SHAPE or PASS.\n"
            "\n"
            "FINAL REMINDER: when the CLIP CARD names a speaker, ATTRIBUTED_LEDE is "
            "the strongest move — it matches how real Tech-Twitter accounts share "
            "podcast pulls. PIVOT is the fallback when no name is available. "
            "Citation requirements belong to `companion_take`, not clip_share."
        ),
        must_contain_rules=(
            "CLIP-SHARE-SPECIFIC RULES (apply to every shape):\n"
            "  - The persona is a CONSUMER of this clip. NEVER claim to have hosted,\n"
            "    interviewed, attended, recorded, or otherwise made the clip. Banned\n"
            "    phrases: 'we discussed', 'I had X on', 'on the pod with', 'I asked\n"
            "    X', 'in this episode we', 'we got into', 'we talked about', 'we\n"
            "    spoke to'. These are creator-side framings — the persona is not\n"
            "    the creator.\n"
            "  - NO embodied first-person claims of any kind: 'I went', 'I built',\n"
            "    'I saw IRL', 'I tried this', 'this happened to me'. The persona\n"
            "    is reacting to audio they listened to, nothing more.\n"
            "  - DO NOT use 'worth a listen', 'worth your time', 'the part worth X',\n"
            "    'this part stood out', 'must-listen' or any recommender phrase.\n"
            "  - DO NOT paste the episode URL into the body.\n"
            "  - DO NOT post a chapter timestamp list. Only show hosts post those.\n"
            "  - QUOTING — when the CLIP CARD provides a named speaker:\n"
            "      • A short verbatim quote (≤12 words, in '\"\"' marks, attributed\n"
            "        to the speaker by name) is ALLOWED in ATTRIBUTED_LEDE.\n"
            "      • PIVOT and MICRO_REACTION shapes still use NO quotes.\n"
            "      • The quote must add information the framing alone doesn't —\n"
            "        either an exact figure, an exact phrase that's the punchline,\n"
            "        or a verbatim claim a stranger couldn't paraphrase.\n"
            "      • Auto-fail: '[quote]' followed by a vague reaction (\"called it\",\n"
            "        \"this\", \"huh\", \"wow\") — strip the quote and use a different shape.\n"
            "  - SHAPE-SPECIFIC RULES:\n"
            "    * ATTRIBUTED_LEDE: 60–220 chars. No first-person. Third-person\n"
            "      attribution: '<speaker name> says/argues/explains/traces/maps...'.\n"
            "      The speaker is the one in the CLIP CARD. At most ONE ≤12-word\n"
            "      verbatim quote, optional.\n"
            "    * PIVOT: ≤180 chars. No first-person. No quotes. No recap. Avoid\n"
            "      compression-pivot LLM-tells (\"X is just Y\", \"X is the Z, not W\",\n"
            "      \"X — depends entirely on Y\") — these are the Frame-C zinger\n"
            "      shape that's been over-fitted to.\n"
            "    * MICRO_REACTION: ≤40 chars. No first-person. No setup. Fragments\n"
            "      fine. ARCHETYPE GATE: shitposter / generalist / anon / commentator,\n"
            "      and target-medium samples include posts ≤40 chars.\n"
            "  - DO NOT close on a shrug aphorism ('we'll see', 'classic', 'shocker',\n"
            "    'go figure') in any shape.\n"
            "  - PASS DISCIPLINE: the only valid PASS reason is 'even a basic\n"
            "    attribution or claim-naming wouldn't add anything beyond the clip\n"
            "    itself'. Lack of cited facts is NEVER a valid PASS reason — the\n"
            "    clip is the citation."
        ),
        # No allow_multi_clause / allow_epistemic_first_person — those gates
        # were tied to the (now-removed) COMPANION_TAKE shape. Long-form
        # essay-with-citations Frame-B commentary belongs to the dedicated
        # `companion_take` genre instead.
        produces_media="clip_attached",
    ),

    # REMOVED 2026-05-11: article_share + tweet_screenshot were originally
    # added as standalone genres competing with take/reaction/news_share for
    # the post-draft slot. Wrong architecture — the screenshot is NOT a
    # genre, it's how Frame-B (and tweet-triggered) posts are RENDERED.
    # See world_context/engagement/decisions.py → universal trigger-media
    # attachment runs AFTER any genre's draft fires, attaching a screenshot
    # of the trigger when (a) trigger is article and post is Frame-B, OR
    # (b) trigger is a Twitter item (any frame).
    #
    # Kept below in comment form so anyone reading this understands the
    # original (rejected) design + the corrected one. The Genre dataclasses
    # are deleted.
    # ── companion_take ────────────────────────────────────────────────────────
    # The Frame-B-link / Frame-B-QT analog of clip_share's COMPANION_TAKE shape.
    # When a persona QTs a Twitter card or links a long-form article, real
    # accounts like DKThomp, signulll write 200–500 char structural takes that
    # use the linked artifact as evidence. The audience sees the link card or
    # quoted tweet attached; the persona's post is the COMMENTARY layer above
    # it. Different from `take`: take is a free-floating opinion (Frame C);
    # companion_take is anchored to a quoted/linked artifact (Frame B). Different
    # from `amplify_source`: amplify_source pulls a verbatim quote and adds a
    # 1-12 word reaction; companion_take is a multi-clause argument that may
    # include AT MOST one short verbatim quote, and only when the exact
    # phrasing matters.
    Genre(
        id="companion_take",
        label="Companion Take (long-form Frame-B commentary)",
        classifier_description=(
            "A multi-clause take attached to a Frame-B card (Twitter QT, news article, "
            "Substack essay, podcast episode link). 180–500 chars. The persona uses the "
            "linked artifact as evidence for an argument they're making. Distinct from "
            "TAKE (which is a Frame-C standalone opinion) and AMPLIFY_SOURCE (which is "
            "a verbatim-quote pull + 1-12 word reaction). Modeled on accounts like "
            "DKThomp, signulll, and similar tech/policy commentators who attach "
            "structural arguments to QTs."
        ),
        length_band=(180, 500),
        bar="high",
        bar_description=(
            "Pass ONLY if the three friction gates ALL fire AND: (a) the persona's "
            "target-medium samples show they post Frame-B commentaries ≥300 chars, "
            "(b) the FACT POOL or CLUSTER CONTEXT supplies ≥2 specific facts/dates/"
            "named entities that this take cites VERBATIM, and (c) the take makes "
            "sense WITHOUT the linked artifact — the link is corroboration, not "
            "antecedent. FAIL if it reads like review prose about the linked piece. "
            "FAIL if the only first-person used is embodied ('I went / I built'). "
            "PASS is the strong default — most QTs are short reactions or pivots; "
            "companion takes are rare and high-effort."
        ),
        generation_directive=(
            "GENRE: COMPANION TAKE. The audience sees the linked artifact (QT card, "
            "link card, embedded tweet) above your post. Your post is a structural "
            "argument that USES the linked piece as evidence. Lead with your stance, "
            "not with the linked piece's headline. Multi-clause is expected and "
            "allowed — this genre is the place for the longer attached commentary "
            "that single-tweet TAKE would compress out.\n"
            "\n"
            "EPISTEMIC first-person is REQUIRED for the take voice — 'I think', "
            "'I keep noticing', 'I'd argue', 'I previously argued [in stance memory]', "
            "'I now think'. EMBODIED first-person is FORBIDDEN — 'I went', 'I built', "
            "'I shipped', 'I met', 'I felt', 'I saw IRL', 'I'm 22 and...'. Agents do "
            "not have lived experience.\n"
            "\n"
            "Cite ≥2 specific facts/dates/named entities from the FACT POOL or "
            "CLUSTER CONTEXT, verbatim. If the bundle has nothing concrete on this "
            "topic, PASS — companion takes without sourced material are LLM essay-prose."
        ),
        must_contain_rules=(
            "COMPANION-TAKE-SPECIFIC RULES:\n"
            "  - REQUIRED: ≥2 specific facts/dates/named entities cited VERBATIM from\n"
            "    the FACT POOL or CLUSTER CONTEXT. If you can't, PASS.\n"
            "  - REQUIRED: epistemic first-person somewhere ('I think', 'I keep\n"
            "    noticing', 'I argued', 'I'd bet', 'I now think', 'I'd guess'). This\n"
            "    grounds the post as the persona's commentary, not impersonal essay.\n"
            "  - FORBIDDEN: embodied first-person ('I went / I built / I shipped /\n"
            "    I met / I felt / I saw IRL'). Agents do not have lived experience.\n"
            "  - Frame B only: do NOT paste the URL into the draft text. The card\n"
            "    renders automatically.\n"
            "  - Multi-clause structure expected (180–500 chars). Single-clause\n"
            "    output here means you should have picked TAKE or REACTION instead.\n"
            "  - QUOTING IS OPTIONAL AND HIGH-BAR. Default is no quote from the\n"
            "    linked piece. AT MOST one short verbatim quote (≤12 words, in '\"\"'\n"
            "    marks) is allowed IF the EXACT phrasing matters AND your take adds\n"
            "    something the quote does not (a counter-fact, a structural\n"
            "    argument, a stake from stance memory). These patterns auto-fail:\n"
            "      • '[quote]' followed by a vague reaction or decoding gloss\n"
            "      • '[quote] — the X is Y' / '[quote] — the real X is Y'\n"
            "      • '[quote] — the whole pitch in N words' / 'two words that ...'\n"
            "      • a quote pulled just to demonstrate you read the source\n"
            "  - DO NOT use 'worth a read' / 'worth watching' / '[Author] on why X' /\n"
            "    'the lesson here is' / 'the takeaway is'.\n"
            "  - DO NOT close on a shrug aphorism ('we'll see', 'classic', 'shocker',\n"
            "    'go figure', 'nothing new under the sun').\n"
            "  - DO NOT lead with the linked piece's headline-paraphrase. Lead with\n"
            "    your stance."
        ),
        allow_multi_clause=True,
        allow_epistemic_first_person=True,
    ),

    # ── Experience family (2026-05-11 realism overhaul) ─────────────────────
    # Real Twitter is ~27% personal-experience posts (n=150 sample from the
    # 2026-04-30 timelines corpus). The previous architecture gated ALL
    # embodied first-person as fabrication; the result was ~0% experience
    # posts in our simulator runs. These genres reopen the register by
    # routing through a different grounding mechanism: instead of stance
    # memory (citable prior writing) as the anchor, they use the persona's
    # life-world (documented occupation, recurring scenes, household
    # anchors) — and they generate ONLY incidents that draw from that
    # life-world. A fabricated incident inside a documented scene is honest
    # texture; an incident outside the documented scenes (the persona's
    # imaginary trip to Tokyo, when no travel signal exists) is still
    # fabrication and is killed by the life-world coherence audit.
    #
    # Critically: these genres are EXEMPT from being load-bearing in any
    # argument. The friction layer for them refuses to let an experience
    # be used as anecdote-as-evidence for a take. "I switched my clinic"
    # used to win a take stays banned. "the bagel guy gave me a discount
    # today" stands alone as texture and is allowed.

    Genre(
        id="mundane_observation",
        label="Mundane Observation",
        classifier_description=(
            "A short life-moment fragment from the persona's own day. Real "
            "Twitter examples: 'the line at trader joes today', 'so tired', "
            "'my coffee is cold and i am not making more', 'the new espresso "
            "place near my office still doesn't take apple pay'. NOT a take, "
            "NOT a reaction-to-stream-item — it's an ambient slice of the "
            "poster's life. Frame-C, standalone."
        ),
        length_band=(10, 140),
        bar="low",
        bar_description=(
            "Pass if (a) the observation draws on a scene present in the "
            "persona's life-world (recurring scenes / household anchors), "
            "and (b) the post stands alone as texture — no analytic claim is "
            "loaded onto it. FAIL if the post invents a scene outside the "
            "documented life-world ('I was at SXSW today' when the persona "
            "has no conference-going signal), or if it smuggles an argument "
            "in ('the line at TJ's proves consumer inflation is over')."
        ),
        generation_directive=(
            "GENRE: MUNDANE OBSERVATION. ONE life-moment fragment from your "
            "day. Look at the LIFE-WORLD section above and pick ONE scene "
            "or anchor that the moment plausibly occupies (coffee shop / "
            "commute / household / gym / pet / kid / standup / code "
            "review). Then write the observation IN that scene — short, "
            "deadpan, no setup. Lowercase, fragments, half-thoughts are "
            "fine. The post is TEXTURE, not argument. If your line "
            "leans on a take or pivots to a claim, you're writing the "
            "wrong genre — PASS or rewrite."
        ),
        must_contain_rules=(
            "MUNDANE-OBSERVATION-SPECIFIC RULES:\n"
            "  - REQUIRED: the moment plausibly belongs to ONE scene in the\n"
            "    LIFE-WORLD section. If the life-world is empty or marks\n"
            "    life_signal_density=low, PASS — this genre is not honest\n"
            "    for personas without life-world signal.\n"
            "  - Length ceiling: ~120 chars. Most are 30-80.\n"
            "  - DO NOT pivot to a take ('the line at X is why Y matters').\n"
            "    Drop the pivot or PASS.\n"
            "  - DO NOT invent specific named businesses, employers, or\n"
            "    locations not present in the life-world. Use shapes ('the\n"
            "    place near my office', 'the bakery on the corner').\n"
            "  - First-person embodied 'I'/'my'/'we' is ALLOWED here — this\n"
            "    is the entire point of the genre. The BIFURCATED FIRST-\n"
            "    PERSON RULE is relaxed for experience genres."
        ),
        is_experience=True,
        ambient_eligible=True,
    ),

    Genre(
        id="lived_anecdote",
        label="Lived Anecdote",
        classifier_description=(
            "A 1-3 sentence story of a small incident from the persona's "
            "day. Real Twitter examples: 'kid asked me why the sky is blue "
            "and i panicked', 'guy at the gym this morning was deadlifting "
            "in crocs, respect', 'standup ran 90 min today because someone "
            "discovered jira can do dependencies'. NOT a take with anecdote "
            "as evidence — the anecdote IS the post."
        ),
        length_band=(40, 280),
        bar="medium",
        bar_description=(
            "Pass if (a) the incident is a plausible draw from a recurring "
            "scene in the LIFE-WORLD section, (b) the post lands as texture "
            "(funny, frustrated, ordinary), not as evidence in a larger "
            "argument, and (c) the persona's target-medium samples show "
            "they post personal anecdotes (check life_signal_density — "
            "low-density personas PASS here). FAIL if the incident is "
            "outside the documented scenes, or if it's an anecdote "
            "smuggled in to validate a take."
        ),
        generation_directive=(
            "GENRE: LIVED ANECDOTE. Pick ONE recurring scene from the "
            "LIFE-WORLD section. Construct a SMALL incident inside that "
            "scene (1-3 sentences). The incident must be the kind of thing "
            "that genuinely happens in that scene — mundane, specific, "
            "occasionally funny. Do NOT use the incident as evidence in an "
            "argument; if your draft ends with 'which is why X', strip the "
            "'which is why' clause or PASS. The anecdote IS the post.\n"
            "\n"
            "Rules of construction:\n"
            "  - Stay inside the documented scene's bounds. If the LIFE-\n"
            "    WORLD has 'code review at 2pm', a code-review incident is\n"
            "    in-bounds; a sudden 'I was on a yacht in Croatia' is out-\n"
            "    of-bounds (life-world doesn't put them there).\n"
            "  - Specific texture beats abstract framing. 'the PM kept\n"
            "    calling refactor \"productive procrastination\"' beats\n"
            "    'standups are weird sometimes'.\n"
            "  - Do not name a specific real employer/school. The life-\n"
            "    world deliberately uses shapes; preserve them."
        ),
        must_contain_rules=(
            "LIVED-ANECDOTE-SPECIFIC RULES:\n"
            "  - REQUIRED: incident draws from ONE scene in the LIFE-WORLD\n"
            "    section. If life-world is empty or life_signal_density=low,\n"
            "    PASS.\n"
            "  - REQUIRED: stands alone as texture. No 'which is why',\n"
            "    'this is what X gets wrong', 'we keep ignoring this'\n"
            "    pivots to argument.\n"
            "  - FORBIDDEN: naming a real specific employer/school/company\n"
            "    NOT present in the life-world as a shape. Use the shape\n"
            "    instead ('a mid-sized fintech', 'a top-5 CS lab').\n"
            "  - FORBIDDEN: load-bearing incidents — 'we shipped X and\n"
            "    learned Y' as setup for a take. Strip the take or PASS.\n"
            "  - First-person embodied 'I/we/my' is ALLOWED — the genre\n"
            "    requires it. BIFURCATED FIRST-PERSON RULE is relaxed for\n"
            "    experience genres."
        ),
        is_experience=True,
        ambient_eligible=True,
    ),

    Genre(
        id="personal_reaction",
        label="Personal Reaction (life-flavored take)",
        classifier_description=(
            "A reaction to a stream item that's flavored by the persona's "
            "documented life-world — 'as someone who [documented occupation], "
            "this paper's claim that [X] feels [Y]'. The life-world flavor "
            "is the WHY-IT-LANDS register; the analytic content is still "
            "an honest reaction. Distinct from TAKE (impersonal stance) and "
            "from LIVED_ANECDOTE (pure texture, no argument)."
        ),
        length_band=(40, 240),
        bar="medium",
        bar_description=(
            "Pass if (a) the occupation/scene reference is grounded in the "
            "documented LIFE-WORLD (not invented), (b) the reaction itself "
            "is a real epistemic stance the persona could honestly hold, "
            "and (c) the life-world reference does no load-bearing work in "
            "the argument — it's flavor, not evidence. FAIL if the post "
            "leans on a fabricated incident ('I tried this last quarter') "
            "to win the argument; that's the failure mode that stays "
            "banned. The reference must be 'as someone who [scene]', not "
            "'last week I [event]'."
        ),
        generation_directive=(
            "GENRE: PERSONAL REACTION. Frame: 'as someone who [documented "
            "occupation/scene from LIFE-WORLD], this [item] is [reaction]'. "
            "The life-world hook is REGISTER, not evidence — it tells the "
            "reader where the take comes from, it doesn't WIN the take. "
            "Construct rules:\n"
            "  - The occupation/scene reference must appear VERBATIM in\n"
            "    the LIFE-WORLD section (paraphrase fine, but the scene\n"
            "    or anchor it names must be there).\n"
            "  - The take itself follows ordinary TAKE rules — epistemic\n"
            "    first-person OK, but no fabricated INCIDENTS as evidence.\n"
            "    'as someone who PMs a B2B saas, this rollout cadence\n"
            "    sounds bad' is fine. 'last quarter we shipped X and it\n"
            "    broke Y' is not.\n"
            "  - If your life-world hook is invented or your evidence is\n"
            "    a fabricated incident, PASS."
        ),
        must_contain_rules=(
            "PERSONAL-REACTION-SPECIFIC RULES:\n"
            "  - REQUIRED: explicit 'as someone who [X]' or equivalent\n"
            "    hook drawing on the LIFE-WORLD section.\n"
            "  - The hook is FLAVOR — it cannot be the load-bearing\n"
            "    evidence for the take. If the take collapses without the\n"
            "    hook (e.g. 'last quarter we tried X and it failed' is\n"
            "    the entire argument), PASS.\n"
            "  - FORBIDDEN: 'I built / shipped / launched / tried' +\n"
            "    specific incident not present in the life-world's\n"
            "    recurring scenes.\n"
            "  - Length 40-240 chars. Most are 80-160."
        ),
        is_experience=True,
        allow_epistemic_first_person=True,
    ),

    Genre(
        id="witnessed_thing",
        label="Witnessed Thing",
        classifier_description=(
            "Third-person life observation — 'saw a guy on the subway today "
            "reading [thing]', 'the guy in front of me at security took six "
            "trays', 'someone in line at the coffee shop just paid in dimes'. "
            "Persona is reporting something they observed in a recurring "
            "public-space scene from the LIFE-WORLD. Frame-C."
        ),
        length_band=(30, 200),
        bar="low",
        bar_description=(
            "Pass if (a) the persona's LIFE-WORLD documents a public-space "
            "scene (commute / coffee shop / gym / store / airport / "
            "transit) where this could plausibly occur, and (b) the post "
            "lands as a vignette — specific, deadpan, no moralizing. FAIL "
            "if no public-space scene exists in the life-world, or if the "
            "vignette pivots to a take about society."
        ),
        generation_directive=(
            "GENRE: WITNESSED THING. Construct a small third-person "
            "observation in a public-space scene from the LIFE-WORLD "
            "section. Specific, deadpan, no commentary. Most are 60-140 "
            "chars. Examples (real Twitter shape): 'guy on the L train "
            "this morning had three iPads stacked'. Do NOT add a "
            "'which says something about X' coda — that's a take dressed "
            "as observation. The witnessing IS the post."
        ),
        must_contain_rules=(
            "WITNESSED-THING-SPECIFIC RULES:\n"
            "  - REQUIRED: a public-space scene (commute / store / gym /\n"
            "    cafe / transit) present in the LIFE-WORLD section. If\n"
            "    none documented, PASS.\n"
            "  - FORBIDDEN: moralizing coda ('which is why', 'this is what\n"
            "    X looks like', 'imagine being'). Strip or PASS.\n"
            "  - DO NOT use the witnessing as evidence in an argument.\n"
            "  - Third-person 'a guy / someone / the person in front of\n"
            "    me' is the dominant register; persona presence is\n"
            "    implicit, not centered."
        ),
        is_experience=True,
        ambient_eligible=True,
    ),

    Genre(
        id="career_moment",
        label="Career Moment",
        classifier_description=(
            "Work-context first-person texture from the persona's "
            "documented occupation. Examples: 'standup ran 90 minutes "
            "today', 'code review caught a regression that's been in main "
            "for six weeks', 'spent the morning explaining a graph to a "
            "VP who only reads bullets'. Concrete, ordinary, specific to "
            "the occupation in the LIFE-WORLD section. Distinct from "
            "PERSONAL_REACTION which uses occupation as flavor for a take."
        ),
        length_band=(30, 220),
        bar="medium",
        bar_description=(
            "Pass if (a) the LIFE-WORLD documents an occupation that "
            "would plausibly contain this moment, (b) the moment is "
            "texture (no take payload), and (c) no real employer / "
            "client / coworker is named. FAIL on builder-flex shape ('I "
            "just shipped X and it does Y') unless the persona is "
            "explicitly an indie hacker in their life-world."
        ),
        generation_directive=(
            "GENRE: CAREER MOMENT. Look at the LIFE-WORLD occupation + "
            "recurring scenes. Construct ONE small work-context moment "
            "consistent with that occupation. Texture not flex. Specific "
            "not abstract. Examples:\n"
            "  - 'standup ran 90 min today because someone discovered\n"
            "    jira can do dependencies'\n"
            "  - 'code review caught a regression that's been in main\n"
            "    since february'\n"
            "  - 'spent the morning teaching a VP what \"P50\" means'\n"
            "DO NOT name a real employer or coworker. DO NOT use this\n"
            "post to validate a take ('shipping is broken at every\n"
            "company I've been at'). The moment stands alone."
        ),
        must_contain_rules=(
            "CAREER-MOMENT-SPECIFIC RULES:\n"
            "  - REQUIRED: the LIFE-WORLD has an occupation. If\n"
            "    occupation is marked 'unclear' or life_signal_density=\n"
            "    low, PASS.\n"
            "  - FORBIDDEN: named employer / named coworker. Use shapes.\n"
            "  - FORBIDDEN: builder-flex 'I just shipped X' unless the\n"
            "    life-world explicitly says the persona is an indie /\n"
            "    solo founder. Big-co PMs do not post like indie hackers.\n"
            "  - First-person embodied ALLOWED — this is the entire\n"
            "    point of the genre. No load-bearing arguments."
        ),
        is_experience=True,
        ambient_eligible=True,
    ),

    Genre(
        id="household_log",
        label="Household Log",
        classifier_description=(
            "Posts about home life — kids, pets, partner, apartment, "
            "dinner, household tasks. 'kid asked me why X today', 'cat "
            "discovered the houseplant', 'dishwasher died on the worst "
            "possible day'. Requires explicit household anchor in the "
            "LIFE-WORLD section."
        ),
        length_band=(20, 200),
        bar="low",
        bar_description=(
            "Pass if the LIFE-WORLD section documents the household "
            "anchor being referenced (kids / pet / partner / apartment). "
            "FAIL if no household signal exists — a persona without "
            "documented family/pet/home anchors does not get to post "
            "about their fabricated cat. Texture only; no take payload."
        ),
        generation_directive=(
            "GENRE: HOUSEHOLD LOG. Look at the LIFE-WORLD household "
            "anchors. Construct ONE small post drawing on that anchor. "
            "Specific texture, not parenting-philosophy. Real shapes: "
            "'kid asked me why the sky is blue and i panicked', "
            "'apartment heater hasn't worked in 3 days, building thinks "
            "this is normal', 'cat keeps walking on the keyboard during "
            "standup'. If the household anchor isn't there or is thin, "
            "PASS."
        ),
        must_contain_rules=(
            "HOUSEHOLD-LOG-SPECIFIC RULES:\n"
            "  - REQUIRED: explicit household anchor in the LIFE-WORLD\n"
            "    section (kid / pet / partner / apartment / regular\n"
            "    cooking / building). If absent, PASS.\n"
            "  - FORBIDDEN: parenting-philosophy / pet-wisdom coda.\n"
            "    Texture only.\n"
            "  - First-person embodied ALLOWED. Length 20-200 chars."
        ),
        is_experience=True,
        ambient_eligible=True,
    ),

    Genre(
        id="vibe_log",
        label="Vibe Log",
        classifier_description=(
            "An emotional/mood post with no specific event — 'today is "
            "one of those days', 'i'm so tired', 'every monday I "
            "consider what it would be like to be a person with a "
            "schedule', 'feeling normal amounts of dread about this "
            "week'. Pure register. Most personas post these occasionally."
        ),
        length_band=(10, 100),
        bar="low",
        bar_description=(
            "Pass if (a) the mood is plausibly something this persona "
            "would post (check target-medium samples for any emotional "
            "register at all — analyst personas rarely post these), and "
            "(b) the post is short and tonal. FAIL if the post drags in "
            "a take or pivots to argument."
        ),
        generation_directive=(
            "GENRE: VIBE LOG. ONE short tonal/emotional post. No "
            "incident, no setup. 10-80 chars. Examples: 'today is one "
            "of those days', 'i'm tired', 'every monday I consider "
            "what it would be like to be a person who likes mondays'. "
            "If your post explains WHY you feel this way with a take, "
            "you're writing the wrong genre — PASS or strip the why."
        ),
        must_contain_rules=(
            "VIBE-LOG-SPECIFIC RULES:\n"
            "  - Length ceiling: ~80 chars. Most are 15-50.\n"
            "  - FORBIDDEN: 'because' clauses pivoting to take.\n"
            "  - FORBIDDEN: this genre for analyst / journalist /\n"
            "    principal / brand archetypes — emotional registers are\n"
            "    shitposter / generalist / civilian / anon territory.\n"
            "  - First-person embodied OK. Lowercase, fragments fine."
        ),
        is_experience=True,
        ambient_eligible=True,
    ),
)

GENRES: dict[str, Genre] = {g.id: g for g in _GENRES}
GENRE_IDS: tuple[str, ...] = tuple(GENRES.keys())

# Experience-family ids — used by friction.py to pick the EXPERIENCE branch of
# the BIFURCATED FIRST-PERSON RULE and by decisions.py to inject the persona's
# life-world block instead of stance memory.
EXPERIENCE_GENRE_IDS: frozenset[str] = frozenset(g.id for g in _GENRES if g.is_experience)
AMBIENT_GENRE_IDS: frozenset[str] = frozenset(g.id for g in _GENRES if g.ambient_eligible)
# When a timeline-cloud is present (the persona's recent feed), the ambient
# pool widens to include short analytic genres whose TOPIC the cloud can
# legitimately supply. Embodied first-person is still life-world-gated; the
# cloud only licenses topic + register, not invented incidents.
AMBIENT_WITH_CLOUD_GENRE_IDS: frozenset[str] = AMBIENT_GENRE_IDS | frozenset({
    "take",              # short take whose topic was bouncing around the cloud
    "sincere_question",  # question matching the network's recent register
    "reaction",          # vibe-match to feed energy
})


def is_experience_genre(genre_id: str | None) -> bool:
    """True iff this genre routes through the experience-family branch."""
    return bool(genre_id) and genre_id in EXPERIENCE_GENRE_IDS


def is_ambient_eligible(genre_id: str | None) -> bool:
    """True iff this genre may fire without a stream-item trigger.

    NOTE: this is the LIFE-WORLD-only ambient pool. With a timeline-cloud
    present, callers should consult AMBIENT_WITH_CLOUD_GENRE_IDS instead.
    """
    return bool(genre_id) and genre_id in AMBIENT_GENRE_IDS


def render_genre_catalog_for_classifier() -> str:
    """The catalog block injected into the classifier prompt."""
    parts = []
    for g in _GENRES:
        parts.append(f"- {g.id}: {g.classifier_description}")
    return "\n".join(parts)


# ── Classifier ────────────────────────────────────────────────────────────────

CLASSIFIER_PROMPT = """Classify the following Twitter post into ONE of these genres.

GENRES:
{catalog}

POST:
{body}

Respond with JSON only: {{"genre": "<genre_id>", "confidence": "high"|"medium"|"low", "why": "<one short phrase>"}}
"""


_HEURISTIC_THREAD_RE = re.compile(
    r"(?:^|\s)(?:\b\d+/\d+\b|\b1/\b|🧵|a thread:|here'?s a thread)",
    re.IGNORECASE,
)
_HEURISTIC_RT_RE = re.compile(r"^\s*RT\s+@", re.IGNORECASE)
_HEURISTIC_REPLY_AT_RE = re.compile(r"^\s*@\w{1,30}\b")
_HEURISTIC_URL_RE = re.compile(r"https?://\S+")
# Quote-pull pattern: starts with or contains a quoted phrase (10-200 chars)
# followed/preceded by short editorial framing — the canonical amplify_source
# shape. Catches both "QUOTE" + comment and comment + "QUOTE" arrangements.
_HEURISTIC_QUOTED_PHRASE_RE = re.compile(r'["“]([^"“”\n]{10,200})["”]')
_HEURISTIC_CHART_HINT_RE = re.compile(
    r"\b(?:chart|graph|plot|y-?axis|x-?axis|annualized|YoY|MoM|"
    r"correlation|trendline|histogram|fig\.|figure \d+|"
    r"percentile|inflation|index|moving average|\d+%|\$\d+[BMK])\b",
    re.IGNORECASE,
)


def heuristic_classify_item(body: str, metrics: dict | None = None,
                            *, platform: str | None = None) -> str:
    """Classify a corpus item into one of the simulator's genre ids using
    heuristics over body text + media metadata. NO LLM call.

    Returns a simulator genre id (from GENRES) OR one of these auxiliary
    labels which aren't simulator genres themselves but are useful for
    voice retrieval / fallback chains:
      - "rt_share"        — retweet (not a simulator genre; voice signal
                             for amplify_source / news_share)
      - "reply_short" / "reply_medium" / "reply_long"
                          — for reply submode voice anchoring

    The classifier is platform-aware in a coarse way: HN comments + Substack
    essays + Mastodon posts all classify into the same simulator-genre
    bucket as Twitter, so a persona's HN article-comment provides voice
    signal for their Twitter amplify_source. The shape of the classification
    is what matters, not the platform of origin.
    """
    body = (body or "").strip()
    if not body:
        return "unknown"
    m = metrics or {}

    # RT detection — voice signal but not a simulator genre per se
    if m.get("isRetweet") or _HEURISTIC_RT_RE.match(body):
        return "rt_share"

    # Reply detection — bucketed by length for submode anchoring
    is_reply = (m.get("isReply") or _HEURISTIC_REPLY_AT_RE.match(body))
    if is_reply:
        if len(body) <= 50:
            return "reply_short"
        if len(body) <= 200:
            return "reply_medium"
        return "reply_long"

    # Media-bearing posts dominate the classification when present
    media = m.get("media_attachments") or []
    has_video = any(
        (mm.get("kind") == "video" or (mm.get("type") or "").startswith("video"))
        for mm in media if isinstance(mm, dict)
    )
    has_photo = (not has_video) and any(
        (mm.get("kind") == "photo" or (mm.get("type") or "") == "photo")
        for mm in media if isinstance(mm, dict)
    )
    if has_video:
        return "clip_share"
    if has_photo:
        # Chart vs meme/image distinction
        if _HEURISTIC_CHART_HINT_RE.search(body):
            return "chart_post"
        # Short body + photo = likely meme; longer body = image_post-shape
        if len(body) <= 120:
            return "meme_post"
        return "image_post"

    # URL-bearing posts: amplify_source vs news_share vs companion_take
    has_url = bool(_HEURISTIC_URL_RE.search(body))
    has_quoted_phrase = bool(_HEURISTIC_QUOTED_PHRASE_RE.search(body))
    if has_url:
        if has_quoted_phrase:
            return "amplify_source"
        # Short framing + link → news_share (the modal real-Twitter shape)
        if len(body) <= 120:
            return "news_share"
        # Longer commentary + link → companion_take
        return "companion_take"

    # Thread markers (no URL)
    if _HEURISTIC_THREAD_RE.search(body):
        return "thread"

    # Length tiers for text-only posts
    if len(body) <= 60:
        return "reaction"
    if has_quoted_phrase and len(body) <= 180:
        return "amplify_source"   # rare — quote pull without URL (still amplify shape)
    if len(body) >= 200:
        return "take"
    # Default catchall
    return "reaction" if "?" not in body else "sincere_question"


def classify_post(body: str, *, model: str = "claude-haiku-4-5-20251001") -> dict:
    """Single-call classification of a post body into a genre id.

    Returns {"genre": <id>, "confidence": ..., "why": ...} or {"genre": "take",
    "confidence": "low", "why": "fallback"} on parse error / empty body.
    """
    if not body or len(body.strip()) < 5:
        return {"genre": "take", "confidence": "low", "why": "empty body"}
    import os
    if os.environ.get("USE_BERT_CLASSIFIERS") == "1":
        try:
            from ..engagement import bert_classifiers
            return bert_classifiers.predict_genre(body)
        except Exception:
            pass  # fall through to LLM
    from .. import config
    config.load_env()
    cfg = config.settings()

    prompt = CLASSIFIER_PROMPT.format(
        catalog=render_genre_catalog_for_classifier(),
        body=body[:1000],
    )

    text = ""
    try:
        if model.startswith("deepseek"):
            from openai import OpenAI
            client = OpenAI(api_key=cfg.deepseek_api_key, base_url="https://api.deepseek.com/v1")
            resp = client.chat.completions.create(
                model=model, max_tokens=200,
                messages=[{"role": "user", "content": prompt}],
            )
            text = resp.choices[0].message.content or ""
        elif model.startswith("gemini") or not _anthropic_api_key():
            if not cfg.gemini_api_key:
                return {"genre": "take", "confidence": "low", "why": "no api key"}
            gmodel = model if model.startswith("gemini") else "gemini-2.5-flash"
            import httpx
            gen_cfg = {"maxOutputTokens": 300, "temperature": 0.1}
            if "flash" in gmodel:
                gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}
            r = httpx.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{gmodel}:generateContent?key={cfg.gemini_api_key}",
                json={"contents": [{"parts": [{"text": prompt}]}], "generationConfig": gen_cfg},
                timeout=20,
            )
            r.raise_for_status()
            data = r.json()
            cands = data.get("candidates", [])
            if cands and cands[0].get("content", {}).get("parts"):
                text = cands[0]["content"]["parts"][0].get("text", "")
        else:
            from ..anthropic_client import get_client, resolve_model
            try:
                client = get_client()
            except Exception as e:
                return {"genre": "take", "confidence": "low", "why": f"no client: {e!r}"}
            resp = client.messages.create(
                model=resolve_model(model), max_tokens=200,
                messages=[{"role": "user", "content": prompt}],
            )
            text = resp.content[0].text
    except Exception as e:
        return {"genre": "take", "confidence": "low", "why": f"classifier error: {e!r}"}

    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return {"genre": "take", "confidence": "low", "why": "no json"}
    try:
        data = json.loads(m.group(0))
        gid = data.get("genre", "take")
        if gid not in GENRES:
            gid = "take"
        return {
            "genre": gid,
            "confidence": data.get("confidence", "medium"),
            "why": data.get("why", ""),
        }
    except Exception as e:
        return {"genre": "take", "confidence": "low", "why": f"parse err: {e!r}"}


def _anthropic_api_key() -> str | None:
    if os.environ.get("ANTHROPIC_API_KEY"):
        return os.environ["ANTHROPIC_API_KEY"]
    from .. import config as _cfg
    p = _cfg.SPINSTACK_ENV
    if p.exists():
        for line in p.read_text().splitlines():
            if line.startswith("ANTHROPIC_API_KEY="):
                return line.split("=", 1)[1].strip()
    return None


# ── Per-persona genre distribution ────────────────────────────────────────────

@dataclass
class PersonaGenreDistribution:
    persona_id: str
    distribution: dict[str, float]      # {genre_id: probability}, sums to 1
    source: str                          # "empirical" | "inferred" | "default"
    n_classified: int                    # how many target-medium samples were classified


# Default platform-wide distribution if a persona has no signal whatsoever.
# Empirically derived from a small calibration on the platform_voice_corpus once
# we run the classifier — for now this is a literature-informed prior:
#   reactions and short observations are the bulk of Tech Twitter, with takes
#   meaningful but ~20%, and sincere-questions, dunks, news-shares each in the
#   single-digit range. Updated after corpus classification.
DEFAULT_PLATFORM_DISTRIBUTION: dict[str, float] = {
    # Re-balanced 2026-05-11 (life-world realism overhaul): the previous
    # distribution allocated 0% to personal-experience posts, while the
    # real-Twitter baseline (n=150 sample from 2026-04-30 timelines corpus)
    # has 26.7% personal-experience / life-moment posts. Targets:
    #   experience family (7 genres): ~27%
    #   link-share / Frame-B family:   ~42%
    #   pure-observation family:       ~31%
    # Per-archetype weights in archetypes.py compress experience for
    # principal/brand/journalist personas and amplify for civilian /
    # generalist / shitposter / anon archetypes.
    #
    # Existing observational/analytic weights compressed proportionally to
    # make room (was ~21% reaction → 15%, take 12 → 9, etc.). When the
    # persona's empirical distribution from classify_samples differs, that
    # takes precedence over this prior.
    #
    # ── Analytic / observational (~31%) ────────────────────────────────
    "reaction":            0.15,
    "take":                0.09,
    "sincere_question":    0.04,
    "shitpost":            0.03,
    "dunk":                0.02,
    "pattern_aggregation": 0.03,
    "thread":              0.01,
    "update_position":     0.01,
    "correction":          0.02,
    # ── Frame-B / link-share / quote family (~30%) ─────────────────────
    "amplify_source":      0.09,
    "news_share":          0.07,
    "appreciation":        0.04,
    "vibe_anchor":         0.05,
    "companion_take":      0.03,
    # ── Experience family (NEW — ~27%) ─────────────────────────────────
    # Archetype-level multipliers compress these to near-zero for
    # principal/brand/journalist and amplify them for civilian /
    # generalist / shitposter / anon. Persona-level life_signal_density
    # (parsed from persona.md) is a second multiplier — low-density
    # personas zero out experience genres entirely.
    "mundane_observation": 0.08,
    "lived_anecdote":      0.05,
    "personal_reaction":   0.04,
    "witnessed_thing":     0.03,
    "career_moment":       0.03,
    "household_log":       0.02,
    "vibe_log":            0.02,
    # ── Media-bearing genres (default low weights; archetype propensity
    # multipliers in archetypes.py boost them where they fit). ──
    "chart_post":          0.01,
    "meme_post":           0.03,
    "image_post":          0.0,    # disabled 2026-05-08
    "clip_share":          0.01,
    # NOTE: article_share + tweet_screenshot were initially added as standalone
    # genres (2026-05-11 morning) and removed (2026-05-11 afternoon). Wrong
    # architecture — the screenshot is NOT a genre, it's how Frame-B (and
    # tweet-triggered) posts are RENDERED. The genre system still picks
    # take/reaction/news_share/companion_take/etc. as before; AFTER the
    # friction step ships a draft, world_context/engagement/decisions.py
    # attaches a screenshot of the trigger when applicable.
}


PERSONA_GENRE_INFERENCE_PROMPT = """Below is a persona doc describing how this person
writes online. Estimate the genre distribution they'd post in on tech-twitter-2026,
choosing from this catalog:

{catalog}

PERSONA:
{persona_md}

Respond with JSON only — distribution must sum to 1.0:
{{"distribution": {{"reaction": 0.25, "take": 0.30, ...}}, "why": "<one short phrase>"}}
"""


def classify_samples(samples: Iterable[str], *,
                      model: str = "claude-haiku-4-5-20251001",
                      max_classify: int = 30) -> dict[str, int]:
    """Classify up to max_classify of a persona's target-medium samples and return
    a count-per-genre dict."""
    counts: dict[str, int] = {}
    sampled = list(samples)[:max_classify]
    for body in sampled:
        result = classify_post(body, model=model)
        gid = result.get("genre", "take")
        counts[gid] = counts.get(gid, 0) + 1
    return counts


def _normalize(counts: dict[str, int | float]) -> dict[str, float]:
    s = sum(counts.values())
    if s <= 0:
        return dict(DEFAULT_PLATFORM_DISTRIBUTION)
    out = {k: v / s for k, v in counts.items()}
    # Backfill missing genres with a small floor so any genre can still fire
    floor = 0.02
    for gid in GENRE_IDS:
        if gid not in out or out[gid] < floor:
            out[gid] = floor
    # Re-normalize
    s2 = sum(out.values())
    return {k: v / s2 for k, v in out.items()}


def derive_persona_distribution(
    *,
    persona_id: str,
    target_medium_samples: list[str],
    persona_md: str = "",
    model: str = "claude-haiku-4-5-20251001",
    min_samples_for_empirical: int = 5,
) -> PersonaGenreDistribution:
    """Derive a persona's genre distribution.

    Empirical path (preferred): if persona has ≥min_samples_for_empirical target-
    medium samples, classify them and return the normalized distribution.

    Inferred path: ask a cheap LLM to estimate the distribution from persona_md.

    Default fallback: return DEFAULT_PLATFORM_DISTRIBUTION.
    """
    if len(target_medium_samples) >= min_samples_for_empirical:
        counts = classify_samples(target_medium_samples, model=model)
        dist = _normalize(counts)
        return PersonaGenreDistribution(
            persona_id=persona_id,
            distribution=dist,
            source="empirical",
            n_classified=sum(counts.values()),
        )

    if persona_md.strip():
        # Inferred from persona doc
        from .. import config
        config.load_env()
        cfg = config.settings()
        prompt = PERSONA_GENRE_INFERENCE_PROMPT.format(
            catalog=render_genre_catalog_for_classifier(),
            persona_md=persona_md[:3000],
        )
        text = ""
        try:
            if not _anthropic_api_key() and cfg.gemini_api_key:
                gmodel = "gemini-2.5-flash"
                import httpx
                gen_cfg = {"maxOutputTokens": 500, "temperature": 0.2,
                           "thinkingConfig": {"thinkingBudget": 0}}
                r = httpx.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{gmodel}:generateContent?key={cfg.gemini_api_key}",
                    json={"contents": [{"parts": [{"text": prompt}]}], "generationConfig": gen_cfg},
                    timeout=20,
                )
                r.raise_for_status()
                cands = r.json().get("candidates", [])
                if cands and cands[0].get("content", {}).get("parts"):
                    text = cands[0]["content"]["parts"][0].get("text", "")
            elif cfg.deepseek_api_key:
                from openai import OpenAI
                client = OpenAI(api_key=cfg.deepseek_api_key, base_url="https://api.deepseek.com/v1")
                resp = client.chat.completions.create(
                    model="deepseek-chat", max_tokens=400,
                    messages=[{"role": "user", "content": prompt}],
                )
                text = resp.choices[0].message.content or ""
            m = re.search(r"\{.*\}", text, re.DOTALL)
            if m:
                data = json.loads(m.group(0))
                raw = data.get("distribution") or {}
                # Filter to known genres + normalize
                raw = {k: float(v) for k, v in raw.items() if k in GENRES}
                if raw:
                    return PersonaGenreDistribution(
                        persona_id=persona_id,
                        distribution=_normalize(raw),
                        source="inferred",
                        n_classified=0,
                    )
        except Exception:
            pass

    return PersonaGenreDistribution(
        persona_id=persona_id,
        distribution=dict(DEFAULT_PLATFORM_DISTRIBUTION),
        source="default",
        n_classified=0,
    )


# ── Genre selection per item ───────────────────────────────────────────────────

def candidate_genres_for_item(
    *,
    distribution: dict[str, float],
    item: dict,
    n: int = 2,
    tweet_role: str = "mainstream",
    has_stance_memory: bool = False,
    has_fact_pool: bool = False,
    has_cluster_context: bool = False,
    life_signal_density: str = "medium",
    is_ambient: bool = False,
    has_timeline_cloud: bool = False,
) -> list[str]:
    """Pick the top-n genres to ATTEMPT for this (persona, item) pair.

    Strategy: weight the persona's empirical/inferred distribution by simple
    item-features that strongly suggest a genre, then GATE genres that need
    specific input data (stance memory, fact pool, cluster context).

    `tweet_role` (mainstream | forum | external_social) gates Frame-B genres.
    news_share and amplify_source both place a URL/quote — on forum or
    external-social sources those don't fire.

    `life_signal_density` ("high" | "medium" | "low") gates the experience
    family. low → all experience genres dropped; medium → modest weight;
    high → experience family weights ×1.5 (this is where civilian-style
    personas with strong life-world signal get their bias toward personal
    posts vs analysis).

    `is_ambient` (True iff this is an "ambient" generation pass with no
    real stream-item trigger — see decisions.py ambient generator) forces
    candidate pool to ambient-eligible genres only. When `has_timeline_cloud`
    is also True, the pool widens to AMBIENT_WITH_CLOUD_GENRE_IDS — the
    cloud supplies plausible topics so short takes / questions / reactions
    become honest options.

    Data-gated genres:
      - pattern_aggregation requires has_fact_pool AND has_cluster_context
        (need ≥3 cluster items + verbatim figures to compile)
      - update_position requires has_stance_memory (no prior view → nothing
        to update)
      - vibe_anchor + amplify_source are Frame-B — only on mainstream sources
      - experience family requires life_signal_density != "low"
    """
    weights = dict(distribution)
    # Ambient pass: strip everything except ambient-eligible genres. With a
    # timeline cloud present, the pool widens to include short take /
    # sincere_question / reaction (AMBIENT_WITH_CLOUD_GENRE_IDS) since the
    # cloud honestly supplies topic + register the persona has been
    # absorbing today. Without a cloud, only the experience family is
    # eligible (life-world supplies texture; analytic genres without a
    # trigger or cloud would be ungrounded).
    if is_ambient:
        eligible_set = AMBIENT_WITH_CLOUD_GENRE_IDS if has_timeline_cloud else AMBIENT_GENRE_IDS
        for gid in list(weights.keys()):
            if gid not in eligible_set:
                weights.pop(gid, None)
        # Low-life-signal personas drop the experience family but can STILL
        # post short takes/reactions/questions when their cloud is fresh —
        # those don't depend on a populated life-world. Without a cloud,
        # low-density personas have no ambient pathway and return [].
        if life_signal_density == "low":
            if not has_timeline_cloud:
                return []
            for gid in list(weights.keys()):
                if is_experience_genre(gid):
                    weights.pop(gid, None)
    # Experience-family gating: low-density personas should not fire
    # experience genres regardless of distribution weight (their persona
    # has no scenes to draw from). High-density personas get a modest
    # boost. Medium passes weights through unchanged.
    if life_signal_density == "low":
        for gid in list(weights.keys()):
            if is_experience_genre(gid):
                weights.pop(gid, None)
    elif life_signal_density == "high":
        for gid in list(weights.keys()):
            if is_experience_genre(gid) and gid in weights:
                weights[gid] = weights[gid] * 1.5
    # Strip any genre that no longer exists in GENRES — handles cases where a
    # persona has a stored empirical/inferred distribution from a prior run
    # that included a since-removed genre id. Without this strip the weight
    # would still rank into the friction-step candidates and crash later.
    for stale in list(weights.keys()):
        if stale not in GENRES:
            weights.pop(stale, None)
    # image_post is disabled as of 2026-05-08 (see DEFAULT_PLATFORM_DISTRIBUTION
    # comment). Hard-strip it here in case any persona's empirical/inferred
    # distribution still has it from before the disable. Belt-and-suspenders
    # — the weight is also 0, but routing should never even consider it.
    weights.pop("image_post", None)
    title = (item.get("title") or "").lower()
    body = (item.get("body") or item.get("body_snippet") or "").lower()

    # Frame-B gating: news_share, amplify_source, vibe_anchor, companion_take
    # all need a mainstream-shareable URL. On mainstream sources they get an
    # extra boost — link cards do most of the lifting, so the framing layer
    # is a low-effort/high-reward genre that should rotate in often.
    if tweet_role != "mainstream":
        for g in ("news_share", "amplify_source", "vibe_anchor", "companion_take"):
            weights.pop(g, None)
    else:
        for g in ("news_share", "amplify_source", "vibe_anchor"):
            if g in weights:
                weights[g] = weights[g] * 1.3
        # companion_take is the long Frame-B commentary shape (DKThomp /
        # signulll style). It only deserves a boost when there's real material
        # to cite — gating below handles the data-floor; here we just hold
        # the weight steady on mainstream sources.

    # Twitter-source-specific gating: on broadcast Twitter (where mainstream
    # status comes from source_role='broadcast'), amplify_source is the wrong
    # shape — real Twitter QTs almost never lead with a verbatim quote pull
    # (0.6% in our 164-QT eval sample). The QT card already shows the source
    # body; pulling another quote out of it is redundant. For Twitter sources
    # we drop amplify_source entirely; take/reaction/dunk/appreciation/
    # correction/companion_take handle QT framing instead (with Frame-B
    # routing applied downstream when source is twitter).
    source_id = (item.get("source_id") or "")
    if source_id.startswith("twitter:"):
        weights.pop("amplify_source", None)

    # companion_take is high-bar: requires SOURCED MATERIAL (fact_pool or
    # cluster_context) to cite. Without that, it degenerates into LLM
    # essay-prose attached to a QT card — exactly the failure mode we're
    # trying to fix. Drop it when there's nothing to cite. Also gate on
    # tweet_role mainstream (already handled above).
    if not (has_fact_pool or has_cluster_context):
        weights.pop("companion_take", None)
    elif "companion_take" in weights:
        # Graduated boost when conditions fire. Default weight 0.04 keeps the
        # genre rare; we only escalate it into the top-N when the persona has
        # the material to actually pull a 200-500 char take off:
        #   + both fact_pool AND cluster_context: ×2.0  (real material on both
        #     axes — verbatim facts to cite + recent stream items to position
        #     against)
        #   + stance memory present: ×1.5  (the persona has a prior position
        #     to argue from, which is what makes a companion take feel honest
        #     vs essay-prose)
        #   + body has multiple numbers/named entities: ×1.2  (item has the
        #     structural-argument hooks)
        if has_fact_pool and has_cluster_context:
            weights["companion_take"] *= 2.0
        if has_stance_memory:
            weights["companion_take"] *= 1.5
        if sum(c.isdigit() for c in body[:600]) >= 4:
            weights["companion_take"] *= 1.2

    # Data gating: pattern_aggregation needs ≥3 citable items. EITHER
    # fact_pool OR cluster_context can supply those. Originally this was
    # AND-gated which was too restrictive — most personas have fact_pool
    # data via persona-topic fallback but not cluster_context (their
    # recent stream history doesn't always match cluster IDs).
    if not (has_fact_pool or has_cluster_context):
        weights.pop("pattern_aggregation", None)

    # update_position is meaningless without prior stance to update.
    if not has_stance_memory:
        weights.pop("update_position", None)

    # Release/launch keywords → news_share, appreciation, amplify_source
    if any(k in title for k in ("releases ", "launches", "introduces ",
                                  "now available", "ships ")):
        if "news_share" in weights:
            weights["news_share"] = weights.get("news_share", 0.0) * 1.3
        weights["appreciation"] = weights.get("appreciation", 0.0) * 1.3
        if "amplify_source" in weights:
            weights["amplify_source"] = weights.get("amplify_source", 0.0) * 1.2

    # Question marks → sincere_question slot
    if "?" in title or body.startswith(("how ", "why ", "what ", "is ")):
        weights["sincere_question"] = weights.get("sincere_question", 0.0) * 1.4

    # Quoted-phrase items lend themselves to amplify_source — many real
    # articles surface a punchy quote in the title or first paragraph.
    if '"' in title or "“" in title or '"' in body[:300]:
        if "amplify_source" in weights:
            weights["amplify_source"] = weights.get("amplify_source", 0.0) * 1.3

    # If the item is short / vibey-shaped, vibe_anchor gets a small boost.
    if "amplify_source" in weights and len(body) < 500:
        weights["vibe_anchor"] = weights.get("vibe_anchor", 0.0) * 1.2

    # Items with concrete numbers/figures suggest a counter-fact opportunity.
    # (Bug fix: previous code wrote `terse_correction` here — that's the reply
    # submode name, not the genre name. The real genre is `correction`.)
    if any(c.isdigit() for c in body[:500]) and "correction" in weights:
        weights["correction"] = weights.get("correction", 0.0) * 1.3

    # Items mentioning multiple named entities suggest aggregation potential
    if "pattern_aggregation" in weights and body.count(",") >= 3:
        weights["pattern_aggregation"] = weights.get("pattern_aggregation", 0.0) * 1.2

    # ── Media-genre gating ──
    # chart_post fires ONLY on prediction-market swing triggers.
    #
    # Old behavior: gated on fact_pool / cluster_context / numeric tokens
    # in the body. In practice the friction step PASSed nearly all of
    # these because (a) most "numbers in body" weren't a chartable series
    # and (b) the model refused to fabricate data — correctly. Net result:
    # ~24 chart_post attempts → 0 ships.
    #
    # New behavior: only allow chart_post when the trigger is a Polymarket
    # or Kalshi market-event item. Those have a deterministic price-swing
    # shape (prob_prev → prob_now) that the renderer can chart from
    # metrics directly, no fact_pool or LLM-generated data required. The
    # friction step's job becomes purely "write the framing line"; the
    # chart auto-renders from item.metrics.
    source_id = (item.get("source_id") or "")
    is_market_swing = (
        (source_id.startswith("polymarket:") or source_id.startswith("kalshi:"))
        and item.get("item_type") == "market_event"
    )
    if "chart_post" in weights and not is_market_swing:
        weights.pop("chart_post", None)
    # Boost chart_post when the trigger IS a swing — this is THE chart
    # genre now, so it should land top-2 reliably for any persona with
    # non-trivial chart_post weight.
    if is_market_swing and "chart_post" in weights:
        weights["chart_post"] = weights["chart_post"] * 8.0

    # meme_post needs no special data; it's a register/archetype call. The
    # archetype layer already biases this toward shitposter / anon / generalist.
    # No item-side gating beyond what's already in the distribution.

    # image_post (Gemini-rendered) is the same shape — register/archetype call,
    # no item-side gate. Daily cost cap is enforced inside image_render.

    # clip_share fires when the trigger is a podcast insight whose parent
    # episode has resolvable audio. The clip is rendered lazily by the
    # engagement layer post-friction (see decisions.py clip_attached
    # handler) — clips are a render mode of insights, not separate items.
    #
    # Backwards-compat: pre-existing clip-derivative items in the DB
    # (metrics.is_extracted_clip=True) still fire clip_share too, so any
    # legacy clips already sitting in streams continue to work.
    item_metrics = item.get("metrics") or {}
    if isinstance(item_metrics, str):
        try:
            import json as _json
            item_metrics = _json.loads(item_metrics)
        except Exception:
            item_metrics = {}
    is_legacy_clip = bool(item_metrics.get("is_extracted_clip"))
    is_insight = bool(item_metrics.get("is_extracted_insight"))
    is_clip_eligible = False
    if is_legacy_clip:
        is_clip_eligible = True
    elif is_insight:
        # Insight item — check whether its parent episode has resolvable
        # audio. Cheap DB lookup; cached at the storage layer.
        try:
            from ..discovery.podcast_clip_extractor import is_insight_clip_eligible as _eligible
            is_clip_eligible = _eligible(item)
        except Exception:
            is_clip_eligible = False
    if "clip_share" in weights and not is_clip_eligible:
        weights.pop("clip_share", None)
    # When the trigger IS clip-eligible (legacy clip OR insight w/ audio),
    # clip_share is THE genre — heavy boost so it lands top-2 reliably for
    # any persona with non-trivial clip_share weight. Bumped 5×→10× on
    # 2026-05-06: 5× wasn't enough to outrank chart_post for analyst on
    # numeric items.
    if is_clip_eligible and "clip_share" in weights:
        weights["clip_share"] = weights["clip_share"] * 10.0

    # NOTE: article_share + tweet_screenshot gating used to live here but
    # those genres were removed (2026-05-11). Trigger-based screenshot
    # rendering happens AFTER the friction step in decisions.py, attached
    # to whatever genre the friction prompt actually picks.

    # ── Templates-first precedence (added 2026-05-06) ──
    # When BOTH meme_post and image_post would land in the top-n, force
    # meme_post to come first AND drop image_post out of the top-n. The
    # rationale (per memes-routing post-mortem): Gemini reliably fails to
    # recreate canonical templates, so when the joke shape might fit any
    # template, the deterministic meme_render path should get the first
    # crack. If meme_post PASSes (template doesn't fit), the persona's
    # next-best non-image candidate will fire — image_post is intentionally
    # restricted to ABSURD_SCENE / COMPARISON which the friction prompt
    # gates explicitly anyway.
    ranked = sorted(weights.items(), key=lambda kv: kv[1], reverse=True)
    candidates = [gid for gid, _ in ranked[:n]]
    if "meme_post" in candidates and "image_post" in candidates:
        # Reorder: meme_post moves to front; image_post drops out and is
        # replaced by the next-best non-{meme,image} genre (so we still
        # try n distinct candidates).
        replacement = next(
            (gid for gid, _ in ranked
             if gid not in {"meme_post", "image_post"} and gid not in candidates),
            None,
        )
        candidates = ["meme_post"] + [
            gid for gid in candidates if gid not in {"meme_post", "image_post"}
        ]
        if replacement and len(candidates) < n:
            candidates.append(replacement)
    return candidates[:n]
