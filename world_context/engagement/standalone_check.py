"""
Standalone-check pass for Frame-C tweets.

The Frame-C friction prompt instructs the model "do not refer back to the
trigger article" — but the model still SEES the trigger body (up to 1200
chars) and routinely produces tweets that reference trigger-specific
concepts ("the wall seat", "the tattoo", "paper-shaped objects", "the
Judges", "Kahless"), quote phrases from the trigger, or open with
presupposition markers ("technically,") that imply prior conversation.

Pre-existing audits (lexical_audit / voice_audit) detect LLM-output tics
but have ZERO capability to detect context-isolation failures. This module
adds a small DeepSeek-chat call (~$0.0005 per check) that asks the model
to act as a stranger reading the tweet in isolation.

Calibrated against 14 user-flagged bad examples + 15 good examples:
  - 50% recall on truly-referential bads (7/14)
  - 93% specificity on standalone goods (14/15 — 1 false positive)
  - paired with 3 new audit patterns (supposed-to-X-not-Y, it's-not-X-
    period-it's-Y, sentence-initial-technically) which catch the
    LLM-voice bads the standalone check correctly leaves alone

The standalone check is GENRE-AWARE: skipped for 'shitpost' / 'reaction'
where the user's good examples include legitimately terse / inside-jokey
phrases that the rubric over-flags. Only runs on take/dunk/news_share/
amplify_source/sincere_question where standalone-ness is most expected.
"""

from __future__ import annotations

from .decisions import _anthropic_call


# Standalone-check is applied to ALL Frame-C genres. The calibration prompt
# already shows terse legitimate examples ("the grid wasn't ready before AI
# either", "raspberry pi production infrastructure is a lifestyle") as
# STANDALONE so terse-but-self-contained reactions and shitposts pass.
# Empirically (against the user's 14 BAD + 15 GOOD set) this universal-
# coverage hits 50% recall + 93% specificity; restricting to take/dunk
# missed 4 user-flagged BAD shitposts/reactions ("very normal thing to
# post", "paper-shaped objects", "the wall seat", "the Judges").
#
# Only `thread` is excluded: thread heads are by design conversation
# starters whose follow-up tweets carry the meaning, and audit on each
# body tweet covers standalone-ness within the chain.
STANDALONE_SKIP_GENRES = {
    "thread",
    # Experience-family genres (2026-05-11 realism overhaul) — these are
    # personal-texture posts that legitimately reference scenes from the
    # persona's life ("the line at trader joes today", "kid asked me X").
    # A stranger reading them can't reconstruct the exact scene, and
    # that's FINE — real-Twitter ambient posts work the same way. The
    # life-world coherence audit is the appropriate gate for these
    # genres; standalone check would over-fire and kill legitimate
    # texture.
    "mundane_observation",
    "lived_anecdote",
    "personal_reaction",
    "witnessed_thing",
    "career_moment",
    "household_log",
    "vibe_log",
}


STANDALONE_CHECK_PROMPT = """\
You are checking whether a tweet stands alone — i.e., whether a stranger \
scrolling Twitter who has NOT read any article or post the tweet might be \
reacting to can fully parse the claim being made.

A tweet FAILS this test (REFERENTIAL) if it:
- References "the X" where X is a SPECIFIC concept the reader can't fill in \
from general knowledge ("the wall seat", "the tattoo", "the Judges"). \
"The grid", "the Senate", "the dollar", "the model", "the bug" are FINE — \
universal nouns or industry-standard concepts pass.
- Quotes a phrase ('X' is …, 'X' as Y, 'X' is the new …) where the quoted \
phrase is not a famous saying and is clearly a callback to a specific \
prior conversation. Example: "'agency' as a reservoir is such a hydraulics \
metaphor" — the reader can't tell what 'agency' was being called a reservoir.
- Mid-sentence quoted phrase that introduces a novel concept-pair the \
reader has no way to evaluate without the source ("X is just elaborate \
Y for Z" where X-Y-Z are unfamiliar). Treat 'paper-shaped objects', \
'agency as a reservoir', 'the wall seat' as canonically REFERENTIAL.
- Is so terse that it can only be parsed as a continuation of a conversation \
the reader hasn't seen ("very normal thing to post", "technically, but not \
in a way that Kahless respects").
- Names a specific entity (Kahless, Judges, paper-shaped objects) without \
introducing it.
- Makes a generic-role critique without a named target. "AI educator who \
can't attach a file correctly is the most load-bearing argument..." reads \
as a callback to a specific person the reader can't identify. The fix \
would be to either name them (@handle, full name) or describe a category \
the reader can recognize ("any AI consultant who…" works).
- Posits an "is the actual X" claim that implies a prior assertion was \
wrong without showing what that prior assertion was. "Grid infrastructure \
is the actual bottleneck" presumes a debate the reader hasn't seen.

A tweet PASSES (STANDALONE) if:
- The claim is fully parseable with general knowledge alone, even if the \
opinion is sharp or non-obvious.
- It uses universal "the X" references (the grid, the Senate, the bug, AI, \
LinkedIn, etc.).
- It's a complete thought — even if short, the meaning is self-contained.
- "actually", "still", "supposed to" are FINE as long as they're not \
sentence-initial conversation-continuation markers.
- Major brand / company / product names are FINE without introduction: \
Claude, OpenAI, ChatGPT, Anthropic, Google, Apple, Microsoft, GPT-4/5, \
Twitter/X, LinkedIn, Bluesky, Slack, Notion, Figma, GitHub, NVIDIA — \
treat these the same as universal nouns. Same for well-known public \
figures (sama, elon, satya, etc.).
- A quoted phrase is FINE if it's a widely-recognized concept the reader \
can parse without context. "moderate", "thought leadership", "truth \
machine", "stochastic parrot", "AGI", "alignment", "vibe coding", "the \
discourse" — these are commonly-used framings even if quoted. Only \
flag quoted phrases that are clearly a specific person's coinage being \
called back ("'agency' as a reservoir", "'paper-shaped objects'"). When \
in doubt on a quoted phrase, prefer STANDALONE.
- Real Twitter standalones often make general universal claims with no \
named entity at all ("Writing code is cheap. Maintaining code is not.", \
"Dynamic linking is idiotic", "the uncanny valley is closing fast"). A \
tweet without a named entity is STANDALONE if it makes a universal \
claim or observation. Lack of named entity is NOT a fail signal on its \
own — the fail signal is referencing a SPECIFIC unnamed thing the \
reader can't reconstruct.

IMPORTANT: even a tweet with a "universal claim" shape FAILS if it \
contains a presupposition that there's a prior position being corrected. \
"X is the actual bottleneck", "X is the real Y", "X is what's actually \
going on" — these are REFERENTIAL because they presuppose the reader \
heard a competing claim. "Writing code is cheap" is a universal opinion. \
"X is the actual bottleneck" presumes someone just said something else \
was the bottleneck — the reader can't reconstruct what.

CALIBRATION EXAMPLES:

STANDALONE:
- "the grid wasn't ready before AI either" → "the grid" is universal
- "raspberry pi production infrastructure is a lifestyle" → complete claim
- "Apple's AI play has always been selling the picks and shovels while \
everyone else mines for margin" → universal entities, full claim
- "captchas optimized themselves right out of their original purpose" → \
self-contained observation
- "telling people not to save is a lot easier when you're already rich \
enough that it doesn't matter either way" → full proposition, no callbacks

REFERENTIAL:
- "the wall seat is load-bearing self-mythology" → "the wall seat" specific
- "calling your enemies fascists while having the tattoo is on-brand" → \
"the tattoo" is unexplained
- "very normal thing to post" → "thing" has no antecedent in tweet
- "constantly trying to please the Judges" → "the Judges" specific
- "paper-shaped objects is sending me" → echoes a phrase from elsewhere
- "technically, but not in a way that Kahless respects" → "Kahless" is a \
specific reference the reader can't fill in
- "'agency' as a reservoir is such a hydraulics metaphor" → quoted phrase \
'agency as a reservoir' is a callback the reader can't evaluate
- "AI educator who can't attach a file correctly is the most load-bearing \
argument…" → bare role 'AI educator' is a callback to a specific person
- "grid infrastructure is the actual bottleneck and hyperscalers just won \
the lottery" → "is the actual bottleneck" presumes a prior position
- "open source is alive until the AI eats the commit history" → presumes a \
prior claim that AI won't reach OSS, with no setup

NOW EVALUATE THIS TWEET:
"{draft}"

Output exactly one line:
STANDALONE
or:
REFERENTIAL: <8-word reason>
"""


def run_standalone_check(draft: str, *, genre: str | None = None,
                          model: str = "deepseek-chat"
                          ) -> tuple[str, str]:
    """Run the standalone check. Returns (verdict, reason).

    verdict ∈ {'STANDALONE', 'REFERENTIAL', 'SKIPPED'}.
    Genres outside STANDALONE_CHECKED_GENRES return ('SKIPPED', '').
    Empty / very short drafts return ('STANDALONE', '') — they're handled
    by other audits.
    """
    if genre and genre in STANDALONE_SKIP_GENRES:
        return ("SKIPPED", "")
    if not draft or len(draft.strip()) < 12:
        return ("STANDALONE", "")
    import os
    if os.environ.get("USE_BERT_CLASSIFIERS") == "1":
        try:
            from . import bert_classifiers
            return bert_classifiers.predict_standalone(draft, genre=genre or "take")
        except Exception:
            pass  # fall through to LLM on any inference failure
    prompt = STANDALONE_CHECK_PROMPT.format(draft=draft.strip())
    try:
        raw = (_anthropic_call(prompt, model, max_tokens=80) or "").strip()
    except Exception as e:
        # On API failure default to STANDALONE — don't kill drafts due to
        # transient errors. The lexical_audit and voice_check already ran.
        return ("STANDALONE", f"check_error:{type(e).__name__}")
    first_line = raw.splitlines()[0].strip() if raw else ""
    upper = first_line.upper()
    if upper.startswith("STANDALONE"):
        return ("STANDALONE", "")
    if upper.startswith("REFERENTIAL"):
        reason = first_line.split(":", 1)[1].strip() if ":" in first_line else ""
        return ("REFERENTIAL", reason[:80])
    # Ambiguous output → default to STANDALONE
    return ("STANDALONE", "")
