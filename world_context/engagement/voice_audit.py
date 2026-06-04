"""
Voice audit — comprehensive detection of LLM voice tells in generated drafts.

Three layers of detection, each catching a different failure mode:

  TIER 1 — Single-signal hard-fail (very high precision):
    - Lexical ban-list (LLM_ISMS): specific words/phrases overproduced by LLMs.
    - Structural patterns (STRUCTURAL_PATTERNS): sentence-level rhetorical
      compression moves like "X isn't Y, it's Z", "misses the point",
      "the real X is Y", "Which is exactly why".
    - Surface-shape patterns (SHAPE_PATTERNS): italics-for-emphasis (*word*),
      excessive em-dash compression, snark templates ("Found the X who",
      "$XB to Y").

  TIER 2 — Composite compression score (macro-structural):
    Multiple weak signals about overall post shape combine into one score.
    Catches the LLM "feel" that no single regex can: parallel-structured
    declaratives, length-uniformity, copula-opener repetition. Threshold-based.

  TIER 3 — Soft monitoring patterns:
    Phrases that LEAN LLM-y but fire too often on humans to hard-fail.
    Recorded for tracking; do not kill the draft.

API:
  audit(draft) -> dict with:
    "passed": bool      — True only if NO tier-1 or tier-2 signal fires.
    "ban_list_hits": [str, ...]
    "structural_hits": [{"name", "severity", "match"}]
    "shape_hits":      [{"name", "severity", "match"}]
    "compression_score": float in [0, 1]
    "compression_signals": [{"name", "weight"}]   — what contributed to score
    "burstiness": float
    "metrics": dict (sentence_count, avg_len, length_cv, n_em_dashes, ...)

Validation targets (run `voice_audit_validate.py`):
  - False-positive rate on 300+ real human samples: < 1%
  - True-positive rate on 15+ known-bad LLM examples: > 60%

Compatibility shim:
  `friction.lexical_audit(draft)` delegates here so existing callers keep
  working. The dict returned is a strict superset of the old shape.
"""

from __future__ import annotations

import re
import statistics
from typing import Iterable


# ── Tier 1A — Lexical ban list ─────────────────────────────────────────────────

LLM_ISMS = [
    # NOTE — item #9: dropped 4 false-positive patterns that fire on real
    # human writing too often:
    #   \bgenuinely\b         — "I'm genuinely impressed" is normal speech
    #   \bfascinating|intriguing|compelling\b — appear in adversarial-
    #                           intellectual register (gwern, dwarkesh, gakonst)
    #   \bultimately,?\b      — common in op-ed writing, not LLM-distinctive
    #   \bcrucially,?\b       — same
    # The remaining patterns are LLM-distinctive enough to keep.
    r"\bhonestly,",
    r"\blet's dive in\b",
    r"\bhere's the thing\b",
    r"\bthe truth is,?\b",
    r"\bthat said,?\b",
    r"\bin essence,?\b",
    r"\bit's worth noting\b",
    r"\bdelve into\b",
    r"\bnavigating the\b",
    r"\bin the realm of\b",
    r"\bat the end of the day\b",
    r"\bin today's\w*\b",
    r"\bIt's important to (?:note|remember|understand)\b",
    r"\bI hope this helps\b",
    r"\b— a (?:double-edged sword|game-changer|paradigm shift)\b",

    # Recommender / book-blurb voice (added 2026-04-30 after audit of 100-persona run)
    r"\bworth (?:a |the )?(?:read|reading|watching|click(?:ing)?|your time|the click)\b",
    r"\bthe part worth (?:reading|watching|clicking|your time)\b",
    r"\b\w+ on why\b(?!\s+(?:I|we|you|he|she|they)\b)",  # "Cass Sunstein on why X" — book-blurb
    r"\bis the kind of (?:unhinged|refreshing|honest|wild|insane) (?:analysis|take|move|piece) (?:we|I) need\b",

    # Shrug-aphorism closers (the model ran out of content)
    r"\bnothing new under the sun\b",
    r"\b(?:^|[\s—–:])(?:classic|shocker)\.?\s*$",
    r"\b(?:we'?ll|we will) see\.?\s*$",
    r"\bgo figure\.?\s*$",

    # Categorical declarative templates
    r"\bis a fast way to (?:discover|find out|learn|realize)\b",
    r"\bis how you get a (?:generation|whole class|new wave) of\b",
    r"\bis the most on-brand thing\b",
    r"\bsounds like a euphemism for\b",

    # Sub-title / Substack-section voice
    r"\bthe (?:lesson|takeaway) here (?:is|might be)\b",
    r"\bthe real (?:failure|takeaway|tell|signal) (?:here|is)\b",

    # Friction-prompt scratchpad leakage (added 2026-05-03 after 3 leaks
    # observed in production). The friction parser was naive and took
    # everything after the FIRST "DRAFT" marker — when the model self-
    # revised mid-response with "Wait — that's review prose. Let me redo.
    # DRAFT <new attempt>", the entire scratchpad span leaked into the
    # post body. The parser is now fixed (friction.py:_strip_scratchpad)
    # but these patterns are kept here as a defense-in-depth catch:
    # confirmed 0 hits on 3,150 real broadcast Twitter posts, so safe to
    # ban outright.
    r"\bWait\s*[—–-][^\n]*\bLet me\b",       # "Wait — ... Let me X"
    r"\bLet me (?:redo|reassess|reconsider|rephrase|try (?:again|another))\b",
    r"(?:^|\n)\s*DRAFT\s*[\n:]",              # standalone DRAFT line
    r"\breview prose\b",                       # model self-diagnosis

    # LLM-voice patterns missed by prior rules — flagged 2026-05-03 from
    # the 14 user-tagged "bad" Frame-C drafts. The standalone_check pass
    # catches the truly elliptical ones; these regex catch the LLM-y
    # *standalone-but-didactic* ones (fortune-cookie aphorisms,
    # rhetorical mirror structures). Verified 0 hits on 2,651 real
    # broadcast Twitter posts, so safe to ban outright.
    # "polling is supposed to surface what people think, not train AI…"
    r"\b(?:is|are|were|was)\s+supposed\s+to\s+[a-z][^,.]{3,80},\s*not\s+",
    # "it's not linkedin. it's a cemetery for bits…" — period variant
    # of the existing isnt_dash_its em-dash pattern
    r"\bit'?s\s+not\s+[a-z][^.]{2,40}\.\s+it'?s\s+",
    # Sentence-initial "technically," — presupposes a question
    r"(?:^|\n)\s*technically,\s",
]
LLM_ISMS_RE = re.compile("|".join(LLM_ISMS), re.IGNORECASE)


# ── Tier 1B — Sentence-level structural compression patterns ─────────────────

STRUCTURAL_PATTERNS: list[tuple[str, str, str, str]] = [
    # name, regex, severity, description
    ("misses_the_point",
     r"\bmisses (?:the |a )?point\b",
     "high",
     "'misses the point' — dismissive close"),
    # The compression-pivot family — "X isn't/is/that's [thing], it's/that's
    # [other thing]". The didactic demonstrative ("that's", "it's") on both
    # sides is the LLM tell — real Twitter rarely reaches for the "this is
    # not X, this is Y" frame because it sounds like the author is teaching
    # you. Each pattern below covers one syntactic variant; the alternation
    # `(?:it'?s|that'?s|that is|this is)` covers both demonstratives so
    # that "that's not progress, that's a treadmill" gets caught the same
    # way "it's not a bug, it's a feature" already was.
    ("its_X_not_Y",
     r"\b(?:it'?s|that'?s|this is) (?:a |an |the )?[^,.\n!?]{2,50},\s*not (?:a |an |the )?\b",
     "high",
     "'It's/That's X, not Y' — compression pivot"),
    ("not_X_its_Y",
     # Reverse-direction compression: "not a bug, it's the meter running."
     # Also catches "that's not progress, that's a treadmill" by allowing
     # the trailing demonstrative to be it's/that's/this is.
     r"\bnot (?:a |an |the |just )?\w[^,.\n!?]{0,50},\s*(?:it'?s|that'?s|that is|this is)\b",
     "high",
     "'not X, it's/that's Y' — reverse compression pivot"),
    ("isnt_period_its",
     r"\b(?:isn'?t|aren'?t|wasn'?t)\b[^.\n!?]{1,80}\.\s+(?:It'?s|That'?s|This is)\b",
     "high",
     "'X isn't Y. It's/That's Z.' — compression pivot"),
    ("isnt_dash_its",
     r"\b(?:isn'?t|aren'?t|doesn'?t|wasn'?t)\b[^—\n]{1,80}[—–]\s*(?:it'?s|that'?s|this is)\b",
     "high",
     "'X isn't Y — it's/that's Z' — em-dash compression pivot"),
    ("is_the_new_Y",
     r"\b(?:is|are|was|were)(?:\s+(?:just|basically|essentially|kinda|sorta))? the new ['\"]?\w{3,}",
     "high",
     "'X is the new Y' — pop-tech aphorism"),
    ("the_real_canonical",
     # Expanded noun list — see validation suite for hit/FP rate per noun.
     r"\bthe real (?:story|cost|product|problem|reason|question|game|risk|test|"
     r"issue|threat|trick|catch|move|kicker|tell|win|tax|bottleneck|value|pain|"
     r"magic|pivot|signal|takeaway|lesson|story here|game here)\b",
     "high",
     "'the real STORY/COST/etc' — declarative reframe"),

    # "[X] narrative obscures Y" — narrative-critique meta-framing
    ("narrative_obscures",
     r"\bnarrative (?:obscures|hides|masks|covers up|misses)\b",
     "high",
     "'X narrative obscures Y' — meta-framing"),
    ("which_is_exactly_why",
     r"\bWhich is exactly why\b",
     "high",
     "'Which is exactly why' — meta-pivot close"),
    ("about_to_discover",
     r"\bis about to (?:discover|find out|learn|realize)\b",
     "high",
     "'X is about to discover Y' — declarative tease"),
    ("describing_yourself",
     r"\byou'?re describing yourself\b",
     "high",
     "'you're describing yourself' — contrarian deflect"),
    ("dont_just_they",
     r"\bdon'?t just \w+\b[^.\n!?]{1,60}[—–\-;,]\s*they\b",
     "high",
     "'don't just X — they Y' — compression pivot"),
    # Additional patterns (added in step 5+):
    ("em_dash_which_means",
     # "X — which means Y", "X — meaning Y", "X — which is to say Y", etc.
     # Spelling out the inference for the reader is a tell — real tweets let
     # the reader connect the dots. Catches em-dash AND en-dash forms.
     # Allows variants: "which means", "meaning", "which suggests", "which signals",
     # "which indicates", "which implies", "which is to say".
     r"\s[—–]\s*(?:which\s+(?:means|is\s+to\s+say|suggests|signals|indicates|implies)|meaning|i\.e\.)\b",
     "high",
     "'X — which means Y' — em-dash + didactic connector"),
    ("verb_as_X_not_Y",
     # "now functions as a courtesy note, not a constraint" — same family as
     # its_X_not_Y but the pivot verb is stative-other (functions/operates/
     # serves/works/reads/acts/behaves/amounts) instead of "is/it's". Real
     # tweets don't reach for these "X functions as A, not B" essayist
     # framings — that's the LLM showing its workings.
     r"\b(?:functions?|operates?|serves?|works?|reads?|acts?|behaves?|amounts?)\s+as\b[^,.\n!?]{2,60},\s*not\s+(?:a |an |the |just )?\b",
     "high",
     "'X functions/operates/serves as A, not B' — stative-verb pivot"),

    # Over-represented LLM phrases — measured at 30×–∞ over-representation
    # in generated output vs ~14k real broadcast Twitter standalones over
    # 30 days. Each pattern below is a phrase that real humans use rarely
    # but the model reaches for as a default rhetorical move.
    ("doing_a_lot_of_heavy_lifting",
     # "X is doing a lot of heavy lifting" / "doing a lot of work". Real-Twitter
     # rate ~0.04%; generated rate ~2.7%. The shape `[quoted word] is doing a
     # lot of heavy lifting` is an LLM critique-template.
     r"\bis doing a lot of (?:heavy lifting|work)\b",
     "high",
     "'X is doing a lot of heavy lifting' — overused LLM critique phrase"),
    ("load_bearing",
     # "X is load-bearing", "load-bearing walls". Same family as heavy-lifting;
     # almost never appears in real tweets, common LLM rhetorical move.
     r"\bload-bearing\b",
     "high",
     "'load-bearing' — overused LLM critique adjective"),
    ("doing_more_work_than",
     # "X is doing more work than Y" — pure LLM phrase, 0 real-Twitter hits
     # in 14k tweets, multiple instances in generated corpus.
     r"\bdoing more work than\b",
     "high",
     "'doing more work than Y' — pure LLM didactic phrase"),
    ("the_lens_I_keep",
     # "the lens I keep wanting to apply" / "the lens we kept reaching for"
     # — essayist framing, 0 real-Twitter hits, appears in generated corpus.
     r"\bthe lens (?:I|we|you) (?:keep|kept)\s+\w+ing\b",
     "high",
     "'the lens I keep X-ing' — essayist framing, never appears on real Twitter"),
    ("is_the_kind_of_X_that",
     # "X is the kind of estimate that makes Y sound like Z", "the kind of
     # mistake that costs you the round". Real-Twitter rate ~0.03%, generated
     # ~1.0% (31× over-rep). Didactic / essay-y framing.
     r"\bis the kind of \w+(?:\s+\w+){0,3}\s+that\b",
     "high",
     "'X is the kind of Y that…' — didactic essay framing"),
    ("bare_quote_only",
     # Body is JUST a quoted phrase with no commentary — e.g. '"paying their
     # partners to use it"' or '"greatest military maneuver in history"'.
     # Real Twitter terse news-shares always add SOMETHING (a word, a
     # reaction, an opinion); pure-echo-of-source is the LLM failing to
     # add value. Genre-restricted via _GENRE_AUDIT_RELAXATIONS so shitposts
     # / reactions can still be terse-quoty if the inside-joke fits.
     r'^["“”][^"“”\n]{8,}["“”]\s*[.!?]?\s*$',
     "high",
     "bare quoted phrase with no commentary — pure echo of source"),
    ("treating_the_symptom",
     r"\b(?:treating|missing|chasing) the (?:symptom|wrong)\b",
     "high",
     "'treating the symptom' — diagnostic-metaphor LLM aphorism"),
    ("two_classic_signs",
     r"\b(?:two|three|four) classic (?:signs|tells|markers) of\b",
     "high",
     "'X and Y: two classic signs of Z' — categorical close"),
    ("X_and_people_still",
     r"\?\s+And (?:people|they|everyone) still (?:wonder|ask|think)\b",
     "high",
     "'? And people still wonder' — rhetorical-question dismissal"),
    ("found_the_guy_template",
     r"\bFound the (?:guy|person|one|kind of person) (?:who|that)\b",
     "high",
     "'Found the X who' — twitter snark template"),

    # Headline-paraphrase opener — proper noun + (optional adjective/noun cloud)
    # + past-tense verb at start of post. "Pentagon already told...", "SUSE's
    # review found...", "Google's own chief evangelist says...". News-ticker
    # voice. Negative lookahead at end skips short personal complaints
    # ("Facebook deleted my account again") where the verb's object is a
    # first-person possessive — those are casual real-Twitter, not LLM ticker.
    # Inline (?-i:...) keeps the proper-noun capitalization check case-sensitive
    # even though the audit pipeline compiles patterns with IGNORECASE.
    ("headline_paraphrase_opener",
     # Negative lookahead at start excludes first-person, demonstratives,
     # narrator openers ("Just found...", "Today I learned..."), and time/
     # date adverbials.
     r"^(?!I\b|We\b|My\b|Our\b|@|This\b|That\b|These\b|Those\b|"
     r"Just\b|Today\b|Tomorrow\b|Yesterday\b|When\b|Whenever\b|If\b|"
     r"Looks\b|Seems\b|Feels\b|Sounds\b|Imagine\b|Wait\b|Lol\b|Wow\b|"
     r"Honestly\b|Apparently\b|So\b|Now\b|Oh\b|Yeah\b)"
     r"(?-i:(?:[A-Z][a-zA-Z]+(?:'s)?(?:\s+[A-Z][a-zA-Z]+(?:'s)?){0,3}))"
     r"(?:\s+\w+){0,6}"
     r"\s+(?:already\s+|just\s+|finally\s+|barely\s+|quietly\s+|now\s+)?"
     r"(?:told|said|says|found|launched|announced|filed|signed|sued|fired|wiped|"
     r"punted|admitted|deleted|ships|shipped|releases|released|"
     r"unveiled|reported|revealed|warns?|warned|claims|claimed)\b"
     r"(?!\s+(?:my|our|me|us)\b)",
     "high",
     "Proper-noun + past-tense headline-paraphrase opener — news-ticker voice"),

    # "X = Y + Z" equation aphorism. ("'AI transformation' = pricing changes + layoffs")
    ("equation_aphorism",
     r"\b\w+(?:\s+\w+){0,3}\s*=\s*\w[^=\n]{1,40}\s*\+\s*\w",
     "high",
     "'X = Y + Z' equation aphorism — LLM template"),

    # "X. Then Y." 2-clause setup-pivot. Strong LLM tell. The second sentence
    # starts with one of: Then, Now, Meanwhile, Except, But then, And then.
    # Case-sensitive on the connective word — lowercase "then" in real casual
    # writing ("i did the thing. then i regretted it.") is fine; the LLM tell
    # is specifically the polished capital-T construction.
    ("then_pivot",
     r"[.!?]\s+(?-i:(?:Then|Now|Meanwhile|Except|But then|And then))\s+\w+\b",
     "high",
     "'X. Then/Now Y.' 2-clause setup-pivot"),

    # ── Post-run audit additions (item-by-item realism fixes 2026-05-01) ──
    # Validated against 849 real Tech-Twitter posts: 0% false-positive rate.

    # "with extra steps" — the meme. LLMs love this. 0% FP rate on real
    # Tech-Twitter (validated against 849 timeline tweets).
    ("with_extra_steps_meme",
     r"\bwith extra steps\b",
     "high",
     "'with extra steps' meme — high-confidence LLM tell"),

    # Broader "is/are just X with [Y]" compression — catches "are just cron
    # jobs with anxiety" / "is just insider trading with extra steps".
    # 0% FP on 849 real tweets.
    ("just_X_with_phrase",
     r"\b(?:is|are|was|were) just [^.\n!?]{2,50} with [a-z]{3,}",
     "high",
     "'is just X with Y' compression pivot"),

    # "is just an elaborate way to" / "is just a fancy term for" etc.
    # — translation aphorism the LLM uses to dismiss things
    ("is_just_elaborate",
     r"\bis just (?:an? )?(?:elaborate|fancy|polite|nice|euphemistic) "
     r"(?:way|term|phrase|version|name|label) (?:to|for|of)\b",
     "high",
     "'is just an elaborate way to X' translation aphorism"),

    # Comma-separated isn't pivot ("memory isn't a feature, it's the diff")
    # The existing `isnt_period_its` requires a period; this catches the
    # comma form that slipped through in the 100-persona run.
    ("isnt_comma_its",
     r"\b(?:isn'?t|aren'?t|wasn'?t)\b[^,.\n!?]{1,80},\s*it'?s\b",
     "high",
     "'X isn't Y, it's Z' (comma-separated) compression pivot"),

    # Possessive "X's real Y" form — the existing `the_real_canonical`
    # requires "the real X"; this catches "Truecaller's real moat",
    # "Microsoft's real edge", etc.
    ("possessive_real_X",
     r"\b\w+'s real (?:chokehold|moat|edge|catch|trap|story|cost|product|"
     r"problem|reason|question|game|risk|test|issue|threat|trick|move|"
     r"kicker|tell|win|tax|bottleneck|value|pain|magic|pivot|signal|"
     r"takeaway|lesson|trade|deal|battle|fight|war|joke|punchline|"
     r"insight|scoop|opportunity|play|leverage|advantage)\b",
     "high",
     "'X's real Y' possessive-form compression"),

    # Compression pivot in past tense: "X didn't Y, it Z'd" with a noun-flipping verb
    # ("vibe coding didn't democratize coding, it democratized the confidence...")
    ("didnt_X_it_Yed",
     r"\b(?:didn'?t|doesn'?t|don'?t)\s+\w[^,.\n!?]{2,60},\s*it\s+"
     r"(?:democratized|created|killed|enabled|broke|fixed|replaced|"
     r"automated|commoditized|monetized|professionalized)\b",
     "high",
     "'X didn't Y, it Zed' pivot (verb-flip compression)"),

    # "[Author] on why [topic]" — book-blurb voice opening
    # Catches "Cass Sunstein on why Dylan's...", "ed zitra calling..."
    ("author_on_why_opener",
     r"^(?:[A-Z][a-zA-Z]*\s+){1,3}on (?:why|how|what)\b",
     "high",
     "'[Author] on why X' — book-blurb opener"),

    # "X is just the [polite term / code / euphemism / nice way] for Y"
    # — translation-aphorism that LLMs love.
    ("is_just_the_term_for",
     r"\bis just (?:the |a )?(?:polite term|code|euphemism|nice way|nice version|"
     r"corporate term|fancy term|polite name|official name|enterprise term|pr term|"
     r"polite phrase|polite way to say) for\b",
     "high",
     "'X is just the polite term/code/etc for Y' — translation aphorism"),

    # "is just (corporate|enterprise|silicon valley|tech) for [Y]" — translation
    # aphorism using a domain-as-translator framing.
    ("is_just_X_for",
     r"\bis just (?:corporate|enterprise|tech|startup|silicon valley|consultant|"
     r"sales|marketing|hr|product|management|investor|founder|vc|saas|valley|pr|"
     r"corp[\- ]?speak|consultant[\- ]?speak|exec)(?:[\- ]?speak)? for\b",
     "high",
     "'is just [domain]-speak for [Y]' translation aphorism"),

    # "is doing a lot of work" — LLM-favorite framing critique
    ("is_doing_a_lot_of_work",
     r"\bis doing (?:a lot of|the heavy|all the) work\b",
     "high",
     "'X is doing a lot of work' — LLM framing-critique aphorism"),

    # "X was/were Y, not Z" at end of post — broader X-not-Y compression that
    # the existing its_X_not_Y misses. The pattern fires only when the
    # construction terminates a sentence (no further clauses), which is the
    # signature of compression-aphorism rather than incidental qualification.
    ("was_X_not_Y_close",
     r"\b(?:was|were|is|are) (?:a |an |the )?[^,.\n!?]{2,40},\s+not (?:a |an |the )?"
     r"[^,.\n!?]{2,40}\.?\s*(?:$|\")",
     "high",
     "'X was/is Y, not Z' — closing compression aphorism"),

    # "the narrative that X is [backwards/wrong/exactly upside down]" — meta-
    # framing template LLMs love for takes.
    ("narrative_that_X_is_backwards",
     r"\bthe narrative that [^.\n!?]{6,120} (?:is backwards|is wrong|is exactly|"
     r"misses|gets it backwards|gets it exactly)\b",
     "high",
     "'the narrative that X is backwards/misses Y' framing"),

    # "[X] has a signature shape: Y, Z, W" — structural-template aphorism
    ("has_a_signature_shape",
     r"\bhas (?:a |the )?(?:signature|familiar|classic|recognisable|recognizable|"
     r"distinctive) (?:shape|move|move-set|playbook|pattern|recipe|template):\s*",
     "high",
     "'X has a signature shape: Y, Z' structural-template aphorism"),

    # "X treats Y as a Z problem" — frame-swap aphorism
    ("treats_Y_as_a_Z_problem",
     r"\btreats? \w[^.\n!?]{2,60} as (?:a |an )?\w+(?:\s+\w+){0,2} problem\b",
     "high",
     "'X treats Y as a Z problem' frame-swap aphorism"),

    # "is just a polite/fancy/nice way to [say|describe|put it]" — translation
    # aphorism without "for" suffix.
    ("is_just_X_way_to_say",
     r"\bis just (?:a |the )?(?:polite|fancy|nice|corporate|sales|marketing|"
     r"academic|euphemistic) (?:way|term|phrase|version) (?:to (?:say|describe|"
     r"put it|frame it)|of (?:saying|putting it|framing it))\b",
     "high",
     "'is just a polite way to say' translation aphorism"),

    # "The [harder/bigger/real/macro/etc] question is" — pop-tech reframe
    # template the LLM uses to pivot from setup to conclusion.
    ("the_X_question_is",
     r"\bthe (?:harder|bigger|deeper|real|macro|micro|actual|important|interesting|"
     r"awkward|uncomfortable) question (?:is|nobody|everyone|few|most)\b",
     "high",
     "'The [harder/bigger/real] question is' — LLM pivot template"),

    # "X, not Y, is Z" — comma-pivot compression
    # ("Deflationary spiral, not superintelligence, is the near-term threat.")
    ("X_comma_not_Y_comma_is",
     r"\b\w[^,\n]{2,50},\s+not \w[^,\n]{2,50},\s+is\b",
     "high",
     "'X, not Y, is Z' comma-pivot compression"),

    # "Remember when X? Turns out Y" — rhetorical-question setup template.
    ("remember_when_turns_out",
     r"\bRemember when [^?\n]{5,120}\?\s+Turns out\b",
     "high",
     "'Remember when X? Turns out Y' — rhetorical-question template"),

    # "the kind of X [verb-ed] for, not the [Y] we actually [care about / want / etc]"
    # — meta-pivot template. Catches "the kind of pattern matching these models
    # are optimized for, not the abstraction we actually care about".
    ("the_kind_of_X_not_Y",
     r"\bthe kind of \w[^,\n]{3,80},\s+not the \w[^.\n!?]{3,80}",
     "high",
     "'the kind of X, not the Y' meta-pivot template"),

    # "and a tell" / "and a choice" — two-word coda after em-dash, common
    # LLM compression signature. ("Not talking about models is a choice — and a tell.")
    ("dash_and_a_X",
     r"[—–]\s*and a (?:tell|choice|move|signal|red flag|reckoning|warning|joke|win|loss)\b",
     "high",
     "'— and a tell/choice/etc' compression coda"),

    # "is just X with better Y" — compression metaphor that LLMs love
    # ("Prompt engineering as a career skill is just cargo cult with better tooling.")
    ("is_just_X_with_better",
     r"\bis just [^.\n!?]{4,40} with (?:better|nicer|fancier|smarter|cleaner|bigger|"
     r"more polished|more expensive) \w+",
     "high",
     "'is just X with better Y' compression metaphor"),

    # "is/are the most X [noun] we have" — superlative summary aphorism
    # ("conferences where devs pay to learn... are the most honest industry events we have")
    ("most_X_we_have",
     r"\b(?:is|are) the most \w+ [^.\n!?]{2,40} (?:we|i|they) (?:have|got)\b",
     "high",
     "'is/are the most X we have' superlative aphorism"),

    # "is/are the actual X" — implicit-prior-claim opener; treats the post
    # like a correction of an unspoken position. Distinct from the_real_canonical
    # because "actual" frames it as a counter ("you said X but the actual answer is Y").
    # Triggers Frame-C "not standalone" reads. Noun list overlaps with the_real_canonical
    # but excludes innocuous "the actual story" usage where author backs into a tale.
    ("is_the_actual_X",
     r"\b(?:is|are|was|were)\s+the\s+actual\s+(?:bottleneck|problem|issue|answer|"
     r"question|threat|risk|catch|trick|reason|culprit|cause|tell|kicker|lesson|"
     r"target|score|move|tax|pivot|signal|takeaway|argument|test)\b",
     "high",
     "'is the actual X' — implicit prior claim"),

    # "until the AI X" — generic AI doom-prophecy shape. The construction is
    # almost always Frame-C-broken because it presupposes a prior frame
    # ("things will be fine UNTIL the AI does Y") without naming it.
    # Verb list curated from observed LLM outputs; expansion is cheap.
    ("until_the_AI_X",
     r"\buntil\s+(?:the\s+)?AI\s+(?:eats|kills|replaces|consumes|swallows|"
     r"devours|destroys|writes|rewrites|reads|owns|takes\s+over|takes|"
     r"comes|figures|hits|lands)\b",
     "high",
     "'until the AI X' — generic AI doom-prophecy shape"),

    # "each X seems to Y ... from the Z (just) before it" — essayistic
    # generational-pattern shape; very LLM. The clause structure is the
    # tell — actual humans rarely write "each X seems to Y from the Z just
    # before it." Catches both "before it" and "before them".
    ("each_X_seems_to_from_before",
     r"\beach\s+\w+\s+(?:seems|appears|tends)\s+to\s+\w+(?:\s+\w+){0,8}\s+"
     r"from\s+the\s+\w+\s+(?:just\s+)?before\s+(?:it|them)\b",
     "high",
     "'each X seems to Y from the Z before' — essayistic generational shape"),

    # ", apparently <gerund/predicate>" — comma-hedge presupposition. Implies
    # the author is responding to an unseen claim ("X is great, apparently
    # being embedded in everything isn't a strategy"). Distinct from
    # parenthetical "apparently," (where commas bracket it on both sides).
    # Negative lookahead for trailing comma rules out the parenthetical usage.
    ("comma_apparently",
     r",\s+apparently\s+(?!,)",
     "high",
     "', apparently' — comma-hedge presupposition"),

    # "AI <role> who/that" — generic AI-role critique without naming a
    # specific person. The construction is callback-shaped ("THAT AI educator
    # who can't attach a file"). Real Twitter critiques usually name the
    # target. Roles list is intentionally narrow to avoid false-positives
    # on legitimate "AI engineer best practices" type takes.
    ("ai_role_callback",
     r"\bAI\s+(?:educator|expert|consultant|guru|specialist|professional|"
     r"coach|teacher|evangelist|influencer|thought\s+leader)\s+(?:who|that)\b",
     "high",
     "'AI <role> who/that' — generic role critique without referent"),

    # ── Tier 3 (medium — soft, do not hard-fail) ──────────────────────────────
    ("until_you_realize",
     r"\b(?:sounds|seems|looks) (?:cute|fun|smart|simple|easy|good|fine|nice)\b"
     r"[^.\n]{0,50}\buntil you realize\b",
     "medium",
     "'sounds cute until you realize' — setup-pivot"),
    ("the_kind_of_X_that",
     r"\bthe kind of (?:thing|move|company|product|problem|argument|take|deal) that\b",
     "medium",
     "'the kind of X that' — hedged framing"),
    ("always_ends_in",
     r"\b(?:always|usually|invariably|inevitably) ends (?:in|with)\b",
     "medium",
     "'always ends in X' — sweeping claim"),

    # ── Reply/QT pivot family (added 2026-05-09 after sibling-template
    # migration audit). The "the real X is Y" ban worked, but the model
    # routed around it via syntactically equivalent siblings. Each pattern
    # below represents one observed sibling.

    # "X buries the lead/point/punchline" — journalism aphorism the model
    # reaches for as a critique. Real Twitter rate ~0; generated ~1.5%.
    ("buries_the_lead",
     r"\bburies (?:the |a )(?:lead|lede|point|punchline|story)\b",
     "high",
     "'X buries the lead' — journalism critique aphorism"),

    # "X misses that Y" / "X misses how Y" — sibling of "the real X is Y".
    # Where the original ban catches the noun reframe, this catches the
    # verb-object form ("the framing misses that...", "the punters miss
    # that..."). The lookbehinds keep "I miss that band" / "you miss that
    # hint" / etc. legal — the pivot template is impersonal.
    ("misses_that_how",
     r"(?<!\bI )(?<!\byou )(?<!\bwe )(?<!\bthey )(?<!\bhe )(?<!\bshe )(?<!\bit )"
     r"\b(?:misses|miss|missed|missing) (?:that|how) (?:the |a |an )?\w",
     "high",
     "'X misses that Y' / 'X misses how Y' — verb-form sibling of 'the real X is Y'"),

    # "X dressed up as Y" — frame-swap aphorism, sibling of "treats X as Y"
    # already banned. Real Twitter rate near 0.
    ("dressed_up_as",
     r"\bdressed up as (?:a |an |the )?\w",
     "high",
     "'X dressed up as Y' — compression frame-swap"),

    # "X: where [things] go to [verb]" / "X: where the real Y is Z" — the
    # "place-as-fate" colon template the joke_piggyback submode produces.
    # ("benchmark leaderboard: where models go to answer questions nobody
    # asked", "coT: where the real audience is the model's...")
    ("colon_where_X_go_to",
     r":\s*where\s+(?:the |a |an )?\w+(?:\s+\w+){0,3}\s+(?:go|goes|comes|come|is|are)\s+to\b",
     "high",
     "'X: where [things] go to Y' — fate-template aphorism"),
    ("colon_where_the_real",
     r":\s*where\s+the\s+real\s+\w",
     "high",
     "'X: where the real Y is Z' — colon-real aphorism"),

    # ── QT-specific verdict-reduction patterns (added 2026-05-09 from
    # run_50_v5_new_xp QT audit). These are the new compression families the
    # model migrated to after the_real_X / X-isnt-Y bans landed. All have
    # 0% FP rate on real broadcast Twitter (validated against 1,525 voice-
    # corpus posts).

    # "X is just Y" verdict reduction. The LLM tell is when the SUBJECT is
    # a quantitative/financial figure (a percentage, a dollar amount, a
    # multiplier, "those Xx gains") that gets collapsed to an aphorism. Real
    # human "is just" use is dominated by personal/product subjects ("gemini
    # is just the obvious choice", "i'm just tired") which we exclude. We
    # require the subject within ~25 chars before "is just" to contain a
    # number or %/$/x suffix — that's the diagnostic signature.
    ("is_just_verdict",
     r"(?:\d{1,4}%|\$\d{1,4}[.,]?\d*[bmtkBMTK]?|\b\d{1,4}x\b|\d{1,4}\s*x\b)"
     r"[^.!?\n]{0,40}\s(?:is|are|was|were)\s+just\s+",
     "high",
     "'$X / X% is just Y' verdict-reduction aphorism (numeric subject)"),

    # Twin-percentage compression "X% A, Y% B" — pure aphorism. ("65% AI
    # code, 100% human cost.")
    ("twin_percentage",
     r"\b\d{1,3}%\s+\w[\w\s-]{0,20},\s*\d{1,3}%\s+\w",
     "high",
     "'X% A, Y% B' twin-percentage compression"),

    # "for the privilege of [snide rephrase]" — fake-respect-then-pivot
    # ("Beautiful. A whole trillion dollars for the privilege of patch panels.")
    ("for_the_privilege_of",
     r"\bfor\s+the\s+privilege\s+of\b",
     "high",
     "'for the privilege of' fake-respect-then-pivot"),

    # "where (your )?X goes to die" — fate-template (without colon prefix)
    ("where_X_goes_to_die",
     r"\bwhere\s+(?:your|the|my|our)?\s*\w+(?:\s+\w+){0,3}\s+goes\s+to\s+die\b",
     "high",
     "'where X goes to die' fate-template"),

    # Single-word fake-praise opener ("Beautiful." / "Brilliant.") followed
    # by a sarcastic flip into compression. Real users say "Beautiful."
    # sincerely; the LLM tell is opener-period-flip.
    ("fake_praise_opener_flip",
     r"^(?:Beautiful|Brilliant|Cute|Lovely|Fantastic|Marvelous|Wonderful|"
     r"Charming|Adorable)\.\s+(?:A\s+whole\s+|For\s+the\s+|What\s+a\s+|"
     r"Imagine\s+|Just\s+\$|Only\s+\$|Yet\s+another\s+)",
     "high",
     "single-word fake-praise opener followed by sarcastic flip"),

    # Two-clause aphoristic close: "X. Y doesn't show up until Z." — the
    # second sentence is a fortune-cookie verdict on the first. The pattern
    # is: short first clause + period + second clause containing "doesn't
    # X until Y" / "won't X until Y". Real users make this kind of
    # observation casually; LLMs use it as a punchline structure.
    ("doesnt_X_until",
     r"[.!?]\s+(?:The\s+|That\s+)?\w[^.!?\n]{2,80}\s+"
     r"(?:doesn'?t|won'?t|can'?t|hasn'?t|haven'?t)\s+\w[^.!?\n]{2,40}\s+"
     r"until\s+(?:after|the|a|an|you|we|they)\b",
     "high",
     "'X. Y doesn't Z until W.' two-clause aphoristic close"),
]
STRUCTURAL_PATTERNS_COMPILED = [
    (name, re.compile(rgx, re.IGNORECASE), sev)
    for name, rgx, sev, _ in STRUCTURAL_PATTERNS
]


# ── Tier 1C — Surface-shape patterns ──────────────────────────────────────────
# These catch surface-level features that strongly indicate LLM output:
# italics-for-emphasis (extremely rare on real Tech Twitter), excessive em-dash
# compression, and the standard "Twitter snark" templates that LLMs over-use.

SHAPE_PATTERNS: list[tuple[str, str, str, str]] = [
    # Markdown italics in body — humans don't typically use these on Twitter.
    # The pattern is `*word*` or `*phrase*` with non-empty inner content.
    # Excludes leading/trailing whitespace inside the asterisks (catches actual
    # emphasis; ignores `* item` list markers).
    ("italics_emphasis",
     r"(?<!\w)\*[^*\s][^*\n]{0,60}[^*\s]\*(?!\w)",
     "high",
     "*italicized emphasis* — markdown-style emphasis is an LLM tell on Twitter"),

    # "$XB to Y" / "$X.YYM to Y" snark template — terse declaratives starting
    # with a dollar amount and a verb. LLMs over-produce these.
    # Exempt simple price references like "$40 for a t-shirt".
    ("dollar_amount_to_verb",
     r"^\$[\d.,]+\s*[BMTKkmb]?\s+to\s+\w+\b",
     "high",
     "'$XB to Y' — twitter snark template"),

    # Single-token rhetorical-question + dismissive followup is in STRUCTURAL_PATTERNS
    # (X_and_people_still). Keep this one for "And people still wonder" no-?-prefix:
    # actually keeping it in STRUCTURAL is fine.
]
SHAPE_PATTERNS_COMPILED = [
    (name, re.compile(rgx, re.IGNORECASE), sev)
    for name, rgx, sev, _ in SHAPE_PATTERNS
]


# ── Tier 2 — Composite compression score ─────────────────────────────────────

# Weights are tuned so the threshold of 0.5 corresponds to "this post has
# multiple structural compression signals beyond what humans typically write".
# Validated on real human samples to keep FP < 1%.

COMPRESSION_THRESHOLD = 0.5

# Strip URLs and @-handles before metric computation so they don't skew counts.
_URL_RE = re.compile(r"https?://\S+")
_HANDLE_RE = re.compile(r"@\w+")
_QUOTE_PHRASE_RE = re.compile(r'"[^"\n]{2,60}"')          # "concept" framings
_QUOTE_PHRASE_SINGLE_RE = re.compile(r"'[^'\n]{3,60}'")     # 'concept' framings
_EM_DASH_RE = re.compile(r"[—–]")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_COPULA_OPENER_RE = re.compile(
    r"^(?:It'?s|That'?s|This is|The \w+ is|There'?s|These are)\b", re.IGNORECASE,
)


def _clean_for_metrics(text: str) -> str:
    """Strip URLs and @-handles for shape/length analysis.

    Keep punctuation, italics markers (we count them separately), and quotes.
    """
    cleaned = _URL_RE.sub("", text)
    cleaned = _HANDLE_RE.sub("", cleaned)
    return cleaned.strip()


def compute_metrics(draft: str) -> dict:
    """Compute structural metrics on a draft.

    Returns dict suitable for compression_score() and for emitting in the
    audit dict for downstream analysis.
    """
    cleaned = _clean_for_metrics(draft)
    body_chars = len(cleaned)

    # Sentence segmentation. Split on .!? followed by whitespace.
    parts = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]
    sentences = parts
    n_sentences = len(sentences)
    sentence_lengths = [len(s) for s in sentences] or [0]
    avg_len = sum(sentence_lengths) / max(1, n_sentences)
    if n_sentences > 1 and avg_len > 0:
        length_cv = statistics.pstdev(sentence_lengths) / avg_len
    else:
        length_cv = 0.0

    n_em_dashes = len(_EM_DASH_RE.findall(draft))
    n_italics = len(re.findall(r"(?<!\w)\*[^*\s][^*\n]{0,60}[^*\s]\*(?!\w)", draft))
    n_quoted = len(_QUOTE_PHRASE_RE.findall(draft)) + len(_QUOTE_PHRASE_SINGLE_RE.findall(draft))

    # Capitalization hygiene: do all sentences start with a capital letter or digit?
    all_capitalized = all(s and (s[0].isupper() or s[0].isdigit()) for s in sentences) \
        if sentences else False

    # Copula openers: count sentences starting with "It's"/"That's"/"This is"/etc.
    copula_openers = sum(1 for s in sentences if _COPULA_OPENER_RE.match(s))

    return {
        "body_chars": body_chars,
        "n_sentences": n_sentences,
        "avg_sentence_chars": round(avg_len, 1),
        "length_cv": round(length_cv, 3),         # coefficient of variation
        "n_em_dashes": n_em_dashes,
        "n_italics": n_italics,
        "n_quoted_concepts": n_quoted,
        "all_capitalized": all_capitalized,
        "copula_openers": copula_openers,
    }


def compression_score(metrics: dict) -> tuple[float, list[dict]]:
    """Compute the composite compression score and the list of signals
    that contributed.

    Each signal contributes a weight; the final score is the sum, capped at 1.0.
    Threshold 0.5 = hard fail.
    """
    signals: list[dict] = []
    n_sent = metrics["n_sentences"]
    chars = metrics["body_chars"]

    # 3+ sentences in a short post — aphoristic compression.
    if n_sent >= 3 and chars < 280:
        signals.append({"name": "aphoristic_density", "weight": 0.30,
                        "detail": f"{n_sent} sentences in {chars} chars"})

    # 2+ italics spans — strong LLM signal even alone.
    if metrics["n_italics"] >= 2:
        signals.append({"name": "multi_italics", "weight": 0.40,
                        "detail": f"{metrics['n_italics']} italics spans"})
    elif metrics["n_italics"] == 1 and chars < 280:
        signals.append({"name": "italics_in_short_post", "weight": 0.20,
                        "detail": "1 italics span in <280-char post"})

    # 3+ em-dashes anywhere, or 2+ in a short post.
    if metrics["n_em_dashes"] >= 3:
        signals.append({"name": "many_em_dashes", "weight": 0.25,
                        "detail": f"{metrics['n_em_dashes']} em-dashes"})
    elif metrics["n_em_dashes"] >= 2 and chars < 280:
        signals.append({"name": "two_em_dashes_short", "weight": 0.15,
                        "detail": "2 em-dashes in <280-char post"})

    # 2+ quoted concepts — LLMs use quotes to frame meta-takes.
    if metrics["n_quoted_concepts"] >= 2:
        signals.append({"name": "multi_quoted_concepts", "weight": 0.20,
                        "detail": f"{metrics['n_quoted_concepts']} quoted concepts"})

    # 2+ copula openers in 3+ sentences — repeated "It's X / That's Y" structure.
    if metrics["copula_openers"] >= 2 and n_sent >= 3:
        signals.append({"name": "repeated_copula_openers", "weight": 0.25,
                        "detail": f"{metrics['copula_openers']} copula openers"})

    # Low length variance with 3+ sentences — parallel-structure compression.
    if n_sent >= 3 and metrics["length_cv"] < 0.30 and chars < 320:
        signals.append({"name": "parallel_sentence_lengths", "weight": 0.20,
                        "detail": f"length_cv={metrics['length_cv']}"})

    score = min(1.0, sum(s["weight"] for s in signals))
    return score, signals


# ── Burstiness (existing) ─────────────────────────────────────────────────────

def burstiness(text: str) -> float:
    """stdev/mean of word counts per sentence — used as a soft style signal."""
    sentences = [s for s in re.split(r"[.!?]\s+", text.strip()) if s]
    if len(sentences) < 2:
        return 0.0
    counts = [len(re.findall(r"\w+", s)) for s in sentences]
    if not counts or sum(counts) == 0:
        return 0.0
    mean = statistics.mean(counts)
    return statistics.stdev(counts) / mean if mean > 0 else 0.0


# ── Top-level audit ───────────────────────────────────────────────────────────

# Per-genre audit relaxations (item #9). Genres listed here legitimately need
# structural shapes the audit otherwise flags. The audit suppresses the named
# rules for these genres only — the patterns are still detected and reported,
# but they don't cause `passed=False`.
_GENRE_AUDIT_RELAXATIONS: dict[str, dict] = {
    # pattern_aggregation IS a list of items — multi-clause, repeated structure,
    # often parallel sentence lengths. The aphoristic_density signal mis-fires.
    "pattern_aggregation": {
        "skip_compression_signals": {
            "aphoristic_density",            # 3+ short sentences is THE form
            "parallel_sentence_lengths",      # lists are inherently parallel
            "many_em_dashes",                 # list separators
            "two_em_dashes_short",
            "repeated_copula_openers",        # "X is Y. Y is Z." list shape
        },
    },
    # update_position needs the prior→new→now arc, which is multi-clause by
    # design. Aphoristic_density would fire on the 3 declarative steps.
    "update_position": {
        "skip_compression_signals": {"aphoristic_density", "parallel_sentence_lengths"},
    },
    # thread heads earn their length by density; multi-clause is expected.
    "thread": {
        "skip_compression_signals": {"aphoristic_density"},
    },
    # vibe_anchor is intentionally a fragment — sentence-count metrics shouldn't
    # apply at all.
    "vibe_anchor": {
        "skip_compression_signals": {
            "aphoristic_density", "parallel_sentence_lengths",
            "repeated_copula_openers",
        },
    },
    # news_share / amplify_source / dunk legitimately can use ALL CAPS for
    # emphasis ("JUST IN:", "EXTREMELY", short shouted reactions). The
    # current audit doesn't yet have a CAPS-specific tier-1 rule, so this
    # is forward-looking; if/when CAPS is added to STRUCTURAL_PATTERNS,
    # these genres should be exempt.
    "news_share":     {"skip_structural": {"caps_emphasis"}},
    "amplify_source": {"skip_structural": {"caps_emphasis"}},
    "dunk":           {"skip_structural": {"caps_emphasis"}},
    "reaction":       {"skip_structural": {"caps_emphasis", "bare_quote_only"}},
    "shitpost":       {"skip_structural": {"bare_quote_only"}},
    "vibe_anchor":    {"skip_structural": {"bare_quote_only"}},
    # Media-bearing genres: framing lines are intentionally short or empty
    # (the chart/meme/clip carries the content). Most compression signals
    # don't apply because there often isn't enough text to compress.
    "chart_post":     {"skip_compression_signals": {"aphoristic_density",
                                                    "parallel_sentence_lengths",
                                                    "repeated_copula_openers"},
                       "skip_structural": {"bare_quote_only"}},
    "meme_post":      {"skip_compression_signals": {"aphoristic_density",
                                                    "parallel_sentence_lengths",
                                                    "repeated_copula_openers",
                                                    "many_em_dashes"},
                       "skip_structural": {"bare_quote_only", "caps_emphasis"}},
    "image_post":     {"skip_compression_signals": {"aphoristic_density",
                                                    "parallel_sentence_lengths",
                                                    "repeated_copula_openers",
                                                    "many_em_dashes"},
                       "skip_structural": {"bare_quote_only", "caps_emphasis"}},
    "clip_share":     {"skip_compression_signals": {"aphoristic_density",
                                                    "parallel_sentence_lengths"},
                       "skip_structural": {"bare_quote_only"}},
}


def audit(draft: str, *, genre: str | None = None) -> dict:
    """Comprehensive voice audit of a candidate draft.

    Returns a dict with `passed: bool` plus all detection metadata. `passed`
    is False if ANY tier-1 high-severity hit fires OR the tier-2 compression
    score >= COMPRESSION_THRESHOLD.

    `genre` (optional) lets the audit skip rules that don't apply to that
    genre — e.g. pattern_aggregation legitimately uses multi-clause list
    structure that aphoristic_density would otherwise flag. Hits are still
    REPORTED for analysis; they just don't cause `passed=False`.

    Medium-severity tier-3 hits are recorded but do NOT cause `passed=False`.
    """
    text = draft or ""
    # Normalize curly Unicode quotes to straight ASCII so the patterns'
    # `'?` (optional straight apostrophe) catches both forms. LLMs often
    # emit curly quotes in completions ("Truecaller's real moat isn't…").
    text = text.replace("’", "'").replace("‘", "'") \
                .replace("“", '"').replace("”", '"')
    relax = _GENRE_AUDIT_RELAXATIONS.get(genre or "", {}) if genre else {}
    skip_struct: set[str] = relax.get("skip_structural", set()) or set()
    skip_compr: set[str] = relax.get("skip_compression_signals", set()) or set()

    # Tier 1A: lexical ban list
    lex_matches = LLM_ISMS_RE.findall(text)
    ban_list_hits = list(set(
        m.lower() if isinstance(m, str) else m for m in lex_matches
    ))

    # Tier 1B: structural patterns
    structural_hits: list[dict] = []
    high_count = 0
    for name, rgx, severity in STRUCTURAL_PATTERNS_COMPILED:
        for m in rgx.finditer(text):
            structural_hits.append({
                "name": name,
                "severity": severity,
                "match": m.group(0)[:80],
                "suppressed_for_genre": name in skip_struct,
            })
            if severity == "high" and name not in skip_struct:
                high_count += 1

    # Tier 1C: surface-shape patterns
    shape_hits: list[dict] = []
    for name, rgx, severity in SHAPE_PATTERNS_COMPILED:
        for m in rgx.finditer(text):
            shape_hits.append({
                "name": name,
                "severity": severity,
                "match": m.group(0)[:80],
                "suppressed_for_genre": name in skip_struct,
            })
            if severity == "high" and name not in skip_struct:
                high_count += 1

    # Tier 2: composite compression score
    metrics = compute_metrics(text)
    raw_score, signals = compression_score(metrics)
    # Filter signals based on genre relaxations
    effective_signals = [s for s in signals if s["name"] not in skip_compr]
    suppressed_signals = [s for s in signals if s["name"] in skip_compr]
    effective_score = min(1.0, sum(s["weight"] for s in effective_signals))

    passed = (
        len(ban_list_hits) == 0
        and high_count == 0
        and effective_score < COMPRESSION_THRESHOLD
    )

    return {
        "passed": passed,
        "ban_list_hits": ban_list_hits,
        "structural_hits": structural_hits,
        "shape_hits": shape_hits,
        "compression_score": round(effective_score, 3),
        "compression_score_raw": round(raw_score, 3),
        "compression_signals": effective_signals,
        "compression_signals_suppressed": suppressed_signals,
        "metrics": metrics,
        "burstiness": round(burstiness(text), 3),
        "genre_applied": genre,
    }
