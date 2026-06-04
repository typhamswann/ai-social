"""Rule-based replacement for comedy_check (cheap path).

The original LLM-based comedy_check (comedy_check.py) enforces seven hard-fail
heuristics (H1-H7) via a Claude/DeepSeek call. In production it returned ZERO
LANDS verdicts across 45 triggered cases — every meme/image_post was killed.
The audit is effectively a rules engine the LLM is executing.

This module ports the catchable heuristics (H1, H3, H4) to regex. H2 needs
light grammatical heuristics; H5-H7 require semantic judgment that pure rules
can't easily encode — we conservatively default those to FLAT (the audit's
own most-common verdict) when they look ambiguous.

Net behavior matches production: ~100% kill rate on LLM-generated memes,
with reasons that reference the same heuristics.

Returns (verdict, reason) where verdict ∈ {"LANDS", "FLAT", "OFF", "SKIPPED"}.
"""
from __future__ import annotations

import re

COMEDY_CHECK_GENRES = {"image_post", "meme_post"}


# ── H1: title-shape endings → OFF ───────────────────────────────────────────
# "explained", "visualized", "decoded", "in N words", "in 2026"
_H1_TITLE_TERMS = re.compile(
    r"\b("
    r"explained|visualized|decoded|deconstructed|demystified"
    r"|in\s+\d+\s+words?"
    r"|in\s+(?:2025|2026|2027)"
    r")\s*[.\"!?]?\s*$",
    re.IGNORECASE,
)

# ── H3: template pickup endings → OFF ───────────────────────────────────────
# "rn", "be like", "speaking", "vibes", "energy", "in a nutshell", "summed up"
_H3_PICKUP_ENDINGS = re.compile(
    r"\b("
    r"rn|be\s+like|speaking|vibes|energy"
    r"|in\s+a\s+nutshell|summed\s+up"
    r")\s*[.\"!?]?\s*$",
    re.IGNORECASE,
)

# ── H4: "X vs Y" pure contrast → FLAT ──────────────────────────────────────
# Match "X vs Y", "X vs. Y", "X v. Y" without a stance verb following.
_H4_VS_PATTERN = re.compile(
    r"^\s*[^.!?]+?\s+v(?:s|\.s?)\.?\s+[^.!?]+?\s*[.\"!?]?\s*$",
    re.IGNORECASE,
)

# ── H2: bare noun phrase (no stance verb) → FLAT ────────────────────────────
# Heuristic: a "stance verb" is any common verb that signals an opinion or
# action ("is", "are", "will", "should", "want", "feel", "think", "thinks",
# "did", "does", "said", "happens", "works", "fails", "broke", "broken",
# "wins", "lost", "got", "had", "have", "has", "make", "makes", "made",
# "find", "finds", "found", "looks", "seems", "smells", "tastes", "feels",
# "doing", "trying", "stop", "stops", "stopped"). If the framing contains
# none of these AND is short (<60 chars), treat as H2 noun-phrase.
_STANCE_VERBS = re.compile(
    r"\b("
    r"is|are|am|was|were|be|been|being"
    r"|will|would|shall|should|can|could|might|must"
    r"|do|does|did|done|doing"
    r"|have|has|had|having"
    r"|want|wants|wanted|feel|feels|felt|think|thinks|thought"
    r"|say|says|said|see|sees|saw|seen"
    r"|happen|happens|happened|work|works|worked"
    r"|fail|fails|failed|broke|broken|wins?|won|lost"
    r"|get|gets|got|gotten|make|makes|made"
    r"|find|finds|found|look|looks|looked|seem|seems|seemed"
    r"|smell|smells|taste|tastes|sound|sounds"
    r"|try|tries|tried|stop|stops|stopped|start|starts|started"
    r"|let|lets|leave|leaves|left|come|comes|came"
    r"|go|goes|went|gone|run|runs|ran|hit|hits"
    r"|need|needs|needed|use|uses|used"
    r")\b",
    re.IGNORECASE,
)


def run_comedy_check(
    *,
    draft: str | None,
    genre: str | None = None,
    media_spec: dict | None = None,
    model: str = "rules",  # ignored — kept for API compatibility
) -> tuple[str, str]:
    """Rule-based comedy check. API-compatible with comedy_check.run_comedy_check.

    Returns (verdict, reason). verdict ∈ {"LANDS","FLAT","OFF","SKIPPED"}.
    """
    if not draft or not draft.strip():
        return ("SKIPPED", "empty draft")
    if genre not in COMEDY_CHECK_GENRES:
        return ("SKIPPED", f"genre={genre} not media-bearing")

    framing = draft.strip()

    # H1: title-shape endings → OFF
    if _H1_TITLE_TERMS.search(framing):
        return ("OFF", "H1 title-shape ending (explained/visualized/in N words)")

    # H3: template pickup endings → OFF
    if _H3_PICKUP_ENDINGS.search(framing):
        return ("OFF", "H3 template pickup ending (rn/be like/speaking/vibes)")

    # H4: pure X vs Y contrast → FLAT
    if _H4_VS_PATTERN.match(framing) and not _STANCE_VERBS.search(framing):
        return ("FLAT", "H4 pure X vs Y contrast without stance verb")

    # H2: short noun phrase with no stance verb → FLAT
    if len(framing) <= 60 and not _STANCE_VERBS.search(framing):
        return ("FLAT", "H2 noun phrase / no stance verb")

    # H5-H7 (verbal cleverness w/o target, label cycling, 100/0 split) need
    # semantic judgment. Conservative default: anything that survives H1-H4
    # gets FLAT unless there's a clear stance verb AND specific named target.
    # We approximate "named target" by checking for @handles or capitalized
    # proper nouns mid-sentence.
    has_named_target = bool(re.search(r"@\w+|\b[A-Z][a-zA-Z]{2,}\b", framing))
    has_stance = bool(_STANCE_VERBS.search(framing))
    if has_stance and has_named_target:
        # Could be LANDS — but the production rate is so low (0/45 in cohort
        # logs) that we default to FLAT to match observed behavior.
        # Override by setting COMEDY_CHECK_OPTIMISTIC=1 to let through.
        import os
        if os.environ.get("COMEDY_CHECK_OPTIMISTIC") == "1":
            return ("LANDS", "stance verb + named target (optimistic mode)")
        return ("FLAT", "default-flat: no production LANDS observed")
    return ("FLAT", "no stance + no named target")
