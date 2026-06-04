"""
The simulated platform's identity.

Stage 4-5 generation must be conditioned not only on persona Identity (rich) and
Context (per-day stream), but also on Medium — what content actually looks like on
this platform. Without that conditioning, drafts inherit whatever medium the persona
was sampled from (HN, Reddit, Substack), which is precisely the failure mode the
refactor is fixing.

The simulated platform here is "Tech-Twitter circa 2026", scoped per the Broader
Smart Twitter setting:

  - Hand-curated Tech-Twitter authors (the NULL-cluster Twitter sources in the
    world_context store — Ilya, dwarkesh, jackclarkSF, jessi_cata, patio11, TheZvi,
    edzitron, openclaw, Yudkowsky, BillAckman, ericjang11, AIatMeta, …).
  - Authors whose source.topical_cluster is in INCLUDE_CLUSTERS below.
  - Excludes sports_games and pop_culture: those exist in the world stream but
    are not the platform we're simulating.

The CORPUS filter (defined in voice_corpus.py) further requires:
  - non-retweet (we want originating voice — derivative actions are a separate genre)
  - length 30..600 chars (excludes single-emoji shitposts and mega-threads)
  - favoriteCount ≥ MIN_FAVORITE_COUNT
  - published_at ≥ MIN_RECENCY (close to "circa 2026")

This module is data-only — no I/O. It is imported by voice_corpus.py and by the
generation prompts.
"""

from __future__ import annotations

from dataclasses import dataclass, field


SIMULATED_PLATFORM_NAME = "tech-twitter-2026"

PLATFORM_DESCRIPTION = (
    "Tech Twitter, circa 2026. Mixed register: AI/ML researchers and lab employees, "
    "indie/founder operators, finance-tech crossover voices, smart-people takes, "
    "weird-contrarian threads, hard-science explainers. Posts are short and reactive "
    "by default; longer takes appear but earn their length. Voice is dry, often dunk-"
    "or-quote-shaped, allergic to corporate register and to LLM-flavored prose."
)


# Source-level filters
INCLUDE_CLUSTERS: tuple[str, ...] = (
    "ai_ml",
    "software_eng",
    "markets_macro",
    "weird_contrarian",
    "hard_science",
    "niche_professional",
    "geopolitics",
    "health_longevity",
)
INCLUDE_NULL_CLUSTER = True  # the NULL-cluster Twitter sources are the curated Tech-Twitter set
EXCLUDE_CLUSTERS: tuple[str, ...] = ("sports_games", "pop_culture", "locale")


# Item-level filters (applied during corpus build + at generation-time fallback)
# Item #7 floor change: dropped from 10 to 0. The ≥10-favorite floor was the
# single biggest reason the friction prompt's exemplars converged on the
# analyst-aphorism register: that's what gets ≥10 likes. Real Twitter's modal
# tweet has 0-10 favorites and is NOT trying to be quotable. Including those
# in the corpus shows the model what "normal posting" looks like.
MIN_BODY_LEN = 20         # lowered from 30 — real reactions can be very short
MAX_BODY_LEN = 600
MIN_FAVORITE_COUNT = 0
MIN_RECENCY_ISO = "2025-09-01"
EXCLUDE_RETWEETS = True


# Diversity caps
MAX_ITEMS_PER_AUTHOR = 50          # don't let any single voice dominate
TARGET_CORPUS_SIZE = 4000          # raised from 2500 with the floor drop


# Quality bands — used both as a stratification key and a retrieval filter so we can
# pull a balanced mix across the engagement distribution rather than only the
# top-of-distribution. The new `long_tail` band (0-10 favorites) covers the
# actual modal tweet — these are the posts that are NOT performing for the
# algorithm, which is exactly what makes them representative of normal posting.
QUALITY_BANDS: tuple[tuple[str, int, int | None], ...] = (
    # (label, min_favorites_inclusive, max_favorites_exclusive_or_None)
    ("long_tail",  0,     10),     # NEW — the actual modal tweet
    ("ordinary",   10,    50),     # everyday tweets — not trying to be viral
    ("quiet_good", 50,    200),
    ("mid",        200,   1000),
    ("strong",     1000,  5000),
    ("viral",      5000,  None),
)


# Length classes for retrieval. A reply to a hot take wants short exemplars; a sincere
# question wants short-medium; a take-thread wants longer ones.
LENGTH_CLASSES: tuple[tuple[str, int, int], ...] = (
    ("short",  30,   120),    # one-liner / reaction
    ("medium", 120,  280),    # standard tweet
    ("long",   280,  600),    # mini-thread head / longer take
)


@dataclass(frozen=True)
class PlatformIdentity:
    """Inert struct — passed to prompts so the model sees a one-paragraph declaration of
    what the platform is. The prompt-side block is separate, in voice_corpus.py."""
    name: str = SIMULATED_PLATFORM_NAME
    description: str = PLATFORM_DESCRIPTION
    include_clusters: tuple[str, ...] = INCLUDE_CLUSTERS
    include_null_cluster: bool = INCLUDE_NULL_CLUSTER
    exclude_clusters: tuple[str, ...] = EXCLUDE_CLUSTERS


def length_class_for(n_chars: int) -> str:
    for label, lo, hi in LENGTH_CLASSES:
        if lo <= n_chars < hi:
            return label
    return "long" if n_chars >= LENGTH_CLASSES[-1][2] else "short"


def quality_band_for(favorites: int | None) -> str:
    if favorites is None:
        return "unknown"
    for label, lo, hi in QUALITY_BANDS:
        if favorites >= lo and (hi is None or favorites < hi):
            return label
    return "unknown"
