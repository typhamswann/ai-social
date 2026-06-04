"""Reply-chain calibration constants — depth/length/submode/latency priors.

Derived from `data/analysis/reply_chain_calibration.json` (which itself is
produced by `scripts/analyze_reply_trees.py` from
`data/eval/twitter_reply_trees_combined.jsonl` — 11 conversations,
1820 replies, 1303 with computable depth, Opus-classified sample of 72).

These constants drive:
  - `reply_router.pick_submode` depth-aware weight shifting
  - `decisions.decide_on_platform_post` reply-depth-based PASS bumping
  - `engagement_fingerprint` population priors for empty per-persona fields
  - `self_reply` module's OP self-reply rate default

DESIGN NOTES — judgment-adjusted vs raw data
─────────────────────────────────────────────
Two known sample-biases mean raw numbers aren't directly usable:

1. APIFY 201-CAP TRUNCATES DEPTH-2+. We observe 95% depth-1 / 4% depth-2 /
   <1% deeper. Real Twitter for these conversation shapes is probably more
   like 80% depth-1 / 12-15% depth-2 / 3-5% depth-3 / 1-2% deeper. The cap
   biases our sample shallow because the actor returns top-engagement
   replies (which are mostly depth-1 with high likes) and truncates the
   long tail of depth-2+ chains under unsampled parents.

2. ZERO OP SELF-REPLY. All 11 sampled conversations had 0/1303 OP self-
   replies. This is sample-biased: the conversations came from authors
   (@OpenAI, @sundarpichai, @sama on jokes, @VictorTaelin on a rant, etc.)
   whose OP-self-reply behavior is either rare or wasn't returned in the
   top-201 set. Population priors require a non-zero default (~10%) until
   per-persona scrape data lands.

DEPTH_DISTRIBUTION_TARGET is therefore JUDGMENT-CORRECTED upward at depth
2+, NOT raw. SUBMODE_SHARE_BY_DEPTH is interpolated from the Opus-classified
sample with smoothing where samples were thin (depth 3+ had n=9 d=3 + n=3
d=4, too sparse to take literally).

Re-run `scripts/analyze_reply_trees.py` and update these constants when new
reply-tree data lands (especially conversations from known self-repliers
like @paulg, @patrickc, @naval, @dwarkesh_sp).
"""
from __future__ import annotations


# ── Depth distribution — what fraction of replies live at each depth ──────────
#
# Raw data: {1: 0.949, 2: 0.042, 3: 0.007, 4: 0.002}
# Judgment-corrected for Apify 201-cap sampling bias:
DEPTH_DISTRIBUTION_TARGET: dict[int, float] = {
    1: 0.82,    # bumped down from 0.95 (cap-bias correction)
    2: 0.13,    # bumped up from 0.04
    3: 0.035,
    4: 0.010,
    5: 0.005,
}


# ── Submode-by-depth target shares ────────────────────────────────────────────
#
# These are the target P(submode | depth). At each depth, pick_submode in
# reply_router.py adjusts the per-archetype weights so the marginal submode
# distribution matches these targets.
#
# Source: Opus-classified sample of 72 replies (depth-1 n=30, depth-2 n=15,
# depth-3 n=9, depth-4 n=3) plus smoothing for thin depth-3+ buckets.
#
# Notable: substantive STAYS substantive at depth 2 (17% observed), only
# decays by depth 3+. product_question and terse_correction collapse at
# depth 2+ (you don't ask the OP a product question when replying to a
# reply, and you don't civil-correct a one-liner riff).
# Population-prior target shares per depth, in the new INTENT-BASED submode
# taxonomy. Derived from the Opus-classified sample + judgment for thin
# depth 3-4 buckets. The numbers reflect a population baseline; per-persona
# empirical reply_submode_dist_depth1 / _deeper still drives the primary
# weighting in pick_submode. These targets only fire as multipliers on the
# weight vector when persona dist is missing.
SUBMODE_SHARE_BY_DEPTH: dict[int, dict[str, float]] = {
    1: {
        "pure_react":       0.08,
        "agree_affirm":     0.18,
        "appreciate":       0.05,
        "extend":           0.38,
        "counter":          0.08,
        "personal":         0.05,
        "joke":             0.08,
        "question":         0.10,
    },
    2: {
        "pure_react":       0.12,
        "agree_affirm":     0.18,
        "appreciate":       0.04,
        "extend":           0.30,
        "counter":          0.10,
        "personal":         0.05,
        "joke":             0.18,    # piggyback jokes peak at depth 2
        "question":         0.03,
    },
    3: {
        "pure_react":       0.25,
        "agree_affirm":     0.18,
        "appreciate":       0.04,
        "extend":           0.20,
        "counter":          0.08,
        "personal":         0.04,
        "joke":             0.18,
        "question":         0.03,
    },
    4: {
        "pure_react":       0.40,
        "agree_affirm":     0.20,
        "appreciate":       0.05,
        "extend":           0.12,
        "counter":          0.04,
        "personal":         0.04,
        "joke":             0.13,
        "question":         0.02,
    },
}


def submode_depth_multiplier(submode_id: str, depth: int) -> float:
    """Multiplier to apply to the depth-1 base weight to hit the depth-d target.

    Used inside pick_submode: at depth d, weights[s] *= submode_depth_multiplier(s, d).

    Multiplier = target_share[d][s] / target_share[1][s]. So at depth=1 every
    multiplier is 1.0. At depth 2+, multipliers express how the marginal
    distribution should shift.
    """
    base = SUBMODE_SHARE_BY_DEPTH.get(1, {}).get(submode_id, 0.0)
    if base <= 0:
        return 1.0
    target_depth = max(1, min(depth, 4))
    target = SUBMODE_SHARE_BY_DEPTH.get(target_depth, {}).get(submode_id, 0.0)
    if target <= 0:
        return 0.0
    return target / base


# ── Reply attempt rate by depth ───────────────────────────────────────────────
#
# pick_submode samples a PASS at a baseline 70% rate (most parents don't earn
# a reply). At depth 2+, the PASS rate goes UP because most people only
# reply once per conversation (96.5% of author-conversation pairs in the
# data reply exactly once — only 3.5% return for a second).
#
# These multipliers boost the PASS weight beyond the depth-1 baseline.
REPLY_ATTEMPT_PASS_MULTIPLIER_BY_DEPTH: dict[int, float] = {
    1: 1.0,
    2: 2.0,    # ~half the engagement rate of depth-1
    3: 3.0,
    4: 5.0,
    5: 8.0,
}


# ── OP self-reply rate ────────────────────────────────────────────────────────
#
# Sample data: 0% across 11 conversations (sample-biased — see DESIGN NOTES).
# Population prior derived from informal Twitter observation: ~10% of OPs
# self-reply on a popular post within 24h (extending their thread, clarifying,
# or responding to a top reply).
#
# Per-persona overrides via engagement_fingerprint['op_self_reply_rate']
# (computed from scraped reply data when available).
OP_SELF_REPLY_RATE_DEFAULT: float = 0.10


# ── Engager-of-engager rate ───────────────────────────────────────────────────
#
# 96.5% of (author, conversation) pairs in the data reply exactly once.
# The remaining 3.5% return for a second reply — usually because someone
# replied to their first reply and they're continuing the conversation.
#
# This drives the probability that a persona who already replied in a
# conversation will reply AGAIN if surfaced a depth-2+ item from that thread.
ENGAGER_OF_ENGAGER_RATE_DEFAULT: float = 0.45  # conditional on being surfaced


# ── Length-by-depth multipliers ───────────────────────────────────────────────
#
# avg_reply_chars in fingerprint applies at depth 1. At deeper depths, real
# data shows LESS shortening than I initially assumed: d1=62c, d2=68c,
# d3=58c medians. So the depth multiplier on avg_reply_chars is mild.
LENGTH_MULTIPLIER_BY_DEPTH: dict[int, float] = {
    1: 1.0,
    2: 1.05,    # slight increase — argument extension
    3: 0.85,
    4: 0.75,
    5: 0.6,
}


# ── Latency-by-depth (minutes) ────────────────────────────────────────────────
#
# Median seconds between parent's createdAt and child's createdAt:
#   d1:  ~17h (artifact of scrape spread — replies span hours/days after OP)
#   d2:  ~18 min
#   d3:  ~2 min
#   d4:  ~0.5 min
#
# The d1 number is unusable. d2+ pattern is real — once a chain starts,
# it compresses fast (back-and-forth in same session).
#
# Only used when the sim becomes time-resolved (currently sim_date batches).
LATENCY_MEDIAN_MIN_BY_DEPTH: dict[int, float] = {
    1: 30.0,    # population prior — most replies arrive within hours of OP
    2: 18.0,
    3: 5.0,
    4: 1.0,
    5: 0.5,
}


# ── Reachability — how deep does the sim ever go ──────────────────────────────
#
# Hard cap on depth for reply-as-feed-item surfacing. Real reply trees in
# our data top out at depth 4 (3 instances) with no depth 5+. Going beyond
# this gates is wasted compute.
MAX_REPLY_DEPTH: int = 4


__all__ = [
    "DEPTH_DISTRIBUTION_TARGET",
    "SUBMODE_SHARE_BY_DEPTH",
    "submode_depth_multiplier",
    "REPLY_ATTEMPT_PASS_MULTIPLIER_BY_DEPTH",
    "OP_SELF_REPLY_RATE_DEFAULT",
    "ENGAGER_OF_ENGAGER_RATE_DEFAULT",
    "LENGTH_MULTIPLIER_BY_DEPTH",
    "LATENCY_MEDIAN_MIN_BY_DEPTH",
    "MAX_REPLY_DEPTH",
]
