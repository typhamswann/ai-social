"""Motivation classifier for depth-2+ reply triggers.

When the simulator surfaces a reply-as-feed-item (depth >= 1), the persona's
PROBABILITY of replying depends sharply on WHY they'd reply. Real Twitter
splits depth-2+ replies into four distinct motivations:

  ENGAGER_OF_ENGAGER — someone replied to MY earlier reply in this thread,
                       and I'm responding back. Conditional probability of
                       replying is high (~45%) because the conversation has
                       actively continued. Bias toward medium_take / short_take.

  TRIBE_DEFENSE      — the parent reply is hostile to someone I follow /
                       reply with regularly. Real Twitter pile-on dynamics.
                       Bias toward terse_correction / contrarian tone.

  QUOTE_SNIPE        — the parent reply is gaining traction (high upvotes /
                       replies of its own). Pile-on register, snarky bias.

  DRIVE_BY           — none of the above. Stranger or low-engagement reply
                       you saw in feed. Real Twitter: this is the dominant
                       depth-2 motivation (~70-80%) but conversion rate is
                       very low (~3.5% per the engager-of-engager calibration).

This classifier looks at the surfaced reply + the persona's follow_graph and
returns a motivation label. The reply_router then uses the label to bias
submode selection and PASS rates.
"""
from __future__ import annotations

from typing import Literal

from .. import storage


Motivation = Literal["engager_of_engager", "tribe_defense", "quote_snipe", "drive_by"]


def classify_reply_motivation(*, post: dict, persona_id: str,
                              follow_graph_record: dict | None = None,
                              quote_snipe_upvote_threshold: int = 5,
                              quote_snipe_reply_threshold: int = 3) -> Motivation:
    """Classify why this persona might reply to the surfaced reply.

    Args:
      post: the surfaced reply (item_type='reply', depth >= 1) the persona
        is considering responding to. Must carry parent_post_id,
        conversation_id, root_author_persona_id, metrics (JSON).
      persona_id: the would-be replier.
      follow_graph_record: optional persona follow_graph (from bundle). When
        provided, tribe_defense detection uses reply_target / follow_only
        lookups against the parent's author. Without it we fall back to
        drive_by classification.

    Priority order (first match wins):
      1. engager_of_engager — the persona has a prior reply in this
         conversation that the surfaced reply directly follows on from
      2. tribe_defense — the conversation root is a follow_target / reply_target
         and the surfaced reply is by a stranger
      3. quote_snipe — the surfaced reply has heavy engagement of its own
      4. drive_by — fallback

    Returns one of: 'engager_of_engager', 'tribe_defense', 'quote_snipe',
    'drive_by'.
    """
    parent_author = post.get("persona_id")
    conv_id = post.get("conversation_id")
    root_author = post.get("root_author_persona_id")

    # 1. ENGAGER-OF-ENGAGER — has the persona already participated in this
    # conversation? Specifically, is the surfaced reply an immediate child of
    # a reply the persona has authored in this conversation?
    if conv_id:
        with storage.connect(read_only=True) as con:
            n_my_replies_in_conv = con.execute(
                "SELECT COUNT(*) FROM platform_posts "
                "WHERE conversation_id = ? AND persona_id = ? "
                "AND item_type = 'reply'",
                [conv_id, persona_id],
            ).fetchone()[0]
            if n_my_replies_in_conv > 0:
                # Stronger: is the surfaced reply's parent one of my replies?
                # If so, "engager-of-engager" lights up at maximum strength.
                if post.get("parent_post_id"):
                    is_direct = con.execute(
                        "SELECT 1 FROM platform_posts WHERE post_id = ? AND persona_id = ?",
                        [post["parent_post_id"], persona_id],
                    ).fetchone()
                    if is_direct:
                        return "engager_of_engager"
                # Weaker: persona is in the conversation but not the immediate
                # ancestor. Still engager-of-engager (returning to a conv).
                return "engager_of_engager"

    # 2. TRIBE DEFENSE — root author is a follow / reply-target AND the
    # surfaced reply is by a stranger. Heuristic for "this is a hostile reply
    # to a friend's post and I might defend them."
    if follow_graph_record and root_author and parent_author:
        # Treat the root author as "in-tribe" if the persona has any
        # documented engagement with them (reply_targets or rt_targets in
        # the fingerprint's relationship style).
        follows = set((follow_graph_record.get("follows") or []))
        reply_targets = set((follow_graph_record.get("reply_targets") or []))
        rt_targets = set((follow_graph_record.get("rt_targets") or []))
        in_tribe = (root_author in follows
                    or root_author in reply_targets
                    or root_author in rt_targets)
        parent_in_tribe = (parent_author in follows
                            or parent_author in reply_targets
                            or parent_author in rt_targets)
        if in_tribe and not parent_in_tribe:
            return "tribe_defense"

    # 3. QUOTE-SNIPE — surfaced reply has high engagement of its own
    metrics = post.get("metrics")
    if isinstance(metrics, str):
        import json
        try:
            metrics = json.loads(metrics)
        except Exception:
            metrics = {}
    if isinstance(metrics, dict):
        upvotes = int(metrics.get("upvotes") or 0)
        n_replies = int(metrics.get("replies") or 0)
        if upvotes >= quote_snipe_upvote_threshold or n_replies >= quote_snipe_reply_threshold:
            return "quote_snipe"

    return "drive_by"


# Per-motivation submode weight multipliers (intent-based taxonomy).
# Applied AFTER the depth-aware multipliers in pick_submode.
#   engager_of_engager — you're back in a conv: extended takes plausible
#   tribe_defense — defending a friend's post: counter dominant
#   quote_snipe — piling on a viral reply: short / joke / pure_react
#   drive_by — random surfacing: mostly suppressed via PASS multiplier
MOTIVATION_SUBMODE_MULTIPLIERS: dict[str, dict[str, float]] = {
    "engager_of_engager": {
        "extend":        2.0,
        "counter":       1.5,
        "agree_affirm":  1.2,
        "personal":      1.2,
        "joke":          0.8,
        "appreciate":    0.6,
        "pure_react":    0.6,
        "question":      0.8,
    },
    "tribe_defense": {
        "counter":       2.5,
        "extend":        1.3,
        "agree_affirm":  1.0,
        "appreciate":    0.8,
        "joke":          0.8,
        "personal":      0.6,
        "pure_react":    0.4,
        "question":      0.5,
    },
    "quote_snipe": {
        "joke":          1.8,
        "pure_react":    1.4,
        "agree_affirm":  1.2,
        "appreciate":    0.5,
        "extend":        0.7,
        "counter":       0.5,
        "personal":      0.6,
        "question":      0.5,
    },
    "drive_by": {
        # No directional steering — drive-by is mostly suppressed by the
        # PASS multiplier below, not by submode shape.
        "pure_react":    1.2,
        "agree_affirm":  1.1,
        "appreciate":    1.1,
        "extend":        0.7,
        "counter":       0.5,
        "personal":      0.5,
        "joke":          1.0,
        "question":      0.6,
    },
}


# PASS multipliers per motivation. Applied AFTER the depth-aware PASS
# multiplier in pick_submode. Drive-by is the dominant depth-2 case and
# its high PASS rate is what produces the ~96.5% one-and-done observed.
# Engager-of-engager has near-baseline PASS (you came back to a conv).
MOTIVATION_PASS_MULTIPLIERS: dict[str, float] = {
    "engager_of_engager": 0.4,   # likelier to engage (you're in the conv)
    "tribe_defense":      0.7,
    "quote_snipe":        0.8,
    "drive_by":           1.5,   # less likely to engage (random discovery)
}


def motivation_submode_multiplier(motivation: str, submode_id: str) -> float:
    return MOTIVATION_SUBMODE_MULTIPLIERS.get(motivation, {}).get(submode_id, 1.0)


def motivation_pass_multiplier(motivation: str) -> float:
    return MOTIVATION_PASS_MULTIPLIERS.get(motivation, 1.0)


# Reply-tone bias per motivation. Used in decide_on_platform_post to override
# the persona's daily reply_tone when motivation strongly implies one — e.g.
# tribe_defense strongly wants contrarian, quote_snipe wants snarky.
MOTIVATION_TONE_OVERRIDES: dict[str, str | None] = {
    "engager_of_engager": None,         # keep persona's daily tone
    "tribe_defense":      "contrarian",
    "quote_snipe":        "snarky",
    "drive_by":           None,
}


def motivation_tone_override(motivation: str) -> str | None:
    return MOTIVATION_TONE_OVERRIDES.get(motivation)


__all__ = [
    "Motivation",
    "classify_reply_motivation",
    "motivation_submode_multiplier",
    "motivation_pass_multiplier",
    "motivation_tone_override",
]
