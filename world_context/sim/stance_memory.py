"""
Stance memory — change 5 v1 of the Stage 4-5 refactor.

Real users with real takes don't post from the headline; they navigate a stance
history. The change-1 elsewhere_samples block surfaces a random sample of the
persona's prior posts, but it's NOT topic-filtered — those samples are about
"voice", not "stance on this specific topic".

Stance memory is the topic-filtered slice: when this persona is about to consider
posting about X, what have they already publicly said about X (or things adjacent
to X)? The friction prompt can use that to enforce coherent continuity ("you
already argued the opposite of this last week — either acknowledge that or don't
post").

This v1 is intentionally simple — keyword/lexical overlap, no embeddings, no DB
dependency. The `samples.jsonl` file system + an in-memory pool of any
platform_posts the persona has previously written are the input.

If this proves valuable, v2 can:
  - add embedding-similarity matching (using item_embeddings table)
  - add a real bounded tool-use loop (web_fetch on URLs, world_context_search,
    explicit recall steps), which the user's brief calls out as the eventual shape.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from ..personas.generate import PERSONA_DIR


# Stop words — used to suppress score-dilution from common terms.
_STOPWORDS: frozenset = frozenset({
    "a","an","and","or","of","on","in","to","is","are","was","were","be","been","being",
    "the","this","that","these","those","it","its","i","you","we","they","he","she",
    "for","with","at","by","from","as","but","if","then","else","not","no","yes",
    "do","does","did","done","have","has","had","will","would","should","could","can",
    "what","why","how","when","where","who","whom","which",
    "about","into","over","under","up","down","out","just","like","so","such","also",
    "than","too","very","more","most","much","many","some","any","all","one","two","three",
    "etc","via","get","got","make","made","go","goes","going","gone",
    "really","actually","probably","quite","rather","still","only","even","again",
    "https","http","www","com","org","net","html","htm","amp","quot",
    # English contractions / generics that don't carry topic signal
    "im","ive","id","didnt","dont","cant","wont","theyre","youre","thats","its","whats",
})

_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_'-]+")


def _tokens(text: str) -> list[str]:
    text = (text or "").lower()
    return [t for t in _TOKEN_RE.findall(text) if t not in _STOPWORDS and len(t) > 2]


@dataclass
class StanceSample:
    body: str
    platform: str | None        # source platform tag if known
    source: str                  # "elsewhere" | "target_medium" | "platform_post"
    score: float                 # relevance score against the item


def _score_overlap(item_tokens: Counter, sample_tokens: list[str]) -> float:
    """Cheap TF-IDF-ish overlap: count how many of the (rare) item tokens appear
    in the sample, weighted by 1 / log(1+frequency_of_token_in_item)."""
    if not item_tokens or not sample_tokens:
        return 0.0
    sample_set = set(sample_tokens)
    score = 0.0
    for tok, count in item_tokens.items():
        if tok in sample_set:
            # Rare item tokens (count=1) are most diagnostic; common ones less so.
            score += 1.0 / (1 + 0.5 * (count - 1))
    return score


def _normalize(samples: list[StanceSample]) -> list[StanceSample]:
    """De-duplicate near-identical samples (same first 60 chars) keeping the highest score."""
    seen: dict[str, StanceSample] = {}
    for s in samples:
        key = s.body.strip()[:60].lower()
        if key not in seen or s.score > seen[key].score:
            seen[key] = s
    return list(seen.values())


def retrieve_stance_memory(
    *,
    item: dict,
    target_medium_samples: list[str] | None = None,
    elsewhere_samples: list[str] | None = None,
    platform_post_history: list[dict] | None = None,
    n: int = 3,
    min_score: float = 1.5,
) -> list[StanceSample]:
    """Find the persona's most topic-relevant prior writing on the current item.

    Args:
      item: the world-context (or platform_post) item under consideration.
      target_medium_samples / elsewhere_samples: persona's own posts split by
        whether they were on the simulated platform or not.
      platform_post_history: optional list of {body, sim_date, ...} for prior
        platform posts this persona has authored in the simulation. Empty in
        early sim days; grows with time.
      n: number of stance samples to surface.
      min_score: drop samples whose overlap is below this. Empty list is a valid
        return — stance memory is "may be empty" and the prompt should handle that.

    Returns up to `n` StanceSample, sorted by relevance descending.
    """
    item_text = (item.get("title") or "") + " " + (item.get("body") or item.get("body_snippet") or "")
    item_tokens = Counter(_tokens(item_text))
    if not item_tokens:
        return []

    candidates: list[StanceSample] = []

    for body in (target_medium_samples or []):
        body = (body or "").strip()
        if len(body) < 30:
            continue
        score = _score_overlap(item_tokens, _tokens(body))
        if score >= min_score:
            candidates.append(StanceSample(body=body, platform="twitter",
                                            source="target_medium", score=score))

    for body in (elsewhere_samples or []):
        body = (body or "").strip()
        if len(body) < 30:
            continue
        score = _score_overlap(item_tokens, _tokens(body))
        if score >= min_score:
            candidates.append(StanceSample(body=body, platform=None,
                                            source="elsewhere", score=score))

    for row in (platform_post_history or []):
        body = (row.get("body") or "").strip()
        if len(body) < 30:
            continue
        score = _score_overlap(item_tokens, _tokens(body))
        if score >= min_score:
            candidates.append(StanceSample(body=body,
                                            platform="twitter",
                                            source="platform_post",
                                            score=score))

    candidates = _normalize(candidates)
    candidates.sort(key=lambda c: c.score, reverse=True)
    return candidates[:n]


def render_stance_memory_block(samples: list[StanceSample]) -> str:
    """Format stance-memory samples as a prompt block, or empty string if none."""
    if not samples:
        return ""
    parts = ["YOUR STANCE MEMORY ON THIS TOPIC — your own prior writing that's most",
             "relevant to the current item. Use this to maintain coherent continuity:",
             "if you've already taken a position on this topic, your post must be",
             "consistent with it (or explicitly acknowledge the change). If your",
             "stance memory is empty, there is no prior position to reconcile with."]
    for i, s in enumerate(samples):
        platform_tag = f"[{s.platform}]" if s.platform else "[other]"
        body_clean = s.body.strip()
        if len(body_clean) > 400:
            body_clean = body_clean[:400].rsplit(" ", 1)[0] + " […]"
        parts.append(f"\n--- stance memory {i+1} ({s.source}, score={s.score:.1f}) {platform_tag} ---")
        parts.append(body_clean)
    return "\n".join(parts)


# ── Convenience: load all persona samples from disk ───────────────────────────

def load_persona_samples(persona_id: str) -> tuple[list[str], list[str]]:
    """Return (target_medium_samples, elsewhere_samples) for a persona by reading
    samples.jsonl. Convenience for callers that haven't already loaded the bundle."""
    pdir = PERSONA_DIR / persona_id
    f = pdir / "samples.jsonl"
    if not f.exists():
        return [], []
    target, elsewhere = [], []
    for line in f.read_text().splitlines():
        if not line.strip():
            continue
        try:
            d = json.loads(line)
        except Exception:
            continue
        body = (d.get("body") or d.get("title") or "").strip()
        if len(body) < 30:
            continue
        sid = d.get("source_id", "") or ""
        plat = d.get("platform") or (sid.split(":", 1)[0] if ":" in sid else sid)
        if plat == "twitter":
            target.append(body)
        else:
            elsewhere.append(body)
    return target, elsewhere
