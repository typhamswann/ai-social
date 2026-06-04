"""
Cross-platform archetype anchors — change 2 of the Stage 4-5 refactor.

The original brief envisioned identity-level translation pairs: same real person
on HN and on Twitter, used as "this is how this exact person renders in different
mediums." With current data the strict Stage-2 unification ruled out almost all
identity matches (2 personas have multi-platform members, 0 personas have ≥5
samples on Twitter AND on another platform). Identity-pair anchoring is therefore
not viable from local data without a fresh ingest pass.

What IS viable, and what this module delivers, is ARCHETYPE-pair anchoring:

  - The 49 curated Twitter-only personas (Tech-Twitter accounts: jessi_cata, patio11,
    karpathy, ESYudkowsky, matt_levine, bcherny, …) form an "archetype-on-Twitter"
    pool. Each is a real account with ~35 Twitter samples we already store.
  - For a source persona that has no target-medium history (HN-only, Reddit-only,
    Substack-only), we find the top-N archetype-similar anchor personas by cosine
    over topic_dist (interest vectors). We then surface their Twitter samples to
    the friction prompt as "people of similar archetype to you, here is how they
    actually post on this platform."

This is weaker than identity translation — but it's still grounded in real
observed Twitter voice from a person whose interest profile is closest to the
source persona, which is more truthful than asking the model to hallucinate the
translation from an HN comment.

A retrieval that needs identity-level pairs (e.g. "the same person posted about
this exact topic on both platforms") will return empty under current data.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from ..personas.generate import PERSONA_DIR


MIN_TARGET_MEDIUM_SAMPLES = 5            # minimum twitter samples to be an anchor
DEFAULT_TOP_N = 3                         # how many anchor matches per source persona
DEFAULT_SAMPLES_PER_ANCHOR = 3            # how many of an anchor's samples to surface
TARGET_MEDIUM_PLATFORM = "twitter"

# At prompt time, an anchor is "good enough to use" only if cosine ≥ this.
# Personas with no anchor above this threshold get no anchor block (the model falls
# back to generic platform_voice_corpus exemplars — those already work alone).
PROMPT_MIN_SIMILARITY = 0.15

# Register-gating policy. The anchor pool is uniformly polished public-figure
# voices (matt_levine, patio11, karpathy, edzitron, …). For source personas whose
# elsewhere register is casual or messy, surfacing those anchors pulls the draft
# toward a polish that isn't the persona's, and the voice-check correctly kills
# the draft as author-mismatched. Empirically (calibrations #5–#7): gating the
# archetype block to ONLY personas whose own register classifies as "polished"
# keeps change 2 working where it helps and turns it off where it hurts. The
# Twitter-ingest spawned task will unlock more diverse anchors and lift this gate.
ANCHOR_BLOCK_REGISTERS: frozenset = frozenset({"polished"})


# Anchors whose voice is so distinctive, institutional, or domain-narrow that they
# don't translate to "average target-medium voice" for similarity-matched personas.
# Empirically: when these anchors got selected via topic-distribution overlap, they
# pulled drafts toward THEIR specific register (Elon's first-person Brand voice,
# corporate launch-update register, sports breaking-news cadence) rather than the
# tech-twitter-2026 mean. Excluded from the prompt-time anchor pool but still
# present in the world_context corpus and in the platform_voice_corpus.
EXCLUDED_ANCHOR_HANDLES: frozenset = frozenset({
    # Celebrity/idiosyncratic individual brand voices
    "elonmusk",
    # Corporate / institutional accounts
    "spacex",
    "AIatMeta",
    "aiDotEngineer",
    "SophontAI",
    "latentspacepod",
    "PeterAttiaMD",     # narrow medical-brand cadence
    # Sports breaking-news / narrow-domain
    "wojespn",
    "GMHikaru",
    "zachlowe_nba",
})


@dataclass
class AnchorPersona:
    persona_id: str
    title: str
    persona_md_short: str                # first ~600 chars of persona.md (the "who")
    topic_dist: dict[int, float]          # {cluster_id: weight}, normalized
    source_dist: dict[str, float]         # {source_id: weight}, normalized
    target_medium_samples: list[str]      # twitter samples
    elsewhere_samples: list[str]          # any non-twitter samples in the cluster pool


@dataclass
class AnchorMatch:
    anchor: AnchorPersona
    similarity: float
    matched_clusters: list[int]            # cluster IDs that contributed most


# ── Load anchor pool ───────────────────────────────────────────────────────────

def _load_persona_topic_dist(pdir: Path) -> dict[int, float]:
    f = pdir / "topic_dist.json"
    if not f.exists():
        return {}
    raw = json.loads(f.read_text())
    # Keys come in as strings from JSON
    return {int(k): float(v) for k, v in raw.items()}


def _load_persona_source_dist(pdir: Path) -> dict[str, float]:
    f = pdir / "source_dist.json"
    if not f.exists():
        return {}
    return {str(k): float(v) for k, v in json.loads(f.read_text()).items()}


def _persona_title(pdir: Path) -> str:
    f = pdir / "persona.md"
    if not f.exists():
        return pdir.name
    text = f.read_text()
    for line in text.splitlines():
        if line.startswith("# Persona"):
            t = line.replace("# Persona", "").lstrip(" —").strip()
            if t:
                return t
    # Fallback: first non-empty heading or first non-empty line
    for line in text.splitlines():
        if line.startswith("#"):
            t = line.lstrip("#").strip()
            if t:
                return t
    for line in text.splitlines():
        if line.strip():
            return line.strip()[:60]
    return pdir.name


def _persona_md_head(pdir: Path, n_chars: int = 600) -> str:
    f = pdir / "persona.md"
    if not f.exists():
        return ""
    return f.read_text()[:n_chars]


def _split_samples(pdir: Path) -> tuple[list[str], list[str]]:
    """Return (target_medium_samples, elsewhere_samples)."""
    f = pdir / "samples.jsonl"
    target, elsewhere = [], []
    if not f.exists():
        return target, elsewhere
    for line in f.read_text().splitlines():
        if not line.strip():
            continue
        try:
            d = json.loads(line)
        except Exception:
            continue
        body = (d.get("body") or d.get("title") or "").strip()
        if len(body) <= 30:
            continue
        sid = d.get("source_id", "") or ""
        plat = d.get("platform") or (sid.split(":", 1)[0] if ":" in sid else sid)
        if plat == TARGET_MEDIUM_PLATFORM:
            target.append(body)
        else:
            elsewhere.append(body)
    return target, elsewhere


def _l1_normalize(d: dict) -> dict:
    s = sum(d.values())
    if s <= 0:
        return d
    return {k: v / s for k, v in d.items()}


def _persona_target_medium_handle(pdir: Path) -> str | None:
    """Pull the target-medium handle from members.json (e.g. 'elonmusk' for the
    Elon persona) so we can apply the EXCLUDED_ANCHOR_HANDLES filter."""
    f = pdir / "members.json"
    if not f.exists():
        return None
    try:
        members = json.loads(f.read_text())
    except Exception:
        return None
    if not isinstance(members, list):
        return None
    for m in members:
        kh = (m or {}).get("known_handles") or {}
        if isinstance(kh, dict) and kh.get(TARGET_MEDIUM_PLATFORM):
            return kh[TARGET_MEDIUM_PLATFORM]
    return None


@lru_cache(maxsize=1)
def load_anchor_pool() -> tuple[AnchorPersona, ...]:
    """Eagerly load all anchor personas (≥MIN_TARGET_MEDIUM_SAMPLES Twitter samples).
    Cached for the lifetime of the process; cheap (~50 personas, small files).
    Anchors whose target-medium handle is in EXCLUDED_ANCHOR_HANDLES are skipped —
    those archetype voices are too institutional / celebrity / domain-narrow to
    translate to the average source persona."""
    out: list[AnchorPersona] = []
    for pdir in sorted(PERSONA_DIR.glob("p_*")):
        target, elsewhere = _split_samples(pdir)
        if len(target) < MIN_TARGET_MEDIUM_SAMPLES:
            continue
        handle = _persona_target_medium_handle(pdir)
        if handle in EXCLUDED_ANCHOR_HANDLES:
            continue
        anchor = AnchorPersona(
            persona_id=pdir.name,
            title=_persona_title(pdir),
            persona_md_short=_persona_md_head(pdir, n_chars=600),
            topic_dist=_l1_normalize(_load_persona_topic_dist(pdir)),
            source_dist=_l1_normalize(_load_persona_source_dist(pdir)),
            target_medium_samples=target,
            elsewhere_samples=elsewhere,
        )
        out.append(anchor)
    return tuple(out)


# ── Similarity ─────────────────────────────────────────────────────────────────

def _cosine_sparse(a: dict, b: dict) -> float:
    """Cosine over two sparse dicts of {key: weight}."""
    if not a or not b:
        return 0.0
    keys = set(a) & set(b)
    if not keys:
        return 0.0
    dot = sum(a[k] * b[k] for k in keys)
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def _matched_top_clusters(a: dict, b: dict, k: int = 3) -> list[int]:
    """Return up to k cluster IDs that have the largest contribution to the dot product."""
    keys = set(a) & set(b)
    pairs = [(c, a[c] * b[c]) for c in keys]
    pairs.sort(key=lambda x: x[1], reverse=True)
    return [c for c, _ in pairs[:k]]


# ── Persona voice register profile ──────────────────────────────────────────────
#
# Empirical finding from change-2 calibration #5: the entire 49-anchor pool consists
# of polished public-figure Twitter voices. Personas whose elsewhere samples are
# messy/lowercase/fragmentary got pulled toward polish by the anchors, away from
# their true register. Until the spawned Twitter-ingest task expands the anchor
# pool with messier voices, the workaround is: detect the source persona's
# register cheaply, and emit a directive so the prompt instructs the model to
# match anchor LENGTH but NOT anchor polish when the persona is grungy.

@dataclass
class PersonaVoiceProfile:
    n_samples: int
    avg_sample_len: float                  # chars per sample
    avg_sentence_len: float                # words per sentence
    capitalization_rate: float             # fraction of word-initial chars that are uppercase
    fragment_rate: float                   # sentences without sentence-final punctuation
    register: str                          # "polished" | "casual" | "messy"


def _voice_profile_from_samples(samples: list[str]) -> PersonaVoiceProfile | None:
    if not samples:
        return None
    import re as _re
    total_chars = sum(len(s) for s in samples)
    avg_sample_len = total_chars / len(samples)

    sentence_pattern = _re.compile(r"[.!?]+")
    sentences: list[str] = []
    for s in samples:
        # Split on sentence-final punctuation but also keep fragments for ratio
        for chunk in sentence_pattern.split(s):
            chunk = chunk.strip()
            if chunk:
                sentences.append(chunk)
    if not sentences:
        return None
    word_counts = [len(_re.findall(r"\w+", s)) for s in sentences]
    avg_sentence_len = sum(word_counts) / len(word_counts) if word_counts else 0.0

    # Capitalization rate: across all word-initial characters, what fraction are upper?
    cap = total = 0
    for s in samples:
        for w in _re.findall(r"\b\w", s):
            total += 1
            if w.isupper():
                cap += 1
    capitalization_rate = (cap / total) if total else 0.0

    # Fragment rate: how many text spans end without sentence-final punctuation?
    no_terminal = 0
    for s in samples:
        if not _re.search(r"[.!?](?:[\s'\"]*)$", s.strip()):
            no_terminal += 1
    fragment_rate = no_terminal / len(samples)

    # Register classification — coarse but useful as a prompt signal
    if capitalization_rate < 0.06 and avg_sentence_len < 12:
        register = "messy"
    elif capitalization_rate < 0.10 or fragment_rate > 0.5:
        register = "casual"
    else:
        register = "polished"

    return PersonaVoiceProfile(
        n_samples=len(samples),
        avg_sample_len=avg_sample_len,
        avg_sentence_len=avg_sentence_len,
        capitalization_rate=capitalization_rate,
        fragment_rate=fragment_rate,
        register=register,
    )


def detect_persona_register(*, persona_id: str | None = None,
                            persona_dir: Path | None = None,
                            samples: list[str] | None = None) -> PersonaVoiceProfile | None:
    """Compute a cheap voice-register profile from a persona's samples (any platform).
    Either pass `samples` directly, or `persona_id`/`persona_dir` to load all samples
    via _split_samples. Returns None if there's no usable input."""
    if samples is None:
        if persona_dir is None:
            if persona_id is None:
                raise ValueError("provide samples or persona_id or persona_dir")
            persona_dir = PERSONA_DIR / persona_id
        target, elsewhere = _split_samples(persona_dir)
        samples = (target or []) + (elsewhere or [])
    return _voice_profile_from_samples(samples or [])


def register_directive(profile: PersonaVoiceProfile | None) -> str:
    """Return a directive to inject into the friction prompt for personas whose
    voice register is at risk of being overwritten by the anchor pool's polish.

    Calibration #6 finding: emitting a directive for the broad "casual" bucket
    (which catches most personas because lowercase-heavy is normal on the web)
    pushed the model toward looser drafts that the voice-check then flagged as
    not-Twitter-tight. We only emit a directive for genuinely MESSY voices —
    the small minority where the persona's elsewhere samples are fragmentary
    enough that the polished anchors would otherwise overwrite their register.
    For "casual" and "polished" personas, no directive: the existing prompt
    already handles them."""
    if profile is None or profile.register != "messy":
        return ""
    return (
        "VOICE REGISTER (auto-detected from your elsewhere samples): MESSY — "
        "your writing is lowercase-leaning, often fragmentary, with low formal "
        "punctuation. The archetype anchors above are POLISHED public-figure "
        "voices; do NOT inherit their polish. Match the anchors' LENGTH and "
        "directness, but preserve your own lowercase, fragmentary, "
        "characteristically rough register. A clean aphorism here would read "
        "as out-of-character. Keep the typos, drop the capital letters, do "
        "not add tidy parallel structure that isn't yours."
    )


# ── Public API ─────────────────────────────────────────────────────────────────

def find_archetype_matches(
    *,
    persona_id: str | None = None,
    persona_dir: Path | None = None,
    n: int = DEFAULT_TOP_N,
    exclude_anchor_ids: list[str] | None = None,
    min_similarity: float = 0.05,
) -> list[AnchorMatch]:
    """Find the top-n archetype-similar anchor personas to a given source persona.

    Either `persona_id` (resolved against PERSONA_DIR) or `persona_dir` must be
    provided. Returns matches sorted by similarity desc; only includes matches
    above `min_similarity` (which filters out fluke alignments). If no anchors
    pass the threshold, returns the top-n by raw similarity anyway as a last
    resort (better than nothing).
    """
    if persona_dir is None:
        if persona_id is None:
            raise ValueError("provide persona_id or persona_dir")
        persona_dir = PERSONA_DIR / persona_id
    src_topic = _l1_normalize(_load_persona_topic_dist(persona_dir))
    if not src_topic:
        return []
    excl = set(exclude_anchor_ids or [])
    anchors = [a for a in load_anchor_pool() if a.persona_id not in excl]
    scored: list[AnchorMatch] = []
    for a in anchors:
        sim = _cosine_sparse(src_topic, a.topic_dist)
        if sim <= 0:
            continue
        matched = _matched_top_clusters(src_topic, a.topic_dist, k=3)
        scored.append(AnchorMatch(anchor=a, similarity=sim, matched_clusters=matched))
    scored.sort(key=lambda m: m.similarity, reverse=True)
    above = [m for m in scored if m.similarity >= min_similarity]
    if above:
        return above[:n]
    return scored[:n]  # last-resort fallback


def render_anchors_for_prompt(
    matches: list[AnchorMatch],
    *,
    samples_per_anchor: int = 2,
    max_sample_chars: int = 280,
) -> str:
    """Render a translation-anchor block for a friction prompt.

    Each anchor block has:
      - a one-line archetype label (the anchor persona's title)
      - similarity score + top matched cluster IDs (for traceability)
      - up to N of the anchor's actual Twitter samples, filtered to those within
        the length budget (≤ max_sample_chars). Anchors who only post long-form
        threads will surface fewer samples (or none) — that's correct: the change-1
        length budget says drafts must be short; pulling long anchor samples would
        contradict the directive in change 1's medium-register section.

    If an anchor has no samples within the length budget, we fall back to the
    shortest available sample, truncated. Better to show a short slice than to
    show no anchor at all when the model needs that signal.
    """
    if not matches:
        return "(no archetype anchors available)"
    parts: list[str] = []
    import re as _re
    for i, m in enumerate(matches):
        head = (
            f"=== archetype anchor {i+1}: «{m.anchor.title or m.anchor.persona_id}» "
            f"(similarity={m.similarity:.2f}, shared topic clusters: {m.matched_clusters}) ==="
        )
        parts.append(head)
        # Clean and bucket
        cleaned_samples = []
        for s in m.anchor.target_medium_samples:
            c = _re.sub(r"\s*https?://t\.co/\S+\s*$", "", (s or "").strip())
            if not c:
                continue
            cleaned_samples.append(c)
        within = [c for c in cleaned_samples if len(c) <= max_sample_chars]
        if within:
            # Pick varied lengths within budget — short to medium spread
            within.sort(key=len)
            picks: list[str] = []
            if len(within) >= samples_per_anchor:
                step = len(within) // samples_per_anchor
                picks = [within[i * step] for i in range(samples_per_anchor)]
            else:
                picks = within[:samples_per_anchor]
        else:
            # No within-budget samples — truncate the shortest available
            cleaned_samples.sort(key=len)
            picks = []
            for c in cleaned_samples[:samples_per_anchor]:
                trunc = c[:max_sample_chars].rsplit(" ", 1)[0] + " […]"
                picks.append(trunc)
        for c in picks:
            parts.append(f"  · {c}")
    return "\n".join(parts)


# ── CLI ────────────────────────────────────────────────────────────────────────

def _cli() -> None:
    import argparse, sys
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("pool")
    m = sub.add_parser("match")
    m.add_argument("persona_id")
    m.add_argument("--n", type=int, default=3)
    args = parser.parse_args()

    if args.cmd == "pool":
        pool = load_anchor_pool()
        print(f"anchor pool: {len(pool)} personas")
        for a in pool:
            n_clusters = len(a.topic_dist)
            print(f"  {a.persona_id}  «{a.title[:45]:45}»  twitter={len(a.target_medium_samples):2}  clusters={n_clusters}")
    elif args.cmd == "match":
        matches = find_archetype_matches(persona_id=args.persona_id, n=args.n)
        print(f"top-{args.n} archetype matches for {args.persona_id}:\n")
        for m in matches:
            print(f"  sim={m.similarity:.3f}  matched={m.matched_clusters}  «{m.anchor.title}»")
            for s in m.anchor.target_medium_samples[:2]:
                snippet = s[:160].replace("\n", " ↵ ")
                print(f"      · {snippet}")
            print()


if __name__ == "__main__":
    _cli()
