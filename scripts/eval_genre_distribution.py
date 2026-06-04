"""Genre-distribution report (2026-05-11 realism overhaul).

Reads engagement JSONLs for a date and reports the per-genre draft rates,
broken down by genre family, with comparison against the real-Twitter
baseline (n=150 sample from data/eval/twitter_author_timelines_2026-04-30).

Real Twitter baseline:
  experience family      26.7%
  link-share / Frame-B   42.0%
  pure observation       30.7%
  jokes                   0.7%

Usage:
  python scripts/eval_genre_distribution.py --date 2026-05-11
  python scripts/eval_genre_distribution.py --date 2026-05-11 --persona p_abc
  python scripts/eval_genre_distribution.py --date 2026-05-11 --by-archetype
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

# Make the world_context package importable when running this script.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from world_context.sim import genres as _genres
from world_context.personas import archetypes as _archetypes


REAL_TWITTER_BASELINE = {
    "experience": 0.267,
    "frame_b":    0.420,
    "pure_obs":   0.307,
    "joke":       0.007,
}

# Mapping each genre id → its family bucket.
FAMILY_FOR_GENRE: dict[str, str] = {
    # Experience family
    "mundane_observation": "experience",
    "lived_anecdote":      "experience",
    "personal_reaction":   "experience",
    "witnessed_thing":     "experience",
    "career_moment":       "experience",
    "household_log":       "experience",
    "vibe_log":            "experience",
    # Link-share / Frame-B
    "news_share":          "frame_b",
    "amplify_source":      "frame_b",
    "vibe_anchor":         "frame_b",
    "companion_take":      "frame_b",
    "chart_post":          "frame_b",
    "clip_share":          "frame_b",
    # Pure observation / analytic
    "take":                "pure_obs",
    "thread":              "pure_obs",
    "reaction":            "pure_obs",
    "sincere_question":    "pure_obs",
    "appreciation":        "pure_obs",
    "correction":          "pure_obs",
    "pattern_aggregation": "pure_obs",
    "update_position":     "pure_obs",
    # Jokes
    "dunk":                "joke",
    "shitpost":            "joke",
    "meme_post":           "joke",
    "image_post":          "joke",
}


def _load_engagement_dir(date: str) -> list[dict]:
    """Read every engagement JSONL for a date and return all draft actions.

    Honors the ENGAGEMENT_DIR env var so the eval script works against the
    Twitter pool (data/engagement_twitter/) and any future pool dirs.
    """
    import os
    eng_root = Path(os.environ.get("ENGAGEMENT_DIR", "data/engagement"))
    eng_dir = ROOT / eng_root / date if not eng_root.is_absolute() else eng_root / date
    if not eng_dir.is_dir():
        print(f"No engagement dir at {eng_dir}", file=sys.stderr)
        return []
    drafts: list[dict] = []
    for f in sorted(eng_dir.glob("*.jsonl")):
        persona_id = f.stem
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            if d.get("post_decision") == "DRAFT" and d.get("post_draft"):
                d["_persona_id"] = persona_id
                drafts.append(d)
    return drafts


def _archetype_for(persona_id: str) -> str:
    rec = _archetypes.load(persona_id) or {}
    return rec.get("archetype") or _archetypes.DEFAULT_ARCHETYPE_ID


def _bar(value: float, target: float, width: int = 30) -> str:
    """Render a single-line bar comparing value to target."""
    n = max(0, min(width, int(round(value * width / max(target, 1e-9)))))
    return "█" * n + "░" * (width - n)


def report(date: str, persona_filter: str | None = None,
           by_archetype: bool = False) -> None:
    drafts = _load_engagement_dir(date)
    if not drafts:
        print(f"No drafts found for {date}")
        return
    if persona_filter:
        drafts = [d for d in drafts if d["_persona_id"] == persona_filter]

    total = len(drafts)
    by_genre = Counter(d.get("post_genre") or "unknown" for d in drafts)
    by_family: Counter[str] = Counter()
    for gid, n in by_genre.items():
        family = FAMILY_FOR_GENRE.get(gid, "other")
        by_family[family] += n

    # Identify ambient drafts (item_id starts with "ambient:")
    ambient_count = sum(1 for d in drafts if str(d.get("item_id", "")).startswith("ambient:"))

    print()
    print(f"=== Genre distribution report — {date} ===")
    if persona_filter:
        print(f"(filtered to persona {persona_filter})")
    print(f"Total drafts: {total} (ambient: {ambient_count})")
    print()
    print(f"{'Family':<18} {'Observed':>10}  {'Target':>8}  {'Δ':>7}  Bar (target-relative)")
    print("-" * 80)
    for family in ("experience", "frame_b", "pure_obs", "joke", "other"):
        n = by_family.get(family, 0)
        share = n / total if total else 0.0
        target = REAL_TWITTER_BASELINE.get(family, 0.0)
        delta = share - target
        bar = _bar(share, max(target, 0.01))
        marker = ""
        if family != "other":
            if abs(delta) < 0.03:
                marker = " ✓"
            elif delta < -0.05:
                marker = " ↓ under-firing"
            elif delta > 0.05:
                marker = " ↑ over-firing"
        print(f"{family:<18} {share:>9.1%}  {target:>7.1%}  {delta:>+6.1%}  {bar}{marker}")

    print()
    print(f"{'Genre':<24} {'count':>6}  {'%':>6}")
    print("-" * 50)
    for gid, n in by_genre.most_common():
        share = n / total if total else 0.0
        marker = " (experience)" if _genres.is_experience_genre(gid) else ""
        print(f"{gid:<24} {n:>6}  {share:>5.1%}{marker}")

    if by_archetype:
        print()
        print("=== By archetype ===")
        per_arch: dict[str, Counter[str]] = defaultdict(Counter)
        per_arch_totals: dict[str, int] = defaultdict(int)
        for d in drafts:
            a = _archetype_for(d["_persona_id"])
            per_arch_totals[a] += 1
            per_arch[a][FAMILY_FOR_GENRE.get(d.get("post_genre") or "", "other")] += 1
        print(f"{'archetype':<22} {'n':>5}  exp  frame_b  pure_obs  joke")
        print("-" * 70)
        for a in sorted(per_arch_totals, key=lambda x: -per_arch_totals[x]):
            n = per_arch_totals[a]
            c = per_arch[a]
            exp = c.get("experience", 0) / n if n else 0.0
            fb = c.get("frame_b", 0) / n if n else 0.0
            po = c.get("pure_obs", 0) / n if n else 0.0
            jk = c.get("joke", 0) / n if n else 0.0
            print(f"{a:<22} {n:>5}  {exp:>4.0%}  {fb:>6.0%}  {po:>8.0%}  {jk:>4.0%}")

    # Life-world audit report
    print()
    print("=== Life-world audit hits ===")
    audit_hits = [d for d in drafts if any("life_world_audit" in (n or "") for n in d.get("notes") or [])]
    incoherent = [d for d in drafts if any("life_world_audit: INCOHERENT" in (n or "") for n in d.get("notes") or [])]
    print(f"audit ran:    {len(audit_hits)} drafts")
    print(f"audit failed: {len(incoherent)} drafts ({100 * len(incoherent) / max(1, len(audit_hits)):.1f}% of audited)")
    if incoherent[:5]:
        print()
        print("Sample incoherent drafts:")
        for d in incoherent[:5]:
            reason = ""
            for n in d.get("notes") or []:
                if "life_world_audit: INCOHERENT" in n:
                    reason = n.split("—", 1)[1].strip() if "—" in n else n
                    break
            print(f"  - [{d.get('post_genre')}] {d.get('post_draft', '')[:80]!r}")
            print(f"    reason: {reason[:100]}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--date", required=True)
    p.add_argument("--persona", default=None)
    p.add_argument("--by-archetype", action="store_true")
    args = p.parse_args()
    report(args.date, persona_filter=args.persona, by_archetype=args.by_archetype)


if __name__ == "__main__":
    main()
