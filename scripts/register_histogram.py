"""
Register histogram (item #11) — analyse the most recent engagement run output
to verify the realism overhaul is hitting target distributions.

Run:
  python -m scripts.register_histogram --date 2026-04-30
  python -m scripts.register_histogram --latest

Reports:
  - per-action rates (triage / upvote / repost / save / reply / post draft)
  - per-genre draft distribution (post_genre)
  - per-submode reply distribution (reply_submode)
  - draft length distribution per genre
  - first-person counts per genre (epistemic vs embodied detector)
  - banned-pattern leak rate per genre
  - per-archetype rate breakdown

Compare against the master plan's calibration targets:
  - triage relevant: ~15%
  - upvote: ~10%
  - reply: ~1.5% (with 80% short-mode)
  - post draft: ~0.4%
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from world_context.personas import archetypes  # noqa: E402


ENG_DIR = ROOT / "data" / "engagement"


# Detectors for first-person classification
_EPISTEMIC_RE = re.compile(
    r"\bI (?:think|believe|keep noticing|argued|argue|thought|now think|"
    r"want to flag|suspect|worry|wonder|'?d bet|wouldn'?t bet|"
    r"keep coming back to|don'?t see|'?m not sure|guess|expect)\b",
    re.IGNORECASE,
)
_EMBODIED_RE = re.compile(
    r"\bI (?:went|build|built|shipped|met|saw|heard|attended|spoke|talked to|"
    r"flew|drove|walked|ate|drank|bought|sold|hired|fired|"
    r"ran into|caught up with|sat with|interviewed|visited|moved|grew up|"
    r"was at|am at|live in|live near|work at)\b",
    re.IGNORECASE,
)
_BANNED_PATTERNS_RE = re.compile(
    r"\bthe real (?:story|cost|product|problem|reason|issue)\b|"
    r"\bIt'?s X, not Y\b|"
    r"\bisn'?t .{2,40}\.\s*It'?s\b|"
    r"\bnothing new under the sun\b|"
    r"\bworth (?:a |the )?(?:read|reading|watching)\b",
    re.IGNORECASE,
)


def _load_run(date: str) -> list[tuple[str, dict]]:
    """Load all engagement actions for a date. Returns [(persona_id, action), ...]."""
    out = []
    date_dir = ENG_DIR / date
    if not date_dir.exists():
        return out
    for jsonl in date_dir.glob("*.jsonl"):
        pid = jsonl.stem
        for ln in jsonl.read_text().splitlines():
            if not ln.strip():
                continue
            try:
                a = json.loads(ln)
            except Exception:
                continue
            out.append((pid, a))
    return out


def _arch_for(pid: str, _cache: dict[str, str] = {}) -> str:
    if pid in _cache:
        return _cache[pid]
    rec = archetypes.load(pid) or {}
    val = rec.get("archetype", "generalist")
    _cache[pid] = val
    return val


def _tier_for(pid: str, _cache: dict[str, str] = {}) -> str:
    if pid in _cache:
        return _cache[pid]
    rec = archetypes.load(pid) or {}
    val = rec.get("follower_tier", "micro")
    _cache[pid] = val
    return val


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=None)
    ap.add_argument("--latest", action="store_true",
                    help="Pick the most recent date dir under data/engagement/")
    args = ap.parse_args()

    if args.latest or not args.date:
        date_dirs = sorted([d.name for d in ENG_DIR.iterdir() if d.is_dir()],
                            reverse=True)
        if not date_dirs:
            print(f"No engagement runs in {ENG_DIR}")
            return
        date = date_dirs[0]
    else:
        date = args.date
    print(f"Analyzing: {date}\n")

    actions = _load_run(date)
    if not actions:
        print("(no actions)")
        return
    n_total = len(actions)

    # ── Top-line rates ──
    n_triage = sum(1 for _, a in actions if a.get("triage_relevant"))
    n_upvote = sum(1 for _, a in actions if a.get("upvote"))
    n_repost = sum(1 for _, a in actions if a.get("repost"))
    n_save = sum(1 for _, a in actions if a.get("save"))
    n_reply = sum(1 for _, a in actions if a.get("reply_draft"))
    n_post_attempted = sum(1 for _, a in actions
                            if a.get("post_decision") in ("DRAFT", "PASS"))
    n_post_draft = sum(1 for _, a in actions
                        if a.get("post_decision") == "DRAFT" and a.get("post_draft"))
    print("=== TOP-LINE RATES ===")
    print(f"  total actions:     {n_total:>7,}")
    print(f"  triage relevant:   {n_triage:>7,}  ({100*n_triage/n_total:5.2f}%)  target ~15%")
    print(f"  upvote:            {n_upvote:>7,}  ({100*n_upvote/n_total:5.2f}%)  target ~10%")
    print(f"  repost:            {n_repost:>7,}  ({100*n_repost/n_total:5.2f}%)  target ~2%")
    print(f"  save:              {n_save:>7,}  ({100*n_save/n_total:5.2f}%)  target ~4%")
    print(f"  reply:             {n_reply:>7,}  ({100*n_reply/n_total:5.2f}%)  target ~1.5%")
    print(f"  post_attempted:    {n_post_attempted:>7,}  ({100*n_post_attempted/n_total:5.2f}%)")
    print(f"  post DRAFT:        {n_post_draft:>7,}  ({100*n_post_draft/n_total:5.2f}%)  target ~0.4%")
    print()

    # ── Per-genre draft distribution ──
    genre_counts = Counter()
    genre_lengths = defaultdict(list)
    genre_first_person_epistemic = defaultdict(int)
    genre_first_person_embodied = defaultdict(int)
    genre_banned_hits = defaultdict(int)
    for _, a in actions:
        if a.get("post_decision") == "DRAFT" and a.get("post_draft"):
            g = a.get("post_genre") or "?"
            d = a.get("post_draft", "")
            genre_counts[g] += 1
            genre_lengths[g].append(len(d))
            if _EPISTEMIC_RE.search(d):
                genre_first_person_epistemic[g] += 1
            if _EMBODIED_RE.search(d):
                genre_first_person_embodied[g] += 1
            if _BANNED_PATTERNS_RE.search(d):
                genre_banned_hits[g] += 1
    print("=== POST-DRAFT REGISTER HISTOGRAM ===")
    print(f"  {'genre':<22s} {'n':>5s}  {'med chars':>10s}  {'epistemic-I':>12s}  {'embodied-I':>11s}  {'banned-leak':>12s}")
    for g, n in genre_counts.most_common():
        med = int(median(genre_lengths[g])) if genre_lengths[g] else 0
        ep = genre_first_person_epistemic[g]
        em = genre_first_person_embodied[g]
        bn = genre_banned_hits[g]
        print(f"  {g:<22s} {n:>5d}  {med:>10d}  {ep:>12d}  {em:>11d}  {bn:>12d}")
    print()

    # ── Per-submode reply distribution ──
    submode_counts = Counter()
    submode_lengths = defaultdict(list)
    for _, a in actions:
        if a.get("reply_draft"):
            sm = a.get("reply_submode") or "?"
            submode_counts[sm] += 1
            submode_lengths[sm].append(len(a["reply_draft"]))
    print("=== REPLY SUB-MODE HISTOGRAM ===")
    print(f"  {'submode':<22s} {'n':>5s}  {'%':>6s}  {'med chars':>10s}")
    for sm, n in submode_counts.most_common():
        pct = 100 * n / max(n_reply, 1)
        med = int(median(submode_lengths[sm])) if submode_lengths[sm] else 0
        print(f"  {sm:<22s} {n:>5d}  {pct:5.1f}%  {med:>10d}")
    print()

    # ── Per-archetype rate breakdown ──
    arch_counts = Counter()
    arch_drafts = Counter()
    arch_replies = Counter()
    arch_upvotes = Counter()
    for pid, a in actions:
        ar = _arch_for(pid)
        arch_counts[ar] += 1
        if a.get("post_decision") == "DRAFT" and a.get("post_draft"):
            arch_drafts[ar] += 1
        if a.get("reply_draft"):
            arch_replies[ar] += 1
        if a.get("upvote"):
            arch_upvotes[ar] += 1
    print("=== PER-ARCHETYPE RATES ===")
    print(f"  {'archetype':<22s} {'n_items':>9s} {'upvote':>8s} {'reply':>8s} {'draft':>8s}")
    for ar, n in arch_counts.most_common():
        u = arch_upvotes[ar]
        r = arch_replies[ar]
        d = arch_drafts[ar]
        print(f"  {ar:<22s} {n:>9d} {100*u/n:>7.2f}% {100*r/n:>7.2f}% {100*d/n:>7.2f}%")
    print()

    # ── Per-tier rate breakdown ──
    tier_counts = Counter()
    tier_drafts = Counter()
    tier_replies = Counter()
    tier_upvotes = Counter()
    for pid, a in actions:
        t = _tier_for(pid)
        tier_counts[t] += 1
        if a.get("post_decision") == "DRAFT" and a.get("post_draft"):
            tier_drafts[t] += 1
        if a.get("reply_draft"):
            tier_replies[t] += 1
        if a.get("upvote"):
            tier_upvotes[t] += 1
    print("=== PER-FOLLOWER-TIER RATES ===")
    print(f"  {'tier':<14s} {'n_items':>9s} {'upvote':>8s} {'reply':>8s} {'draft':>8s}")
    tier_order = ["sub_1k", "micro", "mid", "macro", "mega"]
    for t in tier_order:
        if t not in tier_counts:
            continue
        n = tier_counts[t]
        print(f"  {t:<14s} {n:>9d} {100*tier_upvotes[t]/n:>7.2f}% "
              f"{100*tier_replies[t]/n:>7.2f}% {100*tier_drafts[t]/n:>7.2f}%")


if __name__ == "__main__":
    main()
