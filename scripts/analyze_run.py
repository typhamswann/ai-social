"""Quick analysis of an engagement run — for eyeballing voice-refactor quality.

Usage: python scripts/analyze_run.py [date]
"""
from __future__ import annotations

import collections
import json
import random
import sys
from pathlib import Path


def main(date: str = "2026-04-30") -> None:
    root = Path(__file__).resolve().parent.parent
    eng_dir = root / "data" / "engagement" / date
    if not eng_dir.exists():
        print(f"no engagement dir at {eng_dir}")
        return

    n_files = 0
    n_items = n_relevant = n_upvote = n_repost = n_save = n_reply = 0
    n_draft_kept = n_draft_killed = n_pass = 0
    genres_kept = collections.Counter()
    genres_killed = collections.Counter()
    frame_counts = collections.Counter()
    drafts_kept: list[tuple[str, str, str]] = []
    drafts_killed: list[tuple[str, list[str]]] = []
    audit_kill_reasons = collections.Counter()
    voice_check_off = 0
    lex_audit_kills = 0

    for jsonl in sorted(eng_dir.glob("p_*.jsonl")):
        n_files += 1
        for line in jsonl.read_text().splitlines():
            if not line.strip():
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            n_items += 1
            if d.get("triage_relevant"):
                n_relevant += 1
            if d.get("upvote"):
                n_upvote += 1
            if d.get("repost"):
                n_repost += 1
            if d.get("save"):
                n_save += 1
            if d.get("reply_draft"):
                n_reply += 1
            decision = d.get("post_decision")
            if decision == "DRAFT" and d.get("post_draft"):
                n_draft_kept += 1
                genres_kept[d.get("post_genre", "?")] += 1
                frame_counts[d.get("post_frame", "?")] += 1
                drafts_kept.append(
                    (d.get("post_genre", "?"), d.get("post_frame", "?"), d["post_draft"])
                )
            elif decision == "DRAFT" and not d.get("post_draft"):
                n_draft_killed += 1
                genres_killed[d.get("post_genre", "?")] += 1
                notes = d.get("notes", [])
                drafts_killed.append((d.get("post_genre", "?"), notes))
                # categorize kill reason
                for n in notes:
                    if "voice_check: OFF" in n:
                        voice_check_off += 1
                        audit_kill_reasons["voice_check"] += 1
                        break
                    elif "lexical_audit" in n:
                        lex_audit_kills += 1
                        audit_kill_reasons["lex_audit"] += 1
                        break
            elif decision == "PASS":
                n_pass += 1

    print(f"=== engagement run {date} ===")
    print(f"  personas:        {n_files}")
    print(f"  items:           {n_items:,}")
    print()
    print(f"  triage relevant: {n_relevant:,} ({100*n_relevant/max(n_items,1):.1f}%)  [target ~10-20%]")
    print(f"  upvote:          {n_upvote:,} ({100*n_upvote/max(n_items,1):.2f}%)  [target ~5%]")
    print(f"  repost:          {n_repost:,} ({100*n_repost/max(n_items,1):.2f}%)  [target ~1%]")
    print(f"  save:            {n_save:,} ({100*n_save/max(n_items,1):.2f}%)")
    print(f"  reply:           {n_reply:,} ({100*n_reply/max(n_items,1):.2f}%)  [target ~1%]")
    print(f"  post draft kept: {n_draft_kept:,} ({100*n_draft_kept/max(n_items,1):.2f}%)  [target ~0.5%]")
    print(f"  post draft killed by audit: {n_draft_killed:,}")
    print(f"  post PASS (friction returned PASS): {n_pass:,}")
    print()
    print(f"  audit kill reasons: {dict(audit_kill_reasons)}")
    print(f"  genre breakdown (kept): {dict(genres_kept)}")
    print(f"  frame breakdown (kept): {dict(frame_counts)}")
    print()

    # Random sample of 30 drafts across genres
    print(f"=== sample of {min(30, len(drafts_kept))} kept drafts (random) ===")
    random.seed(42)
    sample = random.sample(drafts_kept, k=min(30, len(drafts_kept)))
    for g, f, t in sample:
        print(f"  [{g}|{f}] {t[:300]}")
    print()

    # Per-genre samples
    print(f"=== per-genre samples (3 each) ===")
    by_genre: dict[str, list[tuple[str, str]]] = collections.defaultdict(list)
    for g, f, t in drafts_kept:
        by_genre[g].append((f, t))
    for g in sorted(by_genre.keys()):
        print(f"\n## {g} ({len(by_genre[g])})")
        for f, t in by_genre[g][:3]:
            print(f"  [{f}] {t[:300]}")


if __name__ == "__main__":
    date = sys.argv[1] if len(sys.argv) > 1 else "2026-04-30"
    main(date)
