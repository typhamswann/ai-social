"""
Run all the secondary ingestions in series after the main RSS/API ingest finishes.

Order matters: about-page extraction needs Substack sources admitted; podcast
transcripts and Reddit are independent; YouTube transcripts are tiny.
"""
from __future__ import annotations

import subprocess
import sys
import time


def run(cmd: list[str], label: str):
    print(f"\n{'='*70}\n[{label}] {' '.join(cmd)}\n{'='*70}")
    t0 = time.time()
    res = subprocess.run(cmd, capture_output=False)
    print(f"[{label}] exit={res.returncode}, took {time.time()-t0:.1f}s\n")
    return res.returncode


def main():
    PY = sys.executable

    # 1. Substack about-page harvest (cross-platform handles)
    run([PY, "-u", "-m", "scripts.substack_about_harvest"],
        "substack_about_harvest")

    # 2. Reddit comment scrape
    run([PY, "-u", "-m", "scripts.reddit_comment_scrape"],
        "reddit_comment_scrape")

    # 3. Podcast transcripts (Lex + YouTube auto-captions; skip Dwarkesh — covered by Substack RSS)
    run([PY, "-u", "-m", "scripts.podcast_transcripts", "--lex", "--youtube", "--limit", "60"],
        "podcast_transcripts")

    print("\n=== ALL SECONDARY INGESTS DONE ===")


if __name__ == "__main__":
    main()
