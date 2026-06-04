"""Enrich engagement_fingerprint.json with voice-shape signals derived
directly from the reply_corpus.jsonl (no Opus calls needed).

Adds:
  - empirical_max_reply_chars_d1: p75 character length of depth-1 cold
    replies (excluding @-mention prefixes). Used as a HARD length cap
    override in reply_router so simulator drafts don't run past the
    persona's actual reply lengths.
  - slang_signal: fraction of replies containing casual-internet slang
    ("bro", "lol", "lmao", "wtf", "nah", "ugh", "oof", "huh", "yo", "fr")
    after @-mention stripping. Surfaces persona-specific register.
  - lowercase_first_rate: fraction of replies whose first non-@ word
    starts with a lowercase letter. Captures the Twitter-Gen-Z register
    that uses all-lowercase throughout.
  - em_dash_rate: fraction of replies containing " — " or "—". Lets the
    simulator know whether THIS persona naturally uses em-dashes (if
    near-zero, we tell the model not to use them).
  - inline_emoji_rate: fraction of replies with at least one emoji-range
    char alongside text (not pure emoji — that's pure_react).
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from statistics import median, fmean

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PERSONA_DIR = PROJECT_ROOT / "personas_twitter"


_SLANG_RE = re.compile(
    r"\b(?:bro|lol|lmao|lmaoo+|lmfao|wtf|nah|ugh|oof|huh|yo|fr|tbh|imo|"
    r"ngl|wym|deadass|lowkey|highkey|af|ong|sus|cap|rizz|based|cope|hella|"
    r"mid|aight|smh|fyi|btw|jk|kek|lmk)\b",
    re.IGNORECASE,
)

_EM_DASH_RE = re.compile(r"[—–]|\s-\s")  # both em-dash and en-dash, plus space-hyphen-space

_AT_PREFIX_RE = re.compile(r"^(?:@\w+\s+)+")


def _strip_at(text: str) -> str:
    t = text or ""
    return _AT_PREFIX_RE.sub("", t).strip()


def _has_inline_emoji_with_text(t: str) -> bool:
    has_emoji = any(ord(c) >= 0x1F000 for c in t)
    has_text = any(c.isalpha() for c in t)
    return has_emoji and has_text


def _p75(xs: list[int]) -> int:
    if not xs: return 0
    s = sorted(xs)
    k = max(0, int(0.75 * (len(s) - 1)))
    return s[k]


def compute_voice_signals(persona_id: str, persona_dir: Path) -> dict:
    rc_path = persona_dir / persona_id / "reply_corpus.jsonl"
    if not rc_path.exists():
        return {}
    rows = []
    for line in rc_path.read_text().splitlines():
        if not line.strip(): continue
        try: rows.append(json.loads(line))
        except: pass
    if not rows: return {}

    own = (rows[0].get("author_handle") or "").lstrip("@").lower()

    # Separate by context
    d1_cold = []
    all_real = []  # for slang / register signals — include all non-self-thread
    for r in rows:
        text = r.get("text") or ""
        parent = r.get("inReplyToId")
        conv = r.get("conversationId")
        parent_user = (r.get("inReplyToUsername") or "").lstrip("@").lower()
        if parent_user == own:
            continue  # self-thread continuation
        all_real.append(text)
        if parent and conv and str(parent) == str(conv):
            d1_cold.append(text)

    # Length stats — strip @-mention prefix before measuring so we count
    # actual reply content, not the @-soup.
    d1_clean_lens = [len(_strip_at(t)) for t in d1_cold if _strip_at(t)]
    all_clean = [_strip_at(t) for t in all_real if _strip_at(t)]

    out: dict = {}
    out["empirical_max_reply_chars_d1"] = _p75(d1_clean_lens) if d1_clean_lens else None
    out["empirical_median_reply_chars_d1"] = int(median(d1_clean_lens)) if d1_clean_lens else None
    out["empirical_n_d1_chars"] = len(d1_clean_lens)

    # Slang
    slang_hits = sum(1 for t in all_clean if _SLANG_RE.search(t))
    out["slang_signal"] = round(slang_hits / max(1, len(all_clean)), 4)

    # Lowercase first
    def _starts_lower(t: str) -> bool:
        # First non-whitespace alphabetical char
        for c in t.strip():
            if c.isalpha():
                return c.islower()
        return False
    lower_hits = sum(1 for t in all_clean if _starts_lower(t))
    out["lowercase_first_rate"] = round(lower_hits / max(1, len(all_clean)), 4)

    # Em-dash usage
    em_hits = sum(1 for t in all_clean if _EM_DASH_RE.search(t))
    out["em_dash_rate"] = round(em_hits / max(1, len(all_clean)), 4)

    # Inline-emoji (emoji alongside text — NOT pure_react)
    emoji_hits = sum(1 for t in all_clean if _has_inline_emoji_with_text(t))
    out["inline_emoji_rate"] = round(emoji_hits / max(1, len(all_clean)), 4)

    return out


def update_fingerprint(persona_id: str, persona_dir: Path) -> dict:
    fp_path = persona_dir / persona_id / "engagement_fingerprint.json"
    if not fp_path.exists():
        return {"error": "no fingerprint"}
    fp = json.loads(fp_path.read_text())
    signals = compute_voice_signals(persona_id, persona_dir)
    if not signals:
        return {"error": "no corpus"}
    fp.setdefault("reply_voice_signals", {})
    fp["reply_voice_signals"].update(signals)
    fp_path.write_text(json.dumps(fp, indent=2))
    return signals


def main():
    pdir = DEFAULT_PERSONA_DIR
    pids = sorted([p.name for p in pdir.iterdir()
                    if p.is_dir() and p.name.startswith("p_")
                    and (p / "reply_corpus.jsonl").exists()])
    print(f"Enriching {len(pids)} personas with voice signals…")
    for pid in pids:
        out = update_fingerprint(pid, pdir)
        if out.get("error"):
            print(f"  {pid}: ERR {out['error']}")
            continue
        members = json.load(open(pdir / pid / "members.json"))
        handle = members[0].get("known_handles",{}).get("twitter","?")
        print(f"  @{handle:20s} d1_p75={out.get('empirical_max_reply_chars_d1')}c "
              f"slang={out.get('slang_signal'):.0%} "
              f"lower={out.get('lowercase_first_rate'):.0%} "
              f"em_dash={out.get('em_dash_rate'):.0%} "
              f"inline_emoji={out.get('inline_emoji_rate'):.0%}")


if __name__ == "__main__":
    main()
