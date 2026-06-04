"""Impact report for the universal trigger-media attachment.

Shows how the SAME 50 personas' draft distribution shifts when screenshots
are attached via the universal post-draft hook rather than via the
(removed) article_share / tweet_screenshot genres.

Usage:
  python scripts/report_trigger_media_impact.py
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENG = ROOT / "data" / "engagement"

V11 = ENG / "2026-05-10_cohort_wm50_v11_corrected"
V10 = ENG / "2026-05-10_cohort_wm50_v10_media"
BASELINE = ENG / "2026-05-10_postcap_wm50"


def collect(cdir: Path) -> dict:
    out = {
        "personas": 0, "items": 0, "drafts": 0,
        "by_genre": Counter(),
        "by_frame": Counter(),
        "media_attached": 0,
        "by_variant": Counter(),
        "trigger_media_attached": 0,
        "by_genre_with_media": Counter(),
        "by_genre_without_media": Counter(),
    }
    if not cdir.exists():
        return out
    for jf in sorted(cdir.glob("*.jsonl")):
        out["personas"] += 1
        for line in jf.read_text().splitlines():
            if not line.strip():
                continue
            try:
                a = json.loads(line)
            except Exception:
                continue
            out["items"] += 1
            if a.get("post_decision") == "DRAFT" and a.get("post_draft"):
                out["drafts"] += 1
                g = a.get("post_genre") or "?"
                out["by_genre"][g] += 1
                out["by_frame"][a.get("post_frame") or "?"] += 1
                m = a.get("media") or {}
                if m and m.get("kind"):
                    out["media_attached"] += 1
                    out["by_variant"][m.get("variant", "?")] += 1
                    if m.get("trigger_screenshot"):
                        out["trigger_media_attached"] += 1
                    out["by_genre_with_media"][g] += 1
                else:
                    out["by_genre_without_media"][g] += 1
    return out


def fmt_section(label: str, s: dict, drafts_ref: int | None = None) -> str:
    lines = [f"## {label}", ""]
    lines.append(f"  personas: {s['personas']}    items: {s['items']:,}    drafts: {s['drafts']}")
    if s["drafts"]:
        share = s["media_attached"] / s["drafts"]
        trig = s["trigger_media_attached"] / s["drafts"]
        lines.append(f"  drafts with attached media: {s['media_attached']} ({share:.0%})")
        lines.append(f"    of which trigger-shots: {s['trigger_media_attached']} ({trig:.0%})")
    lines.append("")
    lines.append("  genre distribution:")
    total = s["drafts"] or 1
    for g, n in s["by_genre"].most_common():
        with_m = s["by_genre_with_media"].get(g, 0)
        marker = "📷" if with_m else "  "
        lines.append(f"    {marker}  {g:22} {n:3} ({n/total:.0%})  media:{with_m}")
    lines.append("")
    if s["by_variant"]:
        lines.append("  media variants:")
        for v, n in s["by_variant"].most_common():
            lines.append(f"    {v:25} {n}")
    return "\n".join(lines)


def main() -> None:
    v11 = collect(V11)
    v10 = collect(V10)
    base = collect(BASELINE)
    print(fmt_section("V11 (CORRECTED — universal trigger-media)", v11))
    print()
    print(fmt_section("V10 (article_share/tweet_screenshot genres — REJECTED)", v10))
    print()
    print(fmt_section("BASELINE (no media-genre work)", base))


if __name__ == "__main__":
    main()
