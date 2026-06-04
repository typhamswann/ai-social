"""Impact report for the article_share + tweet_screenshot integration.

Compares the new cohort (after) against the most-recent previous worldmodel50
cohort (before) to show the shift in genre / frame / media distribution.

Usage:
  python scripts/report_media_genres_impact.py \
      --after 2026-05-10_cohort_wm50_v8_media \
      --before 2026-05-10_cohort_worldmodel50_v5_noeng \
      --out data/eval/media_genres_impact_2026-05-11.md
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENG_DIR = ROOT / "data" / "engagement"


def collect(cohort_dir: Path) -> dict:
    """Walk a cohort's JSONL outputs and aggregate decision stats."""
    out = {
        "personas": 0,
        "items": 0,
        "triage_relevant": 0,
        "upvote": 0,
        "reply": 0,
        "post_draft": 0,
        "post_pass": 0,
        "post_by_genre": Counter(),
        "post_by_frame": Counter(),
        "post_by_media_variant": Counter(),
        "media_kinds": Counter(),
        "media_render_failures": Counter(),
        "sample_drafts": [],   # cap at 25 per cohort
    }
    for jf in sorted(cohort_dir.glob("*.jsonl")):
        out["personas"] += 1
        for line in jf.read_text().splitlines():
            if not line.strip():
                continue
            try:
                a = json.loads(line)
            except Exception:
                continue
            out["items"] += 1
            if a.get("triage_relevant"):
                out["triage_relevant"] += 1
            if a.get("upvote"):
                out["upvote"] += 1
            if a.get("reply_draft"):
                out["reply"] += 1
            if a.get("post_decision") == "PASS":
                out["post_pass"] += 1
            if a.get("post_decision") == "DRAFT" and a.get("post_draft"):
                out["post_draft"] += 1
                out["post_by_genre"][a.get("post_genre") or "?"] += 1
                out["post_by_frame"][a.get("post_frame") or "?"] += 1
                media = a.get("media") or {}
                if media:
                    out["media_kinds"][media.get("kind") or "?"] += 1
                    variant = media.get("variant") or "?"
                    out["post_by_media_variant"][variant] += 1
                else:
                    out["post_by_media_variant"]["(text only)"] += 1
                for note in (a.get("notes") or []):
                    if "render failed" in note or "render: " in note.lower():
                        # capture the first 80 chars of the failure category
                        bucket = note.split(":", 1)[0][:60]
                        out["media_render_failures"][bucket] += 1
                if len(out["sample_drafts"]) < 25:
                    out["sample_drafts"].append({
                        "persona": jf.stem,
                        "genre": a.get("post_genre"),
                        "frame": a.get("post_frame"),
                        "body": (a.get("post_draft") or "")[:240],
                        "media": media,
                    })
    return out


def pct(n: int, total: int) -> str:
    if total == 0:
        return "0.0%"
    return f"{100 * n / total:.2f}%"


def render_section(label: str, stats: dict) -> str:
    lines = [f"## {label}", ""]
    lines.append(f"- personas: **{stats['personas']}**")
    lines.append(f"- items processed: **{stats['items']:,}**")
    lines.append(f"- post drafts: **{stats['post_draft']}** ({pct(stats['post_draft'], stats['items'])})")
    lines.append(f"- triage_relevant: {stats['triage_relevant']} ({pct(stats['triage_relevant'], stats['items'])})")
    lines.append("")

    lines.append("### Posts by genre")
    lines.append("| genre | count | % of drafts |")
    lines.append("|---|---:|---:|")
    for genre, n in stats["post_by_genre"].most_common():
        lines.append(f"| `{genre}` | {n} | {pct(n, stats['post_draft'])} |")
    lines.append("")

    lines.append("### Posts by frame")
    for frame, n in stats["post_by_frame"].most_common():
        lines.append(f"- Frame {frame}: **{n}** ({pct(n, stats['post_draft'])})")
    lines.append("")

    lines.append("### Posts by media variant")
    lines.append("| variant | count |")
    lines.append("|---|---:|")
    for v, n in stats["post_by_media_variant"].most_common():
        lines.append(f"| `{v}` | {n} |")
    lines.append("")

    if stats["media_render_failures"]:
        lines.append("### Media render failure buckets")
        for bucket, n in stats["media_render_failures"].most_common():
            lines.append(f"- {bucket}: {n}")
        lines.append("")

    return "\n".join(lines)


def render_samples(label: str, stats: dict, *, only_media: bool = True,
                    cap: int = 8) -> str:
    lines = [f"## Sample {label} drafts" + (" (media-bearing)" if only_media else ""), ""]
    rows = [d for d in stats["sample_drafts"]
            if (not only_media) or (d.get("media") and d["media"].get("kind"))]
    for d in rows[:cap]:
        variant = (d.get("media") or {}).get("variant", "")
        path = (d.get("media") or {}).get("path", "")
        lines.append(f"**{d['genre']} / frame {d['frame']}** — `{d['persona']}`"
                     + (f" · {variant}" if variant else ""))
        lines.append("")
        lines.append("> " + d["body"].replace("\n", "\n> "))
        if path:
            lines.append("")
            lines.append(f"`{path}`")
        lines.append("")
        lines.append("---")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--after", required=True, help="cohort dir name under data/engagement/")
    ap.add_argument("--before", required=True)
    ap.add_argument("--out", default=None, help="write markdown to this path")
    args = ap.parse_args()

    after_dir = ENG_DIR / args.after
    before_dir = ENG_DIR / args.before
    assert after_dir.exists(), f"no such cohort: {after_dir}"
    assert before_dir.exists(), f"no such cohort: {before_dir}"

    print(f"after:  {after_dir.name}")
    after = collect(after_dir)
    print(f"before: {before_dir.name}")
    before = collect(before_dir)

    md = []
    md.append(f"# article_share + tweet_screenshot — impact report")
    md.append("")
    md.append(f"After: `{args.after}`  /  Before: `{args.before}`")
    md.append("")
    md.append("---")
    md.append("")
    md.append(render_section("AFTER (new integration)", after))
    md.append("---")
    md.append("")
    md.append(render_section("BEFORE (baseline)", before))
    md.append("---")
    md.append("")
    md.append(render_samples("AFTER", after, only_media=True, cap=10))

    output = "\n".join(md)
    if args.out:
        Path(args.out).write_text(output)
        print(f"wrote: {args.out}")
    else:
        print(output)


if __name__ == "__main__":
    main()
