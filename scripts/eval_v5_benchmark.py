"""
Evaluate the v5 stream against the hand-built ideal-source benchmark.

For each of the 12 benchmark personas, computes:
  - tier-weighted recall of benchmark sources at each pipeline stage
  - benchmark-source coverage of stream items
  - anti-recommendation hit rate (sources we said are wrong)
  - per-persona one-line funnel summary

Stages:
  S = source_dist (subscription assignments)
  B = stream (100 items presented)
  T = triage_pass
  E = engaged (upvote/repost/save/reply)
  D = drafts (post or quote)

Usage:
  python3 scripts/eval_v5_benchmark.py [streams_dir] [eng_dir]

Defaults to the v5 cohort dirs.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from v5_benchmark_honest import (
    BENCHMARK_HONEST as BENCHMARK,
    benchmark_match, anti_match,
)  # noqa: E402
from v5_benchmark import family_of  # noqa: E402

PERSONAS_DIR = ROOT / "personas"


def jliter(p: Path):
    if not p.exists():
        return
    with p.open() as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                yield json.loads(ln)


def jload(p: Path):
    return json.loads(p.read_text())


def per_persona_eval(pid: str, streams_dir: Path, eng_dir: Path) -> dict:
    bm = BENCHMARK[pid]
    ideal = {sid: tier for sid, tier, _ in bm["ideal"]}

    # tiers totals
    tier_counts = Counter(t for _, t, _ in bm["ideal"])

    # Stage S: source_dist
    sd_path = PERSONAS_DIR / pid / "source_dist.json"
    source_dist = jload(sd_path) if sd_path.exists() else {}

    # Stage B: stream
    stream = list(jliter(streams_dir / f"{pid}.jsonl"))
    eng = list(jliter(eng_dir / f"{pid}.jsonl"))
    eng_by_id = {r["item_id"]: r for r in eng}

    # Joined helpers
    triage_pass_rows = []
    engaged_rows = []
    draft_rows = []
    for s in stream:
        e = eng_by_id.get(s["item_id"])
        if not e:
            continue
        if e.get("triage_relevant"):
            triage_pass_rows.append(s)
        if (
            e.get("upvote") or e.get("repost") or e.get("save")
            or e.get("reply_draft")
        ):
            engaged_rows.append(s)
        if e.get("post_draft") or e.get("quote_draft"):
            draft_rows.append(s)

    # ---- Tier-weighted recall: did the benchmark source appear at all in stage? ----
    def recall_by_tier(stage_sources: set[str]) -> dict[int, tuple[int, int]]:
        out: dict[int, tuple[int, int]] = {}
        by_tier: dict[int, list[str]] = defaultdict(list)
        for sid, tier, _ in bm["ideal"]:
            by_tier[tier].append(sid)
        for tier, sids in by_tier.items():
            present = sum(1 for s in sids if s in stage_sources)
            out[tier] = (present, len(sids))
        return out

    def stage_source_set(rows: list[dict]) -> set[str]:
        return {r.get("source_id") for r in rows if r.get("source_id")}

    s_set = set(source_dist.keys())
    b_set = stage_source_set(stream)
    t_set = stage_source_set(triage_pass_rows)
    e_set = stage_source_set(engaged_rows)
    d_set = stage_source_set(draft_rows)

    # ---- Item-level: what fraction of items in each stage came from benchmark? ----
    def item_match_stats(rows: list[dict]) -> dict:
        n = len(rows)
        if n == 0:
            return {
                "n": 0, "hit": 0, "frac": 0.0, "tier_weighted": 0.0,
                "anti_hit": 0, "anti_frac": 0.0,
            }
        hit, anti_hit = 0, 0
        weighted = 0.0
        for r in rows:
            sid = r.get("source_id", "")
            tier, _ = benchmark_match(pid, sid)
            if tier > 0:
                hit += 1
                weighted += tier
            if anti_match(pid, sid):
                anti_hit += 1
        return {
            "n": n, "hit": hit, "frac": hit / n,
            "tier_weighted": weighted / n,  # 0..3
            "anti_hit": anti_hit, "anti_frac": anti_hit / n,
        }

    # Synthetic "stream rows" view for source_dist (count once per source)
    sd_pseudo = [{"source_id": sid} for sid in source_dist]

    return {
        "pid": pid,
        "title": bm["title"],
        "tier_counts": dict(tier_counts),
        "n_ideal": len(ideal),
        "recall": {
            "source_dist": recall_by_tier(s_set),
            "stream":      recall_by_tier(b_set),
            "triage":      recall_by_tier(t_set),
            "engaged":     recall_by_tier(e_set),
            "drafts":      recall_by_tier(d_set),
        },
        "item_stats": {
            "source_dist": item_match_stats(sd_pseudo),
            "stream":      item_match_stats(stream),
            "triage":      item_match_stats(triage_pass_rows),
            "engaged":     item_match_stats(engaged_rows),
            "drafts":      item_match_stats(draft_rows),
        },
        "stream_top_sources": Counter(r.get("source_id", "") for r in stream).most_common(10),
        "engaged_sources": Counter(r.get("source_id", "") for r in engaged_rows).most_common(10),
        "draft_sources": [(r.get("source_id"), r.get("title") or r.get("body_snippet","")[:60]) for r in draft_rows],
        "via_breakdown": Counter(r.get("via", "") for r in stream),
    }


def render(rows: list[dict]) -> str:
    out = []
    out.append("# v5 stream eval vs hand-built benchmark (12 personas)")
    out.append("")
    out.append("Streams: `2026-05-07_cohort_run50_v5/`. Engagement: same.")
    out.append("")
    out.append("Tier weights: ★★★=3 (identity match), ★★=2 (high-affinity), ★=1 (periphery).")
    out.append("")

    # ---- Per-persona block ----
    for r in rows:
        out.append(f"\n## {r['pid']} — {r['title']}")

        out.append("\n### Source recall (presence of benchmark sources at stage)")
        out.append("```")
        out.append(f"  {'stage':<14} {'★★★':>10} {'★★':>10} {'★':>10}")
        tc = r["tier_counts"]
        for stage in ("source_dist", "stream", "triage", "engaged", "drafts"):
            row = r["recall"][stage]
            cells = []
            for tier in (3, 2, 1):
                present, total = row.get(tier, (0, tc.get(tier, 0)))
                cells.append(f"{present:>2}/{total:<3}({(present/total*100 if total else 0):>3.0f}%)")
            out.append(f"  {stage:<14} {cells[0]:>10} {cells[1]:>10} {cells[2]:>10}")
        out.append("```")

        out.append("\n### Item-level benchmark fit at each stage")
        out.append("```")
        out.append(f"  {'stage':<14} {'n':>4} {'bench%':>8} {'anti%':>7} {'tier_w':>7}")
        for stage in ("source_dist", "stream", "triage", "engaged", "drafts"):
            s = r["item_stats"][stage]
            out.append(
                f"  {stage:<14} {s['n']:>4} "
                f"{s['frac']*100:>7.1f}% {s['anti_frac']*100:>6.1f}% "
                f"{s['tier_weighted']:>7.2f}"
            )
        out.append("```")
        out.append(
            f"\n  via breakdown of stream: "
            + "  ".join(f"{k}={v}" for k, v in r["via_breakdown"].most_common())
        )

        # Top sources actually surfaced
        out.append("\n### Top 10 actual stream sources (with benchmark tier)")
        out.append("```")
        for sid, n in r["stream_top_sources"]:
            tier, note = benchmark_match(r["pid"], sid)
            anti = anti_match(r["pid"], sid)
            tag = ""
            if tier == 3: tag = " ★★★"
            elif tier == 2: tag = " ★★"
            elif tier == 1: tag = " ★"
            elif anti: tag = " [ANTI]"
            out.append(f"  {n:>3}  {sid:<55}{tag}")
        out.append("```")

        if r["draft_sources"]:
            out.append("\n### Draft sources")
            out.append("```")
            for sid, body in r["draft_sources"]:
                tier, _ = benchmark_match(r["pid"], sid or "")
                anti = anti_match(r["pid"], sid or "")
                tag = ("★★★" if tier == 3 else "★★" if tier == 2
                       else "★" if tier == 1 else "[ANTI]" if anti else "[off-bench]")
                out.append(f"  {tag:<7} {sid}  | {body[:70]}")
            out.append("```")

    # ---- Aggregate ----
    out.append("\n\n## Aggregate across all 12 personas")
    out.append("")

    # Average tier-weighted item score per stage
    out.append("### Average tier-weighted item score (0..3) per stage")
    out.append("```")
    out.append(f"  {'stage':<14} {'mean':>6} {'median':>7} {'best':>5} {'worst':>6}")
    for stage in ("source_dist", "stream", "triage", "engaged", "drafts"):
        vals = [r["item_stats"][stage]["tier_weighted"] for r in rows
                if r["item_stats"][stage]["n"] > 0]
        if not vals:
            out.append(f"  {stage:<14} (no items)")
            continue
        out.append(
            f"  {stage:<14} {mean(vals):>6.2f} {median(vals):>7.2f} "
            f"{max(vals):>5.2f} {min(vals):>6.2f}"
        )
    out.append("```")

    # Average benchmark recall per tier
    out.append("\n### Average benchmark-source recall by tier (presence in stream)")
    out.append("```")
    out.append(f"  {'tier':<10} {'src_dist':>8} {'stream':>8} {'triage':>8} {'engaged':>8} {'drafts':>7}")
    for tier in (3, 2, 1):
        cells = []
        for stage in ("source_dist", "stream", "triage", "engaged", "drafts"):
            ratios = []
            for r in rows:
                present, total = r["recall"][stage].get(tier, (0, 0))
                if total:
                    ratios.append(present / total)
            cells.append(mean(ratios) if ratios else 0.0)
        out.append(
            f"  {'★'*tier:<10} "
            + " ".join(f"{c*100:>7.1f}%" for c in cells)
        )
    out.append("```")

    # Anti-recommendation prevalence
    out.append("\n### Anti-recommended items (sources I said are wrong) — share of stage")
    out.append("```")
    out.append(f"  {'stage':<14} {'mean':>6} {'max_persona':>12}")
    for stage in ("stream", "triage", "engaged", "drafts"):
        vals = [(r["item_stats"][stage]["anti_frac"], r["pid"]) for r in rows
                if r["item_stats"][stage]["n"] > 0]
        if not vals:
            out.append(f"  {stage:<14} (no items)")
            continue
        m = mean(v for v, _ in vals)
        worst = max(vals, key=lambda x: x[0])
        out.append(f"  {stage:<14} {m*100:>5.1f}% {worst[1]+'='+f'{worst[0]*100:.0f}%':>12}")
    out.append("```")

    return "\n".join(out)


def main(streams_dir: str | None = None, eng_dir: str | None = None,
         out_path: str | None = None) -> None:
    sd = Path(streams_dir) if streams_dir else ROOT / "streams/2026-05-07_cohort_run50_v5"
    ed = Path(eng_dir) if eng_dir else ROOT / "data/engagement/2026-05-07_cohort_run50_v5"
    rows = []
    for pid in BENCHMARK:
        rows.append(per_persona_eval(pid, sd, ed))
    report = render(rows)
    if out_path:
        Path(out_path).write_text(report)
        print(f"[wrote {out_path}]")
    print(report)


if __name__ == "__main__":
    streams = sys.argv[1] if len(sys.argv) > 1 else None
    eng = sys.argv[2] if len(sys.argv) > 2 else None
    out = sys.argv[3] if len(sys.argv) > 3 else None
    main(streams, eng, out)
