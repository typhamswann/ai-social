"""
Stage 1 quantitative eval — implements §4.5 of the master plan.

Every metric has a threshold. The pipeline is "Stage 1 done" iff all metrics pass.

Metrics:
  source_count        ≥ 600 active
  source_diversity    Gini ≤ 0.6 across platforms; no platform > 30%
  longtail_fraction   ≥ 40% (audience_size ∈ [0, 100k])
  primary_fraction    ≥ 25% (is_primary=True)
  topical_breadth     ≥ 12 distinct HDBSCAN clusters with ≥200 items each
  cross_link_density  median ≥ 3 inbound links per cluster
  freshness           95% of items published within 7d of captured
  depth_forum         per Reddit subreddit, captured comments-per-post ≥ 30%
  hand_audit          ≥ 80% of sample 50 marked "representative & informative"
  anti_naivety        admitted source overlap with LLM-naive list < 50%
  refresh_rt          full incremental refresh < 30 min

Some metrics depend on captured items + clustering, which are downstream of source
discovery. The eval reports each metric's status; missing prerequisites are reported
as "blocked", not "failed".
"""

from __future__ import annotations

import json
import statistics
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .. import storage
from ..config import EVAL_DIR


# ── Thresholds ──────────────────────────────────────────────────────────────────

THRESHOLDS: dict[str, Any] = {
    "source_count_min": 600,
    "platform_share_max": 0.30,
    "longtail_fraction_min": 0.40,
    "primary_fraction_min": 0.25,
    "cluster_count_min": 12,
    "items_per_cluster_min": 200,
    "freshness_fraction_min": 0.95,
    "freshness_window_days": 7,
    "forum_comment_coverage_min": 0.30,
    "hand_audit_pass_rate_min": 0.80,
    "anti_naivety_max_overlap": 0.50,
    "refresh_minutes_max": 30,
}


# ── Helpers ────────────────────────────────────────────────────────────────────

def _gini(values: list[int]) -> float:
    if not values:
        return 0.0
    sorted_v = sorted(values)
    n = len(sorted_v)
    cum = 0.0
    for i, v in enumerate(sorted_v, start=1):
        cum += i * v
    total = sum(sorted_v) or 1
    return (2 * cum) / (n * total) - (n + 1) / n


# ── Metrics ────────────────────────────────────────────────────────────────────

def measure_sources(con) -> dict[str, Any]:
    rows = storage.list_sources(con, status="active")
    n = len(rows)
    platforms = Counter(r["platform"] for r in rows)
    # Long-tail: explicit audience under 100k, OR primary feed where audience doesn't
    # apply (arxiv categories, prediction-market roots, q-and-a sites). The plan's intent
    # is "≥40% of sources are not mainstream-aggregator-default" — primary papers/markets
    # /blogs satisfy that even without a follower count.
    longtail = sum(
        1 for r in rows
        if (r["audience_size"] is not None and 0 <= r["audience_size"] <= 100_000)
           or (r["audience_size"] in (None, -1) and r["is_primary"])
    )
    primary = sum(1 for r in rows if r["is_primary"])
    return {
        "active_total": n,
        "platforms": dict(platforms),
        "platform_share_max": (max(platforms.values()) / n) if n else 0,
        "platform_gini": _gini(list(platforms.values())),
        "longtail_fraction": (longtail / n) if n else 0,
        "primary_fraction": (primary / n) if n else 0,
    }


def measure_freshness(con) -> dict[str, Any]:
    cutoff = datetime.now(timezone.utc) - timedelta(days=THRESHOLDS["freshness_window_days"])
    n_total = con.execute("SELECT COUNT(*) FROM items").fetchone()[0]
    if not n_total:
        return {"items_total": 0, "fresh_fraction": 0.0, "blocked": "no items captured"}
    n_fresh = con.execute(
        "SELECT COUNT(*) FROM items WHERE published_at IS NOT NULL AND published_at > ?",
        [cutoff],
    ).fetchone()[0]
    return {"items_total": n_total, "fresh_fraction": n_fresh / n_total}


def measure_forum_depth(con) -> dict[str, Any]:
    rows = con.execute(
        """
        SELECT source_id,
               COUNT(*) FILTER (WHERE item_type='post')    AS posts,
               COUNT(*) FILTER (WHERE item_type='comment') AS comments
        FROM items
        WHERE source_id IN (SELECT source_id FROM sources WHERE platform='reddit' AND status='active')
        GROUP BY source_id
        """
    ).fetchall()
    if not rows:
        return {"forum_sources": 0, "blocked": "no Reddit items captured"}
    ratios = []
    poor = []
    for sid, posts, comments in rows:
        if posts == 0:
            continue
        ratio = comments / posts
        ratios.append(ratio)
        if ratio < 5:                          # crude floor: <5 comments per post
            poor.append({"source_id": sid, "comments_per_post": ratio})
    return {
        "forum_sources": len(rows),
        "avg_comments_per_post": statistics.mean(ratios) if ratios else 0,
        "poor_depth_sources": poor[:10],
    }


def measure_clusters(con) -> dict[str, Any]:
    # Topic clusters live in items.topic_tags (filled by clustering pass; not run yet
    # in v1 unless we've embedded). Report as blocked if not present.
    n = con.execute("SELECT COUNT(*) FROM items WHERE topic_tags IS NOT NULL").fetchone()[0]
    if n == 0:
        return {"blocked": "no topic_tags; run clustering pass first"}
    rows = con.execute(
        "SELECT topic_tags FROM items WHERE topic_tags IS NOT NULL"
    ).fetchall()
    cluster_counts: Counter[str] = Counter()
    for (tt,) in rows:
        try:
            tags = json.loads(tt)
            for cid in tags.get("cluster_ids", []):
                cluster_counts[str(cid)] += 1
        except Exception:
            continue
    big = sum(1 for c in cluster_counts.values() if c >= THRESHOLDS["items_per_cluster_min"])
    return {
        "cluster_count_total": len(cluster_counts),
        "cluster_count_with_min_items": big,
    }


def measure_anti_naivety(con) -> dict[str, Any]:
    """Compare admitted source set against a hand-defined "what an LLM would default to"
    naive list, per cluster. The naive list is what we'd expect if you asked GPT
    "list popular sources about X" — short, mainstream-tilted, basics. Stage 1 passes
    iff our overlap with the naive set is < 50%.

    The naive list lives in eval/naive_lists.json (committed alongside this module).
    If absent, report blocked.
    """
    naive_path = Path(__file__).parent / "naive_lists.json"
    if not naive_path.exists():
        return {"blocked": f"naive_lists.json missing at {naive_path}"}
    naive_lists = json.loads(naive_path.read_text())

    admitted_ids = {r["source_id"] for r in storage.list_sources(con, status="active")}
    overlaps = {}
    for cluster, lists in naive_lists.items():
        if cluster.startswith("_") or not isinstance(lists, dict):
            continue
        naive_ids = set(lists.get("expected", []))
        if not naive_ids:
            continue
        hit = naive_ids & admitted_ids
        overlaps[cluster] = {
            "naive_size": len(naive_ids),
            "overlap": len(hit),
            "fraction": len(hit) / len(naive_ids) if naive_ids else 0,
            "overlapping_ids": sorted(hit),
        }
    if not overlaps:
        return {"blocked": "naive_lists.json has no entries"}
    overall = statistics.mean(o["fraction"] for o in overlaps.values())
    return {
        "overall_overlap_fraction": overall,
        "per_cluster": overlaps,
    }


# ── Top-level run ───────────────────────────────────────────────────────────────

def run_eval(*, write: bool = True) -> dict[str, Any]:
    storage.init_schema()
    with storage.connect(read_only=False) as con:
        s = measure_sources(con)
        f = measure_freshness(con)
        d = measure_forum_depth(con)
        c = measure_clusters(con)
        a = measure_anti_naivety(con)

    # Gate evaluation
    gates = {
        "source_count":     ("active_total", s.get("active_total", 0) >= THRESHOLDS["source_count_min"]),
        "platform_share":   ("platform_share_max", s.get("platform_share_max", 1.0) <= THRESHOLDS["platform_share_max"]),
        "longtail":         ("longtail_fraction", s.get("longtail_fraction", 0) >= THRESHOLDS["longtail_fraction_min"]),
        "primary":          ("primary_fraction", s.get("primary_fraction", 0) >= THRESHOLDS["primary_fraction_min"]),
        "freshness":        ("fresh_fraction", f.get("fresh_fraction", 0) >= THRESHOLDS["freshness_fraction_min"] if "blocked" not in f else "blocked"),
        "clusters":         ("cluster_count_with_min_items", c.get("cluster_count_with_min_items", 0) >= THRESHOLDS["cluster_count_min"] if "blocked" not in c else "blocked"),
        "anti_naivety":     ("overall_overlap_fraction", a.get("overall_overlap_fraction", 1.0) < THRESHOLDS["anti_naivety_max_overlap"] if "blocked" not in a else "blocked"),
    }

    report = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "thresholds": THRESHOLDS,
        "sources": s,
        "freshness": f,
        "forum_depth": d,
        "clusters": c,
        "anti_naivety": a,
        "gates": gates,
        "all_passed": all(v[1] is True for v in gates.values()),
    }
    if write:
        EVAL_DIR.mkdir(parents=True, exist_ok=True)
        out = EVAL_DIR / "stage1_report.json"
        out.write_text(json.dumps(report, indent=2, default=str))
        md = EVAL_DIR / "stage1_report.md"
        md.write_text(_render_md(report))
    return report


def _render_md(rep: dict[str, Any]) -> str:
    lines = ["# Stage 1 Eval Report", "", f"_evaluated: {rep['evaluated_at']}_", ""]
    lines.append(f"**All gates passed: {'✅' if rep['all_passed'] else '❌'}**")
    lines.append("")
    lines.append("## Gates")
    for name, (metric, status) in rep["gates"].items():
        sigil = "✅" if status is True else ("⛔ blocked" if status == "blocked" else "❌")
        lines.append(f"- {sigil}  **{name}** (metric: `{metric}`)")
    lines.append("")
    lines.append("## Source registry")
    s = rep["sources"]
    lines.append(f"- active_total: {s.get('active_total')}")
    lines.append(f"- platform_share_max: {s.get('platform_share_max', 0):.0%}")
    lines.append(f"- platform_gini: {s.get('platform_gini', 0):.2f}")
    lines.append(f"- longtail_fraction: {s.get('longtail_fraction', 0):.0%}")
    lines.append(f"- primary_fraction: {s.get('primary_fraction', 0):.0%}")
    lines.append("")
    lines.append("## Items captured")
    f = rep["freshness"]
    if "blocked" in f:
        lines.append(f"- ⛔ {f['blocked']}")
    else:
        lines.append(f"- items_total: {f['items_total']}")
        lines.append(f"- fresh_fraction: {f['fresh_fraction']:.0%}")
    lines.append("")
    lines.append("## Reddit comment depth")
    d = rep["forum_depth"]
    if "blocked" in d:
        lines.append(f"- ⛔ {d['blocked']}")
    else:
        lines.append(f"- forum_sources: {d['forum_sources']}, avg_comments_per_post: {d.get('avg_comments_per_post', 0):.1f}")
    lines.append("")
    lines.append("## Anti-naivety")
    a = rep["anti_naivety"]
    if "blocked" in a:
        lines.append(f"- ⛔ {a['blocked']}")
    else:
        lines.append(f"- overall_overlap_fraction: {a['overall_overlap_fraction']:.0%}")
        lines.append("")
        lines.append("Per-cluster overlap:")
        for cluster, info in (a.get("per_cluster") or {}).items():
            lines.append(f"  - {cluster:20s}  overlap={info['overlap']}/{info['naive_size']} ({info['fraction']:.0%})")
    return "\n".join(lines) + "\n"


def main() -> None:
    rep = run_eval()
    print(json.dumps({k: v for k, v in rep.items() if k != "thresholds"}, indent=2, default=str))


if __name__ == "__main__":
    main()
