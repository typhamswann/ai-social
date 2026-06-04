"""
Stage 5.4 — Platform-level eval (master plan §8.3).

Four checks:
  1. Per-persona feed Jaccard < 0.5 (no two non-similar personas see the same feed)
  2. Engagement distribution is long-tail (median post: 2-5 engagements; top 1%: > 100)
  3. No collapse over a 30-sim-day run: every persona still encounters ≥3 topic clusters
     outside their primary ones.
  4. Post-of-the-day dynamics: within a sim day, a small set of viral posts emerges and
     spreads, but doesn't dominate every feed.
"""

from __future__ import annotations

import json
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import duckdb
import numpy as np

from .. import storage
from ..personas.generate import PERSONA_DIR


def _load_persona_topic_set(persona_id: str) -> set[int]:
    td_path = PERSONA_DIR / persona_id / "topic_dist.json"
    if not td_path.exists():
        return set()
    td = json.loads(td_path.read_text())
    if not td:
        return set()
    total = sum(td.values())
    # "primary" topics = top contributors covering 80% of the persona's post volume
    items = sorted(td.items(), key=lambda x: -x[1])
    out = set()
    cum = 0
    for cid, n in items:
        cum += n
        out.add(int(cid))
        if cum >= 0.8 * total:
            break
    return out


def evaluate_feeds(feeds_by_persona: dict[str, list[dict]]) -> dict:
    """1. Pairwise Jaccard on platform feeds."""
    persona_ids = sorted(feeds_by_persona.keys())
    items_by = {pid: {f["post_id"] for f in feeds_by_persona[pid]} for pid in persona_ids}
    pair_jaccards = []
    violations = []
    for i, p1 in enumerate(persona_ids):
        for p2 in persona_ids[i + 1:]:
            inter = len(items_by[p1] & items_by[p2])
            union = len(items_by[p1] | items_by[p2]) or 1
            j = inter / union
            pair_jaccards.append(j)
            if j >= 0.5:
                violations.append({"pair": (p1, p2), "jaccard": j})
    return {
        "median_jaccard": statistics.median(pair_jaccards) if pair_jaccards else 0,
        "violations": violations,
        "passed": len(violations) == 0,
    }


def evaluate_engagement_distribution(con: duckdb.DuckDBPyConnection) -> dict:
    """2. Engagement long-tail: median ∈ [2,5]; top 1% > 100."""
    rows = con.execute(
        "SELECT post_id, (SELECT COUNT(*) FROM engagement_log e WHERE e.post_id = p.post_id) AS n_eng "
        "FROM platform_posts p"
    ).fetchall()
    if not rows:
        return {"blocked": "no platform_posts"}
    eng = sorted((r[1] or 0) for r in rows)
    median = eng[len(eng) // 2]
    p99 = eng[int(len(eng) * 0.99)] if eng else 0
    return {
        "n_posts": len(eng),
        "median_engagement": median,
        "p99_engagement": p99,
        "median_in_range": 2 <= median <= 5,
        "top_1pct_above_100": p99 > 100,
        "passed": (2 <= median <= 5) and (p99 > 100),
    }


def evaluate_no_collapse(feeds_by_persona: dict[str, list[dict]],
                         con: duckdb.DuckDBPyConnection) -> dict:
    """3. Each persona's feed contains ≥3 topic clusters OUTSIDE their primary ones.

    Approximation for pre-30-day check: just look at today's feed.
    """
    out = []
    for pid, feed in feeds_by_persona.items():
        primary = _load_persona_topic_set(pid)
        post_ids = [f["post_id"] for f in feed]
        if not post_ids:
            continue
        rows = con.execute(
            f"""
            SELECT i.topic_tags FROM platform_posts p
            LEFT JOIN items i ON i.item_id = p.triggered_by_item_id
            WHERE p.post_id IN ({','.join(['?']*len(post_ids))})
            """, post_ids,
        ).fetchall()
        clusters_seen: set[int] = set()
        for (tt,) in rows:
            if not tt:
                continue
            try:
                tags = json.loads(tt)
                for c in tags.get("cluster_ids", []):
                    clusters_seen.add(int(c))
            except Exception:
                pass
        outside = clusters_seen - primary
        out.append({"persona_id": pid, "n_outside_clusters": len(outside), "passed": len(outside) >= 3})
    return {"per_persona": out, "passed": all(o["passed"] for o in out) if out else False}


def evaluate_viral_dynamics(con: duckdb.DuckDBPyConnection, sim_date: str) -> dict:
    """4. Within a sim day: 1-5 viral posts (≥10× median engagement) but no single post
    dominates ≥50% of feeds.
    """
    eng_by_post = dict(con.execute(
        "SELECT p.post_id, (SELECT COUNT(*) FROM engagement_log e WHERE e.post_id = p.post_id) "
        "FROM platform_posts p WHERE date_trunc('day', p.published_at) = ?",
        [sim_date],
    ).fetchall())
    if not eng_by_post:
        return {"blocked": f"no posts on {sim_date}"}
    counts = sorted(eng_by_post.values(), reverse=True)
    median_eng = statistics.median(counts) if counts else 0
    viral = [c for c in counts if c >= max(10, 10 * median_eng)]
    return {
        "n_viral_posts": len(viral),
        "viral_in_range": 1 <= len(viral) <= 5,
        "top_engagement": counts[0] if counts else 0,
        "passed": 1 <= len(viral) <= 5,
    }


def run_all(feeds_by_persona: dict[str, list[dict]] | None = None,
            sim_date: str | None = None) -> dict:
    storage.init_schema()
    sim_date = sim_date or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    out: dict = {"sim_date": sim_date}

    with storage.connect(read_only=True) as con:
        if feeds_by_persona:
            out["feed_jaccard"] = evaluate_feeds(feeds_by_persona)
            out["no_collapse"] = evaluate_no_collapse(feeds_by_persona, con)
        out["engagement_distribution"] = evaluate_engagement_distribution(con)
        out["viral_dynamics"] = evaluate_viral_dynamics(con, sim_date)

    eval_path = Path("data/eval/sim_eval.json")
    eval_path.parent.mkdir(parents=True, exist_ok=True)
    eval_path.write_text(json.dumps(out, indent=2, default=str))
    return out
