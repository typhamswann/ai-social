"""
Stage 5.1 — Bootstrap the follow graph from persona-pair interest similarity.

The follow graph is the structural backbone of the 50% follow-graph feed slot. Bootstrap
rule: each persona follows the top-K personas whose interest vectors are most similar
to theirs (cosine), with a soft cap so very-similar personas don't form a 100%
follower set among themselves (we want some breadth).

Realistic follower counts: median 50-150 per persona for our scale. Power-law-like:
some personas have 5x median, some have 0.3x.

Cross-cluster ties: we mandate that ≥ 20% of each persona's follows go to personas
whose primary topic cluster differs from their own — keeps the cascade model from
collapsing into within-cluster echo.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

import duckdb
import numpy as np

from .. import storage
from ..personas.generate import PERSONA_DIR
from .schema import init_sim_schema


def _load_personas() -> tuple[list[str], np.ndarray, list[int]]:
    """Returns (persona_ids, interest_vectors_normalized, primary_topic_per_persona)."""
    persona_ids = sorted(p.name for p in PERSONA_DIR.iterdir() if p.is_dir() and (p / "persona.md").exists())
    if not persona_ids:
        return [], np.zeros((0, 0)), []

    n_topics = 64
    vecs = np.zeros((len(persona_ids), n_topics), dtype=np.float32)
    primary = []
    for i, pid in enumerate(persona_ids):
        td_path = PERSONA_DIR / pid / "topic_dist.json"
        if not td_path.exists():
            primary.append(-1)
            continue
        td = json.loads(td_path.read_text())
        total = sum(td.values()) or 1
        biggest = max(td.items(), key=lambda x: x[1]) if td else (-1, 0)
        primary.append(int(biggest[0]))
        for k, v in td.items():
            cid = int(k)
            if 0 <= cid < n_topics:
                vecs[i, cid] = v / total

    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    vecs_norm = vecs / norms
    return persona_ids, vecs_norm, primary


def build_follow_graph(*, k_in_cluster: int = 12, k_cross_cluster: int = 4,
                       jitter: float = 0.1, write: bool = True) -> dict:
    """For each persona, follow K most-similar within-cluster personas and K most-similar
    cross-cluster personas (where 'cluster' = primary topic cluster).

    Adds `jitter` so the graph isn't deterministic — small random perturbations to
    similarity scores produce a slightly noisy follow set, matching real platforms.
    """
    init_sim_schema()
    persona_ids, vecs, primary = _load_personas()
    n = len(persona_ids)
    if n == 0:
        return {"blocked": "no personas"}

    sim = vecs @ vecs.T
    np.fill_diagonal(sim, -1)
    if jitter > 0:
        sim = sim + np.random.default_rng(42).normal(0, jitter, sim.shape).astype(np.float32)

    edges: list[tuple[str, str, float]] = []
    for i in range(n):
        # within-cluster
        same_cluster_mask = np.array([1 if (primary[j] == primary[i] and j != i) else 0 for j in range(n)])
        cross_cluster_mask = np.array([1 if (primary[j] != primary[i] and j != i) else 0 for j in range(n)])
        same_idx = np.argsort(-sim[i] * same_cluster_mask)[:k_in_cluster]
        cross_idx = np.argsort(-sim[i] * cross_cluster_mask)[:k_cross_cluster]
        for j in list(same_idx) + list(cross_idx):
            j = int(j)
            if not same_cluster_mask[j] and not cross_cluster_mask[j]:
                continue
            weight = float(sim[i, j])
            edges.append((persona_ids[i], persona_ids[j], max(0.0, weight)))

    if write:
        with storage.connect() as con:
            con.execute("DELETE FROM follow_graph")
            for f, fe, w in edges:
                con.execute(
                    "INSERT INTO follow_graph(follower_id, followee_id, weight) VALUES (?,?,?) "
                    "ON CONFLICT(follower_id, followee_id) DO UPDATE SET weight = excluded.weight",
                    [f, fe, w],
                )
            con.commit()

    out_degree = Counter(e[0] for e in edges)
    print(f"Built follow graph: {n} personas, {len(edges)} edges")
    print(f"  out-degree median: {sorted(out_degree.values())[len(out_degree)//2] if out_degree else 0}")
    return {"n_personas": n, "n_edges": len(edges), "out_degree": dict(out_degree)}


def get_followees(follower_id: str, *, limit: int | None = None) -> list[str]:
    """Return the persona_ids `follower_id` follows, ordered by edge weight desc."""
    sql = ("SELECT followee_id FROM follow_graph WHERE follower_id = ? "
            "ORDER BY weight DESC")
    if limit:
        sql += f" LIMIT {int(limit)}"
    with storage.connect(read_only=True) as con:
        rows = con.execute(sql, [follower_id]).fetchall()
    return [r[0] for r in rows]


def get_feed_for_persona(follower_id: str, *,
                          sim_date: str | None = None,
                          window_days: int = 7,
                          n_followees: int = 50,
                          n_posts_per_followee: int = 3,
                          include_unfollowed_top_authors: bool = True,
                          cohort: str | None = None,
                          followees_override: list[str] | None = None) -> list[dict]:
    """Return platform_posts the persona would see in their feed.

    Composed of recent posts (last `window_days`) authored by personas
    this persona follows, plus optionally a few high-engagement posts
    from outside their follow graph (the algorithmic-surfacing component).

    Cohort isolation:
      - `cohort`: when set, all returned posts are filtered to
        `metrics.cohort = ?`. Required for cohort-experiment Phase B so
        engagement stays within the cohort.
      - `followees_override`: replaces the follow_graph lookup with a
        caller-supplied set (e.g. all cohort members). For cohort runs the
        global follow graph is irrelevant — the cohort IS the network.

    Bounded to ~75 max items to keep Phase B per-persona cost predictable.
    """
    from datetime import datetime, timedelta
    if followees_override is not None:
        followees = [pid for pid in followees_override if pid != follower_id][:n_followees]
    else:
        followees = get_followees(follower_id, limit=n_followees)
    if not followees:
        return []
    placeholders = ",".join(["?"] * len(followees))
    # Exclude thread continuation posts from the feed: a thread is one
    # conceptual unit and Phase B should react to the head only, not
    # generate replies/QTs against every body tweet (which would clutter
    # the simulated platform with N replies per thread).
    #
    # Include item_type='quote' so cohort QTs (Phase B output) are
    # first-class citizens in subsequent waves' feeds — other personas
    # can like/reply/re-QT them, which produces real cascade dynamics
    # instead of QTs being write-only artifacts.
    #
    # Include item_type='reply' (2026-05-17 follow-on-reply system):
    # surfacing replies from followees lets the simulator generate
    # realistic depth-2+ chains. We cap at MAX_REPLY_DEPTH (4) and rely
    # on pick_submode's depth-aware PASS bump to ensure depth-2+
    # surfacing produces few drafts (matching the ~96.5% drive-by /
    # ~3.5% re-engagement split observed in real reply trees).
    from ..engagement import reply_chain_calibration as _rcc
    where = [f"persona_id IN ({placeholders})",
              "item_type IN ('post','quote','reply')",
              "persona_id != ?",
              f"depth <= {int(_rcc.MAX_REPLY_DEPTH)}",
              "COALESCE(json_extract_string(metrics, '$.thread_part'), 'false') != 'true'"]
    params: list = list(followees) + [follower_id]
    if cohort:
        where.append("json_extract_string(metrics, '$.cohort') = ?")
        params.append(cohort)
    if sim_date:
        # Window: window_days ending at sim_date inclusive
        try:
            end = datetime.fromisoformat(sim_date)
            start = end - timedelta(days=window_days - 1)
            where.append("sim_date BETWEEN ? AND ?")
            params.extend([start.strftime("%Y-%m-%d"), sim_date])
        except Exception:
            where.append("sim_date = ?")
            params.append(sim_date)
    where_sql = " AND ".join(where)
    sql = (
        f"SELECT post_id, persona_id, body, item_type, "
        f"       triggered_by_item_id, sim_date, published_at, metrics, "
        f"       parent_post_id, depth, conversation_id, root_author_persona_id "
        f"FROM platform_posts WHERE {where_sql} "
        f"ORDER BY published_at DESC LIMIT ?"
    )
    params.append(n_followees * n_posts_per_followee)
    out = []
    with storage.connect(read_only=True) as con:
        rows = con.execute(sql, params).fetchall()
        cols = [d[0] for d in con.description]
        out = [dict(zip(cols, r)) for r in rows]
        # Algorithmic surfacing: a few posts from non-followees with
        # high engagement (proxied by recency for now since we don't
        # have like counts updating yet). Skipped under cohort isolation —
        # the cohort is the universe.
        if include_unfollowed_top_authors and not cohort and len(out) < n_followees * 2:
            seen_ids = {r["post_id"] for r in out}
            # Algorithmic surfacing path — restricted to depth-0 posts only.
            # Depth-2+ "recommended replies" feels artificial unless the
            # persona is already in the conversation (handled by the
            # main path above when the OP is a followee).
            extra_sql = (
                f"SELECT post_id, persona_id, body, item_type, "
                f"       triggered_by_item_id, sim_date, published_at, metrics, "
                f"       parent_post_id, depth, conversation_id, root_author_persona_id "
                f"FROM platform_posts WHERE item_type IN ('post','quote') "
                f"AND depth = 0 "
                f"AND persona_id != ? "
                f"AND COALESCE(json_extract_string(metrics, '$.thread_part'), 'false') != 'true' "
                + (f"AND sim_date BETWEEN ? AND ? " if sim_date else "")
                + f"ORDER BY published_at DESC LIMIT ?"
            )
            extra_params: list = [follower_id]
            if sim_date:
                extra_params.extend([start.strftime("%Y-%m-%d"), sim_date])
            extra_params.append(20)
            try:
                extra_rows = con.execute(extra_sql, extra_params).fetchall()
                for r in extra_rows:
                    rd = dict(zip(cols, r))
                    if rd["post_id"] not in seen_ids:
                        out.append(rd)
                        seen_ids.add(rd["post_id"])
            except Exception:
                pass
    return out


def get_persona_handle(persona_id: str) -> str:
    """Lookup a persona's display handle from their members.json."""
    import json
    from pathlib import Path
    p = Path("personas") / persona_id / "members.json"
    if not p.exists():
        return persona_id
    try:
        members = json.loads(p.read_text())
        if members and isinstance(members, list):
            return members[0].get("handle", persona_id)
    except Exception:
        pass
    return persona_id


def main() -> None:
    build_follow_graph()


if __name__ == "__main__":
    main()
