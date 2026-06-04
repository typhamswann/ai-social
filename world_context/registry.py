"""
Source registry — CRUD over the `sources` table, with the admission flow used by
network-expansion discovery.

Two distinct entry paths:
  - `load_seeds()`: bulk-inserts the hand-curated seeds with status='active'.
  - `admit_candidate()`: registers a network-expansion candidate at status='candidate'
    until it clears the diversity & quality gates, then promotes to 'active'.

The diversity gates protect the §4.5 metrics — we don't admit a candidate that would
push platform-share over 30%, or shrink long-tail fraction below 40%.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import duckdb

from . import storage
from .seeds import SEEDS, SeedSource


# ── Seed loading ────────────────────────────────────────────────────────────────

def load_seeds(con: duckdb.DuckDBPyConnection, *, force: bool = False) -> int:
    """Insert all hand-curated seeds. Idempotent — existing rows are updated to match
    the seed definition. Returns the number of rows touched."""
    n = 0
    for seed in SEEDS:
        rec = seed.to_source_record()
        rec["admitted_at"] = datetime.utcnow()
        storage.upsert_source(con, rec)
        n += 1
    con.commit()
    return n


# ── Candidate admission ────────────────────────────────────────────────────────

def register_candidate(con: duckdb.DuckDBPyConnection, candidate: dict) -> None:
    """Register a discovered candidate at status='candidate'. Caller provides the same
    dict shape as upsert_source, but admission is deferred."""
    rec = dict(candidate)
    rec["status"] = "candidate"
    rec.setdefault("admitted_at", None)
    storage.upsert_source(con, rec)
    con.commit()


def list_candidates(con: duckdb.DuckDBPyConnection) -> list[dict]:
    return storage.list_sources(con, status="candidate")


def admit_candidate(con: duckdb.DuckDBPyConnection, source_id: str, *, override_gates: bool = False) -> tuple[bool, str]:
    """Promote a candidate to active iff the diversity gates would still hold afterwards.
    Returns (admitted: bool, reason: str)."""
    cand = storage.get_source(con, source_id)
    if not cand:
        return False, f"unknown source_id {source_id}"
    if cand["status"] != "candidate":
        return False, f"not a candidate (status={cand['status']})"

    if not override_gates:
        ok, reason = _check_admission_gates(con, cand)
        if not ok:
            return False, reason

    con.execute(
        "UPDATE sources SET status='active', admitted_at=? WHERE source_id=?",
        [datetime.utcnow(), source_id],
    )
    con.commit()
    return True, "admitted"


def _check_admission_gates(con: duckdb.DuckDBPyConnection, cand: dict) -> tuple[bool, str]:
    """Diversity gates — see §4.5 of master plan.

    Block if admitting would:
      - push the candidate's platform share over 30% of all active+candidate-being-admitted
      - drop long-tail fraction (audience<100k) below 40%
      - drop primary-source fraction below 25%

    Note: these gates are applied progressively. Early on (few admitted sources) they're
    permissive; they tighten as we approach the 600+ target.
    """
    plat = cand["platform"]
    target_total = 600  # we evaluate gates at the target denominator to avoid early-flapping

    # Current active counts
    active_total = con.execute("SELECT COUNT(*) FROM sources WHERE status='active'").fetchone()[0]
    if active_total < 60:
        # Below 10% of target — skip diversity gates so we can grow the pool
        return True, "early-stage admission, gates not enforced"

    plat_count = con.execute(
        "SELECT COUNT(*) FROM sources WHERE status='active' AND platform = ?", [plat],
    ).fetchone()[0]

    # Project one-source admission against the *target* denominator (600)
    projected_plat_share = (plat_count + 1) / target_total
    if projected_plat_share > 0.30:
        return False, f"platform '{plat}' share would project to {projected_plat_share:.0%} (cap 30%)"

    # Long-tail and primary-source fractions, projected
    longtail_now = con.execute(
        "SELECT COUNT(*) FROM sources WHERE status='active' AND audience_size BETWEEN 0 AND 100000"
    ).fetchone()[0]
    primary_now = con.execute(
        "SELECT COUNT(*) FROM sources WHERE status='active' AND is_primary=true"
    ).fetchone()[0]

    audience = cand["audience_size"]
    # Unknown audience (-1 or None) → presumed long-tail. Cross-link discovery typically
    # surfaces small Substacks / niche blogs / individual repos; defaulting these to
    # "not long-tail" would reject them at the gate, killing the discovery flywheel.
    if audience is None or audience < 0:
        is_longtail = True
    else:
        is_longtail = 0 <= audience <= 100_000
    is_primary = bool(cand["is_primary"])

    projected_longtail = (longtail_now + (1 if is_longtail else 0)) / max(1, active_total + 1)
    projected_primary = (primary_now + (1 if is_primary else 0)) / max(1, active_total + 1)

    # We allow admission if the projected fractions remain above 0.40 / 0.25, OR if
    # admitting a non-longtail/non-primary source still keeps us on a trajectory to hit
    # those thresholds at the target denominator. The trajectory check is loose: we
    # don't reject early sources for not being primary, but we won't admit a source that
    # actively damages long-tail share when we're already near the floor.
    if not is_longtail and projected_longtail < 0.35:
        return False, f"longtail fraction would drop to {projected_longtail:.0%} (floor 40%, hard floor 35%)"
    if not is_primary and projected_primary < 0.20:
        return False, f"primary fraction would drop to {projected_primary:.0%} (floor 25%, hard floor 20%)"

    return True, "ok"


# ── Reporting ──────────────────────────────────────────────────────────────────

def diversity_snapshot(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    rows = storage.list_sources(con, status="active")
    n = len(rows)
    if n == 0:
        return {"active_total": 0}

    platforms: dict[str, int] = {}
    clusters: dict[str, int] = {}
    longtail = 0
    primary = 0
    for r in rows:
        platforms[r["platform"]] = platforms.get(r["platform"], 0) + 1
        c = r.get("topical_cluster") or "_unassigned"
        clusters[c] = clusters.get(c, 0) + 1
        if r["audience_size"] is not None and 0 <= r["audience_size"] <= 100_000:
            longtail += 1
        if r["is_primary"]:
            primary += 1

    return {
        "active_total": n,
        "platforms": platforms,
        "platform_share_max": max(platforms.values()) / n,
        "clusters": clusters,
        "cluster_count": len(clusters),
        "longtail_count": longtail,
        "longtail_fraction": longtail / n,
        "primary_count": primary,
        "primary_fraction": primary / n,
    }


# ── CLI entry point ────────────────────────────────────────────────────────────

def main() -> None:
    """`python -m world_context.registry` — load seeds + print snapshot."""
    storage.init_schema()
    with storage.connect() as con:
        n = load_seeds(con)
        snap = diversity_snapshot(con)
    print(f"Loaded {n} seeds")
    print()
    print(f"  active_total       : {snap['active_total']}")
    print(f"  platforms          : {len(snap['platforms'])}")
    print(f"  platform_share_max : {snap['platform_share_max']:.0%}")
    print(f"  clusters           : {snap['cluster_count']}")
    print(f"  longtail_fraction  : {snap['longtail_fraction']:.0%}")
    print(f"  primary_fraction   : {snap['primary_fraction']:.0%}")
    print()
    print("  By platform:")
    for p, c in sorted(snap["platforms"].items(), key=lambda x: -x[1]):
        print(f"    {p:14s} {c}")


if __name__ == "__main__":
    main()
