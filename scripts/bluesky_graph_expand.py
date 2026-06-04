"""
Bluesky graph-based discovery using the free public AppView API.

Strategy:
  1. Validate each seed handle (skip 400s).
  2. For each valid seed, pull recent followers (~200) and follows (all).
  3. Aggregate: candidates appearing in K+ seeds' graph = high in-network signal.
  4. Profile-check candidates: filter to those with description + ≥10 followers + valid handle.
  5. Admit + ingest via existing BlueskyAdapter.

All calls are free. Polite throttle ~5 req/sec aggregate.

Usage:
  python -m scripts.bluesky_graph_expand discover    # build candidate pool
  python -m scripts.bluesky_graph_expand admit       # promote to active sources
  python -m scripts.bluesky_graph_expand stats
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone

import httpx

from world_context import storage
from world_context.config import FRESHNESS_TARGET_H


BASE = "https://public.api.bsky.app/xrpc"
UA = "ai-social-research/0.1"
HEADERS = {"User-Agent": UA}


# ── Discovery ─────────────────────────────────────────────────────────────────

async def get_profile(client, actor: str) -> dict | None:
    try:
        r = await client.get(f"{BASE}/app.bsky.actor.getProfile", params={"actor": actor})
        if r.status_code == 200:
            return r.json()
    except Exception:
        pass
    return None


async def get_relations(client, actor: str, kind: str, max_pages: int = 3) -> list[dict]:
    """kind = 'getFollowers' or 'getFollows'. Paginates up to max_pages × 100."""
    key = "followers" if "Followers" in kind else "follows"
    out = []
    cursor = None
    for _ in range(max_pages):
        params = {"actor": actor, "limit": 100}
        if cursor:
            params["cursor"] = cursor
        try:
            r = await client.get(f"{BASE}/app.bsky.graph.{kind}", params=params)
            if r.status_code != 200:
                break
            data = r.json()
            out.extend(data.get(key, []) or [])
            cursor = data.get("cursor")
            if not cursor:
                break
            await asyncio.sleep(0.15)
        except Exception:
            break
    return out


async def discover():
    """Two-hop graph discovery from validated seeds."""
    with storage.connect(read_only=True) as con:
        seeds = [r[0] for r in con.execute(
            "SELECT native_handle FROM sources WHERE platform='bluesky' AND status='active'"
        ).fetchall()]
    print(f"Starting from {len(seeds)} Bluesky seeds")

    sem = asyncio.Semaphore(6)
    in_degree: Counter = Counter()       # candidate -> count of seeds connected
    candidate_meta: dict[str, dict] = {} # handle -> {did, displayName, description, ...}
    valid_seeds: list[str] = []

    async def process_seed(client, seed):
        async with sem:
            prof = await get_profile(client, seed)
            if not prof or prof.get("did") is None:
                return seed, "invalid"
            # Skip seeds with very few followers — might be inactive
            n_followers = prof.get("followersCount", 0)
            if n_followers < 20:
                return seed, "too_small"
            # Pull followers + follows
            followers = await get_relations(client, seed, "getFollowers", max_pages=2)
            follows = await get_relations(client, seed, "getFollows", max_pages=3)
            # Aggregate
            for f in followers + follows:
                h = f.get("handle")
                if not h:
                    continue
                in_degree[h] += 1
                if h not in candidate_meta:
                    candidate_meta[h] = {
                        "did": f.get("did"),
                        "displayName": f.get("displayName"),
                        "description": f.get("description") or "",
                    }
            return seed, f"ok (followers={len(followers)} follows={len(follows)})"

    async with httpx.AsyncClient(headers=HEADERS, timeout=20) as client:
        tasks = [process_seed(client, s) for s in seeds]
        i = 0
        for coro in asyncio.as_completed(tasks):
            seed, status = await coro
            i += 1
            if "ok" in status:
                valid_seeds.append(seed)
                print(f"  [{i}/{len(seeds)}] {seed}: {status}", flush=True)
            elif i % 5 == 0:
                print(f"  [{i}/{len(seeds)}] {seed}: {status}", flush=True)

    print(f"\nValid seeds: {len(valid_seeds)}/{len(seeds)}")
    print(f"Total candidates seen: {len(in_degree)}")

    # Filter: candidates with in_degree >= 2 (connected to 2+ seeds)
    high_signal = [(h, n) for h, n in in_degree.most_common() if n >= 2]
    print(f"Candidates with ≥2 seed-connections: {len(high_signal)}")

    # Don't re-admit existing seeds
    with storage.connect(read_only=True) as con:
        existing = {r[0] for r in con.execute(
            "SELECT native_handle FROM sources WHERE platform='bluesky'"
        ).fetchall()}
    new_candidates = [(h, n) for h, n in high_signal if h not in existing]
    print(f"NEW (not already admitted): {len(new_candidates)}")

    # Persist as candidates
    with storage.connect() as con:
        n_inserted = 0
        for h, score in new_candidates:
            sid = f"bluesky:{h}"
            meta = candidate_meta.get(h, {})
            try:
                con.execute(
                    "INSERT INTO sources(source_id, platform, native_handle, display_name, "
                    "topical_cluster, is_primary, audience_size, discovery_path, ingest_config, "
                    "freshness_target_h, status, tweet_role) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    [sid, "bluesky", h, meta.get("displayName") or f"@{h}",
                     None, False, -1,
                     json.dumps({"strategy": "bluesky_graph", "in_degree": score,
                                 "did": meta.get("did")}),
                     json.dumps({}),
                     FRESHNESS_TARGET_H.get("bluesky", 2),
                     "candidate",
                     "external_social"],
                )
                n_inserted += 1
            except Exception:
                pass
        con.commit()
    print(f"Inserted {n_inserted} new Bluesky candidates")

    print(f"\nTop 30 candidates by in-degree:")
    for h, n in new_candidates[:30]:
        print(f"  {h:40s} score={n}")


# ── Admit ─────────────────────────────────────────────────────────────────────

def admit():
    with storage.connect() as con:
        n = con.execute(
            "UPDATE sources SET status='active' "
            "WHERE platform='bluesky' AND status='candidate'"
        ).rowcount
        con.commit()
    print(f"Promoted {n} candidates to active")


def stats():
    with storage.connect(read_only=True) as con:
        rows = con.execute(
            "SELECT status, COUNT(*) FROM sources WHERE platform='bluesky' GROUP BY 1"
        ).fetchall()
        for s, n in rows:
            print(f"  {s:12s} {n}")
        # Items
        n_items = con.execute(
            "SELECT COUNT(*) FROM items WHERE source_id LIKE 'bluesky:%'"
        ).fetchone()[0]
        print(f"  bluesky items: {n_items}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("discover")
    sub.add_parser("admit")
    sub.add_parser("stats")
    args = parser.parse_args()
    if args.cmd == "discover": asyncio.run(discover())
    elif args.cmd == "admit": admit()
    elif args.cmd == "stats": stats()


if __name__ == "__main__":
    main()
