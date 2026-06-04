"""
Substack discovery via recommendation-graph + existing-link mining.

Two strategies, both free:
  1. For each existing Substack publication, fetch its /recommendations page
     and extract recommended publications. Two hops out.
  2. Mine items.links_out (and item bodies) for *.substack.com URLs.

Outputs: candidate publications written into the `sources` table with
status='candidate' (admission requires manual review or a second pass that
admits all candidates that look real).

Usage:
  python -m scripts.substack_discover hop      # 2-hop traversal from existing
  python -m scripts.substack_discover mine     # mine existing items
  python -m scripts.substack_discover admit    # promote candidates to active
  python -m scripts.substack_discover stats
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from collections import defaultdict
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup

from world_context import storage, sources_linkability
from world_context.config import FRESHNESS_TARGET_H

UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15"
HEADERS = {"User-Agent": UA, "Accept": "text/html"}


# ── Discovery: recommendation-graph ────────────────────────────────────────────

PUB_URL_RE = re.compile(r"https://([\w-]+)\.substack\.com")


def extract_pub_subdomains(html: str) -> set[str]:
    """Extract Substack subdomains from any HTML page (recommendations, archive,
    homepage). Filters out 'on' (Substack's own subdomain for /on/<author> URLs)."""
    out = set()
    for m in PUB_URL_RE.finditer(html):
        sd = m.group(1)
        if sd in {"on", "www", "blog", "substack", "ondeck"}:
            continue
        out.add(sd)
    return out


async def fetch_recommendations(client: httpx.AsyncClient, slug: str,
                                 candidate_domains: list[str]) -> set[str]:
    """For a given publication slug, try to fetch its /recommendations page from
    likely URLs and return any subdomains found there."""
    urls = []
    # Substack default
    urls.append(f"https://{slug}.substack.com/recommendations")
    # Custom domains
    for d in candidate_domains:
        urls.append(f"https://{d}/recommendations")
    for url in urls:
        try:
            r = await client.get(url, timeout=20, follow_redirects=True)
            if r.status_code == 200 and len(r.text) > 1000:
                return extract_pub_subdomains(r.text)
        except Exception:
            continue
    return set()


async def hop_traversal(seed_subdomains: list[str], max_concurrent: int = 5,
                        per_host_delay_s: float = 0.4) -> dict[str, dict]:
    """Two-hop traversal. Returns dict subdomain -> {discovered_via, depth}."""
    found: dict[str, dict] = {sd: {"depth": 0, "via": "seed"} for sd in seed_subdomains}
    sem = asyncio.Semaphore(max_concurrent)
    last_request_ts: dict[str, float] = defaultdict(float)

    async def fetch_one(client, slug, depth, parent):
        async with sem:
            # polite per-host backoff
            now = time.time()
            elapsed = now - last_request_ts.get(slug, 0)
            if elapsed < per_host_delay_s:
                await asyncio.sleep(per_host_delay_s - elapsed)
            last_request_ts[slug] = time.time()
            recs = await fetch_recommendations(client, slug, [])
            return slug, recs

    async with httpx.AsyncClient(headers=HEADERS, timeout=20) as client:
        # Hop 1: from seeds
        tasks = [fetch_one(client, sd, 0, "seed") for sd in seed_subdomains]
        for coro in asyncio.as_completed(tasks):
            slug, recs = await coro
            for r in recs:
                if r not in found:
                    found[r] = {"depth": 1, "via": slug}
            print(f"  hop1: {slug} -> {len(recs)} recs (total found={len(found)})", flush=True)

        # Hop 2: from new hop-1 discoveries
        hop1 = [sd for sd, info in found.items() if info["depth"] == 1]
        print(f"\n  hop2 starting on {len(hop1)} new pubs from hop1...", flush=True)
        tasks = [fetch_one(client, sd, 1, "hop1") for sd in hop1]
        i = 0
        for coro in asyncio.as_completed(tasks):
            i += 1
            slug, recs = await coro
            for r in recs:
                if r not in found:
                    found[r] = {"depth": 2, "via": slug}
            if i % 20 == 0:
                print(f"  hop2 progress: {i}/{len(hop1)} (total found={len(found)})", flush=True)

    return found


# ── Discovery: mine existing items for substack URLs ──────────────────────────

def mine_existing_items() -> set[str]:
    """Extract all substack subdomains referenced in existing items.body or
    items.links_out."""
    found = set()
    with storage.connect(read_only=True) as con:
        # links_out is JSON array
        rows = con.execute(
            "SELECT links_out FROM items WHERE links_out LIKE '%substack.com%' "
            "OR body LIKE '%substack.com%' LIMIT 100000"
        ).fetchall()
        for (lo,) in rows:
            if lo:
                try:
                    urls = json.loads(lo)
                    for u in urls:
                        m = PUB_URL_RE.match(u or "")
                        if m and m.group(1) not in {"on", "www"}:
                            found.add(m.group(1))
                except Exception:
                    pass
        # Also mine bodies (inline references)
        rows = con.execute(
            "SELECT body FROM items WHERE body LIKE '%.substack.com%' LIMIT 50000"
        ).fetchall()
        for (b,) in rows:
            if b:
                for m in PUB_URL_RE.finditer(b):
                    sd = m.group(1)
                    if sd not in {"on", "www"}:
                        found.add(sd)
    return found


# ── Admission ──────────────────────────────────────────────────────────────────

def upsert_candidates(subdomains: dict[str, dict]) -> int:
    """Insert candidates as sources with status='candidate'. Skip ones already in
    the table (any status)."""
    with storage.connect(read_only=True) as con:
        existing = {r[0] for r in con.execute(
            "SELECT source_id FROM sources WHERE platform='substack'"
        ).fetchall()}
    inserted = 0
    with storage.connect() as con:
        for sd, info in subdomains.items():
            sid = f"substack:{sd}"
            if sid in existing:
                continue
            record = {
                "source_id": sid,
                "platform": "substack",
                "native_handle": sd,
                "display_name": f"substack:{sd}",
                "topical_cluster": None,  # to be filled later by clustering
                "is_primary": True,
                "audience_size": -1,
                "discovery_path": json.dumps({
                    "strategy": "recommendation_graph" if info.get("via") != "seed" else "seed",
                    "from": info.get("via"),
                    "depth": info.get("depth", 0),
                }),
                "ingest_config": json.dumps({}),
                "freshness_target_h": FRESHNESS_TARGET_H.get("substack", 24),
                "status": "candidate",
                "tweet_role": "mainstream",
            }
            storage.upsert_source(con, record)
            inserted += 1
        con.commit()
    return inserted


def admit_candidates() -> int:
    """Promote candidate Substack sources to active. Skip the ones we know
    are bad (e.g. defunct subdomain patterns). For first pass: admit all."""
    with storage.connect() as con:
        n = con.execute(
            "UPDATE sources SET status='active' "
            "WHERE platform='substack' AND status='candidate'"
        ).rowcount
        con.commit()
    return n


def stats():
    with storage.connect(read_only=True) as con:
        rows = con.execute(
            "SELECT status, COUNT(*) FROM sources WHERE platform='substack' GROUP BY 1"
        ).fetchall()
        print("Substack sources by status:")
        for s, n in rows:
            print(f"  {s:12s} {n}")


# ── CLI ────────────────────────────────────────────────────────────────────────

def cmd_hop():
    """Two-hop recommendation crawl from existing seeds."""
    with storage.connect(read_only=True) as con:
        seeds = [r[0] for r in con.execute(
            "SELECT native_handle FROM sources WHERE platform='substack' AND status='active'"
        ).fetchall()]
    print(f"Starting 2-hop traversal from {len(seeds)} existing Substack seeds")
    found = asyncio.run(hop_traversal(seeds))
    print(f"\nTotal subdomains found: {len(found)}")
    print(f"  hop 0 (seeds): {sum(1 for v in found.values() if v['depth']==0)}")
    print(f"  hop 1:         {sum(1 for v in found.values() if v['depth']==1)}")
    print(f"  hop 2:         {sum(1 for v in found.values() if v['depth']==2)}")

    # Persist
    n = upsert_candidates({k: v for k, v in found.items() if v["depth"] > 0})
    print(f"Inserted {n} new candidates")


def cmd_mine():
    print("Mining existing items.body + items.links_out for substack URLs...")
    sds = mine_existing_items()
    print(f"Found {len(sds)} substack subdomains in existing items")
    n = upsert_candidates({sd: {"via": "items_mining", "depth": 0} for sd in sds})
    print(f"Inserted {n} new candidates")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("hop")
    sub.add_parser("mine")
    sub.add_parser("admit")
    sub.add_parser("stats")
    args = parser.parse_args()
    if args.cmd == "hop": cmd_hop()
    elif args.cmd == "mine": cmd_mine()
    elif args.cmd == "admit":
        n = admit_candidates()
        print(f"Promoted {n} candidates to active")
    elif args.cmd == "stats": stats()


if __name__ == "__main__":
    main()
