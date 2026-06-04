"""
Source discovery via network expansion (§4.2 of the master plan).

We do not ask an LLM "what subreddits cover X". Instead, we run two deterministic graph
expansions over the existing source registry + already-captured items:

  A. USER-NETWORK EXPANSION (Reddit, Twitter)
     For each high-engagement seed source on a platform, we list its power users. For
     each power user, we list the *other* sources they participate in. We aggregate
     across the seed pool: any source where ≥ co_threshold of our seed-power-users
     overlap becomes a CANDIDATE.

  B. CROSS-LINK EXPANSION (universal)
     From all items captured at seeds, we extract outbound URLs. We resolve each URL
     to a source identity (e.g. *.substack.com → publication; news.ycombinator.com/user
     → HN user; arxiv.org → paper category). Sources cited by ≥ link_threshold distinct
     seed items become CANDIDATES.

Candidates are written with status='candidate'. Admission to status='active' goes
through the diversity gates in registry.admit_candidate(). The discovery loop runs
until we hit the target source count OR exhaust the seed pool's expansion potential.

This module does NOT call LLMs. The LLM only appears, optionally, at admission for
"does this candidate look reasonable for cluster C" gut-check — and even then the
diversity gates are primary.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from typing import Any
from urllib.parse import urlparse

import duckdb

from . import storage, registry
from .adapters.reddit import RedditAdapter
from .adapters.twitter import TwitterAdapter


# ── User-network expansion (Reddit) ────────────────────────────────────────────

def expand_reddit_user_network(
    con: duckdb.DuckDBPyConnection,
    *,
    co_threshold: int = 3,
    users_per_sub: int = 30,
    subs_per_user: int = 50,
    max_seed_subs: int | None = None,
) -> dict[str, Any]:
    """For each Reddit seed source, list its top users; for each user, list their other
    subreddits; admit subreddits with ≥ co_threshold seed-user overlaps as candidates.

    Returns a stats dict including the candidates added.
    """
    seeds_active = con.execute(
        "SELECT * FROM sources WHERE status='active' AND platform='reddit'"
    ).fetchall()
    cols = [d[0] for d in con.description]
    seeds = [dict(zip(cols, r)) for r in seeds_active]
    if max_seed_subs:
        seeds = seeds[:max_seed_subs]

    adapter = RedditAdapter()
    sub_user_map: dict[str, set[str]] = {}      # subreddit -> set of users
    user_subs: dict[str, set[str]] = {}         # user -> set of subreddits they post in
    cost_call_ids: list[str] = []

    # Step 1: top users per seed sub
    for s in seeds:
        users, calls = adapter.list_subreddit_users(s, top_n=users_per_sub)
        cost_call_ids.extend(calls)
        for u in users:
            user_subs.setdefault(u, set())
            sub_user_map.setdefault(s["native_handle"], set()).add(u)

    # Step 2: their other subreddits
    seen_users = set()
    for sub, users in sub_user_map.items():
        for u in users:
            if u in seen_users:
                continue
            seen_users.add(u)
            other_subs, calls = adapter.list_user_subreddits(u, max_posts=subs_per_user)
            cost_call_ids.extend(calls)
            user_subs[u] = set(other_subs)

    # Step 3: aggregate overlap counts
    seed_handles = {s["native_handle"] for s in seeds}
    candidate_counts: Counter[str] = Counter()
    for user, subs in user_subs.items():
        for sub in subs:
            if sub in seed_handles:
                continue
            candidate_counts[sub] += 1

    # Step 4: admit candidates
    added = 0
    for sub, count in candidate_counts.most_common():
        if count < co_threshold:
            break
        cand_id = f"reddit:{sub}"
        if storage.get_source(con, cand_id):
            continue                           # already known
        registry.register_candidate(con, {
            "source_id": cand_id,
            "platform": "reddit",
            "native_handle": sub,
            "display_name": f"r/{sub}",
            "topical_cluster": None,           # filled later by clustering
            "is_primary": False,
            "audience_size": -1,
            "discovery_path": {
                "strategy": "network_expansion",
                "via": "reddit_user_overlap",
                "co_count": count,
                "from_seed_subs": [s["native_handle"] for s in seeds[:5]],
            },
            "ingest_config": {},
            "freshness_target_h": 1,
            "status": "candidate",
        })
        admitted, reason = registry.admit_candidate(con, cand_id)
        added += 1 if admitted else 0

    return {
        "seeds_used": len(seeds),
        "users_seen": len(user_subs),
        "candidates_emitted": sum(1 for _, c in candidate_counts.items() if c >= co_threshold),
        "candidates_admitted": added,
        "cost_call_ids": cost_call_ids,
    }


# ── User-network expansion (Twitter) ───────────────────────────────────────────

def expand_twitter_following(
    con: duckdb.DuckDBPyConnection,
    *,
    co_threshold: int = 3,
    max_per_handle: int = 100,
    max_seed_handles: int | None = None,
) -> dict[str, Any]:
    """For each Twitter seed handle, list who they follow; admit handles followed by
    ≥ co_threshold seed handles as candidates."""
    rows = con.execute("SELECT * FROM sources WHERE status='active' AND platform='twitter'").fetchall()
    cols = [d[0] for d in con.description]
    seeds = [dict(zip(cols, r)) for r in rows]
    if max_seed_handles:
        seeds = seeds[:max_seed_handles]

    adapter = TwitterAdapter()
    follow_counts: Counter[str] = Counter()
    cost_call_ids: list[str] = []
    seed_handles = {s["native_handle"].lower() for s in seeds}

    for s in seeds:
        following, calls = adapter.list_following(s, max_n=max_per_handle)
        cost_call_ids.extend(calls)
        for h in following:
            h_low = h.lower()
            if h_low in seed_handles:
                continue
            follow_counts[h] += 1

    added = 0
    for handle, count in follow_counts.most_common():
        if count < co_threshold:
            break
        cand_id = f"twitter:{handle}"
        if storage.get_source(con, cand_id):
            continue
        registry.register_candidate(con, {
            "source_id": cand_id,
            "platform": "twitter",
            "native_handle": handle,
            "display_name": f"@{handle}",
            "topical_cluster": None,
            "is_primary": False,
            "audience_size": -1,
            "discovery_path": {
                "strategy": "network_expansion",
                "via": "twitter_following_overlap",
                "co_count": count,
            },
            "ingest_config": {},
            "freshness_target_h": 1,
            "status": "candidate",
        })
        admitted, _ = registry.admit_candidate(con, cand_id)
        added += 1 if admitted else 0

    return {
        "seeds_used": len(seeds),
        "candidates_emitted": sum(1 for _, c in follow_counts.items() if c >= co_threshold),
        "candidates_admitted": added,
        "cost_call_ids": cost_call_ids,
    }


# ── Cross-link expansion (universal) ──────────────────────────────────────────

# Domain → resolver: returns (platform, native_handle) or None
# Reserved/internal handles we never want to admit as sources.
_RESERVED_HANDLES = {
    ("substack", "api"), ("substack", "open"), ("substack", "hamish"),
    ("substack", "publication"), ("substack", "support"), ("substack", "app"),
    ("substack", "p"), ("substack", "settings"), ("substack", "search"),
    ("twitter", "intent"), ("twitter", "share"), ("twitter", "i"),
    ("youtube", "watch"), ("youtube", "channel"), ("youtube", "user"),
}

_LINK_RESOLVERS: list[tuple[re.Pattern, callable]] = [
    (re.compile(r"^([a-z0-9-]+)\.substack\.com/?"),                     lambda m, _path: ("substack", m.group(1))),
    (re.compile(r"^substack\.com/@([a-z0-9_-]+)"),                      lambda m, _path: ("substack", m.group(1))),
    (re.compile(r"^(?:www\.)?reddit\.com/r/([A-Za-z0-9_-]+)"),          lambda m, _path: ("reddit", m.group(1))),
    (re.compile(r"^(?:www\.)?twitter\.com/([A-Za-z0-9_]+)"),            lambda m, _path: ("twitter", m.group(1))),
    (re.compile(r"^x\.com/([A-Za-z0-9_]+)"),                            lambda m, _path: ("twitter", m.group(1))),
    (re.compile(r"^(?:www\.)?youtube\.com/@([A-Za-z0-9_-]+)"),          lambda m, _path: ("youtube", m.group(1))),
    (re.compile(r"^github\.com/([A-Za-z0-9_-]+)/([A-Za-z0-9_.-]+)"),    lambda m, _path: ("github", f"{m.group(1)}/{m.group(2)}")),
    # arxiv links are paper-level, not source-level; do not synthesize a fake source
    (re.compile(r"^manifold\.markets/([A-Za-z0-9-]+)"),                 lambda m, _path: ("manifold", m.group(1))),
    (re.compile(r"^polymarket\.com/event/([A-Za-z0-9-]+)"),             lambda m, _path: ("polymarket", m.group(1))),
]


def _resolve_url_to_source(url: str) -> tuple[str, str] | None:
    try:
        u = urlparse(url)
        host = u.netloc.lower()
        path = u.path or ""
        target = host + path
    except Exception:
        return None
    for rx, fn in _LINK_RESOLVERS:
        m = rx.match(host) or rx.match(target)
        if m:
            try:
                resolved = fn(m, path)
                if resolved in _RESERVED_HANDLES:
                    return None
                return resolved
            except Exception:
                continue
    return None


def expand_cross_links(
    con: duckdb.DuckDBPyConnection,
    *,
    link_threshold: int = 5,
) -> dict[str, Any]:
    """For every captured item's `links_out`, resolve external URLs to source identities.
    Sources cited by ≥ link_threshold distinct items become candidates.

    This is platform-universal — once we have items from Reddit/HN/Twitter/etc, every
    cross-linked Substack and every cross-linked YouTube channel etc. becomes a
    candidate naturally.
    """
    rows = con.execute(
        "SELECT item_id, source_id, links_out FROM items WHERE links_out IS NOT NULL AND links_out <> '[]'"
    ).fetchall()

    by_target: defaultdict[tuple[str, str], set[str]] = defaultdict(set)
    for item_id, source_id, links_json in rows:
        try:
            links = json.loads(links_json or "[]")
        except Exception:
            continue
        for url in links:
            if not url:
                continue
            resolved = _resolve_url_to_source(url)
            if resolved:
                by_target[resolved].add(item_id)

    added = 0
    for (platform, handle), citing_items in by_target.items():
        if len(citing_items) < link_threshold:
            continue
        cand_id = f"{platform}:{handle}"
        if storage.get_source(con, cand_id):
            continue
        registry.register_candidate(con, {
            "source_id": cand_id,
            "platform": platform,
            "native_handle": handle,
            "display_name": f"{platform}:{handle}",
            "topical_cluster": None,
            "is_primary": platform in ("substack", "arxiv", "polymarket", "manifold", "kalshi"),
            "audience_size": -1,
            "discovery_path": {
                "strategy": "cross_link",
                "citing_item_count": len(citing_items),
            },
            "ingest_config": {},
            "freshness_target_h": 24,
            "status": "candidate",
        })
        admitted, _ = registry.admit_candidate(con, cand_id)
        added += 1 if admitted else 0

    return {
        "candidates_emitted": sum(1 for v in by_target.values() if len(v) >= link_threshold),
        "candidates_admitted": added,
    }


# ── CLI ────────────────────────────────────────────────────────────────────────

def main() -> None:
    storage.init_schema()
    with storage.connect() as con:
        registry.load_seeds(con)
        snap0 = registry.diversity_snapshot(con)
        print(f"Pre-expansion: {snap0['active_total']} active sources")
        print()

        print("→ Cross-link expansion (zero new Apify cost; uses already-captured items)")
        link = expand_cross_links(con)
        print(f"  candidates emitted: {link['candidates_emitted']}, admitted: {link['candidates_admitted']}")
        print()

        print("→ Reddit user-network expansion")
        reddit = expand_reddit_user_network(con, max_seed_subs=10)
        print(f"  seeds_used: {reddit['seeds_used']}, users_seen: {reddit['users_seen']}")
        print(f"  candidates emitted: {reddit['candidates_emitted']}, admitted: {reddit['candidates_admitted']}")
        print(f"  cost_call_ids: {len(reddit['cost_call_ids'])}")
        print()

        print("→ Twitter following expansion")
        twit = expand_twitter_following(con, max_seed_handles=10)
        print(f"  seeds_used: {twit['seeds_used']}, candidates emitted: {twit['candidates_emitted']}, admitted: {twit['candidates_admitted']}")
        print(f"  cost_call_ids: {len(twit['cost_call_ids'])}")
        print()

        snap1 = registry.diversity_snapshot(con)
        print(f"Post-expansion: {snap1['active_total']} active sources")
        print(f"  platform_share_max: {snap1['platform_share_max']:.0%}")
        print(f"  longtail_fraction:  {snap1['longtail_fraction']:.0%}")
        print(f"  primary_fraction:   {snap1['primary_fraction']:.0%}")


if __name__ == "__main__":
    main()
