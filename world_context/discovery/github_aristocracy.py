"""
GitHub aristocracy + trending adapter.

Two paths:
  1. ARISTOCRACY: for each user in a curated high-signal list, pull their
     recently-starred repos AND recently-created repos. Fetch the README of each
     to a reasonable cap.
  2. TRENDING: scrape github.com/trending (today + this-week views) for the
     top languages we care about.

Output: items with `item_type='post'` (treating READMEs as posts), source_id
namespaced as `github:<repo_owner>/<repo_name>`. Each item's body is the
README.

Idempotent: skips repos whose item_id already exists.

GitHub REST API is unauthenticated-friendly at 60 req/hour. With auth (env var
GITHUB_TOKEN if set) it's 5,000/hour. We auto-use auth if present.

Run:
  python -m world_context.discovery.github_aristocracy [--users-limit N]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import time
from datetime import datetime, timedelta, timezone
from urllib.parse import urlparse

import httpx

from .. import storage
from ..adapters.base import NormalizedItem, ItemType


# ── Curated aristocracy ─────────────────────────────────────────────────────
# High-signal coders / engineers — what they star is signal.
# Easy to extend; keep this list maintained as the eng aristocracy shifts.

ARISTOCRACY = [
    "karpathy",          # Andrej Karpathy
    "simonw",            # Simon Willison
    "kelseyhightower",   # Kelsey Hightower
    "mitsuhiko",         # Armin Ronacher
    "antirez",           # Salvatore Sanfilippo (Redis)
    "gaearon",           # Dan Abramov
    "sindresorhus",      # Sindre Sorhus
    "soumith",           # Soumith Chintala (PyTorch)
    "jeremyhoward",      # Jeremy Howard (fastai)
    "fchollet",          # François Chollet (Keras)
    "ggerganov",         # ggml/llama.cpp
    "okld",              # Streamlit team
    "willmcgugan",       # Rich/Textual
    "samuelcolvin",      # pydantic
    "tiangolo",          # FastAPI
    "rauchg",            # Vercel
    "swyxio",            # swyx
    "tobi",              # Tobi Lutke (Shopify CEO)
    "patrickc",          # Patrick Collison (Stripe)
    "patio11",           # Patrick McKenzie
    "andreasthomas",     # ?
    "thockin",           # Tim Hockin (k8s)
    "TheAlgorithms",     # Algorithm collection (org, but useful trending signal)
    "kennethreitz",      # requests
    "miguelgrinberg",    # Flask
    "yoheinakajima",     # BabyAGI / agents
    "adammathias",       # ?
    "stephanj",          # ?
    "anthropics",        # Anthropic org account
    "openai",            # OpenAI org account
]

# Languages we care about (used by /trending)
TRENDING_LANGS = ["python", "rust", "typescript", "go", "javascript", "c++", ""]
# Empty string = all languages combined


HEADERS_BASE = {"Accept": "application/vnd.github+json",
                "User-Agent": "ai-social-research/0.1",
                "X-GitHub-Api-Version": "2022-11-28"}


def _gh_token() -> str | None:
    return os.environ.get("GITHUB_TOKEN")


def _headers() -> dict:
    h = dict(HEADERS_BASE)
    tok = _gh_token()
    if tok:
        h["Authorization"] = f"Bearer {tok}"
    return h


# ── User-starred repos ──────────────────────────────────────────────────────

async def fetch_user_starred(client: httpx.AsyncClient, user: str,
                              max_repos: int = 30,
                              recency_days: int = 30) -> list[dict]:
    """Repos starred by `user`, ordered most-recent first.

    Note: GitHub's user-starred endpoint sorts by star date by default with the
    `Accept` header `application/vnd.github.star+json` — but for simplicity we
    just take the recent N.
    """
    h = dict(_headers())
    h["Accept"] = "application/vnd.github.star+json"
    try:
        r = await client.get(
            f"https://api.github.com/users/{user}/starred",
            headers=h, params={"per_page": max_repos}, timeout=30,
        )
        if r.status_code != 200:
            return []
        data = r.json() or []
        out = []
        cutoff = datetime.now(timezone.utc) - timedelta(days=recency_days)
        for entry in data:
            # When using star+json, entry has 'starred_at' + 'repo' keys.
            starred_at = entry.get("starred_at")
            repo = entry.get("repo") or entry  # fallback
            try:
                sd = datetime.fromisoformat(starred_at.replace("Z", "+00:00"))
            except Exception:
                sd = None
            if sd and sd < cutoff:
                continue
            out.append({"repo": repo, "starred_by": user, "starred_at": starred_at})
        return out
    except Exception as e:
        return []


# ── Trending scrape ─────────────────────────────────────────────────────────

async def fetch_trending(client: httpx.AsyncClient, lang: str = "",
                          since: str = "daily") -> list[dict]:
    """Scrape github.com/trending/<lang>?since=<since>. Returns list of repo dicts."""
    url = f"https://github.com/trending/{lang}" if lang else "https://github.com/trending"
    try:
        r = await client.get(url, params={"since": since}, headers={"User-Agent": HEADERS_BASE["User-Agent"]},
                              timeout=30)
        if r.status_code != 200:
            return []
        html = r.text
        # Trending repos are in <article class="Box-row">…<h2>…<a href="/owner/repo">…</a>
        repos = []
        for m in re.finditer(r'<a[^>]+href="/([\w.-]+/[\w.-]+)"[^>]+>', html):
            full_name = m.group(1)
            if "/" not in full_name or full_name.count("/") != 1:
                continue
            if full_name in [r["full_name"] for r in repos]:
                continue
            repos.append({"full_name": full_name})
        return repos[:25]
    except Exception:
        return []


# ── Repo metadata + README ──────────────────────────────────────────────────

async def fetch_repo_meta(client: httpx.AsyncClient, full_name: str) -> dict | None:
    try:
        r = await client.get(f"https://api.github.com/repos/{full_name}",
                              headers=_headers(), timeout=30)
        if r.status_code != 200:
            return None
        return r.json()
    except Exception:
        return None


async def fetch_readme(client: httpx.AsyncClient, full_name: str,
                        max_chars: int = 8000) -> str | None:
    try:
        # Use the "raw" media type to get plain markdown
        h = dict(_headers())
        h["Accept"] = "application/vnd.github.raw"
        r = await client.get(f"https://api.github.com/repos/{full_name}/readme",
                              headers=h, timeout=30)
        if r.status_code != 200:
            return None
        text = r.text
        return text[:max_chars]
    except Exception:
        return None


# ── Orchestrator ────────────────────────────────────────────────────────────

async def discover_async(users: list[str], trending_langs: list[str],
                          max_starred_per_user: int = 15,
                          recency_days: int = 30,
                          concurrency: int = 6) -> dict:
    sem = asyncio.Semaphore(concurrency)
    repos_seen: dict[str, dict] = {}  # full_name → discovery info
    t0 = time.time()

    async with httpx.AsyncClient(timeout=35) as client:
        # Phase 1: collect repo references from users + trending
        async def one_user(u):
            async with sem:
                starred = await fetch_user_starred(client, u, max_repos=max_starred_per_user,
                                                    recency_days=recency_days)
            for s in starred:
                repo = s["repo"]
                if not repo or "full_name" not in repo:
                    continue
                fn = repo["full_name"]
                if fn not in repos_seen:
                    repos_seen[fn] = {"full_name": fn, "discovery_path": [],
                                       "stargazers_count": repo.get("stargazers_count", 0),
                                       "description": repo.get("description") or "",
                                       "default_branch": repo.get("default_branch", "main"),
                                       "html_url": repo.get("html_url", ""),
                                       "language": repo.get("language", ""),
                                       "updated_at": repo.get("updated_at", "")}
                repos_seen[fn]["discovery_path"].append(f"starred_by:{u}@{s['starred_at']}")

        async def one_trending(lang, since):
            async with sem:
                trend = await fetch_trending(client, lang, since)
            for t in trend:
                fn = t["full_name"]
                if fn not in repos_seen:
                    repos_seen[fn] = {"full_name": fn, "discovery_path": [],
                                       "html_url": f"https://github.com/{fn}",
                                       "stargazers_count": 0, "description": "",
                                       "default_branch": "main",
                                       "language": lang or "?", "updated_at": ""}
                repos_seen[fn]["discovery_path"].append(f"trending:{lang or 'all'}/{since}")

        await asyncio.gather(
            *[one_user(u) for u in users],
            *[one_trending(lang, "daily") for lang in trending_langs],
            *[one_trending(lang, "weekly") for lang in trending_langs],
        )

        print(f"  phase 1: discovered {len(repos_seen)} unique repos in {time.time()-t0:.0f}s")

        # Phase 2: fetch metadata + README for each
        # Filter out forks-only / archived / no-content unless we already have meta
        # We'll fetch metadata for trending-only repos (we have it for starred), then README for all
        async def one_meta(fn):
            if repos_seen[fn].get("stargazers_count", 0) > 0 and repos_seen[fn].get("description"):
                return  # already have metadata from starred entry
            async with sem:
                meta = await fetch_repo_meta(client, fn)
            if meta:
                repos_seen[fn].update({
                    "stargazers_count": meta.get("stargazers_count", 0),
                    "description": meta.get("description") or "",
                    "language": meta.get("language") or "?",
                    "default_branch": meta.get("default_branch") or "main",
                    "updated_at": meta.get("updated_at", ""),
                    "html_url": meta.get("html_url", ""),
                    "archived": meta.get("archived", False),
                    "fork": meta.get("fork", False),
                })

        await asyncio.gather(*[one_meta(fn) for fn in repos_seen])

        # Drop archived/fork
        before = len(repos_seen)
        for fn in list(repos_seen.keys()):
            r = repos_seen[fn]
            if r.get("archived") or r.get("fork"):
                del repos_seen[fn]
        print(f"  phase 2: dropped {before - len(repos_seen)} archived/fork repos, {len(repos_seen)} remain")

        async def one_readme(fn):
            async with sem:
                txt = await fetch_readme(client, fn)
            if txt:
                repos_seen[fn]["readme"] = txt

        await asyncio.gather(*[one_readme(fn) for fn in repos_seen])

    return {"repos": repos_seen, "elapsed": time.time() - t0}


def _ensure_source(con, owner: str) -> str:
    """`github:<owner>` becomes a source so streams can subscribe."""
    source_id = f"github:{owner}"
    existing = con.execute("SELECT 1 FROM sources WHERE source_id = ?", [source_id]).fetchone()
    if not existing:
        con.execute(
            "INSERT INTO sources(source_id, platform, native_handle, display_name, "
            "is_primary, audience_size, discovery_path, ingest_config, "
            "freshness_target_h, status, tweet_role) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            [source_id, "github", owner, owner,
             False, -1, json.dumps({"strategy": "aristocracy"}),
             json.dumps({}), 24, "active", "mainstream"],
        )
    return source_id


def persist_repos(repos: dict[str, dict]) -> int:
    """Write each repo (with README) as an item."""
    items_to_persist = []
    for fn, r in repos.items():
        if not r.get("readme"):
            continue
        owner, name = fn.split("/", 1)
        source_id = f"github:{owner}"
        item_id = NormalizedItem.make_id(source_id, fn)
        body_parts = []
        desc = r.get("description") or ""
        if desc:
            body_parts.append(desc)
        body_parts.append(r["readme"])
        body = "\n\n".join(body_parts)[:30000]
        # Parse updated_at
        pub = None
        if r.get("updated_at"):
            try:
                pub = datetime.fromisoformat(r["updated_at"].replace("Z", "+00:00"))
            except Exception:
                pass
        items_to_persist.append((source_id, NormalizedItem(
            item_id=item_id, source_id=source_id, native_id=fn,
            item_type=ItemType.POST,  # treat README as a post
            title=fn,
            body=body,
            url=r.get("html_url", f"https://github.com/{fn}"),
            published_at=pub,
            author_handle=owner,
            metrics={
                "stargazers_count": r.get("stargazers_count", 0),
                "language": r.get("language", ""),
                "discovery_path": r.get("discovery_path", []),
            },
            provenance={"adapter": "github_aristocracy",
                         "fetched_at": datetime.now(timezone.utc).isoformat()},
        )))

    persisted = 0
    if items_to_persist:
        from collections import defaultdict
        from ..ingest import _persist_items
        by_src: dict[str, list] = defaultdict(list)
        with storage.connect() as con:
            for src_id, it in items_to_persist:
                _ensure_source(con, src_id.split(":", 1)[1])
                by_src[src_id].append(it)
            for src_id, item_list in by_src.items():
                persisted += _persist_items(con, item_list, src_id)
            con.commit()
    return persisted


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", nargs="+", default=ARISTOCRACY)
    ap.add_argument("--max-starred-per-user", type=int, default=15)
    ap.add_argument("--recency-days", type=int, default=30)
    ap.add_argument("--no-trending", action="store_true")
    ap.add_argument("--concurrency", type=int, default=6)
    args = ap.parse_args()

    if _gh_token():
        print(f"Using GITHUB_TOKEN auth")
    else:
        print(f"No GITHUB_TOKEN — using unauthenticated (60 req/hour limit; may get rate-limited)")

    out = asyncio.run(discover_async(
        users=args.users,
        trending_langs=[] if args.no_trending else TRENDING_LANGS,
        max_starred_per_user=args.max_starred_per_user,
        recency_days=args.recency_days,
        concurrency=args.concurrency,
    ))
    n_with_readme = sum(1 for r in out["repos"].values() if r.get("readme"))
    print(f"Discovered {len(out['repos'])} repos, {n_with_readme} with README content")

    persisted = persist_repos(out["repos"])
    print(f"Persisted {persisted} GitHub items")


if __name__ == "__main__":
    main()
