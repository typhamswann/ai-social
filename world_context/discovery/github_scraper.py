"""
GitHub via pure HTML scraping — no GitHub API auth needed.

Endpoints used:
  - github.com/<user>?tab=stars       (HTML, lists user's recent starred repos)
  - github.com/trending/<lang>?since= (HTML, trending lists)
  - raw.githubusercontent.com/<owner>/<repo>/<branch>/README.md  (free, unauthed, NO rate limit)

This is a drop-in alternative to github_aristocracy.py — same output (web items
of READMEs from `github:<owner>` sources), no token required.

Run:
  python -m world_context.discovery.github_scraper [--users-limit N] [--trending]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from datetime import datetime, timezone
from urllib.parse import urlparse

import httpx

from .. import storage
from ..adapters.base import NormalizedItem, ItemType
from .github_aristocracy import ARISTOCRACY, TRENDING_LANGS


HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; ai-social-research/0.1)",
           "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"}


# Regex for extracting repo references from GitHub HTML.
# `/owner/repo` (no extra slashes), no special pages.
SKIP_PATHS = {
    "settings", "notifications", "explore", "topics", "issues", "pulls",
    "marketplace", "watching", "stars", "search", "login", "join",
    "trending", "collections", "events", "sponsors", "discussions", "codespaces",
    "new", "logout", "signup", "pricing", "features", "enterprise", "team",
    "site", "about", "security", "blog", "contact", "humans.txt", "robots.txt",
    "favicon.ico", "site-map.xml", "user", "users",
}
REPO_LINK_RE = re.compile(r'href="/([\w.-]+)/([\w.-]+)(?:/(?:stargazers|forks|watchers|issues|pulls))?"')


def _normalize_repos_from_html(html: str) -> list[str]:
    """Extract candidate full_name strings from a GitHub HTML page."""
    seen: set[str] = set()
    out: list[str] = []
    for m in REPO_LINK_RE.finditer(html):
        owner, repo = m.group(1), m.group(2)
        if owner.lower() in SKIP_PATHS or repo.lower() in SKIP_PATHS:
            continue
        if "." in owner and len(owner) <= 4:  # tld-looking prefix
            continue
        if repo.endswith(".png") or repo.endswith(".jpg") or repo.endswith(".gif"):
            continue
        full = f"{owner}/{repo}"
        if full in seen:
            continue
        seen.add(full)
        out.append(full)
    return out


async def fetch_user_starred_html(client: httpx.AsyncClient, user: str,
                                    pages: int = 2) -> list[str]:
    """Scrape /<user>?tab=stars (paginated). Returns list of full_name strings."""
    repos: list[str] = []
    seen: set[str] = set()
    for page in range(1, pages + 1):
        url = f"https://github.com/{user}"
        params = {"tab": "stars"}
        if page > 1:
            params["page"] = str(page)
        try:
            r = await client.get(url, params=params, headers=HEADERS, timeout=20)
            if r.status_code != 200:
                break
            for full in _normalize_repos_from_html(r.text):
                # Filter: keep only repos NOT owned by the user themself (those are usually
                # their own repos, not their stars)
                if full.split("/", 1)[0].lower() == user.lower():
                    continue
                if full in seen:
                    continue
                seen.add(full)
                repos.append(full)
        except Exception:
            break
    return repos


async def fetch_trending_html(client: httpx.AsyncClient, lang: str = "",
                                since: str = "daily") -> list[str]:
    url = f"https://github.com/trending/{lang}" if lang else "https://github.com/trending"
    try:
        r = await client.get(url, params={"since": since}, headers=HEADERS, timeout=20)
        if r.status_code != 200:
            return []
        # Trending HTML uses <h2><a href="/owner/repo">...</a></h2>
        return _normalize_repos_from_html(r.text)[:25]
    except Exception:
        return []


async def fetch_readme_raw(client: httpx.AsyncClient, full_name: str,
                            max_chars: int = 8000) -> str | None:
    """Try raw.githubusercontent.com for README.md on common branches.
    No auth, no rate limit, much higher capacity than the API."""
    branches = ("main", "master")
    filenames = ("README.md", "readme.md", "README", "readme.md", "Readme.md", "README.MD")
    for branch in branches:
        for fname in filenames:
            url = f"https://raw.githubusercontent.com/{full_name}/{branch}/{fname}"
            try:
                r = await client.get(url, headers=HEADERS, timeout=20)
                if r.status_code == 200 and len(r.text) > 100:
                    return r.text[:max_chars]
            except Exception:
                continue
    return None


async def fetch_repo_meta_html(client: httpx.AsyncClient, full_name: str) -> dict:
    """Scrape minimal metadata (description, stars) from the repo HTML page.
    Optional — we mostly just need README content."""
    out = {"description": "", "stars": 0, "language": ""}
    try:
        r = await client.get(f"https://github.com/{full_name}", headers=HEADERS, timeout=20)
        if r.status_code != 200:
            return out
        html = r.text
        # Description: <p class="f4 my-3">DESCRIPTION</p>
        m = re.search(r'<p class="f4[^"]*">([^<]+)</p>', html)
        if m:
            out["description"] = m.group(1).strip()[:300]
        # Stars: look for "stargazers" link with count attr
        m = re.search(r'<strong>(\d+(?:\.\d+)?[kKMm]?)</strong>\s*\n\s*stars', html)
        if m:
            s = m.group(1).lower()
            if s.endswith("k"):
                out["stars"] = int(float(s[:-1]) * 1000)
            elif s.endswith("m"):
                out["stars"] = int(float(s[:-1]) * 1_000_000)
            else:
                try:
                    out["stars"] = int(s)
                except Exception:
                    pass
        # Language: span with itemprop
        m = re.search(r'<span itemprop="programmingLanguage">([^<]+)</span>', html)
        if m:
            out["language"] = m.group(1).strip()
        return out
    except Exception:
        return out


def _ensure_source(con, owner: str) -> str:
    source_id = f"github:{owner}"
    existing = con.execute("SELECT 1 FROM sources WHERE source_id = ?", [source_id]).fetchone()
    if not existing:
        con.execute(
            "INSERT INTO sources(source_id, platform, native_handle, display_name, "
            "is_primary, audience_size, discovery_path, ingest_config, "
            "freshness_target_h, status, tweet_role) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            [source_id, "github", owner, owner,
             False, -1, json.dumps({"strategy": "scraper"}),
             json.dumps({}), 24, "active", "mainstream"],
        )
    return source_id


async def run_async(users: list[str], trending_langs: list[str],
                     max_starred_per_user: int, concurrency: int) -> dict:
    repos: dict[str, dict] = {}
    sem = asyncio.Semaphore(concurrency)
    t0 = time.time()

    async with httpx.AsyncClient(timeout=25,
                                  limits=httpx.Limits(max_connections=64)) as client:
        # Phase 1: discover repos
        async def one_user(u):
            async with sem:
                fns = await fetch_user_starred_html(client, u, pages=2)
            for fn in fns[:max_starred_per_user]:
                repos.setdefault(fn, {"discovery_path": [], "full_name": fn})
                repos[fn]["discovery_path"].append(f"starred_by:{u}")

        async def one_trending(lang, since):
            async with sem:
                fns = await fetch_trending_html(client, lang, since)
            for fn in fns:
                repos.setdefault(fn, {"discovery_path": [], "full_name": fn})
                repos[fn]["discovery_path"].append(f"trending:{lang or 'all'}/{since}")

        await asyncio.gather(
            *[one_user(u) for u in users],
            *[one_trending(lang, "daily") for lang in trending_langs],
            *[one_trending(lang, "weekly") for lang in trending_langs],
        )
        print(f"  phase 1 (discovery): {len(repos)} unique repos in {time.time()-t0:.0f}s")

        # Phase 2: fetch README + metadata for each
        async def one_readme(fn):
            async with sem:
                readme = await fetch_readme_raw(client, fn)
            if readme:
                repos[fn]["readme"] = readme

        async def one_meta(fn):
            async with sem:
                meta = await fetch_repo_meta_html(client, fn)
            repos[fn].update(meta)

        # Run readmes + meta in parallel
        await asyncio.gather(
            *[one_readme(fn) for fn in repos],
            *[one_meta(fn) for fn in repos],
        )
        n_with_readme = sum(1 for r in repos.values() if r.get("readme"))
        print(f"  phase 2 (readme+meta): {n_with_readme}/{len(repos)} have README "
              f"in {time.time()-t0:.0f}s")

    return {"repos": repos}


def persist(repos: dict[str, dict]) -> int:
    items_to_persist = []
    for fn, r in repos.items():
        if not r.get("readme"):
            continue
        owner, _ = fn.split("/", 1)
        source_id = f"github:{owner}"
        item_id = NormalizedItem.make_id(source_id, fn)
        body_parts = []
        desc = r.get("description") or ""
        if desc:
            body_parts.append(desc)
        body_parts.append(r["readme"])
        body = "\n\n".join(body_parts)[:30000]
        items_to_persist.append((source_id, NormalizedItem(
            item_id=item_id, source_id=source_id, native_id=fn,
            item_type=ItemType.POST,
            title=fn, body=body,
            url=f"https://github.com/{fn}",
            published_at=None,  # scraper doesn't reliably get dates
            author_handle=owner,
            metrics={
                "stars": r.get("stars", 0),
                "language": r.get("language", ""),
                "discovery_path": r.get("discovery_path", []),
            },
            provenance={"adapter": "github_scraper",
                         "fetched_at": datetime.now(timezone.utc).isoformat()},
        )))
    if not items_to_persist:
        return 0
    from collections import defaultdict
    from ..ingest import _persist_items
    by_src: dict[str, list] = defaultdict(list)
    persisted = 0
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
    ap.add_argument("--no-trending", action="store_true")
    ap.add_argument("--concurrency", type=int, default=8)
    args = ap.parse_args()

    print(f"GitHub scraper — no API auth used")
    print(f"  users: {len(args.users)}, trending: {not args.no_trending}")
    out = asyncio.run(run_async(
        users=args.users,
        trending_langs=[] if args.no_trending else TRENDING_LANGS,
        max_starred_per_user=args.max_starred_per_user,
        concurrency=args.concurrency,
    ))
    n_total = len(out["repos"])
    n_with_readme = sum(1 for r in out["repos"].values() if r.get("readme"))
    persisted = persist(out["repos"])
    print(f"\nDone. {n_total} repos discovered, {n_with_readme} with README, "
          f"{persisted} persisted as items.")


if __name__ == "__main__":
    main()
