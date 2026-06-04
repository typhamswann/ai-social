"""
Sitemap.xml lookup — last-resort source for article publish dates when HTML
extraction fails (e.g. Next.js/React blogs that render dates client-side).

Per-domain, fetch /sitemap.xml (and follow sitemapindex children if present),
parse <url><loc>+<lastmod></url> entries, return a {url: datetime} map.

The map is cached in-memory per process so each domain is fetched at most once
per scraper run.
"""
from __future__ import annotations

import asyncio
import re
from datetime import datetime, timezone

import httpx


HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; ai-social-research/0.1)"}

# Common sitemap locations to probe in order
SITEMAP_PATHS = [
    "/sitemap.xml",
    "/sitemap_index.xml",
    "/sitemap-index.xml",
    "/sitemap-0.xml",
    "/blog/sitemap.xml",
    "/wp-sitemap.xml",
]

_URL_RE = re.compile(
    r"<url>\s*<loc>\s*([^<]+?)\s*</loc>(?:[^<]|<(?!/url>))*?<lastmod>\s*([^<]+?)\s*</lastmod>",
    re.IGNORECASE | re.DOTALL,
)
_SITEMAP_CHILD_RE = re.compile(
    r"<sitemap>\s*<loc>\s*([^<]+?)\s*</loc>",
    re.IGNORECASE | re.DOTALL,
)

_DOMAIN_CACHE: dict[str, dict[str, datetime]] = {}
_DOMAIN_LOCK: dict[str, asyncio.Lock] = {}


def _parse_dt(s: str) -> datetime | None:
    s = s.strip()
    try:
        s_norm = s.replace("Z", "+00:00")
        dt = datetime.fromisoformat(s_norm)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        if 2000 <= dt.year <= 2030:
            return dt
    except Exception:
        pass
    return None


async def _fetch_one(client: httpx.AsyncClient, url: str, max_bytes: int = 10_000_000) -> str | None:
    try:
        r = await client.get(url, headers=HEADERS, follow_redirects=True, timeout=15)
        if r.status_code != 200:
            return None
        ct = r.headers.get("content-type", "").lower()
        # Accept XML, text, gzip not handled (most modern sitemaps serve plain XML)
        if "xml" not in ct and "text" not in ct:
            return None
        if len(r.content) > max_bytes:
            return None
        return r.text
    except Exception:
        return None


async def _harvest_sitemap(client: httpx.AsyncClient, sitemap_url: str,
                             out: dict[str, datetime], depth: int = 0,
                             max_depth: int = 2, max_children: int = 25) -> None:
    if depth > max_depth:
        return
    body = await _fetch_one(client, sitemap_url)
    if not body:
        return
    # url + lastmod entries
    for m in _URL_RE.finditer(body):
        loc = m.group(1).strip()
        dt = _parse_dt(m.group(2))
        if loc and dt:
            out[loc] = dt
    # sitemapindex children
    children = _SITEMAP_CHILD_RE.findall(body)[:max_children]
    if children:
        await asyncio.gather(*[
            _harvest_sitemap(client, c.strip(), out, depth + 1, max_depth, max_children)
            for c in children
        ])


async def fetch_sitemap_dates(client: httpx.AsyncClient, domain: str) -> dict[str, datetime]:
    """Return a {url: published_datetime} map for the given domain, or {} if
    the site has no usable sitemap. Cached per-domain.

    `domain` is host-only (e.g. 'grey-wing.com'), without scheme or path.
    """
    domain = domain.lower().strip().replace("www.", "")
    if not domain or "/" in domain:
        return {}
    if domain in _DOMAIN_CACHE:
        return _DOMAIN_CACHE[domain]

    lock = _DOMAIN_LOCK.setdefault(domain, asyncio.Lock())
    async with lock:
        if domain in _DOMAIN_CACHE:
            return _DOMAIN_CACHE[domain]

        merged: dict[str, datetime] = {}
        # Try sitemap paths in order, stop at first that yields >0 entries
        for path in SITEMAP_PATHS:
            await _harvest_sitemap(client, f"https://{domain}{path}", merged)
            if merged:
                break

        _DOMAIN_CACHE[domain] = merged
        return merged


def lookup_url(sitemap_map: dict[str, datetime], url: str) -> datetime | None:
    """Look up a URL in a previously-fetched sitemap map. Tries exact match,
    then trailing-slash variants."""
    if not url or not sitemap_map:
        return None
    candidates = [url]
    if url.endswith("/"):
        candidates.append(url.rstrip("/"))
    else:
        candidates.append(url + "/")
    # Strip query + fragment as a last resort
    if "?" in url or "#" in url:
        clean = url.split("?")[0].split("#")[0]
        candidates.append(clean)
        candidates.append(clean.rstrip("/"))
        candidates.append(clean.rstrip("/") + "/")
    for c in candidates:
        if c in sitemap_map:
            return sitemap_map[c]
    return None


def cache_size() -> int:
    """Number of domains currently cached."""
    return len(_DOMAIN_CACHE)


def clear_cache() -> None:
    _DOMAIN_CACHE.clear()
    _DOMAIN_LOCK.clear()
