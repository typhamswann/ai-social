"""
Harvest cross-platform handles from every Substack publication's /about page.

Writes to a new `cross_platform_handles` table — direct input for handle
resolution work (Axis 3 in the master plan).

Schema:
  source_id      TEXT   — substack:slug
  platform       TEXT   — twitter | bluesky | mastodon | github | linkedin | youtube | personal
  handle         TEXT   — the handle / URL on that platform
  url            TEXT   — full URL
  discovered_at  TIMESTAMP

Run: python -m scripts.substack_about_harvest
"""
from __future__ import annotations

import asyncio
import re
import time
from collections import defaultdict
from datetime import datetime, timezone

import httpx
from bs4 import BeautifulSoup

from world_context import storage

UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15"
HEADERS = {"User-Agent": UA}

SOCIAL_PATTERNS = [
    ("twitter", re.compile(r"https?://(?:www\.)?(?:twitter|x)\.com/([\w_]+)/?(?:\?|$|#)")),
    ("bluesky", re.compile(r"https?://bsky\.app/profile/([\w.-]+)/?(?:\?|$|#)")),
    ("github",  re.compile(r"https?://github\.com/([\w-]+)/?(?:\?|$|#)")),
    ("linkedin", re.compile(r"https?://(?:www\.)?linkedin\.com/in/([\w-]+)/?(?:\?|$|#)")),
    ("youtube", re.compile(r"https?://(?:www\.)?youtube\.com/(@[\w-]+|c/[\w-]+|channel/[\w-]+)/?(?:\?|$|#)")),
    ("threads", re.compile(r"https?://(?:www\.)?threads\.(?:net|com)/@(\w+)/?(?:\?|$|#)")),
    ("mastodon", re.compile(r"https?://([a-z0-9.-]+\.(?:social|world|art|cafe|club|exchange|host|fm|art|page|space|org))/@(\w+)/?(?:\?|$|#)")),
]
PERSONAL_RE = re.compile(r"https?://([\w-]+(?:\.[\w-]+)+)/?(?:\?|$|#)")
SKIP_DOMAINS = {
    "enable-javascript.com", "substack.com", "twitter.com", "x.com",
    "bsky.app", "github.com", "linkedin.com", "youtube.com", "threads.net",
    "threads.com", "mastodon.social", "facebook.com", "instagram.com",
    "tiktok.com", "pinterest.com", "creator-spring.com",
}


def init_handles_table():
    with storage.connect() as con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS cross_platform_handles (
                source_id      TEXT NOT NULL,
                platform       TEXT NOT NULL,
                handle         TEXT NOT NULL,
                url            TEXT,
                discovered_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (source_id, platform, handle)
            )
        """)
        con.commit()


def extract_socials(html: str) -> list[tuple[str, str, str]]:
    """Return list of (platform, handle, url) tuples found on the page."""
    out = []
    soup = BeautifulSoup(html, "html.parser")
    seen = set()
    for a in soup.find_all("a", href=True):
        href = a["href"]
        for plat, pat in SOCIAL_PATTERNS:
            m = pat.match(href)
            if m:
                if plat == "mastodon":
                    instance, user = m.group(1), m.group(2)
                    handle = f"{user}@{instance}"
                else:
                    handle = m.group(1)
                key = (plat, handle.lower())
                if key not in seen:
                    seen.add(key)
                    out.append((plat, handle, href))
                break
        else:
            # Personal site detection
            m = PERSONAL_RE.match(href)
            if m:
                domain = m.group(1).lower()
                if domain not in SKIP_DOMAINS and not any(domain.endswith(s) for s in SKIP_DOMAINS):
                    key = ("personal", domain)
                    if key not in seen:
                        seen.add(key)
                        out.append(("personal", domain, href))
    return out


async def fetch_about(client, slug: str) -> tuple[str, str] | None:
    """Try common about URL patterns; return (url, html) on success."""
    urls = [
        f"https://{slug}.substack.com/about",
        # custom-domain fallbacks
    ]
    # If slug has a dot, treat as custom domain
    if "." in slug:
        urls.insert(0, f"https://{slug}/about")
        urls.insert(1, f"https://www.{slug}/about")
    for u in urls:
        try:
            r = await client.get(u, timeout=20, follow_redirects=True)
            if r.status_code == 200 and len(r.text) > 1000:
                return (u, r.text)
        except Exception:
            continue
    return None


async def harvest_all(slugs: list[str], max_concurrent: int = 6,
                      per_host_delay_s: float = 0.3) -> dict[str, list]:
    sem = asyncio.Semaphore(max_concurrent)
    results: dict[str, list] = {}

    async def one(client, slug):
        async with sem:
            await asyncio.sleep(per_host_delay_s)
            res = await fetch_about(client, slug)
            if res:
                _, html = res
                socials = extract_socials(html)
                results[slug] = socials
            else:
                results[slug] = []

    async with httpx.AsyncClient(headers=HEADERS, timeout=20) as client:
        tasks = [one(client, slug) for slug in slugs]
        for i, coro in enumerate(asyncio.as_completed(tasks), 1):
            await coro
            if i % 20 == 0:
                with_handles = sum(1 for v in results.values() if v)
                print(f"  progress: {i}/{len(slugs)} ({with_handles} have ≥1 social)", flush=True)
    return results


def persist(results: dict[str, list]):
    n_records = 0
    with storage.connect() as con:
        for slug, socials in results.items():
            sid = f"substack:{slug}"
            for plat, handle, url in socials:
                try:
                    con.execute(
                        "INSERT INTO cross_platform_handles(source_id, platform, handle, url) "
                        "VALUES (?,?,?,?) ON CONFLICT DO NOTHING",
                        [sid, plat, handle, url],
                    )
                    n_records += 1
                except Exception:
                    pass
        con.commit()
    return n_records


def main():
    init_handles_table()
    with storage.connect(read_only=True) as con:
        slugs = [r[0] for r in con.execute(
            "SELECT native_handle FROM sources WHERE platform='substack' AND status='active'"
        ).fetchall()]
    print(f"Harvesting about pages for {len(slugs)} Substacks...")
    results = asyncio.run(harvest_all(slugs))
    n = persist(results)
    with_handles = sum(1 for v in results.values() if v)
    print(f"\nFetched: {len(results)} pages")
    print(f"With ≥1 social link: {with_handles} ({with_handles/len(results):.0%})")
    print(f"Total handle records inserted: {n}")
    # Stats by platform
    by_plat = defaultdict(int)
    for socials in results.values():
        for plat, _, _ in socials:
            by_plat[plat] += 1
    print(f"\nBy platform:")
    for plat, n in sorted(by_plat.items(), key=lambda kv: -kv[1]):
        print(f"  {plat:12s} {n}")


if __name__ == "__main__":
    main()
