"""
VC portfolio scraper.

Two stages:
  Stage 1: For each VC firm in PORTFOLIOS, scrape the portfolio page HTML and
           extract distinct company URLs (off-firm-domain links to startup
           homepages).
  Stage 2: For each unique company URL, probe common blog paths (/blog,
           /news, /resources, /insights) and try to find a blog index. Where
           found, run the same article-extraction logic as blog_scraper.

Cheap: Just HTML scraping + httpx fetches. No LLM cost. ~5-10 min wall.

Run:
  python -m world_context.discovery.vc_portfolio_scraper [--max-companies 200]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from collections import defaultdict
from datetime import datetime, timezone
from urllib.parse import urljoin, urlparse

import httpx

from .. import storage
from ..adapters.base import NormalizedItem, ItemType


HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; ai-social-research/0.1)",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}


# Each entry: (firm_name, portfolio_url, optional regex pattern for company links)
PORTFOLIOS = [
    ("a16z",          "https://a16z.com/portfolio/",                None),
    ("Sequoia",       "https://www.sequoiacap.com/our-companies/",   None),
    ("Founders Fund", "https://foundersfund.com/portfolio/",         None),
    ("Khosla",        "https://www.khoslaventures.com/portfolio/",   None),
    ("Greylock",      "https://greylock.com/portfolio/",             None),
]


# Blacklist domains that are clearly not company sites
BLACKLIST_DOMAINS = {
    "twitter.com", "x.com", "linkedin.com", "facebook.com", "instagram.com",
    "youtube.com", "tiktok.com", "github.com", "medium.com", "google.com",
    "apple.com", "microsoft.com", "amazon.com",
    "crunchbase.com", "wikipedia.org", "techcrunch.com", "forbes.com",
    "bloomberg.com", "wsj.com", "nytimes.com",
    "cookielaw.org", "onetrust.com", "iubenda.com",
    "gravatar.com", "wp.com", "wordpress.com", "vimeo.com",
}


def _domain_of(url: str) -> str:
    try:
        d = urlparse(url).netloc.lower()
        return d[4:] if d.startswith("www.") else d
    except Exception:
        return ""


def _extract_external_links(html: str, base_url: str) -> set[str]:
    """Get all external domains linked from the portfolio page."""
    base_host = _domain_of(base_url)
    domains = set()
    for m in re.finditer(r'href="(https?://[^"#?\s]+)"', html):
        url = m.group(1)
        d = _domain_of(url)
        if not d or d == base_host or d in BLACKLIST_DOMAINS:
            continue
        # Skip obvious assets
        if any(url.lower().endswith(ext) for ext in
               (".jpg", ".jpeg", ".png", ".gif", ".svg", ".pdf", ".zip", ".webp")):
            continue
        domains.add(d)
    return domains


async def scrape_portfolio(client: httpx.AsyncClient, firm_name: str,
                            portfolio_url: str) -> set[str]:
    try:
        r = await client.get(portfolio_url, headers=HEADERS,
                             follow_redirects=True, timeout=30)
        if r.status_code != 200:
            return set()
        return _extract_external_links(r.text, str(r.url))
    except Exception as e:
        print(f"  ✗ {firm_name}: {type(e).__name__}")
        return set()


# ── Per-company blog discovery ──────────────────────────────────────────────

BLOG_PATHS = ("/blog", "/news", "/resources", "/insights", "/blog/", "/news/")


async def find_blog_url(client: httpx.AsyncClient, company_domain: str) -> str | None:
    """Try common blog paths; return the first that returns 200 with text/html."""
    for path in BLOG_PATHS:
        url = f"https://{company_domain}{path}"
        try:
            r = await client.get(url, headers=HEADERS, follow_redirects=True, timeout=10)
            if r.status_code == 200 and "text/html" in r.headers.get("content-type", ""):
                # Heuristic: blog page should have some article-like density
                if r.text.count("<article") > 1 or r.text.count("/blog/") > 5 \
                   or r.text.count("/news/") > 5 or r.text.count("post") > 20:
                    return str(r.url)
        except Exception:
            continue
    return None


def _extract_article_links(html: str, base_url: str) -> list[str]:
    """Reuse logic from blog_scraper but lighter — pull plausible article links."""
    base_host = urlparse(base_url).netloc
    out: list[str] = []
    seen: set[str] = set()
    for m in re.finditer(r'href="([^"#?]+)(?:[?#][^"]*)?"', html):
        href = m.group(1)
        full = urljoin(base_url, href)
        if urlparse(full).netloc != base_host:
            continue
        if full == base_url or full.rstrip("/") == base_url.rstrip("/"):
            continue
        path = urlparse(full).path
        if any(path.endswith(ext) for ext in
               (".jpg", ".jpeg", ".png", ".gif", ".svg", ".pdf", ".css", ".js", ".xml")):
            continue
        if any(seg in path for seg in
               ("/tag/", "/category/", "/author/", "/page/", "/feed/", "/rss/",
                "/about", "/contact", "/careers", "/jobs", "/legal", "/privacy",
                "/terms", "/login", "/signup")):
            continue
        slug = path.rstrip("/").rsplit("/", 1)[-1] if path.rstrip("/") else ""
        if len(slug) < 8 or "-" not in slug:
            continue
        if full in seen:
            continue
        seen.add(full)
        out.append(full)
    return out


def _extract_article_text(html: str) -> dict:
    """Extract title + body + published_at via shared HTML helper."""
    from ._html_extract import extract_article
    return extract_article(html)


async def scrape_company_blog(client: httpx.AsyncClient, company_domain: str,
                                portfolio_firms: list[str],
                                max_articles: int = 5) -> dict:
    blog_url = await find_blog_url(client, company_domain)
    out = {"domain": company_domain, "blog_url": blog_url,
           "items": [], "portfolio_firms": portfolio_firms}
    if not blog_url:
        return out
    try:
        r = await client.get(blog_url, headers=HEADERS, follow_redirects=True, timeout=15)
        if r.status_code != 200:
            return out
        article_urls = _extract_article_links(r.text, str(r.url))[:max_articles]
        for au in article_urls:
            try:
                ar = await client.get(au, headers=HEADERS, follow_redirects=True, timeout=15)
                if ar.status_code != 200 or "html" not in ar.headers.get("content-type", "").lower():
                    continue
                ext = _extract_article_text(ar.text)
                if ext.get("n_chars", 0) < 400:
                    continue
                out["items"].append({
                    "url": str(ar.url),
                    "title": ext["title"],
                    "text": ext["text"],
                    "published_at": ext.get("published_at"),
                })
            except Exception:
                continue
    except Exception:
        pass
    return out


# ── Persistence ─────────────────────────────────────────────────────────────

def _ensure_source(con, domain: str, portfolio_firms: list[str]) -> str:
    source_id = f"vc_portfolio:{domain}"
    existing = con.execute("SELECT 1 FROM sources WHERE source_id = ?", [source_id]).fetchone()
    if not existing:
        con.execute(
            "INSERT INTO sources(source_id, platform, native_handle, display_name, "
            "is_primary, audience_size, discovery_path, ingest_config, "
            "freshness_target_h, status, tweet_role) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            [source_id, "web", f"https://{domain}", domain,
             True, -1,
             json.dumps({"strategy": "vc_portfolio_scraper",
                          "portfolio_firms": portfolio_firms}),
             json.dumps({}),
             24, "active", "mainstream"],
        )
    return source_id


def persist(results: list[dict]) -> int:
    items_to_persist: list[tuple[str, NormalizedItem]] = []
    with storage.connect() as con:
        for r in results:
            if not r.get("items"):
                continue
            domain = r["domain"]
            portfolio_firms = r.get("portfolio_firms", [])
            source_id = _ensure_source(con, domain, portfolio_firms)
            for it in r["items"]:
                item_id = NormalizedItem.make_id(source_id, it["url"])
                items_to_persist.append((source_id, NormalizedItem(
                    item_id=item_id, source_id=source_id, native_id=it["url"],
                    item_type=ItemType.ARTICLE,
                    title=it.get("title") or "",
                    body=it["text"][:30000],
                    url=it["url"],
                    published_at=it.get("published_at") or datetime.now(timezone.utc),
                    metrics={"extracted_n_chars": len(it["text"]),
                              "vc_firms": portfolio_firms,
                              "date_extracted": it.get("published_at") is not None},
                    provenance={"adapter": "vc_portfolio_scraper",
                                 "company_domain": domain,
                                 "fetched_at": datetime.now(timezone.utc).isoformat()},
                )))
        con.commit()
    if not items_to_persist:
        return 0
    from ..ingest import _persist_items
    by_src: dict[str, list] = defaultdict(list)
    for src, it in items_to_persist:
        by_src[src].append(it)
    persisted = 0
    with storage.connect() as con:
        for src, item_list in by_src.items():
            persisted += _persist_items(con, item_list, src)
        con.commit()
    return persisted


async def run_async(max_companies: int, concurrency: int) -> dict:
    sem = asyncio.Semaphore(concurrency)
    t0 = time.time()
    async with httpx.AsyncClient(timeout=30,
                                  limits=httpx.Limits(max_connections=64)) as client:
        # Stage 1: scrape portfolio pages
        print(f"Stage 1: scraping {len(PORTFOLIOS)} VC portfolios…")
        domains_by_firm: dict[str, set[str]] = {}
        for firm, url, _ in PORTFOLIOS:
            domains = await scrape_portfolio(client, firm, url)
            domains_by_firm[firm] = domains
            print(f"  ✓ {firm:<20} {len(domains)} unique external domains")

        # Merge: per-domain → list of firms that link to it
        all_domains: dict[str, list[str]] = {}
        for firm, doms in domains_by_firm.items():
            for d in doms:
                all_domains.setdefault(d, []).append(firm)

        print(f"\n  total unique domains across all portfolios: {len(all_domains)}")
        # Sort: those linked by 2+ firms come first (signal)
        ranked = sorted(all_domains.items(), key=lambda x: -len(x[1]))
        target_domains = ranked[:max_companies]
        print(f"  scraping blogs for top {len(target_domains)} domains "
              f"(2+ portfolio cross-references prioritized)…")

        # Stage 2: for each domain, find + scrape blog
        async def one(domain, firms):
            async with sem:
                return await scrape_company_blog(client, domain, firms)

        results = await asyncio.gather(
            *[one(d, firms) for d, firms in target_domains]
        )

    elapsed = time.time() - t0
    n_with_blog = sum(1 for r in results if r.get("blog_url"))
    n_with_articles = sum(1 for r in results if r.get("items"))
    n_articles = sum(len(r.get("items", [])) for r in results)
    print(f"\nResults in {elapsed:.0f}s:")
    print(f"  domains scanned:                  {len(results)}")
    print(f"  found a blog page:                {n_with_blog}")
    print(f"  yielded ≥1 extracted article:     {n_with_articles}")
    print(f"  total articles extracted:         {n_articles}")
    return {"results": results, "domains_by_firm": domains_by_firm, "all_domains": all_domains}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-companies", type=int, default=300)
    ap.add_argument("--concurrency", type=int, default=10)
    args = ap.parse_args()
    out = asyncio.run(run_async(max_companies=args.max_companies,
                                  concurrency=args.concurrency))
    persisted = persist(out["results"])
    print(f"\nPersisted {persisted} new article items.")


if __name__ == "__main__":
    main()
