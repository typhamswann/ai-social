"""
YC company blog scraper — uses the public yc-oss companies dataset.

Data source: https://yc-oss.github.io/api/companies/all.json
A community-maintained mirror of YC's company directory. ~5,690 companies
total, ~3,919 active with valid URLs. Each entry includes name, website,
batch (W26 / S25 / etc.), stage (Early / Growth / Public / Acquired),
status (Active / Inactive / Acquired / Public), industry tags.

Most major VC portfolio pages don't link out to portfolio companies (anti-
traffic-leakage pattern observed via Playwright probes). The YC OSS dataset
is the exception: 100% of entries have website URLs because the data
originates from YC's own company directory.

Pipeline:
  1. Fetch YC companies JSON
  2. Filter (active + has URL, optional: top_company / recent batches)
  3. For each company, probe common blog paths (/blog, /news, etc.)
  4. Where a blog index is found, extract article links + readability text
  5. Persist as items under source `yc:<batch>:<slug>` with rich metadata

Cost: $0. Wall: ~30-60 min for 1,000 companies at concurrency=12.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from urllib.parse import urlparse

import httpx

from .. import storage
from ..adapters.base import NormalizedItem, ItemType
from ._sitemap import fetch_sitemap_dates, lookup_url
from .vc_portfolio_scraper import (
    HEADERS, find_blog_url, _extract_article_links, _extract_article_text,
)


# Items where neither HTML nor sitemap yielded a real date get pushed to a
# far-past sentinel so they exit the stream's recency window. They remain
# fully accessible via similarity retrieval.
UNKNOWN_DATE_SENTINEL_DAYS = 365


YC_DATA_URL = "https://yc-oss.github.io/api/companies/all.json"


def _load_yc_companies() -> list[dict]:
    """Fetch the YC OSS companies JSON. Returns list of dicts."""
    with httpx.Client(timeout=60) as client:
        r = client.get(YC_DATA_URL, follow_redirects=True)
        r.raise_for_status()
        return r.json()


def _filter_companies(companies: list[dict], *,
                        statuses: tuple[str, ...] = ("Active",),
                        max_count: int | None = None,
                        top_company_only: bool = False,
                        min_batch_year: int | None = None) -> list[dict]:
    out = []
    for c in companies:
        # Must have valid URL
        url = (c.get("website") or "").strip()
        if not url.startswith("http") or len(url) < 12:
            continue
        # Status filter
        if c.get("status") not in statuses:
            continue
        if top_company_only and not c.get("top_company"):
            continue
        # Batch year filter (e.g., min_batch_year=2023 keeps W23, S23, W24+, etc.)
        if min_batch_year is not None:
            batch = (c.get("batch") or "").strip()
            m = re.search(r"(\d{4})", batch)
            if not m or int(m.group(1)) < min_batch_year:
                continue
        out.append(c)
    # Sort: top_company first, then by most recent batch
    def _batch_key(c):
        b = c.get("batch") or ""
        m = re.search(r"(\d{4})", b)
        year = int(m.group(1)) if m else 0
        season = 1 if "Winter" in b else 0  # Winter > Summer in calendar within year
        return (1 if c.get("top_company") else 0, year, season)
    out.sort(key=_batch_key, reverse=True)
    if max_count:
        out = out[:max_count]
    return out


def _ensure_source(con, company: dict) -> str:
    slug = company.get("slug") or re.sub(r"[^a-z0-9_]", "_", (company.get("name") or "").lower())
    batch = (company.get("batch") or "Unknown").replace(" ", "_")
    source_id = f"yc:{batch}:{slug}"[:120]
    existing = con.execute("SELECT 1 FROM sources WHERE source_id = ?", [source_id]).fetchone()
    if not existing:
        con.execute(
            "INSERT INTO sources(source_id, platform, native_handle, display_name, "
            "topical_cluster, is_primary, audience_size, discovery_path, "
            "ingest_config, freshness_target_h, status, tweet_role) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            [source_id, "yc", company.get("website"),
             f"{company.get('name')} ({company.get('batch')})",
             None, True, -1,
             json.dumps({
                 "strategy": "yc_oss_companies",
                 "yc_slug": slug, "batch": company.get("batch"),
                 "stage": company.get("stage"),
                 "industries": company.get("industries"),
                 "top_company": bool(company.get("top_company")),
             }),
             json.dumps({}),
             24, "active", "mainstream"],
        )
    return source_id


async def scrape_one(client: httpx.AsyncClient, company: dict, max_articles: int) -> dict:
    url = company.get("website")
    if not url:
        return {"company": company, "items": []}
    domain = urlparse(url).netloc.lower().replace("www.", "")
    if not domain:
        return {"company": company, "items": []}

    # Phase A: find blog URL by probing common paths (logic from vc_portfolio_scraper)
    blog_url = await find_blog_url(client, domain)
    out = {"company": company, "domain": domain, "blog_url": blog_url, "items": []}
    if not blog_url:
        return out

    # Phase B: extract articles from blog index
    try:
        r = await client.get(blog_url, headers=HEADERS, follow_redirects=True, timeout=15)
        if r.status_code != 200:
            return out
        article_urls = _extract_article_links(r.text, str(r.url))[:max_articles]
        sitemap_map: dict | None = None
        for au in article_urls:
            try:
                ar = await client.get(au, headers=HEADERS, follow_redirects=True, timeout=15)
                if ar.status_code != 200 or "html" not in ar.headers.get("content-type", "").lower():
                    continue
                ext = _extract_article_text(ar.text)
                if ext.get("n_chars", 0) < 400:
                    continue
                pub = ext.get("published_at")
                date_source = "html" if pub else None
                if not pub:
                    # Lazily fetch sitemap once per company
                    if sitemap_map is None:
                        sitemap_map = await fetch_sitemap_dates(client, domain)
                    pub = lookup_url(sitemap_map, str(ar.url))
                    if pub:
                        date_source = "sitemap"
                out["items"].append({
                    "url": str(ar.url),
                    "title": ext["title"],
                    "text": ext["text"],
                    "published_at": pub,
                    "date_source": date_source,
                })
            except Exception:
                continue
    except Exception:
        pass
    return out


def _load_known_no_blog_slugs() -> set[str]:
    """Companies that we've previously determined have no discoverable blog.
    Stored as a special source row with notes='no_blog' so the daily rerun
    can skip them (saves ~60% of probe time)."""
    out: set[str] = set()
    with storage.connect(read_only=True) as con:
        rows = con.execute(
            "SELECT source_id FROM sources WHERE platform='yc' AND notes='no_blog'"
        ).fetchall()
    for (sid,) in rows:
        # source_id format: yc:<batch>:<slug>
        parts = sid.split(":", 2)
        if len(parts) == 3:
            out.add(parts[2])
    return out


def _record_no_blog(con, company: dict) -> None:
    """Store a no-blog marker so we skip this company on re-runs."""
    slug = company.get("slug") or re.sub(r"[^a-z0-9_]", "_", (company.get("name") or "").lower())
    batch = (company.get("batch") or "Unknown").replace(" ", "_")
    source_id = f"yc:{batch}:{slug}"[:120]
    con.execute(
        "INSERT INTO sources(source_id, platform, native_handle, display_name, "
        "is_primary, audience_size, discovery_path, ingest_config, "
        "freshness_target_h, status, tweet_role, notes) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?) "
        "ON CONFLICT(source_id) DO UPDATE SET notes='no_blog'",
        [source_id, "yc", company.get("website"),
         f"{company.get('name')} ({company.get('batch')})",
         False, -1,
         json.dumps({"strategy": "yc_oss_companies",
                     "yc_slug": slug, "batch": company.get("batch")}),
         json.dumps({}),
         168, "inactive", "mainstream",  # weekly re-check, status inactive
         "no_blog"],
    )


async def run_async(companies: list[dict], max_articles: int = 5,
                     concurrency: int = 12, skip_known_no_blog: bool = True) -> list[dict]:
    if skip_known_no_blog:
        skip_set = _load_known_no_blog_slugs()
        before = len(companies)
        companies = [c for c in companies if c.get("slug") not in skip_set]
        skipped = before - len(companies)
        if skipped:
            print(f"  skipping {skipped} companies previously found to have no blog")
    sem = asyncio.Semaphore(concurrency)
    results = []
    t0 = time.time()
    done = [0]

    async def one(client, c):
        async with sem:
            r = await scrape_one(client, c, max_articles)
        done[0] += 1
        if done[0] % 50 == 0:
            elapsed = time.time() - t0
            rate = done[0] / max(elapsed, 0.1)
            with_blog = sum(1 for x in results if x.get("blog_url"))
            n_articles = sum(len(x.get("items", [])) for x in results)
            print(f"  {done[0]}/{len(companies)} ({rate:.1f}/s, "
                  f"with_blog={with_blog}, articles={n_articles}, "
                  f"elapsed={elapsed:.0f}s)", flush=True)
        results.append(r)
        return r

    async with httpx.AsyncClient(
        timeout=20,
        limits=httpx.Limits(max_connections=64, max_keepalive_connections=32),
    ) as client:
        await asyncio.gather(*[one(client, c) for c in companies])
    return results


def persist(results: list[dict]) -> int:
    """Persist articles into items, ensuring per-company source rows.
    Also records 'no_blog' marker for companies where blog wasn't found."""
    items_to_persist: list[tuple[str, NormalizedItem]] = []
    with storage.connect() as con:
        for r in results:
            company = r["company"]
            if not r.get("items"):
                # Record no-blog marker if we got far enough to probe
                if "domain" in r and not r.get("blog_url"):
                    try:
                        _record_no_blog(con, company)
                    except Exception:
                        pass
                continue
            source_id = _ensure_source(con, company)
            now_utc = datetime.now(timezone.utc)
            sentinel = now_utc - timedelta(days=UNKNOWN_DATE_SENTINEL_DAYS)
            for it in r["items"]:
                item_id = NormalizedItem.make_id(source_id, it["url"])
                pub = it.get("published_at")
                date_source = it.get("date_source")  # 'html' | 'sitemap' | None
                items_to_persist.append((source_id, NormalizedItem(
                    item_id=item_id, source_id=source_id, native_id=it["url"],
                    item_type=ItemType.ARTICLE,
                    title=it.get("title") or "",
                    body=it["text"][:30000],
                    url=it["url"],
                    published_at=pub or sentinel,
                    metrics={
                        "extracted_n_chars": len(it["text"]),
                        "date_extracted": pub is not None,
                        "date_source": date_source or "sentinel",
                        "yc_batch": company.get("batch"),
                        "yc_stage": company.get("stage"),
                        "yc_top_company": bool(company.get("top_company")),
                        "yc_industries": company.get("industries", []),
                        "yc_one_liner": (company.get("one_liner") or "")[:200],
                    },
                    provenance={"adapter": "yc_company_blogs",
                                 "yc_slug": company.get("slug"),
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-companies", type=int, default=1000,
                    help="Cap on # companies to scrape (default 1000)")
    ap.add_argument("--top-company-only", action="store_true",
                    help="Only scrape companies marked top_company=true")
    ap.add_argument("--min-batch-year", type=int, default=None,
                    help="Skip batches before this year (e.g. 2020)")
    ap.add_argument("--max-articles-per-company", type=int, default=5)
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--statuses", default="Active",
                    help="Comma-sep status filter (default: Active)")
    args = ap.parse_args()

    statuses = tuple(s.strip() for s in args.statuses.split(","))

    print("Fetching YC OSS companies dataset…")
    companies = _load_yc_companies()
    print(f"  loaded {len(companies)} companies")

    filtered = _filter_companies(
        companies, statuses=statuses,
        max_count=args.max_companies,
        top_company_only=args.top_company_only,
        min_batch_year=args.min_batch_year,
    )
    print(f"  filtered to {len(filtered)} (status in {statuses}, "
          f"top_only={args.top_company_only}, min_year={args.min_batch_year})")

    if not filtered:
        return

    print(f"\nScraping blogs for {len(filtered)} YC companies "
          f"(concurrency={args.concurrency}, max {args.max_articles_per_company} articles each)…")
    t0 = time.time()
    results = asyncio.run(run_async(filtered,
                                     max_articles=args.max_articles_per_company,
                                     concurrency=args.concurrency))
    elapsed = time.time() - t0

    n_with_blog = sum(1 for r in results if r.get("blog_url"))
    n_with_articles = sum(1 for r in results if r.get("items"))
    n_articles = sum(len(r.get("items", [])) for r in results)
    print(f"\nResults in {elapsed/60:.1f} min:")
    print(f"  companies scanned:                {len(results)}")
    print(f"  blog page found:                  {n_with_blog}")
    print(f"  yielded ≥1 article:               {n_with_articles}")
    print(f"  total articles extracted:         {n_articles}")

    persisted = persist(results)
    print(f"\nPersisted {persisted} new article items.")


if __name__ == "__main__":
    main()
