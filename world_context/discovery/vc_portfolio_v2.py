"""
VC portfolio scraper v2 — combines name extraction (Playwright) with URL
resolution (Gemini Flash) to scrape blogs from VCs that hide URLs.

Pipeline:
  1. Read pre-extracted names from data/eval/vc_portfolio_names_combined.json
     (run vc_name_extractor.py first to populate)
  2. Resolve each name → website URL via Gemini Flash + HEAD validation
  3. For each resolved URL, run the existing blog-discovery logic
  4. Persist articles into items table

This replaces the limited vc_portfolio_scraper (which could only handle
static-HTML VCs) — handles a16z, Sequoia, FF, Bessemer, Lightspeed,
General Catalyst, IVP, etc., even though their portfolio pages don't
link out.

Run:
  python -m world_context.discovery.vc_portfolio_v2 [--max-companies 1500]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlparse

import httpx

from .. import storage
from ..adapters.base import NormalizedItem, ItemType
from ._sitemap import fetch_sitemap_dates, lookup_url
from ._url_resolver import resolve_names
from .vc_portfolio_scraper import (
    HEADERS, find_blog_url, _extract_article_links, _extract_article_text,
)


# Items where neither HTML nor sitemap yielded a real date get pushed to a
# far-past sentinel so they exit the stream's recency window. They remain
# accessible via similarity retrieval.
UNKNOWN_DATE_SENTINEL_DAYS = 365


def _slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9_]+", "_", name.lower()).strip("_")[:60]


def _ensure_source(con, name: str, domain: str, vc_firms: list[str]) -> str:
    source_id = f"vc_co:{_slugify(name)}"[:120]
    existing = con.execute("SELECT 1 FROM sources WHERE source_id = ?", [source_id]).fetchone()
    if not existing:
        con.execute(
            "INSERT INTO sources(source_id, platform, native_handle, display_name, "
            "is_primary, audience_size, discovery_path, ingest_config, "
            "freshness_target_h, status, tweet_role) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            [source_id, "web", f"https://{domain}", name,
             True, -1,
             json.dumps({"strategy": "vc_portfolio_v2", "vc_firms": vc_firms,
                          "company_name": name}),
             json.dumps({}),
             24, "active", "mainstream"],
        )
    return source_id


async def scrape_company_blog(client: httpx.AsyncClient, name: str, url: str,
                                vc_firms: list[str], max_articles: int) -> dict:
    domain = urlparse(url).netloc.lower().replace("www.", "")
    out = {"name": name, "url": url, "domain": domain,
           "vc_firms": vc_firms, "blog_url": None, "items": []}
    if not domain:
        return out
    blog_url = await find_blog_url(client, domain)
    out["blog_url"] = blog_url
    if not blog_url:
        return out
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


async def run_async(name_to_url: dict[str, str], name_to_firms: dict[str, list[str]],
                     max_articles: int = 5, concurrency: int = 16) -> list[dict]:
    sem = asyncio.Semaphore(concurrency)
    results: list[dict] = []
    t0 = time.time()
    done = 0
    async with httpx.AsyncClient(timeout=20,
                                  limits=httpx.Limits(max_connections=64, max_keepalive_connections=32)) as client:
        async def one(name, url):
            nonlocal done
            async with sem:
                r = await scrape_company_blog(client, name, url,
                                                name_to_firms.get(name, []),
                                                max_articles)
            done += 1
            results.append(r)
            if done % 50 == 0:
                rate = done / max(time.time() - t0, 0.1)
                with_blog = sum(1 for x in results if x.get("blog_url"))
                n_articles = sum(len(x.get("items", [])) for x in results)
                print(f"  {done}/{len(name_to_url)} ({rate:.1f}/s, "
                      f"with_blog={with_blog}, articles={n_articles})", flush=True)
            return r

        await asyncio.gather(*[one(n, u) for n, u in name_to_url.items()])
    return results


def persist(results: list[dict]) -> int:
    items_to_persist: list[tuple[str, NormalizedItem]] = []
    with storage.connect() as con:
        for r in results:
            if not r.get("items"):
                continue
            source_id = _ensure_source(con, r["name"], r["domain"], r.get("vc_firms", []))
            now_utc = datetime.now(timezone.utc)
            sentinel = now_utc - timedelta(days=UNKNOWN_DATE_SENTINEL_DAYS)
            for it in r["items"]:
                item_id = NormalizedItem.make_id(source_id, it["url"])
                pub = it.get("published_at")
                date_source = it.get("date_source")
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
                        "company_name": r["name"],
                        "vc_firms": r.get("vc_firms", []),
                    },
                    provenance={"adapter": "vc_portfolio_v2",
                                 "company_domain": r["domain"],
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
    ap.add_argument("--names-file", default="data/eval/vc_portfolio_names_combined.json")
    ap.add_argument("--max-companies", type=int, default=2000)
    ap.add_argument("--max-articles-per-company", type=int, default=4)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--resolve-batch", type=int, default=25)
    args = ap.parse_args()

    names_path = Path(args.names_file)
    if not names_path.exists():
        print(f"  ✗ {names_path} missing — run "
              f"`python -m world_context.discovery.vc_name_extractor` first")
        return

    name_to_firms = json.loads(names_path.read_text())
    names = list(name_to_firms.keys())[:args.max_companies]
    print(f"Loaded {len(names)} VC portfolio names from {names_path}")

    print(f"\nResolving names → URLs via Gemini Flash + HEAD validation…")
    t0 = time.time()
    name_to_url = asyncio.run(resolve_names(
        names,
        hint="VC-funded startups",
        batch_size=args.resolve_batch,
        concurrency=4,
    ))
    print(f"  resolved {len(name_to_url)}/{len(names)} ({100*len(name_to_url)/len(names):.0f}%) "
          f"in {time.time() - t0:.0f}s")

    if not name_to_url:
        print("  ✗ no URLs resolved")
        return

    print(f"\nScraping blogs for {len(name_to_url)} resolved companies "
          f"(concurrency={args.concurrency})…")
    t0 = time.time()
    results = asyncio.run(run_async(name_to_url, name_to_firms,
                                      max_articles=args.max_articles_per_company,
                                      concurrency=args.concurrency))
    elapsed = time.time() - t0

    n_with_blog = sum(1 for r in results if r.get("blog_url"))
    n_with_articles = sum(1 for r in results if r.get("items"))
    n_articles = sum(len(r.get("items", [])) for r in results)
    print(f"\nResults in {elapsed/60:.1f} min:")
    print(f"  companies probed:                {len(results)}")
    print(f"  blog page found:                 {n_with_blog}")
    print(f"  yielded ≥1 article:              {n_with_articles}")
    print(f"  total articles extracted:        {n_articles}")

    persisted = persist(results)
    print(f"\nPersisted {persisted} new article items.")


if __name__ == "__main__":
    main()
