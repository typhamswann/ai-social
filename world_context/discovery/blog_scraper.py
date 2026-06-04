"""
Generic blog-index scraper.

For each (org_name, blog_index_url) tuple, fetches the index page, extracts
article links via heuristics, fetches each article, and persists via readability
extraction. Works for blogs that don't expose RSS (Anthropic, DeepMind, Meta AI,
Mistral, Linear, Notion, Heatmap, etc.).

Used by:
  - This script directly (run with --target lab/company)
  - The VC portfolio scraper (per-company blog discovery)

Idempotent: items keyed by source_id + article URL, skipped on re-run.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from urllib.parse import urljoin, urlparse

import httpx

from .. import storage
from ..adapters.base import NormalizedItem, ItemType
from ._sitemap import fetch_sitemap_dates, lookup_url


# Items where neither HTML nor sitemap yielded a real date get pushed to a
# far-past sentinel so they exit the stream's recency window. They remain
# accessible via similarity retrieval.
UNKNOWN_DATE_SENTINEL_DAYS = 365


HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; ai-social-research/0.1)",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
}


# ── Curated lab/company targets ─────────────────────────────────────────────
# Each entry: (display_name, blog_index_url, optional path-pattern hint).
# Path-pattern is a regex on the URL the article must match to be admitted as
# an article — to avoid scraping nav links, careers pages, etc. None = use
# generic heuristics.

TARGETS: list[tuple[str, str, str | None, str]] = [
    # name                          # blog index                              # path-pattern (regex on URL)        # cluster
    ("Anthropic news",              "https://www.anthropic.com/news",          r"/news/",                            "ai_ml"),
    ("Anthropic research",          "https://www.anthropic.com/research",      r"/research/",                        "ai_ml"),
    ("Anthropic engineering",       "https://www.anthropic.com/engineering",   r"/engineering/",                     "ai_ml"),
    ("DeepMind blog",               "https://deepmind.google/discover/blog/",  r"/discover/blog/",                   "ai_ml"),
    ("Meta AI blog",                "https://ai.meta.com/blog/",               r"/blog/",                            "ai_ml"),
    ("Mistral news",                "https://mistral.ai/news",                 r"/news/",                            "ai_ml"),
    ("Cohere blog",                 "https://cohere.com/blog",                 r"/blog/",                            "ai_ml"),
    ("AI21 blog",                   "https://www.ai21.com/blog",               r"/blog/",                            "ai_ml"),
    ("Together AI blog",            "https://www.together.ai/blog",            r"/blog/",                            "ai_ml"),
    ("Modal blog",                  "https://modal.com/blog",                  r"/blog/",                            "software_eng"),
    ("Anyscale",                    "https://anyscale.com/blog",               r"/blog/",                            "ai_ml"),
    ("AI2 blog",                    "https://allenai.org/blog",                r"/blog/",                            "ai_ml"),
    ("Stanford HAI",                "https://hai.stanford.edu/news",           r"/news/",                            "ai_ml"),
    ("MIT CSAIL news",              "https://www.csail.mit.edu/news",          r"/news/",                            "ai_ml"),
    ("METR blog",                   "https://metr.org/blog",                   r"/blog/",                            "ai_ml"),
    ("Apollo Research",             "https://www.apolloresearch.ai/blog",      r"/blog/",                            "ai_ml"),
    ("Cerebras blog",               "https://www.cerebras.net/blog/",          r"/blog/",                            "ai_ml"),
    ("Groq blog",                   "https://groq.com/blog/",                  r"/blog/",                            "ai_ml"),
    ("SambaNova blog",              "https://sambanova.ai/blog",               r"/blog/",                            "ai_ml"),
    ("Cursor blog",                 "https://www.cursor.com/blog",             r"/blog/",                            "software_eng"),
    ("Glean blog",                  "https://www.glean.com/blog",              r"/blog/",                            "software_eng"),
    ("Cognition AI blog",           "https://www.cognition.ai/blog",           r"/blog/",                            "software_eng"),
    ("Replit blog",                 "https://blog.replit.com",                 None,                                  "software_eng"),
    ("Linear blog",                 "https://linear.app/blog",                 r"/blog/",                            "software_eng"),
    ("Notion blog",                 "https://www.notion.so/blog",              r"/blog/",                            "software_eng"),
    ("Vercel blog",                 "https://vercel.com/blog",                 r"/blog/",                            "software_eng"),
    ("Heatmap News",                "https://heatmap.news/",                    r"/articles/|/[a-z0-9-]+/",           None),
    ("Perplexity blog",             "https://www.perplexity.ai/hub",           r"/hub/",                             "ai_ml"),
    ("Reka",                        "https://reka.ai/news/",                    r"/news/",                            "ai_ml"),
    ("Sakana AI",                   "https://sakana.ai/blog/",                  r"/blog/",                            "ai_ml"),
    ("Black Forest Labs",           "https://blackforestlabs.ai/blog/",         r"/blog/",                            "ai_ml"),
    ("Magic.dev blog",              "https://magic.dev/blog",                   r"/blog/",                            "software_eng"),
    ("Pika blog",                   "https://pika.art/blog",                    r"/blog/",                            "ai_ml"),
    ("Runway blog",                 "https://research.runwayml.com",            None,                                  "ai_ml"),
    ("Eleven Labs blog",            "https://elevenlabs.io/blog",               r"/blog/",                            "ai_ml"),
    ("Hugging Face Daily Papers",   "https://huggingface.co/papers",            r"/papers/",                          "ai_ml"),
    ("Modular blog",                "https://www.modular.com/blog",             r"/blog/",                            "software_eng"),
    ("MosaicML blog",               "https://www.databricks.com/blog/category/generative-ai", r"/blog/",            "ai_ml"),
    ("a16z articles",               "https://a16z.com/articles/",               r"/articles/",                       "markets_macro"),
    ("a16z AI",                     "https://a16z.com/ai/",                     r"/ai/",                             "ai_ml"),
    ("Sequoia perspectives",        "https://www.sequoiacap.com/perspectives/", r"/perspectives/",                   "markets_macro"),
    ("Founders Fund essays",        "https://foundersfund.com/category/articles/", r"/[0-9]{4}/",                  "markets_macro"),
]


def _domain_of(url: str) -> str:
    d = urlparse(url).netloc.lower()
    return d[4:] if d.startswith("www.") else d


def _extract_article_links(html: str, base_url: str, path_pattern: str | None) -> list[str]:
    """Extract candidate article URLs from a blog index page."""
    base_host = urlparse(base_url).netloc
    out: list[str] = []
    seen: set[str] = set()
    # Find all hrefs
    for m in re.finditer(r'href="([^"#?]+)(?:[?#][^"]*)?"', html):
        href = m.group(1)
        full = urljoin(base_url, href)
        # Same-host only
        if urlparse(full).netloc != base_host:
            continue
        if full == base_url or full.rstrip("/") == base_url.rstrip("/"):
            continue
        # Skip obvious non-article paths
        path = urlparse(full).path
        bad = any(path.endswith(ext) for ext in
                  (".jpg", ".jpeg", ".png", ".gif", ".svg", ".pdf", ".css", ".js", ".xml"))
        if bad:
            continue
        if any(seg in path for seg in
               ("/tag/", "/category/", "/author/", "/page/", "/feed/", "/rss/",
                "/about", "/contact", "/careers", "/jobs", "/legal", "/privacy",
                "/terms", "/login", "/signup")):
            continue
        # If path_pattern provided, require URL match
        if path_pattern and not re.search(path_pattern, full):
            continue
        # Heuristic: article URLs typically have a slug with hyphens, longer than 8 chars
        slug = path.rstrip("/").rsplit("/", 1)[-1] if path.rstrip("/") else ""
        if len(slug) < 8 or "-" not in slug:
            # Some sites use date paths; allow if path_pattern matched explicitly
            if not path_pattern:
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


async def scrape_one_target(client: httpx.AsyncClient, target: tuple,
                              max_articles: int = 10) -> dict:
    name, blog_url, path_pattern, cluster = target
    out = {"name": name, "blog_url": blog_url, "found": 0, "extracted": 0, "items": []}
    try:
        r = await client.get(blog_url, headers=HEADERS, follow_redirects=True, timeout=20)
        if r.status_code != 200:
            out["error"] = f"index HTTP {r.status_code}"
            return out
        article_urls = _extract_article_links(r.text, str(r.url), path_pattern)
        out["found"] = len(article_urls)
        # Fetch up to N articles
        article_urls = article_urls[:max_articles]
        sitemap_map: dict | None = None
        domain = urlparse(blog_url).netloc.lower().replace("www.", "")
        for au in article_urls:
            try:
                ar = await client.get(au, headers=HEADERS, follow_redirects=True, timeout=20)
                if ar.status_code != 200 or "html" not in ar.headers.get("content-type", "").lower():
                    continue
                ext = _extract_article_text(ar.text)
                if ext.get("n_chars", 0) < 300:
                    continue
                pub = ext.get("published_at")
                date_source = "html" if pub else None
                if not pub and domain:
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
                    "cluster": cluster,
                })
                out["extracted"] += 1
            except Exception:
                continue
    except Exception as e:
        out["error"] = f"{type(e).__name__}"
    return out


def _ensure_source(con, name: str, blog_url: str, cluster: str | None) -> str:
    domain = _domain_of(blog_url)
    # Stable id: web_blog:<domain>/<safe-name>
    safe_name = re.sub(r"[^a-z0-9_]", "_", name.lower())[:40]
    source_id = f"web_blog:{domain}/{safe_name}"
    existing = con.execute("SELECT 1 FROM sources WHERE source_id = ?", [source_id]).fetchone()
    if not existing:
        con.execute(
            "INSERT INTO sources(source_id, platform, native_handle, display_name, "
            "topical_cluster, is_primary, audience_size, discovery_path, "
            "ingest_config, freshness_target_h, status, tweet_role) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            [source_id, "web", blog_url, name, cluster, True, -1,
             json.dumps({"strategy": "blog_scraper"}),
             json.dumps({}), 24, "active", "mainstream"],
        )
    return source_id


async def run_async(targets: list[tuple], max_articles_per_target: int = 10,
                     concurrency: int = 6) -> list[dict]:
    sem = asyncio.Semaphore(concurrency)
    results = []
    async with httpx.AsyncClient(timeout=25,
                                  limits=httpx.Limits(max_connections=64, max_keepalive_connections=24)) as client:
        async def one(t):
            async with sem:
                return await scrape_one_target(client, t, max_articles=max_articles_per_target)
        results = await asyncio.gather(*[one(t) for t in targets])
    return results


def persist(results: list[dict]) -> int:
    items_to_persist: list[tuple[str, NormalizedItem]] = []
    with storage.connect() as con:
        for r in results:
            if not r.get("items"):
                continue
            # Re-derive (name, blog_url, cluster) from the scrape result
            name = r["name"]
            blog_url = r["blog_url"]
            # cluster is per-item; use first item's
            cluster = r["items"][0].get("cluster")
            source_id = _ensure_source(con, name, blog_url, cluster)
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
                    metrics={"extracted_n_chars": len(it["text"]),
                              "date_extracted": pub is not None,
                              "date_source": date_source or "sentinel"},
                    provenance={"adapter": "blog_scraper", "blog_index": blog_url,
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
    ap.add_argument("--max-articles-per-target", type=int, default=10)
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--limit-targets", type=int, default=None)
    args = ap.parse_args()

    targets = TARGETS[:args.limit_targets] if args.limit_targets else TARGETS
    print(f"Scraping {len(targets)} blog targets…")
    t0 = time.time()
    results = asyncio.run(run_async(targets,
                                     max_articles_per_target=args.max_articles_per_target,
                                     concurrency=args.concurrency))
    elapsed = time.time() - t0

    n_targets_ok = sum(1 for r in results if r.get("extracted", 0) > 0)
    n_articles_total = sum(r.get("extracted", 0) for r in results)
    print(f"\n{n_targets_ok}/{len(results)} targets returned articles "
          f"({n_articles_total} articles total) in {elapsed:.0f}s")

    print("\nPer-target results:")
    for r in sorted(results, key=lambda x: -x.get("extracted", 0)):
        if r.get("extracted", 0) > 0:
            print(f"  ✓ {r['name']:<35} {r['extracted']:>3} articles "
                  f"(found {r.get('found', 0)} candidate links)")
        else:
            err = r.get("error", "no articles extracted")
            print(f"  ✗ {r['name']:<35} {err}")

    persisted = persist(results)
    print(f"\nPersisted {persisted} new article items.")


if __name__ == "__main__":
    main()
