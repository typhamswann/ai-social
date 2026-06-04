"""
HN URL follower — fetches the actual articles linked from HN posts.

For each HN post with a non-self URL in a recency window:
  1. Resolve to a domain → ensure a `web:<domain>` source exists in `sources`
  2. Fetch the URL via httpx (per-domain rate limit, retries, charset handling)
  3. Extract main article text via readability-lxml (falls back to bs4)
  4. Persist as item_type='article', parent_item_id=<hn_post.item_id>

Idempotent: skips URLs whose item_id already exists in `items`.

Run:
  python -m world_context.discovery.hn_url_follower [--lookback-h 48] [--limit 200]
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from urllib.parse import urlparse

import httpx

from .. import storage
from ..adapters.base import NormalizedItem, ItemType


HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; ai-social-research/0.1; +github.com/typhamswann)",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
}

# Domains we never want to follow — either self (HN), social media (already ingested),
# or known JS-only / paywalled / video-only that won't yield good extracts.
SKIP_DOMAINS = {
    "news.ycombinator.com", "news.yc.com", "ycombinator.com",
    "twitter.com", "x.com", "t.co", "bsky.app", "bsky.social",
    "facebook.com", "instagram.com", "linkedin.com", "tiktok.com",
    "reddit.com", "old.reddit.com",
    "youtube.com", "youtu.be",  # videos — different pipeline
    # paywall city — keep headline only via RSS instead of fetching
    "ft.com", "wsj.com", "bloomberg.com", "nytimes.com",
}


def _domain_of(url: str) -> str:
    try:
        d = urlparse(url).netloc.lower()
        if d.startswith("www."):
            d = d[4:]
        return d
    except Exception:
        return ""


def _ensure_source(con, domain: str) -> str:
    """Make sure a `web:<domain>` source exists; return its source_id."""
    source_id = f"web:{domain}"
    existing = con.execute(
        "SELECT 1 FROM sources WHERE source_id = ?", [source_id]
    ).fetchone()
    if not existing:
        con.execute(
            "INSERT INTO sources(source_id, platform, native_handle, display_name, "
            "is_primary, audience_size, discovery_path, ingest_config, freshness_target_h, "
            "status, tweet_role) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            [
                source_id, "web", domain, domain,
                False, -1,
                json.dumps({"strategy": "hn_url_follower"}),
                json.dumps({}),
                24, "active", "mainstream",
            ],
        )
    return source_id


async def _fetch(client: httpx.AsyncClient, url: str, sem_per_domain: dict[str, asyncio.Semaphore],
                  retries: int = 2) -> dict:
    """Fetch a URL with per-domain concurrency=2 and retry on transient errors."""
    domain = _domain_of(url)
    sem = sem_per_domain.setdefault(domain, asyncio.Semaphore(2))
    for attempt in range(retries + 1):
        async with sem:
            try:
                r = await client.get(url, headers=HEADERS, follow_redirects=True, timeout=20)
                ct = r.headers.get("content-type", "").lower()
                if r.status_code == 200 and ("html" in ct or "xml" in ct):
                    return {"url": url, "final_url": str(r.url), "status": 200,
                             "html": r.text, "content_type": ct}
                if r.status_code in (401, 403, 451):
                    return {"url": url, "status": r.status_code, "skip_reason": "paywall"}
                if r.status_code in (429, 502, 503, 504) and attempt < retries:
                    await asyncio.sleep(2 ** attempt + 0.5)
                    continue
                return {"url": url, "status": r.status_code, "skip_reason": f"http_{r.status_code}"}
            except (httpx.TimeoutException, httpx.ConnectError, httpx.ReadError) as e:
                if attempt < retries:
                    await asyncio.sleep(2 ** attempt)
                    continue
                return {"url": url, "status": 0, "skip_reason": f"{type(e).__name__}"}
            except Exception as e:
                return {"url": url, "status": 0, "skip_reason": f"{type(e).__name__}: {e!r}"[:100]}
    return {"url": url, "status": 0, "skip_reason": "exhausted"}


def _extract(html: str) -> dict:
    """Run readability-lxml; return {title, text, n_chars}."""
    out = {"title": None, "text": "", "n_chars": 0}
    if not html or len(html) < 200:
        return out
    try:
        from readability import Document
        from bs4 import BeautifulSoup
        doc = Document(html)
        out["title"] = (doc.short_title() or "").strip()
        soup = BeautifulSoup(doc.summary(), "html.parser")
        text = soup.get_text(separator="\n", strip=True)
        # Collapse whitespace
        text = re.sub(r"\n{3,}", "\n\n", text)
        out["text"] = text
        out["n_chars"] = len(text)
    except Exception as e:
        out["error"] = f"{type(e).__name__}"
    return out


async def _run_async(seeds: list[dict], concurrency: int = 12) -> list[dict]:
    """Fetch all seeds in parallel, with global concurrency cap + per-domain cap."""
    sem = asyncio.Semaphore(concurrency)
    sem_per_domain: dict[str, asyncio.Semaphore] = {}
    results: list[dict] = []
    t0 = time.time()
    done = 0

    async with httpx.AsyncClient(timeout=25,
                                  limits=httpx.Limits(max_connections=64, max_keepalive_connections=24)) as client:
        async def one(seed):
            nonlocal done
            async with sem:
                r = await _fetch(client, seed["url"], sem_per_domain)
            r["seed"] = seed
            if r.get("html"):
                ext = _extract(r["html"])
                r.update(ext)
                # don't keep the full HTML in memory after extract
                del r["html"]
            done += 1
            if done % 25 == 0:
                elapsed = time.time() - t0
                print(f"  fetched {done}/{len(seeds)} in {elapsed:.0f}s "
                      f"({done/max(elapsed,0.1):.1f}/s)", flush=True)
            return r

        results = await asyncio.gather(*[one(s) for s in seeds])
    return results


def fetch_and_persist(*, lookback_h: int = 48, limit: int | None = 300,
                      min_score: int = 5, concurrency: int = 12) -> dict:
    """One full pass: query → fetch → extract → persist. Idempotent (skips
    already-fetched URLs by item_id check)."""
    cutoff = datetime.now(timezone.utc) - timedelta(hours=lookback_h)

    # 1. Pull HN candidates
    print(f"Querying HN posts with URLs (last {lookback_h}h, score >= {min_score})…")
    with storage.connect(read_only=True) as con:
        rows = con.execute(
            """
            SELECT i.item_id, i.url, i.title, i.metrics, i.published_at
            FROM items i JOIN sources s USING(source_id)
            WHERE s.platform = 'hn' AND i.item_type = 'post'
              AND i.url IS NOT NULL AND LENGTH(i.url) > 10
              AND i.url LIKE 'http%'
              AND i.published_at IS NOT NULL
              AND i.published_at >= ?
            ORDER BY i.published_at DESC
            """,
            [cutoff],
        ).fetchall()

    seeds = []
    for hn_id, url, title, metrics_json, pub in rows:
        try:
            m = json.loads(metrics_json or "{}")
            score = m.get("score", 0)
        except Exception:
            score = 0
        if score < min_score:
            continue
        d = _domain_of(url)
        if not d or d in SKIP_DOMAINS or any(d.endswith("." + s) for s in SKIP_DOMAINS):
            continue
        seeds.append({"hn_item_id": hn_id, "url": url, "hn_title": title,
                       "score": score, "published_at": pub, "domain": d})
    print(f"  candidates after filter: {len(seeds)}")

    if limit:
        seeds = seeds[:limit]

    # 2. Filter out already-fetched URLs (idempotency)
    proposed_item_ids = []
    for s in seeds:
        domain = s["domain"]
        source_id = f"web:{domain}"
        item_id = NormalizedItem.make_id(source_id, s["url"])
        s["proposed_item_id"] = item_id
        s["proposed_source_id"] = source_id
        proposed_item_ids.append(item_id)

    with storage.connect(read_only=True) as con:
        if proposed_item_ids:
            marks = ",".join(["?"] * len(proposed_item_ids))
            existing = {r[0] for r in con.execute(
                f"SELECT item_id FROM items WHERE item_id IN ({marks})", proposed_item_ids
            ).fetchall()}
        else:
            existing = set()
    seeds_to_fetch = [s for s in seeds if s["proposed_item_id"] not in existing]
    print(f"  {len(seeds) - len(seeds_to_fetch)} already-fetched (skip), "
          f"{len(seeds_to_fetch)} to fetch")

    if not seeds_to_fetch:
        return {"fetched": 0, "extracted": 0, "persisted": 0, "skipped_existing": len(seeds)}

    # 3. Fetch in parallel
    results = asyncio.run(_run_async(seeds_to_fetch, concurrency=concurrency))

    # 4. Extract + build NormalizedItems
    items_to_persist: list[tuple[str, NormalizedItem]] = []
    n_extracted = 0
    skip_reasons = defaultdict(int)
    for r in results:
        seed = r["seed"]
        if r.get("n_chars", 0) < 200:
            skip_reasons[r.get("skip_reason") or "short_extract"] += 1
            continue
        n_extracted += 1
        source_id = seed["proposed_source_id"]
        # parse published_at: use HN published_at as a proxy (better than nothing,
        # we don't reliably know the article publish time)
        item = NormalizedItem(
            item_id=seed["proposed_item_id"],
            source_id=source_id,
            native_id=seed["url"],
            item_type=ItemType.ARTICLE,
            parent_item_id=seed["hn_item_id"],
            title=r.get("title") or seed.get("hn_title") or "",
            body=r.get("text", "")[:30000],   # cap body to 30K chars
            url=r.get("final_url") or seed["url"],
            published_at=seed["published_at"],
            metrics={
                "extracted_n_chars": r.get("n_chars", 0),
                "hn_score": seed.get("score", 0),
                "fetch_status": r.get("status"),
            },
            provenance={
                "adapter": "hn_url_follower",
                "discovered_via": f"hn:{seed['hn_item_id']}",
                "fetched_at": datetime.now(timezone.utc).isoformat(),
            },
        )
        items_to_persist.append((source_id, item))

    print(f"  extracted {n_extracted}/{len(results)} successfully")
    if skip_reasons:
        print("  skip reasons:")
        for k, v in sorted(skip_reasons.items(), key=lambda x: -x[1])[:10]:
            print(f"    {k}: {v}")

    # 5. Persist (one source at a time so _ensure_source + _persist_items can interleave)
    if not items_to_persist:
        return {"fetched": len(results), "extracted": 0, "persisted": 0,
                "skipped_existing": len(seeds) - len(seeds_to_fetch)}

    # Group by source for efficient persist
    by_source: dict[str, list[NormalizedItem]] = defaultdict(list)
    for src, it in items_to_persist:
        by_source[src].append(it)

    persisted = 0
    with storage.connect() as con:
        # Ensure all sources exist first (single pass)
        for src in by_source:
            domain = src.split(":", 1)[1]
            _ensure_source(con, domain)
        con.commit()
        # Now insert items source-by-source
        from ..ingest import _persist_items
        for src, item_list in by_source.items():
            n = _persist_items(con, item_list, src)
            persisted += n
        con.commit()

    print(f"  persisted {persisted} items across {len(by_source)} domain sources")
    return {
        "fetched": len(results),
        "extracted": n_extracted,
        "persisted": persisted,
        "skipped_existing": len(seeds) - len(seeds_to_fetch),
        "n_domains": len(by_source),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lookback-h", type=int, default=48,
                    help="Look back this many hours into HN history")
    ap.add_argument("--limit", type=int, default=300,
                    help="Cap on # URLs to fetch this run")
    ap.add_argument("--min-score", type=int, default=5,
                    help="Skip HN posts below this score")
    ap.add_argument("--concurrency", type=int, default=12)
    args = ap.parse_args()
    out = fetch_and_persist(
        lookback_h=args.lookback_h, limit=args.limit,
        min_score=args.min_score, concurrency=args.concurrency,
    )
    print()
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
