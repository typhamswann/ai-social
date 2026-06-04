"""
DEV.to top-author harvest — uses the public Forem API (no auth required) to:
  1. Walk top-articles feeds (top=7, top=30, top=365) → collect unique authors.
  2. Filter to authors who appeared multiple times OR have ≥MIN_POSTS articles.
  3. For each surviving author, fetch their recent N articles via
     `GET /api/articles?username=<name>&per_page=30`.
  4. Register one source per author (`devto:<username>`) and persist articles.

Why this shape (per-author sources, not a global firehose source):
  - Author-level sources let candidate_authors threshold (5 items) work cleanly.
  - DEV.to articles are full posts, not threadable — no comment-tree depth.
  - Voice diversity comes from picking active practitioners across languages /
    domains: Rust/Go/web/devops/AI/ML side projects.

Free, no-key API: https://developers.forem.com/api/

Idempotent: items keyed by source_id+article_id; sources upserted on re-run.

Usage:
  python -m world_context.discovery.devto_top_authors
  python -m world_context.discovery.devto_top_authors --max-authors 80
  python -m world_context.discovery.devto_top_authors --discover-only
"""
from __future__ import annotations

import argparse
import time
from collections import Counter
from datetime import datetime, timezone

import duckdb
import httpx

from .. import storage
from ..adapters.base import ItemType, NormalizedItem
from ..config import DUCKDB_PATH


UA = "Mozilla/5.0 (compatible; ai-social-research/0.1)"
DEVTO_BASE = "https://dev.to/api"
DB_LOCK_RETRY_SECONDS = 5
DB_LOCK_MAX_WAIT = 600


def _connect_with_retry(*, verbose: bool = True) -> duckdb.DuckDBPyConnection:
    waited = 0
    while True:
        try:
            return duckdb.connect(str(DUCKDB_PATH))
        except Exception as e:
            msg = str(e)
            if "Conflicting lock" in msg or "Could not set lock" in msg:
                if waited >= DB_LOCK_MAX_WAIT:
                    raise
                if verbose and waited == 0:
                    print(f"  [db] locked; retrying every {DB_LOCK_RETRY_SECONDS}s")
                time.sleep(DB_LOCK_RETRY_SECONDS)
                waited += DB_LOCK_RETRY_SECONDS
                continue
            raise


# ── Discovery ─────────────────────────────────────────────────────────────────────

def _walk_top_articles(client: httpx.Client, top: int, *, pages: int = 5,
                       per_page: int = 100) -> list[dict]:
    """List top articles for a window (top in days). Returns minimal article stubs."""
    out: list[dict] = []
    for page in range(1, pages + 1):
        try:
            r = client.get(f"{DEVTO_BASE}/articles",
                           params={"per_page": per_page, "top": top, "page": page})
        except Exception as e:
            print(f"  [devto] top={top} page={page} http err {e!r}")
            break
        if r.status_code != 200:
            print(f"  [devto] top={top} page={page} status {r.status_code}")
            break
        data = r.json() or []
        if not data:
            break
        out.extend(data)
        time.sleep(0.3)
    return out


def _discover_authors(*, max_authors: int = 100, top_windows: tuple[int, ...] = (7, 30, 365),
                      pages_per_window: int = 5, min_appearances: int = 2,
                      verbose: bool = True) -> list[dict]:
    """Returns [{username, name, n_appearances, total_reactions}, …] sorted by activity."""
    counter: Counter = Counter()
    info: dict[str, dict] = {}
    with httpx.Client(timeout=20, headers={"User-Agent": UA}) as client:
        for top in top_windows:
            articles = _walk_top_articles(client, top, pages=pages_per_window)
            if verbose:
                print(f"  top={top:>3}d: {len(articles):>4} articles fetched")
            for a in articles:
                u = a.get("user") or {}
                username = u.get("username")
                if not username:
                    continue
                counter[username] += 1
                if username not in info:
                    info[username] = {
                        "username": username,
                        "name": u.get("name") or username,
                        "twitter_username": u.get("twitter_username"),
                        "github_username": u.get("github_username"),
                        "website_url": u.get("website_url"),
                        "total_reactions": 0,
                    }
                info[username]["total_reactions"] += a.get("public_reactions_count", 0)
    out = []
    for u, n in counter.most_common():
        if n < min_appearances:
            break  # most_common is sorted; once below threshold, done
        d = info[u]
        d["n_appearances"] = n
        out.append(d)
    return out[:max_authors]


def _fetch_author_articles(client: httpx.Client, username: str, *, per_page: int = 30) -> list[dict]:
    """Last `per_page` articles for a given username — full body included."""
    try:
        r = client.get(f"{DEVTO_BASE}/articles", params={"username": username, "per_page": per_page})
    except Exception as e:
        print(f"    [devto] {username} list err {e!r}")
        return []
    if r.status_code != 200:
        print(f"    [devto] {username} list status {r.status_code}")
        return []
    listing = r.json() or []
    # Listing endpoint returns description-only; fetch full body per article
    out = []
    for stub in listing:
        aid = stub.get("id")
        if not aid:
            continue
        try:
            r2 = client.get(f"{DEVTO_BASE}/articles/{aid}")
        except Exception:
            continue
        if r2.status_code != 200:
            continue
        out.append(r2.json())
        time.sleep(0.15)
    return out


# ── Source registration + persist ─────────────────────────────────────────────────

def _register_author_source(con, *, username: str, display_name: str,
                             total_reactions: int, twitter: str | None,
                             github: str | None, website: str | None) -> str:
    source_id = f"devto:{username}"
    storage.upsert_source(con, {
        "source_id": source_id,
        "platform": "devto",
        "native_handle": username,
        "display_name": display_name,
        "topical_cluster": "software_eng",     # DEV.to is overwhelmingly dev-focused
        "topical_seed_tags": ["dev_blog", "practitioner"],
        "is_primary": True,                    # primary author voice (their own post)
        "audience_size": -1,                   # not exposed via API directly
        "discovery_path": {
            "strategy": "devto_top_authors",
            "twitter_username": twitter,
            "github_username": github,
            "website_url": website,
            "total_reactions_observed": total_reactions,
        },
        "ingest_config": {"strategy": "per_author_recent_articles"},
        "freshness_target_h": 24 * 14,         # biweekly is fine for persona corpus
        "status": "active",
        "admitted_at": datetime.utcnow(),
    })
    con.commit()
    return source_id


def _persist_author_articles(con, source_id: str, username: str, articles: list[dict]) -> int:
    inserted = 0
    if not articles:
        return 0
    for art in articles:
        aid = str(art.get("id") or "")
        if not aid:
            continue
        item_id = NormalizedItem.make_id(source_id, aid)
        # Skip if already there
        exists = con.execute("SELECT 1 FROM items WHERE item_id=?", [item_id]).fetchone()
        if exists:
            continue
        body = art.get("body_markdown") or art.get("description") or ""
        title = art.get("title") or None
        url = art.get("url") or art.get("canonical_url") or ""
        published = art.get("published_at") or art.get("created_at")
        try:
            pub_dt = datetime.fromisoformat(published.replace("Z", "+00:00")) if published else None
        except Exception:
            pub_dt = None
        metrics = {
            "reactions": art.get("public_reactions_count", 0),
            "comments_count": art.get("comments_count", 0),
            "reading_time_minutes": art.get("reading_time_minutes"),
            "tag_list": art.get("tag_list") or art.get("tags"),
        }
        item = NormalizedItem(
            item_id=item_id,
            source_id=source_id,
            native_id=aid,
            item_type=ItemType.ARTICLE,
            author_handle=username,
            author_id=str((art.get("user") or {}).get("user_id") or ""),
            title=title,
            body=body,
            url=url,
            published_at=pub_dt,
            metrics=metrics,
            provenance={"adapter": "devto_top_authors", "fetched_at": datetime.now(timezone.utc).isoformat()},
        )
        row = item.to_db_row()
        cols = list(row.keys())
        placeholders = ", ".join(["?"] * len(cols))
        try:
            con.execute(
                f"INSERT INTO items({', '.join(cols)}) VALUES ({placeholders})",
                [row[c] for c in cols],
            )
            inserted += 1
        except Exception as e:
            print(f"    persist err for {username} #{aid}: {e!r}")
    con.commit()
    return inserted


# ── Driver ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-authors", type=int, default=100)
    parser.add_argument("--per-author", type=int, default=20,
                        help="Articles to fetch per author (default 20)")
    parser.add_argument("--min-appearances", type=int, default=2,
                        help="Author must appear in this many top-feeds to qualify")
    parser.add_argument("--discover-only", action="store_true")
    args = parser.parse_args()

    print(f"DEV.to top-author harvest — max_authors={args.max_authors}, per_author={args.per_author}")
    print()
    print("[1] Discovering authors from top-7 / top-30 / top-365 feeds…")
    authors = _discover_authors(max_authors=args.max_authors,
                                 min_appearances=args.min_appearances)
    print(f"    → {len(authors)} authors meet the bar")

    if not authors:
        return
    if args.discover_only:
        for a in authors[:20]:
            print(f"  {a['username']:24s}  n_appearances={a['n_appearances']}  total_react={a['total_reactions']}")
        return

    print()
    print(f"[2] Harvesting up to {args.per_author} articles per author…")
    summary = []
    with httpx.Client(timeout=20, headers={"User-Agent": UA}) as client:
        for i, a in enumerate(authors, 1):
            username = a["username"]
            arts = _fetch_author_articles(client, username, per_page=args.per_author)
            if not arts:
                continue
            try:
                con = _connect_with_retry(verbose=False)
                source_id = _register_author_source(
                    con, username=username, display_name=a["name"],
                    total_reactions=a["total_reactions"],
                    twitter=a.get("twitter_username"),
                    github=a.get("github_username"),
                    website=a.get("website_url"),
                )
                n = _persist_author_articles(con, source_id, username, arts)
                con.execute("UPDATE sources SET last_ingested_at=? WHERE source_id=?",
                            [datetime.utcnow(), source_id])
                con.commit()
                con.close()
            except Exception as e:
                print(f"  [{i}/{len(authors)}] {username:24s} DB err: {e!r}")
                continue
            print(f"  [{i}/{len(authors)}] {username:24s} fetched={len(arts):>3} new={n:>3}")
            summary.append((username, len(arts), n))

    print()
    print("=== summary ===")
    print(f"  authors registered: {len(summary)}")
    print(f"  total new items:    {sum(s[2] for s in summary)}")


if __name__ == "__main__":
    main()
