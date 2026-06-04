"""
Direct-scrape Reddit comment trees via old.reddit.com (free, no Apify).

For each subreddit in `sources` (platform=reddit), pull the latest top posts via
old.reddit.com (which serves static HTML) and capture comment trees.

Strategy: Reddit JSON endpoints (reddit.com/r/<sub>/top.json?t=week) work without
auth and return clean JSON. We use those rather than scraping HTML — much more
reliable. They DO require a User-Agent header that's not generic; Reddit rate-
limits aggressive scraping but is permissive of moderate use.

Each post's comment tree is fetched via /r/<sub>/comments/<id>.json which returns
the full comment hierarchy in one call.

Runs free; ~1 req/2sec to be polite. ~60 subs × 5 top posts × ~1 sec/comment-page
= 10 minutes for a full pass.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import time
from datetime import datetime, timezone

import httpx

from world_context import storage
from world_context.adapters.base import NormalizedItem, ItemType


UA = "ai-social-research/0.1 (https://github.com/anthropic-research/ai-social - research only)"
HEADERS = {"User-Agent": UA, "Accept": "application/json"}


def _normalize_post(post: dict, source_id: str) -> NormalizedItem | None:
    """Reddit post JSON → NormalizedItem."""
    d = post.get("data") or {}
    pid = d.get("id")
    if not pid:
        return None
    return NormalizedItem(
        item_id=NormalizedItem.make_id(source_id, pid),
        source_id=source_id,
        native_id=pid,
        item_type=ItemType.POST,
        author_handle=d.get("author"),
        title=d.get("title"),
        body=d.get("selftext", "") or "",
        url=f"https://reddit.com{d.get('permalink', '')}",
        published_at=datetime.fromtimestamp(d.get("created_utc", 0), tz=timezone.utc) if d.get("created_utc") else None,
        metrics={
            "score": d.get("score", 0),
            "num_comments": d.get("num_comments", 0),
            "upvote_ratio": d.get("upvote_ratio", 0),
        },
        provenance={"adapter": "reddit_direct", "fetched_at": datetime.now(timezone.utc).isoformat()},
    )


def _normalize_comment(comment: dict, source_id: str, parent_post_id: str) -> list[NormalizedItem]:
    """Recursively walk Reddit comment tree."""
    out = []
    d = comment.get("data") or {}
    if comment.get("kind") != "t1":
        return out
    cid = d.get("id")
    if not cid or not d.get("body"):
        return out
    out.append(NormalizedItem(
        item_id=NormalizedItem.make_id(source_id, cid),
        source_id=source_id,
        native_id=cid,
        item_type=ItemType.COMMENT,
        parent_item_id=NormalizedItem.make_id(source_id, parent_post_id),
        author_handle=d.get("author"),
        title=None,
        body=d.get("body", "")[:5000],
        url=f"https://reddit.com{d.get('permalink', '')}",
        published_at=datetime.fromtimestamp(d.get("created_utc", 0), tz=timezone.utc) if d.get("created_utc") else None,
        metrics={"score": d.get("score", 0)},
        provenance={"adapter": "reddit_direct"},
    ))
    # Recurse into replies
    replies = (d.get("replies") or {}).get("data", {}).get("children", []) if isinstance(d.get("replies"), dict) else []
    for child in replies:
        out.extend(_normalize_comment(child, source_id, parent_post_id))
    return out


async def fetch_subreddit(client: httpx.AsyncClient, sub: str, source_id: str,
                           top_posts: int = 5, comment_limit: int = 100) -> tuple[list, dict]:
    """Fetch top N posts + comment trees for a subreddit. Returns (items, stats)."""
    items: list[NormalizedItem] = []
    stats = {"posts": 0, "comments": 0, "errors": 0}
    # 1. Top posts
    try:
        r = await client.get(
            f"https://www.reddit.com/r/{sub}/top.json",
            params={"t": "week", "limit": top_posts}, timeout=20,
        )
        if r.status_code != 200:
            stats["errors"] += 1
            return items, stats
        data = r.json()
        posts = (data.get("data") or {}).get("children") or []
    except Exception:
        stats["errors"] += 1
        return items, stats
    # 2. For each post, normalize + fetch comments
    for p in posts:
        ni = _normalize_post(p, source_id)
        if not ni:
            continue
        items.append(ni)
        stats["posts"] += 1
        pid = (p.get("data") or {}).get("id")
        if not pid:
            continue
        await asyncio.sleep(0.5)  # polite
        try:
            r2 = await client.get(
                f"https://www.reddit.com/r/{sub}/comments/{pid}.json",
                params={"limit": comment_limit, "depth": 4, "sort": "top"},
                timeout=30,
            )
            if r2.status_code != 200:
                stats["errors"] += 1
                continue
            comment_data = r2.json()
            # Reddit returns [post_listing, comment_listing]
            if len(comment_data) < 2:
                continue
            comment_listing = comment_data[1]
            for c in (comment_listing.get("data") or {}).get("children") or []:
                norm_comments = _normalize_comment(c, source_id, pid)
                items.extend(norm_comments)
                stats["comments"] += len(norm_comments)
        except Exception:
            stats["errors"] += 1
    return items, stats


def persist(items: list[NormalizedItem], source_id: str) -> int:
    """Persist items, dedupe + skip-existing."""
    seen = set()
    unique = []
    for it in items:
        if it.item_id in seen:
            continue
        seen.add(it.item_id)
        unique.append(it)
    if not unique:
        return 0
    n_inserted = 0
    with storage.connect() as con:
        existing_ids = {r[0] for r in con.execute(
            f"SELECT item_id FROM items WHERE item_id IN ({', '.join(['?']*len(unique))})",
            [it.item_id for it in unique],
        ).fetchall()}
        for it in unique:
            row = it.to_db_row()
            cols = list(row.keys())
            placeholders = ", ".join(["?"] * len(cols))
            try:
                if it.item_id in existing_ids:
                    con.execute(
                        "UPDATE items SET body = ?, metrics = ?, captured_at = CURRENT_TIMESTAMP "
                        "WHERE item_id = ?",
                        [row["body"], row["metrics"], it.item_id],
                    )
                else:
                    con.execute(
                        f"INSERT INTO items({', '.join(cols)}) VALUES ({placeholders})",
                        [row[c] for c in cols],
                    )
                n_inserted += 1
            except Exception as e:
                print(f"  insert err: {e}", flush=True)
        con.commit()
    return n_inserted


async def main_async(top_posts_per_sub: int = 5, max_concurrent: int = 3):
    with storage.connect(read_only=True) as con:
        subs = [(r[0], r[1]) for r in con.execute(
            "SELECT source_id, native_handle FROM sources "
            "WHERE platform='reddit' AND status='active' ORDER BY source_id"
        ).fetchall()]
    print(f"Scraping comments for {len(subs)} subreddits (top {top_posts_per_sub} posts each)")
    sem = asyncio.Semaphore(max_concurrent)
    total_items = 0
    total_comments = 0

    async def one(client, source_id, sub):
        async with sem:
            items, stats = await fetch_subreddit(client, sub, source_id, top_posts=top_posts_per_sub)
            return source_id, sub, items, stats

    async with httpx.AsyncClient(headers=HEADERS, timeout=30) as client:
        tasks = [one(client, sid, sub) for sid, sub in subs]
        for i, coro in enumerate(asyncio.as_completed(tasks), 1):
            sid, sub, items, stats = await coro
            n = persist(items, sid)
            total_items += n
            total_comments += stats["comments"]
            flag = "✓" if not stats["errors"] else "⚠"
            print(f"  {flag} {sid:36s} posts={stats['posts']} comments={stats['comments']} persisted={n}", flush=True)

    print(f"\nDone. Total persisted: {total_items} (of which {total_comments} are comments)")


if __name__ == "__main__":
    asyncio.run(main_async())
