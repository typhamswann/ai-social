"""
Bluesky adapter — uses the free public AppView API.

  https://public.api.bsky.app/xrpc/app.bsky.feed.getAuthorFeed?actor=<handle>&limit=100

`source.native_handle` = Bluesky handle (e.g. "jay.bsky.team", "karpathy.bsky.social",
"natfriedman.com" — Bluesky handles can be custom domains too).

No auth required for reading public author feeds. Rate-limited generously; we throttle
ourselves to ~5 req/sec to be polite.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from typing import Any

import httpx

from .base import Adapter, DepthCheck, FetchResult, ItemType, NormalizedItem
from ..links import extract_links


BSKY_PUBLIC = "https://public.api.bsky.app/xrpc"
UA = "Mozilla/5.0 (compatible; ai-social-research/0.1)"


class BlueskyAdapter(Adapter):
    platform = "bluesky"

    def __init__(self, default_limit: int = 100):
        self.default_limit = default_limit

    def fetch(self, source: dict, since_ts: datetime | None = None,
              *, depth_target: int | None = None) -> FetchResult:
        actor = source["native_handle"]
        limit = depth_target or self.default_limit
        # Bluesky max per page is 100; if we want more we paginate via cursor.
        target = max(1, min(limit, 200))
        items: list[NormalizedItem] = []
        cursor = None
        with httpx.Client(timeout=30, headers={"User-Agent": UA}) as client:
            while len(items) < target:
                params = {"actor": actor, "limit": min(100, target - len(items))}
                if cursor:
                    params["cursor"] = cursor
                try:
                    r = client.get(f"{BSKY_PUBLIC}/app.bsky.feed.getAuthorFeed", params=params)
                except Exception as e:
                    return FetchResult(
                        items=items,
                        depth_check=DepthCheck(
                            passed=False, reason=f"http error: {e!r}",
                            actual=len(items),
                        ),
                        error=str(e),
                    )
                if r.status_code != 200:
                    return FetchResult(
                        items=items,
                        depth_check=DepthCheck(
                            passed=False,
                            reason=f"non-200: {r.status_code}",
                            actual=len(items),
                        ),
                    )
                data = r.json()
                feed = data.get("feed", []) or []
                if not feed:
                    break
                for entry in feed:
                    post = entry.get("post", {}) or {}
                    record = post.get("record", {}) or {}
                    author = post.get("author", {}) or {}
                    cid = post.get("cid")
                    uri = post.get("uri", "")  # at://did/app.bsky.feed.post/rkey
                    rkey = uri.rsplit("/", 1)[-1] if uri else cid
                    if not rkey:
                        continue
                    text = record.get("text") or ""
                    created_at = record.get("createdAt") or post.get("indexedAt")
                    pub_dt = None
                    if created_at:
                        try:
                            pub_dt = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
                        except Exception:
                            pub_dt = None
                    if since_ts and pub_dt and pub_dt < since_ts:
                        continue
                    metrics = {
                        "likeCount": post.get("likeCount", 0),
                        "repostCount": post.get("repostCount", 0),
                        "replyCount": post.get("replyCount", 0),
                        "quoteCount": post.get("quoteCount", 0),
                        "isRepost": "reason" in entry,
                        "isReply": bool(record.get("reply")),
                    }
                    items.append(NormalizedItem(
                        item_id=NormalizedItem.make_id(source["source_id"], rkey),
                        source_id=source["source_id"],
                        native_id=rkey,
                        item_type=ItemType.POST,
                        author_handle=author.get("handle"),
                        author_id=author.get("did"),
                        title=None,
                        body=text,
                        url=f"https://bsky.app/profile/{author.get('handle')}/post/{rkey}",
                        published_at=pub_dt,
                        metrics=metrics,
                        links_out=extract_links(text),
                        provenance={
                            "adapter": "bluesky",
                            "fetched_at": datetime.now(timezone.utc).isoformat(),
                        },
                    ))
                cursor = data.get("cursor")
                if not cursor:
                    break
                # polite pacing
                time.sleep(0.2)

        passed = len(items) >= max(1, target // 4)
        return FetchResult(
            items=items,
            depth_check=DepthCheck(
                passed=passed,
                reason="ok" if passed else "shallow capture",
                actual=len(items),
                expected_min=max(1, target // 4),
            ),
        )
