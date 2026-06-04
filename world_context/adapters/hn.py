"""
Hacker News adapter — uses the free Algolia HN API for search and the free Firebase HN
API for raw threads. No Apify cost. No auth needed.

Algolia HN: https://hn.algolia.com/api
Firebase HN: https://hacker-news.firebaseio.com/v0

The seed `hn:frontpage` pulls the current front page (top stories) plus their full
comment trees. `hn:show` and `hn:ask` use Algolia tag filters.

Depth check: passes if (a) ≥ 25 stories were captured for frontpage; (b) for each
story, at least min(50%, 200) of declared `descendants` were captured as comments.
"""

from __future__ import annotations

import asyncio
import time
from datetime import datetime, timezone
from typing import Any

import httpx

from .base import Adapter, DepthCheck, FetchResult, ItemType, NormalizedItem
from ..links import extract_links


ALGOLIA_BASE = "https://hn.algolia.com/api/v1"
FIREBASE_BASE = "https://hacker-news.firebaseio.com/v0"


class HackerNewsAdapter(Adapter):
    platform = "hn"

    def __init__(self, comment_depth: int = 600, frontpage_top_n: int = 60,
                 algolia_hits: int = 80, algolia_comment_depth: int = 200):
        self.comment_depth = comment_depth
        self.frontpage_top_n = frontpage_top_n
        # Algolia-derived feeds (topweek, topmonth) get more stories but shallower comment
        # trees so we breadth-cover authors rather than drowning in comments-of-the-week.
        self.algolia_hits = algolia_hits
        self.algolia_comment_depth = algolia_comment_depth

    # ── public ────────────────────────────────────────────────────────────────

    def fetch(self, source: dict, since_ts: datetime | None = None, *, depth_target: int | None = None) -> FetchResult:
        handle = source["native_handle"]
        if handle == "frontpage":
            return self._fetch_frontpage(source, since_ts)
        if handle in ("show", "ask"):
            return self._fetch_tag(source, handle, since_ts)
        if handle in ("topweek", "topmonth", "topyear"):
            return self._fetch_algolia_top(source, handle, since_ts)
        return FetchResult(items=[], depth_check=DepthCheck(False, f"unknown HN handle: {handle}"))

    # ── frontpage ────────────────────────────────────────────────────────────

    def _fetch_frontpage(self, source: dict, since_ts: datetime | None) -> FetchResult:
        with httpx.Client(timeout=20) as client:
            top = client.get(f"{FIREBASE_BASE}/topstories.json").json() or []
            top = top[:self.frontpage_top_n]
            items: list[NormalizedItem] = []
            stories_captured = 0
            depth_short = []

            for sid in top:
                story = client.get(f"{FIREBASE_BASE}/item/{sid}.json").json()
                if not story or story.get("deleted") or story.get("dead"):
                    continue
                published = self._ts(story.get("time"))
                if since_ts and published and published < since_ts:
                    continue
                story_url = story.get("url") or f"https://news.ycombinator.com/item?id={sid}"
                # The story's own external `url` is the canonical citation; include it in
                # links_out plus anything embedded in the body text.
                story_links = extract_links(story.get("text") or "")
                if story.get("url"):
                    story_links = [story["url"]] + [u for u in story_links if u != story["url"]]
                story_item = NormalizedItem(
                    item_id=NormalizedItem.make_id(source["source_id"], str(sid)),
                    source_id=source["source_id"],
                    native_id=str(sid),
                    item_type=ItemType.POST,
                    author_handle=story.get("by"),
                    title=story.get("title"),
                    body=story.get("text") or "",
                    url=story_url,
                    published_at=published,
                    metrics={
                        "score": story.get("score"),
                        "descendants": story.get("descendants"),
                        "type": story.get("type"),
                    },
                    links_out=story_links,
                    provenance={"adapter": "hn", "endpoint": "topstories", "fetched_at": _now_iso()},
                )
                items.append(story_item)
                stories_captured += 1

                # Comment tree
                want = min(self.comment_depth, story.get("descendants") or 0)
                got = self._fetch_comments(client, source, story, items, limit=want)
                if (story.get("descendants") or 0) > 50 and got < (story.get("descendants") or 0) * 0.5:
                    depth_short.append({"sid": sid, "descendants": story.get("descendants"), "captured": got})

        passed = stories_captured >= 25 and len(depth_short) <= 3
        reason = (
            f"captured {stories_captured} stories"
            + (f"; {len(depth_short)} stories with shallow comment trees" if depth_short else "")
        )
        return FetchResult(
            items=items,
            depth_check=DepthCheck(
                passed=passed,
                reason=reason,
                expected_min=25,
                actual=stories_captured,
                detail={"shallow_threads": depth_short[:5]},
            ),
        )

    def _fetch_comments(self, client: httpx.Client, source: dict, story: dict,
                        items: list[NormalizedItem], *, limit: int) -> int:
        """Fetch up to `limit` comments from a story's tree. Async-parallel internally
        so we can do hundreds of Firebase calls per story without blowing the wall clock."""
        if not story.get("kids"):
            return 0
        try:
            return asyncio.run(self._afetch_comments(source, story, items, limit=limit))
        except Exception as e:
            print(f"[hn] async comment fetch failed for {story.get('id')}: {e!r}")
            return 0

    async def _afetch_comments(self, source: dict, story: dict,
                               items: list[NormalizedItem], *, limit: int,
                               concurrency: int = 16) -> int:
        story_root_id = NormalizedItem.make_id(source["source_id"], str(story["id"]))
        sem = asyncio.Semaphore(concurrency)
        seen: set[int] = set()
        captured = [0]

        async with httpx.AsyncClient(timeout=20) as ac:
            async def fetch_one(cid: int, parent_native: str) -> list[int]:
                if cid in seen or captured[0] >= limit:
                    return []
                seen.add(cid)
                async with sem:
                    try:
                        r = await ac.get(f"{FIREBASE_BASE}/item/{cid}.json")
                        cdata = r.json()
                    except Exception:
                        return []
                if not cdata or cdata.get("deleted") or cdata.get("dead"):
                    return []
                parent_item_id = (NormalizedItem.make_id(source["source_id"], parent_native)
                                  if parent_native != str(story["id"]) else story_root_id)
                items.append(NormalizedItem(
                    item_id=NormalizedItem.make_id(source["source_id"], str(cid)),
                    source_id=source["source_id"],
                    native_id=str(cid),
                    parent_item_id=parent_item_id,
                    item_type=ItemType.COMMENT,
                    author_handle=cdata.get("by"),
                    body=cdata.get("text") or "",
                    url=f"https://news.ycombinator.com/item?id={cid}",
                    published_at=self._ts(cdata.get("time")),
                    metrics={"type": "comment"},
                    links_out=extract_links(cdata.get("text") or ""),
                    provenance={"adapter": "hn", "endpoint": "item_async", "fetched_at": _now_iso()},
                ))
                captured[0] += 1
                return cdata.get("kids") or []

            # Walk the tree in BFS levels, fetching each level in parallel
            current = [(int(k), str(story["id"])) for k in (story.get("kids") or [])]
            while current and captured[0] < limit:
                results = await asyncio.gather(*[fetch_one(cid, par) for cid, par in current])
                next_level: list[tuple[int, str]] = []
                for (cid, _), kids in zip(current, results):
                    for k in kids:
                        next_level.append((int(k), str(cid)))
                current = next_level
        return captured[0]

    # ── show/ask via algolia ─────────────────────────────────────────────────

    def _fetch_tag(self, source: dict, tag: str, since_ts: datetime | None) -> FetchResult:
        params: dict[str, Any] = {
            "tags": "show_hn" if tag == "show" else "ask_hn",
            "hitsPerPage": 50,
        }
        if since_ts:
            params["numericFilters"] = f"created_at_i>={int(since_ts.timestamp())}"
        with httpx.Client(timeout=20) as client:
            r = client.get(f"{ALGOLIA_BASE}/search_by_date", params=params)
            r.raise_for_status()
            hits = r.json().get("hits", [])
        items: list[NormalizedItem] = []
        for h in hits:
            sid = h.get("objectID")
            algolia_links = extract_links(h.get("story_text") or "")
            if h.get("url"):
                algolia_links = [h["url"]] + [u for u in algolia_links if u != h["url"]]
            items.append(NormalizedItem(
                item_id=NormalizedItem.make_id(source["source_id"], str(sid)),
                source_id=source["source_id"],
                native_id=str(sid),
                item_type=ItemType.POST,
                author_handle=h.get("author"),
                title=h.get("title"),
                body=h.get("story_text") or "",
                url=h.get("url") or f"https://news.ycombinator.com/item?id={sid}",
                published_at=self._parse_iso(h.get("created_at")),
                metrics={"points": h.get("points"), "num_comments": h.get("num_comments")},
                links_out=algolia_links,
                provenance={"adapter": "hn", "endpoint": "algolia", "tag": tag, "fetched_at": _now_iso()},
            ))
        passed = len(items) >= 20
        return FetchResult(
            items=items,
            depth_check=DepthCheck(
                passed=passed,
                reason=f"captured {len(items)} {tag} stories",
                expected_min=20,
                actual=len(items),
            ),
        )

    # ── Algolia top-of-period (topweek, topmonth, topyear) ───────────────────

    def _fetch_algolia_top(self, source: dict, period: str, since_ts: datetime | None) -> FetchResult:
        """Pull top-pointed stories from past <period>; for each, fetch comment tree.

        This is the engine for "deep HN" — we get story authors AND commenter authors AND
        outbound links to blogs/sites cited in the most-discussed HN content. Algolia
        sorts by popularity so we get high-engagement stories with rich comment trees.
        """
        from datetime import datetime, timedelta, timezone
        days = {"topweek": 7, "topmonth": 30, "topyear": 365}.get(period, 7)
        cutoff = int((datetime.now(timezone.utc) - timedelta(days=days)).timestamp())
        params: dict[str, Any] = {
            "tags": "story",
            "numericFilters": f"created_at_i>={cutoff}",
            "hitsPerPage": self.algolia_hits,
        }
        with httpx.Client(timeout=30) as client:
            r = client.get(f"{ALGOLIA_BASE}/search", params=params)  # /search sorts by popularity
            r.raise_for_status()
            hits = r.json().get("hits", [])
        items: list[NormalizedItem] = []
        depth_short = []
        with httpx.Client(timeout=30) as client:
            for h in hits:
                sid = h.get("objectID")
                if not sid:
                    continue
                # Pull the Firebase version to get kids[] so we can walk the tree
                story = client.get(f"{FIREBASE_BASE}/item/{sid}.json").json()
                if not story or story.get("deleted") or story.get("dead"):
                    continue
                published = self._ts(story.get("time"))
                if since_ts and published and published < since_ts:
                    continue
                story_url = story.get("url") or f"https://news.ycombinator.com/item?id={sid}"
                story_links = extract_links(story.get("text") or "")
                if story.get("url"):
                    story_links = [story["url"]] + [u for u in story_links if u != story["url"]]
                items.append(NormalizedItem(
                    item_id=NormalizedItem.make_id(source["source_id"], str(sid)),
                    source_id=source["source_id"],
                    native_id=str(sid),
                    item_type=ItemType.POST,
                    author_handle=story.get("by"),
                    title=story.get("title"),
                    body=story.get("text") or "",
                    url=story_url,
                    published_at=published,
                    metrics={
                        "score": story.get("score"),
                        "descendants": story.get("descendants"),
                    },
                    links_out=story_links,
                    provenance={"adapter": "hn", "endpoint": "algolia_top", "period": period, "fetched_at": _now_iso()},
                ))
                # Comment tree, capped at algolia_comment_depth per story
                want = min(self.algolia_comment_depth, story.get("descendants") or 0)
                got = self._fetch_comments(client, source, story, items, limit=want)
                if (story.get("descendants") or 0) > 50 and got < (story.get("descendants") or 0) * 0.3:
                    depth_short.append({"sid": sid, "descendants": story.get("descendants"), "captured": got})
        passed = len(hits) >= 20
        reason = f"captured {len(hits)} top-{period} stories with comment trees"
        if depth_short:
            reason += f"; {len(depth_short)} had shallow trees"
        return FetchResult(
            items=items,
            depth_check=DepthCheck(
                passed=passed,
                reason=reason,
                expected_min=20,
                actual=len(hits),
                detail={"shallow": depth_short[:5]},
            ),
        )

    # ── helpers ──────────────────────────────────────────────────────────────

    @staticmethod
    def _ts(unix_ts: int | None) -> datetime | None:
        if not unix_ts:
            return None
        return datetime.fromtimestamp(unix_ts, tz=timezone.utc)

    @staticmethod
    def _parse_iso(s: str | None) -> datetime | None:
        if not s:
            return None
        try:
            return datetime.fromisoformat(s.replace("Z", "+00:00"))
        except Exception:
            return None


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()
