"""
Generic RSS adapter — for long-tail blogs and newsletters with no native API.

`source.native_handle` = full feed URL.
"""

from __future__ import annotations

from datetime import datetime, timezone
from time import mktime

import feedparser
import httpx

from urllib.parse import urlparse

from .base import Adapter, DepthCheck, FetchResult, ItemType, NormalizedItem
from ..links import extract_links


class RSSAdapter(Adapter):
    platform = "rss"

    def fetch(self, source: dict, since_ts: datetime | None = None, *, depth_target: int | None = None) -> FetchResult:
        url = source["native_handle"]
        try:
            with httpx.Client(timeout=20, follow_redirects=True) as client:
                r = client.get(url, headers={"User-Agent": "ai-social-bot/0.1"})
                r.raise_for_status()
                content = r.content
        except Exception as e:
            return FetchResult(items=[], depth_check=DepthCheck(False, f"fetch error: {e!r}"))

        parsed = feedparser.parse(content)
        items: list[NormalizedItem] = []
        for entry in parsed.entries:
            native_id = entry.get("id") or entry.get("link") or entry.get("title", "")
            if not native_id:
                continue
            published = _entry_time(entry)
            if since_ts and published and published < since_ts:
                continue
            # Some feeds (e.g. WSJ) populate `content` as an empty list-item
            # but put the real text in `summary`/`description`. Pick the
            # longest non-empty candidate so we don't write 0-char bodies.
            content_text = ""
            if "content" in entry and entry.content:
                content_text = entry.content[0].get("value", "") or ""
            summary_text = entry.get("summary") or entry.get("description") or ""
            body = content_text if len(content_text) >= len(summary_text) else summary_text
            entry_url = entry.get("link", "")
            source_host = urlparse(entry_url).netloc.lower() if entry_url else None
            items.append(NormalizedItem(
                item_id=NormalizedItem.make_id(source["source_id"], native_id),
                source_id=source["source_id"],
                native_id=native_id,
                item_type=ItemType.ARTICLE,
                author_handle=entry.get("author"),
                title=entry.get("title"),
                body=body,
                url=entry_url,
                published_at=published,
                metrics={},
                links_out=extract_links(body, source_host=source_host),
                provenance={"adapter": "rss", "fetched_at": _now_iso(), "feed_title": parsed.feed.get("title", "")},
            ))
        passed = len(items) >= 1   # RSS feeds vary wildly; we just need some non-empty result
        return FetchResult(
            items=items,
            depth_check=DepthCheck(
                passed=passed,
                reason=f"parsed {len(items)} entries from {url}",
                expected_min=1,
                actual=len(items),
            ),
        )


def _entry_time(entry: dict) -> datetime | None:
    for k in ("published_parsed", "updated_parsed", "created_parsed"):
        t = entry.get(k)
        if t:
            try:
                return datetime.fromtimestamp(mktime(t), tz=timezone.utc)
            except Exception:
                continue
    return None


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()
