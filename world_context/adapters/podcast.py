"""
Podcast adapter — uses standard RSS underneath, stamps item_type=EPISODE_NOTE,
captures iTunes-namespace metadata (duration, episode number, season).

`source.native_handle` = full RSS feed URL.

This is the universal podcast ingest path: any podcast that publishes an RSS
feed (which is essentially all of them, since iTunes/Spotify require it) can
be ingested through here. We do NOT fetch full transcripts — that's the
podcast_transcripts.py path for the small subset of podcasts that publish
them. This adapter captures episode metadata + show notes (description),
which is the realistic content level for ~95% of podcasts.
"""
from __future__ import annotations

from datetime import datetime, timezone
from time import mktime
from urllib.parse import urlparse

import feedparser
import httpx

from .base import Adapter, DepthCheck, FetchResult, ItemType, NormalizedItem
from ..links import extract_links


class PodcastAdapter(Adapter):
    platform = "podcast"

    def fetch(self, source: dict, since_ts: datetime | None = None,
              *, depth_target: int | None = None) -> FetchResult:
        url = source["native_handle"]
        try:
            with httpx.Client(timeout=30, follow_redirects=True) as client:
                r = client.get(url, headers={"User-Agent": "ai-social-bot/0.1"})
                r.raise_for_status()
                content = r.content
        except Exception as e:
            return FetchResult(items=[], depth_check=DepthCheck(False, f"fetch error: {e!r}"))

        parsed = feedparser.parse(content)
        items: list[NormalizedItem] = []

        feed_title = parsed.feed.get("title", "")
        author = parsed.feed.get("author") or parsed.feed.get("itunes_author")

        for entry in parsed.entries:
            native_id = entry.get("id") or entry.get("guid") or entry.get("link") or entry.get("title", "")
            if not native_id:
                continue
            published = _entry_time(entry)
            if since_ts and published and published < since_ts:
                continue

            # Body: prefer iTunes summary (longer), fall back to content/summary
            body = ""
            if "itunes_summary" in entry:
                body = entry.itunes_summary
            elif "content" in entry and entry.content:
                body = entry.content[0].get("value", "")
            elif "summary" in entry:
                body = entry.summary
            elif "description" in entry:
                body = entry.description

            metrics = {}
            for k in ("itunes_duration", "itunes_episode", "itunes_season",
                      "itunes_episodetype"):
                v = entry.get(k)
                if v:
                    metrics[k] = v

            # Capture the audio enclosure URL when present (the direct .mp3
            # link). Some feeds (Buzzsprout/Megaphone w/o a `<link>` tag)
            # only have audio via enclosure; otherwise the page URL is
            # preferred for items.url so the webapp's "open source" link
            # goes to a human-readable page, but metrics.audio_url ALWAYS
            # carries the direct stream URL when available so the clip
            # extractor doesn't need to scrape.
            enclosure_url = _first_audio_enclosure(entry)
            if enclosure_url:
                metrics["audio_url"] = enclosure_url

            # entry.link is the episode page URL when present. When it's
            # missing (Buzzsprout/Megaphone-hosted feeds without a separate
            # page tag), fall back to the audio enclosure so items.url is
            # never empty for resolvable episodes.
            entry_url = entry.get("link") or enclosure_url or ""
            source_host = urlparse(entry_url).netloc.lower() if entry_url else None

            items.append(NormalizedItem(
                item_id=NormalizedItem.make_id(source["source_id"], str(native_id)),
                source_id=source["source_id"],
                native_id=str(native_id),
                item_type=ItemType.EPISODE_NOTE,
                author_handle=entry.get("author") or author,
                title=entry.get("title"),
                body=body[:50000],
                url=entry_url,
                published_at=published,
                metrics=metrics,
                links_out=extract_links(body, source_host=source_host),
                provenance={
                    "adapter": "podcast_rss",
                    "feed_title": feed_title,
                    "fetched_at": datetime.now(timezone.utc).isoformat(),
                },
            ))

        passed = len(items) >= 1
        return FetchResult(
            items=items,
            depth_check=DepthCheck(
                passed=passed,
                reason=f"parsed {len(items)} episodes from {url}",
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


def _first_audio_enclosure(entry: dict) -> str | None:
    """Return the first audio enclosure URL on a feedparser entry.

    feedparser exposes enclosures in two slightly different shapes:
      entry.enclosures = [{'href': '...', 'type': 'audio/mpeg', 'length': N}, ...]
      entry.links      = [{'rel': 'enclosure', 'href': '...', 'type': 'audio/mpeg', ...}, ...]

    Some feeds set one but not both; we check each in turn. We accept any
    audio/* type but prefer audio/mpeg (the typical mp3) when both exist.
    """
    candidates: list[tuple[int, str]] = []
    for enc in (entry.get("enclosures") or []):
        href = enc.get("href")
        ctype = (enc.get("type") or "").lower()
        if not href:
            continue
        if ctype.startswith("audio") or href.lower().endswith((".mp3", ".m4a")):
            score = 1 if ctype == "audio/mpeg" else 0
            candidates.append((score, href))
    for L in (entry.get("links") or []):
        if L.get("rel") != "enclosure":
            continue
        href = L.get("href")
        ctype = (L.get("type") or "").lower()
        if not href:
            continue
        if ctype.startswith("audio") or href.lower().endswith((".mp3", ".m4a")):
            score = 1 if ctype == "audio/mpeg" else 0
            candidates.append((score, href))
    if not candidates:
        return None
    candidates.sort(reverse=True)  # audio/mpeg first
    return candidates[0][1]
