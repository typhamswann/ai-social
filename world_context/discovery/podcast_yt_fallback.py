"""
YouTube cross-post fallback for podcast transcripts.

For T1 podcasts that publish their episodes on YouTube (most do — Lex,
Acquired, a16z, Plain English, Search Engine, Hard Fork, Decoder, etc.)
we resolve the channel, find the matching video for each podcast episode
by title fuzzy match + date proximity, then pull captions via
youtube-transcript-api.

Channel resolution sources (in order):
  1. The hand-curated map in YOUTUBE_CHANNEL_MAP below.
  2. data/yt_channels.json (existing repo file with 16 channels).
  3. None — episode is skipped, falls through to Whisper API.

Captions:
  - Tries manual EN/transcript-language captions first.
  - Falls back to auto-generated EN captions.
  - Strips out music brackets and noise tokens.

Cost: $0 (no API key needed).

Run:
  python -m world_context.discovery.podcast_yt_fallback --tier T1 --max 200
  python -m world_context.discovery.podcast_yt_fallback --source-id <id> --dry-run
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta
from difflib import SequenceMatcher
from pathlib import Path
from urllib.parse import urlparse, parse_qs

import feedparser
import httpx

from .. import config, storage
from .podcast_transcript_harvest import (
    SHOW_NOTES_THRESHOLD,
    TRANSCRIPT_ADAPTERS,
    _connect_with_retry,
)


UA = "Mozilla/5.0 (compatible; ai-social-research/0.2; +podcast-yt-fallback)"


# Hand-curated podcast → YouTube channel map. Source name (case-insensitive
# substring matched on display_name) → YouTube channel ID. Channel IDs are
# 24-char identifiers starting with "UC".
#
# To find a channel ID: visit channel page, view source, search for
# "channelId":"UC..." or use https://www.youtube.com/@<handle>/about
YOUTUBE_CHANNEL_MAP = {
    # ── confirmed via @handle resolution ──
    "lex fridman": "UCSHZKyawb77ixDdsGog4iWA",  # main Lex (clips channel was wrong)
    "dwarkesh": "UCZa18YV7qayTh-MRIrBhDpA",
    "peter attia drive": "UC8kGsMa0LygSX9nkBcBH1Sg",
    "the peter attia drive": "UC8kGsMa0LygSX9nkBcBH1Sg",
    "cognitive revolution": "UCfV5_thTSP0Wvi0odqxG96Q",
    "machine learning street talk": "UCZHmQk67mSJgfCCTn7xBfew",
    "mlst": "UCZHmQk67mSJgfCCTn7xBfew",
    "this week in tech": "UCgr4voS6l0VUS8ovRH1E30Q",
    "this week in startups": "UC1UbgWkb41KrhF824U6t6uQ",
    "all-in": "UCuvLVC_EaXryDpOafOi_u2g",
    "bg2": "UC-yRDvpR99LUc5l7i7jLzew",
    "chinatalk": "UCrpsFdM0zyAMsCxjpOXmLmA",
    "ezra klein": "UCO17ydwxqZbmyJ5_-hLlbOg",
    "the ezra klein": "UCO17ydwxqZbmyJ5_-hLlbOg",
    "freakonomics": "UCRSBqxIz9lhSvCOs46rL81w",
    "the rest is history": "UCc4YBz_XgP0LYDMVngC2TFg",
    "syntax": "UCyU5wkjgQYGRB0hIHMwm2Sg",
    "bankless": "UCCRxYlYOmLE2l5wxs3ckJtg",
    "forward guidance": "UC0E-St9TloQ7TAu8hn1xJ9w",
    "sharp tech": "UC9AHywQeW9BOcOl7dg-YMqA",
    "logan bartlett": "UCsa9FJqjpUmMF5TZjOX2K2g",
    "the logan bartlett": "UCsa9FJqjpUmMF5TZjOX2K2g",
    # NB: deliberately not adding broad keys like "the daily" (hijacks Daily Stoic/Beast/Motivation).
    # ── from yt_channels.json registry ──
    "acquired": "UCyFqFYfTW2VoIQKylJ04Rtw",
    "a16z": "UCQ1VQj-37kl2yS_VUhfQHsw",
    "ai + a16z": "UCQ1VQj-37kl2yS_VUhfQHsw",
    "the a16z show": "UCQ1VQj-37kl2yS_VUhfQHsw",
    "latent space": "UCxBcwypKK-W3GHd_RZ9FZrQ",
}


def normalize_title(t: str) -> str:
    """Lowercase, strip episode numbers + common prefixes, drop punctuation."""
    t = unicodedata.normalize("NFKD", t or "").encode("ascii", "ignore").decode()
    t = t.lower()
    t = re.sub(r"^\s*#?\d+[\s.\-:|]*", "", t)             # leading "#247: ..."
    t = re.sub(r"^\s*ep(?:isode)?\.?\s*\d+[\s.\-:|]*", "", t)
    t = re.sub(r"\s*\(.*?\)\s*$", "", t)
    t = re.sub(r"[^a-z0-9 ]+", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def title_similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, normalize_title(a), normalize_title(b)).ratio()


# ──────────────────────────────────────────────────────────────────
#  Channel resolution
# ──────────────────────────────────────────────────────────────────

def _load_yt_channels_json() -> dict[str, str]:
    """Load data/yt_channels.json (16-entry registry) into a name→channel_id map."""
    path = config.WORKSPACE / "data" / "yt_channels.json"
    if not path.exists():
        return {}
    try:
        items = json.loads(path.read_text())
    except Exception:
        return {}
    out: dict[str, str] = {}
    for it in items:
        cid = it.get("channel_id")
        title = (it.get("title") or "").lower().strip()
        if cid and title:
            out[title] = cid
    return out


_CHANNEL_RESOLVERS = [YOUTUBE_CHANNEL_MAP, _load_yt_channels_json()]


# Cache for search-based resolution (within a single process)
_SEARCH_RESOLVE_CACHE: dict[str, str | None] = {}


def _yt_search_channel(name: str, client: httpx.Client | None = None) -> str | None:
    """Resolve a podcast name to a YouTube channel via the public search page.
    Returns the first channel-renderer's channelId, or None.
    """
    if name in _SEARCH_RESOLVE_CACHE:
        return _SEARCH_RESOLVE_CACHE[name]
    try:
        url = (
            "https://www.youtube.com/results?search_query="
            + httpx.URL("?q=" + name + " podcast").query.decode().split("=", 1)[1]
            + "&sp=EgIQAg%253D%253D"  # filter: channels
        )
    except Exception:
        url = f"https://www.youtube.com/results?search_query={name}+podcast&sp=EgIQAg%253D%253D"
    cl = client or httpx.Client(timeout=15, follow_redirects=True)
    try:
        r = cl.get(url, headers={"User-Agent": UA, "Accept-Language": "en"})
        if r.status_code != 200:
            _SEARCH_RESOLVE_CACHE[name] = None
            return None
        # Parse first channel card
        m = re.search(
            r'"channelRenderer":\{"channelId":"(UC[A-Za-z0-9_-]{22})"[^}]*?"title":\{"simpleText":"([^"]+)"',
            r.text,
        )
        if not m:
            _SEARCH_RESOLVE_CACHE[name] = None
            return None
        cid, title = m.group(1), m.group(2)
        # Sanity: channel title should fuzzy-match podcast name
        sim = title_similarity(name, title)
        if sim < 0.45:
            _SEARCH_RESOLVE_CACHE[name] = None
            return None
        _SEARCH_RESOLVE_CACHE[name] = cid
        return cid
    finally:
        if client is None:
            cl.close()


def resolve_channel_id(display_name: str, *,
                        allow_search: bool = True) -> str | None:
    name = (display_name or "").lower()
    # Skip clearly non-resolvable names
    if not name or name.startswith("substack-podcast:"):
        return None
    # Match key as a word-boundary token so "the daily" doesn't match "the daily stoic"
    keys: list[tuple[int, str, str]] = []
    for src in _CHANNEL_RESOLVERS:
        for k, v in src.items():
            # Require key to appear with word boundaries (start/end or surrounded by non-alnum)
            pat = r"(?:^|[^a-z0-9])" + re.escape(k) + r"(?:[^a-z0-9]|$)"
            if re.search(pat, name):
                # Bonus: require the matched key to cover most of the name (avoid
                # short keys hijacking unrelated names). For very short names this
                # is automatic; for longer ones we need substantial coverage.
                if len(k) / max(len(name), 1) >= 0.20 or len(k) >= 8:
                    keys.append((len(k), k, v))
    if keys:
        keys.sort(reverse=True)
        return keys[0][2]
    if allow_search:
        return _yt_search_channel(display_name)
    return None


# ──────────────────────────────────────────────────────────────────
#  Channel feed → recent video index
# ──────────────────────────────────────────────────────────────────

_YT_ENTRY_RE = re.compile(
    r"<entry>.*?"
    r"<yt:videoId>([^<]+)</yt:videoId>.*?"
    r"<title>([^<]+)</title>.*?"
    r"<published>([^<]+)</published>",
    re.S,
)


async def _fetch_channel_feed(channel_id: str, client: httpx.AsyncClient) -> list[dict]:
    """YouTube's RSS feed: ~15 most recent videos, no API key needed.

    feedparser sometimes fails on this XML; we regex-parse the bytes ourselves
    since the schema is stable.
    """
    url = f"https://www.youtube.com/feeds/videos.xml?channel_id={channel_id}"
    try:
        r = await client.get(url, headers={"User-Agent": UA}, timeout=20)
        if r.status_code != 200:
            return []
        text = r.text
    except Exception:
        return []
    out = []
    for m in _YT_ENTRY_RE.finditer(text):
        vid = m.group(1)
        title = html.unescape(m.group(2)) if "html" in dir() else m.group(2)
        try:
            from html import unescape as _unesc
            title = _unesc(title)
        except Exception:
            pass
        published = None
        try:
            published = datetime.fromisoformat(m.group(3).replace("Z", "+00:00"))
        except Exception:
            pass
        out.append({
            "video_id": vid,
            "title": title,
            "published": published,
            "url": f"https://www.youtube.com/watch?v={vid}",
        })
    return out


def _match_video(target_title: str, target_pub: datetime | None,
                  videos: list[dict],
                  min_similarity: float = 0.65,
                  date_window_days: int = 14) -> dict | None:
    """Find the best YouTube video for a podcast episode.

    Heuristics:
      - Title fuzzy match (similarity >= min_similarity)
      - Publish date within ±date_window_days
      - Pick max similarity that satisfies both
    """
    best = None
    best_score = 0.0
    # Normalize target_pub to UTC-aware
    tp = target_pub
    if tp is not None and tp.tzinfo is None:
        tp = tp.replace(tzinfo=timezone.utc)
    for v in videos:
        sim = title_similarity(target_title, v["title"])
        date_ok = True
        if tp and v.get("published"):
            vp = v["published"]
            if vp.tzinfo is None:
                vp = vp.replace(tzinfo=timezone.utc)
            delta = abs((tp - vp).total_seconds()) / 86400
            date_ok = delta <= date_window_days
        if sim >= min_similarity and date_ok and sim > best_score:
            best = v
            best_score = sim
    return best


# ──────────────────────────────────────────────────────────────────
#  Captions
# ──────────────────────────────────────────────────────────────────

def _fetch_captions(video_id: str) -> str | None:
    """youtube-transcript-api wrapper. Supports both 1.x (instance .fetch())
    and 0.x (class .get_transcript()) APIs."""
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
    except ImportError:
        return None

    snippets = None
    # Newer 1.x: YouTubeTranscriptApi().fetch(video_id, languages=[...])
    try:
        if not hasattr(YouTubeTranscriptApi, "list_transcripts"):
            api = YouTubeTranscriptApi()
            try:
                fetched = api.fetch(video_id, languages=["en", "en-US", "en-GB"])
            except TypeError:
                fetched = api.fetch(video_id)
            # FetchedTranscript object with .snippets
            snippets = getattr(fetched, "snippets", None) or list(fetched)
        else:
            # Older 0.x
            tlist = YouTubeTranscriptApi.list_transcripts(video_id)
            preferred = None
            try:
                preferred = tlist.find_manually_created_transcript(["en", "en-US", "en-GB"])
            except Exception:
                try:
                    preferred = tlist.find_generated_transcript(["en", "en-US", "en-GB"])
                except Exception:
                    preferred = None
            if preferred is None:
                for t in tlist:
                    preferred = t
                    break
            if preferred is None:
                return None
            snippets = preferred.fetch()
    except Exception:
        return None

    if not snippets:
        return None

    chunks = []
    for s in snippets:
        # 1.x: FetchedTranscriptSnippet has .text; 0.x: dict {"text": ...}
        t = getattr(s, "text", None)
        if t is None and isinstance(s, dict):
            t = s.get("text")
        if t:
            t = re.sub(r"\[(?:Music|Applause|Laughter|Inaudible)\]", "", t, flags=re.I)
            chunks.append(t.strip())
    text = " ".join(c for c in chunks if c)
    text = re.sub(r"\s+", " ", text).strip()
    return text or None


# ──────────────────────────────────────────────────────────────────
#  Driver
# ──────────────────────────────────────────────────────────────────

def _eligible(*, tier: str | None, source_id: str | None,
                limit: int, lookback_days: int) -> list[tuple]:
    where = ["s.platform = 'podcast'", "i.item_type = 'episode_note'"]
    params: list = []
    if tier:
        where.append("json_extract_string(s.ingest_config, '$.tier') = ?")
        params.append(tier)
    if source_id:
        where.append("s.source_id = ?")
        params.append(source_id)
    if lookback_days:
        where.append(f"(i.published_at IS NULL OR i.published_at > now() - INTERVAL {int(lookback_days)} DAY)")
    where.append(f"LENGTH(i.body) < {SHOW_NOTES_THRESHOLD}")
    where.append(
        f"json_extract_string(i.provenance, '$.adapter') NOT IN "
        f"({', '.join('?'*len(TRANSCRIPT_ADAPTERS))})"
    )
    params.extend(TRANSCRIPT_ADAPTERS)

    sql = f"""
        SELECT i.item_id, i.source_id, s.display_name, i.title,
               i.published_at, LENGTH(i.body) AS body_len
        FROM items i JOIN sources s ON i.source_id = s.source_id
        WHERE {' AND '.join(where)}
        ORDER BY i.published_at DESC NULLS LAST
        LIMIT ?
    """
    params.append(limit)
    con = _connect_with_retry(read_only=True)
    try:
        return con.execute(sql, params).fetchall()
    finally:
        try: con.close()
        except Exception: pass


def harvest(*, tier: str | None = None, source_id: str | None = None,
             limit: int = 200, lookback_days: int = 2,
             dry_run: bool = False, concurrency: int = 4) -> dict:
    rows = _eligible(tier=tier, source_id=source_id,
                      limit=limit, lookback_days=lookback_days)
    if not rows:
        return {"eligible": 0, "harvested": 0}

    print(f"  eligible: {len(rows)} items", flush=True)

    # Resolve channel for each source
    by_src: dict[str, list] = {}
    src_to_channel: dict[str, str | None] = {}
    src_to_name: dict[str, str] = {}
    for r in rows:
        sid = r[1]
        by_src.setdefault(sid, []).append(r)
        if sid not in src_to_channel:
            src_to_channel[sid] = resolve_channel_id(r[2])
            src_to_name[sid] = r[2]

    resolved = sum(1 for v in src_to_channel.values() if v)
    print(f"  channels resolved: {resolved}/{len(src_to_channel)} sources", flush=True)
    if resolved < len(src_to_channel):
        unresolved = [src_to_name[s] for s, v in src_to_channel.items() if not v]
        for n in unresolved[:10]:
            print(f"    UNRESOLVED: {n}", flush=True)
        if len(unresolved) > 10:
            print(f"    … and {len(unresolved)-10} more", flush=True)

    # Build channel→videos index (one feed fetch per resolved source)
    started = time.time()

    async def _build_indexes():
        async with httpx.AsyncClient(timeout=20, follow_redirects=True) as client:
            channel_ids = sorted({c for c in src_to_channel.values() if c})
            sem = asyncio.Semaphore(concurrency)
            async def one(cid):
                async with sem:
                    vids = await _fetch_channel_feed(cid, client)
                return cid, vids
            results = await asyncio.gather(*[one(c) for c in channel_ids])
            return dict(results)

    channel_videos = asyncio.run(_build_indexes())
    print(f"  fetched channel feeds in {time.time()-started:.1f}s", flush=True)

    # Match each item to a video, fetch captions
    persisted = 0
    skipped_no_video = 0
    skipped_no_captions = 0
    transcripts: list[tuple] = []  # (item_id, video_id, text, name, title)

    for sid, items in by_src.items():
        cid = src_to_channel.get(sid)
        if not cid:
            continue
        videos = channel_videos.get(cid, [])
        if not videos:
            continue
        for r in items:
            item_id, _, name, title, pub, _ = r
            v = _match_video(title or "", pub, videos)
            if not v:
                skipped_no_video += 1
                continue
            text = _fetch_captions(v["video_id"])
            if not text or len(text) < 1500:
                skipped_no_captions += 1
                continue
            transcripts.append((item_id, v["video_id"], text[:200000], name or "", title or ""))
            print(f"    [yt] {name[:30]:<30} | {(title or '')[:50]:<50} | "
                  f"{len(text):,} chars | vid={v['video_id']}", flush=True)

    if dry_run:
        return {
            "eligible": len(rows),
            "channels_resolved": resolved,
            "harvested": len(transcripts),
            "skipped_no_video": skipped_no_video,
            "skipped_no_captions": skipped_no_captions,
            "elapsed_s": round(time.time() - started, 1),
        }

    # Persist
    con = _connect_with_retry(read_only=False)
    try:
        for item_id, vid, text, name, title in transcripts:
            row = con.execute(
                "SELECT body, metrics, provenance FROM items WHERE item_id=?",
                [item_id],
            ).fetchone()
            if not row:
                continue
            old_body, old_metrics_json, old_prov_json = row
            try:
                old_metrics = json.loads(old_metrics_json) if old_metrics_json else {}
            except Exception:
                old_metrics = {}
            try:
                old_prov = json.loads(old_prov_json) if old_prov_json else {}
            except Exception:
                old_prov = {}
            old_metrics["transcript_chars"] = len(text)
            old_metrics["body_was_show_notes"] = True
            old_metrics["show_notes"] = (old_body or "")[:1500]
            old_metrics["yt_video_id"] = vid
            old_prov["adapter"] = "podcast_yt_caption"
            old_prov["transcript_fetched_at"] = datetime.now(timezone.utc).isoformat()
            con.execute(
                "UPDATE items SET body=?, metrics=?, provenance=?, captured_at=CURRENT_TIMESTAMP "
                "WHERE item_id=?",
                [text, json.dumps(old_metrics), json.dumps(old_prov), item_id],
            )
            persisted += 1
        con.commit()
    finally:
        try: con.close()
        except Exception: pass

    return {
        "eligible": len(rows),
        "channels_resolved": resolved,
        "harvested": persisted,
        "skipped_no_video": skipped_no_video,
        "skipped_no_captions": skipped_no_captions,
        "elapsed_s": round(time.time() - started, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default=None,
                    help="(deprecated) Optionally restrict to one tier; "
                         "default is no tier filter.")
    ap.add_argument("--source-id", default=None)
    ap.add_argument("--max", type=int, default=200)
    ap.add_argument("--lookback-days", type=int, default=2,
                    help="Episodes published within N days. Match stream-build's "
                         "freshness window (48h) — episodes older than that "
                         "never reach a persona stream regardless of transcription.")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--concurrency", type=int, default=4)
    args = ap.parse_args()
    out = harvest(
        tier=args.tier, source_id=args.source_id, limit=args.max,
        lookback_days=args.lookback_days, dry_run=args.dry_run,
        concurrency=args.concurrency,
    )
    print()
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
