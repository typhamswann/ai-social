"""
Podcast transcript scraper. Two paths:

  PATH A — direct HTML scrape of podcast websites that publish full transcripts:
    Lex Fridman (lexfridman.com/podcast/)
    Dwarkesh Patel (dwarkeshpatel.com)

  PATH B — YouTube auto-captions for podcasts available on YouTube:
    via youtube-transcript-api (free, no auth needed)

For each transcript captured, we admit a synthetic source like:
  podcast:lexfridman:<episode-slug>
and persist as item_type='episode_note'.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
from datetime import datetime, timezone
from urllib.parse import urljoin

import httpx
from bs4 import BeautifulSoup

from world_context import storage
from world_context.adapters.base import NormalizedItem, ItemType
from world_context.config import FRESHNESS_TARGET_H


UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15"
HEADERS = {"User-Agent": UA}


# ── Source admission ──────────────────────────────────────────────────────────

def ensure_podcast_source(source_id: str, title: str, cluster: str = "ai_ml"):
    """Admit a podcast as a source if not present."""
    with storage.connect() as con:
        existing = con.execute(
            "SELECT 1 FROM sources WHERE source_id = ?", [source_id]
        ).fetchone()
        if existing:
            return
        con.execute(
            "INSERT INTO sources(source_id, platform, native_handle, display_name, "
            "topical_cluster, is_primary, audience_size, discovery_path, ingest_config, "
            "freshness_target_h, status, tweet_role) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            [source_id, "podcast", source_id.split(":", 1)[1], title, cluster,
             True, -1, json.dumps({"strategy": "podcast_seed"}), json.dumps({}),
             24, "active", "mainstream"],
        )
        con.commit()


# ── Lex Fridman scraper ───────────────────────────────────────────────────────

LEX_LIST_URL = "https://lexfridman.com/podcast/"


def scrape_lex_episodes(limit: int = 60) -> list[dict]:
    """Return list of {title, url, episode_id} for Lex Fridman podcast episodes.

    Lex's URL convention is `lexfridman.com/<guest-name>` for episode pages and
    `lexfridman.com/<guest-name>-transcript` for transcript pages. We discover
    transcript URLs directly from the index page (175+ of them).
    """
    out = []
    r = httpx.get(LEX_LIST_URL, headers=HEADERS, timeout=30, follow_redirects=True)
    if r.status_code != 200:
        return out
    soup = BeautifulSoup(r.text, "html.parser")
    seen = set()
    for a in soup.find_all("a", href=True):
        h = a["href"]
        # Match transcript URLs directly
        if h.startswith("https://lexfridman.com/") and h.endswith("-transcript"):
            slug = h.rsplit("/", 1)[-1].replace("-transcript", "")
            if slug in seen or len(slug) < 2:
                continue
            seen.add(slug)
            title = (a.text or slug).strip()[:200]
            out.append({"slug": slug, "url": f"https://lexfridman.com/{slug}",
                        "transcript_url": h, "title": title or slug})
            if len(out) >= limit:
                break
    return out


def fetch_lex_transcript(episode: dict) -> tuple[str, str | None]:
    """Fetch transcript text for one Lex episode (uses transcript_url directly)."""
    transcript_url = episode.get("transcript_url") or f"{episode['url']}-transcript"
    try:
        r = httpx.get(transcript_url, headers=HEADERS, timeout=30, follow_redirects=True)
    except Exception:
        return "", None
    if r.status_code != 200:
        return "", None
    soup = BeautifulSoup(r.text, "html.parser")
    # Drop chrome
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    # Lex transcripts live inside divs with "transcript" or "post" in the class.
    # Fallback: any div with > 500 chars of text.
    txt = ""
    for d in soup.find_all("div", class_=lambda c: c and ("transcript" in str(c).lower()
                                                          or "post" in str(c).lower()
                                                          or "entry-content" in str(c).lower())):
        t = d.get_text(separator="\n", strip=True)
        if len(t) > len(txt):
            txt = t
    if len(txt) < 500:
        # Fallback: largest text block on the page (skip <p> since transcripts aren't in <p>)
        candidates = []
        for d in soup.find_all("div"):
            t = d.get_text(separator="\n", strip=True)
            if len(t) > 1000:
                candidates.append(t)
        if candidates:
            txt = max(candidates, key=len)
    pub = None
    time_tag = soup.find("time")
    if time_tag and time_tag.get("datetime"):
        pub = time_tag["datetime"]
    return txt, pub


def ingest_lex(limit: int = 30):
    src_id = "podcast:lexfridman"
    ensure_podcast_source(src_id, "Lex Fridman Podcast", cluster="ai_ml")
    eps = scrape_lex_episodes(limit=limit)
    print(f"Lex: {len(eps)} episodes discovered, fetching transcripts...")
    items = []
    for i, ep in enumerate(eps):
        text, pub = fetch_lex_transcript(ep)
        if not text or len(text) < 1000:
            continue
        nid = ep["slug"]
        pub_dt = None
        if pub:
            try:
                pub_dt = datetime.fromisoformat(pub.replace("Z", "+00:00"))
            except Exception:
                pass
        items.append(NormalizedItem(
            item_id=NormalizedItem.make_id(src_id, nid),
            source_id=src_id,
            native_id=nid,
            item_type=ItemType.EPISODE_NOTE,
            title=ep["title"],
            body=text[:50000],
            url=ep["url"],
            published_at=pub_dt,
            metrics={"transcript_chars": len(text)},
            provenance={"adapter": "podcast_direct", "source_url": ep["url"]},
        ))
        print(f"  [{i+1}/{len(eps)}] {ep['title'][:60]}: {len(text)} chars", flush=True)
        time.sleep(1.0)
    return persist(items)


# ── Dwarkesh scraper ──────────────────────────────────────────────────────────

DWARKESH_LIST_URL = "https://www.dwarkeshpatel.com/podcast"


def scrape_dwarkesh_episodes(limit: int = 60) -> list[dict]:
    out = []
    try:
        r = httpx.get(DWARKESH_LIST_URL, headers=HEADERS, timeout=30, follow_redirects=True)
    except Exception:
        return out
    if r.status_code != 200:
        return out
    soup = BeautifulSoup(r.text, "html.parser")
    seen = set()
    for a in soup.find_all("a", href=True):
        h = a["href"]
        if "/p/" in h or h.startswith("/p/"):
            full = urljoin("https://www.dwarkeshpatel.com", h)
            slug = full.rstrip("/").split("/")[-1]
            if slug in seen or len(slug) < 3:
                continue
            seen.add(slug)
            title = (a.text or slug).strip()[:200]
            out.append({"slug": slug, "url": full, "title": title})
            if len(out) >= limit:
                break
    return out


def fetch_dwarkesh_transcript(episode_url: str) -> tuple[str, str | None]:
    try:
        r = httpx.get(episode_url, headers=HEADERS, timeout=30, follow_redirects=True)
    except Exception:
        return "", None
    if r.status_code != 200:
        return "", None
    soup = BeautifulSoup(r.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    paras = [p.get_text(separator=" ", strip=True) for p in soup.find_all("p")]
    text = "\n\n".join(p for p in paras if p and len(p) > 20)
    pub = None
    time_tag = soup.find("time")
    if time_tag and time_tag.get("datetime"):
        pub = time_tag["datetime"]
    return text, pub


def ingest_dwarkesh(limit: int = 30):
    src_id = "podcast:dwarkesh"
    ensure_podcast_source(src_id, "Dwarkesh Patel Podcast", cluster="ai_ml")
    eps = scrape_dwarkesh_episodes(limit=limit)
    print(f"Dwarkesh: {len(eps)} episodes discovered, fetching transcripts...")
    items = []
    for i, ep in enumerate(eps):
        text, pub = fetch_dwarkesh_transcript(ep["url"])
        if not text or len(text) < 1000:
            continue
        pub_dt = None
        if pub:
            try:
                pub_dt = datetime.fromisoformat(pub.replace("Z", "+00:00"))
            except Exception:
                pass
        items.append(NormalizedItem(
            item_id=NormalizedItem.make_id(src_id, ep["slug"]),
            source_id=src_id,
            native_id=ep["slug"],
            item_type=ItemType.EPISODE_NOTE,
            title=ep["title"],
            body=text[:50000],
            url=ep["url"],
            published_at=pub_dt,
            metrics={"transcript_chars": len(text)},
            provenance={"adapter": "podcast_direct"},
        ))
        print(f"  [{i+1}/{len(eps)}] {ep['title'][:60]}: {len(text)} chars", flush=True)
        time.sleep(1.0)
    return persist(items)


# ── YouTube transcripts ───────────────────────────────────────────────────────

def fetch_youtube_transcript(video_id: str) -> str:
    """Fetch auto-caption transcript for a YouTube video."""
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
        # New API requires instance; older uses static method.
        try:
            api = YouTubeTranscriptApi()
            t = api.fetch(video_id)
            entries = t.snippets if hasattr(t, "snippets") else t
        except Exception:
            entries = YouTubeTranscriptApi.get_transcript(video_id)
        return " ".join(getattr(e, "text", e.get("text", "") if isinstance(e, dict) else "") for e in entries)
    except Exception as e:
        return ""


# Hand-curated list of high-value podcast / talk video IDs (adapt as needed)
YT_PODCAST_VIDEOS = [
    # (video_id, title, source_id, cluster)
    # Latent Space — interviews are usually on YouTube
    # We'll seed a small handful; can expand later.
    ("qzqoYUFmwlA", "Latent Space — Sam Altman", "podcast:latent_space", "ai_ml"),
    ("PEJp-7H2nco", "Dwarkesh — Demis Hassabis", "podcast:dwarkesh_yt", "ai_ml"),
    ("_1f-o0nqpEI", "Lex — Andrej Karpathy", "podcast:lex_yt", "ai_ml"),
]


def ingest_youtube_transcripts():
    items = []
    n_persisted = 0
    for vid, title, src_id, cluster in YT_PODCAST_VIDEOS:
        ensure_podcast_source(src_id, title, cluster=cluster)
        text = fetch_youtube_transcript(vid)
        if not text or len(text) < 1000:
            print(f"  ✗ {vid}: no transcript")
            continue
        items.append(NormalizedItem(
            item_id=NormalizedItem.make_id(src_id, vid),
            source_id=src_id,
            native_id=vid,
            item_type=ItemType.EPISODE_NOTE,
            title=title,
            body=text[:50000],
            url=f"https://youtube.com/watch?v={vid}",
            published_at=None,
            metrics={"transcript_chars": len(text)},
            provenance={"adapter": "youtube_transcript", "video_id": vid},
        ))
        print(f"  ✓ {vid}: {len(text)} chars")
        time.sleep(1.0)
    return persist(items)


# ── Persistence ───────────────────────────────────────────────────────────────

def persist(items: list[NormalizedItem]) -> int:
    if not items:
        return 0
    n = 0
    with storage.connect() as con:
        existing = {r[0] for r in con.execute(
            f"SELECT item_id FROM items WHERE item_id IN ({', '.join(['?']*len(items))})",
            [it.item_id for it in items],
        ).fetchall()}
        for it in items:
            row = it.to_db_row()
            cols = list(row.keys())
            placeholders = ", ".join(["?"] * len(cols))
            try:
                if it.item_id in existing:
                    con.execute(
                        "UPDATE items SET body=?, metrics=?, captured_at=CURRENT_TIMESTAMP "
                        "WHERE item_id=?",
                        [row["body"], row["metrics"], it.item_id],
                    )
                else:
                    con.execute(
                        f"INSERT INTO items({', '.join(cols)}) VALUES ({placeholders})",
                        [row[c] for c in cols],
                    )
                n += 1
            except Exception as e:
                print(f"  insert err: {e}")
        con.commit()
    return n


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--lex", action="store_true")
    parser.add_argument("--dwarkesh", action="store_true")
    parser.add_argument("--youtube", action="store_true")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--limit", type=int, default=30)
    args = parser.parse_args()
    total = 0
    if args.all or args.lex:
        n = ingest_lex(limit=args.limit)
        print(f"\nLex: persisted {n} transcripts\n")
        total += n
    if args.all or args.dwarkesh:
        n = ingest_dwarkesh(limit=args.limit)
        print(f"\nDwarkesh: persisted {n} transcripts\n")
        total += n
    if args.all or args.youtube:
        n = ingest_youtube_transcripts()
        print(f"\nYouTube: persisted {n} transcripts\n")
        total += n
    print(f"Total transcripts persisted: {total}")
