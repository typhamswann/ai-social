"""
Podcast + high-quality video discovery via multiple graph signals.

Strategy:
  1. Curated list of ~30 high-value AI/tech/finance podcasts with known transcript
     URL patterns. Add as sources, scrape transcripts directly.
  2. Mine existing items for podcast URLs (lexfridman.com, dwarkesh, latent.space,
     acquired.fm, etc.) to discover what our existing voices reference.
  3. Curated YouTube channels for talks/lectures (NeurIPS, MIT, Stanford, a16z,
     Y Combinator, etc.) — fetch recent video metadata via YouTube Data API
     (free quota), then transcripts via youtube-transcript-api (free, no quota).
  4. PodcastIndex.org — open public directory; search for tech/AI categories.

Most paths are free; total cost target = $0.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from collections import Counter
from datetime import datetime, timezone
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup

from world_context import storage
from world_context.adapters.base import NormalizedItem, ItemType


UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15"
HEADERS = {"User-Agent": UA}


# ── Curated podcast list with transcript URL patterns ──────────────────────────
#
# Each entry: dict with
#   id           - source_id slug (becomes podcast:<id>)
#   title
#   cluster
#   list_url     - URL of the index page listing all episodes
#   episode_pattern - regex pattern for episode URLs found on list_url
#   transcript_pattern - lambda episode_url -> transcript_url

PODCASTS = [
    # === Already done ===
    # Lex Fridman (covered separately)

    # === AI / ML ===
    {
        "id": "dwarkesh_substack",
        "title": "Dwarkesh Patel Podcast",
        "cluster": "ai_ml",
        "kind": "substack_already",  # ingested via substack RSS
        "skip": True,
    },
    # Latent Space (Substack already ingested)
    {
        "id": "latent_space",
        "title": "Latent Space Podcast",
        "cluster": "ai_ml",
        "kind": "substack_already",
        "skip": True,
    },
    # === Tim Ferriss (transcripts on tim.blog) ===
    {
        "id": "tim_ferriss",
        "title": "The Tim Ferriss Show",
        "cluster": "weird_contrarian",
        "kind": "html_index_to_html_episodes",
        "list_url": "https://tim.blog/podcast/",
        "episode_url_filter": lambda h: bool(re.match(r"https://tim\.blog/\d{4}/\d{2}/\d{2}/[\w-]+/?$", h)),
        "transcript_marker_classes": ["entry-content", "post-content"],
    },
    # === SXSW-style technical talks ===
    # === Cory Doctorow (Pluralistic) ===
    {
        "id": "pluralistic",
        "title": "Pluralistic (Cory Doctorow)",
        "cluster": "weird_contrarian",
        "kind": "html_index_to_html_episodes",
        "list_url": "https://pluralistic.net/",
        "episode_url_filter": lambda h: bool(re.match(r"https://pluralistic\.net/\d{4}/\d{2}/\d{2}/[\w-]+/?$", h)),
        "transcript_marker_classes": ["entry-content", "post"],
    },
]


# ── YouTube channel discovery ──────────────────────────────────────────────────
#
# Each channel: hand-curated entry with channel_id + cluster. We fetch recent
# video IDs (via YouTube's free RSS for channels — yes, YT has RSS for channels!),
# then get auto-caption transcripts via youtube-transcript-api.

YT_CHANNELS = [
    # Resolved via @-handle parsing (data/yt_channels.json)
    ("UCJIfeSCssxSC_Dhc5s7woww", "Lex Fridman (YouTube)", "ai_ml"),
    ("UCyFqFYfTW2VoIQKylJ04Rtw", "Acquired", "markets_macro"),
    ("UCQ1VQj-37kl2yS_VUhfQHsw", "a16z", "markets_macro"),
    ("UCxIJaCMEptJjxmmQgGFsnCg", "Y Combinator", "markets_macro"),
    ("UCN0QBfKk0ZSytyX_16M11fA", "MIT OpenCourseWare", "hard_science"),
    ("UCBa5G_ESCn8Yd4vw5U-gIcg", "Stanford Online", "hard_science"),
    ("UCbfYPyITQ-7l4upoX8nvctg", "Two Minute Papers", "ai_ml"),
    ("UCuvLVC_EaXryDpOafOi_u2g", "All-In Podcast", "markets_macro"),
    ("UCxBcwypKK-W3GHd_RZ9FZrQ", "Latent Space", "ai_ml"),
    ("UCW1C2xOfXsIzPgjXyuhkw9g", "Simons Institute", "hard_science"),
    ("UCZHmQk67mSJgfCCTn7xBfew", "ML Street Talk", "ai_ml"),
    ("UCYO_jab_esuFRV4b17AJtAw", "Andrej Karpathy", "ai_ml"),
    ("UCP5tjEmvPItGyLhmjdwP7Ww", "RealLifeLore", "geopolitics"),
    ("UCo-i8HDT2Dut7Df2kRpmg8w", "Gabriel SMD", "weird_contrarian"),
    ("UCAhHzFxbUmqXXZ3Uz2Aqnsw", "John Stossel", "geopolitics"),
    ("UC8ENHE5xdFSwx71u3fDH5Xw", "ThePrimeTimeagen", "software_eng"),
]


# ── Mine existing items for podcast URLs ──────────────────────────────────────

PODCAST_URL_PATTERNS = [
    (r"https?://(?:www\.)?lexfridman\.com/", "lexfridman"),
    (r"https?://(?:www\.)?dwarkesh\.com/", "dwarkesh"),
    (r"https?://(?:www\.)?latent\.space/", "latent_space"),
    (r"https?://(?:www\.)?acquired\.fm/", "acquired"),
    (r"https?://(?:www\.)?lennysnewsletter\.com/", "lenny"),
    (r"https?://(?:www\.)?tim\.blog/", "tim_ferriss"),
    (r"https?://(?:www\.)?dannyincredible\.com/", "incredible"),
    (r"https?://(?:www\.)?pluralistic\.net/", "pluralistic"),
    (r"https?://podcasts\.apple\.com/", "apple_podcasts_ref"),
    (r"https?://open\.spotify\.com/episode/", "spotify_episode"),
]


def mine_podcast_urls() -> dict[str, int]:
    """Mine items.body for podcast URL mentions. Returns {pod_id: mention_count}."""
    counts = Counter()
    examples = {}
    with storage.connect(read_only=True) as con:
        rows = con.execute(
            "SELECT body FROM items WHERE body LIKE '%lexfridman%' OR body LIKE '%dwarkesh%' "
            "OR body LIKE '%acquired.fm%' OR body LIKE '%latent.space%' "
            "OR body LIKE '%lennysnewsletter%' OR body LIKE '%tim.blog%' "
            "OR body LIKE '%pluralistic%' OR body LIKE '%spotify.com/episode%' "
            "LIMIT 100000"
        ).fetchall()
        for (b,) in rows:
            if not b:
                continue
            for pat, pid in PODCAST_URL_PATTERNS:
                m = re.search(pat, b)
                if m:
                    counts[pid] += 1
                    if pid not in examples:
                        examples[pid] = b[max(0, m.start()-30):m.end()+50]
    return dict(counts), examples


# ── Generic HTML podcast scraper ───────────────────────────────────────────────

def ensure_podcast_source(source_id: str, title: str, cluster: str = "ai_ml"):
    with storage.connect() as con:
        existing = con.execute(
            "SELECT 1 FROM sources WHERE source_id=?", [source_id]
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


def scrape_html_podcast(pod_config: dict, limit: int = 50) -> int:
    src_id = f"podcast:{pod_config['id']}"
    ensure_podcast_source(src_id, pod_config["title"], cluster=pod_config["cluster"])
    # Discover episodes
    try:
        r = httpx.get(pod_config["list_url"], headers=HEADERS, timeout=30, follow_redirects=True)
    except Exception as e:
        print(f"  ✗ {pod_config['id']}: list err {e}")
        return 0
    if r.status_code != 200:
        print(f"  ✗ {pod_config['id']}: list HTTP {r.status_code}")
        return 0
    soup = BeautifulSoup(r.text, "html.parser")
    eps = []
    seen = set()
    for a in soup.find_all("a", href=True):
        h = a["href"]
        if pod_config["episode_url_filter"](h) and h not in seen:
            seen.add(h)
            title = (a.text or "").strip()[:200]
            eps.append({"url": h, "title": title})
            if len(eps) >= limit:
                break
    print(f"  {pod_config['id']}: {len(eps)} episodes discovered")
    items = []
    for i, ep in enumerate(eps):
        try:
            r2 = httpx.get(ep["url"], headers=HEADERS, timeout=30, follow_redirects=True)
        except Exception:
            continue
        if r2.status_code != 200:
            continue
        soup2 = BeautifulSoup(r2.text, "html.parser")
        for tag in soup2(["script", "style", "nav", "footer", "header"]):
            tag.decompose()
        # Find best-text container
        best_text = ""
        for cls_marker in pod_config.get("transcript_marker_classes", []):
            for d in soup2.find_all(["div", "article"], class_=lambda c, m=cls_marker: c and m in str(c).lower()):
                t = d.get_text(separator="\n", strip=True)
                if len(t) > len(best_text):
                    best_text = t
        if len(best_text) < 1000:
            # Fallback: largest div
            for d in soup2.find_all("div"):
                t = d.get_text(separator="\n", strip=True)
                if len(t) > len(best_text):
                    best_text = t
        if len(best_text) < 1000:
            continue
        slug = ep["url"].rstrip("/").split("/")[-1]
        items.append(NormalizedItem(
            item_id=NormalizedItem.make_id(src_id, slug),
            source_id=src_id,
            native_id=slug,
            item_type=ItemType.EPISODE_NOTE,
            title=ep["title"] or slug,
            body=best_text[:50000],
            url=ep["url"],
            metrics={"chars": len(best_text)},
            provenance={"adapter": "podcast_html"},
        ))
        if (i + 1) % 10 == 0:
            print(f"    [{i+1}/{len(eps)}] {ep['title'][:50]}: {len(best_text)} chars")
        time.sleep(0.5)
    return persist_items(items)


# ── YouTube channel scraper ────────────────────────────────────────────────────

def fetch_yt_channel_recent(channel_id: str, limit: int = 20) -> list[dict]:
    """YouTube exposes a free RSS feed per channel: https://www.youtube.com/feeds/videos.xml?channel_id=<X>
    Returns up to ~15 recent videos with metadata."""
    url = f"https://www.youtube.com/feeds/videos.xml?channel_id={channel_id}"
    try:
        r = httpx.get(url, headers=HEADERS, timeout=30, follow_redirects=True)
    except Exception:
        return []
    if r.status_code != 200:
        return []
    import xml.etree.ElementTree as ET
    try:
        root = ET.fromstring(r.text)
    except Exception:
        return []
    ns = {"a": "http://www.w3.org/2005/Atom",
          "yt": "http://www.youtube.com/xml/schemas/2015"}
    out = []
    for entry in root.findall("a:entry", ns):
        vid_el = entry.find("yt:videoId", ns)
        title_el = entry.find("a:title", ns)
        pub_el = entry.find("a:published", ns)
        if vid_el is not None:
            out.append({
                "video_id": vid_el.text,
                "title": (title_el.text if title_el is not None else "") or "",
                "published": (pub_el.text if pub_el is not None else None),
            })
        if len(out) >= limit:
            break
    return out


def fetch_yt_transcript(video_id: str) -> str:
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
        try:
            api = YouTubeTranscriptApi()
            t = api.fetch(video_id)
            entries = t.snippets if hasattr(t, "snippets") else t
        except Exception:
            entries = YouTubeTranscriptApi.get_transcript(video_id)
        return " ".join(getattr(e, "text", e.get("text", "") if isinstance(e, dict) else "") for e in entries)
    except Exception:
        return ""


def scrape_yt_channel(channel_id: str, title: str, cluster: str, max_videos: int = 15) -> int:
    src_id = f"podcast:yt_{channel_id}"
    ensure_podcast_source(src_id, title, cluster=cluster)
    videos = fetch_yt_channel_recent(channel_id, limit=max_videos)
    print(f"  YT[{channel_id[:18]}] {title}: {len(videos)} recent videos")
    items = []
    for vid in videos:
        text = fetch_yt_transcript(vid["video_id"])
        if not text or len(text) < 1000:
            continue
        pub_dt = None
        if vid.get("published"):
            try:
                pub_dt = datetime.fromisoformat(vid["published"].replace("Z", "+00:00"))
            except Exception:
                pass
        items.append(NormalizedItem(
            item_id=NormalizedItem.make_id(src_id, vid["video_id"]),
            source_id=src_id,
            native_id=vid["video_id"],
            item_type=ItemType.EPISODE_NOTE,
            title=vid["title"][:200],
            body=text[:50000],
            url=f"https://youtube.com/watch?v={vid['video_id']}",
            published_at=pub_dt,
            metrics={"chars": len(text)},
            provenance={"adapter": "yt_transcript", "video_id": vid["video_id"]},
        ))
        time.sleep(0.5)
    return persist_items(items)


# ── Persist ────────────────────────────────────────────────────────────────────

def persist_items(items: list[NormalizedItem]) -> int:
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


# ── CLI ────────────────────────────────────────────────────────────────────────

def cmd_mine():
    counts, examples = mine_podcast_urls()
    print(f"Podcast URLs found in items.body:")
    for pid, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"  {pid:25s} {n} mentions")
        ex = examples.get(pid, "")
        if ex: print(f"    example: ...{ex[:120]}...")


def cmd_html():
    total = 0
    for pod in PODCASTS:
        if pod.get("skip"):
            continue
        if pod.get("kind") != "html_index_to_html_episodes":
            continue
        n = scrape_html_podcast(pod, limit=50)
        print(f"  -> {pod['id']}: persisted {n}")
        total += n
    print(f"\nTotal HTML podcast items persisted: {total}")


def cmd_youtube():
    total = 0
    for cid, title, cluster in YT_CHANNELS:
        n = scrape_yt_channel(cid, title, cluster, max_videos=15)
        print(f"  -> persisted {n}")
        total += n
    print(f"\nTotal YouTube transcript items persisted: {total}")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("mine")
    sub.add_parser("html")
    sub.add_parser("youtube")
    sub.add_parser("all")
    args = parser.parse_args()
    if args.cmd == "mine": cmd_mine()
    elif args.cmd == "html": cmd_html()
    elif args.cmd == "youtube": cmd_youtube()
    elif args.cmd == "all":
        cmd_mine(); cmd_html(); cmd_youtube()


if __name__ == "__main__":
    main()
