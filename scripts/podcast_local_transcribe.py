"""
Local Whisper transcription for high-value podcast episodes that don't publish
transcripts. Uses faster-whisper (CTranslate2 backend) — runs on CPU, free.

Strategy:
  1. Pick a curated set of high-value podcasts (no transcripts published).
  2. Pull recent episode audio URLs from their existing items (RSS enclosure
     URLs are stored in items.url for many feeds, OR we fetch the feed fresh
     and parse).
  3. Download audio via httpx → temporary file.
  4. Transcribe with faster-whisper (small or tiny model).
  5. Persist transcript as item.body (overwriting the show-note description).

Cost: $0. Wall time ~5-10x realtime on CPU with whisper-small. tiny is faster
but lower quality.

Usage:
  python -m scripts.podcast_local_transcribe --max-episodes 5 --podcast-id <hash>
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import httpx
import feedparser

from world_context import storage
from world_context.adapters.base import NormalizedItem, ItemType


UA = "Mozilla/5.0 (compatible; ai-social-research/0.1)"
HEADERS = {"User-Agent": UA}

CACHE_DIR = Path("data/audio_cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True)


# Curated list of high-value podcasts to transcribe.
# These are podcasts that we know don't publish transcripts (or publish only
# selective ones), AND that have substantive interview content worth capturing.
# We grab the RSS feed URL from our own DB — already-discovered podcasts.
HIGH_VALUE_TARGETS = [
    # source_id substring → cluster + max_episodes
    ("acquired", "markets_macro", 3),
    ("nopriors", "ai_ml", 3),
    ("bg2", "markets_macro", 3),
    ("invest like the best", "markets_macro", 3),
    ("all-in", "markets_macro", 3),
    ("the latent space", "ai_ml", 3),
    ("cheeky pint", "markets_macro", 3),
    ("stratechery", "markets_macro", 3),
    ("dwarkesh", "ai_ml", 3),
    ("sharp tech", "markets_macro", 3),
]


def find_target_podcasts() -> list[dict]:
    """Find podcast sources matching our high-value list. Filters to valid http(s) feed URLs."""
    matches = []
    with storage.connect(read_only=True) as con:
        for substr, cluster, max_eps in HIGH_VALUE_TARGETS:
            rows = con.execute(
                "SELECT source_id, native_handle, display_name FROM sources "
                "WHERE platform='podcast' AND status='active' "
                "AND native_handle LIKE 'http%' "  # skip bad seed sources without valid URL
                "AND LOWER(display_name) LIKE ? LIMIT 3",
                [f"%{substr}%"],
            ).fetchall()
            for sid, feed_url, name in rows:
                matches.append({
                    "source_id": sid,
                    "feed_url": feed_url,
                    "display_name": name,
                    "cluster": cluster,
                    "max_eps": max_eps,
                    "match_term": substr,
                })
                break  # take only first match per term
    return matches


def fetch_recent_episode_audio_urls(feed_url: str, n: int = 5) -> list[dict]:
    """Fetch RSS feed and return up to n recent episodes with audio enclosure URLs."""
    try:
        with httpx.Client(timeout=30, follow_redirects=True) as client:
            r = client.get(feed_url, headers={"User-Agent": "ai-social-bot/0.1"})
            r.raise_for_status()
            content = r.content
    except Exception as e:
        print(f"  ✗ feed fetch err: {e}")
        return []
    parsed = feedparser.parse(content)
    out = []
    for entry in parsed.entries[:n]:
        # Look for audio enclosure
        audio_url = None
        for enc in entry.get("enclosures", []) or []:
            url = enc.get("url") or enc.get("href")
            ctype = (enc.get("type") or "").lower()
            if url and ("audio" in ctype or url.lower().endswith((".mp3", ".m4a", ".wav", ".ogg"))):
                audio_url = url
                break
        if not audio_url:
            # Try links
            for link in entry.get("links", []) or []:
                href = link.get("href") or ""
                if href.lower().endswith((".mp3", ".m4a", ".wav")):
                    audio_url = href
                    break
        if audio_url:
            out.append({
                "title": entry.get("title", ""),
                "audio_url": audio_url,
                "guid": entry.get("id") or entry.get("link") or audio_url,
                "published": entry.get("published_parsed"),
                "summary": (entry.get("summary") or "")[:500],
            })
    return out


def download_audio(url: str, dest: Path) -> bool:
    """Download audio to dest. Skip if already present."""
    if dest.exists() and dest.stat().st_size > 1024:
        return True
    try:
        with httpx.Client(timeout=120, follow_redirects=True) as client:
            with client.stream("GET", url, headers=HEADERS) as r:
                r.raise_for_status()
                with open(dest, "wb") as f:
                    for chunk in r.iter_bytes(chunk_size=65536):
                        f.write(chunk)
        return True
    except Exception as e:
        print(f"    ✗ download err: {e}")
        return False


_whisper_model = None


def get_whisper_model(model_size: str = "tiny", device: str = "cpu", compute_type: str = "int8"):
    """Lazy-load the faster-whisper model. tiny is fastest; small is decent quality."""
    global _whisper_model
    if _whisper_model is None:
        from faster_whisper import WhisperModel
        print(f"  loading whisper model={model_size} device={device} compute={compute_type}...")
        _whisper_model = WhisperModel(model_size, device=device, compute_type=compute_type)
    return _whisper_model


def transcribe(audio_path: Path, model_size: str = "tiny") -> tuple[str, dict]:
    """Transcribe audio file. Returns (text, metadata)."""
    model = get_whisper_model(model_size=model_size)
    t0 = time.time()
    segments, info = model.transcribe(str(audio_path), beam_size=1, vad_filter=True)
    text_parts = []
    for s in segments:
        text_parts.append(s.text.strip())
    text = " ".join(text_parts)
    duration_s = time.time() - t0
    return text, {
        "language": info.language,
        "audio_duration_s": info.duration,
        "transcribe_duration_s": round(duration_s, 1),
        "speed_x_realtime": round(info.duration / duration_s, 2) if duration_s > 0 else 0,
        "model_size": model_size,
    }


def persist_transcript(source_id: str, episode: dict, transcript: str, meta: dict):
    """Persist transcript as item — overwriting any existing show-notes-based item."""
    nid = str(episode.get("guid") or episode.get("audio_url"))
    pub_dt = None
    if episode.get("published"):
        try:
            from time import mktime
            pub_dt = datetime.fromtimestamp(mktime(episode["published"]), tz=timezone.utc)
        except Exception:
            pass
    item = NormalizedItem(
        item_id=NormalizedItem.make_id(source_id, nid),
        source_id=source_id,
        native_id=nid,
        item_type=ItemType.EPISODE_NOTE,
        title=episode.get("title"),
        body=transcript[:200000],  # cap at 200k chars per episode
        url=episode.get("audio_url", ""),
        published_at=pub_dt,
        metrics={
            "transcript_chars": len(transcript),
            "audio_duration_s": meta.get("audio_duration_s"),
            "transcribe_speed": meta.get("speed_x_realtime"),
            "language": meta.get("language"),
            "whisper_model": meta.get("model_size"),
        },
        provenance={
            "adapter": "podcast_whisper_local",
            "fetched_at": datetime.now(timezone.utc).isoformat(),
        },
    )
    row = item.to_db_row()
    cols = list(row.keys())
    placeholders = ", ".join(["?"] * len(cols))
    with storage.connect() as con:
        existing = con.execute(
            "SELECT 1 FROM items WHERE item_id = ?", [item.item_id]
        ).fetchone()
        if existing:
            con.execute(
                "UPDATE items SET body=?, metrics=?, provenance=?, captured_at=CURRENT_TIMESTAMP "
                "WHERE item_id=?",
                [row["body"], row["metrics"], row["provenance"], item.item_id],
            )
        else:
            con.execute(
                f"INSERT INTO items({', '.join(cols)}) VALUES ({placeholders})",
                [row[c] for c in cols],
            )
        con.commit()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="tiny",
                        choices=["tiny", "base", "small", "medium"])
    parser.add_argument("--max-episodes", type=int, default=2,
                        help="Max episodes per podcast")
    parser.add_argument("--max-podcasts", type=int, default=10)
    parser.add_argument("--list-targets", action="store_true")
    args = parser.parse_args()

    targets = find_target_podcasts()
    print(f"Matched {len(targets)} high-value podcasts:")
    for t in targets[:args.max_podcasts]:
        print(f"  - {t['display_name']}  (matches {t['match_term']!r})")
    if args.list_targets:
        return

    targets = targets[:args.max_podcasts]
    total_persisted = 0
    total_audio_s = 0.0
    total_wall_s = 0.0

    for t in targets:
        print(f"\n=== {t['display_name']} ===")
        episodes = fetch_recent_episode_audio_urls(t["feed_url"], n=args.max_episodes)
        if not episodes:
            print(f"  ✗ no audio enclosure URLs in feed")
            continue
        print(f"  found {len(episodes)} episodes with audio")
        for i, ep in enumerate(episodes, 1):
            print(f"  [{i}/{len(episodes)}] {ep['title'][:80]}")
            ext = Path(urlparse(ep["audio_url"]).path).suffix.lower() or ".mp3"
            if ext not in (".mp3", ".m4a", ".wav", ".ogg"):
                ext = ".mp3"
            audio_path = CACHE_DIR / f"{t['source_id']}_{i}{ext}"
            if not download_audio(ep["audio_url"], audio_path):
                continue
            size_mb = audio_path.stat().st_size / 1024 / 1024
            print(f"    downloaded {size_mb:.1f} MB", flush=True)
            t0 = time.time()
            try:
                text, meta = transcribe(audio_path, model_size=args.model)
            except Exception as e:
                print(f"    ✗ transcribe err: {e}")
                continue
            wall = time.time() - t0
            total_audio_s += meta.get("audio_duration_s", 0)
            total_wall_s += wall
            print(f"    transcribed {len(text):,} chars in {wall:.0f}s "
                  f"({meta.get('speed_x_realtime', 0):.1f}x realtime, lang={meta.get('language')})",
                  flush=True)
            persist_transcript(t["source_id"], ep, text, meta)
            total_persisted += 1
            # Clean up audio file to save disk
            try: audio_path.unlink()
            except Exception: pass

    print(f"\n=== DONE. {total_persisted} episodes transcribed.")
    print(f"  total audio duration: {total_audio_s/60:.0f} min")
    print(f"  total wall time:      {total_wall_s/60:.0f} min")
    if total_wall_s > 0:
        print(f"  avg speed:            {total_audio_s/total_wall_s:.1f}x realtime")
    print(f"  cost:                 $0  (local CPU)")


if __name__ == "__main__":
    main()
