"""
OpenAI Whisper API runner — paid transcription fallback for high-value
podcast episodes where free strategies failed.

Cost: $0.006/minute audio = $0.36/hour. We cap aggressively.

Pipeline:
  1. Find T1 podcast episodes that:
       - Were published in the last N days,
       - Have a body still smaller than SHOW_NOTES_THRESHOLD (4500 chars),
       - Don't already have a transcript-class adapter in provenance.
  2. For each, fetch the audio enclosure URL from RSS,
     download a chunk (cap at audio_minutes_max), and pipe through
     OpenAI Whisper API.
  3. Track total spend in a budget; stop when daily cap is hit.
  4. Persist transcript by overwriting body, preserving show-notes in metrics.

Default budget: $1.50/day. Audio per episode capped at 90 minutes.

Run:
  python -m world_context.discovery.podcast_whisper_api --tier T1 --max 8 --budget 1.5
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import feedparser
import httpx

from .. import config
from .podcast_transcript_harvest import (
    SHOW_NOTES_THRESHOLD,
    TRANSCRIPT_ADAPTERS,
    _connect_with_retry,
)


UA = "Mozilla/5.0 (compatible; ai-social-research/0.2; +podcast-whisper-api)"

CACHE_DIR = config.DATA_DIR / "audio_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# OpenAI Whisper-1 pricing (2025-onward stable): $0.006 / minute audio.
# https://platform.openai.com/docs/pricing
WHISPER_PRICE_PER_MIN = 0.006


def _eligible(*, tier: str, source_id: str | None,
                limit: int, lookback_days: int) -> list[tuple]:
    """Items needing a transcript that we'll consider for paid Whisper."""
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
        SELECT i.item_id, i.source_id, s.display_name, s.native_handle,
               i.title, i.url, i.native_id, i.published_at, i.metrics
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


def _audio_url_from_feed(feed_url: str, native_id: str,
                          ep_title: str | None) -> tuple[str | None, dict]:
    """Re-fetch the RSS feed and pull the audio enclosure URL for the episode."""
    try:
        with httpx.Client(timeout=20, follow_redirects=True) as cli:
            r = cli.get(feed_url, headers={"User-Agent": UA})
            d = feedparser.parse(r.content)
    except Exception:
        return None, {}

    for entry in d.entries:
        eid = entry.get("id") or entry.get("guid") or entry.get("link") or entry.get("title", "")
        match = (str(eid) == str(native_id) or
                  (ep_title and entry.get("title") and
                   ep_title.strip()[:120] == entry["title"].strip()[:120]))
        if not match:
            continue
        # Find audio enclosure
        for enc in entry.get("enclosures", []) or []:
            url = enc.get("url") or enc.get("href")
            ctype = (enc.get("type") or "").lower()
            if url and ("audio" in ctype or url.lower().endswith((".mp3", ".m4a", ".wav", ".ogg"))):
                duration_s = None
                dur = entry.get("itunes_duration")
                if dur:
                    try:
                        # Could be HH:MM:SS or MM:SS or seconds
                        parts = dur.split(":")
                        if len(parts) == 3:
                            h, m, s = parts
                            duration_s = int(h) * 3600 + int(m) * 60 + int(s)
                        elif len(parts) == 2:
                            m, s = parts
                            duration_s = int(m) * 60 + int(s)
                        else:
                            duration_s = int(dur)
                    except Exception:
                        duration_s = None
                return url, {
                    "duration_s": duration_s,
                    "ep_title": entry.get("title", ""),
                    "ep_pub": entry.get("published_parsed"),
                }
        for link in entry.get("links", []) or []:
            href = link.get("href") or ""
            if href.lower().endswith((".mp3", ".m4a", ".wav")):
                return href, {"ep_title": entry.get("title", "")}
    return None, {}


def _download_audio(url: str, dest: Path, max_bytes: int = 200 * 1024 * 1024) -> bool:
    """Download audio. max_bytes=200MB cap (≈ ~3hr MP3 @ 128kbps).
    Skip if file already cached.
    """
    if dest.exists() and dest.stat().st_size > 1024:
        return True
    try:
        with httpx.Client(timeout=300, follow_redirects=True) as cli:
            with cli.stream("GET", url, headers={"User-Agent": UA}) as r:
                r.raise_for_status()
                bytes_read = 0
                with open(dest, "wb") as f:
                    for chunk in r.iter_bytes(chunk_size=65536):
                        f.write(chunk)
                        bytes_read += len(chunk)
                        if bytes_read >= max_bytes:
                            break
        return True
    except Exception as e:
        print(f"    ✗ download err: {e}", flush=True)
        try: dest.unlink()
        except Exception: pass
        return False


def _ffprobe_duration_s(path: Path) -> float | None:
    """Get audio duration via ffprobe if available."""
    import subprocess
    try:
        out = subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=nokey=1:noprint_wrappers=1", str(path)],
            stderr=subprocess.DEVNULL, timeout=20,
        )
        return float(out.strip())
    except Exception:
        return None


WHISPER_MAX_FILE_BYTES = 25 * 1024 * 1024  # OpenAI hard limit


def _trim_audio(src: Path, dst: Path, max_seconds: int) -> bool:
    """Trim audio to first `max_seconds` using ffmpeg."""
    import subprocess
    try:
        subprocess.check_call(
            ["ffmpeg", "-y", "-i", str(src), "-t", str(max_seconds),
             "-c", "copy", str(dst)],
            stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL, timeout=120,
        )
        return dst.exists() and dst.stat().st_size > 1024
    except Exception:
        return False


def _compress_for_whisper(src: Path, dst: Path,
                            max_seconds: int | None = None) -> bool:
    """Re-encode to 16kHz mono 32kbps MP3 — standard Whisper input. Compressed
    output stays under OpenAI's 25MB cap for ~100 min of audio.
    """
    import subprocess
    cmd = ["ffmpeg", "-y", "-i", str(src),
           "-ac", "1", "-ar", "16000", "-b:a", "32k", "-vn"]
    if max_seconds:
        cmd += ["-t", str(int(max_seconds))]
    cmd += [str(dst)]
    try:
        subprocess.check_call(cmd, stderr=subprocess.DEVNULL,
                              stdout=subprocess.DEVNULL, timeout=300)
        return dst.exists() and dst.stat().st_size > 1024
    except Exception:
        return False


def _whisper_transcribe(audio_path: Path, openai_key: str) -> tuple[str | None, dict]:
    """Send audio to OpenAI Whisper API. Returns (text, meta)."""
    if not openai_key:
        return None, {"error": "no openai_key"}
    try:
        from openai import OpenAI
        client = OpenAI(api_key=openai_key)
        t0 = time.time()
        with open(audio_path, "rb") as f:
            tr = client.audio.transcriptions.create(
                model="whisper-1",
                file=f,
                response_format="text",
            )
        elapsed = time.time() - t0
        text = tr if isinstance(tr, str) else getattr(tr, "text", str(tr))
        return text, {
            "model": "whisper-1",
            "elapsed_s": round(elapsed, 1),
        }
    except Exception as e:
        return None, {"error": f"{type(e).__name__}: {e}"}


def transcribe_one(item: dict, openai_key: str, max_minutes: int) -> dict:
    """Transcribe one episode. Returns dict with status + text/meta."""
    sid = item["source_id"]
    iid = item["item_id"]
    feed_url = item["feed_url"]
    title = item["title"] or ""
    native_id = item["native_id"]

    audio_url, info = _audio_url_from_feed(feed_url, native_id, title)
    if not audio_url:
        return {"item_id": iid, "ok": False, "reason": "no_audio_url"}

    cache = CACHE_DIR / f"{sid}_{iid[:16]}{Path(urlparse(audio_url).path).suffix or '.mp3'}"
    if not _download_audio(audio_url, cache):
        return {"item_id": iid, "ok": False, "reason": "download_failed"}

    duration = info.get("duration_s") or _ffprobe_duration_s(cache)
    audio_path = cache
    trimmed = False
    compressed_path = cache.with_suffix(".w.mp3")
    # Always compress (16kHz mono 32kbps) to fit Whisper's 25MB cap.
    # Cap at max_minutes when known/very long.
    target_seconds = None
    if duration and duration > max_minutes * 60:
        target_seconds = max_minutes * 60
        trimmed = True
    if _compress_for_whisper(cache, compressed_path, target_seconds):
        audio_path = compressed_path
        # Sanity: if still too big, trim harder
        if compressed_path.stat().st_size > WHISPER_MAX_FILE_BYTES and not trimmed:
            harder_path = cache.with_suffix(".w2.mp3")
            if _compress_for_whisper(cache, harder_path, max_minutes * 60):
                audio_path = harder_path
                trimmed = True

    text, meta = _whisper_transcribe(audio_path, openai_key)
    # Cleanup audio (don't keep big files)
    try: cache.unlink()
    except Exception: pass
    if audio_path != cache:
        try: audio_path.unlink()
        except Exception: pass

    if not text:
        return {"item_id": iid, "ok": False, "reason": meta.get("error", "transcribe_failed")}

    minutes = (duration or max_minutes * 60) / 60
    if trimmed:
        minutes = max_minutes
    cost = round(minutes * WHISPER_PRICE_PER_MIN, 4)

    return {
        "item_id": iid,
        "source_id": sid,
        "ok": True,
        "text": text,
        "duration_s": duration,
        "minutes_billed": round(minutes, 1),
        "cost_usd": cost,
        "trimmed": trimmed,
        "title": title,
    }


def run(*, tier: str | None = None, source_id: str | None = None,
         max_episodes: int = 8, budget_usd: float = 1.50,
         max_minutes_per_ep: int = 90, lookback_days: int = 2,
         dry_run: bool = False) -> dict:
    config.load_env()
    cfg = config.settings()
    openai_key = cfg.openai_api_key
    if not openai_key:
        return {"error": "OPENAI_API_KEY not configured"}

    rows = _eligible(tier=tier, source_id=source_id,
                      limit=max_episodes * 5, lookback_days=lookback_days)
    if not rows:
        return {"eligible": 0, "transcribed": 0, "spent": 0.0}

    print(f"  candidates: {len(rows)}", flush=True)

    # Build work queue: cap to max_episodes, prefer one per podcast
    by_src: dict[str, list] = {}
    for r in rows:
        by_src.setdefault(r[1], []).append(r)
    queue: list[dict] = []
    while by_src and len(queue) < max_episodes * 3:
        for sid in list(by_src.keys()):
            if not by_src[sid]:
                del by_src[sid]
                continue
            r = by_src[sid].pop(0)
            queue.append({
                "item_id": r[0],
                "source_id": r[1],
                "display_name": r[2],
                "feed_url": r[3],
                "title": r[4],
                "url": r[5],
                "native_id": r[6],
                "published_at": r[7],
            })
            if len(queue) >= max_episodes * 3:
                break

    spent = 0.0
    persisted = 0
    transcripts: list[dict] = []

    # Parallelize Whisper calls in batches. Each batch reserves enough
    # budget for its worst-case spend (max_minutes × concurrency) before
    # firing — keeps spend predictable. Network + ffmpeg compress + Whisper
    # API are all per-episode independent, so concurrency=4 cuts wall by
    # ~3-4× without affecting cost.
    from concurrent.futures import ThreadPoolExecutor, as_completed
    CONCURRENCY = 4
    projected_per_ep = max_minutes_per_ep * WHISPER_PRICE_PER_MIN

    queue_iter = iter(queue)
    while True:
        if persisted >= max_episodes:
            break
        # Pre-budget check for the worst-case batch.
        worst_case_batch = projected_per_ep * CONCURRENCY
        if spent + worst_case_batch > budget_usd and spent + projected_per_ep > budget_usd:
            print(f"  budget exhausted (${spent:.2f} >= ${budget_usd:.2f})", flush=True)
            break
        # Build the next batch, respecting per-call budget.
        batch = []
        while len(batch) < CONCURRENCY and len(batch) + persisted < max_episodes:
            try:
                ep = next(queue_iter)
            except StopIteration:
                break
            if spent + projected_per_ep * (len(batch) + 1) > budget_usd:
                print(f"  skip {ep['display_name'][:30]}: would exceed budget", flush=True)
                continue
            batch.append(ep)
        if not batch:
            break

        for ep in batch:
            print(f"  → {ep['display_name'][:30]:<30}: {ep['title'][:60]}", flush=True)
        if dry_run:
            persisted += len(batch)
            spent += projected_per_ep * len(batch)
            continue

        with ThreadPoolExecutor(max_workers=len(batch)) as ex:
            futures = {ex.submit(transcribe_one, ep, openai_key, max_minutes_per_ep): ep
                       for ep in batch}
            for fut in as_completed(futures):
                ep = futures[fut]
                try:
                    result = fut.result()
                except Exception as e:
                    print(f"    ✗ {ep['display_name'][:30]}: {e!r}", flush=True)
                    continue
                if not result.get("ok"):
                    print(f"    ✗ {ep['display_name'][:30]}: {result.get('reason')}", flush=True)
                    continue
                spent += result["cost_usd"]
                persisted += 1
                transcripts.append(result)
                print(f"    ✓ {ep['display_name'][:30]}: "
                      f"{len(result['text']):,} chars, {result['minutes_billed']}min, "
                      f"${result['cost_usd']:.3f} (running ${spent:.2f})", flush=True)

    if not dry_run and transcripts:
        con = _connect_with_retry(read_only=False)
        try:
            for r in transcripts:
                row = con.execute(
                    "SELECT body, metrics, provenance FROM items WHERE item_id=?",
                    [r["item_id"]],
                ).fetchone()
                if not row:
                    continue
                old_body, old_metrics_json, old_prov_json = row
                try: old_metrics = json.loads(old_metrics_json) if old_metrics_json else {}
                except Exception: old_metrics = {}
                try: old_prov = json.loads(old_prov_json) if old_prov_json else {}
                except Exception: old_prov = {}
                old_metrics["transcript_chars"] = len(r["text"])
                old_metrics["body_was_show_notes"] = True
                old_metrics["show_notes"] = (old_body or "")[:1500]
                old_metrics["audio_duration_s"] = r["duration_s"]
                old_metrics["whisper_minutes_billed"] = r["minutes_billed"]
                old_metrics["whisper_cost_usd"] = r["cost_usd"]
                old_metrics["whisper_trimmed"] = r["trimmed"]
                old_prov["adapter"] = "podcast_whisper_api"
                old_prov["model"] = "whisper-1"
                old_prov["transcript_fetched_at"] = datetime.now(timezone.utc).isoformat()
                con.execute(
                    "UPDATE items SET body=?, metrics=?, provenance=?, captured_at=CURRENT_TIMESTAMP "
                    "WHERE item_id=?",
                    [r["text"][:200000], json.dumps(old_metrics), json.dumps(old_prov), r["item_id"]],
                )
            con.commit()
        finally:
            try: con.close()
            except Exception: pass

    return {
        "eligible": len(rows),
        "transcribed": persisted,
        "spent_usd": round(spent, 3),
        "budget_usd": budget_usd,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default=None,
                    help="(deprecated) Optionally restrict to one tier; "
                         "default is no tier filter.")
    ap.add_argument("--source-id", default=None)
    ap.add_argument("--max", type=int, default=8)
    ap.add_argument("--budget", type=float, default=1.50)
    ap.add_argument("--max-minutes-per-ep", type=int, default=90)
    ap.add_argument("--lookback-days", type=int, default=2,
                    help="Match stream-build's 48h freshness window. Episodes "
                         "older than that never reach a persona stream.")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    out = run(
        tier=args.tier, source_id=args.source_id,
        max_episodes=args.max, budget_usd=args.budget,
        max_minutes_per_ep=args.max_minutes_per_ep,
        lookback_days=args.lookback_days, dry_run=args.dry_run,
    )
    print()
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
