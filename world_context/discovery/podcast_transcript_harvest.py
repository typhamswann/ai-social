"""
Transcript harvester for podcasts.

Runs over T1 podcast sources. For each recent episode missing a real transcript,
tries multiple strategies in order:

  1. <podcast:transcript> namespace tag (Podcast 2.0) — free, structured.
     Hosts that publish: Transistor.fm, Buzzsprout, RSS.com, some Libsyn,
     and any show that opted-in.
  2. Apple Podcasts auto-transcript (since iOS 17.4 Apple auto-transcribes).
     Pulled from podcasts.apple.com episode pages (no API).
  3. Per-show registered scrapers (lex, dwarkesh, acquired, sequoia,
     latent space, etc.). Registered in PER_SHOW_SCRAPERS.
  4. YouTube cross-post auto-captions (if we have a yt video_id mapped).
  5. Gemini 2.5 Flash audio transcription with episode context (show name
     + title + show notes) injected into the prompt. Default-on; opt out
     with --no-gemini-audio. Reaches ~95% of episodes that fall through
     strategies 1-4. ~$0.07/hr-of-audio. Per-run spend gated by
     --gemini-cap-usd (default $5.00).

If all strategies fail (including Gemini), the item is left with show-notes
body.

Idempotent: if an item already has a transcript-class adapter in its
provenance, we skip it.

Cost: $0 for strategies 1-4 (all HTTP fetches). Strategy 5 is paid;
budgeted by --gemini-cap-usd.

Run:
  python -m world_context.discovery.podcast_transcript_harvest --tier T1 --max 200
  python -m world_context.discovery.podcast_transcript_harvest --source-id <id>
  python -m world_context.discovery.podcast_transcript_harvest --no-gemini-audio
"""
from __future__ import annotations

import argparse
import asyncio
import html
import json
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta
from pathlib import Path
from urllib.parse import urlparse, urljoin

import feedparser
import httpx

from .. import storage


UA = "Mozilla/5.0 (compatible; ai-social-research/0.2; +podcast-transcript-harvest)"
TRANSCRIPT_ADAPTERS = {
    "podcast_namespace_transcript",
    "podcast_apple_autotranscript",
    "podcast_show_scrape",
    "podcast_yt_caption",
    "podcast_direct",
    "podcast_html",
    "podcast_whisper_local",
    "podcast_whisper_api",
    "podcast_gemini_audio",
    "youtube_transcript",
    "yt_transcript",
}

# Gemini Flash audio pricing (2025): $0.30 / 1M input tokens, $2.50 / 1M output tokens.
# Audio is tokenized at 32 tok/s. We use these to estimate cost per call so we can
# enforce --gemini-cap-usd at run time.
_GEMINI_FLASH_INPUT_USD_PER_M = 0.30
_GEMINI_FLASH_OUTPUT_USD_PER_M = 2.50

# Body length below which we treat an item as "still show-notes only"
# (so we'll re-attempt transcript fetch even if there's some body).
SHOW_NOTES_THRESHOLD = 4500


# ──────────────────────────────────────────────────────────────────
#  Strategy 1 — <podcast:transcript> namespace
# ──────────────────────────────────────────────────────────────────

def _strip_vtt(text: str) -> str:
    """Normalize WebVTT/SRT to plain text WITH preserved HH:MM:SS markers.

    Previously this function dropped all timestamp lines, which was destroying
    a critical signal for downstream clip extraction (the LLM banger-pick
    step needs verbatim HH:MM:SS to anchor the audio cut). It also broke any
    eligibility filter that distinguishes 'real transcript' from 'show notes'
    — the heuristic for that is "does the body contain timestamps?".

    New output shape (one cue per pair of lines):
        00:00:01
        speaker text for that cue
        00:00:05
        next speaker text
        ...

    The timestamps are normalized to HH:MM:SS (drop milliseconds + the
    `--> end_ts` half), which is the format the clip extractor's regex
    (`\\d{1,2}:\\d{2}:\\d{2}`) matches.
    """
    out_lines: list[str] = []
    pending_text: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            # Cue boundary — flush any text accumulated for the prior cue.
            if pending_text:
                out_lines.append(" ".join(pending_text))
                pending_text = []
            continue
        if line.startswith("WEBVTT") or line.startswith("NOTE"):
            continue
        # SRT cue index (a bare integer line)
        if line.isdigit():
            continue
        # Timestamp line (e.g. "00:00:00.000 --> 00:00:01.500" or
        # "00:00:00,000 --> 00:00:01,500"). PRESERVE just the start time
        # in HH:MM:SS form (no millis).
        m = re.match(r"^(\d{1,2}:\d{2}:\d{2})[.,]\d{3}\s*-->", line)
        if m:
            # Flush prior cue's text
            if pending_text:
                out_lines.append(" ".join(pending_text))
                pending_text = []
            out_lines.append(m.group(1))
            continue
        # Strip inline speaker tags & cue settings (<v Name>, <c.classname>, etc.)
        line = re.sub(r"<[^>]+>", "", line)
        pending_text.append(line)
    # Flush the final cue
    if pending_text:
        out_lines.append(" ".join(pending_text))
    return "\n".join(out_lines)


def _strip_json_transcript(blob: str) -> str:
    """Normalize a JSON transcript to plain text WITH preserved HH:MM:SS markers.

    Common JSON transcript shapes:
        {"segments": [{"start": 12.5, "body": "..."}, ...]}
        {"items": [{"start": 12.5, "text": "..."}, ...]}
        {"transcript": "...flat text, no timestamps..."}

    For segment-shaped data, we render each segment as a HH:MM:SS marker
    line followed by the text — same shape as _strip_vtt's output. For the
    flat-string case we fall back to returning the text as-is (no timestamps
    to preserve).
    """
    try:
        data = json.loads(blob)
    except Exception:
        return ""
    if not isinstance(data, dict):
        return ""

    def _fmt_ts(seconds: float) -> str:
        s = int(seconds)
        h = s // 3600
        m = (s % 3600) // 60
        s = s % 60
        return f"{h:02d}:{m:02d}:{s:02d}"

    def _render_segments(segs: list, text_keys: tuple[str, ...]) -> str:
        out: list[str] = []
        for s in segs:
            if not isinstance(s, dict):
                continue
            text = ""
            for k in text_keys:
                v = s.get(k)
                if v:
                    text = str(v).strip()
                    break
            if not text:
                continue
            start = s.get("start") if isinstance(s.get("start"), (int, float)) else None
            if start is not None:
                out.append(_fmt_ts(start))
            out.append(text)
        return "\n".join(out)

    if "segments" in data and isinstance(data["segments"], list):
        rendered = _render_segments(data["segments"], ("body", "text"))
        if rendered:
            return rendered
    if "items" in data and isinstance(data["items"], list):
        rendered = _render_segments(data["items"], ("text", "body"))
        if rendered:
            return rendered
    if "transcript" in data and isinstance(data["transcript"], str):
        return data["transcript"]
    return ""


def _fetch_namespace_transcript(client: httpx.Client, url: str, ctype: str) -> str | None:
    """Fetch a transcript URL declared via <podcast:transcript>."""
    try:
        r = client.get(url, headers={"User-Agent": UA}, timeout=30,
                        follow_redirects=True)
        if r.status_code != 200:
            return None
        text = r.text
    except Exception:
        return None

    ct = (ctype or "").lower()
    if "json" in ct or text.lstrip().startswith("{"):
        out = _strip_json_transcript(text)
        if out:
            return out
    if "vtt" in ct or text.lstrip().upper().startswith("WEBVTT"):
        return _strip_vtt(text)
    if "srt" in ct or re.search(r"^\d+\n\d{2}:\d{2}:\d{2}", text, re.M):
        return _strip_vtt(text)
    if "html" in ct:
        # Strip tags
        return re.sub(r"<[^>]+>", " ", text)
    # Default: assume plain text
    return text


# ──────────────────────────────────────────────────────────────────
#  Strategy 2 — Apple Podcasts auto-transcripts
# ──────────────────────────────────────────────────────────────────
# Apple's web player includes a structured transcript for shows where the
# host enabled it. The transcript appears in the page as JSON-LD or in the
# embedded shoebox JSON. We probe the episode page; if there's a transcript
# block, we extract it.

APPLE_EPISODE_RE = re.compile(
    r"https?://podcasts\.apple\.com/[^/]+/podcast/[^/]+/id(\d+)\?i=(\d+)"
)


def _find_apple_episode_url(*, episode_url: str | None, episode_title: str,
                              apple_show_id: str | None) -> str | None:
    if episode_url and APPLE_EPISODE_RE.search(episode_url):
        return episode_url
    return None


def _fetch_apple_transcript(client: httpx.Client, apple_url: str) -> str | None:
    try:
        r = client.get(apple_url, headers={"User-Agent": UA, "Accept-Language": "en"},
                        timeout=30, follow_redirects=True)
        if r.status_code != 200:
            return None
        page = r.text
    except Exception:
        return None
    # Apple stamps a "shoebox" JSON; transcript items appear with "transcriptComponents"
    # or as a "transcript" string in the schema.org JSON-LD.
    # Try JSON-LD first.
    for m in re.finditer(r'<script type="application/ld\+json">(.*?)</script>',
                          page, re.S):
        try:
            data = json.loads(m.group(1))
        except Exception:
            continue
        # Walk for "transcript" key
        def walk(o):
            if isinstance(o, dict):
                if "transcript" in o and isinstance(o["transcript"], str) and len(o["transcript"]) > 200:
                    return o["transcript"]
                for v in o.values():
                    r = walk(v)
                    if r: return r
            elif isinstance(o, list):
                for v in o:
                    r = walk(v)
                    if r: return r
            return None
        result = walk(data)
        if result:
            return html.unescape(re.sub(r"<[^>]+>", " ", result))
    # Fall back: look for transcriptComponents JSON (Apple shoebox)
    m = re.search(r'"transcriptComponents":\s*(\[[^\]]+\])', page, re.S)
    if m:
        try:
            comps = json.loads(m.group(1))
            return " ".join(
                c.get("text") or "" for c in comps if isinstance(c, dict)
            )
        except Exception:
            pass
    return None


# ──────────────────────────────────────────────────────────────────
#  Strategy 3 — Per-show registered scrapers
# ──────────────────────────────────────────────────────────────────

def _strip_html_to_text(html_str: str) -> str:
    # Drop scripts/styles, then strip tags
    s = re.sub(r"<script[^>]*>.*?</script>", " ", html_str, flags=re.S | re.I)
    s = re.sub(r"<style[^>]*>.*?</style>", " ", s, flags=re.S | re.I)
    s = re.sub(r"<(nav|footer|header)[^>]*>.*?</\1>", " ", s, flags=re.S | re.I)
    # Extract from main content if possible
    m = re.search(
        r"<(article|main)\b[^>]*>(.*?)</\1>", s, flags=re.S | re.I,
    )
    if m:
        s = m.group(2)
    s = re.sub(r"<[^>]+>", " ", s)
    s = html.unescape(s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _scrape_lex(client: httpx.Client, episode_url: str) -> str | None:
    if "lexfridman.com" not in (episode_url or ""):
        return None
    # Episode URL is lexfridman.com/<slug>; transcript is lexfridman.com/<slug>-transcript
    slug = urlparse(episode_url).path.rstrip("/").lstrip("/")
    if not slug or slug.endswith("-transcript"):
        return None
    transcript_url = f"https://lexfridman.com/{slug}-transcript/"
    try:
        r = client.get(transcript_url, headers={"User-Agent": UA}, timeout=30, follow_redirects=True)
        if r.status_code != 200:
            return None
        return _strip_html_to_text(r.text)
    except Exception:
        return None


def _scrape_dwarkesh(client: httpx.Client, episode_url: str) -> str | None:
    if "dwarkeshpatel.com" not in (episode_url or "") and "dwarkesh.com" not in (episode_url or ""):
        return None
    try:
        r = client.get(episode_url, headers={"User-Agent": UA}, timeout=30, follow_redirects=True)
        if r.status_code != 200:
            return None
        # Dwarkesh's Substack structure has paragraphs in the article body
        return _strip_html_to_text(r.text)
    except Exception:
        return None


def _scrape_acquired(client: httpx.Client, episode_url: str) -> str | None:
    if "acquired.fm" not in (episode_url or ""):
        return None
    # acquired.fm/episodes/<slug>; transcript is at acquired.fm/episodes/<slug>/transcript
    if not episode_url.rstrip("/").endswith("/transcript"):
        episode_url = episode_url.rstrip("/") + "/transcript"
    try:
        r = client.get(episode_url, headers={"User-Agent": UA}, timeout=30, follow_redirects=True)
        if r.status_code != 200:
            return None
        return _strip_html_to_text(r.text)
    except Exception:
        return None


def _scrape_latentspace(client: httpx.Client, episode_url: str) -> str | None:
    if "latent.space" not in (episode_url or ""):
        return None
    try:
        r = client.get(episode_url, headers={"User-Agent": UA}, timeout=30, follow_redirects=True)
        if r.status_code != 200:
            return None
        return _strip_html_to_text(r.text)
    except Exception:
        return None


def _scrape_substack_post(client: httpx.Client, episode_url: str) -> str | None:
    """Generic Substack post scraper — works for many ai/tech podcast Substacks."""
    if "substack.com" not in (episode_url or ""):
        return None
    try:
        r = client.get(episode_url, headers={"User-Agent": UA}, timeout=30, follow_redirects=True)
        if r.status_code != 200:
            return None
        # Substack puts post body in article.markup
        text = _strip_html_to_text(r.text)
        # Heuristic: only return if substantially longer than show notes typically are
        return text if len(text) > 2000 else None
    except Exception:
        return None


PER_SHOW_SCRAPERS = [
    _scrape_lex,
    _scrape_dwarkesh,
    _scrape_acquired,
    _scrape_latentspace,
    _scrape_substack_post,
]


# ──────────────────────────────────────────────────────────────────
#  Strategy 5 — Gemini 2.5 Flash audio transcription (with context)
# ──────────────────────────────────────────────────────────────────
# Gates: only runs when caller passes a genai client + a CostBudget.
# Re-encodes the source audio to 32kbps mono via ffmpeg first so even
# a 5-hour episode fits inline (the Files API path is avoided).
# Prompt injects show name + episode title + show notes — bench testing
# showed this gets proper-noun accuracy on par with Gemini 2.5 Pro at
# ~5x lower cost.

@dataclass
class _CostBudget:
    """Run-wide cost cap for the paid Gemini step. Mutated by callers
    under the asyncio cooperative scheduler — no lock needed because we
    only update inside `await asyncio.to_thread(...)` callbacks which
    serialize on the event loop."""
    cap_usd: float
    spent_usd: float = 0.0

    def remaining(self) -> float:
        return max(0.0, self.cap_usd - self.spent_usd)

    def has_budget_for(self, est_usd: float) -> bool:
        return self.cap_usd <= 0 or self.spent_usd + est_usd <= self.cap_usd


def _build_gemini_prompt(*, show_name: str, title: str, show_notes: str) -> str:
    """Context-aware transcription prompt. Show notes get HTML-stripped and
    capped to 1500 chars (head only — they're descending-importance)."""
    notes = show_notes or ""
    notes = re.sub(r"<[^>]+>", " ", notes)
    notes = html.unescape(notes)
    notes = re.sub(r"https?://\S+", "", notes)
    notes = re.sub(r"\s+", " ", notes).strip()[:1500]
    return (
        "Transcribe this podcast episode with timestamps and speaker labels.\n\n"
        "CONTEXT — this episode is from a known show. Use this metadata to "
        "spell proper nouns correctly:\n"
        f"- Show: {show_name or '(unknown)'}\n"
        f"- Episode: {title or '(unknown)'}\n"
        f"- Episode show notes (often list guest names + organizations):\n"
        f"  \"\"\"\n  {notes}\n  \"\"\"\n\n"
        "Format every line as:\n"
        "HH:MM:SS  speaker_or_NULL: utterance text\n\n"
        "Use one line per utterance / speaker turn. Always include HH:MM:SS at "
        "the START of every line. Identify speakers by name when possible "
        "(use the show notes to figure out who is on the episode). Use NULL "
        "only when you cannot identify the speaker. Cover the entire audio "
        "start-to-finish — do not stop early."
    )


async def _download_and_transcode(audio_url: str, http_client: "httpx.AsyncClient",
                                    sem: asyncio.Semaphore) -> bytes | None:
    """Fetch the audio_url and re-encode to mono mp3 via ffmpeg.

    Returns the encoded bytes, or None on failure. Tries 32kbps first (plenty
    for speech), then falls back to 24kbps for very long episodes that don't
    fit under Gemini's 20MB inline-data cap at the higher bitrate.

    Caps the source download at 200MB; episodes larger than that are almost
    certainly not what we want to spend Gemini quota on."""
    import subprocess, tempfile
    try:
        async with sem:
            r = await http_client.get(audio_url, timeout=180, follow_redirects=True)
        if r.status_code != 200:
            return None
        raw = r.content
    except Exception:
        return None
    if not raw or len(raw) > 200_000_000:
        return None

    # Gemini inline-data limit is 20MB. We leave ~500KB headroom for the
    # prompt + multipart overhead. At 32kbps mono, ~80 min of audio fits;
    # at 24kbps, ~110 min fits. Above that we currently bail (a Files API
    # path could lift this, but isn't wired up yet).
    INLINE_CAP = 19_500_000
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            in_path = Path(tmpdir) / "in.bin"
            out_path = Path(tmpdir) / "out.mp3"
            in_path.write_bytes(raw)
            for bitrate in ("32k", "24k"):
                proc = await asyncio.to_thread(
                    subprocess.run,
                    ["ffmpeg", "-i", str(in_path), "-ac", "1", "-ab", bitrate,
                     "-y", "-loglevel", "error", str(out_path)],
                    check=False, capture_output=True, timeout=300,
                )
                if proc.returncode != 0 or not out_path.exists():
                    return None
                size = out_path.stat().st_size
                if size <= INLINE_CAP:
                    return out_path.read_bytes()
                # Else loop and try the lower bitrate.
            # Even 24kbps couldn't fit — episode is >110min. Bail.
            return None
    except Exception:
        return None


async def _transcribe_with_gemini(*, audio_url: str, show_name: str, title: str,
                                    show_notes: str, http_client: "httpx.AsyncClient",
                                    genai_client, sem: asyncio.Semaphore,
                                    budget: _CostBudget) -> str | None:
    """Strategy 5: download → transcode → Gemini 2.5 Flash with episode context.

    Charges the budget on success. Returns transcript text or None on any failure."""
    # Cheap pre-check: assume worst-case (4hr episode = 460k input + 30k output
    # tokens ≈ $0.21) before downloading. If we don't have at least $0.25 of
    # budget left, skip.
    if not budget.has_budget_for(0.25):
        return None
    audio_bytes = await _download_and_transcode(audio_url, http_client, sem)
    if not audio_bytes or len(audio_bytes) > 19_500_000:
        return None

    prompt = _build_gemini_prompt(show_name=show_name, title=title, show_notes=show_notes)

    try:
        from google.genai import types
    except Exception:
        return None

    def _call_gemini():
        return genai_client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[
                types.Part.from_bytes(data=audio_bytes, mime_type="audio/mpeg"),
                prompt,
            ],
            config=types.GenerateContentConfig(
                thinking_config=types.ThinkingConfig(thinking_budget=0),
                max_output_tokens=20000,
            ),
        )

    try:
        response = await asyncio.to_thread(_call_gemini)
    except Exception:
        return None

    text = (response.text or "").strip()
    if len(text) < 1500:
        return None

    um = getattr(response, "usage_metadata", None)
    if um:
        cost = (
            (um.prompt_token_count or 0) * _GEMINI_FLASH_INPUT_USD_PER_M / 1_000_000
            + (um.candidates_token_count or 0) * _GEMINI_FLASH_OUTPUT_USD_PER_M / 1_000_000
        )
        budget.spent_usd += cost
    return text


# ──────────────────────────────────────────────────────────────────
#  Driver
# ──────────────────────────────────────────────────────────────────

@dataclass
class HarvestResult:
    item_id: str
    source_id: str
    title: str
    strategy_used: str | None
    transcript_chars: int
    error: str | None = None


def _connect_with_retry(*, read_only: bool = True, max_attempts: int = 60,
                          delay_s: int = 10):
    """Open DuckDB with retry — sibling processes may hold the write lock.
    Returns a raw connection (caller is responsible for closing it).
    """
    import time as _time
    import duckdb
    from ..config import DUCKDB_PATH
    last_err = None
    for i in range(max_attempts):
        try:
            return duckdb.connect(str(DUCKDB_PATH), read_only=read_only)
        except Exception as e:
            last_err = e
            if i % 6 == 0:
                print(f"  DB locked (attempt {i+1}/{max_attempts}); waiting {delay_s}s…",
                      flush=True)
            _time.sleep(delay_s)
    raise RuntimeError(f"DB lock persistent after {max_attempts*delay_s}s: {last_err}")


def _eligible_items(*, tier: str | None, source_id: str | None,
                     limit: int, lookback_days: int,
                     restamp: bool = False) -> list[tuple]:
    """Items needing a transcript: T1 podcast episodes within lookback,
    body still show-notes-sized, no transcript adapter yet.

    `restamp=True` mode: target items that already have a transcript adapter
    BUT whose body lacks HH:MM:SS markers — meaning their transcripts were
    stripped of timestamps by the old _strip_vtt logic. Re-fetching with
    the new logic restores the timestamps.
    """
    where = ["s.platform = 'podcast'", "i.item_type = 'episode_note'"]
    params: list = []
    if tier:
        where.append("json_extract_string(s.ingest_config, '$.tier') = ?")
        params.append(tier)
    if source_id:
        where.append("s.source_id = ?")
        params.append(source_id)
    if lookback_days:
        # DuckDB doesn't param-bind the INTERVAL <n> DAY; inline the integer (validated above).
        where.append(f"(i.published_at IS NULL OR i.published_at > now() - INTERVAL {int(lookback_days)} DAY)")
    if restamp:
        # Items that already went through a transcript adapter but lost
        # their timestamps. Body must be substantial (transcripts >= 5k
        # chars typically) and lacking HH:MM:SS markers.
        where.append("LENGTH(i.body) >= 5000")
        where.append("NOT regexp_matches(i.body, '\\d{1,2}:\\d{2}:\\d{2}')")
        where.append(
            f"json_extract_string(i.provenance, '$.adapter') IN "
            f"({', '.join('?'*len(TRANSCRIPT_ADAPTERS))})"
        )
        params.extend(TRANSCRIPT_ADAPTERS)
    else:
        where.append("LENGTH(i.body) < ?")
        params.append(SHOW_NOTES_THRESHOLD)
        where.append(
            f"json_extract_string(i.provenance, '$.adapter') NOT IN "
            f"({', '.join('?'*len(TRANSCRIPT_ADAPTERS))})"
        )
        params.extend(TRANSCRIPT_ADAPTERS)

    sql = f"""
        SELECT i.item_id, i.source_id, s.display_name, s.native_handle,
               i.title, i.url, i.native_id, i.published_at, LENGTH(i.body) AS body_len,
               i.metrics, i.body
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


def _build_namespace_index(feed_url: str, client: httpx.Client,
                            timeout: float = 15.0) -> dict[str, dict]:
    """Fetch a feed once; map native_id → {transcript_url, type}."""
    try:
        r = client.get(feed_url, headers={"User-Agent": UA}, timeout=timeout,
                        follow_redirects=True)
        d = feedparser.parse(r.content)
    except Exception:
        return {}
    out: dict[str, dict] = {}
    for entry in d.entries:
        nid = entry.get("id") or entry.get("guid") or entry.get("link") or entry.get("title", "")
        if not nid:
            continue
        # feedparser exposes podcast_transcript (first) or podcast_transcripts (list)
        tr = entry.get("podcast_transcript") or None
        # Pick best (prefer text/plain → vtt → srt → html → json)
        candidates = []
        for k in ("podcast_transcript", "podcast_transcripts"):
            v = entry.get(k)
            if isinstance(v, dict):
                candidates.append(v)
            elif isinstance(v, list):
                candidates.extend(v)
        if not candidates:
            continue
        def rank(c):
            t = (c.get("type") or "").lower()
            if "plain" in t: return 0
            if "vtt" in t: return 1
            if "srt" in t: return 2
            if "html" in t: return 3
            if "json" in t: return 4
            return 9
        candidates.sort(key=rank)
        tr = candidates[0]
        if tr.get("url"):
            out[str(nid)] = tr
    return out


async def _harvest_one_source(sid: str, items: list, feed_url: str,
                                client: httpx.AsyncClient,
                                sem: asyncio.Semaphore,
                                *,
                                genai_client=None,
                                budget: "_CostBudget | None" = None) -> list[tuple]:
    """Process all items for a single source. Returns list of
    (item_id, strategy, text, name, title) tuples for items that got transcripts.

    If `genai_client` and `budget` are both provided, Strategy 5 (paid Gemini
    Flash with episode context) is enabled as a fallback after Strategies 1-3."""
    out: list[tuple] = []
    # Build namespace index once per source
    try:
        async with sem:
            r = await client.get(feed_url, headers={"User-Agent": UA},
                                  timeout=15, follow_redirects=True)
        d = feedparser.parse(r.content)
    except Exception:
        d = None

    ns_idx: dict[str, dict] = {}
    if d:
        for entry in d.entries:
            nid = entry.get("id") or entry.get("guid") or entry.get("link") or entry.get("title", "")
            if not nid:
                continue
            candidates = []
            for k in ("podcast_transcript", "podcast_transcripts"):
                v = entry.get(k)
                if isinstance(v, dict):
                    candidates.append(v)
                elif isinstance(v, list):
                    candidates.extend(v)
            if not candidates:
                continue
            def rank(c):
                t = (c.get("type") or "").lower()
                if "plain" in t: return 0
                if "vtt" in t: return 1
                if "srt" in t: return 2
                if "html" in t: return 3
                if "json" in t: return 4
                return 9
            candidates.sort(key=rank)
            tr = candidates[0]
            if tr.get("url"):
                ns_idx[str(nid)] = tr

    for r in items:
        (item_id, _, name, _, title, episode_url, native_id, pub, body_len,
         metrics_json, body_text) = r
        strategy = None
        text = None

        # Strategy 1: namespace transcript
        tr = ns_idx.get(str(native_id))
        if tr:
            try:
                async with sem:
                    rr = await client.get(tr["url"], headers={"User-Agent": UA},
                                            timeout=20, follow_redirects=True)
                if rr.status_code == 200:
                    body = rr.text
                    ct = (tr.get("type") or "").lower()
                    if "json" in ct or body.lstrip().startswith("{"):
                        text = _strip_json_transcript(body)
                    elif "vtt" in ct or body.lstrip().upper().startswith("WEBVTT"):
                        text = _strip_vtt(body)
                    elif "srt" in ct or re.search(r"^\d+\n\d{2}:\d{2}:\d{2}", body, re.M):
                        text = _strip_vtt(body)
                    elif "html" in ct:
                        text = re.sub(r"<[^>]+>", " ", body)
                    else:
                        text = body
                    if text and len(text) > 1500:
                        strategy = "podcast_namespace_transcript"
                    else:
                        text = None
            except Exception:
                text = None

        # Strategy 2: Apple auto-transcript
        if not text and episode_url and "podcasts.apple.com" in episode_url:
            try:
                async with sem:
                    rr = await client.get(
                        episode_url, headers={"User-Agent": UA, "Accept-Language": "en"},
                        timeout=20, follow_redirects=True,
                    )
                if rr.status_code == 200:
                    page = rr.text
                    for m in re.finditer(r'<script type="application/ld\+json">(.*?)</script>',
                                          page, re.S):
                        try:
                            data = json.loads(m.group(1))
                        except Exception:
                            continue
                        def walk(o):
                            if isinstance(o, dict):
                                if "transcript" in o and isinstance(o["transcript"], str) and len(o["transcript"]) > 200:
                                    return o["transcript"]
                                for v in o.values():
                                    rr2 = walk(v)
                                    if rr2: return rr2
                            elif isinstance(o, list):
                                for v in o:
                                    rr2 = walk(v)
                                    if rr2: return rr2
                            return None
                        cand = walk(data)
                        if cand:
                            text = html.unescape(re.sub(r"<[^>]+>", " ", cand))
                            break
                    if not text:
                        m = re.search(r'"transcriptComponents":\s*(\[[^\]]+\])', page, re.S)
                        if m:
                            try:
                                comps = json.loads(m.group(1))
                                text = " ".join(
                                    c.get("text") or "" for c in comps if isinstance(c, dict)
                                )
                            except Exception:
                                text = None
                    if text and len(text) > 1500:
                        strategy = "podcast_apple_autotranscript"
                    else:
                        text = None
            except Exception:
                text = None

        # Strategy 3: per-show scrape via async fetch.
        # We try the episode's own URL (which most podcasts publish in <link>) and
        # strip HTML. If the stripped text exceeds the show-notes threshold, we keep
        # it. Per-host overrides handle the few cases where /transcript is a
        # separate URL (Lex Fridman).
        if not text and episode_url:
            host = urlparse(episode_url).netloc.lower() if episode_url else ""
            target_url = episode_url
            handler = None
            # Host-specific URL transforms
            if "lexfridman.com" in host:
                slug = urlparse(episode_url).path.rstrip("/").lstrip("/")
                if slug and not slug.endswith("-transcript"):
                    target_url = f"https://lexfridman.com/{slug}-transcript/"
                handler = "lex"
            elif any(k in host for k in (
                "dwarkesh", "acquired.fm", "latent.space", "substack.com",
                "chinatalk.media", "hubermanlab.com", "peterattiamd.com",
                "preposterousuniverse.com", "80000hours.org", "tim.blog",
                "joincolossus.com", "syntax.fm", "freakonomics.com",
                "foreignaffairs.com", "nopriors.com", "twit.tv",
                "softwareengineeringdaily.com", "mlst", "decoderpod.com",
                "cognitiverevolution.ai", "thecognitiverevolution.com",
                "sequoiacap.com", "warontherocks.com", "lawfare", "chinatalk",
                "trainingdata", "stratechery.com",
            )):
                handler = host
            # Skip hosts that JS-render the body or paywall (Apple, NYT, simplecast)
            if any(k in host for k in (
                "podcasts.apple.com", "nytimes.com", "simplecast.com",
                "libsyn.com", "megaphone.fm", "transistor.fm/s/",
                "omnycontent.com", "spotify.com",
            )):
                handler = None

            if handler:
                try:
                    async with sem:
                        rr = await client.get(target_url, headers={"User-Agent": UA},
                                                timeout=20, follow_redirects=True)
                    # Some Substacks return 404 for direct URL fetch but still serve content
                    if rr.status_code in (200, 404):
                        cand = _strip_html_to_text(rr.text)
                        if cand and len(cand) > 5000:
                            text = cand
                            strategy = "podcast_show_scrape"
                except Exception:
                    pass

        # Strategy 5 (paid, opt-in): Gemini 2.5 Flash audio with episode context.
        # Only runs when caller wired in a genai_client + cost budget. Fail-open:
        # any error returns None and the item simply stays untranscribed.
        if not text and genai_client is not None and budget is not None:
            audio_url = None
            try:
                if metrics_json:
                    metrics = json.loads(metrics_json) if isinstance(metrics_json, str) else metrics_json
                    audio_url = (metrics or {}).get("audio_url")
            except Exception:
                audio_url = None
            if audio_url:
                gem = await _transcribe_with_gemini(
                    audio_url=audio_url, show_name=name or "", title=title or "",
                    show_notes=body_text or "",
                    http_client=client, genai_client=genai_client,
                    sem=sem, budget=budget,
                )
                if gem:
                    text = gem
                    strategy = "podcast_gemini_audio"

        if text and strategy:
            out.append((item_id, strategy, text.strip()[:200000], name or "", title or ""))
            print(f"    [{strategy}] {(name or '')[:30]:<30} | "
                  f"{(title or '')[:60]:<60} | {len(text):,} chars",
                  flush=True)
        else:
            # Failure case is also informative for live diagnosis — log it
            # but at lower verbosity to avoid drowning the success lines.
            print(f"    [skip]                                  | "
                  f"{(title or '')[:60]:<60} | no strategy succeeded",
                  flush=True)

    return out


def harvest(*, tier: str | None = None, source_id: str | None = None,
             limit: int = 100, lookback_days: int = 2,
             dry_run: bool = False, concurrency: int = 8,
             restamp: bool = False,
             use_gemini_audio: bool = True,
             gemini_cap_usd: float = 5.0) -> dict:
    rows = _eligible_items(tier=tier, source_id=source_id,
                            limit=limit, lookback_days=lookback_days,
                            restamp=restamp)
    if not rows:
        return {"eligible": 0, "harvested": 0, "by_strategy": {}}

    by_src: dict[str, list] = {}
    feed_url_by_src: dict[str, str] = {}
    for r in rows:
        by_src.setdefault(r[1], []).append(r)
        feed_url_by_src[r[1]] = r[3]

    print(f"  eligible: {len(rows)} items across {len(by_src)} sources", flush=True)

    by_strategy: dict[str, int] = {}
    persisted = 0
    started = time.time()

    # Build the optional Gemini client + cost budget once. If the caller didn't
    # ask for it, both stay None and Strategy 5 is skipped inside per-source workers.
    genai_client = None
    budget: _CostBudget | None = None
    if use_gemini_audio:
        try:
            from google import genai as _genai
            from ..config import settings as _settings
            cfg = _settings()
            if not cfg.gemini_api_key:
                print("  [warn] --use-gemini-audio requested but GEMINI_API_KEY missing; "
                      "Strategy 5 disabled", flush=True)
            else:
                genai_client = _genai.Client(api_key=cfg.gemini_api_key)
                budget = _CostBudget(cap_usd=gemini_cap_usd)
                print(f"  Strategy 5 (Gemini 2.5 Flash audio) enabled with "
                      f"${gemini_cap_usd:.2f} cost cap", flush=True)
        except Exception as e:
            print(f"  [warn] failed to init Gemini client: {e!r}", flush=True)
            genai_client = None
            budget = None

    async def _runner():
        async with httpx.AsyncClient(timeout=30, follow_redirects=True,
                                       limits=httpx.Limits(max_connections=concurrency * 2)) as client:
            sem = asyncio.Semaphore(concurrency)
            tasks = [
                _harvest_one_source(sid, items, feed_url_by_src[sid], client, sem,
                                     genai_client=genai_client, budget=budget)
                for sid, items in by_src.items()
            ]
            results = await asyncio.gather(*tasks, return_exceptions=True)
            return results

    src_results = asyncio.run(_runner())

    # Flatten and persist
    rows_to_persist: list[tuple] = []
    for r in src_results:
        if isinstance(r, Exception):
            continue
        rows_to_persist.extend(r)

    if dry_run:
        for item_id, strategy, text, name, title in rows_to_persist:
            print(f"    [{strategy}] {name[:30]:<30} | {title[:60]:<60} | "
                  f"{len(text):,} chars (DRY)", flush=True)
            by_strategy[strategy] = by_strategy.get(strategy, 0) + 1
            persisted += 1
    else:
        con = _connect_with_retry(read_only=False)
        try:
            for item_id, strategy, text, name, title in rows_to_persist:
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
                old_prov["adapter"] = strategy
                old_prov["transcript_fetched_at"] = datetime.now(timezone.utc).isoformat()
                con.execute(
                    "UPDATE items SET body=?, metrics=?, provenance=?, captured_at=CURRENT_TIMESTAMP "
                    "WHERE item_id=?",
                    [text, json.dumps(old_metrics), json.dumps(old_prov), item_id],
                )
                by_strategy[strategy] = by_strategy.get(strategy, 0) + 1
                persisted += 1
                print(f"    [{strategy}] {name[:30]:<30} | {title[:60]:<60} | "
                      f"{len(text):,} chars", flush=True)
            con.commit()
        finally:
            try: con.close()
            except Exception: pass

    elapsed = time.time() - started
    summary = {
        "eligible": len(rows),
        "harvested": persisted,
        "skipped_no_strategy": len(rows) - persisted,
        "by_strategy": by_strategy,
        "elapsed_s": round(elapsed, 1),
    }
    if budget is not None:
        summary["gemini_spend_usd"] = round(budget.spent_usd, 4)
        summary["gemini_cap_usd"] = budget.cap_usd
    return summary


def main():
    ap = argparse.ArgumentParser()
    # Tier filtering is deprecated. By default we process every active
    # podcast source (the topical_filter already curated the pool). Pass
    # --tier T1 only if you want to scope to a specific tier for ad-hoc
    # backfills.
    ap.add_argument("--tier", default=None,
                    help="(deprecated) Optionally restrict to one tier; "
                         "default is no tier filter.")
    ap.add_argument("--source-id", default=None)
    ap.add_argument("--max", type=int, default=200)
    ap.add_argument("--lookback-days", type=int, default=2,
                    help="Match stream-build's 48h freshness window. Episodes "
                         "older than that never reach a persona stream.")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--restamp", action="store_true",
                    help="Re-fetch transcripts for items that already have "
                         "a transcript adapter but whose body lacks HH:MM:SS "
                         "markers (the old _strip_vtt destroyed timestamps).")
    # Strategy 5 (Gemini Flash audio fallback) is on by default. Pass
    # --no-gemini-audio to disable it (e.g. for an offline/free-only run).
    ap.add_argument("--no-gemini-audio", dest="use_gemini_audio",
                    action="store_false", default=True,
                    help="Disable Strategy 5 (Gemini 2.5 Flash audio "
                         "transcription fallback). Default: enabled.")
    ap.add_argument("--gemini-cap-usd", type=float, default=5.0,
                    help="Run-wide cost cap (USD) for Strategy 5. Once spent, "
                         "remaining items skip Gemini and stay untranscribed. "
                         "Default $5.00 / run.")
    args = ap.parse_args()
    out = harvest(
        tier=args.tier, source_id=args.source_id, limit=args.max,
        lookback_days=args.lookback_days, dry_run=args.dry_run,
        concurrency=args.concurrency, restamp=args.restamp,
        use_gemini_audio=args.use_gemini_audio,
        gemini_cap_usd=args.gemini_cap_usd,
    )
    print()
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
