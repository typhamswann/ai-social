"""Podcast clip extractor — renders ONE of an episode's already-extracted
insights as a 30-50s audio-with-graphic clip.

Architecture: clips are the rendered layer of the same content insights
operate on. The insights extractor (`podcast_insights_v2.py`) runs first
and emits N insight items per episode, each with a verbatim
`metrics.source_quote` from the transcript. This module then:

  1. Reads those insights for the episode.
  2. LLM pick: chooses the single most clippable insight (by claim sharpness
     and source_quote richness), or PASSes.
  3. Locates the chosen source_quote in the timestamped transcript via
     string match → derives start_ts.
  4. Audio cut: ffmpeg pulls just that ~40s window from the audio enclosure.
  5. Word-level transcription: faster-whisper (small.en) on the trimmed clip.
  6. Render: cover-art + animated waveform + word-by-word karaoke captions
     overlaid in a 1280x720 MP4.
  7. Persist a derivative item with parent_item_id = episode_id (so
     stream-build's parent-suppression keeps working) AND
     metrics.derived_from_insight_id = <insight_id> (so stream-build can
     de-duplicate the underlying insight when the clip surfaces).
     metrics.clip_full_context carries the chosen insight's full bundled body
     so the friction prompt sees rich context, not the 200-char clip body.

Why the refactor: the old design called an LLM against the full transcript
to pick a "banger" — duplicating extraction work the insights layer already
did. Picking among the existing insights is ~1-2k input tokens vs ~60-120k,
and guarantees the clip is always the rendered version of a known insight
(so de-dup is well-defined).

Stream selector (world_context/streams/build.py) suppresses the parent
episode when at least one extracted-clip OR extracted-insight child exists,
caps total derived items per parent at MAX_DERIVED_PER_PARENT, and
suppresses the insight a clip is derived from.

Usage:
  python -m world_context.discovery.podcast_clip_extractor --limit 20
  python -m world_context.discovery.podcast_clip_extractor --item-id <id>
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = ROOT / "data" / "media" / "clips"
OUT_DIR.mkdir(parents=True, exist_ok=True)
YT_WORD_CACHE_DIR = ROOT / "data" / "media" / "yt_word_cache"
YT_WORD_CACHE_DIR.mkdir(parents=True, exist_ok=True)
# Episode-level Whisper-word cache for on-demand audio renders. Once an
# episode has been Whispered (full or partial), every subsequent insight
# clipped from the same episode is near-free. Critical for the lazy-render
# architecture: the first request pays the slow path; the rest are cheap.
AUDIO_WORD_CACHE_DIR = ROOT / "data" / "media" / "audio_word_cache"
AUDIO_WORD_CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Inter font discovery shares the lookup helper in clip_themes.
from .clip_themes import INTER_BLACK, INTER_BOLD  # noqa: E402

W, H = 1280, 720

# Theme registry for visual variety. Audio clips and video clips each have
# multiple looks; the picker hashes (episode_id, insight_id) so a given
# clip's theme is stable across re-renders, but different insights from the
# same episode end up with different themes.
from . import clip_themes as _ct  # noqa: E402
from .clip_themes import (  # noqa: E402
    AudioTheme, VideoTheme, pick_audio_theme, pick_video_theme,
    render_caption_pngs as _theme_render_caption_pngs,
    AUDIO_THEMES, VIDEO_THEMES,
    caption_for_audio, waveform_for_audio,
)
from .podcast_cover import (  # noqa: E402
    Palette, DEFAULT_PALETTE, palette_for_episode,
)


# ── Insight pick (the new picker) ──────────────────────────────────────────────

PICK_AMONG_INSIGHTS_PROMPT = """You are picking ONE of this episode's already-extracted insights to render as a 30-50 second video clip for tech-Twitter.

Episode: {title}
Show: {show_name}

Each insight below has:
  - a CLAIM (the takeaway already extracted from the episode)
  - a SOURCE_QUOTE (verbatim transcript words backing the claim)

Pick the index of the SINGLE BEST insight to clip. Criteria:
  1. The CLAIM is sharp, surprising, contrarian, or grounded in concrete numbers/dates — not vague or generic.
  2. The SOURCE_QUOTE is rich enough to stand alone as a 30-50s audio cut (≥60 words preferred).
  3. The SOURCE_QUOTE is verbatim spoken content — not a host monologue stitched from disparate moments.
  4. Together they hook a cold listener in the first sentence.

If NO insight meets these bars, PASS.

Return JSON ONLY:
  PASS case: {{"pass": true, "why": "<one short sentence>"}}
  PICK case: {{"index": <0-based int>, "hook_text": "<single quotable sentence from the chosen source_quote>", "why_it_works": "<one short sentence>"}}

INSIGHTS:
{insights_block}
"""


def _build_insights_block(insights: list[dict]) -> str:
    """Render the candidate insights as numbered blocks for the picker prompt."""
    parts = []
    for idx, ins in enumerate(insights):
        claim = (ins.get("claim") or "").strip()
        quote = (ins.get("source_quote") or "").strip()
        kind = (ins.get("kind") or "").strip()
        parts.append(
            f"[{idx}] kind={kind or '?'}\n"
            f"  CLAIM: {claim[:400]}\n"
            f"  SOURCE_QUOTE: {quote[:1000]}"
        )
    return "\n\n".join(parts)


def _llm_pick_among_insights(insights: list[dict], title: str, show_name: str) -> dict:
    """Ask the LLM to pick the most clippable insight from the candidate set.

    Returns:
      {"pass": True, "why": "..."}                                      — no good candidate
      {"index": int, "hook_text": str, "why_it_works": str}             — picked one
    """
    from .. import config
    config.load_env()
    cfg = config.settings()

    if not insights:
        return {"pass": True, "why": "no insights to pick from"}

    prompt = PICK_AMONG_INSIGHTS_PROMPT.format(
        title=title or "(unknown)",
        show_name=show_name or "(unknown show)",
        insights_block=_build_insights_block(insights),
    )

    # Gemini Flash → DeepSeek fallback (same providers as before).
    if cfg.gemini_api_key:
        result = _gemini_call_with_retry(cfg.gemini_api_key, prompt)
        if result is not None:
            return result
    if cfg.deepseek_api_key:
        result = _deepseek_call(cfg.deepseek_api_key, prompt)
        if result is not None:
            return result
    return {"pass": True, "why": "all LLM providers failed"}


def _gemini_call_with_retry(api_key: str, prompt: str,
                              model: str = "gemini-2.5-flash",
                              max_attempts: int = 3) -> dict | None:
    """Gemini call with retry on 429/5xx. Returns None on persistent failure
    so the caller can fall back to DeepSeek. Returns a parsed dict on success
    OR a {"pass": True, "why": ...} dict on a clean LLM PASS.
    """
    import httpx, time as _time
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.4,
            "responseMimeType": "application/json",
            "maxOutputTokens": 800,
            # Force no-thinking mode — avoids thinking-budget exhaustion at
            # 120k input tokens that was producing empty responses.
            "thinkingConfig": {"thinkingBudget": 0},
        },
    }
    url = (f"https://generativelanguage.googleapis.com/v1beta/models/"
           f"{model}:generateContent?key={api_key}")
    for attempt in range(max_attempts):
        try:
            r = httpx.post(url, json=payload, timeout=90)
            if r.status_code == 200:
                data = r.json()
                cands = data.get("candidates", [])
                if not cands:
                    # Empty candidates list — usually safety filter on Pro,
                    # or finish_reason=SAFETY. Bail to fallback rather than retry.
                    return None
                # Check finish_reason — SAFETY/RECITATION mean Gemini won't return content
                fr = cands[0].get("finishReason", "")
                if fr in ("SAFETY", "RECITATION", "BLOCKLIST"):
                    return None
                parts = cands[0].get("content", {}).get("parts", [])
                if not parts:
                    # Empty parts — could be MAX_TOKENS, retry once with smaller prompt
                    if attempt < max_attempts - 1 and len(prompt) > 60000:
                        payload["contents"][0]["parts"][0]["text"] = prompt[:60000]
                        continue
                    return None
                text = parts[0].get("text", "").strip()
                if not text:
                    return None
                return json.loads(_strip_codefence(text))
            if r.status_code == 429 or 500 <= r.status_code < 600:
                _time.sleep(2 ** attempt + 1)
                continue
            # 4xx other than 429 — permanent error, bail
            return None
        except (httpx.TimeoutException, httpx.NetworkError) as e:
            if attempt == max_attempts - 1:
                return None
            _time.sleep(2 ** attempt)
        except json.JSONDecodeError:
            # Bad JSON from Gemini — try DeepSeek
            return None
    return None


def _deepseek_call(api_key: str, prompt: str,
                    model: str = "deepseek-chat",
                    max_attempts: int = 3) -> dict | None:
    """DeepSeek Chat fallback. OpenAI-compatible API. Same interface as Gemini call."""
    import httpx, time as _time
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 1000,
        "temperature": 0.4,
        "response_format": {"type": "json_object"},
    }
    headers = {"Authorization": f"Bearer {api_key}",
               "Content-Type": "application/json"}
    for attempt in range(max_attempts):
        try:
            r = httpx.post("https://api.deepseek.com/v1/chat/completions",
                            json=payload, headers=headers, timeout=120)
            if r.status_code == 200:
                data = r.json()
                text = data["choices"][0]["message"]["content"]
                if not text:
                    return None
                return json.loads(_strip_codefence(text))
            if r.status_code == 429 or 500 <= r.status_code < 600:
                _time.sleep(2 ** attempt + 1)
                continue
            return None
        except (httpx.TimeoutException, httpx.NetworkError):
            if attempt == max_attempts - 1:
                return None
            _time.sleep(2 ** attempt)
        except (json.JSONDecodeError, KeyError, IndexError):
            return None
    return None


def _strip_codefence(text: str) -> str:
    """Strip ```json\n...\n``` markdown wrappers some models emit."""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```", 2)[1].lstrip("json").lstrip("JSON").strip()
        if text.endswith("```"):
            text = text[:-3].strip()
    return text


# ── Clip attribution (speaker + host + guest names) ───────────────────────────
#
# A clip-share post on real Twitter almost always names the speaker (host or
# guest) — that's how the audience knows who they're hearing. The friction
# prompt only gets clean attribution if we extract it here at clip-time and
# persist it on the derivative item's metrics.
#
# Inputs the model has to work with:
#   - episode_title  (e.g. "Ep 181. Corrupted: ...with Andrew Lownie")
#   - show_name      (e.g. "Disorder")
#   - clip_full_context  (the chosen insight's bundled body — TITLE/SUMMARY/CLAIM)
#   - hook_text      (the verbatim quote chosen for the clip)
#
# Output (JSON), all fields nullable so the friction layer can degrade
# gracefully when an episode doesn't surface a name:
#   {
#     "named_speaker": "Mayor Brandon Scott" | null,
#     "speaker_role":  "guest" | "host" | "unknown",
#     "host_names":    ["Tracy Alloway", "Joe Weisenthal"],
#     "guest_names":   ["Mayor Brandon Scott"],
#     "show_clean_name": "Odd Lots"
#   }
#
# Hard rule the prompt enforces (and the parser re-checks): every name must
# appear VERBATIM in episode_title or clip_full_context. If neither side
# mentions a name, return [] / null. We don't tolerate hallucinated speakers.
ATTRIBUTION_PROMPT = """You are extracting attribution metadata from a podcast clip.

The output will be attached to a video clip on tech-Twitter. Posts that share
podcast clips on Twitter almost always NAME the speaker. We need to know:
  - WHO is speaking the QUOTE below (the named human, not "host" / "guest")
  - the HOST(S) of the show and any GUEST(S) named in this episode
  - a clean form of the SHOW name suitable for natural prose

Show: {show_name}
Episode title: {episode_title}

Insight context (already extracted from the episode):
{insight_body}

The QUOTE that will play in the clip:
"{hook_text}"

HARD RULES — read carefully:
  1. EVERY name you return MUST appear VERBATIM somewhere in the episode_title
     or insight context above. If a name is not present in those texts, do NOT
     emit it. Better to return null than a guess.
  2. If you cannot tell whether the QUOTE was spoken by a host or a guest,
     return speaker_role="unknown" and named_speaker=null.
  3. host_names and guest_names are LISTS — empty list is fine if not stated.
  4. show_clean_name should be the show's own brand name without taglines or
     trailing "podcast" qualifiers (e.g. "Odd Lots", "Lex Fridman Podcast" →
     "Lex Fridman Podcast", "The Disorder Podcast" → "Disorder"). Match the
     show_name input if you can't improve it.
  5. Do NOT invent Twitter @-handles or usernames. We are NOT asking for those.

Return JSON ONLY, in this exact shape:
{{
  "named_speaker": "<full name as written, or null>",
  "speaker_role": "host" | "guest" | "unknown",
  "host_names": [...],
  "guest_names": [...],
  "show_clean_name": "<string>"
}}
"""


def _extract_clip_attribution(*, show_name: str, episode_title: str,
                                insight_body: str, hook_text: str) -> dict:
    """Run the attribution extraction. Returns a dict with at least the
    fields documented above; all fields fall back to safe defaults on any
    LLM failure or rule violation. Caller persists the dict directly to
    metrics — the friction layer reads the same shape."""
    from .. import config
    config.load_env()
    cfg = config.settings()

    safe_default = {
        "named_speaker": None,
        "speaker_role": "unknown",
        "host_names": [],
        "guest_names": [],
        "show_clean_name": show_name or "",
    }

    prompt = ATTRIBUTION_PROMPT.format(
        show_name=show_name or "(unknown)",
        episode_title=(episode_title or "")[:240],
        insight_body=(insight_body or "")[:2000],
        hook_text=(hook_text or "")[:500],
    )

    raw = None
    if cfg.deepseek_api_key:
        raw = _deepseek_call(cfg.deepseek_api_key, prompt)
    if raw is None and cfg.gemini_api_key:
        raw = _gemini_call_with_retry(cfg.gemini_api_key, prompt)
    if not isinstance(raw, dict):
        return safe_default

    # Sanity-check each name actually appears in the source texts. We
    # concatenate the haystacks (case-insensitive) and check substring
    # presence — this catches "Joe Rogan" being invented when the episode
    # only mentioned "Lex Fridman".
    haystack = ((episode_title or "") + "\n" + (insight_body or "")).lower()

    def _verify_name(name) -> str | None:
        if not isinstance(name, str): return None
        n = name.strip()
        if not n: return None
        # Allow last-name-only matching so "Mayor Brandon Scott" passes when
        # the body says "Mayor Scott". Take the longest token (likely surname).
        toks = [t for t in n.replace(",", " ").split() if len(t) >= 3]
        if not toks: return None
        if n.lower() in haystack:
            return n
        # accept if the surname (longest token) is present
        toks_sorted = sorted(toks, key=len, reverse=True)
        for t in toks_sorted[:2]:
            if t.lower() in haystack:
                return n
        return None

    speaker = _verify_name(raw.get("named_speaker"))
    role = raw.get("speaker_role") if raw.get("speaker_role") in ("host", "guest", "unknown") else "unknown"
    if speaker is None:
        role = "unknown"
    hosts = [n for n in (_verify_name(x) for x in (raw.get("host_names") or [])) if n]
    guests = [n for n in (_verify_name(x) for x in (raw.get("guest_names") or [])) if n]
    # de-dup while preserving order
    def _dedup(seq):
        seen = set(); out = []
        for x in seq:
            if x.lower() not in seen:
                seen.add(x.lower()); out.append(x)
        return out
    show_clean = (raw.get("show_clean_name") or show_name or "").strip()[:80]

    return {
        "named_speaker": speaker,
        "speaker_role": role,
        "host_names": _dedup(hosts)[:4],
        "guest_names": _dedup(guests)[:4],
        "show_clean_name": show_clean,
    }


# ── Time helpers ───────────────────────────────────────────────────────────────

def _ts_to_sec(s: str) -> float:
    """Parse a timestamp string into seconds.

    Accepts both HH:MM:SS and MM:SS forms — the LLM sometimes returns MM:SS
    for short clips, and the eligibility filter accepts both shapes too.
    """
    parts = s.strip().split(":")
    if len(parts) == 3:
        h, m, sec = parts
        return int(h) * 3600 + int(m) * 60 + float(sec)
    if len(parts) == 2:
        m, sec = parts
        return int(m) * 60 + float(sec)
    raise ValueError(f"unparseable timestamp: {s!r}")


def _has_timestamps(transcript: str) -> bool:
    """True if the transcript has any HH:MM:SS or MM:SS markers we can map.

    Both shapes are valid timestamp anchors for the locator. VTT-derived
    transcripts (`podcast_namespace_transcript`) use HH:MM:SS on lone lines;
    Gemini-derived transcripts (`podcast_gemini_audio`) use MM:SS or
    HH:MM:SS inline at the start of each speaker-turn line."""
    return bool(re.search(r"\b\d{1,2}:\d{2}(?::\d{2})?\b", transcript))


# ── Quote → timestamp locator ─────────────────────────────────────────────────

_TS_RE = re.compile(r"(\d{1,2}):(\d{2}):(\d{2,3})")
# MM:SS or HH:MM:SS at the very start of a line, optionally followed by a
# speaker label ("NULL:" / "Mark Filippino:") then the utterance text. This
# is the shape Gemini Flash audio transcription emits.
#
# The third group is 2-3 digits to accommodate both:
#   - HH:MM:SS (e.g. "01:23:45")
#   - MM:SS:CS — 2-digit centiseconds (e.g. "10:25:47")
#   - MM:SS:ms — 3-digit milliseconds (e.g. "10:25:471", emitted by some
#     Gemini Flash transcripts, esp. shows where speakers shift quickly)
_INLINE_TS_RE = re.compile(
    r"^\s*(\d{1,2}):(\d{2})(?::(\d{2,3}))?\s+(.*)$"
)
# A line that consists ONLY of a timestamp (possibly with whitespace).
# This is the VTT-derived shape from the namespace-transcript adapter.
_LONE_TS_RE = re.compile(r"^\s*(\d{1,2}):(\d{2})(?::(\d{2,3}))?\s*$")


def _detect_three_part_format(transcript: str) -> str:
    """Return "HH:MM:SS" or "MM:SS:CS" for 3-part timestamps in this transcript.

    Gemini-Flash audio transcription emits MM:SS:CS (centiseconds) for the
    Diet TBPN / Raging Moderates / many other shorter shows — looks like
    HH:MM:SS but the third component is centiseconds, not seconds. The
    tell: a 3-part timestamp whose third component is ≥60 is impossible as
    standard seconds, so the format must be MM:SS:CS.

    If we never see a 3-part timestamp with third ≥60, default to HH:MM:SS
    (the historical shape from VTT-derived transcripts and the current
    audio-namespace adapter).
    """
    for m in re.finditer(r"\b(\d{1,2}):(\d{2}):(\d{2,3})\b", transcript or ""):
        c_str = m.group(3)
        c = int(c_str)
        # 3-digit always means ms-shape; 2-digit ≥60 means CS (impossible as seconds)
        if len(c_str) == 3 or c >= 60:
            return "MM:SS:CS"
    return "HH:MM:SS"


def _three_part_to_sec(a: str, b: str, c: str, fmt: str) -> float:
    if fmt == "MM:SS:CS":
        # `c` may be centiseconds (2 digits, 0-99) OR milliseconds (3 digits,
        # 0-999). Treat as a fractional-second decimal — both readings agree
        # to within ~0.1s and the downstream audio renderer searches a wide
        # window around this hint anyway.
        return int(a) * 60 + int(b) + float(f"0.{c}")
    return int(a) * 3600 + int(b) * 60 + int(c)


def _parse_timestamped_blocks(transcript: str) -> list[tuple[float, str]]:
    """Return a list of (start_sec, text) blocks parsed from any of the
    transcript shapes we ingest. Handles both:

      A) VTT-shape (free transcripts via podcast_namespace_transcript):
            00:00:01
            Welcome to the show.
            00:00:08
            Today we're discussing X.

      B) Inline-shape (Gemini-derived via podcast_gemini_audio):
            00:00  NULL: Welcome to the show.
            00:08  Marc Filippino: Today we're discussing X.

    Both MM:SS and HH:MM:SS accepted. The 3-part shape is auto-detected as
    HH:MM:SS or MM:SS:CS based on whether any seconds value ≥60 appears."""
    if not transcript:
        return []

    fmt3 = _detect_three_part_format(transcript)

    # Detect inline vs VTT from the first ~20 non-empty lines.
    sample = [ln for ln in transcript.splitlines()[:30] if ln.strip()][:20]
    if not sample:
        return []
    inline_hits = sum(1 for ln in sample if _INLINE_TS_RE.match(ln) and not _LONE_TS_RE.match(ln))
    is_inline = (inline_hits / len(sample)) >= 0.5

    blocks: list[tuple[float, str]] = []

    if is_inline:
        for line in transcript.splitlines():
            m = _INLINE_TS_RE.match(line)
            if not m:
                continue
            a, b, c, rest = m.groups()
            if c is not None:
                ts = _three_part_to_sec(a, b, c, fmt3)
            else:
                ts = int(a) * 60 + int(b)
            # Strip leading "Speaker:" or "NULL:"
            text = re.sub(r"^[A-Z][A-Za-z .'’\-]{0,40}:\s*", "", rest.strip())
            text = re.sub(r"^NULL:\s*", "", text)
            if text:
                blocks.append((float(ts), text))
        return blocks

    # VTT shape
    current_ts: float | None = None
    current_text: list[str] = []
    for line in transcript.splitlines():
        line = line.strip()
        if not line:
            continue
        m = _LONE_TS_RE.match(line)
        if m:
            if current_ts is not None and current_text:
                blocks.append((current_ts, " ".join(current_text)))
            a, b, c = m.groups()
            if c is not None:
                current_ts = _three_part_to_sec(a, b, c, fmt3)
            else:
                current_ts = float(int(a) * 60 + int(b))
            current_text = []
        else:
            current_text.append(line)
    if current_ts is not None and current_text:
        blocks.append((current_ts, " ".join(current_text)))
    return blocks


def _normalize_for_match(s: str) -> str:
    """Normalize text for fuzzy quote-matching.

    - lowercase
    - drop all non-alphanumeric characters (eats punctuation, smart quotes, em-dashes)
    - collapse whitespace
    Preserves position-mapping intent — we use this to find an *anchor*
    location in the transcript, not for exact matching.
    """
    s = s.lower()
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _locate_quote_in_transcript(transcript: str, quote: str) -> tuple[float, float] | None:
    """Find the time range of a verbatim source_quote inside the timestamped
    transcript. Returns (start_sec, end_sec) or None if not located.

    Critical detail: transcript timestamps mark speaker-turn boundaries, not
    char-level offsets. A speaker monologuing for 60+ seconds gets ONE
    timestamp at the start of that turn. So we can't just return the block
    start — the quote may be 30+ seconds INTO the block. Instead we
    interpolate within the block using the quote's character offset
    relative to the block's character length.

    Strategy:
      1. Split transcript into (timestamp, text) blocks.
      2. Build a flat normalized concatenation with offset → block-index map.
      3. Find the normalized quote substring; map back to (block_idx, char_in_block).
      4. block_dur_sec = next block's ts - this block's ts (or word-rate
         estimate for the last block).
      5. start_sec = block_start_sec + (char_in_block / block_chars) * block_dur_sec.
      6. end_sec = start_sec + clamp(quote_words / 2.5, 25, 55).

    The interpolated start_sec is then refined further by the rendering step
    (faster-whisper word-boundary trim after audio download).
    """
    if not transcript or not quote:
        return None

    # Parse VTT or inline-shape transcript into (start_sec, text) blocks.
    blocks = _parse_timestamped_blocks(transcript)
    if not blocks:
        return None

    # Build normalized concatenation + offset→block-index map.
    parts: list[str] = []
    block_starts: list[int] = []  # char offset in `flat` where block i starts
    for _, text in blocks:
        block_starts.append(sum(len(p) + 1 for p in parts))  # +1 for joining space
        parts.append(_normalize_for_match(text))
    flat = " ".join(parts)
    if not flat:
        return None

    # Try the full normalized quote first; fall back to a long prefix if the
    # full quote doesn't match (transcripts often have minor edits / VTT
    # cleanup vs the LLM-extracted quote).
    #
    # Match strategy (2026-05-07 — was exact-substring only, too brittle):
    #   1. Exact substring on full + progressively shorter prefixes (fast path).
    #   2. Fuzzy partial_ratio_alignment on the shortest prefix (≥4 words),
    #      75% similarity threshold. Catches HTML/whitespace cleanup
    #      differences and minor LLM paraphrasing of the source_quote vs
    #      the transcript text.
    needles = []
    norm_quote = _normalize_for_match(quote)
    if not norm_quote:
        return None
    needles.append(norm_quote)
    words = norm_quote.split()
    if len(words) > 12:
        needles.append(" ".join(words[:12]))
    if len(words) > 6:
        needles.append(" ".join(words[:6]))
    if len(words) > 4:
        needles.append(" ".join(words[:4]))

    pos = -1
    for needle in needles:
        if not needle:
            continue
        pos = flat.find(needle)
        if pos >= 0:
            break
    if pos < 0:
        # Fuzzy fallback — same logic as _find_quote_word_index.
        try:
            from rapidfuzz import fuzz
        except ImportError:
            return None
        fuzzy_needle = needles[-1] if needles else norm_quote
        if not fuzzy_needle or len(fuzzy_needle.split()) < 3:
            return None
        aln = fuzz.partial_ratio_alignment(fuzzy_needle, flat)
        if aln is None or aln.score < 75.0:   # 0.75 similarity
            return None
        pos = aln.dest_start

    # Map char offset back to block index
    block_idx = 0
    for i, start in enumerate(block_starts):
        if start > pos:
            break
        block_idx = i

    block_start_sec = blocks[block_idx][0]
    block_chars = max(1, len(parts[block_idx]))
    char_in_block = max(0, pos - block_starts[block_idx])

    # Block duration: prefer the gap to the next timestamp; if last block
    # or gap looks suspicious (>5min, e.g. an ad break), estimate from word
    # count at ~2.5 wps.
    if block_idx + 1 < len(blocks):
        next_block_sec = blocks[block_idx + 1][0]
        block_dur_sec = max(1.0, next_block_sec - block_start_sec)
        # Sanity cap — if the gap is >5 minutes, the transcript probably
        # has a non-speech gap (ad, music). Fall back to word-rate estimate.
        if block_dur_sec > 300:
            block_dur_sec = max(5.0, len(parts[block_idx].split()) / 2.5)
    else:
        block_dur_sec = max(5.0, len(parts[block_idx].split()) / 2.5)

    fraction = char_in_block / block_chars
    start_sec = block_start_sec + fraction * block_dur_sec

    # Estimate end_sec from quote word-count at 2.5 wps. Clamp to [25, 55s].
    quote_words = max(1, len(norm_quote.split()))
    est_dur = quote_words / 2.5
    est_dur = max(25.0, min(55.0, est_dur))
    end_sec = start_sec + est_dur

    return (start_sec, end_sec)


# ── Audio handling ─────────────────────────────────────────────────────────────

def _resolve_audio_url(item_url: str, source_meta: dict | None,
                        item_metrics: dict | None = None) -> str | None:
    """Best-effort audio URL resolution.

    Strategy:
      1. metrics.audio_url already populated by the RSS adapter → use directly.
         (This is the new fast path — Buzzsprout, Megaphone, and other
          enclosure-only feeds populate this since 2026-05-04.)
      2. URL already ends in .mp3 → use directly.
      3. URL is from a known podcast host that supports HTML scraping for the
         audio source (omny.fm, libsyn, etc.) — fetch the page and look for
         a download link / og:audio meta.
      4. Otherwise None — caller skips the item.
    """
    if item_metrics:
        au = item_metrics.get("audio_url")
        if au:
            return au
    if not item_url:
        return None
    if item_url.lower().endswith(".mp3"):
        return item_url

    # Known podcast hosts where the page contains a discoverable mp3 URL.
    KNOWN_HOSTS = ("omny.fm/", "play.acast.com/", "soundcloud.com/",
                   "libsyn.com/", "transistor.fm/", "spreaker.com/",
                   "buzzsprout.com/", "podigee.io/", "captivate.fm/")
    if not any(h in item_url for h in KNOWN_HOSTS):
        return None
    try:
        import httpx
        with httpx.Client(timeout=20, follow_redirects=True) as client:
            r = client.get(item_url, headers={"User-Agent":
                "Mozilla/5.0 (compatible; ai-social-clip-extractor/0.1)"})
            r.raise_for_status()
            html = r.text
    except Exception:
        return None

    # Look for an mp3 URL in href, src, or og:audio. Common patterns:
    #   <a href="https://...audio.mp3" download>...
    #   <meta property="og:audio" content="https://...">
    import re as _re
    # og:audio first (most reliable)
    m = _re.search(r'<meta[^>]+property="og:audio"[^>]+content="([^"]+\.mp3[^"]*)"', html)
    if m:
        return m.group(1)
    m = _re.search(r'<meta[^>]+name="twitter:player:stream"[^>]+content="([^"]+\.mp3[^"]*)"', html)
    if m:
        return m.group(1)
    # Generic mp3 href / src
    m = _re.search(r'(https?://[^\s"\']+\.mp3)', html)
    if m:
        return m.group(1)
    # Fallback: podtrac redirect URL pattern that Bloomberg/many use
    m = _re.search(r'(https?://[^"\']*podtrac\.com/pts/redirect\.mp3/[^"\']+)', html)
    if m:
        return m.group(1)
    return None


def _download_section(audio_url: str, start_sec: float, end_sec: float,
                      out_path: Path) -> float:
    """Download a window of audio with internal headroom on both ends.

    Adds 1.5s of pre-roll + post-roll around the requested [start, end] so
    ffmpeg's HTTP seek lands cleanly at a frame boundary and downstream
    trimming has slack on either side.

    Returns the ACTUAL episode-time at which the downloaded clip starts
    (i.e. `max(0, start_sec - pad)`). Callers that need to align caption
    timestamps with the audio MUST use this return value as the
    episode-time → clip-audio-time offset — NOT `max(0, start_sec)`,
    which is off by `pad` and causes captions to lead the audio by 1.5s.
    """
    pad = 1.5  # buffer for clean trim
    actual_start = max(0, start_sec - pad)
    cmd = [
        "ffmpeg", "-y",
        "-ss", f"{actual_start:.3f}",
        "-to", f"{end_sec + pad:.3f}",
        "-i", audio_url,
        "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
        str(out_path),
    ]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg cut failed: {r.stderr.decode()[-500:]}")
    return actual_start


# ── Whisper word timing ────────────────────────────────────────────────────────

# OpenAI hard limit on Whisper API uploads. Empirically rejects at this exact
# byte count, so we target a margin below it.
_OPENAI_AUDIO_LIMIT_BYTES = 26_214_400
_OPENAI_AUDIO_TARGET_BYTES = 24_000_000


def _whisper_words_local(audio_path: Path) -> list[dict]:
    from faster_whisper import WhisperModel
    model = WhisperModel("small.en", device="cpu", compute_type="int8")
    segments, _info = model.transcribe(str(audio_path), word_timestamps=True, beam_size=5)
    out = []
    for seg in segments:
        if not seg.words:
            continue
        for w in seg.words:
            out.append({"start": float(w.start), "end": float(w.end), "word": w.word})
    return out


def _compress_for_openai(audio_path: Path, out_path: Path) -> Path:
    """Re-encode audio to mono mp3@32kbps so a 90-min episode fits under
    OpenAI's 26MB upload cap. Whisper API rejects opus/.opus files even
    though the docs claim ogg support, so we stick with mp3 — universally
    accepted, ~14MB per 60min episode at 32kbps mono. Lossy but ASR-grade."""
    import subprocess
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(audio_path),
        "-ac", "1", "-c:a", "libmp3lame", "-b:a", "32k",
        str(out_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg compress failed: {proc.stderr[-300:]}")
    return out_path


def _whisper_words_api(audio_path: Path) -> list[dict]:
    """OpenAI Whisper API path with auto-compress for long files.

    Files >24MB are transcoded to mono opus@24kbps (≈3KB/sec → ~10MB per 60min)
    before upload — the API rejects at exactly 26MB, and the WAV decode we do
    locally easily exceeds that for full-episode windows.
    """
    from openai import OpenAI
    from .. import config
    cfg = config.settings()
    if not cfg.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY not set; cannot use Whisper API")
    client = OpenAI(api_key=cfg.openai_api_key)

    upload_path = audio_path
    tmp_compressed: Path | None = None
    try:
        if audio_path.stat().st_size > _OPENAI_AUDIO_TARGET_BYTES:
            tmp_compressed = audio_path.with_suffix(".compressed.mp3")
            _compress_for_openai(audio_path, tmp_compressed)
            upload_path = tmp_compressed

        with upload_path.open("rb") as f:
            resp = client.audio.transcriptions.create(
                model="whisper-1",
                file=f,
                response_format="verbose_json",
                timestamp_granularities=["word"],
            )
        out: list[dict] = []
        for w in (resp.words or []):
            out.append({
                "start": float(w.start), "end": float(w.end), "word": w.word,
            })
        return out
    finally:
        if tmp_compressed is not None and tmp_compressed.exists():
            try: tmp_compressed.unlink()
            except Exception: pass


def _whisper_words(audio_path: Path) -> list[dict]:
    """Whisper word-timestamp extraction.

    Defaults to the OpenAI API (~12× faster than local CPU on small.en/int8
    on Apple Silicon, ~$0.006/min audio). Set WHISPER_PROVIDER=local to force
    the local faster-whisper path. On API failure, falls back to local so
    the render still succeeds — just slower.
    """
    provider = os.environ.get("WHISPER_PROVIDER", "openai").lower()
    if provider == "local":
        return _whisper_words_local(audio_path)
    try:
        return _whisper_words_api(audio_path)
    except Exception as e:
        # Surface the failure to the log (caller sees this in `notes`) but
        # still complete the render via local CPU rather than failing.
        print(f"  whisper API failed, falling back to local: {type(e).__name__}: {e}"[:200],
              flush=True)
        return _whisper_words_local(audio_path)


def _find_quote_word_index(words: list[dict], quote: str,
                            min_similarity: float = 0.75) -> int | None:
    """Locate the start of `quote` inside a Whisper word stream.

    Whisper transcribes the downloaded audio chunk; this function returns
    the index of the first word that matches the start of the quote, so the
    rendering step can trim from THAT word — not from the first word of the
    chunk (which is often the speaker's preceding sentence when we
    deliberately download a wide pad window).

    Match strategy (2026-05-07 — was exact-substring, too brittle):
      1. Try exact substring on the full normalized quote (fast path; many
         clips do match exactly when both sides came from the same
         transcription source).
      2. Try exact substring on progressively shorter prefixes (12 / 6 / 4
         words — same as the legacy fallback).
      3. Fall back to FUZZY matching with rapidfuzz.partial_ratio_alignment.
         Whisper-vs-original-transcript drift (different model, different
         disfluency handling, ad-insertion offsets) means exact match
         frequently fails even when the audio genuinely contains the quote.
         A 75%-similarity partial-ratio match catches "the data constraint
         was always going" vs Whisper's "uh the data constraints were
         always going to" without false-positive matches on unrelated
         passages.

    Returns None if no match is found, in which case the caller should
    bail (or fall through to the audio path) rather than ship a misaligned
    clip.
    """
    if not words or not quote:
        return None
    norm_words = [_normalize_for_match(w["word"]) for w in words]
    # Drop empty normalizations (punctuation-only tokens)
    flat_parts: list[str] = []
    word_offsets: list[int] = []  # for each part, char offset in flat
    cursor = 0
    word_idx_for_part: list[int] = []
    for i, nw in enumerate(norm_words):
        if not nw:
            continue
        word_offsets.append(cursor)
        word_idx_for_part.append(i)
        flat_parts.append(nw)
        cursor += len(nw) + 1  # +1 for space separator
    flat = " ".join(flat_parts)
    if not flat:
        return None

    norm_quote = _normalize_for_match(quote)
    if not norm_quote:
        return None
    qwords = norm_quote.split()
    needles = [norm_quote]
    if len(qwords) > 12:
        needles.append(" ".join(qwords[:12]))
    if len(qwords) > 6:
        needles.append(" ".join(qwords[:6]))
    if len(qwords) > 4:
        needles.append(" ".join(qwords[:4]))

    # Pass 1 + 2: exact-substring fast path (preserves original behavior on
    # easy cases and avoids loading rapidfuzz when not needed).
    for needle in needles:
        if not needle:
            continue
        pos = flat.find(needle)
        if pos >= 0:
            return _char_pos_to_word_idx(pos, word_offsets, word_idx_for_part)

    # Pass 3: fuzzy partial-ratio alignment. We pick the SHORTEST needle that's
    # still distinctive enough (≥4 words) — partial_ratio_alignment finds the
    # best-matching span of `flat` for the needle, so a shorter needle is more
    # likely to land cleanly inside the actual quote rather than smearing.
    try:
        from rapidfuzz import fuzz
    except ImportError:
        # rapidfuzz not installed → keep legacy behavior (no fuzzy match).
        return None

    fuzzy_needle = needles[-1] if needles else norm_quote   # shortest available
    if not fuzzy_needle or len(fuzzy_needle.split()) < 3:
        return None

    aln = fuzz.partial_ratio_alignment(fuzzy_needle, flat)
    # rapidfuzz returns ScoreAlignment(score, src_start, src_end, dest_start, dest_end)
    # score is 0-100; threshold scaled accordingly.
    if aln is None or aln.score < min_similarity * 100:
        return None
    pos = aln.dest_start
    return _char_pos_to_word_idx(pos, word_offsets, word_idx_for_part)


def _char_pos_to_word_idx(pos: int, word_offsets: list[int],
                            word_idx_for_part: list[int]) -> int:
    """Map a char offset within the flat-string back to the word_idx in the
    original Whisper word stream. Helper for _find_quote_word_index."""
    matched_part_idx = 0
    for i, off in enumerate(word_offsets):
        if off > pos:
            break
        matched_part_idx = i
    return word_idx_for_part[matched_part_idx]


# ── Render ─────────────────────────────────────────────────────────────────────

def _load_font(path: str, size: int):
    from PIL import ImageFont
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", size)


def _render_caption_pngs(words: list[dict], out_dir: Path,
                         trim_start: float, trim_end: float,
                         theme: AudioTheme | None = None,
                         palette: Palette | None = None) -> list[dict]:
    """Render karaoke chunk PNGs in the show's palette colors."""
    if palette is None:
        palette = DEFAULT_PALETTE
    return _theme_render_caption_pngs(
        words, out_dir,
        trim_start=trim_start, trim_end=trim_end,
        caption=caption_for_audio(palette),
    )


def _build_base(cover_path: Path | None, show_name: str, episode_title: str,
                hosts: str, out_path: Path,
                theme: AudioTheme | None = None,
                palette: Palette | None = None) -> None:
    """Paint the static base PNG that ffmpeg loops as the audio clip's video.

    `theme` selects the LAYOUT (card / stamp / wallpaper). `palette` carries
    per-podcast colors (bg, text, accent) extracted from the show's cover
    art so a Big Tech Podcast clip is navy-on-blue while a Net Assessment
    clip renders cream-on-charcoal — both with the same layout language.
    """
    if theme is None:
        theme = AUDIO_THEMES["card"]
    if palette is None:
        palette = DEFAULT_PALETTE
    theme.paint_base(
        palette=palette,
        cover_path=cover_path,
        show_name=show_name,
        episode_title=episode_title,
        hosts=hosts,
        out_path=out_path,
    )


def _ffmpeg_render(base_png: Path, audio_path: Path, chunks: list[dict],
                   out_path: Path,
                   theme: AudioTheme | None = None,
                   palette: Palette | None = None) -> None:
    """Compose: base PNG + showwaves overlay + per-chunk caption PNGs.

    Waveform color + caption strip y both come from the palette so each
    show's clips are tinted with that show's accent color.
    """
    if palette is None:
        palette = DEFAULT_PALETTE
    wf = waveform_for_audio(palette)
    cap_y = caption_for_audio(palette).overlay_y

    inputs = [
        "-loop", "1", "-framerate", "30", "-i", str(base_png),
        "-i", str(audio_path),
    ]
    for c in chunks:
        inputs += ["-i", c["png"]]

    wave_w, wave_h = wf.size
    wave_x, wave_y = wf.xy
    wave_extra = f",{wf.extra}" if wf.extra else ""

    parts = []
    parts.append("[0:v]format=rgba,setsar=1[base]")
    parts.append(
        f"[1:a]showwaves=size={wave_w}x{wave_h}:mode={wf.mode}:rate=30:"
        f"colors={wf.color}:draw=full{wave_extra},format=rgba[wave]"
    )
    parts.append(f"[base][wave]overlay=x={wave_x}:y={wave_y}:format=auto[withwave]")

    cur = "withwave"
    for i, c in enumerate(chunks):
        idx = i + 2
        nxt = f"v{i+1}"
        parts.append(
            f"[{idx}:v]format=rgba[cap{i}];"
            f"[{cur}][cap{i}]overlay=x=(W-w)/2:y={cap_y}:"
            f"enable='between(t,{c['start']:.3f},{c['end']:.3f})'[{nxt}]"
        )
        cur = nxt
    filter_complex = ";".join(parts)

    cmd = ["ffmpeg", "-y"] + inputs + [
        "-filter_complex", filter_complex,
        "-map", f"[{cur}]", "-map", "1:a",
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-r", "30", "-preset", "medium", "-crf", "20",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest",
        str(out_path),
    ]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg render failed: {r.stderr.decode()[-800:]}")


# ── Main entrypoint ────────────────────────────────────────────────────────────

@dataclass
class ExtractResult:
    item_id: str
    ok: bool
    note: str
    derivative_item_id: str | None = None
    media_path: str | None = None


def _load_episode_insights(episode_item_id: str) -> list[dict]:
    """Load this episode's insight children (from podcast_insights_v2).

    Returns a list of dicts with: item_id, native_id, body, metrics (parsed),
    in stream-friendly order. Empty list if none.
    """
    from .. import storage
    rows = []
    with storage.connect(read_only=True) as con:
        rows = con.execute(
            """SELECT item_id, native_id, body, metrics
               FROM items
               WHERE parent_item_id = ?
                 AND json_extract_string(provenance, '$.adapter') = 'podcast_insights_v2'
                 AND json_extract_string(metrics, '$.is_extracted_insight') = 'true'
               ORDER BY native_id""",
            [episode_item_id],
        ).fetchall()
    out = []
    for item_id, native_id, body, metrics_json in rows:
        try:
            metrics = json.loads(metrics_json) if metrics_json else {}
        except Exception:
            metrics = {}
        out.append({
            "item_id": item_id,
            "native_id": native_id,
            "body": body,
            "metrics": metrics,
            "claim": metrics.get("claim", ""),
            "source_quote": metrics.get("source_quote", ""),
            "kind": metrics.get("kind", ""),
        })
    return out


# ── Video-clip pipeline (uses YT video when source has a channel mapping) ────


def _fetch_source_youtube_mapping(source_id: str) -> dict | None:
    """Read sources.notes.youtube for this source_id. Returns the dict or None."""
    from .. import storage
    try:
        with storage.connect(read_only=True) as con:
            r = con.execute(
                "SELECT notes FROM sources WHERE source_id = ?",
                [source_id],
            ).fetchone()
        if not r or not r[0]:
            return None
        notes = json.loads(r[0]) if isinstance(r[0], str) else r[0]
        yt = (notes or {}).get("youtube") or {}
        return yt if yt.get("channel_id") else None
    except Exception:
        return None


def _yt_dlp_download_section(video_id: str, start_sec: float, end_sec: float,
                               out_path: Path, height: int = 720,
                               timeout_s: int = 600) -> None:
    """Download just [start_sec, end_sec] of a YT video via --download-sections.

    yt-dlp downloads only the requested time range — bandwidth scales with
    window size, not full video length. This is the core of the windowed
    speedup.

    The flags below are all needed to get past YouTube's current bot detection:
      - cookies-from-browser chrome: account-bound session cookies
      - js-runtimes node: solve n-challenges via yt-dlp-ejs
      - extractor-args ejs=npm + bgutil PO token provider (HTTP server on
        :4416, see RUNBOOK) — without these, only storyboard images come back
      - vcodec^=avc1: pin to h264 so ffmpeg can mux (avoids AV1)"""
    import subprocess
    url = f"https://www.youtube.com/watch?v={video_id}"
    h0, m0, s0 = int(start_sec // 3600), int((start_sec % 3600) // 60), int(start_sec % 60)
    h1, m1, s1 = int(end_sec // 3600), int((end_sec % 3600) // 60), int(end_sec % 60)
    section = f"*{h0:02d}:{m0:02d}:{s0:02d}-{h1:02d}:{m1:02d}:{s1:02d}"
    cmd = [
        "yt-dlp", url,
        "--cookies-from-browser", "chrome",
        "--js-runtimes", "node",
        "--extractor-args", "youtube:player_client=default,web,tv;ejs=npm",
        "--download-sections", section,
        "--force-keyframes-at-cuts",
        "-f", (
            f"bestvideo[height<={height}][vcodec^=avc1]+bestaudio[ext=m4a]/"
            f"best[height<={height}][vcodec^=avc1]"
        ),
        "--merge-output-format", "mp4",
        "-o", str(out_path),
        "--no-warnings", "--quiet",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    if proc.returncode != 0:
        raise RuntimeError(f"yt-dlp section download failed: {proc.stderr[-400:]}")


def _yt_word_cache_path(yt_video_id: str, window_key: str) -> Path:
    """Per-(video, window) cache. Different windows of the same video are
    stored separately (smaller files + cache invalidation per-window)."""
    import hashlib
    safe_key = hashlib.md5(window_key.encode()).hexdigest()[:8]
    return YT_WORD_CACHE_DIR / f"{yt_video_id}_{safe_key}.json"


def _load_cached_yt_words(yt_video_id: str, window_key: str) -> list[dict] | None:
    p = _yt_word_cache_path(yt_video_id, window_key)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def _save_cached_yt_words(yt_video_id: str, window_key: str,
                           words: list[dict]) -> None:
    try:
        _yt_word_cache_path(yt_video_id, window_key).write_text(
            json.dumps(words, separators=(",", ":")),
        )
    except Exception:
        pass


def _audio_word_cache_path(episode_id: str, scope: str) -> Path:
    """Per-episode audio Whisper-word cache.

    `scope` differentiates a wide-window snapshot ("ws_<start>_<end>") from
    a full-episode snapshot ("full"). The full-episode cache is the
    valuable one — once an episode has been fully transcribed, every
    insight clipped from it can reuse those words."""
    return AUDIO_WORD_CACHE_DIR / f"{episode_id}_{scope}.json"


def _load_cached_audio_words(episode_id: str, scope: str) -> list[dict] | None:
    p = _audio_word_cache_path(episode_id, scope)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def _save_cached_audio_words(episode_id: str, scope: str,
                               words: list[dict]) -> None:
    try:
        _audio_word_cache_path(episode_id, scope).write_text(
            json.dumps(words, separators=(",", ":")),
        )
    except Exception:
        pass


_YT_VIDEO_RESOLVER_PROMPT = """Match a podcast RSS episode to its YouTube counterpart.

PODCAST: {show}
RSS EPISODE: {episode_title}

INSIGHT SOURCE_QUOTE we want to clip:
\"\"\"{source_quote}\"\"\"

CANDIDATES (recent videos on this channel):
{block}

YOUR JOB: pick the SINGLE YT video that IS THIS SAME EPISODE as the RSS feed.

STRICT RULES (false positives produce broken clips — be conservative):
  - The YT video must be the SAME RECORDING / SAME EPISODE — not a video that's
    merely related, on the same theme, or about the same topic.
  - Strong matches: titles share the EPISODE'S DEFINING ELEMENTS (named guests,
    specific dates/numbers/events the episode is identifiably about).
  - Weak matches you must REJECT: "the channel has another video about the
    same subject" / "this looks like a related discussion" / topical overlap
    alone. Different episodes on the same theme look similar — that's NOT a
    match.
  - Special case: Hard-Fork-style shows split one RSS episode into multiple
    short YT segment videos. ONLY use this exception when the show is KNOWN
    to do this AND the source_quote is clearly traceable to a specific
    segment title.
  - Skip Shorts (<90s). PASS if you have any uncertainty.

When in doubt: PASS. An audio-only clip is acceptable; a wrong-video clip is
not.

JSON only:
  {{"index": <0-based int>, "reason": "<one short>"}}
  {{"pass": true, "reason": "<one short>"}}
"""


_TITLE_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _title_jaccard(a: str, b: str) -> float:
    """Token-set Jaccard similarity over alnum lowercased words.

    Used to rank YT-channel video candidates by title overlap with the RSS
    episode title. Cheap, deterministic, no embedding model required.
    """
    aw = set(_TITLE_TOKEN_RE.findall((a or "").lower()))
    bw = set(_TITLE_TOKEN_RE.findall((b or "").lower()))
    if not aw or not bw:
        return 0.0
    return len(aw & bw) / len(aw | bw)


def _resolve_yt_video_for_clip(*, episode_title: str, show_name: str,
                                 source_quote: str, channel_id: str,
                                 ) -> dict | None:
    """For a clippable episode whose source has a YT channel mapping, find
    the corresponding YT video.

    Strategy mirrors what we tested manually: top-5 channel listing + Jaccard
    → LLM-pick on borderline → search-in-channel fallback for parent-org
    channels where the episode isn't in top-5. Returns {video_id, title,
    method} on success, None on PASS."""
    from .. import config
    config.load_env()
    cfg = config.settings()

    import subprocess

    def _ytdl(args, timeout=30):
        try:
            proc = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
            return proc.stdout if proc.returncode == 0 else None
        except Exception:
            return None

    def _fetch_top_n(cid, n=5):
        out = _ytdl([
            "yt-dlp", f"https://www.youtube.com/channel/{cid}/videos",
            "--flat-playlist", "--no-warnings", "--quiet",
            "--print", "%(id)s\t%(title)s\t%(duration)s",
            "-I", f"1:{n}",
        ])
        rows = []
        for line in (out or "").splitlines():
            p = line.split("\t")
            if len(p) >= 2 and p[0].strip():
                try:
                    dur = (float(p[2]) if len(p) > 2 and p[2] not in ("NA", "")
                           else None)
                except Exception:
                    dur = None
                rows.append({
                    "video_id": p[0].strip(),
                    "title": p[1][:240],
                    "duration": dur,
                })
        return rows

    def _search_in_channel(query, cid, n=8):
        out = _ytdl([
            "yt-dlp", f"ytsearch{n}:{query}",
            "--flat-playlist", "--no-warnings", "--quiet",
            "--print", "%(id)s\t%(title)s\t%(channel_id)s",
        ])
        return [{"video_id": p[0].strip(), "title": p[1][:240]}
                for line in (out or "").splitlines()
                if (p := line.split("\t")) and len(p) >= 3
                and p[2].strip() == cid]

    def _llm_pick(candidates):
        if not cfg.gemini_api_key or not candidates:
            return {"pass": True}
        try:
            from google import genai
            from google.genai import types
        except Exception:
            return {"pass": True}
        client = genai.Client(api_key=cfg.gemini_api_key)
        block = "\n".join(
            f"[{i}] {c['title']}"
            + (f" ({int(c['duration'])}s)" if c.get('duration') else "")
            for i, c in enumerate(candidates)
        )
        prompt = _YT_VIDEO_RESOLVER_PROMPT.format(
            show=show_name or "(unknown)",
            episode_title=episode_title or "(unknown)",
            source_quote=(source_quote or "(none)")[:400],
            block=block,
        )
        try:
            resp = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=[prompt],
                config=types.GenerateContentConfig(
                    # Enable a small thinking budget so the model actually
                    # reasons through the strict-match rules instead of
                    # picking the topically-closest candidate by default.
                    # Was 0 (no thinking) — produced false-positive matches
                    # at the borderline.
                    thinking_config=types.ThinkingConfig(thinking_budget=512),
                    response_mime_type="application/json",
                    max_output_tokens=400,
                ),
            )
            return json.loads((resp.text or "").strip())
        except Exception:
            return {"pass": True}

    # Stage 1: top-25 channel listing.
    #
    # Was top-5 (covered ~5 weeks for weekly podcasts). Bumped to top-25
    # 2026-05-07 — many channels publish shorts/clips between episodes that
    # bumped real episode-length videos out of top-5, causing legit matches
    # to be missed. 25 covers ~5 months for weekly shows.
    videos = _fetch_top_n(channel_id, n=25)
    videos = [v for v in videos if (v.get("duration") or 999) >= 90]
    if videos:
        scored = sorted(
            ((v, _title_jaccard(episode_title, v["title"])) for v in videos),
            key=lambda x: -x[1],
        )
        top, sim = scored[0]
        if sim >= 0.6:
            return {"video_id": top["video_id"], "title": top["title"],
                    "method": "channel_top_jaccard"}
        # Raised LLM-invocation floor 0.2 → 0.40 (2026-05-07).
        # Previously the LLM was being asked to disambiguate borderline matches
        # at Jaccard 0.2 — at that level title overlap is so generic (one or
        # two shared words like "iran" + "trump") that the LLM frequently
        # produced topical false-positives, e.g. matching today's RSS episode
        # to a DIFFERENT YT video on the same theme. Above 0.40 the candidate
        # set is small + meaningfully overlapping and the LLM's strict-match
        # rules can be applied.
        if sim >= 0.40:
            d = _llm_pick(videos[:8])  # cap to top-8 by jaccard
            if not d.get("pass"):
                idx = d.get("index")
                if isinstance(idx, int) and 0 <= idx < len(videos[:8]):
                    return {"video_id": videos[idx]["video_id"],
                            "title": videos[idx]["title"],
                            "method": "channel_top_llm"}

    # Stage 2: search-in-channel fallback for parent-org channels
    norm_title = re.sub(r"[^\w\s]", " ",
                          _normalize_for_match(episode_title).lower())
    title_toks = [t for t in norm_title.split()
                  if len(t) >= 3 and not t.isdigit()]
    show_for_query = (show_name or "").replace("'", "").replace("’", "")
    query = f'{show_for_query} {" ".join(title_toks[:4])}'[:80]
    hits = _search_in_channel(query, channel_id, n=8)
    if not hits:
        return None
    scored = sorted(
        ((v, _title_jaccard(episode_title, v["title"])) for v in hits),
        key=lambda x: -x[1],
    )
    top, sim = scored[0]
    if sim >= 0.5:
        return {"video_id": top["video_id"], "title": top["title"],
                "method": "search_in_channel"}
    # Same-tightening as Stage 1: only invoke the LLM when at least one
    # candidate has Jaccard ≥0.40, to avoid topical false-positives below
    # that threshold (2026-05-07).
    if sim >= 0.40:
        d = _llm_pick(hits[:5])
        if not d.get("pass"):
            idx = d.get("index")
            if isinstance(idx, int) and 0 <= idx < len(hits):
                return {"video_id": hits[idx]["video_id"],
                        "title": hits[idx]["title"],
                        "method": "search_in_channel_llm"}
    return None


def _build_video_overlay_pngs(words: list[dict], trim_start: float, trim_end: float,
                                show_name: str, ep_label: str,
                                out_dir: Path,
                                theme: VideoTheme | None = None,
                                palette: Palette | None = None,
                                ) -> tuple[list[dict], str | None, str | None]:
    """Generate caption PNGs + (optional) header + (optional) bottom band.

    Palette-aware: caption tinting + header show-name color come from the
    show's cover-derived palette so each podcast's video clips read as
    that podcast (Big Tech blue, Science Friday red-orange, etc).
    """
    if theme is None:
        theme = VIDEO_THEMES["standard"]
    if palette is None:
        palette = DEFAULT_PALETTE
    out_dir.mkdir(exist_ok=True)

    caption = theme.caption_for(palette)
    chunks = _theme_render_caption_pngs(
        words, out_dir,
        trim_start=trim_start, trim_end=trim_end,
        caption=caption,
    )

    header_path = None
    if theme.make_header_func is not None:
        header_path = str(theme.make_header_func(
            out_dir, show_name=show_name or "PODCAST", ep_label=ep_label or "",
            palette=palette,
        ))
    band_path = None
    if theme.make_band_func is not None:
        band_path = str(theme.make_band_func(
            out_dir, show_name=show_name or "PODCAST", ep_label=ep_label or "",
            palette=palette,
        ))

    return chunks, header_path, band_path


def _ffmpeg_render_video_clip(source_video: Path, header_png: str | None,
                                band_png: str | None,
                                chunks: list[dict], trim_start: float,
                                trim_end: float, out_path: Path,
                                theme: VideoTheme | None = None,
                                palette: Palette | None = None) -> None:
    """Compose the final clip: video frames + (optional) header + band + captions.

    The video theme drives:
      • the frame_filter (e.g. letterbox crop+pad → black bars)
      • whether a header / bottom-band overlay is included at all
      • caption overlay y-position (PNGs themselves were styled in _build_video_overlay_pngs)
    """
    import subprocess
    if theme is None:
        theme = VIDEO_THEMES["standard"]
    if palette is None:
        palette = DEFAULT_PALETTE

    inputs = [
        "-ss", f"{trim_start:.3f}", "-to", f"{trim_end:.3f}",
        "-i", str(source_video),
    ]
    if header_png:
        inputs += ["-i", header_png]
    if band_png:
        inputs += ["-i", band_png]
    for c in chunks:
        inputs += ["-i", c["png"]]

    frame_filter = (theme.frame_filter or
                    "scale=1280:720:force_original_aspect_ratio=decrease,"
                    "pad=1280:720:(ow-iw)/2:(oh-ih)/2")
    parts = [f"[0:v]{frame_filter},format=rgba,setsar=1[base]"]

    cur = "base"
    next_input_idx = 1
    if header_png:
        parts.append(f"[{cur}][{next_input_idx}:v]overlay=x=0:y=0[h]")
        cur = "h"
        next_input_idx += 1
    if band_png:
        band_y = 520
        parts.append(f"[{cur}][{next_input_idx}:v]overlay=x=0:y={band_y}[withband]")
        cur = "withband"
        next_input_idx += 1

    cap_y = theme.caption_for(palette).overlay_y
    for i, c in enumerate(chunks):
        idx = next_input_idx + i
        nxt = f"v{i+1}"
        parts.append(
            f"[{idx}:v]format=rgba[cap{i}];"
            f"[{cur}][cap{i}]overlay=x=(W-w)/2:y={cap_y}:"
            f"enable='between(t,{c['start']:.3f},{c['end']:.3f})'[{nxt}]"
        )
        cur = nxt
    filter_complex = ";".join(parts)
    cmd = ["ffmpeg", "-y"] + inputs + [
        "-filter_complex", filter_complex,
        "-map", f"[{cur}]", "-map", "0:a",
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-r", "30", "-preset", "medium", "-crf", "21",
        "-c:a", "aac", "-b:a", "160k",
        "-shortest", str(out_path),
    ]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg video render failed: {r.stderr.decode()[-800:]}")


def _try_video_clip_render(*, item: dict, chosen: dict, source_quote: str,
                              hook_text: str, why_it_works: str,
                              start_sec_hint: float, show_name: str,
                              sibling_insights: list[dict] | None = None,
                              attribution: dict | None = None) -> ExtractResult | None:
    """Attempt the windowed-download video clip path.

    Returns:
      ExtractResult on success → caller should return it.
      None to fall through to the audio path (no channel mapping, no video
      match, or any failure during render).
    """
    iid = item["item_id"]
    yt_mapping = _fetch_source_youtube_mapping(item["source_id"])
    if not yt_mapping:
        # No YT channel mapping for this source — audio is the only option.
        # Don't log: this is the expected (and quiet) outcome for ~32% of sources.
        return None

    # Resolve which specific YT video corresponds to this episode + source_quote
    try:
        video_match = _resolve_yt_video_for_clip(
            episode_title=item.get("title", ""),
            show_name=show_name or yt_mapping.get("channel_title", ""),
            source_quote=source_quote,
            channel_id=yt_mapping["channel_id"],
        )
    except Exception as e:
        print(f"  [clip_video] {iid[:14]} fail: yt_resolve threw {e!r}", flush=True)
        return None
    if not video_match:
        print(f"  [clip_video] {iid[:14]} fail: no YT video match for episode "
              f"({item.get('title','')[:50]!r} on channel {yt_mapping.get('channel_id','')})",
              flush=True)
        return None

    yt_video_id = video_match["video_id"]
    yt_title = video_match.get("title", "")
    method = video_match.get("method", "?")

    # Windowed download + Whisper. Cache the words so re-renders are free.
    PAD = 150.0
    win_start = max(0, start_sec_hint - PAD)
    win_end = start_sec_hint + PAD
    window_key = f"{int(win_start)}-{int(win_end)}"

    import tempfile
    cached = _load_cached_yt_words(yt_video_id, window_key)
    with tempfile.TemporaryDirectory(prefix=f"vclip_{iid[:12]}_") as tmpd:
        tmp = Path(tmpd)
        win_video = tmp / "window.mp4"
        try:
            _yt_dlp_download_section(yt_video_id, win_start, win_end, win_video)
        except Exception as e:
            # Fall back to full episode if --download-sections fails
            try:
                _yt_dlp_download_section(yt_video_id, 0, 7200, win_video,
                                            timeout_s=600)
                win_start = 0
                window_key = "fullep"
            except Exception:
                return None

        if cached:
            words = cached
        else:
            try:
                local_words = _whisper_words(win_video)
            except Exception:
                return None
            # Convert window-relative → absolute (for caching reuse)
            words = [{"start": w["start"] + win_start,
                       "end": w["end"] + win_start,
                       "word": w["word"]} for w in local_words]
            _save_cached_yt_words(yt_video_id, window_key, words)

        # Find quote start within the windowed words
        idx = _find_quote_word_index(words, source_quote)
        if idx is None:
            print(f"  [clip_video] {iid[:14]} fail: quote not located in YT video "
                  f"(yt_id={yt_video_id} window={window_key} quote_head="
                  f"{(source_quote or '')[:60]!r})", flush=True)
            return None  # quote not in window → audio path (caller handles fallback)
        ws_first_abs = float(words[idx]["start"])
        target_dur = 28.0
        ws_last_abs = ws_first_abs + target_dur
        for w in words[idx:]:
            if w["end"] > ws_first_abs + target_dur + 5:
                break
            ws_last_abs = w["end"]

        # The downloaded window starts at win_start (absolute); the trim
        # points are absolute. Convert to window-relative for ffmpeg.
        trim_start_local = ws_first_abs - win_start
        trim_end_local = ws_last_abs - win_start
        if trim_start_local < 0 or trim_end_local <= trim_start_local:
            return None
        # Window-relative words for caption rendering
        local_words = [{"start": w["start"] - win_start,
                          "end": w["end"] - win_start,
                          "word": w["word"]} for w in words]

        ep_title = (item.get("title") or "")[:140]
        ep_label = ep_title  # auto-truncated inside the header builder

        chunks, header_png, band_png = _build_video_overlay_pngs(
            local_words, trim_start_local, trim_end_local,
            show_name or yt_mapping.get("channel_title", ""),
            ep_label, tmp / "overlays",
        )
        if not chunks:
            return None
        out_clip = OUT_DIR / f"{iid}.mp4"
        try:
            _ffmpeg_render_video_clip(
                win_video, header_png, band_png, chunks,
                trim_start_local, trim_end_local, out_clip,
            )
        except Exception:
            return None

    # Persist as a derivative item — same shape as audio path but with media.kind=video_clip
    derivative = _build_derivative(
        parent_item=item, chosen_insight=chosen,
        hook_text=hook_text, why_it_works=why_it_works,
        media_path=str(out_clip.relative_to(ROOT)),
        duration_sec=trim_end_local - trim_start_local,
        show_name=show_name,
        sibling_insights=sibling_insights,
        attribution=attribution,
    )
    # Stamp video-specific metadata
    derivative.metrics["yt_video_id"] = yt_video_id
    derivative.metrics["yt_video_title"] = yt_title
    derivative.metrics["yt_video_match_method"] = method
    derivative.metrics["media"]["source"] = "youtube"
    derivative.metrics["media"]["yt_video_id"] = yt_video_id
    try:
        _persist_derivative(derivative)
    except Exception as e:
        return ExtractResult(iid, False, f"persist failed: {e!r}")

    duration = trim_end_local - trim_start_local
    return ExtractResult(
        iid, True,
        f"shipped {duration:.1f}s VIDEO clip via {method}",
        derivative_item_id=derivative.item_id,
        media_path=str(out_clip),
    )


def extract_clip_for_item(item: dict, *, render_video: bool = True) -> ExtractResult:
    """Run the full pipeline for one podcast item.

    `item` shape (from items table):
      {item_id, source_id, title, body, url, published_at, ...}

    The picking step now reads this episode's already-extracted insights
    (from podcast_insights_v2) and renders the most clippable one. Episodes
    with no insights are skipped — run podcast_insights_v2 first.
    """
    iid = item["item_id"]
    transcript = item.get("body") or ""
    if len(transcript) < 5000:
        return ExtractResult(iid, False, "transcript too short (<5k chars)")
    if not _has_timestamps(transcript):
        return ExtractResult(iid, False, "transcript lacks HH:MM:SS markers")
    item_metrics = item.get("metrics") or {}
    if isinstance(item_metrics, str):
        try: item_metrics = json.loads(item_metrics)
        except Exception: item_metrics = {}
    audio_url = _resolve_audio_url(item.get("url") or "", None, item_metrics)
    if not audio_url:
        return ExtractResult(iid, False, "no resolvable audio url; skip")

    show_name = ""
    prov = item.get("provenance") or {}
    if isinstance(prov, str):
        try:
            prov = json.loads(prov)
        except Exception:
            prov = {}
    show_name = prov.get("feed_title", "") if isinstance(prov, dict) else ""

    # 1. Load this episode's insights — the new picking pool.
    insights = _load_episode_insights(iid)
    if not insights:
        return ExtractResult(iid, False, "no insights to pick from "
                             "(run podcast_insights_v2 first)")

    # 2. LLM picks the best insight to clip.
    try:
        pick = _llm_pick_among_insights(insights, item.get("title", ""), show_name)
    except Exception as e:
        return ExtractResult(iid, False, f"insight-pick failed: {e!r}")
    if pick.get("pass"):
        return ExtractResult(iid, False,
                             f"insight-pick PASS: {pick.get('why', '')[:80]}")

    try:
        chosen_idx = int(pick.get("index", -1))
    except Exception:
        return ExtractResult(iid, False, f"pick missing/bad index: {pick!r}")
    if chosen_idx < 0 or chosen_idx >= len(insights):
        return ExtractResult(iid, False,
                             f"pick index {chosen_idx} out of range (n={len(insights)})")
    chosen = insights[chosen_idx]
    chosen_quote = chosen["source_quote"]
    if not chosen_quote or len(chosen_quote) < 40:
        return ExtractResult(iid, False, "chosen insight has no usable source_quote")

    # 3. Locate the quote in the transcript → start_sec, end_sec.
    located = _locate_quote_in_transcript(transcript, chosen_quote)
    if not located:
        return ExtractResult(iid, False,
                             "could not locate source_quote in transcript")
    start_sec, end_sec = located
    duration = end_sec - start_sec
    if duration < 15 or duration > 70:
        return ExtractResult(iid, False,
                             f"located clip duration {duration:.1f}s out of bounds")

    # Carry the LLM-provided hook line + reasoning forward; fall back to the
    # claim if the picker omitted them.
    hook_text = (pick.get("hook_text") or chosen["claim"]).strip()
    why_it_works = (pick.get("why_it_works") or "").strip()

    # ── Attribution extraction (Phase A) ─────────────────────────────────
    # Resolve the named speaker + host/guest cast for this clip. Fields are
    # nullable; LLM failure / refusal returns the safe-default shape.
    try:
        attribution = _extract_clip_attribution(
            show_name=show_name,
            episode_title=item.get("title", ""),
            insight_body=chosen.get("body", ""),
            hook_text=hook_text,
        )
    except Exception:
        attribution = {
            "named_speaker": None, "speaker_role": "unknown",
            "host_names": [], "guest_names": [],
            "show_clean_name": show_name or "",
        }

    if not render_video:
        return ExtractResult(
            iid, True,
            f"pick insight[{chosen_idx}] ({duration:.1f}s); render skipped",
        )

    # ── Video clip path (if source has a YT channel mapping) ──────────────
    # Try to render a video clip from the corresponding YouTube video.
    # Falls through to the audio path if:
    #   - source has no notes.youtube.channel_id
    #   - resolver can't find a matching YT video
    #   - quote can't be located in the YT video's audio
    #   - any download / render failure
    # Speedup vs full-video render: ~6-10x via windowed yt-dlp + windowed
    # Whisper; subsequent re-renders are nearly free thanks to word cache.
    video_result = _try_video_clip_render(
        item=item, chosen=chosen, source_quote=chosen_quote,
        hook_text=hook_text, why_it_works=why_it_works,
        start_sec_hint=start_sec, show_name=show_name,
        sibling_insights=insights,
        attribution=attribution,
    )
    if video_result is not None:
        return video_result

    # 2. Cut audio — try a WIDE window first (handles most transcript-vs-audio
    # misalignments from dynamic ad insertion); fall back to the entire
    # episode if the quote isn't inside the wide window.
    #
    # Why a wide window: the transcript has timestamps but they're often
    # offset from the audio by 60-180s for podtrac/megaphone-redirect feeds
    # that dynamically insert ads at request time. The transcript-derived
    # start_sec is therefore unreliable as a precise anchor; we use it as
    # a HINT, then pin the actual quote position via Whisper-word search.
    DOWNLOAD_PAD = 120.0
    target_dur = end_sec - start_sec  # clamp [25, 55]; preserves picker intent
    chosen_quote = chosen["source_quote"] or ""
    with tempfile.TemporaryDirectory(prefix=f"clip_{iid[:12]}_") as tmpd:
        tmp = Path(tmpd)
        clip_audio = tmp / "clip.wav"
        chunk_offset = 0.0  # episode-time offset where the downloaded chunk starts

        def _try_download_and_locate(dl_start: float, dl_end: float) -> tuple[list[dict], int | None, float] | None:
            """Download [dl_start, dl_end] of audio, run Whisper, search for
            the quote. Returns (words, quote_word_idx, chunk_offset_sec) or
            None on a download/whisper failure."""
            try:
                _download_section(audio_url, max(0, dl_start), dl_end, clip_audio)
            except Exception:
                return None
            try:
                w = _whisper_words(clip_audio)
            except Exception:
                return None
            if not w:
                return None
            return (w, _find_quote_word_index(w, chosen_quote), max(0, dl_start))

        # Attempt 1: wide window centered on transcript-interpolated estimate.
        attempt = _try_download_and_locate(start_sec - DOWNLOAD_PAD,
                                            end_sec + DOWNLOAD_PAD)
        if attempt is None:
            return ExtractResult(iid, False, "audio fetch/whisper failed (wide window)")
        words, quote_word_idx, chunk_offset = attempt

        # Attempt 2: full episode (up to ~75 min cap). Triggers when the
        # transcript and audio are misaligned by more than ±120s — uncommon
        # but happens with heavily ad-inserted feeds. Slow (4-10 min Whisper
        # for a 60-min ep) but the only reliable fallback.
        if quote_word_idx is None:
            # Estimate episode duration from metrics if available
            ep_dur_sec = 4500.0  # 75 min default cap
            try:
                meta = item.get("metrics") or {}
                if isinstance(meta, str):
                    meta = json.loads(meta)
                dur_str = (meta or {}).get("itunes_duration")
                if dur_str:
                    parts = str(dur_str).strip().split(":")
                    if len(parts) == 3:
                        ep_dur_sec = float(int(parts[0])*3600 + int(parts[1])*60 + int(parts[2]))
                    elif len(parts) == 2:
                        ep_dur_sec = float(int(parts[0])*60 + int(parts[1]))
                    else:
                        ep_dur_sec = float(int(parts[0]))
                ep_dur_sec = min(ep_dur_sec, 4500.0)
            except Exception:
                pass
            attempt = _try_download_and_locate(0.0, ep_dur_sec)
            if attempt is None:
                return ExtractResult(iid, False, "audio fetch/whisper failed (full episode)")
            words, quote_word_idx, chunk_offset = attempt
            if quote_word_idx is None:
                return ExtractResult(
                    iid, False,
                    "quote not present in audio (transcript-vs-audio drift "
                    "exceeds full-episode search)",
                )

        ws_first = float(words[quote_word_idx]["start"])
        # Walk forward target_dur seconds, snapping to the nearest word end.
        # Prefer ending at a sentence-final word when one is close.
        ws_last = ws_first + target_dur
        candidate_last = ws_last
        last_word_end = ws_first
        for w in words[quote_word_idx:]:
            if w["end"] > ws_first + target_dur + 5:
                break
            last_word_end = w["end"]
            # Sentence-final hint: word ends with . ! ?
            wt = (w.get("word") or "").strip()
            if wt and wt[-1] in ".!?" and w["end"] >= ws_first + target_dur - 5:
                candidate_last = w["end"]
                break
        ws_last = max(candidate_last, last_word_end)
        # Floor: at least min(target_dur, full-window) so we don't ship a
        # 4-second snippet because the picker's quote happened to be short.
        if ws_last - ws_first < min(target_dur, 12.0):
            ws_last = min(ws_first + target_dur, words[-1]["end"])

        clip_dur = ws_last - ws_first
        if clip_dur < 12:
            return ExtractResult(iid, False, f"clip too short post-trim: {clip_dur:.1f}s")
        if clip_dur > 70:
            return ExtractResult(iid, False, f"clip too long post-trim: {clip_dur:.1f}s")

        # Re-cut to the clean window
        trimmed = tmp / "trimmed.wav"
        subprocess.run(
            ["ffmpeg", "-y", "-ss", f"{ws_first:.3f}", "-to", f"{ws_last:.3f}",
             "-i", str(clip_audio), "-c:a", "pcm_s16le", str(trimmed)],
            check=True, capture_output=True,
        )

        # 4. Build base + caption PNGs + render
        base_png = tmp / "base.png"
        _build_base(
            cover_path=None,  # cover-art lookup is optional; v1 ships without
            show_name=show_name or "PODCAST",
            episode_title=item.get("title", "")[:120],
            hosts="",
            out_path=base_png,
        )
        chunks = _render_caption_pngs(
            words, tmp / "captions",
            trim_start=ws_first, trim_end=ws_last,
        )
        if not chunks:
            return ExtractResult(iid, False, "no caption chunks")

        out_clip = OUT_DIR / f"{iid}.mp4"
        try:
            _ffmpeg_render(base_png, trimmed, chunks, out_clip)
        except Exception as e:
            return ExtractResult(iid, False, f"render failed: {e!r}")

        # Build derivative item AND persist
        derivative = _build_derivative(
            parent_item=item,
            chosen_insight=chosen,
            hook_text=hook_text,
            why_it_works=why_it_works,
            media_path=str(out_clip.relative_to(ROOT)),
            duration_sec=ws_last - ws_first,
            show_name=show_name,
            sibling_insights=insights,
            attribution=attribution,
        )
        try:
            _persist_derivative(derivative)
        except Exception as e:
            return ExtractResult(iid, False, f"persist failed: {e!r}")

        return ExtractResult(
            iid, True, f"shipped {duration:.1f}s clip",
            derivative_item_id=derivative.item_id,
            media_path=str(out_clip),
        )


# ── Lazy render path ──────────────────────────────────────────────────────────
# Used by the engagement loop after the friction step has selected a specific
# insight to post about. Skips the LLM picker (the engagement layer already
# chose), uses the episode-level word cache so re-renders of sibling insights
# in the same episode are near-free, and writes the MP4 to disk without
# creating a separate DB derivative item — clips are now a render mode of
# insights, not a parallel item shape.

def is_insight_clip_eligible(insight_item: dict) -> bool:
    """Cheap pre-check used by the genre selector — does this insight item
    have a parent episode with resolvable audio?

    Run this before firing clip_share. The actual render still has to find
    the quote in the audio, so this is a necessary-not-sufficient gate."""
    parent_id = insight_item.get("parent_item_id")
    if not parent_id:
        return False
    metrics = insight_item.get("metrics") or {}
    if isinstance(metrics, str):
        try: metrics = json.loads(metrics)
        except Exception: return False
    if not metrics.get("is_extracted_insight"):
        return False
    # Look up the parent episode's URL + metrics
    from .. import storage
    try:
        with storage.connect(read_only=True) as con:
            row = con.execute(
                "SELECT url, metrics FROM items WHERE item_id = ?",
                [parent_id],
            ).fetchone()
    except Exception:
        return False
    if not row:
        return False
    url = row[0] or ""
    parent_metrics = row[1]
    if isinstance(parent_metrics, str):
        try: parent_metrics = json.loads(parent_metrics)
        except Exception: parent_metrics = {}
    parent_metrics = parent_metrics or {}
    return _resolve_audio_url(url, None, parent_metrics) is not None


def _try_yt_video_render_to_path(*, item: dict, source_quote: str,
                                   start_sec_hint: float, show_name: str,
                                   out_path: Path,
                                   theme: VideoTheme | None = None,
                                   palette: Palette | None = None) -> dict:
    """Lazy-render counterpart to `_try_video_clip_render`. Renders a YT video
    clip to a caller-specified path WITHOUT persisting a derivative item.

    Returns:
      {"ok": True, "duration_sec": float, "yt_video_id": str,
       "yt_video_title": str, "method": str}                   on success
      {"ok": False, "error": str}                              on any miss

    Caller decides what to do on failure (typically: fall through to audio).
    """
    iid = item.get("item_id", "?")
    yt_mapping = _fetch_source_youtube_mapping(item["source_id"])
    if not yt_mapping:
        return {"ok": False, "error": "no yt channel mapping"}

    try:
        video_match = _resolve_yt_video_for_clip(
            episode_title=item.get("title", ""),
            show_name=show_name or yt_mapping.get("channel_title", ""),
            source_quote=source_quote,
            channel_id=yt_mapping["channel_id"],
        )
    except Exception as e:
        return {"ok": False, "error": f"video resolve exc: {e!r}"[:120]}
    if not video_match:
        return {"ok": False, "error": "no yt video match"}

    yt_video_id = video_match["video_id"]
    yt_title = video_match.get("title", "")
    method = video_match.get("method", "?")

    # ±5min window at 360p. Wide enough to cover the typical RSS-vs-YT
    # ad-insertion drift (1-3 minutes) that shifts the same quote to a
    # different absolute timestamp between the two audio sources. We
    # tested ±2min on 2026-05-07 and it failed to contain the quote on
    # ~half the YT-resolved clips because the transcript-locator's
    # start_sec is anchored in the RSS audio's timeline, not the YT one.
    PAD = 300.0
    win_start = max(0, start_sec_hint - PAD)
    win_end = start_sec_hint + PAD
    window_key = f"{int(win_start)}-{int(win_end)}"

    cached = _load_cached_yt_words(yt_video_id, window_key)
    with tempfile.TemporaryDirectory(prefix=f"vclip_lazy_{iid[:12]}_") as tmpd:
        tmp = Path(tmpd)
        win_video = tmp / "window.mp4"
        try:
            # 360s timeout: tuned for the ±5min (10-min total) window at 360p,
            # at the bandwidth ceiling YouTube currently serves through
            # cookies+ejs+PO-token negotiation (~45 KB/s observed → ~7 MB
            # window → ~3 min download). We pad to 6 min to absorb peak
            # negotiation latency. Hung video+window combos (which emit no
            # progress at all and just block on YT's challenge) still get
            # caught — yt-dlp returns much faster than 360s on those.
            _yt_dlp_download_section(yt_video_id, win_start, win_end, win_video,
                                       height=360, timeout_s=360)
        except Exception as e:
            return {"ok": False, "error": f"yt-dlp section failed: {e!r}"[:140]}

        if cached:
            words = cached
        else:
            try:
                local_words = _whisper_words(win_video)
            except Exception as e:
                return {"ok": False, "error": f"whisper failed: {e!r}"[:120]}
            words = [{"start": w["start"] + win_start,
                       "end": w["end"] + win_start,
                       "word": w["word"]} for w in local_words]
            _save_cached_yt_words(yt_video_id, window_key, words)

        idx = _find_quote_word_index(words, source_quote)
        if idx is None:
            return {"ok": False, "error": "quote not in yt window"}
        ws_first_abs = float(words[idx]["start"])
        target_dur = 28.0
        ws_last_abs = ws_first_abs + target_dur
        for w in words[idx:]:
            if w["end"] > ws_first_abs + target_dur + 5:
                break
            ws_last_abs = w["end"]

        trim_start_local = ws_first_abs - win_start
        trim_end_local = ws_last_abs - win_start
        if trim_start_local < 0 or trim_end_local <= trim_start_local:
            return {"ok": False, "error": "trim points invalid"}
        local_words = [{"start": w["start"] - win_start,
                          "end": w["end"] - win_start,
                          "word": w["word"]} for w in words]

        ep_title = (item.get("title") or "")[:140]
        chunks, header_png, band_png = _build_video_overlay_pngs(
            local_words, trim_start_local, trim_end_local,
            show_name or yt_mapping.get("channel_title", ""),
            ep_title, tmp / "overlays",
            theme=theme, palette=palette,
        )
        if not chunks:
            return {"ok": False, "error": "no caption chunks"}

        # Atomic-ish write — render to .tmp then rename into place.
        out_tmp = out_path.with_suffix(".tmp.mp4")
        try:
            _ffmpeg_render_video_clip(
                win_video, header_png, band_png, chunks,
                trim_start_local, trim_end_local, out_tmp,
                theme=theme, palette=palette,
            )
        except Exception as e:
            return {"ok": False, "error": f"ffmpeg render failed: {e!r}"[:120]}
        out_tmp.rename(out_path)

    return {
        "ok": True,
        "duration_sec": float(trim_end_local - trim_start_local),
        "yt_video_id": yt_video_id,
        "yt_video_title": yt_title,
        "method": method,
    }


def render_clip_for_insight(episode_id: str, insight_id: str,
                              *, force: bool = False,
                              audio_theme: str | None = None,
                              video_theme: str | None = None) -> dict:
    """Render an audio-with-graphic clip for the given insight on demand.

    Theme selection:
      • `audio_theme` and `video_theme` are optional string overrides
        (one of AUDIO_THEMES / VIDEO_THEMES keys). When None, a theme is
        deterministically picked by hashing (episode_id, insight_id), so
        re-renders of the same clip stay visually stable but different
        clips get different looks.
      • Theme is appended to the cache filename for non-default themes
        so multiple themed renders of the same insight can coexist on
        disk (used by the example-render scripts).

    Returns:
      {
        "ok": bool,
        "media_path": str (rel-to-ROOT, when ok),
        "duration_sec": float (when ok),
        "wall_s": float,
        "from_cache": bool,
        "audio_theme": str,
        "video_theme": str,
        "error": str | None,
      }
    """
    from .. import storage
    t0 = time.time()

    # Resolve themes. Auto-pick uses (episode_id, insight_id) so the same
    # clip keeps the same look across re-renders.
    a_theme: AudioTheme = pick_audio_theme(episode_id, insight_id, audio_theme)
    v_theme: VideoTheme = pick_video_theme(episode_id, insight_id, video_theme)

    # Cache filename: always include the (audio_theme, video_theme) so themed
    # variants of the same insight can live on disk side-by-side. The legacy
    # un-suffixed `<ep>__<ins>.mp4` filename predates the theme system and is
    # no longer written; existing files are simply ignored on cache lookup.
    out_clip = (OUT_DIR /
                f"{episode_id[:14]}__{insight_id[:14]}__a-{a_theme.id}__v-{v_theme.id}.mp4")
    # Sidecar tracks whether the cached MP4 was rendered from real YT video
    # ("youtube") or audio-cover-as-video-stream ("audio"). Without this,
    # cache hits used to default to "audio" in the engagement note, even
    # for files that were actually full video.
    src_sidecar = out_clip.with_suffix(".source")
    if out_clip.exists() and not force:
        try:
            duration = float(subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration",
                 "-of", "default=noprint_wrappers=1:nokey=1", str(out_clip)],
                capture_output=True, text=True, timeout=10,
            ).stdout.strip())
        except Exception:
            duration = 0.0
        cached_source = "audio"
        if src_sidecar.exists():
            try:
                cached_source = src_sidecar.read_text().strip() or "audio"
            except Exception:
                pass
        return {
            "ok": True,
            "media_path": str(out_clip.relative_to(ROOT)),
            "duration_sec": duration,
            "wall_s": round(time.time() - t0, 2),
            "from_cache": True,
            "media_source": cached_source,
            "audio_theme": a_theme.id,
            "video_theme": v_theme.id,
            "error": None,
        }

    with storage.connect(read_only=True) as con:
        ep_row = con.execute(
            "SELECT item_id, source_id, title, body, url, metrics, provenance "
            "FROM items WHERE item_id = ?",
            [episode_id],
        ).fetchone()
        if not ep_row:
            return {"ok": False, "error": "episode not found",
                    "wall_s": round(time.time() - t0, 2), "from_cache": False}
        ins_row = con.execute(
            """SELECT json_extract_string(metrics, '$.claim'),
                      json_extract_string(metrics, '$.source_quote'),
                      json_extract_string(metrics, '$.summary')
               FROM items WHERE item_id = ?""",
            [insight_id],
        ).fetchone()
        if not ins_row:
            return {"ok": False, "error": "insight not found",
                    "wall_s": round(time.time() - t0, 2), "from_cache": False}

    ep_metrics = ep_row[5]
    if isinstance(ep_metrics, str):
        try: ep_metrics = json.loads(ep_metrics)
        except Exception: ep_metrics = {}
    ep_metrics = ep_metrics or {}
    ep_provenance = ep_row[6]
    if isinstance(ep_provenance, str):
        try: ep_provenance = json.loads(ep_provenance)
        except Exception: ep_provenance = {}
    ep_provenance = ep_provenance or {}
    transcript = ep_row[3] or ""
    title = ep_row[2] or ""

    claim, quote, _summary = ins_row
    if not quote or len(quote) < 40:
        return {"ok": False, "error": "insight has no usable source_quote",
                "wall_s": round(time.time() - t0, 2), "from_cache": False}

    if len(transcript) < 5000 or not _has_timestamps(transcript):
        return {"ok": False, "error": "transcript too short or untimestamped",
                "wall_s": round(time.time() - t0, 2), "from_cache": False}

    audio_url = _resolve_audio_url(ep_row[4] or "", None, ep_metrics)
    if not audio_url:
        return {"ok": False, "error": "no resolvable audio_url",
                "wall_s": round(time.time() - t0, 2), "from_cache": False}

    located = _locate_quote_in_transcript(transcript, quote)
    if not located:
        return {"ok": False, "error": "quote not located in transcript",
                "wall_s": round(time.time() - t0, 2), "from_cache": False}
    start_sec, end_sec = located
    target_dur = end_sec - start_sec
    if target_dur < 15 or target_dur > 70:
        return {"ok": False, "error": f"target_dur out of bounds ({target_dur:.1f}s)",
                "wall_s": round(time.time() - t0, 2), "from_cache": False}

    PAD = 120.0
    show_name = ep_provenance.get("feed_title", "PODCAST") if isinstance(ep_provenance, dict) else "PODCAST"

    # Resolve the show's cover art + per-clip palette (bg, text, accent).
    # Read source's discovery_path JSON to find an itunes_id we can hit for
    # the cover URL. Falls back to DEFAULT_PALETTE when unavailable.
    source_id_for_cover = ep_row[1]
    src_dp_dict: dict | None = None
    try:
        with storage.connect(read_only=True) as con2:
            srow = con2.execute(
                "SELECT discovery_path FROM sources WHERE source_id = ?",
                [source_id_for_cover],
            ).fetchone()
        if srow and srow[0]:
            src_dp_dict = json.loads(srow[0]) if isinstance(srow[0], str) else srow[0]
    except Exception:
        src_dp_dict = None
    palette, cover_path = palette_for_episode(source_id_for_cover, src_dp_dict)

    # ── YT video path (preferred when source has a channel mapping) ───────
    # If the episode's source has a YouTube channel mapping, try to render
    # a real video clip from the matching YT video. Falls through to the
    # audio render below on any miss (no mapping, no video match, anti-bot
    # block, codec error, etc.) — same fallback semantics as the eager path.
    video_fail_reason: str | None = None
    if os.environ.get("LAZY_CLIP_VIDEO", "1") != "0":
        item_for_video = {
            "item_id": episode_id, "source_id": ep_row[1],
            "title": title,
        }
        v = _try_yt_video_render_to_path(
            item=item_for_video, source_quote=quote,
            start_sec_hint=start_sec, show_name=show_name,
            out_path=out_clip, theme=v_theme, palette=palette,
        )
        if v.get("ok"):
            # Persist the source so cache hits know this was real video.
            try:
                src_sidecar.write_text("youtube")
            except Exception:
                pass
            return {
                "ok": True,
                "media_path": str(out_clip.relative_to(ROOT)),
                "duration_sec": v["duration_sec"],
                "wall_s": round(time.time() - t0, 2),
                "from_cache": False,
                "media_source": "youtube",
                "yt_video_id": v.get("yt_video_id"),
                "audio_theme": a_theme.id,
                "video_theme": v_theme.id,
                "error": None,
            }
        # else: fall through to audio path; capture WHY for diagnostics
        video_fail_reason = (v.get("error") or "?")[:100]

    # ── Audio acquisition with episode-level word cache ──
    # Fast path: full-episode words already cached → skip download + Whisper.
    cached_full = _load_cached_audio_words(episode_id, "full")
    words: list[dict] | None = None
    quote_idx: int | None = None

    with tempfile.TemporaryDirectory(prefix=f"lclip_{episode_id[:12]}_") as tmpd:
        tmp = Path(tmpd)
        clip_audio = tmp / "clip.wav"

        if cached_full:
            words = cached_full
            quote_idx = _find_quote_word_index(words, quote)
            # If quote isn't in the cached words for some reason, fall through
            # to the wide-window path below.

        if quote_idx is None:
            try:
                _download_section(audio_url,
                                    max(0, start_sec - PAD),
                                    end_sec + PAD,
                                    clip_audio)
            except Exception as e:
                return {"ok": False,
                        "error": f"download failed (wide window): {e!r}"[:120],
                        "wall_s": round(time.time() - t0, 2), "from_cache": False}
            try:
                words_window = _whisper_words(clip_audio)
            except Exception as e:
                return {"ok": False,
                        "error": f"whisper failed (wide window): {e!r}"[:120],
                        "wall_s": round(time.time() - t0, 2), "from_cache": False}
            quote_idx = _find_quote_word_index(words_window, quote)
            if quote_idx is not None:
                words = words_window
                # NOTE: window-shifted timestamps are relative to the window
                # start (because we ffmpeg-cut [start-PAD, end+PAD]). We don't
                # cache these as "full" since they're not full-episode times.
            else:
                # Wide-window miss — fall back to full-episode Whisper.
                ep_dur_sec = 4500.0
                dur_str = ep_metrics.get("itunes_duration")
                if dur_str:
                    try:
                        parts = str(dur_str).strip().split(":")
                        if len(parts) == 3:
                            ep_dur_sec = float(int(parts[0])*3600 + int(parts[1])*60 + int(parts[2]))
                        elif len(parts) == 2:
                            ep_dur_sec = float(int(parts[0])*60 + int(parts[1]))
                        else:
                            ep_dur_sec = float(int(dur_str))
                    except Exception:
                        pass
                ep_dur_sec = min(ep_dur_sec, 4500.0)
                try:
                    _download_section(audio_url, 0.0, ep_dur_sec, clip_audio)
                except Exception as e:
                    return {"ok": False,
                            "error": f"download failed (full ep): {e!r}"[:120],
                            "wall_s": round(time.time() - t0, 2), "from_cache": False}
                try:
                    words_full = _whisper_words(clip_audio)
                except Exception as e:
                    return {"ok": False,
                            "error": f"whisper failed (full ep): {e!r}"[:120],
                            "wall_s": round(time.time() - t0, 2), "from_cache": False}
                quote_idx = _find_quote_word_index(words_full, quote)
                if quote_idx is None:
                    return {"ok": False,
                            "error": "quote not found in full-episode audio",
                            "wall_s": round(time.time() - t0, 2), "from_cache": False}
                words = words_full
                _save_cached_audio_words(episode_id, "full", words_full)

        # ── Trim, render ──
        ws_first = float(words[quote_idx]["start"])
        ws_last = ws_first + target_dur
        last_end = ws_first
        candidate_last = ws_last
        for w in words[quote_idx:]:
            if w["end"] > ws_first + target_dur + 5:
                break
            last_end = w["end"]
            wt = (w.get("word") or "").strip()
            if wt and wt[-1] in ".!?" and w["end"] >= ws_first + target_dur - 5:
                candidate_last = w["end"]
                break
        ws_last = max(candidate_last, last_end)
        if ws_last - ws_first < min(target_dur, 12.0):
            ws_last = min(ws_first + target_dur, words[-1]["end"])

        clip_dur = ws_last - ws_first
        if clip_dur < 12 or clip_dur > 70:
            return {"ok": False,
                    "error": f"clip duration out of bounds ({clip_dur:.1f}s)",
                    "wall_s": round(time.time() - t0, 2), "from_cache": False}

        # If we didn't already have audio on disk (cache hit path), download
        # the precise window now.
        if not clip_audio.exists() or clip_audio.stat().st_size == 0:
            try:
                # IMPORTANT: use the RETURNED actual_start as the offset, not
                # the requested start. _download_section pads the requested
                # range by ~1.5s on each end to give ffmpeg seek headroom,
                # so clip_audio's t=0 sits 1.5s earlier than the requested
                # start. Using the requested start as offset would put the
                # captions ~1.5s ahead of the audio.
                offset = _download_section(
                    audio_url, max(0, ws_first - 2.0), ws_last + 2.0, clip_audio,
                )
            except Exception as e:
                return {"ok": False,
                        "error": f"final-cut download failed: {e!r}"[:120],
                        "wall_s": round(time.time() - t0, 2), "from_cache": False}
            ws_first -= offset
            ws_last -= offset
            for w in words[quote_idx:]:
                w["start"] -= offset
                w["end"] -= offset

        trimmed = tmp / "trimmed.wav"
        subprocess.run(
            ["ffmpeg", "-y", "-ss", f"{ws_first:.3f}", "-to", f"{ws_last:.3f}",
             "-i", str(clip_audio), "-c:a", "pcm_s16le", str(trimmed)],
            check=True, capture_output=True,
        )

        base_png = tmp / "base.png"
        _build_base(
            cover_path=cover_path,
            show_name=show_name,
            episode_title=title[:120],
            hosts="",
            out_path=base_png,
            theme=a_theme,
            palette=palette,
        )
        # Slice to ONLY the in-window words. Without this, the words list
        # contains a mix of original-timeline timestamps (words[0..quote_idx-1])
        # and shifted-clip-timeline timestamps (words[quote_idx:]). The caption
        # renderer's `w["start"] >= trim_start` filter then matches words from
        # BOTH ranges, producing ghost captions overlaid from earlier in the
        # episode (e.g. "CHIEF BUSINESS OFFICER" stacked on top of the actual
        # clip's words). Slicing here makes the timeline unambiguous.
        words_in_win = words[quote_idx:]
        chunks = _render_caption_pngs(
            words_in_win, tmp / "captions",
            trim_start=ws_first, trim_end=ws_last,
            theme=a_theme,
            palette=palette,
        )
        if not chunks:
            return {"ok": False, "error": "no caption chunks",
                    "wall_s": round(time.time() - t0, 2), "from_cache": False}

        # Atomic write: render to tmp file, rename into place.
        out_clip_tmp = out_clip.with_suffix(".tmp.mp4")
        try:
            _ffmpeg_render(base_png, trimmed, chunks, out_clip_tmp,
                            theme=a_theme, palette=palette)
        except Exception as e:
            return {"ok": False, "error": f"ffmpeg render failed: {e!r}"[:120],
                    "wall_s": round(time.time() - t0, 2), "from_cache": False}
        out_clip_tmp.rename(out_clip)
        # Persist the source so cache hits know this was audio-cover.
        try:
            src_sidecar.write_text("audio")
        except Exception:
            pass

    return {
        "ok": True,
        "media_path": str(out_clip.relative_to(ROOT)),
        "duration_sec": round(clip_dur, 2),
        "wall_s": round(time.time() - t0, 2),
        "from_cache": False,
        "media_source": "audio",
        "audio_theme": a_theme.id,
        "video_theme": v_theme.id,
        # If we tried video first and fell through, surface the reason so
        # operators can see WHY we ended up here (was silent before).
        "video_fail_reason": video_fail_reason,
        "error": None,
    }


def _build_derivative(*, parent_item: dict, chosen_insight: dict,
                      hook_text: str, why_it_works: str,
                      media_path: str, duration_sec: float,
                      show_name: str = "",
                      sibling_insights: list[dict] | None = None,
                      attribution: dict | None = None):
    """Build a NormalizedItem child of the parent podcast item.

    The clip is the rendered version of `chosen_insight`. We record the link
    in metrics.derived_from_insight_id so the stream selector can suppress
    that insight when this clip surfaces (avoids posting both a video and a
    text post about the same claim).

    metrics.clip_full_context carries the chosen insight's full bundled body
    (TITLE + SUMMARY + INSIGHT, ~1500 chars) so the friction prompt can use
    it as the rich context — replacing the 200-char clip body that earlier
    versions of this extractor used.

    metrics.attribution carries speaker/host/guest names so the friction
    layer can produce posts that NAME the person speaking — the dominant
    real-Twitter clip-share pattern.

    metrics.sibling_insights carries 2–4 OTHER insights from the same episode
    (claim + summary only) so the friction layer has more conversational
    context than just the one chosen quote.
    """
    from ..adapters.base import NormalizedItem, ItemType

    parent_id = parent_item["item_id"]
    source_id = parent_item["source_id"]
    title = (parent_item.get("title") or "")[:140]

    insight_body = chosen_insight.get("body") or ""
    insight_id = chosen_insight.get("item_id")
    insight_native = chosen_insight.get("native_id")

    # Body kept short for stream-build/transport efficiency — the friction
    # layer reads metrics.clip_full_context for the rich context instead.
    hook = hook_text.strip()
    why = why_it_works.strip()
    body = (
        f"PODCAST CLIP — {title}\n\n"
        f"QUOTE: {hook}\n\n"
        f"CONTEXT: {why}"
    )

    # Trim sibling insights to claim only — small payload for the stream
    # JSONL and the friction prompt. We drop the chosen insight from the
    # list (it's already in clip_full_context) and cap at 4 entries.
    siblings_clean: list[dict] = []
    episode_summary = ""
    for s in (sibling_insights or []):
        if not isinstance(s, dict): continue
        # Episode summary is the same across all of an episode's insights;
        # grab the first non-empty one we see.
        if not episode_summary:
            es = ((s.get("metrics") or {}).get("episode_summary") or "").strip()
            if es:
                episode_summary = es[:800]
        if s.get("item_id") == insight_id: continue
        claim = (s.get("claim") or "").strip()
        if not claim: continue
        siblings_clean.append({
            "claim": claim[:300],
            "kind": (s.get("kind") or "")[:40],
        })
        if len(siblings_clean) >= 4: break

    attribution = attribution or {}

    native_id = f"{parent_id}:clip:0"
    return NormalizedItem(
        item_id=NormalizedItem.make_id(source_id, native_id),
        source_id=source_id,
        native_id=native_id,
        item_type=ItemType("post"),
        parent_item_id=parent_id,
        title=title,
        body=body,
        url="",
        published_at=parent_item.get("published_at"),
        metrics={
            "is_extracted_clip": True,
            "parent_episode_title": title,
            "show_name": show_name or "",
            "hook_text": hook,
            "why_it_works": why,
            # New: link to the insight this clip renders. Stream-build's
            # de-dup uses this to suppress the underlying insight.
            "derived_from_insight_id": insight_id,
            "derived_from_insight_native_id": insight_native,
            # New: full insight bundle for the friction prompt to use as
            # `item_body` instead of the short clip body.
            "clip_full_context": insight_body[:2000],
            # New (Phase A): structured attribution for the CLIP CARD that
            # the friction prompt renders. All fields nullable; downstream
            # consumers degrade gracefully when absent.
            "attribution": {
                "named_speaker": attribution.get("named_speaker"),
                "speaker_role": attribution.get("speaker_role", "unknown"),
                "host_names": attribution.get("host_names") or [],
                "guest_names": attribution.get("guest_names") or [],
                "show_clean_name": attribution.get("show_clean_name") or show_name or "",
            },
            # New (Phase A): sibling insights from the same episode — gives
            # the friction prompt a sense of what *else* the conversation
            # covered, beyond just the one chosen quote.
            "sibling_insights": siblings_clean,
            "episode_summary": episode_summary,
            "media": {
                "kind": "video_clip",   # audio-with-graphic served as MP4
                "path": media_path,
                "duration_sec": round(duration_sec, 2),
                "poster": None,
            },
        },
        provenance={
            "adapter": "podcast_clip_extractor",
            "schema_version": "v3",   # v3 = insight-derived + attribution
            "fetched_at": datetime.now(timezone.utc).isoformat(),
        },
    )


def _persist_derivative(item) -> None:
    """Persist via the same _persist_items path that substack_insights uses."""
    from .. import storage
    from ..ingest import _persist_items
    with storage.connect() as con:
        _persist_items(con, [item], item.source_id)
        con.commit()


# ── CLI ────────────────────────────────────────────────────────────────────────

def _eligible_items(con, limit: int) -> list[dict]:
    """Find recent podcast items eligible for clip rendering.

    Eligibility (the insight-driven path adds a new requirement):
      - body length >= 15000 chars: rough cutoff for real transcripts. Show-
        notes pages typically max out around 3-8k chars; full episode
        transcripts are 30-60k+ chars.
      - body must contain HH:MM:SS markers — needed to map a chosen insight's
        source_quote back to a timestamp via string match.
      - URL must look audio-resolvable.
      - At least one insight child (provenance.adapter='podcast_insights_v2')
        — the picker chooses among these, so episodes without insights are
        ineligible until the insights extractor runs.
      - No existing clip child (idempotent).
    """
    rows = con.execute(
        """
        SELECT i.item_id, i.source_id, i.title, i.body, i.url, i.published_at,
               i.provenance, i.metrics
        FROM items i
        WHERE i.source_id LIKE 'podcast:%'
          AND length(i.body) >= 15000
          AND regexp_matches(i.body, '\d{1,2}:\d{2}:\d{2}|\d{2}:\d{2}\s')
          AND (
            coalesce(i.url, '') != ''
            OR json_extract_string(i.metrics, '$.audio_url') IS NOT NULL
          )
          -- first_seen_at: when this item was first inserted (immutable
          -- after INSERT). Use this rather than captured_at because the
          -- ingest pipeline bumps captured_at on every re-encounter,
          -- which makes a 14-day captured_at window match every podcast
          -- item ever seen. See world_context/ingest.py and
          -- world_context/storage.py for the column semantics.
          AND i.first_seen_at > now() - INTERVAL 14 DAYS
          -- Must have insights to pick from (the new picking pool).
          AND EXISTS (
              SELECT 1 FROM items ins
              WHERE ins.parent_item_id = i.item_id
                AND json_extract_string(ins.provenance, '$.adapter') = 'podcast_insights_v2'
                AND json_extract_string(ins.metrics, '$.is_extracted_insight') = 'true'
          )
          -- No existing clip child (idempotent re-runs).
          AND NOT EXISTS (
              SELECT 1 FROM items c
              WHERE c.parent_item_id = i.item_id
                AND c.provenance LIKE '%podcast_clip_extractor%'
          )
        ORDER BY i.published_at DESC NULLS LAST
        LIMIT ?
        """,
        [limit],
    ).fetchall()
    out = []
    for r in rows:
        out.append({
            "item_id": r[0], "source_id": r[1], "title": r[2], "body": r[3],
            "url": r[4], "published_at": r[5], "provenance": r[6],
            "metrics": r[7],
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--item-id", help="run on a specific item only")
    ap.add_argument("--dry-run", action="store_true",
                    help="pick only; don't render or persist")
    args = ap.parse_args()

    from .. import storage
    with storage.connect(read_only=True) as con:
        if args.item_id:
            r = con.execute(
                "SELECT item_id, source_id, title, body, url, published_at, "
                "provenance, metrics "
                "FROM items WHERE item_id = ?", [args.item_id],
            ).fetchone()
            if not r:
                print(f"item not found: {args.item_id}", file=sys.stderr); sys.exit(1)
            items = [{
                "item_id": r[0], "source_id": r[1], "title": r[2], "body": r[3],
                "url": r[4], "published_at": r[5], "provenance": r[6],
                "metrics": r[7],
            }]
        else:
            items = _eligible_items(con, args.limit)

    print(f"processing {len(items)} podcast items (dry_run={args.dry_run})")
    n_ok = 0
    for item in items:
        res = extract_clip_for_item(item, render_video=not args.dry_run)
        status = "OK " if res.ok else "SKIP"
        print(f"  {status} {item['item_id'][:16]} · {res.note}")
        if res.ok:
            n_ok += 1
    print(f"\ndone: {n_ok}/{len(items)} clips shipped")


if __name__ == "__main__":
    main()
