"""
Per-source YouTube channel resolver for podcast feeds.

For every active podcast source, attempt to find its official YouTube channel
exactly once. The result is persisted on `sources.notes.youtube`:

    {
      "youtube": {
        "channel_id": "UC...",          # null if no match
        "channel_title": "...",          # the YouTube channel's display title
        "handle": "lexfridman",          # without the @
        "method": "registry|hardcoded|search+llm|none",
        "resolved_at": "2026-05-05T...",
        "reason": "..."                  # short explanation for audit
      }
    }

Resolution order:
  1. Hardcoded map in `podcast_yt_fallback.YOUTUBE_CHANNEL_MAP`         (free)
  2. Registry from `data/yt_channels.json`                              (free)
  3. YouTube search-scrape → top-N channel candidates                   (free)
     → Gemini 2.5 Flash validates: which one (if any) is the official  ($)
        channel for this show? PASS unless confident.

Idempotent: re-runs skip sources whose `notes.youtube` is already set,
unless --force is passed. PASS results are also persisted (so we don't
retry shows that genuinely have no YouTube channel).

Cost: ~$0.40 to backfill all 1,365 active sources at Gemini Flash rates.
~30-60 min wall time at concurrency=4 (rate-limited by YT search).

Run:
  python -m world_context.discovery.podcast_yt_channel_resolver --backfill-all
  python -m world_context.discovery.podcast_yt_channel_resolver --source-id <id>
  python -m world_context.discovery.podcast_yt_channel_resolver --backfill-all --force
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import httpx

from .. import storage, config


UA = "Mozilla/5.0 (compatible; ai-social-research/0.2; +podcast-yt-channel-resolver)"

# Cost per call at Gemini 2.5 Flash pricing
_GEMINI_INPUT_USD_PER_M = 0.30
_GEMINI_OUTPUT_USD_PER_M = 2.50


# ──────────────────────────────────────────────────────────────────
#  Search: top-N channel candidates for a query
# ──────────────────────────────────────────────────────────────────

def _extract_channel_candidates(html: str, max_n: int = 5) -> list[dict]:
    """Pull up to max_n channelRenderer blocks from YT search HTML.

    YouTube doesn't expose a public API; this scrapes the search-results page.
    The HTML is generated dynamically so the JSON-in-script ordering is
    unstable, but `channelRenderer` blocks are individually parseable with
    permissive regex. We extract: channelId, title, handle, subscribers,
    description snippet.
    """
    candidates: list[dict] = []
    seen_ids: set[str] = set()
    # Each channelRenderer is a JSON object — we don't try to fully parse it,
    # just extract the fields we need from inside it.
    for m in re.finditer(
        r'"channelRenderer":\{(.{50,3000}?)\}(?=\s*,\s*"|\s*\])',
        html, re.S,
    ):
        block = m.group(1)
        cid_m = re.search(r'"channelId":"(UC[A-Za-z0-9_-]{22})"', block)
        if not cid_m or cid_m.group(1) in seen_ids:
            continue
        title_m = re.search(r'"title":\{"simpleText":"([^"\\]+)"', block)
        if not title_m:
            continue
        handle_m = re.search(r'"canonicalBaseUrl":"(/@[^"]+)"', block)
        subs_m = re.search(
            r'"subscriberCountText":\{"simpleText":"([^"]+)"', block,
        )
        desc_m = re.search(
            r'"descriptionSnippet":\{"runs":\[\{"text":"([^"\\]+)"', block,
        )
        candidates.append({
            "channel_id": cid_m.group(1),
            "title": title_m.group(1),
            "handle": (handle_m.group(1).lstrip("/@") if handle_m else None),
            "subscribers": subs_m.group(1) if subs_m else None,
            "description": (desc_m.group(1)[:300] if desc_m else None),
        })
        seen_ids.add(cid_m.group(1))
        if len(candidates) >= max_n:
            break
    return candidates


def _yt_search_channels(query: str, *, client: httpx.Client,
                          max_n: int = 5) -> list[dict]:
    """Run a YouTube channel-only search and return up to max_n candidates."""
    if not query:
        return []
    # &sp=EgIQAg%253D%253D filters to channels only
    url = (f"https://www.youtube.com/results?search_query="
           f"{httpx.URL('?q=' + query).query.decode().split('=', 1)[1]}"
           f"&sp=EgIQAg%253D%253D")
    try:
        r = client.get(url, headers={"User-Agent": UA, "Accept-Language": "en"},
                       timeout=15)
        if r.status_code != 200:
            return []
        return _extract_channel_candidates(r.text, max_n=max_n)
    except Exception:
        return []


def _yt_search_videos(query: str, *, max_n: int = 8,
                        timeout_s: int = 30) -> list[dict]:
    """Run a YouTube video-search via yt-dlp and return up to max_n candidates.

    yt-dlp's `ytsearchN:` query is far more reliable than scraping the HTML
    search page (no flaky regex over nested-brace JSON). Returns dicts with
    video_id, title, channel_id, channel_title. Drops collab videos
    (channel_id="NA") since their owner is ambiguous."""
    import subprocess
    if not query:
        return []
    try:
        proc = subprocess.run(
            ["yt-dlp", f"ytsearch{max_n}:{query}",
             "--flat-playlist", "--no-warnings", "--quiet",
             "--print", "%(id)s\t%(title)s\t%(channel_id)s\t%(channel)s"],
            capture_output=True, text=True, timeout=timeout_s,
        )
    except Exception:
        return []
    if proc.returncode != 0:
        return []
    out: list[dict] = []
    for line in proc.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) < 4:
            continue
        vid, title, cid, cname = parts[0].strip(), parts[1], parts[2].strip(), parts[3]
        if not vid or not cid or cid == "NA":
            continue
        out.append({
            "video_id": vid,
            "title": title[:240],
            "channel_id": cid,
            "channel_title": (cname[:120] if cname else None),
        })
    return out


def _yt_channel_recent_videos(channel_id: str, *, max_n: int = 15,
                                timeout_s: int = 30) -> list[dict]:
    """Fetch the most-recent N videos uploaded by `channel_id`.

    Used by the reverse-verify step: once we have a candidate channel, we
    pull its actual recent uploads and check how many overlap our RSS
    episodes. This is a much stronger ownership signal than channel-name
    matching."""
    import subprocess
    if not channel_id:
        return []
    try:
        proc = subprocess.run(
            ["yt-dlp",
             f"https://www.youtube.com/channel/{channel_id}/videos",
             "--flat-playlist", "--no-warnings", "--quiet",
             "--print", "%(id)s\t%(title)s",
             "-I", f"1:{max_n}"],
            capture_output=True, text=True, timeout=timeout_s,
        )
    except Exception:
        return []
    if proc.returncode != 0:
        return []
    out: list[dict] = []
    for line in proc.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) >= 2 and parts[0].strip():
            out.append({"video_id": parts[0].strip(),
                          "title": parts[1][:240]})
    return out


def _is_topic_channel(channel_title: str | None) -> bool:
    """YouTube Music auto-generates `<artist> - Topic` channels. They're
    audio-only with thumbnail; useless for video clip rendering. Skip."""
    if not channel_title:
        return False
    return channel_title.strip().lower().endswith(" - topic")


def _reverse_verify(rss_titles: list[str],
                     channel_videos: list[dict]) -> tuple[int, list[dict]]:
    """For each RSS title, check whether the channel has a video with a
    similar title. Returns (n_matches, evidence_list). One RSS title can
    match at most one YT video (we take the highest-similarity hit)."""
    matches = 0
    evidence: list[dict] = []
    for rss_t in rss_titles:
        best_sim = 0.0
        best_v = None
        for v in channel_videos:
            sim = _title_jaccard(rss_t, v["title"])
            if sim > best_sim:
                best_sim = sim
                best_v = v
        if best_v and best_sim >= 0.3:
            matches += 1
            evidence.append({
                "rss_title": rss_t,
                "yt_title": best_v["title"],
                "yt_video_id": best_v["video_id"],
                "similarity": round(best_sim, 2),
            })
    return matches, evidence


def _normalize_text(s: str) -> str:
    """Normalize unicode quotes/dashes to ASCII so search queries don't
    fragment "OpenAI's" into "OpenAI s"."""
    if not s:
        return ""
    return (s.replace("’", "'").replace("‘", "'")
             .replace("“", '"').replace("”", '"')
             .replace("—", " ").replace("–", " "))


# Words to drop before computing title similarity. Generic English noise +
# generic podcast-noise that adds spurious overlap without identifying content.
_STOP_TOKENS = frozenset({
    "the", "and", "with", "for", "from", "this", "that", "what", "when",
    "where", "who", "why", "how", "are", "you", "your", "our", "his", "her",
    "ep", "episode", "podcast", "show", "interview", "feat", "featuring",
    "of", "in", "on", "at", "to", "is", "as", "an", "or", "vs", "via",
    "into", "out", "up", "us", "it", "its", "be", "we", "do", "did",
})


def _title_jaccard(a: str, b: str) -> float:
    """Word-set Jaccard over normalized content tokens. Drops stopwords and
    one-char tokens so the score actually reflects content overlap (not
    grammar overlap). Smart quotes are normalized first."""
    def _toks(s):
        s = _normalize_text(s).lower()
        return set(t for t in re.findall(r"[a-z0-9]+", s)
                   if len(t) >= 3 and t not in _STOP_TOKENS)
    ta, tb = _toks(a), _toks(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _channel_name_match(show_name: str, channel_title: str) -> float:
    """Token-set similarity between podcast show name and YT channel name.

    Returns min(show_coverage, channel_coverage). High only when BOTH names
    share most of their content tokens — not when one is just a substring
    of the other.

    Catches false positives like:
      "Marketplace" vs "Virginia's Insurance Marketplace": show_cov=1.0 but
        channel_cov=0.33 → final 0.33 (correctly low)
      "Founders Talk" vs "The Talk":      show_cov=0.5 but
        channel_cov=1.0 → final 0.5 (correctly low)
    Preserves true matches:
      "Hard Fork" vs "Hard Fork":           1.0/1.0 → 1.0 ✓
      "Talk Python To Me" vs "Talk Python": 1.0/1.0 → 1.0 ✓
      "Knowledge Project" vs "Knowledge Project Podcast": 1.0/0.67 → 0.67 ✓"""
    def _toks(s):
        s = _normalize_text(s).lower()
        return set(t for t in re.findall(r"[a-z0-9]+", s)
                   if len(t) >= 2 and t not in _STOP_TOKENS)
    ts, tc = _toks(show_name), _toks(channel_title)
    if not ts or not tc:
        return 0.0
    inter = ts & tc
    if not inter:
        return 0.0
    show_cov = len(inter) / len(ts)
    channel_cov = len(inter) / len(tc)
    return min(show_cov, channel_cov)


def _show_distinctive_token_count(show_name: str) -> int:
    """Number of content tokens in the show name (used to gauge how much
    confidence the cn match deserves — 1-token shows are ambiguous)."""
    s = _normalize_text(show_name).lower()
    return len(set(t for t in re.findall(r"[a-z0-9]+", s)
                   if len(t) >= 3 and t not in _STOP_TOKENS))


def _is_generic_title(title: str) -> bool:
    """True if a title is too generic to use as a YT search anchor.

    Examples we want to skip: "Episode 247", "#15", "Ep. 88: ", numeric-only,
    very short titles. These match too many unrelated videos."""
    if not title or len(title.strip()) < 14:
        return True
    t = title.strip().lower()
    # "ep 247", "episode #88", "#15:", etc. — purely sequential markers
    if re.fullmatch(r"(ep(isode)?\.?|#)?\s*\d+\s*[:\-]?\s*", t):
        return True
    # Mostly digits / punctuation
    word_chars = sum(1 for ch in t if ch.isalpha())
    if word_chars < 8:
        return True
    return False


# ──────────────────────────────────────────────────────────────────
#  LLM validation
# ──────────────────────────────────────────────────────────────────

_LLM_PROMPT = """You are validating a YouTube channel match for a podcast.

PODCAST:
  display_name: "{display_name}"
  feed_url: "{feed_url}"

YOUTUBE SEARCH RETURNED THESE CANDIDATE CHANNELS:
{candidates_block}

Which (if any) is the OFFICIAL YouTube channel for this exact podcast?

False positives are worse than misses — PASS unless you're confident this is the same show.
A "podcast clip" channel curated by a fan is NOT the official channel.
A channel called "X Highlights" is NOT the official channel for "X Show".
A channel for the SHOW (not just the host's personal channel) is preferred when both exist.
Mismatched language / region almost always means PASS.

Output JSON only:
  PICK case: {{"index": <0-based int from above>, "reason": "<one short sentence>"}}
  PASS case: {{"pass": true, "reason": "<one short sentence>"}}
"""


def _format_candidates_block(candidates: list[dict]) -> str:
    lines = []
    for i, c in enumerate(candidates):
        title = c.get("title") or "?"
        handle = c.get("handle") or "?"
        subs = c.get("subscribers") or "? subs"
        desc = c.get("description") or ""
        lines.append(
            f"[{i}] {title}  (@{handle}, {subs})\n    {desc[:240]}"
        )
    return "\n".join(lines)


@dataclass
class _LLMResult:
    decision: str            # "pick" | "pass" | "error"
    pick_index: int | None
    reason: str
    tokens_in: int = 0
    tokens_out: int = 0


def _llm_validate(*, display_name: str, feed_url: str,
                   candidates: list[dict], gemini_client) -> _LLMResult:
    from google.genai import types
    if not candidates:
        return _LLMResult("pass", None, "no search candidates")
    prompt = _LLM_PROMPT.format(
        display_name=display_name or "(unknown)",
        feed_url=feed_url or "(unknown)",
        candidates_block=_format_candidates_block(candidates),
    )
    try:
        resp = gemini_client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[prompt],
            config=types.GenerateContentConfig(
                thinking_config=types.ThinkingConfig(thinking_budget=0),
                response_mime_type="application/json",
                max_output_tokens=300,
            ),
        )
    except Exception as e:
        return _LLMResult("error", None, f"llm error: {e!r}"[:200])
    text = (resp.text or "").strip()
    try:
        obj = json.loads(text)
    except Exception:
        return _LLMResult("error", None, f"bad json: {text[:120]}")
    um = getattr(resp, "usage_metadata", None)
    t_in = (um.prompt_token_count if um else 0) or 0
    t_out = (um.candidates_token_count if um else 0) or 0
    if obj.get("pass"):
        return _LLMResult("pass", None, str(obj.get("reason", ""))[:300],
                            tokens_in=t_in, tokens_out=t_out)
    idx = obj.get("index")
    if not isinstance(idx, int) or idx < 0 or idx >= len(candidates):
        return _LLMResult("error", None,
                            f"invalid index in {obj!r}", t_in, t_out)
    return _LLMResult("pick", idx, str(obj.get("reason", ""))[:300],
                        tokens_in=t_in, tokens_out=t_out)


# ──────────────────────────────────────────────────────────────────
#  Resolver
# ──────────────────────────────────────────────────────────────────

@dataclass
class ResolveOutcome:
    source_id: str
    display_name: str
    method: str            # "hardcoded" | "registry" | "search+llm" | "none"
    channel_id: str | None
    channel_title: str | None
    handle: str | None
    reason: str
    cost_usd: float = 0.0


def _check_hardcoded_and_registry(display_name: str) -> tuple[str, str | None]:
    """Returns (method, channel_id) using existing podcast_yt_fallback resolvers.
    `method` is "hardcoded", "registry", or "" if no hit."""
    from . import podcast_yt_fallback as ytf
    name = (display_name or "").lower()
    if not name or name.startswith("substack-podcast:"):
        return ("", None)
    keys: list[tuple[int, str, str, str]] = []
    sources_with_method = [
        ("hardcoded", ytf.YOUTUBE_CHANNEL_MAP),
        ("registry",  ytf._load_yt_channels_json()),
    ]
    for method, src in sources_with_method:
        for k, v in src.items():
            pat = r"(?:^|[^a-z0-9])" + re.escape(k) + r"(?:[^a-z0-9]|$)"
            if re.search(pat, name):
                if len(k) / max(len(name), 1) >= 0.20 or len(k) >= 8:
                    keys.append((len(k), k, v, method))
    if not keys:
        return ("", None)
    keys.sort(reverse=True)
    return (keys[0][3], keys[0][2])


_SINGLE_VOTE_LLM_PROMPT = """A YouTube channel might host this podcast — confirm or reject.

PODCAST: "{display_name}"

EVIDENCE (1 episode of this podcast appears to be on YouTube):
  Podcast episode title: "{ep_title}"
  YouTube video title:   "{yt_title}"
  Hosting channel:       "{channel_title}" (channel_id={channel_id})

This is ONE matching episode. Possibilities:
  (a) This is the official channel and the show usually has its episodes here.
  (b) Coincidence — the channel hosts a video about the same topic / interview but isn't the podcast.
  (c) A clip channel that re-uploads one episode.

Output JSON only:
  CONFIRM: {{"confirm": true,  "reason": "<one short sentence>"}}
  REJECT:  {{"confirm": false, "reason": "<one short sentence>"}}

Default to REJECT unless the channel name strongly suggests it's the podcast's own channel."""


def _llm_confirm_single_vote(*, display_name: str, evidence: dict,
                              channel_id: str, channel_title: str,
                              gemini_client) -> tuple[bool, str, int, int]:
    """Yes/no confirmation for a 1-vote cross-match. Returns
    (confirmed, reason, tokens_in, tokens_out). On error, returns (False, ...)
    — i.e. defaults to reject."""
    from google.genai import types
    prompt = _SINGLE_VOTE_LLM_PROMPT.format(
        display_name=display_name,
        ep_title=evidence["ep_title"][:160],
        yt_title=evidence["yt_title"][:160],
        channel_title=channel_title or "(unknown)",
        channel_id=channel_id,
    )
    try:
        resp = gemini_client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[prompt],
            config=types.GenerateContentConfig(
                thinking_config=types.ThinkingConfig(thinking_budget=0),
                response_mime_type="application/json",
                max_output_tokens=200,
            ),
        )
    except Exception as e:
        return (False, f"llm error: {e!r}"[:200], 0, 0)
    text = (resp.text or "").strip()
    try:
        obj = json.loads(text)
    except Exception:
        return (False, f"bad json: {text[:120]}", 0, 0)
    um = getattr(resp, "usage_metadata", None)
    t_in = (um.prompt_token_count if um else 0) or 0
    t_out = (um.candidates_token_count if um else 0) or 0
    return (bool(obj.get("confirm")), str(obj.get("reason", ""))[:300], t_in, t_out)


def _fetch_recent_episode_titles(source_id: str, *, max_titles: int = 6) -> list[str]:
    """Pull up to max_titles recent non-generic episode titles for a source."""
    with storage.connect(read_only=True) as con:
        rows = con.execute(
            """SELECT title FROM items
               WHERE source_id = ?
                 AND title IS NOT NULL AND title != ''
                 AND item_type = 'episode_note'
               ORDER BY published_at DESC NULLS LAST
               LIMIT ?""",
            [source_id, max_titles * 3],  # over-fetch to allow filter
        ).fetchall()
    out: list[str] = []
    seen: set[str] = set()
    for (t,) in rows:
        if _is_generic_title(t) or t in seen:
            continue
        out.append(t)
        seen.add(t)
        if len(out) >= max_titles:
            break
    return out


def resolve_via_simple_search(*, source_id: str, display_name: str,
                                gemini_client) -> ResolveOutcome | None:
    """Alternate, simpler approach: ytsearch '<show> podcast', tally channels
    in the top 15 video results, take the most-frequent one, verify by
    reverse-check against our recent RSS episodes.

    Idea: skip episode-title cross-match entirely and trust YT's name+podcast
    search to surface the right channel. Cheaper than the multi-search
    cross-match (1-2 yt-dlp calls vs 3-5)."""
    if not display_name or display_name.lower().startswith("substack-podcast:"):
        return None

    dn_for_query = display_name.replace("'", "").replace("’", "")
    # Try "<show> podcast" first; fall back to bare name if empty.
    videos = _yt_search_videos(f"{dn_for_query} podcast", max_n=15)
    if not videos:
        videos = _yt_search_videos(dn_for_query, max_n=15)
    if not videos:
        return None

    from collections import Counter
    channel_counts: Counter = Counter()
    channel_titles: dict[str, str] = {}
    for v in videos:
        cid = v["channel_id"]
        ctitle = v.get("channel_title")
        if _is_topic_channel(ctitle):
            continue
        channel_counts[cid] += 1
        if ctitle and not channel_titles.get(cid):
            channel_titles[cid] = ctitle

    if not channel_counts:
        return None

    # Pick top channel by search-result appearance count, tie-break by cn.
    def _rank(cid):
        return (channel_counts[cid],
                _channel_name_match(display_name, channel_titles.get(cid, "")))
    ranked = sorted(channel_counts.keys(), key=_rank, reverse=True)
    top_cid = ranked[0]
    top_count = channel_counts[top_cid]
    cn = _channel_name_match(display_name, channel_titles.get(top_cid, ""))

    # Reverse verify
    titles = _fetch_recent_episode_titles(source_id, max_titles=5)
    recent = _yt_channel_recent_videos(top_cid, max_n=15)
    if titles and recent:
        n_matches, _ev = _reverse_verify(titles, recent)
    else:
        n_matches = 0

    # Decision rules — simpler than the cross-match path:
    if n_matches >= 2:
        return ResolveOutcome(
            source_id=source_id, display_name=display_name,
            method="search_then_back", channel_id=top_cid,
            channel_title=channel_titles.get(top_cid), handle=None,
            reason=(f"channel ranked #1 in '<show> podcast' search "
                    f"({top_count}/15 results); reverse-verified "
                    f"{n_matches} of {len(titles or [])} recent episodes"),
        )
    if top_count >= 5 and cn >= 0.5:
        return ResolveOutcome(
            source_id=source_id, display_name=display_name,
            method="search_then_back", channel_id=top_cid,
            channel_title=channel_titles.get(top_cid), handle=None,
            reason=(f"channel dominates search results ({top_count}/15) "
                    f"with cn={cn:.2f}"),
        )
    if top_count >= 3 and cn >= 0.7:
        return ResolveOutcome(
            source_id=source_id, display_name=display_name,
            method="search_then_back", channel_id=top_cid,
            channel_title=channel_titles.get(top_cid), handle=None,
            reason=(f"channel appears {top_count}/15 in search + cn={cn:.2f}"),
        )

    # Borderline — LLM yes/no
    if top_count >= 2 or n_matches >= 1:
        evidence = {
            "ep_title": titles[0] if titles else "",
            "yt_title": (channel_titles.get(top_cid) or "")[:140],
            "yt_video_id": "",
            "similarity": cn,
        }
        confirm, llm_reason, t_in, t_out = _llm_confirm_single_vote(
            display_name=display_name, evidence=evidence,
            channel_id=top_cid, channel_title=channel_titles.get(top_cid, ""),
            gemini_client=gemini_client,
        )
        cost = (t_in * _GEMINI_INPUT_USD_PER_M / 1_000_000
                + t_out * _GEMINI_OUTPUT_USD_PER_M / 1_000_000)
        if confirm:
            return ResolveOutcome(
                source_id=source_id, display_name=display_name,
                method="search_then_back+llm_confirm", channel_id=top_cid,
                channel_title=channel_titles.get(top_cid), handle=None,
                reason=(f"top search channel appeared {top_count}/15 + "
                        f"reverse_matches={n_matches} + LLM confirmed: {llm_reason}"),
                cost_usd=cost,
            )
        return ResolveOutcome(
            source_id=source_id, display_name=display_name,
            method="none", channel_id=None, channel_title=None, handle=None,
            reason=f"search_then_back: LLM rejected — {llm_reason}",
            cost_usd=cost,
        )

    return None


def _collect_candidate_channels(*, display_name: str, titles: list[str],
                                  ) -> dict[str, dict]:
    """Run forward video searches over RSS episode titles + a channel-name
    search on the show name. Return all candidate channels with metadata.

    candidates: cid → {channel_title, forward_appearances (set of ep_idxs),
                        strong_match_eps (set of ep_idxs with sim≥0.4)}."""
    candidates: dict[str, dict] = {}

    def _add(cid: str, ctitle: str | None, ep_idx: int | None,
             sim: float | None):
        if cid not in candidates:
            candidates[cid] = {
                "channel_title": ctitle,
                "forward_appearances": set(),
                "strong_match_eps": set(),
            }
        if ctitle and not candidates[cid]["channel_title"]:
            candidates[cid]["channel_title"] = ctitle
        if ep_idx is not None:
            candidates[cid]["forward_appearances"].add(ep_idx)
            if sim is not None and sim >= 0.4:
                candidates[cid]["strong_match_eps"].add(ep_idx)

    dn_for_query = display_name.replace("'", "").replace("’", "")

    # 1. Forward video searches over up to 3 RSS episode titles
    for ep_idx, ep_title in enumerate(titles[:3]):
        ep_norm = _normalize_text(ep_title).replace("'", "")
        clean = re.sub(r"[^\w\s]", " ", ep_norm)
        clean = re.sub(r"\s+", " ", clean).strip()
        toks = [t for t in clean.split()
                if len(t) >= 3
                and t.lower() not in _STOP_TOKENS
                # Drop pure-digit tokens like "181", "2024" — episode numbers
                # and years are non-discriminative noise that narrows YT
                # search to nothing or unrelated content.
                and not t.isdigit()]
        clean_short = " ".join(toks[:3])
        if not clean_short:
            continue
        query = f'{dn_for_query} {clean_short}'[:100]
        videos = _yt_search_videos(query, max_n=6)
        if not videos:
            videos = _yt_search_videos(
                f'{dn_for_query} {" ".join(toks[:2])}'[:80], max_n=6,
            )
        for v in videos:
            cid = v["channel_id"]
            ctitle = v.get("channel_title")
            if _is_topic_channel(ctitle):
                continue  # Skip YT Music auto-generated topic channels.
            sim = _title_jaccard(ep_title, v["title"])
            _add(cid, ctitle, ep_idx, sim)

    # 1b. Additional forward search using "<show> podcast" — surfaces shows
    # where the official channel includes the word "Podcast" in its title
    # (Disorder Podcast, etc.) but loses to other content under the bare
    # show-name query.
    extra_videos = _yt_search_videos(f'{dn_for_query} podcast', max_n=6)
    for v in extra_videos:
        cid = v["channel_id"]
        ctitle = v.get("channel_title")
        if _is_topic_channel(ctitle):
            continue
        _add(cid, ctitle, None, None)

    # 2. Channel-name search on the show name itself. Catches cases where
    # forward search misses (RSS titles too generic / show splits episodes
    # on YT under different titles). Limit to top 5 candidates.
    import httpx
    try:
        with httpx.Client(timeout=15, follow_redirects=True) as cl:
            cn_candidates = _yt_search_channels(dn_for_query, client=cl, max_n=5)
    except Exception:
        cn_candidates = []
    for c in cn_candidates:
        if _is_topic_channel(c.get("title")):
            continue
        _add(c["channel_id"], c.get("title"), None, None)

    return candidates


def _resolve_via_episode_match(*, source_id: str, display_name: str,
                                gemini_client,
                                titles: list[str] | None = None,
                                ) -> ResolveOutcome | None:
    """Resolve a YT channel for a podcast via two-stage cross-match.

    Stage 1 (forward): Search YT for episode titles + channel-search the show
                       name. Both produce candidate channels.
    Stage 2 (reverse): For each candidate, fetch its recent video list and
                       check how many overlap our RSS episode titles.

    The reverse step is the decisive ownership signal — a channel that
    actually hosts the show's episodes will score highly regardless of
    channel name or YT search ranking. SE Radio episodes on IEEE's channel,
    Disorder episodes on a non-Topic channel, etc. all surface this way.

    Match decision:
      * reverse_matches ≥ 2 (ideally 3+): MATCH, score is reverse-match-count
      * tie-break: prefer channels with higher channel_name_match
        (so dedicated 'Decoder' channel wins over parent-org 'The Verge')
      * <2 reverse matches: PASS (legacy fallback may still try)"""
    if titles is None:
        titles = _fetch_recent_episode_titles(source_id)
    if not titles:
        return None

    candidates = _collect_candidate_channels(
        display_name=display_name, titles=titles,
    )
    if not candidates:
        return None

    # Pick top ~6 candidates to reverse-verify. Order: forward appearances
    # first (more evidence), tie-break by channel-name-match (so dedicated
    # show channels rank above parent-org channels).
    def _pre_rank(cid):
        c = candidates[cid]
        cn = _channel_name_match(display_name, c.get("channel_title", ""))
        return (len(c["forward_appearances"]),
                len(c["strong_match_eps"]),
                cn)
    ordered = sorted(candidates.keys(), key=_pre_rank, reverse=True)[:6]

    # Reverse verify each candidate. The yt-dlp call to fetch a channel's
    # recent videos is the most expensive step (~2-4s each); cap to top-6.
    verified: list[dict] = []
    for cid in ordered:
        recent = _yt_channel_recent_videos(cid, max_n=15)
        if not recent:
            continue
        n_matches, evidence = _reverse_verify(titles[:5], recent)
        cn = _channel_name_match(
            display_name, candidates[cid].get("channel_title", "")
        )
        verified.append({
            "channel_id": cid,
            "channel_title": candidates[cid].get("channel_title"),
            "reverse_matches": n_matches,
            "channel_name_match": cn,
            "forward_appearances": len(candidates[cid]["forward_appearances"]),
            "strong_match_eps": len(candidates[cid]["strong_match_eps"]),
            "evidence": evidence,
        })

    if not verified:
        return None

    # Combined evidence score: reverse and forward are both ownership
    # signals, just from opposite directions. A channel hosting the show's
    # recent episodes will have HIGH reverse_matches (its uploads contain
    # our RSS titles). A channel that consistently surfaces in forward
    # episode-title searches with strong title similarity has HIGH
    # strong_match_eps. We take the max so either signal alone can establish
    # ownership — important because parent-org channels (NakedScientists)
    # post non-podcast content that pushes podcast episodes out of the
    # top-15 reverse window.
    for v in verified:
        v["evidence_score"] = max(v["reverse_matches"], v["strong_match_eps"])

    verified.sort(
        key=lambda x: (x["evidence_score"], x["channel_name_match"]),
        reverse=True,
    )
    top = verified[0]

    evscore = top["evidence_score"]
    cn = top["channel_name_match"]

    # Strong: ≥2 ownership-signal hits (reverse OR forward strong) AND
    # some channel-name overlap. The cn>0 guard catches aggregator /
    # reuploader channels that host similar-genre content but have a
    # totally different brand name (e.g., "Technomind Brainwaves"
    # reuploading bedtime/astronomy content). For those, route to LLM.
    if evscore >= 2 and cn > 0.1:
        signal = ("reverse" if top["reverse_matches"] >= top["strong_match_eps"]
                  else "forward")
        return ResolveOutcome(
            source_id=source_id, display_name=display_name,
            method="reverse_verify", channel_id=top["channel_id"],
            channel_title=top["channel_title"], handle=None,
            reason=(f"{top['reverse_matches']} reverse + "
                    f"{top['strong_match_eps']} strong-forward matches "
                    f"(top signal: {signal}); channel-name match={cn:.2f}"),
        )

    # Strong evidence but cn=0 (zero name overlap) — verify with LLM. SE
    # Radio→IEEEComputerSociety and Naked Neuroscience→NakedScientists
    # legitimately have cn=0 (parent-org channels with concatenated names
    # or different brand). LLM should confirm those while rejecting
    # aggregator-channel false positives like Bedtime Astronomy→Technomind
    # Brainwaves.
    if evscore >= 2 and cn <= 0.1:
        evidence = (top["evidence"][0] if top["evidence"] else
                     {"ep_title": titles[0] if titles else "",
                      "yt_title": top["channel_title"] or "",
                      "yt_video_id": "", "similarity": 0.4})
        evidence_for_llm = {
            "ep_title": evidence.get("rss_title") or evidence.get("ep_title", ""),
            "yt_title": evidence.get("yt_title", ""),
            "yt_video_id": evidence.get("yt_video_id", ""),
            "similarity": evidence.get("similarity", 0.4),
        }
        confirm, llm_reason, t_in, t_out = _llm_confirm_single_vote(
            display_name=display_name, evidence=evidence_for_llm,
            channel_id=top["channel_id"],
            channel_title=top["channel_title"] or "",
            gemini_client=gemini_client,
        )
        cost = (t_in * _GEMINI_INPUT_USD_PER_M / 1_000_000
                + t_out * _GEMINI_OUTPUT_USD_PER_M / 1_000_000)
        if confirm:
            return ResolveOutcome(
                source_id=source_id, display_name=display_name,
                method="reverse_verify+llm_confirm",
                channel_id=top["channel_id"],
                channel_title=top["channel_title"], handle=None,
                reason=(f"{top['reverse_matches']} reverse + "
                        f"{top['strong_match_eps']} strong-forward "
                        f"matches but cn=0; LLM confirmed: {llm_reason}"),
                cost_usd=cost,
            )
        # rejected → fall through

    # 1 ownership hit + plausible channel-name match — corroborated.
    # Require either ≥2 distinctive show tokens OR very-high cn (≥0.85)
    # to avoid the single-token-show FP class:
    #   "In Our Time" (1 distinctive tok) accidentally matching
    #   "Echoes of Time" (cn=0.50 by sharing "time").
    n_show_toks_chk = _show_distinctive_token_count(display_name)
    if evscore >= 1 and cn >= 0.5 and (n_show_toks_chk >= 2 or cn >= 0.85):
        return ResolveOutcome(
            source_id=source_id, display_name=display_name,
            method="reverse_verify", channel_id=top["channel_id"],
            channel_title=top["channel_title"], handle=None,
            reason=(f"{top['reverse_matches']} reverse + "
                    f"{top['strong_match_eps']} strong-forward matches "
                    f"+ channel-name match={cn:.2f}"),
        )

    # 0 ownership hits but very-high channel-name match (≥0.85) AND forward
    # search saw the channel AND the show name has ≥2 distinctive tokens.
    # Handles shows whose YT video titles differ wildly from RSS (Hard Fork
    # splits topics across videos, Talk Python uses condensed titles, etc.).
    #
    # The ≥2-token gate is the false-positive guard: single-token show names
    # like "Marketplace" or "Pivot" can score cn=1.0 against ANY channel
    # that includes that one word, leading to false positives. Multi-token
    # combinations are far less likely to match by coincidence.
    n_show_toks = _show_distinctive_token_count(display_name)
    if (evscore == 0 and cn >= 0.85 and n_show_toks >= 2
            and top["forward_appearances"] >= 1):
        return ResolveOutcome(
            source_id=source_id, display_name=display_name,
            method="reverse_verify", channel_id=top["channel_id"],
            channel_title=top["channel_title"], handle=None,
            reason=(f"0 ownership matches but channel-name match={cn:.2f} "
                    f"(near-exact, {n_show_toks} show tokens) + forward "
                    f"search saw it {top['forward_appearances']}× — likely "
                    f"a show that recuts episodes for YT"),
        )

    # Single-token show with strong forward signal but ambiguous cn — LLM
    # yes/no. Catches "Pivot", "Marketplace", "Disorder" cases where the
    # show name is a single distinctive word and the YT channel adds
    # descriptive suffixes (e.g., "Pivot with Kara Swisher and Scott
    # Galloway"). LLM asked one question: is this clearly the same show?
    if (evscore == 0 and n_show_toks <= 2
            and top["forward_appearances"] >= 2):
        evidence = {
            "ep_title": titles[0] if titles else "",
            "yt_title": (top["channel_title"] or "")[:140],
            "yt_video_id": "",
            "similarity": cn,
        }
        confirm, llm_reason, t_in, t_out = _llm_confirm_single_vote(
            display_name=display_name, evidence=evidence,
            channel_id=top["channel_id"],
            channel_title=top["channel_title"] or "",
            gemini_client=gemini_client,
        )
        cost = (t_in * _GEMINI_INPUT_USD_PER_M / 1_000_000
                + t_out * _GEMINI_OUTPUT_USD_PER_M / 1_000_000)
        if confirm:
            return ResolveOutcome(
                source_id=source_id, display_name=display_name,
                method="reverse_verify+llm_confirm",
                channel_id=top["channel_id"],
                channel_title=top["channel_title"], handle=None,
                reason=(f"short show name + {top['forward_appearances']} "
                        f"forward appearances + LLM confirmed: {llm_reason}"),
                cost_usd=cost,
            )
        # rejected → keep falling through

    # 1 ownership hit without name corroboration — LLM yes/no.
    if evscore == 1:
        # Use strongest available evidence (prefer reverse if present).
        if top["reverse_matches"] >= 1 and top["evidence"]:
            evidence = {
                "ep_title": top["evidence"][0]["rss_title"],
                "yt_title": top["evidence"][0]["yt_title"],
                "yt_video_id": top["evidence"][0]["yt_video_id"],
                "similarity": top["evidence"][0]["similarity"],
            }
        else:
            # Forward strong match — synthesize a similar evidence record.
            evidence = {
                "ep_title": titles[0],
                "yt_title": top["channel_title"] or "",
                "yt_video_id": "",
                "similarity": 0.4,
            }
        confirm, llm_reason, t_in, t_out = _llm_confirm_single_vote(
            display_name=display_name, evidence=evidence,
            channel_id=top["channel_id"],
            channel_title=top["channel_title"] or "",
            gemini_client=gemini_client,
        )
        cost = (t_in * _GEMINI_INPUT_USD_PER_M / 1_000_000
                + t_out * _GEMINI_OUTPUT_USD_PER_M / 1_000_000)
        if confirm:
            return ResolveOutcome(
                source_id=source_id, display_name=display_name,
                method="reverse_verify+llm_confirm",
                channel_id=top["channel_id"],
                channel_title=top["channel_title"], handle=None,
                reason=f"1 ownership match + LLM confirmed: {llm_reason}",
                cost_usd=cost,
            )
        return None

    return None


def resolve_channel_for_source(*, source_id: str, display_name: str,
                                native_handle: str, http_client: httpx.Client,
                                gemini_client) -> ResolveOutcome:
    """Run the full resolution waterfall on one source.

    Pipeline:
      1. source_id-baked YT path                              [unchanged]
      2. hardcoded map / registry                             [unchanged]
      3. *EVIDENCE-DRIVEN* episode cross-match                [new primary]
      4. channel-name search + LLM (only when #3 found nothing
         AND we still have evidence to weigh)                 [legacy fallback]
      5. PASS

    The LLM stops being a chooser. Its only role is a single-shot yes/no
    confirmation on a 1-vote evidence case in step 3."""
    # 1. Fast path: source_id-baked
    m_baked = re.match(r"^podcast:yt_(UC[A-Za-z0-9_-]{22})$", source_id)
    if m_baked:
        return ResolveOutcome(
            source_id=source_id, display_name=display_name,
            method="source_id", channel_id=m_baked.group(1),
            channel_title=display_name, handle=None,
            reason="channel_id baked into source_id (YouTube-discovered source)",
        )

    # 2. Hardcoded / registry map
    method, cid = _check_hardcoded_and_registry(display_name)
    if cid:
        return ResolveOutcome(
            source_id=source_id, display_name=display_name,
            method=method, channel_id=cid,
            channel_title=display_name, handle=None,
            reason=f"name-match in {method}",
        )

    # Skip noise
    if not display_name or not display_name.strip():
        return ResolveOutcome(
            source_id=source_id, display_name=display_name,
            method="none", channel_id=None, channel_title=None,
            handle=None, reason="empty display_name",
        )
    if display_name.lower().startswith("substack-podcast:"):
        return ResolveOutcome(
            source_id=source_id, display_name=display_name,
            method="none", channel_id=None, channel_title=None,
            handle=None, reason="substack-podcast feed; not a YT show",
        )

    # 3. Episode cross-match — the primary mechanism.
    cross = _resolve_via_episode_match(
        source_id=source_id, display_name=display_name,
        gemini_client=gemini_client,
    )
    if cross is not None and cross.channel_id:
        return cross
    # cross may have come back as "none" via LLM-rejection — still a definitive
    # outcome based on evidence; no need to re-search by name.
    if cross is not None:
        return cross

    # 4. No episodes (rare — fresh source with no items, or all titles generic)
    # → fall back to channel-name search + LLM. This is the legacy path.
    candidates = _yt_search_channels(display_name, client=http_client, max_n=5)
    if not candidates:
        # No legacy LLM candidates — but the simple "<show> podcast"
        # search might still find something via video-search.
        simple = resolve_via_simple_search(
            source_id=source_id, display_name=display_name,
            gemini_client=gemini_client,
        )
        if simple and simple.channel_id:
            return simple
        return ResolveOutcome(
            source_id=source_id, display_name=display_name,
            method="none", channel_id=None, channel_title=None,
            handle=None, reason="no episodes for cross-match; no search candidates",
        )

    llm = _llm_validate(display_name=display_name, feed_url=native_handle,
                         candidates=candidates, gemini_client=gemini_client)
    cost = (llm.tokens_in * _GEMINI_INPUT_USD_PER_M / 1_000_000
            + llm.tokens_out * _GEMINI_OUTPUT_USD_PER_M / 1_000_000)

    if llm.decision == "pick":
        c = candidates[llm.pick_index]
        return ResolveOutcome(
            source_id=source_id, display_name=display_name,
            method="search+llm_fallback", channel_id=c["channel_id"],
            channel_title=c["title"], handle=c.get("handle"),
            reason=llm.reason, cost_usd=cost,
        )

    # 5. Final fallback: simple "<show> podcast" search-then-back. Recovers
    # cases where the cross-match + legacy LLM both gave up but a search
    # for the show name + "podcast" surfaces the right channel (often a
    # parent-org or aggregator channel that doesn't show up via episode
    # title queries). Only runs after all earlier methods returned None.
    simple = resolve_via_simple_search(
        source_id=source_id, display_name=display_name,
        gemini_client=gemini_client,
    )
    if simple and simple.channel_id:
        # Add the prior LLM cost so the per-source cost report is accurate.
        simple.cost_usd = round(simple.cost_usd + cost, 6)
        return simple

    return ResolveOutcome(
        source_id=source_id, display_name=display_name,
        method="none", channel_id=None, channel_title=None,
        handle=None, reason=f"name-search fallback: LLM PASS — {llm.reason}",
        cost_usd=cost,
    )


def _loose_match(a: str, b: str) -> float:
    """Cheap Jaccard over normalized words."""
    def norm(s):
        return set(re.findall(r"[a-z0-9]+", (s or "").lower()))
    sa, sb = norm(a), norm(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


# ──────────────────────────────────────────────────────────────────
#  Persistence
# ──────────────────────────────────────────────────────────────────

def _persist_outcome(con, outcome: ResolveOutcome) -> None:
    row = con.execute(
        "SELECT notes FROM sources WHERE source_id=?", [outcome.source_id],
    ).fetchone()
    if not row:
        return
    try:
        notes = json.loads(row[0]) if row[0] else {}
        if not isinstance(notes, dict):
            notes = {"prior": row[0]}
    except Exception:
        notes = {}
    notes["youtube"] = {
        "channel_id": outcome.channel_id,
        "channel_title": outcome.channel_title,
        "handle": outcome.handle,
        "method": outcome.method,
        "resolved_at": datetime.now(timezone.utc).isoformat(),
        "reason": outcome.reason,
    }
    con.execute(
        "UPDATE sources SET notes=? WHERE source_id=?",
        [json.dumps(notes), outcome.source_id],
    )


def _already_resolved(notes_json: str | None) -> bool:
    if not notes_json:
        return False
    try:
        notes = json.loads(notes_json)
        return isinstance(notes, dict) and "youtube" in notes
    except Exception:
        return False


# ──────────────────────────────────────────────────────────────────
#  Bulk + single-source runners
# ──────────────────────────────────────────────────────────────────

def _eligible_sources(*, force: bool) -> list[tuple[str, str, str, str | None]]:
    """Returns (source_id, display_name, native_handle, notes_json) for active
    podcast sources. Skips already-resolved unless force=True."""
    with storage.connect(read_only=True) as con:
        rows = con.execute(
            """SELECT source_id, display_name, native_handle, notes
               FROM sources
               WHERE platform='podcast' AND status='active'""",
        ).fetchall()
    if force:
        return rows
    return [r for r in rows if not _already_resolved(r[3])]


def run_backfill(*, concurrency: int = 4, limit: int | None = None,
                  force: bool = False, dry_run: bool = False) -> dict:
    config.load_env()
    cfg = config.settings()
    if not cfg.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY missing")
    from google import genai
    gemini_client = genai.Client(api_key=cfg.gemini_api_key)

    eligible = _eligible_sources(force=force)
    if limit:
        eligible = eligible[:limit]

    print(f"Eligible sources: {len(eligible)}", flush=True)
    if not eligible:
        return {"processed": 0}

    started = time.time()
    by_method: dict[str, int] = {}
    total_cost = 0.0
    n_processed = 0
    n_matched = 0

    sem = asyncio.Semaphore(concurrency)
    import threading
    persist_lock = threading.Lock()

    def _one_sync(sid, name, handle):
        with httpx.Client(timeout=30, follow_redirects=True) as cl:
            outcome = resolve_channel_for_source(
                source_id=sid, display_name=name, native_handle=handle,
                http_client=cl, gemini_client=gemini_client,
            )
        # Persist immediately (per-source, lock-protected) so a kill mid-run
        # preserves all completed work. DuckDB is single-writer; the lock
        # serializes our thread-pool's writes.
        if not dry_run:
            with persist_lock:
                with storage.connect() as con:
                    _persist_outcome(con, outcome)
                    con.commit()
        return outcome

    async def _one(sid, name, handle, _notes):
        async with sem:
            outcome = await asyncio.to_thread(_one_sync, sid, name, handle)
        flag = "✓" if outcome.channel_id else "·"
        ttl = (outcome.channel_title or "(none)")[:34]
        meth = outcome.method[:18]
        print(f"  {flag} {sid:32s}  {(name or '')[:32]:<32s}  "
              f"[{meth:<18s}]  {ttl}",
              flush=True)
        return outcome

    async def _runner():
        return await asyncio.gather(
            *[_one(sid, name, handle, notes) for sid, name, handle, notes in eligible],
            return_exceptions=True,
        )

    results = asyncio.run(_runner())

    for r in results:
        if isinstance(r, Exception):
            by_method["error"] = by_method.get("error", 0) + 1
            continue
        n_processed += 1
        if r.channel_id:
            n_matched += 1
        by_method[r.method] = by_method.get(r.method, 0) + 1
        total_cost += r.cost_usd

    elapsed = time.time() - started
    return {
        "processed": n_processed,
        "matched": n_matched,
        "by_method": by_method,
        "cost_usd": round(total_cost, 4),
        "elapsed_s": round(elapsed, 1),
        "dry_run": dry_run,
    }


def run_one(source_id: str, *, force: bool = False, dry_run: bool = False) -> dict:
    config.load_env()
    cfg = config.settings()
    if not cfg.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY missing")
    from google import genai
    gemini_client = genai.Client(api_key=cfg.gemini_api_key)

    with storage.connect(read_only=True) as con:
        r = con.execute(
            "SELECT source_id, display_name, native_handle, notes "
            "FROM sources WHERE source_id=?",
            [source_id],
        ).fetchone()
    if not r:
        return {"error": f"source not found: {source_id}"}
    if not force and _already_resolved(r[3]):
        return {"source_id": source_id, "skipped": "already resolved"}
    with httpx.Client(timeout=30, follow_redirects=True) as cl:
        outcome = resolve_channel_for_source(
            source_id=r[0], display_name=r[1], native_handle=r[2],
            http_client=cl, gemini_client=gemini_client,
        )
    if not dry_run:
        with storage.connect() as con:
            _persist_outcome(con, outcome)
            con.commit()
    return {
        "source_id": outcome.source_id,
        "display_name": outcome.display_name,
        "method": outcome.method,
        "channel_id": outcome.channel_id,
        "channel_title": outcome.channel_title,
        "handle": outcome.handle,
        "reason": outcome.reason,
        "cost_usd": round(outcome.cost_usd, 4),
        "dry_run": dry_run,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backfill-all", action="store_true")
    ap.add_argument("--source-id", default=None)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--force", action="store_true",
                    help="Re-resolve even if a result is already cached.")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.source_id:
        print(json.dumps(run_one(args.source_id, force=args.force,
                                   dry_run=args.dry_run), indent=2))
        return
    if args.backfill_all:
        out = run_backfill(concurrency=args.concurrency, limit=args.limit,
                            force=args.force, dry_run=args.dry_run)
        print()
        print(json.dumps(out, indent=2))
        return
    ap.print_help()


if __name__ == "__main__":
    main()
