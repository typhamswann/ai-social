"""
Podcast insight extraction — v2.

Improvements over v1:
  • Quality-weighted priority: T1 first, body-length second, freshness third
    (v1 was freshness-only, which gave political talk-radio + sports daily
    podcasts the lion's share of insight extraction calls)
  • Chunked extraction for long transcripts (>15k chars): split into halves
    or thirds, extract from each, dedupe
  • Per-episode summary + clean title generated alongside insights (one call)
    for use as the stream-renderable view of the episode
  • Tighter slop filter — drops "the episode says X" / "X is rising" /
    podcast self-promotion / no-numeric-or-named-entity claims
  • New insight kind enum: claim | prediction | statistic | anecdote | pushback
  • Idempotent — skips episodes that already have an `episode_summary` item
    (separate from individual insights so re-runs only add missing pieces)

Cost (Gemini 2.5 Flash @ $0.075/M in + $0.30/M out):
  • Short ep (≤4k chars body):  ~$0.0004
  • Long ep with 2 chunks:       ~$0.005
  • 100 episodes (mixed): ≤ $0.50/day

Run:
  python -m world_context.discovery.podcast_insights_v2 --max 100
  python -m world_context.discovery.podcast_insights_v2 --tier T1 --max 50
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from datetime import datetime, timezone

import httpx

from .. import config
from ..adapters.base import NormalizedItem, ItemType
from .podcast_transcript_harvest import _connect_with_retry


# ──────────────────────────────────────────────────────────────────
#  Prompt
# ──────────────────────────────────────────────────────────────────

PROMPT = """You are a research analyst extracting structured signal from a podcast episode for an AI social-network simulation.

You will produce THREE outputs in a single JSON response:

1) TITLE_CLEAN — a denoised version of the episode title.
   - Strip episode numbers, "with NAME" framing, podcast brand prefixes/suffixes.
   - Keep it short (≤80 chars) and information-dense.

2) SUMMARY — one paragraph, 80-120 words, in the speaker's-perspective neutral tone.
   - Lead with what the episode is ACTUALLY about (not "X interviews Y about Z").
   - Capture 2-3 specific positions or claims, named entities, numbers if present.
   - No "in this episode" framing. No promotional language. No filler.

3) INSIGHTS — 3-8 standalone, tweet-shaped factual claims.
   - Each insight stands ALONE — a reader will see it without source context.
   - SPECIFIC: numbers, dates, named entities, mechanisms, comparisons.
   - 1-3 sentences, < 280 chars per insight.
   - Reject vague directional claims ("X is on the rise"), restated common knowledge,
     setup talk, host self-promotion, podcast trivia.
   - If fewer than 3 surprising specifics exist, return fewer. Empty list is OK.

   Each insight has a KIND from this enum:
     - "claim"      → a factual assertion the speaker is making
     - "prediction" → a forward-looking forecast (with timeline if given)
     - "statistic"  → a number, percentage, dollar figure, or measurement
     - "anecdote"   → a specific story or example with named participants
     - "pushback"   → a moment where host or guest challenged each other

Return ONLY valid JSON, no preamble:
{{
  "title_clean": "...",
  "summary": "...",
  "insights": [
    {{
      "claim": "...",
      "kind": "claim|prediction|statistic|anecdote|pushback",
      "source_quote": "exact substring from episode (≤300 chars)",
      "named_entities": ["..."]
    }}
  ]
}}

PODCAST: {podcast_name}
EPISODE TITLE: {title}
EPISODE PUBLISHED: {published}
EPISODE CONTENT (transcript or show notes — may be a chunk of a longer transcript):
{body}
"""


# ──────────────────────────────────────────────────────────────────
#  Slop filter (tighter than v1)
# ──────────────────────────────────────────────────────────────────

SLOP_PATTERNS = [
    r"\bis on the rise\b", r"\bis becoming a trend\b", r"\bis the future of\b",
    r"\bhighlights the importance\b", r"\bunderscores the need\b",
    r"\bis becoming increasingly\b", r"\bcontinues to grow\b",
    r"\bis transforming\b", r"\bis revolutionizing\b",
    r"\bplay a crucial role\b", r"\bremains a key\b",
    # v2 additions: drop episode-self-referential / framing
    r"^the (article|episode|guest|host|speaker|interview|conversation) ",
    r"\bin (this|the) episode\b",
    r"\bthe episode (will|covers?|discusses|explores?|highlights?|argues?)\b",
    r"\bthe (host|speaker|guest) (says|argues|discusses|notes|highlights?|explores?)\b",
    # Podcast trivia / promotion
    r"\b#?\s*\d+\s+(podcast|show)\b",  # "#1 podcast in Iceland"
    r"\bfeatured guests? include\b",
    r"\bfree promo\b", r"\buse code\b", r"\bsponsor of (this|the) episode\b",
    r"\bsubscribe to\b", r"\bjoin us at\b",
]
SLOP_RE = [re.compile(p, re.I) for p in SLOP_PATTERNS]


# Body-bundle layout sizing. The downstream stream renderer caps body_snippet
# at 800 chars; we want title + short summary + insight to all fit.
BUNDLE_TITLE_MAX = 110
BUNDLE_SUMMARY_MAX = 380  # ~3-4 sentences
BUNDLE_INSIGHT_MAX = 320  # ~tweet-shaped


def _trim_to_sentence(text: str, max_chars: int) -> str:
    """Truncate at a sentence boundary <= max_chars; fallback to word boundary."""
    if not text:
        return ""
    if len(text) <= max_chars:
        return text.strip()
    cut = text[:max_chars]
    # Find last sentence-ending punctuation
    for end in (". ", "? ", "! ", ".\n", "?\n", "!\n"):
        idx = cut.rfind(end)
        if idx >= max_chars * 0.5:
            return cut[: idx + 1].strip()
    # Fall back to last whitespace
    idx = cut.rfind(" ")
    if idx > 0:
        return cut[:idx].rstrip(" ,;:") + "…"
    return cut.rstrip() + "…"


_KIND_LABEL = {
    "claim":      "INSIGHT",
    "statistic":  "STAT",
    "prediction": "PREDICTION",
    "anecdote":   "ANECDOTE",
    "pushback":   "PUSHBACK",
}


def build_bundle_body(title_clean: str, summary: str, claim: str, kind: str,
                       *, podcast_name: str = "") -> str:
    """Bundle title + episode summary + insight into a single self-contained
    body. Used as `body` on every insight item so each stream entry is
    standalone and prompt-ready.
    """
    title = (title_clean or "").strip()
    title = title[:BUNDLE_TITLE_MAX]
    summ_short = _trim_to_sentence(summary or "", BUNDLE_SUMMARY_MAX)
    label = _KIND_LABEL.get(kind, "INSIGHT")
    claim_short = _trim_to_sentence(claim or "", BUNDLE_INSIGHT_MAX)

    lines = []
    if podcast_name:
        lines.append(f"{title}  —  {podcast_name}".strip())
    else:
        lines.append(title)
    if summ_short:
        lines.append(summ_short)
    lines.append(f"{label}: {claim_short}")
    return "\n\n".join(line for line in lines if line)


def validate_insight(claim: str, kind: str) -> tuple[bool, str]:
    if not claim:
        return False, "empty"
    if len(claim) < 30:
        return False, "too_short"
    if len(claim) > 500:
        return False, "too_long"
    if kind not in ("claim", "prediction", "statistic", "anecdote", "pushback"):
        return False, "bad_kind"
    for r in SLOP_RE:
        if r.search(claim):
            return False, f"slop:{r.pattern[:40]}"
    # Require at least one digit OR named entity (capitalized 2+-word phrase)
    has_digit = bool(re.search(r"\d", claim))
    has_entity = bool(re.search(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b", claim))
    if not (has_digit or has_entity):
        return False, "no_specifics"
    return True, ""


# ──────────────────────────────────────────────────────────────────
#  Chunking for long transcripts
# ──────────────────────────────────────────────────────────────────

def chunk_body(body: str, *, max_chars_per_chunk: int = 12000,
                target_chunks: int = 1) -> list[str]:
    """Split body into chunks suitable for the LLM input.
    For long bodies (>15k), use 2-3 chunks; otherwise just truncate to one.
    """
    if not body:
        return [""]
    if len(body) <= max_chars_per_chunk:
        return [body]
    # Decide how many chunks based on body length
    if len(body) > 60000:
        target_chunks = 3
    elif len(body) > 25000:
        target_chunks = 2
    else:
        target_chunks = 1
    if target_chunks == 1:
        return [body[:max_chars_per_chunk]]
    chunk_size = len(body) // target_chunks
    chunks = []
    for i in range(target_chunks):
        start = i * chunk_size
        end = start + chunk_size if i < target_chunks - 1 else len(body)
        # Slight overlap to preserve cross-boundary context
        if i > 0:
            start -= 200
        chunks.append(body[start:end][:max_chars_per_chunk])
    return chunks


# ──────────────────────────────────────────────────────────────────
#  Gemini call
# ──────────────────────────────────────────────────────────────────

async def _gemini_call(client: httpx.AsyncClient, api_key: str,
                         prompt: str) -> dict:
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "maxOutputTokens": 2500,
            "temperature": 0.3,
            "thinkingConfig": {"thinkingBudget": 0},
            "responseMimeType": "application/json",
        },
    }
    for attempt in range(3):
        try:
            r = await client.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"gemini-2.5-flash:generateContent?key={api_key}",
                json=payload, timeout=70,
            )
            if r.status_code == 200:
                d = r.json()
                text = d.get("candidates", [{}])[0].get("content", {}).get(
                    "parts", [{}])[0].get("text", "").strip()
                in_t = d.get("usageMetadata", {}).get("promptTokenCount", 0)
                out_t = d.get("usageMetadata", {}).get("candidatesTokenCount", 0)
                if text.startswith("```"):
                    text = text.split("```", 2)[1].lstrip("json").strip()
                try:
                    return {"ok": True, "data": json.loads(text),
                            "in_tokens": in_t, "out_tokens": out_t}
                except Exception as e:
                    return {"ok": False, "error": f"json: {e}", "raw": text[:300]}
            if r.status_code == 429 or 500 <= r.status_code < 600:
                await asyncio.sleep(2 ** attempt + 1)
                continue
            return {"ok": False, "error": f"HTTP {r.status_code}"}
        except Exception as e:
            if attempt == 2:
                return {"ok": False, "error": f"{type(e).__name__}"}
            await asyncio.sleep(2 ** attempt)
    return {"ok": False, "error": "exhausted"}


async def _process_episode(client: httpx.AsyncClient, api_key: str,
                             ep: dict, sem: asyncio.Semaphore) -> dict:
    chunks = chunk_body(ep["body"] or "")
    title = ep["title"] or "(no title)"
    ep_pub = ep.get("published_at")
    pub = ep_pub.isoformat() if ep_pub else ""
    podcast_name = ep["podcast_name"] or ep["source_id"]

    all_insights: list[dict] = []
    summary_parts: list[str] = []
    title_clean: str | None = None
    in_t = out_t = 0

    for i, chunk in enumerate(chunks):
        prompt = PROMPT.format(
            podcast_name=podcast_name, title=title, published=pub, body=chunk,
        )
        async with sem:
            r = await _gemini_call(client, api_key, prompt)
        if not r.get("ok"):
            continue
        data = r["data"]
        in_t += r.get("in_tokens", 0)
        out_t += r.get("out_tokens", 0)
        if title_clean is None:
            title_clean = (data.get("title_clean") or "").strip()
        if data.get("summary"):
            summary_parts.append(data["summary"].strip())
        for ins in data.get("insights", []) or []:
            all_insights.append(ins)

    # Dedupe insights by normalized claim text (keep first)
    seen = set()
    deduped = []
    for ins in all_insights:
        c = (ins.get("claim") or "").strip()
        key = re.sub(r"\W+", "", c.lower())[:80]
        if not key or key in seen:
            continue
        seen.add(key)
        deduped.append(ins)

    return {
        "ok": True,
        "item_id": ep["item_id"],
        "source_id": ep["source_id"],
        "podcast_name": podcast_name,
        "title": title,
        "title_clean": title_clean or title,
        "summary": " ".join(summary_parts).strip()[:1500],
        "insights": deduped,
        "in_tokens": in_t,
        "out_tokens": out_t,
        "n_chunks": len(chunks),
        "ep_published_at": ep_pub,
        # Carry the parent episode's URL through to persistence so
        # insight/summary items inherit it (Frame B link cards need a
        # clickthrough target).
        "ep_url": ep.get("ep_url", "") or "",
    }


# ──────────────────────────────────────────────────────────────────
#  Eligibility + driver
# ──────────────────────────────────────────────────────────────────

def _eligible(*, tier: str | None, source_id: str | None,
                limit: int, lookback_days: int,
                min_body_chars: int) -> list[dict]:
    """Pick episodes for insight extraction, ordered by:
       (tier_order, body_length DESC, recency DESC).
    Excludes those already processed by v2.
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
        where.append(f"(i.published_at IS NULL OR i.published_at > now() - INTERVAL {int(lookback_days)} DAY)")
    where.append(f"LENGTH(i.body) >= {int(min_body_chars)}")
    # Skip episodes already processed by v2 (look for an existing episode_summary
    # child item with provenance.adapter='podcast_insights_v2')
    where.append(
        "i.item_id NOT IN ("
        "SELECT DISTINCT parent_item_id FROM items "
        "WHERE provenance LIKE '%podcast_insights_v2%' AND parent_item_id IS NOT NULL"
        ")"
    )

    sql = f"""
        SELECT i.item_id, i.source_id, s.display_name, i.title,
               i.body, i.published_at, LENGTH(i.body) AS body_len,
               COALESCE(json_extract_string(s.ingest_config, '$.tier'), 'T2') AS tier,
               i.url
        FROM items i JOIN sources s ON i.source_id = s.source_id
        WHERE {' AND '.join(where)}
        -- Tier order: T1 first, then T2, then T3
        ORDER BY
          CASE COALESCE(json_extract_string(s.ingest_config, '$.tier'), 'T2')
            WHEN 'T1' THEN 1 WHEN 'T2' THEN 2 WHEN 'T3' THEN 3 ELSE 2 END,
          LENGTH(i.body) DESC,
          i.published_at DESC NULLS LAST
        LIMIT ?
    """
    params.append(limit)
    con = _connect_with_retry(read_only=True)
    try:
        rows = con.execute(sql, params).fetchall()
    finally:
        try: con.close()
        except Exception: pass
    return [
        {
            "item_id": r[0], "source_id": r[1], "podcast_name": r[2],
            "title": r[3], "body": r[4], "published_at": r[5],
            "ep_published_at": r[5],   # alias used at persistence time
            "body_len": r[6], "tier": r[7],
            # Parent episode URL — copied through to insight/summary items
            # at persistence time so Frame B link cards have something to
            # point at (the audio enclosure / show landing page).
            "ep_url": r[8] or "",
        }
        for r in rows
    ]


def run(*, tier: str | None = None, source_id: str | None = None,
         max_episodes: int = 100, lookback_days: int = 2,
         min_body_chars: int = 800, concurrency: int = 5,
         dry_run: bool = False) -> dict:
    config.load_env()
    cfg = config.settings()
    if not cfg.gemini_api_key:
        return {"error": "GEMINI_API_KEY not configured"}

    eligible = _eligible(tier=tier, source_id=source_id,
                          limit=max_episodes, lookback_days=lookback_days,
                          min_body_chars=min_body_chars)
    if not eligible:
        return {"eligible": 0, "processed": 0}

    by_tier = {"T1": 0, "T2": 0, "T3": 0}
    for e in eligible:
        by_tier[e.get("tier", "T2")] = by_tier.get(e.get("tier", "T2"), 0) + 1

    print(f"  eligible: {len(eligible)} (T1={by_tier.get('T1',0)} "
          f"T2={by_tier.get('T2',0)} T3={by_tier.get('T3',0)})", flush=True)
    print(f"  body lengths: min={min(e['body_len'] for e in eligible):,} "
          f"max={max(e['body_len'] for e in eligible):,} "
          f"avg={sum(e['body_len'] for e in eligible)//len(eligible):,}", flush=True)

    if dry_run:
        return {
            "eligible": len(eligible),
            "by_tier": by_tier,
            "would_process": min(len(eligible), max_episodes),
        }

    async def _runner():
        sem = asyncio.Semaphore(concurrency)
        async with httpx.AsyncClient(timeout=80) as cli:
            tasks = [_process_episode(cli, cfg.gemini_api_key, e, sem)
                     for e in eligible]
            return await asyncio.gather(*tasks)

    t0 = time.time()
    results = asyncio.run(_runner())
    elapsed = time.time() - t0

    # Persist: each episode produces ONE summary item + N insight items, all
    # children of the parent episode (parent_item_id = episode item_id).
    summary_items: list[NormalizedItem] = []
    insight_items: list[NormalizedItem] = []
    n_dropped = 0
    in_total = out_total = 0

    for r in results:
        if not r.get("ok"):
            continue
        ep_id = r["item_id"]
        sid = r["source_id"]
        in_total += r.get("in_tokens", 0)
        out_total += r.get("out_tokens", 0)

        # Summary item — child of episode, item_type=post (renderable in stream)
        # Body: TITLE + episode summary, no insight (used when no specific
        # insight resonates with a persona but the episode topic still does)
        sum_native = f"{ep_id}:summary:v2"
        podcast_name = r.get("podcast_name", "")
        sum_lines = []
        if podcast_name:
            sum_lines.append(f"{r['title_clean']}  —  {podcast_name}")
        else:
            sum_lines.append(r["title_clean"])
        if r["summary"]:
            sum_lines.append(_trim_to_sentence(r["summary"], 700))
        summary_text = "\n\n".join(s for s in sum_lines if s)
        if r["summary"]:
            summary_items.append(NormalizedItem(
                item_id=NormalizedItem.make_id(sid, sum_native),
                source_id=sid, native_id=sum_native,
                item_type=ItemType("post"),
                parent_item_id=ep_id,
                title=r["title_clean"][:140],
                body=summary_text[:1500],
                # Inherit parent episode's URL so Frame B link cards have
                # a clickthrough target (audio enclosure or show page).
                url=r.get("ep_url", "") or "",
                # Inherit parent episode's pub date so the stream's recency
                # window admits these derived items.
                published_at=r.get("ep_published_at"),
                metrics={
                    "kind": "episode_summary",
                    "title_clean": r["title_clean"][:200],
                    "episode_summary": r["summary"][:1500],
                    "is_extracted_summary": True,
                    "parent_episode_title": (r["title"] or "")[:200],
                    "n_chunks": r["n_chunks"],
                },
                provenance={
                    "adapter": "podcast_insights_v2",
                    "model": "gemini-2.5-flash",
                    "fetched_at": datetime.now(timezone.utc).isoformat(),
                },
            ))

        for idx, ins in enumerate(r["insights"]):
            claim = (ins.get("claim") or "").strip()
            kind = (ins.get("kind") or "claim").strip().lower()
            ok, why = validate_insight(claim, kind)
            if not ok:
                n_dropped += 1
                continue
            ins_native = f"{ep_id}:insight:v2:{idx}"
            # Build the 3-in-1 bundled body: TITLE + SUMMARY + INSIGHT.
            # Each insight item is self-contained for the stream prompt.
            bundled_body = build_bundle_body(
                title_clean=r["title_clean"],
                summary=r["summary"],
                claim=claim,
                kind=kind,
                podcast_name=r.get("podcast_name", ""),
            )
            insight_items.append(NormalizedItem(
                item_id=NormalizedItem.make_id(sid, ins_native),
                source_id=sid, native_id=ins_native,
                item_type=ItemType("post"),
                parent_item_id=ep_id,
                title=r["title_clean"][:140],   # also store title field
                body=bundled_body,
                # Inherit parent episode's URL — see summary item above
                url=r.get("ep_url", "") or "",
                # Inherit parent episode's pub date — see summary item above
                published_at=r.get("ep_published_at"),
                metrics={
                    "kind": kind,
                    "claim": claim[:500],                 # raw insight, unbundled
                    "episode_summary": r["summary"][:1500],  # full summary for downstream
                    "title_clean": r["title_clean"][:200],
                    "source_quote": (ins.get("source_quote") or "")[:500],
                    "named_entities": ins.get("named_entities", []) or [],
                    "is_extracted_insight": True,
                    "parent_episode_title": (r["title"] or "")[:200],
                    "bundle_format": "v2.title_summary_insight",
                },
                provenance={
                    "adapter": "podcast_insights_v2",
                    "model": "gemini-2.5-flash",
                    "fetched_at": datetime.now(timezone.utc).isoformat(),
                },
            ))

    persisted_sum = persisted_ins = 0
    if summary_items or insight_items:
        from ..ingest import _persist_items
        from collections import defaultdict
        by_src_sum = defaultdict(list)
        by_src_ins = defaultdict(list)
        for it in summary_items:
            by_src_sum[it.source_id].append(it)
        for it in insight_items:
            by_src_ins[it.source_id].append(it)
        con = _connect_with_retry(read_only=False)
        try:
            for src, lst in by_src_sum.items():
                persisted_sum += _persist_items(con, lst, src)
            for src, lst in by_src_ins.items():
                persisted_ins += _persist_items(con, lst, src)
            con.commit()
        finally:
            try: con.close()
            except Exception: pass

    cost = round(in_total / 1_000_000 * 0.075 + out_total / 1_000_000 * 0.30, 4)
    return {
        "eligible": len(eligible),
        "episodes_processed": sum(1 for r in results if r.get("ok")),
        "summaries_persisted": persisted_sum,
        "insights_persisted": persisted_ins,
        "insights_dropped_slop": n_dropped,
        "by_tier": by_tier,
        "tokens_in": in_total, "tokens_out": out_total,
        "cost_usd": cost,
        "elapsed_s": round(elapsed, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default=None, help="T1 | T2 | None for all")
    ap.add_argument("--source-id", default=None)
    ap.add_argument("--max", type=int, default=100)
    ap.add_argument("--lookback-days", type=int, default=2,
                    help="Match stream-build's 48h freshness window. Insight "
                         "items inherit their parent episode's published_at, "
                         "so insights older than 48h never reach a stream.")
    ap.add_argument("--min-body-chars", type=int, default=800)
    ap.add_argument("--concurrency", type=int, default=5)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    out = run(
        tier=args.tier, source_id=args.source_id, max_episodes=args.max,
        lookback_days=args.lookback_days, min_body_chars=args.min_body_chars,
        concurrency=args.concurrency, dry_run=args.dry_run,
    )
    print()
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
