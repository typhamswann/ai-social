"""
Podcast insight extraction.

For each podcast item (item_type='episode_note') with a substantive body
(>= 800 chars — show notes or Whisper transcript), run Gemini Flash to
extract 3-7 standalone factual claims. Each claim is written as a separate
`insight` item linked to the parent episode via `parent_item_id`.

This makes long-form podcast content reachable in streams: personas don't
need to "read" a 90-min transcript; they read the extracted claims, each
of which is a tweet-shaped specific fact ready to react to.

Idempotent: skips episodes that already have insights with our adapter
provenance.

Cost: Gemini Flash 2.5 @ $0.075/M input + $0.30/M output. Typical episode
~3K input + ~700 output = $0.0004 / episode. 100 episodes = $0.04.

Run:
  python -m world_context.discovery.podcast_insights [--limit 100]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from datetime import datetime, timezone

import httpx

from .. import config, storage
from ..adapters.base import NormalizedItem, ItemType


EXTRACTION_PROMPT = """You are extracting standalone factual insights from a podcast.

Most listeners will see ONLY your extracted claims — not the source. So each
insight must:

  • Be a SPECIFIC factual claim, prediction, observation, or admission.
    Not "X discussed Y" — give the actual claim about Y.
  • Stand alone with NO "the guest said" / "according to the host" framing.
  • Include CONCRETE specifics: named entities, numbers, dates, mechanisms,
    company/person names. Vague claims like "AI is changing things" are
    USELESS — drop them.
  • Be tweet-shaped: 1-3 sentences, < 280 chars.
  • Be SURPRISING or non-obvious — what would a smart listener screenshot?

Look for the moments that matter most:
  • Numbers, percentages, dollar amounts the speaker named
  • Specific claims about what a company is or isn't doing
  • Predictions with timelines
  • Push-back moments where the host paused or challenged
  • "Off the record" / unintended admissions
  • Cross-domain connections the speaker drew

Reject and DO NOT output as insights:
  • Setup talk ("today we're here to discuss")
  • Vague directional ("X is on the rise", "Y is becoming popular")
  • Restatements of common knowledge
  • Aspirational mission statements with no concrete plan or numbers

If the episode has fewer than 3 surprising specific claims, that's fine —
return only what passes the bar. If the content is just promotional or
contains no specific claims, return an empty list.

Return ONLY valid JSON, no preamble:
{{
  "insights": [
    {{"claim": "...", "source_quote": "...", "named_entities": [...]}},
    ...
  ]
}}

PODCAST: {podcast_name}
EPISODE TITLE: {title}
EPISODE CONTENT (show notes or transcript):
{body}
"""


async def extract_one(client: httpx.AsyncClient, api_key: str,
                       title: str, body: str, podcast_name: str,
                       max_input_chars: int = 12000) -> dict:
    prompt = EXTRACTION_PROMPT.format(
        podcast_name=podcast_name,
        title=title or "(no title)",
        body=body[:max_input_chars],
    )
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "maxOutputTokens": 2000,
            "temperature": 0.3,
            "thinkingConfig": {"thinkingBudget": 0},  # flash-only — disable thinking
            "responseMimeType": "application/json",
        },
    }
    for attempt in range(3):
        try:
            r = await client.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"gemini-2.5-flash:generateContent?key={api_key}",
                json=payload, timeout=60,
            )
            if r.status_code == 200:
                data = r.json()
                text = data.get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text", "")
                in_t = data.get("usageMetadata", {}).get("promptTokenCount", 0)
                out_t = data.get("usageMetadata", {}).get("candidatesTokenCount", 0)
                # Strip code-fences if present
                text = text.strip()
                if text.startswith("```"):
                    text = text.split("```", 2)[1].lstrip("json").strip()
                try:
                    parsed = json.loads(text)
                    return {"ok": True, "insights": parsed.get("insights", []),
                            "in_tokens": in_t, "out_tokens": out_t}
                except Exception as e:
                    return {"ok": False, "error": f"json parse: {e}", "raw": text[:200]}
            if r.status_code == 429 or 500 <= r.status_code < 600:
                await asyncio.sleep(2 ** attempt + 1)
                continue
            return {"ok": False, "error": f"HTTP {r.status_code}"}
        except Exception as e:
            if attempt == 2:
                return {"ok": False, "error": f"{type(e).__name__}"}
            await asyncio.sleep(2 ** attempt)
    return {"ok": False, "error": "exhausted"}


def _validate_insight(claim: str) -> bool:
    """Cheap regex filter to drop obvious LLM-slop insights."""
    if not claim or len(claim) < 30 or len(claim) > 500:
        return False
    # Anti-patterns that signal vague directional claims
    SLOP = [
        r"\bis on the rise\b", r"\bis becoming a trend\b", r"\bis the future of\b",
        r"\bhighlights the importance\b", r"\bunderscores the need\b",
        r"\bis becoming increasingly\b", r"\bcontinues to grow\b",
        r"\bis transforming\b", r"\bis revolutionizing\b",
        r"\bplay a crucial role\b", r"\bremains a key\b",
        r"^the (article|episode|guest|host|speaker) (says|argues|discusses|notes)",
    ]
    low = claim.lower()
    for pat in SLOP:
        if re.search(pat, low):
            return False
    # Require at least one digit OR named entity-ish capitalized word
    if not re.search(r"\d|[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*", claim):
        return False
    return True


async def run_async(rows: list, podcast_name_by_source: dict[str, str],
                     concurrency: int = 6) -> list[dict]:
    config.load_env()
    cfg = config.settings()
    if not cfg.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY not configured")

    sem = asyncio.Semaphore(concurrency)
    results = []
    t0 = time.time()
    done = 0
    total_in = total_out = 0

    async with httpx.AsyncClient(timeout=70) as client:
        async def one(item_id, source_id, title, body):
            nonlocal done, total_in, total_out
            async with sem:
                podcast_name = podcast_name_by_source.get(source_id, source_id)
                r = await extract_one(client, cfg.gemini_api_key, title, body, podcast_name)
            r["item_id"] = item_id
            r["source_id"] = source_id
            r["title"] = title
            done += 1
            if r.get("ok"):
                total_in += r.get("in_tokens", 0)
                total_out += r.get("out_tokens", 0)
            if done % 20 == 0:
                elapsed = time.time() - t0
                rate = done / max(elapsed, 0.1)
                cost = total_in / 1_000_000 * 0.075 + total_out / 1_000_000 * 0.30
                print(f"  {done}/{len(rows)} ({rate:.1f}/s, ${cost:.4f} so far)", flush=True)
            return r

        results = await asyncio.gather(
            *[one(*row) for row in rows]
        )
    return results


def fetch_and_extract(*, limit: int = 200, min_body_chars: int = 800,
                      max_episodes_per_podcast: int = 3,
                      concurrency: int = 6) -> dict:
    """One pass over recent podcast episodes lacking insights."""
    with storage.connect(read_only=True) as con:
        # Get podcast episode notes that don't already have extracted insights
        # We track this by checking provenance.adapter='podcast_insight_extractor'
        rows = con.execute(
            """
            SELECT i.item_id, i.source_id, i.title, i.body, i.published_at, s.display_name
            FROM items i
            JOIN sources s ON i.source_id = s.source_id
            LEFT JOIN (
                SELECT DISTINCT parent_item_id FROM items
                WHERE provenance LIKE '%podcast_insight_extractor%'
            ) ex ON ex.parent_item_id = i.item_id
            WHERE s.platform = 'podcast'
              AND i.item_type = 'episode_note'
              AND i.body IS NOT NULL
              AND LENGTH(i.body) >= ?
              AND ex.parent_item_id IS NULL
            ORDER BY i.published_at DESC NULLS LAST
            """,
            [min_body_chars],
        ).fetchall()

    # Cap per podcast (so a podcast with 200 episodes doesn't dominate the run)
    by_podcast: dict[str, list] = {}
    for r in rows:
        sid = r[1]
        by_podcast.setdefault(sid, []).append(r)
    capped = []
    podcast_name_map = {}
    for sid, items_in_podcast in by_podcast.items():
        capped.extend(items_in_podcast[:max_episodes_per_podcast])
        # Use display_name (col index 5) as podcast name
        if items_in_podcast:
            podcast_name_map[sid] = items_in_podcast[0][5] or sid
    def _ts(x):
        d = x[4]
        if d is None:
            return datetime.min.replace(tzinfo=timezone.utc)
        if d.tzinfo is None:
            return d.replace(tzinfo=timezone.utc)
        return d
    capped.sort(key=_ts, reverse=True)
    capped = capped[:limit]
    print(f"Episodes to process: {len(capped)} (after capping {max_episodes_per_podcast}/podcast)")

    if not capped:
        return {"processed": 0, "insights_persisted": 0, "cost_usd": 0.0}

    # Build (item_id, source_id, title, body) tuples
    work = [(r[0], r[1], r[2], r[3]) for r in capped]
    results = asyncio.run(run_async(work, podcast_name_map, concurrency=concurrency))

    # Build NormalizedItem rows for each accepted insight
    items_to_persist: list[NormalizedItem] = []
    n_insights = n_episodes_with_insights = 0
    n_dropped_slop = 0
    total_in = total_out = 0
    for r in results:
        if not r.get("ok"):
            continue
        episode_id = r["item_id"]
        source_id = r["source_id"]
        title = r["title"] or ""
        total_in += r.get("in_tokens", 0)
        total_out += r.get("out_tokens", 0)
        had_any = False
        for idx, ins in enumerate(r["insights"]):
            claim = (ins.get("claim") or "").strip()
            if not _validate_insight(claim):
                n_dropped_slop += 1
                continue
            had_any = True
            n_insights += 1
            insight_native_id = f"{episode_id}:insight:{idx}"
            items_to_persist.append(NormalizedItem(
                item_id=NormalizedItem.make_id(source_id, insight_native_id),
                source_id=source_id, native_id=insight_native_id,
                item_type=ItemType("post"),  # treat as post-like for stream purposes
                parent_item_id=episode_id,
                title=None,
                body=claim,
                url="",
                published_at=None,
                metrics={
                    "source_quote": (ins.get("source_quote") or "")[:500],
                    "named_entities": ins.get("named_entities", []),
                    "is_extracted_insight": True,
                    "parent_episode_title": title[:200],
                },
                provenance={
                    "adapter": "podcast_insight_extractor",
                    "model": "gemini-2.5-flash",
                    "fetched_at": datetime.now(timezone.utc).isoformat(),
                },
            ))
        if had_any:
            n_episodes_with_insights += 1

    # Persist
    persisted = 0
    if items_to_persist:
        from ..ingest import _persist_items
        # Group by source_id for the existing _persist_items
        from collections import defaultdict
        by_src = defaultdict(list)
        for it in items_to_persist:
            by_src[it.source_id].append(it)
        with storage.connect() as con:
            for src, item_list in by_src.items():
                persisted += _persist_items(con, item_list, src)
            con.commit()

    cost = total_in / 1_000_000 * 0.075 + total_out / 1_000_000 * 0.30
    return {
        "episodes_processed": len(capped),
        "episodes_with_insights": n_episodes_with_insights,
        "insights_persisted": persisted,
        "insights_dropped_slop": n_dropped_slop,
        "tokens_in": total_in, "tokens_out": total_out,
        "cost_usd": round(cost, 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--max-per-podcast", type=int, default=3)
    ap.add_argument("--min-body-chars", type=int, default=800)
    ap.add_argument("--concurrency", type=int, default=6)
    args = ap.parse_args()
    out = fetch_and_extract(
        limit=args.limit, min_body_chars=args.min_body_chars,
        max_episodes_per_podcast=args.max_per_podcast,
        concurrency=args.concurrency,
    )
    print()
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
