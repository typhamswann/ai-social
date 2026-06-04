"""
Substack insight extraction.

For each Substack article (item_type='article') with a substantive body
(>= 800 chars after HTML strip), call an LLM to extract a 1-2 sentence
summary + 2-4 substantive points. Each point becomes its own `post`
item, with body bundled as SUMMARY + POINT and title set to the parent
essay title.

This makes long-form Substack content reachable in streams: personas
don't need the 13K-char raw HTML body (stream rendering caps at 800
chars of markup boilerplate). They read the structured insight,
designed to read on its own and carry the article context with it.

Provider:
  Default = DeepSeek (deepseek-chat via OpenAI-compatible API, $0.14/M
  input + $0.28/M output, no per-day request cap). Quality is
  comparable to Gemini 2.5 Flash on this task; we switched off Gemini
  after hitting its 10K-RPD project cap on a single backfill day.
  Pass --provider gemini to use Gemini Flash 2.5 (also supported,
  cheaper per-token but per-day-capped).

Idempotent: skips essays that already have insights with our adapter
provenance.

Run:
  python -m world_context.discovery.substack_insights [--limit 100]
  python -m world_context.discovery.substack_insights --backfill
  python -m world_context.discovery.substack_insights --provider gemini --limit 100
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from datetime import datetime, timezone

import httpx
from bs4 import BeautifulSoup

from .. import config, storage
from ..adapters.base import NormalizedItem, ItemType


# Provider pricing — used for cost-cap tracking. Keys must match the
# `--provider` CLI option. The runtime selects the API path by name.
PROVIDER_SPEC = {
    "deepseek": {
        "model": "deepseek-chat",
        "price_in_per_m": 0.14,
        "price_out_per_m": 0.28,
        "endpoint": "https://api.deepseek.com/v1/chat/completions",
    },
    "gemini": {
        "model": "gemini-2.5-flash",
        "price_in_per_m": 0.075,
        "price_out_per_m": 0.30,
        # Built into extract_one's gemini branch directly
        "endpoint": None,
    },
}
DEFAULT_PROVIDER = "deepseek"


EXTRACTION_PROMPT = """You are extracting structured insights from a Substack essay.

A persona will read your output INSTEAD of the essay. Each output item
will be presented to them as:

    TITLE: <essay title>
    SUMMARY: <your summary>
    POINT: <one of your points>

So the TITLE + SUMMARY together must let a reader who hasn't seen the
essay understand what it's about. The POINTS are the meat — what the
reader actually takes away.

The first paragraph of a Substack post is often a subscription pitch
or "hello premium subs" greeting — IGNORE those and find the actual
argument.

Your output has two parts:

  1. SUMMARY: 1-2 sentences (max ~250 chars) capturing what the essay is
     about and the author's central argument. Written in the author's
     voice — no "the author argues that" framing. This is the context
     that travels with every point.

  2. POINTS: 2-4 SUBSTANTIVE takeaways. Quality over quantity. Each
     point should be MEATY — capture a real argument, mechanism, set
     of connected evidence, or developed observation. NOT a single
     atomic fact ripped from context.

     Each point must:
     • Combine related observations / evidence / claims into one
       coherent thought. If the essay makes 3 small connected
       observations to support a single conclusion, that is ONE point,
       not three.
     • Be SPECIFIC — include numbers, named entities, dates, mechanisms.
       Vague directional claims are useless.
     • Stand on its own (a reader who only sees TITLE + SUMMARY + this
       point understands the takeaway).
     • Be 2-5 sentences, ~200-600 chars. Don't pad — but don't strip
       all context either.
     • Be SURPRISING or non-obvious — something a smart reader would
       screenshot or quote in conversation.

Look for:
  • Quantified claims (numbers, percentages, dollar amounts)
  • Specific claims about what a company / government / person is doing,
    grounded with evidence
  • Predictions with timelines, mechanisms behind them
  • Cross-domain connections the author drew
  • "Off the record" / unintended admissions
  • Push-back against an established view, with the reasons given

Reject:
  • Subscription pitches, paywall teases, "premium subs" greetings
  • "I'll be writing about X next week" announcements
  • Setup talk ("today I want to discuss")
  • Vague directional ("X is on the rise", "Y is transforming")
  • Restatements of common knowledge
  • Aspirational mission statements without concrete plan or numbers
  • Atomic facts that need other context to make sense — combine with
    related material into one bigger point, or drop

If the essay has fewer than 2 substantive points, return only what
passes the bar. If purely promotional, return empty summary + empty
points list.

Return ONLY valid JSON, no preamble:
{{
  "summary": "1-2 sentences",
  "points": [
    {{"point": "2-5 sentences capturing one substantive takeaway",
      "supporting_quote": "(optional) one direct quote from the essay",
      "named_entities": [...]}},
    ...
  ]
}}

PUBLICATION: {pub_name}
ESSAY TITLE: {title}
ESSAY TEXT:
{body}
"""


# ── HTML → plain text ─────────────────────────────────────────────────────────

def html_to_text(html: str) -> str:
    """Strip HTML, drop tags / images / scripts / pure-link blocks. Keep the prose.

    Substack essays are nearly all <p>-wrapped with occasional <blockquote> /
    <h2> / <ul>. We retain blockquotes as paragraphs (they often contain the
    quoted thesis) but strip <a> link text only when it's the entire content
    of a paragraph (subscription-link CTAs).
    """
    if not html:
        return ""
    soup = BeautifulSoup(html, "html.parser")
    # Remove obvious noise
    for tag in soup(["script", "style", "noscript", "iframe", "img", "svg",
                     "figure", "figcaption", "button"]):
        tag.decompose()
    # Drop CTA-only paragraphs: a <p> whose entire content is a single link
    for p in soup.find_all("p"):
        anchors = p.find_all("a")
        if len(anchors) == 1 and p.get_text(strip=True) == anchors[0].get_text(strip=True):
            p.decompose()
    text = soup.get_text(separator="\n", strip=True)
    # Collapse runs of whitespace; keep paragraph breaks.
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ── LLM call (provider-routed) ────────────────────────────────────────────────

def _strip_codefence(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        # ```json\n...\n``` or ```\n...\n```
        text = text.split("```", 2)[1].lstrip("json").lstrip("JSON").strip()
        if text.endswith("```"):
            text = text[:-3].strip()
    return text


async def _extract_gemini(client: httpx.AsyncClient, api_key: str,
                           prompt: str) -> dict:
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "maxOutputTokens": 2000,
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
                json=payload, timeout=60,
            )
            if r.status_code == 200:
                data = r.json()
                text = data.get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text", "")
                in_t = data.get("usageMetadata", {}).get("promptTokenCount", 0)
                out_t = data.get("usageMetadata", {}).get("candidatesTokenCount", 0)
                text = _strip_codefence(text)
                try:
                    parsed = json.loads(text)
                    return {"ok": True, "parsed": parsed,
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


async def _extract_deepseek(client: httpx.AsyncClient, api_key: str,
                             prompt: str) -> dict:
    """OpenAI-compatible call to DeepSeek. response_format=json_object
    forces strict JSON output (no markdown fences to strip)."""
    payload = {
        "model": "deepseek-chat",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 2000,
        "temperature": 0.3,
        "response_format": {"type": "json_object"},
    }
    headers = {"Authorization": f"Bearer {api_key}",
               "Content-Type": "application/json"}
    for attempt in range(3):
        try:
            r = await client.post(
                "https://api.deepseek.com/v1/chat/completions",
                json=payload, headers=headers, timeout=120,
            )
            if r.status_code == 200:
                data = r.json()
                text = data["choices"][0]["message"]["content"]
                usage = data.get("usage", {})
                in_t = usage.get("prompt_tokens", 0)
                out_t = usage.get("completion_tokens", 0)
                text = _strip_codefence(text)
                try:
                    parsed = json.loads(text)
                    return {"ok": True, "parsed": parsed,
                            "in_tokens": in_t, "out_tokens": out_t}
                except Exception as e:
                    return {"ok": False, "error": f"json parse: {e}", "raw": text[:200]}
            if r.status_code == 429 or 500 <= r.status_code < 600:
                await asyncio.sleep(2 ** attempt + 1)
                continue
            return {"ok": False, "error": f"HTTP {r.status_code}: {r.text[:200]}"}
        except Exception as e:
            if attempt == 2:
                return {"ok": False, "error": f"{type(e).__name__}: {e!r}"[:200]}
            await asyncio.sleep(2 ** attempt)
    return {"ok": False, "error": "exhausted"}


async def extract_one(client: httpx.AsyncClient, api_key: str,
                       title: str, body: str, pub_name: str,
                       max_input_chars: int = 12000,
                       provider: str = DEFAULT_PROVIDER) -> dict:
    prompt = EXTRACTION_PROMPT.format(
        pub_name=pub_name,
        title=title or "(no title)",
        body=body[:max_input_chars],
    )
    if provider == "gemini":
        r = await _extract_gemini(client, api_key, prompt)
    elif provider == "deepseek":
        r = await _extract_deepseek(client, api_key, prompt)
    else:
        return {"ok": False, "error": f"unknown provider: {provider}"}
    if not r.get("ok"):
        return r
    parsed = r["parsed"]
    return {
        "ok": True,
        "summary": (parsed.get("summary") or "").strip(),
        "points": parsed.get("points", []) or [],
        "in_tokens": r.get("in_tokens", 0),
        "out_tokens": r.get("out_tokens", 0),
    }


# ── Validation ────────────────────────────────────────────────────────────────

# Anti-patterns that signal vague directional / promotional output. Slop
# patterns are deliberately strict: easier to drop a borderline good output
# than to leak boilerplate into the stream.
SLOP_PATTERNS = [
    r"\bis on the rise\b", r"\bis becoming a trend\b", r"\bis the future of\b",
    r"\bhighlights the importance\b", r"\bunderscores the need\b",
    r"\bis becoming increasingly\b", r"\bcontinues to grow\b",
    r"\bis transforming\b", r"\bis revolutionizing\b",
    r"\bplay a crucial role\b", r"\bremains a key\b",
    r"\bsubscribe (?:to|for|today|now)\b", r"\bpremium subs\b",
    r"\bpaid subscribers?\b", r"\bfree (?:edition|version|subs)\b",
    r"^the (?:article|essay|post|piece|guest|host|author|writer) "
    r"(?:says|argues|discusses|notes|claims|writes)",
    r"^(?:in|with) (?:this|today's) (?:essay|post|piece|article)",
]


def _validate_point(point: str) -> bool:
    """A point should be 1-5 sentences, ~80-900 chars. Below 80 is too thin
    to carry context; above 900 is bloat. Rejects slop patterns and points
    with no concrete grounding (numbers or named entities)."""
    if not point or len(point) < 80 or len(point) > 900:
        return False
    low = point.lower()
    for pat in SLOP_PATTERNS:
        if re.search(pat, low):
            return False
    # Require at least one number OR named entity (capitalized word).
    if not re.search(r"\d|[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*", point):
        return False
    return True


def _validate_summary(summary: str) -> bool:
    """1-2 sentence summary; ~50-400 chars. Looser than point validation
    because a summary can be more abstract."""
    if not summary or len(summary) < 50 or len(summary) > 400:
        return False
    low = summary.lower()
    for pat in SLOP_PATTERNS:
        if re.search(pat, low):
            return False
    return True


def render_item_body(summary: str, point: str) -> str:
    """Render the persona-facing body text for one extracted item.

    The title goes in NormalizedItem.title (so it lands in the ITEM TITLE
    field of triage prompts). Body bundles SUMMARY + POINT so each row
    carries the article's context AND the specific takeaway.
    """
    return f"SUMMARY: {summary}\n\nPOINT: {point}"


# ── Orchestration ─────────────────────────────────────────────────────────────

async def run_async(rows: list, pub_name_by_source: dict[str, str],
                     concurrency: int = 6, cap_usd: float | None = None,
                     provider: str = DEFAULT_PROVIDER) -> list[dict]:
    """rows = list of (item_id, source_id, title, plain_text_body)."""
    config.load_env()
    cfg = config.settings()
    if provider == "gemini":
        api_key = cfg.gemini_api_key
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY not configured")
    elif provider == "deepseek":
        api_key = cfg.deepseek_api_key
        if not api_key:
            raise RuntimeError("DEEPSEEK_API_KEY not configured")
    else:
        raise RuntimeError(f"unknown provider: {provider}")

    spec = PROVIDER_SPEC[provider]
    price_in = spec["price_in_per_m"]
    price_out = spec["price_out_per_m"]
    print(f"  provider={provider} model={spec['model']}  "
          f"pricing: ${price_in}/M in + ${price_out}/M out", flush=True)

    sem = asyncio.Semaphore(concurrency)
    results: list[dict] = []
    t0 = time.time()
    done = 0
    total_in = total_out = 0
    cost_so_far = [0.0]
    cap_hit = [False]

    def cost(in_t, out_t):
        return in_t / 1_000_000 * price_in + out_t / 1_000_000 * price_out

    async with httpx.AsyncClient(timeout=130) as client:
        async def one(item_id, source_id, title, body):
            nonlocal done, total_in, total_out
            if cap_hit[0]:
                return {"ok": False, "error": "cap_reached", "item_id": item_id,
                        "source_id": source_id, "title": title}
            async with sem:
                pub_name = pub_name_by_source.get(source_id, source_id)
                r = await extract_one(client, api_key, title, body, pub_name,
                                       provider=provider)
            r["item_id"] = item_id
            r["source_id"] = source_id
            r["title"] = title
            r["provider"] = provider
            done += 1
            if r.get("ok"):
                in_t = r.get("in_tokens", 0)
                out_t = r.get("out_tokens", 0)
                total_in += in_t
                total_out += out_t
                cost_so_far[0] = cost(total_in, total_out)
                if cap_usd is not None and cost_so_far[0] >= cap_usd:
                    cap_hit[0] = True
                    print(f"  ⚠ cap hit at ${cost_so_far[0]:.4f} (>= ${cap_usd}); "
                          f"remaining items will be skipped", flush=True)
            if done % 20 == 0:
                elapsed = time.time() - t0
                rate = done / max(elapsed, 0.1)
                print(f"  {done}/{len(rows)} ({rate:.1f}/s, ${cost_so_far[0]:.4f} so far)",
                      flush=True)
            return r

        results = await asyncio.gather(
            *[one(*row) for row in rows]
        )
    return results


def fetch_and_extract(*, limit: int = 200, min_body_chars: int = 800,
                      max_essays_per_pub: int = 3,
                      concurrency: int = 6,
                      cap_usd: float | None = None,
                      backfill: bool = False,
                      lookback_days: int = 2,
                      provider: str = DEFAULT_PROVIDER) -> dict:
    """One pass over Substack essays lacking insights.

    `lookback_days` matches stream-build's freshness window (48h
    `published_at` filter): essays older than that never reach a persona
    stream, so extracting insights from them is wasted LLM cost. Set to
    a larger value (or 0) only for one-off backfill — the daily cron
    should always use the default."""
    with storage.connect(read_only=True) as con:
        # Pull substack articles that don't already have insight children with
        # our adapter provenance. The LEFT JOIN dedupes on parent_item_id.
        # Filter on published_at to match stream-build's window — see docstring.
        published_filter = ""
        params: list = [min_body_chars]
        if lookback_days and not backfill:
            published_filter = (
                f"AND (i.published_at IS NULL OR "
                f"i.published_at > now() - INTERVAL {int(lookback_days)} DAY)"
            )
        rows = con.execute(
            f"""
            SELECT i.item_id, i.source_id, i.title, i.body, i.published_at, s.display_name
            FROM items i
            JOIN sources s ON i.source_id = s.source_id
            LEFT JOIN (
                SELECT DISTINCT parent_item_id FROM items
                WHERE provenance LIKE '%substack_insight_extractor%'
            ) ex ON ex.parent_item_id = i.item_id
            WHERE s.platform = 'substack'
              AND i.item_type = 'article'
              AND i.body IS NOT NULL
              AND LENGTH(i.body) >= ?
              AND ex.parent_item_id IS NULL
              {published_filter}
            ORDER BY i.published_at DESC NULLS LAST
            """,
            params,
        ).fetchall()

    print(f"Substack essays needing extraction: {len(rows):,}")
    if not rows:
        return {"processed": 0, "insights_persisted": 0, "cost_usd": 0.0}

    # Strip HTML up front; drop essays where stripped text falls below floor
    # (e.g. paywalled essays where the RSS body is just a paywall stub).
    stripped: list[tuple] = []  # (item_id, source_id, title, plain_body, pub_name)
    pub_name_map: dict[str, str] = {}
    n_dropped_too_short = 0
    for r in rows:
        item_id, source_id, title, body, _pub, display_name = r
        plain = html_to_text(body or "")
        if len(plain) < min_body_chars:
            n_dropped_too_short += 1
            continue
        stripped.append((item_id, source_id, title, plain))
        pub_name_map[source_id] = display_name or source_id

    print(f"  after HTML strip + min-length filter: {len(stripped):,} essays "
          f"(dropped {n_dropped_too_short:,} as too-short post-strip)")

    # Cap per publication so a single Substack with 100 archived essays
    # doesn't dominate the run (or burn the cap before we get breadth).
    by_pub: dict[str, list] = {}
    for row in stripped:
        by_pub.setdefault(row[1], []).append(row)
    capped: list = []
    for sid, essays in by_pub.items():
        capped.extend(essays[:max_essays_per_pub])
    capped = capped[:limit] if not backfill else capped

    print(f"Essays to process: {len(capped):,} (cap {max_essays_per_pub}/pub, "
          f"limit {'∞ (backfill)' if backfill else limit})")
    if cap_usd is not None:
        print(f"Cost cap: ${cap_usd:.2f}")
    if not capped:
        return {"processed": 0, "insights_persisted": 0, "cost_usd": 0.0}

    results = asyncio.run(run_async(capped, pub_name_map,
                                    concurrency=concurrency, cap_usd=cap_usd,
                                    provider=provider))

    # Index parent essays by item_id so we can inherit published_at onto
    # each child insight (the stream selector filters by recency window;
    # insights with NULL published_at are invisible to the subscription path).
    parent_published_at: dict[str, object] = {}
    for r in capped:
        # capped row shape: (item_id, source_id, title, plain_body) per
        # the build above. Original `rows` had the published_at; rebuild
        # the lookup from the source query now.
        pass
    if capped:
        with storage.connect(read_only=True) as con:
            ids = [row[0] for row in capped]
            marks = ",".join(["?"] * len(ids))
            for it_id, pub in con.execute(
                f"SELECT item_id, published_at FROM items WHERE item_id IN ({marks})",
                ids,
            ).fetchall():
                parent_published_at[it_id] = pub

    # Build NormalizedItem rows. New shape: one item per point, with the
    # body bundled as TITLE + SUMMARY + POINT so each row carries article
    # context. No separate thesis/summary row — the summary travels in
    # every point's body.
    items_to_persist: list[NormalizedItem] = []
    n_points = 0
    n_essays_with_output = 0
    n_dropped_slop = 0
    n_dropped_summary_slop = 0
    n_essays_no_summary = 0
    total_in = total_out = 0
    for r in results:
        if not r.get("ok"):
            continue
        essay_id = r["item_id"]
        source_id = r["source_id"]
        title = (r["title"] or "").strip()
        total_in += r.get("in_tokens", 0)
        total_out += r.get("out_tokens", 0)

        summary = (r.get("summary") or "").strip()
        if not _validate_summary(summary):
            if summary:
                n_dropped_summary_slop += 1
            else:
                n_essays_no_summary += 1
            # Without a usable summary, we can't bundle context. Skip entire essay.
            continue

        had_any = False
        for idx, p in enumerate(r.get("points", [])):
            point = (p.get("point") or "").strip()
            if not _validate_point(point):
                n_dropped_slop += 1
                continue
            body = render_item_body(summary, point)
            had_any = True
            n_points += 1
            point_native = f"{essay_id}:point:{idx}"
            # Use the parent essay's title verbatim so triage prompts get
            # ITEM TITLE: <real essay title> rather than an empty string.
            display_title = title[:200] if title else None
            items_to_persist.append(NormalizedItem(
                item_id=NormalizedItem.make_id(source_id, point_native),
                source_id=source_id, native_id=point_native,
                item_type=ItemType("post"),
                parent_item_id=essay_id,
                title=display_title,
                body=body,
                url="",
                # Inherit parent essay's published_at so the stream's
                # recency-windowed selector surfaces this insight in the
                # same window the parent essay would appear in.
                published_at=parent_published_at.get(essay_id),
                metrics={
                    "essay_summary": summary,
                    "point": point,
                    "supporting_quote": (p.get("supporting_quote") or "")[:500],
                    "named_entities": p.get("named_entities", []),
                    "is_extracted_insight": True,
                    "parent_essay_title": title[:200],
                },
                provenance={
                    "adapter": "substack_insight_extractor",
                    "kind": "point",
                    "schema_version": "v2",  # title+summary+point bundle
                    "provider": provider,
                    "model": PROVIDER_SPEC[provider]["model"],
                    "fetched_at": datetime.now(timezone.utc).isoformat(),
                },
            ))
        if had_any:
            n_essays_with_output += 1

    persisted = 0
    if items_to_persist:
        from ..ingest import _persist_items
        from collections import defaultdict
        by_src: dict = defaultdict(list)
        for it in items_to_persist:
            by_src[it.source_id].append(it)
        # DuckDB is single-writer. Retry the persist with backoff so we
        # don't lose API-call output if another writer (e.g. concurrent
        # ingest) momentarily holds the lock.
        attempt = 0
        max_attempts = 12
        while attempt < max_attempts:
            try:
                with storage.connect() as con:
                    for src, item_list in by_src.items():
                        persisted += _persist_items(con, item_list, src)
                    con.commit()
                break
            except Exception as e:
                attempt += 1
                wait = min(2 ** attempt, 60)
                msg = repr(e)
                if "Conflicting lock" in msg or "Could not set lock" in msg:
                    print(f"  [persist] DB locked (attempt {attempt}/{max_attempts}); "
                          f"waiting {wait}s…", flush=True)
                    time.sleep(wait)
                    persisted = 0   # reset; we'll redo from scratch on next attempt
                else:
                    raise
        else:
            # Couldn't persist via DB. Dump to a JSONL fallback so the API
            # output isn't lost.
            from pathlib import Path
            fallback = Path("data/eval") / f"substack_insights_unwritten_{int(time.time())}.jsonl"
            fallback.parent.mkdir(parents=True, exist_ok=True)
            with fallback.open("w") as fh:
                for it in items_to_persist:
                    fh.write(json.dumps(it.to_db_row(), default=str) + "\n")
            print(f"  ⚠ persist exhausted retries; dumped {len(items_to_persist)} "
                  f"items to {fallback}", flush=True)

    spec = PROVIDER_SPEC[provider]
    cost = (total_in / 1_000_000 * spec["price_in_per_m"]
            + total_out / 1_000_000 * spec["price_out_per_m"])
    return {
        "provider": provider,
        "model": spec["model"],
        "essays_processed": len(capped),
        "essays_with_output": n_essays_with_output,
        "points_persisted": n_points,
        "items_persisted": persisted,
        "points_dropped_slop": n_dropped_slop,
        "summary_dropped_slop": n_dropped_summary_slop,
        "essays_no_summary": n_essays_no_summary,
        "tokens_in": total_in, "tokens_out": total_out,
        "cost_usd": round(cost, 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=200,
                    help="Max essays per run (ignored if --backfill)")
    ap.add_argument("--max-per-pub", type=int, default=3,
                    help="Per-pub cap to keep a single Substack from dominating")
    ap.add_argument("--min-body-chars", type=int, default=800,
                    help="Skip essays whose stripped text is shorter than this")
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--cap-usd", type=float, default=None,
                    help="Hard cost cap; processing halts when exceeded")
    ap.add_argument("--backfill", action="store_true",
                    help="Process every unprocessed essay (ignores --limit AND "
                         "--lookback-days). Use ONLY for one-off backfill — the "
                         "daily cron should never set this.")
    ap.add_argument("--lookback-days", type=int, default=2,
                    help="Match stream-build's 48h freshness window. Essays "
                         "published earlier never reach a persona stream so "
                         "extracting insights from them wastes LLM cost.")
    ap.add_argument("--provider", choices=list(PROVIDER_SPEC.keys()),
                    default=DEFAULT_PROVIDER,
                    help="LLM provider (default: deepseek)")
    args = ap.parse_args()
    out = fetch_and_extract(
        provider=args.provider,
        limit=args.limit,
        min_body_chars=args.min_body_chars,
        max_essays_per_pub=args.max_per_pub,
        concurrency=args.concurrency,
        cap_usd=args.cap_usd,
        backfill=args.backfill,
        lookback_days=args.lookback_days,
    )
    print()
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
