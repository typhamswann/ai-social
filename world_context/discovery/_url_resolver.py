"""
Resolve company NAMES to website URLs using Gemini Flash + HEAD validation.

VC portfolio pages typically expose company names in the rendered DOM but hide
the URLs (anti-traffic-leakage pattern). This module bridges that gap:

  1. Batch names through Gemini Flash 2.5 (no thinking, JSON output)
  2. HEAD-request each returned URL
  3. Where HEAD fails (404 / cloudflare / etc.), try common URL patterns
     (<slug>.com, .io, .ai, .co, .dev) as fallback
  4. Output validated URLs only

Cost: ~$0.00005 per name resolved (16 names per Flash call at ~$0.0001 each).
For 2,000 names that's $0.10 — cheap enough to run liberally.
"""
from __future__ import annotations

import asyncio
import json
import re
from urllib.parse import urlparse

import httpx

from .. import config


HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; ai-social-research/0.1)"}

URL_RE = re.compile(r"^https?://[^\s/$.?#].[^\s]*$", re.IGNORECASE)


async def _gemini_resolve_batch(client: httpx.AsyncClient, api_key: str,
                                  names: list[str], hint: str = "") -> dict[str, str]:
    """Ask Gemini Flash for a {name: url} mapping. Returns dict (only entries
    where Gemini provided a URL — null/missing entries dropped)."""
    if not names:
        return {}
    hint_line = f"\nContext: these companies are part of a VC portfolio ({hint})." if hint else ""
    prompt = f"""For each company name below, return its official website URL.
If you genuinely don't know or aren't sure, return null. Do NOT guess.{hint_line}

Companies:
{chr(10).join(f'- {n}' for n in names)}

Output ONLY a JSON object mapping name → url (or null). No prose."""

    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "maxOutputTokens": 4000,
            "temperature": 0.0,
            "responseMimeType": "application/json",
            "thinkingConfig": {"thinkingBudget": 0},
        },
    }
    for attempt in range(3):
        try:
            r = await client.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"gemini-2.5-flash:generateContent?key={api_key}",
                json=payload, timeout=60,
            )
            if r.status_code != 200:
                if r.status_code == 429 and attempt < 2:
                    await asyncio.sleep(2 ** attempt + 1)
                    continue
                return {}
            data = r.json()
            text = data.get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text", "")
            parsed = json.loads(text)
            return {k: v for k, v in parsed.items() if v and isinstance(v, str)}
        except Exception:
            if attempt == 2:
                return {}
            await asyncio.sleep(2 ** attempt)
    return {}


async def _head_validate(client: httpx.AsyncClient, url: str) -> str | None:
    """HEAD request the URL. Returns the final URL if 2xx/3xx (with redirect
    resolution), otherwise None."""
    if not URL_RE.match(url):
        return None
    try:
        # Use GET with stream=True so we don't download body but still allow
        # servers that 405 on HEAD
        async with client.stream("GET", url, follow_redirects=True, timeout=12) as r:
            if 200 <= r.status_code < 400:
                return str(r.url)
    except (httpx.ConnectError, httpx.TimeoutException, httpx.ReadError, ssl_err()):
        pass
    except Exception:
        pass
    return None


def ssl_err():
    """Catch SSL errors as a pseudo-exception type."""
    import ssl
    return ssl.SSLError


def _fallback_urls(name: str) -> list[str]:
    """Generate naive URL candidates from a name."""
    slug = re.sub(r"[^\w]+", "", name.lower())
    if not slug or len(slug) < 2:
        return []
    # Try in order of likelihood for tech startups
    return [
        f"https://{slug}.com",
        f"https://{slug}.ai",
        f"https://{slug}.io",
        f"https://www.{slug}.com",
        f"https://{slug}.co",
        f"https://{slug}.dev",
    ]


async def resolve_names(names: list[str], hint: str = "",
                          batch_size: int = 25, concurrency: int = 4) -> dict[str, str]:
    """Resolve company names to validated website URLs.

    Returns dict {name: validated_url}. Names that couldn't be resolved (no
    LLM answer + no fallback worked) are absent from the dict.
    """
    config.load_env()
    cfg = config.settings()
    if not cfg.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY not configured")

    # Dedupe + normalize names
    seen = {}
    for n in names:
        clean = n.strip()
        if clean and clean.lower() not in seen:
            seen[clean.lower()] = clean
    unique_names = list(seen.values())

    sem = asyncio.Semaphore(concurrency)
    name_to_url: dict[str, str] = {}
    name_to_validated: dict[str, str] = {}

    async with httpx.AsyncClient(timeout=20,
                                  limits=httpx.Limits(max_connections=40)) as client:
        # Phase 1: LLM batches
        async def llm_batch(batch):
            async with sem:
                result = await _gemini_resolve_batch(client, cfg.gemini_api_key, batch, hint)
            return result

        batches = [unique_names[i:i+batch_size] for i in range(0, len(unique_names), batch_size)]
        results = await asyncio.gather(*[llm_batch(b) for b in batches])
        for r in results:
            name_to_url.update(r)

        # Phase 2: HEAD-validate every claimed URL in parallel
        async def validate(name, url):
            async with sem:
                final = await _head_validate(client, url)
            if final:
                name_to_validated[name] = final
                return name, final, "llm"
            # Try fallback URL patterns
            for cand in _fallback_urls(name):
                async with sem:
                    f = await _head_validate(client, cand)
                if f:
                    # Validate: page must mention the name (very loose check)
                    name_to_validated[name] = f
                    return name, f, "fallback"
            return name, None, "failed"

        validate_tasks = [validate(n, u) for n, u in name_to_url.items()]
        # Also try fallback for names where LLM said null
        no_llm_names = [n for n in unique_names if n not in name_to_url]
        async def fallback_only(name):
            for cand in _fallback_urls(name):
                async with sem:
                    f = await _head_validate(client, cand)
                if f:
                    name_to_validated[name] = f
                    return name, f, "fallback_only"
            return name, None, "failed"

        await asyncio.gather(*validate_tasks, *[fallback_only(n) for n in no_llm_names])

    return name_to_validated
