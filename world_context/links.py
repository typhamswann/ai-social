"""
Outbound-link extraction.

Adapters store fetched bodies as either HTML (RSS feed content, Substack posts, HN comments,
Stack Exchange answers) or markdown / plain text (Reddit, Manifold descriptions, GitHub
descriptions). This module gives them a uniform `extract_links(body, base_url=None) -> list[str]`
that handles both, deduplicates, normalizes (drops fragments, lowercases host), and filters out
the source's own internal links so cross-link discovery only sees outbound references.

We deliberately do NOT call Firecrawl or any LLM here — link extraction is deterministic and
cheap. Cross-link expansion's whole premise is that this is a free graph operation.
"""

from __future__ import annotations

import re
from urllib.parse import urlparse, urlunparse

from bs4 import BeautifulSoup


# Bare URLs in plain text / markdown. Stops at typical sentence boundaries.
_URL_RE = re.compile(r"https?://[^\s<>'\"\)\]\}]+", re.IGNORECASE)

# Same-publication noise we want to drop from links_out (site-internal navigation).
_SELF_HOSTS_DROP = {
    "twitter.com", "x.com",                       # auto-mentions, not citations
    "news.ycombinator.com",                       # HN-internal item permalinks
    "reddit.com", "redd.it",                      # internal permalinks; we capture these elsewhere
}


def extract_links(body: str | None, *, source_host: str | None = None,
                  drop_self: bool = True, max_per_item: int = 50) -> list[str]:
    """Extract outbound URLs from `body`. Auto-detects HTML vs. plain/markdown.

    Args:
        body: post / comment / article body
        source_host: if provided, links to this host are filtered out (treat as internal)
        drop_self: also filter out platform-internal hosts (twitter.com self-mentions etc.)
        max_per_item: cap per body to keep one viral comment from drowning the link graph

    Returns: deduplicated, order-preserving list of normalized URLs.
    """
    if not body:
        return []

    urls: list[str] = []
    text_for_bare = body

    # If it parses as HTML and contains <a> tags, prefer those (more reliable than regex).
    if "<" in body and ">" in body:
        try:
            soup = BeautifulSoup(body, "html.parser")
            for a in soup.find_all("a", href=True):
                href = a["href"].strip()
                if href.startswith("http://") or href.startswith("https://"):
                    urls.append(href)
            # After pulling <a> hrefs, strip tags so the bare-URL regex doesn't double-count.
            text_for_bare = soup.get_text(" ", strip=True)
        except Exception:
            pass

    # Bare URLs in plain / markdown / leftover text
    for m in _URL_RE.finditer(text_for_bare):
        urls.append(m.group(0).rstrip(".,);"))

    seen: set[str] = set()
    out: list[str] = []
    for u in urls:
        n = _normalize(u)
        if not n:
            continue
        host = _host(n)
        if drop_self and host in _SELF_HOSTS_DROP:
            continue
        if source_host and host == source_host.lower():
            continue
        if n in seen:
            continue
        seen.add(n)
        out.append(n)
        if len(out) >= max_per_item:
            break
    return out


def _normalize(url: str) -> str | None:
    try:
        p = urlparse(url)
        if not p.scheme or not p.netloc:
            return None
        # Drop fragment; lowercase host; strip default ports
        netloc = p.netloc.lower()
        if netloc.endswith(":80") or netloc.endswith(":443"):
            netloc = netloc.rsplit(":", 1)[0]
        return urlunparse((p.scheme.lower(), netloc, p.path, p.params, p.query, ""))
    except Exception:
        return None


def _host(url: str) -> str:
    try:
        return urlparse(url).netloc.lower()
    except Exception:
        return ""
