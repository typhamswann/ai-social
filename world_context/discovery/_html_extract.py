"""
Shared HTML-extraction helpers: published date parsing + readability text.

Used by yc_company_blogs, vc_portfolio_scraper, blog_scraper, hn_url_follower.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone


# Common publish-date patterns in article HTML, ordered by reliability.
# Each pattern's first capture group is the date string.
DATE_PATTERNS = [
    # Open Graph / article meta (most reliable on modern blogs)
    r'<meta\s+(?:property|name)=["\']article:published_time["\']\s+content=["\']([^"\']+)["\']',
    r'<meta\s+content=["\']([^"\']+)["\']\s+(?:property|name)=["\']article:published_time["\']',
    # Open Graph alternates
    r'<meta\s+(?:property|name)=["\']og:article:published_time["\']\s+content=["\']([^"\']+)["\']',
    r'<meta\s+(?:property|name)=["\']og:published_time["\']\s+content=["\']([^"\']+)["\']',
    # Generic publish date
    r'<meta\s+(?:property|name)=["\']publish[-_]?date["\']\s+content=["\']([^"\']+)["\']',
    r'<meta\s+(?:property|name)=["\']pubdate["\']\s+content=["\']([^"\']+)["\']',
    r'<meta\s+(?:property|name)=["\']date["\']\s+content=["\']([^"\']+)["\']',
    r'<meta\s+(?:property|name)=["\']dc\.date["\']\s+content=["\']([^"\']+)["\']',
    r'<meta\s+(?:property|name)=["\']DC\.date\.issued["\']\s+content=["\']([^"\']+)["\']',
    # WordPress-style
    r'<meta\s+(?:property|name)=["\']article:modified_time["\']\s+content=["\']([^"\']+)["\']',
    # Twitter card variants
    r'<meta\s+(?:property|name)=["\']twitter:label1["\']\s+content=["\']Date["\'][^>]*>\s*<meta\s+(?:property|name)=["\']twitter:data1["\']\s+content=["\']([^"\']+)["\']',
    # <time> elements with datetime attribute (HTML5 standard for dates)
    r'<time[^>]+datetime=["\']([^"\']+)["\']',
]
DATE_PATTERN_RES = [re.compile(p, re.IGNORECASE) for p in DATE_PATTERNS]


def extract_published_at(html: str) -> datetime | None:
    """Try to extract article publication date from HTML.

    Tries (in order):
      1. <meta property="article:published_time" ...> and aliases
      2. <time datetime="..."> elements
      3. JSON-LD with `datePublished` field

    Returns datetime in UTC or None.
    """
    if not html:
        return None
    # 1 & 2: regex meta + time tags
    for rgx in DATE_PATTERN_RES:
        m = rgx.search(html)
        if m:
            dt = _parse_dt(m.group(1))
            if dt:
                return dt
    # 3: JSON-LD blocks (used by NYT, Vox, many news sites)
    for m in re.finditer(
        r'<script[^>]+type=["\']application/ld\+json["\'][^>]*>([^<]+)</script>',
        html, re.IGNORECASE | re.DOTALL,
    ):
        try:
            data = json.loads(m.group(1))
            dt = _find_date_in_jsonld(data)
            if dt:
                return dt
        except Exception:
            continue
    return None


def _find_date_in_jsonld(node) -> datetime | None:
    """Recursively find datePublished in a JSON-LD structure."""
    if isinstance(node, dict):
        for k in ("datePublished", "dateCreated", "uploadDate"):
            v = node.get(k)
            if v:
                dt = _parse_dt(v)
                if dt:
                    return dt
        for v in node.values():
            r = _find_date_in_jsonld(v)
            if r:
                return r
    elif isinstance(node, list):
        for item in node:
            r = _find_date_in_jsonld(item)
            if r:
                return r
    return None


def _parse_dt(s: str) -> datetime | None:
    """Parse ISO-ish datetime strings. Returns timezone-aware UTC datetime."""
    if not s:
        return None
    s = s.strip()
    # ISO 8601 — most common from meta tags
    try:
        # Handle Z suffix and offsets
        s_norm = s.replace("Z", "+00:00")
        dt = datetime.fromisoformat(s_norm)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        # Reject implausible dates (before 2000, after 2030)
        if dt.year < 2000 or dt.year > 2030:
            return None
        return dt
    except Exception:
        pass
    # RFC 2822 fallback (sometimes appears in pubdate)
    try:
        from email.utils import parsedate_to_datetime
        dt = parsedate_to_datetime(s)
        if dt and 2000 <= dt.year <= 2030:
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt
    except Exception:
        pass
    # Common US format: "April 25, 2026" or "Apr 25, 2026"
    m = re.match(
        r"^(?:(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)[a-z]*,?\s+)?"
        r"(?:(\d{1,2})\s+)?"
        r"(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+"
        r"(?:(\d{1,2}),?\s+)?(\d{4})",
        s, re.IGNORECASE,
    )
    if m:
        try:
            day_a, mon, day_b, year = m.groups()
            day = day_a or day_b or "1"
            from datetime import datetime as _dt
            dt = _dt.strptime(f"{day} {mon} {year}", "%d %b %Y")
            return dt.replace(tzinfo=timezone.utc)
        except Exception:
            pass
    return None


def extract_article(html: str) -> dict:
    """Run readability-lxml + extract published_at. Returns
    {title, text, n_chars, published_at}."""
    out = {"title": None, "text": "", "n_chars": 0, "published_at": None}
    if not html or len(html) < 200:
        return out
    out["published_at"] = extract_published_at(html)
    try:
        from readability import Document
        from bs4 import BeautifulSoup
        doc = Document(html)
        out["title"] = (doc.short_title() or "").strip()
        soup = BeautifulSoup(doc.summary(), "html.parser")
        text = soup.get_text(separator="\n", strip=True)
        text = re.sub(r"\n{3,}", "\n\n", text)
        out["text"] = text
        out["n_chars"] = len(text)
    except Exception:
        pass
    return out
