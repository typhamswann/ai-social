"""Article card renderer — Playwright captures of live article URLs.

Three variants:
  PARAGRAPH_SCRAP — substack / blog: scroll to a quoted phrase via DOM tree
                    walker, inject a yellow <mark> highlight, crop tight to
                    the parent paragraph
  MOBILE_SCROLL   — news article: iPhone viewport, scroll past the masthead
                    to where the headline + lede sit, capture the top view
  ARXIV_ABSTRACT  — arxiv.org/abs/<id> landing page: capture the title +
                    authors + abstract blockquote

Variant picker: routes by source platform with a small randomization so
multiple article posts in the same run don't all look identical.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Optional

from . import _capture

ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = ROOT / "data" / "media" / "article_cards"
OUT_DIR.mkdir(parents=True, exist_ok=True)


class ArticleRenderError(RuntimeError):
    """Capture failed — caller falls back to LINK_ONLY for this post."""


# ── Variant picker ────────────────────────────────────────────────────────────
def pick_variant_paragraph_preferred(item: dict) -> str:
    """Variant picker — strictly clean-source allowlist gated.

    The capture-strategies test rig (see scripts/test_article_capture_strategies.py)
    showed that aggressive CSS-based banner removal is unreliable: it kills
    article content on some sites while failing to remove banners on others.
    Rather than play whack-a-mole, we restrict ALL screenshot variants to a
    CLEAN_SCREENSHOT_DOMAINS allowlist of sites that render cleanly without
    cookie banners / privacy modals / sticky navs / sign-in popups.

    Everything else returns LINK_ONLY → Frame-B link card alone, no image.
    Better to have no screenshot than one with a "Your privacy" banner over it.

    Order of preference:
      • not capture-eligible (forum/social/blocklist)  → LINK_ONLY
      • arxiv URL                                       → ARXIV_ABSTRACT (clean)
      • source not on CLEAN allowlist                   → LINK_ONLY
      • has quotable phrase                             → PARAGRAPH_SCRAP
      • no quotable phrase, clean source                → MOBILE_SCROLL
    """
    url = item.get("url") or ""
    source_id = (item.get("source_id") or "").lower()
    if not _capture.is_capture_eligible(url):
        return "LINK_ONLY"

    # arxiv → ARXIV_ABSTRACT (already a clean target — abstract block only)
    if "arxiv" in source_id or "arxiv.org" in url:
        return "ARXIV_ABSTRACT"

    # Gate on the clean-screenshot allowlist. Sites NOT on the allowlist get
    # LINK_ONLY regardless of whether they have a quotable phrase — we don't
    # trust the page to be clean enough to screenshot.
    if not _capture.is_screenshot_clean(url):
        return "LINK_ONLY"

    quote = _extract_quotable_phrase(item)
    if quote:
        return "PARAGRAPH_SCRAP"
    return "MOBILE_SCROLL"


# Backwards-compat alias for the previous randomized picker. New code should
# call pick_variant_paragraph_preferred directly.
def pick_variant_for_item(item: dict, persona_id: str = "") -> str:
    return pick_variant_paragraph_preferred(item)


def _extract_quotable_phrase(item: dict) -> Optional[str]:
    """Find a verbatim phrase in the item's body that's worth highlighting.

    Substack insight children encode the key claim in body as:
        SUMMARY: <thesis>
        POINT: <specific claim>
    For other items, we pull the longest "complete sentence" between 12-30
    words from the first ~800 chars of body.

    Stream items carry body_snippet (300 chars) instead of body — we use
    whichever's available, fall back to body_snippet if body is empty.
    """
    body = ((item.get("body") or item.get("body_snippet") or "")).strip()
    if not body:
        return None

    # Substack insight format
    point_match = re.search(r"POINT:\s*(.+?)(?:\n\n|$)", body, re.DOTALL)
    if point_match:
        point = point_match.group(1).strip()
        # Take the first sentence
        first_sent = re.split(r"(?<=[.!?])\s+", point)[0].strip()
        words = first_sent.split()
        if 8 <= len(words) <= 35:
            return first_sent

    # Generic: find a sentence between 12-30 words in the first 800 chars
    clean = re.sub(r"<[^>]+>", "", body[:800])
    clean = re.sub(r"\s+", " ", clean).strip()
    sentences = re.split(r"(?<=[.!?])\s+", clean)
    candidates = [s for s in sentences if 12 <= len(s.split()) <= 30]
    if not candidates:
        return None
    # Prefer sentences with numbers/dates/named entities (more screenshot-able)
    def score(s: str) -> tuple:
        has_digit = any(c.isdigit() for c in s)
        has_cap = sum(1 for w in s.split()[1:] if w and w[0].isupper())
        return (has_digit, has_cap, -abs(20 - len(s.split())))
    candidates.sort(key=score, reverse=True)
    return candidates[0]


# ── Capture functions ────────────────────────────────────────────────────────
def _hash_render(item_id: str, variant: str) -> str:
    return hashlib.sha1(f"{item_id}::{variant}".encode()).hexdigest()[:16]


def _out_path(item_id: str, variant: str) -> Path:
    return OUT_DIR / f"{variant}_{_hash_render(item_id, variant)}.png"


def render_paragraph_scrap(item: dict) -> dict:
    """Live-capture: load the article, scroll to the quoted phrase, inject a
    yellow <mark> highlight on it, crop tight to the parent <p>.

    Wrapped in PW_LOCK because Playwright sync API is not thread-safe across
    threads; the engagement runner's item ThreadPool calls this concurrently."""
    url = item.get("url") or ""
    # Try the snippet first; if it doesn't yield a good phrase, fetch full body.
    quote = _extract_quotable_phrase(item)
    if not quote and item.get("item_id"):
        try:
            from .. import storage
            with storage.connect() as con:
                row = con.execute("SELECT body FROM items WHERE item_id=?",
                                  [item["item_id"]]).fetchone()
                if row and row[0]:
                    quote = _extract_quotable_phrase({**item, "body": row[0]})
        except Exception:
            pass
    if not quote:
        raise ArticleRenderError("no quotable phrase found in body")

    out = _out_path(item["item_id"], "PARAGRAPH_SCRAP")
    if out.exists():
        return {"kind": "image", "path": str(out.relative_to(ROOT)),
                "variant": "PARAGRAPH_SCRAP", "alt": _alt_text(item, quote)}

    return _capture.run_pw(_render_paragraph_scrap_inner, item, quote, out, url)


def _render_paragraph_scrap_inner(item: dict, quote: str, out: Path, url: str) -> dict:
    ctx = _capture.get_desktop_context()
    page = _capture.open_page(ctx, url, settle_ms=1800)

    js_highlight = """
    (phrase) => {
      const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
      let node;
      while ((node = walker.nextNode())) {
        const idx = node.nodeValue.indexOf(phrase);
        if (idx >= 0) {
          const before = node.nodeValue.slice(0, idx);
          const match  = node.nodeValue.slice(idx, idx + phrase.length);
          const after  = node.nodeValue.slice(idx + phrase.length);
          const span = document.createElement('mark');
          span.textContent = match;
          span.style.background = 'rgba(252, 230, 90, 0.85)';
          span.style.padding = '2px 0';
          span.style.boxShadow = '0 0 0 2px rgba(252, 230, 90, 0.85)';
          span.id = '__article_highlight__';
          const parent = node.parentNode;
          if (before) parent.insertBefore(document.createTextNode(before), node);
          parent.insertBefore(span, node);
          if (after)  parent.insertBefore(document.createTextNode(after), node);
          parent.removeChild(node);
          return true;
        }
      }
      return false;
    }
    """
    try:
        found = page.evaluate(js_highlight, quote)
    except Exception as e:
        page.close()
        raise ArticleRenderError(f"highlight inject failed: {e!r}") from e

    if not found:
        # Phrase might have nested HTML inside it (links, em tags). Try the
        # first 60 chars only as a fallback.
        try:
            short = quote[:60].rsplit(" ", 1)[0]
            found = page.evaluate(js_highlight, short)
        except Exception:
            found = False
    if not found:
        page.close()
        raise ArticleRenderError("highlight phrase not found in DOM")

    try:
        page.evaluate(
            "document.getElementById('__article_highlight__').scrollIntoView({block:'center'})"
        )
        page.wait_for_timeout(500)
        bbox = page.evaluate("""
            () => {
              const el = document.getElementById('__article_highlight__');
              let p = el;
              while (p && p.tagName !== 'P' && p !== document.body) p = p.parentElement;
              if (!p) p = el;
              const r = p.getBoundingClientRect();
              return {x: r.x, y: r.y, w: r.width, h: r.height};
            }
        """)
    except Exception as e:
        page.close()
        raise ArticleRenderError(f"bbox eval failed: {e!r}") from e

    pad_top, pad_bot = 60, 70
    pad_l, pad_r = 24, 24
    clip_x = max(0, int(bbox["x"] - pad_l))
    clip_y = max(0, int(bbox["y"] - pad_top))
    clip_w = int(bbox["w"] + pad_l + pad_r)
    clip_h = int(bbox["h"] + pad_top + pad_bot)
    try:
        page.screenshot(
            path=str(out),
            clip={"x": clip_x, "y": clip_y, "width": clip_w, "height": clip_h},
        )
    except Exception as e:
        page.close()
        raise ArticleRenderError(f"screenshot failed: {e!r}") from e
    finally:
        page.close()

    if not out.exists() or out.stat().st_size < 4096:
        raise ArticleRenderError(f"output too small: {out.stat().st_size if out.exists() else 0} bytes")

    return {"kind": "image", "path": str(out.relative_to(ROOT)),
            "variant": "PARAGRAPH_SCRAP", "alt": _alt_text(item, quote)}


def render_mobile_scroll(item: dict) -> dict:
    """Mobile-viewport capture of the article top — headline + lede +
    optional hero photo."""
    url = item.get("url") or ""
    out = _out_path(item["item_id"], "MOBILE_SCROLL")
    if out.exists():
        return {"kind": "image", "path": str(out.relative_to(ROOT)),
                "variant": "MOBILE_SCROLL", "alt": _alt_text(item)}

    return _capture.run_pw(_render_mobile_scroll_inner, item, out, url)


def _render_mobile_scroll_inner(item: dict, out: Path, url: str) -> dict:
    ctx = _capture.get_iphone_context()
    page = _capture.open_page(ctx, url, settle_ms=2200)
    # Scroll the <h1> headline into view near the top
    try:
        page.evaluate("""
            () => {
              const h1 = document.querySelector('h1');
              if (h1) {
                h1.scrollIntoView({block: 'start', behavior: 'instant'});
                window.scrollBy(0, -100);
              }
            }
        """)
        page.wait_for_timeout(400)
        page.screenshot(path=str(out), full_page=False)
    except Exception as e:
        page.close()
        raise ArticleRenderError(f"mobile capture failed: {e!r}") from e
    finally:
        page.close()

    if not out.exists() or out.stat().st_size < 4096:
        raise ArticleRenderError(f"output too small: {out.stat().st_size if out.exists() else 0} bytes")

    return {"kind": "image", "path": str(out.relative_to(ROOT)),
            "variant": "MOBILE_SCROLL", "alt": _alt_text(item)}


def render_arxiv_abstract(item: dict) -> dict:
    """arxiv landing-page capture: title + authors + abstract block."""
    url = item.get("url") or ""
    if "/pdf/" in url:
        url = url.replace("/pdf/", "/abs/").rstrip(".pdf")
    out = _out_path(item["item_id"], "ARXIV_ABSTRACT")
    if out.exists():
        return {"kind": "image", "path": str(out.relative_to(ROOT)),
                "variant": "ARXIV_ABSTRACT", "alt": _alt_text(item)}

    return _capture.run_pw(_render_arxiv_abstract_inner, item, out, url)


def _render_arxiv_abstract_inner(item: dict, out: Path, url: str) -> dict:
    ctx = _capture.get_desktop_context()
    page = _capture.open_page(ctx, url, settle_ms=1500)
    try:
        bbox = page.evaluate("""
            () => {
              const h1 = document.querySelector('h1.title, h1.title.mathjax');
              const abs_ = document.querySelector('blockquote.abstract, blockquote.abstract.mathjax');
              if (!h1 || !abs_) return null;
              const r1 = h1.getBoundingClientRect();
              const r2 = abs_.getBoundingClientRect();
              const dateline = document.querySelector('.dateline');
              const top = dateline ? dateline.getBoundingClientRect().top : r1.top;
              const w = Math.max(r1.width, r2.width);
              return {x: r1.x - 16, y: top - 14, w: w + 32, h: (r2.bottom - top) + 28};
            }
        """)
        if not bbox:
            raise ArticleRenderError("arxiv abstract block not found")
        page.screenshot(
            path=str(out),
            clip={"x": int(bbox["x"]), "y": int(bbox["y"]),
                  "width": int(bbox["w"]), "height": int(bbox["h"])},
        )
    except _capture.CaptureError:
        raise
    except Exception as e:
        page.close()
        raise ArticleRenderError(f"arxiv capture failed: {e!r}") from e
    finally:
        page.close()

    if not out.exists() or out.stat().st_size < 4096:
        raise ArticleRenderError(f"output too small: {out.stat().st_size if out.exists() else 0} bytes")

    return {"kind": "image", "path": str(out.relative_to(ROOT)),
            "variant": "ARXIV_ABSTRACT", "alt": _alt_text(item)}


def _alt_text(item: dict, quote: str = "") -> str:
    title = (item.get("title") or "").strip()
    if quote:
        return f'"{quote}" — from "{title}"'[:240]
    return title[:240] or "article screenshot"


def render_for_variant(variant: str, item: dict) -> dict:
    """Dispatch to the right renderer. Returns the media dict on success;
    raises ArticleRenderError on failure.

    PARAGRAPH_SCRAP automatically falls back to MOBILE_SCROLL when the
    quotable phrase can't be located in the DOM — preferred variant per
    user request (paragraph first, mobile only when needed).
    """
    if variant == "PARAGRAPH_SCRAP":
        try:
            return render_paragraph_scrap(item)
        except ArticleRenderError as e:
            # If the failure is specifically "phrase not found", fall back
            # to MOBILE_SCROLL instead of dying. Other failures (bot-block,
            # timeout, network) propagate.
            msg = str(e)
            if "phrase not found" in msg or "no quotable phrase" in msg:
                return render_mobile_scroll(item)
            raise
    if variant == "MOBILE_SCROLL":
        return render_mobile_scroll(item)
    if variant == "ARXIV_ABSTRACT":
        return render_arxiv_abstract(item)
    if variant == "LINK_ONLY":
        raise ArticleRenderError("LINK_ONLY — no image render")
    raise ArticleRenderError(f"unknown variant: {variant!r}")


__all__ = [
    "pick_variant_for_item",
    "pick_variant_paragraph_preferred",
    "render_for_variant",
    "render_paragraph_scrap",
    "render_mobile_scroll",
    "render_arxiv_abstract",
    "ArticleRenderError",
]
