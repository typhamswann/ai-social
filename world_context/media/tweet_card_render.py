"""Tweet card renderer — HTML+CSS + Chromium screenshot.

For `tweet_screenshot` genre: render a faithful twitter.com card from the
JSON payload we already have in our items table (every twitter item has
author.name, handle, avatar, body, engagement counts, optional quoted
sub-payload). The HTML mirrors twitter.com's CSS so text gets rendered by
Chromium's actual text-shaping pipeline — kerning, subpixel positioning,
hinting, anti-aliasing match what real tweet screenshots look like.

Two themes: 'dark' and 'light'. Persona-level theme preference picked via
a deterministic hash so a given persona is consistent across the day.
"""
from __future__ import annotations

import base64
import hashlib
import html as html_lib
import json
import ssl
import tempfile
import urllib.request
from pathlib import Path

from . import _capture

ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = ROOT / "data" / "media" / "tweet_cards"
AVATAR_CACHE = ROOT / "data" / "media" / "_avatars"
OUT_DIR.mkdir(parents=True, exist_ok=True)
AVATAR_CACHE.mkdir(parents=True, exist_ok=True)


class TweetRenderError(RuntimeError):
    """Failed to render a tweet card — caller should fall back to LINK_ONLY."""


def _avatar_data_url(url: str) -> str:
    """Fetch a Twitter avatar (cached), return as a data: URL.

    Three URL shapes are handled:
      - pbs.twimg.com .../<id>_normal.jpg    → try _400x400.jpg for sharper render
      - unavatar.io/twitter/<handle>          → fetch as-is (proxy returns ~400px)
      - any other absolute URL                → fetch as-is

    Returns "" if both the upscaled and fallback fetches fail; caller's HTML
    template should handle a missing avatar gracefully (the <img> will just
    show its alt text)."""
    if not url:
        return ""
    # Pre-fetch URL transformations
    upscaled = url
    if "pbs.twimg.com" in url and "_normal." in url:
        upscaled = url.replace("_normal.", "_400x400.")

    cache_key = hashlib.sha1(upscaled.encode()).hexdigest()[:16] + ".jpg"
    cache_path = AVATAR_CACHE / cache_key
    if not cache_path.exists():
        try:
            import certifi
            ctx = ssl.create_default_context(cafile=certifi.where())
        except ImportError:
            ctx = ssl.create_default_context()
        # Try the upscaled URL first
        success = False
        for try_url in (upscaled, url) if upscaled != url else (url,):
            try:
                req = urllib.request.Request(try_url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=10, context=ctx) as resp:
                    data = resp.read()
                if len(data) > 200:   # sanity — a real avatar is > 200 bytes
                    cache_path.write_bytes(data)
                    success = True
                    break
            except Exception:
                continue
        if not success:
            return ""
    b64 = base64.b64encode(cache_path.read_bytes()).decode()
    return f"data:image/jpeg;base64,{b64}"


def _format_count(n) -> str:
    try:
        n = int(n)
    except Exception:
        return str(n)
    if n >= 1_000_000:
        return f"{n/1_000_000:.1f}M".rstrip("0").rstrip(".")
    if n >= 10_000:
        return f"{n/1000:.1f}K".rstrip("0").rstrip(".")
    if n >= 1_000:
        return f"{n:,}"
    return str(n)


def _para_html(text: str) -> str:
    """Convert '\\n\\n'-separated plain text into <p>…</p> blocks."""
    paragraphs = [p for p in text.split("\n\n") if p.strip()]
    return "".join(
        f"<p>{html_lib.escape(p).replace(chr(10), '<br>')}</p>"
        for p in paragraphs
    )


def _check_html() -> str:
    """Inline-SVG verified-badge check (font-glyph-independent)."""
    return ('<span class="check">'
            '<svg viewBox="0 0 22 22" width="14" height="14" fill="white" '
            'xmlns="http://www.w3.org/2000/svg">'
            '<path d="M10.4 14.6 7.4 11.6l1.4-1.4 1.6 1.6 4.2-4.2 1.4 1.4z"/>'
            '</svg></span>')


# Two themes — CSS only differs in color values. Layout is identical.
_THEME_DARK = {
    "bg":      "#000000",
    "ink":     "rgb(231, 233, 234)",
    "ink_2":   "rgb(113, 118, 123)",
    "border":  "rgb(47, 51, 54)",
    "blue":    "rgb(29, 155, 240)",
}
_THEME_LIGHT = {
    "bg":      "#ffffff",
    "ink":     "rgb(15, 20, 25)",
    "ink_2":   "rgb(83, 100, 113)",
    "border":  "rgb(239, 243, 244)",
    "blue":    "rgb(29, 155, 240)",
}


_TEMPLATE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><style>
  html, body {{
    margin:0; padding:0; background: {bg};
    font-family: TwitterChirp, -apple-system, BlinkMacSystemFont, "Segoe UI",
                 Roboto, "Helvetica Neue", Arial, sans-serif;
    -webkit-font-smoothing: antialiased;
    -moz-osx-font-smoothing: grayscale;
    color: {ink};
  }}
  .tweet {{
    /* Narrowed from desktop permalink width (598px) to a phone-screenshot
       width (390px = iPhone 14). When displayed in the post-card layout the
       image is then upscaled to the body-text column (~545px), so all the
       tweet's internal text renders BIGGER than the persona's commentary
       text above it — which is the visual signal real users posting phone
       screenshots produce. */
    width: 390px; padding: 12px; background: {bg}; box-sizing: border-box;
  }}
  .header {{ display: flex; align-items: flex-start; gap: 12px; position: relative; }}
  .avatar {{
    width: 40px; height: 40px; border-radius: 50%;
    background: #333; flex-shrink: 0; object-fit: cover;
  }}
  .name-block {{ display: flex; flex-direction: column; min-width: 0; }}
  .name-row {{
    display: flex; align-items: center; gap: 4px;
    font-weight: 700; font-size: 15px; line-height: 20px;
    color: {ink};
  }}
  .check {{
    display: inline-flex; align-items: center; justify-content: center;
    width: 18px; height: 18px;
    background: {blue}; color: white;
    border-radius: 50%; font-size: 11px; font-weight: 900;
  }}
  .handle {{ color: {ink_2}; font-size: 15px; line-height: 20px; }}
  .menu {{
    position: absolute; top: 4px; right: 0;
    color: {ink_2}; display: flex; gap: 3px;
  }}
  .menu .dot {{ width: 4px; height: 4px; background: currentColor; border-radius: 50%; }}
  .body {{
    margin-top: 12px; font-size: 17px; line-height: 22px;
    color: {ink}; white-space: pre-wrap;
  }}
  .body p {{ margin: 0; }}
  .body p + p {{ margin-top: 12px; }}
  .quoted {{
    margin-top: 12px; padding: 12px;
    border: 1px solid {border}; border-radius: 16px;
  }}
  .quoted .header-inline {{ display: flex; align-items: center; gap: 6px; }}
  .quoted .name-row {{ font-size: 14px; line-height: 18px; }}
  .quoted .handle  {{ font-size: 14px; }}
  .quoted .avatar  {{ width: 24px; height: 24px; }}
  .quoted .check   {{ width: 15px; height: 15px; font-size: 10px; }}
  .quoted .check svg {{ width: 12px; height: 12px; }}
  .quoted .body-inline {{
    margin-top: 4px; font-size: 15px; line-height: 20px;
    color: {ink}; white-space: pre-wrap;
  }}
  .quoted .body-inline p {{ margin: 0; }}
  .quoted .body-inline p + p {{ margin-top: 12px; }}
  .footer {{
    margin-top: 16px; color: {ink_2};
    font-size: 15px; line-height: 20px;
  }}
  .footer .sep {{ margin: 0 4px; }}
  .divider {{ border-top: 1px solid {border}; margin: 16px 0; }}
  .counts {{
    display: flex; gap: 20px;
    font-size: 15px; line-height: 20px; color: {ink_2};
  }}
  .counts b {{ color: {ink}; font-weight: 700; margin-right: 4px; }}
</style></head><body>
<div class="tweet" id="tweet">
  <div class="header">
    <img class="avatar" src="{avatar}" alt="">
    <div class="name-block">
      <div class="name-row"><span>{name}</span>{check}</div>
      <div class="handle">@{handle}</div>
    </div>
    <div class="menu"><span class="dot"></span><span class="dot"></span><span class="dot"></span></div>
  </div>
  <div class="body">{body}</div>
  {quoted_block}
  <div class="footer">
    {timestamp}<span class="sep">·</span>{views} Views
  </div>
  <div class="divider"></div>
  <div class="counts">
    <span><b>{replies}</b>Replies</span>
    <span><b>{retweets}</b>Reposts</span>
    <span><b>{likes}</b>Likes</span>
    <span><b>{bookmarks}</b>Bookmarks</span>
  </div>
</div>
</body></html>"""


def _hash_payload(payload: dict, theme: str) -> str:
    blob = json.dumps({"p": payload, "t": theme}, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:20]


def render_tweet_card(payload: dict, *, theme: str = "dark",
                       out_path: Path | None = None) -> Path:
    """Render a tweet card from a JSON payload. Returns the PNG path.

    Cached by (payload, theme) hash — re-renders are zero-cost.
    """
    if theme not in ("dark", "light"):
        raise TweetRenderError(f"unknown theme: {theme!r}")
    if not isinstance(payload, dict) or not payload.get("body"):
        raise TweetRenderError("payload missing body")

    if out_path is None:
        out_path = OUT_DIR / f"tweet_{theme}_{_hash_payload(payload, theme)}.png"
    if out_path.exists():
        return out_path

    palette = _THEME_DARK if theme == "dark" else _THEME_LIGHT

    # Build quoted block if present
    quoted_block = ""
    q = payload.get("quoted")
    if q and q.get("body"):
        quoted_block = (
            '<div class="quoted">'
            '<div class="header-inline">'
            f'<img class="avatar" src="{_avatar_data_url(q.get("avatar", ""))}" alt="">'
            '<div class="name-row">'
            f'<span>{html_lib.escape(q.get("name",""))}</span>'
            f'{_check_html() if q.get("verified") else ""}'
            '</div>'
            f'<span class="handle">@{html_lib.escape(q.get("handle",""))}</span>'
            '</div>'
            f'<div class="body-inline">{_para_html(q.get("body",""))}</div>'
            '</div>'
        )

    html = _TEMPLATE.format(
        **palette,
        avatar=_avatar_data_url(payload.get("avatar", "")),
        name=html_lib.escape(payload.get("name", "")),
        check=_check_html() if payload.get("verified") else "",
        handle=html_lib.escape(payload.get("handle", "")),
        body=_para_html(payload.get("body", "")),
        quoted_block=quoted_block,
        timestamp=html_lib.escape(payload.get("timestamp", "")),
        views=_format_count(payload.get("views", 0)),
        replies=_format_count(payload.get("replies", 0)),
        retweets=_format_count(payload.get("retweets", 0)),
        likes=_format_count(payload.get("likes", 0)),
        bookmarks=_format_count(payload.get("bookmarks", 0)),
    )

    with tempfile.NamedTemporaryFile(mode="w", suffix=".html", delete=False) as f:
        f.write(html)
        tmp_path = Path(f.name)

    def _do_render() -> None:
        ctx = _capture.get_desktop_context()
        page = ctx.new_page()
        try:
            page.goto(f"file://{tmp_path}", wait_until="domcontentloaded", timeout=15_000)
            page.wait_for_timeout(400)
            card = page.locator("#tweet").first
            card.screenshot(path=str(out_path))
        finally:
            page.close()

    try:
        _capture.run_pw(_do_render)
    except Exception as e:
        raise TweetRenderError(f"capture failed: {e!r}") from e
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass

    # Quality degradation — real users posting tweet screenshots capture on a
    # phone, sometimes crop, sometimes resave through another app. The result
    # is slightly softer than a direct HTML render. The pixel-perfect CSS
    # output reads as "designed graphic," which is the tell we want to
    # avoid. Round-trip the PNG through JPEG-quality-78 to add subtle
    # compression artifacts (especially around text edges) and back to PNG.
    try:
        from PIL import Image
        import io
        img = Image.open(out_path).convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=78, subsampling=2)
        buf.seek(0)
        Image.open(buf).convert("RGB").save(out_path, format="PNG", optimize=True)
    except Exception:
        # Pristine render still ships if degradation fails.
        pass

    return out_path


def pick_theme_for_persona(persona_id: str) -> str:
    """Deterministic theme pick per persona — same persona always renders in
    the same theme. ~65% dark / 35% light, weighted to match tech-Twitter
    distribution in our voice corpus."""
    h = int(hashlib.sha1(persona_id.encode()).hexdigest()[:8], 16)
    return "dark" if (h % 100) < 65 else "light"


def build_payload_from_item(item: dict) -> dict | None:
    """Convert a Twitter items row into a tweet_card_render payload.

    Reads from item.body (DuckDB row) or item.body_snippet (stream row) or
    metrics.text. The Twitter ingestor stores the raw tweet JSON in
    items.metrics so we also reach in there for fields the stream doesn't
    carry (avatar, engagement counts, quoted sub-tweet). Returns None when
    the item isn't a renderable tweet (no body, no author block)."""
    metrics = item.get("metrics") or {}
    if isinstance(metrics, str):
        try:
            metrics = json.loads(metrics)
        except Exception:
            metrics = {}

    body = (item.get("body") or item.get("body_snippet") or metrics.get("text") or "").strip()
    if not body:
        return None

    # If we only have body_snippet (truncated), try to backfill the full body
    # from DuckDB at render time. Read-only to avoid serializing parallel
    # engagement workers behind a write lock.
    if len(body) < 200 and item.get("item_id"):
        try:
            from .. import storage
            with storage.connect(read_only=True) as con:
                row = con.execute(
                    "SELECT body FROM items WHERE item_id=?",
                    [item["item_id"]],
                ).fetchone()
                if row and row[0]:
                    full = row[0].strip()
                    if len(full) > len(body):
                        body = full
        except Exception:
            pass
    # Skip retweet wrappers — the body is "RT @giudegio: …" not the original
    # tweet's text, the author block is the RETWEETER, and engagement counts
    # belong to a tweet we don't have. Real Tech-Twitter screenshots show the
    # underlying tweet, not the RT wrapper. Falls back to Frame-B QT card.
    if metrics.get("isRetweet") is True or body.startswith("RT @"):
        return None

    handle = item.get("author_handle") or (metrics.get("author") or {}).get("screen_name") or ""
    if not handle:
        return None

    # Our items table doesn't store display name / avatar URL / verified
    # flag for Twitter. Reconstruct what we can:
    #   - display name: fall back to the handle
    #   - avatar:       unavatar.io/twitter/<handle> (same proxy the
    #                   inline Frame-B Twitter source card uses)
    #   - verified:     unknown → False
    # When a future Twitter ingest run starts capturing author block + verified,
    # this code will use those fields first.
    author = metrics.get("author") or {}
    name = author.get("name") or handle
    avatar_url = author.get("avatar") or f"https://unavatar.io/twitter/{handle}"
    verified = bool(author.get("blue_verified"))

    def _num(*keys, default=0):
        for k in keys:
            v = metrics.get(k)
            if v is None:
                continue
            try:
                return int(v)
            except (TypeError, ValueError):
                continue
        return default

    # Timestamp from item.published_at when available
    ts = ""
    pub = item.get("published_at")
    if pub:
        try:
            import datetime as _dt
            if isinstance(pub, str):
                dt = _dt.datetime.fromisoformat(pub.replace("Z", "+00:00"))
            else:
                dt = pub
            ts = dt.strftime("%-I:%M %p · %b %-d, %Y")
        except Exception:
            ts = ""
    if not ts:
        ts = metrics.get("created_at", "") or ""

    payload: dict = {
        "name": name,
        "handle": handle,
        "avatar": avatar_url,
        "verified": verified,
        "body": body,
        "timestamp": ts,
        # Our ingest stores capitalized "Count" suffixes; older variants
        # used the lowercase plural ("favorites"). Try both.
        "views":     _num("viewCount", "views"),
        "likes":     _num("favoriteCount", "favorites", "likes"),
        "retweets":  _num("retweetCount", "retweets", "reposts"),
        "replies":   _num("replyCount", "replies"),
        "bookmarks": _num("bookmarkCount", "bookmarks"),
    }

    q = metrics.get("quoted") or metrics.get("quoted_tweet")
    if q and isinstance(q, dict):
        q_author = q.get("author") or {}
        q_handle = q_author.get("screen_name", "") or q.get("author_handle", "")
        if q_handle:
            payload["quoted"] = {
                "name": q_author.get("name") or q_handle,
                "handle": q_handle,
                "avatar": q_author.get("avatar") or f"https://unavatar.io/twitter/{q_handle}",
                "verified": bool(q_author.get("blue_verified")),
                "body": q.get("text") or q.get("body", ""),
            }
    return payload


__all__ = [
    "render_tweet_card",
    "pick_theme_for_persona",
    "build_payload_from_item",
    "TweetRenderError",
]
