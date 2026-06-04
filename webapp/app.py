"""
ai-social web app — Twitter-style frontend over the simulated platform.

Routes:
  /                  Home — chronological feed of platform_posts (posts + replies)
  /explore           Trending topics + recent posts grid
  /personas          Browse all personas (filterable)
  /p/<persona_id>    Persona profile — persona.md + posts + style samples
  /p/<persona_id>/feed         Their daily outside-world stream
  /p/<persona_id>/engagement   Their decisions (upvote/repost/reply/post)
  /post/<post_id>    Single post + thread (replies)
  /topics            Topic clusters
  /search?q=<q>      Search across posts and personas
  /review            Voice-tuning review tool — rate posts good/bad with reasons,
                     copy a markdown summary to paste back for prompt iteration

Run:
  .venv/bin/uvicorn webapp.app:app --reload --port 8000
"""

from __future__ import annotations

import json
import os
import re
import sys
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
from fastapi import FastAPI, Request, Query, HTTPException, Body
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.middleware.gzip import GZipMiddleware

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from world_context import storage  # noqa: E402

PERSONA_DIR = ROOT / "personas"
# Auxiliary persona pools — webapp resolves a persona by trying PERSONA_DIR
# first then walking through these. Lets the same UI serve multiple pools
# (the original 6k mixed pool + the Twitter-only pool, etc.) without
# duplicating routes. Configurable via PERSONA_DIRS_AUX (colon-separated).
_aux_dirs_env = os.environ.get("PERSONA_DIRS_AUX", "personas_twitter")
PERSONA_DIRS_AUX: list[Path] = [
    ROOT / Path(p) for p in _aux_dirs_env.split(":") if p.strip()
]


def _resolve_persona_dir(persona_id: str) -> Path | None:
    """Return the persona's directory across the primary + aux pools.

    AUX pools (personas_twitter/) are checked FIRST so production data
    wins for persona_ids that happen to exist in both pools (the legacy
    /personas/ 6k pool has overlapping IDs with stale profile.json from
    the deepseek-era pipeline).
    """
    for d in [*PERSONA_DIRS_AUX, PERSONA_DIR]:
        candidate = d / persona_id
        if candidate.is_dir():
            return candidate
    return None
STREAMS_DIR = ROOT / "streams"
ENG_DIR = ROOT / "data" / "engagement"
AVATAR_DIR = ROOT / "data" / "avatars"

app = FastAPI(title="ai-social")
app.add_middleware(GZipMiddleware)
app.mount("/static", StaticFiles(directory=str(Path(__file__).parent / "static")), name="static")
# Serve generated media (charts, memes, podcast clips) under /data/media/.
# Paths in platform_posts.metrics.media are stored as 'data/media/...'.
# Use ROOT (which calls .resolve()) so this works whether the webapp is
# imported from the main repo OR from a git worktree where the webapp dir
# is symlinked back to main — without .resolve() the path stays at the
# worktree's data/media/ which is typically a stub with only a few
# subdirectories. webapp_prod/app.py uses the same ROOT-based pattern.
_MEDIA_DIR = ROOT / "data" / "media"
if _MEDIA_DIR.exists():
    app.mount("/data/media", StaticFiles(directory=str(_MEDIA_DIR)), name="media")
if AVATAR_DIR.exists():
    app.mount("/avatars", StaticFiles(directory=str(AVATAR_DIR)), name="avatars")
templates = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))


# ── Helpers ────────────────────────────────────────────────────────────────────

_HTML_TAG_RE = re.compile(r"<[a-zA-Z/][^>]*>")
_HTML_BR_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)
_WS_RE = re.compile(r"[ \t]+")
_NEWLINES_RE = re.compile(r"\n{3,}")


def _clean_snippet(s: str, *, max_chars: int = 600) -> str:
    """Strip HTML tags and decode entities to produce a clean preview snippet.

    Used by source link cards where the underlying item body may be raw HTML
    (RSS feeds, substack, podcast show notes) — without this, tags like
    `<br/>` and entities like `&#39;` leak through line-clamp and look broken.
    """
    if not s:
        return ""
    s = _HTML_BR_RE.sub("\n", s)
    s = _HTML_TAG_RE.sub("", s)
    import html as _html
    s = _html.unescape(s)
    s = _WS_RE.sub(" ", s)
    s = _NEWLINES_RE.sub("\n\n", s)
    s = s.strip()
    return s[:max_chars]


def _con(read_only: bool = True) -> duckdb.DuckDBPyConnection:
    return duckdb.connect(str(ROOT / "data" / "world_context.duckdb"), read_only=read_only)


def _persona_meta(persona_id: str) -> dict | None:
    pdir = _resolve_persona_dir(persona_id)
    if pdir is None:
        return None
    members_path = pdir / "members.json"
    if not members_path.exists():
        return None
    members = json.loads(members_path.read_text())
    member = members[0] if members else {}
    member_handle = member.get("handle", persona_id)
    known = member.get("known_handles", {})
    primary_platform = list(known.keys())[0] if known else "?"
    persona_md = (pdir / "persona.md").read_text() if (pdir / "persona.md").exists() else ""
    persona_doc_title = "an online persona"
    summary = ""
    for line in persona_md.splitlines():
        line = line.strip()
        if line.startswith("# Persona"):
            persona_doc_title = line.replace("# Persona", "").lstrip(" —").strip() or persona_doc_title
        if line.startswith("## One-line summary"):
            # next non-empty line
            idx = persona_md.split("\n").index(line)
            for follow in persona_md.split("\n")[idx + 1: idx + 6]:
                if follow.strip() and not follow.startswith("#"):
                    summary = follow.strip()
                    break
            break
    # Archetype (item #1 of the realism overhaul) — surfaces in the profile UI
    # so the user can see what the routing is doing.
    archetype_record = {}
    archetype_path = pdir / "archetype.json"
    if archetype_path.exists():
        try:
            archetype_record = json.loads(archetype_path.read_text())
        except Exception:
            archetype_record = {}

    # Generated profile (name, handle, bio, location, followers, etc.) — overrides
    # the raw member handle / persona-doc title for display.
    profile = {}
    profile_path = pdir / "profile.json"
    if profile_path.exists():
        try:
            profile = json.loads(profile_path.read_text())
        except Exception:
            profile = {}

    display_name = profile.get("name") or persona_doc_title
    handle = profile.get("handle") or member_handle
    avatar_url = f"/avatars/{persona_id}.jpg" if profile.get("avatar_path") else None

    return {
        "persona_id": persona_id,
        "handle": handle,
        # `title` is what existing templates render as the user's display name.
        # It's now the generated profile name (falls back to the persona-doc title).
        "title": display_name,
        "display_name": display_name,
        "persona_doc_title": persona_doc_title,
        "summary": summary,
        "primary_platform": primary_platform,
        "known_handles": known,
        "persona_md": persona_md,
        "avatar_color": _avatar_color(handle),
        "avatar_letter": (display_name[0] if display_name else "?").upper(),
        "avatar_url": avatar_url,
        "bio": profile.get("bio", ""),
        "location": profile.get("location", ""),
        "followers": profile.get("followers"),
        "following": profile.get("following"),
        "verified": profile.get("verified", False),
        "created_at": profile.get("created_at"),
        "statuses_count": profile.get("statuses_count"),
        "archetype": archetype_record.get("archetype"),
        "archetype_confidence": archetype_record.get("confidence"),
        "follower_tier": archetype_record.get("follower_tier"),
        "audience_size": archetype_record.get("audience_size"),
    }


def _avatar_color(handle: str) -> str:
    """Deterministic Tailwind color class from handle hash."""
    palette = ["bg-blue-600", "bg-pink-600", "bg-purple-600", "bg-emerald-600",
               "bg-amber-600", "bg-rose-600", "bg-cyan-600", "bg-indigo-600",
               "bg-fuchsia-600", "bg-orange-600", "bg-teal-600", "bg-sky-600"]
    h = sum(ord(c) for c in handle)
    return palette[h % len(palette)]


def _enrich_posts(rows: list[tuple]) -> list[dict]:
    """Take SELECT post_id, persona_id, sim_date, item_type, body, triggered_by_item_id, metrics, published_at
    and add persona metadata + parent item snippet (for replies) or quoted-post snippet (for quotes)."""
    out: list[dict] = []
    persona_cache: dict[str, dict | None] = {}
    item_cache: dict[str, dict | None] = {}
    quoted_post_cache: dict[str, dict | None] = {}
    con = _con(read_only=True)
    # Pre-fetch parent_post_id for ALL post types — replies AND quotes.
    # Replies need their parent platform_post rendered inline (the user can
    # otherwise see a reply with no context of what it's replying to).
    post_ids = [r[0] for r in rows]
    parent_lookup: dict[str, str] = {}     # post_id → parent_post_id
    if post_ids:
        marks = ",".join(["?"] * len(post_ids))
        for pid, parent in con.execute(
            f"SELECT post_id, parent_post_id FROM platform_posts WHERE post_id IN ({marks})",
            post_ids,
        ).fetchall():
            if parent:
                parent_lookup[pid] = parent
    quote_parent = parent_lookup   # alias for legacy code path below
    for r in rows:
        post_id, persona_id, sim_date, item_type, body, item_id, metrics_json, published_at = r
        if persona_id not in persona_cache:
            persona_cache[persona_id] = _persona_meta(persona_id)
        persona = persona_cache[persona_id]
        if not persona:
            continue
        try:
            metrics = json.loads(metrics_json or "{}")
        except Exception:
            metrics = {}
        # Parent item snippet (the outside-world item that triggered the post/reply)
        parent_item = None
        if item_id:
            if item_id not in item_cache:
                row = con.execute(
                    "SELECT i.item_id, i.title, i.body, i.url, i.author_handle, i.published_at, "
                    "       i.source_id, s.platform, s.display_name, s.native_handle, "
                    "       i.metrics "
                    "FROM items i JOIN sources s ON s.source_id = i.source_id "
                    "WHERE i.item_id = ?",
                    [item_id],
                ).fetchone()
                if row:
                    try:
                        item_metrics = json.loads(row[10] or "{}")
                    except Exception:
                        item_metrics = {}
                    # Coerce numeric metrics to int so templates can apply
                    # comma-grouping format. Some adapters return strings.
                    for k in ("favoriteCount", "retweetCount", "replyCount",
                              "viewCount", "quoteCount", "bookmarkCount",
                              "stars", "hf_upvotes", "hf_n_comments",
                              "github_stars"):
                        v = item_metrics.get(k)
                        if v is not None:
                            try:
                                item_metrics[k] = int(v)
                            except (ValueError, TypeError):
                                item_metrics[k] = None
                    url = row[3] or ""
                    domain = ""
                    if "://" in url:
                        try:
                            host = url.split("://", 1)[1].split("/", 1)[0]
                            domain = host[4:] if host.startswith("www.") else host
                        except Exception:
                            domain = ""
                    # Author fallback — for Twitter, items.author_handle is the
                    # tweet author and source.native_handle equals the tweeter,
                    # so falling back is fine. For RSS/podcast, native_handle is
                    # the FEED URL (e.g. "https://feeds.bloomberg.com/…"), which
                    # is not a person and shouldn't render as "By <feed url>".
                    plat = row[7]
                    raw_author = row[4]
                    src_handle = row[9]
                    if raw_author:
                        author_handle = raw_author
                    elif plat == "twitter" and src_handle and not src_handle.startswith("http"):
                        author_handle = src_handle
                    else:
                        author_handle = None
                    # Retweet handling for Twitter — body is "RT @<original>: <content>"
                    # and item.author_handle is the retweeter. Show the original
                    # author instead of the retweeter on the card.
                    body_text = row[2] or ""
                    src_display_name = row[8]
                    is_rt = bool(item_metrics.get("isRetweet"))
                    if plat == "twitter" and is_rt and body_text.startswith("RT @"):
                        rest = body_text[3:]  # strip "RT "
                        if rest.startswith("@") and ":" in rest:
                            handle_part, _, content = rest.partition(":")
                            orig = handle_part.strip().lstrip("@")
                            if orig:
                                author_handle = orig
                                # Original author has no display_name in our DB
                                # — use their handle for the bold name slot.
                                src_display_name = orig
                                body_text = content.lstrip()
                    item_cache[item_id] = {
                        "item_id": row[0],
                        "title": row[1],
                        "body_snippet": _clean_snippet(body_text, max_chars=600),
                        "url": url,
                        "author_handle": author_handle,
                        "published_at": row[5],
                        "source_id": row[6],
                        "platform": plat,
                        "source_display_name": src_display_name,
                        "source_native_handle": src_handle,
                        "domain": domain,
                        "item_metrics": item_metrics,
                    }
                else:
                    item_cache[item_id] = None
            parent_item = item_cache[item_id]
        # Resolve parent platform_post for both quotes AND replies.
        # quoted_post is set when item_type='quote'; parent_post is set
        # when item_type='reply'. Both share the same lookup table since
        # both use parent_post_id pointing at another platform_post.
        quoted_post = None
        parent_post = None
        ppid = parent_lookup.get(post_id)
        if ppid:
            if ppid not in quoted_post_cache:
                qrow = con.execute(
                    "SELECT post_id, persona_id, body, item_type, published_at, metrics "
                    "FROM platform_posts WHERE post_id = ?", [ppid],
                ).fetchone()
                if qrow:
                    qpersona = _persona_meta(qrow[1])
                    quoted_post_cache[ppid] = {
                        "post_id": qrow[0],
                        "persona": qpersona,
                        "body": qrow[2],
                        "item_type": qrow[3],
                        "published_at": qrow[4],
                    }
                else:
                    quoted_post_cache[ppid] = None
            resolved = quoted_post_cache[ppid]
            if item_type == "quote":
                quoted_post = resolved
            elif item_type == "reply":
                parent_post = resolved
        out.append({
            "post_id": post_id,
            "persona": persona,
            "sim_date": sim_date,
            "item_type": item_type,
            "body": body,
            "metrics": metrics,
            "published_at": published_at,
            "parent_item": parent_item,
            "quoted_post": quoted_post,
            "parent_post": parent_post,
        })
    con.close()
    return out


def _md_to_html(md: str) -> str:
    """Light markdown → HTML for persona.md display. Headers, bullets, bold, italic, citations."""
    html: list[str] = []
    in_ul = False
    for line in md.splitlines():
        line_strip = line.strip()
        if not line_strip:
            if in_ul:
                html.append("</ul>")
                in_ul = False
            html.append("")
            continue
        if line_strip.startswith("# "):
            if in_ul:
                html.append("</ul>"); in_ul = False
            html.append(f'<h1 class="text-2xl font-bold mt-6 mb-3 text-white">{line_strip[2:]}</h1>')
            continue
        if line_strip.startswith("## "):
            if in_ul:
                html.append("</ul>"); in_ul = False
            html.append(f'<h2 class="text-lg font-semibold mt-5 mb-2 text-zinc-200">{line_strip[3:]}</h2>')
            continue
        if line_strip.startswith("### "):
            if in_ul:
                html.append("</ul>"); in_ul = False
            html.append(f'<h3 class="font-semibold mt-3 text-zinc-300">{line_strip[4:]}</h3>')
            continue
        is_bullet = line_strip.startswith("- ") or line_strip.startswith("* ")
        if is_bullet:
            if not in_ul:
                html.append('<ul class="list-disc pl-6 space-y-1 text-zinc-300">'); in_ul = True
            txt = line_strip[2:]
            html.append(f"<li>{_inline(txt)}</li>")
            continue
        if in_ul:
            html.append("</ul>"); in_ul = False
        html.append(f'<p class="text-zinc-300 leading-relaxed">{_inline(line_strip)}</p>')
    if in_ul:
        html.append("</ul>")
    return "\n".join(html)


def _inline(text: str) -> str:
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"\*(.+?)\*", r"<em>\1</em>", text)
    # citations [N] or [citation: N] → linkable
    text = re.sub(r"\[citation:\s*(\d+)\]", r'<span class="text-blue-400 text-xs">[\1]</span>', text)
    text = re.sub(r"\[(\d+(?:\s*,\s*\d+)*)\]", r'<span class="text-blue-400 text-xs">[\1]</span>', text)
    return text


def _format_relative(ts) -> str:
    """ISO timestamp → '3h', '2d', etc."""
    if not ts:
        return ""
    if isinstance(ts, str):
        try:
            ts = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        except Exception:
            return ts
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    delta = datetime.now(timezone.utc) - ts
    s = delta.total_seconds()
    if s < 60: return f"{int(s)}s"
    if s < 3600: return f"{int(s/60)}m"
    if s < 86400: return f"{int(s/3600)}h"
    if s < 604800: return f"{int(s/86400)}d"
    return ts.strftime("%b %d")


# Make helpers available in templates
templates.env.globals.update(
    format_relative=_format_relative,
    md_to_html=_md_to_html,
)


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.get("/clip-themes", response_class=HTMLResponse)
def clip_themes_gallery(request: Request):
    """Gallery for the clip-theme variety system.

    For each AUDIO layout (card / stamp / wallpaper) we show the same insight
    across two shows so the per-podcast palette adaptation is obvious. Video
    themes (standard / minimal / letterbox) are shown once each on Big Tech.
    """
    from world_context.discovery.clip_themes import (
        AUDIO_THEMES, VIDEO_THEMES,
    )
    from world_context.discovery.podcast_cover import palette_for_episode

    # Seven cached audio shows with very different cover palettes — picked to
    # showcase that the same layout adapts to each podcast's colors. Must
    # mirror AUDIO_TARGETS in scripts/render_clip_theme_examples.py.
    AUDIO_SHOWS = [
        {"label": "Big Technology Podcast",
         "ep": "2a08e1e68a0670", "ins": "eb8be8f6796439",
         "source_id": "podcast:f_1522960417_v2"},
        {"label": "If You're Listening",
         "ep": "41708cc7c9d48c", "ins": "82c617c69cfded",
         "source_id": "podcast:f_1381291342_v2"},
        {"label": "Startup Insider",
         "ep": "0f4837814cce82", "ins": "42f88572daebca",
         "source_id": "podcast:f_fce45231b1f6"},
        {"label": "How I AI",
         "ep": "dfb6051ee7db5a", "ins": "70d7e65fe6a322",
         "source_id": "podcast:f_ca73dce05b1e"},
        {"label": "Relentless",
         "ep": "7ae20b31f0cb79", "ins": "a54ccc31e227c8",
         "source_id": "podcast:f_1693907693_v2"},
        {"label": "Odd Lots",
         "ep": "4b4d710f6c9414", "ins": "7332f0d532d333",
         "source_id": "podcast:f_c9fdce2dec1f"},
        {"label": "Machine Learning Street Talk",
         "ep": "480a1f65f2f645", "ins": "243c147f65ca9b",
         "source_id": "podcast:f_5914e45fc524"},
    ]

    def _palette_swatches(source_id: str) -> tuple[list[str], str]:
        try:
            with storage.connect(read_only=True) as con:
                row = con.execute(
                    "SELECT discovery_path FROM sources WHERE source_id = ?",
                    [source_id],
                ).fetchone()
            dp = json.loads(row[0]) if row and isinstance(row[0], str) else None
            pal, _ = palette_for_episode(source_id, dp)
            sw = [
                "#%02x%02x%02x" % pal.bg,
                "#%02x%02x%02x" % pal.text,
                "#%02x%02x%02x" % pal.accent,
            ]
            return sw, pal.mode
        except Exception:
            return ["#16181c", "#f0f0f0", "#facc15"], "dark"

    audio_rows = []
    for tid, theme in AUDIO_THEMES.items():
        clips = []
        for show in AUDIO_SHOWS:
            rel = (f"data/media/clips/{show['ep']}__{show['ins']}__"
                   f"a-{tid}__v-standard.mp4")
            sw, mode = _palette_swatches(show["source_id"])
            clips.append({
                "show": show["label"],
                "path": rel,
                "exists": (ROOT / rel).exists(),
                "swatches": sw,
                "mode": mode,
            })
        audio_rows.append({
            "theme_id": tid,
            "label": theme.label,
            "clips": clips,
        })

    # Video — single standard theme, palette-tinted per show. Two examples
    # so the per-podcast color tint is visible.
    VIDEO_SHOWS = [
        {"label": "Big Technology Podcast",
         "ep": "2a08e1e68a0670", "ins": "322d03be388c9a",
         "source_id": "podcast:f_1522960417_v2"},
        {"label": "Science Friday",
         "ep": "5218e9b0b1d745", "ins": "ea311f5c2aa48d",
         "source_id": "podcast:f_a9a661bbbae8"},
    ]
    video = []
    for show in VIDEO_SHOWS:
        rel = (f"data/media/clips/{show['ep']}__{show['ins']}__"
               f"a-card__v-standard.mp4")
        sw, mode = _palette_swatches(show["source_id"])
        video.append({
            "theme_id": "standard",
            "label": "Standard (palette-tinted)",
            "path": rel,
            "exists": (ROOT / rel).exists(),
            "show": show["label"],
            "swatches": sw,
            "mode": mode,
        })

    return templates.TemplateResponse(request, "clip_themes.html", {
        "audio_rows": audio_rows,
        "video": video,
        "outer_first": True,
    })


@app.get("/_admin/media-genres", response_class=HTMLResponse)
def media_genres(request: Request, cohort: str = "", baseline: str = ""):
    """Impact dashboard for the article_share + tweet_screenshot media-genre
    integration. Reads engagement JSONLs directly so it works even when
    materialize hasn't been re-run for the cohort."""
    from collections import Counter
    eng_dir = ROOT / "data" / "engagement"
    cohorts = sorted([p.name for p in eng_dir.iterdir()
                      if p.is_dir() and not p.name.startswith(".")])
    # Pick the most-recent media-cohort by default; previous worldmodel50
    # run as the baseline.
    if not cohort:
        media_cohorts = [c for c in cohorts if "media" in c.lower()
                         or "wm50_v" in c.lower()]
        cohort = media_cohorts[-1] if media_cohorts else (cohorts[-1] if cohorts else "")
    if not baseline:
        # Pick the most recent worldmodel50 / wm50 cohort that's NOT the same
        # as `cohort` and doesn't contain "media".
        candidates = [c for c in cohorts
                      if c != cohort
                      and ("worldmodel50" in c or "wm50" in c)
                      and "media" not in c.lower()]
        baseline = candidates[-1] if candidates else ""

    def _collect(cohort_name: str) -> dict:
        out = {
            "name": cohort_name,
            "personas": 0, "items": 0, "drafts": 0,
            "by_genre": Counter(), "by_frame": Counter(),
            "by_media_variant": Counter(), "media_drafts": 0,
            "render_failures": Counter(),
            "samples": [],   # capped
            "samples_media": [],
        }
        cdir = eng_dir / cohort_name
        if not cdir.exists():
            return out
        for jf in sorted(cdir.glob("*.jsonl")):
            out["personas"] += 1
            for line in jf.read_text().splitlines():
                if not line.strip(): continue
                try: a = json.loads(line)
                except Exception: continue
                out["items"] += 1
                if a.get("post_decision") == "DRAFT" and a.get("post_draft"):
                    out["drafts"] += 1
                    out["by_genre"][a.get("post_genre") or "?"] += 1
                    out["by_frame"][a.get("post_frame") or "?"] += 1
                    media = a.get("media") or {}
                    if media and media.get("kind"):
                        out["media_drafts"] += 1
                        variant = media.get("variant") or "?"
                        out["by_media_variant"][variant] += 1
                    # Render failure tracking
                    for note in a.get("notes") or []:
                        nl = note.lower()
                        if "render failed" in nl or "render: " in nl or "render error" in nl:
                            bucket = note.split(":", 1)[0][:60]
                            out["render_failures"][bucket] += 1
                    # Sample collection
                    sample = {
                        "persona_id": jf.stem,
                        "genre": a.get("post_genre"),
                        "frame": a.get("post_frame"),
                        "body": a.get("post_draft", "")[:500],
                        "media": media or None,
                        "item_id": a.get("item_id"),
                        "notes": (a.get("notes") or [])[-3:],
                    }
                    if media and media.get("kind"):
                        out["samples_media"].append(sample)
                    if len(out["samples"]) < 40:
                        out["samples"].append(sample)
        return out

    after = _collect(cohort) if cohort else None
    before = _collect(baseline) if baseline else None

    # Enrich media samples with persona/trigger metadata so the template can
    # render a real-feeling post card.
    def _enrich_samples(samples: list[dict]) -> list[dict]:
        if not samples:
            return []
        con = _con()
        out = []
        for s in samples:
            pid = s["persona_id"]
            pm = _persona_meta(pid)
            trigger = None
            if s.get("item_id"):
                row = con.execute(
                    "SELECT i.title, i.url, i.body, i.author_handle, "
                    "       s.display_name, s.platform, s.source_id "
                    "FROM items i LEFT JOIN sources s ON i.source_id=s.source_id "
                    "WHERE i.item_id = ?",
                    [s["item_id"]],
                ).fetchone()
                if row:
                    trigger = {
                        "title": row[0], "url": row[1],
                        "body_snippet": _clean_snippet(row[2] or "", max_chars=300),
                        "author_handle": row[3],
                        "source_display_name": row[4], "platform": row[5],
                        "domain": (row[1].split("/")[2] if row[1] and "://" in row[1] else None),
                    }
            out.append({**s, "persona": pm, "trigger": trigger})
        return out

    after_media = _enrich_samples(after["samples_media"]) if after else []

    def _genre_table(stats: dict) -> list[dict]:
        if not stats:
            return []
        total = stats["drafts"] or 1
        return [
            {"genre": g, "count": n, "pct": f"{100*n/total:.1f}%"}
            for g, n in stats["by_genre"].most_common()
        ]

    return templates.TemplateResponse(request, "media_genres.html", {
        "cohort": cohort, "baseline": baseline,
        "cohorts": cohorts,
        "after": after, "before": before,
        "after_genres": _genre_table(after),
        "before_genres": _genre_table(before),
        "after_variants": [(v, n) for v, n in (after["by_media_variant"].most_common() if after else [])],
        "before_variants": [(v, n) for v, n in (before["by_media_variant"].most_common() if before else [])],
        "after_media_samples": after_media,
    })


@app.get("/", response_class=HTMLResponse)
def home(request: Request, kind: str = "all", platform: str = "",
          cohort: str = "", limit: int = 80, sort: str = "engagement"):
    con = _con()
    where = []
    params: list = []
    if kind == "post":
        where.append("p.item_type = 'post'")
    elif kind == "reply":
        where.append("p.item_type = 'reply'")
    # Suppress thread continuation posts from the timeline — they only appear
    # within their parent thread on the detail page. Without this, every
    # thread of N tweets adds N-1 extra cards to the homepage.
    # COALESCE → 'false' is required because for non-thread posts the field
    # is JSON NULL, and `NULL != 'true'` evaluates to NULL → filtered out.
    where.append(
        "COALESCE(json_extract_string(p.metrics, '$.thread_part'), 'false') != 'true'"
    )
    if platform:
        where.append("EXISTS (SELECT 1 FROM items i WHERE i.item_id = p.triggered_by_item_id "
                     "AND EXISTS (SELECT 1 FROM sources s WHERE s.source_id = i.source_id AND s.platform = ?))")
        params.append(platform)
    if cohort:
        # Cohort filter: stored on metrics.cohort by webapp.materialize when
        # the engagement output dir is named "<date>_cohort_<label>".
        # The sim_date column is DATE-typed so cohort goes on metrics, not
        # sim_date.
        # Comma-separated values are accepted ("calibrate_qt,calibrate_clip")
        # so multiple cohorts can be viewed together.
        cohort_labels = [c.strip() for c in cohort.split(",") if c.strip()]
        if "main" in cohort_labels:
            # "main" = the regular run with no cohort tag (NULL on metrics)
            other = [c for c in cohort_labels if c != "main"]
            if other:
                placeholders = ",".join(["?"] * len(other))
                where.append(
                    f"(json_extract_string(p.metrics, '$.cohort') IS NULL "
                    f"OR json_extract_string(p.metrics, '$.cohort') IN ({placeholders}))"
                )
                params.extend(other)
            else:
                where.append("json_extract_string(p.metrics, '$.cohort') IS NULL")
        elif len(cohort_labels) == 1:
            where.append("json_extract_string(p.metrics, '$.cohort') = ?")
            params.append(cohort_labels[0])
        else:
            placeholders = ",".join(["?"] * len(cohort_labels))
            where.append(f"json_extract_string(p.metrics, '$.cohort') IN ({placeholders})")
            params.extend(cohort_labels)
    where_clause = (" WHERE " + " AND ".join(where)) if where else ""
    # Sort: 'engagement' (default) ranks by a cascade-style composite score
    # — upvotes + 4×replies + 3×quotes + reposts — so the heavy-tail posts
    # surface first. 'recent' keeps the chronological feed.
    if sort == "recent":
        order_clause = "ORDER BY p.published_at DESC"
    else:
        order_clause = (
            "ORDER BY ("
            "  COALESCE(CAST(json_extract(p.metrics, '$.upvotes') AS INT), 0) "
            "+ 4 * COALESCE(CAST(json_extract(p.metrics, '$.replies') AS INT), 0) "
            "+ 3 * COALESCE(CAST(json_extract(p.metrics, '$.quotes')  AS INT), 0) "
            "+ COALESCE(CAST(json_extract(p.metrics, '$.reposts') AS INT), 0)"
            ") DESC, p.published_at DESC"
        )
    rows = con.execute(
        f"""SELECT p.post_id, p.persona_id, p.sim_date, p.item_type, p.body,
                   p.triggered_by_item_id, p.metrics, p.published_at
            FROM platform_posts p
            {where_clause}
            {order_clause} LIMIT ?""",
        params + [limit],
    ).fetchall()
    # Available cohort labels for the picker
    avail_cohorts = [r[0] for r in con.execute(
        "SELECT DISTINCT json_extract_string(metrics, '$.cohort') AS c "
        "FROM platform_posts WHERE c IS NOT NULL ORDER BY 1"
    ).fetchall()]
    con.close()
    posts = _enrich_posts(rows)
    # Stats for the right rail
    stats = _site_stats()
    return templates.TemplateResponse(request, "home.html", { "posts": posts, "stats": stats,
        "kind": kind, "platform": platform,
        "cohort": cohort, "avail_cohorts": avail_cohorts,
        "sort": sort,
    })


@app.get("/personas", response_class=HTMLResponse)
def personas_index(request: Request, platform: str = "", search: str = "", limit: int = 200):
    con = _con()
    rows = con.execute(
        "SELECT author_id, canonical_handle, primary_platform, primary_item_count, total_items "
        "FROM candidate_authors ORDER BY primary_item_count DESC LIMIT 2000"
    ).fetchall()
    con.close()
    personas = []
    for aid, handle, plat, n_primary, n_total in rows:
        if platform and plat != platform:
            continue
        if search and search.lower() not in handle.lower():
            continue
        meta = _persona_meta(f"p_{aid[:12]}")
        if not meta:
            continue
        meta["primary_platform"] = plat
        meta["primary_item_count"] = n_primary
        meta["total_items"] = n_total
        personas.append(meta)
        if len(personas) >= limit:
            break
    return templates.TemplateResponse(request, "personas.html", { "personas": personas, "platform": platform, "search": search,
        "platforms": ["hn", "twitter", "substack", "reddit", "rss"],
    })


@app.get("/profiles", response_class=HTMLResponse)
def profiles_browse(request: Request, search: str = "", archetype: str = "",
                    sort: str = "followers", limit: int = 3500, offset: int = 0):
    """Grid view of generated production profiles (personas_twitter/).

    Walks the personas_twitter dir directly — independent of the
    candidate_authors DB query used by /personas. Sorts by followers desc
    by default. Click a card → goes to the existing /p/<id> page.
    """
    twitter_dir = ROOT / "personas_twitter"
    rows = []
    archetypes_seen: set[str] = set()
    if twitter_dir.exists():
        for pdir in twitter_dir.iterdir():
            if not pdir.is_dir():
                continue
            pjson = pdir / "profile.json"
            if not pjson.exists():
                continue
            try:
                profile = json.loads(pjson.read_text())
            except Exception:
                continue
            pid = pdir.name
            ca = profile.get("_content_archetype", "")
            if ca:
                archetypes_seen.add(ca)
            if archetype and ca != archetype:
                continue
            handle = profile.get("handle", "")
            name = profile.get("name", "")
            bio = profile.get("bio", "")
            if search:
                hay = (handle + " " + name + " " + bio).lower()
                if search.lower() not in hay:
                    continue
            rows.append({
                "persona_id": pid,
                "name": name or pid,
                "handle": handle,
                "bio": bio,
                "location": profile.get("location", ""),
                "followers": profile.get("followers") or 0,
                "verified": profile.get("verified", False),
                "content_archetype": ca,
                "engagement_persona": profile.get("_engagement_persona", ""),
                "avatar_url": (f"/avatars/{pid}.jpg"
                               if profile.get("avatar_path") else None),
                "avatar_color": _avatar_color(handle or pid),
                "avatar_letter": (name[0] if name else pid[0]).upper(),
            })

    if sort == "name":
        rows.sort(key=lambda r: r["name"].lower())
    elif sort == "handle":
        rows.sort(key=lambda r: r["handle"].lower())
    elif sort == "archetype":
        rows.sort(key=lambda r: (r["content_archetype"], -r["followers"]))
    else:  # followers (default)
        rows.sort(key=lambda r: -r["followers"])

    total = len(rows)
    page = rows[offset: offset + limit]

    return templates.TemplateResponse(request, "profiles.html", {
        "rows": page,
        "total": total,
        "offset": offset,
        "limit": limit,
        "search": search,
        "archetype": archetype,
        "sort": sort,
        "archetypes": sorted(archetypes_seen),
    })


@app.get("/p/{persona_id}", response_class=HTMLResponse)
def persona_profile(request: Request, persona_id: str):
    meta = _persona_meta(persona_id)
    if not meta:
        raise HTTPException(404, "persona not found")
    con = _con()
    rows = con.execute(
        "SELECT post_id, persona_id, sim_date, item_type, body, triggered_by_item_id, metrics, published_at "
        "FROM platform_posts WHERE persona_id = ? ORDER BY published_at DESC",
        [persona_id],
    ).fetchall()
    con.close()
    posts = _enrich_posts(rows)
    # Style samples
    pdir_resolved = _resolve_persona_dir(persona_id) or (PERSONA_DIR / persona_id)
    samples_path = pdir_resolved / "samples.jsonl"
    samples = []
    if samples_path.exists():
        for line in samples_path.read_text().splitlines():
            if line.strip():
                samples.append(json.loads(line))
    samples = [s for s in samples if s.get("body")][:12]
    # Topic + source distributions
    td_path = pdir_resolved / "topic_dist.json"
    sd_path = pdir_resolved / "source_dist.json"
    td = json.loads(td_path.read_text()) if td_path.exists() else {}
    sd = json.loads(sd_path.read_text()) if sd_path.exists() else {}
    top_topics = sorted(td.items(), key=lambda x: -int(x[1]))[:8]
    top_sources = sorted(sd.items(), key=lambda x: -int(x[1]))[:10]
    # Topic labels
    cluster_labels: dict[int, str] = {}
    eval_path = ROOT / "data" / "eval" / "clusters.json"
    if eval_path.exists():
        try:
            cluster_labels = {int(k): v for k, v in json.loads(eval_path.read_text()).get("labels", {}).items()}
        except Exception:
            pass
    top_topics_labeled = [(cluster_labels.get(int(c), f"cluster {c}"), n) for c, n in top_topics]
    return templates.TemplateResponse(request, "persona.html", { "persona": meta, "posts": posts, "samples": samples,
        "top_topics": top_topics_labeled, "top_sources": top_sources,
    })


@app.get("/p/{persona_id}/feed", response_class=HTMLResponse)
def persona_feed(request: Request, persona_id: str, date: str = ""):
    meta = _persona_meta(persona_id)
    if not meta:
        raise HTTPException(404, "persona not found")
    if not date:
        # Pick most recent date that has a stream
        dates = sorted([d.name for d in STREAMS_DIR.iterdir() if d.is_dir()], reverse=True)
        for d in dates:
            if (STREAMS_DIR / d / f"{persona_id}.jsonl").exists():
                date = d
                break
    stream_path = STREAMS_DIR / date / f"{persona_id}.jsonl"
    items = []
    if stream_path.exists():
        for line in stream_path.read_text().splitlines():
            if line.strip():
                items.append(json.loads(line))
    return templates.TemplateResponse(request, "feed.html", { "persona": meta, "items": items, "date": date,
    })


@app.get("/p/{persona_id}/engagement", response_class=HTMLResponse)
def persona_engagement(request: Request, persona_id: str, date: str = ""):
    meta = _persona_meta(persona_id)
    if not meta:
        raise HTTPException(404, "persona not found")
    if not date:
        dates = sorted([d.name for d in ENG_DIR.iterdir() if d.is_dir()], reverse=True) if ENG_DIR.exists() else []
        for d in dates:
            if (ENG_DIR / d / f"{persona_id}.jsonl").exists():
                date = d
                break
    eng_path = ENG_DIR / date / f"{persona_id}.jsonl"
    actions = []
    if eng_path.exists():
        for line in eng_path.read_text().splitlines():
            if line.strip():
                actions.append(json.loads(line))
    # Look up the items they engaged with
    con = _con()
    item_lookup = {}
    item_ids = list({a.get("item_id") for a in actions if a.get("item_id")})
    if item_ids:
        rows = con.execute(
            f"SELECT item_id, title, body, url, author_handle, source_id "
            f"FROM items WHERE item_id IN ({','.join(['?']*len(item_ids))})",
            item_ids,
        ).fetchall()
        for r in rows:
            item_lookup[r[0]] = {"item_id": r[0], "title": r[1],
                                  "body_snippet": (r[2] or "")[:300],
                                  "url": r[3], "author_handle": r[4], "source_id": r[5]}
    con.close()
    return templates.TemplateResponse(request, "engagement.html", { "persona": meta, "actions": actions, "date": date,
        "items": item_lookup,
    })


@app.get("/trace/{post_id}", response_class=HTMLResponse)
def trace_post(request: Request, post_id: str):
    """Full traceback for one post — structured per-stage with newcomer-friendly
    explainers. Reuses scripts.trace_post.build_trace()."""
    import importlib
    from scripts import trace_post as tp_module
    importlib.reload(tp_module)
    try:
        td = tp_module.build_trace(post_id)
    except Exception as e:
        import traceback
        return HTMLResponse(
            f"<pre style='color:#f88;padding:1rem'>trace failed: {e!r}\n\n{traceback.format_exc()}</pre>",
            status_code=500,
        )
    if td is None:
        raise HTTPException(404, f"no post matching prefix {post_id!r}")
    return templates.TemplateResponse(request, "trace.html", {"trace": td})


@app.get("/post/{post_id}", response_class=HTMLResponse)
def post_thread(request: Request, post_id: str):
    """Twitter-style thread view.

    Walks up parent_post_id (max 5 ancestors) for the conversation context,
    shows the focused post in the middle, and lists direct replies below
    sorted by published_at ascending. Connector lines link consecutive
    posts in the thread.
    """
    con = _con()
    focused_row = con.execute(
        "SELECT post_id, persona_id, sim_date, item_type, body, triggered_by_item_id, metrics, published_at "
        "FROM platform_posts WHERE post_id = ?", [post_id],
    ).fetchone()
    if not focused_row:
        con.close()
        raise HTTPException(404, "post not found")

    # Walk up the ancestor chain via parent_post_id.
    ancestor_rows: list[tuple] = []
    current_id = post_id
    seen: set[str] = {post_id}
    for _ in range(5):
        parent_id_row = con.execute(
            "SELECT parent_post_id FROM platform_posts WHERE post_id = ?",
            [current_id],
        ).fetchone()
        if not parent_id_row or not parent_id_row[0]:
            break
        parent_id = parent_id_row[0]
        if parent_id in seen:
            break
        seen.add(parent_id)
        prow = con.execute(
            "SELECT post_id, persona_id, sim_date, item_type, body, triggered_by_item_id, metrics, published_at "
            "FROM platform_posts WHERE post_id = ?", [parent_id],
        ).fetchone()
        if not prow:
            break
        ancestor_rows.append(prow)
        current_id = parent_id
    ancestor_rows.reverse()  # oldest first

    # Thread continuations — when this is a thread head, walk children that
    # are by the same persona AND marked as thread_part. The chain is a
    # sequence (not a tree) since each tail's parent_post_id is the
    # previous tail. Walk down following parent_post_id matches.
    thread_continuations: list[tuple] = []
    next_parent_id = post_id
    focused_persona = focused_row[1]
    while True:
        next_row = con.execute(
            "SELECT post_id, persona_id, sim_date, item_type, body, "
            "       triggered_by_item_id, metrics, published_at "
            "FROM platform_posts "
            "WHERE parent_post_id = ? AND persona_id = ? "
            "  AND COALESCE(json_extract_string(metrics, '$.thread_part'), 'false') = 'true' "
            "ORDER BY published_at ASC LIMIT 1",
            [next_parent_id, focused_persona],
        ).fetchone()
        if not next_row:
            break
        thread_continuations.append(next_row)
        next_parent_id = next_row[0]
        if len(thread_continuations) > 20:  # safety cap
            break

    # Direct replies to the focused post (cross-persona). Exclude thread
    # continuations of the focused author so they don't appear twice.
    reply_rows = con.execute(
        "SELECT post_id, persona_id, sim_date, item_type, body, triggered_by_item_id, metrics, published_at "
        "FROM platform_posts WHERE parent_post_id = ? AND item_type = 'reply' "
        "  AND NOT (persona_id = ? "
        "           AND COALESCE(json_extract_string(metrics, '$.thread_part'), 'false') = 'true') "
        "ORDER BY published_at ASC",
        [post_id, focused_persona],
    ).fetchall()
    con.close()

    ancestors = _enrich_posts(ancestor_rows)
    focused = _enrich_posts([focused_row])[0]
    thread_tail = _enrich_posts(thread_continuations)
    replies = _enrich_posts(reply_rows)

    return templates.TemplateResponse(request, "post.html", {
        "post": focused,
        "ancestors": ancestors,
        "thread_tail": thread_tail,
        "replies": replies,
    })


@app.get("/sources", response_class=HTMLResponse)
def sources(request: Request, role: str = "", platform: str = "", q: str = ""):
    """Browse the source registry. Highlights the broadcast Twitter sources
    introduced in item #2 of the realism overhaul, but lets you filter
    across the full registry too."""
    con = _con()
    where = ["s.status = 'active'"]
    params: list = []
    if role == "broadcast":
        where.append("s.source_role = 'broadcast'")
    elif role == "discourse_seed":
        where.append("(s.source_role IS NULL OR s.source_role = 'discourse_seed')")
    if platform:
        where.append("s.platform = ?")
        params.append(platform)
    if q:
        where.append("(LOWER(s.native_handle) LIKE ? OR LOWER(s.display_name) LIKE ?)")
        params.extend([f"%{q.lower()}%", f"%{q.lower()}%"])
    where_clause = " WHERE " + " AND ".join(where)
    rows = con.execute(
        f"""SELECT s.source_id, s.platform, s.native_handle, s.display_name,
                   s.topical_cluster, s.audience_size, s.source_role, s.sub_role,
                   s.discovery_score,
                   (SELECT COUNT(*) FROM items i WHERE i.source_id = s.source_id) AS n_items,
                   (SELECT MAX(published_at) FROM items i WHERE i.source_id = s.source_id) AS last_seen
            FROM sources s
            {where_clause}
            ORDER BY (s.source_role = 'broadcast') DESC,
                     COALESCE(s.discovery_score, 0) DESC,
                     n_items DESC
            LIMIT 500""",
        params,
    ).fetchall()
    sources_list = []
    for r in rows:
        sources_list.append({
            "source_id": r[0],
            "platform": r[1],
            "native_handle": r[2],
            "display_name": r[3],
            "topical_cluster": r[4],
            "audience_size": r[5],
            "source_role": r[6],
            "sub_role": r[7],
            "discovery_score": r[8],
            "n_items": r[9],
            "last_seen": r[10],
        })
    # Counts for the filter chips
    counts = dict(con.execute(
        "SELECT COALESCE(source_role, 'discourse_seed'), COUNT(*) FROM sources "
        "WHERE status='active' GROUP BY 1"
    ).fetchall())
    sub_role_counts = dict(con.execute(
        "SELECT sub_role, COUNT(*) FROM sources "
        "WHERE source_role='broadcast' GROUP BY 1 ORDER BY 2 DESC"
    ).fetchall())
    con.close()
    return templates.TemplateResponse(request, "sources.html", {
        "sources": sources_list, "counts": counts,
        "sub_role_counts": sub_role_counts,
        "role_filter": role, "platform_filter": platform, "q_filter": q,
    })


@app.get("/explore", response_class=HTMLResponse)
def explore(request: Request):
    """Topic clusters with a few sample posts each."""
    eval_path = ROOT / "data" / "eval" / "clusters.json"
    cluster_data = {}
    if eval_path.exists():
        cluster_data = json.loads(eval_path.read_text())
    sizes = {int(k): int(v) for k, v in cluster_data.get("sizes", {}).items()}
    labels = {int(k): v for k, v in cluster_data.get("labels", {}).items()}
    big_clusters = sorted([(cid, n) for cid, n in sizes.items() if n >= 200], key=lambda x: -x[1])[:30]
    # Sample 1-2 posts per cluster
    con = _con()
    cluster_samples: list[dict] = []
    for cid, n in big_clusters:
        rows = con.execute(
            """SELECT p.post_id, p.persona_id, p.sim_date, p.item_type, p.body,
                      p.triggered_by_item_id, p.metrics, p.published_at
               FROM platform_posts p
               JOIN items i ON i.item_id = p.triggered_by_item_id
               WHERE json_extract_string(i.topic_tags, '$.cluster_ids[0]') = ?
               ORDER BY p.published_at DESC LIMIT 2""", [str(cid)],
        ).fetchall()
        if not rows:
            continue
        cluster_samples.append({
            "cluster_id": cid,
            "label": labels.get(cid, f"cluster {cid}"),
            "size": n,
            "posts": _enrich_posts(rows),
        })
    con.close()
    return templates.TemplateResponse(request, "explore.html", { "clusters": cluster_samples,
    })


@app.get("/topics", response_class=HTMLResponse)
def topics_index(request: Request):
    eval_path = ROOT / "data" / "eval" / "clusters.json"
    if not eval_path.exists():
        return templates.TemplateResponse(request, "topics.html", { "topics": []})
    cd = json.loads(eval_path.read_text())
    sizes = cd.get("sizes", {})
    labels = cd.get("labels", {})
    topics = sorted(
        [{"cluster_id": int(k), "label": labels.get(k, labels.get(int(k), f"cluster {k}")),
          "size": int(v)} for k, v in sizes.items()],
        key=lambda x: -x["size"],
    )
    return templates.TemplateResponse(request, "topics.html", { "topics": topics[:80]})


@app.get("/search", response_class=HTMLResponse)
def search(request: Request, q: str = ""):
    con = _con()
    posts = []
    personas = []
    if q:
        # Simple LIKE search across post bodies and persona handles
        rows = con.execute(
            "SELECT post_id, persona_id, sim_date, item_type, body, triggered_by_item_id, metrics, published_at "
            "FROM platform_posts WHERE body ILIKE ? ORDER BY published_at DESC LIMIT 60",
            [f"%{q}%"],
        ).fetchall()
        posts = _enrich_posts(rows)
        # Personas matching handle
        rows = con.execute(
            "SELECT author_id, canonical_handle, primary_platform, primary_item_count "
            "FROM candidate_authors WHERE canonical_handle ILIKE ? LIMIT 30",
            [f"%{q}%"],
        ).fetchall()
        for aid, handle, plat, n in rows:
            meta = _persona_meta(f"p_{aid[:12]}")
            if meta:
                meta["primary_platform"] = plat
                personas.append(meta)
    con.close()
    return templates.TemplateResponse(request, "search.html", { "q": q, "posts": posts, "personas": personas,
    })


# ── Stats ──────────────────────────────────────────────────────────────────────

def _site_stats() -> dict:
    con = _con()
    n_personas = con.execute("SELECT COUNT(*) FROM candidate_authors").fetchone()[0]
    n_posts = con.execute("SELECT COUNT(*) FROM platform_posts WHERE item_type = 'post'").fetchone()[0]
    n_replies = con.execute("SELECT COUNT(*) FROM platform_posts WHERE item_type = 'reply'").fetchone()[0]
    n_engagements = con.execute("SELECT COUNT(*) FROM engagement_log").fetchone()[0]
    n_items = con.execute("SELECT COUNT(*) FROM items").fetchone()[0]
    con.close()
    return {
        "personas": n_personas, "posts": n_posts, "replies": n_replies,
        "engagements": n_engagements, "items": n_items,
    }


@app.get("/api/stats")
def api_stats():
    return _site_stats()


# ── Review tool (voice-tuning) ─────────────────────────────────────────────────
#
# Lightweight rating UI for iterating on the friction prompt + audit. Each
# platform_post can be marked good / bad / unsure with an optional reason, then
# exported as markdown to paste back into the prompt-tuning loop.
#
# Storage is a separate SQLite file (data/post_reviews.sqlite) so the rating
# writes don't fight DuckDB's single-writer lock with the read-only webapp
# connections.

import sqlite3

REVIEW_DB = ROOT / "data" / "post_reviews.sqlite"

REVIEW_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS post_reviews (
    post_id      TEXT PRIMARY KEY,
    verdict      TEXT NOT NULL,
    reason       TEXT,
    tags         TEXT,
    reviewed_at  TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS post_reviews_verdict_idx ON post_reviews(verdict);
"""


def _review_con() -> sqlite3.Connection:
    con = sqlite3.connect(str(REVIEW_DB))
    con.row_factory = sqlite3.Row
    con.executescript(REVIEW_SCHEMA_SQL)
    return con


def _all_reviews() -> dict[str, dict]:
    """post_id → {verdict, reason, tags}"""
    con = _review_con()
    rows = con.execute("SELECT post_id, verdict, reason, tags FROM post_reviews").fetchall()
    con.close()
    return {
        r["post_id"]: {
            "verdict": r["verdict"],
            "reason": r["reason"] or "",
            "tags": (r["tags"] or "").split(",") if r["tags"] else [],
        }
        for r in rows
    }


@app.get("/review", response_class=HTMLResponse)
def review_page(
    request: Request,
    kind: str = "all",
    show: str = "all",
    genre: str = "",
    cohort: str = "",
    limit: int = 200,
):
    """Review tool — rate platform_posts as good/bad/unsure with reasons.

    Query params:
      kind   = all | post | reply
      show   = all | unreviewed | good | bad | unsure
      genre  = (optional) filter by metrics.genre
      cohort = (optional) filter by metrics.cohort. Comma-separated values
               are accepted ("calibrate_qt,calibrate_clip"). The value
               "main" matches posts with NO cohort tag (regular daily run).
      limit  = max posts to load (default 200)
    """
    con = _con(read_only=True)

    where = []
    params: list = []
    if kind == "post":
        where.append("p.item_type = 'post'")
    elif kind == "reply":
        where.append("p.item_type = 'reply'")
    if genre:
        where.append("json_extract_string(p.metrics, '$.genre') = ?")
        params.append(genre)
    if cohort:
        # Mirror the home-page cohort filter: comma-separated values + the
        # "main" sentinel for NULL-cohort posts.
        cohort_labels = [c.strip() for c in cohort.split(",") if c.strip()]
        if "main" in cohort_labels:
            other = [c for c in cohort_labels if c != "main"]
            if other:
                placeholders = ",".join(["?"] * len(other))
                where.append(
                    f"(json_extract_string(p.metrics, '$.cohort') IS NULL "
                    f"OR json_extract_string(p.metrics, '$.cohort') IN ({placeholders}))"
                )
                params.extend(other)
            else:
                where.append("json_extract_string(p.metrics, '$.cohort') IS NULL")
        elif len(cohort_labels) == 1:
            where.append("json_extract_string(p.metrics, '$.cohort') = ?")
            params.append(cohort_labels[0])
        else:
            placeholders = ",".join(["?"] * len(cohort_labels))
            where.append(f"json_extract_string(p.metrics, '$.cohort') IN ({placeholders})")
            params.extend(cohort_labels)
    where_clause = (" WHERE " + " AND ".join(where)) if where else ""

    rows = con.execute(
        f"""SELECT p.post_id, p.persona_id, p.sim_date, p.item_type, p.body,
                   p.triggered_by_item_id, p.metrics, p.published_at
            FROM platform_posts p
            {where_clause}
            ORDER BY p.published_at DESC
            LIMIT ?""",
        params + [limit],
    ).fetchall()

    n_total = con.execute("SELECT COUNT(*) FROM platform_posts").fetchone()[0]
    avail_cohorts = [r[0] for r in con.execute(
        "SELECT DISTINCT json_extract_string(metrics, '$.cohort') AS c "
        "FROM platform_posts WHERE c IS NOT NULL ORDER BY 1"
    ).fetchall()]
    con.close()

    # Pull all reviews from sqlite (separate DB, no lock conflict)
    reviews = _all_reviews()
    verdict_counts: dict[str, int] = {"good": 0, "bad": 0, "unsure": 0}
    for r in reviews.values():
        verdict_counts[r["verdict"]] = verdict_counts.get(r["verdict"], 0) + 1
    n_good = verdict_counts.get("good", 0)
    n_bad = verdict_counts.get("bad", 0)
    n_unsure = verdict_counts.get("unsure", 0)
    n_reviewed = n_good + n_bad + n_unsure
    n_unreviewed = n_total - n_reviewed

    enriched = _enrich_posts(rows)
    for p in enriched:
        rv = reviews.get(p["post_id"]) or {}
        p["review"] = {
            "verdict": rv.get("verdict"),
            "reason": rv.get("reason") or "",
            "tags": rv.get("tags") or [],
        }

    # Apply the show filter on the enriched list (post-load — small N anyway)
    if show == "unreviewed":
        enriched = [p for p in enriched if not p["review"]["verdict"]]
    elif show in ("good", "bad", "unsure"):
        enriched = [p for p in enriched if p["review"]["verdict"] == show]

    return templates.TemplateResponse(
        request,
        "review.html",
        {
            "posts": enriched,
            "kind": kind,
            "show": show,
            "genre": genre,
            "cohort": cohort,
            "avail_cohorts": avail_cohorts,
            "stats": _site_stats(),
            "review_stats": {
                "total": n_total,
                "reviewed": n_reviewed,
                "unreviewed": n_unreviewed,
                "good": n_good,
                "bad": n_bad,
                "unsure": n_unsure,
            },
        },
    )


@app.post("/api/review/clear")
def api_review_clear():
    """Delete every row in post_reviews — used by the 'Clear all' button on
    /review. Returns the number of rows that were removed.

    Registered BEFORE /api/review/{post_id} so FastAPI matches the literal
    path first; otherwise "clear" gets bound as post_id and the request
    422s on the missing body.
    """
    con = _review_con()
    cur = con.execute("DELETE FROM post_reviews")
    n = cur.rowcount
    con.commit()
    con.close()
    return {"ok": True, "deleted": n}


@app.post("/api/review/{post_id}")
def api_review_save(post_id: str, payload: dict = Body(...)):
    """Upsert a review for a post.

    Body: {verdict: 'good'|'bad'|'unsure'|null, reason: '...', tags: ['llm-y','review-prose',...]}
    Sending verdict=null deletes the review row.
    """
    verdict = payload.get("verdict")
    reason = (payload.get("reason") or "").strip()
    tags = payload.get("tags") or []
    tags_csv = ",".join(t.strip() for t in tags if t.strip())

    con = _review_con()
    if verdict is None:
        con.execute("DELETE FROM post_reviews WHERE post_id = ?", [post_id])
        con.commit()
        con.close()
        return {"ok": True, "deleted": True}
    if verdict not in ("good", "bad", "unsure"):
        con.close()
        raise HTTPException(status_code=400, detail="verdict must be good|bad|unsure|null")
    con.execute(
        """INSERT INTO post_reviews(post_id, verdict, reason, tags, reviewed_at)
           VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
           ON CONFLICT(post_id) DO UPDATE SET
             verdict = excluded.verdict,
             reason  = excluded.reason,
             tags    = excluded.tags,
             reviewed_at = CURRENT_TIMESTAMP""",
        [post_id, verdict, reason, tags_csv],
    )
    con.commit()
    con.close()
    return {"ok": True}


@app.get("/api/review/export", response_class=PlainTextResponse)
def api_review_export(verdict: str = "all"):
    """Return a markdown digest of all reviews — paste this back to Claude.

    verdict = all | good | bad | unsure
    """
    review_rows = _all_reviews()
    if not review_rows:
        return "(no reviews yet)"

    con = _con(read_only=True)
    post_ids = list(review_rows.keys())
    marks = ",".join(["?"] * len(post_ids))
    posts = {
        r[0]: r
        for r in con.execute(
            f"""SELECT post_id, persona_id, item_type, body, metrics,
                       triggered_by_item_id
                FROM platform_posts WHERE post_id IN ({marks})""",
            post_ids,
        ).fetchall()
    }
    con.close()

    by_v: dict[str, list] = {"good": [], "bad": [], "unsure": []}
    for pid, rv in review_rows.items():
        post = posts.get(pid)
        if not post:
            continue
        by_v[rv["verdict"]].append((pid, rv, post))

    parts = ["# Voice-tuning review export", ""]
    parts.append(
        f"_{len(by_v['good'])} good · {len(by_v['bad'])} bad · "
        f"{len(by_v['unsure'])} unsure_"
    )
    parts.append("")

    def _fmt_block(label: str, rows: list) -> str:
        if not rows:
            return ""
        out = [f"## {label.upper()} ({len(rows)})", ""]
        for pid, rv, post in rows:
            (_post_id, persona_id, item_type, body, metrics_json, _tid) = post
            try:
                metrics = json.loads(metrics_json or "{}")
            except Exception:
                metrics = {}
            genre = metrics.get("genre") or "?"
            frame = metrics.get("frame") or ""
            persona_meta = _persona_meta(persona_id) or {}
            handle = persona_meta.get("handle", persona_id)
            title = persona_meta.get("title", "")
            head = f"- [@{handle} · {title} · {item_type} · {genre}"
            if frame:
                head += f"|{frame}"
            head += "]"
            body_clean = (body or "").replace("\n", " ").strip()
            out.append(f"{head} {body_clean}")
            tags = rv.get("tags") or []
            if tags:
                out.append(f"  - tags: {', '.join(tags)}")
            reason = (rv.get("reason") or "").strip()
            if reason:
                out.append(f"  - reason: {reason}")
            out.append("")
        return "\n".join(out)

    show = verdict.lower()
    if show in ("all", "bad"):
        parts.append(_fmt_block("bad", by_v["bad"]))
    if show in ("all", "good"):
        parts.append(_fmt_block("good", by_v["good"]))
    if show in ("all", "unsure"):
        parts.append(_fmt_block("unsure", by_v["unsure"]))
    return "\n".join(p for p in parts if p)
