"""Visual themes for podcast clip rendering.

Design philosophy
─────────────────
Variety in the stream comes from each *podcast itself* — its cover-art-derived
palette + a small set of restrained layouts — rather than from preset
aesthetic universes (vaporwave, terminal, BBC chyron, …) that fight each
other and feel derivative.

Three audio LAYOUTS share one design language (Inter typography, solid bg,
thin waveform, simple caption strip). Per-clip COLOR comes from the show's
iTunes cover art via `podcast_cover.palette_for_episode`. So:

  • A finance podcast with cream cover renders cream-on-charcoal in any layout.
  • A red-and-black show renders red-on-maroon in any layout.
  • Two clips from the same podcast in DIFFERENT layouts share the palette.
  • Two clips in the SAME layout from DIFFERENT shows share the layout.

That's the variety mechanism — cohesive but not monotonous.

Themes
──────
Audio (3): card, stamp, wallpaper.
Video (3): standard, minimal, letterbox. (chyron_video was dropped per UX feedback.)

Caption + waveform styles are GLOBAL functions of the palette (`shared_caption`,
`shared_waveform`) and are reused by every audio layout. Layouts only
differ in how they paint the static base PNG — cover position, text
alignment, presence of a wallpaper backdrop.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from .podcast_cover import Palette, DEFAULT_PALETTE, ensure_contrast


# ── Font discovery ────────────────────────────────────────────────────────────
# Inter is the default UI font for media renders (cards, clips, charts).
# Override the directory with the INTER_FONT_DIR env var; otherwise we try the
# common system locations. If none are found, PIL falls back to its default
# bitmap font (legible but ugly — install Inter for production-quality output).

import os as _os
_INTER_DIR_CANDIDATES = [
    _os.environ.get("INTER_FONT_DIR"),
    _os.path.expanduser("~/Library/Fonts/Inter"),
    _os.path.expanduser("~/.fonts/Inter"),
    _os.path.expanduser("~/Downloads/Inter/static"),
    _os.path.expanduser("~/Downloads/Inter (1)/static"),
    "/usr/share/fonts/truetype/inter",
    "/usr/local/share/fonts/Inter",
]

def _find_inter(name: str) -> str:
    for d in _INTER_DIR_CANDIDATES:
        if not d:
            continue
        candidate = _os.path.join(d, name)
        if _os.path.exists(candidate):
            return candidate
    return name  # PIL will try by basename in default font dirs

INTER_BLACK = _find_inter("Inter-Black.ttf")
INTER_BOLD  = _find_inter("Inter-Bold.ttf")
INTER_REG   = _find_inter("Inter-Regular.ttf")
HELV_NEUE   = "/System/Library/Fonts/HelveticaNeue.ttc"
GEORGIA_IT  = "/System/Library/Fonts/Supplemental/Georgia Italic.ttf"


def _font(path: str, size: int):
    from PIL import ImageFont
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", size)


# ── Color helpers ────────────────────────────────────────────────────────────

def _lighten(c: tuple, k: float) -> tuple:
    return (min(255, int(c[0] + (255 - c[0]) * k)),
              min(255, int(c[1] + (255 - c[1]) * k)),
              min(255, int(c[2] + (255 - c[2]) * k)))


def _darken(c: tuple, k: float) -> tuple:
    return (max(0, int(c[0] * (1 - k))),
              max(0, int(c[1] * (1 - k))),
              max(0, int(c[2] * (1 - k))))


def _ffmpeg_color(c: tuple, alpha: float = 1.0) -> str:
    return f"0x{c[0]:02x}{c[1]:02x}{c[2]:02x}@{alpha:.2f}"


# ── Schema ───────────────────────────────────────────────────────────────────

@dataclass
class CaptionStyle:
    font_path: str
    font_size: int
    fill: tuple
    stroke_fill: Optional[tuple] = None
    stroke_width: int = 0
    canvas: tuple = (1180, 160)
    bg: Optional[str] = None
    bg_fill: Optional[tuple] = None
    bg_radius: int = 24
    text_case: str = "upper"
    overlay_y: int = 510
    line_gap: int = 6


@dataclass
class WaveformSpec:
    mode: str
    color: str
    size: tuple
    xy: tuple
    extra: Optional[str] = None


@dataclass
class AudioTheme:
    """An audio layout. The palette-aware caption/waveform helpers below
    (`caption_for_audio`, `waveform_for_audio`) take a Palette and return
    per-clip styles, so themes themselves only own the base-PNG painting
    logic."""
    id: str
    label: str
    draw_base_func: Callable = field(repr=False, default=None)

    def paint_base(self, *, palette: Palette, cover_path,
                     show_name: str, episode_title: str, hosts: str,
                     out_path) -> None:
        """Render the static base PNG for this layout into out_path."""
        self.draw_base_func(
            palette=palette, cover_path=cover_path,
            show_name=show_name, episode_title=episode_title,
            hosts=hosts, out_path=out_path,
        )


@dataclass
class VideoTheme:
    id: str
    label: str
    # Caption style is palette-aware: callable(palette) -> CaptionStyle so
    # the same standard theme can re-color itself per-show without forking
    # into a theme-per-show explosion. Falls back to `caption` if set.
    caption_func: Optional[Callable] = field(repr=False, default=None)
    caption: Optional[CaptionStyle] = None
    make_header_func: Optional[Callable] = field(repr=False, default=None)
    make_band_func: Optional[Callable] = field(repr=False, default=None)
    frame_filter: Optional[str] = None

    def caption_for(self, palette: Palette) -> CaptionStyle:
        if self.caption_func is not None:
            return self.caption_func(palette)
        if self.caption is not None:
            return self.caption
        raise RuntimeError(f"video theme {self.id!r} has no caption")


W, H = 1280, 720


# ── Palette-derived shared styles ────────────────────────────────────────────

def caption_for_audio(palette: Palette) -> CaptionStyle:
    """One caption strip style, used by every audio layout.

    Fill is ALWAYS the natural saturated accent (the show's identity
    color). When that accent is luminance-close to the strip background —
    Big Tech blue-on-blue, How I AI purple-on-purple, etc. — we add a
    colored outline (stroke) instead of dimming the fill. The stroke is
    drawn in the show's own bg color family (a deepened version of bg in
    dark mode, palette.text in light mode) so it integrates with the
    design rather than reading as a foreign black/white border.

    Shows whose natural accent already contrasts (Relentless, Odd Lots,
    MLST) get NO stroke and stay clean.
    """
    from .podcast_cover import contrast_ratio

    if palette.mode == "dark":
        strip_bg = _lighten(palette.bg, 0.16)
    else:
        strip_bg = _darken(palette.bg, 0.10)

    fill = palette.accent
    stroke = None
    stroke_width = 0
    if contrast_ratio(fill, strip_bg) < 4.0:
        # Pick stroke = whichever candidate maximizes joint contrast vs
        # both fill (defines the inner glyph edge) and strip (defines the
        # outer halo). Two candidates kept in the show's palette family:
        #   • palette.text — the high-contrast pole (white-ish in dark
        #     mode, near-black in light mode). For dark-mode shows this
        #     gives a "highlighter" outline that pops against the
        #     lightened strip and the fill.
        #   • deepened bg — a much darker tone of the show's color. Wins
        #     for the rare case of a light-color fill in dark mode.
        deepened_bg = (max(0, int(palette.bg[0] * 0.45)),
                          max(0, int(palette.bg[1] * 0.45)),
                          max(0, int(palette.bg[2] * 0.45)))
        candidates = [palette.text, deepened_bg]
        stroke = max(candidates,
                       key=lambda c: min(contrast_ratio(c, fill),
                                            contrast_ratio(c, strip_bg)))
        stroke_width = 4

    return CaptionStyle(
        font_path=INTER_BLACK, font_size=64,
        fill=fill + (255,),
        stroke_fill=(stroke + (255,)) if stroke else None,
        stroke_width=stroke_width,
        canvas=(1180, 160),
        bg="rounded_strip",
        bg_fill=strip_bg + (240,),
        bg_radius=18,
        text_case="upper",
        overlay_y=510,
    )


def waveform_for_audio(palette: Palette) -> WaveformSpec:
    return WaveformSpec(
        mode="line",
        color=_ffmpeg_color(palette.accent, 0.85),
        size=(1100, 60),
        xy=(90, 420),
        extra=None,
    )


# ── Audio layouts ────────────────────────────────────────────────────────────

def _draw_cover(bg, cover_path, xy, size, radius=18):
    """Composite a rounded cover-art square onto bg with a soft drop shadow."""
    from PIL import Image, ImageDraw, ImageFilter
    if not cover_path or not Path(cover_path).exists():
        return
    cover = Image.open(cover_path).convert("RGB").resize((size, size))
    mask = Image.new("L", cover.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, *cover.size), radius, fill=255)
    rounded = Image.new("RGBA", cover.size)
    rounded.paste(cover, (0, 0), mask)
    sa = Image.new("L", cover.size, 0)
    ImageDraw.Draw(sa).rounded_rectangle((0, 0, *cover.size), radius, fill=120)
    sa = sa.filter(ImageFilter.GaussianBlur(12))
    sh = Image.new("RGBA", cover.size, (0, 0, 0, 0))
    sh.putalpha(sa)
    bg.alpha_composite(sh, (xy[0] + 5, xy[1] + 9))
    bg.alpha_composite(rounded, xy)


def _wrap_lines(text: str, max_chars: int) -> list[str]:
    words = text.split()
    line, lines = "", []
    for w in words:
        cand = (line + " " + w).strip()
        if len(cand) > max_chars and line:
            lines.append(line); line = w
        else:
            line = cand
    if line:
        lines.append(line)
    return lines


def _card_base(*, palette, cover_path, show_name, episode_title, hosts, out_path):
    """Cover-left card. Cover anchored top-left with the show name + episode
    title to its right. The most familiar reading order; quietest layout."""
    from PIL import Image, ImageDraw
    bg = Image.new("RGBA", (W, H), palette.bg + (255,))
    d = ImageDraw.Draw(bg)
    d.rectangle((0, 0, W, 4), fill=palette.accent + (255,))

    cover_size = 220
    cover_xy = (62, 70)
    if cover_path:
        _draw_cover(bg, cover_path, cover_xy, cover_size, radius=18)
        text_x = cover_xy[0] + cover_size + 36
    else:
        text_x = 62

    fnt_eye = _font(INTER_BOLD, 18)
    fnt_show = _font(INTER_BLACK, 50)
    fnt_title = _font(INTER_BOLD, 24)
    fnt_meta = _font(INTER_BOLD, 18)

    if show_name:
        d.text((text_x, 80), "PODCAST", font=fnt_eye, fill=palette.accent)
        d.text((text_x, 102), show_name[:30], font=fnt_show, fill=palette.text)
    for i, ln in enumerate(_wrap_lines(episode_title or "", 40)[:2]):
        d.text((text_x, 174 + i * 32), ln, font=fnt_title, fill=palette.dim_text)
    if hosts:
        d.text((text_x, 246), hosts[:80], font=fnt_meta, fill=palette.dim_text)

    bg.convert("RGB").save(out_path, quality=95)


def _stamp_base(*, palette, cover_path, show_name, episode_title, hosts, out_path):
    """Cover-top, centered stamp. Reads like an album cover. Good for shows
    with strong cover art that should carry the visual weight."""
    from PIL import Image, ImageDraw
    bg = Image.new("RGBA", (W, H), palette.bg + (255,))
    d = ImageDraw.Draw(bg)

    cover_size = 180
    if cover_path:
        cover_xy = ((W - cover_size) // 2, 50)
        _draw_cover(bg, cover_path, cover_xy, cover_size, radius=14)
        baseline = cover_xy[1] + cover_size + 22
    else:
        baseline = 90

    fnt_show = _font(INTER_BLACK, 42)
    fnt_title = _font(INTER_BOLD, 22)
    fnt_meta = _font(INTER_BOLD, 18)

    def _center_text(s, y, fnt, fill):
        bb = d.textbbox((0, 0), s, font=fnt)
        d.text(((W - (bb[2] - bb[0])) // 2, y), s, font=fnt, fill=fill)

    if show_name:
        _center_text(show_name[:36], baseline, fnt_show, palette.text)
        baseline += 54
    for ln in _wrap_lines(episode_title or "", 60)[:2]:
        _center_text(ln, baseline, fnt_title, palette.dim_text)
        baseline += 28
    if hosts:
        _center_text(hosts[:60], baseline + 6, fnt_meta, palette.dim_text)

    bg.convert("RGB").save(out_path, quality=95)


def _wallpaper_base(*, palette, cover_path, show_name, episode_title, hosts, out_path):
    """Blurred-cover wallpaper. The cover fills the frame as a heavily
    blurred + tinted backdrop with a sharp 96×96 thumb top-left and the
    show / episode in the bottom-left of the upper half. Most editorial."""
    from PIL import Image, ImageDraw, ImageFilter
    bg = Image.new("RGBA", (W, H), palette.bg + (255,))

    if cover_path and Path(cover_path).exists():
        c = Image.open(cover_path).convert("RGB")
        # cover-fit to W×H
        ar = c.width / c.height
        if ar > W / H:
            sh = H + 100; sw = int(sh * ar)
        else:
            sw = W + 100; sh = int(sw / ar)
        c = c.resize((sw, sh))
        cx = (sw - W) // 2; cy = (sh - H) // 2
        c = c.crop((cx, cy, cx + W, cy + H)).filter(ImageFilter.GaussianBlur(28))
        bg2 = c.convert("RGBA")
        # Tint heavily toward palette.bg for legibility — the wallpaper is
        # mood, the typography carries the message.
        tint = Image.new("RGBA", (W, H), palette.bg + (185,))
        bg2.alpha_composite(tint)
        bg.paste(bg2, (0, 0))
        _draw_cover(bg, cover_path, (40, 40), 96, radius=12)

    d = ImageDraw.Draw(bg)
    fnt_eye = _font(INTER_BOLD, 16)
    fnt_show = _font(INTER_BLACK, 50)
    fnt_title = _font(INTER_BOLD, 22)
    fnt_meta = _font(INTER_BOLD, 16)

    if show_name:
        d.text((150, 50), "PODCAST", font=fnt_eye, fill=palette.accent)
        d.text((150, 72), show_name[:30], font=fnt_show, fill=palette.text)
    y = 320
    for ln in _wrap_lines(episode_title or "", 52)[:2]:
        d.text((62, y), ln, font=fnt_title, fill=palette.text)
        y += 28
    if hosts:
        d.text((62, y + 6), hosts[:80], font=fnt_meta, fill=palette.dim_text)

    bg.convert("RGB").save(out_path, quality=95)


AUDIO_THEMES: dict[str, AudioTheme] = {
    "card": AudioTheme(id="card", label="Card (cover-left)",
                          draw_base_func=_card_base),
    "stamp": AudioTheme(id="stamp", label="Stamp (cover-top)",
                          draw_base_func=_stamp_base),
    "wallpaper": AudioTheme(id="wallpaper", label="Wallpaper (blurred-cover)",
                                draw_base_func=_wallpaper_base),
}


# ── Video themes ─────────────────────────────────────────────────────────────

def _make_standard_header(out_dir, *, show_name, ep_label, palette=None, **_):
    """Top header bar, gradient-faded to dark. Show name is tinted with the
    show's accent (with luminance bumped toward white if the natural accent
    is too dark for the dark band). Episode label stays neutral light gray."""
    from PIL import Image, ImageDraw
    if palette is None:
        accent = (255, 230, 60)
    else:
        # Make sure show-name reads against the dark gradient header bg.
        accent = ensure_contrast(palette.accent, (10, 12, 18),
                                    palette.text, min_ratio=4.0)
    img = Image.new("RGBA", (W, 80), (0, 0, 0, 0))
    px = img.load()
    for y in range(80):
        a = int(180 * (1 - y / 80))
        for x in range(W):
            px[x, y] = (10, 12, 18, a)
    d = ImageDraw.Draw(img)
    fnt_show = _font(INTER_BLACK, 24)
    fnt_meta = _font(INTER_BOLD, 18)
    text = (show_name or "PODCAST").upper()
    d.text((36, 22), text, font=fnt_show, fill=accent)
    bb = d.textbbox((36, 22), text, font=fnt_show)
    ep_x = bb[2] + 28
    label = ep_label or ""
    avail = W - ep_x - 36
    while label:
        lb = d.textbbox((ep_x, 27), label, font=fnt_meta)
        if (lb[2] - lb[0]) <= avail or len(label) <= 4:
            break
        label = label[:-1] + "…"
        if label.endswith("……"):
            label = label[:-1]
    if label:
        d.text((ep_x, 27), label, font=fnt_meta, fill=(225, 225, 230))
    p = out_dir / "header.png"
    img.save(p)
    return p


def caption_for_video(palette: Palette) -> CaptionStyle:
    """Standard video theme caption tinted by the show's palette.

    Fill = palette.accent, lerped toward palette.text (white) if too dark
    against the bottom band's near-black gradient. Stroke stays a thick
    black halo — that handles the unpredictable video content behind the
    band when the dark band gradient becomes translucent.
    """
    fill = ensure_contrast(palette.accent, (5, 7, 12),
                              palette.text, min_ratio=4.0)
    return CaptionStyle(
        font_path=INTER_BLACK, font_size=60,
        fill=fill + (255,),
        stroke_fill=(0, 0, 0, 240), stroke_width=5,
        canvas=(1100, 130), bg=None, text_case="upper",
        overlay_y=555,
    )


def _make_standard_band(out_dir, **_):
    from PIL import Image
    img = Image.new("RGBA", (W, 200), (0, 0, 0, 0))
    px = img.load()
    for y in range(200):
        a = int(150 * (y / 200))
        for x in range(W):
            px[x, y] = (5, 7, 12, a)
    p = out_dir / "band.png"
    img.save(p)
    return p


VIDEO_THEMES: dict[str, VideoTheme] = {
    "standard": VideoTheme(
        id="standard", label="Standard (palette-tinted)",
        caption_func=caption_for_video,
        make_header_func=_make_standard_header,
        make_band_func=_make_standard_band,
        frame_filter=None,
    ),
}


# ── Caption rendering ────────────────────────────────────────────────────────

def render_caption_pngs(words, out_dir: Path, *,
                          trim_start: float, trim_end: float,
                          caption: CaptionStyle) -> list[dict]:
    """Render karaoke chunk PNGs styled per the supplied CaptionStyle."""
    from PIL import Image, ImageDraw
    out_dir.mkdir(parents=True, exist_ok=True)
    in_win = [(w["start"] - trim_start, w["end"] - trim_start, w["word"].strip())
              for w in words if w["start"] >= trim_start and w["end"] <= trim_end]

    CHUNK = 4
    chunks = []
    for i in range(0, len(in_win), CHUNK):
        grp = in_win[i:i + CHUNK]
        if not grp:
            continue
        chunks.append({"start": grp[0][0], "end": grp[-1][1] + 0.05,
                          "text": " ".join(g[2] for g in grp)})
    # End-clamp one frame BEFORE the next start to avoid double-overlay on
    # the boundary (ffmpeg's `between` is inclusive on both ends).
    EPS = 0.034
    for ci in range(len(chunks) - 1):
        if chunks[ci]["end"] >= chunks[ci + 1]["start"]:
            chunks[ci]["end"] = max(chunks[ci]["start"] + 0.05,
                                       chunks[ci + 1]["start"] - EPS)

    fnt = _font(caption.font_path, caption.font_size)
    cw, ch = caption.canvas
    sample_bb = ImageDraw.Draw(Image.new("RGBA", (10, 10))).textbbox(
        (0, 0), "Ag", font=fnt, stroke_width=max(1, caption.stroke_width))
    glyph_h = sample_bb[3] - sample_bb[1]
    line_step = glyph_h + caption.line_gap

    for idx, c in enumerate(chunks):
        img = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        if caption.bg == "rounded_strip" and caption.bg_fill:
            d.rounded_rectangle((0, 0, cw, ch), caption.bg_radius,
                                 fill=caption.bg_fill)

        text = c["text"]
        if caption.text_case == "upper":
            text = text.upper()
        elif caption.text_case == "title":
            text = text.title()

        bbox = d.textbbox((0, 0), text, font=fnt,
                            stroke_width=max(1, caption.stroke_width))
        tw = bbox[2] - bbox[0]
        max_w = cw - 40

        if tw > max_w:
            ws = text.split(); mid = len(ws) // 2
            l1 = " ".join(ws[:mid]); l2 = " ".join(ws[mid:])
            total_h = glyph_h * 2 + caption.line_gap
            top = max(2, (ch - total_h) // 2)
            for li, line in enumerate([l1, l2]):
                bb = d.textbbox((0, 0), line, font=fnt,
                                  stroke_width=max(1, caption.stroke_width))
                lw = bb[2] - bb[0]
                x = (cw - lw) // 2
                y = top + li * line_step
                if caption.stroke_fill:
                    d.text((x, y), line, font=fnt, fill=caption.fill,
                            stroke_width=caption.stroke_width,
                            stroke_fill=caption.stroke_fill)
                else:
                    d.text((x, y), line, font=fnt, fill=caption.fill)
        else:
            x = (cw - tw) // 2
            y = (ch - (bbox[3] - bbox[1])) // 2 - bbox[1]
            if caption.stroke_fill:
                d.text((x, y), text, font=fnt, fill=caption.fill,
                        stroke_width=caption.stroke_width,
                        stroke_fill=caption.stroke_fill)
            else:
                d.text((x, y), text, font=fnt, fill=caption.fill)
        png_path = out_dir / f"cap_{idx:03d}.png"
        img.save(png_path)
        c["png"] = str(png_path)
    return chunks


# ── Pickers ──────────────────────────────────────────────────────────────────

AUDIO_THEME_ORDER = ["card", "stamp", "wallpaper"]
VIDEO_THEME_ORDER = ["standard"]


def pick_audio_theme(episode_id: str, insight_id: str,
                       override: str | None = None) -> AudioTheme:
    if override:
        if override not in AUDIO_THEMES:
            raise ValueError(f"unknown audio theme: {override!r} "
                              f"(known: {list(AUDIO_THEMES)})")
        return AUDIO_THEMES[override]
    h = hashlib.sha1(f"audio:{episode_id}:{insight_id}".encode()).digest()
    return AUDIO_THEMES[AUDIO_THEME_ORDER[h[0] % len(AUDIO_THEME_ORDER)]]


def pick_video_theme(episode_id: str, insight_id: str,
                       override: str | None = None) -> VideoTheme:
    if override:
        if override not in VIDEO_THEMES:
            raise ValueError(f"unknown video theme: {override!r} "
                              f"(known: {list(VIDEO_THEMES)})")
        return VIDEO_THEMES[override]
    h = hashlib.sha1(f"video:{episode_id}:{insight_id}".encode()).digest()
    return VIDEO_THEMES[VIDEO_THEME_ORDER[h[0] % len(VIDEO_THEME_ORDER)]]
