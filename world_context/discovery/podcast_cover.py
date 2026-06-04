"""Resolve, cache, and palette-extract a podcast's cover art.

The clip-theme system uses each show's cover art to derive a per-clip color
palette — bg, text, accent — so visual variety comes from the *podcast itself*
rather than from preset aesthetic universes (vaporwave, terminal, etc.).

Sources:
  • iTunes lookup API for sources whose discovery_path JSON carries an
    `itunes_id`. This covers most podcast sources we ingested.
  • Cached on disk at data/media/podcast_covers/<source_id>.jpg so we hit
    the iTunes API at most once per show, ever.

When no cover is resolvable (network failure, no itunes_id, etc.), the
caller gets a None Path and falls back to a neutral palette.
"""
from __future__ import annotations

import json
import ssl
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

# python.org Python on macOS doesn't ship with the system root certs, so
# urllib's default context fails on https://itunes.apple.com. Use certifi's
# bundled cert store, falling back to the unverified default if certifi is
# unavailable for any reason.
try:
    import certifi
    _SSL_CTX = ssl.create_default_context(cafile=certifi.where())
except Exception:  # pragma: no cover
    _SSL_CTX = ssl.create_default_context()

ROOT = Path(__file__).resolve().parent.parent.parent
COVER_DIR = ROOT / "data" / "media" / "podcast_covers"
COVER_DIR.mkdir(parents=True, exist_ok=True)


# ── Palette ───────────────────────────────────────────────────────────────────

@dataclass
class Palette:
    """A small color set for a single clip — derived from cover art when
    possible, falls back to a tasteful neutral when not.

    bg / text / dim_text / accent are RGB tuples. mode is "dark" or "light"
    so renderers can flip secondary decisions (e.g. caption strip should be
    slightly-darker-than-bg in dark mode, slightly-lighter-than-bg in light).
    """
    bg: tuple
    text: tuple
    dim_text: tuple
    accent: tuple
    mode: str = "dark"          # "dark" | "light"


DEFAULT_PALETTE = Palette(
    bg=(20, 22, 26),
    text=(240, 240, 244),
    dim_text=(170, 175, 180),
    accent=(255, 196, 0),
    mode="dark",
)


# ── iTunes lookup ─────────────────────────────────────────────────────────────

def _itunes_artwork_url(itunes_id: int | str) -> str | None:
    """Fetch the 600x600 cover URL for a given iTunes podcast id."""
    url = f"https://itunes.apple.com/lookup?id={itunes_id}&entity=podcast"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "ai-social/1.0"})
        with urllib.request.urlopen(req, timeout=8, context=_SSL_CTX) as r:
            data = json.loads(r.read().decode("utf-8"))
    except Exception:
        return None
    results = data.get("results") or []
    if not results:
        return None
    art = (results[0].get("artworkUrl600")
           or results[0].get("artworkUrl100")
           or results[0].get("artworkUrl60"))
    return art


def _download(url: str, out: Path) -> bool:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "ai-social/1.0"})
        with urllib.request.urlopen(req, timeout=10, context=_SSL_CTX) as r:
            out.write_bytes(r.read())
        return True
    except Exception:
        return False


# ── Public: resolve a cover for a (source_id, source_metadata) ───────────────

def resolve_cover_for_source(source_id: str,
                                source_discovery_path: dict | None
                                ) -> Optional[Path]:
    """Return a Path to a cached cover JPG for the given source, or None.

    The cache key is the source_id so all clips from the same show reuse the
    same image. iTunes is the only fetch path right now; non-iTunes sources
    silently fall through to None (caller uses DEFAULT_PALETTE).
    """
    safe_id = source_id.replace("/", "_").replace(":", "_")
    out = COVER_DIR / f"{safe_id}.jpg"
    miss_marker = COVER_DIR / f"{safe_id}.miss"
    if out.exists() and out.stat().st_size > 1024:
        return out
    if miss_marker.exists():
        # We previously tried and failed; don't retry on every render.
        return None

    itunes_id = None
    if isinstance(source_discovery_path, dict):
        itunes_id = source_discovery_path.get("itunes_id")
    if not itunes_id:
        miss_marker.write_text("no itunes_id")
        return None

    art_url = _itunes_artwork_url(itunes_id)
    if not art_url:
        miss_marker.write_text("itunes lookup failed")
        return None
    if not _download(art_url, out):
        miss_marker.write_text("download failed")
        return None
    return out


# ── Palette extraction ───────────────────────────────────────────────────────

def palette_from_cover(cover_path: Optional[Path]) -> Palette:
    """Extract a small (bg, text, accent) palette from cover art.

    Strategy:
      1. quantize the cover to 16 colors via PIL's median-cut, keep top 8.
      2. pick a *bg* — the dominant low-saturation tone (or the dominant
         color if everything's saturated). Darken or lighten it slightly so
         text readability is preserved.
      3. pick *accent* — the most saturated color among the top 8.
      4. derive *text* from bg luminance (white on dark bg, near-black on
         light bg). dim_text is text scaled toward bg.
    """
    if not cover_path or not cover_path.exists():
        return DEFAULT_PALETTE
    try:
        from PIL import Image
    except Exception:
        return DEFAULT_PALETTE

    try:
        img = Image.open(cover_path).convert("RGB")
    except Exception:
        return DEFAULT_PALETTE

    img_small = img.resize((128, 128))
    q = img_small.quantize(colors=16, method=Image.Quantize.MEDIANCUT)
    palette_bytes = q.getpalette()
    counts = q.getcolors() or []   # [(count, idx), ...]
    counts.sort(reverse=True)
    top = []
    for cnt, idx in counts[:8]:
        if idx is None:
            continue
        r = palette_bytes[idx * 3]
        g = palette_bytes[idx * 3 + 1]
        b = palette_bytes[idx * 3 + 2]
        top.append({"rgb": (r, g, b), "count": cnt,
                      "lum": 0.2126 * r + 0.7152 * g + 0.0722 * b,
                      "sat": _saturation(r, g, b)})
    if not top:
        return DEFAULT_PALETTE

    # Bg pick: prefer dominant low-saturation color, biased toward not too
    # bright. We don't want pure-white covers to render against pure-white bg
    # (text becomes unreadable).
    by_count = sorted(top, key=lambda c: -c["count"])
    bg_seed = by_count[0]["rgb"]

    # If bg is very light, treat the clip as "light" mode; otherwise dark.
    bg_lum = 0.2126 * bg_seed[0] + 0.7152 * bg_seed[1] + 0.0722 * bg_seed[2]
    if bg_lum > 165:
        # Light mode: use a slightly darker version of the seed for paper-like bg.
        bg = _scale(bg_seed, 0.92)
        bg = _toward(bg, (245, 240, 230), 0.45)
        text = (28, 26, 24)
        dim_text = (110, 100, 90)
        mode = "light"
    else:
        # Dark mode: deepen the bg seed so it works behind white text.
        bg = _scale(bg_seed, 0.55)
        bg = _toward(bg, (16, 18, 22), 0.30)
        text = (242, 242, 244)
        dim_text = (170, 172, 178)
        mode = "dark"

    # Accent: most saturated color among the top 8 with reasonable count.
    saturated = [c for c in top if c["sat"] > 0.35 and c["count"] > 200]
    if not saturated:
        saturated = sorted(top, key=lambda c: -c["sat"])[:3]
    accent_pick = max(saturated, key=lambda c: c["sat"])
    accent = accent_pick["rgb"]

    # Hard fallback: if the most-saturated cover color is still effectively
    # grayscale (covers with all-black or all-white art — Relentless, Odd
    # Lots in our set) the caption text rendered in this "accent" would be
    # invisible against the bg-tinted caption strip. Substitute a sensible
    # neutral that still reads.
    if accent_pick["sat"] < 0.25 or _color_distance(accent, bg) < 60:
        if mode == "dark":
            accent = (240, 220, 130)        # warm cream — pops on dark bg
        else:
            accent = (60, 50, 40)           # warm dark — pops on cream bg

    return Palette(bg=bg, text=text, dim_text=dim_text,
                     accent=accent, mode=mode)


# ── color helpers ────────────────────────────────────────────────────────────

def _saturation(r: int, g: int, b: int) -> float:
    mx = max(r, g, b); mn = min(r, g, b)
    if mx == 0:
        return 0.0
    return (mx - mn) / mx


def _scale(c: tuple, k: float) -> tuple:
    return (max(0, min(255, int(c[0] * k))),
              max(0, min(255, int(c[1] * k))),
              max(0, min(255, int(c[2] * k))))


def _toward(c: tuple, target: tuple, t: float) -> tuple:
    return (int(c[0] * (1 - t) + target[0] * t),
              int(c[1] * (1 - t) + target[1] * t),
              int(c[2] * (1 - t) + target[2] * t))


def _color_distance(a: tuple, b: tuple) -> float:
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2) ** 0.5


def relative_luminance(rgb: tuple) -> float:
    """WCAG relative luminance for an RGB tuple in 0..255."""
    def _ch(c: float) -> float:
        c = c / 255.0
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = rgb
    return 0.2126 * _ch(r) + 0.7152 * _ch(g) + 0.0722 * _ch(b)


def contrast_ratio(c1: tuple, c2: tuple) -> float:
    """WCAG contrast ratio between two RGB tuples (0..255)."""
    L1 = relative_luminance(c1)
    L2 = relative_luminance(c2)
    if L1 < L2:
        L1, L2 = L2, L1
    return (L1 + 0.05) / (L2 + 0.05)


def _lerp(a: tuple, b: tuple, t: float) -> tuple:
    return (int(a[0] * (1 - t) + b[0] * t),
              int(a[1] * (1 - t) + b[1] * t),
              int(a[2] * (1 - t) + b[2] * t))


def ensure_contrast(fg: tuple, bg: tuple, target: tuple,
                       min_ratio: float = 3.5) -> tuple:
    """Return a color in fg's family but with at least `min_ratio` contrast
    against bg. If natural fg already meets the threshold, returns fg
    unchanged. Otherwise lerps fg toward `target` (typically the palette's
    high-contrast text color — white on dark mode, near-black on light)
    in coarse steps and returns the first variant that crosses the
    threshold. Falls back to `target` itself if even full lerp doesn't
    clear the bar (rare; happens when bg is mid-luminance and target ≈ fg)."""
    if contrast_ratio(fg, bg) >= min_ratio:
        return fg
    for t in (0.25, 0.4, 0.55, 0.7, 0.85):
        candidate = _lerp(fg, target, t)
        if contrast_ratio(candidate, bg) >= min_ratio:
            return candidate
    return target


def _shift_hue(c: tuple, dh: float) -> tuple:
    import colorsys
    r, g, b = c[0] / 255, c[1] / 255, c[2] / 255
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    h = (h + dh) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, s, v)
    return (int(r * 255), int(g * 255), int(b * 255))


# ── Combined fetch path used by the renderer ─────────────────────────────────

def palette_for_episode(source_id: str,
                          source_discovery_path: dict | None
                          ) -> tuple[Palette, Optional[Path]]:
    """Resolve a cover (cached or fetched) and return (palette, cover_path)."""
    cover = resolve_cover_for_source(source_id, source_discovery_path)
    return palette_from_cover(cover), cover
