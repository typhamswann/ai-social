"""Render a chart_post image from a media_spec.

A media_spec for chart_post has the shape:
  {
    "kind": "chart",
    "chart_kind": "line" | "bar" | "diptych_compare",
    "title": "Kalshi traders just decided Anthropic isn't IPO-ing in Q3.",
    "subtitle": "Implied odds: 'Anthropic announces IPO before Oct 1, 2026'",
    "series": [
      {"label": "...", "x": [...], "y": [...], "x_kind": "date" | "category" | "number"}
    ],
    "annotation": {"text": "−11pp in 24h ($1,222 vol)", "x": "...", "y": ...},
    "y_format": "percent" | "number" | "dollars",
    "source": "Kalshi · KXIPOANTHROPIC-DATE-26OCT01 · last 30 days",
    "alt_text": "...",
  }

The renderer is intentionally conservative — matplotlib defaults, no fancy
themes, the kind of chart a human analyst would screenshot from a notebook.
Modeled on the chart in data/demos/nano_banana_v2/chart_anthropic_ipo.png.

Returns an absolute filesystem path to the rendered PNG. If the spec is
malformed, raises a ChartSpecError so the caller can decide to PASS.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = ROOT / "data" / "media" / "charts"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Inter font lookup shares the discovery helper in discovery/clip_themes.
# Set INTER_FONT_DIR env var to point at your Inter install; otherwise we
# try common system locations + fall back to Helvetica.
from ..discovery.clip_themes import INTER_BOLD as _INTER_BOLD_STR, INTER_BLACK as _INTER_BLACK_STR  # noqa: E402

INTER_BOLD = Path(_INTER_BOLD_STR)
INTER_BLACK = Path(_INTER_BLACK_STR)
HELVETICA = Path("/System/Library/Fonts/Helvetica.ttc")


class ChartSpecError(ValueError):
    """The media_spec is malformed for chart rendering."""


def _hash_spec(spec: dict) -> str:
    return hashlib.sha1(json.dumps(spec, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _font(path: Path, size: int):
    from matplotlib.font_manager import FontProperties
    if path.exists():
        return FontProperties(fname=str(path), size=size)
    return FontProperties(family="Helvetica Neue", size=size)


def _validate(spec: dict) -> None:
    if spec.get("kind") != "chart":
        raise ChartSpecError(f"kind must be 'chart', got {spec.get('kind')!r}")
    if spec.get("chart_kind") not in ("line", "bar", "diptych_compare"):
        raise ChartSpecError(f"chart_kind must be line | bar | diptych_compare")
    if not spec.get("title"):
        raise ChartSpecError("title is required")
    series = spec.get("series") or []
    if not series:
        raise ChartSpecError("at least one series required")
    for s in series:
        if not s.get("x") or not s.get("y"):
            raise ChartSpecError("each series needs non-empty x and y")
        if len(s["x"]) != len(s["y"]):
            raise ChartSpecError(f"series '{s.get('label')}' x/y length mismatch")


def render_chart(spec: dict, *, out_path: Path | None = None) -> Path:
    """Render the chart described by `spec`. Returns the output PNG path."""
    _validate(spec)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from matplotlib.ticker import PercentFormatter, FuncFormatter

    if out_path is None:
        out_path = OUT_DIR / f"chart_{_hash_spec(spec)}.png"

    chart_kind = spec["chart_kind"]
    title = spec["title"]
    subtitle = spec.get("subtitle", "")
    series_list = spec["series"]
    y_format = spec.get("y_format", "number")
    source = spec.get("source", "")
    annotation = spec.get("annotation")

    fig, ax = plt.subplots(figsize=(12, 6.75), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    PALETTE = ["#0EA5E9", "#F59E0B", "#10B981", "#8B5CF6", "#EF4444"]

    def _parse_x(x_list, x_kind):
        if x_kind == "date":
            out = []
            for v in x_list:
                if isinstance(v, str):
                    out.append(dt.date.fromisoformat(v))
                elif isinstance(v, (dt.date, dt.datetime)):
                    out.append(v)
                else:
                    raise ChartSpecError(f"date x value not parseable: {v!r}")
            return out
        if x_kind == "number":
            return [float(v) for v in x_list]
        # categorical
        return [str(v) for v in x_list]

    if chart_kind == "line":
        for i, s in enumerate(series_list):
            x_kind = s.get("x_kind", "date")
            xs = _parse_x(s["x"], x_kind)
            ys = [float(v) for v in s["y"]]
            color = PALETTE[i % len(PALETTE)]
            ax.plot(xs, ys, color=color, lw=2.6, zorder=3,
                    label=s.get("label", ""))
            ax.fill_between(xs, ys, min(ys), color=color, alpha=0.07, zorder=2)
        if annotation and series_list:
            x_kind = series_list[0].get("x_kind", "date")
            ax_x = _parse_x([annotation["x"]], x_kind)[0]
            ax_y = float(annotation["y"])
            ax.scatter([ax_x], [ax_y], s=70, color="#DC2626",
                       zorder=5, edgecolor="white", lw=2)
            # Place annotation text to the LEFT of the marker if the marker is
            # within the rightmost 20% of the data range (avoids the text running
            # off the right axis). Otherwise place to the right.
            ha = "left"
            if x_kind == "date":
                series_xs = _parse_x(series_list[0]["x"], x_kind)
                xmin, xmax = min(series_xs), max(series_xs)
                span = (xmax - xmin).total_seconds() if hasattr((xmax - xmin), "total_seconds") else 1
                from_right = (xmax - ax_x).total_seconds() / max(span, 1)
                if from_right < 0.20:
                    offset_x = ax_x - dt.timedelta(days=5)
                    ha = "right"
                else:
                    offset_x = ax_x + dt.timedelta(days=2)
            else:
                offset_x = ax_x
            ax.annotate(
                annotation["text"],
                xy=(ax_x, ax_y),
                xytext=(offset_x, ax_y - max(2, abs(ax_y) * 0.12)),
                fontsize=11, color="#374151", ha=ha,
                fontproperties=_font(INTER_BOLD, 11),
                arrowprops=dict(arrowstyle="-", color="#9CA3AF", lw=1.2),
            )
        if x_kind == "date":
            ax.xaxis.set_major_locator(mdates.AutoDateLocator())
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))

    elif chart_kind == "bar":
        s = series_list[0]
        labels = _parse_x(s["x"], s.get("x_kind", "category"))
        ys = [float(v) for v in s["y"]]
        ax.bar(range(len(labels)), ys,
               color=[PALETTE[i % len(PALETTE)] for i in range(len(ys))])
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=0, fontsize=10,
                           color="#6B7280", fontproperties=_font(INTER_BOLD, 10))

    elif chart_kind == "diptych_compare":
        s = series_list[0]
        labels = _parse_x(s["x"], s.get("x_kind", "category"))
        ys = [float(v) for v in s["y"]]
        if len(labels) != 2:
            raise ChartSpecError("diptych_compare requires exactly 2 categories")
        ax.bar(range(2), ys, color=[PALETTE[0], PALETTE[1]], width=0.55)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(labels, fontsize=14,
                           color="#374151", fontproperties=_font(INTER_BOLD, 14))
        for i, v in enumerate(ys):
            ax.text(i, v + max(ys) * 0.02, f"{v:,.0f}" if v >= 100 else f"{v}",
                    ha="center", va="bottom",
                    fontproperties=_font(INTER_BLACK, 18), color="#111827")

    # Title + subtitle as figure-level text (not axes-titled — matches the
    # JonErlichman / emollick layout where the title is editorial and outside
    # the plot frame).
    fig.text(0.072, 0.93, title,
             fontproperties=_font(INTER_BLACK, 22), color="#111827", ha="left")
    if subtitle:
        fig.text(0.072, 0.885, subtitle,
                 fontproperties=_font(INTER_BOLD, 13), color="#6B7280", ha="left")

    if y_format == "percent":
        ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    elif y_format == "dollars":
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:,.0f}"))

    plt.setp(ax.get_yticklabels(), fontsize=10, color="#6B7280",
             fontproperties=_font(INTER_BOLD, 10))
    if chart_kind == "line":
        plt.setp(ax.get_xticklabels(), fontsize=10, color="#6B7280",
                 fontproperties=_font(INTER_BOLD, 10))

    for s_name in ("top", "right"):
        ax.spines[s_name].set_visible(False)
    ax.spines["left"].set_color("#E5E7EB")
    ax.spines["bottom"].set_color("#E5E7EB")
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(left=False, bottom=False)
    ax.grid(axis="y", color="#F3F4F6", lw=0.8)

    if source:
        fig.text(0.072, 0.04, source,
                 fontproperties=_font(INTER_BOLD, 10), color="#9CA3AF", ha="left")

    plt.subplots_adjust(left=0.075, right=0.95, top=0.83, bottom=0.13)

    plt.savefig(out_path, dpi=160, facecolor="white", bbox_inches=None)
    plt.close(fig)
    return out_path


def build_swing_chart_spec(item: dict, metrics: dict) -> dict:
    """Build a chart_render spec for a Polymarket / Kalshi swing event.

    The spec is constructed deterministically from the swing's metrics —
    the LLM is NOT in the loop. This is the whole point of binding
    chart_post to market events: the chart data is already structured,
    so we don't need a friction-step media_spec or fact_pool lookup.

    Output is a 2-bar comparison chart: prob_prev (24h ago) vs prob_now.
    Annotation shows the delta and 24h volume.
    """
    title_text = (item.get("title") or "").strip()
    src = (item.get("source_id") or "").strip()
    plat = "Polymarket" if src.startswith("polymarket") else "Kalshi"

    prob_now = metrics.get("prob_now")
    prob_prev = metrics.get("prob_prev")
    if prob_now is None or prob_prev is None:
        raise ChartSpecError("market_event missing prob_now/prob_prev")

    # Stored as 0-1 floats; chart wants percent values.
    pn = float(prob_now) * 100
    pp = float(prob_prev) * 100
    delta = pn - pp
    direction = "up" if delta > 0 else "down"
    delta_label = f"{direction} {abs(delta):.0f}pp in 24h"
    vol_24h = metrics.get("volume_24h")
    if vol_24h:
        try:
            delta_label += f" · ${float(vol_24h):,.0f} vol"
        except Exception:
            pass

    # Deadpan title: the market question itself, trimmed.
    chart_title = title_text[:120]

    spec = {
        "kind": "chart",
        "chart_kind": "bar",
        "title": chart_title,
        "subtitle": f"{plat} · 24h move",
        "series": [{
            "label": "implied probability",
            "x": ["24h ago", "now"],
            "y": [round(pp, 1), round(pn, 1)],
            "x_kind": "category",
        }],
        "annotation": {"text": delta_label, "x": "now", "y": round(pn, 1)},
        "y_format": "percent",
        "source": f"{plat} · last 24h",
        "alt_text": f"{plat} swing on \"{chart_title}\": {pp:.0f}% → {pn:.0f}% ({delta_label})",
    }
    return spec


__all__ = ["render_chart", "build_swing_chart_spec", "ChartSpecError"]
