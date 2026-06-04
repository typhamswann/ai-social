"""Render audio + video example clips for the theme gallery.

Audio: for each cached-episode show, render all 3 layouts (card / stamp /
wallpaper) so we can see how the SAME layout looks against DIFFERENT
podcasts (different cover-derived palettes). Cached Whisper words make
each render ~7s; the only fresh work is the small audio-window download
+ ffmpeg.

Video: download ONE YT video window once and re-render the 3 video themes
(standard / minimal / letterbox) against that single source mp4 so we
don't pay yt-dlp's slow path multiple times. (chyron_video was dropped
per UX feedback.)

All output lands in data/media/clips/ with theme-tagged filenames.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Audio render is the lazy path which goes via render_clip_for_insight.
# We disable LAZY_CLIP_VIDEO so audio renders don't waste 4 minutes per
# show trying yt-dlp first.
os.environ.setdefault("LAZY_CLIP_VIDEO", "0")

from world_context import storage  # noqa: E402
from world_context.discovery.podcast_clip_extractor import (  # noqa: E402
    OUT_DIR,
    render_clip_for_insight,
    _build_video_overlay_pngs,
    _ffmpeg_render_video_clip,
    _resolve_yt_video_for_clip,
    _fetch_source_youtube_mapping,
    _yt_dlp_download_section,
    _whisper_words,
    _save_cached_yt_words,
    _load_cached_yt_words,
    _find_quote_word_index,
    _locate_quote_in_transcript,
)
from world_context.discovery.clip_themes import (  # noqa: E402
    AUDIO_THEMES, VIDEO_THEMES,
)


# ── Audio examples ────────────────────────────────────────────────────────────

AUDIO_TARGETS = [
    {"ep": "2a08e1e68a0670361f54cdb8565e10062cd5b2d5",
     "ins": "eb8be8f6796439ff1998fe826dea4f0e80a28580",
     "show": "Big Technology Podcast"},
    {"ep": "41708cc7c9d48ccd8018a4e6e934395a4a864042",
     "ins": "82c617c69cfded26e836c2bda8dd43f2e5234621",
     "show": "If You're Listening"},
    {"ep": "0f4837814cce82a1a119e74098a280af2e521cb1",
     "ins": "42f88572daebca284300509e8bd880bda092bac2",
     "show": "Startup Insider"},
    {"ep": "dfb6051ee7db5a2c9fd1de9469c74ed4f964ff4f",
     "ins": "70d7e65fe6a322c985bcfcc5d460cd7bf837ff57",
     "show": "How I AI"},
    {"ep": "7ae20b31f0cb791c8c35a135154ab444af72012b",
     "ins": "a54ccc31e227c8d698dc1d25bcec25356d12b4bb",
     "show": "Relentless"},
    {"ep": "4b4d710f6c9414fb7efba1a6468f9068e8014a78",
     "ins": "7332f0d532d333450365fe99bf5be53fc4ea431d",
     "show": "Odd Lots"},
    {"ep": "480a1f65f2f645c014a7d9cf80a47a2886c3d1c7",
     "ins": "243c147f65ca9b5551c4951373051bf0bbf7ea25",
     "show": "Machine Learning Street Talk"},
]


def render_audio_examples() -> list[dict]:
    results = []
    for tgt in AUDIO_TARGETS:
        for theme_id in AUDIO_THEMES.keys():
            print(f"\n─── audio  {theme_id:9s}  {tgt['show']}")
            t0 = time.time()
            r = render_clip_for_insight(
                tgt["ep"], tgt["ins"],
                force=True,
                audio_theme=theme_id,
                video_theme="standard",
            )
            wall = time.time() - t0
            r["theme_id"] = theme_id
            r["show"] = tgt["show"]
            if r.get("ok"):
                size = (ROOT / r["media_path"]).stat().st_size / 1_048_576
                print(f"    ✓ {wall:5.1f}s  {size:.1f}MB  {r['media_path']}")
            else:
                print(f"    ✗ {wall:5.1f}s  {r.get('error')}")
            results.append(r)
    return results


# ── Video examples (Big Technology — known YT-mapped) ────────────────────────

VIDEO_TARGETS = [
    # Big Technology Podcast — navy/blue palette.
    {"ep": "2a08e1e68a0670361f54cdb8565e10062cd5b2d5",
     "ins": "322d03be388c9a29d554d432e8d4df67a2597c9e",
     "show": "Big Technology Podcast"},
    # Science Friday — maroon-brown bg + orange-red accent. Visibly
    # different palette tint so the per-podcast video color is obvious.
    {"ep": "5218e9b0b1d745d0abf2d5eeb4eebdc502f1caa5",
     "ins": "ea311f5c2aa48d036974ae32d3afce73ff09bad1",
     "show": "Science Friday"},
]


def _download_yt_window_once(ep_full: str, ins_full: str, tmp_dir: Path) -> dict:
    with storage.connect(read_only=True) as con:
        ep_row = con.execute(
            "SELECT item_id, source_id, title, body, "
            "json_extract_string(provenance, '$.feed_title') "
            "FROM items WHERE item_id = ?", [ep_full],
        ).fetchone()
        if not ep_row:
            return {"ok": False, "error": "episode not found"}
        ins_row = con.execute(
            "SELECT json_extract_string(metrics, '$.source_quote') "
            "FROM items WHERE item_id = ?", [ins_full],
        ).fetchone()
        if not ins_row or not ins_row[0]:
            return {"ok": False, "error": "no source_quote"}

    source_id = ep_row[1]
    ep_title = ep_row[2]
    show_name = ep_row[4] or "PODCAST"
    quote = ins_row[0]
    transcript = ep_row[3] or ""

    located = _locate_quote_in_transcript(transcript, quote)
    if not located:
        return {"ok": False, "error": "quote not in transcript"}
    start_sec, _ = located

    yt_mapping = _fetch_source_youtube_mapping(source_id)
    if not yt_mapping:
        return {"ok": False, "error": "no YT mapping"}
    vmatch = _resolve_yt_video_for_clip(
        episode_title=ep_title, show_name=show_name,
        source_quote=quote, channel_id=yt_mapping["channel_id"],
    )
    if not vmatch:
        return {"ok": False, "error": "no YT video match"}
    yt_video_id = vmatch["video_id"]

    PAD = 300.0
    win_start = max(0, start_sec - PAD)
    win_end = start_sec + PAD
    window_key = f"{int(win_start)}-{int(win_end)}"

    win_video = tmp_dir / "window.mp4"
    print(f"  downloading YT window {win_start:.0f}-{win_end:.0f} for {yt_video_id}")
    _yt_dlp_download_section(yt_video_id, win_start, win_end, win_video,
                              height=360, timeout_s=360)

    cached = _load_cached_yt_words(yt_video_id, window_key)
    if cached:
        print("  using cached YT words")
        words = cached
    else:
        print("  running Whisper on window…")
        local_words = _whisper_words(win_video)
        words = [{"start": w["start"] + win_start,
                    "end": w["end"] + win_start,
                    "word": w["word"]} for w in local_words]
        _save_cached_yt_words(yt_video_id, window_key, words)

    idx = _find_quote_word_index(words, quote)
    if idx is None:
        return {"ok": False, "error": "quote not in YT window"}
    ws_first_abs = float(words[idx]["start"])
    target_dur = 28.0
    ws_last_abs = ws_first_abs + target_dur
    for w in words[idx:]:
        if w["end"] > ws_first_abs + target_dur + 5:
            break
        ws_last_abs = w["end"]

    trim_start_local = ws_first_abs - win_start
    trim_end_local = ws_last_abs - win_start
    local_words = [{"start": w["start"] - win_start,
                      "end": w["end"] - win_start,
                      "word": w["word"]} for w in words]

    return {
        "ok": True, "video_path": win_video,
        "trim_start_local": trim_start_local, "trim_end_local": trim_end_local,
        "show_name": show_name, "ep_title": ep_title, "words": local_words,
        "source_id": source_id,
    }


def render_video_examples() -> list[dict]:
    import tempfile
    results = []
    for tgt in VIDEO_TARGETS:
        with tempfile.TemporaryDirectory(prefix="video_themes_") as tmpd:
            tmp = Path(tmpd)
            print(f"\n─── prepping video source: show={tgt['show']}")
            t0 = time.time()
            ctx = _download_yt_window_once(tgt["ep"], tgt["ins"], tmp)
            print(f"  prep wall: {time.time() - t0:.1f}s")
            if not ctx.get("ok"):
                print(f"  ✗ skip: {ctx.get('error')}")
                continue
            # Resolve the show's palette so the standard theme can tint
            # itself with the show's accent + tone.
            from world_context.discovery.podcast_cover import (
                palette_for_episode,
            )
            import json as _json
            with storage.connect(read_only=True) as con:
                srow = con.execute(
                    "SELECT discovery_path FROM sources WHERE source_id = ?",
                    [ctx["source_id"]],
                ).fetchone()
            dp = (_json.loads(srow[0]) if srow and isinstance(srow[0], str)
                  else None)
            palette, _ = palette_for_episode(ctx["source_id"], dp)
            print(f"  palette: bg=#{palette.bg[0]:02x}{palette.bg[1]:02x}{palette.bg[2]:02x}"
                  f"  accent=#{palette.accent[0]:02x}{palette.accent[1]:02x}{palette.accent[2]:02x}")

            for theme_id, vt in VIDEO_THEMES.items():
                print(f"\n─── video  {theme_id:10s}  {tgt['show']}")
                tt = time.time()
                overlays_dir = tmp / f"ovl_{theme_id}"
                chunks, header_png, band_png = _build_video_overlay_pngs(
                    ctx["words"], ctx["trim_start_local"], ctx["trim_end_local"],
                    ctx["show_name"], ctx["ep_title"][:140], overlays_dir,
                    theme=vt, palette=palette,
                )
                if not chunks:
                    print("    ✗ no caption chunks")
                    continue
                # Use the new theme cache pattern: pin audio to "card" so the
                # filename has a stable shape; only the video theme varies.
                out_clip = (OUT_DIR /
                    f"{tgt['ep'][:14]}__{tgt['ins'][:14]}__"
                    f"a-card__v-{theme_id}.mp4")
                out_tmp = out_clip.with_suffix(".tmp.mp4")
                try:
                    _ffmpeg_render_video_clip(
                        ctx["video_path"], header_png, band_png, chunks,
                        ctx["trim_start_local"], ctx["trim_end_local"], out_tmp,
                        theme=vt, palette=palette,
                    )
                except Exception as e:
                    print(f"    ✗ ffmpeg fail: {e!r}")
                    continue
                out_tmp.rename(out_clip)
                size = out_clip.stat().st_size / 1_048_576
                wall = time.time() - tt
                print(f"    ✓ {wall:.1f}s  {size:.1f}MB  {out_clip.relative_to(ROOT)}")
                results.append({
                    "ok": True,
                    "media_path": str(out_clip.relative_to(ROOT)),
                    "theme_id": theme_id,
                    "show": tgt["show"],
                })
    return results


def main():
    print("=" * 70)
    print(f"Audio: {len(AUDIO_TARGETS)} shows × {len(AUDIO_THEMES)} layouts")
    print("=" * 70)
    a_res = render_audio_examples()
    print()
    print("=" * 70)
    print(f"Video: {len(VIDEO_TARGETS)} show × {len(VIDEO_THEMES)} themes")
    print("=" * 70)
    v_res = render_video_examples()
    print()
    print("Done. ", sum(1 for r in a_res if r.get("ok")), "audio,",
            sum(1 for r in v_res if r.get("ok")), "video.")


if __name__ == "__main__":
    main()
