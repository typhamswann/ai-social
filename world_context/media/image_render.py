"""Render an image_post image from a media_spec via Gemini 2.5 Flash Image
(nano banana). Unlike meme_post (deterministic Pillow over canonical templates),
image_post lets the friction model invent the image concept — bounded by a
small archetype catalog of style guides.

ONE archetype is supported as of 2026-05-08:
  - ABSURD_SCENE — single-panel absurd-but-photoreal scene. No on-image text.
                   The tweet body carries the meaning.

COMPARISON was DROPPED on 2026-05-08 after a 17-meme qualitative review showed
9/9 COMPARISON drafts read as illustrated essays, not jokes — the friction
model abused the archetype to render abstract concept-pairs ("argument
analysis vs argument generation", "tuning theory 1720 vs audio ML 2026")
that have no natural visual contrast. ABSURD_SCENE has structural protection
against this failure mode: the joke MUST be a literalized metaphor, which
forces the framing line to carry the punchline rather than the visual
straining to illustrate an abstraction.

REACTION (recognizable pop-culture re-captioning) was REMOVED on 2026-05-06
because Gemini reliably failed to recreate canonical meme templates that the
deterministic meme_render.py pipeline already covers (Drake, This is Fine,
Distracted Boyfriend, Top Gear two-photo, etc.). Use meme_post for those.
UI_PARODY was likewise excluded earlier for over-firing.

A media_spec for image_post has the shape:
  {
    "kind": "image",
    "archetype": "ABSURD_SCENE",
    "concept": "<concrete description of the image>",
    "alt_text": "...",
  }

Cost guard: each render increments a per-day counter at
data/media/images/_count_<YYYY-MM-DD>.json. If the counter is already at the
configured cap (env IMAGE_POST_DAILY_CAP, default 1000), the call raises
ImageRenderError and the calling decisions.py kills the draft. This catches
runaway tail-end over-generation; under normal load the cap is never hit.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = ROOT / "data" / "media" / "images"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_DAILY_CAP = 1000  # ~$40/day at $0.04/image — generous, soft ceiling


class ImageRenderError(RuntimeError):
    """The media_spec is malformed or the Gemini call failed / cap reached."""


# ── Archetype catalog ─────────────────────────────────────────────────────────
#
# Each entry has:
#   label        — human label for the prompt catalog
#   style        — style guide injected into the Gemini prompt; tells nano
#                  banana what the IMAGE should look like (aspect ratio,
#                  realism level, label rules)
#   voice_notes  — guidance for the friction model on WHEN to pick this and
#                  what makes a good `concept` for it
#   exemplars    — short references to real Tech Twitter image posts that fit
#                  this archetype, so the friction model has a target to aim
#                  for. Hand-curated from the demo exploration phase.
ARCHETYPES: dict[str, dict] = {
    "ABSURD_SCENE": {
        "label": "Absurd-but-Photoreal Single Panel",
        "style": (
            "Wide cinematic 16:9 architectural photograph, shot on a DSLR with "
            "a 35mm lens. Real-looking but the SCENE itself is absurd — a "
            "literalization of a metaphor or an obvious-but-wrong design "
            "choice rendered as if it actually exists. Color grading is "
            "natural, not over-saturated. Golden-hour or overcast lighting. "
            "Strict rules: NO text, captions, watermarks, signs, or readable "
            "signage anywhere. NO diptych, NO before/after split. NO cartoon "
            "or illustrated style. Looks like a real architectural press photo "
            "someone posted on Twitter."
        ),
        "voice_notes": (
            "Pick ABSURD_SCENE when the joke is a literalized metaphor — the "
            "image shows something that COULD exist but obviously shouldn't, "
            "and the framing tweet does the pointing. Examples: a hyperscale "
            "datacenter with a public swimming pool wrapping its base; a "
            "cathedral repurposed as a server room with monks doing devops; "
            "a megafactory whose signage just says 'tokens'.\n"
            "\n"
            "Quality bar:\n"
            "  - Framing tweet has a STANCE or OBSERVATION (full sentence "
            "with a verb and a point of view). NOT just a topic label like "
            "'X explained' / 'Y rn' / 'Z in 2026'. A complete real-Twitter "
            "line — even if it leans on the image for the punch — beats a "
            "header that needs the image to mean anything.\n"
            "  - Image is a STRAIGHT-FACE LITERALIZATION of a phrase in the "
            "framing, not an explanatory illustration. The Home Depot guy "
            "with a half-collapsed house works because the framing already "
            "named that scene. Avoid scenes where the image visualizes an "
            "abstraction the framing didn't name.\n"
            "  - Concept is describable in ≤40 words: ONE photoreal scene, "
            "ONE absurd twist, NO on-image text/labels.\n"
            "\n"
            "When to PASS:\n"
            "  - Framing reads as a noun-phrase header ('compute strategy "
            "rn', 'X explained', 'Y vs Z' with no stance).\n"
            "  - Joke shape is a canonical meme template — let meme_post "
            "handle Drake / This is Fine / pointing_spidermen / etc.\n"
            "  - You can't picture the scene in 1-2 sentences.\n"
            "\n"
            "Otherwise: try a draft. The downstream comedy_check will "
            "evaluate landing; you don't need to nail it on the first "
            "thought, but you DO need a real stance in the framing."
        ),
        "exemplars": (
            "REAL EXAMPLES of this archetype on Tech Twitter:\n"
            "  - Tweet: 'one prompt one model is just walking up to a "
            "    random guy at Home Depot and asking him to build you a "
            "    house'. Image: a man in Home Depot apron and orange vest "
            "    standing in front of a half-collapsed house with walls at "
            "    wrong angles, holding one hammer with a thumbs-up. The "
            "    tweet is the joke; image is the deadpan literalization.\n"
            "  - Tweet: 'community-benefit clauses are working'. Image: "
            "    a photoreal hyperscale datacenter with a 50-meter public "
            "    lap pool wrapped around its base, families swimming, "
            "    European riverside town in background.\n"
            "  - Tweet: 'walked into the new flagship and it's just this'. "
            "    Image: a Whole Foods aisle where every product has been "
            "    replaced with a single SKU labeled 'protein'.\n"
            "\n"
            "COUNTEREXAMPLES that FAIL the gate (do not produce these):\n"
            "  - Tweet: 'agentic AI oversight UX explained'. (FAIL — header, "
            "    not a joke. The framing carries no punchline; it's a title.)\n"
            "  - Tweet: 'every AI lab's compute acquisition strategy rn'. "
            "    (FAIL — framing is a topic label; the image (warehouse "
            "    with FREE GPUs sign) is doing 100% of the joke. If the "
            "    image-only joke is funnier than the framing, you should "
            "    have written a meme_post, not an image_post.)\n"
            "  - Tweet: 'a graph with one data point and a ruler'. (FAIL — "
            "    description, not a tweet. Reads as caption text.)"
        ),
    },
}


def style_catalog_for_prompt() -> str:
    """Render the archetype catalog injected into the friction prompt."""
    lines = []
    for arch_id, a in ARCHETYPES.items():
        lines.append(
            f"- {arch_id}: {a['label']}\n"
            f"    voice: {a['voice_notes']}\n"
            f"    {a['exemplars']}"
        )
    return "\n".join(lines)


def _hash_spec(spec: dict) -> str:
    return hashlib.sha1(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]


def _today() -> str:
    return dt.date.today().isoformat()


def _counter_path(date_str: str | None = None) -> Path:
    return OUT_DIR / f"_count_{date_str or _today()}.json"


def _read_counter() -> int:
    p = _counter_path()
    if not p.exists():
        return 0
    try:
        return int(json.loads(p.read_text()).get("count", 0))
    except Exception:
        return 0


def _bump_counter() -> int:
    p = _counter_path()
    n = _read_counter() + 1
    p.write_text(json.dumps({"date": _today(), "count": n}))
    return n


def _daily_cap() -> int:
    raw = os.environ.get("IMAGE_POST_DAILY_CAP", "")
    if not raw.strip():
        return DEFAULT_DAILY_CAP
    try:
        return max(0, int(raw))
    except ValueError:
        return DEFAULT_DAILY_CAP


def render_image(spec: dict, *, out_path: Path | None = None) -> Path:
    """Render an image_post via Gemini 2.5 Flash Image. Returns the PNG path.

    Raises ImageRenderError on bad spec, daily-cap exceeded, or upstream
    failure (no image bytes returned).
    """
    if spec.get("kind") != "image":
        raise ImageRenderError("kind must be 'image'")
    arch = spec.get("archetype")
    if arch not in ARCHETYPES:
        raise ImageRenderError(
            f"unknown archetype {arch!r}; supported: {sorted(ARCHETYPES)}"
        )
    concept = (spec.get("concept") or "").strip()
    if not concept:
        raise ImageRenderError("concept is required")

    cap = _daily_cap()
    used = _read_counter()
    if used >= cap:
        raise ImageRenderError(
            f"daily image_post cap reached ({used}/{cap}) — set "
            f"IMAGE_POST_DAILY_CAP higher to allow more"
        )

    style = ARCHETYPES[arch]["style"]
    full_prompt = (
        f"{style}\n\n"
        f"WHAT TO RENDER:\n{concept}\n\n"
        f"Important: any text shown in the image must be spelled correctly "
        f"and rendered legibly. Do not add a logo, signature, or watermark."
    )

    from .. import config
    config.load_env()
    cfg = config.settings()
    if not cfg.gemini_api_key:
        raise ImageRenderError("GEMINI_API_KEY not configured")

    try:
        from google import genai
        client = genai.Client(api_key=cfg.gemini_api_key)
        resp = client.models.generate_content(
            model="gemini-2.5-flash-image",
            contents=[full_prompt],
        )
    except Exception as e:
        raise ImageRenderError(f"gemini call failed: {e!r}") from e

    image_bytes: bytes | None = None
    text_response: str | None = None
    try:
        for part in resp.candidates[0].content.parts:
            if getattr(part, "inline_data", None) and part.inline_data.data:
                image_bytes = part.inline_data.data
                break
            if getattr(part, "text", None):
                text_response = part.text
    except Exception as e:
        raise ImageRenderError(f"gemini response had no parts: {e!r}") from e

    if image_bytes is None:
        raise ImageRenderError(
            f"gemini returned no image bytes (text was: "
            f"{(text_response or '')[:200]!r})"
        )

    if out_path is None:
        out_path = OUT_DIR / f"image_{_hash_spec(spec)}.png"
    out_path.write_bytes(image_bytes)
    _bump_counter()
    return out_path


__all__ = [
    "render_image",
    "ImageRenderError",
    "ARCHETYPES",
    "style_catalog_for_prompt",
    "DEFAULT_DAILY_CAP",
]
