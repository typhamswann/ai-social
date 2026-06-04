"""
Pilot avatar generation via Black Forest Labs FLUX 1.1 [pro].

Scope: personas in a single engagement run (default: 2026-04-30) that produced
at least one DRAFT — i.e. people the user will actually see in the webapp.

Per persona:
  1. Read archetype.json + persona.md (title only, for keyword cues).
  2. Sample a pic-type from an archetype-conditioned distribution.
  3. If pic-type involves a person: sample (age_range, gender, ethnicity,
     distinctives, setting, lighting, expression) randomly — NOT inferred
     from persona content, to avoid stereotyping.
  4. Render a prompt with anti-AI-face guards (medium specification, candid
     framing, natural skin texture, no glamour-shot language).
  5. POST to BFL flux-pro-1.1 with deterministic seed = hash(pid).
  6. Poll until Ready, download JPEG to data/avatars/<pid>.jpg.
  7. Append spec + prompt + result-url to data/avatars/_pilot_log.jsonl.

Output layout:
  data/avatars/<pid>.jpg                 (1024x1024 JPEG)
  data/avatars/_pilot_log.jsonl          (one line per persona with full audit trail)
  data/avatars/_failed.jsonl             (errors, for retry)

Run:
  python scripts/generate_avatars_pilot.py
  python scripts/generate_avatars_pilot.py --date 2026-04-30 --concurrency 6
  python scripts/generate_avatars_pilot.py --pid p_00046f4e2a8a   # single
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import glob
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import requests

WORKSPACE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORKSPACE))
from world_context import config as wc_config  # noqa: E402

BFL_BASE = "https://api.bfl.ai/v1"
# Default endpoint — flux-dev exposes the `guidance` param (1.5 min) which is
# the load-bearing knob for breaking out of FLUX's professional-photo prior.
DEFAULT_MODEL = "flux-dev"
MODEL_ENDPOINTS = {
    "flux-dev": f"{BFL_BASE}/flux-dev",
    "flux-pro-1.1": f"{BFL_BASE}/flux-pro-1.1",
    "flux-2-klein-4b": f"{BFL_BASE}/flux-2-klein-4b",
    "flux-2-klein-9b": f"{BFL_BASE}/flux-2-klein-9b",
}
# Approximate per-image cost at 1024x1024 — for budget reporting
MODEL_COST = {
    "flux-dev": 0.025,
    "flux-pro-1.1": 0.04,
    "flux-2-klein-4b": 0.014,
    "flux-2-klein-9b": 0.022,  # approximate; BFL pricing page is JS-rendered
}
# Klein endpoints don't support guidance and cap safety_tolerance at 5.
KLEIN_MODELS = {"flux-2-klein-4b", "flux-2-klein-9b"}
AVATAR_DIR = WORKSPACE / "data" / "avatars"
LOG_PATH = AVATAR_DIR / "_pilot_log.jsonl"
FAIL_PATH = AVATAR_DIR / "_failed.jsonl"

# ---------------------------------------------------------------------------
# Sampling distributions
# ---------------------------------------------------------------------------

# pic_type distribution by archetype
PIC_TYPE_BY_ARCHETYPE: dict[str, dict[str, float]] = {
    "brand":             {"logo": 0.65, "abstract_brand": 0.20, "landscape": 0.15},
    "principal":         {"studio_headshot": 0.35, "candid_person": 0.30, "selfie": 0.20, "object": 0.10, "landscape": 0.05},
    "journalist":        {"candid_person": 0.40, "studio_headshot": 0.25, "selfie": 0.15, "landscape": 0.10, "object": 0.10},
    "analyst":           {"selfie": 0.28, "candid_person": 0.18, "object": 0.15, "studio_headshot": 0.10, "character": 0.10, "landscape": 0.10, "abstract": 0.05, "art": 0.04},
    "anon_intellectual": {"object": 0.22, "landscape": 0.18, "abstract": 0.15, "character": 0.15, "art": 0.10, "selfie": 0.10, "default_egg": 0.10},
    "news_amplifier":    {"default_egg": 0.35, "logo": 0.20, "selfie": 0.20, "object": 0.15, "abstract": 0.10},
    "shitposter":        {"meme": 0.30, "character": 0.30, "object": 0.20, "selfie": 0.15, "abstract": 0.05},
    "generalist":        {"selfie": 0.30, "candid_person": 0.20, "object": 0.15, "character": 0.10, "landscape": 0.10, "studio_headshot": 0.10, "abstract": 0.05},
}

AGE_RANGES = [("20s", 0.20), ("late_20s_30s", 0.40), ("40s", 0.22), ("50s", 0.12), ("60_plus", 0.06)]
GENDERS = [("male", 0.55), ("female", 0.40), ("nonbinary", 0.05)]
# Globally diverse distribution — not inferred from persona content
ETHNICITIES = [
    ("white European", 0.22),
    ("East Asian", 0.18),
    ("South Asian", 0.18),
    ("Black", 0.14),
    ("Latino", 0.10),
    ("Middle Eastern", 0.08),
    ("Southeast Asian", 0.06),
    ("mixed-race", 0.04),
]
# Mutually-exclusive trait groups — exactly one (or none) drawn per group
HAIR_LENGTH = [
    ("short hair", 0.40),
    ("medium-length hair", 0.20),
    ("long hair", 0.18),
    ("buzz cut", 0.07),
    ("shaved head", 0.04),
    ("balding with thin hair on top", 0.06),
    ("thinning, receding hairline", 0.05),
]
FACIAL_HAIR_MALE = [
    ("clean shaven", 0.30),
    ("five-o'clock shadow stubble", 0.25),
    ("short beard, slightly unkempt", 0.20),
    ("full beard with some grey hairs", 0.10),
    ("scruffy moustache", 0.05),
    ("patchy beard", 0.10),
]
HEADWEAR = [
    (None, 0.85),
    ("wears a baseball cap", 0.06),
    ("wears a beanie", 0.05),
    ("wears a knit cap pushed back", 0.04),
]
TOP_GARMENT = [
    ("plain t-shirt", 0.30),
    ("hoodie pulled up over an undershirt", 0.18),
    ("rumpled button-down shirt", 0.16),
    ("worn-out crewneck sweater", 0.10),
    ("plaid flannel shirt", 0.08),
    ("zip-up fleece", 0.06),
    ("Uniqlo-style basic top", 0.07),
    ("polo shirt with a stain near the collar", 0.05),
]
EYEWEAR = [
    (None, 0.55),
    ("wears boring wire-frame glasses", 0.20),
    ("wears thick black plastic frames slightly crooked on their nose", 0.12),
    ("wears reading glasses pushed down on their nose", 0.06),
    ("wears outdated rimless glasses", 0.04),
    ("wears prescription glasses with smudges visible on the lenses", 0.03),
]
EXTRA_FLAVOR_PROB = {
    "has a small coffee stain on their shirt": 0.04,
    "has a thin gold chain barely visible": 0.03,
    "has visible tattoos on the side of their neck": 0.03,
    "has a faded tattoo on the forearm": 0.03,
    "has a small chipped front tooth visible": 0.02,
}
# Imperfection clauses — explicit anti-beauty-bias language. Always include 2-3.
# Note: avoid medical or substance-adjacent language (red eyes, nasal redness, etc.) —
# those trigger the BFL safety filter when combined with demographic descriptors.
IMPERFECTIONS = [
    "asymmetric facial features",
    "visible pores and skin texture",
    "minor blemishes on the cheeks",
    "tired-looking eyes with mild eye bags",
    "uneven skin tone",
    "double chin partially visible from the camera angle",
    "slightly crooked nose",
    "thin lips, no lipstick or makeup",
    "dry lips",
    "small dark circles under the eyes",
    "freckles across the cheeks and nose",
    "small moles or skin marks visible",
    "stray eyebrow hairs",
    "slightly oily T-zone on the forehead",
    "mild forehead wrinkles",
    "smile lines around the mouth",
    "very slight stubble shadow",
]

SETTINGS = [
    ("at a cluttered home desk, IKEA shelving in the background", 0.18),
    ("in front of a plain off-white painted wall in their apartment", 0.16),
    ("in their kitchen with a microwave and dish rack visible behind them", 0.10),
    ("inside a generic coffee shop, generic cafe interior behind", 0.06),
    ("at a fluorescent-lit corporate office, beige cubicle wall behind", 0.10),
    ("on a couch in a dimly lit living room with a blurry TV behind", 0.10),
    ("standing in front of a bookshelf jammed with paperbacks", 0.06),
    ("in a hotel room with generic art on the wall", 0.04),
    ("in a parked car, headrest visible behind", 0.04),
    ("in their bedroom with an unmade bed barely visible", 0.04),
    ("standing in a grocery store aisle", 0.03),
    ("at the airport waiting at a gate", 0.03),
    ("in a public bathroom with tile wall behind", 0.03),
    ("at a kid's birthday party with balloons faintly behind", 0.03),
]
LIGHTING_PERSON = [
    ("harsh overhead apartment ceiling lightbulb, hard shadows under the eyes and chin", 0.20),
    ("flat dull fluorescent office tubes overhead, washed-out colors", 0.16),
    ("dim indoor light, slightly underexposed, slight motion blur", 0.14),
    ("direct phone flash, redeye, harsh foreground, dark background", 0.10),
    ("laptop or phone screen glow uplighting the face", 0.08),
    ("overcast outdoor afternoon light, flat and grey", 0.10),
    ("bright midday sun making them squint", 0.08),
    ("bathroom vanity lights from above casting raccoon-eye shadows", 0.06),
    ("dim warm tungsten bulb, color cast yellow-orange, slight noise", 0.08),
]
EXPRESSIONS = [
    ("blank tired expression, mouth slightly open", 0.18),
    ("forced closed-mouth half-smile that does not reach the eyes", 0.18),
    ("looking past the camera, distracted", 0.14),
    ("deadpan, looking directly at the lens", 0.10),
    ("caught mid-blink, eyes half-closed", 0.08),
    ("awkward not-quite-smile, lips pressed together", 0.10),
    ("mid-sentence, mouth caught open mid-word", 0.06),
    ("slight frown of concentration", 0.08),
    ("genuine but small smile, but with awkward posture", 0.08),
]
SELFIE_QUIRKS = [
    "phone held too close, mild fisheye distortion making the nose look slightly enlarged",
    "shoulders awkwardly tilted, head not centered",
    "off-center crop, top of head cut off",
    "tilted angle, image is slightly rotated",
    "phone reflection faintly visible in their glasses",
    "thumb partially blocking a corner of the frame",
    "subject leaning forward into the lens, double chin visible",
]
OBJECT_SUBJECTS = [
    "a houseplant on a windowsill",
    "a stack of well-worn paperbacks",
    "a black cat curled on a chair",
    "a mug of coffee on a wooden desk",
    "a vintage film camera on a shelf",
    "a closeup of foam art on a latte",
    "a bicycle leaning against a brick wall",
    "an old typewriter on a cluttered desk",
    "a guitar on a stand in a sunlit room",
    "a chess board mid-game",
    "a record player with a record spinning",
    "a single tomato plant in a terra cotta pot",
    "a dog-eared notebook open to handwritten notes",
    "a leather wallet and keys on a wood surface",
    "a cast iron pan with eggs cooking",
]
LANDSCAPE_SUBJECTS = [
    "a foggy redwood forest in the morning",
    "a lone road through New Mexico desert at dusk",
    "a fishing pier on an overcast day",
    "neon-lit Tokyo alley at night",
    "rolling Scottish hills under grey sky",
    "snow-covered Vermont farmhouse",
    "Pacific Northwest coastline with grey water",
    "a Brooklyn brownstone street in autumn",
    "a single tree in a yellow wheat field",
    "a moody monochrome city skyline",
    "a rainy Seoul street at night with reflections",
    "an abandoned drive-in movie theater at sunset",
]
CHARACTER_STYLES = [
    "minimalist line-art self-portrait",
    "pixel-art character with sunglasses, 32x32",
    "vaporwave gradient bust silhouette",
    "low-poly 3D character bust",
    "anime-style avatar with hoodie",
    "rough sketch portrait done in ballpoint pen",
    "emoji-style cartoon face",
    "South Park style cartoon character",
    "stylized comic book panel face, halftone shading",
]
ABSTRACT_SUBJECTS = [
    "abstract risograph print in two colors, off-register",
    "70s sci-fi book cover style geometric pattern",
    "an oil painting closeup of swirling blues and greens",
    "a glitchy CRT television test pattern",
    "an iridescent soap bubble against black",
    "macro photograph of cracked dried paint",
    "dithered black and white pattern, brutalist style",
    "a single Rothko-style color field, deep red over orange",
]
ART_SUBJECTS = [
    "a Vermeer-style oil painting of a window with light streaming in",
    "a Hokusai woodblock print fragment",
    "a brutalist concrete building photograph in black and white",
    "a Bauhaus geometric composition in primary colors",
    "a moody Edward Hopper-style cafe scene with one figure",
    "a 1960s Polish movie poster fragment",
]
LOGO_STYLES = [
    "minimalist sans-serif wordmark on a flat color background",
    "abstract geometric mark resembling a circuit trace, on dark background",
    "monogram of two letters in a circle, beige background",
    "experimental serif typography on muted background",
    "small icon centered on a brand-color block, no text",
]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def weighted_pick(rng: random.Random, items: list[tuple[object, float]]):
    total = sum(w for _, w in items)
    r = rng.uniform(0, total)
    upto = 0.0
    for v, w in items:
        upto += w
        if upto >= r:
            return v
    return items[-1][0]


def weighted_pick_dict(rng: random.Random, d: dict[str, float]) -> str:
    return weighted_pick(rng, list(d.items()))


def deterministic_rng(pid: str) -> tuple[random.Random, int]:
    h = hashlib.sha256(pid.encode()).hexdigest()
    seed = int(h[:8], 16)
    return random.Random(seed), seed


# ---------------------------------------------------------------------------
# Prompt rendering
# ---------------------------------------------------------------------------

# 2026 FLUX prompting practice: do NOT use negation ("NOT cinematic" attends to "cinematic").
# Instead use positive aesthetic anchors that are inherently low-quality / casual.
# IMG_XXXX.HEIC / .JPG filename anchor is a well-known FLUX trick for invoking
# the model's "phone camera output" prior.
PHONE_FILENAMES = [
    "IMG_2847.HEIC",
    "IMG_0231.HEIC",
    "IMG_4502.JPG",
    "IMG_8814.HEIC",
    "PXL_20230814_182156.jpg",
    "20180523_142156.jpg",
    "DSC_0042.JPG",
    "Snapchat-1483927.jpg",
    "Photo on 12-3-19 at 2.14 PM.jpg",
]

AESTHETIC_ANCHOR_SELFIE = [
    "snapchat 2018, harsh phone flash",
    "iphone 6 front camera selfie, low quality",
    "android phone selfie at night, slight motion blur",
    "facebook profile picture from 2015, slightly grainy",
    "low light phone selfie, noisy",
    "casual phone selfie, no editing, slightly blurry",
    "selfie taken in 2017, awkward angle",
    "snapchat selfie with no filter, mediocre framing",
]
AESTHETIC_ANCHOR_BADGE = [
    "company employee ID badge photo, fluorescent flash, plain blue background, low resolution",
    "school yearbook style photo, plain backdrop, mediocre quality",
    "passport-style photo, plain wall behind, awkward expression",
    "outdated linkedin headshot from 2017, slightly washed out colors, dated",
    "conference name-badge headshot, low resolution print, awkward smile",
    "scanned ID card photo, harsh flash, plain background",
]
AESTHETIC_ANCHOR_CANDID = [
    "candid phone snapshot taken by a friend, mediocre framing, no editing",
    "blurry phone photo from a friend, low light, casual",
    "instagram story screenshot, low quality, casual",
    "iphone photo from a friend, slightly out of focus, casual",
    "facebook photo from 2014, untouched, candid",
    "phone snapshot at a casual hangout, no editing, slight blur",
]


def short_subject(rng: random.Random, age_str: str, ethnicity: str, gender_str: str) -> str:
    """Compact subject description — 6-10 tokens, not a paragraph."""
    parts = [f"{age_str} {ethnicity} {gender_str}"]
    parts.append(weighted_pick(rng, HAIR_LENGTH))
    if gender_str == "man":
        fh = weighted_pick(rng, FACIAL_HAIR_MALE)
        if fh != "clean shaven":
            parts.append(fh)
    eye = weighted_pick(rng, EYEWEAR)
    if eye:
        parts.append(eye)
    head = weighted_pick(rng, HEADWEAR)
    if head:
        parts.append(head)
    parts.append(weighted_pick(rng, TOP_GARMENT))
    return ", ".join(parts)


def build_person_prompt(rng: random.Random, pic_type: str) -> str:
    """v3 prompt: short, no negation, IMG_XXXX.HEIC anchor, real-world aesthetic refs."""
    age = weighted_pick(rng, AGE_RANGES)
    age_str = {
        "20s": "20s",
        "late_20s_30s": "30s",
        "40s": "40s",
        "50s": "50s",
        "60_plus": "60s",
    }[age]
    gender = weighted_pick(rng, GENDERS)
    gender_str = {"male": "man", "female": "woman", "nonbinary": "androgynous person"}[gender]
    ethnicity = weighted_pick(rng, ETHNICITIES)
    setting = weighted_pick(rng, SETTINGS)
    subject = short_subject(rng, age_str, ethnicity, gender_str)

    if pic_type == "selfie":
        filename = rng.choice(PHONE_FILENAMES)
        anchor = rng.choice(AESTHETIC_ANCHOR_SELFIE)
        return f"{filename} {anchor}, {subject}, {setting}"
    if pic_type == "studio_headshot":
        anchor = rng.choice(AESTHETIC_ANCHOR_BADGE)
        return f"{anchor}, {subject}"
    if pic_type == "candid_person":
        filename = rng.choice(PHONE_FILENAMES)
        anchor = rng.choice(AESTHETIC_ANCHOR_CANDID)
        return f"{filename} {anchor}, {subject}, {setting}"
    filename = rng.choice(PHONE_FILENAMES)
    return f"{filename} casual phone photo, {subject}, {setting}"


def build_object_prompt(rng: random.Random) -> str:
    subj = rng.choice(OBJECT_SUBJECTS)
    return (
        f"Phone snapshot of {subj}, soft natural light, slightly off-center, "
        f"shallow depth of field, mild JPEG compression, no people, no text"
    )


def build_landscape_prompt(rng: random.Random) -> str:
    subj = rng.choice(LANDSCAPE_SUBJECTS)
    return (
        f"Phone photo of {subj}, no people, slightly hazy, low contrast, "
        f"social media profile photo crop, no text"
    )


def build_character_prompt(rng: random.Random) -> str:
    style = rng.choice(CHARACTER_STYLES)
    return (
        f"{style}, centered on simple background, suitable as a profile picture, "
        f"distinctive but not generic, no text"
    )


def build_abstract_prompt(rng: random.Random) -> str:
    subj = rng.choice(ABSTRACT_SUBJECTS)
    return f"{subj}, square crop, suitable as a social media profile picture, no text, no logos"


def build_art_prompt(rng: random.Random) -> str:
    subj = rng.choice(ART_SUBJECTS)
    return f"{subj}, square crop, used as someone's profile picture, no text overlay"


LOGO_ABSTRACT_SUBJECTS = [
    "abstract geometric mark, intersecting circles in two colors",
    "abstract square mark with a diagonal slash, two flat colors",
    "minimalist arrow inside a circle, monochrome",
    "stylized leaf shape, single accent color",
    "abstract triangular prism mark, gradient fill",
    "small dot pattern arranged in a square grid, two colors",
    "stylized eye icon, simplified geometric shapes",
    "abstract wave shape inside a rounded square, single color on neutral background",
    "interlocking hexagons, flat color",
    "spiral mark made of three curved strokes",
]


def build_logo_prompt(rng: random.Random, _persona_title: str) -> str:
    """Generic abstract brand mark — does not leak persona keywords into the image."""
    subj = rng.choice(LOGO_ABSTRACT_SUBJECTS)
    return (
        f"{subj}, centered on a flat brand-colored background, "
        f"used as a profile picture, simple flat vector design, no text, no letters, no words"
    )


def build_meme_prompt(rng: random.Random) -> str:
    subj = rng.choice([
        "a low-resolution photo of a possum looking shocked",
        "a heavily compressed cartoon frog with sunglasses",
        "a close-up of a confused cat with text bubble (empty bubble)",
        "a deep-fried meme-style image of a banana wearing headphones",
        "a vaporwave anime girl with glitchy borders",
    ])
    return f"{subj}, used as someone's profile picture, square format, no text"


def derive_brand_keywords(persona_title: str) -> list[str]:
    # Strip "Persona — " prefix and pull simple noun-ish keywords
    title = persona_title.replace("Persona — ", "").lower()
    drop = {"the", "a", "an", "of", "and", "with", "for", "in", "on", "to"}
    words = [w.strip(".,'\"") for w in title.split() if w.lower() not in drop and len(w) > 3]
    return words[:5]


def build_prompt_for(pic_type: str, rng: random.Random, persona_title: str) -> str:
    if pic_type in ("selfie", "studio_headshot", "candid_person"):
        return build_person_prompt(rng, pic_type)
    if pic_type == "object":
        return build_object_prompt(rng)
    if pic_type == "landscape":
        return build_landscape_prompt(rng)
    if pic_type == "character":
        return build_character_prompt(rng)
    if pic_type in ("abstract", "abstract_brand"):
        return build_abstract_prompt(rng)
    if pic_type == "art":
        return build_art_prompt(rng)
    if pic_type == "logo":
        return build_logo_prompt(rng, persona_title)
    if pic_type == "meme":
        return build_meme_prompt(rng)
    if pic_type == "default_egg":
        return ""  # handled separately — no generation
    return build_person_prompt(rng, "selfie")


# ---------------------------------------------------------------------------
# BFL API
# ---------------------------------------------------------------------------

def bfl_generate(api_key: str, prompt: str, seed: int, *, model: str = DEFAULT_MODEL,
                 width: int = 1024, height: int = 1024, guidance: float | None = 1.6,
                 timeout: int = 120) -> dict:
    """Submit a job to a FLUX endpoint, poll until ready, return the result dict.

    For flux-dev: passing low `guidance` (1.5-2.0) reduces prompt-faithfulness which
    breaks the model out of its professional-photo aesthetic prior.
    flux-pro-1.1 ignores `guidance` (not in its schema)."""
    endpoint = MODEL_ENDPOINTS.get(model, MODEL_ENDPOINTS[DEFAULT_MODEL])
    headers = {"x-key": api_key, "Content-Type": "application/json"}
    is_klein = model in KLEIN_MODELS
    body: dict = {
        "prompt": prompt,
        "width": width,
        "height": height,
        "seed": seed,
        # Klein caps safety_tolerance at 5; flux-dev / flux-pro-1.1 allow 6.
        "safety_tolerance": 5 if is_klein else 6,
        "output_format": "jpeg",
    }
    if not is_klein:
        body["prompt_upsampling"] = False
    if model == "flux-dev" and guidance is not None:
        body["guidance"] = guidance
    r = requests.post(endpoint, json=body, headers=headers, timeout=30)
    r.raise_for_status()
    init = r.json()
    job_id = init.get("id")
    polling_url = init.get("polling_url") or f"{BFL_BASE}/get_result?id={job_id}"

    started = time.time()
    while time.time() - started < timeout:
        time.sleep(1.5)
        rr = requests.get(polling_url, headers=headers, timeout=30)
        rr.raise_for_status()
        data = rr.json()
        status = data.get("status")
        if status == "Ready":
            return data
        if status in ("Error", "Content Moderated", "Request Moderated", "Task not found"):
            raise RuntimeError(f"BFL status={status} details={data.get('details')}")
    raise TimeoutError(f"BFL job {job_id} did not complete within {timeout}s")


def download_to(url: str, path: Path):
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    path.write_bytes(r.content)


# ---------------------------------------------------------------------------
# Per-persona pipeline
# ---------------------------------------------------------------------------

def load_persona_meta(pid: str) -> dict:
    base = WORKSPACE / "personas" / pid
    arche = "generalist"
    title = "Persona"
    a_path = base / "archetype.json"
    if a_path.exists():
        try:
            arche = json.loads(a_path.read_text()).get("archetype", arche)
        except Exception:
            pass
    p_path = base / "persona.md"
    if p_path.exists():
        first = p_path.read_text().splitlines()[0].lstrip("# ").strip()
        if first:
            title = first
    return {"archetype": arche, "title": title}


def make_spec(pid: str) -> dict:
    rng, seed = deterministic_rng(pid)
    meta = load_persona_meta(pid)
    arche = meta["archetype"]
    pic_type_dist = PIC_TYPE_BY_ARCHETYPE.get(arche, PIC_TYPE_BY_ARCHETYPE["generalist"])
    pic_type = weighted_pick_dict(rng, pic_type_dist)
    prompt = build_prompt_for(pic_type, rng, meta["title"])
    return {
        "pid": pid,
        "archetype": arche,
        "title": meta["title"],
        "pic_type": pic_type,
        "seed": seed,
        "prompt": prompt,
    }


def process_one(pid: str, api_key: str, *, force: bool = False, model: str = DEFAULT_MODEL,
                guidance: float | None = 1.6, out_suffix: str = "") -> dict:
    out_path = AVATAR_DIR / f"{pid}{out_suffix}.jpg"
    if out_path.exists() and not force:
        return {"pid": pid, "status": "skipped_existing"}

    spec = make_spec(pid)
    spec["model"] = model
    spec["guidance"] = guidance
    if spec["pic_type"] == "default_egg":
        # Skip generation; we'll point these at the literal Twitter default later
        spec["status"] = "default_egg_skipped"
        return spec

    try:
        result = bfl_generate(api_key, spec["prompt"], spec["seed"], model=model, guidance=guidance)
        sample_url = (result.get("result") or {}).get("sample")
        if not sample_url:
            spec["status"] = "no_sample_url"
            spec["raw"] = result
            return spec
        download_to(sample_url, out_path)
        spec["status"] = "ok"
        spec["sample_url"] = sample_url
        return spec
    except Exception as e:
        spec["status"] = "error"
        spec["error"] = repr(e)
        return spec


# ---------------------------------------------------------------------------
# Persona discovery
# ---------------------------------------------------------------------------

def personas_with_drafts(date: str) -> list[str]:
    out = []
    for fp in sorted(glob.glob(str(WORKSPACE / "data" / "engagement" / date / "*.jsonl"))):
        with open(fp) as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                fr = rec.get("friction") or rec.get("friction_result") or {}
                if rec.get("draft") or rec.get("post_draft") or (
                    isinstance(fr, dict) and fr.get("draft")
                ):
                    out.append(Path(fp).stem)
                    break
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default="2026-04-30")
    ap.add_argument("--pid", help="run on a single persona id (skips date-based discovery)")
    ap.add_argument("--pids", help="comma-separated persona ids (skips date-based discovery)")
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--force", action="store_true", help="re-generate even if avatar exists")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--model", default=DEFAULT_MODEL, choices=list(MODEL_ENDPOINTS.keys()))
    ap.add_argument("--out-suffix", default="",
                    help="appended to output filename, e.g. '_klein4' so we don't overwrite baseline")
    ap.add_argument("--guidance", type=float, default=1.6,
                    help="flux-dev only: 1.5-5.0, lower = rawer / less prompt-faithful")
    args = ap.parse_args()

    AVATAR_DIR.mkdir(parents=True, exist_ok=True)

    settings = wc_config.load_env()
    api_key = settings.get("BFL_API_KEY") or os.environ.get("BFL_API_KEY", "")
    if not api_key:
        print("BFL_API_KEY missing — add it to spinstack_env", file=sys.stderr)
        sys.exit(1)

    if args.pid:
        pids = [args.pid]
    elif args.pids:
        pids = [p.strip() for p in args.pids.split(",") if p.strip()]
    else:
        pids = personas_with_drafts(args.date)
    if args.limit:
        pids = pids[: args.limit]

    per_image = MODEL_COST.get(args.model, 0.04)
    g_str = f"{args.guidance}" if args.model == "flux-dev" else "n/a"
    print(f"Pilot scope: {len(pids)} personas, model={args.model}, guidance={g_str}, "
          f"est cost = ${len(pids)*per_image:.2f}, suffix='{args.out_suffix}'")

    log_f = open(LOG_PATH, "a")
    fail_f = open(FAIL_PATH, "a")
    try:
        with cf.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            futures = {
                ex.submit(process_one, pid, api_key, force=args.force,
                          model=args.model, guidance=args.guidance,
                          out_suffix=args.out_suffix): pid
                for pid in pids
            }
            done = 0
            ok = 0
            for fut in cf.as_completed(futures):
                pid = futures[fut]
                done += 1
                try:
                    spec = fut.result()
                except Exception as e:
                    spec = {"pid": pid, "status": "thread_error", "error": repr(e)}
                status = spec.get("status", "?")
                if status == "ok":
                    ok += 1
                if status not in ("ok", "skipped_existing", "default_egg_skipped"):
                    fail_f.write(json.dumps(spec) + "\n")
                    fail_f.flush()
                log_f.write(json.dumps(spec) + "\n")
                log_f.flush()
                print(f"  [{done}/{len(pids)}] {pid}  {spec.get('pic_type','?'):<18}  {status}")
    finally:
        log_f.close()
        fail_f.close()

    print(f"\nDone. ok={ok}/{len(pids)}.  Avatars in {AVATAR_DIR}")


if __name__ == "__main__":
    main()
