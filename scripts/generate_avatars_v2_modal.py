"""v2 avatar pipeline — routes pic_type by both content_archetype AND
name_style so the avatar matches the persona's chosen identity (e.g.
a 'three_plus_words' brand name doesn't get a portrait; a
'firstname_lastname' real-name doesn't get a logo).

Two Modal classes:
  FluxDevAmateur — Amateur Photography LoRA at 0.8, 28 steps, CFG 2.5.
                   Used for ALL portrait/photo categories. Produces
                   real-looking curated headshots (the round-4 finding).
  FluxDevHyper8  — Hyper-FLUX 8-step LoRA, 8 steps, CFG 3.5. Used for
                   logos, anime, abstract, illustration — categories
                   that don't need photoreal skin texture.

Routing:
  name_style → base pic_type distribution
  content_archetype → small weight modifier on top

Both classes run in parallel via starmap (max_containers=4 each).
"""
from __future__ import annotations

import modal


app = modal.App("ai-social-avatar-v2-serve")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install(
        "torch==2.5.1",
        "diffusers==0.32.2",
        "transformers==4.47.1",
        "accelerate==1.2.1",
        "safetensors==0.5.2",
        "peft==0.13.2",
        "sentencepiece==0.2.0",
        "protobuf==5.28.2",
        "huggingface_hub==0.26.5",
    )
)

MODEL_VOLUME = modal.Volume.from_name("avatar-models-cache", create_if_missing=True)


# ---------------------------------------------------------------------------
# Modal classes
# ---------------------------------------------------------------------------

@app.cls(
    gpu="H100",
    image=image,
    volumes={"/cache": MODEL_VOLUME},
    secrets=[modal.Secret.from_name("hf-token")],
    scaledown_window=600,
    timeout=1800,
    max_containers=4,
)
class FluxDevAmateur:
    """28-step + Amateur Photography LoRA. For portraits / photo categories."""

    @modal.enter()
    def load(self):
        import os, time
        os.environ["HF_HOME"] = "/cache/hf_v2"
        os.environ["HUGGINGFACE_HUB_CACHE"] = "/cache/hf_v2"
        import torch
        from diffusers import FluxPipeline
        t0 = time.time()
        self.pipe = FluxPipeline.from_pretrained(
            "black-forest-labs/FLUX.1-dev",
            torch_dtype=torch.bfloat16,
            cache_dir="/cache/hf_v2",
        ).to("cuda")
        self.pipe.load_lora_weights(
            "ujouy/Amateur_Photography_FluxDev",
            weight_name="amateurphoto-v6-forcu.safetensors",
        )
        self.pipe.fuse_lora(lora_scale=0.8)
        MODEL_VOLUME.commit()
        print(f"[amateur] ready in {time.time()-t0:.1f}s", flush=True)

    @modal.method()
    def generate(self, prompt: str, seed: int, pid: str,
                 width: int = 1024, height: int = 1024) -> dict:
        import io
        import torch
        generator = torch.Generator("cuda").manual_seed(seed)
        out = self.pipe(
            prompt=prompt, num_inference_steps=28, guidance_scale=2.5,
            height=height, width=width, generator=generator,
            max_sequence_length=512,
        ).images[0]
        buf = io.BytesIO(); out.save(buf, format="JPEG", quality=90)
        return {"pid": pid, "jpeg": buf.getvalue()}


@app.cls(
    gpu="H100",
    image=image,
    volumes={"/cache": MODEL_VOLUME},
    secrets=[modal.Secret.from_name("hf-token")],
    scaledown_window=600,
    timeout=1800,
    max_containers=4,
)
class FluxDevHyper8:
    """8-step Hyper-FLUX. For logos / anime / abstract / illustration."""

    @modal.enter()
    def load(self):
        import os, time
        os.environ["HF_HOME"] = "/cache/hf_v2"
        os.environ["HUGGINGFACE_HUB_CACHE"] = "/cache/hf_v2"
        import torch
        from diffusers import FluxPipeline
        t0 = time.time()
        self.pipe = FluxPipeline.from_pretrained(
            "black-forest-labs/FLUX.1-dev",
            torch_dtype=torch.bfloat16,
            cache_dir="/cache/hf_v2",
        ).to("cuda")
        self.pipe.load_lora_weights(
            "ByteDance/Hyper-SD",
            weight_name="Hyper-FLUX.1-dev-8steps-lora.safetensors",
        )
        self.pipe.fuse_lora(lora_scale=0.125)
        MODEL_VOLUME.commit()
        print(f"[hyper] ready in {time.time()-t0:.1f}s", flush=True)

    @modal.method()
    def generate(self, prompt: str, seed: int, pid: str,
                 width: int = 1024, height: int = 1024) -> dict:
        import io
        import torch
        generator = torch.Generator("cuda").manual_seed(seed)
        out = self.pipe(
            prompt=prompt, num_inference_steps=8, guidance_scale=3.5,
            height=height, width=width, generator=generator,
            max_sequence_length=512,
        ).images[0]
        buf = io.BytesIO(); out.save(buf, format="JPEG", quality=90)
        return {"pid": pid, "jpeg": buf.getvalue()}


# ---------------------------------------------------------------------------
# Local-side: prompt builders + routing
# ---------------------------------------------------------------------------

# Pic types and which cls they use.
PORTRAIT_TYPES = {
    "studio_smile", "bw_intense", "bookshelf_intellectual",
    "outdoor_natural", "selfie_with_object", "mirror_selfie",
    "group_photo",
}
NONPORTRAIT_TYPES = {
    "simple_flat_logo", "abstract_mark", "anime_pfp",
    "stylized_dark", "cartoon_screencap", "object_or_landscape",
    "pet", "pixel_art", "classical_painting",
}

# Base pic_type distribution by name_style. This is the primary signal:
# real-name styles → portraits; brand-y / anon styles → logos / abstract.
NAME_STYLE_DIST: dict[str, dict[str, float]] = {
    "firstname_lastname": {
        "studio_smile": 0.20, "bookshelf_intellectual": 0.18,
        "outdoor_natural": 0.15, "bw_intense": 0.10,
        "selfie_with_object": 0.12, "group_photo": 0.05,
        "mirror_selfie": 0.03, "default_egg": 0.05,
        "object_or_landscape": 0.05, "stylized_dark": 0.04,
        "abstract_mark": 0.03,
    },
    "firstname_only": {
        "studio_smile": 0.15, "bookshelf_intellectual": 0.13,
        "outdoor_natural": 0.15, "bw_intense": 0.08,
        "selfie_with_object": 0.12, "mirror_selfie": 0.05,
        "stylized_dark": 0.08, "anime_pfp": 0.07,
        "abstract_mark": 0.05, "object_or_landscape": 0.05,
        "default_egg": 0.07,
    },
    "name_with_role_suffix": {
        # "Jordan | founder stories" — real person with affiliation.
        "studio_smile": 0.22, "bookshelf_intellectual": 0.20,
        "outdoor_natural": 0.15, "selfie_with_object": 0.13,
        "bw_intense": 0.08, "group_photo": 0.05,
        "object_or_landscape": 0.05, "simple_flat_logo": 0.05,
        "default_egg": 0.07,
    },
    "with_parenthetical": {
        # "Alex Chen (e/acc)" — real name + parenthetical signal.
        "studio_smile": 0.18, "bookshelf_intellectual": 0.18,
        "outdoor_natural": 0.13, "bw_intense": 0.10,
        "selfie_with_object": 0.10, "mirror_selfie": 0.05,
        "stylized_dark": 0.08, "abstract_mark": 0.05,
        "anime_pfp": 0.05, "object_or_landscape": 0.03,
        "default_egg": 0.05,
    },
    "with_emoji": {
        # "Mira ✨" — casual, brand-y, video-publisher-y.
        "selfie_with_object": 0.18, "outdoor_natural": 0.15,
        "studio_smile": 0.10, "anime_pfp": 0.13,
        "abstract_mark": 0.08, "stylized_dark": 0.06,
        "bookshelf_intellectual": 0.08, "mirror_selfie": 0.05,
        "simple_flat_logo": 0.05, "default_egg": 0.07,
        "object_or_landscape": 0.05,
    },
    "single_word_title": {
        # "Plausible", "Compass" — could be brand or person.
        "simple_flat_logo": 0.18, "abstract_mark": 0.15,
        "stylized_dark": 0.12, "anime_pfp": 0.10,
        "studio_smile": 0.08, "bw_intense": 0.06,
        "outdoor_natural": 0.05, "selfie_with_object": 0.05,
        "object_or_landscape": 0.08, "pet": 0.03,
        "cartoon_screencap": 0.03, "classical_painting": 0.02,
        "default_egg": 0.05,
    },
    "lowercase_one_word": {
        # "vitus", "noor" — anon-intellectual vibe.
        "anime_pfp": 0.20, "stylized_dark": 0.15,
        "abstract_mark": 0.12, "classical_painting": 0.08,
        "cartoon_screencap": 0.05, "simple_flat_logo": 0.05,
        "object_or_landscape": 0.10, "pet": 0.05,
        "pixel_art": 0.05, "studio_smile": 0.03,
        "bookshelf_intellectual": 0.05, "default_egg": 0.07,
    },
    "with_digit": {
        # "mira97", "alex42" — often shitposter-y.
        "anime_pfp": 0.20, "stylized_dark": 0.13,
        "abstract_mark": 0.10, "selfie_with_object": 0.10,
        "mirror_selfie": 0.08, "cartoon_screencap": 0.05,
        "pixel_art": 0.05, "object_or_landscape": 0.05,
        "studio_smile": 0.05, "outdoor_natural": 0.07,
        "default_egg": 0.12,
    },
    "three_plus_words": {
        # "agent ops daily", "Real Time Eric" — almost always brand.
        "simple_flat_logo": 0.45, "abstract_mark": 0.20,
        "object_or_landscape": 0.10, "stylized_dark": 0.05,
        "cartoon_screencap": 0.05, "classical_painting": 0.05,
        "default_egg": 0.10,
    },
}


def dict_pick(rng, items: dict):
    total = sum(items.values())
    r = rng.uniform(0, total)
    upto = 0.0
    for k, w in items.items():
        upto += w
        if upto >= r:
            return k
    return list(items.keys())[-1]


# Light content_archetype modifier — bumps a few pic_types for clarity.
# Most signal already comes from name_style; this just nudges.

def apply_archetype_modifier(dist: dict, content_archetype: str) -> dict:
    out = dict(dist)
    bump = {  # multipliers on specific pic_types for specific archetypes
        "chart_publisher":    {"studio_smile": 1.5, "bookshelf_intellectual": 1.5},
        "terse_announcer":    {"studio_smile": 1.5, "bw_intense": 1.5},
        "meme_or_photo":      {"anime_pfp": 1.4, "stylized_dark": 1.3,
                               "pixel_art": 1.3, "cartoon_screencap": 1.3},
        "video_publisher":    {"selfie_with_object": 1.3, "outdoor_natural": 1.3},
        "essay_writer":       {"bookshelf_intellectual": 1.3, "bw_intense": 1.3},
        "article_curator":    {"studio_smile": 1.2, "bookshelf_intellectual": 1.3},
        "rt_curator":         {"simple_flat_logo": 1.3, "default_egg": 1.5},
    }
    for k, m in bump.get(content_archetype, {}).items():
        if k in out:
            out[k] = out[k] * m
    return out


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

# Demographics — sampled uniformly, NOT inferred from persona.
AGE_RANGES   = [("20s", 0.18), ("30s", 0.40), ("40s", 0.25), ("50s", 0.13), ("60+", 0.04)]
GENDERS      = [("man", 0.50), ("woman", 0.45), ("nonbinary person", 0.05)]
ETHNICITIES  = [
    ("white European", 0.22), ("East Asian", 0.18), ("South Asian", 0.16),
    ("Black", 0.14), ("Latino", 0.12), ("Middle Eastern", 0.08),
    ("Southeast Asian", 0.06), ("mixed-race", 0.04),
]
HAIR         = [
    ("short hair", 0.38), ("medium-length hair", 0.20),
    ("long hair", 0.18), ("buzz cut", 0.06),
    ("shaved head", 0.05), ("balding with thinning hair", 0.08),
    ("curly hair", 0.05),
]
EYEWEAR_PROB = 0.35

OBJECTS = [
    "a coffee mug", "a paperback book", "a small potted plant",
    "their dog", "a half-eaten croissant", "a vintage camera",
    "a guitar", "a small LEGO build", "a glass of wine",
    "a model rocket toy",
]
PETS = [
    "a tabby cat lounging in a sunbeam on a wooden floor",
    "a golden retriever with its tongue out, sitting on a rug",
    "a small fluffy dog peeking from under a couch cushion",
    "a black cat sleeping on a stack of paperback books",
    "an old grey-muzzled mutt sitting on a sunny porch",
]
OBJECTS_OR_LANDSCAPES = [
    "a mug of coffee on a wooden desk next to an open notebook, soft daylight, no people",
    "a quiet city street at dusk, neon sign reflected on wet pavement, no people in frame",
    "a single bookshelf packed with worn paperbacks, warm lamp light, no people",
    "a foggy coastline at dawn, no people, 35mm film aesthetic",
    "an old CRT terminal glowing green in a dark room, no people",
    "a vintage typewriter on a desk next to an empty teacup, soft morning light, no people",
]
ABSTRACT_MARKS = [
    "single bold white abstract organic shape on a solid bright blue background, no text, fills the square, vector graphic",
    "three colored circles on flat black background, yellow red and blue, synthwave horizon stripes inside each, no text, square",
    "single oversized green checkmark on a cream background, paper texture, off-center, no text",
    "minimalist flat vector spiral on a pastel pink background, centered, no text, square",
    "single black triangle on a flat orange field, sharp edges, Bauhaus poster style, square",
]
ANIME_PFPS = [
    "anime-style portrait of a hooded figure with glowing slit eyes, dark purple background, cel-shaded, looks like a cropped manga panel, square crop, low-res like reuploaded twice",
    "anime-style portrait of a girl with long dark hair and bangs, neutral expression, pastel pink background, soft cel shading, head and shoulders, fan-art style, JPEG compression",
    "cel-shaded anime portrait of a stoic young man with white hair and a black turtleneck, deep teal background, dramatic side shadow, fan-art crop, square",
    "soft anime portrait of a smiling girl in a school uniform, cherry-blossom pink background, simple cel shading, head and shoulders, 2010s slice-of-life anime screencap",
]
STYLIZED_DARK = [
    "moody stylized digital painting of a stern middle-aged man with grey hair, dramatic side lighting, very dark background, teal and red color grading, looks like a spy thriller promo poster cropped to an avatar",
    "stylized dark portrait of a woman with sharp cheekbones and short black hair, looking off-camera, red-and-cyan rim lighting, video-game character vibe, painterly",
    "high-contrast B&W portrait of an older man in a trench coat, dramatic shadow across half the face, noir film still style, grainy",
]
CARTOON_SCREENCAPS = [
    "cropped frame from a 1990s educational cartoon, cheerful child character with brown skin smiling, flat cel-shaded colors, plain blue background, looks like a fan screencap, slight JPEG compression",
    "cropped frame from a 2000s animated sitcom, a smug-looking cartoon adult, flat colors, slightly low-res, used as a profile pic",
    "screencap from a 1980s anime, dark-haired teenager looking serious, retro cel-shading, vhs grain",
]
PIXEL_ART = [
    "isometric pixel-art illustration of a cluttered desk with retro computers and synth keyboards, vibrant colors, looks like a 2010s indie game asset",
    "pixel-art portrait of a generic 8-bit hero, square crop, classic NES color palette",
    "pixel-art landscape of a small town at dusk, glowing windows, looks like a screenshot from a JRPG",
]
CLASSICAL_PAINTINGS = [
    "oil painting in the style of John Singer Sargent, head and shoulders portrait of a 17th-century European nobleman holding a crown, painterly, dramatic side lighting, museum-quality, square crop",
    "Renaissance oil painting of a saint with a halo, head and shoulders, dark background, looks like a cropped detail from a larger work, square",
    "neoclassical oil portrait of a stern Roman senator, head and shoulders, marble bust quality, painterly",
]
SIMPLE_FLAT_LOGOS = [
    "single bold white flame icon on a solid bright blue background, app icon style, no text, square, vector",
    "single white sans-serif letter on a flat saturated color background, app icon, no other elements, square",
    "minimalist wordmark in a serif font, single word in cream on dark navy background, looks like a media-startup logo, square",
    "bold black-and-white silhouette of a bull and bear facing each other on a pale blue background, with small caps text below, looks like a finance Twitter brand mark, square",
    "circular badge with a stylized shield in the center, blue and yellow colors, small all-caps text around the border, looks like an investigations org logo, square",
]


def weighted_pick(rng, items):
    total = sum(w for _, w in items)
    r = rng.uniform(0, total)
    upto = 0.0
    for v, w in items:
        upto += w
        if upto >= r:
            return v
    return items[-1][0]


def sample_person(rng) -> str:
    age = weighted_pick(rng, AGE_RANGES)
    gender = weighted_pick(rng, GENDERS)
    ethnicity = weighted_pick(rng, ETHNICITIES)
    hair = weighted_pick(rng, HAIR)
    glasses = "wearing wire-frame glasses" if rng.random() < EYEWEAR_PROB else ""
    return (f"a {ethnicity} {gender} in their {age}, {hair}"
            + (f", {glasses}" if glasses else ""))


def build_avatar_prompt(rng, pic_type: str) -> str:
    # Non-portrait categories (Hyper8 path)
    if pic_type == "abstract_mark":     return rng.choice(ABSTRACT_MARKS)
    if pic_type == "anime_pfp":         return rng.choice(ANIME_PFPS)
    if pic_type == "stylized_dark":     return rng.choice(STYLIZED_DARK)
    if pic_type == "cartoon_screencap": return rng.choice(CARTOON_SCREENCAPS)
    if pic_type == "pixel_art":         return rng.choice(PIXEL_ART)
    if pic_type == "classical_painting":return rng.choice(CLASSICAL_PAINTINGS)
    if pic_type == "simple_flat_logo":  return rng.choice(SIMPLE_FLAT_LOGOS)
    if pic_type == "object_or_landscape": return rng.choice(OBJECTS_OR_LANDSCAPES)
    if pic_type == "pet":               return rng.choice(PETS)
    if pic_type == "default_egg":       return ""

    # Portrait categories (Amateur LoRA path) — sample demographics
    person = sample_person(rng)
    flickr = "photorealistic, on flickr in 2009, 2007 blog"

    if pic_type == "studio_smile":
        return (f"Amateur photography of {person}, studio headshot, head "
                f"and shoulders fill the frame, looking directly at camera, "
                f"warm slight smile, plain dark grey backdrop, soft studio "
                f"lighting from one side, {flickr}, used as a professional "
                f"headshot, square crop")
    if pic_type == "bw_intense":
        return (f"Amateur photography of {person}, high-contrast black and "
                f"white headshot, head and shoulders, looking directly at "
                f"camera, dramatic side lighting, neutral expression, plain "
                f"dark background, {flickr}, looks like a Wired magazine "
                f"portrait, square crop")
    if pic_type == "bookshelf_intellectual":
        return (f"Amateur photography of {person}, casual headshot in front "
                f"of a wooden bookshelf, head and shoulders, slight smile, "
                f"looking at camera, soft window light from the left, "
                f"{flickr}, looks like an author photo from a book jacket, "
                f"square crop")
    if pic_type == "outdoor_natural":
        return (f"Amateur photography of {person}, outdoor casual headshot, "
                f"head and shoulders fill the frame, smiling at camera, "
                f"soft afternoon daylight, blurred trees and buildings "
                f"behind, {flickr}, looks like a vacation photo cropped to "
                f"a profile picture, square format")
    if pic_type == "selfie_with_object":
        obj = rng.choice(OBJECTS)
        return (f"Amateur photography of {person}, holding {obj} near their "
                f"shoulder, casual indoor lighting, slight smile, head and "
                f"shoulders, plain wall behind, {flickr}, looks like a "
                f"casual photo uploaded as a profile picture, square crop")
    if pic_type == "mirror_selfie":
        return (f"mirror selfie of {person} holding an iPhone in front of "
                f"their face, plain bathroom tile wall behind, one arm cut "
                f"off by frame, fluorescent overhead light, casual outfit, "
                f"photorealistic, square crop")
    if pic_type == "group_photo":
        person2 = sample_person(rng)
        return (f"Amateur photography of {person} and {person2}, friends "
                f"smiling at the camera, candid party photo, indoor "
                f"lighting, conference lanyards visible, blurred crowd "
                f"behind, {flickr}, looks like an event photo cropped to a "
                f"profile picture, square format")

    # Fallback
    return f"Amateur photography of {person}, plain background, {flickr}, square crop"


# ---------------------------------------------------------------------------
# Local entrypoint
# ---------------------------------------------------------------------------

@app.local_entrypoint()
def main(limit: int = 0, force: bool = False, only_pids: str = ""):
    """Materialize avatars for personas_twitter/.

    --limit N        only do first N (smoke test)
    --force          overwrite existing .jpg
    --only-pids a,b,c   only process these pids (comma-separated)
    """
    import hashlib
    import json
    import random
    import sys
    import time
    from pathlib import Path

    WORKSPACE = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(WORKSPACE))
    from scripts.generate_profile_training_data import (
        PERSONAS_TWITTER_DIR, load_persona_context,
    )

    avatar_dir = WORKSPACE / "data" / "avatars"
    avatar_dir.mkdir(parents=True, exist_ok=True)
    log_path = avatar_dir / "_v2_log.jsonl"

    if only_pids:
        pids = [p.strip() for p in only_pids.split(",") if p.strip()]
    else:
        pids = sorted([p.name for p in PERSONAS_TWITTER_DIR.iterdir()
                       if p.is_dir() and (p / "persona.md").exists()])
        if not force:
            pids = [p for p in pids if not (avatar_dir / f"{p}.jpg").exists()]
        if limit:
            pids = pids[:limit]

    print(f"[avatar-v2] {len(pids)} personas to render", flush=True)
    if not pids:
        print("[avatar-v2] nothing to do.", flush=True)
        return

    # Build prompts locally, split by which cls they need.
    portrait_args: list[tuple] = []
    portrait_meta: dict[str, dict] = {}
    hyper_args: list[tuple] = []
    hyper_meta: dict[str, dict] = {}
    n_skip = 0

    with log_path.open("a") as logf:
        for pid in pids:
            pdir = PERSONAS_TWITTER_DIR / pid
            ctx = load_persona_context(pid)
            if ctx is None:
                n_skip += 1
                continue
            # Pull name_style from profile.json (the persona's chosen identity)
            name_style = "firstname_lastname"  # safe default
            content_archetype = ctx.get("content_archetype", "mixed")
            profile_path = pdir / "profile.json"
            if profile_path.exists():
                try:
                    profile = json.loads(profile_path.read_text())
                    name_style = (profile.get("_directives") or {}).get(
                        "name_style", name_style)
                except Exception:
                    pass

            # Pic-type distribution: name_style base + archetype modifier
            base_dist = NAME_STYLE_DIST.get(
                name_style, NAME_STYLE_DIST["firstname_lastname"])
            dist = apply_archetype_modifier(base_dist, content_archetype)

            seed_int = int(hashlib.sha256(
                (pid + "_avatar_v2").encode()).hexdigest()[:8], 16)
            rng = random.Random(seed_int)
            pic_type = dict_pick(rng, dist)
            prompt = build_avatar_prompt(rng, pic_type)

            if pic_type == "default_egg" or not prompt:
                logf.write(json.dumps({
                    "pid": pid, "name_style": name_style,
                    "content_archetype": content_archetype,
                    "pic_type": "default_egg_skipped", "seed": seed_int,
                }) + "\n")
                n_skip += 1
                continue

            meta = {
                "name_style": name_style,
                "content_archetype": content_archetype,
                "pic_type": pic_type, "prompt": prompt, "seed": seed_int,
            }
            if pic_type in PORTRAIT_TYPES:
                portrait_args.append((prompt, seed_int, pid, 1024, 1024))
                portrait_meta[pid] = meta
            else:
                hyper_args.append((prompt, seed_int, pid, 1024, 1024))
                hyper_meta[pid] = meta
        logf.flush()

    print(f"[avatar-v2] routing: {len(portrait_args)} portrait (Amateur LoRA), "
          f"{len(hyper_args)} non-portrait (Hyper8), {n_skip} skipped",
          flush=True)

    amateur = FluxDevAmateur()
    hyper = FluxDevHyper8()
    t0 = time.time()
    n_ok = 0
    n_err = 0

    def write_result(result, meta_lookup, idx, total, logf):
        nonlocal n_ok
        pid = result["pid"]
        jpeg = result["jpeg"]
        (avatar_dir / f"{pid}.jpg").write_bytes(jpeg)
        n_ok += 1
        meta = meta_lookup.get(pid, {})
        logf.write(json.dumps({
            "pid": pid, **{k: v for k, v in meta.items() if k != "prompt"},
            "bytes": len(jpeg),
        }) + "\n")
        if idx % 25 == 0 or idx == total:
            elapsed = time.time() - t0
            rate = idx / max(0.1, elapsed)
            print(f"  [{idx:>4}/{total}] {pid}  ns={meta.get('name_style','?'):<22} "
                  f"pic={meta.get('pic_type','?'):<24} {rate:.2f}/s",
                  flush=True)
            logf.flush()

    total = len(portrait_args) + len(hyper_args)

    # Two starmap batches in sequence. Each cls scales to max_containers=4,
    # so each batch saturates 4 H100s. Cleaner than threading both in
    # parallel (which would peak at 8 H100s) — and the Hyper batch is fast
    # anyway.
    with log_path.open("a") as logf:
        idx = 0
        if hyper_args:
            print("[avatar-v2] starting non-portrait batch (Hyper8)…", flush=True)
            try:
                for result in hyper.generate.starmap(hyper_args):
                    idx += 1
                    write_result(result, hyper_meta, idx, total, logf)
            except Exception as e:
                n_err += 1
                print(f"  hyper starmap failed: {e!r}", flush=True)
        if portrait_args:
            print("[avatar-v2] starting portrait batch (Amateur LoRA)…", flush=True)
            try:
                for result in amateur.generate.starmap(portrait_args):
                    idx += 1
                    write_result(result, portrait_meta, idx, total, logf)
            except Exception as e:
                n_err += 1
                print(f"  amateur starmap failed: {e!r}", flush=True)

    elapsed = time.time() - t0
    print()
    print(f"Done. ok={n_ok}/{total}  skipped={n_skip}  errors={n_err}  "
          f"elapsed={elapsed:.0f}s")
    print(f"Compute (~$4/hr H100, 4 containers each cls): ~${(elapsed/3600)*8:.2f}")
