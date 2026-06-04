"""Generate profile avatars for every persona in personas_twitter/ via Flux Dev
+ Hyper-FLUX 8-step LoRA on a Modal H100.

Approach (decided in scripts/avatar_test/):
  - Base: black-forest-labs/FLUX.1-dev
  - LoRA: ByteDance/Hyper-SD (Hyper-FLUX.1-dev-8steps-lora.safetensors) at
    scale 0.125 → 8 inference steps instead of 28, ~3.5× faster, same quality
    on photo content.
  - Routing: content_archetype (from engagement_fingerprint.json or computed
    on the fly) → pic_type distribution → prompt template.
  - V2 realism: prompts lean into "uploaded phone photo" rather than
    "art-directed portrait" — see scripts/avatar_test/test_v2_modal.py for
    the prompt-craft post-mortem.

Outputs:
  data/avatars/<pid>.jpg   (1024x1024 JPEG)
  data/avatars/_lora_log.jsonl   (one line per persona with prompt + meta)

profile.json's `avatar_path` is patched post-run by patch_avatar_paths.py
(separate step — keeps this script idempotent and avoids racing the
profile-text generation run).

Run:
  modal run scripts/generate_avatars_lora_modal.py --limit 5     # smoke
  modal run scripts/generate_avatars_lora_modal.py               # all
  modal run scripts/generate_avatars_lora_modal.py --force       # overwrite
"""
from __future__ import annotations

import modal


app = modal.App("ai-social-avatar-lora-serve")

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


@app.cls(
    gpu="H100",
    image=image,
    volumes={"/cache": MODEL_VOLUME},
    secrets=[modal.Secret.from_name("hf-token")],
    scaledown_window=600,
    timeout=1800,
    max_containers=4,        # parallel H100s — starmap fans out across them
)
class FluxDevHyper8:
    @modal.enter()
    def load(self):
        import os, time
        os.environ["HF_HOME"] = "/cache/hf_v2"
        os.environ["HUGGINGFACE_HUB_CACHE"] = "/cache/hf_v2"
        import torch
        from diffusers import FluxPipeline
        t0 = time.time()
        print("[serve] loading Flux.1-dev", flush=True)
        self.pipe = FluxPipeline.from_pretrained(
            "black-forest-labs/FLUX.1-dev",
            torch_dtype=torch.bfloat16,
            cache_dir="/cache/hf_v2",
        ).to("cuda")
        print("[serve] loading Hyper-FLUX 8-step LoRA", flush=True)
        self.pipe.load_lora_weights(
            "ByteDance/Hyper-SD",
            weight_name="Hyper-FLUX.1-dev-8steps-lora.safetensors",
        )
        self.pipe.fuse_lora(lora_scale=0.125)
        MODEL_VOLUME.commit()
        print(f"[serve] ready in {time.time()-t0:.1f}s", flush=True)

    @modal.method()
    def generate(self, prompt: str, seed: int = 42, pid: str = "",
                 width: int = 1024, height: int = 1024) -> dict:
        """Generate one avatar and return (pid, jpeg_bytes, prompt) so the
        local entrypoint can route results to the right persona file when
        starmap fans results out of order."""
        import io
        import torch
        generator = torch.Generator("cuda").manual_seed(seed)
        out = self.pipe(
            prompt=prompt,
            num_inference_steps=8,
            guidance_scale=3.5,
            height=height, width=width,
            generator=generator,
            max_sequence_length=512,
        ).images[0]
        buf = io.BytesIO()
        out.save(buf, format="JPEG", quality=90)
        return {"pid": pid, "jpeg": buf.getvalue(), "seed": seed}


# ---------------------------------------------------------------------------
# Local-side: archetype → pic_type → prompt
# ---------------------------------------------------------------------------

# Pic-type distributions per content_archetype. Calibrated against the
# real-Twitter avatar pool we inspected in scripts/avatar_test/. Default
# fallback for unknown labels = "mixed".
PIC_TYPE_BY_ARCHETYPE: dict[str, dict[str, float]] = {
    # Anon shitposters — anime PFPs, weird crops, garbage abstract.
    "meme_or_photo": {
        "anime_pfp": 0.30, "stylized_dark": 0.15, "cropped_non_self": 0.20,
        "default_egg": 0.10, "abstract_mark": 0.10, "selfie_with_object": 0.15,
    },
    # Data/markets people — mostly portraits with role flavor.
    "chart_publisher": {
        "candid_indoor_portrait": 0.40, "studio_headshot": 0.30,
        "selfie_with_object": 0.20, "default_egg": 0.10,
    },
    # Sama-style — high-status, real-name. Often verified.
    "terse_announcer": {
        "studio_headshot": 0.35, "candid_indoor_portrait": 0.35,
        "golden_hour_portrait": 0.15, "default_egg": 0.15,
    },
    # Longform intellectuals — abstract/literary often, sometimes portraits.
    "essay_writer": {
        "candid_indoor_portrait": 0.20, "stylized_dark": 0.15,
        "abstract_mark": 0.15, "object_or_landscape": 0.15,
        "pet": 0.10, "default_egg": 0.10, "anime_pfp": 0.10,
        "cropped_non_self": 0.05,
    },
    # Journalist/curator — mostly portraits.
    "article_curator": {
        "candid_indoor_portrait": 0.40, "studio_headshot": 0.25,
        "selfie_with_object": 0.15, "default_egg": 0.10,
        "object_or_landscape": 0.10,
    },
    # News-amplifier — often default-y, occasionally political/abstract.
    "rt_curator": {
        "default_egg": 0.35, "abstract_mark": 0.15,
        "candid_indoor_portrait": 0.20, "object_or_landscape": 0.15,
        "cropped_non_self": 0.15,
    },
    # Analyst-style threadiness.
    "thread_essayist": {
        "candid_indoor_portrait": 0.40, "studio_headshot": 0.20,
        "selfie_with_object": 0.20, "object_or_landscape": 0.10,
        "default_egg": 0.10,
    },
    # Influencer/podcaster — golden hour, brand-flavored portraits.
    "video_publisher": {
        "golden_hour_portrait": 0.25, "candid_indoor_portrait": 0.25,
        "selfie_with_object": 0.20, "studio_headshot": 0.15,
        "abstract_mark": 0.10, "anime_pfp": 0.05,
    },
    # Replies-heavy — normal person feel.
    "conversationalist": {
        "candid_indoor_portrait": 0.30, "selfie_with_object": 0.20,
        "golden_hour_portrait": 0.15, "pet": 0.15, "default_egg": 0.10,
        "object_or_landscape": 0.10,
    },
    # Default / unknown — broad mix.
    "mixed": {
        "candid_indoor_portrait": 0.25, "selfie_with_object": 0.15,
        "anime_pfp": 0.10, "stylized_dark": 0.05,
        "studio_headshot": 0.10, "golden_hour_portrait": 0.10,
        "default_egg": 0.10, "object_or_landscape": 0.10,
        "abstract_mark": 0.05,
    },
}

# Person-bearing pic types — these need demographic slots filled in.
PERSON_PIC_TYPES = {
    "candid_indoor_portrait", "studio_headshot", "golden_hour_portrait",
    "selfie_with_object", "cropped_non_self",
}

# Non-person pic types — fixed-ish prompts.
NON_PERSON_PIC_TYPES = {
    "anime_pfp", "stylized_dark", "abstract_mark", "default_egg",
    "object_or_landscape", "pet",
}

# Demographic samplers — uniform random, NOT inferred from persona content
# (avoids stereotyping; matches the pilot script's convention).
AGE_RANGES   = [("20s", 0.18), ("30s", 0.40), ("40s", 0.25),
                ("50s", 0.13), ("60+", 0.04)]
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
SETTINGS_INDOOR = [
    "at a cluttered home desk with books and a coffee mug visible",
    "in front of a plain off-white painted wall",
    "in their kitchen with a microwave visible behind them",
    "at a corporate office cubicle with beige walls",
    "on a couch in a dimly lit living room with a blurry TV behind",
    "at a coffee shop with a chalkboard menu blurry in the background",
    "in a home office, bookshelf and small lamp behind",
]
SETTINGS_OUTDOOR = [
    "at a sunset beach with parked cars and a palm tree blurry behind",
    "outside a coffee shop on a sidewalk, late afternoon",
    "on a hiking trail with pine trees in the background",
    "outside their building with cars parked on the street behind",
    "at a city park, soft afternoon light, trees blurry in background",
]
OBJECTS = [
    "a coffee mug", "a paperback book", "a small potted plant",
    "their dog", "a half-eaten croissant", "a laptop closed on their lap",
    "a model rocket toy", "a vintage camera", "a guitar",
    "a small LEGO build", "a frisbee", "a glass of wine",
]
PETS = [
    "a tabby cat lounging in a sunbeam, slightly out of focus, on a wooden floor",
    "a golden retriever with its tongue out, sitting on a worn living-room rug",
    "a small fluffy dog peeking out from under a couch cushion",
    "a black cat sleeping curled up on a stack of paperback books",
    "an old mutt with grey muzzle sitting on a sunny porch",
    "a parakeet on a finger, dim apartment lighting",
]
OBJECTS_OR_LANDSCAPES = [
    "a mug of coffee on a wooden desk next to an open notebook, top-down view, "
        "soft daylight, no people",
    "a cluttered home desk with a mechanical keyboard, a houseplant, post-its, "
        "and a coffee mug, shot at an angle, no people",
    "an old CRT terminal glowing green in a dark room, dust motes in the beam, "
        "no people",
    "a quiet city street at dusk, neon shop sign reflected on wet pavement, "
        "no people in frame",
    "a single bookshelf packed with worn paperbacks, warm lamp light, no people",
    "a foggy coastline at dawn, no people, square crop, 35mm film aesthetic",
    "a vintage typewriter on a desk next to an empty teacup, top-down, soft "
        "morning light, no people",
]
ABSTRACT_MARKS = [
    "single bold white abstract shape on a solid bright blue background, the "
        "shape is one curved teardrop-like form, fills most of the square, no "
        "text, vector graphic, hard edges",
    "three colored circles on flat black background, yellow red and blue, "
        "synthwave horizon stripes inside each circle, no text, square format",
    "a single oversized green checkmark on a cream background, slight paper "
        "texture, off-center composition, no text, square",
    "minimalist flat vector spiral on a pastel pink background, centered, "
        "abstract, no text, square",
    "a single black triangle on a flat orange field, sharp edges, no text, "
        "Bauhaus-influenced poster style, square",
    "the letter shape of a lowercase 'b' rendered as a fat sans-serif glyph "
        "on a flat sea-green background, no other text, square, app icon style",
]
ANIME_PFPS = [
    "anime-style portrait of a hooded figure with glowing slit eyes, dark "
        "purple background, cel-shaded, looks like a cropped panel from a "
        "manga, soft glow, square crop, slightly low-res like it was "
        "reuploaded twice, no text",
    "anime-style portrait of a girl with long dark hair and bangs, neutral "
        "expression, pastel pink background, soft cel shading, head and "
        "shoulders only, looks like a cropped fan art image used as a profile "
        "picture, slight JPEG compression",
    "cel-shaded anime portrait of a stoic young man with white hair and a "
        "black turtleneck, deep teal background, dramatic shadow on one side "
        "of his face, looks like a fan-art crop, square",
    "soft anime-style portrait of a smiling girl in a school uniform, "
        "cherry-blossom pink background, simple cel shading, head and shoulders, "
        "looks like a screencap from a 2010s slice-of-life anime",
    "cropped frame from a colorful 1990s educational cartoon, a single "
        "cheerful child character with brown skin and short dark hair smiling, "
        "simple flat cel-shaded colors, plain solid blue background, looks "
        "like a screencap a fan would use as a profile picture, low "
        "resolution, slight JPEG compression",
]
STYLIZED_DARK = [
    "moody stylized digital painting of a stern middle-aged man with short "
        "grey hair and a weathered angular face, dramatic side lighting, very "
        "dark background, dark teal and red color grading, looks like a "
        "promotional poster image for a spy thriller TV show cropped into a "
        "Twitter avatar, painterly but realistic",
    "stylized dark portrait of a woman with sharp cheekbones and short black "
        "hair, looking off-camera, dramatic red-and-cyan rim lighting, "
        "video-game character vibe, square crop, painterly",
    "high-contrast black-and-white portrait of an older man wearing a "
        "trench coat collar pulled up, dramatic shadow across half the face, "
        "shot like a noir film still, slightly grainy",
]
CROPPED_NON_SELF = [
    "cropped photo from a larger group photo — a single person's blurry "
        "shoulder and the edge of someone else's head visible, low light, "
        "people in background out of focus, looks accidentally framed, "
        "square",
    "extreme close-up crop of a person's eye and part of their nose, taken "
        "with phone camera, harsh fluorescent light, slightly grainy, square",
    "cropped photo of a person's silhouette in front of a bright window, "
        "face not visible, mid-day light, indoors, square",
    "tightly cropped photo of hands typing on a mechanical keyboard in low "
        "light, only fingers and a coffee mug visible, dim warm desk lamp, "
        "dark monitor glow on skin, square crop, candid, shot on phone, no face",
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


def dict_pick(rng, items: dict):
    total = sum(items.values())
    r = rng.uniform(0, total)
    upto = 0.0
    for k, w in items.items():
        upto += w
        if upto >= r:
            return k
    return list(items.keys())[-1]


def build_avatar_prompt(rng, pic_type: str) -> str:
    """Return a fully-realized prompt for one persona, given a pic_type."""
    if pic_type == "anime_pfp":
        return rng.choice(ANIME_PFPS)
    if pic_type == "stylized_dark":
        return rng.choice(STYLIZED_DARK)
    if pic_type == "abstract_mark":
        return rng.choice(ABSTRACT_MARKS)
    if pic_type == "object_or_landscape":
        return rng.choice(OBJECTS_OR_LANDSCAPES)
    if pic_type == "pet":
        return rng.choice(PETS)
    if pic_type == "cropped_non_self":
        return rng.choice(CROPPED_NON_SELF)
    if pic_type == "default_egg":
        # Sentinel: this persona has "no avatar uploaded". Caller skips the
        # generate call entirely so no JPEG lands on disk — the webapp's
        # letter-on-color fallback (webapp/app.py:164) renders for these.
        return ""

    # Person-bearing types: sample demographics + setting/lighting.
    age = weighted_pick(rng, AGE_RANGES)
    gender = weighted_pick(rng, GENDERS)
    ethnicity = weighted_pick(rng, ETHNICITIES)
    hair = weighted_pick(rng, HAIR)
    glasses = "wearing wire-frame glasses" if rng.random() < EYEWEAR_PROB else ""
    person_desc = (f"a {ethnicity} {gender} in their {age}, {hair}"
                   + (f", {glasses}" if glasses else ""))

    if pic_type == "candid_indoor_portrait":
        setting = rng.choice(SETTINGS_INDOOR)
        return (f"candid iPhone photo of {person_desc}, {setting}, "
                f"slightly tilted frame, harsh overhead lighting, "
                f"asymmetric crop with body partially cut off at the edge, "
                f"low-effort composition like a phone photo uploaded "
                f"straight from the camera roll, not retouched")
    if pic_type == "studio_headshot":
        return (f"professional studio headshot of {person_desc}, "
                f"neutral grey background, soft natural light from one "
                f"side, square crop, looks like a corporate LinkedIn "
                f"photo uploaded to Twitter, slightly polished but not "
                f"glamour-shot")
    if pic_type == "golden_hour_portrait":
        setting = rng.choice(SETTINGS_OUTDOOR)
        return (f"candid phone photo of {person_desc}, laughing, golden "
                f"hour orange glow across one side of their face, "
                f"{setting}, taken from a low angle by a friend, "
                f"slightly underexposed, real and unposed")
    if pic_type == "selfie_with_object":
        obj = rng.choice(OBJECTS)
        return (f"iPhone snapshot of {person_desc}, holding {obj} near "
                f"their shoulder, taken in a home office with bookshelf "
                f"and warm lamp light visible behind, slightly tilted "
                f"frame, casual outfit, amateur composition like a phone "
                f"photo uploaded straight from camera roll, not retouched")

    # Fallback
    return (f"candid phone photo of {person_desc}, plain wall background, "
            f"soft natural light, square crop")


# ---------------------------------------------------------------------------
# Local entrypoint
# ---------------------------------------------------------------------------

@app.local_entrypoint()
def main(limit: int = 0, force: bool = False):
    import hashlib
    import json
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
    log_path = avatar_dir / "_lora_log.jsonl"

    pids = sorted([p.name for p in PERSONAS_TWITTER_DIR.iterdir()
                   if p.is_dir() and (p / "persona.md").exists()])
    if not force:
        pids = [p for p in pids if not (avatar_dir / f"{p}.jpg").exists()]
    if limit:
        pids = pids[:limit]

    print(f"[avatar-lora] generating {len(pids)} avatars on H100 "
          f"(Flux Dev + Hyper-FLUX 8-step LoRA)", flush=True)
    if not pids:
        print("[avatar-lora] nothing to do — all personas have an avatar. "
              "Use --force to overwrite.", flush=True)
        return

    # Build the work list locally: (prompt, seed, pid) per persona. Skip
    # default_egg up front (no GPU call needed).
    import random
    work = []
    work_meta: dict[str, dict] = {}
    n_skip = 0
    with log_path.open("a") as logf:
        for pid in pids:
            ctx = load_persona_context(pid)
            if ctx is None:
                n_skip += 1
                continue
            content_archetype = ctx.get("content_archetype", "mixed")
            dist = PIC_TYPE_BY_ARCHETYPE.get(content_archetype,
                                              PIC_TYPE_BY_ARCHETYPE["mixed"])
            seed_int = int(hashlib.sha256((pid + "_avatar").encode()).hexdigest()[:8], 16)
            rng = random.Random(seed_int)
            pic_type = dict_pick(rng, dist)
            prompt = build_avatar_prompt(rng, pic_type)
            if pic_type == "default_egg" or not prompt:
                logf.write(json.dumps({
                    "pid": pid,
                    "content_archetype": content_archetype,
                    "pic_type": "default_egg_skipped",
                    "seed": seed_int,
                }) + "\n")
                n_skip += 1
                continue
            work.append((prompt, seed_int, pid))
            work_meta[pid] = {
                "content_archetype": content_archetype,
                "pic_type": pic_type,
                "prompt": prompt,
                "seed": seed_int,
            }
        logf.flush()

    print(f"[avatar-lora] {len(work)} prompts to render "
          f"({n_skip} default_egg/missing-context skipped)", flush=True)
    print(f"[avatar-lora] fanning out across up to 4 H100 containers via starmap",
          flush=True)

    cls = FluxDevHyper8()
    t0 = time.time()
    n_ok = 0
    n_err = 0

    # starmap fans inputs across replicas; max_containers=4 in the @app.cls
    # config caps the parallelism. Results come back as they complete.
    with log_path.open("a") as logf:
        try:
            for i, result in enumerate(
                cls.generate.starmap([
                    (prompt, seed, pid, 1024, 1024) for prompt, seed, pid in work
                ]),
                start=1,
            ):
                pid = result["pid"]
                jpeg_bytes = result["jpeg"]
                meta = work_meta.get(pid, {})
                (avatar_dir / f"{pid}.jpg").write_bytes(jpeg_bytes)
                n_ok += 1
                logf.write(json.dumps({
                    "pid": pid,
                    "content_archetype": meta.get("content_archetype"),
                    "pic_type": meta.get("pic_type"),
                    "prompt": meta.get("prompt"),
                    "seed": meta.get("seed"),
                    "bytes": len(jpeg_bytes),
                }) + "\n")
                if i % 25 == 0 or i == len(work):
                    elapsed = time.time() - t0
                    rate = i / max(0.1, elapsed)
                    eta = (len(work) - i) / max(0.1, rate)
                    print(f"  [{i:>4}/{len(work)}] {pid}  "
                          f"archetype={meta.get('content_archetype', '?'):<18} "
                          f"pic={meta.get('pic_type', '?'):<24}  "
                          f"{rate:.2f}/s  ETA {eta:.0f}s",
                          flush=True)
                    logf.flush()
        except Exception as e:
            n_err += 1
            print(f"  starmap aborted: {e!r}", flush=True)

    elapsed = time.time() - t0
    print()
    print(f"Done. ok={n_ok}/{len(pids)}  skipped={n_skip}  errors={n_err}  "
          f"elapsed={elapsed:.0f}s")
    print(f"Compute (~$4/hr H100): ~${(elapsed/3600)*4:.2f}")
    print(f"Avatars at {avatar_dir}/<pid>.jpg")
    print(f"Log: {log_path}")
