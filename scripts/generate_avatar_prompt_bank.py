"""Generate diverse avatar prompt banks via Claude Sonnet, one shot per
pic_type. Replaces the 3-6 hardcoded prompts in generate_avatars_v2_modal.py
with ~50-80 per category → cuts visual repetition from ~50× to ~3×.

Output: data/avatar_prompt_bank.json — dict of pic_type → list of prompts.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORKSPACE))
from world_context import anthropic_client, config as wc_config  # noqa: E402

OUT = WORKSPACE / "data" / "avatar_prompt_bank.json"
MODEL = "claude-sonnet-4-6"


# Per-pic_type request: target count + style description + seed examples
PROMPT_SPECS: dict[str, dict] = {
    "anime_pfp": {
        "n": 80,
        "instructions": (
            "Generate 80 distinct anime-style Twitter profile picture prompts. Vary: "
            "character archetype (hooded figure, schoolgirl, mecha pilot, ninja, "
            "demon prince, mage, idol, lone wanderer, cat-eared girl, magical girl, "
            "samurai, robot girl, etc.), hair color and style, eye color/expression, "
            "outfit, background color or pattern, mood (cheerful, brooding, "
            "menacing, melancholic, deadpan), art era (90s anime, 2010s slice-of-life, "
            "modern shonen, retro mecha, manga ink, cel-shaded), and crop framing. "
            "Each prompt MUST mention 'anime-style' or 'manga-style' and 'square crop'. "
            "End each with 'looks like fan art used as a Twitter profile picture, "
            "slight JPEG compression'."
        ),
    },
    "stylized_dark": {
        "n": 60,
        "instructions": (
            "Generate 60 distinct moody stylized dark portrait prompts in the style "
            "of video game character art or spy thriller promotional posters. "
            "Vary: subject demographics (mostly described abstractly so they can be "
            "filled per-persona — e.g. 'a person', 'an older man', 'a woman with "
            "short hair'), lighting setup (red/teal rim, single overhead, blood "
            "streaks, blue moonlight, neon underlight), color grading, art style "
            "(painterly, photoreal, comic-book inked, low-poly), background (dark, "
            "noir, cyberpunk alley, plain black studio, smoke), expression "
            "(stoic, sneer, weary, blank). Each prompt is one sentence ~30 words. "
            "Each should end 'square crop, looks like a Twitter avatar'."
        ),
    },
    "abstract_mark": {
        "n": 70,
        "instructions": (
            "Generate 70 distinct minimalist abstract Twitter avatar mark prompts — "
            "single bold graphic shapes on solid color backgrounds, no text. Vary: "
            "shape (curved teardrop, triangle, circle, spiral, lightning bolt, "
            "crescent, brushstroke, infinity sign, geometric weave, organic blob, "
            "letter glyph, single character, arrow, dot grid), color combinations "
            "(white-on-blue, black-on-yellow, neon-on-black, cream-on-burgundy, "
            "etc.), style (Bauhaus, paper-cut, watercolor brush, vector flat, "
            "retro 70s, Art Deco), composition (centered, off-center, fills frame, "
            "stamp-like). End each: 'square format, no text, vector graphic'."
        ),
    },
    "simple_flat_logo": {
        "n": 60,
        "instructions": (
            "Generate 60 distinct flat-vector LOGO prompts — these are for org/brand "
            "Twitter accounts. Vary: subject (animal silhouette, letter mark, "
            "abstract symbol, geometric badge, monogram, wordmark, abbreviation, "
            "mascot stamp), color palettes (corporate blue, indie cream-on-navy, "
            "edgy black-and-yellow, etc.), style (modern startup, journalism "
            "publication, 90s retro tech, finance blue-chip, indie newsletter, "
            "academic seal, music label). Some should be wordmarks (short text + "
            "ornament). Each ends with 'square format, looks like a real Twitter "
            "brand profile mark, vector graphic'."
        ),
    },
    "object_or_landscape": {
        "n": 50,
        "instructions": (
            "Generate 50 distinct OBJECT or LANDSCAPE Twitter avatar prompts — "
            "no people in frame. Vary subjects: still-lifes (vintage typewriter, "
            "leica camera, brutalist coffee table, stack of books, retro arcade "
            "machine, polaroids, pile of zines, mechanical keyboard, glass of "
            "whiskey on a desk), atmospheric scenes (foggy mountain pass, neon "
            "alley, empty laundromat at night, sunset rooftop, jet contrail, "
            "lonely highway, train station platform, lab bench with instruments, "
            "bookshelf detail), abstract photo (waves, clouds, leaves, sand "
            "patterns). Vary lighting and time-of-day. Each ends with 'no people, "
            "square crop, looks like a curated Twitter profile image'."
        ),
    },
    "pet": {
        "n": 40,
        "instructions": (
            "Generate 40 distinct PET avatar prompts. Vary: animal (tabby cat, "
            "black cat, calico, orange cat, golden retriever, labrador puppy, "
            "corgi, husky, mutt, dachshund, french bulldog, parakeet, cockatiel, "
            "iguana, leopard gecko, hamster, ferret, rabbit, betta fish, axolotl, "
            "white rat, hedgehog), pose (close-up face, action shot, sleeping, "
            "looking up, peeking out, mid-jump, sitting), setting (couch, "
            "bookshelf, sunbeam, kitchen tile, garden, on a phone), lighting. "
            "Each ends 'photorealistic, square crop, looks like a real pet "
            "photo used as a Twitter profile picture'."
        ),
    },
    "classical_painting": {
        "n": 40,
        "instructions": (
            "Generate 40 distinct CLASSICAL PAINTING avatar prompts — oil paintings, "
            "frescoes, etchings, etc. used as anonymous Twitter intellectual avatars. "
            "Vary: painter style (Sargent, Rembrandt, Caravaggio, Vermeer, "
            "Velazquez, Holbein, neoclassical bust, Pre-Raphaelite, Byzantine "
            "icon, medieval illuminated manuscript, Greek bust, Japanese ukiyo-e), "
            "subject (saint, scholar, warrior, noble, philosopher, courtier, "
            "queen, monk, allegory figure). All are head-and-shoulders portraits. "
            "End each: 'painterly, dark museum background, looks like a cropped "
            "detail used as a profile picture'."
        ),
    },
    "pixel_art": {
        "n": 40,
        "instructions": (
            "Generate 40 distinct PIXEL ART avatar prompts. Vary: subject "
            "(retro 8-bit character, JRPG village, cyberpunk skyline, isometric "
            "cluttered desk, cozy bedroom, retro arcade, dungeon scene, neon "
            "city at night, deserted train station, computer setup), color "
            "palette (NES 8-bit, GBA 32-bit, modern indie hi-res, monochrome "
            "Game Boy green, vaporwave pink-purple). Each ends 'pixel art, "
            "square format, looks like a Twitter avatar from an indie game dev'."
        ),
    },
    "cartoon_screencap": {
        "n": 40,
        "instructions": (
            "Generate 40 distinct CARTOON SCREENCAP avatar prompts — these look "
            "like cropped frames from animated shows. Vary: era + style (1990s "
            "Saturday morning cartoon, 2000s Adult Swim, 2010s Cartoon Network, "
            "anime, 80s G.I. Joe-style, French animation, Pixar-style cel "
            "shading, vintage Disney, '90s Nickelodeon, claymation), character "
            "type (child protagonist, hero, sidekick, villain, smug office "
            "worker, dragon, robot, animal mascot), background (solid color, "
            "simple cartoon room, sky, school hallway). Each ends 'cropped "
            "screencap, square crop, slight JPEG compression, used as a fan's "
            "Twitter profile picture'."
        ),
    },
}


SYSTEM_PROMPT = """You generate prompt banks for an image generation model. The user will request prompts for a specific Twitter avatar pic_type. You output a JSON array of N strings, each being a complete standalone image-generation prompt.

Rules:
- Each prompt is one sentence, ~25-40 words.
- High variety — never near-duplicates of each other.
- Each prompt is fully self-contained (doesn't reference others).
- Output JSON array only: ["prompt1", "prompt2", ...]
- No markdown fences. No commentary.
"""


def request_bank(pic_type: str, spec: dict) -> list[str]:
    client = anthropic_client.get_client()
    user = f"pic_type: {pic_type}\nN: {spec['n']}\n\n{spec['instructions']}"
    resp = client.messages.create(
        model=anthropic_client.resolve_model(MODEL),
        max_tokens=12000,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user}],
    )
    text = (resp.content[0].text if resp.content else "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.MULTILINE)
    try:
        prompts = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\[.*\]", text, re.DOTALL)
        prompts = json.loads(m.group(0)) if m else []
    usage = {"in": getattr(resp.usage, "input_tokens", 0),
             "out": getattr(resp.usage, "output_tokens", 0)}
    return prompts, usage


def main():
    wc_config.load_env()
    bank: dict[str, list[str]] = {}
    total_in = total_out = 0
    for pic_type, spec in PROMPT_SPECS.items():
        print(f"requesting {spec['n']} prompts for {pic_type}…", flush=True)
        prompts, usage = request_bank(pic_type, spec)
        total_in += usage["in"]; total_out += usage["out"]
        bank[pic_type] = prompts
        print(f"  got {len(prompts)} prompts ({usage['in']} in, {usage['out']} out)")
    cost = total_in/1e6 * 3.0 + total_out/1e6 * 15.0
    print(f"\nTotal: {total_in:,} in / {total_out:,} out  ${cost:.4f}")
    print(f"Counts:")
    for k, v in bank.items():
        print(f"  {k:<24} {len(v)}")
    OUT.write_text(json.dumps(bank, indent=2))
    print(f"\nSaved to {OUT}")


if __name__ == "__main__":
    main()
