"""Render a meme_post image from a real meme template + custom captions.

The image base is a CANONICAL meme template downloaded once from imgflip and
stored under data/media/templates/. Captions are drawn with Pillow + Impact
font over the template — the same way humans build memes on imgflip.com.
ZERO AI-generation in the image base; this avoids the "AI tries to draw a
meme" failure mode entirely.

A media_spec for meme_post has the shape:
  {
    "kind": "meme",
    "template_id": "<one of TEMPLATES.keys()>",
    "captions": {
        # template-specific keys; see TEMPLATES below for what each requires
        "top": "...", "bottom": "...", ...
    },
    "alt_text": "...",
  }

Templates are auto-downloaded on first use.
"""
from __future__ import annotations

import hashlib
import json
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parent.parent.parent
TEMPLATE_DIR = ROOT / "data" / "media" / "templates"
TEMPLATE_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR = ROOT / "data" / "media" / "memes"
OUT_DIR.mkdir(parents=True, exist_ok=True)

IMPACT = "/System/Library/Fonts/Supplemental/Impact.ttf"
HELVETICA = "/System/Library/Fonts/Helvetica.ttc"


class MemeSpecError(ValueError):
    """The media_spec is malformed for meme rendering."""


@dataclass(frozen=True)
class CaptionBox:
    """Where a caption goes on the template image, as a fraction of (W, H)."""
    x_frac: float
    y_frac: float
    w_frac: float
    h_frac: float
    align: str = "center"  # "center" | "left"
    color_rgb: tuple[int, int, int] = (255, 255, 255)
    stroke_rgb: tuple[int, int, int] = (0, 0, 0)
    max_words: int = 8


@dataclass(frozen=True)
class Template:
    template_id: str
    label: str
    download_url: str
    filename: str
    boxes: dict[str, CaptionBox]
    voice_notes: str   # injected into the friction prompt for this template


# ── Template library ───────────────────────────────────────────────────────────
#
# Each template has an imgflip URL, a stable filename, and a dict of caption
# slot names → CaptionBox. The slot names are what the friction prompt's
# media_spec.captions dict must use.
TEMPLATES: dict[str, Template] = {
    # ── Two-panel binary-contrast templates ───────────────────────────────────
    "drake": Template(
        template_id="drake",
        label="Drake Hotline Bling",
        download_url="https://i.imgflip.com/30b1gx.jpg",
        filename="drake.jpg",
        boxes={
            "top":    CaptionBox(0.50, 0.04, 0.48, 0.42, max_words=8),
            "bottom": CaptionBox(0.50, 0.50, 0.48, 0.46, max_words=8),
        },
        voice_notes=(
            "Drake Hotline Bling — two-panel preference. TOP: Drake recoils "
            "(raised hand, looks-away face) = the option being REJECTED "
            "(cringe / old / wrong). BOTTOM: Drake smiles + points = the "
            "option PREFERRED (correct / based / new).\n"
            "\n"
            "The body language is FIXED — top is always rejection, bottom "
            "is always approval. Swapping means the joke breaks.\n"
            "\n"
            "WORKED EXAMPLES:\n"
            "  • top 'writing a unit test' / bottom 'asking Cursor to "
            "write the unit test'\n"
            "  • top 'putting it in writing for discovery' / bottom "
            "'simply picking up the phone'\n"
            "  • top 'reading the changelog' / bottom 'opening the PR and "
            "reading the diff'\n"
            "\n"
            "AVOID — these patterns kill the joke (rewrite the captions; don't ship a meme that does these):\n"
            "  • Both panels describe the same thing or two equally-good "
            "things — the joke requires asymmetry.\n"
            "  • Top is the GOOD option / bottom is the BAD one — the "
            "image is fixed; this inversion just confuses readers.\n"
            "  • Either panel over 8 words — you've turned a punchline "
            "into documentation.\n"
            "  • Captions are abstract noun phrases ('argument analysis') "
            "instead of concrete actions/things.\n"
            "\n"
            "CAPTION RULES: ≤ 8 words each, ideally 3-6. Concrete nouns "
            "and verbs. Same KIND of thing on both sides (the contrast is "
            "WHICH version, not WHAT category)."
        ),
    ),
    "buff_doge_cheems": Template(
        template_id="buff_doge_cheems",
        label="Buff Doge vs Cheems",
        download_url="https://i.imgflip.com/43a45p.png",
        filename="buff_doge_cheems.png",
        boxes={
            "buff_label":   CaptionBox(0.02, 0.03, 0.45, 0.15, max_words=6),
            "cheems_label": CaptionBox(0.53, 0.03, 0.45, 0.15, max_words=6),
        },
        voice_notes=(
            "Buff Doge vs Cheems — side-by-side dogs. LEFT: muscular Shiba "
            "Inu = 'how it WAS' / 'how it SHOULD BE' (strong, capable). "
            "RIGHT: small-eyed confused Cheems = 'how it IS NOW' (weak, "
            "degraded version of the SAME thing).\n"
            "\n"
            "The two sides MUST be variants of the SAME thing across an "
            "implied decline. This is not generic 'good vs bad' — it's "
            "'that thing has gotten weaker / dumber / more confused'.\n"
            "\n"
            "WORKED EXAMPLES:\n"
            "  • buff 'git workflow, 2018' / cheems 'git workflow with "
            "AI co-pilot, 2026'\n"
            "  • buff 'Twitter content moderation' / cheems 'X content "
            "moderation'\n"
            "  • buff 'engineers debugging with strace' / cheems "
            "'engineers debugging by asking the LLM'\n"
            "\n"
            "AVOID — these patterns kill the joke (rewrite the captions; don't ship a meme that does these):\n"
            "  • Two sides aren't the same KIND of thing — Cheems must be "
            "a degraded version of Buff Doge's referent.\n"
            "  • Used for ideological opposition — wrong template; use "
            "Pointing Spider-Men or Drake instead.\n"
            "  • Cheems side reads as 'good and just smaller' — Cheems is "
            "supposed to be CONFUSED / INCOMPETENT / weak.\n"
            "  • Either label over 6 words.\n"
            "\n"
            "CAPTION RULES: ≤ 6 words each. Both labels describe the same "
            "concept across implied time/decline."
        ),
    ),
    "tuxedo_winnie": Template(
        template_id="tuxedo_winnie",
        label="Tuxedo Winnie the Pooh (regular vs fancy)",
        download_url="https://i.imgflip.com/2ybua0.png",
        filename="tuxedo_winnie.png",
        boxes={
            "regular": CaptionBox(0.50, 0.05, 0.48, 0.40, max_words=10, align="left"),
            "fancy":   CaptionBox(0.50, 0.55, 0.48, 0.40, max_words=10, align="left"),
        },
        voice_notes=(
            "Tuxedo Winnie the Pooh — TOP: regular Pooh = the casual "
            "phrasing. BOTTOM: tuxedo Pooh = the fancy/erudite "
            "restatement of the IDENTICAL thing.\n"
            "\n"
            "The joke is pretentious-relabeling. Both halves describe the "
            "EXACT SAME concept; the bottom just upgrades the diction. "
            "If the bottom says something different, the template breaks.\n"
            "\n"
            "WORKED EXAMPLES:\n"
            "  • regular 'writing a function' / fancy 'authoring a "
            "procedural abstraction'\n"
            "  • regular 'I can't sleep' / fancy 'I am persisting in a "
            "dysregulated arousal state'\n"
            "  • regular 'a chatbot' / fancy 'a context-conditioned "
            "language model deployed as a conversational interface'\n"
            "\n"
            "AVOID — these patterns kill the joke (rewrite the captions; don't ship a meme that does these):\n"
            "  • The two sides describe DIFFERENT things — this is a "
            "relabeling template, not a contrast template.\n"
            "  • The fancy version is genuinely a more accurate term — "
            "the joke requires the pretension to be unnecessary.\n"
            "  • The casual version is actually shorter and clearer (good "
            "— bottom should bloat it).\n"
            "\n"
            "CAPTION RULES: ≤ 10 words each. Same concept, two registers "
            "(casual vs Latinate-academic)."
        ),
    ),
    "always_has_been": Template(
        template_id="always_has_been",
        label="Always Has Been (astronaut + gun)",
        download_url="https://i.imgflip.com/46e43q.png",
        filename="always_has_been.png",
        boxes={
            "realization":   CaptionBox(0.05, 0.05, 0.55, 0.20, max_words=10),
            "always_has_been": CaptionBox(0.55, 0.30, 0.42, 0.18, max_words=8),
        },
        voice_notes=(
            "Always Has Been — two astronauts in space. TOP-LEFT: "
            "astronaut realizes 'wait, it's all X?'. BOTTOM-RIGHT: "
            "second astronaut holds a gun and replies 'always has been', "
            "implicitly threatening to silence the discoverer.\n"
            "\n"
            "Use when the punchline is: someone just figured out a truth "
            "that was always there, and the people in power knew the "
            "whole time. The naive astronaut's surprise IS the joke.\n"
            "\n"
            "WORKED EXAMPLES:\n"
            "  • realization 'wait, the model is just predicting tokens?' "
            "/ always 'always has been'\n"
            "  • realization 'wait, the AI just learned from our prompts?' "
            "/ always 'always has been'\n"
            "  • realization 'wait, the chart was ARR not revenue?' / "
            "always 'always has been'\n"
            "\n"
            "AVOID — these patterns kill the joke (rewrite the captions; don't ship a meme that does these):\n"
            "  • Realization isn't a 'wait, it's all X?' shape — the meme "
            "requires the naive discovery framing.\n"
            "  • The bottom isn't 'always has been' or a tight 4-word "
            "variant ('it always was', 'has been the whole time').\n"
            "  • There's no 'silence the witness' subtext — if anyone is "
            "happy to confirm, this is the wrong template.\n"
            "  • The realization reveals something obviously NEW (the meme "
            "needs the truth to predate the discoverer).\n"
            "\n"
            "CAPTION RULES: realization ≤ 10 words ('wait, X?' shape); "
            "always-has-been ≤ 4 words."
        ),
    ),
    "change_my_mind": Template(
        template_id="change_my_mind",
        label="Change My Mind (Crowder cardboard sign)",
        download_url="https://i.imgflip.com/24y43o.jpg",
        filename="change_my_mind.jpg",
        boxes={
            "sign": CaptionBox(0.36, 0.62, 0.55, 0.28, max_words=14),
        },
        voice_notes=(
            "Change My Mind (Steven Crowder cardboard sign) — single "
            "sentence printed on the sign. The sign IS the post. The "
            "implicit caption is 'CHANGE MY MIND' (the sign's bottom "
            "edge usually has it baked in).\n"
            "\n"
            "The joke is stating a hot take with a built-in challenge: "
            "'I dare you to disagree'. The take must be ACTUALLY "
            "contrarian — not consensus dressed as edge.\n"
            "\n"
            "WORKED EXAMPLES:\n"
            "  • 'RAG is a code smell'\n"
            "  • 'every webapp built since 2020 should be 5 lines of HTML'\n"
            "  • 'unit tests for LLM apps are theater'\n"
            "  • 'we peaked at GPT-4'\n"
            "\n"
            "AVOID — these patterns kill the joke (rewrite the captions; don't ship a meme that does these):\n"
            "  • The claim is something most of the persona's audience "
            "already agrees with — no one needs to change your mind on "
            "consensus.\n"
            "  • Long sentence (real signs are short and punchy).\n"
            "  • Posed as a question instead of a claim.\n"
            "  • Hedged ('kinda', 'I guess', 'it might be that') — the "
            "template demands confidence.\n"
            "\n"
            "CAPTION RULES: ≤ 14 words, ideally 5-10. Declarative, "
            "confident, contrarian. No hedging, no question marks."
        ),
    ),
    "one_does_not_simply": Template(
        template_id="one_does_not_simply",
        label="One Does Not Simply (Boromir)",
        download_url="https://i.imgflip.com/1bij.jpg",
        filename="one_does_not_simply.jpg",
        boxes={
            "top":    CaptionBox(0.05, 0.04, 0.90, 0.18, max_words=8),
            "bottom": CaptionBox(0.05, 0.78, 0.90, 0.18, max_words=10),
        },
        voice_notes=(
            "One Does Not Simply (Boromir, LOTR) — TOP: fixed phrase "
            "'ONE DOES NOT SIMPLY'. BOTTOM: the supposedly-trivial action "
            "that's actually impossible.\n"
            "\n"
            "The joke is: this thing that everyone says is easy is "
            "actually a multi-month engineering nightmare. The bottom "
            "must name a SPECIFIC action, not a vague concept.\n"
            "\n"
            "WORKED EXAMPLES:\n"
            "  • top 'ONE DOES NOT SIMPLY' / bottom 'fine-tune a 70B "
            "model on a single A100'\n"
            "  • top 'ONE DOES NOT SIMPLY' / bottom 'switch off rate-"
            "limit-based queueing in prod'\n"
            "  • top 'ONE DOES NOT SIMPLY' / bottom 'migrate from Postgres "
            "to a different OLTP'\n"
            "\n"
            "AVOID — these patterns kill the joke (rewrite the captions; don't ship a meme that does these):\n"
            "  • The thing in the bottom IS actually easy — the joke "
            "needs deceptive difficulty.\n"
            "  • You change the top from 'ONE DOES NOT SIMPLY' to a "
            "variant — keep the fixed phrase, the recognition is the "
            "setup.\n"
            "  • Bottom doesn't NAME a specific action.\n"
            "\n"
            "CAPTION RULES: top is the fixed phrase 'ONE DOES NOT SIMPLY' "
            "(≤ 4 words). Bottom ≤ 10 words, names a specific action."
        ),
    ),
    "ancient_aliens": Template(
        template_id="ancient_aliens",
        label="Ancient Aliens (Giorgio Tsoukalos)",
        download_url="https://i.imgflip.com/26am.jpg",
        filename="ancient_aliens.jpg",
        boxes={
            "top":    CaptionBox(0.05, 0.04, 0.90, 0.18, max_words=10),
            "bottom": CaptionBox(0.05, 0.78, 0.90, 0.18, max_words=10),
        },
        voice_notes=(
            "Ancient Aliens (Giorgio Tsoukalos) — wide-eyed wild-haired "
            "pose, used for overreaching causal explanations. TOP: "
            "measured-sounding disclaimer ('I'm not saying X'). BOTTOM: "
            "the absurd commit ('but X').\n"
            "\n"
            "The joke is the visible bypass of all reasonable explanations "
            "to assert the obviously-overreach claim. The bottom must "
            "COMMIT — not 'maybe X', not 'X might play a role'.\n"
            "\n"
            "WORKED EXAMPLES:\n"
            "  • top 'I'm not saying inflation is GPT's fault' / bottom "
            "'but inflation is GPT's fault'\n"
            "  • top 'I'm not saying every JS framework is a layoff "
            "scheme' / bottom 'but every JS framework is a layoff "
            "scheme'\n"
            "  • top 'I'm not saying Anthropic does it on purpose' / "
            "bottom 'but Anthropic does it on purpose'\n"
            "\n"
            "AVOID — these patterns kill the joke (rewrite the captions; don't ship a meme that does these):\n"
            "  • The bottom hedges ('but it might be', 'but possibly') — "
            "the template requires full commitment to the absurd.\n"
            "  • Top isn't a hedge/disclaimer.\n"
            "  • The 'absurd' claim is actually reasonable — joke needs "
            "obvious overreach.\n"
            "\n"
            "CAPTION RULES: top is 'I'm not saying X' shape ≤ 10 words; "
            "bottom is 'but X' ≤ 10 words."
        ),
    ),
    "futurama_fry": Template(
        template_id="futurama_fry",
        label="Futurama Fry (Not sure if / Or)",
        download_url="https://i.imgflip.com/1bgw.jpg",
        filename="futurama_fry.jpg",
        boxes={
            "top":    CaptionBox(0.05, 0.04, 0.90, 0.18, max_words=10),
            "bottom": CaptionBox(0.05, 0.78, 0.90, 0.18, max_words=10),
        },
        voice_notes=(
            "Futurama Fry — Fry squinting suspiciously. TOP: 'NOT SURE "
            "IF X'. BOTTOM: 'OR Y'. The joke is genuine ambiguity — both "
            "readings are plausible interpretations of the same event.\n"
            "\n"
            "WORKED EXAMPLES:\n"
            "  • top 'not sure if Anthropic shipping fast' / bottom 'or "
            "just patching Friday's bug'\n"
            "  • top 'not sure if breakthrough ML paper' / bottom 'or "
            "2018 paper rebadged'\n"
            "  • top 'not sure if our metrics are up' / bottom 'or we "
            "switched the dashboard'\n"
            "\n"
            "AVOID — these patterns kill the joke (rewrite the captions; don't ship a meme that does these):\n"
            "  • X and Y aren't actually ambiguous — joke needs both "
            "readings to be plausible (a 'not sure if A or false A' is "
            "weak).\n"
            "  • Either side names a specific person snidely — template "
            "is for self-uncertainty, not insults.\n"
            "  • The two options aren't competing readings of the same "
            "event.\n"
            "\n"
            "CAPTION RULES: top 'not sure if X' ≤ 10 words; bottom 'or Y' "
            "≤ 10 words. Both must be plausible interpretations of the "
            "same news/situation."
        ),
    ),
    "hide_the_pain_harold": Template(
        template_id="hide_the_pain_harold",
        label="Hide the Pain Harold",
        download_url="https://i.imgflip.com/gk5el.jpg",
        filename="hide_the_pain_harold.jpg",
        boxes={
            "top":    CaptionBox(0.05, 0.04, 0.90, 0.16, max_words=10),
            "bottom": CaptionBox(0.05, 0.80, 0.90, 0.18, max_words=10),
        },
        voice_notes=(
            "Hide the Pain Harold — old man with a forced smile, visibly "
            "pained eyes. TOP: the cheery / socially-obligated claim. "
            "BOTTOM: the gritted-teeth reality contradicting it.\n"
            "\n"
            "The joke requires the top to be the kind of thing the "
            "persona is OBLIGATED to say (work optimism, brave-face "
            "performance) and the bottom to be the actual painful truth.\n"
            "\n"
            "WORKED EXAMPLES:\n"
            "  • top 'love that we're going AI-first as a company' / "
            "bottom 'spent 4 hours getting the agent to read 3 files'\n"
            "  • top 'so excited for the new perf cycle' / bottom 'have "
            "not shipped anything for 3 quarters'\n"
            "  • top 'AI is augmenting human creativity' / bottom 'I have "
            "forgotten how to write a function from scratch'\n"
            "\n"
            "AVOID — these patterns kill the joke (rewrite the captions; don't ship a meme that does these):\n"
            "  • Top isn't a socially-obligated cheerful claim — Harold's "
            "face is performing politeness, not honest neutrality.\n"
            "  • Bottom isn't actually painful — it must be the wince.\n"
            "  • Top and bottom describe different topics.\n"
            "\n"
            "CAPTION RULES: top ≤ 10 words (cheery social claim); bottom "
            "≤ 10 words (the wince). First-person voice usually fits."
        ),
    ),
    "roll_safe": Template(
        template_id="roll_safe",
        label="Roll Safe (think about it)",
        download_url="https://i.imgflip.com/1h7in3.jpg",
        filename="roll_safe.jpg",
        boxes={
            "top":    CaptionBox(0.05, 0.04, 0.90, 0.20, max_words=12),
            "bottom": CaptionBox(0.05, 0.76, 0.90, 0.20, max_words=12),
        },
        voice_notes=(
            "Roll Safe — Black guy tapping his temple in the smart-"
            "thinking pose. The joke is GALAXY-BRAIN BAD LOGIC: an 'if "
            "you simply Y, then you can't have X' framing where the "
            "advice is technically true but obviously dumb in practice.\n"
            "\n"
            "Standard shape: top sets up a NEGATION ('can't fail at X', "
            "'won't lose money on Y'); bottom is the absurd 'simply' "
            "clause that nominally achieves it.\n"
            "\n"
            "WORKED EXAMPLES:\n"
            "  • top 'can't have a security breach' / bottom 'if you "
            "simply don't store user data'\n"
            "  • top 'can't have your texts in discovery' / bottom 'if "
            "you simply pick up the phone'\n"
            "  • top 'can't ship bugs to prod' / bottom 'if you never "
            "deploy'\n"
            "\n"
            "AVOID — these patterns kill the joke (rewrite the captions; don't ship a meme that does these):\n"
            "  • The advice is reasonable — Roll Safe demands STUPID-"
            "CLEVER, not actually-clever.\n"
            "  • No implicit absurdity — the 'solution' should "
            "technically work but be obviously dumb.\n"
            "  • Two unrelated lines instead of an 'if X, then Y' shape.\n"
            "\n"
            "CAPTION RULES: top is the negation/avoidance ≤ 12 words; "
            "bottom is the 'if you simply' clause ≤ 12 words."
        ),
    ),
    "surprised_pikachu": Template(
        template_id="surprised_pikachu",
        label="Surprised Pikachu",
        download_url="https://i.imgflip.com/2kbn1e.jpg",
        filename="surprised_pikachu.jpg",
        boxes={
            "top":    CaptionBox(0.05, 0.03, 0.90, 0.16, max_words=14),
            "bottom": CaptionBox(0.05, 0.82, 0.90, 0.16, max_words=10),
        },
        voice_notes=(
            "Surprised Pikachu — Pikachu with wide eyes, open mouth. "
            "TOP: someone takes a predictably-bad action. BOTTOM: the "
            "predictable consequence they're now shocked by.\n"
            "\n"
            "The whole joke is 'you should have seen this coming.' The "
            "consequence must be DIRECTLY caused by the action, and "
            "must have been visible in advance to anyone who was "
            "paying attention.\n"
            "\n"
            "WORKED EXAMPLES:\n"
            "  • top 'deploys on Friday at 5pm' / bottom 'incident at "
            "6pm'\n"
            "  • top 'trains on copyrighted data without permission' / "
            "bottom 'lawsuit'\n"
            "  • top 'launches AI feature, no rate limits' / bottom "
            "'someone built an arbitrage on top of it overnight'\n"
            "\n"
            "AVOID — these patterns kill the joke (rewrite the captions; don't ship a meme that does these):\n"
            "  • Bottom is just bad luck (not a consequence of the top).\n"
            "  • Top doesn't describe a SPECIFIC ACTION — must be "
            "concrete.\n"
            "  • Consequence wasn't actually predictable.\n"
            "\n"
            "CAPTION RULES: top ≤ 14 words (the reckless action); "
            "bottom ≤ 10 words (the predictable consequence)."
        ),
    ),
    "mocking_spongebob": Template(
        template_id="mocking_spongebob",
        label="Mocking Spongebob (alternating caps)",
        download_url="https://i.imgflip.com/1otk96.jpg",
        filename="mocking_spongebob.jpg",
        boxes={
            "top": CaptionBox(0.05, 0.04, 0.90, 0.18, max_words=14),
        },
        voice_notes=(
            "Mocking SpongeBob — SpongeBob in chicken pose. Single "
            "caption in alternating-case (sArCaStIc tOnE).\n"
            "\n"
            "The caption is the OPPONENT'S position, restated in mocking "
            "voice. The image carries the sneer. You are NOT making a "
            "new claim; you are quoting the dumb thing back at them.\n"
            "\n"
            "WORKED EXAMPLES:\n"
            "  • 'AcTuAlLy WoRkInG In OffIcE Is BeTtEr FoR cOlLaBoRaTiOn'\n"
            "  • 'It'S nOt LaYoFfS iT's RiGhTsIzInG'\n"
            "  • 'Ai WiLl FrEe Up EnGiNeErS fOr CrEaTiVe WoRk'\n"
            "  • 'OuR mOdEl WaSn'T tRaInEd On YoUr CoDe'\n"
            "\n"
            "AVOID — these patterns kill the joke (rewrite the captions; don't ship a meme that does these):\n"
            "  • The caption attacks your OWN position — the joke quotes "
            "the OPPONENT.\n"
            "  • The caption is a NEW take rather than a quote.\n"
            "  • You don't use alternating-case — the visual gag IS the "
            "cAsE.\n"
            "  • The position being mocked is actually defensible — joke "
            "needs the position to be obviously bad.\n"
            "\n"
            "CAPTION RULES: ≤ 14 words. Alternating-case (capitalize "
            "every other letter). The opponent's claim, quoted back."
        ),
    ),
    "evil_kermit": Template(
        template_id="evil_kermit",
        label="Evil Kermit (me to me)",
        download_url="https://i.imgflip.com/1e7ql7.jpg",
        filename="evil_kermit.jpg",
        boxes={
            "regular_kermit": CaptionBox(0.02, 0.05, 0.46, 0.30, max_words=10),
            "evil_kermit":    CaptionBox(0.52, 0.05, 0.46, 0.30, max_words=10),
        },
        voice_notes=(
            "Evil Kermit — regular Kermit looks at hooded 'Evil Kermit' "
            "version of himself. LEFT (regular): the responsible thing "
            "the persona MEANT to do. RIGHT (evil): the gremlin urge "
            "whispered by the hood.\n"
            "\n"
            "First-person voice. The joke is caving to the dumb impulse "
            "— evil Kermit always WINS, that's the form. The contrast is "
            "between adult intention and gremlin reality.\n"
            "\n"
            "WORKED EXAMPLES:\n"
            "  • regular 'I should write tests for this' / evil 'ship "
            "it on Friday afternoon'\n"
            "  • regular 'open the dishwasher and put dishes away' / "
            "evil 'leave them in the sink for 4 days'\n"
            "  • regular 'go to bed at a reasonable hour' / evil 'one "
            "more LeetCode problem'\n"
            "\n"
            "AVOID — these patterns kill the joke (rewrite the captions; don't ship a meme that does these):\n"
            "  • Evil side is responsible / reasonable — the gremlin "
            "MUST be the bad-but-tempting choice.\n"
            "  • Regular side isn't actually the right thing — must be "
            "the adult choice.\n"
            "  • Both sides are the same kind of impulse.\n"
            "\n"
            "CAPTION RULES: both ≤ 10 words. First-person voice. Evil "
            "side is shorter and more brazen."
        ),
    ),
    "two_buttons": Template(
        template_id="two_buttons",
        label="Two Buttons (Sweating Decision)",
        download_url="https://i.imgflip.com/1g8my4.jpg",
        filename="two_buttons.jpg",
        boxes={
            "button_left":  CaptionBox(0.10, 0.04, 0.40, 0.18, max_words=7),
            "button_right": CaptionBox(0.55, 0.16, 0.42, 0.18, max_words=7),
        },
        voice_notes=(
            "Two Buttons — sweating guy stuck between two red buttons. "
            "BUTTON_LEFT and BUTTON_RIGHT must be DIFFERENT options — "
            "both bad in their own way, OR a false choice that turns "
            "out to be the same underlying problem.\n"
            "\n"
            "The sweat is the joke: he can't pick because EITHER pick "
            "is awful. If both buttons say the same thing, the visual "
            "gag breaks (he wouldn't sweat — there's no choice).\n"
            "\n"
            "WORKED EXAMPLES:\n"
            "  • left 'ship the model with hallucinations' / right "
            "'miss the announcement window'\n"
            "  • left 'use Cursor and lose engineering judgment' / "
            "right 'decline Cursor and lose 30% velocity'\n"
            "  • left 'tell the truth about valuation' / right 'keep "
            "the valuation memo confidential'\n"
            "\n"
            "AVOID — these patterns kill the joke (rewrite the captions; don't ship a meme that does these):\n"
            "  • Both buttons have the SAME caption — the template "
            "needs two distinct labels (even if they turn out to be "
            "equivalent in effect).\n"
            "  • One button is obviously fine — no sweat = no joke.\n"
            "  • It's just a lopsided choice — use Trade Offer instead.\n"
            "\n"
            "CAPTION RULES: each ≤ 7 words. Both must be DIFFERENT "
            "labels naming DIFFERENT actions. Both should be problems."
        ),
    ),
    "distracted_bf": Template(
        template_id="distracted_bf",
        label="Distracted Boyfriend",
        download_url="https://i.imgflip.com/1ur9b0.jpg",
        filename="distracted_bf.jpg",
        boxes={
            "girlfriend":   CaptionBox(0.10, 0.62, 0.22, 0.10, max_words=6),
            "boyfriend":    CaptionBox(0.40, 0.02, 0.20, 0.10, max_words=4),
            "other_woman":  CaptionBox(0.70, 0.62, 0.25, 0.10, max_words=6),
        },
        voice_notes=(
            "Distracted Boyfriend — stock photo: boyfriend looks back "
            "at another woman while girlfriend reacts.\n"
            "  BOYFRIEND label = the persona / industry / role group.\n"
            "  GIRLFRIEND label = the boring-but-correct thing (what "
            "they should be paying attention to).\n"
            "  OTHER_WOMAN label = the flashy distraction (the new "
            "shiny thing).\n"
            "\n"
            "The joke is shameless betrayal of the right choice for "
            "novelty. Boyfriend looks back, that's the giveaway.\n"
            "\n"
            "WORKED EXAMPLES:\n"
            "  • bf 'engineers' / gf 'shipping a stable feature' / ow "
            "'rewriting the framework'\n"
            "  • bf 'VCs' / gf 'boring proven SaaS' / ow 'AI agent that "
            "promises everything'\n"
            "  • bf 'me' / gf 'open VS Code and write code' / ow 'open "
            "Cursor and ask for an entire app'\n"
            "\n"
            "AVOID — these patterns kill the joke (rewrite the captions; don't ship a meme that does these):\n"
            "  • Captions are abstract concepts ('argument analysis') "
            "rather than concrete things — gf and ow must be NAMED.\n"
            "  • Girlfriend / other-woman roles swapped — gf is always "
            "the right thing.\n"
            "  • Any caption over its word limit.\n"
            "  • There's no shameful temptation dynamic — the boyfriend "
            "should be visibly betraying the better option.\n"
            "\n"
            "CAPTION RULES: bf ≤ 4 words (just the persona/group label); "
            "gf ≤ 6 words (the right thing); ow ≤ 6 words (the "
            "distraction)."
        ),
    ),
    "this_is_fine": Template(
        template_id="this_is_fine",
        label="This is Fine (dog in burning room)",
        download_url="https://i.imgflip.com/wxica.jpg",
        filename="this_is_fine.jpg",
        boxes={
            # The original template is wide (580x282) with two speech bubbles —
            # split top into two short captions.
            "top":    CaptionBox(0.05, 0.05, 0.40, 0.30, max_words=8),
            "bottom": CaptionBox(0.05, 0.65, 0.40, 0.30, max_words=8),
        },
        voice_notes=(
            "This Is Fine (cartoon dog at table in burning room).\n"
            "  TOP bubble = what's burning / the catastrophe.\n"
            "  BOTTOM bubble = 'this is fine' (the literal phrase or a "
            "tight variant).\n"
            "\n"
            "The joke is denial of obvious disaster. The room is on "
            "fire — the dog is performing normalcy. Use ONLY when the "
            "trigger is genuinely catastrophic and the persona is "
            "putting on a brave face.\n"
            "\n"
            "WORKED EXAMPLES:\n"
            "  • top 'production is down' / bottom 'this is fine'\n"
            "  • top 'autonomous agent has 10000 tabs open' / bottom "
            "'this is fine'\n"
            "  • top 'CEO emailed the board our actual ARR' / bottom "
            "'this is completely fine'\n"
            "\n"
            "AVOID — these patterns kill the joke (rewrite the captions; don't ship a meme that does these):\n"
            "  • The situation isn't actually catastrophic — joke "
            "needs disaster.\n"
            "  • Bottom is replaced with elaborate prose — should be "
            "the literal phrase or 1-line variant.\n"
            "  • Persona is genuinely OK with what's happening — the "
            "joke is the FORCED CALM.\n"
            "\n"
            "CAPTION RULES: top ≤ 8 words (the disaster); bottom ≤ 8 "
            "words ('this is fine' or close variant)."
        ),
    ),
    "stonks": Template(
        template_id="stonks",
        label="Stonks (line goes up)",
        # 2026-05-08 fix: i.imgflip.com/2zo1ki.jpg actually returns the
        # Awkward Monkey Puppet template. The real Stonks template lives
        # at the high-quality URL below (memetemplate/186821996/stonks).
        download_url="https://i.imgflip.com/3388rw.png",
        filename="stonks.png",
        boxes={
            "caption": CaptionBox(0.03, 0.85, 0.94, 0.13, max_words=10),
        },
        voice_notes=(
            "Stonks — awkward CGI businessman in suit gestures at an "
            "upward-trending chart, the word 'STONKS' across it.\n"
            "\n"
            "Single caption. The joke is 'number go up', usually IRONIC "
            "— the metric going up is dumb, harmful, or absurd. The "
            "caption is most often JUST THE METRIC, no commentary.\n"
            "\n"
            "WORKED EXAMPLES:\n"
            "  • 'OpenAI litigation count'\n"
            "  • 'Twitter blocks per day'\n"
            "  • 'PMs per shipped feature'\n"
            "  • 'AI startups named after Greek letters'\n"
            "\n"
            "AVOID — these patterns kill the joke (rewrite the captions; don't ship a meme that does these):\n"
            "  • The metric going up is genuinely good news — Stonks "
            "demands irony.\n"
            "  • The caption is a take ('the stock market is broken "
            "because…') — should just NAME the dumb metric.\n"
            "  • No specific metric named.\n"
            "\n"
            "CAPTION RULES: ≤ 10 words. Often a 2-5 word noun phrase "
            "naming the metric. No editorial."
        ),
    ),
    "pointing_spidermen": Template(
        template_id="pointing_spidermen",
        label="Two Spider-Men Pointing at Each Other",
        download_url="https://i.imgflip.com/1tkjq9.jpg",
        filename="pointing_spidermen.jpg",
        boxes={
            "left_label":  CaptionBox(0.04, 0.05, 0.40, 0.18, max_words=6),
            "right_label": CaptionBox(0.56, 0.05, 0.40, 0.18, max_words=6),
        },
        voice_notes=(
            "Pointing Spider-Men — two Spider-Men in identical poses "
            "pointing at each other. Each label = a NAMED thing that "
            "presents as different from the other but is functionally "
            "the same.\n"
            "\n"
            "Both panels MUST name two distinct things. The joke is the "
            "REVEAL that they're equivalent. If one panel just labels "
            "'alt accounts' — that's not the joke (only one thing).\n"
            "\n"
            "WORKED EXAMPLES:\n"
            "  • left 'JavaScript' / right 'TypeScript'\n"
            "  • left 'OpenAI safety research' / right 'Anthropic "
            "marketing'\n"
            "  • left 'enterprise AI strategy' / right 'a Slack channel "
            "with one engineer'\n"
            "  • left 'the previous administration' / right 'the "
            "current administration'\n"
            "\n"
            "AVOID — these patterns kill the joke (rewrite the captions; don't ship a meme that does these):\n"
            "  • Both labels are the SAME thing or one labels itself — "
            "the joke needs two NAMED things that turn out equivalent.\n"
            "  • One is just a subset of the other.\n"
            "  • No meaningful 'supposed opposition' to subvert — "
            "joke needs the equivalence to be SURPRISING.\n"
            "\n"
            "CAPTION RULES: ≤ 6 words each. Two distinct named entities."
        ),
    ),
    "x_x_everywhere": Template(
        template_id="x_x_everywhere",
        label="X, X Everywhere (Buzz pointing at Woody clones)",
        download_url="https://i.imgflip.com/1ihzfe.jpg",
        filename="x_x_everywhere.jpg",
        boxes={
            "top":    CaptionBox(0.05, 0.05, 0.90, 0.18, max_words=8),
            "bottom": CaptionBox(0.05, 0.78, 0.90, 0.18, max_words=8),
        },
        voice_notes=(
            "X, X Everywhere (Buzz Lightyear) — Buzz gestures across a "
            "landscape full of identical Woody clones. The joke is "
            "saturation: this pattern has now infested the entire field.\n"
            "\n"
            "  TOP = the thing being pointed at (preamble or framing).\n"
            "  BOTTOM = the literal 'X, X EVERYWHERE' line, where X "
            "names the saturated thing.\n"
            "\n"
            "WORKED EXAMPLES:\n"
            "  • top 'AI startups in 2026' / bottom 'GPT wrappers, GPT "
            "wrappers everywhere'\n"
            "  • top 'every Substack since November' / bottom 'agentic "
            "AI explainers, agentic AI explainers everywhere'\n"
            "  • top 'tech twitter takes' / bottom 'directionally very "
            "bad, directionally very bad everywhere'\n"
            "\n"
            "AVOID — these patterns kill the joke (rewrite the captions; don't ship a meme that does these):\n"
            "  • Bottom isn't the 'X, X everywhere' shape.\n"
            "  • There's no actual saturation pattern to point at — "
            "needs to be a thing that's everywhere now.\n"
            "  • Pattern is one isolated instance, not a saturation.\n"
            "\n"
            "CAPTION RULES: top ≤ 8 words (the framing); bottom ≤ 8 "
            "words ('X, X EVERYWHERE' shape)."
        ),
    ),
    "woman_yelling_at_cat": Template(
        template_id="woman_yelling_at_cat",
        label="Woman Yelling at Cat",
        download_url="https://i.imgflip.com/345v97.jpg",
        filename="woman_yelling_at_cat.jpg",
        boxes={
            "yelling_woman": CaptionBox(0.02, 0.04, 0.46, 0.20, max_words=14),
            "smug_cat":      CaptionBox(0.52, 0.04, 0.46, 0.20, max_words=10),
        },
        voice_notes=(
            "Woman Yelling at Cat — two stitched images: yelling woman "
            "in red dress (left) vs smug white cat at table (right).\n"
            "\n"
            "  YELLING_WOMAN = the angry, sincere, often hysterical "
            "accusation.\n"
            "  SMUG_CAT = the unbothered, deadpan one-line reply that "
            "wins.\n"
            "\n"
            "The joke is the asymmetric energy: one side is panicking "
            "and emotional; the other is calm and right. The cat reply "
            "should be SHORT and devastating.\n"
            "\n"
            "WORKED EXAMPLES:\n"
            "  • yelling 'you can't deploy on Friday! you'll cause an "
            "outage and we'll all be paged!' / cat 'deployed it'\n"
            "  • yelling 'AI is going to destroy art and culture forever!' / "
            "cat 'made $40k selling lo-fi AI loops'\n"
            "  • yelling 'this isn't real engineering! you're just "
            "asking the model!' / cat 'shipped'\n"
            "\n"
            "AVOID — these patterns kill the joke (rewrite the captions; don't ship a meme that does these):\n"
            "  • Both sides are the same emotional register.\n"
            "  • Cat reply is long / explainy — should be a 1-line dunk.\n"
            "  • Yelling side isn't actually emotional / hysterical.\n"
            "  • Cat reply doesn't 'win' — it should make the woman's "
            "panic look small.\n"
            "\n"
            "CAPTION RULES: yelling ≤ 14 words (the panicked accusation, "
            "can be multiple clauses); cat ≤ 10 words (deadpan reply)."
        ),
    ),
    "is_this_a_pigeon": Template(
        template_id="is_this_a_pigeon",
        label="Is This a Pigeon? (anime butterfly)",
        download_url="https://i.imgflip.com/1o00in.jpg",
        filename="is_this_a_pigeon.jpg",
        boxes={
            "subject":    CaptionBox(0.02, 0.62, 0.40, 0.10, max_words=6),
            "butterfly":  CaptionBox(0.62, 0.10, 0.36, 0.10, max_words=6),
            "question":   CaptionBox(0.05, 0.85, 0.90, 0.13, max_words=12),
        },
        voice_notes=(
            "Is This a Pigeon — anime guy gestures at a butterfly with "
            "caption 'IS THIS A [misidentification]?'.\n"
            "\n"
            "  SUBJECT label (on the man) = the party making the "
            "category error.\n"
            "  BUTTERFLY label = the thing being misidentified.\n"
            "  QUESTION = the wrong identification, in 'is this X?' "
            "shape.\n"
            "\n"
            "The joke is a CATEGORY ERROR — the subject confidently "
            "labels something as a thing it isn't.\n"
            "\n"
            "WORKED EXAMPLES:\n"
            "  • subject 'VCs' / butterfly 'a 9-month gap in revenue' / "
            "question 'is this product-market fit?'\n"
            "  • subject 'engineers' / butterfly 'an agentic loop with "
            "500 LLM calls' / question 'is this AGI?'\n"
            "  • subject 'tech CEOs' / butterfly 'firing 10% of staff' / "
            "question 'is this efficiency?'\n"
            "\n"
            "AVOID — these patterns kill the joke (rewrite the captions; don't ship a meme that does these):\n"
            "  • Misidentification isn't actually wrong.\n"
            "  • All three slots aren't concrete and named.\n"
            "  • Question isn't 'is this X?' shape.\n"
            "\n"
            "CAPTION RULES: subject ≤ 6 words; butterfly ≤ 6 words; "
            "question 'is this X?' ≤ 12 words."
        ),
    ),
    # ── Three-panel sequential templates ──────────────────────────────────────
    "panik_kalm_panik": Template(
        template_id="panik_kalm_panik",
        label="Panik Kalm Panik (3-panel meme face)",
        download_url="https://i.imgflip.com/3qqcim.png",
        filename="panik_kalm_panik.png",
        boxes={
            "panik_top": CaptionBox(0.02, 0.02, 0.42, 0.30, max_words=10, align="left"),
            "kalm":      CaptionBox(0.02, 0.36, 0.42, 0.28, max_words=10, align="left"),
            "panik_bot": CaptionBox(0.02, 0.68, 0.42, 0.30, max_words=10, align="left"),
        },
        voice_notes=(
            "Panik Kalm Panik — 3-panel sequence of meme-face emotions.\n"
            "  PANEL 1 (panik): initial alarm at a problem.\n"
            "  PANEL 2 (kalm): reassuring counter-thought; the problem "
            "has a workaround / silver lining.\n"
            "  PANEL 3 (panik): a NEW twist makes things worse than "
            "panel 1 — the workaround was naïve.\n"
            "\n"
            "The kalm panel must directly REASSURE about the panik 1 "
            "concern. The panik 3 must be a NEW worse twist, not a "
            "restatement of panik 1.\n"
            "\n"
            "WORKED EXAMPLES:\n"
            "  • panik 'boss called a meeting' / kalm 'it's about a "
            "bonus' / panik 'the bonus is a Slack channel called "
            "#celebration'\n"
            "  • panik 'shipped a bug to prod' / kalm 'no users yet' / "
            "panik 'TechCrunch wrote about us this morning'\n"
            "  • panik 'CEO emailed the board' / kalm 'it's about Q4 "
            "results' / panik 'I sent the email'\n"
            "\n"
            "AVOID — these patterns kill the joke (rewrite the captions; don't ship a meme that does these):\n"
            "  • Middle panel is a separate thought — must REASSURE "
            "about panel 1.\n"
            "  • Third panel isn't a NEW twist — should reveal new "
            "information that breaks the reassurance.\n"
            "  • Three panels aren't on the same situation.\n"
            "\n"
            "CAPTION RULES: each ≤ 10 words. Same situation, three "
            "escalating beats."
        ),
    ),
    "left_exit_12": Template(
        template_id="left_exit_12",
        label="Left Exit 12 Off Ramp (car swerve)",
        download_url="https://i.imgflip.com/22bdq6.jpg",
        filename="left_exit_12.jpg",
        boxes={
            "main_road": CaptionBox(0.55, 0.10, 0.42, 0.16, max_words=8),
            "exit":      CaptionBox(0.05, 0.10, 0.42, 0.16, max_words=8),
            "car":       CaptionBox(0.30, 0.62, 0.42, 0.14, max_words=8),
        },
        voice_notes=(
            "Left Exit 12 Off Ramp — car swerves last-second onto the "
            "off-ramp at a freeway interchange.\n"
            "  MAIN_ROAD = the obviously-correct / responsible path.\n"
            "  EXIT = the tempting bad detour.\n"
            "  CAR = the entity (persona / industry / role) ditching "
            "the correct path.\n"
            "\n"
            "The joke is the visible swerve — the car is COMMITTING to "
            "the bad option in defiance of the correct one. Caption "
            "the car with WHO is doing this.\n"
            "\n"
            "WORKED EXAMPLES:\n"
            "  • main 'train your own model from scratch' / exit "
            "'fine-tune Llama' / car 'every startup with AI in the name'\n"
            "  • main 'rewrite the legacy module properly' / exit "
            "'vibe-code a v2 in Cursor' / car 'Friday afternoon energy'\n"
            "  • main 'ship the safety eval' / exit 'tweet the demo "
            "video' / car 'every frontier lab'\n"
            "\n"
            "AVOID — these patterns kill the joke (rewrite the captions; don't ship a meme that does these):\n"
            "  • Exit is genuinely the right path — joke needs the "
            "main road to be correct.\n"
            "  • Car isn't a NAMED entity — it's the WHO doing this.\n"
            "  • No temptation/responsibility dynamic.\n"
            "\n"
            "CAPTION RULES: each ≤ 8 words."
        ),
    ),
    "epic_handshake": Template(
        template_id="epic_handshake",
        label="Epic Handshake (two arms)",
        download_url="https://i.imgflip.com/28j0te.jpg",
        filename="epic_handshake.jpg",
        boxes={
            "left_arm":  CaptionBox(0.02, 0.04, 0.32, 0.20, max_words=6),
            "right_arm": CaptionBox(0.66, 0.04, 0.32, 0.20, max_words=6),
            "shake":     CaptionBox(0.20, 0.78, 0.60, 0.18, max_words=10),
        },
        voice_notes=(
            "Epic Handshake — two muscular arms shake hands.\n"
            "  LEFT_ARM = a faction.\n"
            "  RIGHT_ARM = the OPPOSED / unlikely-ally faction.\n"
            "  SHAKE = the surprising shared belief / behavior.\n"
            "\n"
            "Horseshoe-theory shape: two groups assumed to be enemies "
            "agree on something specific. The two arms must be "
            "GENUINELY OPPOSED — if they agree on basic things, the "
            "joke fails.\n"
            "\n"
            "WORKED EXAMPLES:\n"
            "  • left 'AI doomers' / right 'AI accelerationists' / "
            "shake 'shipping incomplete safety research'\n"
            "  • left 'Trump voters' / right 'Bernie voters' / shake "
            "'wanting to break the tech monopolies'\n"
            "  • left 'staff engineers' / right 'product managers' / "
            "shake 'hating standup'\n"
            "\n"
            "AVOID — these patterns kill the joke (rewrite the captions; don't ship a meme that does these):\n"
            "  • The two arms aren't actually OPPOSED — joke needs "
            "unlikely allies.\n"
            "  • Shake isn't a specific shared position.\n"
            "  • The two arms agree on basic things — no surprise.\n"
            "\n"
            "CAPTION RULES: arms ≤ 6 words each (named factions); shake "
            "≤ 10 words (specific shared position)."
        ),
    ),
    "trade_offer": Template(
        template_id="trade_offer",
        label="Trade Offer (i receive / you receive)",
        download_url="https://i.imgflip.com/54hjww.jpg",
        filename="trade_offer.jpg",
        boxes={
            "i_receive":   CaptionBox(0.04, 0.16, 0.46, 0.10, max_words=10, align="left"),
            "you_receive": CaptionBox(0.52, 0.16, 0.45, 0.10, max_words=10, align="left"),
        },
        voice_notes=(
            "Trade Offer — stock market guy holding two clipboards.\n"
            "  I_RECEIVE = what the speaker (usually a corporation / "
            "platform / power player) gets.\n"
            "  YOU_RECEIVE = what the other party (the user / employee / "
            "buyer) gets.\n"
            "\n"
            "The joke is BLATANT LOPSIDEDNESS — the deal must be "
            "obviously skewed in the speaker's favor. 'You receive' "
            "should be the visibly-raw end.\n"
            "\n"
            "WORKED EXAMPLES:\n"
            "  • i_receive 'your training data, prompts, and code' / "
            "you_receive 'an API rate-limited at $0.50/mo'\n"
            "  • i_receive '$200/month subscription' / you_receive "
            "'the same model that was free 6 months ago'\n"
            "  • i_receive '12-month vesting cliff and IP assignment' / "
            "you_receive 'a complimentary YC notebook'\n"
            "\n"
            "AVOID — these patterns kill the joke (rewrite the captions; don't ship a meme that does these):\n"
            "  • Deal is actually fair — joke needs blatant "
            "lopsidedness.\n"
            "  • Both sides are equivalent value.\n"
            "  • Either side isn't a concrete deliverable.\n"
            "\n"
            "CAPTION RULES: each ≤ 10 words. Both should describe "
            "concrete deliverables; 'you receive' should be obviously "
            "worse."
        ),
    ),
    "same_picture": Template(
        template_id="same_picture",
        label="They're the Same Picture (Pam, The Office)",
        download_url="https://i.imgflip.com/2za3u1.jpg",
        filename="same_picture.jpg",
        boxes={
            "left_label":  CaptionBox(0.05, 0.04, 0.40, 0.10, max_words=8),
            "right_label": CaptionBox(0.55, 0.04, 0.40, 0.10, max_words=8),
        },
        voice_notes=(
            "They're the Same Picture (Pam, The Office) — Pam holds up "
            "two photos that look identical, declaring 'they're the "
            "same picture'.\n"
            "\n"
            "  LEFT_LABEL = supposedly-thing-1\n"
            "  RIGHT_LABEL = supposedly-thing-2 (which Pam is asserting "
            "is identical to thing-1).\n"
            "\n"
            "The joke is the persona insisting two things people treat "
            "as distinct are functionally identical. Slightly different "
            "from Pointing Spider-Men: that's 'two opposed things "
            "secretly agree'; this is 'these two things are literally "
            "indistinguishable in practice'.\n"
            "\n"
            "WORKED EXAMPLES:\n"
            "  • left 'Cursor' / right 'Continue.dev'\n"
            "  • left 'GPT-5.5' / right 'GPT-5.6'\n"
            "  • left 'standup' / right 'people taking turns "
            "monologuing'\n"
            "\n"
            "AVOID — these patterns kill the joke (rewrite the captions; don't ship a meme that does these):\n"
            "  • The two things ARE meaningfully different — joke is "
            "comedic exaggeration but should ring true.\n"
            "  • You can't NAME the two things.\n"
            "  • Used for opposed positions — that's Pointing Spider-"
            "Men.\n"
            "\n"
            "CAPTION RULES: ≤ 8 words each. Two NAMED things you're "
            "asserting are identical."
        ),
    ),
    # ── Four-panel templates ──────────────────────────────────────────────────
    "expanding_brain": Template(
        template_id="expanding_brain",
        label="Expanding Brain (4 panels, increasing brain power)",
        download_url="https://i.imgflip.com/1jwhww.jpg",
        filename="expanding_brain.jpg",
        boxes={
            "panel_1": CaptionBox(0.02, 0.02, 0.45, 0.23, max_words=14, align="left"),
            "panel_2": CaptionBox(0.02, 0.27, 0.45, 0.23, max_words=14, align="left"),
            "panel_3": CaptionBox(0.02, 0.52, 0.45, 0.23, max_words=14, align="left"),
            "panel_4": CaptionBox(0.02, 0.77, 0.45, 0.21, max_words=14, align="left"),
        },
        voice_notes=(
            "Expanding Brain (a.k.a. Galaxy Brain) — 4 panels, brain "
            "glows progressively brighter. THE IRONY IS THE WHOLE JOKE: "
            "the brightest, most-galactic brain takes the MOST "
            "OVER-ENGINEERED / ABSURD / RIDICULOUS take, NOT the "
            "wisest-and-simplest take.\n"
            "\n"
            "Read this carefully — this is the most-misused template:\n"
            "  PANEL 1 (small brain) = the BASELINE / NORMAL way of "
            "doing the thing.\n"
            "  PANEL 2 = a slightly more elaborate / pretentious variant.\n"
            "  PANEL 3 = an over-engineered escalation.\n"
            "  PANEL 4 (galaxy brain) = TRANSCENDENT ABSURDITY — the "
            "most ridiculous, over-engineered, dumb-because-too-clever "
            "version. Panel 4 is the WORST option, dressed up as the "
            "smartest.\n"
            "\n"
            "If panel 4 is a SIMPLER / BETTER / MORE-MINIMAL option than "
            "panel 1, you have INVERTED the joke. The whole template is "
            "MOCKING the people who get progressively more elaborate.\n"
            "\n"
            "WORKED EXAMPLES:\n"
            "  • panel_1 'writing a function' / panel_2 'asking GPT to "
            "write the function' / panel_3 'asking GPT to write a spec "
            "for an agent that writes the function' / panel_4 'having 8 "
            "LLMs argue about the spec for 6 hours before any code is "
            "written'\n"
            "  • panel_1 'buying Bitcoin' / panel_2 'buying Bitcoin "
            "ETF' / panel_3 'shorting Bitcoin via options on the ETF' / "
            "panel_4 'explaining to your wife why rent money is gone'\n"
            "  • panel_1 'monitoring with Datadog' / panel_2 'building "
            "your own observability stack' / panel_3 'running an LLM to "
            "summarize the observability stack output' / panel_4 'hiring "
            "a second LLM to monitor the first LLM's summaries'\n"
            "\n"
            "AVOID — these patterns kill the joke (rewrite the captions; "
            "don't ship a meme that does these):\n"
            "  • Panel 4 is the SIMPLEST / BEST / MOST-MINIMAL option "
            "(e.g. 'just talk to people'). The brightest brain is the "
            "DUMBEST — never the wise minimalist take. Panel 4 must be "
            "MORE absurd / over-engineered / extravagant than panel 1, "
            "not less.\n"
            "  • Panels are different activities — must be variants of "
            "the same activity escalating.\n"
            "  • Linear improvement (panel 4 actually solves the "
            "problem) — joke requires the escalation to be RIDICULOUS, "
            "not progress.\n"
            "  • No clear escalation between panels.\n"
            "\n"
            "CAPTION RULES: ≤ 14 words each. STRICTLY escalating from "
            "baseline → absurd over-engineering. If you find yourself "
            "writing a SIMPLE, ELEGANT panel 4, you've inverted the "
            "template — pick a different template (Roll Safe is the "
            "right one for 'just do the simple thing' jokes)."
        ),
    ),
    "gru_plan": Template(
        template_id="gru_plan",
        label="Gru's Plan (4-panel, last panel is the bad realization)",
        download_url="https://i.imgflip.com/26jxvz.jpg",
        filename="gru_plan.jpg",
        boxes={
            "step_1": CaptionBox(0.31, 0.04, 0.20, 0.42, max_words=10, align="left"),
            "step_2": CaptionBox(0.81, 0.04, 0.20, 0.42, max_words=10, align="left"),
            "step_3": CaptionBox(0.31, 0.55, 0.20, 0.42, max_words=10, align="left"),
            "step_4": CaptionBox(0.81, 0.55, 0.20, 0.42, max_words=10, align="left"),
        },
        voice_notes=(
            "Gru's Plan — 4-panel comic: Gru presents a plan on a "
            "whiteboard. The 4th panel is Gru looking back at the SAME "
            "step 3 with a deflated face, realizing the flaw.\n"
            "\n"
            "  STEP 1: setup of the plan.\n"
            "  STEP 2: continuation.\n"
            "  STEP 3: the load-bearing flaw — stated plainly as if it "
            "were a normal step. THIS is where the doom enters.\n"
            "  STEP 4: VERBATIM REPEAT of step 3. (The visual gag is "
            "Gru re-reading it and panicking.)\n"
            "\n"
            "Step 4 MUST be identical to step 3 — that's the visual "
            "gag. If step 4 is something else, the template breaks.\n"
            "\n"
            "WORKED EXAMPLES:\n"
            "  • step_1 'OpenAI raises $40B at $300B valuation' / "
            "step_2 'spends $20B on compute' / step_3 'needs to 10x "
            "revenue in 18 months' / step_4 'needs to 10x revenue in "
            "18 months'\n"
            "  • step_1 'add tests' / step_2 'run them in CI' / step_3 "
            "'skip them when they fail' / step_4 'skip them when they "
            "fail'\n"
            "\n"
            "AVOID — these patterns kill the joke (rewrite the captions; don't ship a meme that does these):\n"
            "  • Step 4 isn't a verbatim repeat of step 3.\n"
            "  • The plan doesn't have a hidden flaw — step 3 must be "
            "the doom-step.\n"
            "  • All 4 steps are different.\n"
            "\n"
            "CAPTION RULES: each ≤ 10 words. Step 4 = step 3 verbatim."
        ),
    ),
    "anakin_padme": Template(
        template_id="anakin_padme",
        label="Anakin / Padme 4-Panel (escalating realization)",
        download_url="https://i.imgflip.com/5c7lwq.png",
        filename="anakin_padme.png",
        boxes={
            "anakin_say":    CaptionBox(0.02, 0.04, 0.46, 0.20, max_words=12, align="left"),
            "padme_smile":   CaptionBox(0.52, 0.04, 0.46, 0.20, max_words=12, align="left"),
            "anakin_silent": CaptionBox(0.02, 0.55, 0.46, 0.20, max_words=12, align="left"),
            "padme_dread":   CaptionBox(0.52, 0.55, 0.46, 0.20, max_words=12, align="left"),
        },
        voice_notes=(
            "Anakin / Padmé 4-panel ('For the better, right?') — 4 "
            "panels of dialogue.\n"
            "  ANAKIN_SAY (top-left): bold/ambiguous claim.\n"
            "  PADME_SMILE (top-right): hopeful 'right?' check, "
            "assuming Anakin meant it benignly.\n"
            "  ANAKIN_SILENT (bottom-left): no answer (often empty or "
            "'…' — Anakin gives no reassurance).\n"
            "  PADME_DREAD (bottom-right): SAME line as PADME_SMILE, "
            "now with growing horror as the implications land.\n"
            "\n"
            "The visual gag is Padmé repeating her question with the "
            "smile dying. Padmé's two captions MUST BE IDENTICAL "
            "(maybe with '…' on the dread one).\n"
            "\n"
            "WORKED EXAMPLES:\n"
            "  • anakin_say 'I'll automate the reporting layer' / "
            "padme_smile 'with code review, right?' / anakin_silent "
            "'…' / padme_dread 'with code review, right?'\n"
            "  • anakin_say 'I'm rewriting the auth service' / "
            "padme_smile 'with proper tests, right?' / anakin_silent "
            "'' / padme_dread 'with proper tests, right?'\n"
            "\n"
            "AVOID — these patterns kill the joke (rewrite the captions; don't ship a meme that does these):\n"
            "  • Padmé's two lines aren't identical — the visual gag "
            "is the repeat with growing dread.\n"
            "  • Anakin's claim isn't ambiguous-sounding — it must be "
            "innocuous on first hearing.\n"
            "  • The four panels don't form dialogue.\n"
            "\n"
            "CAPTION RULES: anakin lines ≤ 12 words; padme lines "
            "IDENTICAL between panels 2 and 4 (≤ 12 words)."
        ),
    ),
    "boardroom_meeting": Template(
        template_id="boardroom_meeting",
        label="Boardroom Meeting Suggestion (last guy thrown out)",
        download_url="https://i.imgflip.com/m78d.jpg",
        filename="boardroom_meeting.jpg",
        boxes={
            "executive_q":  CaptionBox(0.05, 0.04, 0.90, 0.16, max_words=14),
            "employee_a":   CaptionBox(0.05, 0.42, 0.42, 0.10, max_words=8, align="left"),
            "employee_b":   CaptionBox(0.05, 0.55, 0.42, 0.10, max_words=8, align="left"),
            "employee_c":   CaptionBox(0.05, 0.70, 0.42, 0.10, max_words=8, align="left"),
        },
        voice_notes=(
            "Boardroom Meeting Suggestion — suit guy at a high-rise "
            "boardroom asks a question; three employees answer; the "
            "third gets thrown out the window for the honest answer.\n"
            "\n"
            "  EXECUTIVE_Q = the question / prompt / brainstorm.\n"
            "  EMPLOYEE_A = a first plausible / safe answer.\n"
            "  EMPLOYEE_B = another reasonable answer.\n"
            "  EMPLOYEE_C = the politically-uncomfortable TRUTH (the "
            "one that gets you defenestrated).\n"
            "\n"
            "The joke is 'the only honest answer is the one nobody can "
            "say in the room'. Answer C must be the unsayable truth.\n"
            "\n"
            "WORKED EXAMPLES:\n"
            "  • exec 'anyone have ideas for boosting morale?' / a "
            "'more ping-pong tables' / b 'team offsite' / c 'a 30% "
            "raise'\n"
            "  • exec 'why did our model lose to DeepSeek?' / a "
            "'different RLHF strategy' / b 'data quality issues' / c "
            "'they had two engineers and we have 800 PMs'\n"
            "\n"
            "AVOID — these patterns kill the joke (rewrite the captions; don't ship a meme that does these):\n"
            "  • Answer C is just another normal answer — it MUST be "
            "the politically-uncomfortable truth.\n"
            "  • A and B are obviously wrong — they should look like "
            "valid corporate answers.\n"
            "  • No 'you're getting fired' energy on answer C.\n"
            "\n"
            "CAPTION RULES: exec_q ≤ 14 words; a/b/c ≤ 8 words each."
        ),
    ),
    # ── Single-caption reaction templates ─────────────────────────────────────
    "waiting_skeleton": Template(
        template_id="waiting_skeleton",
        label="Waiting Skeleton (waiting too long)",
        download_url="https://i.imgflip.com/2fm6x.jpg",
        filename="waiting_skeleton.jpg",
        boxes={
            "top":    CaptionBox(0.05, 0.04, 0.90, 0.18, max_words=10),
            "bottom": CaptionBox(0.05, 0.80, 0.90, 0.18, max_words=10),
        },
        voice_notes=(
            "Waiting Skeleton — skeleton sitting on a park bench, "
            "indicating they have died waiting.\n"
            "  TOP = what someone promised was coming soon.\n"
            "  BOTTOM = 'me waiting for it' / who is waiting (the "
            "skeleton on the bench).\n"
            "\n"
            "Use for promised-but-undelivered launches, features, or "
            "predictions. The wait must be LONG-ESTABLISHED — this "
            "isn't for things that will arrive on time.\n"
            "\n"
            "WORKED EXAMPLES:\n"
            "  • top 'Apple says AI features are coming this fall' / "
            "bottom 'iOS 18 users 4 years later'\n"
            "  • top 'GPT-5 will have agentic capabilities' / bottom "
            "'people who pre-paid for ChatGPT Pro'\n"
            "  • top 'self-driving by 2020 — Elon, 2016' / bottom "
            "'Tesla shareholders'\n"
            "\n"
            "AVOID — these patterns kill the joke (rewrite the captions; don't ship a meme that does these):\n"
            "  • Wait isn't long-established — joke needs visible "
            "delay.\n"
            "  • Promise is fake / strawman — must be a real "
            "announcement.\n"
            "  • Both panels describe different topics.\n"
            "\n"
            "CAPTION RULES: top ≤ 10 words (the promise); bottom ≤ 10 "
            "words (the waiter)."
        ),
    ),
}


def _ensure_template(template_id: str) -> Path:
    """Download the template image if not already cached.

    Tries httpx first (handles SSL correctly), falls back to curl. The
    template is then cached in data/media/templates/ permanently.
    """
    if template_id not in TEMPLATES:
        raise MemeSpecError(f"unknown template_id: {template_id!r}")
    t = TEMPLATES[template_id]
    path = TEMPLATE_DIR / t.filename
    if path.exists():
        return path
    # Try httpx
    try:
        import httpx
        with httpx.Client(timeout=30, follow_redirects=True) as client:
            r = client.get(
                t.download_url,
                headers={"User-Agent": "Mozilla/5.0 (compatible; ai-social-bot/0.1)"},
            )
            r.raise_for_status()
            path.write_bytes(r.content)
            return path
    except Exception:
        pass
    # Fall back to curl (always present on macOS, no Python SSL issues)
    import subprocess
    res = subprocess.run(
        ["curl", "-sL", "-A", "Mozilla/5.0", "-o", str(path), t.download_url],
        capture_output=True,
    )
    if res.returncode != 0 or not path.exists() or path.stat().st_size < 1000:
        path.unlink(missing_ok=True)
        raise MemeSpecError(
            f"failed to download template {template_id!r} from {t.download_url}: "
            f"{res.stderr.decode()[-200:]}"
        )
    # Validate it's actually an image — imgflip 404s return an HTML page that
    # otherwise satisfies the size check. The first bytes of every JPEG/PNG
    # have known magic numbers we can check cheaply.
    head = path.read_bytes()[:8]
    if not (head.startswith(b"\xff\xd8\xff")          # JPEG
            or head.startswith(b"\x89PNG\r\n\x1a\n")  # PNG
            or head.startswith(b"GIF8")):              # GIF
        path.unlink(missing_ok=True)
        raise MemeSpecError(
            f"template {template_id!r} url returned non-image content "
            f"(probably 404 / HTML): {t.download_url}"
        )
    return path


def _hash_spec(spec: dict) -> str:
    return hashlib.sha1(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]


def _draw_caption(draw, img_w: int, img_h: int, text: str,
                  box: CaptionBox, font_path: str = IMPACT):
    """Fit Impact-font text inside a CaptionBox, white-on-black-stroke."""
    from PIL import ImageFont
    text = (text or "").strip()
    if not text:
        return

    box_w = int(img_w * box.w_frac)
    box_h = int(img_h * box.h_frac)
    box_x = int(img_w * box.x_frac)
    box_y = int(img_h * box.y_frac)

    # Find largest size that fits in 1-3 lines
    best = None
    for size in range(int(box_h * 1.0), 14, -2):
        try:
            fnt = ImageFont.truetype(font_path, size)
        except Exception:
            fnt = ImageFont.truetype(HELVETICA, size)
        # greedy wrap
        words = text.split()
        lines: list[str] = []
        cur = ""
        for w in words:
            cand = (cur + " " + w).strip()
            bb = draw.textbbox((0, 0), cand, font=fnt, stroke_width=4)
            if bb[2] - bb[0] > box_w and cur:
                lines.append(cur)
                cur = w
            else:
                cur = cand
        if cur:
            lines.append(cur)
        if len(lines) > 3:
            continue
        line_h = int(size * 1.05)
        total_h = line_h * len(lines)
        if total_h > box_h:
            continue
        best = (fnt, lines, line_h, total_h)
        break
    if best is None:
        try:
            fnt = ImageFont.truetype(font_path, max(18, int(box_h * 0.25)))
        except Exception:
            fnt = ImageFont.truetype(HELVETICA, max(18, int(box_h * 0.25)))
        lines = [text]
        line_h = int(fnt.size * 1.05)
        total_h = line_h
        best = (fnt, lines, line_h, total_h)

    fnt, lines, line_h, total_h = best
    y = box_y + (box_h - total_h) // 2
    for line in lines:
        bb = draw.textbbox((0, 0), line, font=fnt, stroke_width=4)
        lw = bb[2] - bb[0]
        if box.align == "center":
            x = box_x + (box_w - lw) // 2
        else:
            x = box_x
        draw.text((x, y), line, font=fnt, fill=box.color_rgb,
                  stroke_width=5, stroke_fill=box.stroke_rgb)
        y += line_h


def render_meme(spec: dict, *, out_path: Path | None = None) -> Path:
    """Render a meme image from a media_spec. Returns the output PNG path."""
    if spec.get("kind") != "meme":
        raise MemeSpecError("kind must be 'meme'")
    template_id = spec.get("template_id")
    if template_id not in TEMPLATES:
        raise MemeSpecError(f"unknown template_id {template_id!r}; supported: {sorted(TEMPLATES)}")

    captions = spec.get("captions") or {}
    template = TEMPLATES[template_id]

    # Ensure we have a caption for every required box; allow extras to be ignored.
    missing = [k for k in template.boxes if k not in captions]
    if missing:
        raise MemeSpecError(
            f"template {template_id!r} requires captions for: {missing}"
        )

    template_path = _ensure_template(template_id)

    from PIL import Image, ImageDraw
    img = Image.open(template_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    for box_name, box in template.boxes.items():
        text = captions.get(box_name, "")
        _draw_caption(draw, img.width, img.height, str(text or ""), box)

    if out_path is None:
        out_path = OUT_DIR / f"meme_{_hash_spec(spec)}.png"
    img.save(out_path, quality=92)
    return out_path


def template_catalog_for_prompt() -> str:
    """Render the template catalog for the friction prompt.

    Returns a CONDENSED single-line-per-template view: id, label, slots,
    and a short shape description extracted from voice_notes (first
    sentence). Detailed voice_notes (worked examples, AVOID lists,
    caption rules) live in the full TEMPLATES dict and can be fetched
    by render_template_voice_notes(template_id) when needed.

    Why condensed: the full voice_notes catalog is ~35K chars across 31
    templates. Showing all of that makes the friction model paranoid and
    over-paranoid PASS-rates result. The condensed view gives the model
    enough to PICK a template; once chosen, full voice_notes are shown.
    """
    lines = []
    for t in TEMPLATES.values():
        slot_names = ", ".join(t.boxes.keys())
        # Pull the first 1-2 sentences of voice_notes as the shape hint —
        # everything before the first blank line break.
        first_block = t.voice_notes.split("\n\n", 1)[0].strip()
        # Cap at ~280 chars so the per-template line stays scannable.
        if len(first_block) > 280:
            first_block = first_block[:277].rstrip() + "…"
        lines.append(
            f"- {t.template_id}  [{slot_names}]\n"
            f"    {first_block}"
        )
    return "\n".join(lines)


def render_template_voice_notes(template_id: str) -> str:
    """Return the full voice_notes block for a single template — for the
    friction prompt's caption-writing stage AFTER a template has been
    picked. Use this when injecting full guidance for the chosen template.
    """
    if template_id not in TEMPLATES:
        return ""
    t = TEMPLATES[template_id]
    slot_names = ", ".join(t.boxes.keys())
    return (
        f"TEMPLATE: {t.template_id} — {t.label}\n"
        f"REQUIRED SLOTS: {slot_names}\n"
        f"\n"
        f"{t.voice_notes}"
    )


# ── Body-leak detection ───────────────────────────────────────────────────────
#
# The friction model occasionally writes template-pick reasoning into the
# framing line ("pointing_spidermen works here", "let me use drake", etc.)
# instead of into the MEDIA_SPEC where it belongs. Detect those leaks and
# return a kill reason; caller (friction parser) downgrades the DRAFT to PASS.

_LEAK_PHRASE_RE = re.compile(
    r"\b(works here|fits (this|here)|is the (right|best) (template|meme|fit|choice)|"
    r"is a good (fit|choice)|seems like a (good|natural) fit|let me (use|try|pick)|"
    r"i'?ll (use|go with|pick)|(template|meme) (id|choice)|media[_\s]?spec|captions?:)\b",
    re.IGNORECASE,
)
# Slug-style names — single-token underscore_phrases that aren't normal English.
_SLUG_RE = re.compile(r"\b[a-z]+(?:_[a-z]+){1,4}\b")
# Reasonable English-meme-name fragments that wouldn't appear in tweet copy.
_FORBIDDEN_FRAGMENTS = (
    "drake template", "drake meme", "drake hotline",
    "two buttons", "distracted boyfriend",
    "buff doge", "cheems",
    "tuxedo winnie", "winnie the pooh meme",
    "always has been astronaut",
    "change my mind meme", "crowder",
    "one does not simply", "boromir",
    "ancient aliens guy", "tsoukalos",
    "futurama fry meme", "not sure if",
    "hide the pain harold",
    "roll safe", "think about it meme",
    "surprised pikachu",
    "mocking spongebob",
    "evil kermit",
    "pointing spider", "spider-men pointing", "spidermen pointing",
    "x x everywhere", "buzz lightyear meme",
    "woman yelling", "smug cat",
    "is this a pigeon", "anime butterfly",
    "panik kalm", "kalm panik",
    "left exit 12", "off ramp meme",
    "epic handshake meme",
    "trade offer meme",
    "same picture meme", "they're the same picture",
    "expanding brain", "galaxy brain meme",
    "gru's plan", "grus plan",
    "anakin padme", "anakin and padme",
    "boardroom meeting", "throw out the window",
    "waiting skeleton",
    "this is fine meme", "burning room",
    "stonks meme", "line goes up meme",
)


def body_leak_reason(body: str) -> str | None:
    """Return a reason string if `body` looks like template-pick reasoning
    leaked from the MEDIA_SPEC step. Returns None when the body looks clean.

    Caller convention: a non-None return means the framing line is corrupted
    and the draft should be downgraded to PASS.
    """
    if not body:
        return None
    text = body.strip()
    if not text:
        return None
    lower = text.lower()
    # Direct mention of a template_id slug
    for slug in TEMPLATES:
        # Match the slug itself, also allow common typo variants where the
        # model swaps separators (pointing_spidermen → pointer_spidermen,
        # spider-men, spidermen, spiderman_pointing).
        norm = slug.replace("_", r"[_\s-]?")
        if re.search(rf"\b{norm}\b", lower):
            return f"body mentions template_id {slug!r}"
    # Reasoning-leak phrases
    if _LEAK_PHRASE_RE.search(lower):
        return "body contains template-pick reasoning phrasing"
    # Forbidden English fragments naming a meme by template name
    for frag in _FORBIDDEN_FRAGMENTS:
        if frag in lower:
            return f"body names a meme template ({frag!r})"
    # Stray slug-shaped tokens — a real tweet almost never contains
    # underscore_words. If the model wrote one, it's almost certainly a
    # template_id leak we didn't enumerate.
    for m in _SLUG_RE.findall(lower):
        # Allow common URL-y or technical exceptions only if they appear
        # alongside a space-separated context (e.g. inside a quoted url).
        if "/" in lower or "http" in lower:
            continue
        return f"body contains slug-shaped token {m!r}"
    return None


__all__ = ["render_meme", "MemeSpecError", "TEMPLATES",
           "template_catalog_for_prompt", "body_leak_reason"]
