"""Run the new friction prompt + comedy_check pipeline on real
(persona, item) pairs from v4 to see what the new pipeline produces.

For each test pair, prints:
  - the OLD v4 output (what the user labeled BAD)
  - the NEW friction output (with the ABSURD_SCENE-only image_post genre)
  - the comedy_check verdict on the new output

This is a qualitative gut-check — does the new pipeline produce
better drafts, or just empty drafts?
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from world_context import storage
from world_context.engagement.comedy_check import run_comedy_check
from world_context.engagement.friction import run_friction_prompt


# v4 triggers to retest (persona_id, item_id, old_draft, old_archetype)
TEST_PAIRS = [
    {
        "persona_id": "p_10cd0f0cc147",
        "item_id": "1968195175ccee28da52e6f9589a95213374439e",
        "old_draft": "argument analysis vs. argument generation",
        "old_archetype": "COMPARISON",
        "old_label": "BAD (user)",
        "genre": "image_post",
    },
    {
        "persona_id": "p_b5b4741873af",
        "item_id": "417586a1bd7eaa5d3db1f0fea4c3e5c52ecb8881",
        "old_draft": "every AI lab's compute acquisition strategy rn",
        "old_archetype": "ABSURD_SCENE",
        "old_label": "BAD (user)",
        "genre": "image_post",
    },
    {
        "persona_id": "p_b5b4741873af",
        "item_id": "90e6f18b834332cca3c7b73ef32b075dd7623ae0",
        "old_draft": "a graph with one data point and a ruler",
        "old_archetype": "COMPARISON",
        "old_label": "BAD (user)",
        "genre": "image_post",
    },
    # Re-run a meme_post case too (template shape mismatch failure)
    {
        "persona_id": "p_ae114f563591",
        "item_id": "e43e4c843cb95c4bdd9d5bdb69759b869855d6d8",
        "old_draft": "(meme_post drafted but no media_spec → killed)",
        "old_archetype": "(meme_post)",
        "old_label": "v4 killed (no spec)",
        "genre": "meme_post",
    },
    # The original Home Depot hit — gold standard. Should still produce
    # SOMETHING (DRAFT) under the new rules; if it now PASSes, the gate
    # is too tight.
    {
        "persona_id": "p_09971bc99022",
        "item_id": "fa2fa31ebff59264ba1d94f5e17c8df958e799da",
        "old_draft": "one prompt one model is just walking up to a random guy at Home Depot and asking him to build you a house",
        "old_archetype": "ABSURD_SCENE",
        "old_label": "GOLD (Home Depot, GOOD)",
        "genre": "image_post",
    },
    # Fresh meme-fertile triggers — does the new pipeline produce
    # anything good when there IS something good available?
    {
        "persona_id": "p_09971bc99022",  # disconcision (Home-Depot persona)
        "item_id": "e8ad0bb0b1d1",       # Intel 174% stock rise / dot-com
        "old_draft": "(no v4 baseline — fresh trigger)",
        "old_archetype": "(fresh)",
        "old_label": "FRESH",
        "genre": "image_post",
    },
    {
        "persona_id": "p_09971bc99022",
        "item_id": "2c5a0bc1a982",       # NRO "AI explainability major concern"
        "old_draft": "(no v4 baseline — fresh trigger)",
        "old_archetype": "(fresh)",
        "old_label": "FRESH",
        "genre": "image_post",
    },
    {
        "persona_id": "p_001c07e09e20",  # DMV-Embedded Tech Skeptic w/ memes
        "item_id": "e8ad0bb0b1d1",       # Intel 174% stock rise / dot-com
        "old_draft": "(no v4 baseline — fresh trigger)",
        "old_archetype": "(fresh)",
        "old_label": "FRESH",
        "genre": "meme_post",
    },
]


def load_persona(pid: str) -> dict:
    base = Path("personas") / pid
    out = {"persona_id": pid}
    pmd = base / "persona.md"
    if pmd.exists():
        out["persona_md"] = pmd.read_text()[:6000]
    samples = base / "samples.jsonl"
    out["target_medium_samples"] = []
    out["elsewhere_samples"] = []
    if samples.exists():
        for line in samples.read_text().splitlines():
            try:
                r = json.loads(line)
            except Exception:
                continue
            body = (r.get("body") or "").strip()
            if not body:
                continue
            platform = (r.get("source_id") or "").split(":", 1)[0]
            if platform in ("twitter", "bluesky"):
                out["target_medium_samples"].append(body)
            else:
                out["elsewhere_samples"].append(body)
    out["title"] = pid
    return out


def load_item(item_id: str) -> dict:
    """Load an item by id. Allows id prefixes (≥10 chars) for convenience."""
    with storage.connect(read_only=True) as conn:
        rows = conn.execute(
            "SELECT item_id, source_id, title, body, url, published_at FROM items WHERE item_id = ?",
            [item_id],
        ).fetchall()
        if not rows and len(item_id) >= 10:
            rows = conn.execute(
                "SELECT item_id, source_id, title, body, url, published_at FROM items WHERE item_id LIKE ? || '%' LIMIT 1",
                [item_id],
            ).fetchall()
    if not rows:
        return {}
    cols = ["item_id", "source_id", "title", "body", "url", "published_at"]
    item = dict(zip(cols, rows[0]))
    return item


def run_one(pair: dict, model: str) -> None:
    print("=" * 78)
    print(f"PERSONA: {pair['persona_id']}")
    print(f"ITEM:    {pair['item_id'][:16]}…")
    print(f"OLD ({pair['old_label']}, archetype={pair['old_archetype']}):")
    print(f"  draft: {pair['old_draft']!r}")
    print()

    persona = load_persona(pair["persona_id"])
    item = load_item(pair["item_id"])
    if not item:
        print(f"  [item not found in DB — skipping]\n")
        return
    title_text = item.get("title") or ""
    body_preview = (item.get("body") or "")[:160]
    print(f"TRIGGER source: {item.get('source_id')}")
    print(f"TRIGGER title:  {title_text[:140]!r}")
    print(f"TRIGGER body:   {body_preview!r}")
    print()

    # Run friction with the NEW image_post rules (ABSURD_SCENE only).
    # Frame C because image_post is always Frame C.
    fd = run_friction_prompt(
        persona_md=persona.get("persona_md", ""),
        persona_title=persona["title"],
        elsewhere_samples=persona["elsewhere_samples"],
        target_medium_samples=persona["target_medium_samples"],
        platform_exemplars="(none)",
        archetype_anchors_block="",
        register_directive="",
        stance_memory_block="",
        cluster_context_block="",
        fact_pool_block="",
        today_events_block="",
        named_cast_block="",
        item=item,
        genre_id=pair.get("genre", "image_post"),
        frame="C",
        model=model,
    )

    print(f"NEW friction decision: {fd.decision}")
    raw = (fd.raw_response or "")[:500]
    print(f"  raw_response: {raw!r}")
    if fd.decision == "DRAFT":
        print(f"  framing: {fd.reason_or_draft!r}")
        if fd.media_spec:
            ms = fd.media_spec
            print(f"  archetype: {ms.get('archetype')}")
            print(f"  concept: {(ms.get('concept') or '')[:500]}")
            if ms.get("alt_text"):
                print(f"  alt_text: {ms['alt_text']!r}")
        else:
            print("  (no media_spec emitted)")
    else:
        print(f"  reason: {fd.reason_or_draft[:300]!r}")
    print()


def main() -> None:
    import os
    model = os.environ.get("FRICTION_MODEL", "claude-opus-4-5-20250929")
    # Default to deepseek-reasoner if no Anthropic key is configured.
    from world_context import config
    config.load_env()
    cfg = config.settings()
    if not (os.environ.get("ANTHROPIC_API_KEY") or
            getattr(cfg, "anthropic_api_key", None)):
        from world_context.engagement.friction import _anthropic_api_key
        if not _anthropic_api_key():
            model = "deepseek-reasoner"
    print(f"Using friction model: {model}\n")

    for pair in TEST_PAIRS:
        try:
            run_one(pair, model)
        except Exception as e:
            print(f"  [ERROR: {type(e).__name__}: {e}]\n")


if __name__ == "__main__":
    main()
