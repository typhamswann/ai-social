"""One-shot: regenerate persona.md for the 50 lifeworld-test personas.

Reads author_ids from data/eval/lifeworld50_author_ids.txt and re-runs
generate_persona on each via the existing parallel runner — but bypassing
the resume-skip check (we've already deleted persona.md to enable that).
"""
from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from world_context import config, storage
from world_context.personas import generate as gen


def main() -> None:
    author_ids = [l.strip() for l in (ROOT / "data" / "eval" / "lifeworld50_author_ids.txt").read_text().splitlines() if l.strip()]
    print(f"Regenerating {len(author_ids)} personas …")

    config.load_env()
    cfg = config.settings()

    # Pre-fetch bundles (sequential — fast)
    with storage.connect() as con:
        bundles = []
        for aid in author_ids:
            b = gen._gather_author_corpus(con, aid)
            if b and b.get("samples"):
                bundles.append(b)
            else:
                print(f"  ⚠ no samples for {aid}")
    print(f"  fetched {len(bundles)} valid bundles")

    # DeepSeek-reasoner — fast + cheap, ~95% Sonnet quality on long-form
    # persona docs (per the project model comparison).
    model = "deepseek-reasoner"
    print(f"  model: {model}, concurrency: 8")
    t0 = time.time()
    results = asyncio.run(
        gen._run_openai_parallel(
            bundles, model, cfg.deepseek_api_key, concurrency=8,
            base_url="https://api.deepseek.com/v1",
        )
    )
    elapsed = time.time() - t0
    n_ok = sum(1 for r in results if r.get("status") == "ok")
    n_err = sum(1 for r in results if r.get("status") == "error")
    print(f"\nDone in {elapsed:.0f}s — {n_ok} ok, {n_err} errors")


if __name__ == "__main__":
    main()
