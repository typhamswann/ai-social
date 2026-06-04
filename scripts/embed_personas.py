"""
Compute a single embedding vector per persona from their writing samples.

For each persona dir under personas/<id>/:
  1. Read samples.jsonl (persona's archetype-defining writing)
  2. Take top N samples (first N to keep it fast and stable)
  3. Concatenate body text (title + body for non-Twitter; body-only for tweets)
  4. Embed via Voyage (voyage-3-lite, same model as item_embeddings — same vector space)
  5. Cache to personas/<id>/persona_embedding.json (a list of 512 floats)

This vector represents the persona's interests in the same embedding space as
items, so cosine similarity over `item_embeddings` becomes a "feed for you"
retrieval path independent of the source-subscription filter.

Run once after persona generation; recompute only when persona docs change.

Usage:
  python scripts/embed_personas.py [--max-samples 10] [--concurrency 16]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

import httpx

from world_context import config


def gather_persona_text(persona_dir: Path, max_samples: int = 10, max_chars_per_sample: int = 400) -> str:
    """Build the embedding-input text for one persona."""
    pmd = persona_dir / "persona.md"
    sjsonl = persona_dir / "samples.jsonl"
    parts = []
    # Lead with persona doc summary (first ~400 chars for the archetype signal)
    if pmd.exists():
        parts.append(pmd.read_text()[:600])
    # Then samples (writing voice + topic)
    if sjsonl.exists():
        for line in sjsonl.read_text().splitlines()[:max_samples]:
            try:
                row = json.loads(line)
            except Exception:
                continue
            txt = ""
            t = row.get("title")
            b = row.get("body") or row.get("text") or ""
            if t and b:
                txt = f"{t}\n{b}"
            else:
                txt = t or b
            if txt:
                parts.append(txt[:max_chars_per_sample])
    return "\n\n".join(parts)[:8000]  # cap total at 8K chars (~2K tokens)


async def voyage_embed_batch(client: httpx.AsyncClient, api_key: str, texts: list[str]) -> list[list[float]] | None:
    payload = {"input": texts, "model": "voyage-3-lite", "input_type": "document"}
    headers = {"Authorization": f"Bearer {api_key}"}
    for attempt in range(5):
        try:
            r = await client.post("https://api.voyageai.com/v1/embeddings",
                                   json=payload, headers=headers, timeout=60)
            if r.status_code == 200:
                data = r.json()
                return [d["embedding"] for d in sorted(data["data"], key=lambda x: x["index"])]
            if r.status_code == 429 or 500 <= r.status_code < 600:
                await asyncio.sleep(min(30.0, 2 ** attempt))
                continue
            print(f"  HTTP {r.status_code}: {r.text[:200]}")
            return None
        except Exception as e:
            if attempt == 4:
                print(f"  err: {e!r}")
                return None
            await asyncio.sleep(2 ** attempt)
    return None


async def main_async(persona_dirs: list[Path], batch_size: int, concurrency: int,
                     max_samples: int, force: bool):
    config.load_env()
    cfg = config.settings()
    if not cfg.voyage_api_key:
        raise RuntimeError("VOYAGE_API_KEY not configured")

    # Filter to those needing embedding
    if force:
        targets = persona_dirs
    else:
        targets = [d for d in persona_dirs if not (d / "persona_embedding.json").exists()]
    print(f"Total personas: {len(persona_dirs)}, needing embed: {len(targets)}")
    if not targets:
        return {"embedded": 0}

    # Build all texts
    print("Gathering sample text…")
    texts = [gather_persona_text(d, max_samples=max_samples) for d in targets]
    avg_len = sum(len(t) for t in texts) / max(1, len(texts))
    print(f"  avg input chars per persona: {avg_len:.0f}")

    # Batch into voyage requests
    batches: list[tuple[list[Path], list[str]]] = []
    for i in range(0, len(targets), batch_size):
        batches.append((targets[i:i+batch_size], texts[i:i+batch_size]))
    print(f"  {len(batches)} batches of size {batch_size}")

    sem = asyncio.Semaphore(concurrency)
    embedded = 0
    failed = 0
    total_tokens = 0
    t0 = time.time()
    lock = asyncio.Lock()

    async with httpx.AsyncClient(timeout=60) as client:
        async def one(batch_idx: int, dirs: list[Path], texts: list[str]):
            nonlocal embedded, failed, total_tokens
            async with sem:
                vecs = await voyage_embed_batch(client, cfg.voyage_api_key, texts)
            if vecs is None or len(vecs) != len(dirs):
                async with lock:
                    failed += len(dirs)
                return
            for d, v in zip(dirs, vecs):
                (d / "persona_embedding.json").write_text(json.dumps(v))
            async with lock:
                embedded += len(dirs)
                # rough estimate of tokens
                total_tokens += sum(max(1, len(t) // 4) for t in texts)
                if embedded % 200 < batch_size or embedded == len(targets):
                    elapsed = time.time() - t0
                    rate = embedded / max(elapsed, 0.1)
                    eta = (len(targets) - embedded) / max(rate, 0.1)
                    print(f"  {embedded}/{len(targets)} ({rate:.0f}/s, ETA {eta:.0f}s, ~{total_tokens} tokens)", flush=True)

        await asyncio.gather(*[one(i, d, t) for i, (d, t) in enumerate(batches)])

    elapsed = time.time() - t0
    cost = total_tokens / 1_000_000 * 0.02
    print(f"\nDone. Embedded {embedded}/{len(targets)} ({failed} failed) in {elapsed:.0f}s")
    print(f"Estimated cost: ${cost:.4f}")
    return {"embedded": embedded, "failed": failed, "cost_usd": cost}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-samples", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=64,
                    help="texts per Voyage call (max 128)")
    ap.add_argument("--concurrency", type=int, default=8,
                    help="parallel voyage requests")
    ap.add_argument("--force", action="store_true",
                    help="recompute even if persona_embedding.json exists")
    args = ap.parse_args()

    # Honor PERSONA_DIR env var so this script can target the Twitter pool
    # (personas_twitter/) or any other pool directory.
    import os
    persona_root = Path(os.environ.get("PERSONA_DIR", "personas"))
    persona_dirs = sorted([d for d in persona_root.iterdir()
                           if d.is_dir() and (d / "persona.md").exists()])
    asyncio.run(main_async(persona_dirs, args.batch_size, args.concurrency,
                            args.max_samples, args.force))


if __name__ == "__main__":
    main()
