"""
Embedding pass — fills items.embedding for items lacking one.

Provider auto-routed by --provider (default: voyage when VOYAGE_API_KEY is set,
else openai). Both providers write into the same item_embeddings table; the
embedding column is FLOAT[] (untyped array), so different dims coexist row-by-row.
Don't mix providers in the same item_embeddings table — drop the table first if
switching, or the cosine math downstream will break.

Providers:
  voyage-3-lite       512d   $0.02/M tokens   (Voyage AI; recommended)
  voyage-3            1024d  $0.06/M tokens   (Voyage AI; higher quality)
  text-embedding-3-large  3072d  $0.13/M       (OpenAI)
  text-embedding-3-small  1536d  $0.02/M       (OpenAI)

Items are ranked by published_at DESC so the most recent are embedded first if
we run out of budget.

Run:  python -m world_context.embed [--provider voyage|openai] [--model X] [--limit N] [--max-cost USD]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from datetime import datetime, timezone
from typing import Iterator

import httpx
from openai import OpenAI, AsyncOpenAI

from . import config, storage


# Per-provider pricing + spec. Keys are model names; default is set by _resolve_provider.
PROVIDER_SPECS: dict[str, dict] = {
    "voyage-3-lite":           {"provider": "voyage", "dim": 512,  "price_per_m": 0.02, "max_batch": 128},
    "voyage-3":                {"provider": "voyage", "dim": 1024, "price_per_m": 0.06, "max_batch": 128},
    "voyage-3-large":          {"provider": "voyage", "dim": 1024, "price_per_m": 0.18, "max_batch": 128},
    "text-embedding-3-large":  {"provider": "openai", "dim": 3072, "price_per_m": 0.13, "max_batch": 100},
    "text-embedding-3-small":  {"provider": "openai", "dim": 1536, "price_per_m": 0.02, "max_batch": 100},
}

# Defaults — overridden by CLI / run_embed args. Voyage-3-lite is the cheap default
# when the key is present.
DEFAULT_VOYAGE_MODEL = "voyage-3-lite"
DEFAULT_OPENAI_MODEL = "text-embedding-3-large"

# Mutated by run_embed() so module-level helpers know which model + price to use.
EMBED_MODEL = DEFAULT_OPENAI_MODEL
EMBED_DIM = 3072
PRICE_PER_M_TOKENS = 0.13


def _items_needing_embedding(con, limit: int | None) -> list[tuple[str, str, str | None, str]]:
    """Return (item_id, title, body, source_id), recent first.

    Embeddings live in a separate `item_embeddings` table — DuckDB FLOAT[] PK UPDATEs
    crash fatally if stored on items directly. So we LEFT JOIN.
    """
    con.execute("""
        CREATE TABLE IF NOT EXISTS item_embeddings (
            item_id TEXT PRIMARY KEY,
            embedding FLOAT[],
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    # Filter at SQL level. Three filters:
    #   1. Skip items where both title and body are empty/short — Voyage
    #      rejects empty strings with HTTP 400 and kills the whole batch.
    #   2. Skip already-embedded items (LEFT JOIN gate).
    #   3. Recency filter: only embed items published or captured within
    #      the last EMBED_MAX_AGE_DAYS days (default 7). The engagement
    #      pipeline's stream gate is 24h, so embedding older items is
    #      wasted spend — they'd never reach a persona stream anyway.
    #      Override the default via the EMBED_MAX_AGE_DAYS env var if
    #      you actually need to clear a historical backlog.
    import os as _os
    max_age_days = int(_os.environ.get("EMBED_MAX_AGE_DAYS", "7"))
    sql = (
        "SELECT i.item_id, i.title, i.body, i.source_id FROM items i "
        "LEFT JOIN item_embeddings e ON i.item_id = e.item_id "
        "WHERE e.item_id IS NULL "
        "  AND (LENGTH(COALESCE(i.title, '')) + LENGTH(COALESCE(i.body, ''))) >= 20 "
        f"  AND (i.published_at >= now() - INTERVAL '{max_age_days} days' "
        f"       OR i.captured_at >= now() - INTERVAL '{max_age_days} days') "
        "ORDER BY i.published_at DESC NULLS LAST"
    )
    if limit:
        sql += f" LIMIT {int(limit)}"
    rows = con.execute(sql).fetchall()
    return rows


def _text_for_item(title: str | None, body: str | None) -> str:
    """The string we embed. Title first (high signal), then a body slice. Truncated to
    ~3000 chars (~750 tokens) so a 100-batch call stays under context limits and keeps
    embedding cost predictable."""
    title = (title or "").strip()
    body = (body or "").strip()
    if title and body:
        text = f"{title}\n\n{body}"
    else:
        text = title or body
    return text[:3000]


def embed_batch(client: OpenAI, texts: list[str]) -> list[list[float]] | None:
    if not texts:
        return []
    try:
        resp = client.embeddings.create(model=EMBED_MODEL, input=texts)
        return [d.embedding for d in resp.data]
    except Exception as e:
        print(f"[embed] batch failed: {e!r}")
        return None


def estimate_token_count(texts: list[str]) -> int:
    """Rough token estimate: 1 token ≈ 4 chars (conservative for English)."""
    return sum(max(1, len(t) // 4) for t in texts)


async def _async_embed_batch(client: AsyncOpenAI, texts: list[str], retries: int = 3) -> list[list[float]] | None:
    for attempt in range(retries):
        try:
            resp = await client.embeddings.create(model=EMBED_MODEL, input=texts)
            return [d.embedding for d in resp.data]
        except Exception as e:
            if attempt == retries - 1:
                print(f"[embed] batch failed after {retries} retries: {e!r}")
                return None
            await asyncio.sleep(2 ** attempt)
    return None


async def _async_voyage_embed_batch(client: httpx.AsyncClient, api_key: str,
                                     model: str, texts: list[str],
                                     retries: int = 7) -> tuple[list[list[float]] | None, int]:
    """Voyage embeddings via REST. Returns (vectors, total_tokens). Tokens=0 on failure.

    Retry up to `retries` times with exponential + jittered backoff. Voyage
    returns 429 on burst rate limits; we want to wait it out, not give up.
    """
    import random
    payload = {"input": texts, "model": model, "input_type": "document"}
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    for attempt in range(retries):
        try:
            r = await client.post("https://api.voyageai.com/v1/embeddings",
                                   json=payload, headers=headers, timeout=120)
            if r.status_code == 200:
                data = r.json()
                vecs = [d["embedding"] for d in sorted(data["data"], key=lambda x: x["index"])]
                tokens = data.get("usage", {}).get("total_tokens", 0)
                return vecs, tokens
            # 429 rate limit / 5xx server error — back off and retry
            if r.status_code == 429 or 500 <= r.status_code < 600:
                # Use Retry-After if present, else exponential w/ jitter
                ra = r.headers.get("Retry-After")
                if ra and ra.isdigit():
                    backoff = float(ra)
                else:
                    backoff = min(60.0, (2 ** attempt) + random.uniform(0, 2))
                if attempt == retries - 1:
                    print(f"[embed-voyage] gave up after {retries}, last status={r.status_code}")
                    return None, 0
                await asyncio.sleep(backoff)
                continue
            # 4xx other than 429: probably permanent (bad request, auth)
            print(f"[embed-voyage] HTTP {r.status_code}: {r.text[:200]}")
            return None, 0
        except (httpx.TimeoutException, httpx.ConnectError, httpx.ReadError) as e:
            if attempt == retries - 1:
                print(f"[embed-voyage] {type(e).__name__} after {retries} retries")
                return None, 0
            await asyncio.sleep(min(60.0, (2 ** attempt) + random.uniform(0, 2)))
        except Exception as e:
            if attempt == retries - 1:
                print(f"[embed-voyage] unexpected error after {retries}: {e!r}")
                return None, 0
            await asyncio.sleep(min(60.0, (2 ** attempt) + random.uniform(0, 2)))
    return None, 0


async def _async_run(rows: list, batch_size: int, concurrency: int, total_to_embed: int) -> dict:
    """Run embed at high parallelism by writing each batch to a parquet shard.

    DuckDB INSERT of FLOAT[N] vectors at the per-row API is ~8/s — that's the bottleneck,
    not the embedding API. We sidestep it by writing each completed batch to a parquet
    shard on disk; the final bulk-import via COPY is fast.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq
    from pathlib import Path
    cfg = config.settings()
    spec = PROVIDER_SPECS[EMBED_MODEL]
    provider = spec["provider"]
    if provider == "voyage":
        if not cfg.voyage_api_key:
            raise RuntimeError("VOYAGE_API_KEY not configured")
        client = httpx.AsyncClient(timeout=60)
    else:
        client = AsyncOpenAI(api_key=cfg.openai_api_key)
    sem = asyncio.Semaphore(concurrency)

    shard_dir = Path("data/_embed_shards")
    shard_dir.mkdir(parents=True, exist_ok=True)
    # Clean previous run's shards
    for old in shard_dir.glob("*.parquet"):
        old.unlink()

    result_box = {"embedded": 0, "actual_tokens": 0, "failed_batches": 0}
    t0 = time.time()
    write_lock = asyncio.Lock()

    async def fetch_one(batch_idx: int, batch_rows: list):
        async with sem:
            # Build (id, text) pairs and drop ones with empty/very-short text.
            # Voyage rejects whole batches containing empty strings (HTTP 400),
            # so we MUST filter at the per-batch level too — even if SQL-level
            # filter misses a corner case, the batch-level filter saves the
            # other 127 items from being lost.
            pairs = [(r[0], _text_for_item(r[1], r[2])) for r in batch_rows]
            pairs = [(i, t) for i, t in pairs if t and len(t) >= 5]
            if not pairs:
                return
            ids = [p[0] for p in pairs]
            texts = [p[1] for p in pairs]
            if provider == "voyage":
                vectors, exact_tokens = await _async_voyage_embed_batch(
                    client, cfg.voyage_api_key, EMBED_MODEL, texts)
            else:
                vectors = await _async_embed_batch(client, texts)
                exact_tokens = 0
            if vectors is None or len(vectors) != len(ids):
                result_box["failed_batches"] += 1
                return
            tokens = exact_tokens or sum(max(1, len(t) // 4) for t in texts)
            # Write shard. pyarrow.write_table is much faster than DuckDB INSERT for arrays.
            tbl = pa.table({"item_id": ids, "embedding": vectors})
            # The lock is just to avoid filename clashes; writes themselves are independent
            async with write_lock:
                pq.write_table(tbl, shard_dir / f"batch_{batch_idx:06d}.parquet")
                result_box["embedded"] += len(ids)
                result_box["actual_tokens"] += tokens
                if result_box["embedded"] % 1000 < batch_size:
                    elapsed = time.time() - t0
                    rate = result_box["embedded"] / max(elapsed, 0.1)
                    eta = (total_to_embed - result_box["embedded"]) / max(rate, 0.1)
                    print(f"  embedded {result_box['embedded']}/{total_to_embed} "
                          f"({rate:.0f}/s, ETA {eta:.0f}s, failed_batches={result_box['failed_batches']})", flush=True)

    fetch_tasks = [
        asyncio.create_task(fetch_one(i // batch_size, rows[i:i + batch_size]))
        for i in range(0, len(rows), batch_size)
    ]
    await asyncio.gather(*fetch_tasks)

    # Bulk-load shards into DuckDB via COPY
    print(f"\n  Bulk-loading {result_box['embedded']} vectors from {shard_dir}…", flush=True)
    t_load = time.time()
    with storage.connect() as con:
        con.execute("""CREATE TABLE IF NOT EXISTS item_embeddings (
            item_id TEXT PRIMARY KEY, embedding FLOAT[],
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )""")
        con.execute(
            "INSERT INTO item_embeddings(item_id, embedding) "
            f"SELECT item_id, embedding FROM read_parquet('{shard_dir}/*.parquet') "
            "ON CONFLICT(item_id) DO UPDATE SET embedding = excluded.embedding"
        )
        con.commit()
    print(f"  bulk-load took {time.time() - t_load:.1f}s", flush=True)

    return result_box


def run_embed(*, limit: int | None = None, max_cost_usd: float = 5.0,
              batch_size: int = 100, concurrency: int = 8,
              model: str | None = None,
              dry_run: bool = False) -> dict:
    cfg = config.settings()

    # Resolve model: explicit > voyage if key set > openai default
    if model is None:
        model = DEFAULT_VOYAGE_MODEL if cfg.voyage_api_key else DEFAULT_OPENAI_MODEL
    if model not in PROVIDER_SPECS:
        raise RuntimeError(f"unknown embedding model: {model}")
    spec = PROVIDER_SPECS[model]
    if spec["provider"] == "voyage" and not cfg.voyage_api_key:
        raise RuntimeError("VOYAGE_API_KEY required for voyage models")
    if spec["provider"] == "openai" and not cfg.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY required for openai models")

    # Mutate module globals so async helpers see the right model + price
    global EMBED_MODEL, EMBED_DIM, PRICE_PER_M_TOKENS
    EMBED_MODEL = model
    EMBED_DIM = spec["dim"]
    PRICE_PER_M_TOKENS = spec["price_per_m"]

    print(f"Embedding model: {EMBED_MODEL} (provider={spec['provider']}, dim={EMBED_DIM}, "
          f"${PRICE_PER_M_TOKENS}/M tokens)")

    storage.init_schema()
    with storage.connect() as con:
        rows = _items_needing_embedding(con, limit)
    total_to_embed = len(rows)
    if not total_to_embed:
        print("No items need embedding.")
        return {"embedded": 0, "cost_usd": 0.0}

    all_texts = [_text_for_item(t, b) for _, t, b, _ in rows]
    est_tokens = estimate_token_count(all_texts)
    est_cost = est_tokens / 1_000_000 * PRICE_PER_M_TOKENS
    print(f"Items needing embedding: {total_to_embed}")
    print(f"Estimated tokens:        {est_tokens:,}")
    print(f"Estimated cost:          ${est_cost:.4f}")
    print(f"Max-cost cap:            ${max_cost_usd:.2f}")
    print(f"Concurrency:             {concurrency} parallel batches of {batch_size}")

    if est_cost > max_cost_usd:
        print(f"[embed] estimate ${est_cost:.4f} exceeds cap ${max_cost_usd:.2f}; refusing.")
        return {"embedded": 0, "cost_usd": 0.0, "blocked": True}
    if dry_run:
        return {"embedded": 0, "cost_usd": 0.0, "dry_run": True, "estimated_cost": est_cost}

    result = asyncio.run(_async_run(rows, batch_size, concurrency, total_to_embed))
    actual_cost = result["actual_tokens"] / 1_000_000 * PRICE_PER_M_TOKENS
    print(f"\nDone. Embedded {result['embedded']}/{total_to_embed} items "
          f"({result['failed_batches']} failed batches)")
    print(f"Actual tokens (estimated): {result['actual_tokens']:,}")
    print(f"Actual cost (estimated):   ${actual_cost:.4f}")
    return {"embedded": result["embedded"], "cost_usd": actual_cost}


def main() -> None:
    parser = argparse.ArgumentParser(description="Embed items.")
    parser.add_argument("--limit", type=int, default=None,
                        help="Max items to embed (default: all unembedded)")
    parser.add_argument("--max-cost", type=float, default=5.0,
                        help="Refuse if estimated cost exceeds USD this (default 5.00)")
    parser.add_argument("--batch", type=int, default=100, help="Batch size (default 100)")
    parser.add_argument("--concurrency", type=int, default=8,
                        help="Number of parallel embed calls (default 8)")
    parser.add_argument("--model", default=None,
                        help=f"Embedding model. Default: voyage-3-lite if VOYAGE_API_KEY set, "
                             f"else text-embedding-3-large. Known: {list(PROVIDER_SPECS.keys())}")
    parser.add_argument("--dry-run", action="store_true", help="Estimate only, don't call API")
    args = parser.parse_args()
    run_embed(limit=args.limit, max_cost_usd=args.max_cost,
              batch_size=args.batch, concurrency=args.concurrency,
              model=args.model, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
