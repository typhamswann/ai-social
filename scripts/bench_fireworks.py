"""Benchmark Fireworks AI's hosted Qwen2.5-14B-Instruct for our actual
persona-generation workload. Pure cost+throughput test against a sampling of
our real bundles. Doesn't touch the running RunPod batch.

This uses the BASE model (not our fine-tune) since LoRA-addon setup is a
separate flow. The throughput numbers transfer — Fireworks's LoRA-augmented
inference runs at roughly the same speed as their base model serving.

Run:
    FIREWORKS_API_KEY=fw_... PERSONA_DIR=personas_twitter \\
    .venv/bin/python scripts/bench_fireworks.py --n 10 --concurrency 5
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import duckdb
import httpx

from world_context.personas import generate as gen


FIREWORKS_BASE = "https://api.fireworks.ai/inference/v1"
# Fireworks no longer offers Qwen2.5-14B-Instruct serverless. We benchmark
# kimi-k2p6 (small Kimi, similar 14B-ish class) to gauge their infra speed.
MODEL = "accounts/fireworks/models/kimi-k2p6"

# Fireworks pricing for the chosen model. Update from
# https://fireworks.ai/pricing if these change.
PRICE_INPUT_PER_M = 0.20   # $/M input tokens (placeholder)
PRICE_OUTPUT_PER_M = 0.80  # $/M output tokens (placeholder)


def _format_topic_summary(td):
    if not td: return "n/a"
    return ", ".join(f"cluster {k} ({v})" for k, v in
                      sorted(td.items(), key=lambda kv: -kv[1])[:8])

def _format_source_summary(sd):
    if not sd: return "n/a"
    return ", ".join(f"{k} ({v})" for k, v in
                      sorted(sd.items(), key=lambda kv: -kv[1])[:12])

def _format_samples(samples):
    out = []
    for s in samples:
        title = s.get("title") or ""
        body = s.get("body") or ""
        marker = f"[{s['id']}] ({s.get('platform','?')}/{s.get('type','?')})"
        out.append(f"{marker} TITLE: {title}\nBODY: {body}\n" if title else f"{marker} {body}\n")
    return "\n".join(out)


def build_user_text(bundle):
    return gen.PERSONA_USER_TEMPLATE.format(
        n_samples=len(bundle["samples"]),
        primary_platform_name=bundle["primary_platform"],
        topic_summary=_format_topic_summary(bundle.get("topic_dist") or {}),
        source_summary=_format_source_summary(bundle.get("source_dist") or {}),
        platform_summary=", ".join(f"{p} ({n})" for p, n in (bundle.get("item_breakdown") or {}).items()),
        n_total_items=bundle["total_items"],
        n_primary_items=bundle["primary_item_count"],
        time_span=bundle["time_span"],
        samples=_format_samples(bundle["samples"]),
    )


async def gen_one(client, api_key, bundle, sem, *, max_tokens=5120):
    user_text = build_user_text(bundle)
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": gen.PERSONA_SYSTEM_BLOCK},
            {"role": "user", "content": user_text},
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
    }
    headers = {"Authorization": f"Bearer {api_key}",
               "Content-Type": "application/json"}
    async with sem:
        t0 = time.time()
        t_first = None
        text_parts = []
        usage = {}
        try:
            async with client.stream("POST",
                                      f"{FIREWORKS_BASE}/chat/completions",
                                      json=payload, headers=headers,
                                      timeout=600) as r:
                if r.status_code >= 400:
                    body = (await r.aread()).decode("utf-8", "replace")[:400]
                    return {"status": "error", "code": r.status_code,
                            "body": body, "handle": bundle["handle"]}
                async for line in r.aiter_lines():
                    if not line or not line.startswith("data: "):
                        continue
                    data = line[6:]
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                    except Exception:
                        continue
                    choices = chunk.get("choices") or []
                    if choices:
                        delta = choices[0].get("delta") or {}
                        c = delta.get("content")
                        if c:
                            if t_first is None:
                                t_first = time.time()
                            text_parts.append(c)
                    u = chunk.get("usage")
                    if u:
                        usage = u
        except Exception as e:
            return {"status": "error", "error": repr(e), "handle": bundle["handle"]}

    text = "".join(text_parts)
    elapsed = time.time() - t0
    ttft = (t_first - t0) if t_first else None
    decode_time = (time.time() - t_first) if t_first else 0
    return {
        "status": "ok",
        "handle": bundle["handle"],
        "input_tokens": usage.get("prompt_tokens", 0),
        "output_tokens": usage.get("completion_tokens", 0),
        "ttft_s": ttft,
        "decode_s": decode_time,
        "total_s": elapsed,
        "response_chars": len(text),
        "tok_per_s_decode": (usage.get("completion_tokens", 0) / max(0.001, decode_time)),
    }


async def main_async(args):
    # Pre-fetch N bundles
    print("Pre-fetching bundles…")
    con = duckdb.connect(args.db, read_only=True)
    existing_pids = {d.name for d in gen.PERSONA_DIR.iterdir()
                     if d.is_dir() and (d / "members.json").exists()}
    rows = con.execute(
        "SELECT author_id FROM candidate_authors "
        "WHERE primary_platform = 'twitter' AND primary_item_count >= 30 "
        "ORDER BY primary_item_count DESC"
    ).fetchall()
    fresh = [r[0] for r in rows if f"p_{r[0][:12]}" not in existing_pids]
    bundles = []
    for aid in fresh[:args.n * 2]:  # over-pick in case of skips
        b = gen._gather_author_corpus(con, aid)
        if b and b.get("samples"):
            bundles.append(b)
        if len(bundles) >= args.n:
            break
    print(f"  {len(bundles)} bundles ready")

    print(f"\nFireworks model: {MODEL}")
    print(f"  pricing assumed: ${PRICE_INPUT_PER_M}/M input  ${PRICE_OUTPUT_PER_M}/M output")
    print(f"\nFiring {len(bundles)} concurrent requests (sem={args.concurrency})…")
    sem = asyncio.Semaphore(args.concurrency)
    t0 = time.time()
    async with httpx.AsyncClient() as client:
        results = await asyncio.gather(*(gen_one(client, args.api_key, b, sem,
                                                  max_tokens=args.max_tokens)
                                          for b in bundles))
    wall = time.time() - t0

    ok = [r for r in results if r.get("status") == "ok"]
    err = [r for r in results if r.get("status") == "error"]
    print(f"\n=== results ===")
    print(f"  wall: {wall:.1f}s  ok: {len(ok)}  err: {len(err)}")
    if err:
        print(f"  first error: {json.dumps(err[0])[:400]}")
    if ok:
        in_tok = sum(r["input_tokens"] for r in ok)
        out_tok = sum(r["output_tokens"] for r in ok)
        chars = sum(r["response_chars"] for r in ok)
        ttfts = [r["ttft_s"] for r in ok if r["ttft_s"]]
        dec_rates = [r["tok_per_s_decode"] for r in ok if r["tok_per_s_decode"]]
        total_s_list = sorted(r["total_s"] for r in ok)

        print(f"  total tokens: in={in_tok}  out={out_tok}")
        print(f"  response chars total: {chars:,}  mean: {chars/len(ok):.0f}")
        print(f"  per-req wall:  min={min(total_s_list):.1f}s  "
              f"median={total_s_list[len(total_s_list)//2]:.1f}s  "
              f"max={max(total_s_list):.1f}s")
        if ttfts:
            print(f"  TTFT:          mean={sum(ttfts)/len(ttfts):.2f}s")
        if dec_rates:
            print(f"  per-seq decode rate: mean={sum(dec_rates)/len(dec_rates):.1f} tok/s")
        print(f"  AGGREGATE throughput: {out_tok/max(0.1,wall):.0f} out_tok/s")
        print(f"  rate: {len(ok)/max(0.1,wall):.3f} personas/s")

        cost = (in_tok / 1_000_000) * PRICE_INPUT_PER_M + (out_tok / 1_000_000) * PRICE_OUTPUT_PER_M
        print(f"\n  cost ({len(ok)} personas): ${cost:.4f}")
        print(f"  cost / persona:    ${cost/len(ok):.5f}")
        print(f"  extrapolated cost for 3000 personas: ${3000 * (cost/len(ok)):.2f}")
        print(f"  extrapolated cost for 100k personas: ${100000 * (cost/len(ok)):.0f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--concurrency", type=int, default=5)
    p.add_argument("--max-tokens", type=int, default=5120)
    p.add_argument("--db", default="data/world_context.duckdb")
    args = p.parse_args()
    args.api_key = os.environ.get("FIREWORKS_API_KEY")
    if not args.api_key:
        raise SystemExit("FIREWORKS_API_KEY must be set")
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
