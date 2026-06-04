"""Classify the 1,056 source Twitter handles in personas_twitter/ by
(ethnicity, gender, account_type). Aggregate into a distribution we'll
blend with the default to weight the avatar / name pipeline.

Cost: ~$1 of Haiku-4.5 (1,056 calls × ~$0.001).

Output: data/source_demographics.json
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORKSPACE))

from world_context import anthropic_client, config as wc_config  # noqa: E402

import duckdb

PDIR = WORKSPACE / "personas_twitter"
DUCKDB_PATH = WORKSPACE / "data" / "world_context.duckdb"
OUT_PATH = WORKSPACE / "data" / "source_demographics.json"

HAIKU_MODEL = "claude-haiku-4-5-20251001"
# Haiku 4.5 Bedrock pricing per 1M tokens
HAIKU_IN = 1.0
HAIKU_OUT = 5.0


SYSTEM_PROMPT = """You are classifying a Twitter (X) account by likely identity for a research project. You will see the handle and a few recent posts. Return JSON ONLY with these fields:

  "ethnicity":   one of: "white European", "East Asian", "South Asian", "Black",
                 "Latino", "Middle Eastern", "Southeast Asian", "mixed-race",
                 "unclear"
  "gender":      one of: "man", "woman", "nonbinary", "unclear"
  "account_type": one of: "individual", "brand_org", "anon"
  "notes":       a short string with the strongest evidence for the call

Rules:
  - "individual" = a real-person account posting in first person about their own work / life
  - "brand_org" = a company, publication, project, or org account
  - "anon" = an individual but presenting as a persona without revealing demographic identity (e.g. a faceless lowercase handle posting about tech with no personal info)
  - If the handle and posts give NO clue about ethnicity or gender, return "unclear" — DO NOT guess to fill in.
  - Prefer "unclear" over speculative classification.

Output JSON only — no markdown fences, no commentary.
"""


def gather_signal(con, handle: str, n: int = 5) -> dict:
    rows = con.execute(
        """
        SELECT i.body FROM items i
        JOIN sources s ON s.source_id = i.source_id
        WHERE s.platform='twitter' AND lower(i.author_handle) = ?
          AND length(coalesce(i.body,'')) > 30
        ORDER BY i.published_at DESC
        LIMIT ?
        """,
        [handle, n],
    ).fetchall()
    posts = [r[0][:300] for r in rows]
    return {"handle": handle, "posts": posts}


def classify_one(signal: dict) -> dict:
    handle = signal["handle"]
    posts = signal.get("posts") or []
    if not posts:
        return {"handle": handle, "ethnicity": "unclear", "gender": "unclear",
                "account_type": "unclear", "notes": "no posts"}
    user_text = (
        f"HANDLE: @{handle}\n\nRECENT POSTS:\n"
        + "\n---\n".join(f"  {p}" for p in posts[:5])
        + "\n\nClassify."
    )
    try:
        client = anthropic_client.get_client()
        resp = client.messages.create(
            model=anthropic_client.resolve_model(HAIKU_MODEL),
            max_tokens=300,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_text}],
        )
        text = (resp.content[0].text if resp.content else "").strip()
        if text.startswith("```"):
            import re
            text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.MULTILINE)
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            import re
            m = re.search(r"\{.*\}", text, re.DOTALL)
            parsed = json.loads(m.group(0)) if m else {}
        usage = {
            "in":  getattr(resp.usage, "input_tokens", 0),
            "out": getattr(resp.usage, "output_tokens", 0),
        }
        return {
            "handle": handle,
            "ethnicity":    parsed.get("ethnicity", "unclear"),
            "gender":       parsed.get("gender", "unclear"),
            "account_type": parsed.get("account_type", "unclear"),
            "notes":        parsed.get("notes", ""),
            "usage": usage,
        }
    except Exception as e:
        return {"handle": handle, "status": "error", "error": repr(e)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    wc_config.load_env()

    # Collect handles
    handles = []
    for p in PDIR.iterdir():
        if not p.is_dir():
            continue
        mp = p / "members.json"
        if not mp.exists():
            continue
        try:
            m = json.loads(mp.read_text())
            if not m:
                continue
            h = (m[0].get("known_handles") or {}).get("twitter")
            if h:
                handles.append(h.lower())
        except Exception:
            continue
    handles = list(dict.fromkeys(handles))  # dedup, preserve order
    if args.limit:
        handles = handles[: args.limit]
    print(f"classifying {len(handles)} source handles via {HAIKU_MODEL}")

    # Gather signal in one DB pass
    con = duckdb.connect(str(DUCKDB_PATH), read_only=True)
    signals = [gather_signal(con, h) for h in handles]
    con.close()

    # Classify in parallel
    results = []
    total_in = total_out = 0
    with cf.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futures = {ex.submit(classify_one, s): s for s in signals}
        for i, fut in enumerate(cf.as_completed(futures), 1):
            r = fut.result()
            if "usage" in r:
                total_in += r["usage"]["in"]
                total_out += r["usage"]["out"]
            results.append(r)
            if i % 50 == 0 or i == len(signals):
                cost = total_in / 1e6 * HAIKU_IN + total_out / 1e6 * HAIKU_OUT
                print(f"  [{i}/{len(signals)}]  in={total_in:,} out={total_out:,} ${cost:.4f}")

    # Aggregate
    from collections import Counter
    eth = Counter(); gen = Counter(); acc = Counter()
    for r in results:
        eth[r.get("ethnicity", "unclear")] += 1
        gen[r.get("gender", "unclear")] += 1
        acc[r.get("account_type", "unclear")] += 1
    n = len(results)
    eth_dist = {k: v / n for k, v in eth.items()}
    gen_dist = {k: v / n for k, v in gen.items()}
    acc_dist = {k: v / n for k, v in acc.items()}

    cost = total_in / 1e6 * HAIKU_IN + total_out / 1e6 * HAIKU_OUT
    out = {
        "n_classified": n,
        "model": HAIKU_MODEL,
        "ethnicity_dist": eth_dist,
        "gender_dist": gen_dist,
        "account_type_dist": acc_dist,
        "cost_usd": round(cost, 4),
        "per_handle": results,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\n== source pool demographics (n={n}) ==")
    print("ethnicity:")
    for k, v in sorted(eth.most_common()):
        print(f"  {k:<22} {v:>4} ({100*v/n:.1f}%)")
    print("gender:")
    for k, v in gen.most_common():
        print(f"  {k:<22} {v:>4} ({100*v/n:.1f}%)")
    print("account_type:")
    for k, v in acc.most_common():
        print(f"  {k:<22} {v:>4} ({100*v/n:.1f}%)")
    print(f"\ntotal cost: ${cost:.4f}")
    print(f"saved to {OUT_PATH}")


if __name__ == "__main__":
    main()
