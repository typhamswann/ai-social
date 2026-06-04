#!/usr/bin/env python3
"""
Manual walk-through of the persona pipeline for ONE cluster + ONE author.

Shows each stage's actual data for cluster_id=1499 (worldbuilding/RPG SE archetype),
focused on author "PipperChip" (316 worldbuilding posts).

Stages walked:
  1. The cluster row (members, primary platforms)
  2. The candidate_authors row for PipperChip
  3. The author_fingerprints row
  4. _gather_author_corpus output (samples + topic/source/platform summary)
  5. The formatted prompt (truncated for display)
  6. (optional) Actually call DeepSeek to generate the persona doc

Usage:
  python scripts/walkthrough_one_cluster.py            # stops at step 5 (no API call)
  python scripts/walkthrough_one_cluster.py --generate # runs deepseek + writes persona.md
  python scripts/walkthrough_one_cluster.py --cluster 1611 --author 0 # different cluster/member
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import duckdb
from world_context.config import DUCKDB_PATH


def banner(s: str) -> None:
    print()
    print("=" * 78)
    print(f"  {s}")
    print("=" * 78)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cluster", type=int, default=1499)
    parser.add_argument("--author", type=int, default=None,
                        help="Index into the cluster's author list (default: pick highest item count)")
    parser.add_argument("--generate", action="store_true",
                        help="Actually call deepseek to generate the persona doc")
    parser.add_argument("--model", default="deepseek-chat")
    args = parser.parse_args()

    con = duckdb.connect(str(DUCKDB_PATH), read_only=True)

    # ── STEP 1 — the cluster ──
    banner(f"STEP 1 — cluster {args.cluster}")
    row = con.execute(
        "SELECT cluster_id, member_count, author_ids, primary_platforms FROM persona_clusters WHERE cluster_id=?",
        [args.cluster],
    ).fetchone()
    if not row:
        sys.exit(f"cluster {args.cluster} not found")
    cid, n_members, aids_json, plats_json = row
    aids = json.loads(aids_json)
    plats = json.loads(plats_json)
    print(f"  cluster_id          : {cid}")
    print(f"  member_count        : {n_members}")
    print(f"  primary_platforms   : {plats}")
    print(f"  author_ids          : {aids[:6]}... ({len(aids)} total)" if len(aids) > 6 else f"  author_ids          : {aids}")

    # Look up the canonical handles + corpus sizes
    members = con.execute(
        f"""
        SELECT author_id, canonical_handle, primary_platform, primary_item_count, total_items, item_breakdown
        FROM candidate_authors WHERE author_id IN ({','.join(['?']*len(aids))})
        ORDER BY primary_item_count DESC
        """,
        aids,
    ).fetchall()
    print()
    print("  members (sorted by item count):")
    for i, (aid, handle, pp, pc, tc, ib) in enumerate(members):
        marker = " ← chosen" if (args.author is None and i == 0) or args.author == i else ""
        print(f"    [{i:>2}] {handle[:32]:32s}  primary={pp:14s} items={pc:>5}  breakdown={ib}{marker}")

    # Pick the chosen author
    chosen_idx = args.author if args.author is not None else 0
    if chosen_idx >= len(members):
        sys.exit(f"author index {chosen_idx} out of range (cluster has {len(members)} members)")
    chosen = members[chosen_idx]
    chosen_aid = chosen[0]
    chosen_handle = chosen[1]

    # ── STEP 2 — candidate_authors row ──
    banner(f"STEP 2 — candidate_authors row for {chosen_handle}")
    full = con.execute(
        """
        SELECT author_id, canonical_handle, known_handles, primary_platform,
               primary_item_count, total_items, item_breakdown,
               topic_distribution, source_distribution, first_seen, last_seen
        FROM candidate_authors WHERE author_id = ?
        """,
        [chosen_aid],
    ).fetchone()
    cols = ["author_id", "canonical_handle", "known_handles", "primary_platform",
            "primary_item_count", "total_items", "item_breakdown",
            "topic_distribution", "source_distribution", "first_seen", "last_seen"]
    for c, v in zip(cols, full):
        if isinstance(v, str) and (v.startswith("{") or v.startswith("[")):
            try:
                pretty = json.dumps(json.loads(v), indent=2)
                if len(pretty) > 600:
                    pretty = pretty[:600] + "\n  ...(truncated)..."
                print(f"  {c:22s} = {pretty}")
            except Exception:
                print(f"  {c:22s} = {v}")
        else:
            print(f"  {c:22s} = {v}")

    # ── STEP 3 — fingerprint ──
    banner(f"STEP 3 — author_fingerprints row for {chosen_handle}")
    fp_row = con.execute(
        """
        SELECT n_items_used, fingerprint, interest_vec, style_vec, engagement_vec
        FROM author_fingerprints WHERE author_id = ?
        """,
        [chosen_aid],
    ).fetchone()
    if not fp_row:
        print("  (no fingerprint computed for this author)")
    else:
        n_items_used, fp, iv, sv, ev = fp_row
        print(f"  n_items_used        : {n_items_used}")
        print(f"  fingerprint dim     : {len(fp)}  (interest + source-PCA + style + engagement)")
        print(f"  interest_vec        : {len(iv)} dims, top-5 components: {sorted(enumerate(iv), key=lambda x: -x[1])[:5]}")
        from world_context.personas.fingerprint import STYLE_DIMS
        print(f"  style_vec  ({len(sv)} dims):")
        for name, v in zip(STYLE_DIMS, sv):
            print(f"    {name:24s} = {v:.4f}")
        print(f"  engagement_vec      : post={ev[0]:.2f} comment={ev[1]:.2f} article={ev[2]:.2f} video={ev[3]:.2f}")

    # ── STEP 4 — _gather_author_corpus output ──
    banner(f"STEP 4 — _gather_author_corpus({chosen_handle})")
    # We need a writeable connection for the function (it's read-only logic but the
    # connection object isn't). We're already read-only — that's actually fine here
    # because _gather_author_corpus only does SELECTs.
    from world_context.personas.generate import _gather_author_corpus, _format_topic_summary, _format_source_summary, _format_samples
    bundle = _gather_author_corpus(con, chosen_aid, max_samples=35)
    print(f"  handle              : {bundle['handle']}")
    print(f"  known_handles       : {bundle['known_handles']}")
    print(f"  primary_platform    : {bundle['primary_platform']}")
    print(f"  total_items         : {bundle['total_items']} (primary={bundle['primary_item_count']})")
    print(f"  item_breakdown      : {bundle['item_breakdown']}")
    print(f"  time_span           : {bundle['time_span']}")
    print(f"  n_samples_gathered  : {len(bundle['samples'])}")
    print()
    print("  Topic summary (top 8 cluster_ids by frequency):")
    print(_format_topic_summary(bundle["topic_dist"], bundle["topic_label_lookup"]))
    print()
    print("  Source summary (top 12 sources by quote/post frequency):")
    print(_format_source_summary(bundle["source_dist"]))
    print()
    print("  First 3 samples (truncated to 350 chars body):")
    for s in bundle["samples"][:3]:
        print(f"    [{s['id']}] ({s['platform']}/{s['type']}) {s.get('title') or '(no title)'}")
        print(f"        {s['body'][:350]!r}")
        print()

    # ── STEP 5 — the prompt ──
    banner(f"STEP 5 — the prompt that would be sent to the LLM")
    from world_context.personas.generate import PERSONA_PROMPT_TEMPLATE
    prompt = PERSONA_PROMPT_TEMPLATE.format(
        n_samples=len(bundle["samples"]),
        primary_platform_name=bundle["primary_platform"],
        topic_summary=_format_topic_summary(bundle["topic_dist"], bundle["topic_label_lookup"]),
        source_summary=_format_source_summary(bundle["source_dist"]),
        platform_summary=", ".join(f"{p} ({n})" for p, n in bundle["item_breakdown"].items()),
        n_total_items=bundle["total_items"],
        n_primary_items=bundle["primary_item_count"],
        time_span=bundle["time_span"],
        samples=_format_samples(bundle["samples"]),
    )
    print(f"  prompt length       : {len(prompt):,} chars (~{len(prompt)//4:,} tokens)")
    print()
    print("  --- prompt head (first 1500 chars) ---")
    print(prompt[:1500])
    print()
    print("  --- prompt tail (last 800 chars) ---")
    print(prompt[-800:])

    # ── STEP 6 — generate (optional) ──
    if not args.generate:
        banner("STEP 6 — SKIPPED (rerun with --generate to actually call the LLM)")
        return

    banner(f"STEP 6 — calling {args.model} to generate persona.md")
    con.close()
    # Re-open writable so generate_persona can do its full pipeline
    from world_context import storage
    with storage.connect() as wcon:
        from world_context.personas.generate import generate_persona
        result = generate_persona(wcon, chosen_aid, model=args.model)
    print()
    print(f"  status              : {result.get('status')}")
    print(f"  persona_id          : {result.get('persona_id')}")
    print(f"  persona_dir         : {result.get('persona_dir')}")
    print(f"  in_tokens           : {result.get('in_tokens')}")
    print(f"  out_tokens          : {result.get('out_tokens')}")
    pdir = result.get("persona_dir")
    if pdir and (Path(pdir) / "persona.md").exists():
        md = (Path(pdir) / "persona.md").read_text()
        print()
        print(f"  persona.md ({len(md):,} chars) — head 1200 chars:")
        print()
        print(md[:1200])
        print()
        print("  ... (full doc at " + pdir + "/persona.md)")


if __name__ == "__main__":
    main()
