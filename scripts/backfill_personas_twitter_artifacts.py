"""Hydrate incomplete persona dirs in personas_twitter/.

Problem (discovered 2026-05-22): the runpod batch run on 2026-05-21 generated
2,013 persona.md docs via the merged Qwen 14B LoRA and shipped them to disk
through a one-off snippet that wrote ONLY persona.md + a stub members.json
(with `_source: runpod_14b_merged_stub`, no `known_handles.twitter`). The
supporting artifacts every downstream component needs were never written:

  - samples.jsonl       — needed for follow_graph, engagement_fingerprint,
                          genre_voice, reply_corpus_analyzer
  - members.json proper — needs `known_handles.twitter` for _is_twitter_persona
  - topic_dist.json     — used by stream-build score (topic affinity)
  - source_dist.json    — drives subscription-path candidate pull

A separate 1,006-persona distill cohort has these artifacts but missed the
Phase 4-6 derived files (follow_graph / fingerprint / genre_voice) because
twitter_pool_build.py's Phase 4-6 was never re-run after the pool grew past
50.

What this script does, idempotently:

  1. Walk personas_twitter/<pid>/.
  2. For each pid where samples.jsonl is missing OR members.json lacks
     known_handles.twitter:
       - Read author_id from existing members.json (the stub kept it)
       - Pull corpus bundle from DuckDB via gen._gather_author_corpus
       - If bundle is non-empty: write samples.jsonl + canonical members.json
         + topic_dist.json + source_dist.json
       - If bundle is empty (author has 0 items in DB): leave as-is — this
         author can't be hydrated from existing data. Recorded as skipped.
  3. Run fg.build_all over the full pool — produces follow_graph.json for
     every persona that now has samples.jsonl.
  4. Run efp.build_all — engagement_fingerprint derives from corpus + graph.
  5. Run gv.build_all — genre_voice samples per persona.
  6. Run embed_personas.main_async over the full pool — Voyage embeddings.
     Idempotent: skips those that already have persona_embedding.json.

Reply-corpus analyzer (Phase 6.5a) is skipped — it's $0.02/persona on Opus
(~$60 at 3K scale) and gated on per-persona reply_corpus.jsonl, which is a
separate (also-missing) scrape. Re-run twitter_pool_build.py with
--skip-reply-analysis=false later when budget allows.

Run:
    PERSONA_DIR=personas_twitter \
        python scripts/backfill_personas_twitter_artifacts.py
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

from world_context import config, storage
from world_context.personas import generate as gen
from world_context.personas import follow_graph as fg
from world_context.personas import engagement_fingerprint as efp
from world_context.personas import genre_voice as gv


def members_has_twitter_handle(members: list[dict]) -> bool:
    for m in members:
        kh = m.get("known_handles") or {}
        if "twitter" in kh or "x" in kh:
            return True
    return False


def author_id_from_members(members: list[dict]) -> str | None:
    """The stub schema put author_id at the top level; the canonical schema
    keeps it there too. Either way, just read it."""
    for m in members:
        aid = m.get("author_id")
        if aid:
            return aid
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool-dir", default=None,
                    help="Override pool root (default: $PERSONA_DIR or personas_twitter)")
    ap.add_argument("--limit", type=int, default=None,
                    help="Cap personas processed in step 2 (corpus hydration). "
                         "Steps 3-6 always run over the full pool.")
    ap.add_argument("--skip-hydrate", action="store_true",
                    help="Skip step 2 (disk-write of samples/members/dists). "
                         "Useful when you've already hydrated and just want to "
                         "rebuild follow_graph/fingerprint/genre_voice/embedding.")
    ap.add_argument("--skip-embedding", action="store_true",
                    help="Skip step 6 (Voyage persona embeddings).")
    ap.add_argument("--embedding-concurrency", type=int, default=16)
    ap.add_argument("--reembed-hydrated-only", action="store_true",
                    help="Default behavior: re-embed only personas we just "
                         "hydrated (their existing embedding was built from "
                         "persona.md alone; the new samples.jsonl shifts the "
                         "vector). Pass --reembed-all to force-reembed every "
                         "persona in the pool.")
    ap.add_argument("--reembed-all", action="store_true",
                    help="Force re-embed every persona regardless of whether "
                         "we hydrated them. Costs ~$0.10 per 3K personas.")
    ap.add_argument("--no-reply-tones", action="store_true",
                    help="Skip the Haiku reply-tone classifier inside the "
                         "engagement_fingerprint build (sets "
                         "CLASSIFY_REPLY_TONES=0). Saves ~$3-5 and ~15 min "
                         "but yields uninformative reply_tone_dist.")
    args = ap.parse_args()

    if args.no_reply_tones:
        os.environ["CLASSIFY_REPLY_TONES"] = "0"
        print("[note] CLASSIFY_REPLY_TONES=0 — fingerprint will use fallback tone dist")

    config.load_env()
    pool_dir = Path(args.pool_dir or os.environ.get("PERSONA_DIR", "personas_twitter"))
    if not pool_dir.is_dir():
        raise SystemExit(f"pool dir not found: {pool_dir}")
    # The personas module reads PERSONA_DIR at module-import time from env,
    # so make sure it matches what this script is operating on.
    if str(gen.PERSONA_DIR) != str(pool_dir):
        os.environ["PERSONA_DIR"] = str(pool_dir)
        print(f"[note] re-aligned gen.PERSONA_DIR ({gen.PERSONA_DIR}) to {pool_dir}")
        # Force the module to pick up the new env (modules cache at import).
        gen.PERSONA_DIR = pool_dir
        fg.PERSONA_DIR = pool_dir  # same module-level cache
        efp.PERSONA_DIR = pool_dir
        gv.PERSONA_DIR = pool_dir

    print(f"=== backfill: {pool_dir} ===")
    all_pids = sorted(d.name for d in pool_dir.iterdir()
                       if d.is_dir() and d.name.startswith("p_"))
    print(f"  total persona dirs: {len(all_pids)}")

    # ── Step 1: classify each pid ────────────────────────────────────────
    pids_incomplete: list[tuple[str, str]] = []  # (pid, author_id)
    pids_partial: list[str] = []                  # has samples but lacks fg/fp/gv
    pids_full: list[str] = []
    pids_orphan: list[str] = []                   # no members.json / no author_id
    pids_already_good: list[str] = []

    for pid in all_pids:
        pdir = pool_dir / pid
        mfile = pdir / "members.json"
        if not mfile.exists():
            pids_orphan.append(pid); continue
        try:
            members = json.loads(mfile.read_text())
        except Exception:
            pids_orphan.append(pid); continue
        if not isinstance(members, list) or not members:
            pids_orphan.append(pid); continue

        aid = author_id_from_members(members)
        has_samples = (pdir / "samples.jsonl").exists()
        has_twitter_kh = members_has_twitter_handle(members)
        has_fg = (pdir / "follow_graph.json").exists()
        has_fp = (pdir / "engagement_fingerprint.json").exists()
        has_gv = (pdir / "genre_voice.json").exists()

        # "incomplete" = needs hydration step 2 (no samples OR malformed
        # members). The runpod stub gave us aid + handle but no known_handles.
        if not has_samples or not has_twitter_kh:
            if aid:
                pids_incomplete.append((pid, aid))
            else:
                pids_orphan.append(pid)
            continue

        # "partial" = has hydrated artifacts but missing follow_graph or
        # downstream derived files
        if not has_fg or not has_fp or not has_gv:
            pids_partial.append(pid)
            continue

        pids_full.append(pid)

    print(f"  cohort breakdown:")
    print(f"    fully hydrated:           {len(pids_full):5d}")
    print(f"    partial (no fg/fp/gv):    {len(pids_partial):5d}")
    print(f"    incomplete (no samples):  {len(pids_incomplete):5d}")
    print(f"    orphan (no members.json): {len(pids_orphan):5d}")

    # ── Step 2: hydrate incomplete cohort from DuckDB ────────────────────
    n_hydrated = 0
    n_skipped_no_corpus = 0
    n_errors = 0
    hydrated_pids: list[str] = []  # for step 6 — these are the ones whose
                                    # existing embedding (if any) was built
                                    # from persona.md alone and is now stale.
    if args.skip_hydrate:
        print("\n[skip] step 2 (--skip-hydrate set)")
    elif not pids_incomplete:
        print("\n[skip] step 2 — no incomplete personas to hydrate")
    else:
        targets = pids_incomplete[: args.limit] if args.limit else pids_incomplete
        print(f"\n── Step 2: hydrate {len(targets)} incomplete personas from DB ──")
        t0 = time.time()
        with storage.connect(read_only=True) as con:
            for i, (pid, aid) in enumerate(targets, 1):
                pdir = pool_dir / pid
                try:
                    bundle = gen._gather_author_corpus(con, aid)
                except Exception as e:
                    print(f"  ✗ {pid}: corpus fetch error: {e!r}")
                    n_errors += 1
                    continue
                if not bundle or not bundle.get("samples"):
                    n_skipped_no_corpus += 1
                    continue

                # Write the canonical artifact set. persona.md is untouched
                # — the existing LLM-generated text stays.
                (pdir / "samples.jsonl").write_text(
                    "\n".join(json.dumps(s, default=str) for s in bundle["samples"])
                )
                (pdir / "members.json").write_text(json.dumps([{
                    "author_id": aid,
                    "handle": bundle["handle"],
                    "known_handles": bundle["known_handles"],
                    "_hydrated_from": "candidate_authors+items",
                    "_hydrated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }], indent=2))
                (pdir / "topic_dist.json").write_text(
                    json.dumps(bundle["topic_dist"], indent=2)
                )
                (pdir / "source_dist.json").write_text(
                    json.dumps(bundle["source_dist"], indent=2)
                )
                n_hydrated += 1
                hydrated_pids.append(pid)
                if i % 200 == 0 or i == len(targets):
                    elapsed = time.time() - t0
                    rate = i / max(elapsed, 0.1)
                    eta = (len(targets) - i) / max(rate, 0.1)
                    print(f"  {i}/{len(targets)} hydrated={n_hydrated} "
                          f"no_corpus={n_skipped_no_corpus} err={n_errors} "
                          f"({rate:.0f}/s, ETA {eta:.0f}s)", flush=True)
        print(f"  step 2 done: hydrated={n_hydrated} no_corpus={n_skipped_no_corpus} "
              f"errors={n_errors} in {time.time()-t0:.0f}s")

    # ── Step 3: follow_graph for the full pool ───────────────────────────
    # The new hydrate writes samples.jsonl so follow_graph.build_all can
    # populate weights. Pre-existing pids with samples but no follow_graph
    # also get one. Empty samples → empty follow_graph (file still written
    # so timeline_cloud's union_targets just contributes nothing).
    print(f"\n── Step 3: follow_graph.build_all over {len(all_pids)} personas ──")
    t0 = time.time()
    fg_summary = fg.build_all(all_pids, verbose=False)
    print(f"  follow_graph: {fg_summary} in {time.time()-t0:.0f}s")

    # ── Step 4: engagement_fingerprint ───────────────────────────────────
    print(f"\n── Step 4: engagement_fingerprint.build_all ──")
    t0 = time.time()
    fp_summary = efp.build_all(all_pids, verbose=False)
    print(f"  fingerprint: built={fp_summary.get('n_built')} in {time.time()-t0:.0f}s")
    if fp_summary.get("label_distribution"):
        print(f"  engagement labels: {fp_summary['label_distribution']}")

    # ── Step 5: genre_voice ─────────────────────────────────────────────
    print(f"\n── Step 5: genre_voice.build_all ──")
    t0 = time.time()
    gv_summary = gv.build_all(all_pids, verbose=False)
    print(f"  genre_voice: built={gv_summary.get('n_built')} in {time.time()-t0:.0f}s")

    # ── Step 6: persona embeddings (Voyage) ─────────────────────────────
    # Two cases:
    #   - Newly-hydrated personas: their existing embedding was built from
    #     persona.md alone (samples.jsonl didn't exist). We MUST re-embed
    #     them now that samples.jsonl is on disk — force=True for these.
    #   - Already-hydrated personas: their embedding already includes
    #     samples; force=False so the script skips them (idempotent).
    if args.skip_embedding:
        print("\n[skip] step 6 (--skip-embedding set)")
    else:
        from scripts import embed_personas as ep
        if args.reembed_all:
            print(f"\n── Step 6: embed_personas — FORCE re-embed full pool ──")
            target_dirs = [pool_dir / pid for pid in all_pids
                            if (pool_dir / pid / "persona.md").exists()]
            force = True
        elif hydrated_pids:
            print(f"\n── Step 6a: re-embed {len(hydrated_pids)} newly-hydrated personas (force) ──")
            target_dirs = [pool_dir / pid for pid in hydrated_pids
                            if (pool_dir / pid / "persona.md").exists()]
            force = True
        else:
            print(f"\n── Step 6: embed_personas — idempotent fill-in ──")
            target_dirs = [pool_dir / pid for pid in all_pids
                            if (pool_dir / pid / "persona.md").exists()]
            force = False

        t0 = time.time()
        asyncio.run(ep.main_async(target_dirs, batch_size=64,
                                   concurrency=args.embedding_concurrency,
                                   max_samples=10, force=force))

        # Step 6b — also fill any persona that still lacks an embedding
        # (e.g. orphans whose persona.md exists but were never embedded).
        if not args.reembed_all and hydrated_pids:
            missing_emb = [pool_dir / pid for pid in all_pids
                           if (pool_dir / pid / "persona.md").exists()
                           and not (pool_dir / pid / "persona_embedding.json").exists()]
            if missing_emb:
                print(f"── Step 6b: backfill {len(missing_emb)} missing embeddings ──")
                asyncio.run(ep.main_async(missing_emb, batch_size=64,
                                           concurrency=args.embedding_concurrency,
                                           max_samples=10, force=False))
        print(f"  embedding step done in {time.time()-t0:.0f}s")

    print("\n=== backfill complete ===")
    print(f"  hydrated:        {n_hydrated} (wrote samples + members + dist files)")
    print(f"  no-corpus skips: {n_skipped_no_corpus} (author has 0 items in DB)")
    print(f"  errors:          {n_errors}")
    print(f"  orphans (no members.json or author_id): {len(pids_orphan)}")


if __name__ == "__main__":
    main()
