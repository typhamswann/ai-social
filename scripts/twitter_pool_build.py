"""Build the Twitter-only persona pool (2026-05-12 separate-pool feature).

This is a FULL pipeline: pick handles → scrape timelines → persist to DuckDB
→ generate persona docs → build follow_graphs. The output lives in a
SEPARATE persona directory (default: personas_twitter/) so the existing
6k-persona pool is left untouched.

Resume-safe by phase:
  - Phase 1 (pick + scrape): if a handle's tweets already exist in the items
    table beyond a threshold, the scrape is skipped.
  - Phase 2 (candidate_authors INSERT): UPSERT-style; re-runs are safe.
  - Phase 3 (persona generate): the existing generator skips dirs that
    already have a persona.md.
  - Phase 4 (follow_graph): always rebuilds from samples — fast.

Run:
    PERSONA_DIR=personas_twitter \\
        python scripts/twitter_pool_build.py --n 50 --model deepseek-reasoner

Add more later (idempotent — just re-run with --n 100):
    PERSONA_DIR=personas_twitter \\
        python scripts/twitter_pool_build.py --n 100 --model deepseek-reasoner
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from world_context import config, storage
from world_context.adapters.twitter import TwitterAdapter
from world_context.adapters.base import NormalizedItem
from world_context.personas import generate as gen, follow_graph as fg
from world_context.personas import engagement_fingerprint as efp
from world_context.personas import genre_voice as gv
from world_context.personas import reply_corpus_analyzer as rca

# enrich_reply_voice_signals lives in scripts/ — import its programmatic helper
from scripts import enrich_reply_voice_signals as rvs


# ── Filtering rules for picking non-famous, non-company, non-ad handles ───────

# Famous-account upper bound. Above this we assume the account is a public
# figure — which is fine for the existing pool, but the new Twitter pool is
# specifically about ordinary humans whose feed is the simulation.
DEFAULT_MAX_FOLLOWERS = 50_000
DEFAULT_MIN_FOLLOWERS = 200      # below this, accounts are usually inactive

# Heuristic name/bio patterns that suggest a company / brand / ad account.
# Hits on any of these → skip.
_COMPANY_NAME_RE = re.compile(
    r"\b(inc|llc|labs|technologies|systems|corp|co\.|software|ai$|"
    r"protocol|network|platform|capital|ventures|fund|partners|"
    r"holdings|group|news|media|press|magazine|review|podcast|"
    r"daily|weekly|official|hq|team|store|shop)\b",
    re.IGNORECASE,
)

# Sample-tweet patterns that suggest ad / promotional / spam content.
_AD_TEXT_RE = re.compile(
    r"\b(buy now|sign up|limited time|use code|join now|click the link|"
    r"link in bio|dm for|swipe up|get yours|pre-order|coupon|"
    r"affiliate)\b",
    re.IGNORECASE,
)


def _is_company_or_ad(record: dict) -> tuple[bool, str]:
    """Return (is_skip, reason). Heuristic — meant to be loose, not perfect."""
    name = (record.get("name") or "").strip()
    handle = (record.get("screen_name") or record.get("_handle") or "").strip()
    sample = (record.get("_sample_text") or "").strip()
    # Company name shapes
    if _COMPANY_NAME_RE.search(name):
        return True, f"company-name pattern in {name!r}"
    if _COMPANY_NAME_RE.search(handle):
        return True, f"company-name pattern in handle @{handle}"
    # Ad-like sample text
    if sample and _AD_TEXT_RE.search(sample):
        return True, f"ad-pattern in sample text"
    # All-caps brand-style names ("BUILDAMERICANAI")
    if name and len(name) > 4 and name == name.upper() and " " not in name:
        return True, f"all-caps brand name {name!r}"
    return False, ""


def pick_candidates(scrape_path: Path, *,
                    target_n: int,
                    max_followers: int,
                    min_followers: int,
                    skip_handles: set[str]) -> list[dict]:
    """Walk the existing 655-handle scrape, filter for non-famous /
    non-company / non-ad. Return target_n candidates sorted by follower
    count descending (so we get the more substantive small accounts first).
    """
    out: list[dict] = []
    skipped_company = 0
    skipped_followers = 0
    skipped_existing = 0
    for line in scrape_path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        handle = (r.get("screen_name") or r.get("_handle") or "").lower()
        if not handle:
            continue
        if handle in skip_handles:
            skipped_existing += 1
            continue
        fc = int(r.get("followers_count") or 0)
        if fc < min_followers or fc >= max_followers:
            skipped_followers += 1
            continue
        is_skip, reason = _is_company_or_ad(r)
        if is_skip:
            skipped_company += 1
            continue
        out.append(r)
    # Sort by follower count descending — we get the most substantive accounts
    # in the non-famous range first. (Lower-followers can still be selected
    # later if we re-run with --n higher.)
    out.sort(key=lambda r: -int(r.get("followers_count") or 0))
    chosen = out[:target_n]
    print(f"  candidate pool stats:")
    print(f"    scanned:                   {sum(1 for _ in scrape_path.read_text().splitlines())}")
    print(f"    skipped (existing):        {skipped_existing}")
    print(f"    skipped (followers range): {skipped_followers}")
    print(f"    skipped (company/ad):      {skipped_company}")
    print(f"    eligible:                  {len(out)}")
    print(f"    chosen (top by followers): {len(chosen)}")
    return chosen


# ── Scraping helpers ─────────────────────────────────────────────────────────


def _stable_author_id(handle: str) -> str:
    """Deterministic 20-char author id derived from twitter:<handle>. Same
    formula generate.py expects. The first 12 chars become the persona_id
    suffix."""
    h = hashlib.sha256(f"twitter:{handle.lower()}".encode("utf-8")).hexdigest()
    return h[:20]


def _ensure_source_row(con, handle: str) -> str:
    """Insert (or no-op upsert) a sources row for twitter:<handle> so foreign
    keys on items resolve. Returns the source_id."""
    source_id = f"twitter:{handle.lower()}"
    con.execute(
        """
        INSERT INTO sources (source_id, platform, native_handle,
                             status, ingest_config, admitted_at, tweet_role)
        VALUES (?, 'twitter', ?, 'active', '{}', CURRENT_TIMESTAMP, 'external_social')
        ON CONFLICT(source_id) DO NOTHING
        """,
        [source_id, handle],
    )
    return source_id


def _existing_item_count(con, handle: str) -> int:
    return con.execute(
        "SELECT count(*) FROM items i JOIN sources s ON i.source_id = s.source_id "
        "WHERE s.platform = 'twitter' AND lower(i.author_handle) = lower(?)",
        [handle],
    ).fetchone()[0]


def _persist_items(con, items: list[NormalizedItem]) -> int:
    """Insert items via the existing _persist_items normalisation. Returns
    number of new rows."""
    n = 0
    for it in items:
        try:
            con.execute(
                """
                INSERT INTO items(
                    item_id, source_id, native_id, item_type, parent_item_id,
                    author_handle, body, title, url, published_at, captured_at,
                    metrics, links_out, provenance, first_seen_at
                )
                VALUES (?,?,?,?,?,?,?,?,?,?, CURRENT_TIMESTAMP, ?,?,?, CURRENT_TIMESTAMP)
                ON CONFLICT(item_id) DO NOTHING
                """,
                [
                    it.item_id, it.source_id, it.native_id, it.item_type.value,
                    it.parent_item_id, it.author_handle, it.body, getattr(it, "title", None),
                    it.url, it.published_at,
                    json.dumps(it.metrics or {}, default=str),
                    json.dumps(it.links_out or [], default=str),
                    json.dumps(it.provenance or {}, default=str),
                ],
            )
            n += 1
        except Exception as e:
            print(f"    ! insert err for {it.item_id}: {e}")
    return n


def scrape_handle(con, handle: str, *, n_tweets: int = 60,
                  min_existing_to_skip: int = 30) -> tuple[int, str]:
    """Scrape recent tweets for one handle and persist. Skips when the items
    table already has ≥min_existing_to_skip tweets for this handle.
    Returns (n_persisted, status)."""
    existing = _existing_item_count(con, handle)
    if existing >= min_existing_to_skip:
        return 0, f"skip (already have {existing})"
    _ensure_source_row(con, handle)
    adapter = TwitterAdapter(tweets_per_call=n_tweets)
    fake_source = {
        "source_id": f"twitter:{handle.lower()}",
        "native_handle": handle,
        "platform": "twitter",
        "ingest_config": {},
    }
    try:
        result = adapter.fetch(fake_source, depth_target=n_tweets)
    except Exception as e:
        return 0, f"fetch error: {type(e).__name__}: {e}"
    if not result.items:
        return 0, "fetch ok but 0 items"
    n = _persist_items(con, result.items)
    return n, f"persisted {n} new (had {existing})"


# ── Synthetic candidate_authors row writer ──────────────────────────────────


def upsert_candidate_author(con, handle: str) -> str:
    """Compute aggregates from items table and INSERT a candidate_authors
    row for this handle. Returns author_id."""
    aid = _stable_author_id(handle)
    rows = con.execute(
        """
        SELECT count(*), min(published_at), max(published_at)
        FROM items i JOIN sources s ON i.source_id = s.source_id
        WHERE s.platform = 'twitter' AND lower(i.author_handle) = lower(?)
        """, [handle]
    ).fetchone()
    n_items = rows[0] or 0
    first_seen = rows[1]
    last_seen = rows[2]
    known_handles = {"twitter": handle}
    item_breakdown = {"twitter": n_items}
    # No topic / source distribution needed for prompt generation; the
    # generator falls back gracefully when these are empty.
    topic_dist = {}
    source_dist = {f"twitter:{handle.lower()}": n_items}
    con.execute(
        """
        INSERT INTO candidate_authors(
            author_id, canonical_handle, known_handles, primary_platform,
            primary_item_count, total_items, item_breakdown,
            topic_distribution, source_distribution, first_seen, last_seen
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?)
        ON CONFLICT(author_id) DO UPDATE SET
            primary_item_count = excluded.primary_item_count,
            total_items = excluded.total_items,
            item_breakdown = excluded.item_breakdown,
            source_distribution = excluded.source_distribution,
            last_seen = excluded.last_seen
        """,
        [
            aid, handle, json.dumps(known_handles), "twitter",
            n_items, n_items, json.dumps(item_breakdown),
            json.dumps(topic_dist), json.dumps(source_dist),
            first_seen, last_seen,
        ],
    )
    return aid


# ── Main pipeline ────────────────────────────────────────────────────────────


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=50,
                   help="Target persona count (cumulative — re-runs add more)")
    p.add_argument("--scrape-source", default="data/eval/twitter_authors_via_timeline_2026-04-30.jsonl",
                   help="Path to the JSONL with candidate handles")
    p.add_argument("--max-followers", type=int, default=DEFAULT_MAX_FOLLOWERS)
    p.add_argument("--min-followers", type=int, default=DEFAULT_MIN_FOLLOWERS)
    p.add_argument("--tweets-per-handle", type=int, default=60)
    p.add_argument("--model", default="lora-persona-qwen7",
                    help="LLM for Phase 3 persona.md generation. Default: "
                         "lora-persona-qwen7 (Modal-hosted Qwen 7B + adapter "
                         "persona_qwen7_sonnet_v1 — production path). "
                         "Alternatives: claude-sonnet-4-6 (Bedrock), "
                         "deepseek-reasoner, gemini-2.5-pro, gpt-4o.")
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--scrape-only", action="store_true",
                   help="Just scrape + persist; skip persona generation")
    p.add_argument("--persona-only", action="store_true",
                   help="Stop after Phase 3 (persona.md generation). Skips "
                        "follow_graph, engagement_fingerprint, genre_voice, "
                        "and reply-corpus enrichment. Useful when the run is "
                        "purely about generating persona.md outputs (e.g., "
                        "distillation training-data collection).")
    p.add_argument("--skip-reply-analysis", action="store_true",
                   help="Skip Phase 6.5 — Opus reply-corpus submode classification "
                        "(useful for cheap iterations; voice signals still run)")
    p.add_argument("--reply-classifier-model",
                   default="claude-opus-4-1-20250805",
                   help="Model for the reply-corpus submode classifier")
    args = p.parse_args()

    config.load_env()
    pool_dir = gen.PERSONA_DIR
    print(f"=== Twitter pool builder ===")
    print(f"  pool directory: {pool_dir}")
    print(f"  target n:       {args.n}")
    print(f"  follower range: [{args.min_followers}, {args.max_followers})")
    print(f"  scrape-source:  {args.scrape_source}")

    pool_dir.mkdir(parents=True, exist_ok=True)

    # Identify handles already in the pool (skip them when picking candidates).
    existing_handles: set[str] = set()
    for d in pool_dir.iterdir():
        if not d.is_dir():
            continue
        members_path = d / "members.json"
        if not members_path.exists():
            continue
        try:
            members = json.loads(members_path.read_text())
            for m in members:
                kh = m.get("known_handles") or {}
                for h in kh.values():
                    existing_handles.add(h.lower())
        except Exception:
            continue
    print(f"  existing pool size: {len(existing_handles)} handles")

    needed = max(0, args.n - len(existing_handles))
    if needed == 0:
        print("Pool already has target N. Nothing to do.")
        return
    print(f"  handles to add: {needed}")

    # Phase 1: pick + scrape
    print()
    print("─── Phase 1: pick candidates + scrape timelines ───")
    candidates = pick_candidates(
        Path(args.scrape_source),
        target_n=needed * 2,           # over-pick; some scrapes may yield <30 tweets
        max_followers=args.max_followers,
        min_followers=args.min_followers,
        skip_handles=existing_handles,
    )

    chosen_handles: list[str] = []
    with storage.connect() as con:
        for r in candidates:
            handle = (r.get("screen_name") or r.get("_handle") or "").strip()
            if not handle:
                continue
            n_persisted, status = scrape_handle(
                con, handle, n_tweets=args.tweets_per_handle,
            )
            print(f"    @{handle:<22}  followers={r.get('followers_count'):<6}  {status}")
            existing = _existing_item_count(con, handle)
            if existing >= 30:
                chosen_handles.append(handle)
            if len(chosen_handles) >= needed:
                break

    print(f"  chosen handles with sufficient tweets: {len(chosen_handles)}")
    if args.scrape_only:
        print("--scrape-only set; stopping after scrape.")
        return

    # Phase 2: insert candidate_authors rows
    print()
    print("─── Phase 2: candidate_authors UPSERT ───")
    author_ids: list[str] = []
    with storage.connect() as con:
        for h in chosen_handles:
            aid = upsert_candidate_author(con, h)
            author_ids.append(aid)
            print(f"    @{h:<22}  author_id={aid[:12]}…")

    # Phase 3: persona generation (delegated to existing parallel runner)
    print()
    print("─── Phase 3: persona generation ───")
    cfg = config.settings()
    print(f"  model: {args.model}, concurrency: {args.concurrency}")
    with storage.connect() as con:
        bundles = []
        for aid in author_ids:
            b = gen._gather_author_corpus(con, aid)
            if b and b.get("samples"):
                bundles.append(b)
            else:
                print(f"    ⚠ no samples for {aid}")
    print(f"  fetched {len(bundles)} valid bundles")

    # LoRA path — Modal-hosted Qwen 7B + persona_qwen7_sonnet_v1.
    # Activated by `--model lora-persona-qwen7` or env USE_LORA_PERSONA=1.
    if args.model == "lora-persona-qwen7" or os.environ.get("USE_LORA_PERSONA") == "1":
        results = asyncio.run(
            gen._run_lora_persona_parallel(bundles, args.concurrency)
        )
    elif args.model.startswith("deepseek"):
        results = asyncio.run(
            gen._run_openai_parallel(
                bundles, args.model, cfg.deepseek_api_key,
                concurrency=args.concurrency,
                base_url="https://api.deepseek.com/v1",
            )
        )
    elif args.model.startswith("gemini"):
        results = asyncio.run(
            gen._run_gemini_parallel(
                bundles, args.model, cfg.gemini_api_key, concurrency=args.concurrency,
            )
        )
    elif args.model.startswith("claude"):
        # Threaded parallel runner — Bedrock SDK is sync only, threads work.
        results = gen._run_anthropic_parallel(bundles, args.model, args.concurrency)
    elif args.model.startswith("gpt"):
        results = asyncio.run(
            gen._run_openai_parallel(
                bundles, args.model, cfg.openai_api_key, concurrency=args.concurrency,
            )
        )
    else:
        # Unknown provider — fall back to sequential
        results = []
        for b in bundles:
            r = gen.generate_persona(con, b["author_id"], model=args.model)
            results.append(r)

    n_ok = sum(1 for r in results if r.get("status") == "ok")
    n_skip = sum(1 for r in results if r.get("status") == "no_samples")
    n_err = sum(1 for r in results if r.get("status") == "error")
    print(f"  persona generation: {n_ok} ok, {n_skip} skipped (no samples), {n_err} errors")

    if args.persona_only:
        print("\n--persona-only set; skipping follow_graph / fingerprint / "
              "genre_voice / reply enrichment.")
        return

    # Phase 4: follow_graph build (idempotent)
    print()
    print("─── Phase 4: follow_graph build ───")
    persona_ids = [d.name for d in pool_dir.iterdir() if d.is_dir()]
    fg.build_all(persona_ids, verbose=False)
    n_with_graph = sum(1 for pid in persona_ids if (pool_dir / pid / "follow_graph.json").exists())
    print(f"  follow_graph built for {n_with_graph}/{len(persona_ids)} personas")

    # Phase 5: engagement fingerprint (idempotent — derives from corpus + follow_graph)
    print()
    print("─── Phase 5: engagement fingerprint ───")
    fp_summary = efp.build_all(persona_ids, verbose=False)
    print(f"  fingerprints built: {fp_summary['n_built']}/{len(persona_ids)} personas")
    print(f"  engagement-persona distribution: {fp_summary['label_distribution']}")
    # Content-archetype distribution — informs future pool growth.
    from collections import Counter
    arch_counts: Counter = Counter()
    for pid in persona_ids:
        fp = efp.load(pid) or {}
        arch_counts[fp.get("content_archetype", "mixed")] += 1
    print(f"  content_archetype distribution:")
    for label, n in arch_counts.most_common():
        print(f"    {label:<22} {n}")
    # Suggest gaps when growing the pool
    target_mix = {
        "essay_writer": 0.20, "article_curator": 0.20,
        "terse_announcer": 0.15, "rt_curator": 0.10,
        "conversationalist": 0.10, "thread_essayist": 0.05,
        "video_publisher": 0.05, "chart_publisher": 0.05,
        "meme_or_photo": 0.05, "mixed": 0.05,
    }
    n_total = max(1, sum(arch_counts.values()))
    gaps = []
    for label, target_share in target_mix.items():
        target_n = int(target_share * n_total)
        actual = arch_counts.get(label, 0)
        if actual < target_n - 1:
            gaps.append((label, target_n - actual))
    if gaps:
        print(f"  archetype gaps vs target distribution (sample more handles like these):")
        for label, gap in gaps[:5]:
            print(f"    {label:<22} need ~{gap} more")

    # Phase 6: per-persona genre voice (idempotent — heuristic classifier
    # over the persona's corpus, no LLM call). Used by the friction prompt
    # to inject "YOUR PRIOR <GENRE> POSTS" blocks so the model matches the
    # persona's actual link-share / clip-share / chart-share tone instead
    # of falling back to a generic genre template.
    print()
    print("─── Phase 6: per-genre voice samples ───")
    gv_summary = gv.build_all(persona_ids, verbose=False)
    print(f"  genre_voice built: {gv_summary['n_built']}/{len(persona_ids)} personas")
    print(f"  coverage by genre (personas with at least 1 sample):")
    for g, n in sorted(gv_summary["personas_with_genre"].items(), key=lambda kv: -kv[1])[:10]:
        print(f"    {g:<22} {n}/{len(persona_ids)} personas")

    # Phase 6.5: reply enrichment — submode-dist + register-examples (LLM)
    # plus voice signals (length p75, slang, lowercase-first, em-dash, inline
    # emoji). The submode classifier is the expensive step (~$0.02/persona on
    # Opus 4.1) and is idempotent: skipped per-persona when the new-taxonomy
    # fields already exist on the fingerprint.
    #
    # Prereq: each persona must have personas_twitter/<pid>/reply_corpus.jsonl,
    # which is produced by `scripts/scrape_persona_replies.py` (one-shot
    # Apify scrape, ~$0.02/persona). Personas without a reply_corpus are
    # skipped here — the reply_router degrades gracefully to defaults.
    print()
    print("─── Phase 6.5: reply enrichment (submode dist + voice signals) ───")
    rca_personas = [pid for pid in persona_ids
                     if (pool_dir / pid / "reply_corpus.jsonl").exists()]
    print(f"  personas with reply_corpus.jsonl: {len(rca_personas)}/{len(persona_ids)}")
    if not rca_personas:
        print("  (skip) no personas have a reply_corpus.jsonl yet — run "
              "`scripts/scrape_persona_replies.py` to populate, then re-run.")
    else:
        # 6.5a — Opus reply-corpus submode classifier (idempotent per-persona)
        if args.skip_reply_analysis:
            print("  (skip 6.5a) --skip-reply-analysis set")
            n_classified = n_skipped_existing = 0
        else:
            print(f"  6.5a: classifying replies via {args.reply_classifier_model}…")
            n_classified = 0
            n_skipped_existing = 0
            for pid in rca_personas:
                fp = efp.load(pid) or {}
                # New-taxonomy idempotence check: a persona is considered
                # already-analyzed if reply_submode_dist_depth1 exists AND
                # carries at least one of the new intent-based submode keys.
                d1 = fp.get("reply_submode_dist_depth1") or {}
                new_taxonomy_keys = {
                    "pure_react", "agree_affirm", "appreciate", "extend",
                    "counter", "personal", "joke", "question",
                }
                if d1 and any(k in d1 for k in new_taxonomy_keys):
                    n_skipped_existing += 1
                    continue
                try:
                    res = rca.analyze_persona(
                        pid, pool_dir, skip_classify=False,
                        model=args.reply_classifier_model,
                    )
                except Exception as e:
                    print(f"    {pid}: ERR {type(e).__name__}: {str(e)[:120]}")
                    continue
                if res.get("error"):
                    print(f"    {pid}: {res['error']}")
                    continue
                n_classified += 1
            print(f"    classified: {n_classified}  already-up-to-date: {n_skipped_existing}")

        # 6.5b — voice signals (free, always run; rewrites the block)
        print("  6.5b: enriching voice signals (length p75, slang, register)…")
        n_voice = 0
        for pid in rca_personas:
            out = rvs.update_fingerprint(pid, pool_dir)
            if not out.get("error"):
                n_voice += 1
        print(f"    voice signals updated: {n_voice}/{len(rca_personas)} personas")

    # Persist a master roster file for downstream scripts
    roster_path = pool_dir / "_roster.txt"
    roster_path.write_text("\n".join(sorted(persona_ids)))
    print(f"  wrote roster: {roster_path} ({len(persona_ids)} personas)")

    # ─── Phase 7: persona embeddings (Voyage) ────────────────────────────
    # Required for the similarity-based stream-build path. Without this,
    # precompute_persona_similarities.py finds no persona_embedding.json
    # and the persona's daily stream only sees subscription-pulled items
    # (no "feed for you" retrieval).
    #
    # Idempotent: embed_personas.main_async skips personas that already
    # have persona_embedding.json. Cheap — ~$0.0001 per persona, ~$0.30
    # for a fresh 3K-pool bootstrap. Added 2026-05-22 after discovering a
    # 3,073-persona pool was missing 3,018 embeddings (only 55 had been
    # generated by ad-hoc earlier runs).
    print()
    print("─── Phase 7: persona embeddings (Voyage) ───")
    try:
        from scripts import embed_personas as ep
        persona_dirs_for_embed = [pool_dir / pid for pid in persona_ids
                                   if (pool_dir / pid / "persona.md").exists()]
        asyncio.run(ep.main_async(persona_dirs_for_embed, batch_size=64,
                                   concurrency=16, max_samples=10, force=False))
    except Exception as e:
        print(f"  ERR embedding personas: {type(e).__name__}: {e}")

    print()
    print("=== Done ===")


if __name__ == "__main__":
    main()
