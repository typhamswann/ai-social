"""
Organic podcast discovery via Apple Podcasts' 'You might also like' graph.

Why this exists: the existing iTunes topic search ('foreign policy podcast',
'venture capital interviews') is keyword-bound — it only surfaces podcasts
whose title literally contains the search term. Niche professional podcasts
(War on the Rocks, Sequoia's Training Data, Net Assessment, etc.) are
invisible to that search but highly visible in the recommendation graph
adjacent to the larger podcasts we already have.

Strategy:
  1. SEEDS: every T1/T2 podcast in the pool that has an iTunes ID resolved
     (from previous iTunes-discovery runs, or recovered via feedURL lookup).
  2. CRAWL: scrape each seed's Apple Podcasts page; extract the ≤15 related
     podcast IDs Apple ships statically in the HTML.
  3. VOTE: aggregate across seeds — a candidate appearing in N seeds'
     related-lists is more confident than one appearing in 1.
  4. RESOLVE: iTunes lookup each new candidate → feedURL, display_name, genre.
  5. FILTER: drop candidates already in pool, audiobooks, clip-only feeds,
     and tiny-track-count throwaways.
  6. ADMIT: insert into sources with status='candidate', tier-graded later
     by podcast_audit.

This is the *graph-based long-tail* path complementing the existing
top-charts-based path.

Cost: $0 (HTML scrape + iTunes lookup, no API key, no LLM).

Run:
  python -m world_context.discovery.podcast_discover_v2 --seeds-from-tier T1 --max-seeds 80
  python -m world_context.discovery.podcast_discover_v2 --dry-run --explain-test-cases
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from urllib.parse import urlparse

import httpx

from .. import config
from .podcast_transcript_harvest import _connect_with_retry


UA = "Mozilla/5.0 (compatible; ai-social-research/0.2; +podcast-discovery)"

# Audiobook / kid / sleep / sound-effect podcasts we don't want to admit
# even if they're well-graphed. These get caught at admission time.
BLOCKED_GENRES = {
    "Kids & Family", "Religion & Spirituality > Christianity",
    "Religion & Spirituality > Islam", "Music > Music Commentary",
    "TV & Film > Film Reviews",
}
BLOCKED_NAME_PATTERNS = [
    r"\baudiobook\b", r"\basmr\b", r"\bsleep stories?\b",
    r"\b(daily horoscope|weekly horoscope)\b",
    r"\bbedtime stor", r"\bguided meditation\b",
]

APPLE_PAGE_URL = "https://podcasts.apple.com/us/podcast/id{pid}"
APPLE_ID_RE = re.compile(r"/id(\d{6,})\b")


# ──────────────────────────────────────────────────────────────────
#  Step 1: collect seeds
# ──────────────────────────────────────────────────────────────────

def _seeds_from_db(*, tier: str | None, max_seeds: int) -> list[dict]:
    """Pull active podcast sources with an iTunes ID we can scrape."""
    where = ["s.platform='podcast'", "s.status='active'"]
    if tier:
        where.append(f"json_extract_string(s.ingest_config,'$.tier')='{tier}'")
    sql = f"""
    SELECT s.source_id, s.display_name, s.native_handle,
           json_extract_string(s.discovery_path, '$.itunes_id') AS itunes_id,
           json_extract_string(s.discovery_path, '$.strategy') AS strategy
    FROM sources s
    WHERE {' AND '.join(where)}
    """
    con = _connect_with_retry(read_only=True)
    try:
        rows = con.execute(sql).fetchall()
    finally:
        try: con.close()
        except Exception: pass

    out = []
    for sid, name, handle, itunes_id, strategy in rows:
        if itunes_id and itunes_id.isdigit():
            out.append({
                "source_id": sid, "display_name": name,
                "feed_url": handle, "itunes_id": int(itunes_id),
            })
    out = out[:max_seeds]
    return out


def _resolve_itunes_id_by_feed(feed_url: str, client: httpx.Client) -> int | None:
    """If a podcast in our pool wasn't discovered via iTunes, try to recover its
    iTunes ID via the iTunes Search/Lookup API using the feed URL."""
    try:
        r = client.get(
            "https://itunes.apple.com/lookup",
            params={"media": "podcast", "entity": "podcast", "url": feed_url},
            timeout=15,
        )
        d = r.json()
        for x in d.get("results", []):
            if x.get("feedUrl", "").rstrip("/") == feed_url.rstrip("/"):
                return x.get("collectionId")
        if d.get("results"):
            return d["results"][0].get("collectionId")
    except Exception:
        return None
    return None


# ──────────────────────────────────────────────────────────────────
#  Step 2: scrape Apple page → related podcast IDs
# ──────────────────────────────────────────────────────────────────

async def _scrape_related_ids(itunes_id: int, client: httpx.AsyncClient,
                                sem: asyncio.Semaphore,
                                retry: int = 1) -> set[int]:
    """Return the set of OTHER podcast IDs that appear on this podcast's
    Apple page. These are Apple's 'You might also like' relations."""
    url = APPLE_PAGE_URL.format(pid=itunes_id)
    for attempt in range(retry + 1):
        try:
            async with sem:
                r = await client.get(url, headers={
                    "User-Agent": UA, "Accept-Language": "en"},
                    timeout=20, follow_redirects=True)
            if r.status_code != 200:
                return set()
            ids = {int(m.group(1)) for m in APPLE_ID_RE.finditer(r.text)}
            ids.discard(itunes_id)
            return ids
        except Exception:
            if attempt < retry:
                await asyncio.sleep(2)
                continue
            return set()
    return set()


# ──────────────────────────────────────────────────────────────────
#  Step 3 + 4: vote aggregation + iTunes lookup metadata
# ──────────────────────────────────────────────────────────────────

async def _resolve_candidate(candidate_id: int, vote_count: int,
                              client: httpx.AsyncClient,
                              sem: asyncio.Semaphore) -> dict | None:
    try:
        async with sem:
            r = await client.get(
                "https://itunes.apple.com/lookup",
                params={"id": candidate_id, "entity": "podcast"},
                timeout=15,
            )
        d = r.json()
        results = d.get("results") or []
        if not results:
            return None
        x = results[0]
        return {
            "itunes_id": candidate_id,
            "feed_url": x.get("feedUrl"),
            "display_name": x.get("collectionName"),
            "artist": x.get("artistName"),
            "genre": x.get("primaryGenreName"),
            "track_count": x.get("trackCount", 0),
            "release_date": x.get("releaseDate"),
            "country": x.get("country", "USA"),
            "vote_count": vote_count,
        }
    except Exception:
        return None


# ──────────────────────────────────────────────────────────────────
#  Step 5: quality filter
# ──────────────────────────────────────────────────────────────────

def _passes_quality(c: dict) -> tuple[bool, str]:
    name = (c.get("display_name") or "").lower()
    if not c.get("feed_url"):
        return False, "no_feed_url"
    if c.get("track_count", 0) < 5:
        return False, "too_few_episodes"
    for pat in BLOCKED_NAME_PATTERNS:
        if re.search(pat, name):
            return False, f"blocked_name_pattern:{pat}"
    if c.get("genre") in BLOCKED_GENRES:
        return False, f"blocked_genre:{c.get('genre')}"
    return True, "ok"


# ──────────────────────────────────────────────────────────────────
#  Step 6: admit
# ──────────────────────────────────────────────────────────────────

def _existing_pool() -> tuple[set[int], set[str]]:
    """Return (set_of_iTunes_ids_in_pool, set_of_feed_urls_in_pool)."""
    con = _connect_with_retry(read_only=True)
    try:
        rows = con.execute("""
            SELECT json_extract_string(discovery_path,'$.itunes_id'),
                   native_handle
            FROM sources WHERE platform='podcast'
        """).fetchall()
    finally:
        try: con.close()
        except Exception: pass
    ids = set()
    feeds = set()
    for itid, fu in rows:
        if itid and itid.isdigit():
            ids.add(int(itid))
        if fu and fu.startswith("http"):
            feeds.add(fu.rstrip("/"))
    return ids, feeds


def _admit(candidates: list[dict], *, source_seed_map: dict[int, list[int]],
            apply_topical_filter: bool = True) -> dict:
    """Insert new podcast sources from accepted candidates.

    When `apply_topical_filter=True` (default), each newly admitted source is
    classified by the topical filter (Gemini Flash) before being marked
    `active`. CUT decisions land as status='filtered_out' so the row exists
    for audit but doesn't get ingested. KEEP decisions land as 'active' as
    before. Filter failures fail-open (still admitted as 'active').
    """
    if not candidates:
        return {"inserted": 0, "kept_active": 0, "filtered_out": 0, "filter_errors": 0}
    inserted = 0
    kept_active = 0
    filtered_out = 0
    filter_errors = 0
    now = datetime.now(timezone.utc)
    # Build the topical filter classifier lazily — only if any new admissions
    # actually happen and the env supplies a Gemini key.
    classifier_client = None
    if apply_topical_filter:
        try:
            from google import genai as _genai
            from ..config import settings as _settings
            _cfg = _settings()
            if _cfg.gemini_api_key:
                classifier_client = _genai.Client(api_key=_cfg.gemini_api_key)
            else:
                print("  [warn] topical filter requested but GEMINI_API_KEY missing; "
                      "admitting candidates as 'active' without classification", flush=True)
        except Exception as e:
            print(f"  [warn] failed to init topical filter client: {e!r}", flush=True)
            classifier_client = None
    con = _connect_with_retry(read_only=False)
    try:
        for c in candidates:
            itunes_id = c["itunes_id"]
            seeds = source_seed_map.get(itunes_id, [])
            sid = f"podcast:f_{itunes_id}_v2"
            # Stable hash-style ID would be cleaner, but the existing pool uses
            # 'podcast:f_<12-hex>' for iTunes-discovered sources. We use the
            # iTunes ID directly here so the discovery_path is human-readable.
            existing = con.execute(
                "SELECT 1 FROM sources WHERE source_id=? OR native_handle=?",
                [sid, c["feed_url"]],
            ).fetchone()
            if existing:
                continue
            # Decide initial status. We don't yet have ingested episodes, so
            # the classifier sees only the show name + iTunes genre/artist.
            # That's enough signal for the obvious cuts (entertainment,
            # comedy, sports). Borderline cases will get re-evaluated by the
            # next periodic --clear sweep once episodes have been ingested.
            initial_status = "active"
            filter_notes = {}
            if classifier_client is not None:
                from .podcast_topical_filter import classify_show
                cluster_hint = c.get("genre")  # iTunes genre as a coarse hint
                decision = classify_show(
                    name=c.get("display_name") or "",
                    cluster=cluster_hint,
                    episode_titles=[],  # no episodes yet
                    show_notes_sample="",
                    client=classifier_client,
                )
                if decision is None:
                    filter_errors += 1
                else:
                    filter_notes = {"topical_filter": {
                        "decision": decision.decision,
                        "category": decision.category,
                        "reason": decision.reason,
                        "ts": now.isoformat(),
                        "stage": "admit",  # vs "clear" for the bulk run
                    }}
                    if decision.decision == "cut":
                        initial_status = "filtered_out"
                        filtered_out += 1
                    else:
                        kept_active += 1
            con.execute(
                """INSERT INTO sources (
                    source_id, platform, native_handle, display_name,
                    is_primary, discovery_path, ingest_config, status,
                    admitted_at, freshness_target_h, audience_size, notes
                ) VALUES (?, 'podcast', ?, ?, TRUE, ?, ?, ?, ?, 24, ?, ?)""",
                [
                    sid, c["feed_url"], c["display_name"],
                    json.dumps({
                        "strategy": "apple_related_graph",
                        "itunes_id": str(itunes_id),
                        "vote_count": c.get("vote_count"),
                        "from_seeds": seeds[:5],  # cap stored sample
                        "genre": c.get("genre"),
                        "artist": c.get("artist"),
                    }),
                    json.dumps({}),
                    initial_status,
                    now, c.get("track_count", -1),
                    json.dumps(filter_notes) if filter_notes else None,
                ],
            )
            inserted += 1
        con.commit()
    finally:
        try: con.close()
        except Exception: pass
    return {
        "inserted": inserted,
        "kept_active": kept_active,
        "filtered_out": filtered_out,
        "filter_errors": filter_errors,
    }


# ──────────────────────────────────────────────────────────────────
#  Driver
# ──────────────────────────────────────────────────────────────────

# Test cases — the user's three named-test podcasts. The discovery method
# is good if it surfaces ALL of these without us spelling them out as seeds.
TEST_CASE_IDS = {
    682478916:  "War on the Rocks",
    1437812041: "Net Assessment",
    1750736528: "Training Data (Sequoia)",
}


def run(*, seeds_tier: str | None = "T1", max_seeds: int = 80,
         min_votes: int = 1, dry_run: bool = False,
         concurrency: int = 6, explain_tests: bool = False) -> dict:
    seeds = _seeds_from_db(tier=seeds_tier, max_seeds=max_seeds)
    print(f"  seeds (tier={seeds_tier or 'all'}): {len(seeds)}", flush=True)
    if not seeds:
        return {"seeds": 0, "discovered": 0}

    in_pool_ids, in_pool_feeds = _existing_pool()
    print(f"  pool: {len(in_pool_ids)} iTunes IDs, {len(in_pool_feeds)} feed URLs already known",
          flush=True)

    async def _crawl():
        sem = asyncio.Semaphore(concurrency)
        async with httpx.AsyncClient(timeout=25, follow_redirects=True) as client:
            tasks = [_scrape_related_ids(s["itunes_id"], client, sem)
                     for s in seeds]
            return await asyncio.gather(*tasks)

    t0 = time.time()
    results = asyncio.run(_crawl())
    print(f"  crawled {len(seeds)} seeds in {time.time()-t0:.1f}s", flush=True)

    # Vote-tally — a candidate's score = number of seeds that surface it
    votes: Counter[int] = Counter()
    seeds_for: dict[int, list[int]] = {}
    for seed, related in zip(seeds, results):
        for rid in related:
            if rid in in_pool_ids:
                continue
            votes[rid] += 1
            seeds_for.setdefault(rid, []).append(seed["itunes_id"])

    print(f"  unique novel candidates: {len(votes)}", flush=True)
    above_threshold = [pid for pid, c in votes.items() if c >= min_votes]
    print(f"  candidates with ≥{min_votes} votes: {len(above_threshold)}", flush=True)

    # Test-case audit
    print()
    print("  TEST CASE AUDIT:")
    for pid, name in TEST_CASE_IDS.items():
        if pid in in_pool_ids:
            print(f"    [{pid}] {name:<30}  ALREADY IN POOL")
            continue
        v = votes.get(pid, 0)
        from_seeds = seeds_for.get(pid, [])
        seed_names = []
        for s_pid in from_seeds[:5]:
            for s in seeds:
                if s["itunes_id"] == s_pid:
                    seed_names.append(s["display_name"][:25])
                    break
        if v >= 1:
            print(f"    [{pid}] {name:<30}  ✓ found  (votes={v}, from: {seed_names})")
        else:
            print(f"    [{pid}] {name:<30}  ✗ NOT in any seed's related list")
    print()

    # Resolve metadata for high-vote candidates
    async def _resolve():
        sem = asyncio.Semaphore(concurrency)
        async with httpx.AsyncClient(timeout=20) as client:
            tasks = [_resolve_candidate(pid, votes[pid], client, sem)
                     for pid in above_threshold]
            return await asyncio.gather(*tasks)

    t1 = time.time()
    resolved = asyncio.run(_resolve())
    resolved = [r for r in resolved if r]
    print(f"  resolved {len(resolved)}/{len(above_threshold)} candidates in {time.time()-t1:.1f}s",
          flush=True)

    # Quality filter
    accepted: list[dict] = []
    rejected: Counter[str] = Counter()
    for c in resolved:
        if not c.get("feed_url"):
            rejected["no_feed_url"] += 1
            continue
        if c["feed_url"].rstrip("/") in in_pool_feeds:
            rejected["feed_already_in_pool"] += 1
            continue
        ok, why = _passes_quality(c)
        if not ok:
            rejected[why] += 1
            continue
        accepted.append(c)

    accepted.sort(key=lambda x: (-x.get("vote_count", 0), -(x.get("track_count") or 0)))
    print(f"  accepted: {len(accepted)}, rejected: {sum(rejected.values())} ({dict(rejected)})",
          flush=True)

    # Show top 15 accepted
    print()
    print("  TOP NEW DISCOVERIES (by vote count):")
    for c in accepted[:15]:
        marker = " ★" if c["itunes_id"] in TEST_CASE_IDS else ""
        print(f"    votes={c['vote_count']:>2}  {c['display_name'][:50]:<50}  ({c.get('genre','?')[:25]:<25}, {c['track_count']} eps){marker}")

    if dry_run:
        return {
            "seeds": len(seeds),
            "novel_candidates": len(votes),
            "above_threshold": len(above_threshold),
            "accepted": len(accepted),
            "test_cases": {
                k: votes.get(pid, 0) for pid, k in TEST_CASE_IDS.items()
            },
            "elapsed_s": round(time.time() - t0, 1),
        }

    # Admit (with topical filter applied at admission time)
    admit_result = _admit(accepted, source_seed_map=seeds_for)
    print(f"  admitted: {admit_result['inserted']} sources "
          f"(active={admit_result['kept_active']}, "
          f"filtered_out={admit_result['filtered_out']}, "
          f"filter_errors={admit_result['filter_errors']})",
          flush=True)

    return {
        "seeds": len(seeds),
        "novel_candidates": len(votes),
        "accepted": len(accepted),
        "admitted": admit_result["inserted"],
        "kept_active": admit_result["kept_active"],
        "filtered_out": admit_result["filtered_out"],
        "filter_errors": admit_result["filter_errors"],
        "test_cases_found": [
            (pid, name, votes.get(pid, 0))
            for pid, name in TEST_CASE_IDS.items()
        ],
        "elapsed_s": round(time.time() - t0, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds-from-tier", default="T1")
    ap.add_argument("--max-seeds", type=int, default=80)
    ap.add_argument("--min-votes", type=int, default=1)
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--explain-test-cases", action="store_true")
    args = ap.parse_args()
    out = run(
        seeds_tier=args.seeds_from_tier, max_seeds=args.max_seeds,
        min_votes=args.min_votes, concurrency=args.concurrency,
        dry_run=args.dry_run, explain_tests=args.explain_test_cases,
    )
    print()
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
