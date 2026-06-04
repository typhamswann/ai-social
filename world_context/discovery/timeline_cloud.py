"""Per-persona timeline-cloud harvest (2026-05-12 ambient-grounding feature).

For each persona built from a Twitter user, persist a daily snapshot of
recent posts from the accounts they RT / reply-to / follow. This cloud
grounds the ambient post generator — instead of posting from a pure-life-
world vacuum, the ambient prompt sees ~30 tweets that have been in this
persona's feed today.

Pipeline:
  1. Union all per-persona follow_graphs → unique target handles
     (keyed by handle; one fetch serves many personas)
  2. For each unique target, fetch their recent tweets via the existing
     TwitterAdapter
  3. Fan out: for each persona, filter cloud to their own follow-graph
     targets, sort/diversify/weight, write to
     personas/<pid>/timeline_cloud/<date>.jsonl

Sampling for the prompt (when ambient fires):
  - Diversity-by-author capped at 2 tweets per author
  - Combined score: author_follow_graph_weight × log(1 + tweet_engagement)
  - Take top-k (default 30)
"""

from __future__ import annotations

import json
import math
import random
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Iterable

from ..personas.generate import PERSONA_DIR
from ..personas import follow_graph as _fg
from .. import config


# Recency window for cloud tweets — matches Stage 1's stream eligibility.
DEFAULT_RECENCY_HOURS = 72

# Zero-yield blocklist — handles that returned 0 tweets recently. Added
# 2026-05-22 after observing ~30% of the top-800 targets returned n=0
# (private/suspended/inactive accounts). Skipping them on subsequent runs
# frees Apify budget for targets that actually yield. Auto-expires after
# `BLOCKLIST_TTL_DAYS` so accounts that come back to life get re-checked.
_BLOCKLIST_PATH = Path("data/timeline_cloud/zero_yield.json")
BLOCKLIST_TTL_DAYS = 7


def _load_zero_yield_blocklist() -> set[str]:
    """Return the set of handles to skip — handles that yielded 0 tweets
    within the last BLOCKLIST_TTL_DAYS days. Reads the on-disk JSON if
    present; returns empty set on any error or when env var
    USE_ZERO_YIELD_BLOCKLIST=0 is set."""
    import os
    if os.environ.get("USE_ZERO_YIELD_BLOCKLIST") == "0":
        return set()
    if not _BLOCKLIST_PATH.exists():
        return set()
    try:
        data = json.loads(_BLOCKLIST_PATH.read_text())
    except Exception:
        return set()
    cutoff = datetime.now(timezone.utc) - timedelta(days=BLOCKLIST_TTL_DAYS)
    fresh = set()
    for handle, ts_str in data.items():
        try:
            ts = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            if ts >= cutoff:
                fresh.add(handle.lower())
        except Exception:
            continue
    return fresh


def _persist_zero_yield_blocklist(zero_handles: Iterable[str]) -> None:
    """Merge the given handles into the on-disk blocklist with a current
    timestamp. Existing entries keep their (older) timestamps; new entries
    or repeat-zero-yielders get refreshed. Old entries auto-expire on the
    next load via _load_zero_yield_blocklist."""
    _BLOCKLIST_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        existing = json.loads(_BLOCKLIST_PATH.read_text()) if _BLOCKLIST_PATH.exists() else {}
    except Exception:
        existing = {}
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    for h in zero_handles:
        existing[h.lower()] = now_iso
    _BLOCKLIST_PATH.write_text(json.dumps(existing, indent=2, sort_keys=True))


def _is_twitter_persona(persona_id: str) -> bool:
    """A persona is Twitter-derived iff its primary platform handle is twitter."""
    members_path = PERSONA_DIR / persona_id / "members.json"
    if not members_path.exists():
        return False
    try:
        members = json.loads(members_path.read_text())
    except Exception:
        return False
    for m in members:
        kh = m.get("known_handles") or {}
        if "twitter" in kh or "x" in kh:
            return True
    return False


def union_targets(persona_ids: Iterable[str]) -> dict[str, list[str]]:
    """Across the given personas, return {target_handle: [persona_ids that follow it]}.

    Used to dedupe API calls: if 50 personas all RT @sama, we fetch @sama once
    and fan its tweets out to all 50.
    """
    target_to_personas: dict[str, list[str]] = {}
    for pid in persona_ids:
        g = _fg.load(pid)
        if not g:
            continue
        for tgt in (g.get("weights") or {}):
            target_to_personas.setdefault(tgt, []).append(pid)
    return target_to_personas


def cloud_dir(persona_id: str, date: str) -> Path:
    return PERSONA_DIR / persona_id / "timeline_cloud" / f"{date}.jsonl"


def _fetch_target_tweets(handle: str, n: int = 50, since: datetime | None = None) -> list[dict]:
    """Pull recent tweets for one target handle via the existing TwitterAdapter.

    Returns a list of normalized dicts ready to write to a persona's
    timeline_cloud jsonl.
    """
    from ..adapters.twitter import TwitterAdapter
    adapter = TwitterAdapter(tweets_per_call=n)
    fake_source = {
        "source_id": f"twitter:{handle}",
        "native_handle": handle,
        "platform": "twitter",
        "ingest_config": {},
    }
    try:
        result = adapter.fetch(fake_source, since_ts=since, depth_target=n)
    except Exception as e:
        return [{"_error": f"fetch {handle}: {type(e).__name__}: {e}"}]
    if not result.items:
        return []
    out: list[dict] = []
    for item in result.items:
        if item.published_at and since and item.published_at < since:
            continue
        out.append({
            "author": (item.author_handle or handle).lower(),
            "tweet_id": item.native_id,
            "body": item.body or "",
            "published_at": item.published_at.isoformat() if item.published_at else None,
            "engagement": {
                "likes": (item.metrics or {}).get("favoriteCount") or 0,
                "rts":   (item.metrics or {}).get("retweetCount") or 0,
                "replies": (item.metrics or {}).get("replyCount") or 0,
                "views": (item.metrics or {}).get("viewCount") or 0,
            },
            "is_reply": bool((item.metrics or {}).get("isReply")),
            "is_quote": bool((item.metrics or {}).get("isQuote")),
            "url": item.url,
        })
    return out


def harvest_for_date(date: str, *,
                     persona_ids: Iterable[str] | None = None,
                     tweets_per_target: int = 50,
                     recency_hours: int = DEFAULT_RECENCY_HOURS,
                     max_targets: int | None = None,
                     concurrency: int = 8,
                     verbose: bool = True) -> dict:
    """Main entry point. Harvests cloud tweets for all (or a subset of)
    Twitter-derived personas for the given date.

    `max_targets`: hard cap on the number of unique target handles to fetch.
    Useful for cost control on first-time builds. None = no cap.

    `concurrency`: number of Apify fetches in flight at once. xquik is
    search-based and tolerates 8-16 well; bump higher on paid tier if rate
    limits don't kick in.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed
    config.load_env()
    if persona_ids is None:
        persona_ids = [d.name for d in PERSONA_DIR.iterdir()
                       if d.is_dir() and _is_twitter_persona(d.name)]
    else:
        persona_ids = [p for p in persona_ids if _is_twitter_persona(p)]
    persona_ids = list(persona_ids)
    if verbose:
        print(f"Harvesting timeline cloud for {len(persona_ids)} Twitter-derived personas on {date}")

    target_to_personas = union_targets(persona_ids)

    # Skip handles known to return 0 tweets recently (see
    # _load_zero_yield_blocklist). Trims ~25-30% of stale targets, freeing
    # budget for active accounts.
    blocklist = _load_zero_yield_blocklist()
    if blocklist:
        before = len(target_to_personas)
        target_to_personas = {t: ps for t, ps in target_to_personas.items()
                               if t.lower() not in blocklist}
        if verbose:
            print(f"  zero-yield blocklist: skipped {before - len(target_to_personas)} stale handles "
                  f"(blocklist size: {len(blocklist)}, TTL: {BLOCKLIST_TTL_DAYS}d)")

    if max_targets:
        # Rank targets by total follow-graph weight (sum across personas) so
        # cost-capped runs grab the most-load-bearing handles first.
        weight_sums: dict[str, float] = {}
        for pid in persona_ids:
            g = _fg.load(pid) or {}
            for tgt, w in (g.get("weights") or {}).items():
                weight_sums[tgt] = weight_sums.get(tgt, 0.0) + float(w)
        ranked = sorted(target_to_personas.keys(),
                        key=lambda t: -weight_sums.get(t, 0.0))
        target_to_personas = {t: target_to_personas[t] for t in ranked[:max_targets]}
    if verbose:
        print(f"  unique targets to fetch: {len(target_to_personas)}")

    since = datetime.now(timezone.utc) - timedelta(hours=recency_hours)
    since_naive = since.replace(tzinfo=None)

    # 1. Fetch each unique target once, in parallel. Each fetch is an
    # independent Apify run — no shared state between threads.
    cache: dict[str, list[dict]] = {}
    n_done = 0
    targets = list(target_to_personas.keys())
    if verbose:
        print(f"    fetching with concurrency={concurrency}")
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = {pool.submit(_fetch_target_tweets, t, tweets_per_target, since): t for t in targets}
        for fut in as_completed(futs):
            tgt = futs[fut]
            try:
                cache[tgt] = fut.result()
            except Exception as e:
                cache[tgt] = [{"_error": f"{type(e).__name__}: {e}"}]
            n_done += 1
            if verbose and (n_done % 25 == 0 or n_done == len(targets)):
                print(f"    [{n_done}/{len(targets)}] fetched (last: @{tgt}, n={len([x for x in cache[tgt] if '_error' not in x])})", flush=True)

    # 2. Fan out — write per-persona jsonl filtered to their own follow_graph.
    n_personas_with_cloud = 0
    total_cloud_items = 0
    for pid in persona_ids:
        g = _fg.load(pid)
        if not g:
            continue
        weights = g.get("weights") or {}
        if not weights:
            continue
        cloud_items: list[dict] = []
        for tgt, w in weights.items():
            tweets = cache.get(tgt) or []
            for tw in tweets:
                if "_error" in tw:
                    continue
                cloud_items.append({**tw, "author_weight": float(w)})
        if not cloud_items:
            continue
        out_path = cloud_dir(pid, date)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w") as f:
            for it in cloud_items:
                f.write(json.dumps(it, default=str) + "\n")
        n_personas_with_cloud += 1
        total_cloud_items += len(cloud_items)

    # Update zero-yield blocklist with handles that returned no usable
    # tweets this run. Excludes _error responses (those are transient and
    # shouldn't get blocked).
    zero_yield_handles = [
        tgt for tgt, tweets in cache.items()
        if tweets and not any("_error" in tw for tw in tweets) and
           len([tw for tw in tweets if "_error" not in tw]) == 0
    ]
    # Also handle the literal-empty-list case (no error, no tweets):
    zero_yield_handles += [tgt for tgt, tweets in cache.items() if not tweets]
    if zero_yield_handles:
        _persist_zero_yield_blocklist(zero_yield_handles)
        if verbose:
            print(f"  blocklist updated: added/refreshed {len(zero_yield_handles)} zero-yield handles")

    summary = {
        "date": date,
        "n_personas_processed": len(persona_ids),
        "n_unique_targets_fetched": len(target_to_personas),
        "n_personas_with_cloud_written": n_personas_with_cloud,
        "total_cloud_items_across_personas": total_cloud_items,
        "n_zero_yield_added_to_blocklist": len(zero_yield_handles),
    }
    if verbose:
        print(f"Done: {json.dumps(summary, indent=2)}")
    return summary


# ── Sampler + prompt-block renderer (used by engagement runtime) ──────────────


def load(persona_id: str, date: str) -> list[dict]:
    """Read a persona's timeline_cloud for the given date. Returns [] when
    absent / unreadable."""
    p = cloud_dir(persona_id, date)
    if not p.exists():
        return []
    out: list[dict] = []
    for line in p.read_text().splitlines():
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except Exception:
            continue
    return out


def _composite_score(item: dict) -> float:
    """Score = author_weight × log(1 + engagement_sum). Engagement collapses
    likes + rts + replies into a single signal; we don't care about absolute
    magnitudes, just rank order."""
    w = float(item.get("author_weight") or 0.0)
    eng = item.get("engagement") or {}
    e_sum = int(eng.get("likes") or 0) + int(eng.get("rts") or 0) + int(eng.get("replies") or 0)
    return w * math.log1p(max(0, e_sum))


def sample(items: list[dict], *, k: int = 30,
           per_author_cap: int = 2,
           seed: int | None = None) -> list[dict]:
    """Diversity-by-author sampling, weighted by composite score.

    Algorithm:
      1. Sort items by score (descending)
      2. Walk the sorted list; admit each item if its author has <
         per_author_cap admitted items yet; skip otherwise
      3. Stop when we have k items

    This guarantees no single author dominates the cloud while still
    surfacing the loudest signals first.
    """
    if not items:
        return []
    rng = random.Random(seed)
    scored = [(it, _composite_score(it) + rng.random() * 0.01) for it in items]
    scored.sort(key=lambda x: -x[1])
    out: list[dict] = []
    per_author: dict[str, int] = {}
    for it, _ in scored:
        a = (it.get("author") or "").lower()
        if per_author.get(a, 0) >= per_author_cap:
            continue
        out.append(it)
        per_author[a] = per_author.get(a, 0) + 1
        if len(out) >= k:
            break
    return out


def _format_relation(rt_count: int, reply_count: int) -> str:
    """Compact relation tag for the prompt block."""
    parts = []
    if rt_count:
        parts.append(f"RT-target ×{rt_count}")
    if reply_count:
        parts.append(f"reply-target ×{reply_count}")
    return ", ".join(parts) or "follow"


def _hours_ago(ts_iso: str | None) -> str:
    if not ts_iso:
        return "?"
    try:
        ts = datetime.fromisoformat(ts_iso.replace("Z", "+00:00"))
    except Exception:
        return "?"
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    delta = datetime.now(timezone.utc) - ts
    h = max(0, int(delta.total_seconds() // 3600))
    if h < 1:
        return "<1h"
    if h < 48:
        return f"{h}h"
    return f"{h // 24}d"


def render_for_prompt(items: list[dict], *,
                      follow_graph: dict | None = None,
                      max_chars: int = 4000) -> str:
    """Render a sampled item list as the TIMELINE-CLOUD block injected into
    the ambient friction prompt.

    `follow_graph`: optional dict so we can include rt/reply counts next to
    each tweet ("RT-target ×8") for the model's awareness.
    """
    if not items:
        return ""
    rt_counts = (follow_graph or {}).get("rt_targets") or {}
    reply_counts = (follow_graph or {}).get("reply_targets") or {}
    lines: list[str] = []
    for it in items:
        a = (it.get("author") or "").lower()
        rt_n = rt_counts.get(a, 0)
        reply_n = reply_counts.get(a, 0)
        rel = _format_relation(rt_n, reply_n)
        age = _hours_ago(it.get("published_at"))
        body = (it.get("body") or "").strip().replace("\n", " ")
        if len(body) > 280:
            body = body[:277] + "…"
        line = f"  • @{a} ({age}, {rel}): {body!r}"
        lines.append(line)
        if sum(len(l) for l in lines) > max_chars:
            break
    return "\n".join(lines)


def main() -> None:
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--date", required=True, help="ISO date (YYYY-MM-DD) for the harvest")
    p.add_argument("--personas", default=None,
                   help="Path to a newline-delimited persona id list; default: all twitter-derived personas")
    p.add_argument("--max-targets", type=int, default=None,
                   help="Cap on unique target handles to fetch (cost guard)")
    p.add_argument("--tweets-per-target", type=int, default=50)
    p.add_argument("--recency-hours", type=int, default=DEFAULT_RECENCY_HOURS)
    p.add_argument("--concurrency", type=int, default=8,
                   help="Parallel Apify fetches in flight")
    args = p.parse_args()
    persona_ids = None
    if args.personas:
        persona_ids = [l.strip() for l in Path(args.personas).read_text().splitlines() if l.strip()]
    harvest_for_date(
        args.date,
        persona_ids=persona_ids,
        tweets_per_target=args.tweets_per_target,
        recency_hours=args.recency_hours,
        max_targets=args.max_targets,
        concurrency=args.concurrency,
    )


if __name__ == "__main__":
    main()
