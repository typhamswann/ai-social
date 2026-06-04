"""Build / overlay per-persona streams from timeline_cloud (Twitter pool).

Two modes:
  --mode replace  : the stream is JUST the timeline_cloud (1:1 mapping).
                    Used when the persona has no multi-source subscriptions.
  --mode overlay  : the existing multi-source stream is kept and the cloud
                    items are blended in (cloud items at the top by score).
                    This is the right mode after Layer 2 source assignment
                    has given the personas multi-source subscriptions —
                    they get both their Twitter feed AND articles/podcasts/
                    charts as triggers. Matches real-Twitter attention
                    surface: ~60-70% Twitter feed, ~30-40% off-platform
                    content.

Run:
    PERSONA_DIR=personas_twitter STREAM_DIR=streams_twitter \\
        python scripts/twitter_pool_streams_from_cloud.py \\
            --date 2026-05-12 --mode overlay

Idempotent — re-running overwrites the streams.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from world_context.personas import generate as gen
from world_context.personas import follow_graph as fg
from world_context.streams.build import STREAM_DIR
from world_context.discovery import timeline_cloud as tc


def _to_stream_item(cloud_item: dict) -> dict:
    """Map a timeline_cloud entry to the stream-item schema decisions.decide()
    expects (item_id, source_id, body, body_snippet, title, score, metrics, etc.)."""
    author = cloud_item.get("author") or ""
    return {
        "item_id": cloud_item.get("tweet_id") or "",
        "source_id": f"twitter:{author}",
        "author_handle": author,
        "title": "",
        "body": cloud_item.get("body") or "",
        "body_snippet": (cloud_item.get("body") or "")[:300],
        "url": cloud_item.get("url") or "",
        "published_at": cloud_item.get("published_at"),
        "item_type": "post",
        "score": float(cloud_item.get("author_weight") or 1.0),
        "metrics": cloud_item.get("engagement") or {},
        # tweet_role tag matches what's stored on the sources row by
        # twitter_pool_build.py — engagement uses this to gate Frame-B vs C.
        "tweet_role": "external_social",
        # Source-pool tag (Phase 3) — drives the source-bucketed allocator.
        "source_pool": "cloud",
    }


def _classify_source_pool(source_id: str, item: dict) -> str:
    """Classify a stream item into a source-pool bucket. Mirrors the
    persona's `post_origin_dist` bucket scheme — when the persona
    allocates 30% of their reactive budget to article_share, we
    iterate items in the 'articles' pool until that slot is filled.

    Pool labels:
      cloud           — twitter (timeline cloud + broadcast Twitter)
      podcasts        — podcast insights (clip-eligible)
      articles        — RSS/Substack-article/news/arxiv/YC blogs
      charts          — Polymarket/Kalshi market-event items
      text_external   — HN comments / Substack essays (text only)
    """
    sid = (source_id or "").lower()
    if sid.startswith("twitter:") or sid.startswith("bluesky:"):
        return "cloud"
    if sid.startswith("podcast:"):
        return "podcasts"
    if sid.startswith("polymarket:") or sid.startswith("kalshi:"):
        if (item.get("item_type") or "") == "market_event":
            return "charts"
        return "text_external"
    if sid.startswith(("rss:", "arxiv:", "hf_papers:", "yc:")):
        return "articles"
    if sid.startswith("substack:"):
        # Substack essays = articles; extracted insights = text_external
        if (item.get("item_type") or "") == "article":
            return "articles"
        return "text_external"
    if sid.startswith("hn:") or sid.startswith("mastodon:") or sid.startswith("reddit:"):
        return "text_external"
    return "text_external"


def _load_existing_stream(out_path: Path) -> list[dict]:
    """Load a previously-written multi-source stream (if any)."""
    if not out_path.exists():
        return []
    out = []
    for line in out_path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            d = json.loads(line)
        except Exception:
            continue
        # Tag source_pool on existing items so the source-bucketed
        # allocator can read it consistently. Idempotent — already-tagged
        # items pass through.
        if "source_pool" not in d:
            d["source_pool"] = _classify_source_pool(d.get("source_id") or "", d)
        out.append(d)
    return out


def build_streams_for_date(date: str, *, pool_dir: Path | None = None,
                           min_items: int = 5,
                           mode: str = "overlay",
                           cap: int = 150,
                           verbose: bool = True) -> dict:
    """For every persona in `pool_dir` with a timeline_cloud/<date>.jsonl,
    write or overlay a stream file. Returns summary stats.

    `mode`:
      "overlay" — append cloud items to the existing multi-source stream
                  (which streams.build produced via Layer 2 subscriptions).
                  Cloud items get high score so they bubble into the top-
                  N slot the engagement runner considers.
      "replace" — the stream is JUST the cloud (legacy behavior; the
                  Twitter-only pool's first iteration).
    """
    pool_dir = pool_dir or gen.PERSONA_DIR
    out_dir = STREAM_DIR / date
    out_dir.mkdir(parents=True, exist_ok=True)

    n_written = 0
    n_skipped_empty = 0
    total_items = 0
    n_overlay_with_multi = 0
    for pdir in sorted(pool_dir.iterdir()):
        if not pdir.is_dir():
            continue
        pid = pdir.name
        cloud_items = tc.load(pid, date)
        if len(cloud_items) < min_items:
            # No cloud, but if there's an existing multi-source stream, keep
            # it. Still re-write to apply source_pool tagging via the loader.
            if mode == "overlay" and (out_dir / f"{pid}.jsonl").exists():
                existing = _load_existing_stream(out_dir / f"{pid}.jsonl")
                with (out_dir / f"{pid}.jsonl").open("w") as f:
                    for it in existing:
                        f.write(json.dumps(it, default=str) + "\n")
                n_written += 1
                total_items += len(existing)
            else:
                n_skipped_empty += 1
            continue

        cloud_items.sort(key=lambda c: c.get("published_at") or "", reverse=True)
        cloud_stream_items = [_to_stream_item(c) for c in cloud_items]

        out_path = out_dir / f"{pid}.jsonl"
        if mode == "overlay":
            existing = _load_existing_stream(out_path)
            if existing:
                n_overlay_with_multi += 1
            # Score normalization: cloud items use raw author_weight (1.0-86.0)
            # while multi-source items use the streams.build composite score
            # (typically 0.0001-0.0003 because it's subscription × recency ×
            # topic × engagement, each < 1). Without normalization, every
            # cloud item outranks every multi-source item by 10000×.
            # Rescale BOTH to [0, 1] so they're comparable.
            def _max_score(items):
                vs = [float(it.get("score") or 0) for it in items]
                vs = [v for v in vs if v > 0]
                return max(vs) if vs else 1.0
            cloud_max = _max_score(cloud_stream_items)
            existing_max = _max_score(existing)
            # Normalize within each pool to [0, 1]
            for it in cloud_stream_items:
                v = float(it.get("score") or 0)
                it["score"] = (v / cloud_max) if cloud_max > 0 else 0
            for it in existing:
                v = float(it.get("score") or 0)
                it["score"] = (v / existing_max) if existing_max > 0 else 0
            # Sort each pool by normalized score, descending
            cloud_stream_items.sort(key=lambda r: -float(r.get("score") or 0))
            existing.sort(key=lambda r: -float(r.get("score") or 0))
            # Quota-merge — real Twitter attention surface is ~65% Twitter
            # feed / 35% off-platform content. Build the top of the stream
            # to mirror that mix so the friction prompt's top-20% sees
            # both. Without this quota, the cloud's 5× volume advantage
            # over multi-source items would crowd out all articles/clips.
            #
            # We carve the final stream into two zones:
            #   - HEAD (first 30 items): strict 65/35 alternation. These are
            #     what the engagement runner's top-20% will draw from.
            #   - TAIL (remaining items): free-rank by normalized score.
            head_n = min(30, cap)
            cloud_head_quota = int(head_n * 0.65)
            multi_head_quota = head_n - cloud_head_quota
            cloud_head = cloud_stream_items[:cloud_head_quota]
            multi_head = existing[:multi_head_quota]
            # Interleave so head ordering alternates cloud / multi-source,
            # picking from each in score-rank order.
            head: list[dict] = []
            ci = mi = 0
            while len(head) < head_n and (ci < len(cloud_head) or mi < len(multi_head)):
                # Pull from whichever pool has the higher relative quota fill.
                cloud_fill = ci / max(1, cloud_head_quota)
                multi_fill = mi / max(1, multi_head_quota)
                if multi_fill < cloud_fill and mi < len(multi_head):
                    head.append(multi_head[mi]); mi += 1
                elif ci < len(cloud_head):
                    head.append(cloud_head[ci]); ci += 1
                elif mi < len(multi_head):
                    head.append(multi_head[mi]); mi += 1
            # Tail: the remaining items from both pools, score-sorted.
            tail = cloud_stream_items[ci:] + existing[mi:]
            tail.sort(key=lambda r: -float(r.get("score") or 0))
            combined = head + tail
            combined = combined[:cap]
            # Encode quota ordering into the score so the engagement runner
            # (which re-sorts by score) honors our head/tail structure. Head
            # items get scores in (0.7, 1.0]; tail items get (0, 0.7]. Within
            # each zone, position determines rank.
            for i, it in enumerate(combined):
                if i < len(head):
                    it["score"] = 1.0 - (i / max(1, head_n)) * 0.3   # 1.0 → 0.7
                else:
                    tail_pos = i - len(head)
                    tail_len = max(1, len(combined) - len(head))
                    it["score"] = 0.7 - (tail_pos / tail_len) * 0.7  # 0.7 → 0.0
            with out_path.open("w") as f:
                for it in combined:
                    f.write(json.dumps(it, default=str) + "\n")
            n_written += 1
            total_items += len(combined)
            if verbose:
                src_count = {}
                for it in combined:
                    p = (it.get("source_id") or "").split(":", 1)[0]
                    src_count[p] = src_count.get(p, 0) + 1
                top_platforms = ", ".join(f"{p}={n}" for p, n in sorted(src_count.items(), key=lambda kv: -kv[1])[:5])
                print(f"  ✓ {pid}  {len(combined)} items  [{top_platforms}]")
        else:
            # Replace mode — write only the cloud items
            with out_path.open("w") as f:
                for it in cloud_stream_items:
                    f.write(json.dumps(it, default=str) + "\n")
            n_written += 1
            total_items += len(cloud_stream_items)
            if verbose:
                print(f"  ✓ {pid}  {len(cloud_stream_items)} items (cloud only)")

    summary = {
        "date": date,
        "mode": mode,
        "pool_dir": str(pool_dir),
        "stream_dir": str(out_dir),
        "n_streams_written": n_written,
        "n_overlay_with_multi_source": n_overlay_with_multi,
        "n_personas_skipped_empty_cloud": n_skipped_empty,
        "total_stream_items": total_items,
    }
    if verbose:
        print()
        print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--date", required=True)
    p.add_argument("--pool-dir", default=None,
                   help="Persona pool dir (default: PERSONA_DIR env var)")
    p.add_argument("--min-items", type=int, default=5)
    p.add_argument("--mode", default="overlay", choices=["overlay", "replace"],
                   help="overlay (cloud + multi-source) | replace (cloud only).")
    p.add_argument("--cap", type=int, default=150,
                   help="Max items per persona stream after merge.")
    args = p.parse_args()
    pool = Path(args.pool_dir) if args.pool_dir else None
    build_streams_for_date(
        args.date, pool_dir=pool, min_items=args.min_items,
        mode=args.mode, cap=args.cap,
    )


if __name__ == "__main__":
    main()
