"""
Tweet-role classification for world-context sources.

Each source gets one of three values for `sources.tweet_role`:

  mainstream       — items can naturally be shared by URL in a tweet
                     (Substack posts, blog posts, news articles, papers,
                     prediction markets, GitHub repos/releases, YouTube videos,
                     podcast episodes).

  forum            — community/comment-thread sources whose content is NOT
                     shareable by URL on Twitter as a social norm. The persona
                     reads them as INFORMATION INPUT only; any post triggered by
                     them must be a standalone insight that doesn't reference
                     the trigger.
                     Includes: HN, Reddit, StackExchange, Lobsters, niche forums.

  external_social  — content from another social platform that the persona
                     consumed but cannot directly engage with in-platform.
                     Currently: Twitter sources used as outside-world signal.
                     Treated like `forum` for routing (no Frame-B link share),
                     but kept distinct so we can later add quote-of-real-tweet
                     behaviour, Bluesky bridging, etc.

Why this matters: Stage-3 streams currently treat every item as a possible post
trigger, and the friction prompt writes posts that read as direct responses to
the item without the URL surfaced. That fails on Twitter when the source isn't
mainstream-postable: the audience has no antecedent for the post. `tweet_role`
is the routing signal that lets Stage-4 pick the right posting frame:
  Frame B (link-share) — only mainstream sources
  Frame C (standalone) — any source, with a hard "audience can't see the
                         trigger" gate
  Frame A (in-platform) — handled separately via platform_posts
"""

from __future__ import annotations

from typing import Iterable

from . import storage


# ── Defaults by platform ──────────────────────────────────────────────────────

PLATFORM_DEFAULT_ROLE: dict[str, str] = {
    # Linkable mainstream
    "substack":      "mainstream",
    "arxiv":         "mainstream",
    "rss":           "mainstream",   # most blogs/news; per-source overrides below
    "github":        "mainstream",
    "youtube":       "mainstream",
    "polymarket":    "mainstream",
    "manifold":      "mainstream",
    "kalshi":        "mainstream",

    # Forum / community thread — never the URL of a tweet
    "hn":            "forum",
    "reddit":        "forum",
    "stackexchange": "forum",

    # External social — consumed as input, but not Frame-B-linkable.
    "twitter":       "external_social",
    "bluesky":       "external_social",
    "threads":       "external_social",
    "tiktok":        "external_social",
    "instagram":     "external_social",
    "linkedin":      "external_social",
    "quora":         "external_social",
    "discord":       "external_social",
    "telegram":      "external_social",

    # Generic web fetch — assume mainstream blog/news; add overrides if wrong.
    "firecrawl":     "mainstream",
}


# ── Per-source overrides ──────────────────────────────────────────────────────
#
# Use sparingly — only for sources that buck the platform default. The classic
# case is RSS feeds that point to forum-shaped destinations (Lobsters, niche
# forum aggregators). Add new entries here when an audit catches one.

SOURCE_OVERRIDES: dict[str, str] = {
    # RSS → forum: link aggregators / forum digests dressed as RSS
    "rss:https://lobste.rs/rss":
        "forum",
    "rss:https://www.audiosciencereview.com/forum/index.php?forums/-/index.rss":
        "forum",
}


# Sentinel returned when a platform isn't mapped (e.g. a new adapter shows up
# without an entry here). Treat as `forum` to be conservative — a new source
# will only enter Frame-C posting until it's explicitly admitted to mainstream.
UNKNOWN_PLATFORM_FALLBACK = "forum"


VALID_ROLES = ("mainstream", "forum", "external_social")


# ── API ───────────────────────────────────────────────────────────────────────

def classify(source_id: str, platform: str) -> str:
    """Return the tweet_role for a (source_id, platform) pair, applying overrides."""
    if source_id in SOURCE_OVERRIDES:
        return SOURCE_OVERRIDES[source_id]
    return PLATFORM_DEFAULT_ROLE.get(platform, UNKNOWN_PLATFORM_FALLBACK)


def is_linkable(source_id: str, platform: str) -> bool:
    """Convenience: True iff Frame-B link-share is the natural posting move."""
    return classify(source_id, platform) == "mainstream"


# ── DB-backed lookup (cached) ─────────────────────────────────────────────────
#
# Stage-4's decide() loop has only the source_id (off the item), not the
# platform. Use this helper to resolve the tweet_role from the DB. Cached
# in-process so a 100-item daily stream doesn't issue 100 SELECTs.

_role_cache: dict[str, str] = {}


def tweet_role_for_source(source_id: str | None) -> str:
    """Return the tweet_role of `source_id` from the sources table.

    Falls back to `UNKNOWN_PLATFORM_FALLBACK` ("forum") on any miss — i.e.
    unknown source_id, NULL tweet_role, or DB error. The conservative fallback
    means an item from an un-classified source will only enter Frame-C posting,
    never Frame-B.

    SPECIAL CASE: source_role='broadcast' Twitter sources are Frame-B-eligible
    even though their platform default is 'external_social'. A persona on
    Twitter CAN quote-tweet @sama / @OpenAI / @karpathy etc. — the URL
    renders as an embedded tweet card, just like a link card for an
    article. So broadcast Twitter is mainstream-shareable in our simulator.
    """
    if not source_id:
        return UNKNOWN_PLATFORM_FALLBACK
    if source_id in _role_cache:
        return _role_cache[source_id]
    try:
        with storage.connect(read_only=True) as con:
            row = con.execute(
                "SELECT tweet_role, platform, source_role FROM sources WHERE source_id = ?",
                [source_id],
            ).fetchone()
    except Exception:
        _role_cache[source_id] = UNKNOWN_PLATFORM_FALLBACK
        return UNKNOWN_PLATFORM_FALLBACK
    if not row:
        _role_cache[source_id] = UNKNOWN_PLATFORM_FALLBACK
        return UNKNOWN_PLATFORM_FALLBACK
    role, platform, source_role = row
    # Broadcast Twitter sources promote to mainstream — they are
    # quote-tweetable even though their platform default is external_social.
    if source_role == "broadcast" and platform == "twitter":
        _role_cache[source_id] = "mainstream"
        return "mainstream"
    if role and role in VALID_ROLES:
        _role_cache[source_id] = role
        return role
    # NULL tweet_role: derive from platform via classify() so we degrade
    # gracefully even if backfill hasn't been run yet.
    derived = classify(source_id, platform or "")
    _role_cache[source_id] = derived
    return derived


def reset_cache() -> None:
    """Clear the in-process tweet_role cache (for tests / long-running processes)."""
    _role_cache.clear()


def backfill(*, dry_run: bool = False) -> dict:
    """Apply tweet_role to every row in `sources`.

    Idempotent. Returns a stats dict for verification.

      - dry_run=True: classify but don't write.
    """
    storage.init_schema()
    stats = {
        "scanned": 0,
        "would_set": {"mainstream": 0, "forum": 0, "external_social": 0},
        "by_platform": {},
        "overrides_applied": [],
        "unknown_platforms": [],
        "changed": 0,
        "unchanged": 0,
    }
    with storage.connect() as con:
        rows = con.execute(
            "SELECT source_id, platform, tweet_role FROM sources"
        ).fetchall()
        for source_id, platform, current_role in rows:
            stats["scanned"] += 1
            new_role = classify(source_id, platform)
            stats["would_set"][new_role] += 1
            stats["by_platform"].setdefault(platform, {"mainstream": 0, "forum": 0, "external_social": 0})
            stats["by_platform"][platform][new_role] += 1
            if source_id in SOURCE_OVERRIDES:
                stats["overrides_applied"].append((source_id, new_role))
            if platform not in PLATFORM_DEFAULT_ROLE:
                stats["unknown_platforms"].append((source_id, platform))
            if current_role == new_role:
                stats["unchanged"] += 1
                continue
            if not dry_run:
                con.execute(
                    "UPDATE sources SET tweet_role = ? WHERE source_id = ?",
                    [new_role, source_id],
                )
            stats["changed"] += 1
        if not dry_run:
            con.commit()
    return stats


def stats() -> dict:
    """Quick read-only summary of the current tweet_role distribution."""
    with storage.connect(read_only=True) as con:
        total = con.execute("SELECT COUNT(*) FROM sources").fetchone()[0]
        unset = con.execute(
            "SELECT COUNT(*) FROM sources WHERE tweet_role IS NULL"
        ).fetchone()[0]
        by_role = dict(con.execute(
            "SELECT COALESCE(tweet_role, 'NULL'), COUNT(*) "
            "FROM sources GROUP BY 1 ORDER BY 2 DESC"
        ).fetchall())
        by_platform_role = con.execute(
            "SELECT platform, COALESCE(tweet_role, 'NULL'), COUNT(*) "
            "FROM sources GROUP BY 1, 2 ORDER BY platform, 2"
        ).fetchall()
    return {
        "total": total,
        "unset": unset,
        "by_role": by_role,
        "by_platform_role": by_platform_role,
    }


# ── CLI ───────────────────────────────────────────────────────────────────────

def _print_stats(s: dict) -> None:
    print(f"sources: {s['total']} ({s['unset']} with NULL tweet_role)")
    print("  by role:")
    for role, n in s["by_role"].items():
        print(f"    {role:18s} {n:4d}")
    print("  by (platform, role):")
    last_plat = None
    for plat, role, n in s["by_platform_role"]:
        if plat != last_plat:
            print(f"    {plat}")
            last_plat = plat
        print(f"      {role:18s} {n:4d}")


def main() -> None:
    import argparse
    import json
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    bf = sub.add_parser("backfill", help="apply tweet_role to all sources")
    bf.add_argument("--dry-run", action="store_true")
    sub.add_parser("stats", help="print tweet_role distribution")
    args = parser.parse_args()
    if args.cmd == "backfill":
        s = backfill(dry_run=args.dry_run)
        print(json.dumps({k: v for k, v in s.items() if k != "by_platform"}, indent=2, default=str))
        print()
        print("by_platform breakdown:")
        for plat, counts in sorted(s["by_platform"].items()):
            print(f"  {plat:18s} {counts}")
    elif args.cmd == "stats":
        _print_stats(stats())


if __name__ == "__main__":
    main()
