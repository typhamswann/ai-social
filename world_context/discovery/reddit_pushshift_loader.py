"""
Reddit Pushshift / Arctic-Shift loader — bulk-imports per-subreddit archives from
academictorrents.com into the items + sources tables for persona harvesting.

This is the highest-leverage diversity move: today's pool has 31 qualifying Reddit
authors (because the live Apify scraper only returns post listings, no comment
trees). Pushshift dumps include EVERY comment back to 2005, with full author handles.
A single subreddit like r/cooking has tens of thousands of users with 10+ comments.

Workflow (one-time + occasional refresh):

  1. Get the Pushshift archive torrent. The 2005-06 to 2024-12 dump:
       https://academictorrents.com/details/1614740ac8c94505e4ecb9d88be8bed7b6afddd4
     Use a torrent client (qBittorrent, Transmission). The full torrent is ~2 TB
     but the file structure lets you selectively download just specific subreddit
     folders. Pick the subreddits via the client's file selection UI.

  2. Each subreddit folder typically contains:
       <sub>_comments.zst       (one ndjson per line, zstandard-compressed)
       <sub>_submissions.zst
     Sometimes split: <sub>_comments_2018.zst, <sub>_comments_2019.zst, …

  3. Run this loader:
       python -m world_context.discovery.reddit_pushshift_loader \\
           --dir /path/to/torrent/subreddits \\
           --subs cooking,woodworking,daddit,stopdrinking,Buddhism,wallstreetbets

     For each sub:
       - Stream the .zst files line-by-line (memory-bounded)
       - Pass-1: count comments + posts per author across the sub
       - Pass-2: emit NormalizedItems for authors with ≥MIN_POSTS combined items
       - Register source 'reddit:<sub>' if not already in DB (most are seeded)
       - Insert items via lock-tolerant DB writes

Diversity-targeted subreddits (suggested, ~50-100 covering archetype gaps):
  Hobbies/crafts:  cooking, woodworking, gardening, knitting, DIY, photography,
                   cars, motorcycles, fishing, birding, beekeeping, homebrewing
  Family/life:     daddit, Mommit, BabyBumps, Parenting, raisingkids, marriage
  Recovery/MH:     stopdrinking, depression, anxiety, ADHD, ptsd, BipolarReddit
  Religion:        Christianity, Islam, Buddhism, Judaism, Hindu
  Sports:          baseball, nba, nfl, soccer, CFB, hockey, MMA, formula1
  Money/work:      personalfinance, wallstreetbets, jobs, antiwork, smallbusiness
  Identity/region: AskWomen, TwoXChromosomes, asktransgender, ukpolitics,
                   india, australia, AskAnAmerican
  Long-form:       AskHistorians, ChangeMyView, BestOf, OutOfTheLoop,
                   ExplainLikeImFive, AskScience
  Niche:           AskHistorians, Shoplifting (true-crime archetypes), MealPrepSunday,
                   loseit, weightroom, MachineLearning, programming, askphilosophy

Note: this script does NOT download torrents (tooling for that is per-user / per-OS).
It assumes you've already downloaded the per-sub files. The script is idempotent:
re-running with the same files is a no-op (item_id collisions skip).

Usage:
  python -m world_context.discovery.reddit_pushshift_loader --dir <path> --subs cooking,daddit
  python -m world_context.discovery.reddit_pushshift_loader --dir <path> --subs cooking --min-posts 10
  python -m world_context.discovery.reddit_pushshift_loader --dir <path> --subs cooking --dry-run
"""
from __future__ import annotations

import argparse
import io
import json
import re
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import zstandard

from .. import storage
from ..adapters.base import ItemType, NormalizedItem
from ..config import DUCKDB_PATH


DB_LOCK_RETRY_SECONDS = 5
DB_LOCK_MAX_WAIT = 600


# ── Lock-tolerant connect ───────────────────────────────────────────────────────

def _connect_with_retry(*, verbose: bool = True) -> duckdb.DuckDBPyConnection:
    waited = 0
    while True:
        try:
            return duckdb.connect(str(DUCKDB_PATH))
        except Exception as e:
            msg = str(e)
            if "Conflicting lock" in msg or "Could not set lock" in msg:
                if waited >= DB_LOCK_MAX_WAIT:
                    raise
                if verbose and waited == 0:
                    print(f"  [db] locked; retrying every {DB_LOCK_RETRY_SECONDS}s")
                time.sleep(DB_LOCK_RETRY_SECONDS)
                waited += DB_LOCK_RETRY_SECONDS
                continue
            raise


# ── Zstandard streaming ─────────────────────────────────────────────────────────

# Pushshift archives use very high compression windows (sometimes >2GB). Allow large
# windows to avoid "Frame requires too much memory" errors. 2 ** 31 = 2 GB is the
# documented upper bound that arctic-shift/Pushshift archives target.
ZSTD_MAX_WINDOW = 2 ** 31


def _stream_jsonl_zst(path: Path):
    """Yield parsed JSON dicts from a .zst-compressed ndjson file. Memory-bounded
    via fixed-size read buffers."""
    dctx = zstandard.ZstdDecompressor(max_window_size=ZSTD_MAX_WINDOW)
    with path.open("rb") as fh:
        with dctx.stream_reader(fh) as reader:
            text_stream = io.TextIOWrapper(reader, encoding="utf-8", errors="replace")
            for line in text_stream:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


# ── Author filter ────────────────────────────────────────────────────────────────

_BAD_AUTHORS = {"[deleted]", "[removed]", "AutoModerator", "deleted", "[unknown]"}
_BOT_RE = re.compile(r"(^bot[_-]|[_-]bot$|automod|moderator-bot)", re.IGNORECASE)


def _author_ok(author: str | None) -> bool:
    if not author:
        return False
    if author in _BAD_AUTHORS:
        return False
    if _BOT_RE.search(author):
        return False
    return True


# ── Pass 1: count author activity ──────────────────────────────────────────────

def _count_author_activity(files: list[Path], *, verbose: bool = True) -> Counter:
    """Stream all files, return Counter of author -> total items (comments+posts)."""
    counts: Counter = Counter()
    for f in files:
        if verbose:
            print(f"    [scan] {f.name} ({f.stat().st_size/1e6:.1f}MB)")
        n = 0
        for obj in _stream_jsonl_zst(f):
            author = obj.get("author")
            if not _author_ok(author):
                continue
            counts[author] += 1
            n += 1
        if verbose:
            print(f"           → {n:,} items")
    return counts


# ── Pass 2: emit items for qualifying authors ─────────────────────────────────

def _emit_items(files: list[Path], *, source_id: str, sub: str,
                qualifying: set[str], verbose: bool = True) -> tuple[list[NormalizedItem], int]:
    """Return (items, total_scanned). Items only for qualifying authors."""
    items: list[NormalizedItem] = []
    total = 0
    for f in files:
        if verbose:
            print(f"    [emit] {f.name}")
        is_comments = "comment" in f.name.lower()
        for obj in _stream_jsonl_zst(f):
            total += 1
            author = obj.get("author")
            if not _author_ok(author) or author not in qualifying:
                continue
            native_id = obj.get("id") or obj.get("name")
            if not native_id:
                continue
            created = obj.get("created_utc") or obj.get("created")
            try:
                published = datetime.fromtimestamp(int(created), tz=timezone.utc) if created else None
            except Exception:
                published = None
            body_text = (
                obj.get("body")
                or obj.get("selftext")
                or obj.get("title")
                or ""
            )
            if not body_text.strip():
                continue
            title = None if is_comments else (obj.get("title") or None)
            metrics = {
                "score": obj.get("score"),
                "ups": obj.get("ups"),
                "downs": obj.get("downs"),
                "subreddit": obj.get("subreddit") or sub,
                "permalink": obj.get("permalink"),
            }
            url = (
                f"https://www.reddit.com{obj.get('permalink')}"
                if obj.get("permalink") else
                f"https://www.reddit.com/r/{sub}/comments/{obj.get('link_id', '')}"
            )
            items.append(NormalizedItem(
                item_id=NormalizedItem.make_id(source_id, str(native_id)),
                source_id=source_id,
                native_id=str(native_id),
                item_type=ItemType.COMMENT if is_comments else ItemType.POST,
                parent_item_id=(
                    NormalizedItem.make_id(source_id, obj["link_id"].replace("t3_", ""))
                    if is_comments and obj.get("link_id") else None
                ),
                author_handle=author,
                title=title,
                body=body_text,
                url=url,
                published_at=published,
                metrics=metrics,
                provenance={
                    "adapter": "reddit_pushshift_loader",
                    "subreddit": sub,
                    "archive": f.name,
                },
            ))
    return items, total


# ── Source registration ───────────────────────────────────────────────────────────

def _register_source(con, *, sub: str, audience: int = -1) -> str:
    source_id = f"reddit:{sub}"
    # Check if existing seed registration exists; if so, leave most fields alone.
    existing = storage.get_source(con, source_id)
    if existing:
        # Only update the discovery_path note that we've augmented with pushshift
        dp = existing.get("discovery_path") or "{}"
        try:
            dp_obj = json.loads(dp) if isinstance(dp, str) else dp
        except Exception:
            dp_obj = {}
        dp_obj["pushshift_loaded_at"] = datetime.utcnow().isoformat()
        con.execute("UPDATE sources SET discovery_path=? WHERE source_id=?",
                    [json.dumps(dp_obj), source_id])
        con.commit()
        return source_id
    # Not in registry — admit as a candidate-style insert
    storage.upsert_source(con, {
        "source_id": source_id,
        "platform": "reddit",
        "native_handle": sub,
        "display_name": f"r/{sub}",
        "topical_cluster": "_pushshift",
        "topical_seed_tags": ["pushshift", "bulk_archive"],
        "is_primary": False,
        "audience_size": audience,
        "discovery_path": {"strategy": "reddit_pushshift_loader",
                            "loaded_at": datetime.utcnow().isoformat()},
        "ingest_config": {"strategy": "pushshift_archive"},
        "freshness_target_h": 24 * 365,
        "status": "active",
        "admitted_at": datetime.utcnow(),
    })
    con.commit()
    return source_id


# ── Persist ──────────────────────────────────────────────────────────────────────

def _persist(items: list[NormalizedItem], source_id: str, *, dry_run: bool = False,
             verbose: bool = True) -> int:
    if dry_run or not items:
        return 0
    inserted = 0
    BATCH = 2000
    for start in range(0, len(items), BATCH):
        batch = items[start:start + BATCH]
        try:
            con = _connect_with_retry(verbose=verbose and start == 0)
        except Exception as e:
            print(f"    [persist] connect err: {e!r}")
            return inserted
        try:
            ids = [it.item_id for it in batch]
            marks = ", ".join(["?"] * len(ids))
            existing = {r[0] for r in con.execute(
                f"SELECT item_id FROM items WHERE item_id IN ({marks})", ids
            ).fetchall()}
            cols = list(batch[0].to_db_row().keys())
            placeholders = ", ".join(["?"] * len(cols))
            for it in batch:
                if it.item_id in existing:
                    continue
                row = it.to_db_row()
                try:
                    con.execute(
                        f"INSERT INTO items({', '.join(cols)}) VALUES ({placeholders})",
                        [row[c] for c in cols],
                    )
                    inserted += 1
                except Exception as e:
                    print(f"    persist err: {e!r}")
            con.commit()
            con.execute("UPDATE sources SET last_ingested_at=? WHERE source_id=?",
                        [datetime.utcnow(), source_id])
            con.commit()
        finally:
            con.close()
    return inserted


# ── Per-sub driver ──────────────────────────────────────────────────────────────

def _find_sub_files(root: Path, sub: str) -> list[Path]:
    """Find all .zst files for a sub. Pushshift archives may split by year."""
    matches: list[Path] = []
    # Try common paths: <root>/<sub>/, <root>/<sub>_*.zst, <root>/<sub>/*.zst
    sub_dir = root / sub
    if sub_dir.is_dir():
        matches.extend(sorted(sub_dir.rglob("*.zst")))
    matches.extend(sorted(root.glob(f"{sub}_*.zst")))
    # Dedupe, keep order
    seen: set = set()
    unique: list[Path] = []
    for m in matches:
        if m in seen:
            continue
        seen.add(m)
        unique.append(m)
    return unique


def ingest_sub(root: Path, sub: str, *, min_posts: int, dry_run: bool, verbose: bool = True) -> dict:
    files = _find_sub_files(root, sub)
    if not files:
        return {"sub": sub, "error": "no_files_found"}
    if verbose:
        print(f"=== r/{sub} ({len(files)} files) ===")

    counts = _count_author_activity(files, verbose=verbose)
    qualifying = {a for a, n in counts.items() if n >= min_posts}
    if verbose:
        print(f"  [count] {len(counts):,} unique authors, {len(qualifying):,} ≥{min_posts} posts")
    if not qualifying:
        return {"sub": sub, "qualifying_authors": 0, "items": 0, "inserted": 0}

    items, total_scanned = _emit_items(files, source_id=f"reddit:{sub}",
                                        sub=sub, qualifying=qualifying, verbose=verbose)
    if verbose:
        print(f"  [emit]  {len(items):,} items from qualifying authors (of {total_scanned:,} total)")

    inserted = 0
    if not dry_run:
        try:
            con = _connect_with_retry(verbose=verbose)
            source_id = _register_source(con, sub=sub)
            con.close()
        except Exception as e:
            return {"sub": sub, "error": f"register_failed: {e!r}"}
        inserted = _persist(items, source_id, dry_run=dry_run, verbose=verbose)
        if verbose:
            print(f"  [persist] inserted {inserted:,} new items")

    return {
        "sub": sub,
        "qualifying_authors": len(qualifying),
        "items": len(items),
        "inserted": inserted,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True, type=Path,
                        help="Root directory containing per-sub .zst files")
    parser.add_argument("--subs", required=True,
                        help="Comma-separated subreddit names")
    parser.add_argument("--min-posts", type=int, default=10,
                        help="Author qualifies at this many comments+posts (default 10)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Scan + report; don't write to DB")
    args = parser.parse_args()

    root = args.dir.expanduser().resolve()
    if not root.is_dir():
        raise SystemExit(f"Not a directory: {root}")
    subs = [s.strip() for s in args.subs.split(",") if s.strip()]

    summary = []
    for sub in subs:
        try:
            r = ingest_sub(root, sub, min_posts=args.min_posts, dry_run=args.dry_run)
            summary.append(r)
        except Exception as e:
            print(f"  ✗ r/{sub}: {e!r}")
            summary.append({"sub": sub, "error": repr(e)})

    print()
    print("=== summary ===")
    for r in summary:
        if r.get("error"):
            print(f"  ✗ r/{r['sub']:24s}  ERROR: {r['error']}")
        else:
            print(f"  ✓ r/{r['sub']:24s}  authors={r['qualifying_authors']:>5}  "
                  f"items={r['items']:>7}  new={r['inserted']:>7}")


if __name__ == "__main__":
    main()
