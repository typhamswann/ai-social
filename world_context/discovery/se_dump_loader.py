"""
Stack Exchange data-dump loader — pulls per-site .7z archives from archive.org and
ingests Q+A as NormalizedItems for persona-corpus harvesting.

Why dumps not the live API:
  - SE API is hard rate-limited (~300 req/day unkeyed). For deep per-user corpus
    we'd burn quota on a handful of users.
  - Dumps are CC-BY-SA 4.0, refreshed quarterly, complete back to site inception.
  - 10-50 MB per niche site → can selectively pull just non-tech communities.

Per-site flow:
  1. Download <site>.com.7z to data/se_dumps/<site>/<site>.com.7z (skip if present).
  2. Extract Posts.xml + Users.xml.
  3. Pass-1 over Posts.xml: count posts per OwnerUserId.
  4. Build Users.xml lookup (UserId → DisplayName) for users with ≥ MIN_USER_POSTS.
  5. Pass-2 over Posts.xml: emit NormalizedItem for each Q+A by a qualifying user.
  6. Register source 'stackexchange:<site>' if not already in `sources` table.
  7. Insert items (idempotent on item_id).

Targets are deliberately non-tech: this is where voice/archetype diversity lives that
the existing pool (HN/Bluesky/Twitter/AI-substacks) doesn't have. Cooking, woodworking,
parenting, philosophy, writing, worldbuilding, music, photography, gardening — each has
its own register, ages, and specialist vocabulary.

Usage:
  python -m world_context.discovery.se_dump_loader                  # default site list
  python -m world_context.discovery.se_dump_loader --sites cooking,woodworking
  python -m world_context.discovery.se_dump_loader --min-posts 5    # author threshold
  python -m world_context.discovery.se_dump_loader --keep-extracts  # don't delete XML
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import re
import shutil
import time
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime, timezone
from html import unescape
from pathlib import Path
from urllib.parse import urlparse

import httpx
import py7zr

from .. import storage
from ..adapters.base import ItemType, NormalizedItem
from ..config import DATA_DIR

STAGING_DIR = DATA_DIR / "se_dumps" / "_staging"
DB_LOCK_RETRY_SECONDS = 5
DB_LOCK_MAX_WAIT = 600


SE_DUMP_BASE = "https://archive.org/download/stackexchange_20251231/stackexchange_20251231"
DUMP_DIR = DATA_DIR / "se_dumps"

# Default niche-community targets — picked for archetype diversity, not tech-overlap.
DEFAULT_SITES: list[tuple[str, str, str, bool, int]] = [
    # (site_slug, display_name, cluster, is_primary, audience_size_estimate)
    ("cooking",       "Cooking SE",        "hobbies_crafts",     False,  60_000),
    ("woodworking",   "Woodworking SE",    "hobbies_crafts",     False,  20_000),
    ("gardening",     "Gardening SE",      "hobbies_crafts",     False,  30_000),
    ("photo",         "Photography SE",    "hobbies_crafts",     False,  80_000),
    ("music",         "Music SE",          "hobbies_crafts",     False,  60_000),
    ("diy",           "DIY SE",            "hobbies_crafts",     False,  90_000),
    ("bicycles",      "Bicycles SE",       "hobbies_crafts",     False,  30_000),
    ("philosophy",    "Philosophy SE",     "weird_contrarian",   False,  40_000),
    ("worldbuilding", "Worldbuilding SE",  "weird_contrarian",   False,  40_000),
    ("scifi",         "Sci-Fi & Fantasy SE","pop_culture",       False,  60_000),
    ("writers",       "Writers SE",        "hobbies_crafts",     False,  30_000),
    ("parenting",     "Parenting SE",      "niche_professional", False,  20_000),
    ("outdoors",      "Outdoors SE",       "hobbies_crafts",     False,  20_000),
    ("buddhism",      "Buddhism SE",       "weird_contrarian",   False,  10_000),
    ("money",         "Personal Finance SE","markets_macro",     False,  60_000),
    ("english",       "English SE",        "weird_contrarian",   False, 200_000),
    ("ell",           "English Learners SE","weird_contrarian",  False,  60_000),
    ("boardgames",    "Board Games SE",    "sports_games",       False,  40_000),
    ("rpg",           "Role-Playing Games SE","pop_culture",     False,  30_000),
    ("travel",        "Travel SE",         "locale",             False,  80_000),
]


def _site_dump_url(site_slug: str) -> str:
    """Most SE sites are <slug>.stackexchange.com.7z; the flagship 'english' is too,
    but stackoverflow.com (huge) is split into multiple files we don't want here.
    """
    return f"{SE_DUMP_BASE}/{site_slug}.stackexchange.com.7z"


def _download(url: str, dest: Path, *, verbose: bool = True) -> None:
    """Stream-download to disk. Skips if file already present + non-empty."""
    if dest.exists() and dest.stat().st_size > 0:
        if verbose:
            print(f"  [skip] {dest.name} ({dest.stat().st_size/1e6:.1f}MB) already present")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    if verbose:
        print(f"  [get]  {url}")
    with httpx.stream("GET", url, follow_redirects=True, timeout=600) as r:
        r.raise_for_status()
        with dest.open("wb") as fh:
            n = 0
            for chunk in r.iter_bytes(chunk_size=1 << 20):
                fh.write(chunk)
                n += len(chunk)
        if verbose:
            print(f"         → {dest} ({n/1e6:.1f}MB)")


def _extract_7z(archive: Path, target_dir: Path, want: list[str]) -> dict[str, Path]:
    """Extract specific files (e.g. Posts.xml, Users.xml) from .7z. Returns
    {filename: extracted_path}. Falls back to full extract if py7zr can't filter."""
    target_dir.mkdir(parents=True, exist_ok=True)
    with py7zr.SevenZipFile(archive, mode="r") as z:
        names = z.getnames()
        wanted = [n for n in names if Path(n).name in want]
        if not wanted:
            raise FileNotFoundError(f"None of {want} found in {archive}; got {names[:5]}")
        z.extract(path=target_dir, targets=wanted)
    out = {}
    for w in want:
        for p in target_dir.rglob(w):
            out[w] = p
            break
    return out


# ── HTML cleanup ──────────────────────────────────────────────────────────────────

_TAG_RE = re.compile(r"<[^>]+>")
_NEWLINE_BLOCK_TAGS = re.compile(r"</(p|div|li|h\d|blockquote|pre|tr|br)\s*>", re.IGNORECASE)


def _strip_html(s: str) -> str:
    """SE bodies are HTML. Convert block-closes to newlines, strip remaining tags."""
    if not s:
        return ""
    s = _NEWLINE_BLOCK_TAGS.sub("\n", s)
    s = _TAG_RE.sub("", s)
    s = unescape(s)
    # Collapse runs of whitespace within lines, keep paragraph breaks
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


# ── Source registration ───────────────────────────────────────────────────────────

def _register_source(con, *, site: str, display_name: str, cluster: str,
                     is_primary: bool, audience: int) -> str:
    """Insert/update sources row for stackexchange:<site>. Returns source_id."""
    source_id = f"stackexchange:{site}"
    storage.upsert_source(con, {
        "source_id": source_id,
        "platform": "stackexchange",
        "native_handle": site,
        "display_name": display_name,
        "topical_cluster": cluster,
        "topical_seed_tags": [site, "data_dump"],
        "is_primary": is_primary,
        "audience_size": audience,
        "discovery_path": {"strategy": "se_dump", "from": "archive.org/stackexchange_20251231"},
        "ingest_config": {"strategy": "data_dump_2025_12_31"},
        "freshness_target_h": 24 * 90,   # quarterly dumps; don't try to refresh nightly
        "status": "active",
        "admitted_at": datetime.utcnow(),
    })
    con.commit()
    return source_id


# ── Two-pass ingest ───────────────────────────────────────────────────────────────

def _count_user_posts(posts_xml: Path) -> Counter:
    """Pass-1: count posts (Q+A) per OwnerUserId. Streaming, low memory."""
    counts: Counter = Counter()
    for _, elem in ET.iterparse(str(posts_xml), events=("end",)):
        if elem.tag != "row":
            continue
        ptype = elem.get("PostTypeId")
        if ptype not in ("1", "2"):     # 1=question, 2=answer
            elem.clear()
            continue
        uid = elem.get("OwnerUserId")
        if uid:
            counts[uid] += 1
        elem.clear()
    return counts


def _build_user_map(users_xml: Path, qualifying_uids: set[str]) -> dict[str, dict]:
    """Pass-2 prep: build {OwnerUserId: {display_name, reputation, account_id}}
    for users in qualifying_uids. Streaming."""
    out: dict[str, dict] = {}
    for _, elem in ET.iterparse(str(users_xml), events=("end",)):
        if elem.tag != "row":
            continue
        uid = elem.get("Id")
        if uid in qualifying_uids:
            display = elem.get("DisplayName") or ""
            # Strip leading/trailing whitespace; SE allows long display names
            out[uid] = {
                "display_name": display.strip(),
                "reputation": int(elem.get("Reputation") or 0),
                "account_id": elem.get("AccountId"),
            }
        elem.clear()
    return out


def _emit_posts(posts_xml: Path, *, source_id: str, user_map: dict[str, dict],
                qualifying_uids: set[str], site: str) -> list[NormalizedItem]:
    """Pass-2: stream Posts.xml, emit items only for qualifying users."""
    items: list[NormalizedItem] = []
    skipped_no_user = 0
    for _, elem in ET.iterparse(str(posts_xml), events=("end",)):
        if elem.tag != "row":
            continue
        ptype = elem.get("PostTypeId")
        uid = elem.get("OwnerUserId")
        if ptype not in ("1", "2") or not uid or uid not in qualifying_uids:
            elem.clear()
            continue
        user = user_map.get(uid)
        if not user or not user["display_name"]:
            skipped_no_user += 1
            elem.clear()
            continue

        post_id = elem.get("Id")
        body_html = elem.get("Body") or ""
        body = _strip_html(body_html)
        title = elem.get("Title") or None
        created = elem.get("CreationDate")
        try:
            published = datetime.fromisoformat(created) if created else None
        except Exception:
            published = None
        score = int(elem.get("Score") or 0)
        parent = elem.get("ParentId")  # answers reference their question's Id
        # Permalink: SE uses /q/<id> for questions and /a/<id> for answers.
        if ptype == "1":
            url = f"https://{site}.stackexchange.com/q/{post_id}"
            parent_item_id = None
        else:
            url = f"https://{site}.stackexchange.com/a/{post_id}"
            parent_item_id = NormalizedItem.make_id(source_id, str(parent)) if parent else None

        items.append(NormalizedItem(
            item_id=NormalizedItem.make_id(source_id, str(post_id)),
            source_id=source_id,
            native_id=str(post_id),
            item_type=ItemType.POST,    # we model both Q+A as POST so they all count
            parent_item_id=parent_item_id,
            author_handle=user["display_name"],
            author_id=user["account_id"] or uid,
            title=title,
            body=body,
            url=url,
            published_at=published,
            metrics={
                "score": score,
                "post_type": "question" if ptype == "1" else "answer",
                "reputation": user["reputation"],
            },
            provenance={
                "adapter": "se_dump_loader",
                "site": site,
                "dump": "2025-12-31",
                "owner_user_id": uid,
            },
        ))
        elem.clear()
    if skipped_no_user:
        print(f"    skipped {skipped_no_user} posts with missing/empty display_name")
    return items


def _stage_items(items: list[NormalizedItem], *, site: str) -> Path:
    """Write items to a JSONL staging file for later drain into DB. Decouples ingest
    from any process holding a DuckDB write lock."""
    STAGING_DIR.mkdir(parents=True, exist_ok=True)
    stage_path = STAGING_DIR / f"{site}.jsonl"
    with stage_path.open("w") as fh:
        for it in items:
            row = it.to_db_row()
            # ISO-format datetime for json
            if row.get("published_at") and not isinstance(row["published_at"], str):
                row["published_at"] = row["published_at"].isoformat()
            fh.write(json.dumps(row, default=str) + "\n")
    return stage_path


def _drain_staging(stage_path: Path, *, source_id: str, max_wait: int = DB_LOCK_MAX_WAIT,
                   verbose: bool = True) -> int:
    """Load staged JSONL into the items table, retrying if DB is locked.
    Returns count inserted. Removes the staging file on success."""
    if not stage_path.exists():
        return 0
    waited = 0
    while True:
        try:
            with storage.connect() as con:
                # Load staging file in batches
                rows = []
                with stage_path.open() as fh:
                    for line in fh:
                        rows.append(json.loads(line))
                if not rows:
                    return 0
                cols = list(rows[0].keys())
                placeholders = ", ".join(["?"] * len(cols))
                inserted = 0
                BATCH = 1000
                for start in range(0, len(rows), BATCH):
                    batch = rows[start:start + BATCH]
                    ids = [r["item_id"] for r in batch]
                    marks = ", ".join(["?"] * len(ids))
                    existing = {r[0] for r in con.execute(
                        f"SELECT item_id FROM items WHERE item_id IN ({marks})", ids
                    ).fetchall()}
                    for r in batch:
                        if r["item_id"] in existing:
                            continue
                        try:
                            con.execute(
                                f"INSERT INTO items({', '.join(cols)}) VALUES ({placeholders})",
                                [r[c] for c in cols],
                            )
                            inserted += 1
                        except Exception as e:
                            print(f"    persist error: {e!r}")
                    con.commit()
                # Update last_ingested_at
                con.execute(
                    "UPDATE sources SET last_ingested_at=? WHERE source_id=?",
                    [datetime.utcnow(), source_id],
                )
                con.commit()
                stage_path.unlink()
                return inserted
        except Exception as e:
            msg = str(e)
            if "Conflicting lock" in msg or "Could not set lock" in msg:
                if waited >= max_wait:
                    if verbose:
                        print(f"    [drain] gave up after {waited}s; staging kept at {stage_path}")
                    return -1
                if verbose and waited == 0:
                    print(f"    [drain] DB locked; will retry every {DB_LOCK_RETRY_SECONDS}s up to {max_wait}s")
                time.sleep(DB_LOCK_RETRY_SECONDS)
                waited += DB_LOCK_RETRY_SECONDS
                continue
            raise


def _register_source_with_retry(*, site: str, display_name: str, cluster: str,
                                 is_primary: bool, audience: int,
                                 max_wait: int = DB_LOCK_MAX_WAIT,
                                 verbose: bool = True) -> str | None:
    """Register source with same lock retry logic. Returns source_id or None."""
    waited = 0
    while True:
        try:
            with storage.connect() as con:
                return _register_source(con, site=site, display_name=display_name,
                                         cluster=cluster, is_primary=is_primary,
                                         audience=audience)
        except Exception as e:
            msg = str(e)
            if "Conflicting lock" in msg or "Could not set lock" in msg:
                if waited >= max_wait:
                    if verbose:
                        print(f"    [register] gave up after {waited}s")
                    return None
                if verbose and waited == 0:
                    print(f"    [register] DB locked; retrying every {DB_LOCK_RETRY_SECONDS}s")
                time.sleep(DB_LOCK_RETRY_SECONDS)
                waited += DB_LOCK_RETRY_SECONDS
                continue
            raise


def _persist_batch(con, items: list[NormalizedItem]) -> int:
    """Direct-insert bulk items. Skips item_id conflicts (idempotent re-runs)."""
    if not items:
        return 0
    cols = list(items[0].to_db_row().keys())
    placeholders = ", ".join(["?"] * len(cols))
    inserted = 0
    BATCH = 1000
    for start in range(0, len(items), BATCH):
        batch = items[start:start + BATCH]
        # Pre-check existing item_ids
        ids = [it.item_id for it in batch]
        marks = ", ".join(["?"] * len(ids))
        existing = {r[0] for r in con.execute(
            f"SELECT item_id FROM items WHERE item_id IN ({marks})", ids
        ).fetchall()}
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
                print(f"    persist error: {e!r}")
        con.commit()
    return inserted


# ── Per-site driver ──────────────────────────────────────────────────────────────

def ingest_site(site_slug: str, display_name: str, cluster: str, is_primary: bool,
                audience: int, *, min_user_posts: int, keep_extracts: bool,
                stage_only: bool = False, verbose: bool = True) -> dict:
    site_dir = DUMP_DIR / site_slug
    archive = site_dir / f"{site_slug}.stackexchange.com.7z"

    # Download
    _download(_site_dump_url(site_slug), archive, verbose=verbose)

    # Extract
    extract_dir = site_dir / "x"
    if not (extract_dir / "Posts.xml").exists():
        if verbose:
            print(f"  [extract] Posts.xml + Users.xml")
        _extract_7z(archive, extract_dir, ["Posts.xml", "Users.xml"])
    posts_xml = extract_dir / "Posts.xml"
    users_xml = extract_dir / "Users.xml"
    if not posts_xml.exists() or not users_xml.exists():
        return {"site": site_slug, "error": "extract_missing"}

    # Pass 1: count posts per user
    t0 = time.time()
    counts = _count_user_posts(posts_xml)
    qualifying = {uid for uid, c in counts.items() if c >= min_user_posts}
    if verbose:
        print(f"  [scan]    {len(counts):,} unique authors, "
              f"{len(qualifying):,} with ≥{min_user_posts} posts "
              f"({time.time()-t0:.1f}s)")

    if not qualifying:
        return {"site": site_slug, "error": "no_qualifying_users"}

    # Pass-2 prep: user map
    user_map = _build_user_map(users_xml, qualifying)
    if verbose:
        print(f"  [users]   resolved {len(user_map):,} display names")

    # Pass 2: emit items
    source_id = f"stackexchange:{site_slug}"
    items = _emit_posts(posts_xml, source_id=source_id,
                         user_map=user_map, qualifying_uids=qualifying,
                         site=site_slug)
    if verbose:
        print(f"  [build]   {len(items):,} items to stage")

    # Stage to JSONL — decoupled from DB write
    stage_path = _stage_items(items, site=site_slug)
    if verbose:
        print(f"  [stage]   {stage_path}")

    # Cleanup XML extracts (we have what we need in staging)
    if not keep_extracts:
        shutil.rmtree(extract_dir, ignore_errors=True)

    if stage_only:
        return {
            "site": site_slug, "source_id": source_id,
            "qualifying_authors": len(qualifying),
            "items_emitted": len(items),
            "items_inserted": 0,
            "staged": str(stage_path),
        }

    # Drain to DB (with retry on lock). Schema already exists; skip init_schema().
    sid = _register_source_with_retry(site=site_slug, display_name=display_name,
                                       cluster=cluster, is_primary=is_primary,
                                       audience=audience, verbose=verbose)
    if not sid:
        return {
            "site": site_slug, "source_id": source_id,
            "qualifying_authors": len(qualifying),
            "items_emitted": len(items),
            "items_inserted": 0,
            "staged": str(stage_path),
            "error": "register_lock_timeout",
        }
    n = _drain_staging(stage_path, source_id=sid, verbose=verbose)
    if verbose:
        if n >= 0:
            print(f"  [drain]   inserted {n:,} new items into {sid}")
        else:
            print(f"  [drain]   timed out — staging kept at {stage_path}")

    return {
        "site": site_slug,
        "source_id": sid,
        "qualifying_authors": len(qualifying),
        "items_emitted": len(items),
        "items_inserted": max(n, 0),
        "staged": None if n >= 0 else str(stage_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sites", default=None,
                        help="Comma-separated subset of site slugs (default: built-in list)")
    parser.add_argument("--min-posts", type=int, default=5,
                        help="Author qualifies at this many Q+A posts (default 5; matches author thresholds)")
    parser.add_argument("--keep-extracts", action="store_true",
                        help="Don't delete extracted XML after ingest (for debugging)")
    parser.add_argument("--keep-archives", action="store_true",
                        help="Don't delete .7z files after ingest")
    parser.add_argument("--stage-only", action="store_true",
                        help="Stage items to JSONL but don't write to DB. Use --drain later.")
    parser.add_argument("--drain", action="store_true",
                        help="Only drain pre-existing staging files into DB; skip download/parse")
    args = parser.parse_args()

    if args.drain:
        # Look for any staging files and drain them
        STAGING_DIR.mkdir(parents=True, exist_ok=True)
        files = sorted(STAGING_DIR.glob("*.jsonl"))
        if not files:
            print(f"No staging files in {STAGING_DIR}")
            return
        print(f"Draining {len(files)} staging files…")
        storage.init_schema()
        for f in files:
            site_slug = f.stem
            # We may not have the full registry record here; rely on prior register
            sid = f"stackexchange:{site_slug}"
            n = _drain_staging(f, source_id=sid)
            print(f"  ✓ {site_slug:14s}  inserted {n:>6}")
        return

    if args.sites:
        wanted = set(s.strip() for s in args.sites.split(",") if s.strip())
        targets = [t for t in DEFAULT_SITES if t[0] in wanted]
        # Allow ad-hoc sites not in our default list
        for w in wanted:
            if not any(t[0] == w for t in targets):
                targets.append((w, f"{w.title()} SE", "weird_contrarian", False, 10_000))
    else:
        targets = list(DEFAULT_SITES)

    print(f"Stack Exchange dump loader — {len(targets)} sites, min_posts={args.min_posts}")
    print()
    summary = []
    for slug, display, cluster, is_primary, audience in targets:
        print(f"=== {slug} — {display} ===")
        try:
            r = ingest_site(slug, display, cluster, is_primary, audience,
                            min_user_posts=args.min_posts,
                            keep_extracts=args.keep_extracts)
            summary.append(r)
        except Exception as e:
            print(f"  [error] {e!r}")
            summary.append({"site": slug, "error": repr(e)})
        if not args.keep_archives:
            # Remove the big archive but keep the dir for the source-id breadcrumb
            archive = DUMP_DIR / slug / f"{slug}.stackexchange.com.7z"
            if archive.exists():
                archive.unlink()
        print()

    print("=== summary ===")
    total_items = 0
    total_authors = 0
    for r in summary:
        if r.get("error"):
            print(f"  ✗ {r['site']:14s}  ERROR: {r['error']}")
            continue
        print(f"  ✓ {r['site']:14s}  authors={r['qualifying_authors']:>5}  "
              f"items={r['items_emitted']:>6}  new={r['items_inserted']:>6}")
        total_items += r["items_emitted"]
        total_authors += r["qualifying_authors"]
    print()
    print(f"  total qualifying authors: {total_authors}")
    print(f"  total items emitted:      {total_items}")


if __name__ == "__main__":
    main()
