"""
Podcast guest-network expansion via regex on titles + descriptions.

Strategy (no LLM needed — patterns are very regular):
  1. Mine 650k podcast items for guest-name signals across multiple regex patterns.
  2. Aggregate: a name mentioned by N>=3 distinct podcasts is a real public figure.
  3. Filter junk (stop words, all-cap names, single tokens).
  4. iTunes search for each high-signal name → discover their other appearances.
  5. Admit + ingest discovered podcasts.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from collections import Counter, defaultdict
from urllib.parse import urlparse

import httpx

from world_context import storage
from world_context.config import FRESHNESS_TARGET_H


UA = "Mozilla/5.0"
HEADERS = {"User-Agent": UA}


# ── Regex patterns for guest extraction ──────────────────────────────────────

# Match a Name = First Last (each capitalized, allow hyphens/apostrophes).
# First-name token can be as short as 2 chars (Ed, Al, Bo, Jo, Mo, Li).
# The LAST token still requires ≥3 chars to avoid "She Said", "He Was".
NAME = r"(?:[A-Z][a-z'-]+\s+){1,2}[A-Z][a-z'-]{2,}"

# Role qualifiers that confirm a comma-prefixed token IS a person.
# The bare ", NAME" pattern WITHOUT a role qualifier produces too many false
# positives ("..., New York, ..." → "podcast_guest:New York"), so we require
# one of these to follow when matching that pattern.
ROLE_QUALIFIER = (
    r"(?:CEO|CTO|CFO|COO|founder|co-founder|cofounder|professor|prof|author|"
    r"director|GM|VP|MD|Ph\.?D\.?|partner|managing director|md|investor|"
    r"economist|historian|journalist|reporter|editor|columnist|chair|"
    r"chairman|chairwoman|head of|formerly|former|on (?:the )?board)"
)

GUEST_PATTERNS = [
    # "with NAME" / "w/ NAME"
    (re.compile(rf"\bw(?:ith)?\.?\s+(?:Dr\.\s+|Mr\.\s+|Ms\.\s+)?({NAME})", re.UNICODE), "with"),
    # "feat. NAME" / "feat NAME" / "ft. NAME"
    (re.compile(rf"\bfeat(?:uring)?\.?\s+({NAME})", re.UNICODE), "feat"),
    (re.compile(rf"\bft\.\s+({NAME})", re.UNICODE), "ft"),
    # "NAME on TOPIC" (already specific enough — "on the/how/why/what")
    (re.compile(rf"\b({NAME})\s+on\s+(?:the\s+|how\s+|why\s+|what\s+)", re.UNICODE), "on_topic"),
    # "NAME: TOPIC" at start of title
    (re.compile(rf"^({NAME})[:—–]", re.UNICODE), "name_colon"),
    # ", NAME, ROLE" — comma-name pattern requires a role qualifier (the
    # absence of this requirement was the source of "guest: New York" hits).
    (re.compile(rf",\s*({NAME})\s*,\s*(?:the\s+)?{ROLE_QUALIFIER}",
                 re.IGNORECASE | re.UNICODE), "name_role"),
    # "Today's guest: NAME" / "guest is NAME"
    (re.compile(rf"\b(?:today'?s\s+)?(?:guest|interview)\s+(?:is|with|features?)\s+({NAME})", re.IGNORECASE | re.UNICODE), "guest_intro"),
    # "Conversation with NAME"
    (re.compile(rf"\b(?:conversation|interview|chat)\s+with\s+({NAME})", re.IGNORECASE | re.UNICODE), "conversation"),
]


# Names that look like people but aren't — geographic, organizational, idiomatic.
JUNK_NAMES = {
    # US states + DC
    "Alabama", "Alaska", "Arizona", "Arkansas", "California", "Colorado",
    "Connecticut", "Delaware", "Florida", "Georgia", "Hawaii", "Idaho",
    "Illinois", "Indiana", "Iowa", "Kansas", "Kentucky", "Louisiana", "Maine",
    "Maryland", "Massachusetts", "Michigan", "Minnesota", "Mississippi",
    "Missouri", "Montana", "Nebraska", "Nevada", "New Hampshire", "New Jersey",
    "New Mexico", "New York", "North Carolina", "North Dakota", "Ohio",
    "Oklahoma", "Oregon", "Pennsylvania", "Rhode Island", "South Carolina",
    "South Dakota", "Tennessee", "Texas", "Utah", "Vermont", "Virginia",
    "Washington", "West Virginia", "Wisconsin", "Wyoming",
    "Washington DC", "Washington D.C.", "District of Columbia", "Puerto Rico",
    # Major cities + countries (frequent false positives)
    "New York City", "Los Angeles", "San Francisco", "San Diego", "Las Vegas",
    "New Orleans", "Hong Kong", "Saudi Arabia", "South Africa", "South Korea",
    "North Korea", "United States", "United Kingdom", "United Nations",
    "European Union", "Latin America", "Middle East", "Wall Street",
    "Silicon Valley",
    # Wars / eras / events (Title Case)
    "Cold War", "Civil War", "World War", "Black Friday", "Super Bowl",
    "March Madness", "Sweet Sixteen", "Final Four", "Big Ten", "Big Tech",
    "Big Three", "Big Bang", "Big Bang Theory", "Big Deal",
    "Last Week", "This Week", "Last Night", "New Year",
    # Religious / cultural references
    "White House", "Old Testament", "New Testament", "Holy Spirit", "Holy Land",
    "Holy Roman", "Black Lives Matter", "Cancel Culture",
    # Common idioms that fit the regex
    "Hot Take", "Best Of", "Top Five", "Coming Up", "Looking Back",
    "Looking Forward", "Special Edition", "Bonus Episode", "Final Episode",
    "Open AI", "Open Source", "Real Estate", "Public Health", "Mental Health",
    "Privacy Policy", "Terms Of",
    # Frequent publication / outlet names that appear in "with X" patterns
    "The Verge", "The Atlantic", "The Daily", "The Wall", "The New",
    "The Big", "The Bad", "The War", "The House", "The Power", "The Senate",
    "The Republican", "The Democratic", "The Federal", "The Pentagon",
    "The Supreme", "The Pacific", "The Atlantic Ocean", "The Wall Street",
    "The Washington Post", "The New York", "The Boston", "The Chicago",
    "Wall Street Journal", "New York Times", "Washington Post",
    "Mad Men", "Brand New", "Daily Show", "Late Show",
    "Fox News", "CBS News", "NBC News", "ABC News", "CNN News",
    "Q&A", "Live Q&A", "Q & A",
}


def _looks_like_geographic_or_branded(name: str) -> bool:
    """Reject 'The X' phrases (publication titles, idioms) and names whose
    every token starts with a 'The'-class determiner or directional word."""
    if name.startswith(("The ", "A ", "An ", "Our ", "Your ", "My ")):
        return True
    # Multi-token phrases starting with directionals or pronouns.
    first = name.split()[0]
    if first in {"North", "South", "East", "West", "Northern", "Southern",
                  "Eastern", "Western", "Central", "Greater", "Lower", "Upper",
                  "Old", "New", "Big", "Little", "Saint", "St.", "Mount",
                  "Lake", "Cape", "Port",
                  # Pronouns + auxiliaries that fit Title Case in question titles
                  "He", "She", "It", "They", "We", "You", "Who", "What",
                  "When", "Why", "How", "Is", "Was", "Are", "Were", "Be",
                  "Will", "Does", "Did", "Has", "Have", "Had", "Can",
                  "Could", "Would", "Should", "May", "Might", "Must"}:
        return True
    return False


def extract_guest_names(text: str) -> list[tuple[str, str]]:
    """Return list of (name, pattern_kind) tuples found in text."""
    if not text:
        return []
    out = []
    for rgx, kind in GUEST_PATTERNS:
        for m in rgx.finditer(text):
            name = m.group(1).strip()
            if name in JUNK_NAMES:
                continue
            # Filter: must have at least one space (so first + last name)
            if " " not in name:
                continue
            # Filter: each token must start with uppercase
            tokens = name.split()
            if not all(t[0].isupper() and len(t) > 1 for t in tokens):
                continue
            # Filter: no all-caps tokens (likely acronyms or ALL CAPS shouting)
            if any(t.isupper() and len(t) > 2 for t in tokens):
                continue
            # Filter: 'The X', directional/geographic-determiner prefixes
            if _looks_like_geographic_or_branded(name):
                continue
            out.append((name, kind))
    return out


def mine_guests() -> dict[str, dict]:
    """Mine podcast items for guest names. Returns name -> {count, podcasts: set, kinds: Counter}."""
    guests: dict[str, dict] = defaultdict(lambda: {"count": 0, "podcasts": set(), "kinds": Counter()})
    print("Mining titles + descriptions of podcast items...")
    with storage.connect(read_only=True) as con:
        rows = con.execute(
            "SELECT source_id, title, body FROM items WHERE source_id LIKE 'podcast:%' "
            "AND title IS NOT NULL"
        ).fetchall()
    print(f"  scanning {len(rows):,} podcast items")
    for sid, title, body in rows:
        text = (title or "") + " " + (body or "")[:500]  # limit body to first 500 chars
        for name, kind in extract_guest_names(text):
            g = guests[name]
            g["count"] += 1
            g["podcasts"].add(sid)
            g["kinds"][kind] += 1
    print(f"  extracted {len(guests):,} unique candidate names")
    return guests


def filter_high_signal(guests: dict, min_podcasts: int = 3, min_count: int = 4) -> list[tuple[str, dict]]:
    """Keep names mentioned by min_podcasts+ distinct podcasts AND with min_count+ total mentions."""
    kept = [(n, g) for n, g in guests.items()
            if len(g["podcasts"]) >= min_podcasts and g["count"] >= min_count]
    kept.sort(key=lambda x: (-len(x[1]["podcasts"]), -x[1]["count"]))
    return kept


# ── iTunes search for guest names ─────────────────────────────────────────────

async def itunes_search(client, term: str, limit: int = 25) -> list[dict]:
    try:
        r = await client.get(
            "https://itunes.apple.com/search",
            params={"media": "podcast", "term": term, "limit": limit, "country": "US"},
            timeout=20,
        )
        if r.status_code != 200:
            return []
        return r.json().get("results", [])
    except Exception:
        return []


async def discover_via_guests(top_names: list[tuple[str, dict]], limit_per_name: int = 25,
                               max_names: int = 200) -> list[dict]:
    """For each high-signal name, search iTunes for podcasts featuring them."""
    # Don't re-admit existing podcasts
    with storage.connect(read_only=True) as con:
        existing_feeds = {r[0] for r in con.execute(
            "SELECT native_handle FROM sources WHERE platform='podcast'"
        ).fetchall()}

    found: dict[str, dict] = {}  # feed_url -> dict
    sem = asyncio.Semaphore(5)

    async def search_one(client, name, name_info):
        async with sem:
            results = await itunes_search(client, name, limit=limit_per_name)
            await asyncio.sleep(0.3)  # polite
            new_for_name = []
            for p in results:
                feed = p.get("feedUrl")
                if not feed or feed in existing_feeds or feed in found:
                    continue
                # Filter: title or artist should reference the searched name
                # (otherwise iTunes returns generic noise like podcasts about how someone met X)
                tn = (p.get("collectionName") or "").lower()
                an = (p.get("artistName") or "").lower()
                ln = name.lower()
                # Keep if: name appears in title or artist (reasonable match)
                if ln in tn or ln in an:
                    new_for_name.append({
                        "feed_url": feed,
                        "title": p.get("collectionName") or "?",
                        "artist": p.get("artistName") or "",
                        "genre": p.get("primaryGenreName") or "",
                        "discovery": f"podcast_guest:{name}",
                        "guest_signal_count": name_info["count"],
                        "guest_signal_podcasts": len(name_info["podcasts"]),
                        "itunes_id": p.get("collectionId"),
                    })
            return name, new_for_name

    async with httpx.AsyncClient(headers=HEADERS, timeout=20) as client:
        names_to_search = top_names[:max_names]
        print(f"\nSearching iTunes for {len(names_to_search)} high-signal guest names...")
        tasks = [search_one(client, n, info) for n, info in names_to_search]
        for i, coro in enumerate(asyncio.as_completed(tasks), 1):
            name, results = await coro
            for r in results:
                if r["feed_url"] not in found:
                    found[r["feed_url"]] = r
            if i % 25 == 0 or i == len(tasks):
                print(f"  [{i}/{len(tasks)}] cumulative new podcasts: {len(found)}", flush=True)
    return list(found.values())


def admit(podcasts: list[dict]) -> int:
    import hashlib
    n = 0
    with storage.connect() as con:
        for p in podcasts:
            feed = p["feed_url"]
            if not feed:
                continue
            slug = "f_" + hashlib.sha1(feed.encode()).hexdigest()[:12]
            sid = f"podcast:{slug}"
            try:
                con.execute(
                    "INSERT INTO sources(source_id, platform, native_handle, display_name, "
                    "topical_cluster, is_primary, audience_size, discovery_path, ingest_config, "
                    "freshness_target_h, status, tweet_role) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    [sid, "podcast", feed, p.get("title") or feed[:80],
                     None, True, -1,
                     json.dumps({
                         "strategy": p.get("discovery"),
                         "artist": p.get("artist"),
                         "genre": p.get("genre"),
                         "itunes_id": p.get("itunes_id"),
                         "guest_signal_count": p.get("guest_signal_count"),
                         "guest_signal_podcasts": p.get("guest_signal_podcasts"),
                     }),
                     json.dumps({}),
                     24, "active", "mainstream"],
                )
                n += 1
            except Exception:
                pass
        con.commit()
    return n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-names", type=int, default=200)
    parser.add_argument("--min-podcasts", type=int, default=3)
    parser.add_argument("--min-count", type=int, default=4)
    parser.add_argument("--admit-only", action="store_true")
    args = parser.parse_args()

    guests = mine_guests()
    high = filter_high_signal(guests, min_podcasts=args.min_podcasts, min_count=args.min_count)
    print(f"\nHigh-signal guests (≥{args.min_podcasts} podcasts, ≥{args.min_count} mentions): {len(high):,}")
    print("\nTop 30 guest names:")
    for n, info in high[:30]:
        print(f"  {n:30s}  mentioned in {len(info['podcasts']):>3d} podcasts ({info['count']} total)")

    new_pods = asyncio.run(discover_via_guests(high, max_names=args.max_names))
    print(f"\nDiscovered {len(new_pods)} new podcasts via guest network")
    n_admitted = admit(new_pods)
    print(f"Admitted {n_admitted} new podcast sources")


if __name__ == "__main__":
    main()
