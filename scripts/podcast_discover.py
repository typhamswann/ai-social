"""
Podcast discovery via free iTunes APIs + Substack probing + items mining.

Five graph-based vectors, all free:

  1. iTunes Search API: query for ~30 topic terms, get top podcasts per term
  2. iTunes Top-by-Genre: top-200 in each iTunes genre
  3. Substack→podcast probe: try /podcast on each existing Substack
  4. Items mining: find Apple/Spotify podcast URLs in existing item bodies
  5. Guest-network: parse Lex/Tim Ferriss episode titles for guest names,
     search them in iTunes to find their other podcast appearances

Output: admitted as platform='podcast' with native_handle = RSS feed URL.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from collections import Counter
from urllib.parse import urlparse

import httpx

from world_context import storage
from world_context.config import FRESHNESS_TARGET_H


UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15"
HEADERS = {"User-Agent": UA}


# ── Topic queries for iTunes Search ───────────────────────────────────────────
# Carefully selected for breadth across our 12 topical clusters.
TOPIC_QUERIES = [
    # AI / ML
    ("artificial intelligence", "ai_ml"),
    ("machine learning", "ai_ml"),
    ("deep learning", "ai_ml"),
    ("openai anthropic", "ai_ml"),
    # Software / dev
    ("software engineering", "software_eng"),
    ("programming languages", "software_eng"),
    ("startup engineering", "software_eng"),
    ("infrastructure devops", "software_eng"),
    # Markets / macro
    ("macroeconomics", "markets_macro"),
    ("venture capital", "markets_macro"),
    ("financial markets", "markets_macro"),
    ("startup founders", "markets_macro"),
    # Hard science
    ("physics", "hard_science"),
    ("biology", "hard_science"),
    ("neuroscience", "hard_science"),
    ("scientific research", "hard_science"),
    # Geopolitics
    ("geopolitics", "geopolitics"),
    ("foreign policy", "geopolitics"),
    ("china policy", "geopolitics"),
    # Health / longevity
    ("longevity health", "health_longevity"),
    ("medicine peter attia", "health_longevity"),
    # Niche professional
    ("law professor", "niche_professional"),
    ("academic interviews", "niche_professional"),
    # Weird / contrarian
    ("philosophy podcast", "weird_contrarian"),
    ("rationality", "weird_contrarian"),
    # Pop culture / journalism
    ("media commentary", "pop_culture"),
    ("journalism criticism", "pop_culture"),
    # Hobbies / crafts
    ("woodworking craft", "hobbies_crafts"),
    ("design typography", "hobbies_crafts"),
    # Sports
    ("nba analysis", "sports_games"),
    # Locale / general
    ("city podcast", "locale"),
]


# Common iTunes podcast genre IDs (US store)
GENRE_IDS = [
    (1318, "Technology", "software_eng"),
    (1321, "Business", "markets_macro"),
    (1533, "Science", "hard_science"),
    (1487, "History", "weird_contrarian"),
    (1310, "Music", "hobbies_crafts"),
    (1304, "Education", "hard_science"),
    (1314, "Religion & Spirituality", "weird_contrarian"),
    (1315, "Health & Fitness", "health_longevity"),
    (1483, "Comedy", "pop_culture"),
    (1488, "True Crime", "pop_culture"),
    (1489, "News", "geopolitics"),
    (1480, "Government", "geopolitics"),
    (1484, "Sports", "sports_games"),
]


async def itunes_search(client, term: str, limit: int = 50, country: str = "US") -> list[dict]:
    try:
        r = await client.get(
            "https://itunes.apple.com/search",
            params={"media": "podcast", "term": term, "limit": limit, "country": country},
            timeout=20,
        )
        if r.status_code != 200:
            return []
        return r.json().get("results", [])
    except Exception:
        return []


async def itunes_top_genre(client, genre_id: int, limit: int = 100) -> list[dict]:
    """Top podcasts by genre via the iTunes RSS endpoint."""
    try:
        r = await client.get(
            f"https://itunes.apple.com/us/rss/toppodcasts/limit={limit}/genre={genre_id}/json",
            timeout=20,
        )
        if r.status_code != 200:
            return []
        entries = (r.json() or {}).get("feed", {}).get("entry", []) or []
        # Each entry has im:id; we lookup() to get feedUrl
        return entries
    except Exception:
        return []


async def itunes_lookup_batch(client, ids: list[str], chunk: int = 25) -> list[dict]:
    """Lookup podcast metadata (including feedUrl) for a batch of iTunes IDs."""
    out = []
    # iTunes lookup supports comma-separated IDs
    for i in range(0, len(ids), chunk):
        batch = ",".join(ids[i:i+chunk])
        try:
            r = await client.get(
                "https://itunes.apple.com/lookup",
                params={"id": batch}, timeout=20,
            )
            if r.status_code == 200:
                out.extend(r.json().get("results", []))
        except Exception:
            pass
        await asyncio.sleep(0.3)
    return out


async def discover_via_itunes() -> list[dict]:
    """Combined iTunes discovery: topic search + top-by-genre + lookup."""
    found_by_feed_url: dict[str, dict] = {}

    async with httpx.AsyncClient(headers=HEADERS, timeout=20) as client:
        # 1. Topic search
        for term, cluster in TOPIC_QUERIES:
            results = await itunes_search(client, term, limit=50)
            for p in results:
                feed = p.get("feedUrl")
                if not feed:
                    continue
                if feed in found_by_feed_url:
                    continue
                found_by_feed_url[feed] = {
                    "feed_url": feed,
                    "title": p.get("collectionName") or "?",
                    "artist": p.get("artistName") or "",
                    "genre": p.get("primaryGenreName") or "",
                    "track_count": p.get("trackCount") or 0,
                    "country": p.get("country") or "",
                    "cluster": cluster,
                    "discovery": f"itunes_search:{term}",
                    "itunes_id": p.get("collectionId"),
                }
            print(f"  search '{term}': cumulative={len(found_by_feed_url)}", flush=True)
            await asyncio.sleep(0.5)

        # 2. Top-by-genre
        all_top_ids = []
        id_to_cluster = {}
        for gid, genre_name, cluster in GENRE_IDS:
            entries = await itunes_top_genre(client, gid, limit=100)
            for e in entries:
                eid = e.get("id", {}).get("attributes", {}).get("im:id")
                if eid:
                    all_top_ids.append(eid)
                    id_to_cluster[eid] = cluster
            print(f"  top-genre {genre_name}: {len(entries)} entries (cumulative pending lookups: {len(all_top_ids)})", flush=True)
            await asyncio.sleep(0.5)

        # Lookup feedUrl for top-by-genre IDs (only ones we don't already have)
        # First filter: skip IDs we already have via search
        existing_ids = {p["itunes_id"] for p in found_by_feed_url.values() if p.get("itunes_id")}
        new_ids = [i for i in all_top_ids if int(i) not in existing_ids and int(i) not in {int(j) for j in existing_ids if str(j).isdigit()}]
        print(f"  looking up {len(new_ids)} new top-genre IDs...")
        looked_up = await itunes_lookup_batch(client, new_ids)
        for p in looked_up:
            feed = p.get("feedUrl")
            if not feed or feed in found_by_feed_url:
                continue
            cluster = id_to_cluster.get(str(p.get("collectionId")), "ai_ml")
            found_by_feed_url[feed] = {
                "feed_url": feed,
                "title": p.get("collectionName") or "?",
                "artist": p.get("artistName") or "",
                "genre": p.get("primaryGenreName") or "",
                "track_count": p.get("trackCount") or 0,
                "country": p.get("country") or "",
                "cluster": cluster,
                "discovery": "itunes_top_genre",
                "itunes_id": p.get("collectionId"),
            }

    return list(found_by_feed_url.values())


# ── Substack → podcast probe ──────────────────────────────────────────────────

async def probe_substack_podcasts() -> list[dict]:
    """For each Substack publication we have, probe common podcast feed paths."""
    with storage.connect(read_only=True) as con:
        slugs = [r[0] for r in con.execute(
            "SELECT native_handle FROM sources WHERE platform='substack' AND status='active'"
        ).fetchall()]
    print(f"  probing {len(slugs)} Substacks for podcast feeds...")

    found = []
    sem = asyncio.Semaphore(8)

    async def probe(client, slug):
        async with sem:
            for path in ["/feed?type=podcast", "/podcast/feed.xml", "/podcast/feed", "/podcast.rss"]:
                # Default substack subdomain
                url = f"https://{slug}.substack.com{path}"
                try:
                    r = await client.head(url, timeout=10, follow_redirects=True)
                    if r.status_code == 200 and "xml" in r.headers.get("content-type", "").lower():
                        return slug, url
                except Exception:
                    continue
            # Try checking if substack's RSS includes podcast enclosures (audio episodes)
            try:
                r = await client.get(
                    f"https://{slug}.substack.com/feed", timeout=12, follow_redirects=True,
                )
                if r.status_code == 200 and ("<enclosure" in r.text and "audio" in r.text):
                    return slug, f"https://{slug}.substack.com/feed"
            except Exception:
                pass
            return slug, None

    async with httpx.AsyncClient(headers=HEADERS, timeout=15) as client:
        tasks = [probe(client, s) for s in slugs]
        for i, coro in enumerate(asyncio.as_completed(tasks), 1):
            slug, url = await coro
            if url:
                found.append({
                    "feed_url": url,
                    "title": f"substack-podcast:{slug}",
                    "discovery": "substack_probe",
                    "cluster": None,
                })
            if i % 50 == 0:
                print(f"    [{i}/{len(slugs)}] probed; found={len(found)}", flush=True)
    return found


# ── Mine items for podcast URLs ───────────────────────────────────────────────

def mine_apple_podcast_urls() -> list[dict]:
    """Find Apple Podcasts URLs in existing items, extract podcast IDs, lookup feedUrls."""
    pod_ids = Counter()
    apple_re = re.compile(r"https?://podcasts\.apple\.com/[\w-]+/podcast/[^/\s]+/id(\d+)")
    spotify_show_re = re.compile(r"https?://open\.spotify\.com/show/([\w]+)")

    with storage.connect(read_only=True) as con:
        rows = con.execute(
            "SELECT body FROM items WHERE body LIKE '%podcasts.apple.com%' "
            "OR body LIKE '%open.spotify.com/show%' LIMIT 100000"
        ).fetchall()

    for (b,) in rows:
        if not b:
            continue
        for m in apple_re.finditer(b):
            pod_ids[m.group(1)] += 1

    print(f"  found {len(pod_ids)} unique Apple Podcasts IDs in items")
    return list(pod_ids.items())  # [(id, mention_count)]


async def lookup_apple_ids_and_get_feeds(pod_ids: list[tuple[str, int]]) -> list[dict]:
    """Resolve Apple Podcasts IDs to feedUrls via iTunes lookup."""
    if not pod_ids:
        return []
    out = []
    async with httpx.AsyncClient(headers=HEADERS, timeout=20) as client:
        ids = [i for i, _ in pod_ids]
        results = await itunes_lookup_batch(client, ids)
        id_to_count = dict(pod_ids)
        for p in results:
            feed = p.get("feedUrl")
            if feed:
                cid = str(p.get("collectionId"))
                out.append({
                    "feed_url": feed,
                    "title": p.get("collectionName") or "?",
                    "artist": p.get("artistName") or "",
                    "genre": p.get("primaryGenreName") or "",
                    "discovery": "items_mining",
                    "itunes_id": p.get("collectionId"),
                    "mentions": id_to_count.get(cid, 1),
                })
    return out


# ── Guest network (lightweight: Lex/Tim Ferriss titles → iTunes search) ──────

async def guest_network_expand() -> list[dict]:
    """Parse Lex+Tim Ferriss episode titles for guest names, search iTunes for podcasts featuring them."""
    with storage.connect(read_only=True) as con:
        rows = con.execute(
            "SELECT title FROM items WHERE source_id IN ('podcast:lexfridman', 'podcast:tim_ferriss') "
            "AND title IS NOT NULL"
        ).fetchall()

    # Extract names. Lex titles: "Karl Friston: ..." or "Tim Urban — ...". Tim titles: "Margaret Atwood ..."
    names = set()
    for (t,) in rows:
        # Take everything before ":" or "—" or "|"
        if not t:
            continue
        m = re.match(r"^([A-Z][a-zA-Z'-]+(?:\s+[A-Z][a-zA-Z'-]+)+)(?:\s*[:—|]|$)", t.strip())
        if m:
            names.add(m.group(1).strip())
    print(f"  extracted {len(names)} guest names from Lex/Tim titles")

    # Search iTunes for each guest name
    found = []
    seen_feeds = set()
    async with httpx.AsyncClient(headers=HEADERS, timeout=20) as client:
        # Limit to top 30 names to keep API calls reasonable (each is one HTTP req)
        for name in list(names)[:50]:
            results = await itunes_search(client, name, limit=10)
            for p in results:
                feed = p.get("feedUrl")
                if not feed or feed in seen_feeds:
                    continue
                seen_feeds.add(feed)
                # Filter: only include podcasts where the searched name appears prominently
                # in artist or title (otherwise we get noise like "podcasts about how someone met X")
                if (name.lower() in (p.get("artistName") or "").lower() or
                    name.lower() in (p.get("collectionName") or "").lower()):
                    found.append({
                        "feed_url": feed,
                        "title": p.get("collectionName") or "?",
                        "artist": p.get("artistName") or "",
                        "discovery": f"guest_network:{name}",
                        "cluster": None,
                    })
            await asyncio.sleep(0.4)
    return found


# ── Admission ─────────────────────────────────────────────────────────────────

def admit(podcasts: list[dict]) -> int:
    """Admit podcast feeds as sources. Dedup by feed_url."""
    # Get existing podcast feeds
    with storage.connect(read_only=True) as con:
        existing_handles = {r[0] for r in con.execute(
            "SELECT native_handle FROM sources WHERE platform='podcast'"
        ).fetchall()}

    # Slug from feedUrl: hash to keep ID stable
    import hashlib
    n = 0
    with storage.connect() as con:
        for p in podcasts:
            feed = p["feed_url"]
            if not feed or feed in existing_handles:
                continue
            slug = "f_" + hashlib.sha1(feed.encode()).hexdigest()[:12]
            sid = f"podcast:{slug}"
            try:
                con.execute(
                    "INSERT INTO sources(source_id, platform, native_handle, display_name, "
                    "topical_cluster, is_primary, audience_size, discovery_path, ingest_config, "
                    "freshness_target_h, status, tweet_role) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    [sid, "podcast", feed, p.get("title") or feed[:80],
                     p.get("cluster"), True, -1,
                     json.dumps({"strategy": p.get("discovery"),
                                 "artist": p.get("artist"),
                                 "genre": p.get("genre"),
                                 "itunes_id": p.get("itunes_id"),
                                 "mentions": p.get("mentions")}),
                     json.dumps({}),
                     24, "active", "mainstream"],
                )
                existing_handles.add(feed)
                n += 1
            except Exception as e:
                pass
        con.commit()
    return n


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("itunes")
    sub.add_parser("substack")
    sub.add_parser("mine")
    sub.add_parser("guests")
    sub.add_parser("all")
    sub.add_parser("stats")
    args = parser.parse_args()

    all_podcasts = []
    if args.cmd in ("itunes", "all"):
        print("=== iTunes discovery (search + top-by-genre) ===")
        ps = asyncio.run(discover_via_itunes())
        print(f"iTunes: {len(ps)} unique podcasts")
        all_podcasts.extend(ps)
    if args.cmd in ("substack", "all"):
        print("\n=== Substack→podcast probe ===")
        ps = asyncio.run(probe_substack_podcasts())
        print(f"Substack: {len(ps)} substacks have podcast feeds")
        all_podcasts.extend(ps)
    if args.cmd in ("mine", "all"):
        print("\n=== Mining items for Apple Podcasts URLs ===")
        ids = mine_apple_podcast_urls()
        ps = asyncio.run(lookup_apple_ids_and_get_feeds(ids[:200]))
        print(f"Mining: {len(ps)} resolved to feedUrls")
        all_podcasts.extend(ps)
    if args.cmd in ("guests", "all"):
        print("\n=== Guest-network expansion ===")
        ps = asyncio.run(guest_network_expand())
        print(f"Guests: {len(ps)} podcasts via guest names")
        all_podcasts.extend(ps)
    if args.cmd == "stats":
        with storage.connect(read_only=True) as con:
            n = con.execute("SELECT COUNT(*) FROM sources WHERE platform='podcast' AND status='active'").fetchone()[0]
            n_items = con.execute("SELECT COUNT(*) FROM items WHERE source_id LIKE 'podcast:%'").fetchone()[0]
        print(f"podcast sources: {n}, podcast items: {n_items}")
        return

    if all_podcasts:
        n_admitted = admit(all_podcasts)
        print(f"\nAdmitted {n_admitted} new podcast sources")


if __name__ == "__main__":
    main()
