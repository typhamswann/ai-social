"""
Substack URL graph admission.

Mines outbound URLs from existing Substack item bodies, identifies URLs that
LOOK like Substack publication roots (e.g. https://example.substack.com/p/...
→ admit https://example.substack.com), and admits them as new substack sources
for ingestion.

Already-admitted Substacks (existing in `sources` table) are skipped.

Output: new sources of platform='substack' that the existing substack adapter
will fetch on the next ingest run.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from urllib.parse import urlparse

from .. import storage


# Match: https://<sub>.substack.com/p/<post-slug> → publication root https://<sub>.substack.com
SUBSTACK_RE = re.compile(r"https?://([\w-]+)\.substack\.com(?:/[\w/-]*)?", re.IGNORECASE)


def mine_substack_urls() -> Counter:
    """Scan existing Substack item bodies for outbound substack publication mentions.

    Returns Counter of substack subdomain → mention count.
    """
    found: Counter = Counter()
    print("Scanning existing Substack body URLs for substack-publication references…")
    with storage.connect(read_only=True) as con:
        rows = con.execute(
            """
            SELECT body FROM items i JOIN sources s USING(source_id)
            WHERE s.platform = 'substack' AND body IS NOT NULL
              AND LENGTH(body) > 200
            """
        ).fetchall()
    for (body,) in rows:
        seen_in_this_body = set()
        for m in SUBSTACK_RE.finditer(body or ""):
            sub = m.group(1).lower()
            if sub in seen_in_this_body:
                continue   # only count one mention per body to avoid spam
            seen_in_this_body.add(sub)
            found[sub] += 1
    print(f"  scanned {len(rows):,} bodies; found {len(found):,} unique substack mentions")
    return found


def get_existing_substacks() -> set[str]:
    """Return set of substack subdomain strings already admitted as sources."""
    out: set[str] = set()
    with storage.connect(read_only=True) as con:
        rows = con.execute(
            "SELECT native_handle, source_id FROM sources WHERE platform = 'substack'"
        ).fetchall()
    for handle, sid in rows:
        # native_handle for substacks is typically the publication URL or subdomain
        if not handle:
            continue
        m = SUBSTACK_RE.search(handle)
        if m:
            out.add(m.group(1).lower())
        else:
            # Sometimes handle is just the subdomain
            h = handle.strip().lower().rstrip("/")
            if "." not in h and h:
                out.add(h)
    return out


# A small denylist of subdomains that aren't real publications
DENYLIST = {
    "open", "support", "checkout", "subdom", "api", "embed", "media",
    "pages", "promo", "auth", "www", "app", "mobile", "newsletter",
    "blog",  # too generic
}


def admit_new_substacks(min_mentions: int = 3, max_admit: int = 200) -> dict:
    """Admit substacks that pass the threshold but aren't already in `sources`."""
    mentions = mine_substack_urls()
    existing = get_existing_substacks()
    print(f"  already admitted: {len(existing)} substacks")

    candidates = []
    for sub, n in mentions.most_common():
        if sub in existing or sub in DENYLIST:
            continue
        if n < min_mentions:
            break  # since most_common() is sorted desc
        candidates.append((sub, n))

    print(f"  candidates with ≥{min_mentions} mentions: {len(candidates)}")
    candidates = candidates[:max_admit]

    admitted = 0
    with storage.connect() as con:
        for sub, n in candidates:
            url = f"https://{sub}.substack.com"
            source_id = f"substack:{sub}"
            existing_check = con.execute(
                "SELECT 1 FROM sources WHERE source_id = ?", [source_id]
            ).fetchone()
            if existing_check:
                continue
            con.execute(
                "INSERT INTO sources(source_id, platform, native_handle, display_name, "
                "is_primary, audience_size, discovery_path, ingest_config, "
                "freshness_target_h, status, tweet_role) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                [source_id, "substack", url, sub,
                 True, -1,
                 json.dumps({"strategy": "substack_url_graph", "mentions": n}),
                 json.dumps({}),
                 24, "active", "mainstream"],
            )
            admitted += 1
        con.commit()

    print(f"\nTop admitted substacks (most-mentioned):")
    for sub, n in candidates[:25]:
        print(f"  {sub:<35} {n:>4} mentions")

    return {"candidates": len(candidates), "admitted": admitted,
            "total_unique_seen": len(mentions)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-mentions", type=int, default=3,
                    help="Min mentions across Substack body texts to qualify")
    ap.add_argument("--max-admit", type=int, default=200)
    args = ap.parse_args()
    out = admit_new_substacks(min_mentions=args.min_mentions, max_admit=args.max_admit)
    print()
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
