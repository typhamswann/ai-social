"""
Publication mirror — re-categorizes Bluesky/Twitter cross-posts from
mainstream-publication accounts under publication-keyed `news:<domain>/<outlet>`
source IDs, so they can be filtered cleanly alongside RSS-acquired publication
content (e.g. NYT, Guardian).

Why: WSJ, FT, Reuters, Politico, etc. don't have working public RSS, but they
post their headlines + dek to Bluesky (and Twitter). Those land under
`bluesky:wsj.com`-style IDs, mixed in with social-media chatter. Stream
filtering needs to distinguish "mainstream publication content" from
"social-media noise" — the `news:*` prefix gives a single filter pattern.

Strategy: MIRROR (copy), not MOVE. The original `bluesky:*` rows stay in
place (kept for Bluesky-only personas / social-graph use), and parallel
items get created under the publication-keyed source_id with the SAME body
and URL but a fresh item_id derived from the new source_id.

Run:
  python -m world_context.discovery.news_mirror [--backfill] [--lookback-h 48]
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime, timedelta, timezone

from .. import storage
from ..adapters.base import NormalizedItem


# Curated mapping: bluesky handle (or twitter handle) → outlet metadata.
# `cluster` is the topical_cluster (None = uncategorized).
# `tweet_role` determines stage-4 routing weight.
PUBLICATION_HANDLES: dict[str, dict] = {
    # Premium-paywalled / dead-RSS — primary path is cross-posts
    "wsj.com":              {"outlet": "WSJ", "domain": "wsj.com", "cluster": "markets_macro"},
    "reuters.com":          {"outlet": "Reuters", "domain": "reuters.com"},
    "apnews.com":           {"outlet": "AP", "domain": "apnews.com"},
    "politico.com":         {"outlet": "Politico", "domain": "politico.com"},
    "politico.eu":          {"outlet": "Politico EU", "domain": "politico.eu"},
    "theinformation.com":   {"outlet": "The Information", "domain": "theinformation.com"},

    # Mainstream — cross-post path is supplementary to RSS
    "nytimes.com":          {"outlet": "NYT", "domain": "nytimes.com"},
    "nytopinion.nytimes.com": {"outlet": "NYT Opinion", "domain": "nytimes.com"},
    "upshot.nytimes.com":   {"outlet": "NYT Upshot", "domain": "nytimes.com"},
    "washingtonpost.com":   {"outlet": "WaPo", "domain": "washingtonpost.com"},
    "theguardian.com":      {"outlet": "Guardian", "domain": "theguardian.com"},
    "bloomberg.com":        {"outlet": "Bloomberg", "domain": "bloomberg.com", "cluster": "markets_macro"},
    "financialtimes.com":   {"outlet": "FT", "domain": "ft.com", "cluster": "markets_macro"},
    "ft.com":               {"outlet": "FT", "domain": "ft.com", "cluster": "markets_macro"},
    "data.ft.com":          {"outlet": "FT Data", "domain": "ft.com", "cluster": "markets_macro"},
    "alphaville.ft.com":    {"outlet": "FT Alphaville", "domain": "ft.com", "cluster": "markets_macro"},
    "theatlantic.com":      {"outlet": "Atlantic", "domain": "theatlantic.com"},
    "newyorker.com":        {"outlet": "New Yorker", "domain": "newyorker.com"},
    "vox.com":              {"outlet": "Vox", "domain": "vox.com"},
    "axios.com":            {"outlet": "Axios", "domain": "axios.com"},
    "semafor.com":          {"outlet": "Semafor", "domain": "semafor.com"},
    "404media.co":          {"outlet": "404 Media", "domain": "404media.co"},
    "propublica.org":       {"outlet": "ProPublica", "domain": "propublica.org"},
    "theintercept.com":     {"outlet": "The Intercept", "domain": "theintercept.com"},
    "forbes.com":           {"outlet": "Forbes", "domain": "forbes.com"},
    "thehill.com":          {"outlet": "The Hill", "domain": "thehill.com"},
    "newsweek.com":         {"outlet": "Newsweek", "domain": "newsweek.com"},
    "time.com":             {"outlet": "Time", "domain": "time.com"},

    # US TV news
    "cnn.com":              {"outlet": "CNN", "domain": "cnn.com"},
    "nbcnews.com":          {"outlet": "NBC News", "domain": "nbcnews.com"},
    "cbsnews.com":          {"outlet": "CBS News", "domain": "cbsnews.com"},
    "abcnews.go.com":       {"outlet": "ABC News", "domain": "abcnews.go.com"},
    "foxnews.com":          {"outlet": "Fox News", "domain": "foxnews.com"},
    "msnbc.com":            {"outlet": "MSNBC", "domain": "msnbc.com"},
    "usatoday.com":         {"outlet": "USA Today", "domain": "usatoday.com"},

    # International English-language
    "bbc.com":              {"outlet": "BBC", "domain": "bbc.com"},
    "bbc.co.uk":            {"outlet": "BBC", "domain": "bbc.com"},
    "aljazeera.com":        {"outlet": "Al Jazeera", "domain": "aljazeera.com"},
    "dw.com":               {"outlet": "DW", "domain": "dw.com"},
    "telegraph.co.uk":      {"outlet": "Telegraph", "domain": "telegraph.co.uk"},
    "thetimes.co.uk":       {"outlet": "Times UK", "domain": "thetimes.co.uk"},
    "independent.co.uk":    {"outlet": "Independent", "domain": "independent.co.uk"},
    "theguardian.com":      {"outlet": "Guardian", "domain": "theguardian.com"},
    "lemonde.fr":           {"outlet": "Le Monde", "domain": "lemonde.fr"},
    "spiegel.de":           {"outlet": "Der Spiegel", "domain": "spiegel.de"},
    "scmp.com":             {"outlet": "SCMP", "domain": "scmp.com"},
    "asia.nikkei.com":      {"outlet": "Nikkei Asia", "domain": "asia.nikkei.com"},
    "globeandmail.com":     {"outlet": "Globe and Mail", "domain": "globeandmail.com"},
    "cbc.ca":               {"outlet": "CBC", "domain": "cbc.ca"},

    # Specialty / longform / investigative
    "motherjones.com":      {"outlet": "Mother Jones", "domain": "motherjones.com"},
    "theatlanticmagazine.bsky.social": {"outlet": "Atlantic Magazine", "domain": "theatlantic.com"},
    "foreignaffairs.com":   {"outlet": "Foreign Affairs", "domain": "foreignaffairs.com"},
    "foreignpolicy.com":    {"outlet": "Foreign Policy", "domain": "foreignpolicy.com"},

    # Tech press
    "techcrunch.com":       {"outlet": "TechCrunch", "domain": "techcrunch.com"},
    "theverge.com":         {"outlet": "The Verge", "domain": "theverge.com"},
    "wired.com":            {"outlet": "Wired", "domain": "wired.com"},
    "arstechnica.com":      {"outlet": "Ars Technica", "domain": "arstechnica.com"},
    "engadget.com":         {"outlet": "Engadget", "domain": "engadget.com"},
}


def _slug(outlet: str) -> str:
    import re
    return re.sub(r"[^a-z0-9_]+", "_", outlet.lower()).strip("_")[:40]


def _news_source_id(domain: str, outlet: str) -> str:
    return f"news:{domain}/{_slug(outlet)}"


def _synthesize_title(body: str | None, outlet: str) -> str:
    """Bluesky cross-posts have no title field — the publication's own
    headline lives inside the post body. Pull the first sentence (or first
    140 chars) as the surrogate title so the triage prompt has structure."""
    import re
    if not body:
        return outlet
    text = body.strip()
    # Strip trailing shortlinks (on.wsj.com/X, ft.trib.al/Y, reut.rs/Z, etc.)
    text = re.sub(
        r"\s+(?:https?://\S+|(?:on\.wsj\.com|ft\.trib\.al|reut\.rs|nyti\.ms|"
        r"apple\.news|theatln\.tc|bloom\.bg|wapo\.st|cnn\.it|nyer\.cm|t\.co|"
        r"trib\.al|bit\.ly|cbsn\.ws|fxn\.ws|fb\.me)/\S+)\s*$",
        "", text,
    ).strip()
    # First sentence: split on `.! ?` followed by space + capital letter
    m = re.match(r"^(.{15,200}?[.!?])(\s+[A-Z]|\s*$)", text)
    if m:
        first = m.group(1).strip()
        if 15 <= len(first) <= 200:
            return first
    # Fallback: take first 140 chars at a word boundary
    if len(text) <= 140:
        return text or outlet
    cut = text[:140].rsplit(" ", 1)[0]
    return cut + "…"


def ensure_news_sources(con) -> dict[str, str]:
    """Ensure a `news:<domain>/<outlet>` source row exists for every entry in
    PUBLICATION_HANDLES. Returns {handle: news_source_id}."""
    handle_to_news_id: dict[str, str] = {}
    for handle, meta in PUBLICATION_HANDLES.items():
        nid = _news_source_id(meta["domain"], meta["outlet"])
        handle_to_news_id[handle] = nid
        existing = con.execute(
            "SELECT 1 FROM sources WHERE source_id = ?", [nid]
        ).fetchone()
        if existing:
            continue
        con.execute(
            "INSERT INTO sources(source_id, platform, native_handle, display_name, "
            "topical_cluster, is_primary, audience_size, discovery_path, "
            "ingest_config, freshness_target_h, status, tweet_role) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            [nid, "news", meta["domain"], f'{meta["outlet"]} (mirror)',
             meta.get("cluster"), True, -1,
             json.dumps({"strategy": "publication_mirror",
                         "primary_handle": handle,
                         "outlet": meta["outlet"]}),
             json.dumps({"mirror_from": [f"bluesky:{handle}"]}),
             24, "active", "mainstream"],
        )
    con.commit()
    return handle_to_news_id


def mirror_items(*, lookback_h: int | None = 48, backfill: bool = False,
                 verbose: bool = True) -> dict:
    """Mirror items from `bluesky:<handle>` → `news:<domain>/<outlet>`.

    `lookback_h`: only mirror items captured in the last N hours (incremental).
    `backfill=True`: ignore lookback, mirror every item.
    """
    cutoff: datetime | None = None
    if not backfill and lookback_h:
        cutoff = datetime.now(timezone.utc) - timedelta(hours=lookback_h)

    n_inserted_total = 0
    by_outlet: dict[str, int] = defaultdict(int)
    with storage.connect() as con:
        handle_to_news_id = ensure_news_sources(con)

        for handle, news_id in handle_to_news_id.items():
            bsky_id = f"bluesky:{handle}"
            existing = con.execute(
                "SELECT 1 FROM sources WHERE source_id = ?", [bsky_id]
            ).fetchone()
            if not existing:
                continue

            params: list = [bsky_id]
            time_filter = ""
            if cutoff:
                time_filter = " AND captured_at >= ?"
                params.append(cutoff)

            rows = con.execute(
                f"""
                SELECT item_id, native_id, item_type, author_handle, title, body,
                       url, published_at, metrics, links_out, topic_tags,
                       provenance, captured_at
                FROM items
                WHERE source_id = ?{time_filter}
                """,
                params,
            ).fetchall()
            if not rows:
                continue

            # Fresh item_ids deterministic from new source_id + same native_id;
            # idempotent across runs.
            for r in rows:
                (orig_item_id, native_id, item_type, author, title, body, url,
                 published_at, metrics_json, links_out, topic_tags, provenance,
                 captured_at) = r
                new_item_id = NormalizedItem.make_id(news_id, native_id)
                # Skip if already mirrored
                if con.execute(
                    "SELECT 1 FROM items WHERE item_id = ?", [new_item_id]
                ).fetchone():
                    continue
                # Tag provenance with the mirror origin
                try:
                    prov = json.loads(provenance) if isinstance(provenance, str) else (provenance or {})
                except Exception:
                    prov = {}
                prov["mirror_origin"] = bsky_id
                prov["mirror_strategy"] = "publication_mirror"
                # Synthesize a title from body if the cross-post had none
                outlet = PUBLICATION_HANDLES[handle]["outlet"]
                final_title = title or _synthesize_title(body, outlet)
                con.execute(
                    """
                    INSERT INTO items(item_id, source_id, native_id, item_type,
                                       author_handle, title, body, url,
                                       published_at, metrics, links_out,
                                       topic_tags, provenance, captured_at)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    [new_item_id, news_id, native_id, item_type, author,
                     final_title, body, url, published_at, metrics_json,
                     links_out, topic_tags, json.dumps(prov), captured_at],
                )
                n_inserted_total += 1
                by_outlet[PUBLICATION_HANDLES[handle]["outlet"]] += 1
        con.commit()

    if verbose:
        print(f"\nMirrored {n_inserted_total} items into news:* sources")
        if by_outlet:
            print("Per-outlet:")
            for outlet, n in sorted(by_outlet.items(), key=lambda x: -x[1])[:30]:
                print(f"  {outlet:<22}  {n:>5}")
    return {"inserted": n_inserted_total, "by_outlet": dict(by_outlet)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backfill", action="store_true",
                    help="Mirror every existing publication-account item, not just recent")
    ap.add_argument("--lookback-h", type=int, default=48)
    args = ap.parse_args()
    mirror_items(lookback_h=args.lookback_h, backfill=args.backfill)


if __name__ == "__main__":
    main()
