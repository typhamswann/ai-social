"""
arXiv institution filter — KNOWN UNRELIABLE.

⚠️ This module's filtering was found to be too noisy in practice.

Why it's broken:
  - arXiv's API does NOT expose `aff:` as a searchable field (verified empty).
  - The `<arxiv:affiliation>` field in API responses is rarely populated.
  - Falling back to abstract-text matching produces many false positives:
    papers that USE a lab's tools (e.g. "extending DeepMind Control Suite")
    or CITE a lab's work get tagged as authored by that lab.

Two paths to fix this if/when needed:
  (A) Per-paper page scrape — fetch arxiv.org/abs/<id> HTML which sometimes
      surfaces author affiliations the API doesn't return. ~1 sec per paper.
  (B) Curated author lists — maintain ~50-100 distinctive researchers per top
      lab and match against `all_authors`. Higher precision than abstract
      match but requires maintenance.

For now, the existing RSS-based arxiv ingest (cs.AI / cs.LG / cs.CL feeds in
the curated rss bundle) is what we rely on for arXiv content. That covers
all recent papers in those categories — without lab filtering, but reliable.

Run (with the caveats above acknowledged):
  python -m world_context.discovery.arxiv_top_labs [--max-per-lab 50]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from datetime import datetime, timedelta, timezone
from xml.etree import ElementTree as ET

import httpx

from .. import storage
from ..adapters.base import NormalizedItem, ItemType


# Top-tier labs / institutions. Format: (display_name, search_aliases…)
#
# CURATED CAREFULLY — every alias here must be DISTINCTIVE enough that a
# word-boundary match in an arXiv abstract is strong signal of authorship,
# not coincidental mention.
#
# Rules:
#   - Single-word aliases must be at least 7 chars AND not a common English
#     word. ("Cohere" → ALSO matches "coherence/coherent" so we drop it as a
#     single alias and require "Cohere AI"/"Cohere Inc" instead.)
#   - Drop aliases that are common English words (Apple, MIT, Mila, Reka)
#     unless paired with a longer institutional descriptor.
#   - Keep multi-word phrases that are unambiguous ("Mistral AI", "Hugging
#     Face", "Allen Institute").
TOP_LABS: list[dict] = [
    {"name": "Anthropic",            "aliases": ["Anthropic"]},
    {"name": "OpenAI",               "aliases": ["OpenAI"]},
    {"name": "Google DeepMind",      "aliases": ["Google DeepMind", "DeepMind"]},
    {"name": "Google Research",      "aliases": ["Google Research", "Google Brain", "Google AI"]},
    {"name": "Meta AI",              "aliases": ["Meta AI", "Facebook AI Research"]},
    {"name": "Microsoft Research",   "aliases": ["Microsoft Research", "Microsoft AI"]},
    {"name": "NVIDIA Research",      "aliases": ["NVIDIA Research", "NVIDIA AI"]},
    {"name": "Mistral AI",           "aliases": ["Mistral AI"]},
    {"name": "Cohere",               "aliases": ["Cohere AI", "Cohere Inc", "Cohere Labs"]},
    {"name": "Hugging Face",         "aliases": ["Hugging Face"]},
    {"name": "AI21 Labs",            "aliases": ["AI21 Labs"]},
    {"name": "Cerebras Systems",     "aliases": ["Cerebras Systems"]},
    {"name": "Allen Institute (AI2)","aliases": ["Allen Institute for AI", "Allen Institute for Artificial Intelligence"]},
    {"name": "Stanford NLP/HAI",     "aliases": ["Stanford University", "Stanford NLP", "Stanford HAI"]},
    {"name": "MIT CSAIL",            "aliases": ["MIT CSAIL", "Massachusetts Institute of Technology"]},
    {"name": "Berkeley BAIR",        "aliases": ["Berkeley AI Research", "UC Berkeley"]},
    {"name": "Carnegie Mellon",      "aliases": ["Carnegie Mellon University", "Carnegie Mellon"]},
    {"name": "Princeton University", "aliases": ["Princeton University"]},
    {"name": "Oxford",               "aliases": ["University of Oxford"]},
    {"name": "Cambridge",            "aliases": ["University of Cambridge"]},
    {"name": "ETH Zurich",           "aliases": ["ETH Zurich"]},
    {"name": "EPFL",                 "aliases": ["EPFL Lausanne", "Ecole Polytechnique Federale de Lausanne"]},
    {"name": "MILA Quebec",          "aliases": ["Mila Quebec", "Mila-Quebec AI Institute"]},
    {"name": "Tsinghua",             "aliases": ["Tsinghua University"]},
    {"name": "Peking",               "aliases": ["Peking University"]},
    {"name": "EleutherAI",           "aliases": ["EleutherAI"]},
    {"name": "DeepSeek",             "aliases": ["DeepSeek"]},
    {"name": "Apple ML",             "aliases": ["Apple Machine Learning Research", "Apple Inc"]},
]


ATOM_NS = {"a": "http://www.w3.org/2005/Atom",
           "arxiv": "http://arxiv.org/schemas/atom"}


def _parse_arxiv_atom(xml_text: str) -> list[dict]:
    """Parse arXiv Atom feed → list of paper dicts."""
    out = []
    try:
        root = ET.fromstring(xml_text)
    except Exception:
        return out
    for entry in root.findall("a:entry", ATOM_NS):
        title = (entry.findtext("a:title", "", ATOM_NS) or "").strip()
        summary = (entry.findtext("a:summary", "", ATOM_NS) or "").strip()
        pub = entry.findtext("a:published", "", ATOM_NS) or ""
        # arxiv id: <id>http://arxiv.org/abs/2401.12345v1</id>
        arxiv_id_url = entry.findtext("a:id", "", ATOM_NS) or ""
        m = re.search(r"abs/([\w.\-]+)", arxiv_id_url)
        arxiv_id = m.group(1) if m else ""
        # Authors with optional <arxiv:affiliation>
        authors = []
        affiliations: list[str] = []
        for ae in entry.findall("a:author", ATOM_NS):
            name = (ae.findtext("a:name", "", ATOM_NS) or "").strip()
            if name:
                authors.append(name)
            # affiliations may live as <arxiv:affiliation> child of author
            for aff_el in ae.findall("arxiv:affiliation", ATOM_NS):
                aff = (aff_el.text or "").strip()
                if aff:
                    affiliations.append(aff)
        # Categories
        cats = [c.attrib.get("term") for c in entry.findall("a:category", ATOM_NS)
                if c.attrib.get("term")]
        # Link to PDF / abs
        pdf_link = ""
        abs_link = ""
        for l in entry.findall("a:link", ATOM_NS):
            href = l.attrib.get("href", "")
            if l.attrib.get("type") == "application/pdf":
                pdf_link = href
            elif l.attrib.get("rel") == "alternate":
                abs_link = href
        try:
            pub_dt = datetime.fromisoformat(pub.replace("Z", "+00:00")) if pub else None
        except Exception:
            pub_dt = None
        out.append({
            "arxiv_id": arxiv_id, "title": title, "summary": summary,
            "authors": authors, "affiliations": affiliations,
            "categories": cats, "abs_link": abs_link or arxiv_id_url,
            "pdf_link": pdf_link, "published_at": pub_dt,
        })
    return out


def _is_aff_match(paper: dict, aliases: list[str]) -> str | None:
    """Check if any alias appears, word-bounded, in either the paper's
    <arxiv:affiliation> block OR the abstract.

    Word-boundary regex prevents the "Cohere matches coherence" class of
    false positive that bit the earlier version. The aliases list itself
    is curated to distinctive multi-word strings or unambiguous lab names
    (see TOP_LABS docstring).
    """
    aff_blob = " | ".join(paper.get("affiliations", []))
    summary = paper.get("summary", "") or ""
    title = paper.get("title", "") or ""
    haystack = aff_blob + "\n" + title + "\n" + summary
    if not haystack.strip():
        return None
    for alias in aliases:
        # Strict word-boundary case-insensitive — "Cohere AI" won't match
        # "coherence" because of the space, "Anthropic" won't match
        # "anthropomorphic" because of \b.
        pattern = r"\b" + re.escape(alias) + r"\b"
        m = re.search(pattern, haystack, re.IGNORECASE)
        if m:
            # Tag where the match was found, for downstream debugging
            where = "aff" if alias.lower() in aff_blob.lower() else \
                    "title" if alias.lower() in title.lower() else "abstract"
            return f"{alias}@{where}"
    return None


async def fetch_lab_papers(client: httpx.AsyncClient, lab: dict,
                            max_results: int = 50, recency_days: int = 30) -> list[dict]:
    """For one lab, query arXiv with each alias, parse, deduplicate."""
    found: dict[str, dict] = {}
    cutoff = datetime.now(timezone.utc) - timedelta(days=recency_days)
    for alias in lab["aliases"]:
        # Use double-quoted phrase search via `all:`
        q = f'all:"{alias}"'
        url = "https://export.arxiv.org/api/query"
        try:
            r = await client.get(url, params={
                "search_query": q,
                "max_results": max_results,
                "sortBy": "submittedDate",
                "sortOrder": "descending",
            }, timeout=30)
            if r.status_code != 200:
                continue
            papers = _parse_arxiv_atom(r.text)
            for p in papers:
                pub = p.get("published_at")
                if pub and pub.tzinfo is None:
                    pub = pub.replace(tzinfo=timezone.utc)
                if pub and pub < cutoff:
                    continue
                # Confirm affiliation match
                match = _is_aff_match(p, [alias])
                if not match:
                    continue
                aid = p["arxiv_id"]
                if aid not in found:
                    p["lab_match"] = lab["name"]
                    p["match_alias"] = match
                    found[aid] = p
            await asyncio.sleep(0.5)  # be polite to arXiv
        except Exception as e:
            continue
    return list(found.values())


async def discover_async(top_labs: list[dict], max_per_lab: int,
                          recency_days: int, concurrency: int) -> dict:
    sem = asyncio.Semaphore(concurrency)
    all_papers: dict[str, dict] = {}  # arxiv_id → paper
    t0 = time.time()
    async with httpx.AsyncClient(timeout=35) as client:
        async def one(lab):
            async with sem:
                papers = await fetch_lab_papers(client, lab,
                                                  max_results=max_per_lab,
                                                  recency_days=recency_days)
            return lab["name"], papers

        results = await asyncio.gather(*[one(l) for l in top_labs])

    for lab_name, papers in results:
        for p in papers:
            aid = p["arxiv_id"]
            if aid in all_papers:
                # Already matched a different lab — append
                if "all_lab_matches" not in all_papers[aid]:
                    all_papers[aid]["all_lab_matches"] = [all_papers[aid]["lab_match"]]
                all_papers[aid]["all_lab_matches"].append(lab_name)
            else:
                all_papers[aid] = p

    print(f"  total unique top-lab papers: {len(all_papers)} in {time.time()-t0:.0f}s")
    print(f"  per-lab counts:")
    counts = {}
    for p in all_papers.values():
        counts[p["lab_match"]] = counts.get(p["lab_match"], 0) + 1
    for lab, n in sorted(counts.items(), key=lambda x: -x[1])[:20]:
        print(f"    {lab:<30} {n:>4}")

    return {"papers": all_papers, "elapsed": time.time() - t0}


def _ensure_source(con) -> str:
    source_id = "arxiv:top_labs"
    existing = con.execute("SELECT 1 FROM sources WHERE source_id = ?", [source_id]).fetchone()
    if not existing:
        con.execute(
            "INSERT INTO sources(source_id, platform, native_handle, display_name, "
            "topical_cluster, is_primary, audience_size, discovery_path, "
            "ingest_config, freshness_target_h, status, tweet_role) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            [source_id, "arxiv", "top_labs", "arXiv (top-tier labs)",
             "ai_ml", True, -1,
             json.dumps({"strategy": "arxiv_top_labs"}),
             json.dumps({}), 12, "active", "mainstream"],
        )
    return source_id


def persist(papers: dict[str, dict]) -> int:
    if not papers:
        return 0
    items_to_persist: list[NormalizedItem] = []
    with storage.connect() as con:
        source_id = _ensure_source(con)
    for aid, p in papers.items():
        item_id = NormalizedItem.make_id(source_id, aid)
        body_parts = []
        if p.get("authors"):
            body_parts.append("Authors: " + ", ".join(p["authors"][:10]))
        if p.get("affiliations"):
            body_parts.append("Affiliations: " + " | ".join(p["affiliations"][:5]))
        body_parts.append("\n" + (p.get("summary") or ""))
        body = "\n".join(body_parts)[:8000]
        items_to_persist.append(NormalizedItem(
            item_id=item_id, source_id=source_id, native_id=aid,
            item_type=ItemType.PAPER,
            title=p.get("title") or "",
            body=body,
            url=p.get("abs_link") or f"https://arxiv.org/abs/{aid}",
            published_at=p.get("published_at"),
            metrics={
                "lab_match": p.get("lab_match"),
                "all_lab_matches": p.get("all_lab_matches", [p.get("lab_match")]),
                "categories": p.get("categories", []),
                "match_alias": p.get("match_alias"),
            },
            provenance={
                "adapter": "arxiv_top_labs",
                "all_authors": p.get("authors", []),
                "affiliations": p.get("affiliations", []),
                "fetched_at": datetime.now(timezone.utc).isoformat(),
            },
        ))
    from ..ingest import _persist_items
    persisted = 0
    with storage.connect() as con:
        persisted = _persist_items(con, items_to_persist, source_id)
        con.commit()
    return persisted


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-per-lab", type=int, default=30)
    ap.add_argument("--recency-days", type=int, default=30)
    ap.add_argument("--concurrency", type=int, default=4)
    args = ap.parse_args()

    print(f"Querying arXiv for {len(TOP_LABS)} top labs (max {args.max_per_lab}/lab, "
          f"last {args.recency_days} days)…")
    out = asyncio.run(discover_async(TOP_LABS, args.max_per_lab,
                                       args.recency_days, args.concurrency))
    persisted = persist(out["papers"])
    print(f"\nPersisted {persisted} top-lab arXiv papers.")


if __name__ == "__main__":
    main()
