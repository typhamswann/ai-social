"""
Hugging Face Daily Papers ingester.

Replaces the (broken) arxiv_top_labs filter. HF Papers is community-curated:
~50 papers per day filtered from the ~1,000 daily arXiv preprints. The signal
density is dramatically higher than raw arXiv.

For each paper we capture:
  - Title + abstract + AI-generated summary + AI-keywords
  - Authors (with HF user handles where linked)
  - HF `organization` tag (60% coverage; the org that submitted/uploaded)
  - `githubRepo` (76% coverage; org owner often signals the lab)
  - upvotes (community attention signal)
  - GitHub stars (independent attention signal)

Institution detection uses two independent signals:
  1. HF organization field — handle of the org that posted the paper
  2. GitHub repo owner — e.g. `facebookresearch/`, `microsoft/`, `anthropics/`

When either matches a curated top-lab list, the item is tagged
`metrics.top_lab_match`.

Source: `hf:papers_daily` (single source for all daily-curated papers).

Run:
  python -m world_context.discovery.hf_daily_papers           # just today
  python -m world_context.discovery.hf_daily_papers --days-back 14   # backfill
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from datetime import datetime, timedelta, timezone
from urllib.parse import urlparse

import httpx

from .. import storage
from ..adapters.base import NormalizedItem, ItemType


HF_DAILY_URL = "https://huggingface.co/api/daily_papers"
HEADERS = {"User-Agent": "ai-social-research/0.1 (mailto:phamswannty@gmail.com)"}


# GitHub org owners → display name. Each entry is high-confidence: if a HF
# Daily paper's githubRepo lives under this org, the paper is from this lab.
GH_ORG_TO_LAB: dict[str, str] = {
    # Frontier AI labs
    "anthropics":          "Anthropic",
    "openai":              "OpenAI",
    "google-deepmind":     "Google DeepMind",
    "deepmind":            "Google DeepMind",
    "google-research":     "Google Research",
    "google":              "Google Research",
    "tensorflow":          "Google Research",
    "facebookresearch":    "Meta AI",
    "facebook":            "Meta AI",
    "meta-llama":          "Meta AI",
    "fairseq":             "Meta AI",
    "microsoft":           "Microsoft Research",
    "huggingface":         "Hugging Face",
    "mistralai":           "Mistral AI",
    "cohere-ai":           "Cohere",
    "Cohere-Labs-Community": "Cohere",
    "allenai":             "AI2 (Allen Institute)",
    "NVlabs":              "NVIDIA Research",
    "nvidia":              "NVIDIA Research",
    "apple":               "Apple",
    "ml-explore":          "Apple ML",
    "EleutherAI":          "EleutherAI",
    "deepseek-ai":         "DeepSeek",
    "QwenLM":              "Qwen (Alibaba)",
    "01-ai":               "01.AI (Yi)",
    "moonshotai":          "Moonshot (Kimi)",
    "mosaicml":            "MosaicML / Databricks",
    "databricks":          "Databricks",
    "sambanova":           "SambaNova",
    "Cerebras":            "Cerebras",
    "togethercomputer":    "Together AI",
    "stability-ai":        "Stability AI",
    "black-forest-labs":   "Black Forest Labs",
    "SakanaAI":            "Sakana AI",
    "RekaAI":              "Reka AI",
    "01-ai":               "01.AI",
    # Academic AI labs (selected)
    "stanford-crfm":       "Stanford CRFM",
    "stanford-mlgroup":    "Stanford ML",
    "BAIR":                "Berkeley BAIR",
    "berkeley-ai":         "Berkeley AI",
    "MIT-MAML":            "MIT",
    "princeton-nlp":       "Princeton NLP",
    "OxfordRSE":           "Oxford",
    "MILA-IQIA":           "MILA Quebec",
    "ETH-DISCO":           "ETH Zurich",
    # Research orgs
    "ibm":                 "IBM Research",
    "ibm-research":        "IBM Research",
    "salesforce":          "Salesforce Research",
    "amazon-science":      "Amazon Science",
    "amzn":                "Amazon",
    "tencent":             "Tencent",
    "ByteDance-Seed":      "ByteDance",
    "BAAI-Agents":         "BAAI",
    "BAAI":                "BAAI",
    "OpenRobotLab":        "Shanghai AI Lab",
    "OpenGVLab":           "Shanghai AI Lab",
    "InternLM":            "Shanghai AI Lab",
}


# HF organization handle → display name. These are the HF profiles that
# submit papers; many ARE labs. Built up from observing the daily list.
HF_ORG_TO_LAB: dict[str, str] = {
    # Frontier labs (HF org IDs sometimes differ from GitHub org)
    "anthropic":               "Anthropic",
    "openai":                  "OpenAI",
    "google":                  "Google Research",
    "facebook":                "Meta AI",
    "meta-llama":              "Meta AI",
    "microsoft":               "Microsoft Research",
    "Mistral":                 "Mistral AI",
    "mistralai":               "Mistral AI",
    "CohereForAI":             "Cohere",
    "allenai":                 "AI2 (Allen Institute)",
    "nvidia":                  "NVIDIA",
    "apple":                   "Apple",
    "ml-explore":              "Apple ML",
    "deepseek-ai":             "DeepSeek",
    "Qwen":                    "Qwen (Alibaba)",
    "01-ai":                   "01.AI (Yi)",
    "moonshotai":              "Moonshot (Kimi)",
    "stabilityai":             "Stability AI",
    "togethercomputer":        "Together AI",
    "huggingface":             "Hugging Face",
    "EleutherAI":              "EleutherAI",
    "BAAI":                    "BAAI",
    "ibm-research":            "IBM Research",
    "salesforce":              "Salesforce Research",
    # Academic
    "MITCriticalData":         "MIT",
    "stanford-crfm":           "Stanford CRFM",
    "stanford-mlgroup":        "Stanford ML",
    "BAIR":                    "Berkeley BAIR",
    "princeton-nlp":           "Princeton NLP",
    "OxfordRSE":               "Oxford",
    "TUM":                     "TU Munich",
    "ETH-DISCO":               "ETH Zurich",
    "EPFL":                    "EPFL",
    "MILA-IQIA":               "MILA Quebec",
    "NationalUniversityofSingapore": "NUS",
    "tsinghua-nlp":            "Tsinghua",
    "PKU":                     "Peking",
    "FraunhoferIGD":           "Fraunhofer IGD",
    "Unipd":                   "University of Padova",
    "SFU":                     "Simon Fraser",
    "RUC-AIBOX":               "Renmin University",
    "cril-nlp":                "CRIL NLP (CNRS)",
}


def _detect_lab(paper_obj: dict, organization: str | dict | None) -> tuple[str | None, str | None, str | None]:
    """Return (lab_display, source_signal, raw_org_str).
    source_signal in {'github_org', 'hf_org', None}.
    """
    # 1) GitHub repo owner
    repo = (paper_obj.get("githubRepo") or "").strip()
    if "github.com/" in repo:
        gh_owner = repo.split("github.com/", 1)[1].split("/", 1)[0]
        if gh_owner in GH_ORG_TO_LAB:
            return GH_ORG_TO_LAB[gh_owner], "github_org", gh_owner
    # 2) HF organization handle
    if organization:
        org_name = organization if isinstance(organization, str) else \
                    (organization.get("name") or organization.get("id") or "")
        if isinstance(org_name, str) and org_name in HF_ORG_TO_LAB:
            return HF_ORG_TO_LAB[org_name], "hf_org", org_name
    return None, None, None


async def fetch_daily(client: httpx.AsyncClient, date: str | None = None) -> list[dict]:
    """Fetch HF daily papers for a date (YYYY-MM-DD) or today."""
    params = {}
    if date:
        params["date"] = date
    try:
        r = await client.get(HF_DAILY_URL, params=params, headers=HEADERS, timeout=30)
        if r.status_code != 200:
            return []
        return r.json() or []
    except Exception as e:
        print(f"  fetch err for {date}: {type(e).__name__}: {e}")
        return []


def _extract_arxiv_id(paper_obj: dict) -> str | None:
    pid = paper_obj.get("id") or ""
    # HF stores arxiv id as the paper id directly (e.g., '2604.24170')
    m = re.match(r"(\d{4}\.\d{4,5})", pid)
    return m.group(1) if m else None


def _ensure_source(con) -> str:
    source_id = "hf:papers_daily"
    existing = con.execute(
        "SELECT 1 FROM sources WHERE source_id = ?", [source_id]
    ).fetchone()
    if not existing:
        con.execute(
            "INSERT INTO sources(source_id, platform, native_handle, display_name, "
            "topical_cluster, is_primary, audience_size, discovery_path, "
            "ingest_config, freshness_target_h, status, tweet_role) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            [source_id, "hf_papers", "daily", "Hugging Face Daily Papers (curated)",
             "ai_ml", True, -1,
             json.dumps({"strategy": "hf_daily_papers"}),
             json.dumps({}), 6, "active", "mainstream"],
        )
    return source_id


def _build_item(paper_entry: dict, source_id: str) -> NormalizedItem | None:
    """Convert one HF Daily entry into a NormalizedItem."""
    paper = paper_entry.get("paper", paper_entry)
    arxiv_id = _extract_arxiv_id(paper)
    if not arxiv_id:
        return None

    organization = paper_entry.get("organization")
    lab, signal, raw_org = _detect_lab(paper, organization)

    # Pull up authors as flat list of names
    authors_obj = paper.get("authors", []) or []
    author_names = []
    for a in authors_obj:
        n = a.get("name") if isinstance(a, dict) else None
        if n:
            author_names.append(n)

    # published_at
    pub_str = paper_entry.get("publishedAt") or paper.get("publishedAt") or ""
    pub_dt = None
    try:
        pub_dt = datetime.fromisoformat(pub_str.replace("Z", "+00:00"))
    except Exception:
        pass

    # Body: abstract + AI summary + author/org metadata + repo
    body_parts = []
    if author_names:
        body_parts.append("Authors: " + ", ".join(author_names[:8]) +
                           (f" (+{len(author_names)-8})" if len(author_names) > 8 else ""))
    if lab:
        body_parts.append(f"Institution: {lab}  (signal: {signal}, raw: {raw_org})")
    summary = paper.get("summary") or paper.get("abstract") or ""
    if summary:
        body_parts.append(summary[:5000])
    ai_summary = paper.get("ai_summary")
    if ai_summary:
        body_parts.append(f"\n[AI summary] {ai_summary[:1000]}")
    repo = paper.get("githubRepo") or ""
    if repo:
        body_parts.append(f"\nGitHub: {repo}")
    body = "\n\n".join(body_parts)[:30000]

    title = paper.get("title") or paper.get("name") or arxiv_id
    url = f"https://arxiv.org/abs/{arxiv_id}"

    metrics = {
        "hf_upvotes": paper.get("upvotes", 0),
        "hf_n_comments": paper_entry.get("numComments", 0),
        "hf_organization": raw_org if signal == "hf_org" else None,
        "github_repo": repo or None,
        "github_org": raw_org if signal == "github_org" else None,
        "github_stars": paper.get("githubStars"),
        "lab_match": lab,
        "lab_signal": signal,
        "is_daily_curated": True,
        "ai_keywords": paper.get("ai_keywords") or [],
    }

    return NormalizedItem(
        item_id=NormalizedItem.make_id(source_id, arxiv_id),
        source_id=source_id,
        native_id=arxiv_id,
        item_type=ItemType.PAPER,
        title=title,
        body=body,
        url=url,
        published_at=pub_dt,
        metrics=metrics,
        provenance={
            "adapter": "hf_daily_papers",
            "all_authors": author_names,
            "fetched_at": datetime.now(timezone.utc).isoformat(),
        },
    )


async def run_async(days_back: int, concurrency: int = 4) -> dict:
    """Pull today + last N days of HF Daily Papers."""
    today = datetime.now(timezone.utc).date()
    dates = [None]  # None = today's default
    for i in range(1, days_back + 1):
        d = today - timedelta(days=i)
        dates.append(d.strftime("%Y-%m-%d"))

    sem = asyncio.Semaphore(concurrency)
    all_entries: list[dict] = []
    async with httpx.AsyncClient(timeout=30) as client:
        async def one(date):
            async with sem:
                entries = await fetch_daily(client, date)
            label = date if date else "today"
            print(f"  {label}: {len(entries)} papers")
            return entries
        chunks = await asyncio.gather(*[one(d) for d in dates])

    for ch in chunks:
        all_entries.extend(ch)

    # Dedup by arxiv_id (a paper might appear on multiple dates)
    by_id: dict[str, dict] = {}
    for e in all_entries:
        aid = _extract_arxiv_id(e.get("paper", e))
        if aid and aid not in by_id:
            by_id[aid] = e
    print(f"  unique papers: {len(by_id)}")

    return {"entries": list(by_id.values())}


def persist(entries: list[dict]) -> dict:
    items_to_persist: list[NormalizedItem] = []
    lab_counts: dict[str, int] = {}
    n_no_lab = 0
    with storage.connect() as con:
        source_id = _ensure_source(con)
    for e in entries:
        item = _build_item(e, source_id="hf:papers_daily")
        if not item:
            continue
        items_to_persist.append(item)
        lab = item.metrics.get("lab_match")
        if lab:
            lab_counts[lab] = lab_counts.get(lab, 0) + 1
        else:
            n_no_lab += 1

    if not items_to_persist:
        return {"persisted": 0, "lab_counts": {}, "n_no_lab": 0}

    from ..ingest import _persist_items
    persisted = 0
    with storage.connect() as con:
        persisted = _persist_items(con, items_to_persist, "hf:papers_daily")
        con.commit()

    return {"persisted": persisted, "lab_counts": lab_counts, "n_no_lab": n_no_lab,
            "total_attempted": len(items_to_persist)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days-back", type=int, default=0,
                    help="How many days of history to backfill (0 = today only)")
    ap.add_argument("--concurrency", type=int, default=4)
    args = ap.parse_args()

    print(f"Fetching HF Daily Papers (today + last {args.days_back} days)…")
    out = asyncio.run(run_async(days_back=args.days_back, concurrency=args.concurrency))

    result = persist(out["entries"])
    print()
    print(f"Persisted {result['persisted']} of {result.get('total_attempted', 0)} papers")
    print()
    print(f"Top-lab matches: {sum(result['lab_counts'].values())}")
    for lab, n in sorted(result["lab_counts"].items(), key=lambda x: -x[1])[:25]:
        print(f"  {lab:<35} {n}")
    print(f"  No lab match (just curated):       {result['n_no_lab']}")


if __name__ == "__main__":
    main()
