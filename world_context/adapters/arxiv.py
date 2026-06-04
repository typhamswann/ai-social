"""
arXiv adapter — uses the free `export.arxiv.org/api/query` endpoint. No auth.

Each source has `native_handle` = arXiv category (e.g. cs.LG, q-bio, physics).
Recent papers in the category are pulled with abstract + metadata.

Depth check: passes if ≥ 30 papers captured for an active category.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from typing import Any

import httpx

from .base import Adapter, DepthCheck, FetchResult, ItemType, NormalizedItem


ARXIV_BASE = "https://export.arxiv.org/api/query"
NS = {"a": "http://www.w3.org/2005/Atom"}


class ArxivAdapter(Adapter):
    platform = "arxiv"

    def __init__(self, max_results: int = 100):
        self.max_results = max_results

    def fetch(self, source: dict, since_ts: datetime | None = None, *, depth_target: int | None = None) -> FetchResult:
        category = source["native_handle"]
        # arXiv groups (physics, q-fin, econ) need wildcard matching to span their
        # subcategories (physics.atm-clus, q-fin.CP, etc.). Specific categories
        # (cs.LG, astro-ph, cond-mat, q-bio) are leaves and match directly.
        wildcard_groups = {"physics", "q-fin", "econ", "math", "stat", "eess", "nlin"}
        cat_query = f"cat:{category}.*" if category in wildcard_groups else f"cat:{category}"
        params = {
            "search_query": cat_query,
            "start": 0,
            "max_results": self.max_results,
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        }
        with httpx.Client(timeout=30) as client:
            r = client.get(ARXIV_BASE, params=params)
            r.raise_for_status()
            xml = r.text

        items = self._parse(source, xml, since_ts)
        passed = len(items) >= 30
        return FetchResult(
            items=items,
            depth_check=DepthCheck(
                passed=passed,
                reason=f"captured {len(items)} arXiv papers in {category}",
                expected_min=30,
                actual=len(items),
            ),
        )

    def _parse(self, source: dict, xml: str, since_ts: datetime | None) -> list[NormalizedItem]:
        root = ET.fromstring(xml)
        out: list[NormalizedItem] = []
        for entry in root.findall("a:entry", NS):
            arxiv_id = (entry.findtext("a:id", default="", namespaces=NS) or "").rsplit("/", 1)[-1]
            published = _parse_iso(entry.findtext("a:published", default=None, namespaces=NS))
            if since_ts and published and published < since_ts:
                continue
            title = (entry.findtext("a:title", default="", namespaces=NS) or "").strip()
            summary = (entry.findtext("a:summary", default="", namespaces=NS) or "").strip()
            authors = [a.findtext("a:name", default="", namespaces=NS) for a in entry.findall("a:author", NS)]
            primary_author = authors[0] if authors else None
            url = ""
            for link in entry.findall("a:link", NS):
                if link.get("rel") == "alternate":
                    url = link.get("href") or ""
                    break

            out.append(NormalizedItem(
                item_id=NormalizedItem.make_id(source["source_id"], arxiv_id),
                source_id=source["source_id"],
                native_id=arxiv_id,
                item_type=ItemType.PAPER,
                author_handle=primary_author,
                title=title,
                body=summary,
                url=url,
                published_at=published,
                metrics={"author_count": len(authors)},
                provenance={"adapter": "arxiv", "all_authors": authors[:10], "fetched_at": _now_iso()},
            ))
        return out


def _parse_iso(s: str | None) -> datetime | None:
    if not s:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except Exception:
        return None


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()
