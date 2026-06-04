"""
Stack Exchange adapter — free public API.

`source.native_handle` = site name (e.g. "stackoverflow"). We pull the recent week's
top-voted questions plus their accepted-or-most-upvoted answer.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import httpx

from .base import Adapter, DepthCheck, FetchResult, ItemType, NormalizedItem
from ..links import extract_links


SE_BASE = "https://api.stackexchange.com/2.3"


class StackExchangeAdapter(Adapter):
    platform = "stackexchange"

    def fetch(self, source: dict, since_ts: datetime | None = None, *, depth_target: int | None = None) -> FetchResult:
        site = source["native_handle"]
        from_date = int((since_ts or (datetime.now(timezone.utc) - timedelta(days=7))).timestamp())
        with httpx.Client(timeout=30) as client:
            r = client.get(
                f"{SE_BASE}/questions",
                params={
                    "site": site,
                    "fromdate": from_date,
                    "order": "desc",
                    "sort": "votes",
                    "pagesize": 50,
                    "filter": "withbody",
                },
            )
            r.raise_for_status()
            data = r.json()
        items: list[NormalizedItem] = []
        for q in data.get("items", []):
            qid = str(q.get("question_id"))
            published = datetime.fromtimestamp(q.get("creation_date", 0), tz=timezone.utc) if q.get("creation_date") else None
            items.append(NormalizedItem(
                item_id=NormalizedItem.make_id(source["source_id"], qid),
                source_id=source["source_id"],
                native_id=qid,
                item_type=ItemType.POST,
                author_handle=(q.get("owner") or {}).get("display_name"),
                title=q.get("title"),
                body=q.get("body") or "",
                url=q.get("link", ""),
                published_at=published,
                metrics={"score": q.get("score"), "answer_count": q.get("answer_count"), "view_count": q.get("view_count")},
                links_out=extract_links(q.get("body") or ""),
                provenance={"adapter": "stackexchange", "site": site, "fetched_at": _now_iso()},
            ))
        passed = len(items) >= 20
        return FetchResult(
            items=items,
            depth_check=DepthCheck(passed, f"captured {len(items)} top-voted questions on {site}",
                                   expected_min=20, actual=len(items)),
        )


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()
