"""
GitHub adapter — uses the free GitHub REST API. No auth required for low rate limits;
honors GITHUB_TOKEN if present for higher limits.

For source `github:trending` we use GitHub's search API as a proxy for "trending":
  /search/repositories?q=created:>YYYY-MM-DD+stars:>100&sort=stars&order=desc
Each repo becomes an ITEM with title=repo full_name, body=description, metrics={stars,
forks, language}, plus the README as a separate ARTICLE if requested.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone

import httpx

from .base import Adapter, DepthCheck, FetchResult, ItemType, NormalizedItem


GH_BASE = "https://api.github.com"


class GitHubAdapter(Adapter):
    platform = "github"

    def __init__(self):
        self.token = os.environ.get("GITHUB_TOKEN", "")

    def fetch(self, source: dict, since_ts: datetime | None = None, *, depth_target: int | None = None) -> FetchResult:
        handle = source["native_handle"]
        if handle == "trending":
            return self._fetch_trending(source, since_ts)
        # Otherwise treat handle as "owner/repo"
        return self._fetch_repo(source, handle, since_ts)

    def _headers(self) -> dict[str, str]:
        h = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
        if self.token:
            h["Authorization"] = f"Bearer {self.token}"
        return h

    def _fetch_trending(self, source: dict, since_ts: datetime | None) -> FetchResult:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=14)).date().isoformat()
        params = {
            "q": f"created:>{cutoff} stars:>50",
            "sort": "stars",
            "order": "desc",
            "per_page": 50,
        }
        with httpx.Client(timeout=30) as client:
            r = client.get(f"{GH_BASE}/search/repositories", params=params, headers=self._headers())
            r.raise_for_status()
            data = r.json()
        items: list[NormalizedItem] = []
        for repo in data.get("items", []):
            full = repo.get("full_name")
            published = _parse(repo.get("created_at"))
            if since_ts and published and published < since_ts:
                continue
            items.append(NormalizedItem(
                item_id=NormalizedItem.make_id(source["source_id"], full),
                source_id=source["source_id"],
                native_id=full,
                item_type=ItemType.POST,
                author_handle=(repo.get("owner") or {}).get("login"),
                title=full,
                body=repo.get("description") or "",
                url=repo.get("html_url", ""),
                published_at=published,
                metrics={
                    "stars": repo.get("stargazers_count"),
                    "forks": repo.get("forks_count"),
                    "language": repo.get("language"),
                    "open_issues": repo.get("open_issues_count"),
                    "watchers": repo.get("watchers_count"),
                },
                provenance={"adapter": "github", "endpoint": "search/repositories", "fetched_at": _now_iso()},
            ))
        passed = len(items) >= 25
        return FetchResult(
            items=items,
            depth_check=DepthCheck(passed, f"captured {len(items)} trending repos", expected_min=25, actual=len(items)),
        )

    def _fetch_repo(self, source: dict, full_name: str, since_ts: datetime | None) -> FetchResult:
        with httpx.Client(timeout=30) as client:
            r = client.get(f"{GH_BASE}/repos/{full_name}", headers=self._headers())
            if r.status_code != 200:
                return FetchResult(items=[], depth_check=DepthCheck(False, f"github {r.status_code}"))
            repo = r.json()
        published = _parse(repo.get("updated_at"))
        item = NormalizedItem(
            item_id=NormalizedItem.make_id(source["source_id"], full_name),
            source_id=source["source_id"],
            native_id=full_name,
            item_type=ItemType.POST,
            author_handle=(repo.get("owner") or {}).get("login"),
            title=full_name,
            body=repo.get("description") or "",
            url=repo.get("html_url", ""),
            published_at=published,
            metrics={"stars": repo.get("stargazers_count"), "language": repo.get("language")},
            provenance={"adapter": "github", "endpoint": "repos", "fetched_at": _now_iso()},
        )
        return FetchResult(items=[item], depth_check=DepthCheck(True, "single repo fetched"))


def _parse(s: str | None) -> datetime | None:
    if not s:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except Exception:
        return None


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()
