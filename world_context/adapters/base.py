"""
Adapter base class + the normalized item shape every adapter emits.

The contract: `Adapter.fetch(source, since_ts) -> FetchResult`. The result contains:
  - items: list of NormalizedItem (will be persisted by storage layer)
  - depth_check: DepthCheck (was this fetch thorough enough? if not, the orchestrator
    will retry with different paging/depth, or open an issue)
  - cost_call_ids: list of Apify cost_ledger call_ids if any were made

We do NOT silently swallow shallow fetches — depth_check.passed=False is loud.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any


class ItemType(str, Enum):
    POST = "post"
    COMMENT = "comment"
    ARTICLE = "article"
    PAPER = "paper"
    MARKET = "market"
    MARKET_EVENT = "market_event"
    VIDEO = "video"
    EPISODE_NOTE = "episode_note"


@dataclass
class NormalizedItem:
    item_id: str                  # stable hash of (source_id, native_id)
    source_id: str
    native_id: str
    item_type: ItemType
    parent_item_id: str | None = None
    author_handle: str | None = None
    author_id: str | None = None
    title: str | None = None
    body: str = ""
    url: str = ""
    published_at: datetime | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    links_out: list[str] = field(default_factory=list)
    provenance: dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def make_id(source_id: str, native_id: str) -> str:
        return hashlib.sha1(f"{source_id}::{native_id}".encode()).hexdigest()

    def to_db_row(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "source_id": self.source_id,
            "native_id": self.native_id,
            "parent_item_id": self.parent_item_id,
            "item_type": self.item_type.value if isinstance(self.item_type, ItemType) else self.item_type,
            "author_handle": self.author_handle,
            "author_id": self.author_id,
            "title": self.title,
            "body": self.body,
            "url": self.url,
            "published_at": self.published_at,
            "metrics": json.dumps(self.metrics),
            "links_out": json.dumps(self.links_out),
            "topic_tags": None,        # filled by clustering pass later
            "embedding": None,         # filled by embedding pass later
            "provenance": json.dumps(self.provenance),
        }


@dataclass
class DepthCheck:
    """Was this fetch thorough enough?

    `passed` is False when we believe the source has substantially more content than
    we captured (e.g. we got 5 comments on a post that should have ~80, or only the
    top-3 of a busy subreddit's daily flow).
    """
    passed: bool
    reason: str
    expected_min: int | None = None
    actual: int | None = None
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "reason": self.reason,
            "expected_min": self.expected_min,
            "actual": self.actual,
            **self.detail,
        }


@dataclass
class FetchResult:
    items: list[NormalizedItem]
    depth_check: DepthCheck
    cost_call_ids: list[str] = field(default_factory=list)
    error: str | None = None


class Adapter:
    """Abstract base. Subclasses implement `fetch(source, since_ts)`."""

    platform: str = ""

    def fetch(self, source: dict, since_ts: datetime | None = None, *, depth_target: int | None = None) -> FetchResult:
        raise NotImplementedError


def route_for_platform(platform: str) -> type[Adapter] | None:
    """Resolve the adapter class for a given platform string. Late-imported to avoid
    circular dependencies between adapters."""
    if platform == "reddit":
        from .reddit import RedditAdapter
        return RedditAdapter
    if platform == "twitter":
        from .twitter import TwitterAdapter
        return TwitterAdapter
    if platform == "hn":
        from .hn import HackerNewsAdapter
        return HackerNewsAdapter
    if platform == "arxiv":
        from .arxiv import ArxivAdapter
        return ArxivAdapter
    if platform == "substack":
        from .substack import SubstackAdapter
        return SubstackAdapter
    if platform == "rss":
        from .rss import RSSAdapter
        return RSSAdapter
    if platform == "polymarket":
        from .prediction_markets import PolymarketAdapter
        return PolymarketAdapter
    if platform == "manifold":
        from .prediction_markets import ManifoldAdapter
        return ManifoldAdapter
    if platform == "kalshi":
        from .prediction_markets import KalshiAdapter
        return KalshiAdapter
    if platform == "github":
        from .github import GitHubAdapter
        return GitHubAdapter
    if platform == "stackexchange":
        from .stackexchange import StackExchangeAdapter
        return StackExchangeAdapter
    if platform == "bluesky":
        from .bluesky import BlueskyAdapter
        return BlueskyAdapter
    if platform == "mastodon":
        from .mastodon import MastodonAdapter
        return MastodonAdapter
    if platform == "podcast":
        from .podcast import PodcastAdapter
        return PodcastAdapter
    if platform in ("youtube", "tiktok", "instagram", "threads"):
        from .apify_generic import ApifyDatasetAdapter
        return ApifyDatasetAdapter
    return None
