"""
Per-source-class ingestion adapters. Every adapter implements the common interface in
`base.Adapter`: given a source record + a since-timestamp, return a list of normalized
items plus a depth-check result.

The available adapters are routed by `platform`:

    reddit       → adapters.reddit.RedditAdapter      (uses ApifyRunner)
    twitter      → adapters.twitter.TwitterAdapter    (uses ApifyRunner)
    hn           → adapters.hn.HackerNewsAdapter      (free, Algolia + Firebase)
    substack     → adapters.substack.SubstackAdapter  (RSS + Firecrawl fallback)
    arxiv        → adapters.arxiv.ArxivAdapter        (free, export.arxiv.org)
    polymarket   → adapters.prediction_markets.PolymarketAdapter (free)
    manifold     → adapters.prediction_markets.ManifoldAdapter (free)
    kalshi       → adapters.prediction_markets.KalshiAdapter (free)
    github       → adapters.github.GitHubAdapter      (free)
    stackexchange→ adapters.stackexchange.StackExchangeAdapter (free)
    rss          → adapters.rss.RSSAdapter            (feedparser)

Apify-backed adapters for youtube/tiktok/instagram/threads/bluesky reuse
adapters.apify_generic.ApifyDatasetAdapter with per-platform configurations.
"""

from .base import Adapter, DepthCheck, NormalizedItem, ItemType, route_for_platform

__all__ = ["Adapter", "DepthCheck", "NormalizedItem", "ItemType", "route_for_platform"]
