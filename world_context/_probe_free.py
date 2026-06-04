"""
Probe each free adapter against real APIs with small fetches.

Goal: catch live-API bugs that the synthetic smoketest missed (wrong endpoints, schema
drift, normalization failures, link-extraction edge cases) BEFORE we run a full ingest.

Cost: $0 — every adapter probed here uses a free API.

Run: `python -m world_context._probe_free`
"""

from __future__ import annotations

import json
import sys
import traceback
from datetime import datetime, timezone

from . import config, storage
from .adapters.arxiv import ArxivAdapter
from .adapters.github import GitHubAdapter
from .adapters.hn import HackerNewsAdapter
from .adapters.prediction_markets import KalshiAdapter, ManifoldAdapter, PolymarketAdapter
from .adapters.rss import RSSAdapter
from .adapters.stackexchange import StackExchangeAdapter
from .adapters.substack import SubstackAdapter


PROBES: list[tuple[str, object, dict]] = [
    ("hn:show",                HackerNewsAdapter(comment_depth=10),
        {"source_id": "hn:show", "platform": "hn", "native_handle": "show"}),
    ("arxiv:cs.LG",            ArxivAdapter(max_results=20),
        {"source_id": "arxiv:cs.LG", "platform": "arxiv", "native_handle": "cs.LG"}),
    ("polymarket:_root_",      PolymarketAdapter(),
        {"source_id": "polymarket:_root_", "platform": "polymarket", "native_handle": "_root_"}),
    ("manifold:_root_",        ManifoldAdapter(),
        {"source_id": "manifold:_root_", "platform": "manifold", "native_handle": "_root_"}),
    ("kalshi:_root_",          KalshiAdapter(),
        {"source_id": "kalshi:_root_", "platform": "kalshi", "native_handle": "_root_"}),
    ("github:trending",        GitHubAdapter(),
        {"source_id": "github:trending", "platform": "github", "native_handle": "trending"}),
    ("stackexchange:stackoverflow", StackExchangeAdapter(),
        {"source_id": "stackexchange:stackoverflow", "platform": "stackexchange", "native_handle": "stackoverflow"}),
    ("rss:simonwillison",      RSSAdapter(),
        {"source_id": "rss:simonwillison", "platform": "rss",
         "native_handle": "https://simonwillison.net/atom/everything/"}),
    ("substack:interconnects", SubstackAdapter(),
        {"source_id": "substack:interconnects", "platform": "substack", "native_handle": "interconnects"}),
]


def main() -> None:
    config.load_env()
    print(f"Probing {len(PROBES)} free adapters\n")
    summary = []
    for name, adapter, source in PROBES:
        print(f"== {name}")
        t0 = datetime.now(timezone.utc)
        try:
            result = adapter.fetch(source)
            elapsed = (datetime.now(timezone.utc) - t0).total_seconds()
            n = len(result.items)
            with_links = sum(1 for it in result.items if it.links_out)
            sample_links = []
            for it in result.items[:5]:
                if it.links_out:
                    sample_links.extend(it.links_out[:3])
            print(f"   items={n}  passed={result.depth_check.passed}  reason={result.depth_check.reason}  ({elapsed:.1f}s)")
            print(f"   items_with_links={with_links}  sample_links={sample_links[:5]}")
            if result.items:
                first = result.items[0]
                title = (first.title or "")[:80]
                body = (first.body or "")[:120].replace("\n", " ")
                print(f"   sample.title='{title}'")
                print(f"   sample.body='{body}...'")
                print(f"   sample.author={first.author_handle!r}  type={first.item_type}")
            summary.append((name, n, result.depth_check.passed, with_links))
        except Exception as e:
            print(f"   FAILED: {e!r}")
            traceback.print_exc()
            summary.append((name, 0, False, 0))
        print()

    # Summary
    print("=" * 60)
    print(f"{'source':32s} {'items':>6s} {'depth':>6s} {'w/links':>8s}")
    print("-" * 60)
    ok = 0
    for name, n, passed, with_links in summary:
        flag = "OK" if passed else "WARN"
        if n == 0:
            flag = "FAIL"
        else:
            ok += 1
        print(f"{name:32s} {n:>6d} {flag:>6s} {with_links:>8d}")
    print("-" * 60)
    print(f"{ok}/{len(summary)} adapters returned items.")


if __name__ == "__main__":
    main()
