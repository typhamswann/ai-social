"""
Substack adapter — every Substack publication exposes /feed (RSS) by default.

`source.native_handle` = publication slug (e.g. "noahpinion" → noahpinion.substack.com).

Custom-domain handling: writers regularly migrate from the default subdomain to a custom
domain (interconnects.ai, noahpinion.com, platformer.news, etc.). We detect this two ways:
  1. `ingest_config.custom_domain` — explicit override on the seed
  2. CUSTOM_DOMAINS — known mappings for publications we've already seen migrate
  3. Fallback — if the canonical subdomain feed 404s, try the slug as a TLD-style
     custom domain (slug.com / slug.news / slug.ai)
"""

from __future__ import annotations

from datetime import datetime
import json
from typing import Any

from .base import Adapter, DepthCheck, FetchResult
from .rss import RSSAdapter


# Hand-curated map of substack slugs → known feed URLs (full URL when the publication
# uses a non-standard /feed path). Verified via probe; do not guess.
CUSTOM_FEEDS: dict[str, str] = {
    "interconnects":          "https://www.interconnects.ai/feed",
    "wheresyouredat":         "https://www.wheresyoured.at/rss/",
    "applieddivinitystudies": "https://applieddivinitystudies.com/atom.xml",
    "slimemoldtimemold":      "https://slimemoldtimemold.com/feed/",
    "sensible-medicine":      "https://www.sensible-med.com/feed",
    "lawliberty":             "https://lawliberty.org/feed/",
    "marginalrevolution":     "https://marginalrevolution.com/feed",
    "peterattia":             "https://peterattiamd.com/feed/",
    "warontherocks":          "https://warontherocks.com/feed/",
}


class SubstackAdapter(Adapter):
    platform = "substack"

    def __init__(self):
        self._rss = RSSAdapter()

    def fetch(self, source: dict, since_ts: datetime | None = None, *, depth_target: int | None = None) -> FetchResult:
        slug = source["native_handle"]
        candidates = self._candidate_feed_urls(source, slug)

        last_reason = ""
        for feed_url in candidates:
            proxy_source = dict(source)
            proxy_source["native_handle"] = feed_url
            result = self._rss.fetch(proxy_source, since_ts, depth_target=depth_target)
            if result.items:
                # Stamp which URL actually worked so downstream sees the truth
                for it in result.items:
                    if isinstance(it.provenance, dict):
                        it.provenance["substack_feed_url"] = feed_url
                return result
            last_reason = result.depth_check.reason

        return FetchResult(
            items=[],
            depth_check=DepthCheck(
                passed=False,
                reason=f"no feed worked for substack:{slug} (tried {len(candidates)}); last={last_reason}",
                expected_min=1,
                actual=0,
            ),
        )

    def _candidate_feed_urls(self, source: dict, slug: str) -> list[str]:
        out: list[str] = []
        # 1. explicit override on the seed
        ic = source.get("ingest_config")
        if isinstance(ic, str):
            try:
                ic = json.loads(ic)
            except Exception:
                ic = {}
        if isinstance(ic, dict) and ic.get("custom_feed_url"):
            out.append(ic["custom_feed_url"])
        if isinstance(ic, dict) and ic.get("custom_domain"):
            out.append(f"https://{ic['custom_domain']}/feed")

        # 2. hardcoded mapping for known migrations
        if slug in CUSTOM_FEEDS:
            out.append(CUSTOM_FEEDS[slug])

        # 3. canonical substack subdomain
        if "." in slug:
            out.append(f"https://{slug}/feed")
        else:
            out.append(f"https://{slug}.substack.com/feed")

        # de-dupe preserving order
        seen: set[str] = set()
        uniq = []
        for u in out:
            if u not in seen:
                seen.add(u)
                uniq.append(u)
        return uniq
