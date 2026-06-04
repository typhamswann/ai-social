"""
Generic Apify dataset adapter — used for source classes whose curated tools all return
similarly-shaped data (post-like records). Currently routes:

  youtube   → channel videos + top comments
  tiktok    → creator videos + caption/comments
  instagram → user posts + captions
  threads   → user threads
  bluesky   → user posts (also covered by Apify catalog)

Each platform has a default actor and a normalization rule. `source.ingest_config.actor_id`
overrides. We keep this generic to avoid 5 nearly-identical adapter files; the price is
that normalization is loose — that's fine for a v1 since the engagement signal we care
about most is "this post exists, was published at T, by handle H, with engagement E".
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from .base import Adapter, DepthCheck, FetchResult, ItemType, NormalizedItem
from ..apify_runner import ApifyRunner, get_tool_for_actor


DEFAULT_ACTORS: dict[str, list[str]] = {
    "youtube": ["streamers/youtube-scraper", "h7/youtube-channel-scraper"],
    "tiktok":  ["clockworks/tiktok-scraper", "clockworks/free-tiktok-scraper"],
    "instagram": ["apify/instagram-scraper"],
    "threads": ["apify/threads-scraper"],
    "bluesky": ["muhammetakkurtt/bluesky-post-scraper", "muhammetakkurtt/bluesky-profile-posts-scraper"],
}


class ApifyDatasetAdapter(Adapter):
    """Single class handling all of {youtube, tiktok, instagram, threads, bluesky}."""

    def __init__(self, runner: ApifyRunner | None = None, items_per_call: int = 30):
        self.runner = runner or ApifyRunner()
        self.items_per_call = items_per_call

    def fetch(self, source: dict, since_ts: datetime | None = None, *, depth_target: int | None = None) -> FetchResult:
        platform = source["platform"]
        handle = source["native_handle"]
        actor = self._resolve_actor(source, platform)
        if not actor:
            return FetchResult(items=[], depth_check=DepthCheck(False, f"no actor known for {platform}"))

        n = depth_target or self.items_per_call
        run_input: dict[str, Any] = self._build_input(platform, handle, n)
        result = self.runner.run_tool(actor_id=actor, input_params=run_input,
                                      cap_usd=2.0, source_id=source["source_id"])
        if not result.accepted:
            return FetchResult(items=[], depth_check=DepthCheck(False, result.reason),
                               cost_call_ids=[result.call_id], error=result.reason)

        items = self._normalize(source, result.items, since_ts)
        passed = len(items) >= 10
        return FetchResult(
            items=items,
            depth_check=DepthCheck(passed, f"{platform}:{handle} captured {len(items)} items",
                                   expected_min=10, actual=len(items)),
            cost_call_ids=[result.call_id],
        )

    def _resolve_actor(self, source: dict, platform: str) -> str | None:
        cfg = source.get("ingest_config") or {}
        if isinstance(cfg, str):
            import json as _json
            try:
                cfg = _json.loads(cfg)
            except Exception:
                cfg = {}
        if cfg.get("actor_id"):
            return cfg["actor_id"]
        for cand in DEFAULT_ACTORS.get(platform, []):
            if get_tool_for_actor(cand):
                return cand
        return DEFAULT_ACTORS.get(platform, [None])[0]

    def _build_input(self, platform: str, handle: str, n: int) -> dict[str, Any]:
        common = {"maxItems": n, "maxResults": n, "max": n}
        if platform == "youtube":
            return {**common, "startUrls": [{"url": f"https://www.youtube.com/@{handle}/videos"}],
                    "channelHandle": handle, "channelUsername": handle}
        if platform == "tiktok":
            return {**common, "profiles": [handle], "username": handle, "profile": handle}
        if platform == "instagram":
            return {**common, "username": handle, "directUrls": [f"https://www.instagram.com/{handle}/"]}
        if platform == "threads":
            return {**common, "username": handle}
        if platform == "bluesky":
            return {**common, "handle": handle, "actor": handle, "did": handle}
        return common

    def _normalize(self, source: dict, raw: list[dict], since_ts: datetime | None) -> list[NormalizedItem]:
        items: list[NormalizedItem] = []
        for r in raw:
            if not isinstance(r, dict):
                continue
            native_id = r.get("id") or r.get("videoId") or r.get("postId") or r.get("uri") or r.get("url")
            if not native_id:
                continue
            published = _parse_any_ts(r.get("publishedAt") or r.get("createdAt") or r.get("timestamp") or r.get("created_at"))
            if since_ts and published and published < since_ts:
                continue
            title = r.get("title") or ""
            body = r.get("description") or r.get("text") or r.get("caption") or ""
            url = r.get("url") or r.get("videoUrl") or ""
            metrics = {k: r.get(k) for k in ("viewCount", "likeCount", "commentCount", "shareCount", "playCount", "followerCount") if r.get(k) is not None}
            items.append(NormalizedItem(
                item_id=NormalizedItem.make_id(source["source_id"], str(native_id)),
                source_id=source["source_id"],
                native_id=str(native_id),
                item_type=ItemType.VIDEO if source["platform"] in ("youtube", "tiktok") else ItemType.POST,
                author_handle=r.get("authorUsername") or r.get("author") or r.get("username"),
                title=title,
                body=body,
                url=url,
                published_at=published,
                metrics=metrics,
                provenance={"adapter": "apify_generic", "platform": source["platform"], "fetched_at": _now_iso()},
            ))
        return items


def _parse_any_ts(v: Any) -> datetime | None:
    if v is None:
        return None
    if isinstance(v, (int, float)):
        try:
            sec = v / 1000 if v > 1e12 else v
            return datetime.fromtimestamp(sec, tz=timezone.utc)
        except Exception:
            return None
    if isinstance(v, str):
        try:
            return datetime.fromisoformat(v.replace("Z", "+00:00"))
        except Exception:
            return None
    return None


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()
