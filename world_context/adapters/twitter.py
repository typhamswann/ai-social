"""
Twitter / X adapter — Apify-backed.

Three modes:
  - account timeline (`twitter:<handle>`)            → recent posts + replies
  - list timeline (`twitter:list:<list_id>`)         → power-list aggregation
  - user followers/following (for network expansion)

Timeline default: xquik/x-tweet-scraper at $0.00015/tweet (SILVER tier) — half the
price of danek and consistently returns the requested count. xquik is a search-based
actor: we feed it `twitterContent: "from:HANDLE -filter:replies"` to get OPs + quote-
tweets. Native retweets are NOT recoverable via this actor (search-mode limitation);
that's an explicit accepted tradeoff for the cost win. Override via
`ingest_config.actor_id` if you need RT coverage for a specific source.

Following:       powerai/twitter-following-scraper (verified in catalog)

Depth check: passes if ≥ 25 tweets returned for an active handle.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from .base import Adapter, DepthCheck, FetchResult, ItemType, NormalizedItem
from ..apify_runner import ApifyRunner, get_tool_for_actor


# Order = cost-rank for our SILVER Apify tier, validated May 2026 against 20 diverse
# handles. xquik wins on price ($0.15/1K) AND yield (50/50 requested every time).
# danek is kept as fallback for its strength: it's the only one that returns native
# retweets reliably.
PREFERRED_TIMELINE_ACTORS = [
    "xquik/x-tweet-scraper",                                                  # $0.15/1K, search-based
    "danek/twitter-timeline-ppr",                                             # $0.30/1K, real timeline endpoint
    "apidojo/twitter-user-scraper",                                           # fallback, $0.40/1K
]


def _build_run_input(actor: str, handle: str, n: int) -> dict:
    """Each actor accepts a different "give me @USER's recent posts" shape. Build the
    correct one based on the chosen actor — sending a superset of fields no longer
    works because xquik refuses bare `username` (it requires search-query syntax)."""
    if actor.startswith("xquik/"):
        # Advanced-search syntax. -filter:replies strips replies to match the OPs-mostly
        # composition we historically got from danek's timeline endpoint.
        return {
            "twitterContent": f"from:{handle} -filter:replies",
            "maxItems": n,
            "queryType": "Latest",
        }
    if actor.startswith("danek/"):
        return {"username": handle, "max_posts": n}
    if actor.startswith("apidojo/"):
        return {"twitterHandles": [handle], "maxItems": n}
    # Generic superset for unknown actors; harmless to send extras, but no guarantees.
    return {
        "username": handle, "max_posts": n, "twitterHandles": [handle],
        "maxItems": n, "maxResults": n,
    }


class TwitterAdapter(Adapter):
    platform = "twitter"

    def __init__(self, runner: ApifyRunner | None = None, tweets_per_call: int = 500):
        self.runner = runner or ApifyRunner()
        self.tweets_per_call = tweets_per_call

    def fetch(self, source: dict, since_ts: datetime | None = None, *, depth_target: int | None = None) -> FetchResult:
        handle = source["native_handle"]
        actor = self._resolve_actor(source)
        n = depth_target or self.tweets_per_call
        run_input = _build_run_input(actor, handle, n)
        result = self.runner.run_tool(actor_id=actor, input_params=run_input,
                                      cap_usd=2.0, source_id=source["source_id"])
        if not result.accepted:
            return FetchResult(items=[], depth_check=DepthCheck(False, result.reason),
                               cost_call_ids=[result.call_id], error=result.reason)

        items = self._normalize(source, result.items, since_ts)
        passed = len(items) >= 25
        return FetchResult(
            items=items,
            depth_check=DepthCheck(
                passed=passed,
                reason=f"captured {len(items)} tweets for @{handle}",
                expected_min=25,
                actual=len(items),
            ),
            cost_call_ids=[result.call_id],
        )

    # ── Discovery helpers ─────────────────────────────────────────────────────

    def list_following(self, source: dict, *, max_n: int = 100) -> tuple[list[str], list[str]]:
        # powerai requires maxResults >= 60. Caller's max_n is treated as a soft minimum.
        eff_n = max(60, max_n)
        result = self.runner.run_tool(
            actor_id="powerai/twitter-following-scraper",
            input_params={"screenname": source["native_handle"], "maxResults": eff_n},
            cap_usd=1.0, source_id=source["source_id"],
        )
        if not result.accepted:
            return [], [result.call_id]
        out: list[str] = []
        for r in result.items:
            u = r.get("username") or r.get("screen_name") or r.get("handle")
            if u:
                out.append(u.lstrip("@"))
        return out, [result.call_id]

    # ── Internals ────────────────────────────────────────────────────────────

    def _resolve_actor(self, source: dict) -> str:
        cfg = source.get("ingest_config") or {}
        if isinstance(cfg, str):
            import json as _json
            try:
                cfg = _json.loads(cfg)
            except Exception:
                cfg = {}
        if cfg.get("actor_id"):
            return cfg["actor_id"]
        for cand in PREFERRED_TIMELINE_ACTORS:
            if get_tool_for_actor(cand):
                return cand
        return PREFERRED_TIMELINE_ACTORS[0]

    def _normalize(self, source: dict, raw: list[dict], since_ts: datetime | None) -> list[NormalizedItem]:
        items: list[NormalizedItem] = []
        for r in raw:
            if not isinstance(r, dict):
                continue
            # Field names vary per actor: danek uses tweet_id/created_at/text/author.screen_name;
            # apidojo/kaitoeasyapi use id/createdAt/fullText/author.userName. Cover both.
            native_id = r.get("tweet_id") or r.get("id") or r.get("tweetId") or r.get("id_str") or r.get("conversationId")
            if not native_id:
                continue
            published = _parse_any_ts(r.get("created_at") or r.get("createdAt"))
            if since_ts and published and published < since_ts:
                continue
            text = r.get("text") or r.get("fullText") or r.get("content") or ""
            url = r.get("url") or r.get("twitterUrl") or r.get("permalink") or ""
            urls_in = []
            if isinstance(r.get("entities"), dict):
                for u in (r["entities"].get("urls") or []):
                    if isinstance(u, dict):
                        urls_in.append(u.get("expanded_url") or u.get("url"))
            author_obj = r.get("author") if isinstance(r.get("author"), dict) else {}
            author_handle = (
                author_obj.get("screen_name")            # danek
                or author_obj.get("userName")            # apidojo
                or author_obj.get("username")            # kaitoeasyapi
                or r.get("username")
                or r.get("user_screen_name")
                or r.get("screenname")
            )
            metrics = {
                "favoriteCount": r.get("favorites") or r.get("favoriteCount") or r.get("likeCount"),
                "retweetCount": r.get("retweets") or r.get("retweetCount"),
                "replyCount": r.get("replies") or r.get("replyCount"),
                "viewCount": r.get("views") or r.get("viewCount"),
                "quoteCount": r.get("quotes"),
                "bookmarkCount": r.get("bookmarks"),
                # xquik returns isReply as a direct boolean; danek-shape actors only
                # populate inReplyToUserId etc. when the tweet is a reply.
                "isReply": bool(
                    r.get("isReply")
                    or r.get("inReplyToUserId")
                    or r.get("inReplyTo")
                    or r.get("in_reply_to_user_id")
                ),
                "isRetweet": bool(r.get("retweeted") or r.get("isRetweet")),
                "isQuote": bool(r.get("isQuoteStatus") or r.get("quoted_tweet") or r.get("quoted")),
                "lang": r.get("lang"),
                "followers_count": author_obj.get("followers_count"),
            }
            media = _extract_media(r)
            if media:
                metrics["media_attachments"] = media
            items.append(NormalizedItem(
                item_id=NormalizedItem.make_id(source["source_id"], str(native_id)),
                source_id=source["source_id"],
                native_id=str(native_id),
                item_type=ItemType.POST,
                parent_item_id=str(
                    r.get("inReplyToTweetId")
                    or r.get("inReplyToStatusId")
                    or r.get("inReplyToId")
                    or ""
                ) or None,
                author_handle=author_handle,
                body=text,
                url=url or (f"https://twitter.com/{author_handle}/status/{native_id}" if author_handle else ""),
                published_at=published,
                metrics=metrics,
                links_out=[u for u in urls_in if u],
                provenance={"adapter": "twitter", "fetched_at": _now_iso()},
            ))
        return items


def _extract_media(r: dict) -> list[dict]:
    """Pull photos/videos/gifs from a raw Apify tweet payload into a normalized
    list. Each entry is `{kind: photo|video|animated_gif, url, poster?, alt?}`.

    Different Apify Twitter actors return media in incompatible shapes:
      - apidojo / kaitoeasyapi:  `extended_entities.media: [{type:..., ...}]`
        (X's native shape — list of dicts with `type` field)
      - danek/twitter-timeline-ppr (the cheapest, default in our config):
        `media: {photo: [...], video: [...], animated_gif: [...]}`
        (dict keyed by media type)

    For retweets the media lives on `retweeted_tweet`; for quote-tweets, on
    `quoted_tweet` or `quoted` (danek). We walk all three envelopes.
    """
    out: list[dict] = []
    seen: set[str] = set()

    def _take(items: list, default_kind: str | None = None) -> None:
        """Append normalized entries from a list of media-record dicts.
        `default_kind` overrides per-record `type` (used when the dict-shape
        already groups by kind)."""
        for m in items or []:
            if not isinstance(m, dict):
                continue
            kind = default_kind or m.get("type") or m.get("media_type") or "photo"
            chosen_kind = (
                "animated_gif" if kind == "animated_gif"
                else "video" if kind == "video"
                else "photo"
            )
            poster = (m.get("media_url_https") or m.get("media_url")
                      or m.get("thumbnail_url"))
            if chosen_kind == "photo":
                url = poster
                if url and url not in seen:
                    seen.add(url)
                    out.append({"kind": "photo", "url": url})
                continue
            # Video / animated_gif — pick the highest-bitrate mp4 variant
            variants = []
            vinfo = m.get("video_info") or {}
            if isinstance(vinfo, dict):
                variants = vinfo.get("variants") or []
            if not variants:
                v = m.get("variants")
                if isinstance(v, list):
                    variants = v
            chosen_url = None
            best_bitrate = -1
            for v in variants:
                if not isinstance(v, dict):
                    continue
                ct = v.get("content_type") or v.get("type") or ""
                if "mp4" not in ct:
                    continue
                br = v.get("bitrate") or 0
                try:
                    br_int = int(br)
                except (TypeError, ValueError):
                    br_int = 0
                u = v.get("url") or v.get("src")
                if u and br_int > best_bitrate:
                    chosen_url = u
                    best_bitrate = br_int
            if not chosen_url:
                flat = m.get("video_url") or m.get("mp4_url")
                if isinstance(flat, str) and flat.endswith(".mp4"):
                    chosen_url = flat
            if not chosen_url or chosen_url in seen:
                continue
            seen.add(chosen_url)
            entry = {"kind": chosen_kind, "url": chosen_url}
            if poster:
                entry["poster"] = poster
            out.append(entry)

    # Walk outer tweet → retweet → quoted-tweet envelopes (danek uses
    # `quoted`, X-native uses `quoted_tweet`).
    for src in (r, r.get("retweeted_tweet") or {},
                r.get("quoted_tweet") or {}, r.get("quoted") or {}):
        if not isinstance(src, dict):
            continue
        for key_a in ("extended_entities", "entities"):
            inner = src.get(key_a) or {}
            if isinstance(inner, dict):
                lst = inner.get("media")
                if isinstance(lst, list) and lst:
                    _take(lst)
        top = src.get("media")
        if isinstance(top, list) and top and isinstance(top[0], dict):
            # apidojo / kaitoeasyapi flat list
            _take(top)
        elif isinstance(top, dict):
            # danek dict-by-kind shape
            for kind in ("photo", "video", "animated_gif"):
                lst = top.get(kind)
                if isinstance(lst, list) and lst:
                    _take(lst, default_kind=kind)
        if out:
            return out  # prefer the outermost envelope that has media

    return out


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
            try:
                return datetime.strptime(v, "%a %b %d %H:%M:%S %z %Y")  # Twitter native format
            except Exception:
                return None
    return None


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()
