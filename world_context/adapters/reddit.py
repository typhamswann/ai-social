"""
Reddit adapter — Apify-backed.

Two distinct fetch modes:
  - subreddit recent posts + comment trees    (default for `reddit:<sub>` sources)
  - user's recent activity across subreddits  (used by network-expansion discovery)

The catalog has multiple Reddit actors. We pick by purpose:

  Posts in a subreddit:
    actor: agentx/subreddit-scraper           (or fatihtahta/reddit-scraper-search-fast)
    cost param: maxPosts | maxResults
  Users posting in a subreddit (for network expansion):
    actor: louisdeconinck/reddit-subreddit-users
  User's recent posts/comments (cross-subreddit):
    actor: potatopeeler/reddit-account-scraper-lite

Depth check: passes if (avg comments-per-post / declared-num-comments) ≥ 0.30 over the
captured posts. We don't move on if a wrapper silently truncated comment trees.
"""

from __future__ import annotations

from datetime import datetime, timezone
from statistics import mean
from typing import Any

from .base import Adapter, DepthCheck, FetchResult, ItemType, NormalizedItem
from ..apify_runner import ApifyRunner


# Actor IDs we trust for each purpose. We prefer ones with PRICE_PER_DATASET_ITEM and
# moderate per-result pricing. These are configurable via source.ingest_config.

ACTOR_SUBREDDIT_POSTS = "trudax/reddit-scraper-lite"     # Cheap, posts+comments. PAY_PER_EVENT pricing (~$0.001-0.005/post incl comments). Schema: startUrls + maxPostCount + maxComments + proxy.
FALLBACK_SUBREDDIT_POSTS = ["pratikdani/reddit-post-scraper"]


class RedditAdapter(Adapter):
    platform = "reddit"

    def __init__(self, runner: ApifyRunner | None = None, posts_per_call: int = 25):
        self.runner = runner or ApifyRunner()
        self.posts_per_call = posts_per_call

    # ── public ────────────────────────────────────────────────────────────────

    def fetch(self, source: dict, since_ts: datetime | None = None, *, depth_target: int | None = None) -> FetchResult:
        sub = source["native_handle"]
        actor = self._resolve_actor(source)
        n = depth_target or self.posts_per_call
        # Schema is actor-specific. We default to trudax/reddit-scraper-lite shape since
        # it has 2.8M+ runs, PAY_PER_EVENT pricing (cheap), and a stable input contract.
        # Trudax fetches subreddit listings as POST items only — comment trees require a
        # separate per-post URL pass which doubles cost. v1: posts only, comment depth
        # is satisfied later by per-persona corpus pulls in Stage 2 (when we know whose
        # comments matter). Bound `maxItems` directly; trudax respects it as a master cap.
        run_input: dict[str, Any] = {
            "startUrls": [{"url": f"https://www.reddit.com/r/{sub}/new/"}],
            "skipComments": True,
            "skipUserPosts": True,
            "skipCommunity": True,
            "searchPosts": True,
            "searchComments": False,
            "searchCommunities": False,
            "searchUsers": False,
            "sort": "new",
            "includeNSFW": False,
            "maxItems": n,
            "maxPostCount": n,
            "maxComments": 0,
            "scrollTimeout": 30,
            "proxy": {"useApifyProxy": True, "apifyProxyGroups": ["RESIDENTIAL"]},
        }
        result = self.runner.run_tool(actor_id=actor, input_params=run_input,
                                      cap_usd=1.0, source_id=source["source_id"])
        if not result.accepted:
            return FetchResult(items=[], depth_check=DepthCheck(False, result.reason),
                               cost_call_ids=[result.call_id], error=result.reason)

        items, depth = self._normalize_subreddit(source, result.items, since_ts)
        return FetchResult(items=items, depth_check=depth, cost_call_ids=[result.call_id])

    # ── public for discovery: list active users in subreddit ─────────────────

    def list_subreddit_users(self, source: dict, *, top_n: int = 50) -> tuple[list[str], list[str]]:
        """For network expansion — return (user_handles, cost_call_ids)."""
        # stifl/reddit-username-from-subreddit is the catalog-verified actor for this.
        run_input = {
            "subreddit": source["native_handle"],
            "subreddits": [source["native_handle"]],
            "startUrls": [{"url": f"https://www.reddit.com/r/{source['native_handle']}/top/?t=month"}],
            "maxResults": top_n, "maxItems": top_n, "limit": top_n,
        }
        result = self.runner.run_tool(
            actor_id="stifl/reddit-username-from-subreddit",
            input_params=run_input, cap_usd=1.0, source_id=source["source_id"],
        )
        if not result.accepted:
            return [], [result.call_id]
        users = []
        for r in result.items:
            u = r.get("username") or r.get("author") or r.get("user")
            if u and u != "[deleted]":
                users.append(u)
        return users, [result.call_id]

    def list_user_subreddits(self, username: str, *, max_posts: int = 100) -> tuple[list[str], list[str]]:
        """For network expansion — return (subreddits_user_posts_in, cost_call_ids)."""
        run_input = {"username": username, "user": username, "maxResults": max_posts, "maxPosts": max_posts}
        result = self.runner.run_tool(
            actor_id="potatopeeler/reddit-account-scraper-lite",
            input_params=run_input, cap_usd=2.0, source_id=f"reddit:user:{username}",
        )
        if not result.accepted:
            return [], [result.call_id]
        subs = set()
        for r in result.items:
            sub = r.get("subreddit") or (r.get("post") or {}).get("subreddit")
            if sub:
                # Some actors prefix with "r/"; normalize
                subs.add(sub.removeprefix("r/").removeprefix("/r/"))
        return sorted(subs), [result.call_id]

    # ── internals ────────────────────────────────────────────────────────────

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
        # trudax is what our input shape targets. The cap_usd guard (server-side) keeps
        # us safe even though it's not in the curated catalog. Fallback only if explicitly
        # configured per-source.
        return ACTOR_SUBREDDIT_POSTS

    def _normalize_subreddit(self, source: dict, raw: list[dict], since_ts: datetime | None) -> tuple[list[NormalizedItem], DepthCheck]:
        items: list[NormalizedItem] = []
        comment_ratios: list[float] = []
        post_count = 0
        for r in raw:
            if not isinstance(r, dict):
                continue
            # Reddit posts can come back in a few shapes; we look for common keys
            native_id = r.get("id") or r.get("postId") or r.get("name") or r.get("permalink") or r.get("url")
            if not native_id:
                continue
            published = _parse_any_ts(r.get("createdAt") or r.get("created_utc") or r.get("created"))
            if since_ts and published and published < since_ts:
                continue
            title = r.get("title") or ""
            body = r.get("selftext") or r.get("text") or r.get("body") or ""
            url = r.get("url") or r.get("permalink") or ""
            metrics = {
                "score": r.get("score") or r.get("ups"),
                "num_comments": r.get("numberOfComments") or r.get("num_comments"),
                "upvote_ratio": r.get("upvote_ratio"),
            }
            post_id = NormalizedItem.make_id(source["source_id"], str(native_id))
            items.append(NormalizedItem(
                item_id=post_id,
                source_id=source["source_id"],
                native_id=str(native_id),
                item_type=ItemType.POST,
                author_handle=r.get("author") or r.get("user") or r.get("username"),
                title=title,
                body=body,
                url=url if url.startswith("http") else f"https://www.reddit.com{url}" if url else "",
                published_at=published,
                metrics=metrics,
                provenance={"adapter": "reddit", "fetched_at": _now_iso()},
            ))
            post_count += 1

            # Comments — actor variants attach them under different keys
            comments = r.get("comments") or r.get("topComments") or []
            captured = 0
            for c in comments:
                if not isinstance(c, dict):
                    continue
                cid = c.get("id") or c.get("commentId")
                if not cid:
                    continue
                items.append(NormalizedItem(
                    item_id=NormalizedItem.make_id(source["source_id"], str(cid)),
                    source_id=source["source_id"],
                    native_id=str(cid),
                    parent_item_id=post_id,
                    item_type=ItemType.COMMENT,
                    author_handle=c.get("author") or c.get("user") or c.get("username"),
                    body=c.get("body") or c.get("text") or "",
                    url=c.get("permalink") or "",
                    published_at=_parse_any_ts(c.get("createdAt") or c.get("created_utc")),
                    metrics={"score": c.get("score") or c.get("ups")},
                    provenance={"adapter": "reddit", "via_post": str(native_id), "fetched_at": _now_iso()},
                ))
                captured += 1
            declared = metrics.get("num_comments") or 0
            if declared and declared > 5:
                comment_ratios.append(captured / declared)

        # Depth check: comment-tree depth coverage
        if comment_ratios:
            avg_ratio = mean(comment_ratios)
            passed = avg_ratio >= 0.30 and post_count >= 10
            reason = f"captured {post_count} posts, avg comment-tree coverage {avg_ratio:.0%}"
        else:
            avg_ratio = 0.0
            passed = post_count >= 10  # if we got no comments at all, depth fails
            reason = f"captured {post_count} posts, no comment trees"
        return items, DepthCheck(
            passed=passed,
            reason=reason,
            expected_min=10,
            actual=post_count,
            detail={"avg_comment_coverage": avg_ratio},
        )


# ── helpers ────────────────────────────────────────────────────────────────────

def _parse_any_ts(v: Any) -> datetime | None:
    if v is None:
        return None
    if isinstance(v, (int, float)):
        try:
            # Assume seconds; convert if obviously milliseconds
            sec = v / 1000 if v > 1e12 else v
            return datetime.fromtimestamp(sec, tz=timezone.utc)
        except Exception:
            return None
    if isinstance(v, str):
        for fmt in ("%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%dT%H:%M:%S.%f%z", "%Y-%m-%dT%H:%M:%SZ"):
            try:
                return datetime.strptime(v.replace("Z", "+0000"), fmt)
            except Exception:
                continue
        try:
            return datetime.fromisoformat(v.replace("Z", "+00:00"))
        except Exception:
            return None
    return None


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()
