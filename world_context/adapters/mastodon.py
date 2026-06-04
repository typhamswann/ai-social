"""
Mastodon adapter — uses the free public REST API per instance.

  GET https://<instance>/api/v1/accounts/lookup?acct=<handle>
  GET https://<instance>/api/v1/accounts/<id>/statuses?limit=40

`source.native_handle` = "<handle>@<instance>" (e.g. "Gargron@mastodon.social"). The
adapter splits to determine which instance to query.

No auth required for public statuses. Rate limits are per-instance and generous
(~300 req/5min); we self-throttle.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from html import unescape
from re import sub as re_sub

import httpx

from .base import Adapter, DepthCheck, FetchResult, ItemType, NormalizedItem
from ..links import extract_links


UA = "Mozilla/5.0 (compatible; ai-social-research/0.1)"


def _strip_html(s: str) -> str:
    """Mastodon statuses come back as HTML — strip tags, decode entities."""
    if not s:
        return ""
    no_tags = re_sub(r"<[^>]+>", "\n", s)
    return unescape(no_tags).strip()


class MastodonAdapter(Adapter):
    platform = "mastodon"

    def __init__(self, default_limit: int = 80):
        self.default_limit = default_limit

    def fetch(self, source: dict, since_ts: datetime | None = None,
              *, depth_target: int | None = None) -> FetchResult:
        handle = source["native_handle"]
        if "@" not in handle:
            return FetchResult(
                items=[],
                depth_check=DepthCheck(passed=False, reason="bad handle: no instance"),
            )
        local, instance = handle.split("@", 1)
        target = depth_target or self.default_limit
        items: list[NormalizedItem] = []
        with httpx.Client(timeout=30, headers={"User-Agent": UA}) as client:
            # Look up the account id
            try:
                r = client.get(f"https://{instance}/api/v1/accounts/lookup",
                               params={"acct": local})
                if r.status_code != 200:
                    return FetchResult(
                        items=[],
                        depth_check=DepthCheck(
                            passed=False, reason=f"lookup failed: {r.status_code}",
                        ),
                    )
                acct_id = r.json().get("id")
            except Exception as e:
                return FetchResult(
                    items=[],
                    depth_check=DepthCheck(passed=False, reason=f"lookup err: {e!r}"),
                    error=str(e),
                )
            if not acct_id:
                return FetchResult(
                    items=[],
                    depth_check=DepthCheck(passed=False, reason="no account id"),
                )
            # Paginate statuses
            max_id = None
            while len(items) < target:
                params: dict = {"limit": min(40, target - len(items)),
                                "exclude_replies": "false", "exclude_reblogs": "true"}
                if max_id:
                    params["max_id"] = max_id
                try:
                    r = client.get(
                        f"https://{instance}/api/v1/accounts/{acct_id}/statuses",
                        params=params,
                    )
                except Exception as e:
                    return FetchResult(
                        items=items,
                        depth_check=DepthCheck(
                            passed=False, reason=f"http err: {e!r}",
                            actual=len(items),
                        ),
                        error=str(e),
                    )
                if r.status_code != 200:
                    return FetchResult(
                        items=items,
                        depth_check=DepthCheck(
                            passed=False,
                            reason=f"non-200: {r.status_code}",
                            actual=len(items),
                        ),
                    )
                statuses = r.json() or []
                if not statuses:
                    break
                for s in statuses:
                    sid = str(s.get("id"))
                    if not sid:
                        continue
                    text = _strip_html(s.get("content", ""))
                    pub_dt = None
                    if s.get("created_at"):
                        try:
                            pub_dt = datetime.fromisoformat(
                                s["created_at"].replace("Z", "+00:00")
                            )
                        except Exception:
                            pub_dt = None
                    if since_ts and pub_dt and pub_dt < since_ts:
                        continue
                    metrics = {
                        "favouritesCount": s.get("favourites_count", 0),
                        "reblogsCount": s.get("reblogs_count", 0),
                        "repliesCount": s.get("replies_count", 0),
                        "isReply": bool(s.get("in_reply_to_id")),
                        "isRepost": False,  # we set exclude_reblogs=true above
                    }
                    items.append(NormalizedItem(
                        item_id=NormalizedItem.make_id(source["source_id"], sid),
                        source_id=source["source_id"],
                        native_id=sid,
                        item_type=ItemType.POST,
                        author_handle=handle,
                        author_id=acct_id,
                        title=None,
                        body=text,
                        url=s.get("url") or s.get("uri") or "",
                        published_at=pub_dt,
                        metrics=metrics,
                        links_out=extract_links(text),
                        provenance={
                            "adapter": "mastodon",
                            "instance": instance,
                            "fetched_at": datetime.now(timezone.utc).isoformat(),
                        },
                    ))
                max_id = statuses[-1].get("id")
                if not max_id:
                    break
                # be polite
                time.sleep(0.2)

        passed = len(items) >= max(1, target // 4)
        return FetchResult(
            items=items,
            depth_check=DepthCheck(
                passed=passed,
                reason="ok" if passed else "shallow",
                actual=len(items),
                expected_min=max(1, target // 4),
            ),
        )
