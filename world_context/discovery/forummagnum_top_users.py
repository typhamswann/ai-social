"""
Forum-Magnum top-user harvest (LessWrong + EA Forum).

LessWrong (lesswrong.com) and the EA Forum (forum.effectivealtruism.org) both run on
the same Forum-Magnum codebase, exposing identical GraphQL schemas. The rationalist
archetype is voice-distinct from HN: longer essays, explicit Bayesian framing,
EA/x-risk vocabulary that doesn't appear elsewhere in the pool.

Free GraphQL endpoint, no auth: POST /graphql with query body.

Per-forum flow:
  1. Query top users by karma (`Users` table; `karma` field).
  2. For each, fetch their recent posts via `Posts` filter `userId=…` sorted by createdAt.
  3. Also fetch their top-karma comments via `Comments` filter `userId=…`.
  4. Register one source per user (`lesswrong:<username>`, `eaforum:<username>`).

Idempotent. DB writes use lock-retry pattern.

Usage:
  python -m world_context.discovery.forummagnum_top_users
  python -m world_context.discovery.forummagnum_top_users --forums lesswrong
  python -m world_context.discovery.forummagnum_top_users --max-users 30
"""
from __future__ import annotations

import argparse
import time
from datetime import datetime, timezone

import duckdb
import httpx

from .. import storage
from ..adapters.base import ItemType, NormalizedItem
from ..config import DUCKDB_PATH


UA = "Mozilla/5.0 (compatible; ai-social-research/0.1)"
DB_LOCK_RETRY_SECONDS = 5
DB_LOCK_MAX_WAIT = 600


# Forum config — endpoint, platform-key (used in source_ids), display, cluster.
# `top_query` indicates which discovery query to use:
#   "SuggestedTopActiveUsers"  — LessWrong's pre-built endpoint
#   "users:usersTopKarma"      — generic users() with a view name (EA Forum etc.)
FORUMS: dict[str, dict] = {
    "lesswrong": {
        "endpoint": "https://www.lesswrong.com/graphql",
        "platform": "lesswrong",
        "display": "LessWrong",
        "cluster": "weird_contrarian",
        "audience": 50_000,
        "url_base": "https://www.lesswrong.com",
        "top_query": "SuggestedTopActiveUsers",
    },
    "eaforum": {
        "endpoint": "https://forum.effectivealtruism.org/graphql",
        "platform": "eaforum",
        "display": "EA Forum",
        "cluster": "weird_contrarian",
        "audience": 30_000,
        "url_base": "https://forum.effectivealtruism.org",
        "top_query": "users:usersTopKarma",
    },
}


def _connect_with_retry(*, verbose: bool = True) -> duckdb.DuckDBPyConnection:
    waited = 0
    while True:
        try:
            return duckdb.connect(str(DUCKDB_PATH))
        except Exception as e:
            msg = str(e)
            if "Conflicting lock" in msg or "Could not set lock" in msg:
                if waited >= DB_LOCK_MAX_WAIT:
                    raise
                if verbose and waited == 0:
                    print(f"  [db] locked; retrying every {DB_LOCK_RETRY_SECONDS}s")
                time.sleep(DB_LOCK_RETRY_SECONDS)
                waited += DB_LOCK_RETRY_SECONDS
                continue
            raise


def _gql(client: httpx.Client, endpoint: str, query: str, variables: dict | None = None) -> dict:
    payload = {"query": query}
    if variables:
        payload["variables"] = variables
    r = client.post(endpoint, json=payload, timeout=30)
    r.raise_for_status()
    body = r.json()
    if body.get("errors"):
        # Surface errors loudly — never silently downgrade
        raise RuntimeError(f"GraphQL errors: {body['errors']}")
    return body.get("data") or {}


# ── Discovery ─────────────────────────────────────────────────────────────────────

TOP_USERS_VIA_SUGGESTED = """
query TopUsers($limit: Int!) {
  SuggestedTopActiveUsers(limit: $limit) {
    results { _id, displayName, slug, karma, postCount, commentCount, createdAt }
  }
}
"""

def _discover_top_users(client: httpx.Client, endpoint: str, top_query: str,
                         *, limit: int = 50) -> list[dict]:
    """Returns top-karma active users. Filters to those with ≥3 posts AND ≥10 comments
    (corpus-substantial enough for persona work).

    Forum-Magnum quirk: the `view` field in `users(input: {terms: {view: …}})` must
    be a *literal* in the query string, not a GraphQL variable — otherwise the
    view-routing isn't applied and the query falls back to the default view (which
    sorts by createdAt, surfacing junk new users with karma=0). So for the view
    path we inline the view name into the query string.
    """
    if top_query == "SuggestedTopActiveUsers":
        data = _gql(client, endpoint, TOP_USERS_VIA_SUGGESTED, {"limit": limit * 2})
        results = (data.get("SuggestedTopActiveUsers") or {}).get("results") or []
    elif top_query.startswith("users:"):
        view = top_query.split(":", 1)[1]
        # View-name MUST be inlined (see docstring above)
        query = (
            "query TopUsersView($limit: Int!) { users(input: {terms: {view: \""
            + view
            + "\", limit: $limit}}) { results { _id, displayName, slug, karma, postCount, commentCount, createdAt } } }"
        )
        data = _gql(client, endpoint, query, {"limit": limit * 2})
        results = (data.get("users") or {}).get("results") or []
    else:
        raise ValueError(f"unknown top_query strategy: {top_query!r}")

    out = []
    for u in results:
        if (u.get("postCount") or 0) < 3:
            continue
        if (u.get("commentCount") or 0) < 10:
            continue
        out.append(u)
    return out[:limit]


# ── Per-user corpus pull ─────────────────────────────────────────────────────────

USER_POSTS_QUERY = """
query UserPosts($userId: String!, $limit: Int!) {
  posts(input: {terms: {userId: $userId, view: "userPosts", limit: $limit}}) {
    results {
      _id, title, slug, htmlBody, contents { html, plaintextMainText, wordCount },
      postedAt, baseScore, commentCount, url, pageUrl
    }
  }
}
"""

USER_COMMENTS_QUERY = """
query UserComments($userId: String!, $limit: Int!) {
  comments(input: {terms: {userId: $userId, view: "allRecentComments", limit: $limit}}) {
    results {
      _id, htmlBody, contents { html, plaintextMainText, wordCount },
      postedAt, baseScore, postId, parentCommentId, pageUrl
    }
  }
}
"""


def _fetch_user_posts(client: httpx.Client, endpoint: str, user_id: str, *, limit: int = 30) -> list[dict]:
    try:
        data = _gql(client, endpoint, USER_POSTS_QUERY, {"userId": user_id, "limit": limit})
    except Exception as e:
        print(f"    [posts] {user_id} err: {e!r}")
        return []
    return (data.get("posts") or {}).get("results") or []


def _fetch_user_comments(client: httpx.Client, endpoint: str, user_id: str, *, limit: int = 30) -> list[dict]:
    try:
        data = _gql(client, endpoint, USER_COMMENTS_QUERY, {"userId": user_id, "limit": limit})
    except Exception as e:
        print(f"    [comments] {user_id} err: {e!r}")
        return []
    return (data.get("comments") or {}).get("results") or []


# ── HTML stripping ──────────────────────────────────────────────────────────────

import re
from html import unescape

_TAG_RE = re.compile(r"<[^>]+>")
_BLOCK = re.compile(r"</(p|div|li|h\d|blockquote|pre|tr|br)\s*>", re.IGNORECASE)


def _strip_html(s: str) -> str:
    if not s:
        return ""
    s = _BLOCK.sub("\n", s)
    s = _TAG_RE.sub("", s)
    s = unescape(s)
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def _best_text(node: dict) -> str:
    """Forum-Magnum returns content under a few keys depending on object type."""
    if not node:
        return ""
    contents = node.get("contents") or {}
    if isinstance(contents, dict):
        if contents.get("plaintextMainText"):
            return contents["plaintextMainText"]
        if contents.get("html"):
            return _strip_html(contents["html"])
    if node.get("htmlBody"):
        return _strip_html(node["htmlBody"])
    return ""


# ── Persistence ───────────────────────────────────────────────────────────────────

def _register_user_source(con, *, forum_key: str, fcfg: dict, slug: str, display_name: str,
                           user_id: str, karma: int, post_count: int, comment_count: int) -> str:
    source_id = f"{fcfg['platform']}:{slug}"
    storage.upsert_source(con, {
        "source_id": source_id,
        "platform": fcfg["platform"],
        "native_handle": slug,
        "display_name": display_name,
        "topical_cluster": fcfg["cluster"],
        "topical_seed_tags": [forum_key, "rationalist", "longform"],
        "is_primary": True,
        "audience_size": karma,            # karma-as-audience proxy
        "discovery_path": {
            "strategy": "forummagnum_top_users",
            "forum": forum_key,
            "user_id": user_id,
            "post_count": post_count,
            "comment_count": comment_count,
        },
        "ingest_config": {"strategy": "per_user_posts_and_comments"},
        "freshness_target_h": 24 * 14,
        "status": "active",
        "admitted_at": datetime.utcnow(),
    })
    con.commit()
    return source_id


def _persist_user_corpus(con, *, source_id: str, slug: str, fcfg: dict, user_id: str,
                          posts: list[dict], comments: list[dict]) -> int:
    n = 0
    for p in posts:
        pid = str(p.get("_id"))
        if not pid:
            continue
        item_id = NormalizedItem.make_id(source_id, f"post:{pid}")
        if con.execute("SELECT 1 FROM items WHERE item_id=?", [item_id]).fetchone():
            continue
        body = _best_text(p)
        title = p.get("title")
        try:
            pub_dt = datetime.fromisoformat(p["postedAt"].replace("Z", "+00:00")) if p.get("postedAt") else None
        except Exception:
            pub_dt = None
        url = p.get("pageUrl") or p.get("url") or f"{fcfg['url_base']}/posts/{pid}/{p.get('slug') or ''}"
        item = NormalizedItem(
            item_id=item_id, source_id=source_id, native_id=f"post:{pid}",
            item_type=ItemType.POST, author_handle=slug, author_id=user_id,
            title=title, body=body, url=url, published_at=pub_dt,
            metrics={"score": p.get("baseScore") or 0, "comment_count": p.get("commentCount") or 0,
                     "word_count": ((p.get("contents") or {}) or {}).get("wordCount")},
            provenance={"adapter": "forummagnum_top_users", "forum": fcfg["platform"]},
        )
        row = item.to_db_row()
        cols = list(row.keys())
        placeholders = ", ".join(["?"] * len(cols))
        try:
            con.execute(f"INSERT INTO items({', '.join(cols)}) VALUES ({placeholders})",
                        [row[c] for c in cols])
            n += 1
        except Exception as e:
            print(f"    post persist err for {slug} #{pid}: {e!r}")

    for c in comments:
        cid = str(c.get("_id"))
        if not cid:
            continue
        item_id = NormalizedItem.make_id(source_id, f"comment:{cid}")
        if con.execute("SELECT 1 FROM items WHERE item_id=?", [item_id]).fetchone():
            continue
        body = _best_text(c)
        try:
            pub_dt = datetime.fromisoformat(c["postedAt"].replace("Z", "+00:00")) if c.get("postedAt") else None
        except Exception:
            pub_dt = None
        url = c.get("pageUrl") or f"{fcfg['url_base']}/posts/{c.get('postId') or ''}#{cid}"
        item = NormalizedItem(
            item_id=item_id, source_id=source_id, native_id=f"comment:{cid}",
            item_type=ItemType.COMMENT,
            parent_item_id=NormalizedItem.make_id(source_id, f"post:{c.get('postId')}") if c.get("postId") else None,
            author_handle=slug, author_id=user_id,
            body=body, url=url, published_at=pub_dt,
            metrics={"score": c.get("baseScore") or 0,
                     "word_count": ((c.get("contents") or {}) or {}).get("wordCount")},
            provenance={"adapter": "forummagnum_top_users", "forum": fcfg["platform"]},
        )
        row = item.to_db_row()
        cols = list(row.keys())
        placeholders = ", ".join(["?"] * len(cols))
        try:
            con.execute(f"INSERT INTO items({', '.join(cols)}) VALUES ({placeholders})",
                        [row[c] for c in cols])
            n += 1
        except Exception as e:
            print(f"    comment persist err for {slug} #{cid}: {e!r}")
    con.commit()
    return n


# ── Driver ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--forums", default="lesswrong,eaforum",
                        help="Comma-separated subset of forums to harvest")
    parser.add_argument("--max-users", type=int, default=40,
                        help="Top-N users by karma per forum")
    parser.add_argument("--posts-per-user", type=int, default=20)
    parser.add_argument("--comments-per-user", type=int, default=30)
    parser.add_argument("--discover-only", action="store_true")
    args = parser.parse_args()

    forum_keys = [f.strip() for f in args.forums.split(",") if f.strip()]
    forum_keys = [f for f in forum_keys if f in FORUMS]

    summary: list[dict] = []
    with httpx.Client(headers={"User-Agent": UA}, timeout=30) as client:
        for forum_key in forum_keys:
            fcfg = FORUMS[forum_key]
            print(f"=== {forum_key} ({fcfg['endpoint']}) ===")
            try:
                users = _discover_top_users(client, fcfg["endpoint"],
                                              top_query=fcfg["top_query"],
                                              limit=args.max_users)
            except Exception as e:
                print(f"  ✗ discover err: {e!r}")
                summary.append({"forum": forum_key, "error": repr(e)})
                continue
            print(f"  discovered {len(users)} users with karma + corpus")
            if args.discover_only:
                for u in users[:10]:
                    print(f"    {u['displayName'][:30]:30s}  karma={u['karma']:>5}  "
                          f"posts={u.get('postCount'):>3}  comments={u.get('commentCount'):>4}")
                continue

            forum_total = 0
            for i, u in enumerate(users, 1):
                slug = u.get("slug") or u.get("displayName") or u.get("_id")
                user_id = u["_id"]
                posts = _fetch_user_posts(client, fcfg["endpoint"], user_id,
                                           limit=args.posts_per_user)
                time.sleep(0.3)
                comments = _fetch_user_comments(client, fcfg["endpoint"], user_id,
                                                  limit=args.comments_per_user)
                if not posts and not comments:
                    continue
                try:
                    con = _connect_with_retry(verbose=False)
                    source_id = _register_user_source(
                        con, forum_key=forum_key, fcfg=fcfg, slug=slug,
                        display_name=u.get("displayName") or slug,
                        user_id=user_id, karma=u.get("karma") or 0,
                        post_count=u.get("postCount") or 0,
                        comment_count=u.get("commentCount") or 0,
                    )
                    n = _persist_user_corpus(
                        con, source_id=source_id, slug=slug, fcfg=fcfg,
                        user_id=user_id, posts=posts, comments=comments,
                    )
                    con.execute("UPDATE sources SET last_ingested_at=? WHERE source_id=?",
                                [datetime.utcnow(), source_id])
                    con.commit()
                    con.close()
                    forum_total += n
                except Exception as e:
                    print(f"  [{i}/{len(users)}] {slug:30s} DB err: {e!r}")
                    continue
                print(f"  [{i}/{len(users)}] {slug[:30]:30s}  posts={len(posts):>3}  "
                      f"comments={len(comments):>3}  new_items={n:>3}")
                time.sleep(0.4)

            summary.append({"forum": forum_key, "users": len(users), "items": forum_total})

    print()
    print("=== summary ===")
    for s in summary:
        if "error" in s:
            print(f"  ✗ {s['forum']}: {s['error']}")
        else:
            print(f"  ✓ {s['forum']:14s}  users={s['users']:>3}  items={s['items']:>5}")


if __name__ == "__main__":
    main()
