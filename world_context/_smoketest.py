"""
Smoke test — exercises the full Stage 1 storage path without hitting external APIs.

Inserts a synthetic Reddit ingest (30 posts × 50 comments) so we can verify:
  - items.persistence works
  - ingest_runs is written
  - sources.last_ingested_at is updated
  - eval/stage1.py reads everything back correctly

Run: `python -m world_context._smoketest`
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from . import storage
from .adapters.base import DepthCheck, FetchResult, ItemType, NormalizedItem
from .ingest import _log_run, _persist_items


def main() -> None:
    posts_query = "SELECT COUNT(*) FROM items WHERE item_type='post'"
    comments_query = "SELECT COUNT(*) FROM items WHERE item_type='comment'"

    with storage.connect() as con:
        if not storage.get_source(con, "reddit:rust"):
            from . import registry
            registry.load_seeds(con)
        items: list[NormalizedItem] = []
        now = datetime.now(timezone.utc)
        for i in range(30):
            post_id = NormalizedItem.make_id("reddit:rust", f"p{i}")
            items.append(NormalizedItem(
                item_id=post_id, source_id="reddit:rust", native_id=f"p{i}",
                item_type=ItemType.POST, author_handle=f"user{i}", title=f"Post {i}",
                body="body", url=f"https://www.reddit.com/r/rust/p{i}",
                published_at=now - timedelta(hours=i),
                metrics={"score": 50, "num_comments": 100},
            ))
            for j in range(50):
                items.append(NormalizedItem(
                    item_id=NormalizedItem.make_id("reddit:rust", f"p{i}_c{j}"),
                    source_id="reddit:rust", native_id=f"p{i}_c{j}",
                    parent_item_id=post_id, item_type=ItemType.COMMENT,
                    author_handle=f"user{(i+j) % 30}", body=f"comment {j}",
                    url="", published_at=now - timedelta(hours=i, minutes=j),
                    metrics={},
                ))
        n = _persist_items(con, items, "reddit:rust")
        print(f"persisted {n} items")

        fr = FetchResult(items=items, depth_check=DepthCheck(True, "mock", 10, 30, {"avg_comment_coverage": 0.5}))
        _log_run(con, source_id="reddit:rust", started_at=now, completed_at=now,
                 status="success", items_captured=n, fetch=fr, error=None)
        con.execute("UPDATE sources SET last_ingested_at=? WHERE source_id=?", [now, "reddit:rust"])
        con.commit()

        print(f"items total:    {con.execute('SELECT COUNT(*) FROM items').fetchone()[0]}")
        print(f"items/post:     {con.execute(posts_query).fetchone()[0]}")
        print(f"items/comment:  {con.execute(comments_query).fetchone()[0]}")
        print(f"ingest_runs:    {con.execute('SELECT COUNT(*) FROM ingest_runs').fetchone()[0]}")


if __name__ == "__main__":
    main()
