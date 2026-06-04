"""
Backfill existing v2 insight items to the new bundled body format
(TITLE + episode SUMMARY + INSIGHT).

Reads each insight item's metrics (which already store title_clean, episode
summary, claim, kind), rebuilds the body via build_bundle_body(), updates
in place. No LLM cost — purely a re-shape of stored fields.

For older v2 insights that pre-date the bundle metadata (where metrics lack
title_clean/episode_summary), we look up the parent episode_summary item to
recover those fields.

Run:
  python -m world_context.discovery.podcast_insights_backfill_bundle
  python -m world_context.discovery.podcast_insights_backfill_bundle --dry-run
"""
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone

from .podcast_transcript_harvest import _connect_with_retry
from .podcast_insights_v2 import build_bundle_body, _trim_to_sentence


def run(*, dry_run: bool = False, limit: int | None = None) -> dict:
    con = _connect_with_retry(read_only=True)
    try:
        # Pull all v2 insight items (NOT episode_summary)
        rows = con.execute(
            """
            SELECT i.item_id, i.source_id, s.display_name,
                   i.parent_item_id, i.metrics, i.body
            FROM items i JOIN sources s ON i.source_id=s.source_id
            WHERE i.provenance LIKE '%podcast_insights_v2%'
              AND json_extract_string(i.metrics, '$.kind') NOT IN ('episode_summary')
            """
            + (f" LIMIT {int(limit)}" if limit else "")
        ).fetchall()
    finally:
        try: con.close()
        except Exception: pass

    if not rows:
        return {"insights": 0, "updated": 0}

    print(f"  found {len(rows)} v2 insight items", flush=True)

    # For older items missing title/summary in metrics, build a parent→
    # (title_clean, episode_summary) map from sibling episode_summary items.
    con = _connect_with_retry(read_only=True)
    try:
        sib_rows = con.execute(
            """
            SELECT parent_item_id,
                   json_extract_string(metrics, '$.title_clean') AS title_clean,
                   json_extract_string(metrics, '$.episode_summary') AS summary,
                   body
            FROM items
            WHERE provenance LIKE '%podcast_insights_v2%'
              AND json_extract_string(metrics, '$.kind') = 'episode_summary'
            """
        ).fetchall()
    finally:
        try: con.close()
        except Exception: pass

    parent_map: dict[str, dict] = {}
    for parent_id, title_clean, summary, body in sib_rows:
        # body of the summary item is "{title}\n\n{summary}" — fall back to
        # parsing if the metrics fields aren't populated.
        if not title_clean or not summary:
            parts = (body or "").split("\n\n", 1)
            if len(parts) == 2:
                t = parts[0]
                # strip "  —  podcast_name" suffix if present
                t = re.sub(r"\s+—\s+.+$", "", t.strip())
                title_clean = title_clean or t
                summary = summary or parts[1].strip()
        parent_map[parent_id] = {
            "title_clean": title_clean or "",
            "summary": summary or "",
        }

    updated = []
    skipped_missing_parent = 0

    for item_id, sid, podcast_name, parent_id, metrics_j, old_body in rows:
        try:
            metrics = json.loads(metrics_j) if metrics_j else {}
        except Exception:
            metrics = {}

        # Skip if already in bundle format (idempotent)
        if metrics.get("bundle_format") == "v2.title_summary_insight":
            continue

        kind = (metrics.get("kind") or "claim").lower()
        # Prefer claim from metrics; old items had body=claim, so reuse old_body.
        claim = metrics.get("claim") or old_body or ""

        title_clean = metrics.get("title_clean") or ""
        summary = metrics.get("episode_summary") or ""

        if (not title_clean or not summary) and parent_id and parent_id in parent_map:
            title_clean = title_clean or parent_map[parent_id]["title_clean"]
            summary = summary or parent_map[parent_id]["summary"]

        if not title_clean and not summary:
            skipped_missing_parent += 1
            continue

        bundled = build_bundle_body(
            title_clean=title_clean,
            summary=summary,
            claim=claim,
            kind=kind,
            podcast_name=podcast_name or "",
        )
        # Update metrics with the bundle marker + recovered fields
        new_metrics = dict(metrics)
        new_metrics["bundle_format"] = "v2.title_summary_insight"
        new_metrics["claim"] = claim[:500]
        new_metrics["title_clean"] = title_clean[:200]
        new_metrics["episode_summary"] = summary[:1500]

        updated.append((item_id, bundled, json.dumps(new_metrics)))

    print(f"  will update: {len(updated)}; skipped (no parent context): {skipped_missing_parent}",
          flush=True)

    if dry_run or not updated:
        return {
            "insights": len(rows),
            "would_update": len(updated),
            "skipped_missing_parent": skipped_missing_parent,
        }

    con = _connect_with_retry(read_only=False)
    n = 0
    try:
        for item_id, body, metrics_j in updated:
            con.execute(
                "UPDATE items SET body=?, metrics=? WHERE item_id=?",
                [body, metrics_j, item_id],
            )
            n += 1
        con.commit()
    finally:
        try: con.close()
        except Exception: pass

    return {
        "insights": len(rows),
        "updated": n,
        "skipped_missing_parent": skipped_missing_parent,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    out = run(dry_run=args.dry_run, limit=args.limit)
    print()
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
