"""Backfill metrics.attribution + metrics.sibling_insights + metrics.show_name
on existing clip-derivative items.

Phase A of the clip-share realism overhaul. The clip extractor was updated to
write these fields at extraction time (schema_version v3); this script runs
the same extraction over already-persisted clip items so they pick up the
new fields without re-rendering the MP4s.

Usage:
  python scripts/backfill_clip_attribution.py                    # all clip items
  python scripts/backfill_clip_attribution.py --limit 50         # cap N
  python scripts/backfill_clip_attribution.py --item-ids <id> ...
  python scripts/backfill_clip_attribution.py --since 2026-04-25
  python scripts/backfill_clip_attribution.py --dry-run          # print, don't write

Idempotent: skips items that already have attribution.named_speaker set
unless --force is passed.
"""

from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path

# Resolve project root
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from world_context import storage  # noqa: E402
from world_context.discovery.podcast_clip_extractor import (  # noqa: E402
    _extract_clip_attribution,
)


def _load_siblings_using(con, episode_item_id: str) -> list[dict]:
    """Like _load_episode_insights but reuses the caller's open connection
    (DuckDB forbids opening a second connection in different mode)."""
    rows = con.execute(
        """SELECT item_id, native_id, body, metrics
           FROM items
           WHERE parent_item_id = ?
             AND json_extract_string(provenance, '$.adapter') = 'podcast_insights_v2'
             AND json_extract_string(metrics, '$.is_extracted_insight') = 'true'
           ORDER BY native_id""",
        [episode_item_id],
    ).fetchall()
    out = []
    for item_id, native_id, body, metrics_json in rows:
        try:
            metrics = json.loads(metrics_json) if metrics_json else {}
        except Exception:
            metrics = {}
        out.append({
            "item_id": item_id,
            "native_id": native_id,
            "body": body,
            "metrics": metrics,
            "claim": metrics.get("claim", ""),
            "source_quote": metrics.get("source_quote", ""),
            "kind": metrics.get("kind", ""),
        })
    return out


def _candidate_clip_items(con, *, limit: int | None, since: str | None,
                            item_ids: list[str] | None,
                            force: bool) -> list[dict]:
    """Find candidate items to backfill.

    Two shapes are eligible:
      - Insight items (podcast_insights_v2) — these are what stream-build
        surfaces as clip_share candidates; the lazy clip-renderer turns them
        into MP4s at engagement time. Backfilling here is what makes the
        friction prompt see attribution at draft-time.
      - Clip-derivative items (podcast_clip_extractor) — legacy eager-render
        path; the derivative item *is* the trigger item.
    """
    where = [
        "(json_extract_string(provenance, '$.adapter') = 'podcast_clip_extractor' "
        "OR (json_extract_string(provenance, '$.adapter') = 'podcast_insights_v2' "
        "    AND json_extract_string(metrics, '$.is_extracted_insight') = 'true'))"
    ]
    params: list = []
    if since:
        where.append("captured_at >= ?")
        params.append(since)
    if item_ids:
        marks = ",".join(["?"] * len(item_ids))
        where.append(f"item_id IN ({marks})")
        params.extend(item_ids)
    if not force:
        # Skip rows that already have attribution metadata. (A null speaker
        # with role=unknown still counts as "tried" — to retry, pass --force.)
        where.append("json_extract_string(metrics, '$.attribution') IS NULL")

    sql = (
        "SELECT item_id, source_id, parent_item_id, title, body, metrics, provenance "
        "FROM items WHERE " + " AND ".join(where) +
        " ORDER BY captured_at DESC"
    )
    if limit:
        sql += f" LIMIT {int(limit)}"
    rows = con.execute(sql, params).fetchall()
    out = []
    for r in rows:
        m = r[5]
        if isinstance(m, str):
            try: m = json.loads(m)
            except Exception: m = {}
        p = r[6]
        if isinstance(p, str):
            try: p = json.loads(p)
            except Exception: p = {}
        out.append({
            "item_id": r[0],
            "source_id": r[1],
            "parent_item_id": r[2],
            "title": r[3] or "",
            "body": r[4] or "",
            "metrics": m or {},
            "provenance": p or {},
        })
    return out


def _episode_show_name(con, parent_item_id: str | None) -> str:
    """Look up the parent episode's show name from its provenance.feed_title."""
    if not parent_item_id: return ""
    r = con.execute(
        "SELECT provenance FROM items WHERE item_id = ?",
        [parent_item_id],
    ).fetchone()
    if not r or not r[0]: return ""
    prov = r[0]
    if isinstance(prov, str):
        try: prov = json.loads(prov)
        except Exception: prov = {}
    return (prov or {}).get("feed_title", "") if isinstance(prov, dict) else ""


def _siblings_clean(siblings: list[dict], chosen_insight_id: str | None) -> list[dict]:
    """Same shape produced by the extractor's _build_derivative."""
    out: list[dict] = []
    for s in siblings:
        if not isinstance(s, dict): continue
        if s.get("item_id") == chosen_insight_id: continue
        claim = (s.get("claim") or "").strip()
        if not claim: continue
        out.append({
            "claim": claim[:300],
            "kind": (s.get("kind") or "")[:40],
        })
        if len(out) >= 4: break
    return out


def _episode_summary_from_insights(siblings: list[dict]) -> str:
    """Best-effort one-paragraph summary of the conversation. Pulled from any
    insight's metrics.episode_summary (they're identical within an episode)."""
    for s in siblings:
        es = ((s.get("metrics") or {}).get("episode_summary") or "").strip()
        if es:
            return es[:800]
    return ""


def _process_one(con, row: dict, *, dry_run: bool, verbose: bool) -> dict:
    """Process one candidate item (insight OR clip-derivative).

    For an insight item, parent_item_id is the episode and the row IS the
    insight; the chosen_insight_id is the row itself. For a clip-derivative,
    metrics.derived_from_insight_id points at the chosen insight.
    """
    iid = row["item_id"]
    metrics = dict(row["metrics"])
    parent_id = row["parent_item_id"]
    show_name = (
        metrics.get("show_name")
        or _episode_show_name(con, parent_id)
    )

    is_insight = bool(metrics.get("is_extracted_insight"))
    is_clip = bool(metrics.get("is_extracted_clip"))

    if is_insight:
        # The row is the insight itself.
        chosen_insight_id = iid
        hook_text = metrics.get("source_quote") or ""
        # The insight's body bundles TITLE + SUMMARY + CLAIM (or POINT) — same
        # rich context the clip extractor uses as clip_full_context.
        insight_body = row.get("body") or ""
        episode_title = ""
        if parent_id:
            r = con.execute("SELECT title FROM items WHERE item_id = ?",
                            [parent_id]).fetchone()
            episode_title = (r[0] or "") if r else ""
    else:
        chosen_insight_id = metrics.get("derived_from_insight_id")
        hook_text = metrics.get("hook_text") or ""
        insight_body = metrics.get("clip_full_context") or ""
        episode_title = row["title"] or metrics.get("parent_episode_title", "")

    # Reload sibling insights from the parent episode, if available.
    siblings = []
    if parent_id:
        try:
            siblings = _load_siblings_using(con, parent_id)
        except Exception as e:
            if verbose:
                print(f"  sibling-load failed: {e!r}")
            siblings = []

    # Run attribution extraction.
    try:
        attribution = _extract_clip_attribution(
            show_name=show_name,
            episode_title=episode_title,
            insight_body=insight_body,
            hook_text=hook_text,
        )
    except Exception as e:
        attribution = {
            "named_speaker": None, "speaker_role": "unknown",
            "host_names": [], "guest_names": [],
            "show_clean_name": show_name or "",
        }
        if verbose:
            print(f"  attribution exc: {e!r}")

    new_metrics = dict(metrics)
    new_metrics["show_name"] = show_name or ""
    new_metrics["attribution"] = attribution
    new_metrics["sibling_insights"] = _siblings_clean(siblings, chosen_insight_id)
    es = _episode_summary_from_insights(siblings) or metrics.get("episode_summary", "")
    if es:
        new_metrics["episode_summary"] = es

    status = {
        "item_id": iid,
        "show_name": show_name,
        "speaker": attribution.get("named_speaker"),
        "role": attribution.get("speaker_role"),
        "n_hosts": len(attribution.get("host_names", [])),
        "n_guests": len(attribution.get("guest_names", [])),
        "n_siblings": len(new_metrics["sibling_insights"]),
    }

    if verbose:
        print(f"  {iid[:14]}: show={show_name!r} speaker={attribution.get('named_speaker')!r} "
              f"role={attribution.get('speaker_role')} hosts={attribution.get('host_names')} "
              f"guests={attribution.get('guest_names')} sib={status['n_siblings']}")

    if not dry_run:
        # Bump provenance.schema_version to v3 to mark backfilled rows.
        prov = dict(row["provenance"])
        prov["schema_version"] = "v3"
        prov["backfilled_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        con.execute(
            "UPDATE items SET metrics = ?, provenance = ? WHERE item_id = ?",
            [json.dumps(new_metrics), json.dumps(prov), iid],
        )

    return status


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--since", default=None,
                    help="ISO date (e.g. 2026-04-25) — captured_at lower bound")
    ap.add_argument("--item-ids", nargs="*", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true",
                    help="Re-process items that already have attribution metadata")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    with storage.connect() as con:
        rows = _candidate_clip_items(
            con, limit=args.limit, since=args.since,
            item_ids=args.item_ids, force=args.force,
        )
        print(f"Found {len(rows)} clip item(s) to backfill")
        if not rows:
            return 0
        results = []
        for i, r in enumerate(rows, 1):
            print(f"[{i}/{len(rows)}] {r['item_id'][:14]}  {r['title'][:60]}")
            try:
                results.append(_process_one(con, r,
                                              dry_run=args.dry_run,
                                              verbose=args.verbose))
            except Exception as e:
                print(f"  ERROR: {e!r}")
        if not args.dry_run:
            con.commit()

    # Summary
    n_with_speaker = sum(1 for s in results if s and s.get("speaker"))
    n_with_siblings = sum(1 for s in results if s and s.get("n_siblings", 0) > 0)
    print()
    print(f"Summary: {len(results)} processed | "
          f"{n_with_speaker} with named speaker | "
          f"{n_with_siblings} with sibling insights")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
