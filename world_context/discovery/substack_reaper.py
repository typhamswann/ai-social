"""
Dormant-Substack reaper.

Marks Substack sources as `status='dormant'` if their most recent item
is older than --days-since (default 90). Runs from existing items table —
no fetches, no cost.

Idempotent. Re-running on a dormant source whose feed has come back to
life will revive it on the next ingest because the ingest path checks
items.captured_at, not sources.status alone — so revival happens
naturally when the publication starts shipping again. (We provide
`revive` to flip any newly-active dormants back to `active` explicitly.)

Run:
  python -m world_context.discovery.substack_reaper reap --days-since 90
  python -m world_context.discovery.substack_reaper revive
  python -m world_context.discovery.substack_reaper stats
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone

from .. import storage


def reap(days_since: int = 90, dry_run: bool = False) -> dict:
    """Mark Substack sources as dormant if no items in the last `days_since`
    days. Sources with zero items at all are also marked dormant (likely
    bad slugs, dead feeds, or never-actually-existed publications)."""
    cutoff = datetime.now(timezone.utc) - timedelta(days=days_since)
    with storage.connect(read_only=True) as con:
        rows = con.execute("""
            SELECT s.source_id, s.display_name,
                   COUNT(i.item_id) AS n_items,
                   MAX(i.published_at) AS last_pub
            FROM sources s
            LEFT JOIN items i USING(source_id)
            WHERE s.platform='substack' AND s.status='active'
            GROUP BY s.source_id, s.display_name
        """).fetchall()
    to_dormant: list[tuple] = []
    for sid, dn, n_items, last_pub in rows:
        if n_items == 0:
            to_dormant.append((sid, dn, "no_items_ever"))
            continue
        if last_pub is None:
            to_dormant.append((sid, dn, "no_published_at"))
            continue
        # DuckDB returns naive datetimes — ensure both compared values are aware
        if last_pub.tzinfo is None:
            last_pub_aware = last_pub.replace(tzinfo=timezone.utc)
        else:
            last_pub_aware = last_pub
        if last_pub_aware < cutoff:
            age_days = (datetime.now(timezone.utc) - last_pub_aware).days
            to_dormant.append((sid, dn, f"last_pub_{age_days}d_ago"))

    print(f"Substacks to mark dormant: {len(to_dormant)} of {len(rows)} active")
    if dry_run:
        print("DRY RUN — no changes made")
        for sid, dn, reason in to_dormant[:30]:
            print(f"  would-dormant: {sid:40s} {reason:25s} {dn or ''}")
        return {"would_mark_dormant": len(to_dormant), "dry_run": True}

    n_updated = 0
    with storage.connect() as con:
        for sid, _, reason in to_dormant:
            row = con.execute(
                "SELECT discovery_path FROM sources WHERE source_id=?", [sid]
            ).fetchone()
            try:
                dp = json.loads(row[0]) if row and row[0] else {}
            except Exception:
                dp = {}
            dp["dormant_reason"] = reason
            dp["dormant_at"] = datetime.now(timezone.utc).isoformat()
            con.execute(
                "UPDATE sources SET status='dormant', discovery_path=? WHERE source_id=?",
                [json.dumps(dp), sid],
            )
            n_updated += 1
        con.commit()
    print(f"Marked {n_updated} dormant.")
    return {"marked_dormant": n_updated}


def revive(days_since: int = 30) -> dict:
    """If a dormant Substack has produced an item within `days_since` days,
    flip it back to active. Useful when reaper was overaggressive or a pub
    came back from hiatus.
    """
    cutoff = datetime.now(timezone.utc) - timedelta(days=days_since)
    with storage.connect(read_only=True) as con:
        rows = con.execute("""
            SELECT s.source_id FROM sources s
            JOIN items i USING(source_id)
            WHERE s.platform='substack' AND s.status='dormant'
              AND i.published_at >= ?
            GROUP BY s.source_id
        """, [cutoff]).fetchall()
    n_revived = 0
    with storage.connect() as con:
        for (sid,) in rows:
            con.execute(
                "UPDATE sources SET status='active' WHERE source_id=?", [sid]
            )
            n_revived += 1
        con.commit()
    print(f"Revived {n_revived} substack(s) with fresh items.")
    return {"revived": n_revived}


def stats() -> None:
    with storage.connect(read_only=True) as con:
        print("=== substack source counts by status ===")
        for r in con.execute("""
            SELECT status, COUNT(*) FROM sources WHERE platform='substack'
            GROUP BY 1 ORDER BY 2 DESC
        """).fetchall():
            print(f"  {r[0]:15s} {r[1]}")
        print()
        print("=== dormancy reasons ===")
        rows = con.execute("""
            SELECT discovery_path FROM sources
            WHERE platform='substack' AND status='dormant'
        """).fetchall()
        from collections import Counter
        reasons: Counter = Counter()
        for (dp,) in rows:
            try:
                d = json.loads(dp) if dp else {}
                reasons[d.get("dormant_reason", "unknown")] += 1
            except Exception:
                reasons["unparseable"] += 1
        for r, n in reasons.most_common():
            print(f"  {r:25s} {n}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("reap")
    p1.add_argument("--days-since", type=int, default=90)
    p1.add_argument("--dry-run", action="store_true")
    p2 = sub.add_parser("revive")
    p2.add_argument("--days-since", type=int, default=30)
    sub.add_parser("stats")
    args = ap.parse_args()

    if args.cmd == "reap":
        out = reap(days_since=args.days_since, dry_run=args.dry_run)
        print(json.dumps(out, indent=2))
    elif args.cmd == "revive":
        out = revive(days_since=args.days_since)
        print(json.dumps(out, indent=2))
    elif args.cmd == "stats":
        stats()


if __name__ == "__main__":
    main()
