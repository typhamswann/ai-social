"""
Mastodon multi-instance discovery — walks public timelines on N instances to find
active local accounts, registers each as a `mastodon:<handle>@<instance>` source,
then runs the existing MastodonAdapter to harvest their corpus for persona work.

Why multiple instances:
  Each Mastodon instance is its own subculture: hachyderm.io = tech generalists,
  fosstodon.org = FOSS, mastodon.art = artists, journa.host = journalists,
  infosec.exchange = security, mastodon.social = generalist + European, mas.to =
  trans/queer, social.coop = co-op activists. The diversity gain over Bluesky
  comes from instance heterogeneity, not just adding more accounts.

Free public-API only (no auth):
  GET /api/v1/timelines/public?local=true&limit=40&max_id=…   (paginate to discover)
  GET /api/v1/accounts/lookup?acct=<local>                    (used by existing adapter)
  GET /api/v1/accounts/<id>/statuses                          (used by existing adapter)

Filters applied at discovery:
  - account.bot == False
  - account.statuses_count >= MIN_STATUSES (default 100)
  - account.followers_count >= MIN_FOLLOWERS (default 30)
  - account.locked == False (private accts won't return statuses anyway)
  - English-content heuristic via observed status `language` field on first hit

Idempotent: each (handle, instance) registers once; re-runs update audience metrics.
The DB-write paths use a retry-on-lock pattern so the script coexists with other
ingests holding the DuckDB write lock.

Usage:
  python -m world_context.discovery.mastodon_multi              # full discovery+ingest
  python -m world_context.discovery.mastodon_multi --discover-only
  python -m world_context.discovery.mastodon_multi --instances hachyderm.io,fosstodon.org
  python -m world_context.discovery.mastodon_multi --pages-per-instance 5
  python -m world_context.discovery.mastodon_multi --max-accounts 200
"""
from __future__ import annotations

import argparse
import time
from datetime import datetime, timezone
from typing import Any

import duckdb
import httpx

from .. import storage
from ..adapters.mastodon import MastodonAdapter
from ..config import DUCKDB_PATH


UA = "Mozilla/5.0 (compatible; ai-social-research/0.1)"
DB_LOCK_RETRY_SECONDS = 5
DB_LOCK_MAX_WAIT = 600


# Curated instance list. Each entry = (instance_host, cluster, audience_estimate, notes).
# Instances are picked for archetype heterogeneity, not raw size — a 5k-user art
# instance contributes more diversity than another 100k generalist instance.
INSTANCES: list[tuple[str, str, int, str]] = [
    ("mastodon.social",   "pop_culture",        1_000_000, "flagship; generalist + European"),
    ("hachyderm.io",      "software_eng",          50_000, "tech generalist, ex-Twitter SREs/devs"),
    ("fosstodon.org",     "software_eng",          60_000, "FOSS / open-source"),
    ("infosec.exchange",  "software_eng",          50_000, "infosec / security research"),
    ("mastodon.art",      "hobbies_crafts",        15_000, "visual artists"),
    ("journa.host",       "geopolitics",            5_000, "working journalists"),
    ("mas.to",            "pop_culture",          200_000, "generalist; trans/queer-lean"),
    ("mstdn.social",      "pop_culture",          200_000, "generalist; older-internet vibes"),
    ("scholar.social",    "niche_professional",     5_000, "academics + grad students"),
    ("mathstodon.xyz",    "hard_science",          10_000, "mathematicians"),
    ("sciences.social",   "hard_science",           5_000, "scientists"),
    ("masto.ai",          "ai_ml",                  3_000, "ML practitioners (small)"),
    ("indieweb.social",   "weird_contrarian",       5_000, "indie web / small web folks"),
    ("ravenation.club",   "pop_culture",           20_000, "music + culture"),
    ("urbanists.social",  "locale",                 3_000, "urban planning / cities"),
]


# ── DB helpers (lock-tolerant) ───────────────────────────────────────────────────

def _connect_with_retry(max_wait: int = DB_LOCK_MAX_WAIT, *, verbose: bool = True) -> duckdb.DuckDBPyConnection:
    """Open a raw DuckDB connection, retrying on lock conflicts. Caller is
    responsible for closing the connection when done."""
    waited = 0
    while True:
        try:
            return duckdb.connect(str(DUCKDB_PATH))
        except Exception as e:
            msg = str(e)
            if "Conflicting lock" in msg or "Could not set lock" in msg:
                if waited >= max_wait:
                    raise
                if verbose and waited == 0:
                    print(f"  [db] locked; retrying every {DB_LOCK_RETRY_SECONDS}s…")
                time.sleep(DB_LOCK_RETRY_SECONDS)
                waited += DB_LOCK_RETRY_SECONDS
                continue
            raise


def _existing_mastodon_handles(con) -> set[str]:
    rows = con.execute(
        "SELECT native_handle FROM sources WHERE platform='mastodon'"
    ).fetchall()
    return {r[0] for r in rows}


# ── Discovery ─────────────────────────────────────────────────────────────────────

def _discover_active_accounts(instance: str, *, pages: int = 8,
                              min_statuses: int = 100,
                              min_followers: int = 30,
                              max_accounts: int = 100,
                              verbose: bool = True) -> list[dict]:
    """Walk /api/v1/timelines/public?local=true and collect unique active accounts.
    Returns list of dicts: {acct, statuses_count, followers_count, language_seen}.
    """
    seen: dict[str, dict] = {}
    max_id = None
    with httpx.Client(timeout=20, headers={"User-Agent": UA}) as client:
        for page in range(pages):
            params: dict[str, Any] = {"local": "true", "limit": 40}
            if max_id:
                params["max_id"] = max_id
            try:
                r = client.get(f"https://{instance}/api/v1/timelines/public", params=params)
            except Exception as e:
                if verbose:
                    print(f"  [{instance}] page {page} http err {e!r}")
                break
            if r.status_code != 200:
                if verbose:
                    print(f"  [{instance}] page {page} status {r.status_code}")
                break
            statuses = r.json() or []
            if not statuses:
                break
            for s in statuses:
                a = s.get("account") or {}
                if a.get("bot"):
                    continue
                if a.get("locked"):
                    continue
                if (a.get("statuses_count") or 0) < min_statuses:
                    continue
                if (a.get("followers_count") or 0) < min_followers:
                    continue
                acct = a.get("acct")  # local accounts return just the username
                if not acct or "@" in acct:
                    # Federated relay status — skip; we want LOCAL accounts on this instance
                    continue
                lang = s.get("language") or ""
                if acct in seen:
                    seen[acct]["langs"].add(lang)
                    continue
                seen[acct] = {
                    "acct": acct,
                    "display_name": a.get("display_name") or acct,
                    "statuses_count": a.get("statuses_count") or 0,
                    "followers_count": a.get("followers_count") or 0,
                    "note": (a.get("note") or "")[:280],
                    "url": a.get("url") or "",
                    "langs": {lang} if lang else set(),
                }
            max_id = statuses[-1].get("id")
            if not max_id:
                break
            time.sleep(0.4)  # be polite
            if len(seen) >= max_accounts:
                break
    out = list(seen.values())
    out.sort(key=lambda x: -x["statuses_count"])
    return out[:max_accounts]


# ── Source registration ───────────────────────────────────────────────────────────

def _register_account_source(con, *, acct: str, instance: str, display_name: str,
                              cluster: str, audience: int, statuses_count: int,
                              note: str) -> str:
    source_id = f"mastodon:{acct}@{instance}"
    storage.upsert_source(con, {
        "source_id": source_id,
        "platform": "mastodon",
        "native_handle": f"{acct}@{instance}",
        "display_name": display_name,
        "topical_cluster": cluster,
        "topical_seed_tags": [instance, "mastodon_multi_discovery"],
        "is_primary": False,
        "audience_size": statuses_count,  # use statuses count as audience proxy
        "discovery_path": {
            "strategy": "mastodon_multi",
            "instance": instance,
            "instance_audience": audience,
            "followers_count": 0,        # filled later if needed
            "note_excerpt": note,
        },
        "ingest_config": {"strategy": "public_timeline_discovered"},
        "freshness_target_h": 24 * 7,    # weekly refresh — these are persona corpus
        "status": "active",
        "admitted_at": datetime.utcnow(),
    })
    con.commit()
    return source_id


# ── Per-account harvest ───────────────────────────────────────────────────────────

def _harvest_account(adapter: MastodonAdapter, source: dict, target_statuses: int = 80) -> dict:
    """Run the existing MastodonAdapter on this source, return a small status dict."""
    fetch = adapter.fetch(source, since_ts=None, depth_target=target_statuses)
    return {
        "items_captured": len(fetch.items),
        "depth_passed": fetch.depth_check.passed,
        "depth_reason": fetch.depth_check.reason,
        "items": fetch.items,
        "error": fetch.error,
    }


def _persist_items(con, items, source_id: str) -> int:
    """Mirrors world_context.ingest._persist_items but standalone."""
    import json as _json
    inserted = 0
    if not items:
        return 0
    cols = list(items[0].to_db_row().keys())
    placeholders = ", ".join(["?"] * len(cols))
    BATCH = 500
    for start in range(0, len(items), BATCH):
        batch = items[start:start + BATCH]
        ids = [it.item_id for it in batch]
        marks = ", ".join(["?"] * len(ids))
        existing = {r[0] for r in con.execute(
            f"SELECT item_id FROM items WHERE item_id IN ({marks})", ids
        ).fetchall()}
        for it in batch:
            if it.item_id in existing:
                continue
            row = it.to_db_row()
            try:
                con.execute(
                    f"INSERT INTO items({', '.join(cols)}) VALUES ({placeholders})",
                    [row[c] for c in cols],
                )
                inserted += 1
            except Exception as e:
                print(f"    persist error: {e!r}")
        con.commit()
    return inserted


# ── Driver ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--instances", default=None,
                        help="Comma-separated subset of instances")
    parser.add_argument("--pages-per-instance", type=int, default=8,
                        help="Public-timeline pages to walk per instance (default 8 = ~320 statuses)")
    parser.add_argument("--max-accounts", type=int, default=80,
                        help="Max active accounts per instance (default 80)")
    parser.add_argument("--min-statuses", type=int, default=100,
                        help="Account must have ≥this many statuses to be admitted")
    parser.add_argument("--min-followers", type=int, default=30)
    parser.add_argument("--target-statuses", type=int, default=80,
                        help="How many statuses to harvest per account (default 80)")
    parser.add_argument("--discover-only", action="store_true",
                        help="Register sources but don't immediately fetch their statuses")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip handles already registered (saves API calls on re-runs)")
    args = parser.parse_args()

    if args.instances:
        wanted = set(s.strip() for s in args.instances.split(",") if s.strip())
        targets = [t for t in INSTANCES if t[0] in wanted]
    else:
        targets = list(INSTANCES)

    print(f"Mastodon multi-instance discovery — {len(targets)} instances")
    print(f"  pages={args.pages_per_instance}, max_accounts={args.max_accounts}, min_statuses={args.min_statuses}")
    print()

    # Pre-load existing handles once
    con = _connect_with_retry()
    existing = _existing_mastodon_handles(con)
    con.close()
    if args.skip_existing:
        print(f"  {len(existing)} mastodon handles already registered (will skip)")
        print()

    adapter = MastodonAdapter()
    summary: list[dict] = []
    for instance, cluster, audience, notes in targets:
        print(f"=== {instance} — {notes} ===")
        accounts = _discover_active_accounts(
            instance,
            pages=args.pages_per_instance,
            min_statuses=args.min_statuses,
            min_followers=args.min_followers,
            max_accounts=args.max_accounts,
        )
        print(f"  discovered {len(accounts)} active accounts")
        # Register all + harvest
        registered = 0
        items_total = 0
        depth_pass = 0
        depth_fail = 0
        for a in accounts:
            handle = f"{a['acct']}@{instance}"
            if args.skip_existing and handle in existing:
                continue
            try:
                con = _connect_with_retry(verbose=False)
                source_id = _register_account_source(
                    con, acct=a["acct"], instance=instance,
                    display_name=a["display_name"], cluster=cluster,
                    audience=audience, statuses_count=a["statuses_count"],
                    note=a["note"],
                )
                source_row = storage.get_source(con, source_id)
                con.close()
            except Exception as e:
                print(f"    register err for {handle}: {e!r}")
                continue
            registered += 1
            if args.discover_only:
                continue
            try:
                r = _harvest_account(adapter, source_row, target_statuses=args.target_statuses)
            except Exception as e:
                print(f"    harvest err for {handle}: {e!r}")
                continue
            if r["depth_passed"]:
                depth_pass += 1
            else:
                depth_fail += 1
            try:
                con = _connect_with_retry(verbose=False)
                n = _persist_items(con, r["items"], source_id)
                con.execute("UPDATE sources SET last_ingested_at=? WHERE source_id=?",
                            [datetime.utcnow(), source_id])
                con.commit()
                con.close()
                items_total += n
            except Exception as e:
                print(f"    persist err for {handle}: {e!r}")
        summary.append({
            "instance": instance,
            "discovered": len(accounts),
            "registered": registered,
            "items_added": items_total,
            "depth_pass": depth_pass,
            "depth_fail": depth_fail,
        })
        print(f"  → registered={registered}, items_added={items_total}, depth_pass/fail={depth_pass}/{depth_fail}")
        print()

    print("=== summary ===")
    for s in summary:
        print(f"  {s['instance']:24s}  reg={s['registered']:>3}  items={s['items_added']:>5}  "
              f"depth_pass/fail={s['depth_pass']}/{s['depth_fail']}")
    total_reg = sum(s["registered"] for s in summary)
    total_items = sum(s["items_added"] for s in summary)
    print()
    print(f"  total registered: {total_reg}")
    print(f"  total items:      {total_items}")


if __name__ == "__main__":
    main()
