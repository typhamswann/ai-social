"""
Render the post-fix sim feed as a chronological timeline + per-persona summary
+ retroactive audit (every post should pass the new audit since the audit ran
during generation; this confirms the pipeline is internally consistent).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime

from world_context import storage
from world_context.engagement import voice_audit as VA
from world_context.personas.generate import PERSONA_DIR


def _persona_handle(persona_id: str) -> str:
    f = PERSONA_DIR / persona_id / "members.json"
    if not f.exists():
        return persona_id[:14]
    try:
        members = json.loads(f.read_text())
    except Exception:
        return persona_id[:14]
    if not isinstance(members, list):
        return persona_id[:14]
    for m in members:
        kh = (m or {}).get("known_handles") or {}
        if isinstance(kh, dict):
            for plat in ("twitter", "hn", "reddit", "substack", "bluesky"):
                if kh.get(plat):
                    return f"@{kh[plat]}"
    return persona_id[:14]


def _persona_title(persona_id: str) -> str:
    f = PERSONA_DIR / persona_id / "persona.md"
    if not f.exists():
        return persona_id[:14]
    for line in f.read_text().splitlines():
        if line.startswith("# Persona"):
            return line.replace("# Persona", "").lstrip(" —").strip()
    return persona_id[:14]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="2026-04-25")
    args = parser.parse_args()

    with storage.connect(read_only=True) as con:
        rows = con.execute(
            """
            SELECT post_id, persona_id, sim_date, published_at, parent_post_id,
                   item_type, body, triggered_by_item_id, voice_check, lexical_audit, metrics
            FROM platform_posts
            WHERE sim_date = ?
            ORDER BY persona_id, published_at, post_id
            """, [args.date],
        ).fetchall()

        # Engagement log totals
        eng_rows = con.execute(
            """
            SELECT post_id, action, COUNT(*) FROM engagement_log
            WHERE sim_date = ? GROUP BY 1, 2
            """, [args.date],
        ).fetchall()

        # parent (quoted) post lookup for QTs
        post_body_by_id = {r[0]: r[6] for r in rows}
        post_persona_by_id = {r[0]: r[1] for r in rows}

    if not rows:
        print(f"no platform_posts for sim_date={args.date}")
        return

    eng_by_post: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for post_id, action, n in eng_rows:
        eng_by_post[post_id][action] = n

    # Render timeline
    print("=" * 100)
    print(f"NETWORK FEED — {args.date} (post-fix pipeline)")
    print("=" * 100)
    print(f"\n{len(rows)} posts from {len(set(r[1] for r in rows))} personas\n")

    by_type = Counter(r[5] for r in rows)
    print(f"by item_type: {dict(by_type)}\n")

    by_persona = defaultdict(list)
    for r in rows:
        by_persona[r[1]].append(r)

    for persona_id, prows in sorted(by_persona.items()):
        handle = _persona_handle(persona_id)
        title = _persona_title(persona_id)
        print(f"\n{'─'*100}")
        print(f"  {handle}   ({title})   [{persona_id[:14]}]   {len(prows)} post(s)")
        print(f"{'─'*100}")
        for (post_id, _, sim_date, pub, parent, item_type,
             body, trig_id, vc, la_json, _) in prows:
            engs = eng_by_post.get(post_id, {})
            eng_summary = " ".join(f"{a}={n}" for a, n in sorted(engs.items()) if n) or "no engagement"
            label = item_type.upper()
            print(f"\n  [{label}]  voice_check={vc}  ({eng_summary})")
            if item_type == "quote" and parent:
                pbody = post_body_by_id.get(parent, "(parent missing)")
                pp_id = post_persona_by_id.get(parent, "")
                pp_handle = _persona_handle(pp_id) if pp_id else "?"
                print(f"    QUOTING {pp_handle}: {pbody[:140]}")
                print(f"    FRAMING: {body}")
            else:
                for line in body.splitlines():
                    print(f"    {line}")
            # Retroactive audit
            a = VA.audit(body)
            if not a["passed"]:
                whys = []
                if a["ban_list_hits"]: whys.append(f"ban={a['ban_list_hits']}")
                for h in a["structural_hits"]:
                    if h["severity"] == "high":
                        whys.append(f"struct/{h['name']}")
                for h in a["shape_hits"]:
                    if h["severity"] == "high":
                        whys.append(f"shape/{h['name']}")
                if a["compression_score"] >= VA.COMPRESSION_THRESHOLD:
                    whys.append(f"comp={a['compression_score']}")
                print(f"    ⚠ POST-AUDIT KILL: {' | '.join(whys)}")

    # Aggregate audit
    print(f"\n{'='*100}")
    print("RETROACTIVE AUDIT SUMMARY")
    print(f"{'='*100}")
    n_kill = 0
    for r in rows:
        a = VA.audit(r[6])
        if not a["passed"]:
            n_kill += 1
    print(f"  {n_kill}/{len(rows)} posts would fail current audit  "
          f"(should be 0 since audit ran during generation)")

    # Aggregate engagement
    n_total_eng = sum(sum(v.values()) for v in eng_by_post.values())
    eng_types = Counter()
    for v in eng_by_post.values():
        for k, n in v.items():
            eng_types[k] += n
    print(f"\n  total engagement actions: {n_total_eng}")
    for k, n in eng_types.most_common():
        print(f"    {k:10s} {n}")


if __name__ == "__main__":
    main()
