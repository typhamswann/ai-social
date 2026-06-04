"""
Score outputs from a Tier M preview sim run.

Reads platform_posts (DeepSeek output from sim_run), runs voice_audit on
every body, aggregates pass/fail rates, ban-list hits, structural hits, etc.
Reports sim cost and embed cost from the run logs.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from world_context import storage
from world_context.engagement import friction


def main():
    with storage.connect(read_only=True) as con:
        rows = con.execute(
            "SELECT post_id, persona_id, body, sim_date FROM platform_posts ORDER BY published_at"
        ).fetchall()
        n_personas_active = con.execute(
            "SELECT COUNT(DISTINCT persona_id) FROM platform_posts"
        ).fetchone()[0]
        n_engagement = con.execute("SELECT COUNT(*) FROM engagement_log").fetchone()[0]
        n_personas_total = len(list(Path("personas").iterdir()))

    print(f"Persona dirs on disk:        {n_personas_total}")
    print(f"Personas with platform_posts: {n_personas_active}")
    print(f"Total platform_posts:         {len(rows)}")
    print(f"Total engagement_log entries: {n_engagement}")
    print()

    if not rows:
        print("No platform_posts to score.")
        return

    audits = []
    for post_id, persona, body, sim_date in rows:
        a = friction.lexical_audit(body)
        audits.append({
            "post_id": post_id[:10], "persona": persona[:14], "chars": len(body),
            "passed": a.get("passed"),
            "ban_hits": len(a.get("ban_list_hits", [])),
            "structural_hits": len(a.get("structural_hits", [])),
            "shape_hits": len(a.get("shape_hits", [])),
            "compression": a.get("compression_score", 0),
            "body": body,
        })

    n = len(audits)
    n_pass = sum(1 for x in audits if x["passed"])
    print(f"VOICE AUDIT PASS RATE: {n_pass}/{n} = {100*n_pass/n:.1f}%")
    ban = sum(x["ban_hits"] for x in audits)
    struct = sum(x["structural_hits"] for x in audits)
    shape = sum(x["shape_hits"] for x in audits)
    print(f"  Total ban_hits:        {ban} (avg {ban/n:.2f}/post)")
    print(f"  Total structural_hits: {struct} (avg {struct/n:.2f}/post)")
    print(f"  Total shape_hits:      {shape} (avg {shape/n:.2f}/post)")
    avg_chars = sum(x["chars"] for x in audits) / n
    print(f"  Avg chars/post:        {avg_chars:.0f}")
    print()

    print("Sample posts (first 15):")
    for x in audits[:15]:
        flag = "PASS" if x["passed"] else f"FAIL(b={x['ban_hits']},s={x['structural_hits']})"
        body_preview = x["body"].replace("\n", " ")[:140]
        print(f"  [{flag:<13}] ({x['chars']:>3}c) {body_preview}")

    fails = [x for x in audits if not x["passed"]]
    if fails:
        print()
        print(f"Failed posts ({len(fails)}):")
        for x in fails:
            print(f"  ban={x['ban_hits']} st={x['structural_hits']} sh={x['shape_hits']} | {x['body'][:200]}")

    # Save full output
    out = {"summary": {"n_posts": n, "n_pass": n_pass, "pass_rate": n_pass/n,
                       "ban_hits_total": ban, "structural_hits_total": struct},
           "audits": [{k: v for k, v in x.items() if k != "body"} for x in audits]}
    Path("data/eval/tier_m_preview_audit.json").write_text(json.dumps(out, indent=2))
    print(f"\nSaved data/eval/tier_m_preview_audit.json")


if __name__ == "__main__":
    main()
