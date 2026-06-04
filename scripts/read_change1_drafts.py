"""
Render a hand-readable view of the change-1 calibration output.

For each DRAFT in data/eval/change1_calibration.jsonl:
  - print persona, item, target-medium-sample count
  - print the draft
  - print voice/lexical results
  - print the closest-matching pre-change1 post (same persona) if any, for diff

Run: python -m scripts.read_change1_drafts [--only hn|reddit|twitter] [--limit N]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import duckdb

from world_context.config import DUCKDB_PATH


CALIB_PATH = Path("data/eval/change1_calibration.jsonl")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["hn", "reddit", "twitter"], default=None,
                        help="filter to drafts from a specific source platform")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--show-pre", action="store_true",
                        help="show 1 pre-change1 post from same persona for comparison")
    args = parser.parse_args()

    if not CALIB_PATH.exists():
        print(f"missing {CALIB_PATH} — run scripts.calibrate_change1 first")
        return

    rows = [json.loads(l) for l in CALIB_PATH.read_text().splitlines() if l.strip()]
    drafts = [r for r in rows if r.get("draft")]
    if args.only:
        drafts = [r for r in drafts if (r.get("item_source") or "").startswith(f"{args.only}:")]
    if args.limit:
        drafts = drafts[: args.limit]

    print(f"# {len(drafts)} drafts (of {sum(1 for r in rows)} attempts) — sample read\n")

    pre_by_persona = {}
    if args.show_pre:
        try:
            con = duckdb.connect(str(DUCKDB_PATH), read_only=True)
            for pid, body, src in con.execute("""
                SELECT persona_id, body, triggered_by_item_id
                FROM platform_posts_pre_change1
            """).fetchall():
                pre_by_persona.setdefault(pid, []).append((body, src))
            con.close()
        except Exception as e:
            print(f"(no pre-change1 snapshot: {e!r})")

    for i, r in enumerate(drafts):
        print("─" * 78)
        print(f"[{i+1}] {r['persona_id']}  «{r['persona_title']}»")
        print(f"    target_medium_samples={r['n_target_medium_samples']}  elsewhere={r['n_elsewhere_samples']}")
        print(f"    item: {r['item_source']}  cluster_resolved={r['src_cluster_resolved']}")
        print(f"    item title: {r['item_title']}")
        if r.get("archetype_anchors"):
            anchors_str = ", ".join(
                f"{a['title'][:25]}({a['sim']})" for a in r["archetype_anchors"]
            )
            print(f"    archetype anchors: {anchors_str}")
        if r.get("item_body_snip"):
            snip = r["item_body_snip"][:160].replace("\n", " ↵ ")
            print(f"    item body: {snip}")
        print(f"\n    DRAFT  ({r['draft_len']} chars):")
        for line in (r["draft"] or "").splitlines():
            print(f"      {line}")
        vc = r.get("voice_check_verdict")
        af = r.get("voice_check_author_fit")
        mf = r.get("voice_check_medium_fit")
        la = r.get("lexical_audit", {})
        print(f"\n    voice: verdict={vc}  author_fit={af}  medium_fit={mf}")
        if r.get("voice_check_reasons"):
            for rs in r["voice_check_reasons"][:3]:
                print(f"           · {rs}")
        print(f"    lexical: passed={la.get('passed')} hits={la.get('ban_list_hits')}  burstiness={la.get('burstiness'):.2f}"
              if isinstance(la.get("burstiness"), (int, float)) else
              f"    lexical: passed={la.get('passed')} hits={la.get('ban_list_hits')}")
        # Compare against a pre-change1 sample from same persona
        if args.show_pre and r["persona_id"] in pre_by_persona:
            pre = pre_by_persona[r["persona_id"]][0]
            print(f"\n    PRE-CHANGE1 (same persona) [trig={pre[1]}]:")
            for line in (pre[0] or "").splitlines():
                print(f"      {line}")
        print()


if __name__ == "__main__":
    main()
