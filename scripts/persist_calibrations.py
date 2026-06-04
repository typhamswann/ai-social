"""
One-shot: persist the change-3 + change-5 originating drafts AND the change-4 quote
drafts into platform_posts so the webapp can render the new-quality content.

Sources:
  - data/eval/change1_calibration.jsonl   — originating drafts (change 3 + 5)
  - data/eval/change4_calibration.jsonl   — quote-with-framing drafts (change 4)

We:
  1. Read both JSONLs.
  2. Insert originating posts as item_type='post' with their genre on the side.
  3. Insert quote posts as item_type='quote' with parent_post_id linking the
     quoted post.
  4. Record engagement_log rows for cheap actions (upvote/repost/save) and
     'quote' actions, so cascade scoring picks them up.
  5. Update post metrics.

Run: python -m scripts.persist_calibrations
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from world_context import storage
from world_context.sim import cascade


CALIB_ORIGINATING = Path("data/eval/change1_calibration.jsonl")
CALIB_QUOTES      = Path("data/eval/change4_calibration.jsonl")
SIM_DATE          = "2026-04-25"


def post_id_for(persona_id: str, sim_date: str, item_type: str, seed: str) -> str:
    return hashlib.sha1(
        f"{persona_id}::{sim_date}::{item_type}::{seed}".encode()
    ).hexdigest()[:24]


def main() -> None:
    # Load originating drafts
    originating: list[dict] = []
    if CALIB_ORIGINATING.exists():
        for line in CALIB_ORIGINATING.read_text().splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            if d.get("draft"):
                originating.append(d)
    print(f"loaded {len(originating)} originating drafts")

    # Load quote drafts
    quotes: list[dict] = []
    if CALIB_QUOTES.exists():
        for line in CALIB_QUOTES.read_text().splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            if d.get("quote_draft"):
                quotes.append(d)
    print(f"loaded {len(quotes)} quote drafts")

    # Map quote drafts' "post_id" (calib3:<persona>:<item>) → the originating
    # platform_post_id we're about to write, so quote.parent_post_id resolves.
    # The change4 calib used post_id = f"calib3:{d['persona_id']}:{d['item_id']}"
    # We need to translate that back to the new platform_post_id.
    orig_post_id_by_calib_key: dict[str, str] = {}
    for d in originating:
        key = f"calib3:{d['persona_id']}:{d['item_id']}"
        seed = d.get("item_id") or d["draft"][:80]
        pid = post_id_for(d["persona_id"], SIM_DATE, "post", seed)
        orig_post_id_by_calib_key[key] = pid

    n_post = n_quote = n_eng = 0

    with storage.connect() as con:
        # 1. Originating posts
        for d in originating:
            seed = d.get("item_id") or d["draft"][:80]
            post_id = post_id_for(d["persona_id"], SIM_DATE, "post", seed)
            metrics = json.dumps({
                "upvotes": 0, "replies": 0, "reposts": 0, "quotes": 0, "saves": 0,
                "cascade_score": 0.0,
                "genre": d.get("draft_genre"),
                "voice_match": d.get("voice_check_verdict") == "match",
            })
            con.execute(
                """INSERT INTO platform_posts(post_id, persona_id, sim_date, item_type, body,
                                              triggered_by_item_id, voice_check, lexical_audit, metrics)
                   VALUES (?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(post_id) DO UPDATE SET body = excluded.body""",
                [post_id, d["persona_id"], SIM_DATE, "post", d["draft"],
                 d.get("item_id") or "", d.get("voice_check_verdict"),
                 json.dumps(d.get("lexical_audit") or {}), metrics],
            )
            n_post += 1

        # 2. Quotes — and engagement_log entries
        for d in quotes:
            quoted_calib_key = d["post_id"]   # 'calib3:<persona>:<item>'
            parent_post_id = orig_post_id_by_calib_key.get(quoted_calib_key)
            if not parent_post_id:
                # Quoted post wasn't in the originating set we persisted — skip
                continue
            engager = d["engager_id"]
            seed = quoted_calib_key + d["quote_draft"][:40]
            post_id = post_id_for(engager, SIM_DATE, "quote", seed)
            metrics = json.dumps({
                "upvotes": 0, "replies": 0, "reposts": 0, "quotes": 0, "saves": 0,
                "cascade_score": 0.0,
                "genre": d.get("quote_genre"),
                "voice_match": d.get("voice_check_verdict") == "match",
            })
            con.execute(
                """INSERT INTO platform_posts(post_id, persona_id, sim_date, item_type, body,
                                              triggered_by_item_id, parent_post_id,
                                              voice_check, lexical_audit, metrics)
                   VALUES (?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(post_id) DO UPDATE SET body = excluded.body""",
                [post_id, engager, SIM_DATE, "quote", d["quote_draft"],
                 "", parent_post_id, d.get("voice_check_verdict"),
                 json.dumps(d.get("lexical_audit") or {}), metrics],
            )
            n_quote += 1
            # Record the quote as engagement on the parent post
            cascade.record_engagement(
                con, persona_id=engager, post_id=parent_post_id,
                action="quote", sim_date=SIM_DATE,
            )
            n_eng += 1
            # Cheap actions from the same change-4 row
            for act_field, act_name in [("upvote", "upvote"), ("repost", "repost"), ("save", "save")]:
                if d.get(act_field):
                    cascade.record_engagement(
                        con, persona_id=engager, post_id=parent_post_id,
                        action=act_name, sim_date=SIM_DATE,
                    )
                    n_eng += 1
        con.commit()

    # 3. Refresh metrics so the home feed has cascade scores
    print("\nrecomputing post metrics…")
    with storage.connect() as con:
        cascade.update_all_metrics(con)
        con.commit()

    # Also: the change-4 calibration triaged 36 attempts but a lot of upvotes
    # (14) / reposts (3) / saves (4) didn't have a matching quote — they're
    # not in change4_calibration.jsonl as quote rows. Those cheap actions are
    # already recorded above only when they appear alongside a quote draft.
    # For the rest (no quote draft on that row), we DO want to record them so
    # the cascade scores and home-feed engagement counts reflect cycle-2 reality.
    print("recording cheap-action engagement rows from change-4 calibration…")
    with storage.connect() as con:
        all4 = []
        if CALIB_QUOTES.exists():
            for line in CALIB_QUOTES.read_text().splitlines():
                if line.strip():
                    all4.append(json.loads(line))
        n_cheap = 0
        for r in all4:
            if r.get("quote_draft"):
                continue  # already handled above
            quoted_calib_key = r["post_id"]
            parent_post_id = orig_post_id_by_calib_key.get(quoted_calib_key)
            if not parent_post_id:
                continue
            for act_field, act_name in [("upvote", "upvote"), ("repost", "repost"), ("save", "save")]:
                if r.get(act_field):
                    cascade.record_engagement(
                        con, persona_id=r["engager_id"], post_id=parent_post_id,
                        action=act_name, sim_date=SIM_DATE,
                    )
                    n_cheap += 1
        con.commit()
        print(f"  recorded {n_cheap} cheap engagements (upvote/repost/save)")

    with storage.connect() as con:
        cascade.update_all_metrics(con)
        con.commit()

    print(f"\npersisted {n_post} originating posts + {n_quote} quotes + {n_eng} engagement rows")


if __name__ == "__main__":
    main()
