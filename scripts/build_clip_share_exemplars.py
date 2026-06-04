"""Curate clip_share genre exemplars for the platform voice corpus.

Phase C of the clip-share realism overhaul. The voice corpus had ZERO rows
with genre='clip_share', so the friction prompt's per-genre exemplar fetch
fell back to generic 'take' / 'reaction' rows — biasing the model toward
standalone-zinger shapes that don't match how real Tech-Twitter accounts
share podcast clips.

Source: data/eval/twitter_author_timelines_2026-04-30.jsonl — 124 tweets
with attached video media from a curated set of authors. We classify each
as one of:

  - ATTRIBUTED_LEDE: third-person attribution naming the speaker, optionally
    with a short verbatim quote. Real-world example:
      "🚨 REPORTER: How worried are you about another assassination attempt?
       TRUMP: 'I don't think about it at all.' …"

  - PIVOT: stance/claim line about a clip, no first-person involvement
    claim. Real-world example:
      "whenever someone speaks in frameworks or jargon like porter or
       whatever, it's cringy af"

  - MICRO_REACTION: ≤40-char reaction depending on the clip.

  - DROP: creator-side ("we discussed", "I had X on", "tomorrow on the pod"),
    product demo ("my game", "I generated a new model"), or off-topic.

We INTENTIONALLY drop creator-side shapes because the personas in our
simulator are CONSUMERS of clips, not creators. Including "we discussed X"
exemplars would reinforce the fake-first-person failure mode the user
explicitly wants to avoid.

Usage:
  python scripts/build_clip_share_exemplars.py --dry-run     # classify, print
  python scripts/build_clip_share_exemplars.py               # classify + insert
  python scripts/build_clip_share_exemplars.py --limit 30    # cap candidates
  python scripts/build_clip_share_exemplars.py --wipe        # clear existing
                                                              clip_share rows
                                                              before inserting

Idempotent on corpus_id (a stable hash of author + tweet_id) — re-runs are
safe and update existing rows.
"""

from __future__ import annotations
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from world_context import storage, config  # noqa: E402
from world_context.sim import platform_identity as pid  # noqa: E402
from world_context.sim.voice_corpus import init_schema  # noqa: E402

TIMELINE_PATH = ROOT / "data" / "eval" / "twitter_author_timelines_2026-04-30.jsonl"


# ── Heuristic pre-filter ──────────────────────────────────────────────────────

# These signals strongly indicate creator-side framing — drop before LLM call.
CREATOR_SIGNALS = (
    "we discussed",
    "we spoke",
    "we got into",
    "we talked",
    "we covered",
    "we hopped on",
    "i had",  # "i had @x on"
    "on this episode",
    "in this episode",
    "tomorrow on ",
    "this week on ",
    "next week on ",
    "new episode",
    "our latest episode",
    "out now on",
    "drops tomorrow",
    "dropping tomorrow",
    "subscribe to",
    "in this convo",
    "my podcast",
    "my pod",
)

# Product-demo / personal-update tells.
DEMO_SIGNALS = (
    "my drone",
    "my game",
    "my project",
    "my app",
    "my soldier",
    "i generated",
    "i added",
    "added ",      # leading "Added X to my Y" pattern
    "vibejam",
    "vibe jam",
    "i built",
    "i made",
    "today i shipped",
)


def _heuristic_keep(text: str) -> bool:
    s = text.lower()
    if any(sig in s for sig in CREATOR_SIGNALS):
        return False
    # demo signals are checked at line-start to avoid false positives ("X
    # added to Y" in third-person prose is fine)
    first_50 = s[:80]
    if any(sig in first_50 for sig in DEMO_SIGNALS):
        return False
    # Skip pure-reply chains and empty tweets
    if not text or len(text) < 10:
        return False
    return True


# ── LLM classifier ────────────────────────────────────────────────────────────

CLASSIFIER_PROMPT = """You are classifying a Twitter post that has a video clip attached. We are
building an exemplar corpus for an AI agent that needs to write GOOD examples
of how real Twitter users share podcast/video clips of OTHER PEOPLE talking.
The agent is a CONSUMER of clips, not a creator.

Classify the post into ONE of:

  ATTRIBUTED_LEDE — third-person attribution: names a speaker (or quotes
    them) and frames what they say. The post is about WHAT SOMEONE ELSE
    SAID. Examples:
      "🚨 BREAKING: Trump says X. 'verbatim quote'"
      "Greg Gutfeld: 'verbatim quote about media'"
      "Pete Hegseth on what's wrong with the diversity mantra"

  PIVOT — sharp stance/claim line about a topic the clip discusses,
    no first-person involvement claim. Stands alone as an opinion.
    Examples:
      "whenever someone speaks in frameworks like porter, it's cringy af"
      "vibe coding is a fun demo but the bottleneck is figuring out what
       you actually want"

  MICRO_REACTION — short (≤50 char) reaction depending on the clip.
    Examples: "called it", "this aged well", "lol of course"

  DROP — any of these creator-side / off-topic shapes:
    - "we discussed / we spoke / I had X on" — speaker IS the host/creator
    - "tomorrow on the pod / new episode / subscribe" — promo/marketing
    - "I generated / I added / my game / my project" — personal demo
    - Pure product showcase, sales pitch, or self-promo
    - Anything where the poster is talking about themselves doing the thing

Return JSON ONLY: {{"label": "ATTRIBUTED_LEDE" | "PIVOT" | "MICRO_REACTION" | "DROP", "why": "<one short sentence>"}}

Author: @{handle}
Post text:
\"\"\"
{text}
\"\"\"
"""


def _classify_one(text: str, handle: str) -> dict:
    """One classifier call. Returns {label, why}; defaults to DROP on errors."""
    cfg = config.settings()
    if not cfg.deepseek_api_key:
        return {"label": "DROP", "why": "no deepseek key"}

    import httpx
    payload = {
        "model": "deepseek-chat",
        "messages": [{
            "role": "user",
            "content": CLASSIFIER_PROMPT.format(handle=handle, text=text[:1500]),
        }],
        "max_tokens": 200,
        "temperature": 0.2,
        "response_format": {"type": "json_object"},
    }
    try:
        r = httpx.post(
            "https://api.deepseek.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {cfg.deepseek_api_key}"},
            json=payload,
            timeout=60,
        )
        r.raise_for_status()
        data = r.json()
        content = data["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        label = (parsed.get("label") or "").upper()
        if label not in {"ATTRIBUTED_LEDE", "PIVOT", "MICRO_REACTION", "DROP"}:
            return {"label": "DROP", "why": f"bad label: {label!r}"}
        return {"label": label, "why": (parsed.get("why") or "")[:200]}
    except Exception as e:
        return {"label": "DROP", "why": f"classifier error: {e!r}"[:200]}


# ── Corpus insert ─────────────────────────────────────────────────────────────

def _synthesize_corpus_id(handle: str, tweet_id: str) -> tuple[str, str]:
    """(item_id, corpus_id). The voice corpus schema requires both; we
    don't have these in the items table so we synthesize stable IDs from
    the (handle, tweet_id) pair."""
    h = hashlib.sha1(f"clip_share_exemplar:{handle}:{tweet_id}".encode()).hexdigest()[:24]
    item_id = f"clipshare:{handle}:{tweet_id}"
    corpus_id = f"pvc:clipshare:{h}"
    return item_id, corpus_id


def _length_class(n: int) -> str:
    return pid.length_class_for(n)


def _quality_band(favs: int | None) -> str:
    return pid.quality_band_for(favs or 0)


def _insert_row(con, *, handle: str, tweet_id: str, body: str,
                  favorite_count: int, retweet_count: int, reply_count: int,
                  quote_count: int, view_count: int, published_at: str | None,
                  topical_cluster: str | None) -> None:
    item_id, corpus_id = _synthesize_corpus_id(handle, tweet_id)
    body_clean = body.strip()
    n_chars = len(body_clean)
    length_class = _length_class(n_chars)
    quality_band = _quality_band(favorite_count)

    # Idempotent upsert. The sqlite-style ON CONFLICT works in DuckDB too.
    con.execute(
        """
        INSERT INTO platform_voice_corpus(
            corpus_id, item_id, author_handle, body, length_chars, length_class,
            favorite_count, retweet_count, reply_count, quote_count, view_count,
            is_reply, quality_band, topical_cluster, published_at, genre
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'clip_share')
        ON CONFLICT(corpus_id) DO UPDATE SET
            body = excluded.body,
            length_chars = excluded.length_chars,
            length_class = excluded.length_class,
            favorite_count = excluded.favorite_count,
            retweet_count = excluded.retweet_count,
            quality_band = excluded.quality_band,
            published_at = excluded.published_at,
            genre = 'clip_share'
        """,
        [corpus_id, item_id, handle, body_clean, n_chars, length_class,
         favorite_count, retweet_count, reply_count, quote_count, view_count,
         False, quality_band, topical_cluster, published_at],
    )


# ── Driver ────────────────────────────────────────────────────────────────────

def _load_video_tweets(limit: int | None) -> list[dict]:
    out = []
    for line in open(TIMELINE_PATH):
        d = json.loads(line)
        media = d.get("media") or {}
        if not (isinstance(media, dict) and "video" in media):
            continue
        text = (d.get("text") or "").strip()
        if not text or text.startswith("RT @"):
            continue
        out.append(d)
    if limit:
        out = out[:limit]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--wipe", action="store_true",
                    help="Delete existing clip_share rows before inserting")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    config.load_env()
    init_schema()

    tweets = _load_video_tweets(args.limit)
    print(f"Loaded {len(tweets)} video tweets")

    # Heuristic pre-filter — drops creator-side / demo signals cheaply.
    candidates = [t for t in tweets if _heuristic_keep(t.get("text") or "")]
    n_dropped_h = len(tweets) - len(candidates)
    print(f"Heuristic pre-filter: kept {len(candidates)}, dropped {n_dropped_h}")

    # LLM classifier on each surviving candidate.
    classified: list[tuple[dict, dict]] = []
    counts = {"ATTRIBUTED_LEDE": 0, "PIVOT": 0, "MICRO_REACTION": 0, "DROP": 0}
    for i, d in enumerate(candidates, 1):
        text = d.get("text") or ""
        handle = d.get("_enrichment_handle", "?")
        verdict = _classify_one(text, handle)
        counts[verdict["label"]] = counts.get(verdict["label"], 0) + 1
        classified.append((d, verdict))
        if args.verbose:
            print(f"  [{i}/{len(candidates)}] @{handle:20s} {verdict['label']:18s} {text[:60]!r}")

    print()
    print("Classifier results:")
    for k, v in counts.items():
        print(f"  {k}: {v}")

    keepers = [(d, v) for (d, v) in classified
                if v["label"] in ("ATTRIBUTED_LEDE", "PIVOT", "MICRO_REACTION")]
    print(f"\n{len(keepers)} kept for insertion as clip_share exemplars")

    if not args.dry_run:
        with storage.connect() as con:
            if args.wipe:
                con.execute("DELETE FROM platform_voice_corpus WHERE genre = 'clip_share'")
                print("(wiped existing clip_share rows)")
            for d, v in keepers:
                handle = d.get("_enrichment_handle", "anon")
                tweet_id = str(d.get("tweet_id", ""))
                body = d.get("text") or ""
                # Tags
                created_at = d.get("created_at")
                published_at = None
                if created_at:
                    try:
                        published_at = datetime.strptime(
                            created_at, "%a %b %d %H:%M:%S +0000 %Y"
                        ).replace(tzinfo=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
                    except Exception:
                        published_at = None
                _insert_row(
                    con,
                    handle=handle,
                    tweet_id=tweet_id,
                    body=body,
                    favorite_count=int(d.get("favorites") or 0),
                    retweet_count=int(d.get("retweets") or 0),
                    reply_count=int(d.get("replies") or 0),
                    quote_count=int(d.get("quotes") or 0),
                    view_count=int(d.get("views") or 0),
                    published_at=published_at,
                    topical_cluster=None,  # curated tech-twitter, no cluster
                )
            con.commit()

        # Final stats
        with storage.connect(read_only=True) as con:
            n = con.execute("SELECT COUNT(*) FROM platform_voice_corpus WHERE genre='clip_share'").fetchone()[0]
            print(f"\nplatform_voice_corpus.clip_share: {n} rows")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
