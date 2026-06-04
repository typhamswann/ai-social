"""
Platform voice corpus — change 1 of the Stage 4-5 refactor.

Real human voice on a platform = Identity × Medium × Context. The current generator
conditions on Identity (persona docs) and Context (per-day stream); Medium is unmodelled,
so drafts inherit the source-platform's voice (HN, Reddit, Substack). Fixing this requires
a curated corpus of high-quality content from the simulated platform itself, retrievable
at generation-time and conditioned on per-item topic.

This module:

  1. Defines the `platform_voice_corpus` DuckDB table.
  2. Builds the corpus from `items` per `platform_identity.py` rules.
  3. Provides retrieval helpers for prompts (topic-matched + diverse exemplars,
     per-author voice anchors).

The corpus rows are content-only — no embeddings duplicated; we look up
`item_embeddings` at retrieval time when semantic match is wanted.

Run: python -m world_context.sim.voice_corpus build
     python -m world_context.sim.voice_corpus stats
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass

from .. import storage
from . import platform_identity as pid


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS platform_voice_corpus (
    corpus_id          TEXT PRIMARY KEY,        -- 'pvc:' + item_id
    item_id            TEXT NOT NULL,           -- FK -> items.item_id
    author_handle      TEXT,
    body               TEXT NOT NULL,
    length_chars       INTEGER,
    length_class       TEXT,                    -- short | medium | long
    favorite_count     INTEGER,
    retweet_count      INTEGER,
    reply_count        INTEGER,
    quote_count        INTEGER,
    view_count         INTEGER,
    is_reply           BOOLEAN,
    quality_band       TEXT,                    -- quiet_good | mid | strong | viral
    topical_cluster    TEXT,                    -- source-level cluster (NULL = curated tech-twitter)
    published_at       TIMESTAMP,
    genre              TEXT,                    -- filled by change 3 — initially NULL
    selected_at        TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS pvc_cluster_idx        ON platform_voice_corpus(topical_cluster);
CREATE INDEX IF NOT EXISTS pvc_quality_idx        ON platform_voice_corpus(quality_band);
CREATE INDEX IF NOT EXISTS pvc_length_idx         ON platform_voice_corpus(length_class);
CREATE INDEX IF NOT EXISTS pvc_author_idx         ON platform_voice_corpus(author_handle);
CREATE INDEX IF NOT EXISTS pvc_published_idx      ON platform_voice_corpus(published_at);
"""


def init_schema() -> None:
    with storage.connect() as con:
        con.execute(SCHEMA_SQL)
        con.commit()


# ── Build ──────────────────────────────────────────────────────────────────────

@dataclass
class BuildStats:
    candidates_pre_dedup: int = 0
    candidates_post_author_cap: int = 0
    written: int = 0
    by_cluster: dict = None
    by_band: dict = None
    by_length: dict = None
    n_authors: int = 0


def _candidate_query() -> str:
    cluster_list = ", ".join(f"'{c}'" for c in pid.INCLUDE_CLUSTERS)
    null_branch = "OR s.topical_cluster IS NULL" if pid.INCLUDE_NULL_CLUSTER else ""
    rt_branch = (
        "AND json_extract_string(i.metrics, '$.isRetweet') = 'false'"
        if pid.EXCLUDE_RETWEETS else ""
    )
    return f"""
    SELECT
      i.item_id,
      i.author_handle,
      i.body,
      length(i.body)                                                                   AS length_chars,
      TRY_CAST(json_extract_string(i.metrics, '$.favoriteCount') AS INT)               AS favorite_count,
      TRY_CAST(json_extract_string(i.metrics, '$.retweetCount')  AS INT)               AS retweet_count,
      TRY_CAST(json_extract_string(i.metrics, '$.replyCount')    AS INT)               AS reply_count,
      TRY_CAST(json_extract_string(i.metrics, '$.quoteCount')    AS INT)               AS quote_count,
      TRY_CAST(json_extract_string(i.metrics, '$.viewCount')     AS INT)               AS view_count,
      (json_extract_string(i.metrics, '$.isReply') = 'true')                           AS is_reply,
      s.topical_cluster                                                                AS topical_cluster,
      i.published_at
    FROM items i
    JOIN sources s USING(source_id)
    WHERE s.platform = 'twitter'
      AND length(i.body) BETWEEN {pid.MIN_BODY_LEN} AND {pid.MAX_BODY_LEN}
      {rt_branch}
      AND i.published_at >= TIMESTAMP '{pid.MIN_RECENCY_ISO}'
      AND TRY_CAST(json_extract_string(i.metrics, '$.favoriteCount') AS INT) >= {pid.MIN_FAVORITE_COUNT}
      AND (s.topical_cluster IN ({cluster_list}) {null_branch})
      AND s.topical_cluster IS DISTINCT FROM 'sports_games'
      AND s.topical_cluster IS DISTINCT FROM 'pop_culture'
      AND s.topical_cluster IS DISTINCT FROM 'locale'
    """


def build_corpus(*, target_size: int = pid.TARGET_CORPUS_SIZE,
                 max_per_author: int = pid.MAX_ITEMS_PER_AUTHOR,
                 wipe_existing: bool = True,
                 seed: int = 17) -> BuildStats:
    """
    Build the platform voice corpus.

    Strategy:
      1. Pull all candidates that pass the platform_identity filters.
      2. Group by author. Cap each author to `max_per_author`, taking that author's
         top-engagement items (so big accounts are present but don't drown the corpus).
      3. Stratify across (cluster × quality_band × length_class) by random sampling
         within strata to keep diversity. Pull until we hit target_size or run dry.

    The result is deterministic given `seed`.
    """
    init_schema()
    rng = random.Random(seed)
    stats = BuildStats(by_cluster={}, by_band={}, by_length={})

    with storage.connect() as con:
        if wipe_existing:
            con.execute("DELETE FROM platform_voice_corpus")

        rows = con.execute(_candidate_query()).fetchall()
        cols = [d[0] for d in con.description]
        candidates = [dict(zip(cols, r)) for r in rows]
        stats.candidates_pre_dedup = len(candidates)

        # Decorate with derived fields
        for c in candidates:
            c["length_class"] = pid.length_class_for(int(c["length_chars"] or 0))
            c["quality_band"] = pid.quality_band_for(int(c["favorite_count"] or 0))

        # Per-author cap with band stratification.
        # The previous logic (top-N by favoriteCount per author) stripped
        # ordinary/quiet_good tweets from popular authors — Karpathy's "naked
        # epigram" viral posts crowded out his everyday mid-engagement tweets.
        # Now we cap PER (author, band) at ⌈cap / n_bands⌉, then top up to the
        # author's overall cap with the highest-engagement leftovers. This
        # preserves each author's voice across the engagement spectrum.
        by_author: dict[str, list[dict]] = {}
        for c in candidates:
            by_author.setdefault(c["author_handle"] or "", []).append(c)
        n_bands = len(pid.QUALITY_BANDS)
        per_band_cap = max(1, max_per_author // n_bands + (1 if max_per_author % n_bands else 0))
        capped = []
        for handle, items in by_author.items():
            items.sort(key=lambda x: int(x["favorite_count"] or 0), reverse=True)
            band_buckets: dict[str, list[dict]] = {}
            for it in items:
                band_buckets.setdefault(it["quality_band"], []).append(it)
            kept_ids: set[str] = set()
            kept: list[dict] = []
            # First pass: top-(per_band_cap) from each band
            for band_items in band_buckets.values():
                for it in band_items[:per_band_cap]:
                    kept.append(it)
                    kept_ids.add(it["item_id"])
            # Second pass: fill any remaining headroom with highest-engagement
            # leftovers (rare; happens when the author lacks items in some bands).
            remaining = max_per_author - len(kept)
            if remaining > 0:
                for it in items:
                    if it["item_id"] in kept_ids:
                        continue
                    kept.append(it)
                    kept_ids.add(it["item_id"])
                    remaining -= 1
                    if remaining <= 0:
                        break
            capped.extend(kept[:max_per_author])
        stats.candidates_post_author_cap = len(capped)
        stats.n_authors = len([h for h, items in by_author.items() if items])

        # Stratified sample across (cluster × band × length). We bucket, then round-robin
        # sample one item per bucket per pass until we hit target or buckets empty.
        def bucket_key(c):
            return (c.get("topical_cluster") or "_curated_", c["quality_band"], c["length_class"])

        buckets: dict[tuple, list[dict]] = {}
        for c in capped:
            buckets.setdefault(bucket_key(c), []).append(c)
        for items in buckets.values():
            rng.shuffle(items)

        chosen: list[dict] = []
        bucket_keys = list(buckets.keys())
        rng.shuffle(bucket_keys)
        while len(chosen) < target_size:
            progressed = False
            for k in bucket_keys:
                if buckets[k]:
                    chosen.append(buckets[k].pop())
                    progressed = True
                    if len(chosen) >= target_size:
                        break
            if not progressed:
                break

        # Write
        for c in chosen:
            con.execute(
                """INSERT INTO platform_voice_corpus
                       (corpus_id, item_id, author_handle, body, length_chars, length_class,
                        favorite_count, retweet_count, reply_count, quote_count, view_count,
                        is_reply, quality_band, topical_cluster, published_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(corpus_id) DO UPDATE SET
                       favorite_count = excluded.favorite_count,
                       retweet_count  = excluded.retweet_count,
                       reply_count    = excluded.reply_count""",
                [
                    f"pvc:{c['item_id']}",
                    c["item_id"],
                    c["author_handle"],
                    c["body"],
                    c["length_chars"],
                    c["length_class"],
                    c["favorite_count"],
                    c["retweet_count"],
                    c["reply_count"],
                    c["quote_count"],
                    c["view_count"],
                    bool(c.get("is_reply")),
                    c["quality_band"],
                    c.get("topical_cluster"),
                    c["published_at"],
                ],
            )
            stats.by_cluster[c.get("topical_cluster") or "_curated_"] = (
                stats.by_cluster.get(c.get("topical_cluster") or "_curated_", 0) + 1
            )
            stats.by_band[c["quality_band"]] = stats.by_band.get(c["quality_band"], 0) + 1
            stats.by_length[c["length_class"]] = stats.by_length.get(c["length_class"], 0) + 1
        stats.written = len(chosen)
        con.commit()

    return stats


# ── Source → topical_cluster cache ─────────────────────────────────────────────
#
# Stage 3 streams carry numeric HDBSCAN cluster IDs in `clusters`, but the corpus
# is keyed by source-level `topical_cluster` text labels (ai_ml, software_eng, …).
# The cleanest mapping at generation time is item.source_id → sources.topical_cluster,
# which we cache so we don't hit the DB on every decide() call.

_source_cluster_cache: dict[str, str | None] = {}


def warm_source_cluster_cache() -> None:
    """Pre-load the entire source_id → topical_cluster map. Call this before opening
    a long-lived write connection, since DuckDB rejects mixed read-only / read-write
    connections to the same file. Idempotent."""
    if _source_cluster_cache:
        return
    with storage.connect(read_only=True) as con:
        for sid, cluster in con.execute(
            "SELECT source_id, topical_cluster FROM sources"
        ).fetchall():
            _source_cluster_cache[sid] = cluster


def source_cluster(source_id: str | None) -> str | None:
    """Return the source-level topical_cluster text label (e.g. 'ai_ml') for a given
    source_id, or None if the source has NULL cluster (e.g. curated tech-twitter
    handles) or doesn't exist."""
    if not source_id:
        return None
    if source_id not in _source_cluster_cache:
        # Cache miss — try to populate. If a write connection is already open this
        # will raise; callers in that situation should call warm_source_cluster_cache
        # up-front. Surface the failure as None so generation falls back to topic-
        # agnostic exemplars rather than crashing.
        try:
            with storage.connect(read_only=True) as con:
                r = con.execute(
                    "SELECT topical_cluster FROM sources WHERE source_id = ?", [source_id]
                ).fetchone()
            _source_cluster_cache[source_id] = (r[0] if r else None)
        except Exception:
            _source_cluster_cache[source_id] = None
    return _source_cluster_cache[source_id]


# ── Retrieval ──────────────────────────────────────────────────────────────────

def get_platform_voice_exemplars(
    *,
    n: int = 8,
    topical_clusters: list[str] | None = None,
    length_class: str | None = None,
    quality_bands: list[str] | None = None,
    exclude_authors: list[str] | None = None,
    genre: str | None = None,
    seed: int | None = None,
) -> list[dict]:
    """
    Retrieve exemplars for a generation prompt.

    The retrieval policy is deliberately simple and conservative:

      - Hard-filter by length_class if requested (a one-line reply prompt should NOT
        get long-take exemplars).
      - Soft-prefer topical_clusters: take ~70% of `n` from matching clusters and
        ~30% from anywhere (to keep tonal range — Tech-Twitter is not just AI).
      - Stratify across quality_bands so the model sees viral, mid, and quiet-good
        examples — not only top dunks. The default mix includes the `long_tail`
        band (0-10 favorites) which is the modal real tweet.
      - Diversify authors: don't return >1 per author.
      - Genre-stratify (item #7): when `genre` is given, prefer corpus rows
        classified as that genre. Falls through to other genres only if the
        matching pool is too thin (the model needs at least a few exemplars to
        triangulate). This is the single biggest fix for the analyst-aphorism
        collapse — a `reaction` generation should see ONLY real reactions.

    Returns rows ordered by quality_band desc then favorite_count desc.
    """
    rng = random.Random(seed)

    if not quality_bands:
        # Default mix includes 'long_tail' (0-10 favorites) and 'ordinary' (10-50)
        # so the model sees what NORMAL tweets look like, not only quotable ones.
        # Without the long_tail band the corpus is biased toward "trying to be
        # viral" — which is what produces the LLM-shaped output.
        quality_bands = ["long_tail", "ordinary", "quiet_good", "mid", "strong", "viral"]

    where = ["1=1"]
    params: list = []
    if length_class:
        where.append("length_class = ?")
        params.append(length_class)
    if exclude_authors:
        marks = ", ".join(["?"] * len(exclude_authors))
        where.append(f"author_handle NOT IN ({marks})")
        params.extend(exclude_authors)

    sql_base = (
        "SELECT corpus_id, item_id, author_handle, body, length_chars, length_class, "
        "favorite_count, quality_band, topical_cluster, published_at, is_reply, genre "
        "FROM platform_voice_corpus WHERE " + " AND ".join(where)
    )

    # Genre-stratification: build a parallel pool of corpus rows whose `genre`
    # column matches. We FIRST try to satisfy the request from this pool;
    # fall back to the full pool only when the genre pool is too thin.
    genre_filter_sql = ""
    genre_params: list = []
    if genre:
        genre_filter_sql = " AND genre = ?"
        genre_params = [genre]

    with storage.connect(read_only=True) as con:
        # Topic-matched pool (with optional genre filter applied first)
        topic_rows = []
        topic_rows_genre = []
        if topical_clusters:
            cluster_marks = ", ".join(["?"] * len(topical_clusters))
            topic_sql = sql_base + f" AND (topical_cluster IN ({cluster_marks}) OR topical_cluster IS NULL)"
            if genre:
                topic_rows_genre = con.execute(
                    topic_sql + genre_filter_sql,
                    params + list(topical_clusters) + genre_params,
                ).fetchall()
            topic_rows = con.execute(topic_sql, params + list(topical_clusters)).fetchall()
        else:
            if genre:
                topic_rows_genre = con.execute(
                    sql_base + genre_filter_sql, params + genre_params,
                ).fetchall()
            topic_rows = con.execute(sql_base, params).fetchall()
        cols = [d[0] for d in con.description]
        topic_pool = [dict(zip(cols, r)) for r in topic_rows]
        topic_pool_genre = [dict(zip(cols, r)) for r in topic_rows_genre]

        # Anywhere pool (already covered by topic_pool if no clusters given)
        any_pool: list[dict] = []
        any_pool_genre: list[dict] = []
        if topical_clusters:
            if genre:
                any_pool_genre = [dict(zip(cols, r))
                                   for r in con.execute(sql_base + genre_filter_sql,
                                                          params + genre_params).fetchall()]
            any_pool = [dict(zip(cols, r))
                         for r in con.execute(sql_base, params).fetchall()]

    if not topic_pool:
        topic_pool = any_pool
        topic_pool_genre = any_pool_genre

    # When a genre is requested AND we have enough genre-matching exemplars,
    # use ONLY those. The model needs ≥3 exemplars to triangulate; below that
    # we fall back to the broad pool (better to triangulate-on-mixed than to
    # fixate on 1-2 genre-matches).
    GENRE_MIN_POOL = 3
    if genre and len(topic_pool_genre) >= GENRE_MIN_POOL:
        topic_pool = topic_pool_genre
        # Bias the fallback any_pool similarly when present
        if any_pool_genre and len(any_pool_genre) >= 1:
            any_pool = any_pool_genre

    def stratified_sample(pool: list[dict], k: int) -> list[dict]:
        if not pool:
            return []
        by_band = {b: [] for b in quality_bands}
        for r in pool:
            if r["quality_band"] in by_band:
                by_band[r["quality_band"]].append(r)
        for items in by_band.values():
            rng.shuffle(items)
        out: list[dict] = []
        bands = [b for b in quality_bands if by_band[b]]
        if not bands:
            return rng.sample(pool, min(k, len(pool)))
        seen_authors: set[str] = set()
        while len(out) < k and any(by_band[b] for b in bands):
            for b in bands:
                if not by_band[b]:
                    continue
                while by_band[b]:
                    cand = by_band[b].pop()
                    if (cand.get("author_handle") or "") in seen_authors:
                        continue
                    out.append(cand)
                    seen_authors.add(cand.get("author_handle") or "")
                    break
                if len(out) >= k:
                    break
        return out[:k]

    if topical_clusters and any_pool:
        n_topic = max(1, int(round(n * 0.7)))
        n_any = n - n_topic
        topic_picks = stratified_sample(topic_pool, n_topic)
        chosen_ids = {r["corpus_id"] for r in topic_picks}
        any_filtered = [r for r in any_pool if r["corpus_id"] not in chosen_ids]
        any_picks = stratified_sample(any_filtered, n_any)
        out = topic_picks + any_picks
    else:
        out = stratified_sample(topic_pool, n)

    _band_order = ("viral", "strong", "mid", "quiet_good", "ordinary", "long_tail")
    out.sort(key=lambda r: (
        _band_order.index(r["quality_band"]) if r["quality_band"] in _band_order else 9,
        -(r["favorite_count"] or 0),
    ))
    return out


def render_exemplars_for_prompt(rows: list[dict]) -> str:
    """Format corpus rows as a prompt block. Strips author handles to avoid
    style-leakage / encouraging the model to imitate a specific person; the model
    sees only what good content looks like, not who wrote it.

    URLs and @-mentions are PRESERVED in the body. Stripping them was making the
    exemplar pool look like "naked epigrams" with no links — which biased the
    model toward producing standalone aphorisms. Real Tech Twitter is full of
    posts like "this is great → https://t.co/xyz" or "@person: ..." and the
    model needs to see that texture.
    """
    if not rows:
        return "(no exemplars available)"
    parts: list[str] = []
    for i, r in enumerate(rows):
        body = (r["body"] or "").strip()
        marker = "REPLY" if r.get("is_reply") else "POST"
        parts.append(f"--- platform example {i+1} [{marker}, ~{r['favorite_count']} likes] ---\n{body}")
    return "\n\n".join(parts)


def stats() -> dict:
    """Quick summary of the current corpus."""
    with storage.connect(read_only=True) as con:
        n_total = con.execute("SELECT COUNT(*) FROM platform_voice_corpus").fetchone()[0]
        n_authors = con.execute("SELECT COUNT(DISTINCT author_handle) FROM platform_voice_corpus").fetchone()[0]
        by_cluster = dict(con.execute("""
            SELECT COALESCE(topical_cluster, '_curated_'), COUNT(*)
            FROM platform_voice_corpus GROUP BY 1 ORDER BY 2 DESC
        """).fetchall())
        by_band = dict(con.execute("""
            SELECT quality_band, COUNT(*) FROM platform_voice_corpus GROUP BY 1
        """).fetchall())
        by_length = dict(con.execute("""
            SELECT length_class, COUNT(*) FROM platform_voice_corpus GROUP BY 1
        """).fetchall())
        top_authors = con.execute("""
            SELECT author_handle, COUNT(*) AS n FROM platform_voice_corpus
            GROUP BY 1 ORDER BY n DESC LIMIT 10
        """).fetchall()
    return {
        "n_total": n_total,
        "n_authors": n_authors,
        "by_cluster": by_cluster,
        "by_band": by_band,
        "by_length": by_length,
        "top_authors": top_authors,
    }


# ── CLI ────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--target-size", type=int, default=pid.TARGET_CORPUS_SIZE)
    b.add_argument("--max-per-author", type=int, default=pid.MAX_ITEMS_PER_AUTHOR)
    b.add_argument("--no-wipe", action="store_true")
    sub.add_parser("stats")
    sample = sub.add_parser("sample")
    sample.add_argument("--n", type=int, default=8)
    sample.add_argument("--clusters", nargs="*", default=None)
    sample.add_argument("--length", default=None)
    args = parser.parse_args()

    if args.cmd == "build":
        s = build_corpus(target_size=args.target_size,
                         max_per_author=args.max_per_author,
                         wipe_existing=not args.no_wipe)
        print(json.dumps({
            "candidates_pre_dedup": s.candidates_pre_dedup,
            "candidates_post_author_cap": s.candidates_post_author_cap,
            "written": s.written,
            "n_authors": s.n_authors,
            "by_cluster": s.by_cluster,
            "by_band": s.by_band,
            "by_length": s.by_length,
        }, indent=2))
    elif args.cmd == "stats":
        print(json.dumps(stats(), indent=2, default=str))
    elif args.cmd == "sample":
        rows = get_platform_voice_exemplars(n=args.n, topical_clusters=args.clusters, length_class=args.length)
        print(render_exemplars_for_prompt(rows))


if __name__ == "__main__":
    main()
