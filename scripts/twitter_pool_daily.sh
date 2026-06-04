#!/usr/bin/env bash
# Twitter-only pool daily runner — refresh the timeline cloud for every
# persona in the pool, build streams from the cloud, run engagement.
#
# Designed to be CALLED FROM scripts/discovery_daily.sh after the main
# pipeline finishes (the shared items/sources state is up to date by then),
# OR run standalone for one-off pool runs.
#
# All paths land under the *_twitter/ siblings of the main pool's dirs:
#   personas_twitter/        — the persona pool
#   personas_twitter/<pid>/timeline_cloud/<date>.jsonl  — daily harvest
#   streams_twitter/<date>/  — derived from the cloud (1:1 mapping)
#   data/engagement_twitter/<date>/  — engagement output
#
# Run manually:
#   bash scripts/twitter_pool_daily.sh
#
# As cron (after main discovery_daily, daily at 7am UTC):
#   0 7 * * * cd /path/to/ai-social && bash scripts/twitter_pool_daily.sh \
#       >> data/eval/twitter_pool_cron.log 2>&1

set -e
cd "$(dirname "$0")/.."
source .venv/bin/activate
export PYTHONPATH=.

# ── Pool-specific paths via env vars ─────────────────────────────────────────
export PERSONA_DIR="${PERSONA_DIR:-personas_twitter}"
export STREAM_DIR="${STREAM_DIR:-streams_twitter}"
export ENGAGEMENT_DIR="${ENGAGEMENT_DIR:-data/engagement_twitter}"

# Load credentials. Preferred: `.env` at the repo root. Legacy fallback:
# spinstack_env file from the original dev workspace.
if [ -f .env ]; then
    set -a; source .env; set +a
elif [ -f "${SPINSTACK_ROOT:-$HOME/Desktop/spinstack_apps}/spinstack_env" ]; then
    set -a; source "${SPINSTACK_ROOT:-$HOME/Desktop/spinstack_apps}/spinstack_env"; set +a
fi

START_TIME=$(date +%s)
# Allow caller to override (multi-date wrapper); default to today UTC.
DATE="${SIM_DATE:-$(date -u +%Y-%m-%d)}"
LOG=data/eval/twitter_pool_daily_${DATE}.log

mkdir -p data/eval "$STREAM_DIR" "$ENGAGEMENT_DIR"

echo "=== Twitter-pool daily run — $DATE ===" | tee "$LOG"
echo "  pool dir:        $PERSONA_DIR" | tee -a "$LOG"
echo "  stream dir:      $STREAM_DIR" | tee -a "$LOG"
echo "  engagement dir:  $ENGAGEMENT_DIR" | tee -a "$LOG"

POOL_SIZE=$(find "$PERSONA_DIR" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | wc -l | tr -d ' ')
echo "  pool size:       $POOL_SIZE personas" | tee -a "$LOG"

if [ "$POOL_SIZE" -eq 0 ]; then
    echo "Empty pool — run scripts/twitter_pool_build.py first." | tee -a "$LOG"
    exit 1
fi

run() {
    local label="$1"; shift
    echo "" | tee -a "$LOG"
    echo "── $label ──" | tee -a "$LOG"
    echo "$ $*" | tee -a "$LOG"
    "$@" 2>&1 | tee -a "$LOG"
}

# 1. Timeline cloud harvest (Apify; ~$0.15/1K tweets via xquik scraper).
#    Parallel via --concurrency 12. Only fires for handles in the pool's
#    follow_graphs (built once at pool-create time + on-enrichment via the
#    powerai explicit-follows actor).
#
#    Set SKIP_TIMELINE_CLOUD=1 to skip the harvest (multi-date wrapper
#    symlinks a single existing harvest across all sim_dates because we
#    can't fetch historical Twitter data).
if [ "${SKIP_TIMELINE_CLOUD:-0}" != "1" ]; then
    # Cloud-harvest tuning (2026-05-22 update for ~95% coverage):
    #   - tweets-per-target=25 — downstream overlay samples top-30/persona,
    #     so 25 is enough; halves per-target Apify spend.
    #   - max-targets=5000 — was 800 (capped 50% coverage at $1.09/day).
    #     Bumped to 5000 to cover the long tail of follow-graph weights.
    #     With xquik's $0.00015/tweet pricing and the zero-yield blocklist
    #     auto-skipping dead accounts, expected daily cost ~$2-3.
    #   - Zero-yield blocklist lives at data/timeline_cloud/zero_yield.json
    #     and refreshes on each run. Disable via USE_ZERO_YIELD_BLOCKLIST=0.
    run "Timeline cloud harvest" \
        python -m world_context.discovery.timeline_cloud \
            --date "$DATE" --tweets-per-target "${TIMELINE_TWEETS_PER_TARGET:-25}" \
            --max-targets "${TIMELINE_MAX_TARGETS:-5000}" \
            --concurrency 12
else
    echo "" | tee -a "$LOG"
    echo "── Timeline cloud harvest — SKIPPED (SKIP_TIMELINE_CLOUD=1) ──" | tee -a "$LOG"
fi

# 2. Multi-source stream build — runs streams.build per persona to pick
#    100 items across RSS / Substack / HN / podcast / etc. according to
#    Layer 2 subscriptions. Honors STREAM_RECENCY_H / STREAM_CAPTURED_WITHIN_H
#    env vars (default 48 / 36 hours) — bump these when the main discovery
#    pipeline is stale.
run "Multi-source stream build" \
    python scripts/find_active_personas.py \
        --date "$DATE" --n 100 --workers "${STREAM_BUILD_WORKERS:-4}" \
        --top-n "$POOL_SIZE" --min-items 1 \
        --out "data/eval/twitter_pool_active_${DATE}.txt"
# workers=4 (was 8) — 8 parallel DuckDB connections against a multi-GB
# items table wedged the pool on the 2026-05-22 run. 4 finishes in ~10-15
# min and leaves headroom. Bump back to 8 via STREAM_BUILD_WORKERS=8 if
# the smaller item-table no longer triggers the issue.

# 3. Overlay timeline_cloud on top of the multi-source stream. Cloud
#    items are score-boosted to land in the top 25% of the stream so
#    they get priority for the friction prompt; articles/podcasts/etc.
#    mix in proportionally beneath. Produces a unified 150-item stream.
run "Overlay cloud onto multi-source streams" \
    python scripts/twitter_pool_streams_from_cloud.py \
        --date "$DATE" --mode overlay --cap 150

# Engagement model config (overridable via env vars before invoking).
TOP_MODEL_FLAG="${TOP_MODEL:-claude-sonnet-4-6}"
CHEAP_MODEL_FLAG="${CHEAP_MODEL:-deepseek-chat}"
VOICE_MODEL_FLAG="${VOICE_MODEL:-$TOP_MODEL_FLAG}"

# Cohort label — what the materialize step tags posts with. Defaults to
# "twitter_pool" but can be overridden (e.g. COHORT_LABEL=twitter_v6) to
# isolate experimental runs.
COHORT_LABEL="${COHORT_LABEL:-twitter_pool}"

# ── Two-pass engagement: cohort-QT preferred, cloud-QT backfill ─────────────
# Each persona's documented post_origin_dist allocates some posts to the
# `quote_tweet` bucket. The default flow would pull those QT triggers from
# the cloud pool (real twitter), producing posts that embed twitter
# screenshots. We instead run a two-pass flow that prefers QTing fellow
# cohort personas and only falls back to cloud for personas whose
# documented QT quota wasn't covered by cohort engagement.

COHORT_DIR="$ENGAGEMENT_DIR/${DATE}_cohort_${COHORT_LABEL}"
PLAIN_DIR="$ENGAGEMENT_DIR/${DATE}"

# 4. Phase A1 — post generation, NO quote_tweet / reply slots.
#    Articles, podcasts, charts, ambient text/memes only. Output:
#    data/engagement_twitter/<DATE>/<pid>.jsonl
run "Phase A1 — post generation (no QT/reply)" \
    python -m scripts.run_engagement_parallel \
        --personas "$PERSONA_DIR/_roster.txt" \
        --n "$POOL_SIZE" \
        --date "$DATE" \
        --persona-concurrency 10 \
        --item-concurrency 4 \
        --top-model "$TOP_MODEL_FLAG" \
        --cheap-model "$CHEAP_MODEL_FLAG" \
        --voice-model "$VOICE_MODEL_FLAG" \
        --ambient 2 \
        --budgeted \
        --skip-buckets quote_tweet,reply

# 5. Rename engagement dir to apply the cohort tag so materialize parses
#    it onto every post's metrics.cohort. All later phases write to the
#    same cohort dir so their output inherits the same tag.
if [ -d "$PLAIN_DIR" ] && [ ! -d "$COHORT_DIR" ]; then
    mv "$PLAIN_DIR" "$COHORT_DIR"
    echo "  renamed engagement dir: $PLAIN_DIR → $COHORT_DIR" | tee -a "$LOG"
elif [ -d "$PLAIN_DIR" ] && [ -d "$COHORT_DIR" ]; then
    mv "$PLAIN_DIR"/* "$COHORT_DIR"/ 2>/dev/null || true
    rmdir "$PLAIN_DIR" 2>/dev/null || true
    echo "  merged $PLAIN_DIR into existing $COHORT_DIR" | tee -a "$LOG"
fi

# 6. Materialize A1 so Phase B1's feed lookup sees today's drafts.
run "Materialize A1 → platform_posts" \
    python -m webapp.materialize

# 7. Phase B1 — cross-persona engagement on the A1 cohort feed.
#    Each persona walks the feed, fires upvote / save / repost / reply /
#    cohort-QT. Output: platform__<pid>.jsonl in COHORT_DIR.
#    --budgeted: per-persona Poisson budgets over interaction types
#      (likes/replies/qts/reposts) from fingerprint.interactions_per_day.
#    Sampled reply_tone per persona/date is injected into the reply prompt.
run "Phase B1 — cross-persona engagement" \
    python -m scripts.run_platform_engagement \
        --personas "$PERSONA_DIR/_roster.txt" \
        --n "$POOL_SIZE" \
        --date "$DATE" \
        --persona-concurrency 10 \
        --item-concurrency 4 \
        --max-feed-items 25 \
        --cohort "$COHORT_LABEL" \
        --budgeted \
        --top-model "$TOP_MODEL_FLAG" \
        --cheap-model "$CHEAP_MODEL_FLAG"

# 8. Re-materialize so B1 replies + cohort-QTs land in platform_posts and
#    A2's backfill computation can read them.
run "Materialize B1 → cohort replies + QTs" \
    python -m webapp.materialize

# 9. Phase A2 — QT backfill from cloud for personas whose documented
#    quote_tweet quota wasn't covered by B1 cohort-QTs.
#    Per-persona budget = expected_qts (Poisson-derived from fingerprint,
#    same seed as A1) − count of B1 cross-persona QTs by that persona.
#    Personas with shortfall=0 are skipped (no LLM cost).
#    Output: <pid>__a2.jsonl in COHORT_DIR.
run "Phase A2 — QT backfill from cloud" \
    python -m scripts.run_engagement_parallel \
        --personas "$PERSONA_DIR/_roster.txt" \
        --n "$POOL_SIZE" \
        --date "$DATE" \
        --persona-concurrency 10 \
        --item-concurrency 4 \
        --top-model "$TOP_MODEL_FLAG" \
        --cheap-model "$CHEAP_MODEL_FLAG" \
        --voice-model "$VOICE_MODEL_FLAG" \
        --budgeted \
        --only-buckets quote_tweet \
        --backfill-from-cohort "$COHORT_LABEL" \
        --backfill-max-per-persona 1 \
        --out-tag a2

# 10. Materialize A2 so B2's feed lookup sees the new backfill posts.
run "Materialize A2 → cloud-QT backfill posts" \
    python -m webapp.materialize

# 11. Phase B2 — cohort engagement on the updated feed (A1+A2 posts).
#     Triage skips items already engaged with in B1 via item-relevance
#     filter; new A2 posts get cohort upvotes/replies/QTs. Output:
#     platform__<pid>__b2.jsonl in COHORT_DIR.
#     --popularity-alpha 0.7: B1 upvotes are already materialized; bias B2's
#     upvote decisions by log(1+parent_upvotes) so the cohort distribution
#     emerges as power-law (a few posts get most likes).
run "Phase B2 — cohort engagement on A2 posts" \
    python -m scripts.run_platform_engagement \
        --personas "$PERSONA_DIR/_roster.txt" \
        --n "$POOL_SIZE" \
        --date "$DATE" \
        --persona-concurrency 10 \
        --budgeted \
        --popularity-alpha 0.7 \
        --item-concurrency 4 \
        --max-feed-items 25 \
        --cohort "$COHORT_LABEL" \
        --out-tag b2 \
        --top-model "$TOP_MODEL_FLAG" \
        --cheap-model "$CHEAP_MODEL_FLAG"

# 12. Final materialize — B2 engagement lands in platform_posts and the
#     cascade scorer updates upvote counts on parent posts.
run "Materialize B2 → engagement on backfill posts" \
    python -m webapp.materialize

TOTAL=$(( $(date +%s) - START_TIME ))
echo "" | tee -a "$LOG"
echo "=== Twitter-pool daily complete — ${TOTAL}s wall time ===" | tee -a "$LOG"
echo "    cohort label:    $COHORT_LABEL" | tee -a "$LOG"
echo "    webapp filter:   http://127.0.0.1:8001/?kind=all&cohort=$COHORT_LABEL" | tee -a "$LOG"
