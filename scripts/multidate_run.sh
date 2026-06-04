#!/usr/bin/env bash
# Multi-date training-data collection.
#
# Runs the existing twitter_pool_daily.sh across N sim_dates today, all
# sharing one cohort label so the cohort feed accumulates day-over-day.
# Each new date's Phase B sees the prior dates' Phase A drafts as
# fresh cohort posts → ~10K new triage examples across the 8 runs.
#
# Constraints / shortcuts (vs the real daily flow):
#   - Timeline cloud harvest is SKIPPED (we can't fetch historical Twitter
#     data anyway). We symlink the existing 2026-05-12 harvest to every new
#     date so the cloud-overlay step still has data to work with.
#   - STREAM_CAPTURED_WITHIN_H and STREAM_RECENCY_H are bumped to 168h
#     (1 week) so the same item pool flows into all 8 stream builds. Items
#     don't need to be re-ingested between dates.
#   - All runs use a single shared cohort label (default: multidate_v1) so
#     the Phase B cohort feed accumulates posts across dates.
#
# Cost: ~$3.40/run × 8 = ~$27 on the existing 49p pool.
# Wall:  ~3-5 min/run × 8 = 25-40 min total.
#
# Usage:
#     bash scripts/multidate_run.sh [START_DATE] [N_DAYS] [COHORT_LABEL]
#
# Examples:
#     bash scripts/multidate_run.sh                          # 8 dates starting 2026-05-15
#     bash scripts/multidate_run.sh 2026-05-15 8 multidate_v1
#     bash scripts/multidate_run.sh 2026-05-20 4             # just 4 dates

set -e
cd "$(dirname "$0")/.."

START_DATE="${1:-2026-05-15}"
N_DAYS="${2:-8}"
COHORT_LABEL="${3:-multidate_v1}"
EXISTING_CLOUD_DATE="${EXISTING_CLOUD_DATE:-2026-05-12}"

source .venv/bin/activate
if [ -f .env ]; then
    set -a; source .env; set +a
elif [ -f "${SPINSTACK_ROOT:-$HOME/Desktop/spinstack_apps}/spinstack_env" ]; then
    set -a; source "${SPINSTACK_ROOT:-$HOME/Desktop/spinstack_apps}/spinstack_env"; set +a
fi
export PYTHONPATH=.
export PERSONA_DIR="${PERSONA_DIR:-personas_twitter}"
export STREAM_DIR="${STREAM_DIR:-streams_twitter}"
export ENGAGEMENT_DIR="${ENGAGEMENT_DIR:-data/engagement_twitter}"

# Bedrock is the default backend now (forces it on even if direct API
# key happens to be set, so all runs hit Bedrock consistently).
export USE_BEDROCK="${USE_BEDROCK:-1}"

# Relaxed item-pool windows so all 8 sim_dates draw from the same items.
# Real daily script uses 48/36; we relax to 168/168 = 1 week.
export STREAM_RECENCY_H="${STREAM_RECENCY_H:-168}"
export STREAM_CAPTURED_WITHIN_H="${STREAM_CAPTURED_WITHIN_H:-168}"

# Skip timeline_cloud harvest — we symlink the existing one instead.
export SKIP_TIMELINE_CLOUD=1
export COHORT_LABEL

# Generate the list of sim_dates: START_DATE, START_DATE+1, ..., +N_DAYS-1.
DATES=()
for ((i=0; i<N_DAYS; i++)); do
    if [[ "$OSTYPE" == "darwin"* ]]; then
        d=$(date -u -j -v+${i}d -f "%Y-%m-%d" "$START_DATE" "+%Y-%m-%d")
    else
        d=$(date -u -d "$START_DATE + $i day" "+%Y-%m-%d")
    fi
    DATES+=("$d")
done

LOG_DIR="data/eval/multidate_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_DIR"

echo "=========================================="
echo "Multi-date training-data collection"
echo "  cohort:    $COHORT_LABEL"
echo "  dates:     ${DATES[*]}"
echo "  pool:      $PERSONA_DIR"
echo "  cloud src: $EXISTING_CLOUD_DATE (symlinked into each new date)"
echo "  recency:   ${STREAM_RECENCY_H}h published / ${STREAM_CAPTURED_WITHIN_H}h captured"
echo "  backend:   $([ "$USE_BEDROCK" = "1" ] && echo "AWS Bedrock" || echo "direct Anthropic API")"
echo "  log dir:   $LOG_DIR"
echo "=========================================="

# Pre-step: symlink existing timeline_cloud into every target date so the
# overlay step has data. Idempotent.
echo ""
echo "── Symlinking timeline_cloud across target dates ──"
for d in "${DATES[@]}"; do
    [ "$d" = "$EXISTING_CLOUD_DATE" ] && continue
    n_links=0
    for pdir in "$PERSONA_DIR"/p_*/; do
        src="${pdir}timeline_cloud/${EXISTING_CLOUD_DATE}.jsonl"
        dst="${pdir}timeline_cloud/${d}.jsonl"
        if [ -f "$src" ] && [ ! -e "$dst" ]; then
            ln -sf "${EXISTING_CLOUD_DATE}.jsonl" "$dst"
            n_links=$((n_links + 1))
        fi
    done
    echo "  $d: $n_links symlinks"
done

# Run the daily pipeline for each sim_date.
N_DONE=0
for d in "${DATES[@]}"; do
    N_DONE=$((N_DONE + 1))
    echo ""
    echo "=========================================="
    echo "[$N_DONE/${#DATES[@]}] sim_date=$d  cohort=$COHORT_LABEL"
    echo "=========================================="
    SIM_DATE="$d" bash scripts/twitter_pool_daily.sh 2>&1 | tee "$LOG_DIR/run_${d}.log" \
        | grep -E "===|Phase|DONE|TOTAL|ERR:|error:" | head -50
    echo "[$N_DONE/${#DATES[@]}] complete (log: $LOG_DIR/run_${d}.log)"
done

echo ""
echo "=========================================="
echo "All ${#DATES[@]} sim_dates complete"
echo "Extracting training data from cohort=$COHORT_LABEL ..."
echo "=========================================="
python -m scripts.extract_training_data \
    --all --cohorts "$COHORT_LABEL" \
    --out data/training/${COHORT_LABEL}

echo ""
echo "Training data written to: data/training/${COHORT_LABEL}/"
echo "Inspect with:  wc -l data/training/${COHORT_LABEL}/*.jsonl"
