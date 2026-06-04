#!/usr/bin/env bash
# Phase-barrier parallel multi-date training-data collection.
#
# Runs the engagement pipeline for N sim_dates ALL IN PARALLEL within each
# phase, with a materialize barrier between phases. Same training-data
# yield as serial but ~5-7× faster wall.
#
# Sequence:
#   1. Build streams + symlink timeline_cloud for all dates (parallel)
#   2. Stage A1: all dates run Phase A1 simultaneously
#   3. Barrier: materialize
#   4. Stage B1: all dates run Phase B1 simultaneously (cohort feed sees all A1 posts)
#   5. Barrier: materialize
#   6. Stage A2: all dates run A2 backfill simultaneously
#   7. Barrier: materialize
#   8. Stage B2: all dates run B2 simultaneously with popularity α=0.7
#   9. Barrier: materialize
#  10. Extract training data
#
# Per-process persona-concurrency reduced to 5 (down from 10) since N
# parallel dates × 10 concurrency = N×10 simultaneous Bedrock requests.
# 6 dates × 5 = 30 concurrent — well under Bedrock rate limits.
#
# Usage: bash scripts/multidate_parallel.sh [DATE1 DATE2 ...]
# Default: dates 2026-05-17 .. 2026-05-22 (6 dates)

set -e
cd "$(dirname "$0")/.."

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
export USE_BEDROCK="${USE_BEDROCK:-1}"
export STREAM_RECENCY_H="${STREAM_RECENCY_H:-168}"
export STREAM_CAPTURED_WITHIN_H="${STREAM_CAPTURED_WITHIN_H:-168}"

COHORT_LABEL="${COHORT_LABEL:-multidate_v1}"
EXISTING_CLOUD_DATE="${EXISTING_CLOUD_DATE:-2026-05-12}"
TOP_MODEL="${TOP_MODEL:-claude-sonnet-4-6}"
CHEAP_MODEL="${CHEAP_MODEL:-deepseek-chat}"
VOICE_MODEL="${VOICE_MODEL:-$TOP_MODEL}"
# Per-phase top-model overrides. A_TOP_MODEL governs post-drafting (A1, A2 —
# run_friction_prompt). B_TOP_MODEL governs cross-persona quote-friction
# (B1, B2 — run_quote_friction). Both default to $TOP_MODEL so existing
# callers are unaffected.
A_TOP_MODEL="${A_TOP_MODEL:-$TOP_MODEL}"
B_TOP_MODEL="${B_TOP_MODEL:-$TOP_MODEL}"
ROSTER="$PERSONA_DIR/_roster.txt"
POOL_SIZE=$(find "$PERSONA_DIR" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | wc -l | tr -d ' ')

# Per-process persona concurrency. Halved from daily-script default to keep
# total Bedrock concurrency reasonable when N dates run in parallel.
PERSONA_CC="${PERSONA_CC:-5}"

# Dates (defaults if not passed)
if [ $# -eq 0 ]; then
    DATES=(2026-05-17 2026-05-18 2026-05-19 2026-05-20 2026-05-21 2026-05-22)
else
    DATES=("$@")
fi

LOG_DIR="data/eval/multidate_parallel_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_DIR"

barrier_log() {
    echo ""
    echo "════════════════════════════════════════════════════"
    echo " $1"
    echo "════════════════════════════════════════════════════"
}

barrier_log "Multi-date parallel: ${#DATES[@]} dates, cohort=$COHORT_LABEL, persona-cc=$PERSONA_CC"
echo "  dates:    ${DATES[*]}"
echo "  pool:     $POOL_SIZE personas, roster=$ROSTER"
echo "  backend:  $([ "$USE_BEDROCK" = "1" ] && echo Bedrock || echo "direct API")"
echo "  models:   A-top=$A_TOP_MODEL B-top=$B_TOP_MODEL cheap=$CHEAP_MODEL voice=$VOICE_MODEL"
echo "  log dir:  $LOG_DIR"

# ──────────────────────────────────────────────────────────────────────────
# Stage 0: streams + timeline_cloud symlinks (parallel, fast)
# ──────────────────────────────────────────────────────────────────────────
barrier_log "Stage 0: stream build + cloud overlay (parallel)"

# Symlink existing timeline_cloud into every new date
for d in "${DATES[@]}"; do
    [ "$d" = "$EXISTING_CLOUD_DATE" ] && continue
    for pdir in "$PERSONA_DIR"/p_*/; do
        src="${pdir}timeline_cloud/${EXISTING_CLOUD_DATE}.jsonl"
        dst="${pdir}timeline_cloud/${d}.jsonl"
        if [ -f "$src" ] && [ ! -e "$dst" ]; then
            ln -sf "${EXISTING_CLOUD_DATE}.jsonl" "$dst"
        fi
    done
done

# Parallel: build streams + overlay cloud per date
for d in "${DATES[@]}"; do
    (
        python scripts/find_active_personas.py --date "$d" --n 100 --workers 4 \
            --top-n "$POOL_SIZE" --min-items 1 \
            --out "$LOG_DIR/active_${d}.txt" > "$LOG_DIR/stream_${d}.log" 2>&1
        python scripts/twitter_pool_streams_from_cloud.py --date "$d" --mode overlay --cap 150 \
            >> "$LOG_DIR/stream_${d}.log" 2>&1
        echo "[stream] $d done"
    ) &
done
wait
echo "Stage 0 complete."

# Helper: run one phase command per date in parallel, wait, then materialize.
parallel_phase() {
    local name="$1"; shift
    local cmd_template="$*"
    barrier_log "Stage $name: parallel across ${#DATES[@]} dates"
    for d in "${DATES[@]}"; do
        (
            eval "${cmd_template//<DATE>/$d}" \
                > "$LOG_DIR/${name}_${d}.log" 2>&1
            echo "[$name] $d done"
        ) &
    done
    wait
    barrier_log "Stage $name: materializing"
    python -m webapp.materialize > "$LOG_DIR/materialize_${name}.log" 2>&1 \
        && tail -3 "$LOG_DIR/materialize_${name}.log"
}

# ──────────────────────────────────────────────────────────────────────────
# Stage A1: Phase A post-generation (skip QT+reply buckets)
# ──────────────────────────────────────────────────────────────────────────
parallel_phase "A1" \
    "python -m scripts.run_engagement_parallel --personas $ROSTER --n $POOL_SIZE --date <DATE> \
        --persona-concurrency $PERSONA_CC --item-concurrency 4 \
        --budgeted --skip-buckets quote_tweet,reply \
        --top-model $A_TOP_MODEL --cheap-model $CHEAP_MODEL --voice-model $VOICE_MODEL"

# Cohort dir rename for each date (so materialize tags posts with cohort label)
for d in "${DATES[@]}"; do
    plain="$ENGAGEMENT_DIR/${d}"
    cohort_dir="$ENGAGEMENT_DIR/${d}_cohort_${COHORT_LABEL}"
    if [ -d "$plain" ] && [ ! -d "$cohort_dir" ]; then
        mv "$plain" "$cohort_dir"
    elif [ -d "$plain" ] && [ -d "$cohort_dir" ]; then
        mv "$plain"/* "$cohort_dir"/ 2>/dev/null || true
        rmdir "$plain" 2>/dev/null || true
    fi
done
python -m webapp.materialize > "$LOG_DIR/materialize_A1_v2.log" 2>&1
tail -3 "$LOG_DIR/materialize_A1_v2.log"

# ──────────────────────────────────────────────────────────────────────────
# Stage B1: Phase B cohort engagement
# ──────────────────────────────────────────────────────────────────────────
parallel_phase "B1" \
    "python -m scripts.run_platform_engagement --personas $ROSTER --n $POOL_SIZE --date <DATE> \
        --persona-concurrency $PERSONA_CC --item-concurrency 4 --max-feed-items 25 \
        --cohort $COHORT_LABEL --budgeted \
        --top-model $B_TOP_MODEL --cheap-model $CHEAP_MODEL"

# ──────────────────────────────────────────────────────────────────────────
# Stage A2: Phase A2 QT backfill from cloud
# ──────────────────────────────────────────────────────────────────────────
parallel_phase "A2" \
    "python -m scripts.run_engagement_parallel --personas $ROSTER --n $POOL_SIZE --date <DATE> \
        --persona-concurrency $PERSONA_CC --item-concurrency 4 \
        --budgeted --only-buckets quote_tweet \
        --backfill-from-cohort $COHORT_LABEL --backfill-max-per-persona 1 \
        --out-tag a2 \
        --top-model $A_TOP_MODEL --cheap-model $CHEAP_MODEL --voice-model $VOICE_MODEL"

# ──────────────────────────────────────────────────────────────────────────
# Stage B2: Phase B cohort engagement with popularity boost
# ──────────────────────────────────────────────────────────────────────────
parallel_phase "B2" \
    "python -m scripts.run_platform_engagement --personas $ROSTER --n $POOL_SIZE --date <DATE> \
        --persona-concurrency $PERSONA_CC --max-feed-items 25 \
        --cohort $COHORT_LABEL --budgeted --popularity-alpha 0.7 --out-tag b2 \
        --top-model $B_TOP_MODEL --cheap-model $CHEAP_MODEL"

# ──────────────────────────────────────────────────────────────────────────
# Extract training data from cohort
# ──────────────────────────────────────────────────────────────────────────
barrier_log "Extracting training data from cohort=$COHORT_LABEL"
python -m scripts.extract_training_data \
    --all --cohorts "$COHORT_LABEL" \
    --out "data/training/${COHORT_LABEL}"

echo ""
echo "Training data: data/training/${COHORT_LABEL}/"
wc -l "data/training/${COHORT_LABEL}"/*.jsonl 2>/dev/null
