#!/usr/bin/env bash
# Full engagement pipeline — Phase A + materialize + Phase B + materialize.
#
# Why this exists: each piece can be run independently, but skipping any of
# them produces a quietly-broken state in the webapp:
#   - Skip Phase B            → no replies, no quote-tweets
#   - Skip second materialize → Phase B JSONLs never reach platform_posts
#   - Skip materialize at all → engagement_log isn't aggregated into
#                               platform_posts.metrics, so every post shows 0
#                               likes/replies/reposts in the UI.
#
# This script is the canonical "run a full sim day's interaction layer" entry
# point. It mirrors what world_context/sim/run.py does end-to-end, but lets
# you control Phase A and Phase B sizing independently.
#
# Usage: scripts/run_full_engagement.sh <date> [n_personas]
#   scripts/run_full_engagement.sh 2026-05-09           # default 50 personas
#   scripts/run_full_engagement.sh 2026-05-09 100

set -euo pipefail

DATE="${1:-$(date -u +%Y-%m-%d)}"
N="${2:-50}"

cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source .venv/bin/activate

echo "=== Full engagement pipeline ==="
echo "  date:     $DATE"
echo "  personas: $N"
echo

echo "[1/4] Phase A — outside-world engagement (run_engagement_parallel)"
python -m scripts.run_engagement_parallel --date "$DATE" --n "$N"

echo
echo "[2/4] Materialize Phase A drafts → platform_posts"
python -m webapp.materialize

echo
echo "[3/4] Phase B — cross-persona engagement (replies + QTs)"
python -m scripts.run_platform_engagement --date "$DATE" --n "$N"

echo
echo "[4/4] Materialize Phase B + refresh metrics from engagement_log"
python -m webapp.materialize

echo
echo "=== Done. Likes/replies/quotes should now display in the webapp. ==="
