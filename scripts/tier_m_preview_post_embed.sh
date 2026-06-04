#!/usr/bin/env bash
# Post-embed pipeline for the Tier M preview run.
# Assumes embed has completed and item_embeddings is populated.
#
# Steps:
#   1. Persona pipeline (build_candidates → fingerprint → cluster → generate → checks)
#   2. Voice corpus rebuild (free, SQL)
#   3. Follow-graph rebuild (free, deterministic)
#   4. Wipe stale platform_posts/engagement_log (orphan personas from old runs)
#   5. Sim-day with DeepSeek wrapper

set -e
cd "$(dirname "$0")/.."
source .venv/bin/activate
export PYTHONPATH=.

DATE=${SIM_DATE:-2026-04-27}
TARGET=${TARGET_PERSONAS:-30}     # HDBSCAN tuning param; produces ~115 clusters → ~600-1000 personas after max-size splits (matches Tier M scale)
N_PERSONAS=${N_PERSONAS:-10}      # active in sim preview — parallelism caps wall time (~25-30 min with workers=4)
WORKERS=${WORKERS:-4}             # ProcessPoolExecutor workers in scripts/run_sim_day_parallel.py

echo "=== TIER M PREVIEW — post-embed pipeline ==="
echo "  sim date:        $DATE"
echo "  cluster target:  $TARGET"
echo "  active personas: $N_PERSONAS"
echo

t_start=$(date +%s)

echo "[1/5] Persona pipeline (concurrency=32, resume-safe) …"
python -m world_context.personas.run --target-personas "$TARGET" --concurrency 32 2>&1 | tee data/eval/persona_run.log

n_personas_disk=$(ls personas/ 2>/dev/null | wc -l | tr -d ' ')
echo "  → $n_personas_disk persona dirs created"

echo
echo "[2/5] Voice corpus rebuild …"
python -m world_context.sim.voice_corpus build 2>&1 | tee data/eval/voice_corpus_build.log

echo
echo "[3/5] Follow graph rebuild …"
python -c "from world_context.sim import follow_graph; out = follow_graph.build_follow_graph(); print(out)" \
  2>&1 | tee data/eval/follow_graph_build.log

echo
echo "[4/5] Wipe stale platform_posts + engagement_log …"
python -c "
from world_context import storage
with storage.connect() as con:
    n_pp = con.execute('SELECT COUNT(*) FROM platform_posts').fetchone()[0]
    n_el = con.execute('SELECT COUNT(*) FROM engagement_log').fetchone()[0]
    con.execute('DELETE FROM platform_posts')
    con.execute('DELETE FROM engagement_log')
    con.commit()
    print(f'  cleared {n_pp} platform_posts, {n_el} engagement_log')
"

echo
echo "[5/5] Sim-day (parallel, $WORKERS workers, $N_PERSONAS personas, top_p=0.1) …"
t_sim_start=$(date +%s)
python scripts/run_sim_day_parallel.py \
  --date "$DATE" \
  --n-personas "$N_PERSONAS" \
  --top-p 0.1 \
  --stream-n 100 \
  --feed-top-n 20 \
  --workers "$WORKERS" \
  2>&1 | tee data/eval/sim_run.log
t_sim=$(( $(date +%s) - t_sim_start ))

echo
t_total=$(( $(date +%s) - t_start ))
echo "=== DONE — total $((t_total / 60)) min (sim alone: $((t_sim / 60)) min) ==="
