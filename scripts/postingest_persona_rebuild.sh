#!/usr/bin/env bash
# Post-ingest persona-pool rebuild — run AFTER all the new-source ingest jobs
# (SE dumps, Mastodon, LessWrong, DEV.to, EA Forum) have completed.
#
# Steps:
#   1. Re-run any failed/incomplete ingest jobs (Mastodon, DEV.to, EA Forum)
#   2. Rebuild candidate_authors (single SQL+python pass over items table)
#   3. Re-cluster authors (HDBSCAN over fingerprints)
#   4. Print before/after diversity report
#
# Idempotent. Safe to re-run.

set -euo pipefail

cd "$(dirname "$0")/.."
source .venv/bin/activate

echo "═══════════════════════════════════════════════════════════════"
echo "  Post-ingest persona pool rebuild"
echo "═══════════════════════════════════════════════════════════════"
echo

echo "[1/5] Re-running Mastodon multi (skip-existing) — fills any DB-lock-timeout gaps…"
python -m world_context.discovery.mastodon_multi --skip-existing --max-accounts 60 --target-statuses 80 || echo "  (mastodon errors above; continuing)"

echo
echo "[2/5] Re-running DEV.to top-authors (idempotent on item_id)…"
python -m world_context.discovery.devto_top_authors --max-authors 80 --per-author 20 --min-appearances 2 || echo "  (devto errors above; continuing)"

echo
echo "[3/5] Running EA Forum harvest (LessWrong already done)…"
python -m world_context.discovery.forummagnum_top_users --forums eaforum --max-users 40 --posts-per-user 25 --comments-per-user 30 || echo "  (eaforum errors above; continuing)"

echo
echo "[4/5] Rebuilding candidate_authors…"
python -c "
from world_context import storage
from world_context.personas.authors import build_candidates
with storage.connect() as con:
    build_candidates(con)
"

echo
echo "[5/5] Re-clustering authors (HDBSCAN over fingerprints)…"
python -c "
from world_context import storage
from world_context.personas.cluster import cluster_authors
with storage.connect() as con:
    cluster_authors(con)
" || echo "  (cluster step requires fingerprints — may need to re-run author_fingerprint first; see below)"

echo
echo "═══════════════════════════════════════════════════════════════"
echo "  Diversity report"
echo "═══════════════════════════════════════════════════════════════"
python scripts/persona_pool_diversity_report.py
