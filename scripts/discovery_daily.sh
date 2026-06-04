#!/usr/bin/env bash
# Daily discovery runner — pulls fresh content from every source pipeline,
# embeds new items, refreshes persona similarity index. Designed for cron.
#
# Total wall: ~30-45 min on a typical day.
# Total cost: ~$2/day (mostly embeddings of new items + a few cents of
# Gemini Flash for podcast insights).
#
# Run manually:
#   bash scripts/discovery_daily.sh
#
# As cron (daily at 6am UTC):
#   0 6 * * * cd /path/to/ai-social && bash scripts/discovery_daily.sh >> data/eval/cron.log 2>&1

set -e
cd "$(dirname "$0")/.."
source .venv/bin/activate
export PYTHONPATH=.

START_TIME=$(date +%s)
DATE=$(date -u +%Y-%m-%d)
LOG=data/eval/discovery_daily_${DATE}.log

mkdir -p data/eval

# Use the GitHub token from keychain if available (raises rate limit 60→5000/h)
export GITHUB_TOKEN=$(security find-internet-password -s github.com -w 2>/dev/null || echo "")

echo "=== Discovery daily run — $DATE ===" | tee "$LOG"

run() {
    local label=$1
    shift
    echo "" | tee -a "$LOG"
    echo "── $label ──" | tee -a "$LOG"
    local t0=$(date +%s)
    if "$@" >> "$LOG" 2>&1; then
        local dt=$(( $(date +%s) - t0 ))
        echo "  ✓ done in ${dt}s" | tee -a "$LOG"
    else
        local dt=$(( $(date +%s) - t0 ))
        echo "  ✗ failed after ${dt}s (continuing)" | tee -a "$LOG"
    fi
}

# 1. RSS bundle (curated lab/news/Substack/podcast feeds — 90+ sources)
run "RSS bundle ingest" \
    python -m world_context.ingest --mode incremental --platforms rss

# 2. Substack incremental (existing Substack sources)
run "Substack incremental" \
    python -m world_context.ingest --mode incremental --platforms substack

# ── 2b. Substack post-ingest pipeline ────────────────────────────────
#   Folded in from the (now-deleted) substack_daily.sh on 2026-05-06.
#   Order matters: insight extraction must run before annotation +
#   popularity, and discovery hop / admission run after extraction so
#   newly-promoted pubs go through ingest on the next daily run.
#
#   Steady-state cost: ~$0.10-$0.50/day (DeepSeek for new essay extraction
#   + cluster classification on new pubs). One-time backfill ≈ $4-5.
#   Wall: ~10-25 min depending on backlog.
#
#   2b.1 insight extraction — process essays without insights.
#        DeepSeek (no per-day request cap, matches Gemini Flash quality).
#        --limit 2000 leaves headroom for backlog spikes; cap-usd 3.00 is
#        the hard kill (~6000 essays at observed unit cost).
run "Substack insight extraction" \
    python -m world_context.discovery.substack_insights \
        --provider deepseek --limit 2000 --max-per-pub 25 \
        --concurrency 8 --cap-usd 3.00

# 2b.2 cluster classification — only runs on pubs missing topical_cluster.
#      Cap $0.30 → covers ~1500 pubs (more than we have).
run "Substack cluster annotation" \
    python -m world_context.discovery.substack_annotate cluster --cap-usd 0.30

# 2b.3 popularity proxy — pure-DB recompute, no API cost.
run "Substack popularity score" \
    python -m world_context.discovery.substack_annotate popularity

# 2b.4 discovery hop — recommendation-graph traversal from active seeds.
#      Once-a-week cadence is fine; we run daily but most days are no-ops
#      because new candidates de-dupe against existing sources.
run "Substack recommendation-graph hop" \
    python -m scripts.substack_discover hop

# 2b.5 body-text URL admission (catches subdomains mentioned in essay bodies)
run "Substack body-text URL admission" \
    python -m world_context.discovery.substack_url_admission --min-mentions 3

# 2b.6 promote candidates to active. Default: admit-all (the discovery
#      filter already excludes Substack-internal subdomains).
run "Promote substack candidates" \
    python -m scripts.substack_discover admit

# 2b.7 reap dormants — Substacks with no posts in 90 days flip to dormant.
run "Substack dormant reaper" \
    python -m world_context.discovery.substack_reaper reap --days-since 90

# 2b.8 revive any dormants that have come back to life
run "Substack reviver" \
    python -m world_context.discovery.substack_reaper revive --days-since 30

# 3. HN URL follower (links from new HN posts)
run "HN URL follower" \
    python -m world_context.discovery.hn_url_follower --lookback-h 36 --limit 200

# 4. Lab/company blog scraper (Anthropic, Meta, Cerebras, etc. — non-RSS sites)
run "Lab/company blog scraper" \
    python -m world_context.discovery.blog_scraper --max-articles-per-target 5 --concurrency 8

# 5. YC company blogs — daily refresh, skips known-no-blog cos automatically
run "YC company blogs" \
    python -m world_context.discovery.yc_company_blogs --max-companies 4000 \
        --max-articles-per-company 4 --concurrency 16

# 6. HF Daily Papers — pulls today + yesterday
run "HF Daily Papers" \
    python -m world_context.discovery.hf_daily_papers --days-back 2

# 7. GitHub aristocracy + trending (READMEs from high-signal coders' starred + trending)
run "GitHub scraper" \
    python -m world_context.discovery.github_scraper --max-starred-per-user 12

# ── 8. Podcast pipeline ──────────────────────────────────────────────
#   The active podcast pool is curated by the topical_filter (run once
#   via `python -m world_context.discovery.podcast_topical_filter --clear`,
#   then auto-applied at admission by podcast_discover_v2). Tier-based
#   gating is deprecated — every active+recent source flows through.
#
#   ORDER MATTERS — each step depends on the previous one's output:
#     8a. organic discovery (Apple related-graph) → admits new sources
#         (admission auto-runs the topical filter; cuts land as
#          status='filtered_out' and never reach this pipeline)
#     8b. YT channel resolver → for any active source missing a YT channel
#         mapping, run the multi-stage resolver (cross-match + reverse-verify
#         + simple search) and persist to sources.notes.youtube. Default
#         skips already-resolved sources, so daily runs only process the
#         newly-admitted ones from 8a + any prior errors. Required for
#         downstream video-clip rendering on the shows that have a YT
#         counterpart.
#     8c. RSS incremental ingest → episode rows in items
#     8d. transcript harvest → fills body with full transcripts
#         strategies: namespace tag → Apple → per-show scrape → YT captions
#         → Gemini 2.5 Flash audio (default-on, $5/run cap)
#     8e. legacy YT-caption + paid-Whisper-API fallbacks (mostly redundant
#         with Gemini audio in 8d; kept for edge cases)
#     8f. insights v2 → extracts N claim+source_quote children per episode
#         (REQUIRED before clip extractor; the clip extractor picks among
#          insights, not the raw transcript)
#     8g. clip extractor → renders ONE of an episode's insights as MP4
#
#   Each step is idempotent and skips items already processed.

run "Podcast organic discovery (Apple related-graph)" \
    python -m world_context.discovery.podcast_discover_v2 \
        --seeds-from-tier T1 --max-seeds 80

# Channel resolution catches any active podcast source that doesn't yet
# have notes.youtube populated — newly admitted from 8a above, plus any
# earlier errors. Idempotent (default skips already-resolved). Concurrency
# 8 mirrors the original backfill; per-source persist means partial
# completion survives interruption.
run "Podcast YT channel resolver (catch-up for new admissions)" \
    python -m world_context.discovery.podcast_yt_channel_resolver \
        --backfill-all --concurrency 8

run "Podcast RSS incremental" \
    python -m world_context.ingest --mode incremental --platforms podcast --max-sources 5000

# All four podcast post-processing stages match stream-build's freshness
# window (published_at >= now - 48h). Episodes published earlier than that
# are definitionally outside any persona's stream and therefore wasted
# work — transcribing/insighting them costs money/wall and produces no
# downstream tweet. Lookback is set to 2 days (= 48h) with a small buffer
# to handle clock skew + missed-day catch-up.
run "Podcast transcript harvest (active pool, with Gemini audio fallback)" \
    python -m world_context.discovery.podcast_transcript_harvest \
        --max 800 --lookback-days 2 --gemini-cap-usd 8.0 --concurrency 16

run "Podcast YT caption fallback" \
    python -m world_context.discovery.podcast_yt_fallback \
        --max 80 --lookback-days 2 --concurrency 2

run "Podcast Whisper API (legacy audio-only gap, budget-capped)" \
    python -m world_context.discovery.podcast_whisper_api \
        --max 6 --budget 1.50 --max-minutes-per-ep 75 --lookback-days 2

run "Podcast insights v2 (title+summary+insight bundled)" \
    python -m world_context.discovery.podcast_insights_v2 \
        --max 100000 --lookback-days 2 --min-body-chars 4000 --concurrency 5
# --max 100000 = effectively unbounded (the lookback-days + min-body-chars
#                filters, plus the already-processed exclusion in _eligible(),
#                are the real gates). Removed the prior --max 200 cap on
#                2026-05-06 because it was silently dropping 80%+ of fresh
#                eligible episodes when ingest spiked above 200/day.

# Clip extractor — DISABLED (lazy render).
#
# Clips are now rendered on demand by the engagement loop when an insight
# wins the friction step under the clip_share genre — see
# render_clip_for_insight() in podcast_clip_extractor.py and the
# clip_attached handler in engagement/decisions.py.
#
# Why: eager rendering produced ~200-500 clips/day, but the engagement
# loop only posted ~5-50 of them per day (≥90% wasted render work). Lazy
# render also lets each persona pick its preferred insight per episode —
# the eager LLM picker locked every persona into the same "most viral"
# claim regardless of voice fit.
#
# To re-enable temporarily, uncomment:
# run "Podcast clip extractor (renders one insight per episode as MP4)" \
#     python -m world_context.discovery.podcast_clip_extractor --limit 500

# 8e. Twitter broadcast accounts (168 promoted via discover_broadcast_twitter).
#     These are the only Twitter sources that feed persona streams (Frame-B QT
#     fodder — sama, OpenAI, dwarkesh_sp, etc.). The other ~585 active Twitter
#     accounts are persona-harvest seeds and are NOT refreshed daily.
#     depth_target=15: covers up to ~10 tweets/day from busy accounts (sama,
#     OpenAI) with margin between daily runs. The Apify actor is pay-per-result
#     and doesn't honor since_ts API-side, so we pay $0.0003 × 15 × 168 ≈
#     $0.75/day regardless of how many are actually new. Item-id dedupe in
#     world_context.ingest skips already-stored ones at write time.
run "Twitter broadcast incremental (168 accounts, depth=15)" \
    python -m world_context.ingest --mode incremental --platforms twitter \
        --source-role broadcast --depth-target 15

# 9. Polymarket + Kalshi swing detector (24h backward-looking)
run "Polymarket+Kalshi swings" \
    python -m world_context.discovery.polymarket_backward_swings \
        --min-delta 0.10 --min-volume 25000 --max-markets 2000

# 9b. Publication mirror — re-key Bluesky cross-posts from mainstream-pub
#     accounts (WSJ, FT, Reuters, AP, Politico, CNN, etc.) under
#     news:<domain>/<outlet> so they're filterable as publication content
#     separate from the bluesky:* social-media bucket.
run "Publication mirror" \
    python -m world_context.discovery.news_mirror --lookback-h 36

# 10. Embedding pass — embeds the most recently published items.
#     Cap raised to 3M (2026-05-22) so today's full ingest gets embedded
#     even on big days. Items are ordered by published_at DESC so today's
#     fresh content is always covered first. `--max-cost 8.0` is the
#     real spend ceiling (Voyage charges per token; a typical 50K-item
#     day costs ~$0.20, so 3M is hypothetically ~$12 worst-case but the
#     unembedded backlog isn't 3M — actual daily spend stays small once
#     the one-time backlog is cleared).
#
#     This pairs with the strict-24h streams/build.py recency gate: only
#     items captured AND published in the last 24h reach streams, so old
#     unembedded backlog is irrelevant to the engagement pipeline anyway.
run "Voyage embedding (cap 3M, max cost \$8)" \
    python -m world_context.embed --limit 3000000 --max-cost 8.0

# 11. Persona-similarity precompute for today (so streams find new items).
#     Module lives in scripts/, not world_context/discovery/.
run "Persona similarity precompute" \
    python -m scripts.precompute_persona_similarities \
        --date "$DATE" --top-k 300 --min-similarity 0.20

# 12. Build per-persona stream JSONLs for today.
#     Writes streams/$DATE/<persona_id>.jsonl for every persona.
#     No LLM cost — pure SQL + scoring + JSONL write.
#     Also outputs data/eval/active_personas.txt (top-N by stream size) so
#     downstream sim/eval steps can filter to personas with substantive streams.
run "Per-persona stream build" \
    python scripts/find_active_personas.py \
        --date "$DATE" --n 100 --workers 12 --top-n 2000 --min-items 30

# 13. Per-persona timeline-cloud harvest (2026-05-12 ambient-grounding feature).
#     For each Twitter-derived persona, fetch recent posts from accounts they
#     RT/reply-to/follow. Used by the engagement runner's ambient pass to
#     ground "what's been on this persona's feed today" instead of generating
#     from a pure life-world vacuum. Cloud is per-persona-per-day; written to
#     personas/<pid>/timeline_cloud/$DATE.jsonl.
#
#     Cost depends on the union of unique target handles across all Twitter
#     personas. Cap with --max-targets if needed (defaults to no cap).
#     Apify scraper used: xquik/x-tweet-scraper at $0.15/1K tweets.
run "Per-persona timeline-cloud harvest" \
    python -m world_context.discovery.timeline_cloud --date "$DATE" --tweets-per-target 50

TOTAL=$(( $(date +%s) - START_TIME ))
echo "" | tee -a "$LOG"
echo "=== Daily run complete — ${TOTAL}s wall time ===" | tee -a "$LOG"

# Summary stats from the day
python -c "
from world_context import storage
from datetime import datetime, timezone, timedelta
with storage.connect(read_only=True) as con:
    c24 = datetime.now(timezone.utc) - timedelta(hours=24)
    n_new = con.execute('SELECT COUNT(*) FROM items WHERE captured_at >= ?', [c24]).fetchone()[0]
    print(f'  Items captured in last 24h: {n_new:,}')
    rows = con.execute('''
        SELECT s.platform, COUNT(*)
        FROM items i JOIN sources s USING(source_id)
        WHERE i.captured_at >= ?
        GROUP BY 1 ORDER BY 2 DESC LIMIT 10
    ''', [c24]).fetchall()
    for p, n in rows:
        print(f'    {p:<15} {n}')
    # Substack pipeline state (folded in 2026-05-06)
    n_active = con.execute(\"SELECT COUNT(*) FROM sources WHERE platform='substack' AND status='active'\").fetchone()[0]
    n_dormant = con.execute(\"SELECT COUNT(*) FROM sources WHERE platform='substack' AND status='dormant'\").fetchone()[0]
    n_articles = con.execute(\"SELECT COUNT(*) FROM items i JOIN sources s USING(source_id) WHERE s.platform='substack' AND i.item_type='article'\").fetchone()[0]
    n_insights = con.execute(\"SELECT COUNT(*) FROM items WHERE provenance LIKE '%substack_insight_extractor%'\").fetchone()[0]
    print(f'  Substack pipeline state:')
    print(f'    active substacks:   {n_active}')
    print(f'    dormant substacks:  {n_dormant}')
    print(f'    essay items:        {n_articles}')
    print(f'    extracted insights: {n_insights}')
" | tee -a "$LOG"
