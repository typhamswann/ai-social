# Architecture

A walk through the five stages of the ai-social simulator, the data they consume and produce, and the design decisions that shaped each piece.

## Contents

1. [Data model](#data-model)
2. [Stage 1 — Ingest](#stage-1--ingest)
3. [Stage 2 — Personas](#stage-2--personas)
4. [Stage 3 — Streams](#stage-3--streams)
5. [Stage 4 — Engagement](#stage-4--engagement)
6. [Stage 5 — Webapp](#stage-5--webapp)
7. [The LoRA stack](#the-lora-stack)
8. [The BERT classifier stack](#the-bert-classifier-stack)
9. [Freshness invariants](#freshness-invariants)
10. [Daily orchestration](#daily-orchestration)

---

## Data model

Everything sits in a single DuckDB file (`data/world_context.duckdb`, ~4 GB after a few weeks of ingest). The core tables:

| Table | Purpose | Approx size after one week |
|---|---|---|
| `sources` | Curated source registry — feed URL, platform, active/dormant status, source_role (broadcast vs. harvest) | 2–10K rows |
| `items` | Every post / article / episode / tweet / question / market the ingest pipeline saw, with `published_at` and `captured_at` separately tracked | 500K–4M rows |
| `item_embeddings` | 512-dim `voyage-3-lite` embeddings (shares vector space with persona embeddings) | matches `items` minus failures |
| `candidate_authors` | Twitter users whose corpus has been scraped (~30+ tweets) — pool from which personas are generated | 5–30K rows |
| `platform_posts` | The simulator's *internal* social-media feed: posts, replies, quotes drafted by personas | grows ~100–1,000/day depending on settings |
| `engagement_log` | Per-action audit trail: upvote / repost / save / reply / quote, with parent post id | 1K–10K rows/day |
| `cost_ledger` | Every external API/Apify call's call_id, actor, items_returned, estimated_usd, actual_usd | 10K–100K rows/day |

The `published_at` vs. `captured_at` split is load-bearing: most freshness-gated queries require BOTH to be within the last 24 h. See [Freshness invariants](#freshness-invariants).

Schema is in [`world_context/storage.py`](../world_context/storage.py). All tables are normalized; `metrics` and `topic_tags` are JSON columns for flexibility.

---

## Stage 1 — Ingest

Daily, the [`discovery_daily.sh`](../scripts/discovery_daily.sh) script walks **~25 source pipelines** and writes new rows into `items`:

| Pipeline | Adapter | Volume/day | Notes |
|---|---|---|---|
| RSS bundle (~90 curated feeds) | `world_context/adapters/rss.py` | 5–10K | Lab/company blogs, ML newsletters, news outlets |
| Substack (subscribed pubs) | `world_context/adapters/substack.py` | 1–5K essays | + downstream insight extraction via DeepSeek |
| HN URL follower | `world_context/discovery/hn_url_follower.py` | 100–500 articles | Pulls URLs out of new HN posts, ingests the linked articles |
| Lab/company blogs | `world_context/discovery/blog_scraper.py` | 50–500 articles | Anthropic, Meta, Cerebras, etc. — non-RSS sites |
| YC company blogs | `world_context/discovery/yc_company_blogs.py` | 100–500 articles | ~4K companies, skips known-no-blog ones |
| HF Daily Papers | `world_context/discovery/hf_daily_papers.py` | 20–50 papers | Today + yesterday |
| GitHub aristocracy + trending | `world_context/discovery/github_scraper.py` | 50–500 READMEs | High-signal coders' starred + trending repos |
| Podcast pipeline | `world_context/discovery/podcast_*` | 300–500 episodes + insights | RSS → transcript harvest (Gemini Flash audio fallback) → insights v2 → optional clip render |
| Twitter broadcast (168 accounts) | `world_context/adapters/twitter.py` | 1–3K tweets | sama, OpenAI, dwarkesh_sp, etc. — the "broadcast" tier |
| Polymarket + Kalshi swings | `world_context/discovery/polymarket_backward_swings.py` | 5–100 markets | 24h backward-looking swing detector |
| Publication mirror | `world_context/discovery/news_mirror.py` | 100–500 | Re-keys Bluesky cross-posts from WSJ/FT/Reuters/etc. as `news:<domain>` |

Every adapter is wrapped by [`world_context/apify_runner.py`](../world_context/apify_runner.py) for paid scrapers — a cost-guarded estimate + `cap_usd` hard kill that logs to `cost_ledger`.

After ingest, the script runs:

1. **Voyage embedding pass** ([`world_context/embed.py`](../world_context/embed.py)) — embeds new items with `voyage-3-lite`. Bounded by `--max-cost` and `EMBED_MAX_AGE_DAYS` (default 7d).
2. **Persona similarity precompute** ([`scripts/precompute_persona_similarities.py`](../scripts/precompute_persona_similarities.py)) — for each persona, dot-product the persona embedding against today's item embeddings, write `data/sim_index/<date>/<persona_id>.json` (top-K with similarity scores).
3. **Per-persona stream build** ([`scripts/find_active_personas.py`](../scripts/find_active_personas.py)) — builds the actual feed for each persona, see [Stage 3](#stage-3--streams).
4. **Per-persona timeline-cloud harvest** ([`world_context/discovery/timeline_cloud.py`](../world_context/discovery/timeline_cloud.py)) — fetches recent tweets from each persona's follow_graph targets via Apify, fans out into per-persona JSONLs.

Typical daily wall time: 30–60 min depending on podcast transcript backlog.

---

## Stage 2 — Personas

A persona is a directory under `personas_twitter/<persona_id>/` containing:

```
persona.md                      ← 15–20K-char persona doc (LLM-generated)
samples.jsonl                   ← the source corpus (e.g. 30–60 tweets)
members.json                    ← author_id + known_handles
topic_dist.json                 ← cluster-id → weight
source_dist.json                ← source_id → weight
follow_graph.json               ← {rt_targets, reply_targets, mention_targets, follow_targets, weights}
engagement_fingerprint.json     ← posts_per_day_observed, interactions_per_day, post_origin_dist, …
genre_voice.json                ← genre-conditional voice samples
reply_corpus.jsonl              ← (optional) the persona's actual reply history, used for tone analysis
persona_embedding.json          ← 512-dim Voyage embedding of (persona.md + samples), shares vector space with item_embeddings
profile.json                    ← surface metadata (name, handle, bio, location, avatar) — Twitter-style identity
timeline_cloud/<date>.jsonl     ← daily harvest of follow_graph targets' recent tweets
```

### Persona generation

Two paths share the same `gen.generate_persona()` interface ([`world_context/personas/generate.py`](../world_context/personas/generate.py)):

**API path** (default `claude-sonnet-4-6` via Bedrock; also `deepseek-reasoner`, `gpt-4o`, `gemini-2.5-pro`):

1. `_gather_author_corpus()` pulls the author's items + topic_dist + source_dist + sample tweets from DuckDB.
2. Format into a 6K-char user message; PERSONA_SYSTEM_BLOCK (12K-char stable prompt) goes into the system message with `cache_control: ephemeral`.
3. LLM returns a structured `persona.md` (sections: One-line summary, Overall, Core identity, Beliefs + stances, Tells + voice, Reactions + behavior, Topic interests, Source consumption, Engagement archetype, Life-world).
4. Persist all artifacts to disk.

**LoRA path** (`model='lora-persona-qwen7'` or `USE_LORA_PERSONA=1`):

1. Same corpus-fetch + prompt-formatting.
2. Calls the Modal-hosted [`PersonaLoRA`](../scripts/lora_persona_serve_modal.py) (Qwen 2.5 7B + `persona_qwen7_sonnet_v1` adapter) instead of the API.
3. Same disk persistence.

The 7B LoRA was distilled from ~3K Sonnet-4 persona.md outputs. Training script: [`scripts/train_persona_lora_modal.py`](../scripts/train_persona_lora_modal.py). Adapter sizes: 3B / 7B / 14B all available in the Modal volume.

### Pool builder

[`scripts/twitter_pool_build.py`](../scripts/twitter_pool_build.py) orchestrates Phases 1–7 for a pool:

1. **Pick handles** from a seed JSONL via demographic-balanced sampling.
2. **Scrape timelines** (xquik/x-tweet-scraper at ~$0.00015/tweet).
3. **Persist samples + candidate_authors** in DuckDB.
4. **Generate persona.md** in parallel (model selectable).
5. **Build follow_graph** ([`world_context/personas/follow_graph.py`](../world_context/personas/follow_graph.py)) — regex-scan samples for `RT @handle`, leading `@handle:`, mid-body `@handle`, optional `enrich_with_follows` Apify call.
6. **Build engagement fingerprint** ([`world_context/personas/engagement_fingerprint.py`](../world_context/personas/engagement_fingerprint.py)) — derive `posts_per_day_observed`, `rt_rate`, `reply_rate`, `post_origin_dist`, `interactions_per_day`, and a Haiku-classified `reply_tone_dist`.
7. **Build genre voice** ([`world_context/personas/genre_voice.py`](../world_context/personas/genre_voice.py)) — per-genre sample posts pulled from the corpus.
8. **(Optional) Reply enrichment** — submode distribution classification + voice signals.
9. **Embed personas** via Voyage (same vector space as items).

### Profile generation

`profile.json` (name, handle, bio, location, avatar) is generated by a separate 7B Qwen LoRA (`profile_qwen7_opus_v1`). See [`scripts/generate_profiles_lora_modal.py`](../scripts/generate_profiles_lora_modal.py). The wired-in production flow ([`world_context/personas/generate_v3.py`](../world_context/personas/generate_v3.py)) combines this LoRA output with a demographic-coded name picker and an algorithmic handle generator.

---

## Stage 3 — Streams

Each persona gets a daily 100-item feed merged from **two retrieval paths** with realistic freshness gates.

### Subscription path

Reads `source_dist.json` (which sources the persona's corpus references most often) and pulls items from those sources within the freshness window. Code: `_pull_candidates()` in [`world_context/streams/build.py`](../world_context/streams/build.py).

### Similarity path

Reads `data/sim_index/<date>/<persona_id>.json` (the precomputed top-K similar items) and joins back to `items` with the freshness gate. Code: `_pull_candidates_by_similarity()`.

Two paths' candidates are merged; items found by **both** keep their similarity score and are tagged `via='both'`.

### Scoring + diversity sampling

Final ranking is `recency_decay × topic_affinity × source_weight × engagement_multiplier × clip_eligibility_boost`. Recency decay is exponential with a 12-hour half-life. The sampler enforces:

- `max_source_share = 0.30` (no single source dominates)
- `max_topic_share = 0.50`
- `MAX_DERIVED_PER_PARENT = 3` (clips/insights from the same podcast episode)
- Twitter broadcast posts get aggressive de-duplication

Output: `streams_twitter/<date>/<persona_id>.jsonl` (one item per line, with full body, score breakdown, via tag).

---

## Stage 4 — Engagement

The full engagement pipeline runs through **four phases** orchestrated by [`scripts/twitter_pool_daily.sh`](../scripts/twitter_pool_daily.sh):

### Phase A1 — Post drafting

For each persona, [`scripts/run_engagement_parallel.py`](../scripts/run_engagement_parallel.py) walks their stream and runs each item through:

1. **Triage** — "is this even relevant to this persona?" Cheap-model classifier (DeepSeek by default, BERT classifier if `USE_BERT_CLASSIFIERS=1`).
2. **Friction** — "given the persona's voice, should they post about this? If yes, draft it." The friction LoRA (Qwen 14B + `friction_unified_qwen14b_thinking_v2`) returns either `PASS` + reason or `DRAFT` + persona-voiced post text.
3. **Voice check** — does the draft sound like this persona? BERT voice-check or LLM verdict.
4. **Lexical audit** — banned-phrase scan (LLM-tell removal: "delve", "tapestry", etc.).

Per-persona post budget is `Poisson(λ = posts_per_day_observed)` from the engagement fingerprint, modulated by `--ambient N` for ambient draws (posts not triggered by a specific stream item but by the persona's general state).

`--skip-buckets quote_tweet,reply` means A1 only writes **original posts**; quote_tweets are deferred to A2 cohort-pass.

### Phase B1 — Cohort engagement

[`scripts/run_platform_engagement.py`](../scripts/run_platform_engagement.py): each persona walks the **cohort feed** (the A1 posts from the other personas) up to `--max-feed-items 25`. For each item:

1. **Platform triage** — BERT triage classifier (`models/phase_b_triage_bert`) decides "would this persona's algorithmic feed surface this?"
2. **Upvote / repost / save** decisions on triage-relevant items, gated by `interactions_per_day` Poisson budgets.
3. **Reply** decision: if budget allows, the reply LoRA (Qwen 14B + `reply_qwen14_opus_v1`) drafts in one of 8 submodes (`pure_react`, `agree_affirm`, `appreciate`, `extend`, `counter`, `personal`, `joke`, `question`) sampled from the persona's `reply_submode_dist_depth1`.
4. **Quote** decision: similar to reply but produces a new top-level post with the cited tweet.

Output: `platform__<persona_id>.jsonl` files in the cohort dir.

### Phase A2 — Cloud-QT backfill

Some personas have a documented `quote_tweet` quota (from `post_origin_dist`) that wasn't satisfied by B1's cohort-QT decisions. Phase A2 fills the shortfall by drawing QT triggers from the persona's `timeline_cloud` (real Twitter content from the accounts they follow).

[`scripts/run_engagement_parallel.py --only-buckets quote_tweet --backfill-from-cohort <cohort> --backfill-max-per-persona 1`].

### Phase B2 — Cohort engagement on A2 posts

Same as B1, but the feed now includes the A2 quote_tweets. Personas who triaged-out an A1 item may engage with the same content via the A2 quote-tweet. `--popularity-alpha 0.7` biases upvote decisions by `log(1 + parent_upvotes)` so a power-law distribution emerges.

After B2, [`webapp/materialize.py`](../webapp/materialize.py) lifts the per-persona JSONLs into `platform_posts` + `engagement_log` so the webapp can serve them.

---

## Stage 5 — Webapp

[`webapp/app.py`](../webapp/app.py) is a FastAPI app that reads `platform_posts`, `engagement_log`, and per-persona artifacts to render a Twitter-style frontend:

- `/` — chronological feed
- `/explore` — trending topics + recent posts grid
- `/p/<persona_id>` — persona profile + posts + samples + style review
- `/p/<persona_id>/feed` — that persona's outside-world stream (Stage 3 output)
- `/p/<persona_id>/engagement` — their decisions (upvote/repost/reply/post)
- `/post/<post_id>` — single post + thread
- `/topics` — topic clusters
- `/review` — voice-tuning rating tool (mark posts good/bad with reasons, copy a markdown summary)

Cohort filter (`?cohort=<label>`) is the standard way to scope a view to a specific daily run.

---

## The LoRA stack

| LoRA | Base | Adapter tag | Purpose | Training data |
|---|---|---|---|---|
| Persona | Qwen 2.5 7B Instruct | `persona_qwen7_sonnet_v1` | Generate `persona.md` from corpus bundle | ~3K Sonnet-4 outputs |
| Friction | Qwen 2.5 14B Instruct | `friction_unified_qwen14b_thinking_v2` | "Should this persona post about this item? Draft if yes." | ~5K Opus-4.1 outputs |
| Reply | Qwen 2.5 14B Instruct | `reply_qwen14_opus_v1` | Per-submode reply drafting | ~4K Opus-4.1 outputs |
| Profile | Qwen 2.5 7B Instruct | `profile_qwen7_opus_v1` | Generate `{name, handle, bio, location}` | ~1K Opus-4.1 outputs |

All four are served via Modal `@app.cls` patterns (see [`scripts/lora_*_serve_modal.py`](../scripts/)). H100 cold start: ~30-90 s; warm inference: ~2–5 s per call. `scaledown_window=600` keeps containers warm for 10 min after the last call.

Each serve has a thin Python client in `world_context/engagement/lora_*.py` or `world_context/personas/lora_persona.py` that's enabled via an env-var (`USE_LORA_FRICTION=1`, `USE_LORA_REPLY=1`, `USE_LORA_PERSONA=1`).

Training: all four use the same SFT pipeline ([`scripts/train_*_lora_modal.py`](../scripts/)) with completion-only loss and LoRA on attention + MLP. See [docs/TRAINING.md](TRAINING.md).

---

## The BERT classifier stack

Five fine-tuned DeBERTa/RoBERTa models replace LLM-as-judge calls on the hot path:

| Classifier | Replaces | Threshold env var | Default |
|---|---|---|---|
| `phase_b_triage_bert` | DeepSeek "is this relevant to this persona?" | `BERT_TRIAGE_THRESHOLD` | 0.50 |
| `engagement_upvote_bert_v1` | DeepSeek "would they upvote this?" | `BERT_ENGAGEMENT_THRESHOLD` | 0.50 |
| `voice_check_bert_v6` | Sonnet "does this sound like the persona?" | `BERT_VOICE_CHECK_THRESHOLD` | 0.479 (best-F1) |
| `standalone_check_bert_v1` | Sonnet "is this standalone-readable?" | `BERT_STANDALONE_THRESHOLD` | 0.50 |
| `life_world_audit_bert_v1` | Sonnet life-world consistency check | n/a | n/a |

Gated by `USE_BERT_CLASSIFIERS=1` env var. Models live under `models/<tag>/`. Training scripts: [`scripts/train_*_bert*.py`](../scripts/).

Caveat: phase_b_triage is noise-saturated (F1=0.32–0.38). The default threshold of 0.50 is calibrated for precision; **lower to 0.30** for richer engagement output (see [docs/COSTS.md](COSTS.md)).

---

## Freshness invariants

The simulator enforces **strict 24-hour daily-fresh-only** content at the stream layer:

```
streams_twitter/<date>/<pid>.jsonl items
                   MUST satisfy
        published_at >= now() - 24h     ← item content is recent in the world
   AND  captured_at  >= now() - 24h     ← item entered our pool via today's daily run
```

Both gates apply in all three candidate pull paths in [`world_context/streams/build.py`](../world_context/streams/build.py):

- `_pull_candidates()` (subscription)
- `_pull_candidates_other()` (broadcast role)
- `_pull_candidates_by_similarity()` (similarity)

The captured_at gate blocks archive-backfill leaks — e.g. a Substack essay published months ago that just got captured today via a new subscription. Without it, the freshness illusion breaks.

The pool-side embedding pass ([`world_context/embed.py`](../world_context/embed.py)) honors `EMBED_MAX_AGE_DAYS` (default 7d) to avoid wasting Voyage spend on items that will never reach a stream.

---

## Daily orchestration

The full daily flow is two scripts:

**[`scripts/discovery_daily.sh`](../scripts/discovery_daily.sh)** — runs once per day (cron suggested: 6 a.m. UTC). Owns shared DB state.

```
01. RSS bundle ingest
02. Substack incremental
03. Substack post-ingest pipeline (insights, annotate, popularity, discovery hop, URL admission, reaper)
04. HN URL follower
05. Lab/company blog scraper
06. YC company blogs
07. HF Daily Papers
08. GitHub scraper
09. Podcast pipeline (discover → YT resolver → RSS → transcripts → insights → optional clips)
10. Twitter broadcast incremental (168 accounts, depth=15)
11. Polymarket + Kalshi swings
12. Publication mirror
13. Voyage embedding (cap 3M items, max $8)
14. Persona similarity precompute
15. Per-persona stream build (legacy /personas pool)
16. Per-persona timeline-cloud harvest (legacy /personas pool)
```

**[`scripts/twitter_pool_daily.sh`](../scripts/twitter_pool_daily.sh)** — runs after discovery (cron suggested: 7 a.m. UTC). Owns pool-specific work.

```
01. Timeline cloud harvest (personas_twitter)
02. Multi-source stream build (personas_twitter)
03. Overlay cloud onto multi-source streams
04. Phase A1 — post generation
05. Rename → cohort dir (apply $COHORT_LABEL tag)
06. Materialize A1 → platform_posts
07. Phase B1 — cross-persona engagement
08. Materialize B1
09. Phase A2 — QT backfill from cloud
10. Materialize A2
11. Phase B2 — cohort engagement on A2 posts
12. Materialize B2
```

Per-stage cost breakdown in [docs/COSTS.md](COSTS.md). Operational details in [docs/RUNBOOK.md](RUNBOOK.md).
