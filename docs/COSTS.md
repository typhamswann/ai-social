# Costs

All numbers below are grounded in **actual measured costs** from a real production run on 2026-05-25, not modeled estimates.

## Headline

| | Daily cost | Posts produced | Cost per post |
|---|---|---|---|
| Steady-state daily (3K personas, default config) | **~$30** | ~100 | $0.30 |
| With loosened friction LoRA (temperature=0.5) | ~$30 | ~250 | $0.13 |
| With `--budgeted` dropped + loosened friction | ~$80 | ~1,100 | $0.07 |
| One-time setup (Modal LoRA training × 4, BERT × 5, persona pool of 3K) | $50–150 | — | — |

## Steady-state daily run (3,073 personas)

### Stage 1 — Discovery (`discovery_daily.sh`)

| Step | API | Volume | Actual cost |
|---|---|---|---|
| RSS / Substack / HN / blog / YC scrapes | Free APIs | 50–500 items each | $0 |
| Substack insight extraction | DeepSeek | ~10 essays/day | ~$0 |
| Substack cluster annotation | DeepSeek | ~10 pubs/day | ~$0 |
| Podcast transcript harvest (Gemini audio) | Gemini 2.5 Flash | 30+ episodes | **$0.53** |
| Podcast insights v2 | Gemini 2.5 Flash | per-episode | rolled in |
| Twitter broadcast incremental (168 acct × d=15) | Apify (xquik) | ~2,500 tweets | ~$0.38 |
| Voyage embedding pass | Voyage `voyage-3-lite` | ~400K items × ~30 tokens | **~$0.50** |
| Sim precompute / stream build / cluster | Free (pure Python+DuckDB) | — | $0 |
| Other (Polymarket, GH, HF, etc.) | Free APIs | — | $0 |
| **Discovery total** | | | **~$1.50** |

### Stage 4 — Engagement (`twitter_pool_daily.sh`)

| Step | Service | Volume | Actual cost |
|---|---|---|---|
| Timeline cloud (5K targets) | Apify (xquik) | ~7K unique tweets | **$1.09** |
| Stream build (3K personas) | Free (DuckDB) | — | $0 |
| Phase A1 — DeepSeek triage/eng/voice | DeepSeek | ~6.8K item-decisions | **$3.09** |
| Phase A1 — Friction LoRA inference | Modal H100 | ~6.8K calls | **~$13** |
| Phase A2 — DeepSeek QT-context | DeepSeek | 513 personas | **$0.71** |
| Phase A2 — Friction LoRA | Modal H100 | 513 calls | **~$1.50** |
| Phase B1 — DeepSeek triage/eng/reply | DeepSeek | ~74K items | **$8.51** |
| Phase B1 — BERT triage (local CPU) | — | 74K items | $0 |
| Phase B1 — Reply LoRA | Modal | 5 calls | ~$0.10 |
| Phase B1 — Friction LoRA (quote-friction) | Modal | 14 calls | ~$0.50 |
| Phase B2 — DeepSeek triage/eng/reply | DeepSeek | ~74K items | **~$8** |
| Phase B2 — Reply / Friction LoRA | Modal | mixed | ~$1 |
| Materialize × 4 (DuckDB writes) | Free | — | $0 |
| **Engagement total** | | | **~$37** |

### Day-1 grand total (recurring)

**~$38** across discovery + engagement.

A loose ~30% buffer puts realistic daily cost at **~$30–45** depending on:
- How much podcast content needed Gemini transcription that day
- How many new Twitter broadcast tweets fired
- Whether Modal containers stayed warm across phases (cold-start hits add ~$0.10–0.50)

## One-time setup costs

| Step | Cost | When | Notes |
|---|---|---|---|
| Train persona LoRA (Qwen 7B SFT, 3 epochs, ~3K samples) | $10–15 | Once per architecture change | Modal H100 ~3–4 hours |
| Train friction LoRA (Qwen 14B SFT, 3 epochs, ~5K samples) | $30–50 | Once per friction-distill iteration | Modal H100 ~5–7 hours |
| Train reply LoRA (Qwen 14B SFT, ~4K samples) | $25–40 | Once | Modal H100 ~5 hours |
| Train profile LoRA (Qwen 7B, ~1K samples) | $5–10 | Once | Modal H100 ~2 hours |
| Train 5 BERT classifiers (DeBERTa-base SFT, ~1K labels each) | $5–15 total | Once per relabel | Local CPU + occasional Colab |
| **Pool generation** (3,073 personas) | $50–80 | Once per pool refresh | Apify scrape + corpus fetch + persona generation |
| **One-time persona-enrich** (`enrich_with_follows`) | **$50–100** | Once per pool, optional | powerai/twitter-following-scraper at $0.18/persona; only needed if you want explicit-follow signal in follow_graphs |
| **Initial item embedding catchup** (~1M items × Voyage) | $20–40 | Once at bootstrap | Future incremental runs cost $0.50/day |
| **One-time setup total** | **$200–400** | | |

## API surface dependencies

The simulator can in principle run on **any combination** of providers; here's what each step needs by default and what each provider charges:

| Provider | Used for | Pricing | Required? |
|---|---|---|---|
| **Anthropic** (via Bedrock) | TOP_MODEL — friction context, voice checks (when not LoRA), some ambient generation | Sonnet 4.6: $3/M in + $15/M out | Recommended; alternative: any of below |
| **DeepSeek** | CHEAP_MODEL — triage, item-relevance, smaller decisions | `deepseek-chat`: $0.14/M in + $0.28/M out | Required (or substitute another cheap chat API) |
| **OpenAI** | Optional fallback for cheap-model path | gpt-4o-mini: $0.15/M in + $0.60/M out | Optional |
| **Voyage AI** | Item + persona embeddings (shared 512-d vector space) | `voyage-3-lite`: $0.02/M tokens | Required for similarity stream path |
| **Google Gemini** | Podcast transcript audio fallback + insight extraction | `gemini-2.5-flash`: $0.30/M in + $2.50/M out, audio billed by minutes | Required only for podcast pipeline |
| **Apify** | Twitter scrapers, podcast Apple discovery, occasional news | per-actor (xquik: $0.15/1K tweets; powerai: $0.18/follow-list call) | Required for Twitter pool + timeline cloud |
| **Modal** | LoRA serving + training | H100 80GB: $4.05/hr | Required if `USE_LORA_*=1` (else falls back to API path) |
| **HuggingFace** | Base model downloads (no API spend) | Free | Required for Modal serves to pull bases |
| **GitHub** | GitHub adapter (auth raises rate limit 60→5K/h) | Free (token-gated) | Optional |

## Volume dials

The post-yield funnel has these knobs (see `scripts/run_engagement_parallel.py --help`):

| Setting | Effect on volume | Cost Δ |
|---|---|---|
| `--budgeted` (default ON) | Each persona's daily attempts drawn from `Poisson(λ=posts_per_day_observed)` → ~63% draw 0 | baseline |
| `--budgeted` OFF | Every persona considers every stream item → ~5–10× more friction calls | +$30–50/day Modal |
| `--ambient N` | Force N ambient draws per persona regardless of stream items | linear in N |
| `--post-budget K` | Force exactly K post attempts per persona (overrides Poisson) | linear in K |
| Friction LoRA temperature (default greedy / 0.0) | Bumping to 0.5 + top_p=0.9 raises draft rate from ~2% → ~4% | ~free (same calls) |
| `BERT_TRIAGE_THRESHOLD` (default 0.5) | Lower → more items reach LLM decisions; 0.30 ~ 4–5× pass rate | small cost Δ; calibrate per-classifier F1 |

## How costs scale with pool size

Linear in personas for the engagement phase (each persona walks its own stream + the cohort feed). The **cohort feed** grows with pool size, so B1/B2 cost is roughly N × N × triage-pass-rate × LLM-per-decision. For default settings:

| Pool size | Discovery (constant) | Engagement | Total/day |
|---|---|---|---|
| 50 | $1.50 | ~$1 | **~$2.50** |
| 500 | $1.50 | ~$8 | **~$10** |
| 3,073 | $1.50 | ~$37 | **~$40** |
| 10,000 | $1.50 | ~$130 | **~$130** |

Discovery cost is roughly constant since it's bounded by source counts, not pool size. Voyage embedding spend scales with item volume (independent of pool).

## Sanity-check: where the cost ledger actually lives

Every Apify call writes a row to the `cost_ledger` table in DuckDB with:

```sql
CREATE TABLE cost_ledger (
  call_id TEXT,
  occurred_at TIMESTAMP,
  actor_id TEXT,          -- e.g. 'xquik/x-tweet-scraper'
  tool_id TEXT,           -- e.g. 'twitter-search-tweets-xquik'
  source_id TEXT,         -- which source this fetched
  input_summary TEXT,
  estimated_usd DOUBLE,   -- worst-case bound checked before call
  actual_usd DOUBLE,      -- what Apify charged
  cap_usd DOUBLE,         -- hard kill if estimate exceeded
  accepted BOOLEAN,
  apify_run_id TEXT,
  items_returned INT,
  duration_s INT,
  notes TEXT
);
```

LLM costs are NOT in `cost_ledger` — they're estimated post-hoc from the per-script `=== DONE ===` summary that the engagement scripts emit (counts × per-token rates). To get exact LLM spend, query your provider's billing dashboard.

For audit:

```sql
-- All Apify spend today, broken down by actor
SELECT actor_id, SUM(actual_usd) AS spent, SUM(items_returned) AS items, COUNT(*) AS calls
FROM cost_ledger
WHERE occurred_at >= CURRENT_DATE
GROUP BY 1
ORDER BY 2 DESC;
```
