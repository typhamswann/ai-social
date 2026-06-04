# Contributing

Thanks for considering a contribution. This is an active research codebase — issues, ideas, and PRs are all welcome.

## Dev setup

```bash
git clone https://github.com/typhamswann/ai-social.git
cd ai-social
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Configure secrets
cp .env.example .env
# edit .env

# Initialize the DB
python -m world_context.registry
```

You'll need at minimum:
- A Voyage API key (free tier covers thousands of items)
- One of: Anthropic, DeepSeek, OpenAI, or Gemini API key (for the API path of persona / friction / reply)
- An Apify token (only required if you want to ingest Twitter or run the timeline-cloud step)
- A Modal account (only required if you want to host the LoRA serves locally; everything has an API fallback)

## Running tests

There aren't comprehensive unit tests yet. The closest things to test runners:

```bash
# Smoke-test that imports + storage + DB schema work end-to-end
python -m world_context._smoketest

# Probe free vs paid API access
python -m world_context._probe_free
python -m world_context._probe_paid

# Test the friction LoRA Modal serve (requires Modal credentials)
modal run scripts/lora_friction_serve_modal.py::test

# Test the reply LoRA serve
modal run scripts/lora_reply_serve_modal.py::test

# Test the persona LoRA serve
modal run scripts/lora_persona_serve_modal.py::test
```

If you add a new adapter, scraper, or LoRA serve, please add a `::test` entrypoint that exercises it on a small example.

## Code conventions

- **Black formatting**, line length 100.
- **Type hints** on all public functions; `from __future__ import annotations` everywhere.
- **DuckDB is the source of truth.** Don't add Postgres / SQLite / Redis without a strong justification.
- **Cost-bound everything that hits an external paid API.** Use [`world_context/apify_runner.py`](world_context/apify_runner.py) for Apify; for LLM calls, the engagement scripts emit `=== DONE ===` summaries with tokens × per-token-rate.
- **Don't break the 24h freshness invariant.** All stream candidate queries must gate on `published_at >= cutoff AND captured_at >= cutoff`. See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the rationale.
- **No secrets in source.** All credentials must come from `.env` via `world_context.config.load_env()`. CI will reject diffs containing `sk-`, `rpa_`, `hf_`, or `AKIA`-prefixed strings.

## Module-specific tips

### Adding a new data source

1. Create an adapter at `world_context/adapters/<platform>.py` implementing the `Adapter` protocol from `world_context/adapters/base.py`.
2. Register seeds in `world_context/seeds.py` (or via the registry admission flow).
3. Wire into `world_context/ingest.py` if the new platform needs special handling.
4. Add to `discovery_daily.sh` if you want it in the daily cron.

### Adding a new engagement decision step

Bert classifiers + LoRA paths follow a strict pattern: an env-var gates the path (`USE_BERT_CLASSIFIERS=1`, `USE_LORA_REPLY=1`, etc.), and the wrapper module sits next to the LLM-fallback code with the same signature. See [`world_context/engagement/lora_reply.py`](world_context/engagement/lora_reply.py) for the canonical example.

### Training a new LoRA

See [`docs/TRAINING.md`](docs/TRAINING.md). The pipeline is:

1. Collect (prompt, response) pairs into `data/training/<tag>/{train,val}.jsonl`.
2. Adapt `scripts/train_*_lora_modal.py` to point at your data.
3. `modal run scripts/train_<tag>_lora_modal.py --out-tag <tag>_<base>_<dataset>_v1`.
4. Add a serve script under `scripts/lora_<tag>_serve_modal.py` (copy an existing one, change `BASE_MODEL` and `ADAPTER_TAG`).
5. Add a client under `world_context/engagement/lora_<tag>.py` or `world_context/personas/lora_<tag>.py`.
6. Wire the env-var gate into the caller.

## PR process

- One logical change per PR.
- Update RUNBOOK.md / ARCHITECTURE.md / COSTS.md if your change affects daily ops, design, or spend.
- For any change touching `world_context/streams/build.py` freshness gates, include a note explaining why and what bound you're newly trusting.
- For any LoRA / classifier change, include before/after evaluation numbers if you have them.

## What's in scope

Concretely useful PRs:

- New source adapters (especially niche but high-signal platforms)
- New classifier targets (anything currently routed to LLM-as-judge that could be a fine-tuned BERT)
- Cost-reduction improvements in the engagement pipeline
- Voyage → other-embedding-model migration (must preserve item ↔ persona vector-space invariant)
- Webapp UX improvements
- Operational tooling: better cost dashboards, run quality metrics, persona diversity reports

## What's out of scope

- Single-persona behavior tweaks (the LoRAs are trained, not prompt-engineered)
- "Better prompts for $TASK" PRs that don't include before/after metrics
- Migrations away from DuckDB without a justified throughput argument
- New social-graph platforms (Mastodon, Bluesky, Reddit) — those are downstream; this repo is Twitter-shaped

## Reporting bugs

Open an issue. Useful info:

- Output of `python -m world_context._smoketest`
- The first few lines of `data/eval/<script>_<date>.log` if it's a script failure
- For engagement-pipeline issues: how many cohort posts ended up in `platform_posts` vs how many decision files were written under `data/engagement_twitter/<cohort>/`
