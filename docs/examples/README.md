# Example persona

`p_example_01/` is a fully synthetic persona created for documentation purposes. It shows the exact disk layout that the simulator's stream-build, engagement, and webapp code expects. All content is fabricated — no real Twitter user is referenced.

## File layout

```
p_example_01/
├── persona.md                     # The LLM-generated persona doc — voice, beliefs, behavior
├── members.json                   # author_id + known_handles linking the persona to its source
├── samples.jsonl                  # The source corpus (~30-60 tweets); one JSON per line
├── topic_dist.json                # cluster_id → weight; from the corpus's source distribution
├── source_dist.json               # source_id → weight; subscription path's input
├── follow_graph.json              # RT/reply/mention/follow targets parsed from samples
├── engagement_fingerprint.json    # posts_per_day_observed, interactions_per_day, post_origin_dist, ...
├── genre_voice.json               # per-genre voice samples
├── profile.json                   # surface metadata: name, handle, bio, location, avatar
└── persona_embedding.json         # 512-d Voyage embedding of (persona.md + samples)
```

## How a real pool gets these files

Run `scripts/twitter_pool_build.py` (see [docs/RUNBOOK.md](../RUNBOOK.md)). That walks Phases 1-7:

1. Pick handles from a seed file
2. Scrape timelines (Apify xquik) → `candidate_authors` + items
3. Generate persona.md (LoRA or API path)
4. Build follow_graph (regex scan of samples)
5. Build engagement_fingerprint (derive rates + Haiku tone classification)
6. Build genre_voice (per-genre sample collection)
7. Optional reply enrichment

Each phase writes its artifact into the persona's directory. After the pool builder finishes, `scripts/embed_personas.py` writes `persona_embedding.json`, and `scripts/generate_profiles_lora_modal.py` writes `profile.json`.

## What's NOT here

- `reply_corpus.jsonl` — produced by a separate scrape script (`scripts/scrape_persona_replies.py`); optional, only needed if you want reply-tone classification.
- `timeline_cloud/<date>.jsonl` — written daily by `world_context/discovery/timeline_cloud.py`.
