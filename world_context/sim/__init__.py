"""
Stage 5 — Platform algorithm + simulation (master plan §8).

The platform-internal simulation: personas publish posts, follow each other, engage,
and a feed-composition algorithm decides what each persona sees on the platform side
(separate from their outside-world stream from Stage 3).

Modules:
  schema.py        — DuckDB schema additions: platform_posts, follow_graph, engagement_log
  follow_graph.py  — bootstrap who-follows-who from persona interest similarity
  feed.py          — per-persona platform feed composition (50/25/15/10 blend)
  cascade.py       — engagement cascades — publish → followers → similar personas
  eval.py          — platform eval (feed Jaccard, viral dynamics, no-collapse over 30 sim-days)
  run.py           — run a single sim-day end-to-end

Feed composition (§8.1):
  50%  follow-graph     — posts by personas they follow, recency × engagement weighted
  25%  engagement cascade — posts where K similar personas engaged
  15%  topic affinity    — posts in their top-3 topic clusters from anyone
  10%  discovery         — random outside their bubble, slight viral bias
"""

__all__ = ["schema", "follow_graph", "feed", "cascade", "eval", "run"]
