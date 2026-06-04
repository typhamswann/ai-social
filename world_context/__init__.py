"""
world_context — Stage 1 of the AI Social Network build.

Maintains a temporal pool of items (posts, comments, articles, papers, market events)
captured from a registry of curated sources, with provenance, embeddings, topic tags,
and a cross-link graph. Designed to be queryable per persona (Stage 3) and for system
metrics (eval).

See 00-MASTER-PLAN.md (§4) for the design.
"""

__all__ = [
    "config",
    "storage",
    "registry",
    "seeds",
    "apify_runner",
    "adapters",
    "discovery",
    "ingest",
]
