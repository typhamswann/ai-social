"""
Configuration for the world_context package.

Loads credentials from `.env` at the workspace root (KEY=VALUE per line).
Falls back to the legacy spinstack_env path if `.env` is missing — kept for
backward compatibility with the private development workspace.

OSS users: copy `.env.example` to `.env` and fill in the API keys you need.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# Workspace anchors
WORKSPACE = Path(__file__).resolve().parent.parent           # ~/Desktop/ai-social/
DATA_DIR = WORKSPACE / "data"
RAW_DIR = DATA_DIR / "raw"
EVAL_DIR = DATA_DIR / "eval"
DUCKDB_PATH = Path(os.environ.get("WORLD_CONTEXT_DB_PATH", str(DATA_DIR / "world_context.duckdb")))

# Primary credentials path — `.env` at the workspace root. Override via
# WORLD_CONTEXT_ENV_PATH if your secrets live elsewhere.
DEFAULT_ENV_PATH = Path(os.environ.get(
    "WORLD_CONTEXT_ENV_PATH",
    str(WORKSPACE / ".env"),
))

# Legacy fallback for the original dev workspace where credentials lived in a
# shared spinstack_env file. Honored only if SPINSTACK_ROOT is set or the
# default sibling path actually exists. Safe to ignore for fresh installs.
SPINSTACK_ROOT = Path(os.environ.get(
    "SPINSTACK_ROOT",
    str(WORKSPACE.parent / "spinstack_apps"),
))
SPINSTACK_ENV = SPINSTACK_ROOT / "spinstack_env"
APIFY_TOOL_CATALOG = SPINSTACK_ROOT / "apify-tool-pipeline-standalone" / "output" / "04-final-tools"


def _parse_env_file(path: Path) -> dict[str, str]:
    """Parse a KEY=VALUE-per-line env file (with `#` comments + blank lines)."""
    if not path.exists():
        return {}
    out: dict[str, str] = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        out[key] = val
    return out


def load_env(env_path: Path | None = None) -> dict[str, str]:
    """Load credentials into os.environ (no clobbering of existing values).

    Lookup order, first hit wins per key:
      1. `env_path` arg if explicitly passed
      2. `$WORLD_CONTEXT_ENV_PATH` or `<repo>/.env` (the default OSS location)
      3. `$SPINSTACK_ROOT/spinstack_env` (legacy fallback for the dev workspace)

    Returns the merged dict for callers who need to read keys directly.
    """
    merged: dict[str, str] = {}
    paths_to_try = []
    if env_path is not None:
        paths_to_try.append(env_path)
    else:
        paths_to_try.append(DEFAULT_ENV_PATH)
        if SPINSTACK_ENV.exists():
            paths_to_try.append(SPINSTACK_ENV)
    for p in paths_to_try:
        parsed = _parse_env_file(p)
        for k, v in parsed.items():
            merged.setdefault(k, v)
            os.environ.setdefault(k, v)
    return merged


@dataclass(frozen=True)
class Settings:
    apify_token: str
    openai_api_key: str
    cohere_api_key: str
    cerebras_api_key: str
    firecrawl_api_key: str
    gemini_api_key: str
    deepseek_api_key: str
    voyage_api_key: str = ""

    # Cost guardrails (per-call caps in USD)
    apify_cap_default: float = 2.0
    apify_cap_max: float = 5.0


def settings() -> Settings:
    env = load_env()
    return Settings(
        apify_token=env.get("APIFY_API_TOKEN") or os.environ.get("APIFY_API_TOKEN", ""),
        openai_api_key=env.get("OPENAI_API_KEY") or os.environ.get("OPENAI_API_KEY", ""),
        cohere_api_key=env.get("COHERE_API_KEY", env.get("CO_API_KEY", "")) or os.environ.get("COHERE_API_KEY", ""),
        cerebras_api_key=env.get("CEREBRAS_API_KEY") or os.environ.get("CEREBRAS_API_KEY", ""),
        firecrawl_api_key=env.get("FIRECRAWL_API_KEY") or os.environ.get("FIRECRAWL_API_KEY", ""),
        gemini_api_key=env.get("GEMINI_API_KEY") or os.environ.get("GEMINI_API_KEY", ""),
        deepseek_api_key=env.get("DEEPSEEK_API_KEY") or os.environ.get("DEEPSEEK_API_KEY", ""),
        voyage_api_key=env.get("VOYAGE_API_KEY") or os.environ.get("VOYAGE_API_KEY", ""),
    )


# Source-class freshness targets (hours). Determines how often refresh runs.
FRESHNESS_TARGET_H: dict[str, int] = {
    "reddit": 1,
    "twitter": 1,
    "bluesky": 2,
    "hn": 1,
    "substack": 24,
    "arxiv": 168,
    "polymarket": 1,
    "manifold": 1,
    "kalshi": 1,
    "youtube": 24,
    "tiktok": 6,
    "instagram": 24,
    "threads": 6,
    "linkedin": 24,
    "quora": 24,
    "discord": 6,
    "telegram": 6,
    "github": 24,
    "stackexchange": 24,
    "rss": 6,
    "firecrawl": 24,
}
