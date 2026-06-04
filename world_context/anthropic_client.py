"""Centralized Anthropic client factory.

Provides ONE entry point for every Anthropic call in the codebase so we can
swap between direct API and AWS Bedrock without touching call sites. Matches
the spinstack convention (AWS_BEDROCK_* env vars, `us.anthropic.<model>`
model-ID prefix, AnthropicBedrock SDK).

Usage:
    from world_context.anthropic_client import get_client, resolve_model

    client = get_client()
    resp = client.messages.create(
        model=resolve_model("claude-sonnet-4-6"),
        max_tokens=400,
        system=[
            {"type": "text", "text": global_block,
             "cache_control": {"type": "ephemeral"}},
        ],
        messages=[{"role": "user", "content": prompt}],
    )

Caching: AnthropicBedrock supports the same `cache_control` structure as the
direct Anthropic API — no functional changes needed at call sites. Cache hit
metrics come back in `resp.usage.cache_read_input_tokens` etc., identical
shape.

Backend selection:
  - If USE_BEDROCK=0 OR ANTHROPIC_API_KEY is set without USE_BEDROCK=1, use
    the direct Anthropic API.
  - If USE_BEDROCK=1 OR Bedrock creds available without ANTHROPIC_API_KEY,
    use AnthropicBedrock.
  - Default: prefer Bedrock when AWS creds are available, since that's the
    intended deployment path on spinstack.

Env vars consulted (in priority order):
  AWS_BEDROCK_ACCESS_KEY_ID  / AWS_ACCESS_KEY_ID
  AWS_BEDROCK_SECRET_ACCESS_KEY / AWS_SECRET_ACCESS_KEY
  AWS_BEDROCK_REGION / AWS_REGION   (default: us-east-1)
  BEDROCK_MODEL_PREFIX               (default: us.anthropic.)
"""
from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any

_CLIENT_CACHE: dict[str, Any] = {}
_CLIENT_LOCK = threading.Lock()


def _aws_creds_present() -> bool:
    return bool(
        (os.environ.get("AWS_BEDROCK_ACCESS_KEY_ID") or os.environ.get("AWS_ACCESS_KEY_ID"))
        and (os.environ.get("AWS_BEDROCK_SECRET_ACCESS_KEY") or os.environ.get("AWS_SECRET_ACCESS_KEY"))
    )


def use_bedrock() -> bool:
    """Resolve which backend to use.

    Explicit overrides:
      USE_BEDROCK=1     → force Bedrock (must have AWS creds)
      USE_BEDROCK=0     → force direct Anthropic API (must have ANTHROPIC_API_KEY)
    Otherwise auto-detect.
    """
    _ensure_spinstack_env_loaded()
    flag = os.environ.get("USE_BEDROCK")
    if flag == "1":
        return True
    if flag == "0":
        return False
    # Auto-detect: prefer Bedrock if AWS creds present.
    if _aws_creds_present():
        return True
    return False


def _anthropic_api_key() -> str | None:
    """Read direct-API key from env or the spinstack env file."""
    if os.environ.get("ANTHROPIC_API_KEY"):
        return os.environ["ANTHROPIC_API_KEY"]
    try:
        from . import config as _cfg
        p = _cfg.SPINSTACK_ENV
        if p.exists():
            for line in p.read_text().splitlines():
                if line.startswith("ANTHROPIC_API_KEY="):
                    return line.split("=", 1)[1].strip()
    except Exception:
        pass
    return None


def _ensure_spinstack_env_loaded() -> None:
    """Load Anthropic / Bedrock credentials into os.environ if not already set.

    Lookup order:
      1. `.env` at the workspace root (the OSS-standard location). Set
         ANTHROPIC_API_KEY (direct path) and/or
         AWS_BEDROCK_ACCESS_KEY_ID + AWS_BEDROCK_SECRET_ACCESS_KEY +
         AWS_BEDROCK_REGION (Bedrock path) here.
      2. Optional dev-workspace fallback paths discovered via SPINSTACK_ROOT
         (legacy paths kept for backward compatibility with the original
         private workspace; honored only if the path actually exists).

    Naming kept as `_ensure_spinstack_env_loaded` for backward compat with
    older call sites.
    """
    from . import config as _cfg

    # Primary OSS path: the .env at the workspace root.
    _cfg.load_env()

    # Legacy fallbacks — honored only if the user has the dev workspace.
    legacy_sources = []
    if _cfg.SPINSTACK_ROOT.exists():
        legacy_sources = [
            _cfg.SPINSTACK_ROOT / "spinstack_env",
            _cfg.SPINSTACK_ROOT / "build-service" / ".env",
            _cfg.SPINSTACK_ROOT / "email-agent" / ".env",
            _cfg.SPINSTACK_ROOT / "spinstack" / ".env.local",
        ]

    for src in legacy_sources:
        if not src.exists():
            continue
        try:
            for line in src.read_text().splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, _, v = line.partition("=")
                k = k.strip(); v = v.strip().strip('"').strip("'")
                if k and k not in os.environ:
                    os.environ[k] = v
        except Exception:
            continue


def get_client(*, force_direct: bool = False):
    """Return an Anthropic client. Backend = direct API or Bedrock based on env.

    Cached per-backend so repeated calls reuse the same client (Bedrock auth
    has measurable setup overhead — caching keeps p99 latency tight).
    """
    _ensure_spinstack_env_loaded()
    backend = "direct" if force_direct or not use_bedrock() else "bedrock"
    with _CLIENT_LOCK:
        if backend in _CLIENT_CACHE:
            return _CLIENT_CACHE[backend]
        if backend == "bedrock":
            from anthropic import AnthropicBedrock
            access_key = (os.environ.get("AWS_BEDROCK_ACCESS_KEY_ID")
                          or os.environ.get("AWS_ACCESS_KEY_ID"))
            secret_key = (os.environ.get("AWS_BEDROCK_SECRET_ACCESS_KEY")
                          or os.environ.get("AWS_SECRET_ACCESS_KEY"))
            region = (os.environ.get("AWS_BEDROCK_REGION")
                      or os.environ.get("AWS_REGION") or "us-east-1")
            if not access_key or not secret_key:
                raise RuntimeError(
                    "Bedrock requested but AWS creds not found. Set "
                    "AWS_BEDROCK_ACCESS_KEY_ID + AWS_BEDROCK_SECRET_ACCESS_KEY "
                    "(or generic AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY)."
                )
            client = AnthropicBedrock(
                aws_access_key=access_key,
                aws_secret_key=secret_key,
                aws_region=region,
            )
        else:
            import anthropic
            api_key = _anthropic_api_key()
            if not api_key:
                raise RuntimeError(
                    "Direct Anthropic API requested but ANTHROPIC_API_KEY not "
                    "set. Set USE_BEDROCK=1 to use Bedrock instead."
                )
            client = anthropic.Anthropic(api_key=api_key)
        _CLIENT_CACHE[backend] = client
        return client


# ── Model-ID resolution ───────────────────────────────────────────────────────
# Direct Anthropic API model names: e.g. "claude-sonnet-4-6"
# Bedrock model IDs:                 e.g. "us.anthropic.claude-sonnet-4-6"
#
# When using Bedrock, prepend the region-cross prefix (default "us.anthropic.")
# to any direct-API model name. Already-prefixed names pass through.

_BEDROCK_PREFIX = os.environ.get("BEDROCK_MODEL_PREFIX", "us.anthropic.")

# Explicit map for the models we use day-to-day. Bedrock's identifier
# conventions vary by model: Sonnet uses no version suffix, Haiku-4-5 needs
# `-v1:0`. Verified empirically via live calls. Override or extend by setting
# BEDROCK_MODEL_MAP env var as 'name=id,name=id'.
_BEDROCK_MODEL_MAP: dict[str, str] = {
    "claude-sonnet-4-6":            "us.anthropic.claude-sonnet-4-6",
    "claude-haiku-4-5-20251001":    "us.anthropic.claude-haiku-4-5-20251001-v1:0",
    "claude-opus-4-1-20250805":     "us.anthropic.claude-opus-4-1-20250805-v1:0",
}
_env_map = os.environ.get("BEDROCK_MODEL_MAP", "")
if _env_map:
    for pair in _env_map.split(","):
        if "=" in pair:
            k, _, v = pair.partition("=")
            _BEDROCK_MODEL_MAP[k.strip()] = v.strip()


def resolve_model(model: str) -> str:
    """Map a model name to the backend-appropriate ID.

    Bedrock IDs vary by model — some need version suffixes (Haiku-4-5
    requires `-v1:0`), others don't (Sonnet-4-6 rejects the suffix). Use the
    explicit map first; fall back to a prefix-only construction for unknown
    models.

    Non-Anthropic models (gpt-*, deepseek-*, gemini-*) pass through.
    """
    if not use_bedrock():
        return model
    if not model.startswith("claude"):
        return model
    # Already a region-prefixed Bedrock ID? Pass through.
    if model.startswith("us.") or model.startswith("eu.") or model.startswith("apac."):
        return model
    if model in _BEDROCK_MODEL_MAP:
        return _BEDROCK_MODEL_MAP[model]
    # Unknown model — best-effort: prepend region.provider. Caller should
    # add an entry to _BEDROCK_MODEL_MAP if this turns out wrong.
    return _BEDROCK_PREFIX + model


def backend_name() -> str:
    """Return 'bedrock' or 'direct' — useful for diagnostic logging."""
    return "bedrock" if use_bedrock() else "direct"
