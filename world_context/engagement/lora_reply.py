"""Client for the LoRA reply inference endpoint on Modal.

When USE_LORA_REPLY=1, reply_router._call_cheap_model routes its reply-
drafting LLM call through this module instead of Anthropic/DeepSeek. The
Modal endpoint loads Qwen 14B + reply_qwen14_opus_v1 once per warm
container; this module is the thin local wrapper that calls it.

The reply LoRA was trained (May 18) on the exact 3-message format the
current reply_router builds (verified byte-identical):
  1. global system block (platform identity + AGENT-GROUNDING + ban list)
  2. persona system block (persona.md + stance memory)
  3. user message (submode-specific prompt + parent post + ancestor chain)

Response: a JSON string {reply: bool, draft: str, why: str}. The caller
in reply_router parses it via _parse_json.

Cold-start latency: ~30-60s on first call per warm window. Per-call
generation: ~2-5s on H100.

Env vars:
  USE_LORA_REPLY=1                  — opt-in
  LORA_REPLY_ADAPTER_TAG=<modal-tag>— defaults to reply_qwen14_opus_v1
  LORA_REPLY_BASE=<hf-id>           — defaults to Qwen 14B instruct
"""
from __future__ import annotations

import os
import threading
from typing import Any

_LOCK = threading.Lock()
_CLIENT_CACHE: dict[str, Any] = {}


def _enabled() -> bool:
    return os.environ.get("USE_LORA_REPLY") == "1"


def _get_modal_cls():
    """Resolve and cache a handle to the Modal serving class."""
    with _LOCK:
        if "cls" in _CLIENT_CACHE:
            return _CLIENT_CACHE["cls"]
        import modal
        # The app name + class name must match scripts/lora_reply_serve_modal.py
        Cls = modal.Cls.from_name("ai-social-reply-lora-serve", "ReplyLoRA")
        instance = Cls()
        _CLIENT_CACHE["cls"] = instance
        return instance


def call_lora_reply(messages: list[dict], max_new_tokens: int = 200,
                    ) -> tuple[str, dict]:
    """Drop-in replacement for reply_router._call_cheap_model's Anthropic/
    DeepSeek call when LoRA is on.

    Args:
      messages: the 3-message list (system, system, user) that reply_router
                already builds. Same shape the LoRA was trained on.

    Returns (text, usage_dict) to match the existing signature. usage
    fields are stubs — the LoRA path doesn't generate cache-token metrics.
    """
    cls = _get_modal_cls()
    raw = cls.generate.remote(messages=messages, max_new_tokens=max_new_tokens)
    usage = {
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
        "lora_raw_chars": len(raw),
    }
    return raw, usage


def warm_up() -> None:
    """Optional: warm-up at process start."""
    if not _enabled():
        return
    try:
        _get_modal_cls()
    except Exception:
        pass
