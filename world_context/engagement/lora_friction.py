"""Client for the LoRA friction inference endpoint on Modal.

When USE_LORA_FRICTION=1, friction.py routes its post-drafting LLM call
through this module instead of Anthropic/OpenAI. The Modal endpoint loads
Qwen 14B + the thinking-v2 LoRA adapter once per warm container; this
module is just the thin local wrapper that:

  1. Builds the messages array in the shape the model was trained on
     (3 messages: global rules system + persona block system + user)
  2. Calls the Modal serving function
  3. Strips <think>...</think> from the output so the rest of the engagement
     pipeline sees a clean "PASS\\n<reason>" or "DRAFT\\n<body>" — matching
     what Opus/Sonnet would have returned

Cold-start latency: ~30-60s on first call per warm window (the cls keeps
warm 10 min after last call). Per-call generation: ~2-5s on H100.

Env vars:
  USE_LORA_FRICTION=1                   — opt-in
  LORA_FRICTION_ADAPTER_TAG=<modal-tag> — defaults to thinking-v2 adapter
  LORA_FRICTION_BASE=<hf-id>            — defaults to Qwen 14B instruct
"""
from __future__ import annotations

import os
import re
import threading
from typing import Any

_LOCK = threading.Lock()
_CLIENT_CACHE: dict[str, Any] = {}

_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


def _enabled() -> bool:
    return os.environ.get("USE_LORA_FRICTION") == "1"


def _get_modal_cls():
    """Resolve and cache a handle to the Modal serving class."""
    with _LOCK:
        if "cls" in _CLIENT_CACHE:
            return _CLIENT_CACHE["cls"]
        import modal
        # The app name + class name must match scripts/lora_friction_serve_modal.py
        Cls = modal.Cls.from_name("ai-social-friction-lora-serve", "FrictionLoRA")
        instance = Cls()
        _CLIENT_CACHE["cls"] = instance
        return instance


def strip_thinking(text: str) -> str:
    """Remove <think>...</think> blocks. The rest of the pipeline parses the
    first line as PASS/DRAFT/other, so we need this gone."""
    if not text:
        return ""
    return _THINK_RE.sub("", text).strip()


def call_lora_friction(global_block: str, persona_block: str, user_text: str,
                        max_new_tokens: int = 600) -> tuple[str, dict]:
    """Drop-in replacement for friction's _call_with_cache when LoRA is on.

    Returns (text, usage_dict) to match the existing signature. Usage
    metrics are stubs — the LoRA path doesn't generate cache-token metrics
    the way Bedrock does.
    """
    messages = [
        {"role": "system", "content": global_block},
        {"role": "system", "content": persona_block},
        {"role": "user",   "content": user_text},
    ]
    cls = _get_modal_cls()
    raw = cls.generate.remote(messages=messages, max_new_tokens=max_new_tokens)
    text = strip_thinking(raw)
    usage = {
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
        "lora_raw_chars": len(raw),
        "lora_stripped_chars": len(text),
    }
    return text, usage


# Optional: warm-up at process start
def warm_up() -> None:
    if not _enabled():
        return
    try:
        _get_modal_cls()
    except Exception:
        pass
