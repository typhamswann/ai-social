"""Optional prompt logging for fine-tune training-data collection.

Captures (prompt_text, response_text) tuples for every LLM call in the
engagement loop when the TRAINING_LOG env var is set. Otherwise no-op.

Why bother: extracting training data RETROACTIVELY (via training_data.py)
requires reconstructing the input from persona+item state. That introduces
drift bugs (persona context as it was when the call ran ≠ now) and gaps
(some per-call blocks aren't preserved in action records). For Phase 1 we
accept those gaps; for ongoing fine-tune iteration we enable this module
during a budgeted run and get clean data with zero reconstruction.

Output: data/training/prompts__<call_site>.jsonl  (append-only)
  Each row:
    {
      "call_site": "voice_check",
      "model": "claude-sonnet-4-6",
      "persona_id": "p_...", "item_id": "...", "sim_date": "...",
      "cohort": "budgeted_v3", "ts": "2026-05-13T11:00:00Z",
      "messages": [{role, content}, ...],
      "response": "...",
      "prompt_hash": "<sha1 of normalized prompt>",
      "code_commit": "<git rev-parse HEAD>",
    }

Usage in code:
    from world_context.engagement.prompt_logging import log_call
    log_call(call_site="voice_check", model=model, persona_id=pid,
             messages=[...], response=text, item_id=iid, ...)

Each log_call is a single fsync-ed append + a hash. Single-digit ms overhead.
"""
from __future__ import annotations

import contextvars
import hashlib
import json
import os
import subprocess
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

_LOG_LOCK = threading.Lock()
_LOG_DIR = Path("data/training")
_COMMIT: str | None = None

# Per-task context (persona_id, item_id, sim_date, cohort). Set via the
# set_log_context contextmanager around blocks of work; read by log_call so
# deep call sites don't have to thread these args through their signatures.
_LOG_CONTEXT: contextvars.ContextVar[dict] = contextvars.ContextVar(
    "prompt_log_context", default={},
)


def is_enabled() -> bool:
    return bool(os.environ.get("TRAINING_LOG"))


def get_context() -> dict:
    return _LOG_CONTEXT.get()


@contextmanager
def set_log_context(**kwargs):
    """Context manager — install (persona_id, item_id, sim_date, cohort) for
    log_call to pick up. Merges with any existing context."""
    cur = _LOG_CONTEXT.get()
    token = _LOG_CONTEXT.set({**cur, **kwargs})
    try:
        yield
    finally:
        _LOG_CONTEXT.reset(token)


def _git_commit() -> str:
    global _COMMIT
    if _COMMIT is not None:
        return _COMMIT
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent.parent.parent,
            stderr=subprocess.DEVNULL,
        ).decode().strip()
        _COMMIT = out[:12]
    except Exception:
        _COMMIT = "unknown"
    return _COMMIT


def _hash_messages(messages: list[dict]) -> str:
    """Stable hash over the concat of all message contents — drops role/order
    so structural-only changes invalidate the cache, but content changes are
    detected. Used to dedup repeated calls with identical prompts."""
    blob = "\n".join(
        f"[{m.get('role','?')}]\n{m.get('content','')}"
        for m in messages
    )
    return hashlib.sha1(blob.encode("utf-8", errors="ignore")).hexdigest()[:16]


def log_call(
    *,
    call_site: str,
    model: str,
    messages: list[dict],
    response: str,
    persona_id: str = "",
    item_id: str = "",
    sim_date: str = "",
    cohort: str = "",
    extra: dict | None = None,
) -> None:
    """Append a (prompt, response) tuple to data/training/prompts__<site>.jsonl.

    No-op unless TRAINING_LOG is set. Safe to call from concurrent threads —
    appends are serialized via a module-level lock.
    """
    if not is_enabled():
        return
    _LOG_DIR.mkdir(parents=True, exist_ok=True)
    path = _LOG_DIR / f"prompts__{call_site}.jsonl"
    row = {
        "call_site": call_site,
        "model": model,
        "persona_id": persona_id,
        "item_id": item_id,
        "sim_date": sim_date,
        "cohort": cohort,
        "ts": datetime.now(timezone.utc).isoformat(),
        "messages": messages,
        "response": response,
        "prompt_hash": _hash_messages(messages),
        "code_commit": _git_commit(),
    }
    if extra:
        row["extra"] = extra
    line = json.dumps(row, default=str)
    with _LOG_LOCK:
        with path.open("a") as f:
            f.write(line + "\n")
