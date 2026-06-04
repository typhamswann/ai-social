"""Cheap BERT-classifier replacements for the three hot-path LLM calls.

When `USE_BERT_CLASSIFIERS=1`, the engagement loop swaps these in for:
  - phase_b_triage      (decisions.PLATFORM_TRIAGE_PROMPT      → relevant?)
  - phase_b_engagement  (decisions.PLATFORM_ENGAGEMENT_PROMPT  → upvote?)
  - voice_check         (friction.run_voice_check              → off?)

Each predict_* function takes the same inputs the LLM sees and returns the
same JSON-shaped dict, so call sites swap in cleanly.

Models are loaded lazily and cached process-wide. Inference runs on MPS
(Apple Silicon) or CPU — no GPU dependency.

Env var configuration:
  USE_BERT_CLASSIFIERS=1            — opt-in
  BERT_TRIAGE_MODEL=<path>          — default: models/phase_b_triage_bert
  BERT_ENGAGEMENT_MODEL=<path>      — default: models/engagement_upvote_bert_v1
  BERT_VOICE_CHECK_MODEL=<path>     — default: models/voice_check_bert_v6
  BERT_TRIAGE_THRESHOLD=<float>     — default: 0.5
  BERT_ENGAGEMENT_THRESHOLD=<float> — default: 0.5
  BERT_VOICE_CHECK_THRESHOLD=<float>— default: 0.479 (best-F1 on held-out)
"""
from __future__ import annotations

import os
import threading
from typing import Any

_LOCK = threading.Lock()
_CACHE: dict[str, Any] = {}


def _enabled() -> bool:
    return os.environ.get("USE_BERT_CLASSIFIERS") == "1"


def _device():
    import torch
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _load(model_dir: str):
    """Load a (tokenizer, model) pair from disk. Cached process-wide."""
    key = ("model", model_dir)
    with _LOCK:
        if key in _CACHE:
            return _CACHE[key]
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        model = model.to(_device()).eval()
        _CACHE[key] = (tok, model)
        return tok, model


def _predict_prob(model_dir: str, text: str) -> float:
    """Return softmax probability of class 1 (the positive class)."""
    import torch
    import torch.nn.functional as F
    tok, model = _load(model_dir)
    enc = tok(text, truncation=True, max_length=512, return_tensors="pt").to(_device())
    with torch.no_grad():
        logits = model(**enc).logits.float()
    return float(F.softmax(logits, dim=-1)[0, 1].item())


# ── Triage ──────────────────────────────────────────────────────────────────
def predict_triage(prompt_text: str) -> dict:
    """Replacement for the PLATFORM_TRIAGE_PROMPT LLM call.

    Input: the same formatted prompt the LLM would have seen (already
    persona-/post-/fingerprint-substituted).

    Returns the same shape as the LLM JSON response:
        {"relevant": bool, "why": "<note>"}
    """
    model_dir = os.environ.get("BERT_TRIAGE_MODEL", "models/phase_b_triage_bert")
    threshold = float(os.environ.get("BERT_TRIAGE_THRESHOLD", "0.5"))
    prob = _predict_prob(model_dir, prompt_text)
    relevant = prob >= threshold
    return {
        "relevant": relevant,
        "why": f"bert_triage prob={prob:.3f} thr={threshold:.2f}",
    }


# ── Engagement (upvote/repost/save) ─────────────────────────────────────────
def predict_engagement(prompt_text: str, *, relationship_kind: str = "platform_peer") -> dict:
    """Replacement for the PLATFORM_ENGAGEMENT_PROMPT LLM call.

    BERT only learned the `upvote` field (repost was 0% positive in training,
    save was 3% — too rare). Repost and save fall back to the deterministic
    priors the LLM call site uses for strangers, so behavior degrades
    gracefully rather than collapsing to "no engagement".
    """
    import random as _rand
    model_dir = os.environ.get("BERT_ENGAGEMENT_MODEL", "models/engagement_upvote_bert_v1")
    threshold = float(os.environ.get("BERT_ENGAGEMENT_THRESHOLD", "0.5"))
    upvote_prob = _predict_prob(model_dir, prompt_text)
    upvote = upvote_prob >= threshold
    # Deterministic priors for fields BERT didn't learn — mirror the
    # LLM-path stranger fallback rates so distributions stay realistic.
    repost = False  # 0% positive rate in cohort training data
    save = (_rand.random() < 0.005)  # very rare save
    return {
        "upvote": upvote,
        "repost": repost,
        "save": save,
        "why": f"bert_engagement upvote_p={upvote_prob:.3f} thr={threshold:.2f}",
    }


# ── Voice check ─────────────────────────────────────────────────────────────
def predict_voice_check(*, candidate_user_text: str, persona_block: str) -> dict:
    """Replacement for run_voice_check's LLM call.

    Inputs mirror the LLM-call structure:
      candidate_user_text — the per-call user text (genre + draft + platform exemplars)
      persona_block       — the persona's author samples block (cached system block in LLM path)

    BERT was trained on a reshape: candidate_user_text first, then persona_block
    (truncated to 1500 chars). We replicate that here so train/inference parity
    holds.

    Returns the same shape as VoiceCheckResult-as-dict:
        {"verdict": "match" | "off", "reasons": [...]}
    """
    model_dir = os.environ.get("BERT_VOICE_CHECK_MODEL", "models/voice_check_bert_v6")
    # Best-F1 threshold from held-out 100 sweep (R=0.882 at 0.479).
    threshold = float(os.environ.get("BERT_VOICE_CHECK_THRESHOLD", "0.479"))
    text = f"{candidate_user_text}\n\n---\n\n{(persona_block or '')[:1500]}"
    # BERT positive class = "off" (the alert/rejection class)
    off_prob = _predict_prob(model_dir, text)
    verdict = "off" if off_prob >= threshold else "match"
    return {
        "verdict": verdict,
        "reasons": [f"bert_voice_check off_p={off_prob:.3f} thr={threshold:.2f}"],
    }


# ── Standalone check ────────────────────────────────────────────────────────
def predict_standalone(draft: str, *, genre: str = "take") -> tuple[str, str]:
    """Replacement for run_standalone_check (LLM call inside frame=C drafting).

    Returns (verdict, reason) where verdict ∈ {"STANDALONE","REFERENTIAL","SKIPPED"}.
    Matches the LLM-call signature in standalone_check.run_standalone_check.
    """
    if not draft or not draft.strip():
        return ("SKIPPED", "empty draft")
    model_dir = os.environ.get("BERT_STANDALONE_MODEL", "models/standalone_check_bert_v1")
    threshold = float(os.environ.get("BERT_STANDALONE_THRESHOLD", "0.5"))
    text = f"GENRE: {genre}\n\nCANDIDATE POST:\n{draft}"
    referential_prob = _predict_prob(model_dir, text)
    verdict = "REFERENTIAL" if referential_prob >= threshold else "STANDALONE"
    reason = f"bert_standalone ref_p={referential_prob:.3f} thr={threshold:.2f}"
    return (verdict, reason)


# ── Life-world audit ───────────────────────────────────────────────────────
def predict_life_world_audit(*, draft: str, life_world_block: str,
                              genre_id: str = "lived_anecdote") -> dict:
    """Replacement for audit_life_world_coherence (LLM call inside experience-genre drafting).

    Returns: {"coherent": bool, "reason": str}.
    """
    if not draft or not draft.strip():
        return {"coherent": True, "reason": "empty draft (passthrough)"}
    if not life_world_block or not life_world_block.strip():
        return {"coherent": True, "reason": "no life-world (passthrough)"}
    model_dir = os.environ.get("BERT_LIFE_WORLD_MODEL", "models/life_world_audit_bert_v2")
    threshold = float(os.environ.get("BERT_LIFE_WORLD_THRESHOLD", "0.5"))
    text = (f"GENRE: {genre_id}\n\nCANDIDATE POST:\n{draft}\n\n---\n\n"
            f"PERSONA LIFE-WORLD:\n{life_world_block[:1500]}")
    incoherent_prob = _predict_prob(model_dir, text)
    coherent = incoherent_prob < threshold
    return {
        "coherent": coherent,
        "reason": f"bert_lwa incoherent_p={incoherent_prob:.3f} thr={threshold:.2f}",
    }


# ── Classify post (genre — multi-class) ────────────────────────────────────
def _load_label_map(model_dir: str) -> dict[int, str]:
    """Read {idx: genre_name} for a multi-class model from metrics.json
    (saved by train_bert_modal.py with key 'label_map' = {name: idx})."""
    import json as _json
    key = ("label_map", model_dir)
    with _LOCK:
        if key in _CACHE:
            return _CACHE[key]
    inv: dict[int, str] = {}
    p = os.path.join(model_dir, "metrics.json")
    if os.path.exists(p):
        try:
            m = _json.load(open(p))
            lm = m.get("label_map") or {}
            inv = {int(v): k for k, v in lm.items()}
        except Exception:
            pass
    _CACHE[key] = inv
    return inv


def predict_genre(body: str) -> dict:
    """Replacement for classify_post (multi-class genre classification).

    Returns: {"genre": <id>, "confidence": <float>, "why": str}
    """
    if not body or not body.strip():
        return {"genre": "take", "confidence": 0.0, "why": "empty body"}
    model_dir = os.environ.get("BERT_GENRE_MODEL", "models/classify_post_bert_v1")
    import torch, torch.nn.functional as F
    tok, model = _load(model_dir)
    inv_map = _load_label_map(model_dir)
    enc = tok(body, truncation=True, max_length=512, return_tensors="pt").to(_device())
    with torch.no_grad():
        logits = model(**enc).logits.float()
    probs = F.softmax(logits, dim=-1)[0]
    top_idx = int(probs.argmax().item())
    top_p = float(probs[top_idx].item())
    label = inv_map.get(top_idx) or f"class_{top_idx}"
    return {"genre": label, "confidence": top_p,
            "why": f"bert_genre top_p={top_p:.3f}"}


def warm_up() -> None:
    """Optional: load all models eagerly (e.g. at process start so the
    first inference doesn't pay the load cost)."""
    if not _enabled():
        return
    for env_name, default in [
        ("BERT_TRIAGE_MODEL",     "models/phase_b_triage_bert"),
        ("BERT_ENGAGEMENT_MODEL", "models/engagement_upvote_bert_v1"),
        ("BERT_VOICE_CHECK_MODEL","models/voice_check_bert_v6"),
        ("BERT_STANDALONE_MODEL", "models/standalone_check_bert_v1"),
        ("BERT_LIFE_WORLD_MODEL", "models/life_world_audit_bert_v2"),
        ("BERT_GENRE_MODEL",      "models/classify_post_bert_v1"),
    ]:
        path = os.environ.get(env_name, default)
        if os.path.isdir(path):
            _load(path)
