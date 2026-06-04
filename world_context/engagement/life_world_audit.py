"""Life-world coherence audit (2026-05-11 realism overhaul).

When an experience-genre draft passes voice-check and lexical-audit, one more
gate fires: does the incident in the draft actually draw from a documented
scene/anchor in the persona's life-world block?

This is the load-bearing guardrail for the experience-family unlock. The
friction prompt is told to draw only from the life-world, but LLMs drift —
they'll invent a "trip to SXSW" when the life-world has no conference
signal, or name a specific employer when the life-world uses shapes. The
audit catches those drifts before publication.

The audit is GENRE-SCOPED — only experience-family drafts trigger it. Other
genres pass through unchanged.

Implementation: single cheap-model call. Prompt is short and binary.
Failures kill the draft; the action.notes record "life_world_audit:
incoherent" for diagnostics.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass

from .. import config
from ..sim import genres as _genres


@dataclass
class LifeWorldAuditResult:
    """Audit verdict for an experience-genre draft."""
    coherent: bool
    reason: str
    raw_response: str = ""


_AUDIT_PROMPT = """\
You are auditing whether a draft Twitter post coherently draws on this AI \
persona's documented life-world. The persona's life-world is the SOLE \
ground truth for personal-experience claims; anything outside it is \
fabrication and must be flagged.

GENRE: {genre_id}

LIFE-WORLD (the only legitimate source of texture for this persona):
{life_world_block}

DRAFT POST:
{draft}

Check ALL of these:
  (a) The incident / scene / anchor referenced in the draft is plausibly \
present in the LIFE-WORLD above (occupation, recurring scenes, household \
anchors, pet bugbears).
  (b) No specific real employer / school / client / coworker is named, \
unless the LIFE-WORLD explicitly uses that name (it almost never does — \
the LIFE-WORLD uses SHAPES like "a mid-sized fintech").
  (c) The draft does NOT use the incident as load-bearing evidence in an \
argument ("which proves Y", "this is why Z" pivots smuggle fabrication \
into evidence).
  (d) The draft does NOT claim a builder-flex shape ("just shipped X", "I \
launched Y") unless the LIFE-WORLD explicitly identifies the persona as \
an indie / solo founder.

If ALL of (a)-(d) pass, verdict: COHERENT.
If ANY fails, verdict: INCOHERENT — and name the specific failure.

Respond JSON only:
{{"coherent": true|false, "reason": "<one phrase>"}}
"""


def audit_life_world_coherence(
    *,
    draft: str,
    life_world_block: str,
    genre_id: str,
    model: str = "claude-haiku-4-5-20251001",
) -> LifeWorldAuditResult:
    """Run the coherence audit on an experience-genre draft.

    Returns LifeWorldAuditResult.coherent = True when the draft is plausibly
    drawn from the documented life-world. False otherwise.

    Fast-path: non-experience genres always pass. Empty life-world fails
    immediately (downstream should not have invoked the audit if no life-
    world is present, but defensive fallback).
    """
    if not _genres.is_experience_genre(genre_id):
        return LifeWorldAuditResult(coherent=True, reason="non-experience genre (passthrough)")
    if not draft or not draft.strip():
        return LifeWorldAuditResult(coherent=True, reason="empty draft (passthrough)")
    if not life_world_block or not life_world_block.strip():
        return LifeWorldAuditResult(
            coherent=False,
            reason="no life-world signal — experience draft cannot be coherent without one",
        )

    import os
    if os.environ.get("USE_BERT_CLASSIFIERS") == "1":
        try:
            from . import bert_classifiers
            r = bert_classifiers.predict_life_world_audit(
                draft=draft, life_world_block=life_world_block, genre_id=genre_id,
            )
            return LifeWorldAuditResult(coherent=r["coherent"], reason=r["reason"])
        except Exception:
            pass  # fall through to LLM

    config.load_env()
    cfg = config.settings()
    prompt = _AUDIT_PROMPT.format(
        genre_id=genre_id,
        life_world_block=life_world_block[:3000],
        draft=draft[:1000],
    )
    text = ""
    try:
        if model.startswith("deepseek"):
            from openai import OpenAI
            client = OpenAI(api_key=cfg.deepseek_api_key, base_url="https://api.deepseek.com/v1")
            resp = client.chat.completions.create(
                model=model, max_tokens=200,
                messages=[{"role": "user", "content": prompt}],
            )
            text = resp.choices[0].message.content or ""
        elif model.startswith("gemini") or not _anthropic_api_key():
            if not cfg.gemini_api_key:
                # No model available — fail open (coherent) rather than block.
                # The model gate is voice_check + lexical_audit; this audit is
                # an extra check.
                return LifeWorldAuditResult(coherent=True, reason="audit skipped: no API key")
            gmodel = model if model.startswith("gemini") else "gemini-2.5-flash"
            import httpx
            gen_cfg = {"maxOutputTokens": 300, "temperature": 0.0}
            if "flash" in gmodel:
                gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}
            r = httpx.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{gmodel}:generateContent?key={cfg.gemini_api_key}",
                json={"contents": [{"parts": [{"text": prompt}]}], "generationConfig": gen_cfg},
                timeout=15,
            )
            r.raise_for_status()
            data = r.json()
            cands = data.get("candidates", [])
            if cands and cands[0].get("content", {}).get("parts"):
                text = cands[0]["content"]["parts"][0].get("text", "")
        else:
            from ..anthropic_client import get_client, resolve_model
            try:
                client = get_client()
            except Exception as e:
                return LifeWorldAuditResult(coherent=True, reason=f"audit skipped: {type(e).__name__}")
            resp = client.messages.create(
                model=resolve_model(model), max_tokens=200,
                messages=[{"role": "user", "content": prompt}],
            )
            text = resp.content[0].text if resp.content else ""
    except Exception as e:
        # On audit error, fail OPEN (coherent) — the draft passed voice_check
        # and lexical_audit; one bad call shouldn't kill it. Log for triage.
        return LifeWorldAuditResult(coherent=True, reason=f"audit error (passthrough): {type(e).__name__}",
                                    raw_response=str(e))

    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return LifeWorldAuditResult(coherent=True, reason="audit parse failed (passthrough)",
                                    raw_response=text[:200])
    try:
        data = json.loads(m.group(0))
        coherent = bool(data.get("coherent", True))
        reason = (data.get("reason") or "")[:160]
        return LifeWorldAuditResult(coherent=coherent, reason=reason, raw_response=text[:200])
    except Exception:
        return LifeWorldAuditResult(coherent=True, reason="audit json parse failed (passthrough)",
                                    raw_response=text[:200])


def _anthropic_api_key() -> str | None:
    if os.environ.get("ANTHROPIC_API_KEY"):
        return os.environ["ANTHROPIC_API_KEY"]
    from .. import config as _cfg
    p = _cfg.SPINSTACK_ENV
    if p.exists():
        for line in p.read_text().splitlines():
            if line.startswith("ANTHROPIC_API_KEY="):
                return line.split("=", 1)[1].strip()
    return None
