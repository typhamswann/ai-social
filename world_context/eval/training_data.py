"""Training-data extraction for fine-tuning small models on each engagement
call site.

Each call site has its own extractor that:
  1. Walks engagement run JSONLs in an allowlisted cohort set (skip stale prompts).
  2. Reconstructs the input that the model saw (using current persona + item state).
  3. Pairs it with the historical output the LLM produced.
  4. Filters on a per-call-site quality rule so we don't train on records where
     the signal is corrupted by downstream gate overlap, model errors, or
     duplicate (persona, item) pairs across runs.

Design choices documented inline so the next reviewer can sanity-check the
quality assumptions before kicking off a fine-tune.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

# ─── Cohort allowlist ─────────────────────────────────────────────────────────
# Cohorts whose engagement runs used the CURRENT prompts. Stale-prompt runs are
# excluded because training on them would teach the small model the old prompt's
# behavior. Update this list when prompts change materially. The
# `cohort_label` argument to each extractor wins over this default if passed.

CURRENT_PROMPT_COHORTS: set[str] = {
    # 2026-05-13 budgeted-allocator + life-world block + experience genres
    "budgeted_v3",
    # add new cohorts here as prompts stabilize on new commits
}


# Engagement directories — both the main pool and the Twitter pool.
ENGAGEMENT_ROOTS: list[Path] = [
    Path("data/engagement"),
    Path("data/engagement_twitter"),
]


# ─── Common types ─────────────────────────────────────────────────────────────

@dataclass
class TrainingExample:
    """One (input, output, metadata) row, written as JSONL for fine-tuning."""
    call_site: str
    persona_id: str
    item_id: str
    sim_date: str
    cohort: str
    # `input_messages` is the OpenAI chat-format prompt (system + user) so it
    # can be used directly by Together/Fireworks fine-tune APIs. Reconstructed
    # from current persona + item state.
    input_messages: list[dict]
    # Output is the historical model response (verbatim, post-parsed if needed).
    output: str
    # Whether downstream gates agreed with this output. True = high-confidence
    # training signal. False = excluded by quality filter (kept in output for
    # auditing but flagged).
    quality_pass: bool = True
    # Free-form metadata for traceability.
    meta: dict = field(default_factory=dict)


@dataclass
class ExtractionStats:
    n_scanned: int = 0
    n_skipped_cohort: int = 0
    n_skipped_quality: int = 0
    n_skipped_dedup: int = 0
    n_skipped_no_input: int = 0
    n_emitted: int = 0


# ─── Cohort discovery ─────────────────────────────────────────────────────────

def discover_cohort_dirs(allowlist: set[str] | None = None) -> list[tuple[Path, str, str]]:
    """Return (cohort_dir, sim_date, cohort_label) for every engagement dir
    whose label is in the allowlist (defaults to CURRENT_PROMPT_COHORTS).

    Dir naming convention: '<date>_cohort_<label>' (cohort-tagged) or '<date>'
    (legacy, untagged — label = '' which is never in the allowlist).
    """
    allow = allowlist if allowlist is not None else CURRENT_PROMPT_COHORTS
    out: list[tuple[Path, str, str]] = []
    for root in ENGAGEMENT_ROOTS:
        if not root.exists():
            continue
        for d in sorted(root.iterdir()):
            if not d.is_dir():
                continue
            name = d.name
            if "_cohort_" in name:
                sim_date, _, label = name.partition("_cohort_")
                if label in allow:
                    out.append((d, sim_date, label))
    return out


def _action_records(jsonl_path: Path) -> Iterable[dict]:
    """Yield action records from one engagement JSONL. Tolerates malformed lines."""
    if not jsonl_path.exists():
        return
    for line in jsonl_path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            yield json.loads(line)
        except Exception:
            continue


# ─── Persona / item reconstruction helpers ───────────────────────────────────

def _load_persona_dir(persona_id: str, persona_root: Path) -> dict | None:
    pdir = persona_root / persona_id
    if not pdir.exists():
        return None
    out: dict = {"persona_id": persona_id}
    for fname, key in [
        ("persona.md", "persona_md"),
        ("samples.jsonl", "samples_jsonl"),
        ("engagement_fingerprint.json", "fingerprint"),
        ("genre_voice.json", "genre_voice"),
    ]:
        p = pdir / fname
        if not p.exists():
            continue
        try:
            if fname.endswith(".json"):
                out[key] = json.loads(p.read_text())
            else:
                out[key] = p.read_text()
        except Exception:
            pass
    # Title from members.json (first member's title — best effort)
    members_path = pdir / "members.json"
    if members_path.exists():
        try:
            members = json.loads(members_path.read_text())
            if members:
                out["title"] = members[0].get("title") or "an online persona"
                out["handle"] = members[0].get("handle") or ""
        except Exception:
            pass
    return out


def _load_item(item_id: str, db_path: Path = Path("data/world_context.duckdb")) -> dict | None:
    if not db_path.exists() or not item_id:
        return None
    try:
        import duckdb
        con = duckdb.connect(str(db_path), read_only=True)
        row = con.execute(
            "SELECT item_id, source_id, title, body, url, author_handle, published_at, metrics "
            "FROM items WHERE item_id = ? LIMIT 1",
            [item_id],
        ).fetchone()
        con.close()
        if not row:
            return None
        return {
            "item_id": row[0], "source_id": row[1], "title": row[2] or "",
            "body": row[3] or "", "url": row[4] or "",
            "author_handle": row[5] or "", "published_at": row[6],
            "metrics": row[7] or "{}",
        }
    except Exception:
        return None


def _load_platform_post(post_id: str, db_path: Path = Path("data/world_context.duckdb")) -> dict | None:
    """Phase B inputs reference platform_posts (other personas' drafts) — load
    by post_id."""
    if not db_path.exists() or not post_id:
        return None
    try:
        import duckdb
        con = duckdb.connect(str(db_path), read_only=True)
        row = con.execute(
            "SELECT post_id, persona_id, body, item_type, sim_date, metrics "
            "FROM platform_posts WHERE post_id = ? LIMIT 1",
            [post_id],
        ).fetchone()
        con.close()
        if not row:
            return None
        return {
            "post_id": row[0], "persona_id": row[1], "body": row[2] or "",
            "item_type": row[3], "sim_date": row[4], "metrics": row[5] or "{}",
        }
    except Exception:
        return None


# ─── Extractor: voice_check ──────────────────────────────────────────────────
#
# QUALITY FILTERING RULES:
#   1. Skip if voice_check_verdict is missing (no real signal).
#   2. Skip if reason looks like a model error ("no api key", "parse err",
#      "top-tier err"). These are infra failures, not voice judgments.
#   3. Skip if lexical_audit ALSO killed the draft (overlapping rejection
#      signal — can't isolate that voice was the deciding factor).
#   4. Include positive examples (verdict=match) only when the draft survived
#      to materialize (post_decision='DRAFT' AND post_draft non-empty AND no
#      gate-kill notes).
#   5. Dedup by (persona_id, draft_hash) — same persona seeing the same draft
#      twice is one signal.

_VOICE_CHECK_ERR_PHRASES = (
    "no api", "parse err", "top-tier err", "no json", "empty response",
)


def _is_voice_check_error(reasons: list[str] | None) -> bool:
    if not reasons:
        return False
    blob = " ".join(str(r).lower() for r in reasons)
    return any(p in blob for p in _VOICE_CHECK_ERR_PHRASES)


def _lexical_audit_killed(record: dict) -> bool:
    """Did the lexical audit reject the draft (ban-list hit or compression
    score above threshold)? Used to exclude voice_check examples that
    overlap with lexical failure modes."""
    la = record.get("lexical_audit") or {}
    if not isinstance(la, dict):
        return False
    if la.get("passed") is False:
        return True
    notes = record.get("notes") or []
    return any("lexical_audit" in str(n) for n in notes if isinstance(n, str))


def extract_voice_check(
    *,
    allowlist: set[str] | None = None,
    persona_root: Path = Path("personas_twitter"),
) -> tuple[list[TrainingExample], ExtractionStats]:
    """Build voice_check training examples from cohort engagement output.

    Input: draft text + persona writing samples + genre + platform exemplars.
    Output: JSON verdict {match|off, reasons}.
    """
    # We import the friction module to reuse its persona-block builder so the
    # training input format matches what the production model sees. Done
    # lazily because it has heavy imports.
    from ..engagement.friction import (
        _build_voice_check_persona_block, _VOICE_CHECK_SYSTEM_GLOBAL,
    )
    from ..sim import genres as _genres
    from ..sim import platform_identity as pid

    stats = ExtractionStats()
    out: list[TrainingExample] = []
    seen: set[tuple[str, str]] = set()  # dedup key

    for cohort_dir, sim_date, cohort_label in discover_cohort_dirs(allowlist):
        for jsonl in cohort_dir.glob("p_*.jsonl"):
            # Strip __<tag> suffix if present (A2 backfill = same persona)
            stem = jsonl.stem
            if "__" in stem:
                stem = stem.split("__", 1)[0]
            persona_id = stem
            persona = _load_persona_dir(persona_id, persona_root)
            if not persona:
                continue
            for r in _action_records(jsonl):
                stats.n_scanned += 1
                verdict = r.get("voice_check_verdict")
                if not verdict:
                    continue
                # Pull reasons from the audit notes (the voice_check
                # 'reasons' list is captured into action.notes by
                # decide_for_persona_budgeted).
                reasons = []
                for n in (r.get("notes") or []):
                    if isinstance(n, str) and n.startswith("voice_check:") or \
                            isinstance(n, str) and n.startswith("ambient voice_check:"):
                        reasons.append(n)
                if _is_voice_check_error(reasons):
                    stats.n_skipped_quality += 1
                    continue
                # Lexical-audit overlap rule
                if verdict == "off" and _lexical_audit_killed(r):
                    stats.n_skipped_quality += 1
                    continue
                # For 'match', require the draft survived (post_decision=DRAFT
                # AND post_draft non-empty). For 'off', accept any draft
                # (the draft can be empty if downstream nulled it).
                draft = r.get("post_draft") or ""
                if verdict == "match" and (
                    r.get("post_decision") != "DRAFT" or not draft.strip()
                ):
                    stats.n_skipped_quality += 1
                    continue
                if not draft and verdict != "off":
                    stats.n_skipped_quality += 1
                    continue
                # Dedup
                draft_hash = hashlib.sha1(draft.encode("utf-8", errors="ignore")).hexdigest()[:12]
                key = (persona_id, draft_hash)
                if key in seen:
                    stats.n_skipped_dedup += 1
                    continue
                seen.add(key)

                # Reconstruct input. The voice_check call's system blocks are:
                #   global (invariant)  +  persona block (per-persona writing samples)
                # User text includes genre + draft + platform exemplars. We
                # don't have the exact platform_exemplars used at call time;
                # use empty (model handles it). This is a known reconstruction
                # gap — flagged in meta so reviewers can see it.
                target_samples_raw = persona.get("samples_jsonl") or ""
                # Extract simple sample bodies (limit ~5K each)
                target_samples: list[str] = []
                elsewhere_samples: list[str] = []
                for line in target_samples_raw.splitlines()[:60]:
                    try:
                        s = json.loads(line)
                    except Exception:
                        continue
                    body = (s.get("body") or "").strip()
                    if not body:
                        continue
                    plat = s.get("platform") or ""
                    if plat in ("twitter", "x"):
                        target_samples.append(body)
                    else:
                        elsewhere_samples.append(body)
                persona_block = _build_voice_check_persona_block(
                    persona_title=persona.get("title"),
                    target_medium_samples=target_samples,
                    elsewhere_samples=elsewhere_samples,
                )
                genre_id = r.get("post_genre") or "take"
                genre = _genres.GENRES.get(genre_id) or _genres.GENRES["take"]
                g_min, g_max = genre.length_band
                user_text = (
                    f"GENRE for this draft: {genre.label}\n"
                    f"GENRE DEFINITION: {genre.classifier_description}\n"
                    f"EXPECTED LENGTH FOR THIS GENRE: {g_min}-{g_max} chars.\n\n"
                    f"CANDIDATE POST:\n{draft}\n\n"
                    f"PLATFORM EXAMPLES (real high-quality posts on {pid.SIMULATED_PLATFORM_NAME}, for medium\n"
                    f"calibration — these span all genres so prioritize the GENRE definition for shape):\n"
                    f"(no platform exemplars in this reconstructed training example)\n"
                )
                # The OUTPUT we have is just the verdict word + a reason note.
                # Normalize to the JSON schema the model emits.
                output_json = json.dumps({
                    "verdict": verdict,
                    "reasons": reasons[:3],
                })
                ex = TrainingExample(
                    call_site="voice_check",
                    persona_id=persona_id,
                    item_id=r.get("item_id", ""),
                    sim_date=sim_date,
                    cohort=cohort_label,
                    input_messages=[
                        {"role": "system", "content": _VOICE_CHECK_SYSTEM_GLOBAL},
                        {"role": "system", "content": persona_block},
                        {"role": "user", "content": user_text},
                    ],
                    output=output_json,
                    quality_pass=True,
                    meta={
                        "genre_id": genre_id,
                        "post_decision": r.get("post_decision"),
                        "lexical_passed": (r.get("lexical_audit") or {}).get("passed"),
                        "reconstruct_gaps": ["platform_exemplars_unavailable"],
                    },
                )
                out.append(ex)
                stats.n_emitted += 1
    return out, stats


# ─── Extractor: Phase B triage ───────────────────────────────────────────────
#
# QUALITY FILTERING RULES:
#   1. Skip if triage_relevant is missing.
#   2. Skip stranger short-circuits (deterministic, not LLM output).
#   3. Cross-reference downstream actions for ground truth:
#       relevant=true confirmed if upvote/repost/save/reply/quote_draft fired
#       relevant=true unconfirmed if no downstream action (model said yes but
#         engagement decision said no — still useful as positive example)
#       relevant=false has no downstream signal needed
#   4. Dedup by (persona_id, post_id).
#   5. Skip records where the parent post body is empty (no real input).

def _stranger_short_circuit(notes: list) -> bool:
    if not notes:
        return False
    return any(
        isinstance(n, str) and "stranger short-circuit" in n
        for n in notes
    )


def extract_phase_b_triage(
    *,
    allowlist: set[str] | None = None,
    persona_root: Path = Path("personas_twitter"),
) -> tuple[list[TrainingExample], ExtractionStats]:
    """Build Phase B triage examples (persona looks at a cohort post and
    decides: relevant to me, yes/no).

    Input: persona blurb + fingerprint snippet + post body.
    Output: JSON {relevant: bool, why: str}.
    """
    from ..engagement.decisions import PLATFORM_TRIAGE_PROMPT

    stats = ExtractionStats()
    out: list[TrainingExample] = []
    seen: set[tuple[str, str]] = set()

    for cohort_dir, sim_date, cohort_label in discover_cohort_dirs(allowlist):
        for jsonl in cohort_dir.glob("platform__p_*.jsonl"):
            stem = jsonl.stem.replace("platform__", "")
            if "__" in stem:
                stem = stem.split("__", 1)[0]
            persona_id = stem
            persona = _load_persona_dir(persona_id, persona_root)
            if not persona:
                continue
            for r in _action_records(jsonl):
                stats.n_scanned += 1
                if "triage_relevant" not in r:
                    continue
                triage_value = r.get("triage_relevant")
                if triage_value is None:
                    continue
                if _stranger_short_circuit(r.get("notes")):
                    stats.n_skipped_quality += 1
                    continue
                post_id = r.get("item_id") or ""
                parent = _load_platform_post(post_id)
                if not parent or not (parent.get("body") or "").strip():
                    stats.n_skipped_no_input += 1
                    continue
                key = (persona_id, post_id)
                if key in seen:
                    stats.n_skipped_dedup += 1
                    continue
                seen.add(key)

                # Parse reason from notes
                why = ""
                for n in (r.get("notes") or []):
                    if isinstance(n, str) and n.startswith("platform-triage:"):
                        why = n[len("platform-triage:"):].strip()
                        break
                # Downstream-action confirmation flag
                confirmed = bool(
                    r.get("upvote") or r.get("repost") or r.get("save") or
                    r.get("reply_draft") or r.get("quote_draft")
                )
                # Build the input message. Use the actual PLATFORM_TRIAGE_PROMPT
                # template so model sees production format.
                title = persona.get("title", "an online persona")
                blurb = (persona.get("persona_md") or "")[:1500]
                fingerprint_block = "(fingerprint block reconstructed at eval time)"
                user_text = PLATFORM_TRIAGE_PROMPT.format(
                    persona_title=title,
                    body=(parent.get("body") or "")[:1200],
                    original_author=parent.get("persona_id") or "another user",
                    original_descriptor="",
                    persona_blurb=blurb,
                    fingerprint_block=fingerprint_block,
                )
                output_json = json.dumps({
                    "relevant": bool(triage_value),
                    "why": why[:200],
                })
                ex = TrainingExample(
                    call_site="phase_b_triage",
                    persona_id=persona_id,
                    item_id=post_id,
                    sim_date=sim_date,
                    cohort=cohort_label,
                    input_messages=[{"role": "user", "content": user_text}],
                    output=output_json,
                    quality_pass=True,
                    meta={
                        "downstream_confirmed": confirmed,
                        "reconstruct_gaps": ["fingerprint_block_placeholder"],
                    },
                )
                out.append(ex)
                stats.n_emitted += 1
    return out, stats


# ─── Extractor: Phase B engagement (upvote / repost / save) ──────────────────
#
# QUALITY FILTERING:
#   1. Only triage_relevant=true records (engagement only fires after triage).
#   2. Skip stranger short-circuits (deterministic prior, not LLM output).
#   3. Skip records where the LLM call errored (notes contain "platform-eng err").
#   4. Dedup by (persona_id, post_id).

def extract_phase_b_engagement(
    *,
    allowlist: set[str] | None = None,
    persona_root: Path = Path("personas_twitter"),
) -> tuple[list[TrainingExample], ExtractionStats]:
    """Phase B engagement decision (upvote/save/repost given a triage-relevant
    cohort post)."""
    from ..engagement.decisions import PLATFORM_ENGAGEMENT_PROMPT

    stats = ExtractionStats()
    out: list[TrainingExample] = []
    seen: set[tuple[str, str]] = set()

    for cohort_dir, sim_date, cohort_label in discover_cohort_dirs(allowlist):
        for jsonl in cohort_dir.glob("platform__p_*.jsonl"):
            stem = jsonl.stem.replace("platform__", "")
            if "__" in stem:
                stem = stem.split("__", 1)[0]
            persona_id = stem
            persona = _load_persona_dir(persona_id, persona_root)
            if not persona:
                continue
            for r in _action_records(jsonl):
                stats.n_scanned += 1
                if not r.get("triage_relevant"):
                    continue
                if _stranger_short_circuit(r.get("notes")):
                    stats.n_skipped_quality += 1
                    continue
                notes_str = " ".join(str(n) for n in (r.get("notes") or []))
                if "platform-eng err" in notes_str:
                    stats.n_skipped_quality += 1
                    continue
                # Stranger deterministic prior also skipped (model didn't decide)
                if "stranger deterministic prior" in notes_str:
                    stats.n_skipped_quality += 1
                    continue
                post_id = r.get("item_id") or ""
                parent = _load_platform_post(post_id)
                if not parent or not (parent.get("body") or "").strip():
                    stats.n_skipped_no_input += 1
                    continue
                key = (persona_id, post_id)
                if key in seen:
                    stats.n_skipped_dedup += 1
                    continue
                seen.add(key)

                title = persona.get("title", "an online persona")
                blurb = (persona.get("persona_md") or "")[:1500]
                user_text = PLATFORM_ENGAGEMENT_PROMPT.format(
                    persona_title=title,
                    body=(parent.get("body") or "")[:1200],
                    original_author=parent.get("persona_id") or "another user",
                    original_descriptor="",
                    persona_blurb=blurb,
                    fingerprint_block="(fingerprint block reconstructed at eval time)",
                )
                output_json = json.dumps({
                    "upvote": bool(r.get("upvote")),
                    "repost": bool(r.get("repost")),
                    "save": bool(r.get("save")),
                })
                ex = TrainingExample(
                    call_site="phase_b_engagement",
                    persona_id=persona_id,
                    item_id=post_id,
                    sim_date=sim_date,
                    cohort=cohort_label,
                    input_messages=[{"role": "user", "content": user_text}],
                    output=output_json,
                    quality_pass=True,
                    meta={"reconstruct_gaps": ["fingerprint_block_placeholder"]},
                )
                out.append(ex)
                stats.n_emitted += 1
    return out, stats


# ─── Extractor: Phase A friction (PASS / DRAFT + text) ───────────────────────
#
# QUALITY FILTERING (most strict because we want only HIGH-QUALITY drafts):
#   1. PASS examples: skip if friction errored (notes contain "friction err").
#   2. DRAFT examples: REQUIRE the draft survived to materialize. This means:
#        - post_draft non-empty
#        - voice_check_verdict != 'off' (or absent — ambient drafts skip vc)
#        - lexical_audit.passed != False
#        - life_world_audit didn't kill (no "INCOHERENT" in notes)
#      Drafts killed by downstream gates are EXCLUDED — training on them
#      would teach the small model to imitate junk Sonnet output.
#   3. Dedup by (persona_id, item_id).
#   4. SKIP records where input reconstruction is infeasible (no item in DB,
#      no persona context).

def _life_world_killed(notes: list) -> bool:
    if not notes:
        return False
    return any(
        isinstance(n, str) and ("life_world_audit: INCOHERENT" in n or
                                  "life_world_audit:INCOHERENT" in n)
        for n in notes
    )


def extract_phase_a_friction(
    *,
    allowlist: set[str] | None = None,
    persona_root: Path = Path("personas_twitter"),
    keep_pass: bool = True,
) -> tuple[list[TrainingExample], ExtractionStats]:
    """Phase A friction PASS / DRAFT decision. Most complex extractor because
    the reconstruction needs item body, genre context, persona writing samples,
    and (ideally) the per-call context bundle that wasn't preserved in action
    records.

    For Phase 1 the reconstructed input is MINIMAL — we only include what we
    can reliably recover. The user_text gap is flagged in meta. Going forward,
    prompt_logging.py will capture the exact prompt for future runs.
    """
    from ..sim import genres as _genres

    stats = ExtractionStats()
    out: list[TrainingExample] = []
    seen: set[tuple[str, str]] = set()

    for cohort_dir, sim_date, cohort_label in discover_cohort_dirs(allowlist):
        # Phase A jsonls are NOT prefixed with platform__
        for jsonl in cohort_dir.glob("p_*.jsonl"):
            stem = jsonl.stem
            if "__" in stem:
                stem = stem.split("__", 1)[0]
            persona_id = stem
            persona = _load_persona_dir(persona_id, persona_root)
            if not persona:
                continue
            for r in _action_records(jsonl):
                stats.n_scanned += 1
                decision = r.get("post_decision")
                if decision not in ("PASS", "DRAFT"):
                    continue
                notes_str = " ".join(str(n) for n in (r.get("notes") or []))
                if "friction err" in notes_str:
                    stats.n_skipped_quality += 1
                    continue
                draft = r.get("post_draft") or ""
                if decision == "DRAFT":
                    # Quality bar: only keep drafts that survived all gates.
                    if not draft.strip():
                        stats.n_skipped_quality += 1
                        continue
                    if r.get("voice_check_verdict") == "off":
                        stats.n_skipped_quality += 1
                        continue
                    la = r.get("lexical_audit") or {}
                    if isinstance(la, dict) and la.get("passed") is False:
                        stats.n_skipped_quality += 1
                        continue
                    if _life_world_killed(r.get("notes")):
                        stats.n_skipped_quality += 1
                        continue
                elif decision == "PASS":
                    if not keep_pass:
                        continue
                item_id = r.get("item_id") or ""
                if not item_id or item_id.startswith("unfilled:") or \
                        item_id.startswith("ambient:"):
                    # Skip synthetic unfilled-slot markers + ambient rows that
                    # don't have a real item to anchor the input on.
                    stats.n_skipped_no_input += 1
                    continue
                item = _load_item(item_id)
                if not item or not (item.get("body") or "").strip():
                    stats.n_skipped_no_input += 1
                    continue
                key = (persona_id, item_id)
                if key in seen:
                    stats.n_skipped_dedup += 1
                    continue
                seen.add(key)

                # Reconstructed input: persona context + item body + genre.
                # Production input is much richer (context bundle, exemplars,
                # life-world block, etc.). For Phase 1 we capture the
                # minimal-but-honest version and note the gap.
                title = persona.get("title", "an online persona")
                blurb = (persona.get("persona_md") or "")[:2000]
                genre_id = r.get("post_genre") or "take"
                genre = _genres.GENRES.get(genre_id) or _genres.GENRES["take"]
                g_min, g_max = genre.length_band
                frame = r.get("post_frame") or "B"
                user_text = (
                    f"You are {title}, posting.\n\n"
                    f"PERSONA: {blurb}\n\n"
                    f"GENRE: {genre.label} ({genre.id}) — {genre.classifier_description}\n"
                    f"LENGTH BUDGET: {g_min}-{g_max} chars\n"
                    f"FRAME: {frame}\n\n"
                    f"TRIGGER ITEM:\n"
                    f"  TITLE: {item.get('title') or ''}\n"
                    f"  BODY: {(item.get('body') or '')[:1200]}\n"
                    f"  SOURCE: {item.get('source_id') or ''}\n\n"
                    f"Output exactly:\n  PASS\n  <reason>\nor\n  DRAFT\n  <post text>"
                )
                # Output is just the decision word + draft text
                if decision == "DRAFT":
                    output = f"DRAFT\n{draft}"
                else:
                    # Pull the pass reason from notes
                    pass_reason = ""
                    for n in (r.get("notes") or []):
                        if isinstance(n, str) and "friction[" in n:
                            pass_reason = n.split("]:", 1)[-1].strip()[:120]
                            break
                    output = f"PASS\n{pass_reason}"
                ex = TrainingExample(
                    call_site="phase_a_friction",
                    persona_id=persona_id,
                    item_id=item_id,
                    sim_date=sim_date,
                    cohort=cohort_label,
                    input_messages=[{"role": "user", "content": user_text}],
                    output=output,
                    quality_pass=True,
                    meta={
                        "decision": decision,
                        "genre_id": genre_id,
                        "voice_check_verdict": r.get("voice_check_verdict"),
                        "reconstruct_gaps": [
                            "platform_exemplars_unavailable",
                            "context_bundle_unavailable",
                            "life_world_block_unavailable",
                            "stance_memory_unavailable",
                        ],
                    },
                )
                out.append(ex)
                stats.n_emitted += 1
    return out, stats


# ─── Public API ──────────────────────────────────────────────────────────────

EXTRACTORS: dict[str, Callable] = {
    "voice_check":          extract_voice_check,
    "phase_b_triage":       extract_phase_b_triage,
    "phase_b_engagement":   extract_phase_b_engagement,
    "phase_a_friction":     extract_phase_a_friction,
}


def write_jsonl(examples: list[TrainingExample], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for ex in examples:
            f.write(json.dumps({
                "call_site": ex.call_site,
                "persona_id": ex.persona_id,
                "item_id": ex.item_id,
                "sim_date": ex.sim_date,
                "cohort": ex.cohort,
                "messages": ex.input_messages,
                "output": ex.output,
                "quality_pass": ex.quality_pass,
                "meta": ex.meta,
            }) + "\n")
