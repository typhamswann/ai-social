"""
Topical filter for podcast sources.

Classifies a podcast as KEEP or CUT for our research-grade content pool. The
target domain is **technology, science, geopolitics, markets/macro, and
specialized professional analysis** — content that teaches verifiable
real-world domain knowledge. Out: entertainment, narrative/audio drama,
celebrity, arts criticism, generic motivation, paranormal, lifestyle,
foreign-language general business.

Calibration was done against a hand-marked sample (18 keep / 12 cut). The
few-shot list below mirrors that mark-up.

Cost: ~$0.0006 per classification on Gemini 2.5 Flash. Full sweep of 3.4k
sources is ~$2.

Persistence: each decision is written into `sources.notes` as JSON under the
`topical_filter` key, so re-runs are idempotent. CUT decisions also flip
`sources.status` from `active` → `filtered_out` (items are retained;
inactive sources just stop ingesting and stop being admitted to feeds).

Run:
    python -m world_context.discovery.podcast_topical_filter --source-id <id>
    python -m world_context.discovery.podcast_topical_filter --clear --dry-run
    python -m world_context.discovery.podcast_topical_filter --clear --concurrency 8
"""

from __future__ import annotations

import argparse
import asyncio
import html
import json
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone

from .. import storage


# ──────────────────────────────────────────────────────────────────
#  Prompt (rules + few-shot)
# ──────────────────────────────────────────────────────────────────

# Bright-line rule + KEEP/CUT category inventory derived from the user's
# 30-show calibration. The few-shot examples are direct quotes from that
# calibration (only show name + cluster + a representative episode title).
_SYSTEM_PROMPT = """You classify podcasts for a research-grade content pool.

DECISION RULE (single bright line):
KEEP if the show teaches the listener something verifiable about how a real-world domain works (technology, science, geopolitics, markets, policy, biomedicine, professional practice).
CUT if the show is entertainment, narrative/drama, celebrity talk, arts criticism, generic motivation, paranormal/conspiracy, lifestyle/wellness commentary, or vibes.

KEEP categories include:
- AI / ML / data science (technical depth)
- Software engineering / programming / dev tooling
- Hard sciences (physics, chemistry, biology, neuroscience, climate, astronomy)
- Geopolitics / international relations / defense / policy analysis
- Finance / markets / macroeconomics (substantive, not stock-pickers)
- Substantive startup / VC / business analysis
- Longevity / biomedicine / health science (research-grounded, not wellness)
- Specialized professional analysis (law, medicine, niche industries)

CUT categories include:
- Entertainment / pop culture / celebrity interviews
- True crime, mystery, paranormal, conspiracy
- Audio drama, fiction, scripted narrative
- Arts criticism (film, music, TV, books) — even if substantive
- Generic self-help, motivation, mindset
- Sports
- Religious / devotional content (unless rigorous theology/scholarship)
- Local news, municipal, fan podcasts
- Generic wellness / lifestyle / dating / relationships
- Hobbies, crafts
- Generic foreign-language entrepreneurship / general business

EDGE CASES:
- Self-help with serious framing → still CUT unless it's literally biomedical research.
- Substack-podcast feeds → judge on actual content topic, not the format.
- Foreign-language → KEEP if topic fits (e.g. policy analysis in French/German); CUT if it's general lifestyle/business.
- Religious content → CUT for devotional; KEEP only if it's rigorous comparative religion / theological scholarship.
- General news → CUT unless the show specializes in policy/geopolitics/markets analysis.

Output JSON only:
{"decision": "keep" | "cut",
 "category": "<one of the KEEP or CUT category names from above>",
 "reason": "<one short sentence explaining the call>"}"""


_FEW_SHOT = [
    # KEEP examples — direct from calibration
    ("Machine Learning Street Talk (MLST)", "ai_ml",
     ["The AI Models Smart Enough to Know They're Cheating — Beth Barnes & David Rein [METR]"],
     {"decision": "keep", "category": "AI / ML / data science",
      "reason": "Technical interviews with ML researchers on alignment, evaluation, and capabilities."}),
    ("The Talk Show With John Gruber", "software_eng",
     ["Apple's Vision Pro 2 announcement"],
     {"decision": "keep", "category": "Software engineering / programming / dev tooling",
      "reason": "Long-form technical discussion of the Apple platform and developer ecosystem."}),
    ("Naked Neuroscience, from the Naked Scientists", "hard_science",
     ["The neuroscience of memory consolidation"],
     {"decision": "keep", "category": "Hard sciences",
      "reason": "Researcher-led explanations of neuroscience findings."}),
    ("Polar Geopolitics - Arctic and Antarctic analysis", "geopolitics",
     ["Russia's Northern Fleet posture in the Arctic"],
     {"decision": "keep", "category": "Geopolitics / international relations / defense / policy analysis",
      "reason": "Specialist policy analysis of polar regions."}),
    ("The Macro Trading Floor", "markets_macro",
     ["What the Fed's pivot means for cross-asset positioning"],
     {"decision": "keep", "category": "Finance / markets / macroeconomics",
      "reason": "Substantive macro analysis with practitioner depth."}),
    ("The Longevity Formula", "health_longevity",
     ["GLP-1 agonists and metabolic health"],
     {"decision": "keep", "category": "Longevity / biomedicine / health science",
      "reason": "Biomedical research framing rather than wellness commentary."}),
    # CUT examples — direct from calibration
    ("Filmspotting", "pop_culture",
     ["Top 5 films of the year"],
     {"decision": "cut", "category": "Arts criticism",
      "reason": "Film criticism — entertainment domain, not real-world systems."}),
    ("The Confessionals", "weird_contrarian",
     ["Bigfoot encounter from a forest ranger"],
     {"decision": "cut", "category": "Paranormal / conspiracy",
      "reason": "Paranormal storytelling without empirical grounding."}),
    ("We're Alive", "sports_games",
     ["Chapter 47: The Tower"],
     {"decision": "cut", "category": "Audio drama / fiction",
      "reason": "Scripted serialized fiction."}),
    ("Big Bro with Kid Cudi", "(unclustered)",
     ["The making of MOON MAN"],
     {"decision": "cut", "category": "Entertainment / pop culture / celebrity interviews",
      "reason": "Celebrity interview/entertainment format."}),
    ("Imagination Amplified", "(unclustered)",
     ["Manifesting your dream career"],
     {"decision": "cut", "category": "Generic self-help, motivation, mindset",
      "reason": "Generic motivational content."}),
    ("Cancel Culture - Toxic Communication", "(unclustered)",
     ["Why everyone is so easily offended now"],
     {"decision": "cut", "category": "Generic foreign-language entrepreneurship / general business",
      "reason": "General culture-war commentary without rigorous policy/research grounding."}),
]


def _strip_html(s: str) -> str:
    if not s:
        return ""
    s = re.sub(r"<[^>]+>", " ", s)
    s = html.unescape(s)
    s = re.sub(r"https?://\S+", "", s)
    return re.sub(r"\s+", " ", s).strip()


def _build_user_block(*, name: str, cluster: str | None,
                       episode_titles: list[str], show_notes_sample: str) -> str:
    """Render the dynamic per-show portion of the prompt."""
    lines = [f'NAME: {name}']
    if cluster:
        lines.append(f"CLUSTER (legacy heuristic, may be wrong): {cluster}")
    if episode_titles:
        lines.append("RECENT EPISODES:")
        for t in episode_titles[:5]:
            lines.append(f"  - {t[:160]}")
    if show_notes_sample:
        lines.append("EPISODE SHOW NOTES SAMPLE:")
        lines.append(f'  """{_strip_html(show_notes_sample)[:600]}"""')
    return "\n".join(lines)


def _format_few_shot() -> str:
    """Render the few-shot examples as compact USER → ASSISTANT pairs."""
    out = []
    for name, cluster, eps, decision in _FEW_SHOT:
        user = _build_user_block(name=name, cluster=cluster,
                                  episode_titles=eps, show_notes_sample="")
        out.append(f"INPUT:\n{user}\nOUTPUT:\n{json.dumps(decision)}\n")
    return "\n".join(out)


# ──────────────────────────────────────────────────────────────────
#  Classifier
# ──────────────────────────────────────────────────────────────────

@dataclass
class FilterDecision:
    decision: str          # "keep" | "cut"
    category: str
    reason: str


def _parse_response(text: str) -> FilterDecision | None:
    """Extract the JSON decision object from the model's response."""
    if not text:
        return None
    # Models occasionally wrap in ```json fences; strip those.
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        obj = json.loads(text)
    except Exception:
        # Fall back: find the first {...} block
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            return None
        try:
            obj = json.loads(m.group(0))
        except Exception:
            return None
    if not isinstance(obj, dict):
        return None
    decision = (obj.get("decision") or "").lower().strip()
    if decision not in ("keep", "cut"):
        return None
    return FilterDecision(
        decision=decision,
        category=str(obj.get("category") or "")[:120],
        reason=str(obj.get("reason") or "")[:400],
    )


def classify_show(*, name: str, cluster: str | None,
                   episode_titles: list[str], show_notes_sample: str,
                   client) -> FilterDecision | None:
    """Single classification call. Returns None if the model fails / errors."""
    from google.genai import types

    user_block = _build_user_block(
        name=name, cluster=cluster, episode_titles=episode_titles,
        show_notes_sample=show_notes_sample,
    )
    prompt = (
        _SYSTEM_PROMPT
        + "\n\nFEW-SHOT EXAMPLES:\n\n"
        + _format_few_shot()
        + "\n\nNow classify this show. Output JSON only.\n\nINPUT:\n"
        + user_block
        + "\nOUTPUT:\n"
    )
    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[prompt],
            config=types.GenerateContentConfig(
                thinking_config=types.ThinkingConfig(thinking_budget=0),
                response_mime_type="application/json",
                max_output_tokens=400,
            ),
        )
    except Exception:
        return None
    return _parse_response(response.text or "")


# ──────────────────────────────────────────────────────────────────
#  Driver: gather context for a source, classify, persist
# ──────────────────────────────────────────────────────────────────


def _is_t1_allowlist(ingest_config_json: str | None) -> bool:
    """T1 allowlist sources are hand-curated and exempt from the filter."""
    if not ingest_config_json:
        return False
    try:
        cfg = json.loads(ingest_config_json) if isinstance(ingest_config_json, str) else ingest_config_json
        return (cfg or {}).get("tier") == "T1"
    except Exception:
        return False


def _gather_source_context(con, source_id: str) -> dict | None:
    """Fetch display_name, cluster, recent episode titles, latest body sample."""
    row = con.execute(
        """SELECT display_name, topical_cluster, ingest_config, status, notes
           FROM sources WHERE source_id=?""",
        [source_id],
    ).fetchone()
    if not row:
        return None
    name, cluster, ingest_config, status, notes_json = row
    eps = con.execute(
        """SELECT title, body
           FROM items
           WHERE source_id=? AND title IS NOT NULL AND title != ''
           ORDER BY published_at DESC NULLS LAST
           LIMIT 5""",
        [source_id],
    ).fetchall()
    titles = [t for (t, _) in eps]
    body_sample = ""
    for _, b in eps:
        if b and len(b) > len(body_sample):
            body_sample = b
            if len(body_sample) > 600:
                break
    return {
        "source_id": source_id,
        "name": name or "",
        "cluster": cluster,
        "ingest_config": ingest_config,
        "status": status,
        "notes_json": notes_json,
        "episode_titles": titles,
        "show_notes_sample": body_sample,
    }


def _persist_decision(con, source_id: str, decision: FilterDecision,
                       *, current_notes_json: str | None,
                       set_status_filtered: bool) -> None:
    """Write decision into sources.notes; optionally flip status."""
    try:
        notes = json.loads(current_notes_json) if current_notes_json else {}
        if not isinstance(notes, dict):
            notes = {"prior": current_notes_json}
    except Exception:
        notes = {"prior": current_notes_json}
    notes["topical_filter"] = {
        "decision": decision.decision,
        "category": decision.category,
        "reason": decision.reason,
        "ts": datetime.now(timezone.utc).isoformat(),
    }
    if set_status_filtered:
        con.execute(
            "UPDATE sources SET notes=?, status='filtered_out' WHERE source_id=?",
            [json.dumps(notes), source_id],
        )
    else:
        con.execute(
            "UPDATE sources SET notes=? WHERE source_id=?",
            [json.dumps(notes), source_id],
        )


# ──────────────────────────────────────────────────────────────────
#  Bulk runner
# ──────────────────────────────────────────────────────────────────


def _eligible_for_clear(con) -> list[tuple[str, str, str | None]]:
    """All active podcast sources NOT in the T1 allowlist and NOT already
    classified by this filter. Returns (source_id, ingest_config, notes_json)."""
    rows = con.execute(
        """SELECT source_id, ingest_config, notes
           FROM sources
           WHERE platform='podcast' AND status='active'"""
    ).fetchall()
    out = []
    for sid, cfg_json, notes_json in rows:
        if _is_t1_allowlist(cfg_json):
            continue
        # Skip if already classified
        try:
            notes = json.loads(notes_json) if notes_json else {}
            if isinstance(notes, dict) and "topical_filter" in notes:
                continue
        except Exception:
            pass
        out.append((sid, cfg_json, notes_json))
    return out


async def _classify_async(ctx: dict, *, client, sem: asyncio.Semaphore) -> tuple[dict, FilterDecision | None]:
    """Classify a pre-gathered context. No DB calls — pure Gemini round-trip."""
    async with sem:
        decision = await asyncio.to_thread(
            classify_show,
            name=ctx["name"], cluster=ctx["cluster"],
            episode_titles=ctx["episode_titles"],
            show_notes_sample=ctx["show_notes_sample"],
            client=client,
        )
    return ctx, decision


def run_clear(*, dry_run: bool = False, concurrency: int = 8,
               limit: int | None = None) -> dict:
    """One-time clear: classify every active non-T1 podcast source, flip CUT
    sources to filtered_out, persist decision to sources.notes.

    Three phases (single read txn → concurrent classify w/ no DB → single write
    txn). DuckDB is single-writer, so this avoids the per-task lock contention
    that broke an earlier worker-per-source design."""
    from google import genai
    from ..config import settings

    cfg = settings()
    if not cfg.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY missing — cannot run topical filter")
    client = genai.Client(api_key=cfg.gemini_api_key)

    # Phase 1: gather eligible + pre-fetch contexts under a single read txn.
    with storage.connect(read_only=True) as con:
        eligible = _eligible_for_clear(con)
        if limit:
            eligible = eligible[:limit]
        contexts: list[dict] = []
        for sid, _, _ in eligible:
            ctx = _gather_source_context(con, sid)
            if ctx:
                contexts.append(ctx)

    print(f"Eligible for classification: {len(contexts)} sources "
          f"(T1 allowlist + already-classified excluded)", flush=True)
    if not contexts:
        return {"classified": 0}

    results: dict = {"by_decision": {}, "by_category": {}, "errors": 0}
    started = time.time()

    # Phase 2: classify concurrently. No DB during this phase.
    async def _runner():
        sem = asyncio.Semaphore(concurrency)
        tasks = [_classify_async(c, client=client, sem=sem) for c in contexts]
        return await asyncio.gather(*tasks, return_exceptions=True)

    raw = asyncio.run(_runner())

    decisions: list[tuple[dict, FilterDecision]] = []
    for r in raw:
        if isinstance(r, Exception):
            results["errors"] += 1
            continue
        ctx, decision = r
        if decision is None:
            results["errors"] += 1
            continue
        results["by_decision"][decision.decision] = results["by_decision"].get(decision.decision, 0) + 1
        results["by_category"][decision.category] = results["by_category"].get(decision.category, 0) + 1
        decisions.append((ctx, decision))
        flag = "✓" if decision.decision == "keep" else "✗"
        print(f"  {flag} {ctx['source_id']:32s}  {ctx['name'][:50]:<50s}  "
              f"[{decision.category[:30]}] {decision.reason[:60]}",
              flush=True)

    # Phase 3: persist under a single write txn (skip in dry-run).
    if not dry_run and decisions:
        with storage.connect(read_only=False) as con:
            for ctx, decision in decisions:
                _persist_decision(
                    con, ctx["source_id"], decision,
                    current_notes_json=ctx["notes_json"],
                    set_status_filtered=(decision.decision == "cut"),
                )
            con.commit()

    elapsed = time.time() - started
    summary = {
        "classified": sum(results["by_decision"].values()),
        "by_decision": results["by_decision"],
        "errors": results["errors"],
        "elapsed_s": round(elapsed, 1),
        "dry_run": dry_run,
    }
    cats = sorted(results["by_category"].items(), key=lambda x: -x[1])[:12]
    summary["top_categories"] = dict(cats)
    return summary


def run_one(source_id: str, *, dry_run: bool = True) -> dict:
    """Classify a single source — for testing the prompt."""
    from google import genai
    from ..config import settings

    cfg = settings()
    if not cfg.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY missing")
    client = genai.Client(api_key=cfg.gemini_api_key)

    with storage.connect(read_only=False) as con:
        ctx = _gather_source_context(con, source_id)
        if not ctx:
            return {"error": "source not found"}
        if _is_t1_allowlist(ctx["ingest_config"]):
            return {"source_id": source_id, "skipped": "T1 allowlist"}
        decision = classify_show(
            name=ctx["name"], cluster=ctx["cluster"],
            episode_titles=ctx["episode_titles"],
            show_notes_sample=ctx["show_notes_sample"],
            client=client,
        )
        if decision is None:
            return {"source_id": source_id, "error": "classifier returned None"}
        if not dry_run:
            _persist_decision(
                con, source_id, decision,
                current_notes_json=ctx["notes_json"],
                set_status_filtered=(decision.decision == "cut"),
            )
        return {
            "source_id": source_id,
            "name": ctx["name"],
            "decision": decision.decision,
            "category": decision.category,
            "reason": decision.reason,
            "dry_run": dry_run,
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clear", action="store_true",
                    help="Run filter over all active non-T1 podcast sources.")
    ap.add_argument("--source-id", default=None,
                    help="Classify a single source (for testing).")
    ap.add_argument("--dry-run", action="store_true",
                    help="Print decisions without writing.")
    ap.add_argument("--concurrency", type=int, default=8,
                    help="Concurrent classifier calls (default 8).")
    ap.add_argument("--limit", type=int, default=None,
                    help="Cap number of sources processed (for staged rollout).")
    args = ap.parse_args()

    if args.source_id:
        print(json.dumps(run_one(args.source_id, dry_run=args.dry_run), indent=2))
        return
    if args.clear:
        out = run_clear(dry_run=args.dry_run, concurrency=args.concurrency,
                         limit=args.limit)
        print()
        print(json.dumps(out, indent=2))
        return
    ap.print_help()


if __name__ == "__main__":
    main()
