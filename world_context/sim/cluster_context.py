"""
Cluster-context retrieval — for a given (persona, trigger_item) pair at
friction time, surface 3-5 thematically-related items from the persona's
own recent stream history.

Why: the friction prompt currently sees ONE trigger item and asks for a
take. Real Twitter takes triangulate across multiple stones the writer has
turned over recently. Without that, the model can only compress the
trigger — which produces aphoristic pseudo-synthesis. Surfacing the
persona's last-7-days stream slice on the same topic gives the model
real material to triangulate against (W4: domain compression, W3:
cross-source aggregation).

Computation: on-demand from disk. We read streams/<recent_dates>/<pid>.jsonl,
filter to items sharing ≥1 cluster with the trigger, and rank by a simple
recency-weighted score. No DB write needed; the stream JSONLs are already
the source of truth.

Cost: ~7 file reads per friction call (one per recent date), each <1MB.
Negligible compared to the LLM call cost it informs.
"""

from __future__ import annotations

import html
import json
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path


_HTML_TAG_RE = re.compile(r"<[a-zA-Z/][^>]*>")


def _clean(text: str) -> str:
    if not text:
        return ""
    s = _HTML_TAG_RE.sub(" ", text)
    s = html.unescape(s)
    return re.sub(r"\s+", " ", s).strip()

ROOT = Path(__file__).resolve().parent.parent.parent
STREAM_DIR = ROOT / "streams"


@dataclass
class ContextItem:
    item_id: str
    source_id: str
    title: str
    body_snippet: str
    published_at: datetime | None
    cluster_ids: list[int]
    sim_date: str
    age_days: int
    overlap: int                  # number of cluster-id overlaps with trigger


def _parse_dt(raw) -> datetime | None:
    if not raw:
        return None
    if isinstance(raw, datetime):
        return raw
    try:
        return datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    except Exception:
        return None


def _stream_dates(persona_id: str, *, sim_date: datetime | None,
                   window_days: int) -> list[Path]:
    """Return the up-to-`window_days` most recent stream files for a persona,
    looking back from sim_date."""
    now = sim_date or datetime.now(timezone.utc)
    candidates: list[Path] = []
    for delta in range(window_days):
        d = (now - timedelta(days=delta)).strftime("%Y-%m-%d")
        p = STREAM_DIR / d / f"{persona_id}.jsonl"
        if p.exists():
            candidates.append(p)
    return candidates


def get_cluster_context(
    *,
    persona_id: str,
    trigger_item: dict,
    sim_date: datetime | None = None,
    window_days: int = 7,
    n: int = 5,
) -> list[ContextItem]:
    """Return up-to-`n` cluster-related items from the persona's recent stream
    that share ≥1 HDBSCAN cluster with the trigger.

    Excludes the trigger item itself.
    Sorted by overlap desc, then recency desc.
    """
    trigger_clusters = trigger_item.get("clusters") or []
    # Some streams store clusters as a list of ints; some as strings — coerce.
    try:
        trigger_clusters = [int(c) for c in trigger_clusters]
    except Exception:
        trigger_clusters = []
    if not trigger_clusters:
        return []
    trigger_set = set(trigger_clusters)
    trigger_id = trigger_item.get("item_id")

    now = sim_date or datetime.now(timezone.utc)
    out: list[ContextItem] = []
    seen: set[str] = set()

    for sd_path in _stream_dates(persona_id, sim_date=sim_date,
                                  window_days=window_days):
        sd = sd_path.parent.name
        try:
            day_age = (now - datetime.strptime(sd, "%Y-%m-%d").replace(tzinfo=timezone.utc)).days
        except Exception:
            day_age = 0
        try:
            lines = sd_path.read_text().splitlines()
        except Exception:
            continue
        for ln in lines:
            if not ln.strip():
                continue
            try:
                row = json.loads(ln)
            except Exception:
                continue
            iid = row.get("item_id")
            if not iid or iid == trigger_id or iid in seen:
                continue
            row_clusters = row.get("clusters") or []
            try:
                row_clusters = [int(c) for c in row_clusters]
            except Exception:
                continue
            overlap = len(trigger_set.intersection(row_clusters))
            if overlap == 0:
                continue
            out.append(ContextItem(
                item_id=iid,
                source_id=row.get("source_id") or "",
                title=row.get("title") or "",
                body_snippet=(row.get("body_snippet") or row.get("body") or "")[:240],
                published_at=_parse_dt(row.get("published_at")),
                cluster_ids=row_clusters,
                sim_date=sd,
                age_days=day_age,
                overlap=overlap,
            ))
            seen.add(iid)

    # Rank: more cluster overlap > newer > anything else
    out.sort(key=lambda c: (-c.overlap, c.age_days,
                              -(c.published_at.timestamp() if c.published_at else 0)))
    return out[:n]


def render_cluster_context_block(items: list[ContextItem]) -> str:
    """Format cluster_context for prompt injection."""
    if not items:
        return ""
    parts = ["CLUSTER CONTEXT — items in your stream over the last 7 days that",
             "share a topic with the current trigger. These show what the",
             "conversation has been doing on this topic; if there's a real",
             "pattern across these and the trigger, you can synthesize. If the",
             "trigger is just one of many recent items saying the same thing,",
             "PASS instead of restating."]
    for i, c in enumerate(items):
        src = c.source_id.split(":", 1)[1] if ":" in c.source_id else c.source_id
        when = "today" if c.age_days == 0 else f"{c.age_days}d ago"
        title = _clean(c.title)[:140]
        snippet = _clean(c.body_snippet)[:140]
        parts.append(f"  [{i+1}] {when}, {src}")
        if title:
            parts.append(f"      title: {title}")
        if snippet:
            parts.append(f"      body:  {snippet}")
    return "\n".join(parts)
