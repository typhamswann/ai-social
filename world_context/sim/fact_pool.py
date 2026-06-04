"""
Fact pool — extract citable facts from world-pool items, indexed by topic
cluster, for friction-time grounding.

Why: the simulator's drafts strip specificity to a degree no real human would.
0/30 sampled drafts contained a specific dollar amount; 0 contained a specific
date; 0 named a person. Real Tech-Twitter is dense with citations
("OpenAI release cycle: gpt-5 aug 7 → gpt-5.1 nov 12 (97 days)…").

The fact pool is the bridge: a persona writing a take on AI pricing should be
able to surface, for free, the actual recent facts on AI pricing from
their own world pool — Cursor's $20 cap, Anthropic's $200 Pro tier,
Replit's recent change. We extract those once, nightly, and render them
into the friction context bundle (item #4).

Extraction strategy — REGEX-FIRST:
  - Dollar amounts: "$3M", "$1,847", "$200/mo", "$11B", "$1.5T"
  - Percentages: "+63%", "215%", "97% growth"
  - Counts with units: "100M tokens", "740 job offers", "30k people"
  - Date markers: "May 12", "Q3 2025", "Aug 7, 2025"
  - Multipliers: "10x", "5x lower", "200x"

Each fact carries a snippet of surrounding context (the "label") so the
prompt can present it as "Cursor capped users at $20/mo (HN, 2 days ago)" —
not just a naked number.

Storage: DuckDB table `fact_pool`, refreshed daily by scripts/build_fact_pool.py.

Retrieval: get_facts_for_clusters() pulls top-N facts by recency × source
quality for the persona's relevant clusters.
"""

from __future__ import annotations

import html
import json
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from .. import storage


# ── HTML cleanup ──────────────────────────────────────────────────────────────

_HTML_TAG_RE = re.compile(r"<[a-zA-Z/][^>]*>")
_WS_RE = re.compile(r"\s+")


def _clean_text(text: str) -> str:
    """Strip HTML tags + decode entities so regex extractors see plain text.

    We don't need full BeautifulSoup here — the regex patterns are robust to
    leftover whitespace, and the cost of bs4 over 50k items would dominate
    the build."""
    if not text:
        return ""
    # Strip tags first, then decode entities (so &lt;p&gt; doesn't become a tag)
    s = _HTML_TAG_RE.sub(" ", text)
    s = html.unescape(s)
    s = _WS_RE.sub(" ", s).strip()
    return s


# ── Schema ────────────────────────────────────────────────────────────────────

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS fact_pool (
    fact_id          TEXT PRIMARY KEY,
    item_id          TEXT NOT NULL,
    source_id        TEXT NOT NULL,
    topic_cluster    INTEGER,
    value_text       TEXT NOT NULL,        -- the matched value, verbatim
    value_kind       TEXT NOT NULL,        -- dollar | percent | count | date | multiplier
    label            TEXT,                 -- ~80-char window around the value
    item_title       TEXT,                 -- snapshot for prompt rendering
    item_url         TEXT,
    item_published_at TIMESTAMP,
    captured_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS fact_pool_cluster_idx ON fact_pool(topic_cluster);
CREATE INDEX IF NOT EXISTS fact_pool_published_idx ON fact_pool(item_published_at);
CREATE INDEX IF NOT EXISTS fact_pool_kind_idx ON fact_pool(value_kind);
"""


def init_schema() -> None:
    with storage.connect() as con:
        con.execute(SCHEMA_SQL)
        con.commit()


# ── Extraction ────────────────────────────────────────────────────────────────

# Each pattern returns (kind, regex, label_window_chars). The regex must use a
# single capture group containing the matched value; surrounding context is
# extracted from the source text.
#
# Patterns are chosen to maximize precision over recall — we'd rather have
# 5 high-quality facts per item than 30 noisy ones (the ~80-char context
# window means false positives waste prompt budget).

_PATTERNS: tuple[tuple[str, str], ...] = (
    # Dollar amounts: $3M, $1.5B, $1,847, $200/mo, $1.5T, $40B
    ("dollar",
     r"\$\d+(?:[,.]\d+)*\s*(?:[BMKbk]|trillion|billion|million|thousand|tn|bn)?\b"),

    # Multipliers: 10x, 5x lower, 200×
    ("multiplier",
     r"\b\d+(?:\.\d+)?\s*[x×]\b"),

    # Percentages: +63%, -15%, 215% growth
    ("percent",
     r"[-+]?\d+(?:\.\d+)?\s*%"),

    # Counts with units: 100M tokens, 740 jobs, 30k people, 50,000 customers
    ("count",
     r"\b\d{1,3}(?:[,]\d{3})+(?:\s*[BMKbk])?\s+(?:[a-z]{3,12})\b|"
     r"\b\d{2,}[BMKbk]?\s+(?:tokens?|jobs?|people|users|customers|posts|"
     r"papers|companies|seats?|signups|orders|developers|engineers|deals?|"
     r"layoffs?|hires?|sub(?:scriber)?s?|members?|downloads|pulls?|stars?|"
     r"commits?|patents?|filings?|countries|cities|days|months|years|hours)\b"),

    # Date markers: ISO-ish or month-day
    ("date",
     r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
     r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|"
     r"Dec(?:ember)?)\s+\d{1,2}(?:,\s+\d{4})?\b|"
     r"\bQ[1-4]\s*'?\d{2,4}\b|"
     r"\b\d{4}-\d{2}-\d{2}\b"),
)

_PATTERNS_COMPILED: list[tuple[str, re.Pattern]] = [
    (kind, re.compile(rgx, re.IGNORECASE)) for kind, rgx in _PATTERNS
]


# False-positive killers — values that match our patterns but carry no
# information. These are dropped post-match.
_DROP_VALUES: frozenset = frozenset({
    # Standalone "100%" / "0%" / "1x" without context — these dominate when
    # we relax filters and add nothing.
    "100%", "0%", "50%", "1x", "2x",
    "$0", "$1", "$2", "$5",
    "Q1", "Q2", "Q3", "Q4",
})

# Reject the whole fact if its label contains a banned phrase (boilerplate /
# CTA / off-topic content that survived HTML stripping).
_LABEL_BLOCKLIST: tuple[re.Pattern, ...] = (
    re.compile(r"\b(?:subscribe|unsubscribe|view in browser|free trial|"
               r"newsletter|copyright|all rights reserved|privacy policy|"
               r"cookie policy)\b", re.IGNORECASE),
)


@dataclass
class ExtractedFact:
    value_text: str
    value_kind: str
    label: str
    char_offset: int


def extract_from_text(text: str, *, label_window: int = 80,
                       max_per_kind: int = 3) -> list[ExtractedFact]:
    """Run regex patterns over a body of text and return facts.

    Limits to `max_per_kind` per kind per item so a single number-heavy item
    can't dominate. Deduplicates by value_text within an item.
    """
    if not text:
        return []
    out: list[ExtractedFact] = []
    seen: set[str] = set()
    per_kind: dict[str, int] = {}

    for kind, rgx in _PATTERNS_COMPILED:
        for m in rgx.finditer(text):
            val = m.group(0).strip()
            if val in _DROP_VALUES:
                continue
            key = f"{kind}:{val.lower()}"
            if key in seen:
                continue
            if per_kind.get(kind, 0) >= max_per_kind:
                break
            start = max(0, m.start() - label_window)
            end = min(len(text), m.end() + label_window)
            label = text[start:end].strip()
            label = re.sub(r"\s+", " ", label)
            # Drop facts whose context is boilerplate
            if any(rgx2.search(label) for rgx2 in _LABEL_BLOCKLIST):
                continue
            out.append(ExtractedFact(
                value_text=val, value_kind=kind, label=label,
                char_offset=m.start(),
            ))
            seen.add(key)
            per_kind[kind] = per_kind.get(kind, 0) + 1
    return out


# ── Build (daily / one-shot) ──────────────────────────────────────────────────

def build_for_window(*, window_days: int = 14, max_items: int = 50_000,
                      wipe_existing: bool = False) -> dict:
    """Build the fact pool over items captured in the last `window_days`.

    `wipe_existing` truncates fact_pool first — use for full rebuilds. The
    incremental path skips items whose item_id is already in fact_pool.
    """
    init_schema()
    cutoff = datetime.now(timezone.utc) - timedelta(days=window_days)
    cutoff_naive = cutoff.replace(tzinfo=None)

    with storage.connect() as con:
        if wipe_existing:
            con.execute("DELETE FROM fact_pool")

        # Skip items we already processed
        seen_ids: set[str] = set()
        if not wipe_existing:
            seen_ids = {
                r[0] for r in con.execute(
                    "SELECT DISTINCT item_id FROM fact_pool"
                ).fetchall()
            }

        rows = con.execute(
            """SELECT i.item_id, i.source_id, i.title, i.body, i.url,
                       i.published_at, i.topic_tags
               FROM items i
               WHERE i.captured_at >= ?
                 AND i.body IS NOT NULL
                 AND length(i.body) > 50
                 AND i.topic_tags IS NOT NULL
                 AND i.topic_tags LIKE '%cluster_ids%'
                 AND i.topic_tags NOT LIKE '%"cluster_ids":[]%'
               LIMIT ?""",
            [cutoff_naive, max_items],
        ).fetchall()

        n_items_scanned = len(rows)
        n_items_with_facts = 0
        n_facts_total = 0

        for item_id, source_id, title, body, url, pub, tags in rows:
            if item_id in seen_ids:
                continue
            try:
                td = json.loads(tags or "{}")
                cluster_ids = [int(c) for c in td.get("cluster_ids", [])]
            except Exception:
                cluster_ids = []
            if not cluster_ids:
                continue

            # Title + body — title is often the most fact-dense (especially RSS)
            scan_text = ""
            if title:
                scan_text += _clean_text(title) + ". "
            if body:
                scan_text += _clean_text(body[:6000])[:4000]

            facts = extract_from_text(scan_text)
            if not facts:
                continue
            n_items_with_facts += 1
            primary_cluster = cluster_ids[0]

            for f in facts:
                fact_id = f"f:{item_id}:{f.value_kind}:{f.char_offset}"
                con.execute(
                    """INSERT INTO fact_pool(
                        fact_id, item_id, source_id, topic_cluster,
                        value_text, value_kind, label,
                        item_title, item_url, item_published_at
                       ) VALUES (?,?,?,?,?,?,?,?,?,?)
                       ON CONFLICT(fact_id) DO NOTHING""",
                    [fact_id, item_id, source_id, primary_cluster,
                     f.value_text, f.value_kind, f.label[:300],
                     (title or "")[:200], url, pub],
                )
                n_facts_total += 1
        con.commit()

    return {
        "n_items_scanned": n_items_scanned,
        "n_items_with_facts": n_items_with_facts,
        "n_facts_total": n_facts_total,
        "window_days": window_days,
        "wipe_existing": wipe_existing,
    }


# ── Retrieval ────────────────────────────────────────────────────────────────

@dataclass
class Fact:
    fact_id: str
    item_id: str
    source_id: str
    topic_cluster: int
    value_text: str
    value_kind: str
    label: str
    item_title: str
    item_url: str | None
    item_published_at: datetime | None


def get_facts_for_clusters(
    cluster_ids: list[int], *,
    n: int = 12,
    max_age_days: int = 30,
    kinds: tuple[str, ...] | None = None,
) -> list[Fact]:
    """Pull facts for the given topic clusters, sorted by recency × source
    quality. Returns up to `n`. `kinds` optionally filters to e.g. ('dollar',
    'percent', 'count')."""
    if not cluster_ids:
        return []
    cutoff = datetime.now(timezone.utc) - timedelta(days=max_age_days)
    cutoff_naive = cutoff.replace(tzinfo=None)

    placeholders = ",".join(["?"] * len(cluster_ids))
    where_kinds = ""
    params: list = list(cluster_ids) + [cutoff_naive]
    if kinds:
        where_kinds = f" AND value_kind IN ({','.join(['?']*len(kinds))})"
        params = list(cluster_ids) + [cutoff_naive] + list(kinds)
    sql = (
        f"SELECT fact_id, item_id, source_id, topic_cluster, value_text, "
        f"       value_kind, label, item_title, item_url, item_published_at "
        f"FROM fact_pool "
        f"WHERE topic_cluster IN ({placeholders}) "
        f"  AND item_published_at >= ? "
        f"  {where_kinds} "
        f"ORDER BY item_published_at DESC "
        f"LIMIT ?"
    )
    params.append(n * 4)   # over-fetch then dedup by item

    with storage.connect(read_only=True) as con:
        rows = con.execute(sql, params).fetchall()

    # Dedup: at most 2 facts per item (else one fact-heavy article dominates)
    out: list[Fact] = []
    per_item: dict[str, int] = {}
    for r in rows:
        if per_item.get(r[1], 0) >= 2:
            continue
        out.append(Fact(
            fact_id=r[0], item_id=r[1], source_id=r[2],
            topic_cluster=int(r[3]), value_text=r[4], value_kind=r[5],
            label=r[6] or "", item_title=r[7] or "",
            item_url=r[8], item_published_at=r[9],
        ))
        per_item[r[1]] = per_item.get(r[1], 0) + 1
        if len(out) >= n:
            break
    return out


def render_fact_pool_block(facts: list[Fact], *, max_facts: int = 10) -> str:
    """Format a list of facts as a friction-prompt block.

    Each fact is rendered as:
      <value_text> — <label snippet> (source: <source>, <relative time>)
    """
    if not facts:
        return ""
    parts = ["FACT POOL — recent citable facts from your topic clusters. Each",
             "is a verbatim figure/date/named entity from a source you've been",
             "consuming. Cite when relevant — DO NOT invent or paraphrase.",
             "If you reference a number, use the form below verbatim."]
    now = datetime.now(timezone.utc)
    for i, f in enumerate(facts[:max_facts]):
        rel = ""
        pub = f.item_published_at
        if pub is not None:
            if hasattr(pub, "tzinfo") and pub.tzinfo is None:
                pub_aware = pub.replace(tzinfo=timezone.utc)
            else:
                pub_aware = pub
            try:
                age_h = (now - pub_aware).total_seconds() / 3600
                if age_h < 24:
                    rel = f"{int(age_h)}h ago"
                elif age_h < 24 * 30:
                    rel = f"{int(age_h/24)}d ago"
                else:
                    rel = pub_aware.strftime("%b %Y")
            except Exception:
                pass
        # Truncate label to ~120 chars and surround the value with markers
        label = f.label
        if len(label) > 140:
            # Try to keep value visible in the truncation
            idx = label.lower().find(f.value_text.lower())
            if idx >= 0:
                start = max(0, idx - 60)
                end = min(len(label), idx + len(f.value_text) + 60)
                label = ("…" if start > 0 else "") + label[start:end] + ("…" if end < len(f.label) else "")
            else:
                label = label[:140] + "…"
        src = f.source_id.split(":", 1)[1] if ":" in f.source_id else f.source_id
        parts.append(f"  - {f.value_text}  ({src}, {rel}) — {label}")
    return "\n".join(parts)


def stats() -> dict:
    """Quick summary."""
    with storage.connect(read_only=True) as con:
        n_total = con.execute("SELECT COUNT(*) FROM fact_pool").fetchone()[0]
        by_kind = dict(con.execute(
            "SELECT value_kind, COUNT(*) FROM fact_pool GROUP BY 1 ORDER BY 2 DESC"
        ).fetchall())
        by_cluster_top = con.execute(
            "SELECT topic_cluster, COUNT(*) FROM fact_pool GROUP BY 1 "
            "ORDER BY 2 DESC LIMIT 10"
        ).fetchall()
    return {
        "n_total": n_total,
        "by_kind": by_kind,
        "by_cluster_top": by_cluster_top,
    }
