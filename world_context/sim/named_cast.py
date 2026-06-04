"""
Named cast — handles the friction prompt can legitimately surface for
@-mentions in posts.

The 100-persona run produced 0 @-mentions across 58 posts and 43 replies.
The diagnostic doc flagged this: real Twitter is 18% @-mention-density;
the simulator's 0% is the strongest "this is generated content" tell.

Three honest sources of mentionable handles:
  1. Trigger item author (when source is Twitter)
  2. @-handles already present in the trigger body (the persona can amplify)
  3. Top-K broadcast Twitter sources by topical_cluster overlap with the
     trigger — these were promoted to source_role='broadcast' in item #2;
     the persona can name them when on-topic

This module is read-only — it composes a small block to inject into the
friction prompt. The prompt then says: "If you @-mention anyone, use one of
THESE handles. Don't invent."
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .. import storage


# Handle pattern — matches @handle in trigger body
_HANDLE_RE = re.compile(r"(?<![\w@])@([A-Za-z][\w_]{2,15})\b")
# Junk handles to suppress (Twitter UI elements, generic words)
_JUNK = frozenset({
    "twitter", "x", "youtube", "home", "search", "explore", "messages",
    "notifications", "compose", "intent", "share",
    "i", "im", "me", "my", "you", "ur", "u", "us", "we", "the", "a", "an",
})


@dataclass(frozen=True)
class CastEntry:
    handle: str
    source: str        # "trigger_author" | "trigger_body" | "broadcast_pool"
    sub_role: str | None = None      # for broadcast: principal/brand/etc.
    topical_cluster: str | None = None
    audience_size: int | None = None


def _extract_handles_from_text(text: str) -> list[str]:
    if not text:
        return []
    out = []
    seen = set()
    for m in _HANDLE_RE.finditer(text):
        h = m.group(1).lower()
        if h in _JUNK or h in seen:
            continue
        out.append(h)
        seen.add(h)
    return out


def _topical_broadcast_handles(topical_cluster: str | None, n: int = 5,
                                 exclude: set[str] | None = None) -> list[CastEntry]:
    """Return the top-N broadcast Twitter handles in the persona's cluster
    (or any cluster if topical_cluster is None), ranked by discovery_score.
    """
    exclude = exclude or set()
    where = ["s.source_role = 'broadcast'", "s.platform = 'twitter'", "s.status = 'active'"]
    params: list = []
    if topical_cluster:
        where.append("(s.topical_cluster = ? OR s.topical_cluster IS NULL)")
        params.append(topical_cluster)
    sql = (
        "SELECT s.native_handle, s.sub_role, s.topical_cluster, s.audience_size "
        "FROM sources s WHERE " + " AND ".join(where) + " "
        "ORDER BY COALESCE(s.discovery_score, 0) DESC LIMIT ?"
    )
    out: list[CastEntry] = []
    try:
        with storage.connect(read_only=True) as con:
            for row in con.execute(sql, params + [n * 2]).fetchall():
                handle = (row[0] or "").lower()
                if not handle or handle in exclude:
                    continue
                out.append(CastEntry(
                    handle=handle, source="broadcast_pool",
                    sub_role=row[1], topical_cluster=row[2],
                    audience_size=row[3],
                ))
                if len(out) >= n:
                    break
    except Exception:
        pass
    return out


def build_named_cast(*, item: dict, persona_topical_cluster: str | None = None,
                      max_broadcast: int = 4) -> list[CastEntry]:
    """Compose the named-cast list for a friction call.

    Order: trigger_author (if any) > handles in trigger body > broadcast pool.
    Deduped. Capped to ~6 total to keep the prompt block tight.
    """
    seen: set[str] = set()
    out: list[CastEntry] = []

    # 1. Trigger author (only if Twitter source — otherwise the @ wouldn't
    # resolve on the simulated platform anyway)
    src = item.get("source_id", "") or ""
    author = (item.get("author_handle") or "").lstrip("@").lower()
    if src.startswith("twitter:") and author and author not in _JUNK:
        out.append(CastEntry(handle=author, source="trigger_author"))
        seen.add(author)

    # 2. Handles already in the trigger body
    body_text = (item.get("title") or "") + " " + (item.get("body") or item.get("body_snippet") or "")
    for h in _extract_handles_from_text(body_text):
        if h not in seen:
            out.append(CastEntry(handle=h, source="trigger_body"))
            seen.add(h)

    # 3. Broadcast pool — topically relevant
    bcast = _topical_broadcast_handles(persona_topical_cluster, n=max_broadcast,
                                         exclude=seen)
    for entry in bcast:
        if entry.handle not in seen:
            out.append(entry)
            seen.add(entry.handle)

    return out[:8]   # hard cap


def render_named_cast_block(cast: list[CastEntry]) -> str:
    """Format named cast for the friction prompt. Empty string if no cast."""
    if not cast:
        return ""
    parts = ["NAMED CAST — handles you may @-mention if relevant. These are real",
             "accounts in the simulated platform's pool. DO NOT invent handles;",
             "if you @-mention, use one of these. Most posts mention nobody —",
             "@-mention only when the post is genuinely about/to that person."]
    for c in cast:
        suffix = ""
        if c.source == "trigger_author":
            suffix = " (this trigger's author)"
        elif c.source == "trigger_body":
            suffix = " (named in the trigger)"
        elif c.source == "broadcast_pool":
            sr = c.sub_role or ""
            suffix = f" ({sr})"
        parts.append(f"  @{c.handle}{suffix}")
    return "\n".join(parts)
