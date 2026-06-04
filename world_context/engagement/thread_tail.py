"""
Thread-tail generation — produces the body tweets that follow a thread head.

When a post passes friction + voice check with genre='thread', the head ships
correctly but historically the thread terminated after one tweet, leaving
posts ending in 🧵 with no follow-through. This module extends the pipeline:

  1. After the head passes audits, call DeepSeek to generate N body tweets
  2. Each body tweet runs through the same lexical_audit as the head (so
     LLM-isms like "the real question is" / "isn't X — it's Y" / italics
     emphasis get caught)
  3. Surviving body tweets are returned; the runner attaches them to the
     EngagementAction for materialize.py to chain via parent_post_id

If ALL body tweets fail audit (rare, ~10% in prototype testing) the runner
strips the trailing 🧵 from the head and downgrades genre→'take' so the
head ships as a normal Frame-C standalone instead of a "lonely 🧵".
"""

from __future__ import annotations

import re

from . import voice_audit
from .decisions import _anthropic_call


THREAD_TAIL_PROMPT = """\
You are continuing a Twitter thread as @{handle}.

Below is the thread's opening tweet, which has already been written and posted. \
Your job is to write the next {n_body} tweets in the thread. Each tweet must:

- Build on the previous tweet's argument — don't restart, don't repeat the head
- Be 100–280 characters (Twitter limit). No tweet shorter than 100 chars.
- Stand alone as a readable claim, but flow as part of the chain
- Use this persona's actual voice (see style samples). NO LLM-isms — no \
"It's not X — it's Y", no "tldr:", no "the real question is", no \
"in essence", no italicized *emphasis*, no "the irony is"
- Don't number them ("1/", "2/") — readers see the chain visually
- The LAST tweet should land the takeaway, not just trail off

PERSONA STYLE (recent tweets they actually wrote):
{style_block}

PERSONA SUMMARY:
{persona_summary}

THREAD HEAD (already posted):
{head}

Now write {n_body} body tweets, one per line, separated by a single blank \
line. Output ONLY the tweets — no preamble, no numbering, no commentary.
"""


# Strip trailing thread-marker emoji/text from the head when downgrading to
# 'take' so the head doesn't ship as a "lonely 🧵" tweet.
_THREAD_MARKER_RE = re.compile(
    r"\s*(?:🧵+|\(?\s*1/\s*\)?|\bthread\s*[:.]?)\s*$",
    re.IGNORECASE,
)


def strip_thread_marker(head: str) -> str:
    """Remove a trailing 🧵 / 1/ / 'thread:' marker from a head body."""
    if not head:
        return head
    return _THREAD_MARKER_RE.sub("", head).rstrip()


def _build_prompt(head: str, bundle: dict, n_body: int) -> str:
    handle = (bundle.get("title") or "an online persona")[:60]
    samples = (bundle.get("target_medium_samples") or [])[:6]
    style_block = "\n\n".join(f"  — {s[:280]}" for s in samples) or "(no samples)"
    summary_lines: list[str] = []
    for line in (bundle.get("persona_md") or "").splitlines()[:30]:
        if line.strip().startswith("#") or line.strip().startswith("- "):
            summary_lines.append(line)
    persona_summary = "\n".join(summary_lines[:20]) or "(no summary)"
    return THREAD_TAIL_PROMPT.format(
        handle=handle, n_body=n_body, style_block=style_block,
        persona_summary=persona_summary, head=head,
    )


def _split_tweets(raw: str, n_body: int) -> list[str]:
    """Split LLM output on blank lines, strip leading numbering, cap at n_body."""
    chunks = [c.strip() for c in re.split(r"\n\s*\n", raw or "") if c.strip()]
    cleaned: list[str] = []
    for c in chunks:
        # Strip leading "1/", "1.", "(2)", "[3]" the model added despite instructions
        c = re.sub(r"^[\(\[]?\d+\s*[\.\)/\]]\s*", "", c)
        c = c.strip()
        if c:
            cleaned.append(c)
    return cleaned[:n_body]


def generate_thread_tail(head: str, bundle: dict, *,
                          n_body: int = 4,
                          model: str = "deepseek-chat") -> list[str]:
    """Generate N candidate body tweets via a single LLM call.

    No audit applied here — caller is responsible for filtering via
    `audit_thread_tail()` so failed tweets can be logged/dropped while
    surviving ones still ship.
    """
    prompt = _build_prompt(head, bundle, n_body)
    raw = _anthropic_call(prompt, model, max_tokens=900)
    return _split_tweets(raw, n_body)


def audit_thread_tail(tails: list[str], *, genre: str = "thread"
                       ) -> tuple[list[str], list[dict]]:
    """Run lexical_audit on each candidate. Returns (surviving, audit_log).

    `audit_log` records per-tweet pass/fail + reasons so the runner can
    persist diagnostics in the JSONL output.
    """
    surviving: list[str] = []
    log: list[dict] = []
    for t in tails:
        result = voice_audit.audit(t, genre=genre)
        passed = bool(result.get("passed"))
        reasons: list[str] = []
        reasons += result.get("ban_list_hits") or []
        reasons += [f"struct:{h.get('name', h)}"
                    for h in (result.get("structural_hits") or [])]
        reasons += [f"shape:{h.get('name', h)}"
                    for h in (result.get("shape_hits") or [])]
        cs = result.get("compression_score", 0)
        if cs >= 0.7:
            sigs = [s.get("name") for s in (result.get("compression_signals") or [])]
            reasons.append(f"compression={cs:.2f}({','.join(sigs)})")
        log.append({"text": t, "passed": passed, "reasons": reasons})
        if passed:
            surviving.append(t)
    return surviving, log


def maybe_extend_thread(action, head: str, bundle: dict, *,
                         n_body: int = 4) -> dict:
    """Top-level entry — generate + audit, then mutate the action.

    Mutations:
      - On success (≥1 tail surviving): sets action.thread_tail_drafts
      - On total failure: strips trailing 🧵 from action.post_draft and
        downgrades action.post_genre 'thread' → 'take' (option (b))

    Returns a diagnostic dict for the JSONL log.
    """
    tails = generate_thread_tail(head, bundle, n_body=n_body)
    surviving, log = audit_thread_tail(tails, genre="thread")
    diag = {
        "n_generated": len(tails),
        "n_surviving": len(surviving),
        "audit_log": log,
    }
    if surviving:
        # Attach as a new field; Action gets the field via a setattr
        # at the call site (decisions.py wires it into EngagementAction).
        action.thread_tail_drafts = surviving
        diag["downgraded"] = False
    else:
        # Option (b): strip the marker and demote so the head doesn't
        # ship as a "lonely 🧵".
        action.post_draft = strip_thread_marker(action.post_draft or "")
        action.post_genre = "take"
        diag["downgraded"] = True
    return diag
