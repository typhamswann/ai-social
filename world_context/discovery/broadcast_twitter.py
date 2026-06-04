"""
Broadcast Twitter discovery — item #2 of the realism overhaul.

The world pool is currently dominated by SECONDARY sources (RSS, Substack,
podcasts, papers, GitHub, prediction markets, blogs) — feeds that describe,
react to, or contextualize what's happening. Twitter discourse is shaped by
a much smaller set of PRIMARY actors whose posts ARE the news event:
principals (Sam Altman, Patrick Collison, lab CEOs), brand accounts
(@OpenAI, @AnthropicAI, @stripe), aggregators (@Polymarket, news tickers),
journalists (Derek Thompson, Kara Swisher), and anonymous opinion engines
(yacineMTB, gwern, dwarkesh_sp).

When stage 4 personas read 24-hour-old article-summaries instead of those
people's actual tweets, the personas are commenting on a stale conversation.
This module fixes that by promoting (and optionally discovering) high-signal
Twitter accounts to a NEW source role:

  source_role = 'broadcast'

Broadcast sources are stream-eligible (flow into persona daily streams via
build_source_dists.py) but not persona-seed-eligible (the persona-side
self-clean strips a persona's own broadcast handle from their stream).

DISCOVERY IS DYNAMIC, NOT HARDCODED:

  1. Mine the interaction graph — for every existing Twitter source, count
     RT/quote/h-t edges to other handles. A handle is a candidate iff it's
     amplified by N+ DISTINCT existing sources (broad cross-source pull,
     not one fan).
  2. Score candidates by:
       - n_distinct_amplifiers (cross-source signal — most important)
       - total_amplification (volume signal)
       - audience_size (when known; principal/brand bias)
       - cluster_coherence (do the amplifiers' topical_clusters match
         our INCLUDE_CLUSTERS?)
  3. For top-N candidates, fetch the handle's bio + recent tweets via Apify
     (cheapest catalog actor) and classify the sub_role with a cheap LLM:
       - principal     — CEO/founder/lab head (announcement-shaped)
       - brand         — institutional account (product launches, support)
       - aggregator    — news ticker (re-broadcast, no original analysis)
       - journalist    — reporter with a beat (covers, files, sources)
       - anon          — opinion engine (original framings, often pseudonymous)
       - reject        — builder, microcelebrity, sports-narrow, spam, bot
  4. Admit accepted candidates to `sources` with source_role='broadcast' and
     sub_role=<classified>. Existing sources are PROMOTED in place.

The "no builders/microcelebs" exclusion mirrors the persona-archetype rule:
those archetypes' value-prop is lived experience, which the system does not
authorize agents to imitate.
"""

from __future__ import annotations

import json
import os
import random
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Iterable

from .. import config, storage


# ── Junk-handle exclusion (Twitter UI elements, generic words, bot-prone) ────
JUNK_HANDLES: frozenset = frozenset({
    "twitter", "x", "youtube", "home", "search", "explore", "messages",
    "notifications", "compose", "intent", "share",
    "claudeai", "thread", "you", "us", "them", "we", "the", "a", "an",
    # Common ESL/bot-prone patterns
    "i", "im", "me", "my", "ur", "u",
})


# ── Mining ────────────────────────────────────────────────────────────────────

@dataclass
class BroadcastCandidate:
    handle: str                                    # lowercase
    n_distinct_amplifiers: int                      # cross-source pull
    total_amplification: float                      # weighted edge total
    rt_count: int = 0
    quote_count: int = 0
    reply_count: int = 0
    audience_size: int | None = None
    amplifier_clusters: dict[str, int] = field(default_factory=dict)
    inferred_topical_cluster: str | None = None
    in_pool: bool = False                           # already a source row?
    score: float = 0.0


def mine_interaction_graph(
    *,
    min_distinct_amplifiers: int = 4,
    min_total_amplification: float = 10.0,
    item_scan_limit: int = 200_000,
) -> list[BroadcastCandidate]:
    """Scan items.body for RT @X / quote-tweet / h/t / via patterns and build
    handle-level cross-source amplification weights.

    Edge weights:
      RT   ×3.0    (verbatim re-share — strongest endorsement)
      via  ×2.0    (h/t — strong attribution)
      reply×1.0    (mentions OP early in text — talks back)
      mention×0.5 (in-body @-mention — weakest)

    Returns candidates with `n_distinct_amplifiers >= min_distinct_amplifiers`
    AND `total_amplification >= min_total_amplification`. Sorted desc by score.
    """
    rt_re = re.compile(r"^RT @([A-Za-z][\w_]{2,15}):", re.MULTILINE)
    quote_re = re.compile(r"(?:via|h/t|HT|cc) @([A-Za-z][\w_]{2,15})\b", re.IGNORECASE)
    reply_start_re = re.compile(r"^@([A-Za-z][\w_]{2,15})\b", re.MULTILINE)
    mention_re = re.compile(r"(?<![\w@])@([A-Za-z][\w_]{2,15})\b")

    with storage.connect(read_only=True) as con:
        existing_handles = {
            r[0].split(":", 1)[1].lower()
            for r in con.execute(
                "SELECT source_id FROM sources WHERE platform='twitter'"
            ).fetchall()
        }
        # Also pull each existing source's topical_cluster for cluster-coherence
        source_cluster: dict[str, str | None] = {
            r[0].split(":", 1)[1].lower(): r[1]
            for r in con.execute(
                "SELECT source_id, topical_cluster FROM sources WHERE platform='twitter'"
            ).fetchall()
        }
        rows = con.execute(
            "SELECT s.native_handle, i.body FROM items i JOIN sources s USING(source_id) "
            "WHERE s.platform='twitter' AND i.body IS NOT NULL AND length(i.body) > 5 "
            "LIMIT ?",
            [item_scan_limit],
        ).fetchall()

    edges: dict[str, dict[str, dict[str, float]]] = defaultdict(
        lambda: defaultdict(lambda: {"rt": 0, "quote": 0, "reply": 0, "mention": 0})
    )

    for handle, body in rows:
        if not body:
            continue
        src = handle.lower()
        # RT — strongest signal, leading
        for m in rt_re.findall(body):
            tgt = m.lower()
            if tgt in JUNK_HANDLES or tgt == src:
                continue
            edges[tgt][src]["rt"] += 1
        # quote / via / h/t
        for m in quote_re.findall(body):
            tgt = m.lower()
            if tgt in JUNK_HANDLES or tgt == src:
                continue
            edges[tgt][src]["quote"] += 1
        # reply (only first 100 chars)
        if not body.lstrip().startswith("RT @"):
            for m in reply_start_re.findall(body[:100]):
                tgt = m.lower()
                if tgt in JUNK_HANDLES or tgt == src:
                    continue
                edges[tgt][src]["reply"] += 1
        # body @-mentions
        for m in mention_re.findall(body):
            tgt = m.lower()
            if tgt in JUNK_HANDLES or tgt == src:
                continue
            edges[tgt][src]["mention"] += 1

    out: list[BroadcastCandidate] = []
    for tgt, src_edges in edges.items():
        n_distinct = len(src_edges)
        if n_distinct < min_distinct_amplifiers:
            continue
        total_rt = sum(e["rt"] for e in src_edges.values())
        total_q = sum(e["quote"] for e in src_edges.values())
        total_r = sum(e["reply"] for e in src_edges.values())
        total_m = sum(e["mention"] for e in src_edges.values())
        weighted = 3.0 * total_rt + 2.0 * total_q + 1.0 * total_r + 0.5 * total_m
        if weighted < min_total_amplification:
            continue
        # cluster coherence: tally amplifiers' topical_clusters
        clusters: Counter[str] = Counter()
        for src in src_edges:
            c = source_cluster.get(src)
            if c:
                clusters[c] += 1
        out.append(BroadcastCandidate(
            handle=tgt,
            n_distinct_amplifiers=n_distinct,
            total_amplification=weighted,
            rt_count=total_rt,
            quote_count=total_q,
            reply_count=total_r,
            in_pool=tgt in existing_handles,
            amplifier_clusters=dict(clusters),
        ))

    return out


def score_candidates(cands: list[BroadcastCandidate]) -> None:
    """Mutate each candidate with a `score` and `inferred_topical_cluster`.

    Score = log1p(distinct_amp) × 3 + log1p(total_amp) × 2 + cluster_coherence
    (cluster_coherence = max-fraction of amplifiers in a single cluster, in [0,1]).
    """
    import math
    for c in cands:
        coh = 0.0
        n_with_cluster = sum(c.amplifier_clusters.values())
        if n_with_cluster:
            best_cluster, best_n = max(
                c.amplifier_clusters.items(), key=lambda kv: kv[1]
            )
            coh = best_n / n_with_cluster
            c.inferred_topical_cluster = best_cluster
        score = (
            math.log1p(c.n_distinct_amplifiers) * 3.0
            + math.log1p(c.total_amplification) * 2.0
            + coh * 1.5
        )
        c.score = score


# ── Profile fetch (Apify) ─────────────────────────────────────────────────────

def fetch_profile_bundle(handle: str, *, sample_n: int = 10,
                          cap_usd: float = 0.10) -> dict | None:
    """Fetch bio + recent N tweets via Apify, cheap path.

    Tries timeline scraper (gives both profile metadata and recent tweets in
    one call). Returns dict {handle, bio, name, audience_size, verified,
    sample_tweets:[...]} or None on failure.

    The sample_tweets are filtered to ORIGINAL posts only — RTs and bare-
    reply tweets are excluded. Including RTs causes the classifier to read
    "this account retweets things" and assign 'aggregator' even when the
    account's own original posts are clearly principal/anon-shaped.

    Cost: danek/twitter-timeline-ppr runs at $0.0003/result. We over-fetch
    (sample_n × 3) to make sure we end up with sample_n originals after
    filtering out RTs/replies. Worst case: ~$0.009 for sample_n=10.
    """
    from ..apify_runner import ApifyRunner
    over_fetch = max(sample_n * 3, sample_n)
    runner = ApifyRunner()
    try:
        result = runner.run_tool(
            actor_id="danek/twitter-timeline-ppr",
            input_params={"username": handle, "max_posts": over_fetch},
            cap_usd=cap_usd,
            source_id=f"discovery:broadcast:{handle}",
        )
    except Exception:
        return None
    if not result.accepted or not result.items:
        return None

    sample_tweets = []
    bio = ""
    name = ""
    audience_size: int | None = None
    verified = False
    for r in result.items:
        # The timeline actor's rows usually carry both author + tweet fields
        author = r.get("author") or {}
        bio = bio or author.get("description", "") or r.get("description", "") or ""
        name = name or author.get("name", "") or r.get("name", "") or ""
        if audience_size is None:
            n = (author.get("followers") or author.get("followersCount")
                 or r.get("followers") or r.get("followersCount") or 0)
            try:
                if int(n) > 0:
                    audience_size = int(n)
            except Exception:
                pass
        if not verified:
            verified = bool(author.get("verified") or r.get("isBlueVerified"))
        body = (r.get("text") or r.get("full_text") or r.get("body") or "").strip()
        if not body:
            continue
        # Filter out RTs and bare-reply tweets — we want originating voice.
        if body.startswith("RT @") or body.lstrip().startswith("@"):
            continue
        # Some actors mark RTs/replies via flags rather than body prefix
        if r.get("isRetweet") is True or r.get("retweeted_status") is not None:
            continue
        if r.get("isReply") is True or r.get("in_reply_to_status_id") is not None:
            continue
        sample_tweets.append(body[:400])
        if len(sample_tweets) >= sample_n:
            break

    return {
        "handle": handle,
        "bio": bio,
        "name": name,
        "audience_size": audience_size,
        "verified": verified,
        "sample_tweets": sample_tweets,
    }


# ── Sub-role classification (LLM) ─────────────────────────────────────────────
#
# We share the persona-archetype taxonomy intentionally, but with a slightly
# different exclusion set (no 'generalist' fallback — broadcast accounts that
# don't clearly fit are rejected, not generic-tagged).

VALID_SUB_ROLES: tuple[str, ...] = (
    "principal", "brand", "aggregator", "journalist", "anon",
)
REJECT_SUB_ROLES: tuple[str, ...] = (
    "builder", "microcelebrity", "sports_narrow", "spam_or_bot",
    "personal_account", "fan_account",
)


SUB_ROLE_DESCRIPTIONS = {
    "principal":  ("Authority figure — CEO, lab head, prominent founder, senior researcher "
                   "who shapes the discourse. Tweets are announcements, endorsements, or "
                   "terse declarations. Examples: sama, sundarpichai, patrickc, jeffdean, "
                   "Dario Amodei. Real person, posts under their own name."),
    "brand":      ("Institutional account — speaks for a company, lab, or product. "
                   "Posts are launches, customer-reply, community management. "
                   "Examples: @OpenAI, @AnthropicAI, @stripe, @Cursor_AI. Plural 'we'; "
                   "no first-person 'I'."),
    "aggregator": ("News-amplifier / ticker — re-broadcasts other people's news with "
                   "minimal original analysis. 'JUST IN' / 'BREAKING' / quote-with-link "
                   "is the modal shape. Examples: @Polymarket, @JustinianDeeds, "
                   "@disclosetv, finance-news tickers, @AndrewCurran_."),
    "journalist": ("Reporter / beat coverage — files stories, sources, covers a domain. "
                   "Tweets often link to the journalist's own published work. "
                   "Examples: @kara_swisher, @DKThomp, @kelseytuoc, @mattyglesias."),
    "anon":       ("Anonymous or pseudonymous opinion engine — original framings, often "
                   "contrarian. Lowercase / weird register fine. Examples: @yacineMTB, "
                   "@gwern, @dwarkesh_sp, @signulll, @thezvi."),
    "builder":    ("REJECT — sole-founder shipping their own product, often with first- "
                   "person 'I built X this weekend' / 'shipped Y'. Their value is "
                   "lived-build-experience the system can't honestly imitate. "
                   "Examples: @levelsio, @gakonst (Paradigm but posts as builder)."),
    "microcelebrity": ("REJECT — sub-100k follower personal-brand account whose value "
                       "is parasocial vulnerability/flexes. Examples: @therealoliulv, "
                       "@kairofyi shape."),
    "sports_narrow":  ("REJECT — sports-only beat reporter (NBA/NFL/etc). Off-topic "
                       "for our INCLUDE_CLUSTERS."),
    "spam_or_bot":    ("REJECT — bot, spam, crypto-shill, follow-train, etc."),
    "personal_account": ("REJECT — friends-and-family account, no broadcast purpose."),
    "fan_account":    ("REJECT — fan-of-X account that just retweets one creator."),
}


CLASSIFIER_PROMPT = """Classify this Twitter account into ONE category. The
goal is to admit accounts whose content power doesn't depend on lived
experience the broadcaster can't honestly fake — synthesis, curation,
announcements, beat reporting, opinion. Reject accounts whose value is built
on personal experience (builder-flexes, vulnerability posts) or that are
narrow/spam.

IMPORTANT — handling thin or RT-heavy data:
  - The "RECENT TWEETS" block may be empty, very short, or unrepresentative
    (e.g. a few replies that survived filtering). In that case, RELY ON YOUR
    BACKGROUND KNOWLEDGE of major Tech-Twitter / AI-Twitter / finance-Twitter
    accounts. The handle and display name are usually enough for well-known
    accounts (sama, karpathy, dwarkesh_sp, gakonst, swyx, paulg, OpenAI,
    AnthropicAI, etc.).
  - Do NOT classify a famous AI-researcher / podcast-host / journalist as
    'spam_or_bot' or 'personal_account' just because their recent samples are
    thin — that almost always means our scrape is incomplete, not that the
    account is low-quality.
  - Retweets in the sample block are filtered out, so do NOT use "they retweet
    a lot" as evidence for 'aggregator' unless the bio explicitly says so.

CATEGORIES:
{catalog}

ACCOUNT:
handle: @{handle}
display name: {name}
bio: {bio}
verified: {verified}
follower count: {audience}

RECENT ORIGINAL TWEETS (RTs/replies excluded):
{tweets}

Respond with JSON only:
{{"sub_role": "<category_id>", "confidence": "high"|"medium"|"low",
  "rationale": "<one short sentence — what specifically signals this category>"}}
"""


def classify_sub_role(profile: dict, *,
                       model: str = "claude-haiku-4-5-20251001") -> dict:
    """LLM-classify a candidate handle's profile into one of VALID_SUB_ROLES
    or REJECT_SUB_ROLES. Returns {sub_role, confidence, rationale, classifier_model}."""
    catalog = "\n".join(
        f"  - {k}: {v}" for k, v in SUB_ROLE_DESCRIPTIONS.items()
    )
    tweets_block = "\n".join(
        f"  {i+1}. {t[:240]}" for i, t in enumerate((profile.get("sample_tweets") or [])[:8])
    ) or "(no recent tweets fetched)"

    prompt = CLASSIFIER_PROMPT.format(
        catalog=catalog,
        handle=profile.get("handle", ""),
        name=profile.get("name", "")[:100],
        bio=(profile.get("bio") or "")[:400],
        verified=profile.get("verified"),
        audience=profile.get("audience_size") or "unknown",
        tweets=tweets_block,
    )

    text = ""
    try:
        config.load_env()
        cfg = config.settings()
        if model.startswith("claude"):
            from ..anthropic_client import get_client, resolve_model
            client = get_client()
            resp = client.messages.create(
                model=resolve_model(model), max_tokens=200,
                messages=[{"role": "user", "content": prompt}],
            )
            text = resp.content[0].text
        elif model.startswith("deepseek"):
            from openai import OpenAI
            client = OpenAI(api_key=cfg.deepseek_api_key,
                             base_url="https://api.deepseek.com/v1")
            resp = client.chat.completions.create(
                model=model, max_tokens=200,
                messages=[{"role": "user", "content": prompt}],
            )
            text = resp.choices[0].message.content or ""
        elif model.startswith("gemini"):
            if not cfg.gemini_api_key:
                raise RuntimeError("no gemini key")
            import httpx
            gen_cfg = {"maxOutputTokens": 300, "temperature": 0.1}
            if "flash" in model:
                gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}
            r = httpx.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={cfg.gemini_api_key}",
                json={"contents": [{"parts": [{"text": prompt}]}], "generationConfig": gen_cfg},
                timeout=30,
            )
            r.raise_for_status()
            cands = r.json().get("candidates", [])
            if cands and cands[0].get("content", {}).get("parts"):
                text = cands[0]["content"]["parts"][0].get("text", "")
        else:
            raise RuntimeError(f"unknown classifier model: {model}")
    except Exception as e:
        return {
            "sub_role": "spam_or_bot",
            "confidence": "low",
            "rationale": f"classifier error: {type(e).__name__}",
            "classifier_model": "error",
        }

    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return {
            "sub_role": "spam_or_bot",
            "confidence": "low",
            "rationale": "no json from classifier",
            "classifier_model": model,
        }
    try:
        data = json.loads(m.group(0))
        sub_role = data.get("sub_role", "spam_or_bot")
        if sub_role not in VALID_SUB_ROLES and sub_role not in REJECT_SUB_ROLES:
            sub_role = "spam_or_bot"
        return {
            "sub_role": sub_role,
            "confidence": data.get("confidence", "medium"),
            "rationale": (data.get("rationale") or "")[:240],
            "classifier_model": model,
        }
    except Exception:
        return {
            "sub_role": "spam_or_bot",
            "confidence": "low",
            "rationale": "parse failure",
            "classifier_model": model,
        }


def _maybe_anthropic_key() -> str | None:
    candidates = [
        config.SPINSTACK_ENV,
        config.SPINSTACK_ROOT / "spinstack" / ".env.local",
    ]
    for p in candidates:
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            if line.startswith("ANTHROPIC_API_KEY="):
                key = line.split("=", 1)[1].strip()
                if key.startswith(('"', "'")) and key.endswith(('"', "'")):
                    key = key[1:-1]
                if key:
                    return key
    return None


# ── Promote / admit ───────────────────────────────────────────────────────────

def promote_or_admit(
    *,
    candidate: BroadcastCandidate,
    profile: dict | None,
    classification: dict,
    dry_run: bool = False,
) -> str:
    """Update an existing source or insert a new broadcast source.

    Returns a status string:
      'promoted'       — existing source was set to source_role='broadcast'
      'inserted'       — new source row added
      'rejected'       — classification said to reject
      'skipped_existing' — source already had source_role='broadcast'
    """
    sub_role = classification.get("sub_role")
    if sub_role in REJECT_SUB_ROLES:
        return "rejected"
    if sub_role not in VALID_SUB_ROLES:
        return "rejected"

    sid = f"twitter:{candidate.handle}"
    if dry_run:
        return "would_admit"

    audience = (profile or {}).get("audience_size") or candidate.audience_size or -1
    name = (profile or {}).get("name") or candidate.handle
    bio = (profile or {}).get("bio") or ""
    cluster = candidate.inferred_topical_cluster
    discovery_path = json.dumps({
        "strategy": "broadcast_twitter_discovery",
        "n_distinct_amplifiers": candidate.n_distinct_amplifiers,
        "total_amplification": candidate.total_amplification,
        "score": candidate.score,
        "classification": {
            "sub_role": sub_role,
            "confidence": classification.get("confidence"),
            "rationale": classification.get("rationale"),
            "model": classification.get("classifier_model"),
        },
    })

    with storage.connect() as con:
        existing = con.execute(
            "SELECT source_role FROM sources WHERE source_id = ?", [sid],
        ).fetchone()
        if existing:
            current_role = existing[0]
            if current_role == "broadcast":
                # Already promoted — refresh classification and return.
                con.execute(
                    "UPDATE sources SET sub_role = ?, discovery_score = ?, "
                    "audience_size = COALESCE(NULLIF(?, -1), audience_size), "
                    "topical_cluster = COALESCE(?, topical_cluster) "
                    "WHERE source_id = ?",
                    [sub_role, candidate.score, audience, cluster, sid],
                )
                con.commit()
                return "skipped_existing"
            con.execute(
                "UPDATE sources SET source_role = 'broadcast', sub_role = ?, "
                "discovery_score = ?, "
                "audience_size = COALESCE(NULLIF(?, -1), audience_size), "
                "topical_cluster = COALESCE(?, topical_cluster), "
                "tweet_role = 'external_social' "
                "WHERE source_id = ?",
                [sub_role, candidate.score, audience, cluster, sid],
            )
            con.commit()
            return "promoted"
        # Brand-new source row
        from ..config import FRESHNESS_TARGET_H
        con.execute(
            "INSERT INTO sources(source_id, platform, native_handle, display_name, "
            "topical_cluster, is_primary, audience_size, discovery_path, ingest_config, "
            "freshness_target_h, status, tweet_role, source_role, sub_role, discovery_score) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [sid, "twitter", candidate.handle, f"@{candidate.handle}",
             cluster, False, audience,
             discovery_path, json.dumps({}),
             FRESHNESS_TARGET_H.get("twitter", 1),
             "active", "external_social", "broadcast", sub_role, candidate.score],
        )
        con.commit()
        return "inserted"


# ── Bulk-fetch helpers (read-only stats) ──────────────────────────────────────

def list_broadcast_sources() -> list[dict]:
    """Return all sources currently tagged source_role='broadcast'."""
    with storage.connect(read_only=True) as con:
        rows = con.execute(
            "SELECT source_id, native_handle, display_name, sub_role, "
            "       audience_size, topical_cluster, discovery_score "
            "FROM sources WHERE source_role = 'broadcast' "
            "ORDER BY discovery_score DESC"
        ).fetchall()
        cols = [d[0] for d in con.description]
    return [dict(zip(cols, r)) for r in rows]


def stats() -> dict:
    """Quick distribution summary of broadcast sources."""
    with storage.connect(read_only=True) as con:
        n_total = con.execute(
            "SELECT COUNT(*) FROM sources WHERE source_role='broadcast'"
        ).fetchone()[0]
        by_role = dict(con.execute(
            "SELECT sub_role, COUNT(*) FROM sources WHERE source_role='broadcast' "
            "GROUP BY 1 ORDER BY 2 DESC"
        ).fetchall())
        by_cluster = dict(con.execute(
            "SELECT COALESCE(topical_cluster, '_none_'), COUNT(*) FROM sources "
            "WHERE source_role='broadcast' GROUP BY 1 ORDER BY 2 DESC"
        ).fetchall())
    return {"n_total": n_total, "by_sub_role": by_role,
            "by_cluster": by_cluster}
