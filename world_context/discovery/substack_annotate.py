"""
Substack source annotation — fills in topical_cluster + popularity proxy
for graph-discovered publications.

Two passes, both cheap:

  1. CLUSTER (Gemini Flash) — classify each Substack into one of the 12
     topical clusters using its display name + recent essay titles +
     /about page summary. Cost ~$0.0001/pub. ~600 pubs → ~$0.06.

  2. POPULARITY PROXY — Substack hides subscriber counts behind their
     auth-gated API. Best public-data substitute: count how many *other*
     admitted Substacks have recommended this one (mined from existing
     /recommendations crawls + body-text mentions). High inbound count
     = popular; low = long-tail.

Outputs go directly into the `sources` row: `topical_cluster` is set
to one of the cluster IDs; `audience_size` keeps -1 (we have no
reliable count) but a JSON popularity blob is added to `discovery_path`
under `popularity` for downstream filtering.

Run:
  python -m world_context.discovery.substack_annotate cluster
  python -m world_context.discovery.substack_annotate popularity
  python -m world_context.discovery.substack_annotate stats
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone

import httpx
from bs4 import BeautifulSoup

from .. import config, storage
from ..seeds import CLUSTERS


UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15"
HEADERS = {"User-Agent": UA, "Accept": "text/html"}


CLUSTER_PROMPT = """Classify this Substack publication into ONE topical cluster.

Clusters (pick the BEST single fit; not every pub fits cleanly — choose
the dominant topic of its published essays):

{cluster_list}

If the publication's recent posts are clearly about MULTIPLE topics with
none dominant, respond with "weird_contrarian" (which is our catch-all
for cross-domain essayists / contrarians / generalists).

If the input has too little signal to classify (e.g. 0-1 essay titles
and no description), return "unknown".

PUBLICATION: {pub_name}
ABOUT: {about}
RECENT ESSAY TITLES:
{titles}

Return ONLY a JSON object, no preamble:
{{"cluster": "<one of the IDs above>", "confidence": "high"|"medium"|"low"}}
"""


def _format_cluster_list() -> str:
    return "\n".join(f"  • {cid}: {label}" for cid, label in CLUSTERS.items())


# ── Metadata gathering ────────────────────────────────────────────────────────

def _strip_html(html: str, max_chars: int = 800) -> str:
    if not html:
        return ""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "nav", "footer", "header"]):
        tag.decompose()
    text = soup.get_text(separator=" ", strip=True)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:max_chars]


async def gather_metadata(client: httpx.AsyncClient, source_id: str,
                           native_handle: str) -> dict:
    """Gather (display_name, about_text, recent_titles) for one Substack.

    For about_text: best-effort fetch of /about; fall back to homepage.
    For recent_titles: use existing items.title in DB (already pulled by RSS).
    """
    # Recent titles — pulled from DB by caller to avoid N+1
    handle = native_handle.strip().lower()
    candidates: list[str] = []
    if "." in handle:
        candidates.append(f"https://{handle}/about")
        candidates.append(f"https://www.{handle}/about")
    else:
        candidates.append(f"https://{handle}.substack.com/about")
    about = ""
    for u in candidates:
        try:
            r = await client.get(u, headers=HEADERS, timeout=15,
                                  follow_redirects=True)
            if r.status_code == 200 and len(r.text) > 1000:
                about = _strip_html(r.text, max_chars=800)
                break
        except Exception:
            continue
    return {"about": about}


# ── Gemini classification ─────────────────────────────────────────────────────

async def classify_one(client: httpx.AsyncClient, api_key: str,
                        pub_name: str, about: str,
                        titles: list[str]) -> dict:
    titles_block = "\n".join(f"  - {t}" for t in titles[:8] if t) or "  (no titles available)"
    prompt = CLUSTER_PROMPT.format(
        cluster_list=_format_cluster_list(),
        pub_name=pub_name,
        about=about[:600] if about else "(no about page available)",
        titles=titles_block,
    )
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "maxOutputTokens": 200,
            "temperature": 0.0,
            "thinkingConfig": {"thinkingBudget": 0},
            "responseMimeType": "application/json",
        },
    }
    for attempt in range(3):
        try:
            r = await client.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"gemini-2.5-flash:generateContent?key={api_key}",
                json=payload, timeout=40,
            )
            if r.status_code == 200:
                data = r.json()
                text = (data.get("candidates", [{}])[0].get("content", {})
                        .get("parts", [{}])[0].get("text", ""))
                in_t = data.get("usageMetadata", {}).get("promptTokenCount", 0)
                out_t = data.get("usageMetadata", {}).get("candidatesTokenCount", 0)
                text = text.strip()
                if text.startswith("```"):
                    text = text.split("```", 2)[1].lstrip("json").strip()
                try:
                    parsed = json.loads(text)
                    cluster = (parsed.get("cluster") or "").strip()
                    if cluster not in CLUSTERS and cluster != "unknown":
                        return {"ok": False, "error": f"invalid cluster: {cluster!r}"}
                    return {
                        "ok": True,
                        "cluster": cluster,
                        "confidence": parsed.get("confidence"),
                        "in_tokens": in_t, "out_tokens": out_t,
                    }
                except Exception as e:
                    return {"ok": False, "error": f"json: {e}", "raw": text[:120]}
            if r.status_code == 429 or 500 <= r.status_code < 600:
                await asyncio.sleep(2 ** attempt + 1)
                continue
            return {"ok": False, "error": f"HTTP {r.status_code}"}
        except Exception as e:
            if attempt == 2:
                return {"ok": False, "error": f"{type(e).__name__}"}
            await asyncio.sleep(2 ** attempt)
    return {"ok": False, "error": "exhausted"}


# ── Pass 1: cluster classification ────────────────────────────────────────────

async def cluster_pass(only_unset: bool = True, concurrency: int = 6,
                        max_pubs: int | None = None,
                        cap_usd: float = 1.0) -> dict:
    """Classify Substack publications into topical clusters."""
    config.load_env()
    cfg = config.settings()
    if not cfg.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY not configured")

    with storage.connect(read_only=True) as con:
        if only_unset:
            sources = con.execute("""
                SELECT source_id, native_handle, display_name
                FROM sources
                WHERE platform='substack' AND status='active'
                  AND topical_cluster IS NULL
            """).fetchall()
        else:
            sources = con.execute("""
                SELECT source_id, native_handle, display_name
                FROM sources WHERE platform='substack' AND status='active'
            """).fetchall()

        # Pull recent titles per pub (max 8 each)
        title_map: dict[str, list[str]] = defaultdict(list)
        if sources:
            ids = [r[0] for r in sources]
            marks = ",".join(["?"] * len(ids))
            rows = con.execute(f"""
                SELECT source_id, title, published_at FROM items
                WHERE source_id IN ({marks}) AND title IS NOT NULL
                  AND item_type='article'
                ORDER BY published_at DESC NULLS LAST
            """, ids).fetchall()
            for sid, t, _ in rows:
                if len(title_map[sid]) < 8:
                    title_map[sid].append(t)

    if max_pubs:
        sources = sources[:max_pubs]
    print(f"Substack pubs to classify: {len(sources)}")
    if not sources:
        return {"classified": 0, "cost_usd": 0.0}

    sem = asyncio.Semaphore(concurrency)
    results: list[dict] = []
    total_in = total_out = 0
    cost_so_far = [0.0]
    cap_hit = [False]
    done = 0
    t0 = time.time()

    def cost(in_t, out_t):
        return in_t / 1_000_000 * 0.075 + out_t / 1_000_000 * 0.30

    async with httpx.AsyncClient(timeout=40) as web_client:
        async def one(source_id, native_handle, display_name):
            nonlocal done, total_in, total_out
            if cap_hit[0]:
                return {"source_id": source_id, "ok": False, "error": "cap_reached"}
            async with sem:
                meta = await gather_metadata(web_client, source_id, native_handle)
                titles = title_map.get(source_id, [])
                pub_name = display_name or source_id
                if pub_name.startswith("substack:"):
                    pub_name = pub_name[len("substack:"):]
                r = await classify_one(web_client, cfg.gemini_api_key,
                                        pub_name, meta["about"], titles)
            r["source_id"] = source_id
            done += 1
            if r.get("ok"):
                in_t = r.get("in_tokens", 0)
                out_t = r.get("out_tokens", 0)
                total_in += in_t
                total_out += out_t
                cost_so_far[0] = cost(total_in, total_out)
                if cost_so_far[0] >= cap_usd:
                    cap_hit[0] = True
                    print(f"  ⚠ cap hit at ${cost_so_far[0]:.4f}", flush=True)
            if done % 25 == 0:
                rate = done / max(time.time() - t0, 0.1)
                print(f"  {done}/{len(sources)} ({rate:.1f}/s, ${cost_so_far[0]:.4f})",
                      flush=True)
            return r

        results = await asyncio.gather(*[one(*row) for row in sources])

    # Persist
    n_classified = 0
    by_cluster: Counter = Counter()
    n_unknown = 0
    n_failed = 0
    with storage.connect() as con:
        for r in results:
            if not r.get("ok"):
                n_failed += 1
                continue
            cluster = r.get("cluster")
            if not cluster or cluster == "unknown":
                n_unknown += 1
                continue
            con.execute(
                "UPDATE sources SET topical_cluster = ? WHERE source_id = ?",
                [cluster, r["source_id"]],
            )
            n_classified += 1
            by_cluster[cluster] += 1
        con.commit()

    cost_total = cost(total_in, total_out)
    print()
    print(f"Cluster distribution from this run:")
    for c, n in by_cluster.most_common():
        print(f"  {c:25s} {n}")
    return {
        "examined": len(sources),
        "classified": n_classified,
        "unknown": n_unknown,
        "failed": n_failed,
        "tokens_in": total_in,
        "tokens_out": total_out,
        "cost_usd": round(cost_total, 4),
        "by_cluster": dict(by_cluster),
    }


# ── Pass 2: popularity proxy ──────────────────────────────────────────────────

def popularity_pass() -> dict:
    """Compute inbound-recommendation count per Substack from existing
    discovery_path 'from' lineage + body-text mentions, and write it into
    discovery_path JSON as `popularity.inbound_count`.
    """
    inbound: Counter = Counter()
    handle_to_id: dict[str, str] = {}
    with storage.connect(read_only=True) as con:
        # Build native_handle → source_id map
        for sid, h in con.execute(
            "SELECT source_id, native_handle FROM sources WHERE platform='substack'"
        ).fetchall():
            if h:
                handle_to_id[h.strip().lower()] = sid

        # Inbound counts from `from` field of discovery_path
        for sid, dp in con.execute("""
            SELECT source_id, discovery_path FROM sources WHERE platform='substack'
        """).fetchall():
            if not dp:
                continue
            try:
                d = json.loads(dp) if isinstance(dp, str) else dp
                src = d.get("from")
            except Exception:
                continue
            if not src or src == "seed":
                continue
            target_id = handle_to_id.get(src.strip().lower())
            if target_id:
                inbound[target_id] += 1

        # Inbound counts from body-text mentions (mirror substack_url_admission)
        sub_re = re.compile(r"https?://([\w-]+)\.substack\.com", re.IGNORECASE)
        rows = con.execute("""
            SELECT body FROM items i JOIN sources s USING(source_id)
            WHERE s.platform='substack' AND body IS NOT NULL AND LENGTH(body) > 200
        """).fetchall()
        body_counts: Counter = Counter()
        for (b,) in rows:
            seen_body = set()
            for m in sub_re.finditer(b or ""):
                sub = m.group(1).lower()
                if sub in seen_body:
                    continue
                seen_body.add(sub)
                tid = handle_to_id.get(sub)
                if tid:
                    body_counts[tid] += 1

    # Combine: recommendation graph carries more signal weight (5x) than
    # body-text mentions (which include casual single-link references).
    combined: Counter = Counter()
    for sid in set(list(inbound.keys()) + list(body_counts.keys())):
        combined[sid] = inbound.get(sid, 0) * 5 + body_counts.get(sid, 0)

    # Persist into discovery_path.popularity
    n_updated = 0
    with storage.connect() as con:
        for sid, score in combined.items():
            row = con.execute(
                "SELECT discovery_path FROM sources WHERE source_id=?", [sid]
            ).fetchone()
            if not row:
                continue
            try:
                dp = json.loads(row[0]) if row[0] else {}
            except Exception:
                dp = {}
            dp["popularity"] = {
                "inbound_recs": inbound.get(sid, 0),
                "inbound_body_mentions": body_counts.get(sid, 0),
                "score": score,
                "computed_at": datetime.now(timezone.utc).isoformat(),
            }
            con.execute(
                "UPDATE sources SET discovery_path = ? WHERE source_id = ?",
                [json.dumps(dp), sid],
            )
            n_updated += 1
        con.commit()

    print(f"Popularity scored: {n_updated} pubs")
    print(f"Top 20 by inbound popularity score:")
    for sid, score in combined.most_common(20):
        print(f"  {sid:40s} score={score:>4} "
              f"(recs={inbound.get(sid,0)}, mentions={body_counts.get(sid,0)})")
    return {"scored": n_updated}


# ── Stats ─────────────────────────────────────────────────────────────────────

def stats() -> None:
    with storage.connect(read_only=True) as con:
        print("=== topical_cluster on substack ===")
        for r in con.execute("""
            SELECT COALESCE(topical_cluster, '(NULL)') AS cluster, COUNT(*)
            FROM sources WHERE platform='substack' AND status='active'
            GROUP BY 1 ORDER BY 2 DESC
        """).fetchall():
            print(f"  {r[0]:25s} {r[1]}")
        print()
        print("=== popularity (inbound_recs) buckets ===")
        rows = con.execute("""
            SELECT discovery_path FROM sources
            WHERE platform='substack' AND status='active'
        """).fetchall()
        buckets: Counter = Counter()
        for (dp,) in rows:
            if not dp:
                buckets["no_score"] += 1
                continue
            try:
                d = json.loads(dp)
                score = d.get("popularity", {}).get("score")
            except Exception:
                score = None
            if score is None:
                buckets["no_score"] += 1
            elif score == 0:
                buckets["0"] += 1
            elif score < 5:
                buckets["1-4"] += 1
            elif score < 20:
                buckets["5-19"] += 1
            elif score < 100:
                buckets["20-99"] += 1
            else:
                buckets["100+"] += 1
        for b in ["100+", "20-99", "5-19", "1-4", "0", "no_score"]:
            print(f"  {b:10s} {buckets.get(b, 0)}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("cluster", help="Classify topical_cluster via Gemini Flash")
    p1.add_argument("--all", action="store_true", help="Re-classify even if cluster set")
    p1.add_argument("--max-pubs", type=int, default=None)
    p1.add_argument("--concurrency", type=int, default=6)
    p1.add_argument("--cap-usd", type=float, default=1.0)
    sub.add_parser("popularity", help="Compute inbound popularity score")
    sub.add_parser("stats")
    args = ap.parse_args()

    if args.cmd == "cluster":
        out = asyncio.run(cluster_pass(
            only_unset=not args.all,
            concurrency=args.concurrency,
            max_pubs=args.max_pubs,
            cap_usd=args.cap_usd,
        ))
        print()
        print(json.dumps(out, indent=2))
    elif args.cmd == "popularity":
        out = popularity_pass()
        print(json.dumps(out, indent=2))
    elif args.cmd == "stats":
        stats()


if __name__ == "__main__":
    main()
