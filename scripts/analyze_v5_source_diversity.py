#!/usr/bin/env python3
"""
Source diversity audit for the 50-persona v5 cohort run.

For each persona, walk five pipeline stages and tally the sources that
appear at each stage. Aggregate across all 50 personas to produce both
family-level and per-source distributions, plus per-persona stats so we
can see whether the lack of diversity is per-stream or pool-wide.

Stages:
  A. source_dist  -- subscription weights assigned to the persona
  B. stream       -- the 100-item daily stream (post-scoring, post-caps)
  C. triage_pass  -- subset of the stream where triage_relevant=True
  D. engaged      -- subset that produced upvote / repost / save / reply
  E. drafts       -- subset that produced a post_draft or quote_draft

Outputs:
  - prints a markdown report to stdout
  - writes the same report to data/eval/run50_v5_source_diversity.md
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median, stdev

ROOT = Path(__file__).resolve().parent.parent
PERSONAS_FILE = ROOT / "data/eval/run50_v5_personas.txt"
PERSONAS_DIR = ROOT / "personas"
STREAMS_DIR = ROOT / "streams/2026-05-07_cohort_run50_v5"
ENG_DIR = ROOT / "data/engagement/2026-05-07_cohort_run50_v5"
OUT = ROOT / "data/eval/run50_v5_source_diversity.md"

PIDS = [pid.strip() for pid in PERSONAS_FILE.read_text().splitlines() if pid.strip()]


def family_of(source_id: str) -> str:
    """Map a source_id to its high-level family."""
    if not source_id:
        return "unknown"
    head = source_id.split(":", 1)[0].lower()
    return head


def short(source_id: str) -> str:
    if not source_id:
        return "<none>"
    return source_id


def jload(p: Path):
    with p.open() as f:
        return json.load(f)


def jliter(p: Path):
    with p.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def normalized_jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / max(1, len(a | b))


# ----------------------------- Stage extractors -----------------------------


def stage_source_dist(pid: str) -> Counter:
    """Per-persona subscription weights. Counter of source_id -> weight."""
    p = PERSONAS_DIR / pid / "source_dist.json"
    if not p.exists():
        return Counter()
    raw = jload(p)
    return Counter({k: float(v) for k, v in raw.items()})


def stage_stream(pid: str) -> list[dict]:
    """The 100-item stream rows."""
    p = STREAMS_DIR / f"{pid}.jsonl"
    if not p.exists():
        return []
    return list(jliter(p))


def stage_engagement(pid: str) -> list[dict]:
    p = ENG_DIR / f"{pid}.jsonl"
    if not p.exists():
        return []
    return list(jliter(p))


# ----------------------------- Aggregation -----------------------------


def collect():
    """Walk all personas, return a big bag of stage-keyed structures."""
    bag = {
        "source_dist": [],         # list[Counter]
        "stream": [],              # list[list[stream_row]]
        "stream_by_via": defaultdict(list),  # via -> list[list[rows]]
        "engagement": [],          # list[list[eng_row]]
    }
    for pid in PIDS:
        bag["source_dist"].append(stage_source_dist(pid))
        bag["stream"].append(stage_stream(pid))
        bag["engagement"].append(stage_engagement(pid))
    return bag


def family_counter(rows: list[dict], key: str = "source_id") -> Counter:
    c = Counter()
    for r in rows:
        c[family_of(r.get(key, ""))] += 1
    return c


def source_counter(rows: list[dict], key: str = "source_id") -> Counter:
    c = Counter()
    for r in rows:
        c[r.get(key, "<none>")] += 1
    return c


def fmt_dist(c: Counter, total: int, top_n: int = 20) -> str:
    rows = []
    rows.append(f"  total = {total}, unique = {len(c)}")
    for k, v in c.most_common(top_n):
        rows.append(f"    {v:>6}  {v/total*100:>5.1f}%   {k}")
    return "\n".join(rows)


def gini(values: list[float]) -> float:
    """Gini coefficient over a list of nonneg counts. 0=perfectly equal, 1=concentrated."""
    if not values:
        return 0.0
    xs = sorted(v for v in values if v > 0)
    if not xs:
        return 0.0
    n = len(xs)
    cum = sum((i + 1) * x for i, x in enumerate(xs))
    s = sum(xs)
    return (2 * cum) / (n * s) - (n + 1) / n


def shannon_entropy_normalized(c: Counter) -> float:
    """Shannon entropy / log2(N), where N is # categories. 1.0 = perfectly even."""
    total = sum(c.values())
    if total == 0 or len(c) <= 1:
        return 0.0
    h = 0.0
    for v in c.values():
        if v <= 0:
            continue
        p = v / total
        h -= p * math.log2(p)
    return h / math.log2(len(c))


def per_persona_unique_sources(per_persona_counters: list[Counter]) -> list[int]:
    return [len(c) for c in per_persona_counters]


# ----------------------------- Stream subsets -----------------------------


def join_stream_engagement(stream_rows, eng_rows):
    """
    Build an item_id -> (stream_row, eng_row) map for one persona.
    """
    eng_by_id = {r.get("item_id"): r for r in eng_rows}
    out = []
    for s in stream_rows:
        out.append((s, eng_by_id.get(s.get("item_id"))))
    return out


def filter_triage_pass(joined):
    return [s for (s, e) in joined if e and e.get("triage_relevant")]


def filter_engaged(joined):
    out = []
    for (s, e) in joined:
        if not e:
            continue
        if (
            e.get("upvote")
            or e.get("repost")
            or e.get("save")
            or e.get("reply_draft")
        ):
            out.append(s)
    return out


def filter_drafts(joined):
    out = []
    for (s, e) in joined:
        if not e:
            continue
        if e.get("post_draft") or e.get("quote_draft"):
            out.append(s)
    return out


# ----------------------------- Reporting -----------------------------


def build_report() -> str:
    bag = collect()

    out = []
    out.append("# v5 cohort (n=50) source-diversity audit\n")
    out.append(
        "All 50 personas listed in `data/eval/run50_v5_personas.txt`. "
        "Stream + engagement files come from `2026-05-07_cohort_run50_v5/`.\n"
    )
    out.append(
        "Stages: A. source_dist (assigned subscriptions) → B. stream (100 items "
        "after scoring + diversity caps) → C. triage_pass → D. engaged "
        "(upvote/repost/save/reply) → E. drafts (post or quote draft).\n"
    )

    # --------- Stage A: source_dist ---------
    out.append("\n## Stage A — assigned source_dist (subscription pool)")
    all_dist_family = Counter()
    all_dist_source = Counter()
    persona_source_sets = []
    persona_family_sets = []
    persona_source_counts = []
    persona_family_counts = []
    for c in bag["source_dist"]:
        sf = Counter()
        for sid, w in c.items():
            f = family_of(sid)
            all_dist_family[f] += w
            all_dist_source[sid] += w
            sf[f] += w
        persona_source_sets.append(set(c.keys()))
        persona_family_sets.append(set(sf.keys()))
        persona_source_counts.append(len(c))
        persona_family_counts.append(len(sf))

    total_w = sum(all_dist_family.values())
    out.append("\n### A.1 family share (weighted across all 50 personas)")
    out.append("```")
    out.append(fmt_dist(all_dist_family, total_w, top_n=30))
    out.append("```")

    out.append("\n### A.2 top 30 individual sources (weighted)")
    out.append("```")
    out.append(fmt_dist(all_dist_source, total_w, top_n=30))
    out.append("```")

    out.append("\n### A.3 per-persona source counts")
    out.append(
        f"  unique sources / persona: "
        f"min {min(persona_source_counts)}  "
        f"med {int(median(persona_source_counts))}  "
        f"mean {mean(persona_source_counts):.1f}  "
        f"max {max(persona_source_counts)}"
    )
    out.append(
        f"  unique families / persona: "
        f"min {min(persona_family_counts)}  "
        f"med {int(median(persona_family_counts))}  "
        f"mean {mean(persona_family_counts):.1f}  "
        f"max {max(persona_family_counts)}"
    )
    # Pool reach
    pool_unique_sources = set().union(*persona_source_sets)
    pool_unique_families = set().union(*persona_family_sets)
    out.append(
        f"  POOL union: {len(pool_unique_sources)} unique sources, "
        f"{len(pool_unique_families)} families"
    )

    # Concentration
    out.append(
        f"  Gini over weighted source share: {gini(list(all_dist_source.values())):.3f}"
    )
    out.append(
        f"  Normalized Shannon entropy over family share: "
        f"{shannon_entropy_normalized(all_dist_family):.3f}"
    )

    # --------- Stage B: stream ---------
    out.append("\n\n## Stage B — surfaced in daily stream (100 items / persona)")

    all_stream_family = Counter()
    all_stream_source = Counter()
    stream_via_counter = Counter()
    stream_per_persona_unique_sources = []
    stream_per_persona_unique_families = []
    for stream_rows in bag["stream"]:
        all_stream_family.update(family_counter(stream_rows))
        all_stream_source.update(source_counter(stream_rows))
        stream_via_counter.update(r.get("via") for r in stream_rows)
        per_p_sources = source_counter(stream_rows)
        stream_per_persona_unique_sources.append(len(per_p_sources))
        stream_per_persona_unique_families.append(len(family_counter(stream_rows)))

    total_stream = sum(all_stream_family.values())
    out.append(f"\n  total items across all streams = {total_stream}")
    out.append("\n### B.1 family share")
    out.append("```")
    out.append(fmt_dist(all_stream_family, total_stream, top_n=30))
    out.append("```")

    out.append("\n### B.2 top 30 individual sources surfaced")
    out.append("```")
    out.append(fmt_dist(all_stream_source, total_stream, top_n=30))
    out.append("```")

    out.append("\n### B.3 retrieval path (`via`) breakdown")
    out.append("```")
    out.append(fmt_dist(stream_via_counter, total_stream, top_n=10))
    out.append("```")

    out.append("\n### B.4 per-persona stream diversity")
    out.append(
        f"  unique sources / persona stream: "
        f"min {min(stream_per_persona_unique_sources)}  "
        f"med {int(median(stream_per_persona_unique_sources))}  "
        f"mean {mean(stream_per_persona_unique_sources):.1f}  "
        f"max {max(stream_per_persona_unique_sources)}"
    )
    out.append(
        f"  unique families / persona stream: "
        f"min {min(stream_per_persona_unique_families)}  "
        f"med {int(median(stream_per_persona_unique_families))}  "
        f"mean {mean(stream_per_persona_unique_families):.1f}  "
        f"max {max(stream_per_persona_unique_families)}"
    )
    out.append(
        f"  Gini over stream source counts (pool-wide): "
        f"{gini(list(all_stream_source.values())):.3f}"
    )

    # Cross-persona Jaccard
    persona_stream_source_sets = [set(source_counter(s).keys()) for s in bag["stream"]]
    js = []
    for i in range(len(persona_stream_source_sets)):
        for j in range(i + 1, len(persona_stream_source_sets)):
            js.append(
                normalized_jaccard(
                    persona_stream_source_sets[i], persona_stream_source_sets[j]
                )
            )
    if js:
        out.append(
            f"  pairwise stream-source Jaccard across 50 personas: "
            f"mean {mean(js):.3f}  med {median(js):.3f}  "
            f"min {min(js):.3f}  max {max(js):.3f}"
        )

    # Item-level overlap (same item showing up in multiple streams)
    item_to_streams = Counter()
    for stream_rows in bag["stream"]:
        seen_in_this = set()
        for r in stream_rows:
            iid = r.get("item_id")
            if iid and iid not in seen_in_this:
                item_to_streams[iid] += 1
                seen_in_this.add(iid)
    top_shared = item_to_streams.most_common(10)
    out.append("\n### B.5 most-shared items (same item across personas' streams)")
    out.append("```")
    for iid, n in top_shared:
        # find a representative row
        rep = None
        for stream_rows in bag["stream"]:
            for r in stream_rows:
                if r.get("item_id") == iid:
                    rep = r
                    break
            if rep:
                break
        body = (rep.get("body_snippet") or "")[:90].replace("\n", " ") if rep else ""
        title = (rep.get("title") or "") if rep else ""
        src = rep.get("source_id") if rep else ""
        out.append(f"  in {n}/50 streams  | {src}  | {title or body}")
    out.append("```")
    # Histogram of "in how many streams does this item appear"
    histo = Counter(item_to_streams.values())
    out.append("\n  histogram: # of streams an item appears in -> # of items")
    for k in sorted(histo):
        out.append(f"    in {k:>2} streams  : {histo[k]}")

    # --------- Stage C: triage_pass ---------
    out.append("\n\n## Stage C — passed triage (`triage_relevant=True`)")
    triage_family = Counter()
    triage_source = Counter()
    per_p_triage_unique_sources = []
    per_p_triage_count = []
    for stream_rows, eng_rows in zip(bag["stream"], bag["engagement"]):
        joined = join_stream_engagement(stream_rows, eng_rows)
        passed = filter_triage_pass(joined)
        triage_family.update(family_counter(passed))
        triage_source.update(source_counter(passed))
        per_p_triage_unique_sources.append(len(source_counter(passed)))
        per_p_triage_count.append(len(passed))
    total_t = sum(triage_family.values())
    out.append(f"\n  total triage_pass items = {total_t}")
    out.append(
        f"  per-persona triage_pass count: "
        f"min {min(per_p_triage_count)}  "
        f"med {int(median(per_p_triage_count))}  "
        f"mean {mean(per_p_triage_count):.1f}  "
        f"max {max(per_p_triage_count)}"
    )
    out.append("\n### C.1 family share of triage-pass items")
    out.append("```")
    out.append(fmt_dist(triage_family, max(1, total_t), top_n=30))
    out.append("```")
    out.append("\n### C.2 top 30 sources at triage-pass")
    out.append("```")
    out.append(fmt_dist(triage_source, max(1, total_t), top_n=30))
    out.append("```")

    # --------- Stage D: engaged ---------
    out.append("\n\n## Stage D — engaged (upvote / repost / save / reply)")
    eng_family = Counter()
    eng_source = Counter()
    per_p_eng_count = []
    for stream_rows, eng_rows in zip(bag["stream"], bag["engagement"]):
        joined = join_stream_engagement(stream_rows, eng_rows)
        engaged = filter_engaged(joined)
        eng_family.update(family_counter(engaged))
        eng_source.update(source_counter(engaged))
        per_p_eng_count.append(len(engaged))
    total_e = sum(eng_family.values())
    out.append(f"\n  total engaged items = {total_e}")
    out.append(
        f"  per-persona engaged count: "
        f"min {min(per_p_eng_count)}  "
        f"med {int(median(per_p_eng_count))}  "
        f"mean {mean(per_p_eng_count):.1f}  "
        f"max {max(per_p_eng_count)}"
    )
    out.append("\n### D.1 family share of engaged items")
    out.append("```")
    out.append(fmt_dist(eng_family, max(1, total_e), top_n=30))
    out.append("```")
    out.append("\n### D.2 top 30 sources at engagement")
    out.append("```")
    out.append(fmt_dist(eng_source, max(1, total_e), top_n=30))
    out.append("```")

    # --------- Stage E: drafts ---------
    out.append("\n\n## Stage E — produced a post or quote draft")
    draft_family = Counter()
    draft_source = Counter()
    per_p_draft_count = []
    for stream_rows, eng_rows in zip(bag["stream"], bag["engagement"]):
        joined = join_stream_engagement(stream_rows, eng_rows)
        drafts = filter_drafts(joined)
        draft_family.update(family_counter(drafts))
        draft_source.update(source_counter(drafts))
        per_p_draft_count.append(len(drafts))
    total_d = sum(draft_family.values())
    out.append(f"\n  total drafts = {total_d}")
    out.append(
        f"  per-persona draft count: "
        f"min {min(per_p_draft_count)}  "
        f"med {int(median(per_p_draft_count))}  "
        f"mean {mean(per_p_draft_count):.1f}  "
        f"max {max(per_p_draft_count)}"
    )
    out.append("\n### E.1 family share of drafted items")
    out.append("```")
    out.append(fmt_dist(draft_family, max(1, total_d), top_n=30))
    out.append("```")
    out.append("\n### E.2 sources that produced drafts")
    out.append("```")
    out.append(fmt_dist(draft_source, max(1, total_d), top_n=30))
    out.append("```")

    # --------- Stage funnel summary ---------
    out.append("\n\n## Funnel summary by family")
    fams = sorted(
        set(all_stream_family.keys())
        | set(triage_family.keys())
        | set(eng_family.keys())
        | set(draft_family.keys())
    )
    out.append("```")
    out.append(
        f"  {'family':18}  {'sub_w%':>7}  {'stream%':>7}  {'triage%':>7}  {'engaged%':>8}  {'drafts%':>7}"
    )
    for f in fams:
        sub_pct = 100 * all_dist_family.get(f, 0) / total_w if total_w else 0
        st_pct = 100 * all_stream_family.get(f, 0) / total_stream if total_stream else 0
        tr_pct = 100 * triage_family.get(f, 0) / total_t if total_t else 0
        en_pct = 100 * eng_family.get(f, 0) / total_e if total_e else 0
        dr_pct = 100 * draft_family.get(f, 0) / total_d if total_d else 0
        out.append(
            f"  {f:18}  {sub_pct:>6.1f}%  {st_pct:>6.1f}%  {tr_pct:>6.1f}%  {en_pct:>7.1f}%  {dr_pct:>6.1f}%"
        )
    out.append("```")

    # --------- Outsized stream-share offenders ---------
    out.append("\n\n## Sources that dominate streams disproportionately to subscription weight")
    rows = []
    for sid, n in all_stream_source.items():
        sub_w = all_dist_source.get(sid, 0.0)
        st_pct = 100 * n / total_stream if total_stream else 0
        sub_pct = 100 * sub_w / total_w if total_w else 0
        rows.append((sid, n, st_pct, sub_pct, st_pct - sub_pct))
    rows.sort(key=lambda x: x[4], reverse=True)
    out.append("```")
    out.append(
        f"  {'source':55}  {'stream#':>7}  {'stream%':>7}  {'sub%':>6}  {'delta%':>7}"
    )
    for sid, n, sp, subp, d in rows[:25]:
        out.append(f"  {sid[:55]:55}  {n:>7}  {sp:>6.1f}%  {subp:>5.1f}%  {d:>+7.2f}")
    out.append("```")

    out.append(
        "\n(positive delta = source surfaces in stream more than its weighted "
        "subscription share would predict — usually because of similarity "
        "retrieval pulling it in for many personas)"
    )

    return "\n".join(out)


if __name__ == "__main__":
    report = build_report()
    OUT.write_text(report)
    print(report)
    print(f"\n\n[wrote {OUT}]")
