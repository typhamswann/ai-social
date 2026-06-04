"""Stage-0 calibration: derive reply-chain distributions from real Twitter trees.

Reads `data/eval/twitter_reply_trees_*.jsonl` and computes:
  - depth distribution P(depth = k) across conversations
  - length-by-depth (mean / median / p25 / p75 char counts)
  - branching factor B(depth) = P(reply has a child)
  - latency-by-depth (median seconds between parent and child)
  - OP self-reply rate
  - in-conversation re-engagement (per-author replies in same conversation)
  - depth reached by non-OP authors (reply_chain_persistence)
  - submode-by-depth via Opus classification on a sample

Writes calibration to `data/analysis/reply_chain_calibration.json` and a
markdown summary to `data/analysis/reply_chain_calibration.md`.

The calibration JSON is the source of truth for depth multipliers in
`reply_router.pick_submode` and for population priors in
`engagement_fingerprint`. Re-run when new reply-tree data arrives.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = PROJECT_ROOT / "data/eval/twitter_reply_trees_2026-04-30.jsonl"
OUT_DIR = PROJECT_ROOT / "data/analysis"
OUT_JSON = OUT_DIR / "reply_chain_calibration.json"
OUT_MD = OUT_DIR / "reply_chain_calibration.md"


# ── Parse & build tree ────────────────────────────────────────────────────────

@dataclass
class Reply:
    tid: str
    parent_tid: str | None       # the IMMEDIATE parent (inReplyToId)
    conversation_id: str
    author_id: str
    author_handle: str
    text: str
    created_at: str              # ISO from "Thu Apr 30 19:08:00 +0000 2026"
    is_reply: bool
    # Computed:
    depth: int = -1              # 0 = conversation root; 1 = direct reply to root; etc.
    parent_in_data: bool = False
    n_children: int = 0


def _parse_created_at(s: str) -> datetime | None:
    if not s:
        return None
    try:
        return datetime.strptime(s, "%a %b %d %H:%M:%S %z %Y")
    except Exception:
        return None


def load_replies(path: Path) -> list[Reply]:
    rows: list[Reply] = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            author = r.get("author") or {}
            rows.append(Reply(
                tid=r.get("id") or "",
                parent_tid=r.get("inReplyToId") or None,
                conversation_id=r.get("conversationId") or r.get("id") or "",
                author_id=author.get("id") or "",
                author_handle=author.get("userName") or author.get("screen_name") or "",
                text=r.get("text") or "",
                created_at=r.get("createdAt") or "",
                is_reply=bool(r.get("isReply")),
            ))
    return rows


def compute_depths(rows: list[Reply]) -> None:
    """Walk parent chains within each conversation to compute depth.

    Depth = 0 for the conversation root (the original post). Depth = 1 for a
    direct reply to the root. We discover depth via repeated parent lookups
    within the same conversation. Replies whose parent isn't in our data get
    `depth = -1` (will be excluded from depth-binned stats) but we still
    flag `parent_in_data = False` so the rate is auditable.
    """
    by_id: dict[str, Reply] = {r.tid: r for r in rows}
    # First pass: identify roots and direct mappings
    for r in rows:
        if not r.is_reply or r.parent_tid is None:
            # Conversation root
            if r.tid == r.conversation_id:
                r.depth = 0
            continue
        r.parent_in_data = r.parent_tid in by_id

    # Iteratively walk chains until depths stabilize
    changed = True
    iters = 0
    while changed and iters < 20:
        changed = False
        iters += 1
        for r in rows:
            if r.depth != -1:
                continue
            if r.parent_tid and r.parent_tid in by_id:
                p = by_id[r.parent_tid]
                if p.depth != -1:
                    r.depth = p.depth + 1
                    changed = True
            elif r.parent_tid == r.conversation_id:
                # Parent is the conversation root but root isn't in our data
                # (it's the OP post which we didn't capture). Treat as depth 1.
                r.depth = 1
                changed = True

    # Children count
    for r in rows:
        if r.parent_tid and r.parent_tid in by_id:
            by_id[r.parent_tid].n_children += 1


# ── Stats ─────────────────────────────────────────────────────────────────────

def _q(xs: list[float], q: float) -> float:
    if not xs:
        return 0.0
    xs = sorted(xs)
    k = int(q * (len(xs) - 1))
    return xs[k]


def percentiles(xs: list[float]) -> dict:
    if not xs:
        return {"n": 0, "mean": 0, "median": 0, "p25": 0, "p75": 0, "p90": 0, "max": 0}
    return {
        "n": len(xs),
        "mean": round(statistics.fmean(xs), 1),
        "median": round(statistics.median(xs), 1),
        "p25": round(_q(xs, 0.25), 1),
        "p75": round(_q(xs, 0.75), 1),
        "p90": round(_q(xs, 0.90), 1),
        "max": round(max(xs), 1),
    }


def depth_distribution(rows: list[Reply]) -> dict:
    """P(depth = k | reply has valid depth)."""
    bins = Counter(r.depth for r in rows if r.depth >= 1)
    total = sum(bins.values())
    return {
        "total_with_depth": total,
        "share": {str(d): round(n / total, 4) for d, n in sorted(bins.items())},
        "count": {str(d): n for d, n in sorted(bins.items())},
    }


def length_by_depth(rows: list[Reply]) -> dict:
    """Char-length stats bucketed by depth."""
    by = defaultdict(list)
    for r in rows:
        if r.depth >= 1:
            by[r.depth].append(len(r.text))
    out = {}
    for d in sorted(by):
        out[str(d)] = percentiles(by[d])
    return out


def branching_factor(rows: list[Reply]) -> dict:
    """P(reply at depth k has at least one child reply in this corpus).

    Note: this is a LOWER bound (we cap at 201 replies per conversation,
    so deep branches may be truncated). Useful as a relative shape.
    """
    by = defaultdict(list)  # depth -> list of (has_child)
    for r in rows:
        if r.depth < 1:
            continue
        by[r.depth].append(1 if r.n_children > 0 else 0)
    out = {}
    for d in sorted(by):
        n = len(by[d])
        n_with = sum(by[d])
        out[str(d)] = {
            "n": n,
            "p_has_child": round(n_with / n, 4) if n else 0,
            "mean_children": round(sum(r.n_children for r in rows if r.depth == d) / n, 2) if n else 0,
        }
    return out


def latency_by_depth(rows: list[Reply]) -> dict:
    """Median seconds between parent's createdAt and child's createdAt."""
    by_id = {r.tid: r for r in rows}
    by = defaultdict(list)
    for r in rows:
        if r.depth < 1:
            continue
        if not r.parent_tid or r.parent_tid not in by_id:
            continue
        p = by_id[r.parent_tid]
        rt = _parse_created_at(r.created_at)
        pt = _parse_created_at(p.created_at)
        if not (rt and pt):
            continue
        dt = (rt - pt).total_seconds()
        if dt < 0:
            # Some timestamps go backwards (out-of-order ingest) — skip
            continue
        by[r.depth].append(dt)
    out = {}
    for d in sorted(by):
        xs_min = [x / 60 for x in by[d]]
        out[str(d)] = {
            "n": len(by[d]),
            "median_min": round(_q(xs_min, 0.5), 1),
            "p25_min": round(_q(xs_min, 0.25), 1),
            "p75_min": round(_q(xs_min, 0.75), 1),
            "p90_min": round(_q(xs_min, 0.9), 1),
        }
    return out


def op_self_reply_rate(rows: list[Reply]) -> dict:
    """Fraction of replies whose author == conversation root author."""
    # Find root author per conversation
    root_author = {}
    for r in rows:
        if r.depth == 0:
            root_author[r.conversation_id] = r.author_id
    n_total = 0
    n_self = 0
    per_conv = {}
    for r in rows:
        if r.depth < 1:
            continue
        cid = r.conversation_id
        root_a = root_author.get(cid)
        if root_a is None:
            continue
        n_total += 1
        is_self = (r.author_id == root_a)
        if is_self:
            n_self += 1
        per_conv.setdefault(cid, [0, 0])
        per_conv[cid][0] += 1
        if is_self:
            per_conv[cid][1] += 1
    return {
        "n_replies_in_known_root_conversations": n_total,
        "n_op_self_replies": n_self,
        "rate": round(n_self / n_total, 4) if n_total else 0,
        "per_conversation": {
            cid: {"n": v[0], "self_replies": v[1], "rate": round(v[1] / v[0], 4) if v[0] else 0}
            for cid, v in per_conv.items()
        },
    }


def reply_chain_persistence(rows: list[Reply]) -> dict:
    """For each non-OP author who replied in a conversation, what's the max
    depth they reached and how many replies did they make?
    """
    # author -> conversation -> list of (depth, tid)
    by_author_conv: dict[tuple[str, str], list[int]] = defaultdict(list)
    root_author = {r.conversation_id: r.author_id for r in rows if r.depth == 0}
    for r in rows:
        if r.depth < 1:
            continue
        if r.author_id == root_author.get(r.conversation_id):
            continue
        key = (r.author_id, r.conversation_id)
        by_author_conv[key].append(r.depth)
    max_depths = [max(ds) for ds in by_author_conv.values()]
    reply_counts = [len(ds) for ds in by_author_conv.values()]
    return {
        "n_unique_author_conversation_pairs": len(by_author_conv),
        "max_depth_per_author": percentiles([float(x) for x in max_depths]),
        "replies_per_author_in_one_conv": percentiles([float(x) for x in reply_counts]),
        "share_who_reply_only_once": round(
            sum(1 for c in reply_counts if c == 1) / len(reply_counts), 4
        ) if reply_counts else 0,
    }


# ── Opus submode classification ───────────────────────────────────────────────

CLASSIFY_PROMPT = """\
You are classifying real Twitter replies into one of 8 submodes that an AI
persona-modeling system uses to generate replies. Each reply was made in a
real conversation thread. Classify based on shape, length, and intent.

SUBMODES:
  emoji_quip       — pure emoji or 1-5 word agreement ("🔥", "exactly", "💯",
                     "called it", "this rules"). Tribe-flag, no analysis.
  joke_piggyback   — one-line riff/joke TO the OP ("imagine being THIS guy",
                     "aged like milk", "@sama Pick me 5.5"). Humor register.
  product_question — genuine question to the OP about a feature, comparison,
                     product detail. Ends in "?".
  terse_correction — civil counter-fact with brief context, pushes back on a
                     specific claim. In-tribe disagreement register.
  short_take       — 30-120c. ONE clause of opinion/observation naming ONE
                     specific thing from parent. Modal real-Twitter shape.
  medium_take      — 120-220c. ONE concrete intellectual point, conversational,
                     epistemic or stance-grounded.
  substantive      — multi-clause reply with sharp specific addition. Rare,
                     usually 220-400c with multiple sentences.
  life_texture     — short personal-texture reply ("as someone with a kid this
                     age, this is exhausting"). Embodied first-person flavor.
  other            — none of the above (spam, gibberish, off-topic, etc.)

Reply each on its own line with format:
<reply_id>\t<submode>

Replies to classify:
{replies_block}

Output the classification lines only, one per reply, no preamble.
"""


def classify_submodes(rows: list[Reply], sample_size: int = 80,
                      model: str = "claude-opus-4-1-20250805",
                      seed: int = 17) -> dict:
    """Opus-classify a balanced sample of replies into submodes, bucketed by
    depth. Uses a single multi-reply prompt to amortize tokens.

    Returns submode-by-depth distribution.
    """
    import random
    # Bucket by depth, sample proportionally
    by_depth = defaultdict(list)
    for r in rows:
        if r.depth >= 1 and r.text.strip():
            by_depth[r.depth].append(r)

    rng = random.Random(seed)
    chosen: list[Reply] = []
    for d, rs in sorted(by_depth.items()):
        # Want at least 20 per depth for depths 1..3, fewer for 4+
        target = 30 if d <= 2 else (20 if d <= 3 else 10)
        target = min(target, len(rs))
        chosen.extend(rng.sample(rs, target))
    chosen = chosen[:sample_size]

    # Build the classification prompt as ONE batch call
    lines = []
    for i, r in enumerate(chosen):
        body = (r.text or "").replace("\n", " ").strip()
        if len(body) > 220:
            body = body[:220] + "…"
        lines.append(f"[{i:03d}] (depth={r.depth}, {len(r.text)}c) {body}")
    prompt = CLASSIFY_PROMPT.format(replies_block="\n".join(lines))

    sys.path.insert(0, str(PROJECT_ROOT))
    from world_context.anthropic_client import get_client, resolve_model
    client = get_client()
    resp = client.messages.create(
        model=resolve_model(model), max_tokens=2000,
        messages=[{"role": "user", "content": prompt}],
    )
    text = resp.content[0].text if resp.content else ""

    # Parse "<id>\t<submode>"
    pairs: dict[int, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        # Accept either tab or whitespace
        parts = line.replace("[", " ").replace("]", " ").split()
        if not parts:
            continue
        try:
            i = int(parts[0])
        except ValueError:
            continue
        # Find the first submode-looking token
        for tok in parts[1:]:
            tok = tok.strip(".,;:()").lower()
            if tok in {"emoji_quip", "joke_piggyback", "product_question",
                       "terse_correction", "short_take", "medium_take",
                       "substantive", "life_texture", "other"}:
                pairs[i] = tok
                break

    # Aggregate by depth
    by_depth_sub = defaultdict(Counter)
    classified = []
    for i, sub in pairs.items():
        if i >= len(chosen):
            continue
        r = chosen[i]
        by_depth_sub[r.depth][sub] += 1
        classified.append({
            "idx": i, "depth": r.depth, "len": len(r.text),
            "submode": sub, "text": r.text[:240],
            "tid": r.tid, "handle": r.author_handle,
        })

    out_share = {}
    for d, c in sorted(by_depth_sub.items()):
        total = sum(c.values()) or 1
        out_share[str(d)] = {sub: round(n / total, 4) for sub, n in c.most_common()}

    return {
        "n_sampled": len(chosen),
        "n_classified": len(pairs),
        "share_by_depth": out_share,
        "classified_examples": classified,
        "model": model,
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def render_md(calib: dict) -> str:
    lines = ["# Reply-chain calibration\n",
             f"Source: `{calib['input_path']}`  ",
             f"Generated: `{calib['generated_at']}`  ",
             f"Total rows: {calib['total_rows']}  ",
             f"Reply rows: {calib['n_replies']}  ",
             f"Conversations: {calib['n_conversations']}  ",
             ""]
    lines.append("## Depth distribution\n")
    lines.append("| depth | count | share |")
    lines.append("|---:|---:|---:|")
    for d, s in calib["depth_distribution"]["share"].items():
        n = calib["depth_distribution"]["count"][d]
        lines.append(f"| {d} | {n} | {s:.2%} |")
    lines.append("")
    lines.append("## Length by depth (characters)\n")
    lines.append("| depth | n | mean | median | p25 | p75 | p90 | max |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for d, stats in calib["length_by_depth"].items():
        lines.append(f"| {d} | {stats['n']} | {stats['mean']} | {stats['median']} | "
                     f"{stats['p25']} | {stats['p75']} | {stats['p90']} | {stats['max']} |")
    lines.append("")
    lines.append("## Branching factor\n")
    lines.append("| depth | n | P(has child) | mean children |")
    lines.append("|---:|---:|---:|---:|")
    for d, b in calib["branching_factor"].items():
        lines.append(f"| {d} | {b['n']} | {b['p_has_child']:.2%} | {b['mean_children']} |")
    lines.append("")
    lines.append("## Latency by depth (minutes between parent and child)\n")
    lines.append("| depth | n | median | p25 | p75 | p90 |")
    lines.append("|---:|---:|---:|---:|---:|---:|")
    for d, t in calib["latency_by_depth"].items():
        lines.append(f"| {d} | {t['n']} | {t['median_min']} | {t['p25_min']} | "
                     f"{t['p75_min']} | {t['p90_min']} |")
    lines.append("")
    lines.append("## OP self-reply rate\n")
    o = calib["op_self_reply"]
    lines.append(f"- Overall: **{o['rate']:.2%}** "
                 f"({o['n_op_self_replies']}/{o['n_replies_in_known_root_conversations']} replies)")
    lines.append("- Per conversation:")
    for cid, pc in o["per_conversation"].items():
        lines.append(f"  - `{cid}`: {pc['rate']:.2%} ({pc['self_replies']}/{pc['n']})")
    lines.append("")
    lines.append("## Reply chain persistence (per non-OP author per conversation)\n")
    p = calib["reply_chain_persistence"]
    lines.append(f"- Unique (author, conversation) pairs: {p['n_unique_author_conversation_pairs']}")
    lines.append(f"- Max depth reached: median={p['max_depth_per_author']['median']}, "
                 f"p75={p['max_depth_per_author']['p75']}, p90={p['max_depth_per_author']['p90']}, "
                 f"max={p['max_depth_per_author']['max']}")
    lines.append(f"- Replies per author per conv: median={p['replies_per_author_in_one_conv']['median']}, "
                 f"p75={p['replies_per_author_in_one_conv']['p75']}, max={p['replies_per_author_in_one_conv']['max']}")
    lines.append(f"- Share who reply only once in a conversation: **{p['share_who_reply_only_once']:.2%}**")
    lines.append("")
    if "submode_by_depth" in calib:
        s = calib["submode_by_depth"]
        lines.append("## Submode distribution by depth (Opus-classified sample)\n")
        lines.append(f"Sampled: {s['n_sampled']}, classified: {s['n_classified']}\n")
        # Build a table
        all_subs = set()
        for d, dist in s["share_by_depth"].items():
            all_subs.update(dist.keys())
        all_subs = sorted(all_subs)
        header = "| depth | " + " | ".join(all_subs) + " |"
        sep = "|---:" + "|---:" * len(all_subs) + "|"
        lines.append(header)
        lines.append(sep)
        for d, dist in s["share_by_depth"].items():
            row = [d] + [f"{dist.get(sub, 0):.2%}" for sub in all_subs]
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
        lines.append("### Sample classifications (first 30)\n")
        for ex in s["classified_examples"][:30]:
            text = ex["text"].replace("\n", " ")[:160]
            lines.append(f"- **d{ex['depth']}** / {ex['len']}c / {ex['submode']}  ·  @{ex['handle']}: {text!r}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(DEFAULT_INPUT))
    ap.add_argument("--classify", action="store_true",
                    help="Run Opus submode classification on a sample (~$3)")
    ap.add_argument("--sample-size", type=int, default=80)
    args = ap.parse_args()

    in_path = Path(args.input)
    if not in_path.exists():
        print(f"input not found: {in_path}", file=sys.stderr)
        sys.exit(1)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = load_replies(in_path)
    compute_depths(rows)

    n_with_depth = sum(1 for r in rows if r.depth >= 0)
    n_orphan = sum(1 for r in rows if r.is_reply and r.depth < 0)
    print(f"loaded {len(rows)} rows, {n_with_depth} with depth, {n_orphan} orphans (parent not in data)")

    calib = {
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "input_path": str(in_path),
        "total_rows": len(rows),
        "n_replies": sum(1 for r in rows if r.is_reply),
        "n_conversations": len(set(r.conversation_id for r in rows)),
        "n_orphan_replies": n_orphan,
        "depth_distribution": depth_distribution(rows),
        "length_by_depth": length_by_depth(rows),
        "branching_factor": branching_factor(rows),
        "latency_by_depth": latency_by_depth(rows),
        "op_self_reply": op_self_reply_rate(rows),
        "reply_chain_persistence": reply_chain_persistence(rows),
    }

    if args.classify:
        print(f"classifying ~{args.sample_size} replies via Opus...")
        calib["submode_by_depth"] = classify_submodes(rows, sample_size=args.sample_size)

    OUT_JSON.write_text(json.dumps(calib, indent=2))
    OUT_MD.write_text(render_md(calib))
    print(f"wrote {OUT_JSON}")
    print(f"wrote {OUT_MD}")


if __name__ == "__main__":
    main()
