"""Eval harness for fine-tuned candidate models against the training-data gold.

Given a training JSONL (extracted by extract_training_data.py) and a model
config, runs the model on each input and computes agreement against the gold
output.

For structured-output call sites (voice_check, phase_b_triage,
phase_b_engagement) we parse the JSON and check field-level agreement.

For Phase A friction we report PASS/DRAFT decision accuracy only; the draft
text itself requires human review (not automatable per the
'don't-delegate-qualitative-judgment-to-LLMs' rule).

Usage:
    # Eval a Sonnet baseline (re-runs every input through Sonnet for cost
    # calibration — useful sanity check that the harness works).
    python -m scripts.eval_classifier \
        --in data/training/voice_check.jsonl \
        --model claude-haiku-4-5-20251001 --n 50

    # Eval a fine-tuned Together model
    python -m scripts.eval_classifier \
        --in data/training/voice_check.jsonl \
        --model together/<your_finetune> --n 200

Output: terminal summary + data/eval/<call_site>__<model>.report.md with
disagreement examples for manual review.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _anthropic_call(messages: list[dict], model: str, max_tokens: int = 400) -> str:
    """Run an Anthropic completion against the messages list (system+user).
    Routes through world_context.anthropic_client for backend selection."""
    from world_context.anthropic_client import get_client, resolve_model
    client = get_client()
    # Split system messages
    system_parts = []
    user_parts = []
    for m in messages:
        if m["role"] == "system":
            system_parts.append(m["content"])
        else:
            user_parts.append(m["content"])
    system_text = "\n\n".join(system_parts) if system_parts else None
    user_text = "\n\n".join(user_parts)
    kwargs = {
        "model": resolve_model(model), "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": user_text}],
    }
    if system_text:
        kwargs["system"] = system_text
    resp = client.messages.create(**kwargs)
    return resp.content[0].text if resp.content else ""


def _openai_compatible_call(messages: list[dict], model: str, base_url: str,
                              api_key: str, max_tokens: int = 400) -> str:
    """OpenAI-format completion — used for DeepSeek, Together, Fireworks, etc."""
    from openai import OpenAI
    client = OpenAI(api_key=api_key, base_url=base_url)
    resp = client.chat.completions.create(
        model=model, max_tokens=max_tokens, messages=messages,
    )
    return resp.choices[0].message.content or ""


def call_model(messages: list[dict], model: str, max_tokens: int = 400) -> str:
    """Route by model-name prefix. Returns the raw response text."""
    if model.startswith("claude"):
        return _anthropic_call(messages, model, max_tokens)
    if model.startswith("deepseek"):
        from world_context import config as _cfg
        _cfg.load_env()
        cfg = _cfg.settings()
        return _openai_compatible_call(
            messages, model, "https://api.deepseek.com/v1",
            cfg.deepseek_api_key, max_tokens,
        )
    if model.startswith("together/"):
        # Together AI — model name format "together/meta-llama/Llama-3.1-8B-Instruct"
        actual = model[len("together/"):]
        return _openai_compatible_call(
            messages, actual, "https://api.together.xyz/v1",
            os.environ.get("TOGETHER_API_KEY", ""), max_tokens,
        )
    if model.startswith("fireworks/"):
        actual = model[len("fireworks/"):]
        return _openai_compatible_call(
            messages, actual, "https://api.fireworks.ai/inference/v1",
            os.environ.get("FIREWORKS_API_KEY", ""), max_tokens,
        )
    if model.startswith("gpt") or model.startswith("o1") or model.startswith("o3"):
        from world_context import config as _cfg
        _cfg.load_env()
        cfg = _cfg.settings()
        return _openai_compatible_call(
            messages, model, "https://api.openai.com/v1",
            cfg.openai_api_key, max_tokens,
        )
    raise ValueError(f"Unknown model prefix: {model}")


# ─── Per-call-site comparators ────────────────────────────────────────────────

def _safe_json(text: str) -> dict | None:
    import re
    m = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def compare_voice_check(gold: dict, pred_text: str) -> dict:
    """Compare voice_check verdicts. Both should be {match|off}."""
    pred = _safe_json(pred_text) or {}
    gv = (gold or {}).get("verdict")
    pv = pred.get("verdict")
    return {
        "agreement": gv == pv,
        "gold": gv, "pred": pv,
    }


def compare_phase_b_triage(gold: dict, pred_text: str) -> dict:
    pred = _safe_json(pred_text) or {}
    gv = bool((gold or {}).get("relevant"))
    pv = bool(pred.get("relevant"))
    return {"agreement": gv == pv, "gold": gv, "pred": pv}


def compare_phase_b_engagement(gold: dict, pred_text: str) -> dict:
    pred = _safe_json(pred_text) or {}
    fields = ("upvote", "repost", "save")
    matches = {f: bool((gold or {}).get(f)) == bool(pred.get(f)) for f in fields}
    return {
        "agreement": all(matches.values()),
        "per_field": matches,
        "gold": {f: bool((gold or {}).get(f)) for f in fields},
        "pred": {f: bool(pred.get(f)) for f in fields},
    }


def compare_phase_a_friction(gold: str, pred_text: str) -> dict:
    """Phase A friction: gold + pred are 'PASS\\n<rest>' or 'DRAFT\\n<rest>'.
    Compare only the decision word (text is for human review)."""
    gd = (gold or "").strip().split("\n", 1)[0].upper()
    pd = (pred_text or "").strip().split("\n", 1)[0].upper()
    return {"agreement": gd == pd, "gold": gd, "pred": pd}


COMPARATORS = {
    "voice_check":          compare_voice_check,
    "phase_b_triage":       compare_phase_b_triage,
    "phase_b_engagement":   compare_phase_b_engagement,
    "phase_a_friction":     compare_phase_a_friction,
}


# ─── Main eval loop ──────────────────────────────────────────────────────────

def eval_jsonl(in_path: Path, model: str, *, n: int = 0,
                max_tokens: int = 400) -> dict:
    rows = [json.loads(l) for l in in_path.read_text().splitlines() if l.strip()]
    if n > 0:
        rows = rows[:n]
    if not rows:
        return {"n": 0, "agreement_rate": 0.0, "disagreements": []}
    call_site = rows[0].get("call_site")
    comparator = COMPARATORS.get(call_site)
    if not comparator:
        raise ValueError(f"No comparator for call_site={call_site!r}")

    agree = 0
    disagreements = []
    all_preds = []  # every row's gold/pred for binary metrics
    errs = 0
    t0 = time.time()
    for i, r in enumerate(rows):
        messages = r["messages"]
        try:
            pred = call_model(messages, model, max_tokens=max_tokens)
        except Exception as e:
            errs += 1
            disagreements.append({
                "i": i, "persona_id": r.get("persona_id"),
                "item_id": r.get("item_id"),
                "error": f"{type(e).__name__}: {e!r}",
            })
            all_preds.append({"i": i, "gold": None, "pred": None, "error": str(e)})
            continue
        # Parse gold
        if call_site == "phase_a_friction":
            gold = r["output"]
        else:
            try:
                gold = json.loads(r["output"])
            except Exception:
                gold = {}
        cmp_result = comparator(gold, pred)
        all_preds.append({
            "i": i, "persona_id": r.get("persona_id"),
            "item_id": r.get("item_id"),
            "gold": cmp_result.get("gold"),
            "pred": cmp_result.get("pred"),
        })
        if cmp_result["agreement"]:
            agree += 1
        else:
            disagreements.append({
                "i": i,
                "persona_id": r.get("persona_id"),
                "item_id": r.get("item_id"),
                **cmp_result,
                "pred_raw": pred[:400],
            })
        if (i + 1) % 25 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            print(f"  [{i+1}/{len(rows)}] agreement so far: "
                  f"{agree/(i+1)*100:.1f}%  ({rate:.1f}/s)")
    elapsed = time.time() - t0

    def _binary_metrics(get_g, get_p):
        tp = sum(1 for p in all_preds if get_g(p) is True and get_p(p) is True)
        fp = sum(1 for p in all_preds if get_g(p) is False and get_p(p) is True)
        fn = sum(1 for p in all_preds if get_g(p) is True and get_p(p) is False)
        tn = sum(1 for p in all_preds if get_g(p) is False and get_p(p) is False)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "precision": prec, "recall": rec, "f1": f1,
                "gold_pos": tp + fn, "pred_pos": tp + fp}

    # Binary P/R/F1 — meaningful for boolean-gold call sites.
    binary = None
    if call_site == "phase_b_triage":
        binary = _binary_metrics(lambda p: p.get("gold"), lambda p: p.get("pred"))
    elif call_site == "voice_check":
        # Positive = 'off' (the alert class — rejecting a draft). This is the
        # 10% minority class; treating it as positive makes P/R meaningful
        # ("of drafts flagged off, how many were truly off").
        binary = _binary_metrics(
            lambda p: p.get("gold") == "off" if p.get("gold") is not None else None,
            lambda p: p.get("pred") == "off" if p.get("pred") is not None else None,
        )
    elif call_site == "phase_b_engagement":
        # Per-field binary (upvote / repost / save). Skip repost — always 0.
        per_field = {}
        for field in ("upvote", "save"):
            per_field[field] = _binary_metrics(
                lambda p, f=field: (p.get("gold") or {}).get(f) if isinstance(p.get("gold"), dict) else None,
                lambda p, f=field: (p.get("pred") or {}).get(f) if isinstance(p.get("pred"), dict) else None,
            )
        binary = {"per_field": per_field}
    return {
        "n": len(rows), "agreement": agree, "agreement_rate": agree / len(rows),
        "errors": errs, "elapsed_s": round(elapsed, 1),
        "disagreements": disagreements,
        "all_preds": all_preds,
        "binary": binary,
        "call_site": call_site, "model": model,
    }


def write_report(result: dict, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# Eval report: {result['call_site']} vs {result['model']}",
        "",
        f"- n: {result['n']}",
        f"- agreement_rate: **{result['agreement_rate']*100:.1f}%** ({result['agreement']}/{result['n']})",
        f"- errors: {result['errors']}",
        f"- wall: {result['elapsed_s']}s",
    ]
    binary = result.get("binary")
    if binary:
        lines += ["", "## Binary metrics", ""]
        if "per_field" in binary:
            for field, m in binary["per_field"].items():
                lines += [
                    f"### {field}",
                    f"- F1: **{m['f1']:.3f}**  P={m['precision']:.3f}  R={m['recall']:.3f}",
                    f"- gold_pos={m['gold_pos']}/{result['n']}  pred_pos={m['pred_pos']}",
                    f"- TP={m['tp']} FP={m['fp']} FN={m['fn']} TN={m['tn']}",
                    "",
                ]
        else:
            lines += [
                f"- F1: **{binary['f1']:.3f}**",
                f"- precision: {binary['precision']:.3f}",
                f"- recall:    {binary['recall']:.3f}",
                f"- gold positives: {binary['gold_pos']}/{result['n']}",
                f"- pred positives: {binary['pred_pos']}/{result['n']}",
                f"- confusion: TP={binary['tp']} FP={binary['fp']} "
                f"FN={binary['fn']} TN={binary['tn']}",
            ]
    lines += ["", "## Disagreements (first 30)", ""]
    for d in result["disagreements"][:30]:
        lines.append(f"- persona={d.get('persona_id')} item={d.get('item_id')}")
        if "error" in d:
            lines.append(f"  - ERROR: {d['error']}")
        else:
            lines.append(f"  - gold: `{d.get('gold')}`")
            lines.append(f"  - pred: `{d.get('pred')}`")
            if d.get('per_field'):
                lines.append(f"  - per_field: `{d['per_field']}`")
            if d.get("pred_raw"):
                lines.append(f"  - raw: `{d['pred_raw'][:200]}`")
    out_path.write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", type=Path, required=True,
                    help="Path to training JSONL (extracted via extract_training_data.py)")
    ap.add_argument("--model", required=True,
                    help="Model spec: claude-* / deepseek-* / together/<full> / fireworks/<full> / gpt-* / o1-*")
    ap.add_argument("--n", type=int, default=0,
                    help="Eval first N rows (0 = all). Useful for cheap dry-runs.")
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--out", type=Path, default=None,
                    help="Report path. Default: data/eval/<call_site>__<model>.md")
    args = ap.parse_args()

    print(f"Eval: in={args.inp}  model={args.model}  n={args.n or 'all'}")
    result = eval_jsonl(args.inp, args.model, n=args.n, max_tokens=args.max_tokens)
    print()
    print(f"=== RESULT ===")
    print(f"  call_site: {result['call_site']}")
    print(f"  n: {result['n']}")
    print(f"  agreement_rate: {result['agreement_rate']*100:.1f}%")
    print(f"  errors: {result['errors']}")
    print(f"  wall: {result['elapsed_s']}s")
    if result.get("binary"):
        b = result["binary"]
        if "per_field" in b:
            for field, m in b["per_field"].items():
                print(f"  [{field}] F1={m['f1']:.3f}  P={m['precision']:.3f}  "
                      f"R={m['recall']:.3f}  TP={m['tp']} FP={m['fp']} "
                      f"FN={m['fn']} TN={m['tn']}  gold_pos={m['gold_pos']} "
                      f"pred_pos={m['pred_pos']}")
        else:
            print(f"  F1={b['f1']:.3f}  P={b['precision']:.3f}  R={b['recall']:.3f}")
            print(f"  TP={b['tp']} FP={b['fp']} FN={b['fn']} TN={b['tn']}  "
                  f"gold_pos={b['gold_pos']} pred_pos={b['pred_pos']}")
    if args.out:
        out_path = args.out
    else:
        safe_model = args.model.replace("/", "_").replace(":", "_")
        out_path = Path(f"data/eval/{result['call_site']}__{safe_model}.md")
    write_report(result, out_path)
    # Also save full per-row predictions JSONL alongside the report.
    preds_path = out_path.with_suffix(".preds.jsonl")
    with preds_path.open("w") as f:
        for p in result.get("all_preds", []):
            f.write(json.dumps(p) + "\n")
    print(f"  report: {out_path}")
    print(f"  preds:  {preds_path}")


if __name__ == "__main__":
    main()
