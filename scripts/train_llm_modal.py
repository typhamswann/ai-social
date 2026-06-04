"""LoRA-fine-tune a small open-source instruction-tuned LLM on the
phase_b_triage task and evaluate on a held-out val split inside the same
Modal H100 job.

Why: BERT-class encoders hit ~F1=0.32 on this task. We want a reference
point from a generative LLM (Qwen2.5-1.5B-Instruct, Apache 2.0, no HF
auth) to triangulate whether the ceiling is task-inherent or
classifier-architectural.

Strategy:
- LoRA (r=16, alpha=32) on q/k/v/o projections
- bf16 base, LoRA adapters trained in bf16
- Chat template + completion-only loss masking (label only on assistant
  reply, not on the user prompt)
- 3 epochs, lr=2e-4, batch_size=8 × grad_accum=2 (effective bs=16)
- After training: greedy-generate on val set, parse JSON, compute F1/P/R
  against the gold `relevant` boolean

Cost: ~$1-2 on H100 for one run, ~15-25 min wall.

Run:
    .venv/bin/modal run scripts/train_llm_modal.py \\
        --in-path data/training/multidate_v1/phase_b_triage.jsonl \\
        --base Qwen/Qwen2.5-1.5B-Instruct \\
        --out-tag triage_qwen15_lora \\
        --epochs 3

To swap models, change --base. Llama-3.2-1B-Instruct works if the Modal
secret `huggingface-token` is configured with HF access; Qwen2.5-1.5B
needs no auth.
"""
from __future__ import annotations

import modal

app = modal.App("ai-social-llm-train")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.5",
        "transformers>=4.45",
        "peft>=0.13",
        "trl>=0.11",
        "accelerate>=1.0",
        "datasets>=3.0",
        "scikit-learn",
        "numpy",
        "sentencepiece",
    )
)

MODELS_VOLUME = modal.Volume.from_name("ai-social-models", create_if_missing=True)


@app.function(
    gpu="H100",
    image=image,
    volumes={"/models": MODELS_VOLUME},
    timeout=3600,
)
def train_and_eval(
    training_jsonl_bytes: bytes,
    base: str,
    out_tag: str,
    epochs: int = 3,
    lr: float = 2e-4,
    batch_size: int = 8,
    grad_accum: int = 2,
    lora_r: int = 16,
    lora_alpha: int = 32,
    max_seq_len: int = 1024,
    val_frac: float = 0.15,
    seed: int = 42,
    eval_max_new_tokens: int = 64,
    eval_n: int = 0,
    oversample_positive: int = 1,
    completion_only_loss: bool = True,
) -> dict:
    import json
    import os
    import random
    import re
    import sys
    import time
    from collections import Counter
    from pathlib import Path

    def _log(msg):
        print(msg, flush=True)
        sys.stdout.flush()

    import numpy as np
    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, get_peft_model
    from sklearn.metrics import (confusion_matrix, precision_recall_fscore_support)
    from transformers import (AutoModelForCausalLM, AutoTokenizer,
                               TrainingArguments)
    from trl import SFTTrainer, DataCollatorForCompletionOnlyLM

    rng = random.Random(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = "cuda"

    work_dir = Path("/tmp/work"); work_dir.mkdir(parents=True, exist_ok=True)
    in_path = work_dir / "train.jsonl"
    in_path.write_bytes(training_jsonl_bytes)

    out_path = Path(f"/models/{out_tag}")
    out_path.mkdir(parents=True, exist_ok=True)

    # ── Load data ──────────────────────────────────────────────────────────────
    rows = [json.loads(l) for l in in_path.read_text().splitlines() if l.strip()]
    _log(f"rows: {len(rows)}")

    def _gold_label(r) -> int:
        try:
            return 1 if json.loads(r["output"]).get("relevant") else 0
        except Exception:
            return -1

    examples = []
    for r in rows:
        lbl = _gold_label(r)
        if lbl < 0:
            continue
        examples.append({
            "user": r["messages"][0]["content"],
            "assistant": r["output"].strip(),
            "label": lbl,
            "persona_id": r.get("persona_id"),
            "item_id": r.get("item_id"),
        })
    bal = Counter(e["label"] for e in examples)
    _log(f"class balance: {dict(bal)}")

    rng.shuffle(examples)
    by_lbl: dict[int, list] = {}
    for e in examples:
        by_lbl.setdefault(e["label"], []).append(e)
    train, val = [], []
    for lbl, items in by_lbl.items():
        n_val = int(len(items) * val_frac)
        val.extend(items[:n_val])
        train.extend(items[n_val:])
    rng.shuffle(train); rng.shuffle(val)
    _log(f"train (pre-oversample): {len(train)}  val: {len(val)}  "
         f"(val_pos: {sum(1 for e in val if e['label']==1)})")

    if oversample_positive > 1:
        positives = [e for e in train if e["label"] == 1]
        for _ in range(oversample_positive - 1):
            train.extend(positives)
        rng.shuffle(train)
        n_pos_train = sum(1 for e in train if e["label"] == 1)
        _log(f"train (post-oversample x{oversample_positive}): {len(train)}  "
             f"positives={n_pos_train}")

    # ── Tokenizer + chat template ──────────────────────────────────────────────
    tokenizer = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def _format_chat(e):
        msgs = [
            {"role": "user", "content": e["user"]},
            {"role": "assistant", "content": e["assistant"]},
        ]
        return tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=False,
        )

    train_texts = [_format_chat(e) for e in train]
    _log(f"sample formatted prompt (first 400 chars):\n{train_texts[0][:400]}\n…")
    train_ds = Dataset.from_dict({"text": train_texts})

    # ── Model + LoRA ───────────────────────────────────────────────────────────
    _log(f"loading base model: {base}")
    model = AutoModelForCausalLM.from_pretrained(
        base, torch_dtype=torch.bfloat16, device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = False

    lora_cfg = LoraConfig(
        r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.05, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM",
    )

    # ── Training ───────────────────────────────────────────────────────────────
    args = TrainingArguments(
        output_dir=str(out_path / "_trainer"),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        bf16=True,
        logging_steps=25,
        save_strategy="no",
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        report_to=[],
        gradient_checkpointing=True,
        optim="adamw_torch",
        seed=seed,
        remove_unused_columns=False,
    )

    data_collator = None
    if completion_only_loss:
        # Mask loss to assistant-only tokens. Qwen chat template uses
        # `<|im_start|>assistant\n` as the assistant turn opener; the
        # collator finds this pattern in each tokenized row and ignores
        # everything before it for loss.
        response_template = "<|im_start|>assistant\n"
        data_collator = DataCollatorForCompletionOnlyLM(
            response_template=response_template, tokenizer=tokenizer,
        )
        _log(f"completion-only loss enabled "
             f"(response_template={response_template!r})")

    trainer = SFTTrainer(
        model=model,
        train_dataset=train_ds,
        args=args,
        peft_config=lora_cfg,
        processing_class=tokenizer,
        data_collator=data_collator,
    )

    _log("starting training…")
    t0 = time.time()
    trainer.train()
    train_secs = time.time() - t0
    _log(f"training complete in {train_secs:.0f}s")

    # Save LoRA adapter
    trainer.model.save_pretrained(out_path / "adapter")
    tokenizer.save_pretrained(out_path / "adapter")
    _log(f"adapter saved to {out_path}/adapter/")

    # ── Eval ──────────────────────────────────────────────────────────────────
    _log("preparing eval…")
    # Re-load model for generation (turn cache back on)
    model = trainer.model
    model.eval()
    model.config.use_cache = True

    eval_examples = val if eval_n <= 0 else val[:eval_n]
    _log(f"evaluating on {len(eval_examples)} held-out examples (greedy)")

    def _parse_relevant(text: str) -> int | None:
        try:
            obj = json.loads(text)
            if "relevant" in obj:
                return 1 if bool(obj["relevant"]) else 0
        except Exception:
            pass
        m = re.search(r'"relevant"\s*:\s*(true|false)', text, re.IGNORECASE)
        if m:
            return 1 if m.group(1).lower() == "true" else 0
        # Last resort: bare token search after the keyword
        if re.search(r"\brelevant\b[^a-zA-Z]*\btrue\b", text, re.IGNORECASE):
            return 1
        if re.search(r"\brelevant\b[^a-zA-Z]*\bfalse\b", text, re.IGNORECASE):
            return 0
        return None

    preds, golds, parse_errs = [], [], 0
    disagreements = []
    t0 = time.time()
    for i, e in enumerate(eval_examples):
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": e["user"]}],
            tokenize=False, add_generation_prompt=True,
        )
        enc = tokenizer(prompt, return_tensors="pt", truncation=True,
                        max_length=max_seq_len - eval_max_new_tokens).to(device)
        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=eval_max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen_ids = out[0][enc["input_ids"].shape[1]:]
        gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        pred = _parse_relevant(gen_text)
        if pred is None:
            parse_errs += 1
            pred = 0  # conservative default — won't help precision but is honest
        preds.append(pred); golds.append(e["label"])
        if pred != e["label"] and len(disagreements) < 50:
            disagreements.append({
                "persona_id": e["persona_id"], "item_id": e["item_id"],
                "gold": e["label"], "pred": pred,
                "raw": gen_text[:300],
            })
        if (i + 1) % 50 == 0:
            rate = (i + 1) / max(0.1, time.time() - t0)
            _log(f"  eval {i+1}/{len(eval_examples)}  {rate:.1f}/s")

    eval_secs = time.time() - t0
    prec, rec, f1, _ = precision_recall_fscore_support(
        golds, preds, average="binary", zero_division=0,
    )
    cm = confusion_matrix(golds, preds).tolist()
    acc = sum(int(p == g) for p, g in zip(preds, golds)) / max(1, len(golds))

    metrics = {
        "base_model": base,
        "n_train": len(train), "n_val": len(eval_examples),
        "f1": float(f1), "precision": float(prec), "recall": float(rec),
        "accuracy": float(acc),
        "confusion_matrix": cm,
        "parse_errors": parse_errs,
        "train_secs": round(train_secs, 1),
        "eval_secs": round(eval_secs, 1),
        "epochs": epochs, "lr": lr, "batch_size": batch_size,
        "grad_accum": grad_accum, "lora_r": lora_r,
        "oversample_positive": oversample_positive,
        "completion_only_loss": completion_only_loss,
        "class_balance": dict(bal),
    }
    (out_path / "metrics.json").write_text(json.dumps(metrics, indent=2))
    with (out_path / "disagreements.jsonl").open("w") as f:
        for d in disagreements:
            f.write(json.dumps(d) + "\n")
    MODELS_VOLUME.commit()

    _log("")
    _log(f"=== FINAL — {base} ===")
    _log(f"  F1={f1:.3f}  P={prec:.3f}  R={rec:.3f}  acc={acc:.3f}")
    _log(f"  parse_errors={parse_errs}/{len(eval_examples)}")
    _log(f"  cm={cm}")
    return metrics


@app.local_entrypoint()
def main(
    in_path: str = "data/training/multidate_v1/phase_b_triage.jsonl",
    base: str = "Qwen/Qwen2.5-1.5B-Instruct",
    out_tag: str = "triage_qwen15_lora",
    epochs: int = 3,
    lr: float = 2e-4,
    batch_size: int = 8,
    grad_accum: int = 2,
    lora_r: int = 16,
    lora_alpha: int = 32,
    max_seq_len: int = 1024,
    val_frac: float = 0.15,
    eval_n: int = 500,
    oversample: int = 1,
    completion_only_loss: bool = True,
):
    from pathlib import Path
    p = Path(in_path)
    if not p.exists():
        raise SystemExit(f"input not found: {in_path}")
    data = p.read_bytes()
    print(f"[H100] LLM fine-tune  base={base}  bytes={len(data):,}  "
          f"epochs={epochs} lr={lr} bs={batch_size}x{grad_accum} "
          f"lora_r={lora_r} oversample={oversample}x "
          f"completion_only={completion_only_loss}  eval_n={eval_n}")
    metrics = train_and_eval.remote(
        training_jsonl_bytes=data, base=base, out_tag=out_tag,
        epochs=epochs, lr=lr, batch_size=batch_size, grad_accum=grad_accum,
        lora_r=lora_r, lora_alpha=lora_alpha, max_seq_len=max_seq_len,
        val_frac=val_frac, eval_n=eval_n,
        oversample_positive=oversample,
        completion_only_loss=completion_only_loss,
    )
    print()
    print("=== Modal LLM fine-tune complete ===")
    print(f"  out_tag:  {out_tag}")
    for k in ("f1", "precision", "recall", "accuracy", "parse_errors",
              "train_secs", "eval_secs", "n_train", "n_val"):
        if k in metrics:
            print(f"  {k}: {metrics[k]}")
    print(f"  confusion_matrix: {metrics.get('confusion_matrix')}")
    print()
    print(f"To download the adapter:")
    print(f"  modal volume get ai-social-models {out_tag} ./models/")
