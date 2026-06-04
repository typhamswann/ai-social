"""LoRA-fine-tune a small open-source instruction-tuned LLM on the Opus
friction prompt corpus (data/training/opus_friction/{train,val}.jsonl).

Goal: get a 1-3B open-source model that approximates Opus 4.1's
post-drafting behavior — including its PASS decisions, voice, and
specific takes — at ~1/50th the inference cost.

Data shape (per row):
  messages: [{role: system, content: ...},
             {role: system, content: ...},
             {role: user,   content: ...}]
  response: "<PASS|DRAFT>...full body..."

Strategy:
- LoRA (r=16, alpha=32) on attention + MLP projections (8 modules)
- bf16 base, LoRA adapters in bf16
- Completion-only loss (mask everything before assistant turn)
- 3 epochs, lr=2e-4, batch_size=4 × grad_accum=4 (effective bs=16)
- max_seq_len=4096 — captures most prompts; rare overflows truncate
  from the user-message tail
- After training: generate greedy on 100 held-out, save the (prompt,
  gold_opus, predicted) triples for human review

Cost: ~$3-5 on H100 for one run, ~20-40 min wall.

Run:
    .venv/bin/modal run scripts/train_friction_lora_modal.py \\
        --base Qwen/Qwen2.5-1.5B-Instruct \\
        --out-tag friction_qwen15_opus_v1 \\
        --epochs 3
"""
from __future__ import annotations

import modal

app = modal.App("ai-social-friction-llm")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        # Known-good combo (DataCollatorForCompletionOnlyLM still present in trl 0.12;
        # accelerate 1.1 expects torch.distributed.tensor which exists in 2.5.x).
        "torch==2.5.1",
        "transformers==4.46.3",
        "peft==0.13.2",
        "trl==0.12.2",
        "accelerate==1.1.1",
        "datasets==3.1.0",
        "numpy",
        "sentencepiece",
    )
)

MODELS_VOLUME = modal.Volume.from_name("ai-social-models", create_if_missing=True)


@app.function(
    gpu="H100",
    image=image,
    volumes={"/models": MODELS_VOLUME},
    timeout=14400,
)
def train_and_eval(
    train_jsonl_bytes: bytes,
    val_jsonl_bytes: bytes,
    base: str,
    out_tag: str,
    epochs: int = 3,
    lr: float = 2e-4,
    batch_size: int = 2,
    grad_accum: int = 8,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    max_seq_len: int = 8192,
    seed: int = 42,
    eval_n: int = 50,
    eval_max_new_tokens: int = 300,
) -> dict:
    import json, os, random, re, sys, time
    from pathlib import Path
    from collections import Counter

    def _log(msg):
        print(msg, flush=True); sys.stdout.flush()

    import numpy as np
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import (AutoModelForCausalLM, AutoTokenizer,
                               TrainingArguments)
    from trl import SFTTrainer, DataCollatorForCompletionOnlyLM

    random.seed(seed); torch.manual_seed(seed); np.random.seed(seed)

    work = Path("/tmp/work"); work.mkdir(parents=True, exist_ok=True)
    train_path = work / "train.jsonl"; train_path.write_bytes(train_jsonl_bytes)
    val_path   = work / "val.jsonl";   val_path.write_bytes(val_jsonl_bytes)
    out_path = Path(f"/models/{out_tag}"); out_path.mkdir(parents=True, exist_ok=True)

    train_rows = [json.loads(l) for l in train_path.read_text().splitlines() if l.strip()]
    val_rows   = [json.loads(l) for l in val_path.read_text().splitlines()   if l.strip()]
    _log(f"train: {len(train_rows)}  val: {len(val_rows)}")

    # ── Tokenizer + chat template ──────────────────────────────────────────
    _log(f"loading tokenizer: {base}")
    tokenizer = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def _format_chat(r, include_response=True):
        msgs = list(r["messages"])
        if include_response:
            msgs = msgs + [{"role": "assistant", "content": r["response"]}]
        return tokenizer.apply_chat_template(
            msgs, tokenize=False,
            add_generation_prompt=not include_response,
        )

    # Quick stats on sequence lengths
    sample_texts = [_format_chat(r) for r in train_rows[:50]]
    lens = [len(tokenizer(t)["input_ids"]) for t in sample_texts]
    _log(f"sample seq lengths: min={min(lens)} median={sorted(lens)[len(lens)//2]} max={max(lens)} "
         f">{max_seq_len}: {sum(1 for l in lens if l > max_seq_len)}/{len(lens)}")

    train_texts = [_format_chat(r) for r in train_rows]
    _log(f"first 600 chars of sample formatted row:\n{train_texts[0][:600]}\n...")
    _log(f"last 400 chars of sample formatted row:\n{train_texts[0][-400:]}")

    # Pre-tokenize so DataCollatorForCompletionOnlyLM gets token IDs (it
    # locates the response_template by token-id sequence). TRL 0.12 no
    # longer auto-tokenizes for token-level collators.
    def _tokenize(text: str) -> dict:
        enc = tokenizer(text, truncation=True, max_length=max_seq_len, padding=False)
        return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}
    train_tokenized = [_tokenize(t) for t in train_texts]
    train_ds = Dataset.from_list(train_tokenized)

    # ── Model + LoRA ───────────────────────────────────────────────────────
    _log(f"loading base model: {base}")
    model = AutoModelForCausalLM.from_pretrained(
        base, torch_dtype=torch.bfloat16, device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = False

    lora_cfg = LoraConfig(
        r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout, bias="none",
        target_modules=["q_proj","k_proj","v_proj","o_proj",
                         "gate_proj","up_proj","down_proj"],
        task_type="CAUSAL_LM",
    )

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

    # Completion-only collator. Qwen assistant turn opens with
    # <|im_start|>assistant\n — everything before is loss-masked.
    response_template = "<|im_start|>assistant\n"
    data_collator = DataCollatorForCompletionOnlyLM(
        response_template=response_template, tokenizer=tokenizer,
    )
    _log(f"completion-only loss enabled (response_template={response_template!r})")

    trainer = SFTTrainer(
        model=model,
        train_dataset=train_ds,
        args=args,
        peft_config=lora_cfg,
        processing_class=tokenizer,
        data_collator=data_collator,
    )
    _log("starting training...")
    t0 = time.time()
    trainer.train()
    train_secs = time.time() - t0
    _log(f"training complete in {train_secs:.0f}s")

    trainer.model.save_pretrained(out_path / "adapter")
    tokenizer.save_pretrained(out_path / "adapter")
    _log(f"adapter saved to {out_path}/adapter/")

    # ── Eval: greedy generation on held-out ─────────────────────────────────
    model = trainer.model
    model.eval()
    model.config.use_cache = True
    eval_subset = val_rows[:eval_n] if eval_n > 0 else val_rows
    _log(f"\nevaluating on {len(eval_subset)} held-out rows (greedy)")

    def first_word_decision(text):
        first = (text or "").strip().split("\n", 1)[0].strip().upper()
        if first.startswith("PASS"): return "PASS"
        if first.startswith("DRAFT"): return "DRAFT"
        return "other"

    preds = []
    t0 = time.time()
    for i, r in enumerate(eval_subset):
        prompt = _format_chat(r, include_response=False)
        enc = tokenizer(prompt, return_tensors="pt", truncation=True,
                        max_length=max_seq_len - eval_max_new_tokens).to("cuda")
        with torch.no_grad():
            out_ids = model.generate(
                **enc, max_new_tokens=eval_max_new_tokens, do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen = tokenizer.decode(
            out_ids[0][enc["input_ids"].shape[1]:], skip_special_tokens=True,
        )
        preds.append({
            "persona_id": r.get("persona_id"), "item_id": r.get("item_id"),
            "sim_date": r.get("sim_date"),
            "opus_response": r["response"],
            "model_response": gen,
            "opus_decision": first_word_decision(r["response"]),
            "model_decision": first_word_decision(gen),
        })
        if (i + 1) % 10 == 0:
            _log(f"  eval {i+1}/{len(eval_subset)}  {(i+1)/max(0.1,time.time()-t0):.1f}/s")

    # Aggregate
    decision_match = sum(1 for p in preds if p["opus_decision"] == p["model_decision"])
    counts_opus  = Counter(p["opus_decision"]  for p in preds)
    counts_model = Counter(p["model_decision"] for p in preds)
    mean_opus_len  = sum(len(p["opus_response"])  for p in preds) / max(1, len(preds))
    mean_model_len = sum(len(p["model_response"]) for p in preds) / max(1, len(preds))

    metrics = {
        "base_model": base, "n_train": len(train_rows), "n_eval": len(preds),
        "train_secs": round(train_secs, 1),
        "decision_match_rate": decision_match / max(1, len(preds)),
        "opus_decisions": dict(counts_opus),
        "model_decisions": dict(counts_model),
        "mean_opus_chars": round(mean_opus_len, 1),
        "mean_model_chars": round(mean_model_len, 1),
        "epochs": epochs, "lr": lr, "batch_size": batch_size,
        "grad_accum": grad_accum, "lora_r": lora_r,
    }
    (out_path / "metrics.json").write_text(json.dumps(metrics, indent=2))
    with (out_path / "eval_preds.jsonl").open("w") as f:
        for p in preds:
            f.write(json.dumps(p) + "\n")
    MODELS_VOLUME.commit()

    _log("")
    _log(f"=== FINAL — {base} ===")
    _log(f"  decision match: {metrics['decision_match_rate']:.1%}")
    _log(f"  opus  decisions: {metrics['opus_decisions']}")
    _log(f"  model decisions: {metrics['model_decisions']}")
    _log(f"  mean chars  opus={metrics['mean_opus_chars']}  model={metrics['mean_model_chars']}")
    return metrics


@app.local_entrypoint()
def main(
    train_path: str = "data/training/opus_friction/train.jsonl",
    val_path:   str = "data/training/opus_friction/val.jsonl",
    base: str = "Qwen/Qwen2.5-1.5B-Instruct",
    out_tag: str = "friction_qwen15_opus_v1",
    epochs: int = 3,
    lr: float = 2e-4,
    batch_size: int = 2,
    grad_accum: int = 8,
    lora_r: int = 16,
    lora_alpha: int = 32,
    max_seq_len: int = 8192,
    eval_n: int = 50,
    eval_max_new_tokens: int = 300,
):
    from pathlib import Path
    tp = Path(train_path); vp = Path(val_path)
    if not tp.exists() or not vp.exists():
        raise SystemExit(f"missing input: {train_path} or {val_path}")
    print(f"[H100] friction LoRA  base={base}")
    print(f"  train {tp.stat().st_size:,}B  val {vp.stat().st_size:,}B")
    print(f"  epochs={epochs} lr={lr} bs={batch_size}x{grad_accum} lora_r={lora_r} "
          f"max_seq_len={max_seq_len} eval_n={eval_n}")
    metrics = train_and_eval.remote(
        train_jsonl_bytes=tp.read_bytes(), val_jsonl_bytes=vp.read_bytes(),
        base=base, out_tag=out_tag, epochs=epochs, lr=lr,
        batch_size=batch_size, grad_accum=grad_accum,
        lora_r=lora_r, lora_alpha=lora_alpha, max_seq_len=max_seq_len,
        eval_n=eval_n, eval_max_new_tokens=eval_max_new_tokens,
    )
    print()
    print("=== Modal training complete ===")
    for k, v in metrics.items():
        print(f"  {k}: {v}")
    print(f"\nDownload adapter + eval_preds.jsonl:")
    print(f"  modal volume get ai-social-models {out_tag} ./models/")
