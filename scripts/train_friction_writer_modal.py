"""LoRA-fine-tune a small open-source LLM as a WRITER ONLY for friction drafts.

This is the second half of the decomposed friction pipeline:
  Stage 1 (classifier, ModernBERT): PASS or DRAFT
  Stage 2 (this writer):            given DRAFT decision, write the post body

Training data: only DRAFT-class Opus examples, with the response stripped to
just the post body (no "DRAFT" prefix, no reasoning prelude). The model
learns "given persona context + trigger, output a tweet-shaped take."

Why split: the unified friction LoRA at 1.5B over-deliberated (wrote
reasoning instead of committing to a draft) and occasionally hallucinated
specifics. Decomposing means:
  - The writer never has to decide "should I post" — that's gone.
  - 100% of writer training tokens go toward learning voice/format.
  - Failure modes isolate cleanly to one of the two stages.

Run:
    modal run scripts/train_friction_writer_modal.py \\
        --base mistralai/Mistral-7B-Instruct-v0.3 \\
        --out-tag friction_writer_mistral7b_v1 \\
        --epochs 3
"""
from __future__ import annotations

import modal

app = modal.App("ai-social-friction-writer")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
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
    timeout=5400,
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
    eval_max_new_tokens: int = 150,
) -> dict:
    import json, os, random, sys, time
    from pathlib import Path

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

    _log(f"loading tokenizer: {base}")
    tokenizer = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def _collapse_systems(msgs):
        # Some chat templates (Mistral) only allow ONE system message followed
        # by alternating user/assistant. Our data has two system messages
        # (global rules + persona block) then user. Collapse the systems.
        systems = [m["content"] for m in msgs if m["role"] == "system"]
        non_sys = [m for m in msgs if m["role"] != "system"]
        if systems:
            return [{"role": "system", "content": "\n\n".join(systems)}] + non_sys
        return non_sys

    def _format_chat(r, include_response=True):
        msgs = _collapse_systems(list(r["messages"]))
        if include_response:
            msgs = msgs + [{"role": "assistant", "content": r["body"]}]
        return tokenizer.apply_chat_template(
            msgs, tokenize=False,
            add_generation_prompt=not include_response,
        )

    sample_texts = [_format_chat(r) for r in train_rows[:50]]
    lens = [len(tokenizer(t)["input_ids"]) for t in sample_texts]
    _log(f"sample seq lengths: min={min(lens)} median={sorted(lens)[len(lens)//2]} max={max(lens)} "
         f">{max_seq_len}: {sum(1 for l in lens if l > max_seq_len)}/{len(lens)}")

    train_texts = [_format_chat(r) for r in train_rows]
    _log(f"first 600 chars of sample row:\n{train_texts[0][:600]}\n...")
    _log(f"last 300 chars of sample row:\n{train_texts[0][-300:]}")

    def _tokenize(t):
        enc = tokenizer(t, truncation=True, max_length=max_seq_len, padding=False)
        return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}
    train_tokenized = [_tokenize(t) for t in train_texts]
    train_ds = Dataset.from_list(train_tokenized)

    # ── Sanity: count how many sequences contain the response template
    #    (verifies the collator will mask correctly).
    if "qwen" in base.lower():
        rt_str = "<|im_start|>assistant\n"
    elif "mistral" in base.lower():
        rt_str = "[/INST]"
    elif "llama" in base.lower() or "hermes" in base.lower():
        rt_str = "<|start_header_id|>assistant<|end_header_id|>\n\n"
    else:
        rt_str = "<|im_start|>assistant\n"
    rt_ids = tokenizer(rt_str, add_special_tokens=False).input_ids
    def _has_template(ids):
        for i in range(len(ids) - len(rt_ids) + 1):
            if ids[i:i+len(rt_ids)] == rt_ids: return True
        return False
    n_with = sum(1 for x in train_tokenized if _has_template(x["input_ids"]))
    _log(f"response_template={rt_str!r}  ids={rt_ids}  "
         f"found in {n_with}/{len(train_tokenized)} sequences")
    if n_with < 0.95 * len(train_tokenized):
        raise RuntimeError(f"response template found in <95% of sequences; "
                            f"completion-only masking will be broken")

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
        logging_steps=10,
        save_strategy="no",
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        report_to=[],
        gradient_checkpointing=True,
        optim="adamw_torch",
        seed=seed,
        remove_unused_columns=False,
    )

    # Use the same response template variable detected during the sanity
    # check, but pass the TOKEN IDS to the collator (avoids tokenizer-context
    # mismatches that silently break masking).
    data_collator = DataCollatorForCompletionOnlyLM(
        response_template=rt_ids, tokenizer=tokenizer,
    )

    trainer = SFTTrainer(
        model=model, train_dataset=train_ds, args=args,
        peft_config=lora_cfg, processing_class=tokenizer,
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

    # ── Eval: greedy generation on val ─────────────────────────────────────
    model = trainer.model
    model.eval()
    model.config.use_cache = True
    eval_subset = val_rows[:eval_n] if eval_n > 0 else val_rows
    _log(f"\nevaluating on {len(eval_subset)} val rows (greedy)")

    # Stop tokens: EOS + any role-turn opener the model might continue with.
    stop_ids = [tokenizer.eos_token_id]
    for marker in ("<|im_start|>", "<|im_end|>", "</s>", "<|eot_id|>"):
        try:
            t_ids = tokenizer(marker, add_special_tokens=False).input_ids
            if t_ids and t_ids[0] not in stop_ids:
                stop_ids.append(t_ids[0])
        except Exception: pass
    _log(f"generation stop ids: {stop_ids}")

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
                eos_token_id=stop_ids,
            )
        gen = tokenizer.decode(
            out_ids[0][enc["input_ids"].shape[1]:], skip_special_tokens=True,
        )
        # Hard-cut any newline-paragraph stacking that crept past EOS
        gen = gen.strip().split("\n\n")[0].strip()
        preds.append({
            "persona_id": r.get("persona_id"), "item_id": r.get("item_id"),
            "sim_date": r.get("sim_date"),
            "opus_body": r["body"],
            "model_body": gen,
        })
        if (i + 1) % 10 == 0:
            _log(f"  eval {i+1}/{len(eval_subset)}  {(i+1)/max(0.1,time.time()-t0):.1f}/s")

    mean_opus_len  = sum(len(p["opus_body"])  for p in preds) / max(1, len(preds))
    mean_model_len = sum(len(p["model_body"]) for p in preds) / max(1, len(preds))
    metrics = {
        "base_model": base, "n_train": len(train_rows), "n_eval": len(preds),
        "train_secs": round(train_secs, 1),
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

    _log(f"\n=== FINAL — {base} ===")
    _log(f"  mean chars  opus={metrics['mean_opus_chars']}  model={metrics['mean_model_chars']}")
    return metrics


@app.local_entrypoint()
def main(
    train_path: str = "data/training/opus_friction/writer_train.jsonl",
    val_path:   str = "data/training/opus_friction/writer_val.jsonl",
    base: str = "Qwen/Qwen2.5-7B-Instruct",
    out_tag: str = "friction_writer_qwen7b_v1",
    epochs: int = 3,
    lr: float = 2e-4,
    batch_size: int = 1,
    grad_accum: int = 16,
    lora_r: int = 16,
    lora_alpha: int = 32,
    max_seq_len: int = 8192,
    eval_n: int = 50,
    eval_max_new_tokens: int = 150,
):
    from pathlib import Path
    tp = Path(train_path); vp = Path(val_path)
    if not tp.exists() or not vp.exists():
        raise SystemExit(f"missing input: {train_path} or {val_path}")
    print(f"[H100] writer LoRA  base={base}")
    print(f"  epochs={epochs} lr={lr} bs={batch_size}x{grad_accum} lora_r={lora_r} eval_n={eval_n}")
    metrics = train_and_eval.remote(
        train_jsonl_bytes=tp.read_bytes(), val_jsonl_bytes=vp.read_bytes(),
        base=base, out_tag=out_tag, epochs=epochs, lr=lr,
        batch_size=batch_size, grad_accum=grad_accum,
        lora_r=lora_r, lora_alpha=lora_alpha, max_seq_len=max_seq_len,
        eval_n=eval_n, eval_max_new_tokens=eval_max_new_tokens,
    )
    print("\n=== writer training complete ===")
    for k, v in metrics.items():
        print(f"  {k}: {v}")
