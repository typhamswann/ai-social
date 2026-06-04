"""LoRA-fine-tune Qwen 14B Instruct on the Sonnet persona-distill corpus.

Mirrors `train_reply_lora_modal.py` (same SFT pipeline, completion-only loss,
LoRA on attention + MLP) but for the persona call site:

Data shape (per row, from `data/training/persona_pairs.jsonl`):
  messages: [
    {role: system, content: <PERSONA_SYSTEM_BLOCK ~3K tok>},
    {role: user,   content: <per-author corpus block, median ~1.7K tok>},
    {role: assistant, content: <persona.md, median ~4.5K tok>},
  ]
  meta: {persona_id, handle, model, ...}

Key differences from reply training:
  * Single input file → split 95/5 train/val internally (no separate val.jsonl).
  * max_seq_len=16384 (vs 8192) — median total ~9.7K tok, p95 ~13.4K.
  * Eval generates ~5K new tokens per sample (greedy) and reports length
    distribution; no JSON-decision check (persona.md is free-form markdown).
  * Smaller eval_n (5) since each generation takes ~1-2 min.

Run:
    .venv/bin/modal run scripts/train_persona_lora_modal.py \\
        --base Qwen/Qwen2.5-14B-Instruct \\
        --out-tag persona_qwen14_sonnet_v1 \\
        --epochs 3
"""
from __future__ import annotations

import modal

app = modal.App("ai-social-persona-llm")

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
    timeout=21600,  # 6h — longer eval at 5K new tokens / sample
)
def train_and_eval(
    pairs_jsonl_bytes: bytes,
    base: str,
    out_tag: str,
    epochs: int = 3,
    lr: float = 2e-4,
    batch_size: int = 1,
    grad_accum: int = 16,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    max_seq_len: int = 16384,
    seed: int = 42,
    val_frac: float = 0.05,
    eval_n: int = 5,
    eval_max_new_tokens: int = 5120,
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
    pairs_path = work / "pairs.jsonl"; pairs_path.write_bytes(pairs_jsonl_bytes)
    out_path = Path(f"/models/{out_tag}"); out_path.mkdir(parents=True, exist_ok=True)

    all_rows = [json.loads(l) for l in pairs_path.read_text().splitlines() if l.strip()]
    _log(f"loaded: {len(all_rows)} rows")

    # Split into train / val. Seeded shuffle so reruns are deterministic.
    rng = random.Random(seed)
    rng.shuffle(all_rows)
    n_val = max(2, int(len(all_rows) * val_frac))
    val_rows = all_rows[:n_val]
    train_rows = all_rows[n_val:]
    _log(f"split: {len(train_rows)} train  /  {len(val_rows)} val")

    _log(f"loading tokenizer: {base}")
    tokenizer = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def _split_messages(r):
        """Our rows already include the assistant turn inside `messages`. For
        training we keep all three turns (system, user, assistant). For eval we
        feed [system, user] as the prompt and use messages[2].content as the
        target."""
        msgs = list(r["messages"])
        assert len(msgs) == 3 and msgs[2]["role"] == "assistant", \
            f"unexpected message shape: {[m['role'] for m in msgs]}"
        return msgs[:2], msgs[2]["content"]

    def _format_train(r):
        return tokenizer.apply_chat_template(
            r["messages"], tokenize=False, add_generation_prompt=False,
        )

    def _format_prompt(r):
        prompt_msgs, _ = _split_messages(r)
        return tokenizer.apply_chat_template(
            prompt_msgs, tokenize=False, add_generation_prompt=True,
        )

    # Sanity-check sequence-length distribution before training.
    probe = [_format_train(r) for r in train_rows[: min(50, len(train_rows))]]
    probe_lens = [len(tokenizer(t)["input_ids"]) for t in probe]
    probe_lens.sort()
    _log(f"sample seq lengths (n={len(probe_lens)}): "
         f"min={probe_lens[0]} p50={probe_lens[len(probe_lens)//2]} "
         f"p95={probe_lens[19*len(probe_lens)//20]} max={probe_lens[-1]}  "
         f"> max_seq_len ({max_seq_len}): "
         f"{sum(1 for l in probe_lens if l > max_seq_len)}/{len(probe_lens)}")

    train_texts = [_format_train(r) for r in train_rows]
    _log(f"first 400 chars of formatted row:\n{train_texts[0][:400]}\n...")
    _log(f"last 300 chars of formatted row:\n{train_texts[0][-300:]}")

    def _tokenize(text: str) -> dict:
        enc = tokenizer(text, truncation=True, max_length=max_seq_len, padding=False)
        return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}
    train_tokenized = [_tokenize(t) for t in train_texts]
    train_ds = Dataset.from_list(train_tokenized)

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

    response_template = "<|im_start|>assistant\n"
    data_collator = DataCollatorForCompletionOnlyLM(
        response_template=response_template, tokenizer=tokenizer,
    )
    _log(f"completion-only loss enabled (response_template={response_template!r})")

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

    # ── Eval: greedy generation on held-out ─────────────────────────────────
    model = trainer.model
    model.eval()
    model.config.use_cache = True
    eval_subset = val_rows[:eval_n] if eval_n > 0 else val_rows
    _log(f"\nevaluating on {len(eval_subset)} held-out rows (greedy, max_new={eval_max_new_tokens})")

    preds = []
    t_eval = time.time()
    for i, r in enumerate(eval_subset):
        prompt = _format_prompt(r)
        _, sonnet_resp = _split_messages(r)
        enc = tokenizer(prompt, return_tensors="pt", truncation=True,
                        max_length=max_seq_len - eval_max_new_tokens).to("cuda")
        t0 = time.time()
        with torch.no_grad():
            out_ids = model.generate(
                **enc, max_new_tokens=eval_max_new_tokens, do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen = tokenizer.decode(
            out_ids[0][enc["input_ids"].shape[1]:], skip_special_tokens=True,
        )
        gen_secs = time.time() - t0
        meta = r.get("meta") or {}
        preds.append({
            "persona_id": meta.get("persona_id"),
            "handle": meta.get("handle"),
            "sonnet_response_chars": len(sonnet_resp),
            "model_response_chars": len(gen),
            "sonnet_has_markdown_h2": "##" in sonnet_resp,
            "model_has_markdown_h2": "##" in gen,
            "gen_secs": round(gen_secs, 1),
            "sonnet_response": sonnet_resp,
            "model_response": gen,
        })
        _log(f"  eval {i+1}/{len(eval_subset)}  gen_secs={gen_secs:.0f}  "
             f"sonnet_chars={len(sonnet_resp)} model_chars={len(gen)}")

    eval_secs = time.time() - t_eval

    # Length similarity: how close are model outputs to teacher's in length?
    def _len_ratio(p):
        s = p["sonnet_response_chars"]; m = p["model_response_chars"]
        return min(s, m) / max(s, m) if max(s, m) else 0.0
    length_ratios = [_len_ratio(p) for p in preds]
    mean_length_ratio = sum(length_ratios) / max(1, len(length_ratios))

    n_with_h2 = sum(1 for p in preds if p["model_has_markdown_h2"])
    sonnet_mean_chars = sum(p["sonnet_response_chars"] for p in preds) / max(1, len(preds))
    model_mean_chars  = sum(p["model_response_chars"]  for p in preds) / max(1, len(preds))

    metrics = {
        "base_model": base,
        "out_tag": out_tag,
        "n_train": len(train_rows),
        "n_eval": len(preds),
        "train_secs": round(train_secs, 1),
        "eval_secs": round(eval_secs, 1),
        "mean_length_ratio": round(mean_length_ratio, 3),
        "model_with_h2_rate": n_with_h2 / max(1, len(preds)),
        "sonnet_mean_chars": round(sonnet_mean_chars, 1),
        "model_mean_chars":  round(model_mean_chars, 1),
        "epochs": epochs, "lr": lr, "batch_size": batch_size,
        "grad_accum": grad_accum, "lora_r": lora_r,
        "max_seq_len": max_seq_len,
        "eval_max_new_tokens": eval_max_new_tokens,
    }
    (out_path / "metrics.json").write_text(json.dumps(metrics, indent=2))
    with (out_path / "eval_preds.jsonl").open("w") as f:
        for p in preds:
            f.write(json.dumps(p, default=str) + "\n")
    MODELS_VOLUME.commit()

    _log("")
    _log(f"=== FINAL — {base} → {out_tag} ===")
    _log(f"  train rows:        {metrics['n_train']}")
    _log(f"  train wall:        {metrics['train_secs']}s")
    _log(f"  eval n / wall:     {metrics['n_eval']} / {metrics['eval_secs']}s")
    _log(f"  mean length ratio: {metrics['mean_length_ratio']:.1%} "
         f"(sonnet ~{int(sonnet_mean_chars)} chars / model ~{int(model_mean_chars)} chars)")
    _log(f"  has-## rate:       {metrics['model_with_h2_rate']:.0%}")
    return metrics


@app.local_entrypoint()
def main(
    pairs_path: str = "data/training/persona_pairs.jsonl",
    base: str = "Qwen/Qwen2.5-14B-Instruct",
    out_tag: str = "persona_qwen14_sonnet_v1",
    epochs: int = 3,
    lr: float = 2e-4,
    batch_size: int = 1,
    grad_accum: int = 16,
    lora_r: int = 16,
    lora_alpha: int = 32,
    max_seq_len: int = 16384,
    val_frac: float = 0.05,
    eval_n: int = 5,
    eval_max_new_tokens: int = 5120,
):
    """Submit the training job via .spawn() and return immediately. With
    .remote() (sync) the call stays tied to the local client even with
    --detach, so a laptop sleep cancels the input. .spawn() submits + returns
    a FunctionCall handle, which is fire-and-forget. Monitor via:
        modal app logs ai-social-persona-llm
    Or download artifacts when done:
        modal volume get ai-social-models <out_tag> ./models/
    """
    from pathlib import Path
    p = Path(pairs_path)
    if not p.exists():
        raise SystemExit(f"missing input: {pairs_path}")
    print(f"[H100] persona LoRA  base={base}")
    print(f"  pairs file:  {p}  ({p.stat().st_size:,} B)")
    print(f"  epochs={epochs} lr={lr} bs={batch_size}x{grad_accum} lora_r={lora_r}")
    print(f"  max_seq_len={max_seq_len}  val_frac={val_frac}")
    print(f"  eval_n={eval_n}  eval_max_new_tokens={eval_max_new_tokens}")
    fc = train_and_eval.spawn(
        pairs_jsonl_bytes=p.read_bytes(),
        base=base, out_tag=out_tag, epochs=epochs, lr=lr,
        batch_size=batch_size, grad_accum=grad_accum,
        lora_r=lora_r, lora_alpha=lora_alpha,
        max_seq_len=max_seq_len, val_frac=val_frac,
        eval_n=eval_n, eval_max_new_tokens=eval_max_new_tokens,
    )
    print()
    print(f"=== Job submitted ===")
    print(f"  FunctionCall id: {fc.object_id}")
    print(f"  Monitor logs:    modal app logs ai-social-persona-llm")
    print(f"  Stream result:   modal call-logs {fc.object_id}")
    print(f"  Download artifacts when done:")
    print(f"    modal volume get ai-social-models {out_tag} ./models/")
