"""LoRA-fine-tune a small open-source instruction-tuned LLM on the Opus
profile-text corpus (data/training/opus_profiles/{train,val}.jsonl).

Goal: distill Opus 4.1's {name, handle, bio, location} generation into a
small open-source model we can serve cheaply for 100k+ persona profile
materialization.

Data shape (per row):
  messages: [{role: system, content: <hard rules block>},
             {role: user,   content: <persona context + directives>}]
  response: '{"name": "...", "handle": "...", "bio": "...", "location": "..."}'

Mirrors train_reply_lora_modal.py — same SFT pipeline, completion-only loss,
LoRA on attention + MLP — sized down for the profile task:
  - max_seq_len=2048 (profile prompts ~600 tokens, responses ~150)
  - default base = Qwen2.5-3B-Instruct (task is much simpler than reply)
  - eval scores JSON parse rate + per-field length/regex match vs Opus

Run:
    .venv/bin/modal run scripts/train_profile_lora_modal.py \\
        --base Qwen/Qwen2.5-3B-Instruct \\
        --out-tag profile_qwen3_opus_v1 \\
        --epochs 3
"""
from __future__ import annotations

import modal

app = modal.App("ai-social-profile-llm")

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
    timeout=10800,
)
def train_and_eval(
    train_jsonl_bytes: bytes,
    val_jsonl_bytes: bytes,
    base: str,
    out_tag: str,
    epochs: int = 3,
    lr: float = 2e-4,
    batch_size: int = 1,
    grad_accum: int = 16,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    max_seq_len: int = 2048,
    seed: int = 42,
    eval_n: int = 130,
    eval_max_new_tokens: int = 200,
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

    sample_texts = [_format_chat(r) for r in train_rows[:50]]
    lens = [len(tokenizer(t)["input_ids"]) for t in sample_texts]
    _log(f"sample seq lengths: min={min(lens)} median={sorted(lens)[len(lens)//2]} max={max(lens)} "
         f">{max_seq_len}: {sum(1 for l in lens if l > max_seq_len)}/{len(lens)}")

    train_texts = [_format_chat(r) for r in train_rows]
    _log(f"first 600 chars of sample formatted row:\n{train_texts[0][:600]}\n...")
    _log(f"last 300 chars of sample formatted row:\n{train_texts[0][-300:]}")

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
    _log(f"\nevaluating on {len(eval_subset)} held-out rows (greedy)")

    _JSON_RE = re.compile(r"\{.*\}", re.DOTALL)
    _HANDLE_RE = re.compile(r"^[a-z0-9_]{1,15}$")

    def parse_profile(text):
        """Extract the first {...} block and parse as JSON."""
        if not text:
            return None
        m = _JSON_RE.search(text)
        if not m:
            return None
        try:
            return json.loads(m.group(0))
        except Exception:
            return None

    def score(record):
        d = parse_profile(record) if isinstance(record, str) else record
        if not isinstance(d, dict):
            return {"valid_json": False, "all_keys": False, "handle_ok": False,
                    "name": "", "handle": "", "bio": "", "location": ""}
        has_all = all(k in d for k in ("name", "handle", "bio", "location"))
        h = (d.get("handle") or "").strip()
        return {
            "valid_json": True,
            "all_keys":   has_all,
            "handle_ok":  bool(_HANDLE_RE.match(h)),
            "name":      (d.get("name") or "").strip(),
            "handle":    h,
            "bio":       (d.get("bio") or "").strip(),
            "location":  (d.get("location") or "").strip(),
        }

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
        opus_score = score(r["response"])
        model_score = score(gen)
        preds.append({
            "persona_id": r.get("persona_id"),
            "content_archetype": r.get("content_archetype"),
            "engagement_persona": r.get("engagement_persona"),
            "opus_response": r["response"],
            "model_response": gen,
            "opus":  opus_score,
            "model": model_score,
        })
        if (i + 1) % 10 == 0:
            _log(f"  eval {i+1}/{len(eval_subset)}  {(i+1)/max(0.1,time.time()-t0):.1f}/s")

    n = len(preds)
    def _rate(key, side):
        return sum(1 for p in preds if p[side][key]) / max(1, n)
    def _mean_len(field, side):
        vs = [len(p[side][field]) for p in preds if p[side]["valid_json"]]
        return round(sum(vs) / max(1, len(vs)), 1)

    metrics = {
        "base_model": base,
        "n_train": len(train_rows), "n_eval": n,
        "train_secs": round(train_secs, 1),
        "epochs": epochs, "lr": lr, "batch_size": batch_size,
        "grad_accum": grad_accum, "lora_r": lora_r,
        # student model quality
        "model_valid_json_rate":   _rate("valid_json", "model"),
        "model_all_keys_rate":     _rate("all_keys",   "model"),
        "model_handle_ok_rate":    _rate("handle_ok",  "model"),
        "model_mean_name_len":     _mean_len("name",     "model"),
        "model_mean_handle_len":   _mean_len("handle",   "model"),
        "model_mean_bio_len":      _mean_len("bio",      "model"),
        "model_mean_location_len": _mean_len("location", "model"),
        # opus reference (sanity bound)
        "opus_valid_json_rate":    _rate("valid_json", "opus"),
        "opus_all_keys_rate":      _rate("all_keys",   "opus"),
        "opus_handle_ok_rate":     _rate("handle_ok",  "opus"),
        "opus_mean_bio_len":       _mean_len("bio",     "opus"),
    }
    (out_path / "metrics.json").write_text(json.dumps(metrics, indent=2))
    with (out_path / "eval_preds.jsonl").open("w") as f:
        for p in preds:
            f.write(json.dumps(p) + "\n")
    MODELS_VOLUME.commit()

    _log("")
    _log(f"=== FINAL — {base} ===")
    _log(f"  train: {len(train_rows)} rows, {epochs} epochs, {train_secs:.0f}s")
    _log(f"  model valid_json: {metrics['model_valid_json_rate']:.1%}  "
         f"all_keys: {metrics['model_all_keys_rate']:.1%}  "
         f"handle_regex: {metrics['model_handle_ok_rate']:.1%}")
    _log(f"  opus  valid_json: {metrics['opus_valid_json_rate']:.1%}  "
         f"all_keys: {metrics['opus_all_keys_rate']:.1%}  "
         f"handle_regex: {metrics['opus_handle_ok_rate']:.1%}")
    _log(f"  mean lens (model)  name={metrics['model_mean_name_len']}  "
         f"handle={metrics['model_mean_handle_len']}  "
         f"bio={metrics['model_mean_bio_len']}  loc={metrics['model_mean_location_len']}")
    _log(f"  opus bio len: {metrics['opus_mean_bio_len']}")
    return metrics


@app.local_entrypoint()
def main(
    train_path: str = "data/training/opus_profiles/train.jsonl",
    val_path:   str = "data/training/opus_profiles/val.jsonl",
    base: str = "Qwen/Qwen2.5-3B-Instruct",
    out_tag: str = "profile_qwen3_opus_v1",
    epochs: int = 3,
    lr: float = 2e-4,
    batch_size: int = 1,
    grad_accum: int = 16,
    lora_r: int = 16,
    lora_alpha: int = 32,
    max_seq_len: int = 2048,
    eval_n: int = 130,
    eval_max_new_tokens: int = 200,
):
    from pathlib import Path
    tp = Path(train_path); vp = Path(val_path)
    if not tp.exists() or not vp.exists():
        raise SystemExit(f"missing input: {train_path} or {val_path}")
    print(f"[H100] profile LoRA  base={base}")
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
