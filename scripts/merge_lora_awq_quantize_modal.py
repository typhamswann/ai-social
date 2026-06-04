"""Merge a LoRA adapter into its base model and AWQ-INT4 quantize the result
for fast vLLM batch inference.

Why: serving base + LoRA at runtime adds ~5-10% per-token overhead in vLLM
vs. a merged model. And AWQ-INT4 cuts memory ~4× and gives ~2× throughput.
For a one-shot 10k-persona batch, doing this once offline saves the LoRA-swap
overhead across all 10k requests.

Pipeline:
  1. Load base model (bf16) on Modal H100
  2. Load LoRA adapter from the Modal Volume
  3. PeftModel.merge_and_unload() — bake the LoRA into base weights
  4. AutoAWQ quantize with default GEMM config (4-bit, group_size=128)
  5. Save merged-quantized model to Volume as a separate tag

Output:
  /models/<adapter_tag>_awq/  — vLLM can load this directly with quantization="awq"

Run:
    .venv/bin/modal run --detach scripts/merge_lora_awq_quantize_modal.py \\
        --base Qwen/Qwen2.5-14B-Instruct \\
        --adapter-tag persona_qwen14_sonnet_v1 \\
        --out-tag persona_qwen14_sonnet_v1_awq
"""
from __future__ import annotations

import modal

app = modal.App("ai-social-persona-quantize")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1",
        "transformers==4.46.3",
        "peft==0.13.2",
        "accelerate==1.1.1",
        "autoawq==0.2.7.post3",
        "numpy",
        "sentencepiece",
    )
)

MODELS_VOLUME = modal.Volume.from_name("ai-social-models", create_if_missing=True)


@app.function(
    gpu="H100",
    image=image,
    volumes={"/models": MODELS_VOLUME},
    timeout=3600,  # 1h is plenty for 14B merge + quantize
)
def merge_and_quantize(
    base: str,
    adapter_tag: str,
    out_tag: str,
    w_bit: int = 4,
    q_group_size: int = 128,
) -> dict:
    import sys, time, json
    from pathlib import Path

    def _log(msg):
        print(msg, flush=True); sys.stdout.flush()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    adapter_path = Path(f"/models/{adapter_tag}/adapter")
    if not adapter_path.exists():
        raise SystemExit(f"adapter not found: {adapter_path}")
    out_path = Path(f"/models/{out_tag}")
    out_path.mkdir(parents=True, exist_ok=True)
    merged_dir = Path("/tmp/merged"); merged_dir.mkdir(parents=True, exist_ok=True)

    # ── 1. Load base ────────────────────────────────────────────────────────
    _log(f"loading base: {base}")
    t0 = time.time()
    base_model = AutoModelForCausalLM.from_pretrained(
        base, torch_dtype=torch.bfloat16, device_map="auto",
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    _log(f"  loaded base in {time.time()-t0:.0f}s")

    # ── 2. Attach adapter + merge ──────────────────────────────────────────
    _log(f"loading adapter from {adapter_path}")
    t0 = time.time()
    peft_model = PeftModel.from_pretrained(base_model, str(adapter_path))
    _log(f"  loaded adapter in {time.time()-t0:.0f}s")

    _log("merging adapter into base weights…")
    t0 = time.time()
    merged = peft_model.merge_and_unload()
    _log(f"  merged in {time.time()-t0:.0f}s")

    _log(f"saving merged model to {merged_dir}…")
    t0 = time.time()
    merged.save_pretrained(str(merged_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(merged_dir))
    _log(f"  saved merged in {time.time()-t0:.0f}s")

    # Free GPU memory before AWQ loads the model again
    del merged
    del peft_model
    del base_model
    torch.cuda.empty_cache()

    # ── 3. AWQ quantize ────────────────────────────────────────────────────
    _log("AWQ-quantizing merged model…")
    from awq import AutoAWQForCausalLM

    quant_config = {
        "zero_point": True,
        "q_group_size": q_group_size,
        "w_bit": w_bit,
        "version": "GEMM",
    }
    _log(f"  quant_config: {quant_config}")

    t0 = time.time()
    awq_model = AutoAWQForCausalLM.from_pretrained(
        str(merged_dir), safetensors=True, device_map="cuda",
    )
    _log(f"  loaded merged into AWQ in {time.time()-t0:.0f}s")

    t0 = time.time()
    awq_model.quantize(tokenizer, quant_config=quant_config)
    _log(f"  quantization complete in {time.time()-t0:.0f}s")

    t0 = time.time()
    awq_model.save_quantized(str(out_path))
    tokenizer.save_pretrained(str(out_path))
    _log(f"  saved AWQ model to {out_path} in {time.time()-t0:.0f}s")

    MODELS_VOLUME.commit()

    # Report sizes
    sizes = {}
    for p in out_path.glob("**/*"):
        if p.is_file():
            sizes[p.name] = p.stat().st_size
    total_mb = sum(sizes.values()) / 1024 / 1024
    _log(f"\nAWQ model files ({total_mb:.0f} MB total):")
    for name, sz in sorted(sizes.items(), key=lambda kv: -kv[1])[:10]:
        _log(f"  {sz/1024/1024:7.1f} MB  {name}")

    meta = {
        "base": base,
        "adapter_tag": adapter_tag,
        "out_tag": out_tag,
        "w_bit": w_bit,
        "q_group_size": q_group_size,
        "total_mb": round(total_mb, 1),
    }
    (out_path / "_quantize_meta.json").write_text(json.dumps(meta, indent=2))
    MODELS_VOLUME.commit()
    return meta


@app.local_entrypoint()
def main(
    base: str = "Qwen/Qwen2.5-14B-Instruct",
    adapter_tag: str = "persona_qwen14_sonnet_v1",
    out_tag: str = "persona_qwen14_sonnet_v1_awq",
    w_bit: int = 4,
    q_group_size: int = 128,
):
    print(f"[H100] merge {adapter_tag} into {base}, AWQ-INT{w_bit} quantize, save as {out_tag}")
    meta = merge_and_quantize.remote(
        base=base, adapter_tag=adapter_tag, out_tag=out_tag,
        w_bit=w_bit, q_group_size=q_group_size,
    )
    print("\n=== merge + quantize complete ===")
    for k, v in meta.items():
        print(f"  {k}: {v}")
    print(f"\nUse with vLLM:")
    print(f"  LLM(model='/models/{out_tag}', quantization='awq', dtype='auto')")
