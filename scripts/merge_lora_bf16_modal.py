"""Merge LoRA into base, save as bf16 safetensors to Modal Volume.

vLLM on H100 can be faster with bf16 than INT4-AWQ because Hopper Tensor
Cores are heavily optimized for bf16, while AWQ's INT4 GEMM kernel was
written for Ampere and doesn't fully use Hopper's compute. We want to A/B
this empirically against the AWQ build, hence a separate target.
"""
from __future__ import annotations

import modal

app = modal.App("ai-social-persona-merge-bf16")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1",
        "transformers==4.46.3",
        "peft==0.13.2",
        "accelerate==1.1.1",
        "safetensors",
        "sentencepiece",
    )
)

MODELS_VOLUME = modal.Volume.from_name("ai-social-models", create_if_missing=True)


@app.function(
    gpu="H100",
    image=image,
    volumes={"/models": MODELS_VOLUME},
    timeout=1800,
)
def merge_to_bf16(base: str, adapter_tag: str, out_tag: str) -> dict:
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

    _log(f"loading base: {base}")
    t0 = time.time()
    base_model = AutoModelForCausalLM.from_pretrained(
        base, torch_dtype=torch.bfloat16, device_map="auto",
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    _log(f"  base loaded in {time.time()-t0:.0f}s")

    _log(f"loading adapter from {adapter_path}")
    t0 = time.time()
    peft_model = PeftModel.from_pretrained(base_model, str(adapter_path))
    _log(f"  adapter loaded in {time.time()-t0:.0f}s")

    _log("merging…")
    t0 = time.time()
    merged = peft_model.merge_and_unload()
    _log(f"  merged in {time.time()-t0:.0f}s")

    _log(f"saving bf16 merged model to {out_path}")
    t0 = time.time()
    merged.save_pretrained(str(out_path), safe_serialization=True)
    tokenizer.save_pretrained(str(out_path))
    _log(f"  saved in {time.time()-t0:.0f}s")

    MODELS_VOLUME.commit()

    total_mb = sum(p.stat().st_size for p in out_path.glob("**/*") if p.is_file()) / 1024 / 1024
    _log(f"\ntotal bf16 model size: {total_mb:.0f} MB")
    meta = {"base": base, "adapter_tag": adapter_tag, "out_tag": out_tag,
            "format": "bf16-merged", "total_mb": round(total_mb, 1)}
    (out_path / "_merge_meta.json").write_text(json.dumps(meta, indent=2))
    MODELS_VOLUME.commit()
    return meta


@app.local_entrypoint()
def main(
    base: str = "Qwen/Qwen2.5-14B-Instruct",
    adapter_tag: str = "persona_qwen14_sonnet_v1",
    out_tag: str = "persona_qwen14_sonnet_v1_bf16",
):
    print(f"[H100] merge {adapter_tag} into {base}, save bf16 to {out_tag}")
    meta = merge_to_bf16.remote(base=base, adapter_tag=adapter_tag, out_tag=out_tag)
    print("\n=== merge complete ===")
    for k, v in meta.items():
        print(f"  {k}: {v}")
