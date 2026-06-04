"""Batch inference for the friction LoRA (Qwen 2.5 1.5B + Opus-trained adapter).

Loads the model once on H100 and runs many friction prompts in one call.
Each prompt is a list of {role, content} messages (system+system+user).
Returns the model's response text per prompt.

Usage:
    modal run scripts/lora_friction_batch_modal.py \\
        --in-path /tmp/lora_in.jsonl \\
        --out-tag lora_friction_demo_batch1

Input JSONL rows have shape: {"id": ..., "messages": [...]}
Output JSONL rows: {"id": ..., "response": "..."}
"""
from __future__ import annotations

import modal

app = modal.App("ai-social-lora-friction-batch")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1",
        "transformers==4.46.3",
        "peft==0.13.2",
        "accelerate==1.1.1",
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
def batch_infer(
    prompts_jsonl_bytes: bytes,
    adapter_tag: str = "friction_qwen15_opus_v1",
    base: str = "Qwen/Qwen2.5-1.5B-Instruct",
    max_new_tokens: int = 300,
    max_seq_len: int = 8192,
) -> bytes:
    import json, sys, time
    from pathlib import Path
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel

    def _log(m): print(m, flush=True); sys.stdout.flush()

    rows = [json.loads(l) for l in prompts_jsonl_bytes.decode().splitlines() if l.strip()]
    _log(f"loaded {len(rows)} prompts")

    _log(f"loading base: {base}")
    tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
    if tok.pad_token is None: tok.pad_token = tok.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        base, torch_dtype=torch.bfloat16, device_map="auto",
        trust_remote_code=True,
    )
    adapter_path = f"/models/{adapter_tag}/adapter"
    _log(f"loading adapter: {adapter_path}")
    model = PeftModel.from_pretrained(base_model, adapter_path)
    model.eval()
    model.config.use_cache = True

    results = []
    t0 = time.time()
    for i, r in enumerate(rows):
        prompt = tok.apply_chat_template(
            r["messages"], tokenize=False, add_generation_prompt=True,
        )
        enc = tok(prompt, return_tensors="pt", truncation=True,
                  max_length=max_seq_len - max_new_tokens).to("cuda")
        with torch.no_grad():
            out_ids = model.generate(
                **enc, max_new_tokens=max_new_tokens, do_sample=False,
                pad_token_id=tok.eos_token_id,
            )
        gen = tok.decode(
            out_ids[0][enc["input_ids"].shape[1]:], skip_special_tokens=True,
        )
        results.append({"id": r.get("id"), "response": gen.strip()})
        if (i + 1) % 25 == 0:
            rate = (i + 1) / max(0.1, time.time() - t0)
            _log(f"  {i+1}/{len(rows)}  {rate:.1f}/s")
    _log(f"done {len(rows)} in {time.time()-t0:.0f}s")
    out_bytes = ("\n".join(json.dumps(r) for r in results) + "\n").encode()
    # Also write to the volume so --detach runs don't lose the result.
    out_dir = Path("/models/lora_demo_outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    vol_path = out_dir / "batch_out.jsonl"
    vol_path.write_bytes(out_bytes)
    MODELS_VOLUME.commit()
    _log(f"wrote results to volume: {vol_path}")
    return out_bytes


@app.local_entrypoint()
def main(in_path: str, out_path: str,
         adapter_tag: str = "friction_qwen15_opus_v1",
         base: str = "Qwen/Qwen2.5-1.5B-Instruct",
         max_new_tokens: int = 300):
    from pathlib import Path
    ip = Path(in_path)
    if not ip.exists():
        raise SystemExit(f"missing input: {in_path}")
    data = ip.read_bytes()
    n_rows = data.count(b"\n")
    print(f"[H100] LoRA batch infer  n={n_rows}  adapter={adapter_tag}")
    out_bytes = batch_infer.remote(
        prompts_jsonl_bytes=data, adapter_tag=adapter_tag, base=base,
        max_new_tokens=max_new_tokens,
    )
    Path(out_path).write_bytes(out_bytes)
    print(f"wrote {out_path}")
