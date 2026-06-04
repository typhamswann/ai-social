"""Modal serving endpoint for the friction LoRA (Qwen 14B thinking-v2).

Replaces the Opus/Sonnet call inside run_friction_prompt when the cheap
pipeline runs with USE_LORA_FRICTION=1.

Architecture:
  - @modal.cls keeps the model loaded across calls within a container
  - container_idle_timeout=600 — container stays warm 10 min after last
    call, so cohort runs (which fire many friction calls in sequence)
    only pay one cold start
  - No keep_warm — only pays when actively serving

Returns model's raw output INCLUDING <think>...</think> block. Caller is
responsible for stripping the thinking on its way back into the pipeline
(so the rest of the engagement code sees clean "PASS\\n..." or "DRAFT\\n..."
shape, matching what Opus would have returned).

Use:
    # one-shot test from local
    modal run scripts/lora_friction_serve_modal.py::test
"""
from __future__ import annotations

import modal

app = modal.App("ai-social-friction-lora-serve")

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


# Hardcoded for the current production thinking-v2 model. To swap, redeploy.
BASE_MODEL  = "Qwen/Qwen2.5-14B-Instruct"
ADAPTER_TAG = "friction_unified_qwen14b_thinking_v2"


@app.cls(
    gpu="H100",
    image=image,
    volumes={"/models": MODELS_VOLUME},
    scaledown_window=600,  # container stays warm 10 min after last call
    timeout=600,
    max_containers=8,      # daily run with persona-concurrency=20 fires
                           # many friction calls in parallel; fan out
)
class FrictionLoRA:
    """Loads Qwen 14B + LoRA adapter once, serves friction generations."""

    @modal.enter()
    def load(self):
        import sys, time
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel
        t0 = time.time()
        print(f"[serve] loading base: {BASE_MODEL}", flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        base_model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL, torch_dtype=torch.bfloat16, device_map="auto",
            trust_remote_code=True,
        )
        adapter_path = f"/models/{ADAPTER_TAG}/adapter"
        print(f"[serve] loading adapter: {adapter_path}", flush=True)
        self.model = PeftModel.from_pretrained(base_model, adapter_path)
        self.model.eval()
        self.model.config.use_cache = True
        print(f"[serve] ready in {time.time()-t0:.1f}s", flush=True)

    @modal.method()
    def generate(self, messages: list[dict], max_new_tokens: int = 600,
                  max_seq_len: int = 8192) -> str:
        """Run greedy generation. Returns raw output (caller strips <think>)."""
        import torch
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )
        enc = self.tokenizer(prompt, return_tensors="pt", truncation=True,
                              max_length=max_seq_len - max_new_tokens).to("cuda")
        with torch.no_grad():
            out_ids = self.model.generate(
                **enc, max_new_tokens=max_new_tokens, do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        gen = self.tokenizer.decode(
            out_ids[0][enc["input_ids"].shape[1]:], skip_special_tokens=True,
        )
        return gen.strip()


@app.local_entrypoint()
def test():
    """Quick smoke-test: load model, run one friction prompt, print output."""
    import json
    sample = json.loads(next(iter(open(
        "data/training/opus_friction/val_thinking_v2.jsonl"))))
    print(f"[test] sample persona={sample.get('persona_id') or '?'}")
    print(f"[test] sample messages: {len(sample['messages'])} blocks")
    cls = FrictionLoRA()
    result = cls.generate.remote(messages=sample["messages"], max_new_tokens=600)
    print(f"\n[test] GENERATED OUTPUT ({len(result)} chars):")
    print(result)
    print(f"\n[test] OPUS TARGET ({len(sample['response'])} chars):")
    print(sample["response"][:1500])
