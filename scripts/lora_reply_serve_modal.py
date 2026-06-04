"""Modal serving endpoint for the reply LoRA (Qwen 14B + reply_qwen14_opus_v1).

Mirror of lora_friction_serve_modal.py. Replaces the Sonnet/DeepSeek call
inside reply_router._call_cheap_model when the daily pipeline runs with
USE_LORA_REPLY=1.

The reply LoRA was trained on the EXACT same 3-message format the current
reply_router builds (verified byte-identical against the latest May-18
overhaul): system global block, system persona block, user submode block.
Response is a JSON object {reply: bool, draft: str, why: str}.

Architecture:
  - @modal.cls keeps the model loaded across calls within a container
  - scaledown_window=600 → container warm 10 min after last call
  - max_containers=8 → multi-container fan-out for B1/B2 phases of the
    daily run (each persona's reply triage fires many calls in parallel)
  - No keep_warm — only pays when actively serving

Smoke test:
    modal run scripts/lora_reply_serve_modal.py::test
"""
from __future__ import annotations

import modal

app = modal.App("ai-social-reply-lora-serve")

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


# Hardcoded for the trained reply adapter. To swap, redeploy.
BASE_MODEL  = "Qwen/Qwen2.5-14B-Instruct"
ADAPTER_TAG = "reply_qwen14_opus_v1"


@app.cls(
    gpu="H100",
    image=image,
    volumes={"/models": MODELS_VOLUME},
    scaledown_window=600,   # container stays warm 10 min after last call
    timeout=600,
    max_containers=8,       # B1/B2 cohort engagement fires many parallel
                            # replies; high cap so starmap doesn't bottleneck
)
class ReplyLoRA:
    """Loads Qwen 14B + reply LoRA adapter once, serves reply generations."""

    @modal.enter()
    def load(self):
        import sys, time
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel
        t0 = time.time()
        print(f"[reply-serve] loading base: {BASE_MODEL}", flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        base_model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL, torch_dtype=torch.bfloat16, device_map="auto",
            trust_remote_code=True,
        )
        adapter_path = f"/models/{ADAPTER_TAG}/adapter"
        print(f"[reply-serve] loading adapter: {adapter_path}", flush=True)
        self.model = PeftModel.from_pretrained(base_model, adapter_path)
        self.model.eval()
        self.model.config.use_cache = True
        print(f"[reply-serve] ready in {time.time()-t0:.1f}s", flush=True)

    @modal.method()
    def generate(self, messages: list[dict], max_new_tokens: int = 200,
                 max_seq_len: int = 8192) -> str:
        """Greedy generation. Returns raw model output (a JSON string —
        the local caller in reply_router parses it via _parse_json)."""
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
    """Quick smoke-test: load model, run one reply call, print output."""
    import json
    sample = json.loads(next(iter(open(
        "data/training/opus_replies/val.jsonl"))))
    print(f"[test] sample persona={sample.get('persona_id') or '?'}")
    print(f"[test] sample messages: {len(sample['messages'])} blocks")
    cls = ReplyLoRA()
    result = cls.generate.remote(messages=sample["messages"], max_new_tokens=200)
    print(f"\n[test] GENERATED OUTPUT ({len(result)} chars):")
    print(result)
    print(f"\n[test] OPUS TARGET:")
    print(sample["response"])
