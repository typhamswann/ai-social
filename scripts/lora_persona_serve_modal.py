"""Modal serving endpoint for the persona LoRA (Qwen 7B + persona_qwen7_sonnet_v1).

Mirror of lora_friction_serve_modal.py / lora_reply_serve_modal.py. Replaces
the DeepSeek/Sonnet API call inside world_context.personas.generate.generate_persona
when the orchestrator runs with model='lora-persona-qwen7' (or env var
USE_LORA_PERSONA=1).

Training data shape (data/training/persona_pairs.jsonl, ~12K-char system block):
  messages: [
    {role: system,    content: <PERSONA_SYSTEM_BLOCK>},
    {role: user,      content: <per-author corpus block>},
    {role: assistant, content: <persona.md, median ~4.5K tokens>},
  ]
max_seq_len during training: 16384 (median total ~9.7K tok, p95 ~13.4K).

Architecture:
  - @modal.cls keeps the model loaded across calls within a container
  - scaledown_window=600 → container warm 10 min after last call (so a
    big twitter_pool_build run keeps a warm container across personas)
  - max_containers=8 → multi-container fan-out for batch persona builds
  - No keep_warm — only pays when actively serving

Smoke test:
    modal run scripts/lora_persona_serve_modal.py::test
"""
from __future__ import annotations

import modal

app = modal.App("ai-social-persona-lora-serve")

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


# Hardcoded for the trained persona adapter. To swap, edit + redeploy.
# Adapter family available in the volume:
#   persona_qwen3b_sonnet_v1      — 3B, cheapest, lower quality
#   persona_qwen7_sonnet_v1       — 7B, default production (this one)
#   persona_qwen14_sonnet_v1_*    — 14B, highest quality, ~2x cost
BASE_MODEL  = "Qwen/Qwen2.5-7B-Instruct"
ADAPTER_TAG = "persona_qwen7_sonnet_v1"


@app.cls(
    gpu="H100",
    image=image,
    volumes={"/models": MODELS_VOLUME},
    scaledown_window=600,   # container stays warm 10 min after last call
    timeout=900,            # persona.md generation can be 1-2 min per call
                            # (5K-output greedy); allow headroom
    max_containers=8,       # batch persona build fires many parallel calls
)
class PersonaLoRA:
    """Loads Qwen 7B + persona LoRA adapter once, serves persona.md generations."""

    @modal.enter()
    def load(self):
        import time
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel
        t0 = time.time()
        print(f"[persona-serve] loading base: {BASE_MODEL}", flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        base_model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL, torch_dtype=torch.bfloat16, device_map="auto",
            trust_remote_code=True,
        )
        adapter_path = f"/models/{ADAPTER_TAG}/adapter"
        print(f"[persona-serve] loading adapter: {adapter_path}", flush=True)
        self.model = PeftModel.from_pretrained(base_model, adapter_path)
        self.model.eval()
        self.model.config.use_cache = True
        print(f"[persona-serve] ready in {time.time()-t0:.1f}s", flush=True)

    @modal.method()
    def generate(self, messages: list[dict], max_new_tokens: int = 6000,
                  max_seq_len: int = 16384) -> str:
        """Greedy generation. Returns the raw persona.md text (the caller
        in generate.py validates + persists it). max_new_tokens=6000 fits a
        typical 4-5K-token persona.md with headroom; max_seq_len=16384
        matches training-time max.
        """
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
    """Quick smoke-test: load model, run one persona generation, print first
    chars of output + length comparison vs the Sonnet target."""
    import json
    sample = json.loads(next(iter(open("data/training/persona_pairs.jsonl"))))
    print(f"[test] sample persona_id={sample.get('meta', {}).get('persona_id')}")
    print(f"[test] sample handle={sample.get('meta', {}).get('handle')}")
    msgs = sample["messages"]
    # Training rows have the assistant turn appended; serve consumes the
    # system + user only and asks the model to produce the assistant turn.
    serve_msgs = [m for m in msgs if m["role"] in ("system", "user")]
    print(f"[test] sending {len(serve_msgs)} messages "
          f"(system={len(serve_msgs[0]['content'])}ch, user={len(serve_msgs[1]['content'])}ch)")
    cls = PersonaLoRA()
    result = cls.generate.remote(messages=serve_msgs, max_new_tokens=6000)
    print(f"\n[test] GENERATED OUTPUT ({len(result)} chars):")
    print(result[:800])
    print("…")
    target = next(m["content"] for m in msgs if m["role"] == "assistant")
    print(f"\n[test] SONNET TARGET ({len(target)} chars):")
    print(target[:800])
