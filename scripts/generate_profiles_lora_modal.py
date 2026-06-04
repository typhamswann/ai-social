"""Generate profile.json for every persona in personas_twitter/ via the
finetuned Qwen-7B profile LoRA (adapter tag: profile_qwen7_opus_v1).

Architecture mirrors lora_friction_serve_modal.py — @modal.cls loads
base+adapter once, serves generations across the whole batch. Local
entrypoint iterates personas, builds prompts (reusing the same context
and directive sampling we used to generate the Opus training data, with
a different RNG seed so we don't reproduce the exact training labels),
parses, scrubs, and writes profile.json.

Inference is at temperature=0.8 to break the "Priya Nakamura" / "m7k9x2p"
greedy attractors we saw on the eval.

Run:
    .venv/bin/modal run scripts/generate_profiles_lora_modal.py
    .venv/bin/modal run scripts/generate_profiles_lora_modal.py --limit 10  # smoke
    .venv/bin/modal run scripts/generate_profiles_lora_modal.py --force     # overwrite existing
"""
from __future__ import annotations

import modal

# Local-only imports happen INSIDE the functions that need them (build_one,
# main). Modal also loads this module on the remote worker to register the
# @app.cls, and the worker doesn't ship the rest of the repo with it.

app = modal.App("ai-social-profile-lora-serve")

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

BASE_MODEL  = "Qwen/Qwen2.5-7B-Instruct"
ADAPTER_TAG = "profile_qwen7_opus_v1"


@app.cls(
    gpu="H100",
    image=image,
    volumes={"/models": MODELS_VOLUME},
    scaledown_window=600,
    timeout=900,
)
class ProfileLoRA:
    """Loads Qwen 7B + profile LoRA once, serves generations for the
    whole 3,073-persona batch in one warm container."""

    @modal.enter()
    def load(self):
        import time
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
    def generate(self, messages: list[dict], seed: int = 0,
                 temperature: float = 0.8, top_p: float = 0.95,
                 max_new_tokens: int = 200) -> str:
        """Sampled generation. Returns raw model text — caller extracts JSON."""
        import torch
        torch.manual_seed(seed)
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )
        enc = self.tokenizer(prompt, return_tensors="pt", truncation=True,
                             max_length=2048 - max_new_tokens).to("cuda")
        with torch.no_grad():
            out_ids = self.model.generate(
                **enc, max_new_tokens=max_new_tokens,
                do_sample=True, temperature=temperature, top_p=top_p,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        gen = self.tokenizer.decode(
            out_ids[0][enc["input_ids"].shape[1]:], skip_special_tokens=True,
        )
        return gen.strip()


# ---------------------------------------------------------------------------
# Local-side: build prompt + write profile.json
# ---------------------------------------------------------------------------

# Same company banlist the deepseek-era generate_profiles.py used. Belt-and-
# suspenders: even if Opus's training data slipped a real org into a bio, we
# scrub on the way to disk.
COMPANY_BANLIST = {
    "openai", "anthropic", "google", "deepmind", "google deepmind", "meta",
    "facebook", "x", "twitter", "cloudflare", "stripe", "shopify", "amazon",
    "apple", "microsoft", "tesla", "spacex", "github", "gitlab", "vercel",
    "netlify", "supabase", "neon", "planetscale", "mongodb", "snowflake",
    "databricks", "datadog", "pagerduty", "linear", "notion", "figma",
    "canva", "adobe", "atlassian", "jira", "slack", "discord", "telegram",
    "uber", "lyft", "airbnb", "doordash", "instacart", "zoom", "salesforce",
    "ibm", "intel", "nvidia", "amd", "qualcomm", "cisco", "oracle", "sap",
    "paradigm", "a16z", "andreessen horowitz", "sequoia", "y combinator", "yc",
    "nyt", "new york times", "wapo", "washington post", "bloomberg", "wsj",
    "financial times", "the verge", "techcrunch", "wired", "the atlantic",
    "the economist", "stanford", "mit", "harvard", "berkeley", "princeton",
    "yale", "oxford", "cambridge", "johns hopkins", "carnegie mellon", "cmu",
    "caltech",
}


def clean_profile(profile: dict) -> dict:
    """Trim, enforce handle char-set, scrub banned company names."""
    import re
    out = {}
    for k in ("name", "handle", "bio", "location"):
        v = profile.get(k, "")
        if not isinstance(v, str):
            v = str(v) if v is not None else ""
        v = v.strip()
        if v.startswith('"') and v.endswith('"') and len(v) > 1:
            v = v[1:-1]
        out[k] = v
    h = out["handle"].lower().lstrip("@")
    h = re.sub(r"[^a-z0-9_]", "", h)
    out["handle"] = h[:15] if h else ""
    for k in ("bio", "location"):
        text = out[k]
        for term in COMPANY_BANLIST:
            text = re.sub(rf"\b{re.escape(term)}\b", "—", text, flags=re.IGNORECASE)
        out[k] = text
    return out


def build_one(pid: str) -> dict | None:
    """Local-side: load context, sample directives, build messages + meta
    needed to call the remote model. Returns None if persona has no usable
    context."""
    from scripts.generate_profile_training_data import (
        PROFILE_SYSTEM_BLOCK,
        build_user_text, deterministic_rng, load_persona_context,
        make_directives, sample_created_at, sample_followers_from_engagement,
        sample_following, sample_statuses, sample_verified,
    )
    ctx = load_persona_context(pid)
    if ctx is None:
        return None
    rng = deterministic_rng(pid + "_profile_lora")  # different seed-string
                                                     # than training-data path
    directives = make_directives(rng, ctx["content_archetype"])
    if ctx["real_audience_size"] is not None:
        followers = ctx["real_audience_size"]
    else:
        followers = sample_followers_from_engagement(rng, ctx["engagement_persona"])
    following = sample_following(rng, followers)
    created = sample_created_at(rng)
    statuses = sample_statuses(rng, followers, created)
    verified = sample_verified(rng, followers, ctx["engagement_persona"])
    user_text = build_user_text(ctx, directives, followers)
    return {
        "pid": pid,
        "ctx": ctx,
        "directives": directives,
        "followers": followers,
        "following": following,
        "created": created.isoformat(),
        "statuses": statuses,
        "verified": verified,
        "messages": [
            {"role": "system", "content": PROFILE_SYSTEM_BLOCK},
            {"role": "user",   "content": user_text},
        ],
        "deterministic_seed": int.from_bytes(pid.encode()[:4], "little"),
    }


@app.local_entrypoint()
def main(limit: int = 0, force: bool = False, temperature: float = 0.8,
         top_p: float = 0.95):
    """Materialize profile.json for every persona in personas_twitter/.

    --limit N         only do first N (smoke testing)
    --force           overwrite existing profile.json
    --temperature 0.8 sampling temperature (default 0.8)
    """
    import datetime as dt
    import json
    import sys
    import time
    from pathlib import Path

    WORKSPACE = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(WORKSPACE))
    from scripts.generate_profile_training_data import (
        PERSONAS_TWITTER_DIR, parse_profile_json,
    )
    from world_context.personas.generate_v3 import (
        generate_persona_fields_from_ctx, load_blended_demo_dist,
    )
    # Load blended demographic distribution once for v3 override path.
    blended_eth, blended_gen = load_blended_demo_dist(alpha=0.5)

    pids = sorted([p.name for p in PERSONAS_TWITTER_DIR.iterdir()
                   if p.is_dir() and (p / "persona.md").exists()])
    if not force:
        pids = [p for p in pids
                if not (PERSONAS_TWITTER_DIR / p / "profile.json").exists()]
    if limit:
        pids = pids[:limit]

    print(f"[profile-lora] materializing {len(pids)} personas "
          f"(temp={temperature}, top_p={top_p})", flush=True)
    if not pids:
        print("[profile-lora] nothing to do — all personas have profile.json. "
              "Use --force to overwrite.", flush=True)
        return

    cls = ProfileLoRA()
    t0 = time.time()
    n_ok = 0
    n_parse_err = 0
    n_skip = 0
    for i, pid in enumerate(pids, 1):
        bundle = build_one(pid)
        if bundle is None:
            n_skip += 1
            continue
        try:
            raw = cls.generate.remote(
                messages=bundle["messages"],
                seed=bundle["deterministic_seed"],
                temperature=temperature, top_p=top_p,
                max_new_tokens=200,
            )
        except Exception as e:
            n_parse_err += 1
            print(f"  [{i:>4}/{len(pids)}] {pid}  REMOTE_ERR {e!r}", flush=True)
            continue
        parsed = parse_profile_json(raw)
        if not parsed or "name" not in parsed:
            n_parse_err += 1
            print(f"  [{i:>4}/{len(pids)}] {pid}  PARSE_ERR  raw={raw[:120]!r}",
                  flush=True)
            continue
        cleaned = clean_profile(parsed)
        # ── v3 wire-in ────────────────────────────────────────────────
        # The LoRA generates a full profile JSON, but its name + handle
        # attractor-collapse (190x Priya Nakamura in the first run). We
        # use the v3 pipeline to OVERRIDE name + handle + demographic
        # while keeping the LoRA's bio + location (where it earns its
        # keep).
        v3 = generate_persona_fields_from_ctx(
            {
                "pid":               pid,
                "persona_md":        bundle["ctx"]["persona_md"],
                "summary":           bundle["ctx"]["summary"],
                "title":             bundle["ctx"]["title"],
                "name_style":        bundle["directives"]["name_style"],
                "handle_style":      bundle["directives"]["handle_style"],
                "content_archetype": bundle["ctx"]["content_archetype"],
                "bio":               cleaned["bio"],
            },
            blended_eth, blended_gen,
        )
        profile = {
            "name":           v3["name"],          # ← v3 override
            "handle":         v3["handle"],        # ← v3 override
            "bio":            cleaned["bio"],      # LoRA output (kept)
            "location":       cleaned["location"], # LoRA output (kept)
            "followers":      bundle["followers"],
            "following":      bundle["following"],
            "verified":       bundle["verified"],
            "created_at":     bundle["created"],
            "statuses_count": bundle["statuses"],
            "avatar_path":    None,
            "_directives":    bundle["directives"],
            "_source":        "profile_qwen7_opus_v3",
            "_content_archetype":   bundle["ctx"]["content_archetype"],
            "_engagement_persona":  bundle["ctx"]["engagement_persona"],
            "_real_audience_used":  bundle["ctx"]["real_audience_size"] is not None,
            "_demographic":         v3["demographic"],
            "_persona_seeds":       v3["persona_seeds"],
            "_topic_hint":          v3["topic_hint"],
            "_pic_type_picked":     v3["pic_type"],
            "_regen_version":       "v3",
        }
        (PERSONAS_TWITTER_DIR / pid / "profile.json").write_text(
            json.dumps(profile, indent=2))
        n_ok += 1
        if i % 25 == 0 or i == len(pids):
            elapsed = time.time() - t0
            rate = i / max(0.1, elapsed)
            eta = (len(pids) - i) / max(0.1, rate)
            print(f"  [{i:>4}/{len(pids)}] {pid}  "
                  f"name={profile['name']!r:<24}  @{profile['handle']:<15}  "
                  f"{rate:.1f}/s  ETA {eta:.0f}s", flush=True)

    elapsed = time.time() - t0
    print()
    print(f"Done. ok={n_ok}/{len(pids)}  parse_err={n_parse_err}  "
          f"skipped={n_skip}  elapsed={elapsed:.0f}s")
    # H100 on Modal is ~$4/hr; report rough compute cost.
    print(f"Compute (~$4/hr H100): ~${(elapsed/3600)*4:.2f}")
