"""Upload the merged bf16 Qwen14B model from Modal Volume to HuggingFace Hub.

We have the merged model at /models/persona_qwen14_sonnet_v1_bf16/ on
Modal Volume `ai-social-models`. RunPod's vLLM can pull from HF Hub directly
but can't see Modal Volumes. So we proxy the model through HF Hub.

This is cheaper than running the merge on RunPod from scratch (would need to
download base Qwen, apply LoRA, then serve) because:
  - Modal data center → HF: fast egress
  - Done once, reused for all future RunPod runs

Run:
    HF_TOKEN=hf_... \\
    .venv/bin/modal run --detach scripts/upload_merged_to_hf_modal.py
"""
from __future__ import annotations

import modal

app = modal.App("ai-social-upload-merged-to-hf")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "huggingface_hub==0.26.5",
        "hf_transfer==0.1.8",  # 10x faster upload
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
)

MODELS_VOLUME = modal.Volume.from_name("ai-social-models", create_if_missing=True)


@app.function(
    image=image,
    volumes={"/models": MODELS_VOLUME},
    timeout=3600,
    cpu=4,
    memory=8192,
)
def upload(
    local_tag: str,
    repo_id: str,
    hf_token: str,
    private: bool = True,
) -> dict:
    import sys, time
    from pathlib import Path

    def _log(msg):
        print(msg, flush=True); sys.stdout.flush()

    from huggingface_hub import HfApi

    local_path = Path(f"/models/{local_tag}")
    if not local_path.exists():
        raise SystemExit(f"local model not found: {local_path}")
    sizes = [p.stat().st_size for p in local_path.glob("**/*") if p.is_file()]
    total_mb = sum(sizes) / 1024 / 1024
    _log(f"local model: {local_path}  {len(sizes)} files  {total_mb:.0f} MB")

    api = HfApi(token=hf_token)
    _log(f"creating repo {repo_id} (private={private})…")
    api.create_repo(repo_id, private=private, repo_type="model", exist_ok=True)

    _log(f"uploading via hf_transfer…")
    t0 = time.time()
    api.upload_folder(
        folder_path=str(local_path),
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"upload {local_tag}",
    )
    elapsed = time.time() - t0
    _log(f"upload done in {elapsed:.0f}s ({total_mb / max(0.1, elapsed):.1f} MB/s)")
    return {"repo_id": repo_id, "total_mb": round(total_mb, 1),
            "upload_secs": round(elapsed, 1)}


@app.local_entrypoint()
def main(
    local_tag: str = "persona_qwen14_sonnet_v1_bf16",
    repo_id: str = "tphamswa/persona_qwen14_sonnet_v1_bf16",
):
    import os
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        raise SystemExit("HF_TOKEN must be set")
    print(f"[Modal] upload {local_tag} -> {repo_id}")
    meta = upload.remote(local_tag=local_tag, repo_id=repo_id, hf_token=hf_token)
    print("\n=== upload complete ===")
    for k, v in meta.items():
        print(f"  {k}: {v}")
