"""Run scripts/train_bert_classifier on a Modal T4 GPU.

Why: Mac MPS hits DeBERTa-v3 numerical bugs (NaN losses) and is 5-10× slower
than a T4 anyway. Modal makes the GPU iteration loop near-free for our
workload (~2 min × $0.40/hr × $0.00164/s = $0.013/experiment).

One-time setup (you do this yourself, requires browser auth):
    .venv/bin/modal token new

Then run:
    .venv/bin/modal run scripts/train_bert_modal.py \\
        --in data/training/phase_b_triage.jsonl \\
        --label-field relevant \\
        --base microsoft/deberta-v3-small \\
        --epochs 4 \\
        --oversample 5 \\
        --out-tag deberta_oversample5

After training: model + metrics live on the Modal volume named
'ai-social-models'. Download to local with:
    .venv/bin/modal volume get ai-social-models <out-tag> ./models/<out-tag>

Then run the existing eval harness against the local copy:
    .venv/bin/python -m scripts.eval_classifier \\
        --in data/training/phase_b_triage.jsonl \\
        --model local-bert/models/<out-tag>
"""
from __future__ import annotations

from types import SimpleNamespace

import modal

# ── Modal app + image ─────────────────────────────────────────────────────────
# T4 is the right tier: $0.40/hr, plenty for DistilBERT / DeBERTa-v3-small.
# A10G for 2× speed at 2× cost when iterating fast. A100 only worth it for
# larger backbones (ModernBERT-large, full DeBERTa-v3-base).

app = modal.App("ai-social-train")

image = (
    modal.Image.debian_slim(python_version="3.13")
    .pip_install(
        "torch>=2.5",
        "transformers>=4.40",
        "tokenizers>=0.20",
        "sentencepiece",
        "scikit-learn",
        "numpy",
    )
)

# Persistent volume for trained models so each experiment's output sticks
# around for later download / eval.
MODELS_VOLUME = modal.Volume.from_name("ai-social-models", create_if_missing=True)


@app.function(
    gpu="H100",
    image=image,
    volumes={"/models": MODELS_VOLUME},
    timeout=1800,
)
def train_remote(
    training_jsonl_bytes: bytes,
    label_field: str,
    base: str,
    out_tag: str,
    multi_class: bool = False,
    max_tokens: int = 512,
    batch_size: int = 64,  # H100 fits much bigger batches than T4
    epochs: int = 4,
    lr: float = 2e-5,
    val_frac: float = 0.2,
    seed: int = 42,
    oversample_positive: int = 1,
    augment: bool = True,
    word_dropout_rate: float = 0.05,
    warmup_frac: float = 0.05,
    grad_clip: float = 1.0,
    use_class_weights: bool = True,
) -> dict:
    """Run training inside Modal. Writes model + metrics to the volume at
    /models/<out_tag>/. Returns metrics dict."""
    import io
    import json
    import os
    import sys
    from pathlib import Path

    # Materialize training data inside the container
    work_dir = Path("/tmp/work")
    work_dir.mkdir(parents=True, exist_ok=True)
    in_path = work_dir / "train.jsonl"
    in_path.write_bytes(training_jsonl_bytes)

    out_path = Path(f"/models/{out_tag}")
    out_path.mkdir(parents=True, exist_ok=True)

    # Build an argparse-compatible namespace and call run_training directly.
    # We inline the body of run_training rather than importing from the local
    # repo (the Modal image doesn't have our project code mounted).
    args = SimpleNamespace(
        inp=in_path,
        label_field=label_field,
        out=out_path,
        base=base,
        multi_class=multi_class,
        max_tokens=max_tokens,
        batch_size=batch_size,
        epochs=epochs,
        lr=lr,
        val_frac=val_frac,
        seed=seed,
        oversample_positive=oversample_positive,
    )

    # ── Inlined run_training body ────────────────────────────────────────────
    import hashlib
    import random
    import time
    from collections import Counter
    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from torch.optim import AdamW
    import numpy as np
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

    def _log(msg):
        print(msg, flush=True); sys.stdout.flush()

    def _row_to_text(row):
        parts = []
        for m in row["messages"]:
            role = m.get("role", "?")
            content = m.get("content", "")
            parts.append(f"[{role.upper()}] {content}")
        return "\n\n".join(parts)

    def _row_to_label(row, label_field, multi_class, label_map=None):
        try:
            out = json.loads(row["output"])
        except Exception:
            return -1
        value = out.get(label_field)
        if multi_class:
            if label_map is None:
                raise ValueError("label_map required")
            return label_map.get(str(value), -1)
        return 1 if bool(value) else 0

    def _augment_text(text, rng, *, word_dropout_rate: float = 0.05, shuffle_sample_blocks: bool = True):
        if shuffle_sample_blocks and "--- target-medium sample ---" in text:
            parts = []
            cur_block = []
            for line in text.split("\n"):
                if line.startswith("--- ") and line.endswith(" sample ---"):
                    if cur_block:
                        parts.append("\n".join(cur_block))
                    cur_block = [line]
                else:
                    cur_block.append(line)
            if cur_block:
                parts.append("\n".join(cur_block))
            if len(parts) > 2:
                head = parts[0]
                sample_parts = parts[1:]
                rng.shuffle(sample_parts)
                text = head + "\n" + "\n".join(sample_parts)
        if word_dropout_rate > 0:
            out_lines = []
            for line in text.split("\n"):
                if line.startswith("--- ") or line.startswith("[SYSTEM]") or \
                        line.startswith("[USER]") or line.startswith("GENRE") or \
                        line.startswith("CANDIDATE POST") or line.startswith("PLATFORM"):
                    out_lines.append(line)
                    continue
                tokens = line.split(" ")
                if len(tokens) < 8:
                    out_lines.append(line)
                    continue
                kept = [t for t in tokens if rng.random() > word_dropout_rate]
                out_lines.append(" ".join(kept) if kept else line)
            text = "\n".join(out_lines)
        return text

    rng = random.Random(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _log(f"device: {device}  base: {base}")

    rows = [json.loads(l) for l in in_path.read_text().splitlines() if l.strip()]
    _log(f"rows: {len(rows)}")

    label_map = None
    if multi_class:
        seen = set()
        for r in rows:
            try:
                out = json.loads(r["output"])
                v = out.get(label_field)
                if v is not None:
                    seen.add(str(v))
            except Exception:
                continue
        label_map = {v: i for i, v in enumerate(sorted(seen))}
        _log(f"label_map: {label_map}")

    examples = []
    for r in rows:
        text = _row_to_text(r)
        label = _row_to_label(r, label_field, multi_class, label_map)
        if label < 0:
            continue
        examples.append({"text": text, "label": label, "row": r})

    label_counts = Counter(e["label"] for e in examples)
    _log(f"class balance: {dict(label_counts)}")

    rng.shuffle(examples)
    by_label = {}
    for e in examples:
        by_label.setdefault(e["label"], []).append(e)
    train, val = [], []
    for lbl, items in by_label.items():
        n_val = int(len(items) * val_frac)
        val.extend(items[:n_val])
        train.extend(items[n_val:])

    if oversample_positive > 1 and not multi_class:
        positives = [e for e in train if e["label"] == 1]
        for _ in range(oversample_positive - 1):
            for e in positives:
                aug_rng = random.Random(rng.random())
                aug = dict(e)
                if augment:
                    aug["text"] = _augment_text(
                        e["text"], aug_rng, word_dropout_rate=word_dropout_rate,
                    )
                # else: pure replication (test whether augmentation matters)
                train.append(aug)
        aug_label = "with augment" if augment else "pure replication"
        _log(f"oversampled positives: {len([e for e in train if e['label']==1])} "
             f"(rep={oversample_positive}x, {aug_label})")

    rng.shuffle(train); rng.shuffle(val)
    _log(f"train: {len(train)}  val: {len(val)}")

    tokenizer = AutoTokenizer.from_pretrained(base)
    n_labels = len(label_map) if label_map else 2
    model = AutoModelForSequenceClassification.from_pretrained(
        base, num_labels=n_labels,
    ).to(device)

    class TxtDataset(Dataset):
        def __init__(self, data):
            self.data = data
        def __len__(self):
            return len(self.data)
        def __getitem__(self, i):
            e = self.data[i]
            enc = tokenizer(e["text"], truncation=True, max_length=max_tokens,
                            padding="max_length", return_tensors="pt")
            return {
                "input_ids": enc["input_ids"].squeeze(0),
                "attention_mask": enc["attention_mask"].squeeze(0),
                "label": torch.tensor(e["label"], dtype=torch.long),
            }

    train_loader = DataLoader(TxtDataset(train), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TxtDataset(val), batch_size=batch_size, shuffle=False)

    if not multi_class and use_class_weights:
        n0 = label_counts.get(0, 1); n1 = label_counts.get(1, 1)
        total = n0 + n1
        class_weights = torch.tensor([total/(2*n0), total/(2*n1)], dtype=torch.float).to(device)
        _log(f"class weights: {class_weights.tolist()}")
    else:
        class_weights = None
        _log("class weights: disabled")

    optimizer = AdamW(model.parameters(), lr=lr)
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights)

    n_batches = len(train_loader)
    _log(f"training {epochs} epochs, {n_batches} batches/epoch")

    # Warmup + gradient clipping. Configurable via flags.
    from transformers import get_linear_schedule_with_warmup
    total_steps = n_batches * epochs
    n_warmup = max(20, int(warmup_frac * total_steps))
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=n_warmup, num_training_steps=total_steps,
    )
    _log(f"warmup steps: {n_warmup}/{total_steps}; gradient clipping at {grad_clip}")
    best_f1 = -1.0
    overall_start = time.time()

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for i, batch in enumerate(train_loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            outputs = model(input_ids=batch["input_ids"],
                            attention_mask=batch["attention_mask"])
            loss = loss_fn(outputs.logits.float(), batch["label"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()
            if i == 0 or (i + 1) % 10 == 0 or i == n_batches - 1:
                rate = ((epoch * n_batches) + i + 1) / max(0.1, time.time() - overall_start)
                _log(f"  epoch {epoch+1}/{epochs}  batch {i+1}/{n_batches}  "
                     f"loss={loss.item():.4f}  {rate:.1f} batch/s")

        # Eval
        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                outputs = model(input_ids=batch["input_ids"],
                                attention_mask=batch["attention_mask"])
                preds = outputs.logits.argmax(dim=-1)
                all_preds.extend(preds.cpu().tolist())
                all_labels.extend(batch["label"].cpu().tolist())
        avg_method = "binary" if n_labels == 2 else "macro"
        acc = accuracy_score(all_labels, all_preds)
        prec, rec, f1, _ = precision_recall_fscore_support(
            all_labels, all_preds, average=avg_method, zero_division=0,
        )
        _log(f"epoch {epoch+1}/{epochs}  val_acc={acc:.3f}  P={prec:.3f}  R={rec:.3f}  F1={f1:.3f}")
        if f1 > best_f1:
            best_f1 = f1
            model.save_pretrained(out_path)
            tokenizer.save_pretrained(out_path)
            _log(f"  → saved best (F1={f1:.3f})")
            MODELS_VOLUME.commit()  # Flush to volume

    # Final eval
    model = AutoModelForSequenceClassification.from_pretrained(out_path).to(device)
    model.eval()
    final_preds, final_labels = [], []
    disagreements = []
    with torch.no_grad():
        for e in val:
            enc = tokenizer(e["text"], truncation=True, max_length=max_tokens,
                            return_tensors="pt").to(device)
            outputs = model(**enc)
            pred = int(outputs.logits.argmax(dim=-1).item())
            gold = e["label"]
            final_preds.append(pred); final_labels.append(gold)
            if pred != gold:
                disagreements.append({
                    "persona_id": e["row"].get("persona_id"),
                    "item_id": e["row"].get("item_id"),
                    "gold": gold, "pred": pred,
                    "text_preview": e["text"][:400],
                })

    acc = accuracy_score(final_labels, final_preds)
    prec, rec, f1, _ = precision_recall_fscore_support(
        final_labels, final_preds, average=("binary" if n_labels == 2 else "macro"),
        zero_division=0,
    )
    cm = confusion_matrix(final_labels, final_preds).tolist()
    metrics = {
        "base_model": base, "n_train": len(train), "n_val": len(val),
        "accuracy": acc, "precision": prec, "recall": rec, "f1": f1,
        "confusion_matrix": cm, "label_map": label_map,
        "class_balance": dict(label_counts),
        "epochs": epochs, "batch_size": batch_size, "lr": lr,
        "oversample_positive": oversample_positive,
    }
    (out_path / "metrics.json").write_text(json.dumps(metrics, indent=2))
    with (out_path / "disagreements.jsonl").open("w") as f:
        for d in disagreements:
            f.write(json.dumps(d) + "\n")
    MODELS_VOLUME.commit()
    _log(f"FINAL  acc={acc:.3f}  P={prec:.3f}  R={rec:.3f}  F1={f1:.3f}  cm={cm}")
    return metrics


@app.local_entrypoint()
def main(
    in_path: str,
    label_field: str = "relevant",
    out_tag: str = "phase_b_triage_default",
    base: str = "distilbert-base-uncased",
    epochs: int = 4,
    oversample: int = 1,
    batch_size: int = 64,
    lr: float = 2e-5,
    multi_class: bool = False,
    augment: bool = True,
    word_dropout_rate: float = 0.05,
    warmup_frac: float = 0.05,
    grad_clip: float = 1.0,
    max_tokens: int = 512,
    use_class_weights: bool = True,
):
    """Local CLI entry. Reads the JSONL, sends it to the Modal function on H100."""
    from pathlib import Path
    p = Path(in_path)
    if not p.exists():
        raise SystemExit(f"input not found: {in_path}")
    data = p.read_bytes()
    print(f"[H100] sending {len(data):,} bytes  base={base} oversample={oversample}x "
          f"epochs={epochs} lr={lr} bs={batch_size} augment={augment} "
          f"use_class_weights={use_class_weights}")
    metrics = train_remote.remote(
        training_jsonl_bytes=data,
        label_field=label_field,
        base=base,
        out_tag=out_tag,
        multi_class=multi_class,
        epochs=epochs,
        oversample_positive=oversample,
        batch_size=batch_size,
        lr=lr,
        augment=augment,
        word_dropout_rate=word_dropout_rate,
        warmup_frac=warmup_frac,
        grad_clip=grad_clip,
        max_tokens=max_tokens,
        use_class_weights=use_class_weights,
    )
    print()
    print("=== Modal training complete ===")
    print(f"  out_tag:  {out_tag}")
    print(f"  metrics:  {metrics}")
    print()
    print(f"To download the model:")
    print(f"  modal volume get ai-social-models {out_tag} ./models/")
