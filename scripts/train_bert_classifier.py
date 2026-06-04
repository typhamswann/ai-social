"""Fine-tune a small BERT model on extracted training JSONL.

Designed for binary classification call sites (phase_b_triage,
phase_b_engagement, voice_check) where the LLM output reduces to a small
number of labels. The trained model gets saved to models/<call_site>_bert/
for the eval harness to load.

Usage:
    # Binary classification on phase_b_triage
    python -m scripts.train_bert_classifier \
        --in data/training/phase_b_triage.jsonl \
        --label-field relevant \
        --out models/phase_b_triage_bert \
        --base distilbert-base-uncased \
        --epochs 4

    # Multi-class (e.g. reply tone)
    python -m scripts.train_bert_classifier \
        --in data/training/reply_tones.jsonl \
        --label-field tone --multi-class \
        --out models/reply_tone_bert

The script auto-uses MPS on Mac, CUDA on Linux, else CPU. With 1.6K rows
DistilBERT trains in 5-10 minutes on MPS.

Output:
  models/<call_site>_bert/                — model weights + tokenizer
  models/<call_site>_bert/metrics.json    — accuracy/F1/precision/recall
  models/<call_site>_bert/disagreements.jsonl — val-set mistakes for review
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _log(msg: str) -> None:
    """Print + flush so progress is visible even when stdout is piped to tail."""
    print(msg, flush=True)
    sys.stdout.flush()


def _device():
    import torch
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _load_rows(jsonl_path: Path) -> list[dict]:
    return [json.loads(l) for l in jsonl_path.read_text().splitlines() if l.strip()]


def _row_to_text(row: dict) -> str:
    """Flatten the messages list into a single string for the encoder."""
    parts = []
    for m in row["messages"]:
        role = m.get("role", "?")
        content = m.get("content", "")
        parts.append(f"[{role.upper()}] {content}")
    return "\n\n".join(parts)


def _augment_text(text: str, rng: random.Random, *,
                   word_dropout_rate: float = 0.05,
                   shuffle_sample_blocks: bool = True) -> str:
    """Light, semantics-preserving augmentation for positive-class replicates.

    Three operations, each applied with mild probability:
      1) Reshuffle the order of "--- target-medium sample ---" / "--- elsewhere
         sample ---" blocks inside the AUTHOR SAMPLES section. The LLM treats
         them as a bag; order doesn't carry signal.
      2) Drop 5% of words at random from non-marker lines. Standard EDA
         augmentation (Wei et al. 2019) — doesn't materially change meaning
         at small rates but does change the token stream the model sees.
      3) (Skipped here) sentence-level shuffle of the post body — too risky
         for narrative content; left out for now.

    Returns a new string. Idempotent if rate=0 and shuffle disabled.
    """
    # Find author-sample blocks delimited by "--- ... sample ---" headers.
    if shuffle_sample_blocks and "--- target-medium sample ---" in text:
        # Split on the markers, keep the markers attached to the body that follows.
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
        # The first "part" is everything before the first sample marker;
        # subsequent parts each start with a sample marker. Shuffle only
        # the sample parts.
        if len(parts) > 2:
            head = parts[0]
            sample_parts = parts[1:]
            rng.shuffle(sample_parts)
            text = head + "\n" + "\n".join(sample_parts)

    if word_dropout_rate > 0:
        # Apply word dropout line by line, skipping marker lines so the
        # structure stays intact.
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


def _row_to_label(row: dict, label_field: str, multi_class: bool,
                    label_map: dict[str, int] | None = None) -> int:
    """Extract the label from the output JSON. For binary, returns 0/1.
    For multi-class, returns index into label_map."""
    try:
        out = json.loads(row["output"])
    except Exception:
        return -1
    value = out.get(label_field)
    if multi_class:
        if label_map is None:
            raise ValueError("label_map required for multi-class")
        return label_map.get(str(value), -1)
    return 1 if bool(value) else 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", type=Path, required=True,
                    help="Training JSONL (from scripts/extract_training_data.py)")
    ap.add_argument("--label-field", required=True,
                    help="Key in the output JSON whose value is the label "
                         "(e.g. 'relevant' for triage, 'verdict' for voice_check).")
    ap.add_argument("--out", type=Path, required=True,
                    help="Output dir for the trained model + tokenizer.")
    ap.add_argument("--base", default="distilbert-base-uncased",
                    help="HuggingFace base model. Default: distilbert-base-uncased "
                         "(66M params). For longer context try answerdotai/ModernBERT-base.")
    ap.add_argument("--multi-class", action="store_true",
                    help="Multi-class classification (default: binary).")
    ap.add_argument("--max-tokens", type=int, default=512,
                    help="Max input tokens. Default 512 (DistilBERT limit).")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--oversample-positive", type=int, default=1,
                    help="Replicate each positive example N times in the "
                         "TRAINING split (val untouched). Default 1 = no "
                         "oversampling. >1 enables light text augmentation "
                         "per replicate so copies aren't identical.")
    args = ap.parse_args()
    run_training(args)


def run_training(args) -> dict:
    """Body of the training loop, callable from both the CLI main() and the
    Modal wrapper. Takes an argparse.Namespace-like object — also accepts
    a plain SimpleNamespace from Modal."""
    # Lazy heavy imports
    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from torch.optim import AdamW
    import numpy as np
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = _device()
    _log(f"device: {device}")

    rows = _load_rows(args.inp)
    if not rows:
        _log(f"ERR: no rows in {args.inp}")
        return

    # Discover labels for multi-class
    label_map: dict[str, int] | None = None
    if args.multi_class:
        seen = set()
        for r in rows:
            try:
                out = json.loads(r["output"])
                v = out.get(args.label_field)
                if v is not None:
                    seen.add(str(v))
            except Exception:
                continue
        label_map = {v: i for i, v in enumerate(sorted(seen))}
        _log(f"label_map ({len(label_map)} classes): {label_map}")

    # Build (text, label) pairs
    examples = []
    for r in rows:
        text = _row_to_text(r)
        label = _row_to_label(r, args.label_field, args.multi_class, label_map)
        if label < 0:
            continue
        examples.append({"text": text, "label": label, "row": r})
    _log(f"total examples: {len(examples)}")

    # Class balance
    from collections import Counter
    label_counts = Counter(e["label"] for e in examples)
    _log(f"class balance: {dict(label_counts)}")

    # Train/val split (stratified by label)
    rng.shuffle(examples)
    by_label: dict[int, list] = {}
    for e in examples:
        by_label.setdefault(e["label"], []).append(e)
    train, val = [], []
    for lbl, items in by_label.items():
        n_val = int(len(items) * args.val_frac)
        val.extend(items[:n_val])
        train.extend(items[n_val:])

    # Positive oversampling with light augmentation. Each positive in the
    # TRAINING set is replicated (N-1) additional times with augmentation
    # applied per replicate. Val set is untouched so metrics stay honest.
    if args.oversample_positive > 1 and not args.multi_class:
        positives = [e for e in train if e["label"] == 1]
        for _ in range(args.oversample_positive - 1):
            for e in positives:
                aug_rng = random.Random(rng.random())
                aug = dict(e)
                aug["text"] = _augment_text(e["text"], aug_rng)
                aug["_is_aug"] = True
                train.append(aug)
        n_pos_now = sum(1 for e in train if e["label"] == 1)
        _log(f"oversampled positives in train: 102 → {n_pos_now} "
             f"(replicated {args.oversample_positive}x with augmentation)")

    rng.shuffle(train); rng.shuffle(val)
    _log(f"train: {len(train)}  val: {len(val)}")

    # Tokenize
    _log(f"loading tokenizer + model: {args.base}")
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    n_labels = len(label_map) if label_map else 2
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base, num_labels=n_labels,
    )
    # DeBERTa-v3 + MPS produces NaN losses under default mixed precision.
    # Forcing fp32 fixes it. Costs ~30% throughput but reliable.
    if device == "mps":
        model = model.to(torch.float32)
    model = model.to(device)

    class TxtDataset(Dataset):
        def __init__(self, data):
            self.data = data
        def __len__(self):
            return len(self.data)
        def __getitem__(self, i):
            e = self.data[i]
            enc = tokenizer(
                e["text"], truncation=True, max_length=args.max_tokens,
                padding="max_length", return_tensors="pt",
            )
            return {
                "input_ids": enc["input_ids"].squeeze(0),
                "attention_mask": enc["attention_mask"].squeeze(0),
                "label": torch.tensor(e["label"], dtype=torch.long),
            }

    train_loader = DataLoader(TxtDataset(train), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(TxtDataset(val), batch_size=args.batch_size, shuffle=False)

    # Class-balanced loss for imbalanced binary case
    if not args.multi_class:
        n0 = label_counts.get(0, 1)
        n1 = label_counts.get(1, 1)
        total = n0 + n1
        # Inverse frequency weights
        w0 = total / (2 * n0)
        w1 = total / (2 * n1)
        class_weights = torch.tensor([w0, w1], dtype=torch.float).to(device)
        _log(f"class weights: [{w0:.2f}, {w1:.2f}]")
    else:
        class_weights = None

    optimizer = AdamW(model.parameters(), lr=args.lr)
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights)

    n_batches_train = len(train_loader)
    _log(f"\ntraining {args.epochs} epochs on {len(train)} examples, "
         f"{n_batches_train} batches/epoch, batch={args.batch_size}, lr={args.lr}")
    best_f1 = -1.0
    args.out.mkdir(parents=True, exist_ok=True)

    overall_start = time.time()
    total_batches_seen = 0
    total_batches_target = args.epochs * n_batches_train

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        epoch_start = time.time()
        for i, batch in enumerate(train_loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            outputs = model(input_ids=batch["input_ids"],
                            attention_mask=batch["attention_mask"])
            # Force fp32 for loss — DeBERTa-v3 on MPS returns fp16 logits
            # which clashes with our fp32 class_weights tensor.
            loss = loss_fn(outputs.logits.float(), batch["label"])
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            total_batches_seen += 1
            # Per-batch progress every 5 batches (or first batch)
            if i == 0 or (i + 1) % 5 == 0 or i == n_batches_train - 1:
                elapsed = time.time() - overall_start
                rate = total_batches_seen / max(0.1, elapsed)
                remaining = (total_batches_target - total_batches_seen) / max(0.1, rate)
                _log(f"  epoch {epoch+1}/{args.epochs}  batch {i+1}/{n_batches_train}  "
                     f"loss={loss.item():.4f}  "
                     f"{rate:.1f} batch/s  ETA={remaining:.0f}s")
        avg_train = total_loss / max(1, n_batches_train)

        # Eval
        model.eval()
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                outputs = model(input_ids=batch["input_ids"],
                                attention_mask=batch["attention_mask"])
                preds = outputs.logits.argmax(dim=-1)
                all_preds.extend(preds.cpu().tolist())
                all_labels.extend(batch["label"].cpu().tolist())
        acc = accuracy_score(all_labels, all_preds)
        # F1: binary uses positive-class F1; multi uses macro
        avg_method = "binary" if n_labels == 2 else "macro"
        prec, rec, f1, _ = precision_recall_fscore_support(
            all_labels, all_preds, average=avg_method, zero_division=0,
        )
        _log(f"epoch {epoch+1}/{args.epochs}  loss={avg_train:.4f}  "
              f"val_acc={acc:.3f}  P={prec:.3f}  R={rec:.3f}  F1={f1:.3f}")
        if f1 > best_f1:
            best_f1 = f1
            _log(f"  → new best F1, saving to {args.out}")
            model.save_pretrained(args.out)
            tokenizer.save_pretrained(args.out)

    # Final eval + disagreement dump
    model = AutoModelForSequenceClassification.from_pretrained(args.out).to(device)
    model.eval()
    disagreements = []
    final_preds = []
    final_labels = []
    with torch.no_grad():
        for i, e in enumerate(val):
            enc = tokenizer(e["text"], truncation=True, max_length=args.max_tokens,
                            return_tensors="pt").to(device)
            outputs = model(**enc)
            probs = torch.softmax(outputs.logits, dim=-1).squeeze(0).cpu().tolist()
            pred = int(outputs.logits.argmax(dim=-1).item())
            gold = e["label"]
            final_preds.append(pred)
            final_labels.append(gold)
            if pred != gold:
                disagreements.append({
                    "persona_id": e["row"].get("persona_id"),
                    "item_id": e["row"].get("item_id"),
                    "gold": gold, "pred": pred, "probs": probs,
                    "text_preview": e["text"][:400],
                })

    avg_method = "binary" if n_labels == 2 else "macro"
    acc = accuracy_score(final_labels, final_preds)
    prec, rec, f1, _ = precision_recall_fscore_support(
        final_labels, final_preds, average=avg_method, zero_division=0,
    )
    cm = confusion_matrix(final_labels, final_preds).tolist()
    metrics = {
        "call_site_input": str(args.inp),
        "base_model": args.base,
        "n_train": len(train), "n_val": len(val),
        "accuracy": acc, "precision": prec, "recall": rec, "f1": f1,
        "confusion_matrix": cm,
        "label_map": label_map,
        "class_balance": dict(label_counts),
        "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
    }
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    with (args.out / "disagreements.jsonl").open("w") as f:
        for d in disagreements:
            f.write(json.dumps(d) + "\n")
    _log("\n=== FINAL ===")
    _log(f"  accuracy: {acc:.3f}")
    _log(f"  precision: {prec:.3f}")
    _log(f"  recall: {rec:.3f}")
    _log(f"  F1: {f1:.3f}")
    _log(f"  confusion_matrix: {cm}")
    _log(f"  metrics → {args.out / 'metrics.json'}")
    _log(f"  disagreements ({len(disagreements)}) → {args.out / 'disagreements.jsonl'}")


if __name__ == "__main__":
    main()
