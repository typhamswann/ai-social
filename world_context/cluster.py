"""
Topic-cluster pass — runs HDBSCAN over items.embedding and writes cluster IDs + Cerebras-
labeled human topic names back to items.topic_tags.

Stage 1 §4.5 gate: ≥12 distinct clusters with ≥200 items each.

Run order:
  1. python -m world_context.embed     (writes embeddings)
  2. python -m world_context.cluster   (this module)

Output:
  - items.topic_tags = JSON {"cluster_ids": [int], "labels": [str]}
  - data/eval/clusters.json with summary statistics

Algorithm:
  1. Load embeddings + items
  2. Reduce dimensionality with UMAP (3072 → 50) for HDBSCAN performance
  3. Cluster with HDBSCAN (min_cluster_size tuned to target ≥12 clusters of ≥200)
  4. Sample 5 representative items per cluster → label via Cerebras / Gemini Flash
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import config, storage
from .config import EVAL_DIR


def _load_embedded_items(con) -> tuple[list[str], np.ndarray, list[tuple[str | None, str | None, str]]]:
    """Returns (item_ids, embeddings, [(title, body_snippet, source_id)])."""
    rows = con.execute(
        "SELECT i.item_id, e.embedding, i.title, i.body, i.source_id "
        "FROM items i JOIN item_embeddings e ON i.item_id = e.item_id"
    ).fetchall()
    if not rows:
        return [], np.zeros((0, 0)), []
    ids = [r[0] for r in rows]
    vectors = np.array([list(r[1]) for r in rows], dtype=np.float32)
    meta = [(r[2], (r[3] or "")[:300], r[4]) for r in rows]
    return ids, vectors, meta


def _reduce_dim(vectors: np.ndarray, target_dim: int = 50) -> np.ndarray:
    """UMAP if available (best for clustering); else PCA. The prompt cares about realism
    of the cluster output more than algorithm — UMAP preserves local structure better."""
    n_samples = vectors.shape[0]
    if n_samples < 5:
        return vectors
    target_dim = min(target_dim, n_samples - 1)
    try:
        from umap import UMAP
        return UMAP(n_components=target_dim, n_neighbors=15, min_dist=0.0,
                    metric="cosine", random_state=42).fit_transform(vectors)
    except ImportError:
        from sklearn.decomposition import TruncatedSVD
        return TruncatedSVD(n_components=target_dim, random_state=42).fit_transform(vectors)


def _run_hdbscan(vectors: np.ndarray, min_cluster_size: int = 50) -> np.ndarray:
    from hdbscan import HDBSCAN
    clusterer = HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=10,
        cluster_selection_epsilon=0.0,
        cluster_selection_method="eom",
        metric="euclidean",
    )
    labels = clusterer.fit_predict(vectors)
    return labels


def _label_clusters(meta: list[tuple], labels: np.ndarray, samples_per_cluster: int = 8) -> dict[int, str]:
    """Cerebras-tag each cluster with a short human label, using sample titles+bodies."""
    out: dict[int, str] = {}
    cfg = config.settings()
    api_key = cfg.cerebras_api_key or cfg.gemini_api_key
    if not api_key:
        # No model available — fall back to a top-token heuristic
        return _label_clusters_fallback(meta, labels)

    # Cerebras model name varies; default to Gemini Flash (also free-tier-friendly) since
    # it has a stable endpoint. Override by setting USE_CEREBRAS=1 if you want llama.
    use_cerebras = bool(cfg.cerebras_api_key) and os.environ.get("USE_CEREBRAS") == "1"
    import httpx
    cluster_to_indices: dict[int, list[int]] = {}
    for i, lab in enumerate(labels):
        if lab == -1:
            continue
        cluster_to_indices.setdefault(int(lab), []).append(i)

    print(f"Labeling {len(cluster_to_indices)} clusters via {'Cerebras' if use_cerebras else 'Gemini'}…")
    for cid, indices in cluster_to_indices.items():
        # Sample diverse items
        np.random.seed(cid)
        sample_idx = np.random.choice(indices, size=min(samples_per_cluster, len(indices)), replace=False)
        samples = []
        for idx in sample_idx:
            t, b, sid = meta[idx]
            line = f"({sid}) {(t or '').strip()[:100]} — {b.strip()[:120]}"
            samples.append(line)
        prompt = (
            "Below are 8 representative items from one topic cluster. "
            "Return a 2-5 word topic label that captures their common subject. "
            "Just the label — no quotes, no explanation.\n\n" + "\n".join(samples)
        )
        try:
            label = _call_label_model(prompt, use_cerebras)
            out[cid] = label.strip().strip('"').strip("'")[:80]
        except Exception as e:
            print(f"  cluster {cid}: label call failed ({e!r}); falling back")
            out[cid] = _heuristic_label(meta, indices)
    return out


def _call_label_model(prompt: str, use_cerebras: bool) -> str:
    import httpx
    cfg = config.settings()
    if use_cerebras:
        r = httpx.post(
            "https://api.cerebras.ai/v1/chat/completions",
            headers={"Authorization": f"Bearer {cfg.cerebras_api_key}", "Content-Type": "application/json"},
            json={
                "model": "llama-3.3-70b",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 30,
                "temperature": 0.1,
            },
            timeout=30,
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]
    else:
        r = httpx.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={cfg.gemini_api_key}",
            json={"contents": [{"parts": [{"text": prompt}]}],
                  "generationConfig": {"maxOutputTokens": 30, "temperature": 0.1}},
            timeout=30,
        )
        r.raise_for_status()
        return r.json()["candidates"][0]["content"]["parts"][0]["text"]


def _heuristic_label(meta: list[tuple], indices: list[int]) -> str:
    """Top-frequency tokens from titles. Coarse but deterministic."""
    from collections import Counter
    import re
    words: Counter[str] = Counter()
    stopwords = set("the a an of in to for and or on with at from by it is are was were this that these those".split())
    for idx in indices:
        title = (meta[idx][0] or "")
        for tok in re.findall(r"[A-Za-z][A-Za-z\-']+", title.lower()):
            if len(tok) >= 3 and tok not in stopwords:
                words[tok] += 1
    top = [w for w, _ in words.most_common(3)]
    return " ".join(top) if top else "untitled cluster"


def _label_clusters_fallback(meta, labels) -> dict[int, str]:
    out: dict[int, str] = {}
    cluster_to_indices: dict[int, list[int]] = {}
    for i, lab in enumerate(labels):
        if lab == -1:
            continue
        cluster_to_indices.setdefault(int(lab), []).append(i)
    for cid, indices in cluster_to_indices.items():
        out[cid] = _heuristic_label(meta, indices)
    return out


def run_cluster(*, min_cluster_size: int = 50, dim: int = 50,
                label: bool = True, write: bool = True) -> dict:
    storage.init_schema()
    with storage.connect() as con:
        ids, vectors, meta = _load_embedded_items(con)
        if not ids:
            print("No embedded items.")
            return {"blocked": "no embeddings — run embed.py first"}
        print(f"Loaded {len(ids)} embeddings (dim={vectors.shape[1]})")

        print(f"Reducing to {dim}d…")
        reduced = _reduce_dim(vectors, target_dim=dim)
        print(f"Clustering with HDBSCAN(min_cluster_size={min_cluster_size})…")
        labels = _run_hdbscan(reduced, min_cluster_size=min_cluster_size)

        n_clusters = len({int(l) for l in labels if l != -1})
        n_noise = int((labels == -1).sum())
        sizes = Counter(int(l) for l in labels if l != -1)
        print(f"Found {n_clusters} clusters; {n_noise} noise items ({n_noise/len(labels)*100:.1f}%)")
        print(f"Top 12 clusters by size:")
        for cid, count in sizes.most_common(12):
            print(f"  cluster {cid}: {count}")

        cluster_labels: dict[int, str] = {}
        if label and n_clusters > 0:
            cluster_labels = _label_clusters(meta, labels, samples_per_cluster=8)
            for cid, lab in list(cluster_labels.items())[:12]:
                print(f"  '{lab}'  (cluster {cid}, {sizes[cid]} items)")

        if write:
            print("Writing topic_tags…")
            for item_id, cluster_id in zip(ids, labels):
                cid = int(cluster_id)
                tags_obj = {
                    "cluster_ids": [cid] if cid != -1 else [],
                    "labels": [cluster_labels[cid]] if cid in cluster_labels else [],
                }
                con.execute(
                    "UPDATE items SET topic_tags = ? WHERE item_id = ?",
                    [json.dumps(tags_obj), item_id],
                )
            con.commit()
            EVAL_DIR.mkdir(parents=True, exist_ok=True)
            (EVAL_DIR / "clusters.json").write_text(json.dumps({
                "computed_at": datetime.now(timezone.utc).isoformat(),
                "n_items": len(ids),
                "n_clusters": n_clusters,
                "n_noise": n_noise,
                "sizes": dict(sizes),
                "labels": cluster_labels,
            }, indent=2, default=str))

        return {"n_clusters": n_clusters, "n_noise": n_noise, "labels": cluster_labels,
                "sizes": dict(sizes)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-cluster-size", type=int, default=50)
    parser.add_argument("--dim", type=int, default=50)
    parser.add_argument("--no-label", action="store_true", help="Skip Cerebras/Gemini labeling")
    parser.add_argument("--no-write", action="store_true", help="Don't write topic_tags back")
    args = parser.parse_args()
    run_cluster(min_cluster_size=args.min_cluster_size, dim=args.dim,
                label=not args.no_label, write=not args.no_write)


if __name__ == "__main__":
    main()
