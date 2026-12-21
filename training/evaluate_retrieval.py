"""
ArabicDoc Intelligence — Retrieval Evaluation Harness (Baseline & Fine-Tuned)
=============================================================================
Evaluates any SentenceTransformer model (paired with its matching tokenizer) on
`training/data/val_pairs.jsonl` or `training/data/test_pairs.jsonl`.

Computes exact information-retrieval metrics:
  - Recall@1
  - Recall@3
  - Recall@5
  - MRR@10 (Mean Reciprocal Rank @ 10)
  - Average Query Latency (ms)

Usage:
    python training/evaluate_retrieval.py \
        --model models/paraphrase-multilingual-MiniLM-L12-v2 \
        --eval-file training/data/test_pairs.jsonl \
        --output training/reports/baseline_metrics.json
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_BASE_MODEL = str(PROJECT_ROOT / "models" / "paraphrase-multilingual-MiniLM-L12-v2")
DEFAULT_EVAL_FILE = str(PROJECT_ROOT / "training" / "data" / "test_pairs.jsonl")
DEFAULT_OUTPUT = str(PROJECT_ROOT / "training" / "reports" / "baseline_metrics.json")


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def evaluate_model_on_pairs(
    model: SentenceTransformer,
    eval_pairs: List[Dict[str, Any]],
    model_label: str = "",
    batch_size: int = 32,
    measure_single_query_latency: bool = True,
) -> Dict[str, Any]:
    """
    Encode all unique candidate passages in `eval_pairs`, then rank them per query
    by cosine similarity and compute Recall@1, Recall@3, Recall@5, MRR@10, and latency.
    """
    if not eval_pairs:
        raise ValueError("Evaluation pair list is empty.")

    # Build deduplicated passage corpus for this split
    corpus_texts: List[str] = []
    passage_to_idx: Dict[str, int] = {}
    gold_indices: List[int] = []
    queries: List[str] = []

    for row in eval_pairs:
        passage = row["positive_passage"]
        if passage not in passage_to_idx:
            passage_to_idx[passage] = len(corpus_texts)
            corpus_texts.append(passage)
        gold_indices.append(passage_to_idx[passage])
        queries.append(row["query"])

    # Encode corpus passages (L2-normalized so dot product == cosine similarity)
    t_corpus = time.perf_counter()
    corpus_vecs = model.encode(
        corpus_texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    ).astype(np.float32)
    corpus_encode_sec = time.perf_counter() - t_corpus

    # Encode all queries in batch for fast metric calculation
    query_vecs = model.encode(
        queries,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    ).astype(np.float32)

    # Cosine similarity matrix: (num_queries, num_corpus)
    sim_matrix = np.matmul(query_vecs, corpus_vecs.T)

    # Accumulate standard IR ranking metrics across all evaluation queries:
    # - Recall@K = fraction of queries whose gold passage appears within the top-K ranked results.
    # - MRR@10   = (1 / N) * sum(1 / rank_i) for rank_i <= 10 (0 otherwise), rewarding higher rank placement.
    r1 = 0
    r3 = 0
    r5 = 0
    mrr10_sum = 0.0
    n_q = len(queries)

    for i in range(n_q):
        scores = sim_matrix[i]
        gold = gold_indices[i]
        # Top-10 descending indices
        k = min(10, len(corpus_texts))
        top_k_idx = np.argpartition(-scores, k - 1)[:k]
        top_k_sorted = top_k_idx[np.argsort(-scores[top_k_idx])]

        rank = None
        for pos, cid in enumerate(top_k_sorted, start=1):
            if int(cid) == gold:
                rank = pos
                break

        if rank is not None:
            if rank <= 1:
                r1 += 1
            if rank <= 3:
                r3 += 1
            if rank <= 5:
                r5 += 1
            if rank <= 10:
                mrr10_sum += 1.0 / rank

    # Measure realistic per-query interactive latency (encode 1 query + cosine dot + argsort)
    avg_latency_ms = 0.0
    if measure_single_query_latency:
        sample_queries = queries[: min(40, n_q)]
        # 2 warmup queries
        for wq in sample_queries[:2]:
            _ = model.encode([wq], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        t_lat = time.perf_counter()
        for sq in sample_queries:
            qv = model.encode([sq], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)[0]
            sc = np.dot(corpus_vecs, qv)
            _ = np.argsort(-sc)[:10]
        avg_latency_ms = ((time.perf_counter() - t_lat) * 1000.0) / max(1, len(sample_queries))

    return {
        "model": model_label,
        "num_queries": n_q,
        "num_unique_passages": len(corpus_texts),
        "recall_at_1": round(r1 / n_q, 4),
        "recall_at_3": round(r3 / n_q, 4),
        "recall_at_5": round(r5 / n_q, 4),
        "mrr_at_10": round(mrr10_sum / n_q, 4),
        "avg_query_latency_ms": round(avg_latency_ms, 2),
        "corpus_encode_seconds": round(corpus_encode_sec, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Arabic dense retriever on JSONL pairs.")
    parser.add_argument("--model", type=str, default=DEFAULT_BASE_MODEL, help="Local path or HF model name.")
    parser.add_argument("--eval-file", type=str, default=DEFAULT_EVAL_FILE, help="Path to val/test JSONL file.")
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT, help="Output JSON metrics path.")
    parser.add_argument("--batch-size", type=int, default=32, help="Encoding batch size.")
    args = parser.parse_args()

    model_src = args.model
    if not Path(model_src).exists():
        model_src = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

    print(f"[Eval] Loading model: {model_src}")
    model = SentenceTransformer(model_src, device="cpu")
    eval_pairs = load_jsonl(Path(args.eval_file))

    print(f"[Eval] Evaluating on {len(eval_pairs)} queries from {args.eval_file}...")
    metrics = evaluate_model_on_pairs(
        model=model,
        eval_pairs=eval_pairs,
        model_label=model_src,
        batch_size=args.batch_size,
    )
    metrics["eval_file"] = str(args.eval_file)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print("\n=== Retrieval Evaluation Metrics ===")
    print(f"  Queries:          {metrics['num_queries']} (Passages: {metrics['num_unique_passages']})")
    print(f"  Recall@1:         {metrics['recall_at_1']:.4f} ({metrics['recall_at_1']*100:.2f}%)")
    print(f"  Recall@3:         {metrics['recall_at_3']:.4f} ({metrics['recall_at_3']*100:.2f}%)")
    print(f"  Recall@5:         {metrics['recall_at_5']:.4f} ({metrics['recall_at_5']*100:.2f}%)")
    print(f"  MRR@10:           {metrics['mrr_at_10']:.4f}")
    print(f"  Avg Query Latency:{metrics['avg_query_latency_ms']:.2f} ms")
    print(f"  Saved report ->   {out_path}")


if __name__ == "__main__":
    main()
