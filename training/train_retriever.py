"""
ArabicDoc Intelligence — Contrastive Fine-Tuning Pipeline (MiniLM-L12 Retriever)
================================================================================
Fine-tunes `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` on the
prepared Arabic retrieval corpus (`training/data/train_pairs.jsonl`) using:
  - MultipleNegativesRankingLoss (in-batch contrastive retrieval loss)
  - Exact matching tokenizer from the base model (Course Rule 1)
  - Small learning rate (2e-5), linear warmup (10%), weight decay (0.01) (Course Rule 2)
  - Few epochs (2–3) with validation Recall@1/3/5 & MRR@10 after each epoch (Course Rules 3 & 4)
  - Lightweight CPU-friendly pretrained backbone (Course Rule 5)
  - Automatic best-checkpoint saving to `models/arabic_minilm_finetuned/`

Generates:
  - `models/arabic_minilm_finetuned/`
  - `training/reports/training_history.json`
  - `training/reports/finetuned_metrics.json`
  - `training/reports/before_vs_after_metrics.png`

Usage:
    python training/train_retriever.py --epochs 2 --batch-size 16 --lr 2e-5
"""

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader
from sentence_transformers import InputExample, SentenceTransformer, losses

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.evaluate_retrieval import evaluate_model_on_pairs, load_jsonl

LOCAL_BASE_MODEL = PROJECT_ROOT / "models" / "paraphrase-multilingual-MiniLM-L12-v2"
CHECKPOINT_DIR = PROJECT_ROOT / "models" / "arabic_minilm_finetuned"
DATA_DIR = PROJECT_ROOT / "training" / "data"
REPORTS_DIR = PROJECT_ROOT / "training" / "reports"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def plot_before_vs_after(
    baseline: Dict[str, Any],
    finetuned: Dict[str, Any],
    out_png: Path,
) -> None:
    """Create a clean, presentation-ready grouped bar chart comparing Baseline vs Fine-Tuned."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metric_keys = ["recall_at_1", "recall_at_3", "recall_at_5", "mrr_at_10"]
    labels = ["Recall@1", "Recall@3", "Recall@5", "MRR@10"]
    base_vals = [baseline[k] * 100.0 for k in metric_keys]
    fine_vals = [finetuned[k] * 100.0 for k in metric_keys]

    x = np.arange(len(labels))
    width = 0.34

    fig, ax = plt.subplots(figsize=(8.4, 4.8), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FAFAFC")

    bars1 = ax.bar(x - width / 2, base_vals, width, label="Baseline (Pretrained MiniLM-L12)", color="#AEC4D4", edgecolor="#7A98AD")
    bars2 = ax.bar(x + width / 2, fine_vals, width, label="Fine-Tuned (Arabic MNRL)", color="#790D16", edgecolor="#560910")

    ax.set_ylabel("Score (%)", fontsize=11, fontweight="bold", color="#1F2937")
    ax.set_title("Arabic Dense Retrieval — Baseline vs. Fine-Tuned MiniLM-L12 (Test Set)", fontsize=12.5, fontweight="bold", color="#111827", pad=14)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10.5, fontweight="bold", color="#1F2937")
    ax.set_ylim(0, min(105, max(max(base_vals), max(fine_vals)) + 16))
    ax.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bars in (bars1, bars2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
                color="#1F2937",
            )

    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E5E7EB", loc="lower right", fontsize=9.5)
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Arabic MiniLM-L12 retriever with MNRL.")
    parser.add_argument("--epochs", type=int, default=2, help="Number of training epochs (default: 2).")
    parser.add_argument("--batch-size", type=int, default=16, help="Training batch size (default: 16).")
    parser.add_argument("--lr", type=float, default=2e-5, help="AdamW learning rate (default: 2e-5).")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="AdamW weight decay (default: 0.01).")
    parser.add_argument("--max-train-pairs", type=int, default=480, help="Cap training pairs for CPU speed (0 = all).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    base_model_src = str(LOCAL_BASE_MODEL) if LOCAL_BASE_MODEL.exists() else "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    train_pairs = load_jsonl(DATA_DIR / "train_pairs.jsonl")
    val_pairs = load_jsonl(DATA_DIR / "val_pairs.jsonl")
    test_pairs = load_jsonl(DATA_DIR / "test_pairs.jsonl")

    if args.max_train_pairs and args.max_train_pairs > 0 and len(train_pairs) > args.max_train_pairs:
        rng = random.Random(args.seed)
        rng.shuffle(train_pairs)
        train_pairs = train_pairs[: args.max_train_pairs]

    print("=" * 72)
    print("ArabicDoc Intelligence — Step 3: Fine-Tuning MiniLM-L12 with MNRL")
    print("=" * 72)
    print(f"Base Model:   {base_model_src}")
    print(f"Device:       {device} | Epochs: {args.epochs} | Batch Size: {args.batch_size} | LR: {args.lr}")
    print(f"Train Pairs:  {len(train_pairs)} | Val Pairs: {len(val_pairs)} | Test Pairs: {len(test_pairs)}")

    model = SentenceTransformer(base_model_src, device=device)
    model.max_seq_length = 128  # Native MiniLM-L12 sequence length (4x faster attention on CPU)

    # Ensure baseline_metrics.json exists (evaluate before training if not present)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    baseline_path = REPORTS_DIR / "baseline_metrics.json"
    if baseline_path.exists():
        with open(baseline_path, "r", encoding="utf-8") as f:
            baseline_test_metrics = json.load(f)
    else:
        baseline_test_metrics = evaluate_model_on_pairs(
            model, test_pairs, model_label=base_model_src, batch_size=32
        )
        baseline_test_metrics["eval_file"] = str(DATA_DIR / "test_pairs.jsonl")
        with open(baseline_path, "w", encoding="utf-8") as f:
            json.dump(baseline_test_metrics, f, indent=2, ensure_ascii=False)

    # Pre-training validation snapshot
    val_epoch0 = evaluate_model_on_pairs(
        model, val_pairs, model_label="epoch_0_baseline", batch_size=32, measure_single_query_latency=False
    )
    print(
        f"[Epoch 0 | Pre-Train Val] Recall@1={val_epoch0['recall_at_1']:.4f} | "
        f"Recall@3={val_epoch0['recall_at_3']:.4f} | Recall@5={val_epoch0['recall_at_5']:.4f} | "
        f"MRR@10={val_epoch0['mrr_at_10']:.4f}"
    )

    # Prepare contrastive (query, positive_passage) batches for MultipleNegativesRankingLoss
    examples = [InputExample(texts=[p["query"], p["positive_passage"]]) for p in train_pairs]
    train_loader = DataLoader(
        examples,
        shuffle=True,
        batch_size=args.batch_size,
        collate_fn=model.smart_batching_collate,
        drop_last=len(examples) >= args.batch_size,
    )

    # MultipleNegativesRankingLoss (MNRL): contrastive in-batch negatives objective.
    # For a batch of B matched (query_i, positive_passage_i) pairs, every other passage p_j (j != i)
    # acts as an in-batch negative, maximizing cosine similarity of positive pairs while pushing
    # unrelated Arabic passages apart in the 384-d embedding space.
    loss_fn = losses.MultipleNegativesRankingLoss(model=model)
    total_steps = max(1, len(train_loader) * args.epochs)
    # 10% linear warmup stabilizes early Transformer attention updates before linear LR decay
    warmup_steps = max(1, int(total_steps * 0.10))

    # AdamW with weight decay (Course Rule 2: small LR 2e-5 to prevent catastrophic forgetting)
    no_decay = ("bias", "LayerNorm.bias", "LayerNorm.weight")
    grouped_params = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": args.weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(grouped_params, lr=args.lr)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.0, 1.0 - progress)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    history: List[Dict[str, Any]] = [
        {
            "epoch": 0,
            "train_loss": None,
            "val_recall_at_1": val_epoch0["recall_at_1"],
            "val_recall_at_3": val_epoch0["recall_at_3"],
            "val_recall_at_5": val_epoch0["recall_at_5"],
            "val_mrr_at_10": val_epoch0["mrr_at_10"],
            "checkpoint_saved": False,
        }
    ]

    best_val_mrr = -1.0
    best_epoch = 0
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    t_train_start = time.perf_counter()

    global_step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        steps_in_epoch = 0
        t_ep = time.perf_counter()

        for features, labels in train_loader:
            features = [
                {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in feat.items()}
                for feat in features
            ]
            labels = labels.to(device) if isinstance(labels, torch.Tensor) else labels

            optimizer.zero_grad()
            loss_val = loss_fn(features, labels)
            loss_val.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            running_loss += float(loss_val.item())
            steps_in_epoch += 1
            global_step += 1

        avg_loss = running_loss / max(1, steps_in_epoch)
        ep_sec = time.perf_counter() - t_ep

        # Evaluate on Validation split after each epoch
        model.eval()
        val_m = evaluate_model_on_pairs(
            model, val_pairs, model_label=f"epoch_{epoch}", batch_size=32, measure_single_query_latency=False
        )

        saved = False
        if val_m["mrr_at_10"] >= best_val_mrr:
            best_val_mrr = val_m["mrr_at_10"]
            best_epoch = epoch
            model.save(str(CHECKPOINT_DIR))
            saved = True

        print(
            f"[Epoch {epoch}/{args.epochs} | {ep_sec:.1f}s] "
            f"train_loss={avg_loss:.4f} | "
            f"val_R@1={val_m['recall_at_1']:.4f} | val_R@3={val_m['recall_at_3']:.4f} | "
            f"val_R@5={val_m['recall_at_5']:.4f} | val_MRR@10={val_m['mrr_at_10']:.4f} "
            f"{'<-- BEST SAVED' if saved else ''}",
            flush=True,
        )

        history.append({
            "epoch": epoch,
            "train_loss": round(avg_loss, 4),
            "epoch_seconds": round(ep_sec, 2),
            "val_recall_at_1": val_m["recall_at_1"],
            "val_recall_at_3": val_m["recall_at_3"],
            "val_recall_at_5": val_m["recall_at_5"],
            "val_mrr_at_10": val_m["mrr_at_10"],
            "checkpoint_saved": saved,
        })

    total_train_sec = round(time.perf_counter() - t_train_start, 2)

    # Reload best saved checkpoint and evaluate on held-out Test set
    print(f"\n[Test Eval] Reloading best checkpoint (epoch {best_epoch}) from {CHECKPOINT_DIR}...")
    best_model = SentenceTransformer(str(CHECKPOINT_DIR), device=device)
    finetuned_test_metrics = evaluate_model_on_pairs(
        best_model, test_pairs, model_label=str(CHECKPOINT_DIR), batch_size=32
    )
    finetuned_test_metrics["eval_file"] = str(DATA_DIR / "test_pairs.jsonl")
    finetuned_test_metrics["best_epoch"] = best_epoch
    finetuned_test_metrics["training_seconds"] = total_train_sec

    history_payload = {
        "base_model": base_model_src,
        "checkpoint_dir": str(CHECKPOINT_DIR),
        "loss_function": "MultipleNegativesRankingLoss",
        "hyperparameters": {
            "learning_rate": args.lr,
            "warmup_ratio": 0.10,
            "weight_decay": args.weight_decay,
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "max_seq_length": 128,
            "train_pairs_used": len(train_pairs),
            "device": device,
        },
        "best_epoch": best_epoch,
        "total_training_seconds": total_train_sec,
        "epochs": history,
    }

    with open(REPORTS_DIR / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(history_payload, f, indent=2, ensure_ascii=False)
    with open(REPORTS_DIR / "finetuned_metrics.json", "w", encoding="utf-8") as f:
        json.dump(finetuned_test_metrics, f, indent=2, ensure_ascii=False)

    chart_path = REPORTS_DIR / "before_vs_after_metrics.png"
    plot_before_vs_after(baseline_test_metrics, finetuned_test_metrics, chart_path)

    print("\n=== Baseline vs. Fine-Tuned (Held-Out Test Set) ===")
    for k, name in [
        ("recall_at_1", "Recall@1"),
        ("recall_at_3", "Recall@3"),
        ("recall_at_5", "Recall@5"),
        ("mrr_at_10", "MRR@10"),
    ]:
        b = baseline_test_metrics[k]
        a = finetuned_test_metrics[k]
        delta = (a - b) * 100.0
        print(f"  {name:10s}: {b:.4f} -> {a:.4f} ({delta:+.2f} pp)")
    print(f"  Avg Latency: {baseline_test_metrics['avg_query_latency_ms']:.2f} ms -> {finetuned_test_metrics['avg_query_latency_ms']:.2f} ms")
    print(f"  Chart saved -> {chart_path}")
    print("=" * 72)


if __name__ == "__main__":
    main()
