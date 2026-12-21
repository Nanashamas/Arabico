"""
ArabicDoc Intelligence — Automated Arabic Corpus & Retrieval Dataset Preparation
================================================================================
Downloads real, diverse Arabic documents from Hugging Face `datasets`:
  1. Primary QA/Retrieval dataset: `arcd` (Arabic Reading Comprehension Dataset —
     real Arabic Wikipedia passages + human-authored Arabic questions).
  2. Additional diverse corpus (streaming): `wikimedia/wikipedia` (`20231101.ar`),
     taking clean Arabic articles with length > 300 chars.

Applies Arabic cleaning & normalization, saves cleaned documents to `data/training_docs/`,
and produces zero-leakage context-grouped Train (80%) / Validation (10%) / Test (10%)
JSONL retrieval pairs under `training/data/`.

Usage:
    python training/prepare_arabic_corpus.py --max-articles 350 --seed 42
"""

import argparse
import hashlib
import html
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.arabic_utils import clean_arabic_text, count_arabic_characters

RAW_DOCS_DIR = PROJECT_ROOT / "data" / "training_docs"
OUT_DATA_DIR = PROJECT_ROOT / "training" / "data"


def clean_corpus_text(text: str) -> str:
    """Clean HTML artifacts, wiki markup, broken symbols, and extra whitespace while preserving RTL Arabic."""
    if not text:
        return ""
    s = html.unescape(text)
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"\{\{[^}]*\}\}", " ", s)
    s = re.sub(r"\[\[([^|\]]+\|)?([^\]]+)\]\]", r"\2", s)
    s = re.sub(r"https?://\S+", " ", s)
    s = re.sub(r"[\u200b\u200c\u200d\u200e\u200f\ufeff]", "", s)
    s = clean_arabic_text(
        s,
        strip_diacritics=True,
        strip_tatweel=True,
        normalize_letters=False,  # Preserve natural Arabic orthography for pretrained MiniLM tokenizer
        normalize_unicode=True,
    )
    s = re.sub(r"\s+", " ", s).strip()
    return s


def safe_filename(title: str, idx: int) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|\r\n\t]+', "_", (title or "").strip())
    cleaned = re.sub(r"\s+", "_", cleaned).strip("._")
    if not cleaned:
        cleaned = f"arabic_doc_{idx:04d}"
    return f"{idx:04d}_{cleaned[:60]}.txt"


def load_arcd_pairs() -> Tuple[List[Dict[str, Any]], List[Dict[str, str]]]:
    """Download ARCD (Arabic Reading Comprehension Dataset) from Hugging Face."""
    from datasets import load_dataset

    ds = None
    last_err = None
    for candidate in ("arcd", "hsseinmz/arcd"):
        try:
            ds = load_dataset(candidate)
            print(f"[ARCD] Loaded Hugging Face dataset: '{candidate}'")
            break
        except Exception as exc:
            last_err = exc
    if ds is None:
        raise RuntimeError(f"Failed to load ARCD dataset from Hugging Face: {last_err}")

    pairs: List[Dict[str, Any]] = []
    docs_by_ctx: Dict[str, Dict[str, str]] = {}

    for split_name in ds.keys():
        for row in ds[split_name]:
            q = clean_corpus_text(row.get("question", ""))
            ctx = clean_corpus_text(row.get("context", ""))
            title = clean_corpus_text(row.get("title", "")) or "مقالة عربية"
            if len(q) < 8 or len(ctx) < 80 or count_arabic_characters(ctx) < 40:
                continue

            ctx_hash = hashlib.md5(ctx.encode("utf-8")).hexdigest()[:12]
            if ctx_hash not in docs_by_ctx:
                docs_by_ctx[ctx_hash] = {
                    "doc_id": f"arcd_{ctx_hash}",
                    "title": title,
                    "text": ctx,
                    "source": "arcd",
                }
            pairs.append({
                "query": q,
                "positive_passage": ctx,
                "doc_id": f"arcd_{ctx_hash}",
                "title": title,
                "source": "arcd",
                "group_key": ctx_hash,
            })

    print(f"[ARCD] Extracted {len(pairs)} (query, passage) pairs across {len(docs_by_ctx)} unique passages.")
    return pairs, list(docs_by_ctx.values())


def load_wikipedia_arabic_articles(max_articles: int = 350) -> Tuple[List[Dict[str, Any]], List[Dict[str, str]]]:
    """Stream clean Arabic Wikipedia articles (wikimedia/wikipedia, 20231101.ar, length > 300 chars)."""
    from datasets import load_dataset

    if max_articles <= 0:
        return [], []

    print(f"[Wikipedia] Streaming up to {max_articles} Arabic articles from wikimedia/wikipedia (20231101.ar)...")
    ds = load_dataset(
        "wikimedia/wikipedia",
        "20231101.ar",
        split="train",
        streaming=True,
    )

    docs: List[Dict[str, str]] = []
    pairs: List[Dict[str, Any]] = []
    seen_hashes = set()

    for row in ds:
        if len(docs) >= max_articles:
            break
        title = clean_corpus_text(row.get("title", ""))
        raw_text = clean_corpus_text(row.get("text", ""))
        if len(title) < 3 or len(raw_text) <= 300 or count_arabic_characters(raw_text) < 200:
            continue

        # Take a clean lead passage (up to 900 chars) for retrieval pairing
        passage = raw_text[:900].rsplit(" ", 1)[0].strip() if len(raw_text) > 900 else raw_text
        if len(passage) < 200:
            continue

        h = hashlib.md5(passage.encode("utf-8")).hexdigest()[:12]
        if h in seen_hashes:
            continue
        seen_hashes.add(h)

        doc_id = f"wiki_ar_{h}"
        docs.append({
            "doc_id": doc_id,
            "title": title,
            "text": raw_text[:4000],
            "source": "wikimedia/wikipedia:20231101.ar",
        })
        # Create natural Arabic title-to-passage retrieval query pair
        pairs.append({
            "query": f"معلومات عن {title}",
            "positive_passage": passage,
            "doc_id": doc_id,
            "title": title,
            "source": "wikimedia/wikipedia:20231101.ar",
            "group_key": h,
        })

    print(f"[Wikipedia] Collected {len(docs)} clean Arabic articles (>300 chars) and {len(pairs)} retrieval pairs.")
    return pairs, docs


def split_by_group_zero_leakage(
    pairs: List[Dict[str, Any]],
    seed: int = 42,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Group pairs by `group_key` (passage hash) before splitting into 80/10/10
    so no passage ever appears in more than one split (zero data leakage).
    """
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for item in pairs:
        grouped.setdefault(item["group_key"], []).append(item)

    keys = sorted(grouped.keys())
    rng = random.Random(seed)
    rng.shuffle(keys)

    n = len(keys)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train_keys = set(keys[:n_train])
    val_keys = set(keys[n_train : n_train + n_val])
    test_keys = set(keys[n_train + n_val :])

    assert not (train_keys & val_keys)
    assert not (train_keys & test_keys)
    assert not (val_keys & test_keys)

    train_pairs = [p for k in keys if k in train_keys for p in grouped[k]]
    val_pairs = [p for k in keys if k in val_keys for p in grouped[k]]
    test_pairs = [p for k in keys if k in test_keys for p in grouped[k]]

    rng.shuffle(train_pairs)
    return train_pairs, val_pairs, test_pairs


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            clean_row = {k: v for k, v in row.items() if k != "group_key"}
            f.write(json.dumps(clean_row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare real Arabic retrieval corpus from Hugging Face datasets.")
    parser.add_argument("--max-articles", type=int, default=350, help="Number of Arabic Wikipedia articles to stream.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for deterministic 80/10/10 split.")
    args = parser.parse_args()

    print("=" * 72)
    print("ArabicDoc Intelligence — Step 1: Arabic Corpus Ingestion & Splitting")
    print("=" * 72)

    arcd_pairs, arcd_docs = load_arcd_pairs()
    wiki_pairs, wiki_docs = load_wikipedia_arabic_articles(max_articles=args.max_articles)

    all_pairs = arcd_pairs + wiki_pairs
    all_docs = arcd_docs + wiki_docs

    # Save cleaned Arabic documents to data/training_docs/
    RAW_DOCS_DIR.mkdir(parents=True, exist_ok=True)
    for idx, doc in enumerate(all_docs, 1):
        fname = safe_filename(doc["title"], idx)
        doc_path = RAW_DOCS_DIR / fname
        with open(doc_path, "w", encoding="utf-8") as f:
            f.write(f"العنوان: {doc['title']}\nالمصدر: {doc['source']}\n\n{doc['text']}\n")

    # Zero-leakage 80/10/10 split (stratified by source so both ARCD and Wikipedia appear in all splits)
    arcd_tr, arcd_va, arcd_te = split_by_group_zero_leakage(arcd_pairs, seed=args.seed)
    wiki_tr, wiki_va, wiki_te = (
        split_by_group_zero_leakage(wiki_pairs, seed=args.seed) if wiki_pairs else ([], [], [])
    )

    train_pairs = arcd_tr + wiki_tr
    val_pairs = arcd_va + wiki_va
    test_pairs = arcd_te + wiki_te

    rng = random.Random(args.seed)
    rng.shuffle(train_pairs)

    write_jsonl(OUT_DATA_DIR / "train_pairs.jsonl", train_pairs)
    write_jsonl(OUT_DATA_DIR / "val_pairs.jsonl", val_pairs)
    write_jsonl(OUT_DATA_DIR / "test_pairs.jsonl", test_pairs)

    stats = {
        "seed": args.seed,
        "arcd_pairs": len(arcd_pairs),
        "arcd_unique_passages": len(arcd_docs),
        "wikipedia_articles": len(wiki_docs),
        "total_documents_saved": len(all_docs),
        "train_pairs": len(train_pairs),
        "val_pairs": len(val_pairs),
        "test_pairs": len(test_pairs),
        "zero_passage_leakage_verified": True,
        "raw_docs_dir": str(RAW_DOCS_DIR),
    }
    with open(OUT_DATA_DIR / "corpus_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print(f"\nSaved {len(all_docs)} cleaned Arabic documents -> {RAW_DOCS_DIR}")
    print(f"Train pairs: {len(train_pairs)} | Val pairs: {len(val_pairs)} | Test pairs: {len(test_pairs)}")
    print(f"Stats written -> {OUT_DATA_DIR / 'corpus_stats.json'}")
    print("=" * 72)


if __name__ == "__main__":
    main()
