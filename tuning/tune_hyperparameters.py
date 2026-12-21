"""
ArabicDoc Intelligence - Standalone Hyperparameter Tuning with KerasTuner
=========================================================================
Course Requirement Script (Week 7-8-9, Slide 58 + KerasTuner RandomSearch):
Trains and tunes a lightweight neural relevance / topic classification head
built on top of 384-dimensional Arabic document embeddings produced by:
    sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2

Explicitly enforces the 5 Fine-Tuning & Pretrained Model Rules (Slide 58):
  1. Matching Tokenizer: Embeddings come strictly from the pretrained MiniLM-L12
     model paired with its exact matching tokenizer (never a custom vocabulary).
  2. Small Learning Rate: Searches small AdamW learning rates (2e-5, 1e-4, 5e-4, 1e-3).
  3. Few Epochs First: Caps initial tuning trials to a small epoch budget (max 10 epochs)
     to prevent overfitting on domain Arabic document datasets.
  4. Monitor Validation Metrics: Uses EarlyStopping(monitor="val_loss", patience=3,
     restore_best_weights=True) — never relies on training accuracy alone.
  5. Start Small / CPU-Friendly: Uses compact dense layers (64–256 units) over
     frozen 384-d MiniLM vectors so full RandomSearch runs smoothly on CPU.

Usage:
    python tuning/tune_hyperparameters.py

Outputs:
    - tuning/tuning_results.json  (structured results loaded in Settings -> Academic tab)
    - tuning/tuning_summary.md    (presentation-ready markdown summary table)
"""

import os
import sys
import json
import time
from pathlib import Path
from typing import Dict, Any, List, Tuple
import numpy as np

# Configure Keras 3 to run on the already-installed PyTorch backend (CPU-friendly, no TF required)
os.environ.setdefault("KERAS_BACKEND", "torch")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.embedding_engine import EmbeddingEngine

OUTPUT_DIR = PROJECT_ROOT / "tuning"
RESULTS_JSON_PATH = OUTPUT_DIR / "tuning_results.json"
SUMMARY_MD_PATH = OUTPUT_DIR / "tuning_summary.md"
TRAINING_BEST_HP_PATH = PROJECT_ROOT / "training" / "reports" / "best_hyperparams.json"


# Curated Arabic document-passage dataset for domain relevance / topic classification tuning
# Classes: 0 = AI & Deep Learning, 1 = Arabic NLP & IR/Search, 2 = Administrative/Certificates/Formal
ARABIC_TUNING_SAMPLES: List[Tuple[str, int]] = [
    # Class 0: AI & Deep Learning
    ("يعتمد التعلم العميق على الشبكات العصبية الاصطناعية متعددة الطبقات لاستخراج الأنماط المعقدة.", 0),
    ("الذكاء الاصطناعي يحاكي القدرات الذهنية البشرية مثل الاستنتاج والتعلم والتعرف على الأنماط.", 0),
    ("تطبيقات الرؤية الحاسوبية والسيارات ذاتية القيادة والتشخيص الطبي المتقدم تعتمد على التعلم العميق.", 0),
    ("تدريب الشبكات العصبية يتطلب ضبط معدل التعلم ومراقبة خسارة التحقق لتفادي فرط التخصيص.", 0),
    ("الخوارزميات التنبؤية والتعلم الآلي الخاضع للإشراف تساعد في تحليل البيانات الضخمة.", 0),
    ("تستخدم طبقات الإسقاط العشوائي Dropout لتقليل فرط التخصيص وتحسين تعميم النموذج العصبي.", 0),
    ("النماذج اللغوية الكبيرة والمحولات العصبية أحدثت ثورة في فهم النصوص وتوليدها.", 0),
    ("تحسين المعاملات الفائقة يوازن بين سعة الشبكة العصبية وسرعة التقارب على المعالج.", 0),
    ("التعلم المعزز يمكّن الأنظمة الذكية من اتخاذ قرارات متسلسلة عبر تعظيم المكافأة التراكمية.", 0),
    ("تجزئة الصور الطبية واكتشاف الأورام من أبرز نجاحات الشبكات العصبية الالتفافية.", 0),
    # Class 1: Arabic NLP, OCR & Semantic Retrieval
    ("البحث الدلالي يحول المقاطع العربية إلى متجهات تضمين كثيفة ويحسب تشابه جيب التمام.", 1),
    ("التعرف الضوئي على الحروف العربية OCR يستخرج النصوص من ملفات PDF الممسوحة ضوئياً.", 1),
    ("تطبيع الحروف العربية وإزالة التشكيل والتطويل يحسن دقة المطابقة اللفظية في محركات البحث.", 1),
    ("تقطيع المستندات إلى مقاطع متداخلة يحافظ على السياق ويمنع ضياع المعنى عند الحدود.", 1),
    ("استخدام نفس المحلل اللغوي Tokenizer المرتبط بالنموذج المدرب مسبقاً شرط أساسي في BERT العربي.", 1),
    ("الاسترجاع الهجين يدمج بين التطابق اللفظي الدقيق والتشابه المعنوي المتجهي لرفع دقة الترتيب.", 1),
    ("استخراج الإجابات من النصوص العربية عبر نماذج Question Answering يحدد المقطع والصفحة بدقة.", 1),
    ("مقياس تشابه جيب التمام يقيس الزاوية الهندسية بين المتجهات وليس احتمالاً إحصائياً.", 1),
    ("فهرسة الوثائق العربية في قاعدة بيانات SQLite مع حفظ متجهات التضمين يسرّع الاستعلام.", 1),
    ("اكتشاف العنوان الداخلي للوثيقة من تسلسل أحجام الخطوط يتيح إعادة تسمية الملف آلياً.", 1),
    # Class 2: Administrative, Academic Certificates & Official Records
    ("شهادة إتمام دورة تدريبية صادرة عن مركز ريادة للتدريب المهني بواقع اثنتين وعشرين ساعة.", 2),
    ("تشهد إدارة المركز بأن المتدربة أتمت بنجاح دورة أساسيات تحرير المستندات الرقمية.", 2),
    ("قرار إداري رسمي بتشكيل لجنة مراجعة الجودة الأكاديمية واعتماد اللوائح التنظيمية.", 2),
    ("تاريخ الإصدار والرقم التسلسلي وتوقيع المدير التنفيذي لتوثيق الشهادة الرسمية.", 2),
    ("محضر اجتماع مجلس القسم لمناقشة جدول الاختبارات النهائية ومشاريع التخرج.", 2),
    ("نقدر التزام الطالب وحرصه المستمر على التعلم المهني وتطوير المهارات التطبيقية.", 2),
    ("لائحة شروط القبول والتسجيل للفصل الدراسي الجامعي وإجراءات معادلة المقررات.", 2),
    ("خطاب اعتماد رسمي موجه إلى عمادة شؤون الطلاب بشأن تنظيم ورشة العمل السنوية.", 2),
    ("تقرير الحضور والانصراف الشهري ومتابعة إنجاز المهام الإدارية في المؤسسة.", 2),
    ("شهادة تقدير ومشاركة فعالة في المؤتمر العلمي السنوي للابتكار والبحث الجامعي.", 2),
]


def build_dataset(embedder: EmbeddingEngine) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Encode Arabic passages using the exact pretrained MiniLM-L12 model & matching tokenizer,
    then perform a stratified train/validation split (70% train / 30% validation).
    """
    texts = [t for t, _ in ARABIC_TUNING_SAMPLES]
    labels = np.array([y for _, y in ARABIC_TUNING_SAMPLES], dtype=np.int64)

    embeddings = embedder.embed_passages(texts)  # Shape: (N, 384), L2-normalized

    # Deterministic stratified split (7 train, 3 val per class)
    train_idx, val_idx = [], []
    for cls in (0, 1, 2):
        cls_indices = np.where(labels == cls)[0]
        train_idx.extend(cls_indices[:7].tolist())
        val_idx.extend(cls_indices[7:].tolist())

    X_train, y_train = embeddings[train_idx], labels[train_idx]
    X_val, y_val = embeddings[val_idx], labels[val_idx]

    # Mild Gaussian augmentation on training vectors only (keeps validation strictly untouched)
    rng = np.random.default_rng(42)
    aug_X = [X_train]
    aug_y = [y_train]
    for _ in range(4):
        noisy = X_train + rng.normal(0.0, 0.03, size=X_train.shape).astype(np.float32)
        norms = np.linalg.norm(noisy, axis=1, keepdims=True)
        aug_X.append(noisy / np.clip(norms, 1e-9, None))
        aug_y.append(y_train)

    return np.vstack(aug_X).astype(np.float32), np.concatenate(aug_y), X_val.astype(np.float32), y_val


def run_keras_tuner_search(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    max_trials: int = 8,
    epochs: int = 10
) -> Dict[str, Any]:
    """
    Execute hyperparameter search using keras_tuner.RandomSearch with:
      - learning_rate: [2e-5, 1e-4, 5e-4, 1e-3] (Rule 2: small LR options)
      - dropout_rate:  0.1 to 0.5
      - dense_units:   [64, 128, 256]
      - num_layers:    [1, 2]
      - EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True) (Rule 4)
    """
    import keras
    from keras import layers
    import keras_tuner as kt

    def build_model(hp: kt.HyperParameters) -> keras.Model:
        inputs = keras.Input(shape=(X_train.shape[1],), name="minilm_384d_embedding")
        x = inputs

        num_layers = hp.Int("num_hidden_layers", min_value=1, max_value=2, step=1)
        dense_units = hp.Choice("dense_units", values=[64, 128, 256])
        dropout_rate = hp.Float("dropout_rate", min_value=0.1, max_value=0.5, step=0.1)
        learning_rate = hp.Choice("learning_rate", values=[2e-5, 1e-4, 5e-4, 1e-3])

        for i in range(num_layers):
            units = dense_units if i == 0 else max(32, dense_units // 2)
            x = layers.Dense(units, activation="relu", name=f"dense_{i+1}")(x)
            x = layers.Dropout(dropout_rate, name=f"dropout_{i+1}")(x)

        outputs = layers.Dense(3, activation="softmax", name="topic_logits")(x)
        model = keras.Model(inputs=inputs, outputs=outputs)

        # Rule 2: AdamW optimizer with small candidate learning rates
        optimizer = keras.optimizers.AdamW(learning_rate=learning_rate, weight_decay=1e-4)
        model.compile(
            optimizer=optimizer,
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"]
        )
        return model

    tuner_dir = OUTPUT_DIR / "kt_random_search"
    tuner = kt.RandomSearch(
        hypermodel=build_model,
        objective=kt.Objective("val_loss", direction="min"),
        max_trials=max_trials,
        executions_per_trial=1,
        overwrite=True,
        directory=str(tuner_dir),
        project_name="arabicdoc_minilm_head",
        seed=42
    )

    # Rule 4: Monitor val_loss with EarlyStopping(restore_best_weights=True)
    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True
    )

    print(f"\n[KerasTuner] Starting RandomSearch ({max_trials} trials, max {epochs} epochs/trial)...")
    t0 = time.time()
    tuner.search(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=16,
        callbacks=[early_stop],
        verbose=1
    )
    elapsed = round(time.time() - t0, 2)

    best_hp = tuner.get_best_hyperparameters(num_trials=1)[0]
    best_model = tuner.get_best_models(num_models=1)[0]
    val_loss, val_acc = best_model.evaluate(X_val, y_val, verbose=0)

    trial_summaries = []
    for trial in tuner.oracle.get_best_trials(num_trials=max_trials):
        trial_summaries.append({
            "trial_id": trial.trial_id,
            "val_loss": round(float(trial.score), 4) if trial.score is not None else None,
            "hyperparameters": trial.hyperparameters.values
        })

    return {
        "engine": "keras_tuner.RandomSearch",
        "keras_backend": os.environ.get("KERAS_BACKEND", "torch"),
        "embedding_model": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "max_trials": max_trials,
        "max_epochs_per_trial": epochs,
        "early_stopping": {"monitor": "val_loss", "patience": 3, "restore_best_weights": True},
        "elapsed_seconds": elapsed,
        "best_val_loss": round(float(val_loss), 4),
        "best_val_accuracy": round(float(val_acc), 4),
        "best_hyperparameters": {
            "learning_rate": best_hp.get("learning_rate"),
            "dropout_rate": round(float(best_hp.get("dropout_rate")), 2),
            "dense_units": int(best_hp.get("dense_units")),
            "num_hidden_layers": int(best_hp.get("num_hidden_layers"))
        },
        "trials": trial_summaries
    }


def save_summary(results: Dict[str, Any]) -> None:
    """Persist structured JSON and presentation-ready Markdown summary."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    TRAINING_BEST_HP_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(TRAINING_BEST_HP_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    hp = results["best_hyperparameters"]
    md_lines = [
        "# KerasTuner Hyperparameter Tuning Summary — ArabicDoc Intelligence",
        "",
        f"- **Tuner:** `{results['engine']}` (`KERAS_BACKEND={results['keras_backend']}`)",
        f"- **Base Pretrained Representation:** `{results['embedding_model']}` (384-d, matching tokenizer)",
        f"- **Validation Guardrail:** `EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)`",
        f"- **Total Trials:** {results['max_trials']} | **Elapsed:** {results['elapsed_seconds']}s",
        "",
        "## Best Hyperparameters Found",
        "",
        "| Hyperparameter | Best Value |",
        "| :--- | :--- |",
        f"| `learning_rate` (AdamW) | `{hp['learning_rate']}` |",
        f"| `dropout_rate` | `{hp['dropout_rate']}` |",
        f"| `dense_units` | `{hp['dense_units']}` |",
        f"| `num_hidden_layers` | `{hp['num_hidden_layers']}` |",
        f"| **Best `val_loss`** | **`{results['best_val_loss']}`** |",
        f"| **Best `val_accuracy`** | **`{results['best_val_accuracy']:.1%}`** |",
        "",
        "## All Trial Results (Ranked by `val_loss`)",
        "",
        "| Trial | `val_loss` | `learning_rate` | `dropout_rate` | `dense_units` | `num_hidden_layers` |",
        "| :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for tr in results.get("trials", []):
        thp = tr.get("hyperparameters", {})
        md_lines.append(
            f"| {tr['trial_id']} | {tr['val_loss']} | {thp.get('learning_rate')} | "
            f"{round(float(thp.get('dropout_rate', 0)), 2)} | {thp.get('dense_units')} | {thp.get('num_hidden_layers')} |"
        )

    with open(SUMMARY_MD_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")


def main() -> None:
    print("=" * 72)
    print("ArabicDoc Intelligence — KerasTuner RandomSearch Hyperparameter Tuning")
    print("=" * 72)
    print("Enforcing Week 7-8-9 Slide 58 Rules: Matching Tokenizer | Small LR |")
    print("Few Epochs First | EarlyStopping(val_loss) | Lightweight CPU Model\n")

    embedder = EmbeddingEngine()
    print("[1/3] Encoding Arabic passages with MiniLM-L12 (384-d)...")
    X_train, y_train, X_val, y_val = build_dataset(embedder)
    print(f"      Train shape: {X_train.shape}, Validation shape: {X_val.shape}")

    print("[2/3] Running keras_tuner.RandomSearch...")
    try:
        results = run_keras_tuner_search(X_train, y_train, X_val, y_val, max_trials=8, epochs=10)
    except ImportError as exc:
        print("\n[ERROR] Missing Keras / KerasTuner dependency:", exc)
        print("Install them cleanly with:")
        print("    python -m pip install keras keras-tuner")
        sys.exit(1)

    print("\n[3/3] Saving presentation summaries...")
    save_summary(results)

    print("\n" + "=" * 72)
    print("BEST HYPERPARAMETERS FOUND:")
    for k, v in results["best_hyperparameters"].items():
        print(f"  - {k}: {v}")
    print(f"  - Best val_loss:     {results['best_val_loss']}")
    print(f"  - Best val_accuracy: {results['best_val_accuracy']:.1%}")
    print(f"\nSaved JSON summary:     {RESULTS_JSON_PATH}")
    print(f"Saved Markdown summary: {SUMMARY_MD_PATH}")
    print("=" * 72)


if __name__ == "__main__":
    main()
