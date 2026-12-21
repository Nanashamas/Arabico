# KerasTuner Hyperparameter Tuning Summary — ArabicDoc Intelligence

- **Tuner:** `keras_tuner.RandomSearch` (`KERAS_BACKEND=torch`)
- **Base Pretrained Representation:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384-d, matching tokenizer)
- **Validation Guardrail:** `EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)`
- **Total Trials:** 8 | **Elapsed:** 8.5s

## Best Hyperparameters Found

| Hyperparameter | Best Value |
| :--- | :--- |
| `learning_rate` (AdamW) | `0.0005` |
| `dropout_rate` | `0.4` |
| `dense_units` | `64` |
| `num_hidden_layers` | `1` |
| **Best `val_loss`** | **`0.601`** |
| **Best `val_accuracy`** | **`100.0%`** |

## All Trial Results (Ranked by `val_loss`)

| Trial | `val_loss` | `learning_rate` | `dropout_rate` | `dense_units` | `num_hidden_layers` |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 6 | 0.601 | 0.0005 | 0.4 | 64 | 1 |
| 2 | 0.6339 | 0.0005 | 0.5 | 64 | 1 |
| 5 | 1.0273 | 0.0001 | 0.3 | 128 | 2 |
| 0 | 1.0583 | 0.0001 | 0.3 | 64 | 2 |
| 7 | 1.0671 | 0.0001 | 0.1 | 64 | 2 |
| 4 | 1.0682 | 0.0001 | 0.2 | 64 | 2 |
| 1 | 1.0724 | 2e-05 | 0.3 | 128 | 2 |
| 3 | 1.0999 | 2e-05 | 0.5 | 64 | 2 |
