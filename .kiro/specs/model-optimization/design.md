# Design Document: Model Optimization

## Overview

The current Propely waste prediction pipeline has three structural problems that this design addresses:

1. **Broken sigma** — σ is computed on training residuals, so it is far too small (0.68 kg) and the k=1.5 buffer only achieves 66% service level instead of 93%.
2. **No tuning or comparison** — LightGBM runs with default hyperparameters; no other algorithm has been tried.
3. **Missing features** — `food_category_encoded` and `item_popularity_score` are engineered but never fed to the model.

The redesign keeps the same file layout and API contract but replaces `model_and_optimize.py` with a new `train_pipeline.py` that adds Optuna tuning, multi-model comparison, temporal cross-validation, per-segment sigma, and proper metric reporting. `feature_engineering.py` gains one new lag feature. `api.py` gets a small sigma-lookup fix and a new `/model-info` endpoint.

---

## Architecture

```mermaid
flowchart TD
    A["Dataset Propely.csv"] --> B["feature_engineering.py\n(+ waste_lag_14)"]
    B --> C["session_dataset.csv\naugmented_dataset.csv"]
    C --> D["train_pipeline.py"]

    subgraph D["train_pipeline.py"]
        D1["1. Temporal CV\n(4 expanding folds)"] --> D2["2. Multi-model comparison\n(LGB / XGB / CatBoost / RF / Ridge)"]
        D2 --> D3["3. Optuna tuning\n(best model, 50 trials)"]
        D3 --> D4["4. Feature selection\n(permutation importance)"]
        D4 --> D5["5. Per-segment sigma\n(out-of-fold residuals)"]
        D5 --> D6["6. Final retrain on full train set"]
    end

    D --> E["waste_model.pkl"]
    D --> F["model_meta.pkl\n(sigma_map, feature_cols, k, best_params)"]
    D --> G["model_results.txt"]

    E --> H["api.py\n(sigma lookup by meal+section)"]
    F --> H
    H --> I["/predict  /model-info"]
```

---

## Components and Interfaces

### 1. feature_engineering.py (minor change)

Add `waste_lag_14` to the lag feature block:

```python
session_df["waste_lag_14"] = grp["Waste_Weight_kg"].shift(14)
```

No other changes. The new column is automatically picked up by `train_pipeline.py` when it builds the candidate feature list.

### 2. train_pipeline.py (new file, replaces model_and_optimize.py)

**Public interface** (CLI):
```
python train_pipeline.py [--trials 50] [--k 1.5] [--log-target]
```

**Internal modules / functions**:

| Function | Responsibility |
|---|---|
| `make_folds(df, n_folds, test_days)` | Returns list of `(train_idx, test_idx)` for expanding-window CV |
| `evaluate_model(model, folds, X, y)` | Returns per-fold and mean MAE/RMSE/MAPE/sMAPE |
| `compare_models(folds, X, y)` | Trains all Candidate_Models with default params, returns comparison DataFrame |
| `tune_model(model_cls, folds, X, y, n_trials)` | Optuna study; returns best params dict |
| `compute_segment_sigma(oof_residuals_df)` | Groups out-of-fold residuals by (Meal, Section), returns sigma_map dict |
| `select_features(model, X, y, cv_folds)` | Permutation importance; returns list of features with positive contribution |
| `run_rolling_retrain(df, feature_cols, target)` | Weekly rolling simulation; returns DataFrame of results |
| `save_artefacts(model, meta, paths)` | Persists model and meta to disk |

### 3. api.py (small change)

Replace the single global `SIGMA` lookup with a per-segment lookup:

```python
# Before
buffer_kg = (1.65 * SIGMA) * scale

# After
sigma_map = meta.get("sigma_map", {})
seg_key   = f"{meal}_{section}"
seg_sigma = sigma_map.get(seg_key, meta["sigma"])   # fallback to global
buffer_kg = (K_BUFFER * seg_sigma) * scale
```

Add `/model-info` endpoint returning `model_name`, `trained_at`, `feature_cols`, `sigma_map`, `best_params`.

---

## Data Models

### model_meta.pkl (extended schema)

```python
{
    "model_name":   str,          # e.g. "LightGBM"
    "trained_at":   str,          # ISO datetime
    "feature_cols": list[str],    # final selected features
    "target":       str,          # "Waste_Weight_kg"
    "k_buffer":     float,        # 1.5
    "sigma":        float,        # global fallback σ (out-of-fold)
    "sigma_map": {                # per-segment σ
        "Breakfast_A": float,
        "Breakfast_B": float,
        ...                       # 12 keys total
    },
    "conformal_p90": float,       # 90th-pct absolute OOF residual (alternative buffer)
    "best_params":  dict,         # Optuna best hyperparameters
    "cv_results": {               # summary of CV performance
        "mean_mae":  float,
        "std_mae":   float,
        "mean_rmse": float,
        "mean_mape": float,
        "mean_smape": float,
    }
}
```

### Temporal CV Fold Structure

```
Dataset: Jun 18 – Aug 10 (after 7-day lag prime drop)
Total ~53 days

Fold 1: train Jun 18–Jul 09 (22d), test Jul 10–Jul 16 (7d)
Fold 2: train Jun 18–Jul 16 (29d), test Jul 17–Jul 23 (7d)
Fold 3: train Jun 18–Jul 23 (36d), test Jul 24–Jul 30 (7d)
Fold 4: train Jun 18–Jul 30 (43d), test Jul 31–Aug 06 (7d)

Final test (held-out, never used in tuning): Aug 07–Aug 10
```

### Candidate Model Registry

```python
CANDIDATE_MODELS = {
    "LightGBM":      (lgb.LGBMRegressor,  lgb_search_space),
    "XGBoost":       (xgb.XGBRegressor,   xgb_search_space),
    "CatBoost":      (CatBoostRegressor,  cat_search_space),
    "RandomForest":  (RandomForestRegressor, rf_search_space),
    "Ridge":         (Ridge,              ridge_search_space),
}
```

### Hyperparameter Search Spaces

```python
lgb_search_space = {
    "n_estimators":      ("int",   100, 1000),
    "learning_rate":     ("float", 0.01, 0.3,  True),   # log scale
    "max_depth":         ("int",   3, 10),
    "num_leaves":        ("int",   15, 127),
    "min_child_samples": ("int",   5, 50),
    "subsample":         ("float", 0.5, 1.0),
    "colsample_bytree":  ("float", 0.5, 1.0),
}

xgb_search_space = {
    "n_estimators":  ("int",   100, 1000),
    "learning_rate": ("float", 0.01, 0.3, True),
    "max_depth":     ("int",   3, 10),
    "subsample":     ("float", 0.5, 1.0),
    "colsample_bytree": ("float", 0.5, 1.0),
    "reg_alpha":     ("float", 1e-4, 10.0, True),
    "reg_lambda":    ("float", 1e-4, 10.0, True),
}

cat_search_space = {
    "iterations":    ("int",   100, 1000),
    "learning_rate": ("float", 0.01, 0.3, True),
    "depth":         ("int",   3, 10),
    "l2_leaf_reg":   ("float", 1.0, 10.0),
}

rf_search_space = {
    "n_estimators":  ("int",   100, 500),
    "max_depth":     ("int",   3, 15),
    "min_samples_leaf": ("int", 2, 20),
    "max_features":  ("float", 0.3, 1.0),
}

ridge_search_space = {
    "alpha": ("float", 0.01, 100.0, True),
}
```

### Feature Candidate Set (18 features)

```python
CANDIDATE_FEATURES = [
    # Calendar
    "day_of_week", "month", "week_of_month", "day_of_month",
    # Flags
    "is_weekend", "is_rath_yatra", "is_independence_day",
    "is_semester_break", "is_back_to_college", "is_high_absence_day",
    # Session identity
    "meal_encoded", "section_encoded",
    # Food features (previously unused)
    "food_category_encoded", "item_popularity_score",
    # Lag / rolling
    "waste_lag_1", "waste_lag_7", "waste_lag_14", "waste_rolling_3",
    "attendance_lag_1",
]
```

---

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system — essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Property 1: CV folds are strictly non-overlapping and chronological

*For any* pair of folds (i, j) where i < j, every date in fold i's test window must be strictly earlier than every date in fold j's test window, and no date in any test window may appear in the training set of the same fold.

**Validates: Requirements 1.1, 1.3**

---

### Property 2: Per-segment sigma is computed from out-of-fold residuals only

*For any* (Meal, Section) segment, the sigma stored in `sigma_map` must equal the standard deviation of residuals collected only from test windows (never from training windows) across all CV folds.

**Validates: Requirements 5.1, 5.2**

---

### Property 3: Service level monotonically increases with k

*For any* fixed set of predictions and per-segment sigmas, increasing k must not decrease the achieved service level.

**Validates: Requirements 5.4**

---

### Property 4: Model comparison uses identical folds

*For any* two Candidate_Models evaluated in the same comparison run, the set of (train_idx, test_idx) tuples used must be identical.

**Validates: Requirements 3.2**

---

### Property 5: Feature selection never worsens cross-validated MAE

*For any* feature subset produced by the selection step, the cross-validated MAE on that subset must be ≤ the cross-validated MAE of the full candidate feature set.

**Validates: Requirements 4.2, 4.3**

---

### Property 6: sMAPE is bounded between 0 and 200

*For any* set of predictions and actuals where both are non-negative, the computed sMAPE value must lie in [0, 200].

**Validates: Requirements 6.1**

---

### Property 7: Predictions are non-negative

*For any* input feature vector, the model's raw output clipped to zero must equal max(raw_output, 0), and the final prediction stored or returned must be ≥ 0.

**Validates: Requirements 5.4, 8.1**

---

### Property 8: API sigma fallback is consistent

*For any* (meal, section) pair not present in sigma_map, the buffer_kg returned by the API must equal K_BUFFER × global_sigma × scale, where global_sigma is the value stored under the "sigma" key in model_meta.pkl.

**Validates: Requirements 5.5, 8.3**

---

## Error Handling

| Scenario | Handling |
|---|---|
| Candidate_Model library not installed | Skip model, log warning, continue comparison |
| Optuna trial raises exception | Mark trial as failed (pruned), continue study |
| Fold has < 10 training sessions | Skip fold, log warning |
| Per-segment sigma is NaN (no residuals for segment) | Fall back to global sigma |
| `waste_lag_14` is NaN (first 14 days) | Impute with `waste_lag_7` if available, else drop row |
| Log-target mode produces negative back-transformed prediction | Clip to 0 |
| model_meta.pkl missing `sigma_map` key | API falls back to global `SIGMA` constant |

---

## Testing Strategy

### Dual Testing Approach

Both unit tests and property-based tests are required. Unit tests catch concrete bugs and edge cases; property tests verify universal correctness across randomly generated inputs.

### Unit Tests (`tests/test_train_pipeline.py`)

- `test_make_folds_no_leakage` — assert no date appears in both train and test of the same fold
- `test_make_folds_chronological` — assert fold i test dates < fold i+1 test dates
- `test_smape_bounds` — assert sMAPE ∈ [0, 200] for hand-crafted examples including zeros
- `test_segment_sigma_keys` — assert sigma_map has exactly 12 keys after a full CV run on synthetic data
- `test_api_sigma_fallback` — mock model_meta without sigma_map; assert API uses global sigma
- `test_predictions_nonnegative` — assert all predictions ≥ 0 for a batch of random feature vectors

### Property-Based Tests (`tests/test_properties.py`)

Use **Hypothesis** (Python property-based testing library). Each test runs a minimum of 100 examples.

```
Feature: model-optimization, Property 1: CV folds are strictly non-overlapping and chronological
Feature: model-optimization, Property 2: Per-segment sigma is computed from out-of-fold residuals only
Feature: model-optimization, Property 3: Service level monotonically increases with k
Feature: model-optimization, Property 4: Model comparison uses identical folds
Feature: model-optimization, Property 5: Feature selection never worsens cross-validated MAE
Feature: model-optimization, Property 6: sMAPE is bounded between 0 and 200
Feature: model-optimization, Property 7: Predictions are non-negative
Feature: model-optimization, Property 8: API sigma fallback is consistent
```

**Property test configuration**:
```python
from hypothesis import given, settings, HealthCheck
from hypothesis import strategies as st

@settings(max_examples=100, suppress_health_check=[HealthCheck.too_slow])
@given(...)
def test_property_N_...(...)
```

### Integration Test

After running `train_pipeline.py` end-to-end on `session_dataset.csv`:
- Assert `waste_model.pkl` and `model_meta.pkl` exist and are loadable
- Assert `sigma_map` has 12 keys
- Assert achieved service level on held-out test set ≥ 90%
- Assert mean CV MAE < 3.0 kg (improvement over current 2.80 kg baseline with proper CV)
