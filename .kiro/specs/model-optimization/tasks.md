# Implementation Plan: Model Optimization

## Overview

Implement the optimized training pipeline for Propely's food waste prediction system. The work is split into five incremental steps: feature engineering update, core pipeline scaffolding, model comparison + tuning, sigma fix + service-level validation, and API integration. Tests are co-located with each step so bugs are caught early.

## Tasks

- [x] 1. Add waste_lag_14 to feature_engineering.py
  - In the lag feature block of `feature_engineering.py`, add `session_df["waste_lag_14"] = grp["Waste_Weight_kg"].shift(14)` after the existing `waste_lag_7` line.
  - Regenerate `session_dataset.csv` by running `feature_engineering.py` and verify the new column is present.
  - _Requirements: 4.5_

- [x] 2. Scaffold train_pipeline.py with temporal CV and metrics
  - [x] 2.1 Implement `make_folds(df, n_folds=4, test_days=7)` returning a list of `(train_idx, test_idx)` tuples using expanding-window logic on the `Date` column.
    - Ensure no date in a test window appears in the same fold's training set.
    - _Requirements: 1.1_
  - [ ]* 2.2 Write property test for CV fold correctness (Property 1)
    - **Property 1: CV folds are strictly non-overlapping and chronological**
    - **Validates: Requirements 1.1, 1.3**
    - Use Hypothesis to generate random date ranges and assert: (a) test dates never appear in the same fold's train set, (b) fold i test dates are all earlier than fold i+1 test dates.
  - [x] 2.3 Implement `evaluate_model(model, folds, X, y)` returning a dict with per-fold and mean MAE, RMSE, MAPE, and sMAPE.
    - sMAPE formula: `200 * |y - ŷ| / (|y| + |ŷ| + 1e-8)`, mean across sessions.
    - Log a warning when any fold's MAPE > 60%.
    - _Requirements: 1.2, 1.4, 6.1_
  - [ ]* 2.4 Write property test for sMAPE bounds (Property 6)
    - **Property 6: sMAPE is bounded between 0 and 200**
    - **Validates: Requirements 6.1**
    - Use Hypothesis with `st.floats(min_value=0, max_value=1000)` for both y and ŷ; assert result ∈ [0, 200].

- [x] 3. Implement multi-model comparison and Optuna tuning
  - [x] 3.1 Implement `compare_models(folds, X, y)` that trains LightGBM, XGBoost, CatBoost, RandomForest, and Ridge with default params on each fold and returns a comparison DataFrame (model name, mean MAE, mean RMSE, mean MAPE).
    - Wrap each model in a try/except; skip and log a warning if the library is not installed.
    - _Requirements: 3.1, 3.2, 3.5_
  - [ ]* 3.2 Write property test for identical folds across models (Property 4)
    - **Property 4: Model comparison uses identical folds**
    - **Validates: Requirements 3.2**
    - Capture the fold indices used per model and assert they are identical for all models in the comparison.
  - [x] 3.3 Implement `tune_model(model_cls, folds, X, y, n_trials=50)` using Optuna.
    - Objective function returns mean CV MAE across folds.
    - Search spaces defined in the design document for each model class.
    - Return best params dict.
    - _Requirements: 2.1, 2.2, 2.3_
  - [x] 3.4 Wire comparison and tuning: run `compare_models`, select the model with the lowest mean MAE, then run `tune_model` on that model class.
    - _Requirements: 3.3, 3.4_
  - [ ]* 3.5 Write unit test asserting model selection picks the minimum-MAE model
    - Inject a mock comparison DataFrame with known MAE values; assert the selected model name matches the row with the lowest mean MAE.
    - _Requirements: 3.3_

- [x] 4. Feature selection and per-segment sigma
  - [x] 4.1 Implement `select_features(model, X, y, cv_folds)` using sklearn's `permutation_importance`.
    - Compute mean permutation importance across folds.
    - Return the list of features whose mean importance > 0 (removing it does not improve MAE).
    - Ensure `food_category_encoded` and `item_popularity_score` are in the candidate set.
    - _Requirements: 4.1, 4.2, 4.3_
  - [ ]* 4.2 Write property test for feature selection (Property 5)
    - **Property 5: Feature selection never worsens cross-validated MAE**
    - **Validates: Requirements 4.2, 4.3**
    - Use Hypothesis to generate random subsets of features; assert that the subset returned by `select_features` has CV MAE ≤ the full candidate set's CV MAE.
  - [x] 4.3 Implement `compute_segment_sigma(oof_residuals_df)` where `oof_residuals_df` has columns `[Meal, Canteen_Section, residual]`.
    - Group by `(Meal, Canteen_Section)`, compute std of residuals per group.
    - Also compute global sigma (std of all residuals) and conformal P90 (90th percentile of absolute residuals).
    - Return `sigma_map` dict with keys like `"Breakfast_A"`, plus `global_sigma` and `conformal_p90`.
    - _Requirements: 5.1, 5.2, 5.6_
  - [ ]* 4.4 Write property test for per-segment sigma (Property 2)
    - **Property 2: Per-segment sigma is computed from out-of-fold residuals only**
    - **Validates: Requirements 5.1, 5.2**
    - Use Hypothesis to generate synthetic OOF residual DataFrames; assert `sigma_map[key] == np.std(residuals_for_that_segment)` for all keys.
  - [x] 4.5 Collect out-of-fold residuals during CV (in `evaluate_model`) and pass them to `compute_segment_sigma`.
    - _Requirements: 5.1_

- [x] 5. Final retrain, artefact saving, and service-level validation
  - [x] 5.1 Retrain the Optimized_Model on the full training set (all data before the held-out test window) using the best Optuna hyperparameters and the selected feature set.
    - _Requirements: 2.5_
  - [x] 5.2 Evaluate on the held-out test set (last 4 days of dataset). Compute MAE, RMSE, MAPE, sMAPE, and service level using Per_Segment_Sigma with k=1.5.
    - Assert service level ≥ 90%; log a warning if not met.
    - _Requirements: 5.4_
  - [ ]* 5.3 Write property test for service level monotonicity (Property 3)
    - **Property 3: Service level monotonically increases with k**
    - **Validates: Requirements 5.4**
    - Use Hypothesis to generate random prediction arrays, actual arrays, and sigma values; assert `service_level(k=2.0) >= service_level(k=1.5) >= service_level(k=1.0)`.
  - [ ]* 5.4 Write property test for non-negative predictions (Property 7)
    - **Property 7: Predictions are non-negative**
    - **Validates: Requirements 5.4, 8.1**
    - Use Hypothesis to generate random feature vectors within realistic ranges; assert all model predictions after clipping are ≥ 0.
  - [x] 5.5 Run `run_rolling_retrain(df, feature_cols, target)` and compute Pearson correlation between training size and test MAE. Log a warning if correlation is not negative.
    - _Requirements: 7.1, 7.2, 7.3_
  - [x] 5.6 Save `waste_model.pkl` and `model_meta.pkl` with the extended schema (sigma_map, conformal_p90, best_params, cv_results, trained_at).
    - _Requirements: 5.2, 2.4_
  - [x] 5.7 Write `model_results.txt` with: CV fold results table, model comparison table, selected model + best params, feature importance, per-segment sigma table, service level, rolling retrain table, and quartile-level MAE/MAPE breakdown.
    - _Requirements: 1.2, 3.4, 4.4, 6.2, 7.4_

- [x] 6. Checkpoint — ensure all tests pass
  - Run `pytest tests/ -v` and confirm all unit and property tests pass. Ask the user if any questions arise before proceeding.

- [x] 7. Update api.py for per-segment sigma and /model-info
  - [x] 7.1 Replace the global `SIGMA` buffer calculation in `_run_prediction` with a per-segment lookup: `sigma_map.get(f"{meal}_{section}", global_sigma)`.
    - _Requirements: 8.2, 8.3_
  - [ ]* 7.2 Write property test for API sigma lookup (Properties 8a and 8b)
    - **Property 8: API sigma fallback is consistent**
    - **Validates: Requirements 5.5, 8.3**
    - Use Hypothesis to generate (meal, section) pairs; for pairs in sigma_map assert buffer uses segment sigma; for pairs not in sigma_map assert buffer uses global sigma.
  - [x] 7.3 Add `/model-info` GET endpoint returning `model_name`, `trained_at`, `feature_cols`, `sigma_map`, `best_params` from `model_meta.pkl`.
    - _Requirements: 8.4_
  - [ ]* 7.4 Write unit test for /model-info endpoint
    - Mock `model_meta.pkl` with known values; assert the response JSON contains all required keys.
    - _Requirements: 8.4_

- [x] 8. Final checkpoint — ensure all tests pass
  - Run `pytest tests/ -v` and confirm all tests pass. Verify `waste_model.pkl` and `model_meta.pkl` load correctly in `api.py`. Ask the user if any questions arise.

## Notes

- Tasks marked with `*` are optional and can be skipped for a faster MVP.
- Each task references specific requirements for traceability.
- Property tests use Hypothesis with `@settings(max_examples=100)`.
- The held-out test window (last 4 days) must never be used during CV or tuning.
- `train_pipeline.py` is a new file; `model_and_optimize.py` can be kept as a backup.
