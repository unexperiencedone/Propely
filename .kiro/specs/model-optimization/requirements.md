# Requirements Document

## Introduction

The Propely food waste prediction system for a Kolkata hostel kitchen currently uses a fixed-hyperparameter LightGBM model with a global safety buffer. The model achieves a MAPE of 41.7% and a service level of only 66.1% — far below the 93% target implied by the k=1.5 buffer. This optimization effort aims to improve prediction accuracy, fix the broken safety-buffer calculation, add proper cross-validation and hyperparameter tuning, incorporate unused features, and compare multiple model architectures so that the system reliably meets its service-level target.

## Glossary

- **Session**: A unique combination of Date × Meal × Canteen_Section (the unit of prediction).
- **Waste_Weight_kg**: Total food waste in kilograms for a session (the prediction target).
- **Service_Level**: Fraction of sessions where the recommended cook quantity ≥ actual waste; target ≥ 93%.
- **MAPE**: Mean Absolute Percentage Error; measures relative prediction error.
- **MAE**: Mean Absolute Error in kilograms per session.
- **RMSE**: Root Mean Squared Error in kilograms per session.
- **σ (sigma)**: Standard deviation of model residuals, used to compute the safety buffer.
- **Safety_Buffer**: Additional quantity added to the point prediction: k × σ, where k controls the service level.
- **Lag_Feature**: A feature derived from a past value of the target (e.g., waste yesterday, waste last week).
- **Rolling_Feature**: A feature derived from a rolling window statistic (e.g., 3-day rolling mean waste).
- **Temporal_CV**: Time-series cross-validation that respects chronological order to avoid data leakage.
- **Optuna**: A hyperparameter optimisation framework using Bayesian search.
- **Candidate_Model**: Any ML algorithm evaluated during model comparison (LightGBM, XGBoost, CatBoost, Random Forest, Ridge).
- **Optimized_Model**: The Candidate_Model with the best validated performance after tuning.
- **Per_Segment_Sigma**: A σ value computed separately for each (Meal, Canteen_Section) combination.
- **Conformal_Interval**: A statistically valid prediction interval derived from held-out calibration residuals.
- **Trainer**: The model training and evaluation pipeline (model_and_optimize.py and its successor).
- **API**: The FastAPI inference service (api.py).
- **Feature_Engineer**: The feature engineering pipeline (feature_engineering.py).

---

## Requirements

### Requirement 1: Establish Proper Cross-Validation

**User Story:** As a data scientist, I want time-series cross-validation with multiple folds, so that model performance estimates are reliable and not inflated by a single lucky split.

#### Acceptance Criteria

1. THE Trainer SHALL implement temporal cross-validation using at least 4 expanding-window folds, where each fold's test window is 7 days and training data is all sessions before that window.
2. WHEN cross-validation is run, THE Trainer SHALL report MAE, RMSE, and MAPE for each fold and their mean ± standard deviation across folds.
3. THE Trainer SHALL use cross-validation scores (not single-split scores) as the primary metric for model selection and hyperparameter tuning.
4. IF any fold produces a MAPE greater than 60%, THEN THE Trainer SHALL log a warning identifying that fold and its date range.

---

### Requirement 2: Hyperparameter Tuning

**User Story:** As a data scientist, I want automated hyperparameter search, so that the model is not stuck at arbitrary default values.

#### Acceptance Criteria

1. THE Trainer SHALL use Optuna to search hyperparameters for each Candidate_Model over at least 50 trials.
2. WHEN tuning, THE Trainer SHALL optimise for mean cross-validated MAE across all folds.
3. THE Trainer SHALL search the following parameter ranges for LightGBM: n_estimators ∈ [100, 1000], learning_rate ∈ [0.01, 0.3], max_depth ∈ [3, 10], num_leaves ∈ [15, 127], min_child_samples ∈ [5, 50], subsample ∈ [0.5, 1.0], colsample_bytree ∈ [0.5, 1.0].
4. THE Trainer SHALL persist the best hyperparameters for each Candidate_Model to a JSON file alongside the saved model artefacts.
5. WHEN tuning is complete, THE Trainer SHALL retrain the Optimized_Model on the full training set using the best hyperparameters before final evaluation.

---

### Requirement 3: Model Comparison

**User Story:** As a data scientist, I want to compare multiple algorithms, so that the best model for this dataset is selected rather than assuming LightGBM is optimal.

#### Acceptance Criteria

1. THE Trainer SHALL evaluate at least the following Candidate_Models: LightGBM, XGBoost, CatBoost, Random Forest (sklearn), and Ridge Regression.
2. WHEN comparing models, THE Trainer SHALL use identical cross-validation folds and feature sets for all Candidate_Models.
3. THE Trainer SHALL rank Candidate_Models by mean cross-validated MAE and select the Optimized_Model as the one with the lowest mean MAE.
4. THE Trainer SHALL produce a comparison table showing MAE, RMSE, and MAPE for every Candidate_Model.
5. WHERE a Candidate_Model library is not installed, THE Trainer SHALL skip that model and log a warning rather than raising an exception.

---

### Requirement 4: Feature Utilisation

**User Story:** As a data scientist, I want all engineered features to be evaluated for inclusion, so that the model uses the most informative signals available.

#### Acceptance Criteria

1. THE Trainer SHALL include food_category_encoded and item_popularity_score in the candidate feature set evaluated during model training.
2. THE Trainer SHALL perform feature selection using permutation importance or SHAP values and report which features contribute positively to cross-validated MAE.
3. WHEN a feature's permutation importance is negative (i.e., removing it improves MAE), THE Trainer SHALL exclude that feature from the final model.
4. THE Trainer SHALL report the final selected feature set in model_results.txt alongside the feature importance scores.
5. THE Feature_Engineer SHALL add a waste_lag_14 feature (same day two weeks ago) to capture fortnightly patterns.

---

### Requirement 5: Fix the Safety Buffer Calculation

**User Story:** As a kitchen manager, I want the recommended cook quantity to actually achieve the target service level, so that we do not run out of food.

#### Acceptance Criteria

1. THE Trainer SHALL compute Per_Segment_Sigma separately for each (Meal, Canteen_Section) combination using out-of-fold residuals from cross-validation, not training residuals.
2. WHEN the Optimized_Model is saved, THE Trainer SHALL persist Per_Segment_Sigma values for all 12 segments (4 sections × 3 meals) to model_meta.pkl.
3. THE API SHALL use the Per_Segment_Sigma for the requested (Meal, Canteen_Section) when computing the safety buffer at inference time.
4. THE Trainer SHALL verify that the achieved service level on the held-out test set is ≥ 90% when k=1.5 is applied using Per_Segment_Sigma.
5. IF Per_Segment_Sigma for a segment is unavailable (e.g., new segment), THEN THE API SHALL fall back to the global σ computed from all out-of-fold residuals.
6. THE Trainer SHALL also compute and store a Conformal_Interval at the 90th percentile of absolute out-of-fold residuals as an alternative to the Gaussian buffer, and report which method achieves higher service level on the test set.

---

### Requirement 6: Reduce MAPE on Low-Waste Sessions

**User Story:** As a data scientist, I want the model to handle near-zero waste sessions without inflating MAPE, so that the reported accuracy metric is meaningful.

#### Acceptance Criteria

1. THE Trainer SHALL compute sMAPE (symmetric MAPE) in addition to standard MAPE, and report both metrics.
2. THE Trainer SHALL segment evaluation metrics by waste quartile (Q1 < 25th percentile, Q2, Q3, Q4 ≥ 75th percentile) and report MAE and MAPE per quartile.
3. WHEN standard MAPE exceeds 50% on the test set, THE Trainer SHALL log a warning and recommend switching to sMAPE as the primary accuracy metric.
4. THE Trainer SHALL apply a log1p target transformation as an optional training mode and compare its cross-validated MAE against the untransformed baseline.

---

### Requirement 7: Adaptive Retraining Validation

**User Story:** As a data scientist, I want to confirm that the model improves as more data accumulates, so that the rolling retrain strategy is validated.

#### Acceptance Criteria

1. THE Trainer SHALL run a rolling retrain simulation with weekly retraining, reporting MAE and RMSE for each week's held-out window.
2. WHEN the rolling simulation is complete, THE Trainer SHALL compute the Pearson correlation between training-set size and test MAE; a negative correlation indicates improvement with more data.
3. IF the correlation is not negative (model does not improve with more data), THEN THE Trainer SHALL log a warning recommending investigation of data quality or feature drift.
4. THE Trainer SHALL report the rolling simulation results in model_results.txt with a clear trend indicator.

---

### Requirement 8: Updated API Integration

**User Story:** As a kitchen manager, I want the API to use the improved model and per-segment buffers, so that predictions served to the dashboard are more accurate.

#### Acceptance Criteria

1. WHEN the Optimized_Model artefacts (waste_model.pkl, model_meta.pkl) are replaced, THE API SHALL load the new artefacts without code changes to api.py beyond the sigma lookup logic.
2. THE API SHALL look up Per_Segment_Sigma from model_meta.pkl using the (meal, section) key when computing buffer_kg.
3. WHEN Per_Segment_Sigma is not found for a (meal, section) pair, THE API SHALL use the global fallback sigma and log a warning.
4. THE API SHALL expose a /model-info endpoint that returns the model name, training date, feature list, and per-segment sigma values.
