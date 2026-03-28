"""
train_pipeline.py — Optimized Training Pipeline
Food Waste Optimization — Urban Institutional Kitchen (Kolkata Hostel)
======================================================================
Replaces model_and_optimize.py with:
  - Temporal cross-validation (expanding window)
  - Multi-model comparison
  - Optuna hyperparameter tuning
  - Feature selection via permutation importance
  - Per-segment sigma (out-of-fold residuals)
  - Extended model_meta.pkl schema

Run: python train_pipeline.py [--trials 50] [--k 1.5] [--log-target]
"""

import argparse
import logging
import warnings
from datetime import datetime
from typing import List, Tuple, Dict, Any, Optional

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
INPUT_FILE = "session_dataset.csv"
OUT_MODEL  = "waste_model.pkl"
OUT_META   = "model_meta.pkl"
OUT_RESULTS = "model_results.txt"

K_BUFFER = 1.5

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

TARGET = "Waste_Weight_kg"


# ─────────────────────────────────────────────────────────────────────────────
# 1. TEMPORAL CROSS-VALIDATION FOLDS
# ─────────────────────────────────────────────────────────────────────────────

def make_folds(
    df: pd.DataFrame,
    n_folds: int = 4,
    test_days: int = 7,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Build expanding-window temporal CV folds.

    The dataset is split so that the last (n_folds * test_days) days are used
    for CV windows, with each fold's test window being `test_days` days long
    and training on all data strictly before that window.

    Parameters
    ----------
    df : DataFrame with a 'Date' column (datetime).
    n_folds : number of CV folds (default 4).
    test_days : number of days in each test window (default 7).

    Returns
    -------
    List of (train_idx, test_idx) tuples — integer positional indices into df.

    Guarantees
    ----------
    - No date in a test window appears in the same fold's training set.
    - Fold i test dates are all strictly earlier than fold i+1 test dates.
    """
    if "Date" not in df.columns:
        raise ValueError("DataFrame must have a 'Date' column")

    dates = pd.to_datetime(df["Date"])
    all_dates = sorted(dates.unique())

    if len(all_dates) < n_folds * test_days + test_days:
        raise ValueError(
            f"Not enough unique dates ({len(all_dates)}) for {n_folds} folds "
            f"of {test_days} days each (need at least {n_folds * test_days + test_days})."
        )

    # The last n_folds * test_days unique dates form the CV windows
    cv_dates = all_dates[-(n_folds * test_days):]

    folds = []
    for i in range(n_folds):
        test_window = cv_dates[i * test_days : (i + 1) * test_days]
        test_start  = test_window[0]

        # Training: all rows strictly before the test window start
        train_mask = dates < test_start
        test_mask  = dates.isin(test_window)

        train_idx = np.where(train_mask)[0]
        test_idx  = np.where(test_mask)[0]

        if len(train_idx) < 10:
            logger.warning(
                "Fold %d has only %d training rows — skipping.", i + 1, len(train_idx)
            )
            continue

        folds.append((train_idx, test_idx))
        logger.info(
            "Fold %d: train=%d rows (up to %s), test=%d rows (%s – %s)",
            i + 1,
            len(train_idx),
            pd.Timestamp(test_start).date() - pd.Timedelta(days=1),
            len(test_idx),
            pd.Timestamp(test_window[0]).date(),
            pd.Timestamp(test_window[-1]).date(),
        )

    return folds


# ─────────────────────────────────────────────────────────────────────────────
# 2. METRICS HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Symmetric MAPE: 200 * |y - ŷ| / (|y| + |ŷ| + 1e-8), mean across sessions.
    Result is always in [0, 200].
    """
    numerator   = np.abs(y_true - y_pred)
    denominator = np.abs(y_true) + np.abs(y_pred) + 1e-8
    return float(np.mean(200.0 * numerator / denominator))


def _fold_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    residuals = y_true - y_pred
    mae  = float(np.mean(np.abs(residuals)))
    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    mape = float(np.mean(np.abs(residuals / (np.abs(y_true) + 1e-6))) * 100)
    smape = _smape(y_true, y_pred)
    return {"mae": mae, "rmse": rmse, "mape": mape, "smape": smape}


# ─────────────────────────────────────────────────────────────────────────────
# 3. EVALUATE MODEL ACROSS FOLDS
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_model(
    model,
    folds: List[Tuple[np.ndarray, np.ndarray]],
    X: pd.DataFrame,
    y: pd.Series,
    segment_df: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """
    Evaluate a model using pre-built temporal CV folds.

    Parameters
    ----------
    model       : sklearn-compatible estimator (must implement fit/predict).
    folds       : list of (train_idx, test_idx) from make_folds().
    X           : feature DataFrame (all rows).
    y           : target Series (all rows).
    segment_df  : optional DataFrame aligned with X/y that contains 'Meal' and
                  'Canteen_Section' columns.  When provided, out-of-fold residuals
                  are collected with segment labels and passed to
                  compute_segment_sigma; the result is included in the returned
                  dict under 'sigma_result'.  Requirements: 5.1

    Returns
    -------
    dict with keys:
      - 'fold_results'  : list of per-fold metric dicts
      - 'mean_mae'      : float
      - 'std_mae'       : float
      - 'mean_rmse'     : float
      - 'mean_mape'     : float
      - 'mean_smape'    : float
      - 'oof_residuals' : list of (true, pred) arrays per fold
      - 'sigma_result'  : dict from compute_segment_sigma (only if segment_df given)
    """
    X_arr = X.values if isinstance(X, pd.DataFrame) else X
    y_arr = y.values if isinstance(y, pd.Series) else y

    fold_results: List[Dict[str, float]] = []
    oof_residuals: List[Tuple[np.ndarray, np.ndarray]] = []

    # Collect labelled residuals for per-segment sigma (task 4.5)
    labelled_residual_rows: List[Dict[str, Any]] = []
    collect_segments = (
        segment_df is not None
        and "Meal" in segment_df.columns
        and "Canteen_Section" in segment_df.columns
    )

    for fold_num, (train_idx, test_idx) in enumerate(folds, start=1):
        X_train, y_train = X_arr[train_idx], y_arr[train_idx]
        X_test,  y_test  = X_arr[test_idx],  y_arr[test_idx]

        model.fit(X_train, y_train)
        y_pred = np.maximum(model.predict(X_test), 0.0)

        metrics = _fold_metrics(y_test, y_pred)
        fold_results.append({"fold": fold_num, **metrics})
        oof_residuals.append((y_test, y_pred))

        if metrics["mape"] > 60.0:
            logger.warning(
                "Fold %d MAPE=%.1f%% exceeds 60%% threshold.",
                fold_num,
                metrics["mape"],
            )

        logger.info(
            "Fold %d — MAE=%.3f  RMSE=%.3f  MAPE=%.1f%%  sMAPE=%.1f%%",
            fold_num,
            metrics["mae"],
            metrics["rmse"],
            metrics["mape"],
            metrics["smape"],
        )

        # Collect per-segment residuals (task 4.5)
        if collect_segments:
            seg_slice = segment_df.iloc[test_idx]
            residuals = y_test - y_pred
            for i, (meal, section) in enumerate(
                zip(seg_slice["Meal"].values, seg_slice["Canteen_Section"].values)
            ):
                labelled_residual_rows.append({
                    "Meal":            meal,
                    "Canteen_Section": section,
                    "residual":        residuals[i],
                })

    maes   = [r["mae"]   for r in fold_results]
    rmses  = [r["rmse"]  for r in fold_results]
    mapes  = [r["mape"]  for r in fold_results]
    smapes = [r["smape"] for r in fold_results]

    result: Dict[str, Any] = {
        "fold_results":  fold_results,
        "mean_mae":      float(np.mean(maes)),
        "std_mae":       float(np.std(maes)),
        "mean_rmse":     float(np.mean(rmses)),
        "mean_mape":     float(np.mean(mapes)),
        "mean_smape":    float(np.mean(smapes)),
        "oof_residuals": oof_residuals,
    }

    # Task 4.5 — compute per-segment sigma from collected OOF residuals
    if collect_segments and labelled_residual_rows:
        oof_df = pd.DataFrame(labelled_residual_rows)
        result["sigma_result"] = compute_segment_sigma(oof_df)

    return result


# ─────────────────────────────────────────────────────────────────────────────
# STUBS — implemented in later tasks
# ─────────────────────────────────────────────────────────────────────────────

def compare_models(
    folds: List[Tuple[np.ndarray, np.ndarray]],
    X: pd.DataFrame,
    y: pd.Series,
) -> pd.DataFrame:
    """
    Train each Candidate_Model with default params on every fold and return
    a comparison DataFrame sorted by mean MAE (ascending).

    Columns: model_name, mean_mae, mean_rmse, mean_mape

    Libraries that are not installed are skipped with a warning.
    Requirements: 3.1, 3.2, 3.5
    """
    # Build candidate registry — import lazily so missing libs don't crash
    candidates: Dict[str, Any] = {}

    try:
        import lightgbm as lgb
        candidates["LightGBM"] = lgb.LGBMRegressor(random_state=42, verbose=-1)
    except ImportError:
        logger.warning("LightGBM not installed — skipping.")

    try:
        import xgboost as xgb
        candidates["XGBoost"] = xgb.XGBRegressor(random_state=42, verbosity=0)
    except ImportError:
        logger.warning("XGBoost not installed — skipping.")

    try:
        from catboost import CatBoostRegressor
        candidates["CatBoost"] = CatBoostRegressor(random_state=42, verbose=0)
    except ImportError:
        logger.warning("CatBoost not installed — skipping.")

    try:
        from sklearn.ensemble import RandomForestRegressor
        candidates["RandomForest"] = RandomForestRegressor(random_state=42, n_jobs=-1)
    except ImportError:
        logger.warning("RandomForest (sklearn) not installed — skipping.")

    try:
        from sklearn.linear_model import Ridge as _Ridge
        candidates["Ridge"] = _Ridge()
    except ImportError:
        logger.warning("Ridge (sklearn) not installed — skipping.")

    rows = []
    for name, model in candidates.items():
        try:
            logger.info("Comparing model: %s", name)
            result = evaluate_model(model, folds, X, y)
            rows.append({
                "model_name": name,
                "mean_mae":   result["mean_mae"],
                "mean_rmse":  result["mean_rmse"],
                "mean_mape":  result["mean_mape"],
            })
            logger.info(
                "  %s — MAE=%.3f  RMSE=%.3f  MAPE=%.1f%%",
                name, result["mean_mae"], result["mean_rmse"], result["mean_mape"],
            )
        except Exception as exc:
            logger.warning("Model %s failed during comparison: %s — skipping.", name, exc)

    comparison_df = pd.DataFrame(rows).sort_values("mean_mae").reset_index(drop=True)
    return comparison_df


# ─────────────────────────────────────────────────────────────────────────────
# HYPERPARAMETER SEARCH SPACES
# ─────────────────────────────────────────────────────────────────────────────

def _build_trial_params(trial, model_name: str) -> Dict[str, Any]:
    """Suggest hyperparameters for a given model using an Optuna trial."""
    if model_name == "LightGBM":
        return {
            "n_estimators":      trial.suggest_int("n_estimators", 100, 1000),
            "learning_rate":     trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_depth":         trial.suggest_int("max_depth", 3, 10),
            "num_leaves":        trial.suggest_int("num_leaves", 15, 127),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
            "subsample":         trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "verbose": -1,
            "random_state": 42,
        }
    elif model_name == "XGBoost":
        return {
            "n_estimators":    trial.suggest_int("n_estimators", 100, 1000),
            "learning_rate":   trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_depth":       trial.suggest_int("max_depth", 3, 10),
            "subsample":       trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree":trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha":       trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            "reg_lambda":      trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
            "verbosity": 0,
            "random_state": 42,
        }
    elif model_name == "CatBoost":
        return {
            "iterations":    trial.suggest_int("iterations", 100, 1000),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "depth":         trial.suggest_int("depth", 3, 10),
            "l2_leaf_reg":   trial.suggest_float("l2_leaf_reg", 1.0, 10.0),
            "verbose": 0,
            "random_state": 42,
        }
    elif model_name == "RandomForest":
        return {
            "n_estimators":    trial.suggest_int("n_estimators", 100, 500),
            "max_depth":       trial.suggest_int("max_depth", 3, 15),
            "min_samples_leaf":trial.suggest_int("min_samples_leaf", 2, 20),
            "max_features":    trial.suggest_float("max_features", 0.3, 1.0),
            "random_state": 42,
            "n_jobs": -1,
        }
    elif model_name == "Ridge":
        return {
            "alpha": trial.suggest_float("alpha", 0.01, 100.0, log=True),
        }
    else:
        raise ValueError(f"Unknown model name for tuning: {model_name}")


def tune_model(
    model_cls,
    folds: List[Tuple[np.ndarray, np.ndarray]],
    X: pd.DataFrame,
    y: pd.Series,
    n_trials: int = 50,
    model_name: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Run an Optuna study to find the best hyperparameters for model_cls.

    Objective: minimise mean cross-validated MAE across all folds.

    Parameters
    ----------
    model_cls   : uninstantiated sklearn-compatible class.
    folds       : list of (train_idx, test_idx) from make_folds().
    X           : feature DataFrame.
    y           : target Series.
    n_trials    : number of Optuna trials (default 50).
    model_name  : string key used to select the search space (inferred from
                  class name if not provided).

    Returns
    -------
    dict of best hyperparameters.

    Requirements: 2.1, 2.2, 2.3
    """
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    # Infer model name from class if not provided
    if model_name is None:
        cls_name = model_cls.__name__
        name_map = {
            "LGBMRegressor":         "LightGBM",
            "XGBRegressor":          "XGBoost",
            "CatBoostRegressor":     "CatBoost",
            "RandomForestRegressor": "RandomForest",
            "Ridge":                 "Ridge",
        }
        model_name = name_map.get(cls_name, cls_name)

    X_arr = X.values if isinstance(X, pd.DataFrame) else X
    y_arr = y.values if isinstance(y, pd.Series) else y

    def objective(trial):
        params = _build_trial_params(trial, model_name)
        model = model_cls(**params)
        maes = []
        for train_idx, test_idx in folds:
            model.fit(X_arr[train_idx], y_arr[train_idx])
            y_pred = np.maximum(model.predict(X_arr[test_idx]), 0.0)
            maes.append(float(np.mean(np.abs(y_arr[test_idx] - y_pred))))
        return float(np.mean(maes))

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_params = study.best_params
    logger.info(
        "Tuning complete for %s — best MAE=%.4f after %d trials",
        model_name, study.best_value, n_trials,
    )
    logger.info("Best params: %s", best_params)
    return best_params


def select_features(
    model,
    X: pd.DataFrame,
    y: pd.Series,
    cv_folds: List[Tuple[np.ndarray, np.ndarray]],
    n_repeats: int = 5,
    random_state: int = 42,
) -> List[str]:
    """
    Select features using permutation importance averaged across CV folds.

    For each fold, the model is trained on the training split and permutation
    importance is computed on the test split.  Features whose mean importance
    across all folds is > 0 are retained (removing them would not improve MAE).

    `food_category_encoded` and `item_popularity_score` are always included in
    the candidate set evaluated here (they must be columns of X).

    Parameters
    ----------
    model       : sklearn-compatible estimator.
    X           : feature DataFrame — columns are the candidate feature names.
    y           : target Series.
    cv_folds    : list of (train_idx, test_idx) from make_folds().
    n_repeats   : number of permutation repeats per fold (default 5).
    random_state: RNG seed for reproducibility.

    Returns
    -------
    List of feature names whose mean permutation importance > 0.

    Requirements: 4.1, 4.2, 4.3
    """
    from sklearn.inspection import permutation_importance

    feature_names = list(X.columns)
    X_arr = X.values
    y_arr = y.values if isinstance(y, pd.Series) else y

    # Accumulate importance scores per feature across folds
    importance_sum = np.zeros(len(feature_names))
    fold_count = 0

    for train_idx, test_idx in cv_folds:
        X_train, y_train = X_arr[train_idx], y_arr[train_idx]
        X_test,  y_test  = X_arr[test_idx],  y_arr[test_idx]

        model.fit(X_train, y_train)

        result = permutation_importance(
            model, X_test, y_test,
            n_repeats=n_repeats,
            random_state=random_state,
            scoring="neg_mean_absolute_error",
        )
        # Higher importance = removing the feature increases MAE (positive = useful)
        importance_sum += result.importances_mean
        fold_count += 1

    if fold_count == 0:
        logger.warning("select_features: no valid folds — returning all features.")
        return feature_names

    mean_importance = importance_sum / fold_count

    selected = [
        name for name, imp in zip(feature_names, mean_importance) if imp > 0
    ]

    logger.info(
        "Feature selection: %d / %d features retained (mean importance > 0)",
        len(selected), len(feature_names),
    )
    for name, imp in sorted(zip(feature_names, mean_importance), key=lambda x: -x[1]):
        logger.info("  %-35s  importance=%.6f  %s", name, imp, "✓" if imp > 0 else "✗")

    return selected


def compute_segment_sigma(
    oof_residuals_df: pd.DataFrame,
) -> Dict[str, Any]:
    """
    Compute per-segment sigma from out-of-fold residuals.

    Parameters
    ----------
    oof_residuals_df : DataFrame with columns [Meal, Canteen_Section, residual].
                       Residuals should be (y_true - y_pred) from test folds only.

    Returns
    -------
    dict with:
      - sigma_map      : {f"{Meal}_{Canteen_Section}": float} — per-segment std
      - global_sigma   : float — std of all residuals
      - conformal_p90  : float — 90th percentile of absolute residuals

    Requirements: 5.1, 5.2, 5.6
    """
    required_cols = {"Meal", "Canteen_Section", "residual"}
    if not required_cols.issubset(oof_residuals_df.columns):
        raise ValueError(
            f"oof_residuals_df must have columns {required_cols}; "
            f"got {set(oof_residuals_df.columns)}"
        )

    residuals_all = oof_residuals_df["residual"].values

    global_sigma  = float(np.std(residuals_all))
    conformal_p90 = float(np.percentile(np.abs(residuals_all), 90))

    sigma_map: Dict[str, float] = {}
    for (meal, section), grp in oof_residuals_df.groupby(["Meal", "Canteen_Section"]):
        key = f"{meal}_{section}"
        seg_std = float(np.std(grp["residual"].values))
        if np.isnan(seg_std):
            logger.warning(
                "Segment '%s' has NaN sigma — will fall back to global sigma.", key
            )
            seg_std = global_sigma
        sigma_map[key] = seg_std

    logger.info(
        "compute_segment_sigma: %d segments, global_sigma=%.4f, conformal_p90=%.4f",
        len(sigma_map), global_sigma, conformal_p90,
    )

    return {
        "sigma_map":     sigma_map,
        "global_sigma":  global_sigma,
        "conformal_p90": conformal_p90,
    }


def compute_service_level(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sigma_values: np.ndarray,
    k: float = 1.5,
) -> float:
    """
    Fraction of sessions where recommended quantity (pred + k*sigma) >= actual waste.

    Parameters
    ----------
    y_true        : actual waste values
    y_pred        : model point predictions (already clipped to >= 0)
    sigma_values  : per-session sigma (from sigma_map or global fallback)
    k             : buffer multiplier (default 1.5)

    Returns
    -------
    float in [0, 1]
    """
    recommended = y_pred + k * sigma_values
    return float(np.mean(recommended >= y_true))


def run_rolling_retrain(
    df: pd.DataFrame,
    feature_cols: List[str],
    target: str,
    retrain_freq_days: int = 7,
) -> pd.DataFrame:
    """
    Rolling retrain simulation: retrain weekly, evaluate on the next week.

    For each window, trains on all data up to the window start and evaluates
    on the next `retrain_freq_days` days.

    Parameters
    ----------
    df               : full session DataFrame with 'Date' column.
    feature_cols     : list of feature column names.
    target           : target column name.
    retrain_freq_days: retraining cadence in days (default 7).

    Returns
    -------
    DataFrame with columns: window_start, window_end, train_size, mae, rmse.

    Requirements: 7.1, 7.2, 7.3
    """
    try:
        import lightgbm as lgb
        ModelCls = lgb.LGBMRegressor
        model_kwargs = {"random_state": 42, "verbose": -1, "n_estimators": 200}
    except ImportError:
        from sklearn.linear_model import Ridge
        ModelCls = Ridge
        model_kwargs = {}

    dates = pd.to_datetime(df["Date"])
    all_dates = sorted(dates.unique())

    # Need at least 2 windows
    if len(all_dates) < retrain_freq_days * 2:
        logger.warning("Not enough dates for rolling retrain simulation.")
        return pd.DataFrame(columns=["window_start", "window_end", "train_size", "mae", "rmse"])

    rows = []
    # Start from the first full week, step by retrain_freq_days
    for i in range(retrain_freq_days, len(all_dates) - retrain_freq_days + 1, retrain_freq_days):
        train_end   = all_dates[i - 1]
        test_start  = all_dates[i]
        test_end_idx = min(i + retrain_freq_days - 1, len(all_dates) - 1)
        test_end    = all_dates[test_end_idx]

        train_mask = dates <= train_end
        test_mask  = (dates >= test_start) & (dates <= test_end)

        train_df = df[train_mask].dropna(subset=feature_cols + [target])
        test_df  = df[test_mask].dropna(subset=feature_cols + [target])

        if len(train_df) < 10 or len(test_df) == 0:
            continue

        model = ModelCls(**model_kwargs)
        model.fit(train_df[feature_cols].values, train_df[target].values)
        y_pred = np.maximum(model.predict(test_df[feature_cols].values), 0.0)
        y_true = test_df[target].values

        residuals = y_true - y_pred
        mae  = float(np.mean(np.abs(residuals)))
        rmse = float(np.sqrt(np.mean(residuals ** 2)))

        rows.append({
            "window_start": pd.Timestamp(test_start).date(),
            "window_end":   pd.Timestamp(test_end).date(),
            "train_size":   len(train_df),
            "mae":          mae,
            "rmse":         rmse,
        })

    result_df = pd.DataFrame(rows)

    if len(result_df) >= 2:
        from scipy.stats import pearsonr
        corr, _ = pearsonr(result_df["train_size"], result_df["mae"])
        logger.info("Rolling retrain: Pearson correlation (train_size vs MAE) = %.4f", corr)
        if corr >= 0:
            logger.warning(
                "Rolling retrain correlation is not negative (%.4f) — "
                "model may not improve with more data. Investigate data quality or feature drift.",
                corr,
            )
        else:
            logger.info("Rolling retrain: negative correlation confirms model improves with more data.")
    else:
        logger.warning("Not enough rolling windows to compute Pearson correlation.")

    return result_df


def save_artefacts(model, meta: Dict[str, Any], paths: Optional[Dict[str, str]] = None) -> None:
    """
    Persist the trained model and metadata to disk.

    Parameters
    ----------
    model : fitted sklearn-compatible estimator.
    meta  : dict matching the extended model_meta schema (see design doc).
    paths : optional dict with keys 'model' and 'meta' overriding defaults.

    Requirements: 5.2, 2.4
    """
    import pickle

    if paths is None:
        paths = {}

    model_path = paths.get("model", OUT_MODEL)
    meta_path  = paths.get("meta",  OUT_META)

    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    logger.info("Saved model → %s", model_path)

    with open(meta_path, "wb") as f:
        pickle.dump(meta, f)
    logger.info("Saved meta  → %s", meta_path)


def write_results_txt(
    path: str,
    cv_results: Dict[str, Any],
    comparison_df: pd.DataFrame,
    best_model_name: str,
    best_params: Dict[str, Any],
    feature_importance: List[Tuple[str, float]],
    sigma_result: Dict[str, Any],
    service_level: float,
    rolling_df: pd.DataFrame,
    test_metrics: Dict[str, float],
    y_test: np.ndarray,
    y_pred_test: np.ndarray,
) -> None:
    """
    Write a human-readable model_results.txt.

    Requirements: 1.2, 3.4, 4.4, 6.2, 7.4
    """
    lines = []

    def section(title: str) -> None:
        lines.append("")
        lines.append("=" * 70)
        lines.append(f"  {title}")
        lines.append("=" * 70)

    # ── CV fold results ──────────────────────────────────────────────────────
    section("1. CROSS-VALIDATION FOLD RESULTS")
    header = f"{'Fold':>5}  {'MAE':>8}  {'RMSE':>8}  {'MAPE%':>8}  {'sMAPE%':>8}"
    lines.append(header)
    lines.append("-" * len(header))
    for fr in cv_results.get("fold_results", []):
        lines.append(
            f"{fr['fold']:>5}  {fr['mae']:>8.4f}  {fr['rmse']:>8.4f}  "
            f"{fr['mape']:>8.2f}  {fr['smape']:>8.2f}"
        )
    lines.append("-" * len(header))
    lines.append(
        f"{'Mean':>5}  {cv_results['mean_mae']:>8.4f}  {cv_results['mean_rmse']:>8.4f}  "
        f"{cv_results['mean_mape']:>8.2f}  {cv_results['mean_smape']:>8.2f}"
    )
    lines.append(f"  Std MAE: {cv_results['std_mae']:.4f}")

    # ── Model comparison ─────────────────────────────────────────────────────
    section("2. MODEL COMPARISON TABLE")
    lines.append(comparison_df.to_string(index=False))

    # ── Selected model + best params ─────────────────────────────────────────
    section("3. SELECTED MODEL & BEST HYPERPARAMETERS")
    lines.append(f"  Selected model: {best_model_name}")
    lines.append("  Best params:")
    for k, v in best_params.items():
        lines.append(f"    {k}: {v}")

    # ── Feature importance ───────────────────────────────────────────────────
    section("4. FEATURE IMPORTANCE (permutation, mean across folds)")
    lines.append(f"  {'Feature':<35}  {'Importance':>12}")
    lines.append("  " + "-" * 50)
    for name, imp in sorted(feature_importance, key=lambda x: -x[1]):
        marker = "✓" if imp > 0 else "✗"
        lines.append(f"  {name:<35}  {imp:>12.6f}  {marker}")

    # ── Per-segment sigma ────────────────────────────────────────────────────
    section("5. PER-SEGMENT SIGMA TABLE")
    lines.append(f"  Global sigma:   {sigma_result['global_sigma']:.4f} kg")
    lines.append(f"  Conformal P90:  {sigma_result['conformal_p90']:.4f} kg")
    lines.append("")
    lines.append(f"  {'Segment':<25}  {'Sigma (kg)':>12}")
    lines.append("  " + "-" * 40)
    for seg, sig in sorted(sigma_result["sigma_map"].items()):
        lines.append(f"  {seg:<25}  {sig:>12.4f}")

    # ── Service level ────────────────────────────────────────────────────────
    section("6. HELD-OUT TEST SET EVALUATION (last 4 days)")
    lines.append(f"  MAE:           {test_metrics['mae']:.4f} kg")
    lines.append(f"  RMSE:          {test_metrics['rmse']:.4f} kg")
    lines.append(f"  MAPE:          {test_metrics['mape']:.2f}%")
    lines.append(f"  sMAPE:         {test_metrics['smape']:.2f}%")
    lines.append(f"  Service Level: {service_level * 100:.2f}%  (target ≥ 90%)")
    if service_level < 0.90:
        lines.append("  *** WARNING: Service level below 90% target ***")

    # ── Quartile-level MAE/MAPE breakdown ────────────────────────────────────
    section("6b. QUARTILE-LEVEL MAE/MAPE BREAKDOWN")
    quartiles = np.percentile(y_test, [25, 50, 75])
    q_labels = ["Q1 (< 25th pct)", "Q2 (25–50th pct)", "Q3 (50–75th pct)", "Q4 (≥ 75th pct)"]
    masks = [
        y_test < quartiles[0],
        (y_test >= quartiles[0]) & (y_test < quartiles[1]),
        (y_test >= quartiles[1]) & (y_test < quartiles[2]),
        y_test >= quartiles[2],
    ]
    lines.append(f"  {'Quartile':<20}  {'N':>5}  {'MAE':>8}  {'MAPE%':>8}")
    lines.append("  " + "-" * 50)
    for label, mask in zip(q_labels, masks):
        if mask.sum() == 0:
            continue
        yt, yp = y_test[mask], y_pred_test[mask]
        q_mae  = float(np.mean(np.abs(yt - yp)))
        q_mape = float(np.mean(np.abs((yt - yp) / (np.abs(yt) + 1e-6))) * 100)
        lines.append(f"  {label:<20}  {mask.sum():>5}  {q_mae:>8.4f}  {q_mape:>8.2f}")

    # ── Rolling retrain ──────────────────────────────────────────────────────
    section("7. ROLLING RETRAIN SIMULATION")
    if len(rolling_df) > 0:
        lines.append(rolling_df.to_string(index=False))
        if len(rolling_df) >= 2:
            from scipy.stats import pearsonr
            corr, _ = pearsonr(rolling_df["train_size"], rolling_df["mae"])
            lines.append(f"\n  Pearson correlation (train_size vs MAE): {corr:.4f}")
            trend = "NEGATIVE (model improves with more data)" if corr < 0 else "NOT NEGATIVE — investigate data quality"
            lines.append(f"  Trend: {trend}")
    else:
        lines.append("  No rolling retrain data available.")

    lines.append("")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    logger.info("Wrote results → %s", path)


# ─────────────────────────────────────────────────────────────────────────────
# CLI ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Propely optimized training pipeline")
    parser.add_argument("--trials",     type=int,   default=50,  help="Optuna trials")
    parser.add_argument("--k",          type=float, default=1.5, help="Safety buffer k")
    parser.add_argument("--log-target", action="store_true",     help="Use log1p target transform")
    args = parser.parse_args()

    logger.info("Loading session dataset: %s", INPUT_FILE)
    df = pd.read_csv(INPUT_FILE, parse_dates=["Date"])
    df = df.sort_values(["Date", "Meal", "Canteen_Section"]).reset_index(drop=True)

    # Drop first 14 days — waste_lag_14 is NaN there
    df = df[df["Date"] >= df["Date"].min() + pd.Timedelta(days=14)].reset_index(drop=True)
    logger.info("After lag-prime drop: %d sessions", len(df))

    # ── Held-out test split: last 4 days (never used in CV or tuning) ────────
    all_dates = sorted(df["Date"].unique())
    held_out_dates = all_dates[-4:]
    train_dates    = all_dates[:-4]

    train_df_full = df[df["Date"].isin(train_dates)].reset_index(drop=True)
    test_df_full  = df[df["Date"].isin(held_out_dates)].reset_index(drop=True)
    logger.info(
        "Train set: %d sessions (%s – %s), Test set: %d sessions (%s – %s)",
        len(train_df_full),
        pd.Timestamp(train_dates[0]).date(), pd.Timestamp(train_dates[-1]).date(),
        len(test_df_full),
        pd.Timestamp(held_out_dates[0]).date(), pd.Timestamp(held_out_dates[-1]).date(),
    )

    # Available features (subset to those present in the CSV)
    feature_cols = [c for c in CANDIDATE_FEATURES if c in df.columns]
    model_df = train_df_full[feature_cols + [TARGET, "Date", "Meal", "Canteen_Section"]].dropna()
    logger.info("Usable training rows after NaN drop: %d", len(model_df))

    X = model_df[feature_cols]
    y = model_df[TARGET]
    segment_df = model_df[["Meal", "Canteen_Section"]]

    # Build folds (on training data only)
    folds = make_folds(model_df, n_folds=4, test_days=7)
    logger.info("Built %d CV folds", len(folds))

    # ── Step 1: Multi-model comparison ───────────────────────────────────────
    logger.info("=== Step 1: Multi-model comparison ===")
    comparison_df = compare_models(folds, X, y)
    logger.info("\n%s", comparison_df.to_string(index=False))

    best_model_name = comparison_df.iloc[0]["model_name"]
    logger.info("Best model by mean MAE: %s", best_model_name)

    # Map name → class for tuning
    MODEL_CLASS_MAP: Dict[str, Any] = {}
    try:
        import lightgbm as lgb
        MODEL_CLASS_MAP["LightGBM"] = lgb.LGBMRegressor
    except ImportError:
        pass
    try:
        import xgboost as xgb
        MODEL_CLASS_MAP["XGBoost"] = xgb.XGBRegressor
    except ImportError:
        pass
    try:
        from catboost import CatBoostRegressor
        MODEL_CLASS_MAP["CatBoost"] = CatBoostRegressor
    except ImportError:
        pass
    try:
        from sklearn.ensemble import RandomForestRegressor
        MODEL_CLASS_MAP["RandomForest"] = RandomForestRegressor
    except ImportError:
        pass
    try:
        from sklearn.linear_model import Ridge as _Ridge
        MODEL_CLASS_MAP["Ridge"] = _Ridge
    except ImportError:
        pass

    if best_model_name not in MODEL_CLASS_MAP:
        logger.error("Cannot tune %s — class not available.", best_model_name)
        raise SystemExit(1)

    # ── Step 2: Optuna tuning ─────────────────────────────────────────────────
    logger.info("=== Step 2: Optuna tuning for %s (%d trials) ===", best_model_name, args.trials)
    best_params = tune_model(
        MODEL_CLASS_MAP[best_model_name],
        folds, X, y,
        n_trials=args.trials,
        model_name=best_model_name,
    )
    logger.info("Tuning complete. Best params: %s", best_params)

    # ── Step 3: Feature selection ─────────────────────────────────────────────
    logger.info("=== Step 3: Feature selection ===")
    tuned_model_for_selection = MODEL_CLASS_MAP[best_model_name](**best_params)
    selected_features = select_features(tuned_model_for_selection, X, y, folds)
    if not selected_features:
        logger.warning("Feature selection returned empty list — using all candidate features.")
        selected_features = feature_cols
    logger.info("Selected %d features: %s", len(selected_features), selected_features)

    X_sel = model_df[selected_features]

    # ── Step 4: CV with selected features + per-segment sigma ────────────────
    logger.info("=== Step 4: CV evaluation with selected features ===")
    tuned_model_cv = MODEL_CLASS_MAP[best_model_name](**best_params)
    cv_results = evaluate_model(tuned_model_cv, folds, X_sel, y, segment_df=segment_df)
    sigma_result = cv_results.get("sigma_result", {})
    if not sigma_result:
        logger.warning("No sigma_result from CV — computing from all OOF residuals.")
        all_residuals = []
        for y_true_f, y_pred_f in cv_results["oof_residuals"]:
            all_residuals.extend((y_true_f - y_pred_f).tolist())
        global_sigma  = float(np.std(all_residuals))
        conformal_p90 = float(np.percentile(np.abs(all_residuals), 90))
        sigma_result  = {"sigma_map": {}, "global_sigma": global_sigma, "conformal_p90": conformal_p90}

    logger.info(
        "CV with selected features — mean MAE=%.4f  mean RMSE=%.4f  mean MAPE=%.2f%%",
        cv_results["mean_mae"], cv_results["mean_rmse"], cv_results["mean_mape"],
    )

    # ── Task 5.1: Retrain on full training set ────────────────────────────────
    logger.info("=== Task 5.1: Final retrain on full training set ===")
    X_train_full = model_df[selected_features].values
    y_train_full = y.values

    final_model = MODEL_CLASS_MAP[best_model_name](**best_params)
    final_model.fit(X_train_full, y_train_full)
    logger.info("Final model trained on %d rows.", len(X_train_full))

    # ── Task 5.2: Evaluate on held-out test set ───────────────────────────────
    logger.info("=== Task 5.2: Held-out test set evaluation ===")
    test_model_df = test_df_full[
        [c for c in selected_features + [TARGET, "Meal", "Canteen_Section"] if c in test_df_full.columns]
    ].dropna()

    # Keep only selected features that exist in test set
    test_feature_cols = [c for c in selected_features if c in test_model_df.columns]
    X_test = test_model_df[test_feature_cols].values
    y_test = test_model_df[TARGET].values

    y_pred_test = np.maximum(final_model.predict(X_test), 0.0)
    test_metrics = _fold_metrics(y_test, y_pred_test)
    logger.info(
        "Test — MAE=%.4f  RMSE=%.4f  MAPE=%.2f%%  sMAPE=%.2f%%",
        test_metrics["mae"], test_metrics["rmse"],
        test_metrics["mape"], test_metrics["smape"],
    )

    # Service level with per-segment sigma
    sigma_map    = sigma_result.get("sigma_map", {})
    global_sigma = sigma_result.get("global_sigma", 1.0)
    sigma_values = np.array([
        sigma_map.get(f"{row['Meal']}_{row['Canteen_Section']}", global_sigma)
        for _, row in test_model_df.iterrows()
    ])
    service_level = compute_service_level(y_test, y_pred_test, sigma_values, k=args.k)
    logger.info("Service level (k=%.1f): %.2f%%", args.k, service_level * 100)
    if service_level < 0.90:
        logger.warning(
            "Service level %.2f%% is below the 90%% target!", service_level * 100
        )

    # ── Task 5.5: Rolling retrain simulation ─────────────────────────────────
    logger.info("=== Task 5.5: Rolling retrain simulation ===")
    rolling_df = run_rolling_retrain(model_df, selected_features, TARGET)
    if len(rolling_df) > 0:
        logger.info("\n%s", rolling_df.to_string(index=False))

    # ── Task 5.6: Save artefacts ──────────────────────────────────────────────
    logger.info("=== Task 5.6: Saving artefacts ===")

    # Build feature importance list for results file
    from sklearn.inspection import permutation_importance as _perm_imp
    try:
        pi = _perm_imp(
            final_model, X_train_full, y_train_full,
            n_repeats=5, random_state=42,
            scoring="neg_mean_absolute_error",
        )
        feature_importance = list(zip(selected_features, pi.importances_mean.tolist()))
    except Exception:
        feature_importance = [(f, 0.0) for f in selected_features]

    meta: Dict[str, Any] = {
        "model_name":    best_model_name,
        "trained_at":    datetime.utcnow().isoformat(),
        "feature_cols":  selected_features,
        "target":        TARGET,
        "k_buffer":      args.k,
        "sigma":         global_sigma,
        "sigma_map":     sigma_map,
        "conformal_p90": sigma_result.get("conformal_p90", 0.0),
        "best_params":   best_params,
        "cv_results": {
            "mean_mae":   cv_results["mean_mae"],
            "std_mae":    cv_results["std_mae"],
            "mean_rmse":  cv_results["mean_rmse"],
            "mean_mape":  cv_results["mean_mape"],
            "mean_smape": cv_results["mean_smape"],
        },
    }

    save_artefacts(final_model, meta)

    # ── Task 5.7: Write model_results.txt ────────────────────────────────────
    logger.info("=== Task 5.7: Writing model_results.txt ===")
    write_results_txt(
        path=OUT_RESULTS,
        cv_results=cv_results,
        comparison_df=comparison_df,
        best_model_name=best_model_name,
        best_params=best_params,
        feature_importance=feature_importance,
        sigma_result=sigma_result,
        service_level=service_level,
        rolling_df=rolling_df,
        test_metrics=test_metrics,
        y_test=y_test,
        y_pred_test=y_pred_test,
    )

    logger.info("Pipeline complete.")
    logger.info(
        "Summary — CV MAE=%.4f | Test MAE=%.4f | Service Level=%.2f%%",
        cv_results["mean_mae"], test_metrics["mae"], service_level * 100,
    )
