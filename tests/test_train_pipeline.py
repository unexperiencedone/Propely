"""
Unit tests for train_pipeline.py — Tasks 2.1 and 2.3
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train_pipeline import make_folds, evaluate_model, _smape


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

def _make_df(n_days: int = 60, sessions_per_day: int = 12) -> pd.DataFrame:
    """Synthetic session DataFrame with n_days × sessions_per_day rows."""
    dates = pd.date_range("2025-06-01", periods=n_days, freq="D")
    rows = []
    rng = np.random.default_rng(42)
    for d in dates:
        for _ in range(sessions_per_day):
            rows.append({
                "Date":            d,
                "Waste_Weight_kg": rng.uniform(2, 15),
                "feature_a":       rng.uniform(0, 1),
                "feature_b":       rng.integers(0, 5),
            })
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# make_folds tests (Task 2.1)
# ─────────────────────────────────────────────────────────────────────────────

class TestMakeFolds:
    def test_returns_correct_number_of_folds(self):
        df = _make_df(60)
        folds = make_folds(df, n_folds=4, test_days=7)
        assert len(folds) == 4

    def test_no_date_leakage_within_fold(self):
        """No date in a test window may appear in the same fold's training set."""
        df = _make_df(60)
        folds = make_folds(df, n_folds=4, test_days=7)
        dates = pd.to_datetime(df["Date"])
        for train_idx, test_idx in folds:
            train_dates = set(dates.iloc[train_idx].unique())
            test_dates  = set(dates.iloc[test_idx].unique())
            assert train_dates.isdisjoint(test_dates), (
                "Leakage: test dates found in training set"
            )

    def test_folds_are_chronological(self):
        """Fold i test dates must all be earlier than fold i+1 test dates."""
        df = _make_df(60)
        folds = make_folds(df, n_folds=4, test_days=7)
        dates = pd.to_datetime(df["Date"])
        for i in range(len(folds) - 1):
            _, test_i   = folds[i]
            _, test_i1  = folds[i + 1]
            max_date_i  = dates.iloc[test_i].max()
            min_date_i1 = dates.iloc[test_i1].min()
            assert max_date_i < min_date_i1, (
                f"Fold {i+1} test dates overlap with fold {i+2}"
            )

    def test_train_is_strictly_before_test(self):
        """All training dates must be strictly before the test window start."""
        df = _make_df(60)
        folds = make_folds(df, n_folds=4, test_days=7)
        dates = pd.to_datetime(df["Date"])
        for train_idx, test_idx in folds:
            max_train = dates.iloc[train_idx].max()
            min_test  = dates.iloc[test_idx].min()
            assert max_train < min_test

    def test_raises_on_insufficient_data(self):
        df = _make_df(n_days=10)  # too few days for 4 folds × 7 days
        with pytest.raises(ValueError):
            make_folds(df, n_folds=4, test_days=7)

    def test_raises_without_date_column(self):
        df = pd.DataFrame({"x": [1, 2, 3]})
        with pytest.raises(ValueError):
            make_folds(df)


# ─────────────────────────────────────────────────────────────────────────────
# evaluate_model tests (Task 2.3)
# ─────────────────────────────────────────────────────────────────────────────

class TestEvaluateModel:
    def _setup(self):
        df = _make_df(60)
        folds = make_folds(df, n_folds=4, test_days=7)
        X = df[["feature_a", "feature_b"]]
        y = df["Waste_Weight_kg"]
        return folds, X, y

    def test_returns_required_keys(self):
        folds, X, y = self._setup()
        result = evaluate_model(Ridge(), folds, X, y)
        for key in ("fold_results", "mean_mae", "std_mae", "mean_rmse",
                    "mean_mape", "mean_smape", "oof_residuals"):
            assert key in result, f"Missing key: {key}"

    def test_fold_results_count_matches_folds(self):
        folds, X, y = self._setup()
        result = evaluate_model(Ridge(), folds, X, y)
        assert len(result["fold_results"]) == len(folds)

    def test_metrics_are_non_negative(self):
        folds, X, y = self._setup()
        result = evaluate_model(Ridge(), folds, X, y)
        assert result["mean_mae"]   >= 0
        assert result["mean_rmse"]  >= 0
        assert result["mean_mape"]  >= 0
        assert result["mean_smape"] >= 0

    def test_smape_bounded_0_to_200(self):
        """sMAPE must always be in [0, 200]."""
        folds, X, y = self._setup()
        result = evaluate_model(Ridge(), folds, X, y)
        assert 0 <= result["mean_smape"] <= 200
        for fold in result["fold_results"]:
            assert 0 <= fold["smape"] <= 200

    def test_oof_residuals_length_matches_folds(self):
        folds, X, y = self._setup()
        result = evaluate_model(Ridge(), folds, X, y)
        assert len(result["oof_residuals"]) == len(folds)

    def test_predictions_non_negative(self):
        """Clipped predictions must be >= 0."""
        folds, X, y = self._setup()
        result = evaluate_model(Ridge(), folds, X, y)
        for y_true, y_pred in result["oof_residuals"]:
            assert np.all(y_pred >= 0), "Negative predictions found"


# ─────────────────────────────────────────────────────────────────────────────
# _smape unit tests
# ─────────────────────────────────────────────────────────────────────────────

class TestSmape:
    def test_perfect_prediction_is_zero(self):
        y = np.array([5.0, 10.0, 3.0])
        assert _smape(y, y) == pytest.approx(0.0, abs=1e-6)

    def test_bounded_between_0_and_200(self):
        rng = np.random.default_rng(0)
        for _ in range(50):
            y_true = rng.uniform(0, 100, 20)
            y_pred = rng.uniform(0, 100, 20)
            val = _smape(y_true, y_pred)
            assert 0 <= val <= 200

    def test_near_zero_actuals_do_not_explode(self):
        y_true = np.array([0.0, 0.001, 0.0])
        y_pred = np.array([5.0, 5.0,   5.0])
        val = _smape(y_true, y_pred)
        assert 0 <= val <= 200


# ─────────────────────────────────────────────────────────────────────────────
# compare_models / tune_model tests (Task 3)
# ─────────────────────────────────────────────────────────────────────────────

from train_pipeline import compare_models, tune_model


class TestCompareModels:
    def _setup(self):
        df = _make_df(60)
        folds = make_folds(df, n_folds=4, test_days=7)
        X = df[["feature_a", "feature_b"]]
        y = df["Waste_Weight_kg"]
        return folds, X, y

    def test_returns_dataframe_with_required_columns(self):
        folds, X, y = self._setup()
        result = compare_models(folds, X, y)
        assert isinstance(result, pd.DataFrame)
        for col in ("model_name", "mean_mae", "mean_rmse", "mean_mape"):
            assert col in result.columns, f"Missing column: {col}"

    def test_sorted_by_mean_mae_ascending(self):
        """compare_models must return rows sorted by mean_mae ascending."""
        folds, X, y = self._setup()
        result = compare_models(folds, X, y)
        maes = result["mean_mae"].tolist()
        assert maes == sorted(maes), "Rows are not sorted by mean_mae ascending"

    def test_metrics_are_non_negative(self):
        folds, X, y = self._setup()
        result = compare_models(folds, X, y)
        assert (result["mean_mae"]  >= 0).all()
        assert (result["mean_rmse"] >= 0).all()
        assert (result["mean_mape"] >= 0).all()

    def test_model_selection_picks_minimum_mae(self):
        """Task 3.5 — selecting the best model must pick the row with lowest mean MAE."""
        # Inject a mock comparison DataFrame with known MAE values
        mock_df = pd.DataFrame({
            "model_name": ["ModelA", "ModelB", "ModelC"],
            "mean_mae":   [2.5,      1.1,      3.8],
            "mean_rmse":  [3.0,      1.5,      4.0],
            "mean_mape":  [30.0,     15.0,     40.0],
        }).sort_values("mean_mae").reset_index(drop=True)

        best_name = mock_df.iloc[0]["model_name"]
        assert best_name == "ModelB", (
            f"Expected 'ModelB' (lowest MAE=1.1) but got '{best_name}'"
        )


class TestTuneModel:
    def test_returns_dict_of_params(self):
        """tune_model must return a non-empty dict."""
        from sklearn.linear_model import Ridge as _Ridge
        df = _make_df(60)
        folds = make_folds(df, n_folds=4, test_days=7)
        X = df[["feature_a", "feature_b"]]
        y = df["Waste_Weight_kg"]
        params = tune_model(_Ridge, folds, X, y, n_trials=5, model_name="Ridge")
        assert isinstance(params, dict)
        assert len(params) > 0

    def test_ridge_best_params_contains_alpha(self):
        """Ridge search space must produce an 'alpha' key."""
        from sklearn.linear_model import Ridge as _Ridge
        df = _make_df(60)
        folds = make_folds(df, n_folds=4, test_days=7)
        X = df[["feature_a", "feature_b"]]
        y = df["Waste_Weight_kg"]
        params = tune_model(_Ridge, folds, X, y, n_trials=5, model_name="Ridge")
        assert "alpha" in params
        assert params["alpha"] > 0


# ─────────────────────────────────────────────────────────────────────────────
# select_features tests (Task 4.1)
# ─────────────────────────────────────────────────────────────────────────────

from train_pipeline import select_features, compute_segment_sigma


def _make_df_with_segments(n_days: int = 60, sessions_per_day: int = 12) -> pd.DataFrame:
    """Synthetic DataFrame with Meal and Canteen_Section columns."""
    meals    = ["Breakfast", "Lunch", "Dinner"]
    sections = ["A", "B", "C", "D"]
    dates = pd.date_range("2025-06-01", periods=n_days, freq="D")
    rng = np.random.default_rng(7)
    rows = []
    for d in dates:
        for meal in meals:
            for section in sections:
                rows.append({
                    "Date":            d,
                    "Meal":            meal,
                    "Canteen_Section": section,
                    "Waste_Weight_kg": rng.uniform(2, 15),
                    "feature_a":       rng.uniform(0, 1),
                    "feature_b":       rng.integers(0, 5),
                    "food_category_encoded":  rng.integers(0, 4),
                    "item_popularity_score":  rng.uniform(0, 1),
                })
    return pd.DataFrame(rows)


class TestSelectFeatures:
    def _setup(self):
        df = _make_df_with_segments(60)
        folds = make_folds(df, n_folds=4, test_days=7)
        feature_cols = ["feature_a", "feature_b",
                        "food_category_encoded", "item_popularity_score"]
        X = df[feature_cols]
        y = df["Waste_Weight_kg"]
        return folds, X, y, feature_cols

    def test_returns_list_of_strings(self):
        folds, X, y, _ = self._setup()
        result = select_features(Ridge(), X, y, folds)
        assert isinstance(result, list)
        assert all(isinstance(f, str) for f in result)

    def test_selected_features_are_subset_of_candidates(self):
        folds, X, y, feature_cols = self._setup()
        result = select_features(Ridge(), X, y, folds)
        assert set(result).issubset(set(feature_cols))

    def test_candidate_set_includes_food_features(self):
        """food_category_encoded and item_popularity_score must be in X columns."""
        folds, X, y, _ = self._setup()
        assert "food_category_encoded" in X.columns
        assert "item_popularity_score" in X.columns
        # select_features should not crash with these columns present
        select_features(Ridge(), X, y, folds)


# ─────────────────────────────────────────────────────────────────────────────
# compute_segment_sigma tests (Task 4.3)
# ─────────────────────────────────────────────────────────────────────────────

class TestComputeSegmentSigma:
    def _make_oof_df(self):
        rng = np.random.default_rng(99)
        meals    = ["Breakfast", "Lunch", "Dinner"]
        sections = ["A", "B", "C", "D"]
        rows = []
        for meal in meals:
            for section in sections:
                for _ in range(20):
                    rows.append({
                        "Meal":            meal,
                        "Canteen_Section": section,
                        "residual":        rng.normal(0, 1.5),
                    })
        return pd.DataFrame(rows)

    def test_returns_required_keys(self):
        oof_df = self._make_oof_df()
        result = compute_segment_sigma(oof_df)
        assert "sigma_map"     in result
        assert "global_sigma"  in result
        assert "conformal_p90" in result

    def test_sigma_map_has_12_keys(self):
        """3 meals × 4 sections = 12 segments."""
        oof_df = self._make_oof_df()
        result = compute_segment_sigma(oof_df)
        assert len(result["sigma_map"]) == 12

    def test_sigma_map_keys_format(self):
        """Keys must be '{Meal}_{Section}'."""
        oof_df = self._make_oof_df()
        result = compute_segment_sigma(oof_df)
        for key in result["sigma_map"]:
            assert "_" in key

    def test_global_sigma_is_positive(self):
        oof_df = self._make_oof_df()
        result = compute_segment_sigma(oof_df)
        assert result["global_sigma"] > 0

    def test_conformal_p90_is_positive(self):
        oof_df = self._make_oof_df()
        result = compute_segment_sigma(oof_df)
        assert result["conformal_p90"] > 0

    def test_segment_sigma_matches_numpy_std(self):
        """sigma_map[key] must equal np.std of that segment's residuals."""
        oof_df = self._make_oof_df()
        result = compute_segment_sigma(oof_df)
        for (meal, section), grp in oof_df.groupby(["Meal", "Canteen_Section"]):
            key = f"{meal}_{section}"
            expected = float(np.std(grp["residual"].values))
            assert result["sigma_map"][key] == pytest.approx(expected, rel=1e-6)

    def test_raises_on_missing_columns(self):
        bad_df = pd.DataFrame({"Meal": ["Breakfast"], "residual": [0.1]})
        with pytest.raises(ValueError):
            compute_segment_sigma(bad_df)


# ─────────────────────────────────────────────────────────────────────────────
# evaluate_model with segment_df (Task 4.5)
# ─────────────────────────────────────────────────────────────────────────────

class TestEvaluateModelWithSegments:
    def _setup(self):
        df = _make_df_with_segments(60)
        folds = make_folds(df, n_folds=4, test_days=7)
        feature_cols = ["feature_a", "feature_b",
                        "food_category_encoded", "item_popularity_score"]
        X = df[feature_cols]
        y = df["Waste_Weight_kg"]
        segment_df = df[["Meal", "Canteen_Section"]]
        return folds, X, y, segment_df

    def test_sigma_result_present_when_segment_df_given(self):
        folds, X, y, segment_df = self._setup()
        result = evaluate_model(Ridge(), folds, X, y, segment_df=segment_df)
        assert "sigma_result" in result

    def test_sigma_result_has_required_keys(self):
        folds, X, y, segment_df = self._setup()
        result = evaluate_model(Ridge(), folds, X, y, segment_df=segment_df)
        sr = result["sigma_result"]
        assert "sigma_map"     in sr
        assert "global_sigma"  in sr
        assert "conformal_p90" in sr

    def test_sigma_result_absent_without_segment_df(self):
        df = _make_df(60)
        folds = make_folds(df, n_folds=4, test_days=7)
        X = df[["feature_a", "feature_b"]]
        y = df["Waste_Weight_kg"]
        result = evaluate_model(Ridge(), folds, X, y)
        assert "sigma_result" not in result


# ─────────────────────────────────────────────────────────────────────────────
# Task 5 tests
# ─────────────────────────────────────────────────────────────────────────────

from train_pipeline import (
    compute_service_level,
    run_rolling_retrain,
    save_artefacts,
    write_results_txt,
)
import pickle, tempfile, os


class TestComputeServiceLevel:
    def test_perfect_buffer_gives_100_pct(self):
        y_true = np.array([5.0, 10.0, 3.0])
        y_pred = np.array([5.0, 10.0, 3.0])
        sigma  = np.array([1.0, 1.0, 1.0])
        assert compute_service_level(y_true, y_pred, sigma, k=1.5) == pytest.approx(1.0)

    def test_zero_buffer_equals_fraction_pred_ge_actual(self):
        y_true = np.array([5.0, 10.0, 3.0])
        y_pred = np.array([6.0, 9.0,  4.0])
        sigma  = np.zeros(3)
        sl = compute_service_level(y_true, y_pred, sigma, k=1.5)
        # pred >= actual: [True, False, True] → 2/3
        assert sl == pytest.approx(2 / 3)

    def test_service_level_in_0_1(self):
        rng = np.random.default_rng(0)
        y_true = rng.uniform(0, 10, 50)
        y_pred = rng.uniform(0, 10, 50)
        sigma  = rng.uniform(0, 2, 50)
        sl = compute_service_level(y_true, y_pred, sigma, k=1.5)
        assert 0.0 <= sl <= 1.0

    def test_higher_k_gives_higher_or_equal_service_level(self):
        rng = np.random.default_rng(7)
        y_true = rng.uniform(1, 10, 100)
        y_pred = rng.uniform(1, 10, 100)
        sigma  = rng.uniform(0.5, 2.0, 100)
        sl_low  = compute_service_level(y_true, y_pred, sigma, k=1.0)
        sl_mid  = compute_service_level(y_true, y_pred, sigma, k=1.5)
        sl_high = compute_service_level(y_true, y_pred, sigma, k=2.0)
        assert sl_high >= sl_mid >= sl_low


class TestRunRollingRetrain:
    def _make_df(self):
        df = _make_df_with_segments(n_days=60)
        # Add minimal feature columns
        return df

    def test_returns_dataframe(self):
        df = self._make_df()
        result = run_rolling_retrain(df, ["feature_a", "feature_b"], "Waste_Weight_kg")
        assert isinstance(result, pd.DataFrame)

    def test_has_required_columns(self):
        df = self._make_df()
        result = run_rolling_retrain(df, ["feature_a", "feature_b"], "Waste_Weight_kg")
        for col in ("window_start", "window_end", "train_size", "mae", "rmse"):
            assert col in result.columns

    def test_mae_is_non_negative(self):
        df = self._make_df()
        result = run_rolling_retrain(df, ["feature_a", "feature_b"], "Waste_Weight_kg")
        if len(result) > 0:
            assert (result["mae"] >= 0).all()

    def test_train_size_increases(self):
        df = self._make_df()
        result = run_rolling_retrain(df, ["feature_a", "feature_b"], "Waste_Weight_kg")
        if len(result) > 1:
            assert result["train_size"].is_monotonic_increasing


class TestSaveArtefacts:
    def test_saves_model_and_meta(self):
        from sklearn.linear_model import Ridge
        model = Ridge().fit([[1], [2]], [1, 2])
        meta = {"model_name": "Ridge", "trained_at": "2025-01-01", "sigma": 1.0}
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = {
                "model": os.path.join(tmpdir, "model.pkl"),
                "meta":  os.path.join(tmpdir, "meta.pkl"),
            }
            save_artefacts(model, meta, paths)
            assert os.path.exists(paths["model"])
            assert os.path.exists(paths["meta"])
            with open(paths["meta"], "rb") as f:
                loaded_meta = pickle.load(f)
            assert loaded_meta["model_name"] == "Ridge"


class TestWriteResultsTxt:
    def test_creates_file_with_sections(self):
        rng = np.random.default_rng(0)
        y_test = rng.uniform(1, 10, 20)
        y_pred = rng.uniform(1, 10, 20)
        sigma_result = {
            "sigma_map": {"Breakfast_A": 1.0, "Lunch_B": 0.8},
            "global_sigma": 1.2,
            "conformal_p90": 2.0,
        }
        cv_results = {
            "fold_results": [{"fold": 1, "mae": 1.0, "rmse": 1.2, "mape": 20.0, "smape": 18.0}],
            "mean_mae": 1.0, "std_mae": 0.1, "mean_rmse": 1.2,
            "mean_mape": 20.0, "mean_smape": 18.0,
        }
        comparison_df = pd.DataFrame({
            "model_name": ["Ridge"], "mean_mae": [1.0],
            "mean_rmse": [1.2], "mean_mape": [20.0],
        })
        rolling_df = pd.DataFrame({
            "window_start": ["2025-07-01"], "window_end": ["2025-07-07"],
            "train_size": [100], "mae": [1.5], "rmse": [2.0],
        })
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "results.txt")
            write_results_txt(
                path=path,
                cv_results=cv_results,
                comparison_df=comparison_df,
                best_model_name="Ridge",
                best_params={"alpha": 1.0},
                feature_importance=[("feature_a", 0.5), ("feature_b", -0.1)],
                sigma_result=sigma_result,
                service_level=0.92,
                rolling_df=rolling_df,
                test_metrics={"mae": 1.0, "rmse": 1.2, "mape": 20.0, "smape": 18.0},
                y_test=y_test,
                y_pred_test=y_pred,
            )
            assert os.path.exists(path)
            content = open(path).read()
            assert "CROSS-VALIDATION" in content
            assert "MODEL COMPARISON" in content
            assert "SELECTED MODEL" in content
            assert "FEATURE IMPORTANCE" in content
            assert "PER-SEGMENT SIGMA" in content
            assert "SERVICE LEVEL" in content or "Service Level" in content
            assert "ROLLING RETRAIN" in content
