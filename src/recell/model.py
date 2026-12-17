"""SOH regression models, uncertainty intervals and explanations.

Three models are compared on identical splits:
  - Ridge            (linear baseline)
  - RandomForest
  - HistGradientBoosting (usually the winner on tabular data like this)

Protocol: 80/20 train/test split (seeded, stratified by chemistry), 5-fold
cross-validation on the training part for model comparison, and final
held-out test metrics for models fitted on the training part only. The test
set is never used for fitting or tuning.

Uncertainty: two quantile HistGradientBoosting models (10th / 90th
percentile) give a raw 80% interval, widened by a conformal-style correction
computed from out-of-fold residuals on the training set, targeting ~90%
coverage. Coverage is then measured on the held-out test set and reported.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import FEATURE_COLUMNS, TARGET_COLUMN, validate_battery
from .grading import grade_battery

CATEGORICAL = ["chemistry"]
NUMERIC = [c for c in FEATURE_COLUMNS if c not in CATEGORICAL]

INTERVAL_TARGET_COVERAGE = 0.90


def _preprocessor(scale_numeric: bool) -> ColumnTransformer:
    numeric_steps = StandardScaler() if scale_numeric else "passthrough"
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("num", numeric_steps, NUMERIC),
    ])


def make_models(seed: int = 42) -> dict[str, Pipeline]:
    """The three candidate pipelines (fresh, unfitted)."""
    return {
        "ridge": Pipeline([
            ("prep", _preprocessor(scale_numeric=True)),
            ("model", Ridge(alpha=1.0)),
        ]),
        "random_forest": Pipeline([
            ("prep", _preprocessor(scale_numeric=False)),
            ("model", RandomForestRegressor(
                n_estimators=200, max_depth=20, min_samples_leaf=2, n_jobs=-1,
                random_state=seed)),
        ]),
        "hist_gradient_boosting": Pipeline([
            ("prep", _preprocessor(scale_numeric=False)),
            ("model", HistGradientBoostingRegressor(
                learning_rate=0.07, max_iter=400, max_leaf_nodes=31,
                min_samples_leaf=20, l2_regularization=0.1,
                random_state=seed)),
        ]),
    }


def _quantile_model(quantile: float, seed: int) -> Pipeline:
    return Pipeline([
        ("prep", _preprocessor(scale_numeric=False)),
        ("model", HistGradientBoostingRegressor(
            loss="quantile", quantile=quantile, learning_rate=0.07,
            max_iter=300, max_leaf_nodes=31, min_samples_leaf=20,
            l2_regularization=0.1, random_state=seed)),
    ])


def _metrics(y_true, y_pred) -> dict:
    return {
        "mae_pct_points": round(float(mean_absolute_error(y_true, y_pred)), 3),
        "rmse_pct_points": round(
            float(np.sqrt(mean_squared_error(y_true, y_pred))), 3),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


class ReCellModel:
    """Fitted grading model: point prediction + interval + grade + reasons."""

    def __init__(self, point_model, quantile_low, quantile_high,
                 conformal_widening: float, feature_medians: dict,
                 metrics: dict, seed: int = 42):
        self.point_model = point_model
        self.quantile_low = quantile_low
        self.quantile_high = quantile_high
        self.conformal_widening = conformal_widening
        self.feature_medians = feature_medians
        self.metrics = metrics
        self.seed = seed

    # -- prediction ---------------------------------------------------------
    def predict_soh(self, batteries: pd.DataFrame) -> np.ndarray:
        return np.clip(self.point_model.predict(batteries[FEATURE_COLUMNS]),
                       35, 98)

    def predict_interval(self, batteries: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        X = batteries[FEATURE_COLUMNS]
        point = self.predict_soh(batteries)
        lo = self.quantile_low.predict(X) - self.conformal_widening
        hi = self.quantile_high.predict(X) + self.conformal_widening
        # The interval must always contain the point estimate.
        lo = np.minimum(lo, point)
        hi = np.maximum(hi, point)
        return np.clip(lo, 35, 98), np.clip(hi, 35, 98)

    def explain(self, battery: dict, top_k: int = 3) -> list[dict]:
        """Local explanation by median-replacement perturbation.

        Each feature is replaced in turn by the training-set median for that
        chemistry and the change in predicted SOH is measured. A positive
        ``effect_pct_points`` means the battery's actual value pushes its
        predicted SOH up relative to a typical pack. This is a simple,
        honest local sensitivity check, not a SHAP value. Because
        features are correlated, a single-feature swap can occasionally
        produce a counter-intuitive sign; treat it as indicative.
        """
        base = float(self.predict_soh(pd.DataFrame([battery]))[0])
        medians = self.feature_medians[battery["chemistry"]]
        effects = []
        for col in NUMERIC:
            perturbed = dict(battery)
            perturbed[col] = medians[col]
            pred = float(self.predict_soh(pd.DataFrame([perturbed]))[0])
            effects.append({
                "feature": col,
                "value": battery[col],
                "typical_value": round(float(medians[col]), 3),
                "effect_pct_points": round(base - pred, 2),
            })
        effects.sort(key=lambda e: abs(e["effect_pct_points"]), reverse=True)
        return effects[:top_k]

    def grade_one(self, battery: dict) -> dict:
        """Full grading result for one battery dict (validated first)."""
        cleaned = validate_battery(battery)
        frame = pd.DataFrame([cleaned])
        soh = float(self.predict_soh(frame)[0])
        lo_arr, hi_arr = self.predict_interval(frame)
        lo, hi = float(lo_arr[0]), float(hi_arr[0])
        result = {
            "battery": cleaned,
            "predicted_soh_pct": round(soh, 1),
            "soh_interval_90_pct": [round(lo, 1), round(hi, 1)],
        }
        result.update(grade_battery(cleaned, soh, (lo, hi)))
        result["top_factors"] = self.explain(cleaned)
        result["data_note"] = ("Model trained on synthetic data only; "
                               "not a safety certification.")
        return result

    # -- persistence ---------------------------------------------------------
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump(self, fh)

    @staticmethod
    def load(path: str | Path) -> "ReCellModel":
        with open(path, "rb") as fh:
            return pickle.load(fh)


def train_and_evaluate(df: pd.DataFrame, seed: int = 42) -> tuple[ReCellModel, dict]:
    """Train all candidates, evaluate honestly, return (best model, metrics).

    The deployed point model is whichever candidate has the lowest
    cross-validated MAE on the training set (the test set is never used for
    selection); all three CV and test scores are recorded in metrics.
    """
    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=seed, stratify=df["chemistry"])
    X_train, y_train = train_df[FEATURE_COLUMNS], train_df[TARGET_COLUMN]
    X_test, y_test = test_df[FEATURE_COLUMNS], test_df[TARGET_COLUMN]

    cv = KFold(n_splits=5, shuffle=True, random_state=seed)
    metrics: dict = {
        "data": "synthetic (physics-informed generator, see src/recell/data.py)",
        "n_batteries": int(len(df)),
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "seed": seed,
        "models": {},
    }

    fitted = {}
    for name, pipeline in make_models(seed).items():
        cv_pred = cross_val_predict(pipeline, X_train, y_train, cv=cv)
        pipeline.fit(X_train, y_train)
        test_pred = pipeline.predict(X_test)
        metrics["models"][name] = {
            "cv_5fold_on_train": _metrics(y_train, cv_pred),
            "held_out_test": _metrics(y_test, test_pred),
        }
        fitted[name] = pipeline

    # Select on cross-validation, never on the test set: the test metrics
    # below then remain an honest held-out estimate for the chosen model.
    best_name = min(
        metrics["models"],
        key=lambda n: metrics["models"][n]["cv_5fold_on_train"]["mae_pct_points"])
    metrics["selected_model"] = best_name

    # --- uncertainty: quantile models + conformal-style widening ------------
    q_low = _quantile_model(0.10, seed).fit(X_train, y_train)
    q_high = _quantile_model(0.90, seed).fit(X_train, y_train)

    # Out-of-fold quantile predictions on the training set give honest
    # residuals for calibrating the interval width.
    oof_lo = cross_val_predict(_quantile_model(0.10, seed), X_train, y_train,
                               cv=cv)
    oof_hi = cross_val_predict(_quantile_model(0.90, seed), X_train, y_train,
                               cv=cv)
    # Conformalised quantile regression score: how far outside the raw
    # interval the truth falls (negative when inside).
    scores = np.maximum(oof_lo - y_train.to_numpy(),
                        y_train.to_numpy() - oof_hi)
    # Finite-sample corrected quantile for the target coverage.
    level = min(1.0, np.ceil((len(scores) + 1) * INTERVAL_TARGET_COVERAGE)
                / len(scores))
    widening = float(max(np.quantile(scores, level), 0.0))

    medians = {
        chem: train_df[train_df["chemistry"] == chem][NUMERIC].median().to_dict()
        for chem in train_df["chemistry"].unique()
    }

    model = ReCellModel(
        point_model=fitted[best_name],
        quantile_low=q_low,
        quantile_high=q_high,
        conformal_widening=widening,
        feature_medians=medians,
        metrics=metrics,
        seed=seed,
    )

    lo, hi = model.predict_interval(test_df)
    coverage = float(np.mean((y_test.to_numpy() >= lo)
                             & (y_test.to_numpy() <= hi)))
    metrics["interval"] = {
        "target_coverage": INTERVAL_TARGET_COVERAGE,
        "held_out_test_coverage": round(coverage, 4),
        "mean_width_pct_points": round(float(np.mean(hi - lo)), 2),
        "conformal_widening_pct_points": round(widening, 3),
        "method": ("10th/90th percentile HistGradientBoosting quantile "
                   "regressors, widened by a conformalised-quantile "
                   "correction from out-of-fold training residuals"),
    }

    # Permutation importance of the selected model on the test set.
    rng = np.random.default_rng(seed)
    sample_idx = rng.choice(len(test_df), size=min(500, len(test_df)),
                            replace=False)
    sample = test_df.iloc[sample_idx]
    perm = permutation_importance(
        fitted[best_name], sample[FEATURE_COLUMNS], sample[TARGET_COLUMN],
        n_repeats=6, random_state=seed, n_jobs=-1,
        scoring="neg_mean_absolute_error")
    importance = sorted(
        ({"feature": f, "mae_increase_pct_points": round(float(v), 3)}
         for f, v in zip(FEATURE_COLUMNS, perm.importances_mean)),
        key=lambda d: d["mae_increase_pct_points"], reverse=True)
    metrics["permutation_importance"] = importance

    # Keep test predictions for charting (not serialised into metrics.json).
    metrics["_test_frame"] = test_df.assign(
        predicted_soh=model.predict_soh(test_df),
        interval_lo=lo, interval_hi=hi)
    return model, metrics


def public_metrics(metrics: dict) -> dict:
    """Metrics dict without internal (underscore-prefixed) entries."""
    return {k: v for k, v in metrics.items() if not k.startswith("_")}


def write_metrics(metrics: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(public_metrics(metrics), indent=2) + "\n")
