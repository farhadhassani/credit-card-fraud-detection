"""
Advanced training pipeline for the Credit Card Fraud Detection models.
"""

import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from collections import defaultdict
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.isotonic import IsotonicRegression

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Change working directory to project root (required for relative paths)
os.chdir(PROJECT_ROOT)

from src.config import (  # noqa: E402
    ALERT_BUDGETS,
    AVERAGE_FRAUD_LOSS,
    CV_EMBARGO,
    CV_FOLDS,
    FEATURE_METADATA_FILE,
    FRAUD_THRESHOLD,
    MODELS_DIR,
    PRECISION_AT_K,
    RESULTS_DIR,
    THRESHOLD_FILE,
    THRESHOLD_GRID_POINTS,
    THRESHOLD_MIN_PRECISION,
    THRESHOLD_STRATEGY,
    RANDOM_STATE,
    REVIEW_COST,
    TEST_SIZE,
    USE_FEATURE_ENGINEERING,
)
from src.data_loader import load_data, preprocess_data  # noqa: E402
from src.feature_engineering import ANOMALY_FEATURE, add_domain_features  # noqa: E402
from src.metrics import (  # noqa: E402
    capture_at_k,
    metrics_list_to_dataframe,
    optimize_thresholds,
    precision_at_k,
    summarize_predictions,
)
from src.models import FraudDetectionModels  # noqa: E402


def _format_float(value, digits=4) -> str:
    if value is None:
        return "na"
    return f"{value:.{digits}f}"


def run_cross_validation(models_container, df: pd.DataFrame):
    """Perform time-aware CV with an embargo window to avoid temporal leakage."""
    print("\nRunning stratified cross-validation (time-aware)...")

    data_for_cv = df.copy()
    if "Time" in data_for_cv.columns:
        data_for_cv = data_for_cv.sort_values("Time").reset_index(drop=True)
    else:
        data_for_cv = data_for_cv.reset_index(drop=True)

    amount_bins = None
    if USE_FEATURE_ENGINEERING:
        _, amount_bins = add_domain_features(data_for_cv.copy())

    labels = data_for_cv["Class"].to_numpy()
    oof_predictions = {
        model_name: np.full(len(data_for_cv), np.nan)
        for model_name in models_container.model_names
    }

    rows: List[Dict[str, float]] = []
    splitter = TimeSeriesSplit(n_splits=CV_FOLDS)

    for model_name in models_container.model_names:
        fold_metrics = defaultdict(list)
        for fold_idx, (train_idx, test_idx) in enumerate(splitter.split(data_for_cv)):
            if CV_EMBARGO > 0:
                embargo_cutoff = test_idx[0] - CV_EMBARGO
                train_idx = train_idx[train_idx <= embargo_cutoff]
            if train_idx.size == 0 or test_idx.size == 0:
                continue

            train_df = data_for_cv.iloc[train_idx].copy()
            val_df = data_for_cv.iloc[test_idx].copy()
            y_train_fold = train_df["Class"].to_numpy()
            y_val_fold = val_df["Class"].to_numpy()
            X_train = train_df.drop("Class", axis=1)
            X_val = val_df.drop("Class", axis=1)

            if USE_FEATURE_ENGINEERING:
                X_train_fe, _ = add_domain_features(X_train, amount_bins=amount_bins)
                X_val_fe, _ = add_domain_features(X_val, amount_bins=amount_bins)
            else:
                X_train_fe, X_val_fe = X_train, X_val
            X_val_fe = X_val_fe.reindex(columns=X_train_fe.columns, fill_value=0)

            scaler = StandardScaler()
            X_train_scaled = pd.DataFrame(
                scaler.fit_transform(X_train_fe),
                columns=X_train_fe.columns,
                index=X_train_fe.index,
            )
            X_val_scaled = pd.DataFrame(
                scaler.transform(X_val_fe),
                columns=X_train_fe.columns,
                index=X_val_fe.index,
            )

            iso = IsolationForest(
                contamination="auto",
                random_state=RANDOM_STATE + fold_idx,
                n_estimators=200,
            )
            iso.fit(X_train_scaled[y_train_fold == 0])
            train_scores = -iso.score_samples(X_train_scaled)
            val_scores = -iso.score_samples(X_val_scaled)
            iso_mean = train_scores.mean()
            iso_std = train_scores.std() or 1.0
            X_train_scaled[ANOMALY_FEATURE] = (train_scores - iso_mean) / iso_std
            X_val_scaled[ANOMALY_FEATURE] = (val_scores - iso_mean) / iso_std

            estimator = models_container.clone_with_weights(model_name, y_train_fold)
            estimator.fit(X_train_scaled, y_train_fold)
            y_scores = estimator.predict_proba(X_val_scaled)[:, 1]
            y_pred = (y_scores >= 0.5).astype(int)

            oof_predictions[model_name][test_idx] = y_scores

            fold_metrics["roc_auc"].append(roc_auc_score(y_val_fold, y_scores))
            fold_metrics["average_precision"].append(average_precision_score(y_val_fold, y_scores))
            fold_metrics["precision"].append(precision_score(y_val_fold, y_pred, zero_division=0))
            fold_metrics["recall"].append(recall_score(y_val_fold, y_pred, zero_division=0))
            fold_metrics["f1"].append(f1_score(y_val_fold, y_pred, zero_division=0))

            for k in PRECISION_AT_K:
                fold_metrics[f"precision_at_{k}"].append(precision_at_k(y_val_fold, y_scores, k))
                fold_metrics[f"capture_at_{k}"].append(capture_at_k(y_val_fold, y_scores, k))

        if not fold_metrics:
            continue
        row: Dict[str, float] = {"model_name": model_name}
        for metric, values in fold_metrics.items():
            row[f"{metric}_mean"] = float(np.mean(values))
            row[f"{metric}_std"] = float(np.std(values))
        rows.append(row)

    cv_df = pd.DataFrame(rows)
    if not cv_df.empty:
        print("\nCross-validation summary (mean ± std):")
        table = cv_df[["model_name"]].copy()
        for metric in ["roc_auc", "average_precision", "precision", "recall", "f1"]:
            if f"{metric}_mean" in cv_df.columns:
                table[metric] = cv_df.apply(
                    lambda r: f"{r.get(f'{metric}_mean', float('nan')):.4f} ± "
                    f"{r.get(f'{metric}_std', float('nan')):.4f}",
                    axis=1,
                )
        print(table.to_string(index=False))

    amount_bins_list = amount_bins.tolist() if amount_bins is not None else None
    return cv_df, {"oof_predictions": oof_predictions, "truth": labels, "amount_bins": amount_bins_list}


def build_stratified_oof(models_container, df: pd.DataFrame) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """Generate stratified out-of-fold predictions to guarantee full coverage for calibration."""
    data = df.copy()
    if "Time" in data.columns:
        data = data.sort_values("Time").reset_index(drop=True)
    else:
        data = data.reset_index(drop=True)

    y = data["Class"].to_numpy()
    X = data.drop("Class", axis=1)

    if USE_FEATURE_ENGINEERING:
        _, amount_bins = add_domain_features(X.copy())
    else:
        amount_bins = None

    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    stratified_predictions = {
        model_name: np.full(len(data), np.nan) for model_name in models_container.model_names
    }

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train = X.iloc[train_idx].copy()
        X_val = X.iloc[val_idx].copy()
        y_train = y[train_idx]

        if USE_FEATURE_ENGINEERING:
            X_train_fe, amount_bins_fold = add_domain_features(X_train, amount_bins=amount_bins)
            X_val_fe, _ = add_domain_features(X_val, amount_bins=amount_bins_fold)
        else:
            X_train_fe, X_val_fe = X_train, X_val
        X_val_fe = X_val_fe.reindex(columns=X_train_fe.columns, fill_value=0)

        scaler = StandardScaler()
        X_train_scaled = pd.DataFrame(
            scaler.fit_transform(X_train_fe),
            columns=X_train_fe.columns,
            index=X_train_fe.index,
        )
        X_val_scaled = pd.DataFrame(
            scaler.transform(X_val_fe),
            columns=X_train_fe.columns,
            index=X_val_fe.index,
        )

        iso = IsolationForest(
            contamination="auto",
            random_state=RANDOM_STATE + fold_idx,
            n_estimators=200,
        )
        iso.fit(X_train_scaled[y_train == 0])
        train_scores = -iso.score_samples(X_train_scaled)
        val_scores = -iso.score_samples(X_val_scaled)
        iso_mean = train_scores.mean()
        iso_std = train_scores.std() or 1.0
        X_train_scaled[ANOMALY_FEATURE] = (train_scores - iso_mean) / iso_std
        X_val_scaled[ANOMALY_FEATURE] = (val_scores - iso_mean) / iso_std

        for model_name in models_container.model_names:
            estimator = models_container.clone_with_weights(model_name, y_train)
            estimator.fit(X_train_scaled, y_train)
            y_scores = estimator.predict_proba(X_val_scaled)[:, 1]
            stratified_predictions[model_name][val_idx] = y_scores

    return stratified_predictions, y


def save_dataframe(df: pd.DataFrame, path: Path, description: str) -> None:
    if df.empty:
        print(f"[WARN] No data to save for {description}.")
        return
    os.makedirs(path.parent, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"[OK] Saved {description} to {path}")


def display_holdout_summary(df: pd.DataFrame) -> None:
    if df.empty:
        return
    cols = [
        "model_name",
        "threshold_strategy",
        "threshold",
        "precision",
        "recall",
        "f1",
        "f2",
        "auc",
        "average_precision",
        "false_positive_rate",
        "false_negative_rate",
    ]
    for k in PRECISION_AT_K:
        cols.extend([f"precision_at_{k}", f"capture_at_{k}"])
    available_cols = [c for c in cols if c in df.columns]
    table = df[available_cols].copy()
    for col in available_cols:
        if col in {"model_name", "threshold_strategy"}:
            continue
        table[col] = table[col].apply(_format_float)

    print("\nHold-out performance summary:")
    print(table.to_string(index=False))


def _compute_expected_value(metrics: Dict[str, Any]) -> float:
    tp = metrics.get("tp") or 0
    fp = metrics.get("fp") or 0
    fn = metrics.get("fn") or 0
    return float(
        (tp * AVERAGE_FRAUD_LOSS)
        - (fp * REVIEW_COST)
        - (fn * AVERAGE_FRAUD_LOSS)
    )


def _augment_metrics(metrics: Dict[str, Any]) -> Dict[str, Any]:
    enriched = dict(metrics)
    alerts = enriched.get("predicted_positives") or 0
    expected_val = _compute_expected_value(enriched)
    enriched["alerts"] = alerts
    enriched["alert_rate"] = enriched.get("predicted_positive_rate")
    enriched["expected_value"] = expected_val
    enriched["expected_value_per_alert"] = (
        float(expected_val / alerts) if alerts else 0.0
    )
    return enriched


def main():
    """Main training pipeline."""
    print("=" * 60)
    print("Credit Card Fraud Detection - Training Pipeline")
    print("=" * 60)

    models = FraudDetectionModels()
    models.create_models()

    df = load_data()

    cv_results, cv_context = run_cross_validation(models, df)
    if not cv_results.empty:
        save_dataframe(
            cv_results,
            Path(RESULTS_DIR) / "cv_metrics.csv",
            "cross-validation metrics",
        )

    preprocess_seed = {}
    if cv_context.get("amount_bins") is not None:
        preprocess_seed["amount_bins"] = cv_context["amount_bins"]

    (
        X_train_df,
        X_test_df,
        y_train,
        y_test,
        scaler,
        feature_metadata,
    ) = preprocess_data(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        metadata=preprocess_seed,
    )

    X_train = X_train_df
    X_test = X_test_df

    models.train_all(X_train, y_train)
    models.save_all_models()

    os.makedirs(MODELS_DIR, exist_ok=True)
    scaler_path = Path(MODELS_DIR) / "scaler.pkl"
    joblib.dump(scaler, scaler_path)
    print(f"\n[OK] Saved scaler to {scaler_path}")

    calibration_source = "time_series_cv"
    feature_metadata["scaler_path"] = str(scaler_path)
    feature_metadata["alert_budgets"] = list(ALERT_BUDGETS)
    feature_metadata["model_names"] = models.model_names
    oof_matrix = np.column_stack(
        [cv_context["oof_predictions"][name] for name in models.model_names]
    )
    valid_counts = np.sum(~np.isnan(oof_matrix), axis=1)
    summed = np.nansum(oof_matrix, axis=1)
    ensemble_oof = np.divide(
        summed,
        valid_counts,
        out=np.full_like(summed, np.nan, dtype=float),
        where=valid_counts > 0,
    )
    missing_oof = int(np.sum(valid_counts == 0))
    truth = np.asarray(cv_context["truth"]).ravel().astype(int)

    if missing_oof:
        print(
            f"[INFO] Time-aware CV left {missing_oof} samples without OOF coverage. "
            "Running stratified fallback for calibration."
        )
        stratified_preds, stratified_truth = build_stratified_oof(models, df)
        calibration_source = "stratified_kfold"
        oof_matrix = np.column_stack(
            [stratified_preds[name] for name in models.model_names]
        )
        valid_counts = np.sum(~np.isnan(oof_matrix), axis=1)
        summed = np.nansum(oof_matrix, axis=1)
        ensemble_oof = np.divide(
            summed,
            valid_counts,
            out=np.full_like(summed, np.nan, dtype=float),
            where=valid_counts > 0,
        )
        truth = np.asarray(stratified_truth).ravel().astype(int)
        missing_oof = int(np.sum(valid_counts == 0))
        if missing_oof:
            raise RuntimeError(
                "Stratified fallback failed to produce full out-of-fold coverage."
            )

    valid_mask = ~np.isnan(ensemble_oof)

    calibrator = None
    calibrator_path = None
    if np.count_nonzero(valid_mask) > 0:
        calibrator = IsotonicRegression(out_of_bounds="clip")
        calibrator.fit(ensemble_oof[valid_mask], truth[valid_mask])
        calibrator_path = Path(MODELS_DIR) / "ensemble_isotonic.pkl"
        joblib.dump(calibrator, calibrator_path)
        feature_metadata["ensemble_calibrator_path"] = str(calibrator_path)
        print(f"[OK] Saved ensemble calibrator to {calibrator_path}")
    else:
        feature_metadata["ensemble_calibrator_path"] = None
        print("[WARN] Unable to fit ensemble calibrator (insufficient OOF coverage).")

    feature_metadata["calibration_strategy"] = calibration_source
    feature_metadata["oof_coverage"] = int(np.count_nonzero(valid_mask))
    feature_metadata["oof_total"] = int(len(ensemble_oof))

    os.makedirs(Path(FEATURE_METADATA_FILE).parent, exist_ok=True)
    with open(FEATURE_METADATA_FILE, "w", encoding="utf-8") as meta_fp:
        json.dump(feature_metadata, meta_fp, indent=2)
    print(f"[OK] Saved feature metadata to {FEATURE_METADATA_FILE}")

    holdout_metrics: List[Dict[str, Any]] = []
    per_model_scores: Dict[str, np.ndarray] = {}

    for model_name in models.model_names:
        y_scores = models.predict_proba(model_name, X_test)[:, 1]
        metrics = summarize_predictions(y_test, y_scores, FRAUD_THRESHOLD)
        metrics["model_name"] = model_name
        metrics["threshold_strategy"] = "config_default"
        for k in PRECISION_AT_K:
            metrics[f"precision_at_{k}"] = precision_at_k(y_test, y_scores, k)
            metrics[f"capture_at_{k}"] = capture_at_k(y_test, y_scores, k)
        holdout_metrics.append(_augment_metrics(metrics))
        per_model_scores[model_name] = y_scores

    proba_matrix = [per_model_scores[name] for name in models.model_names]
    proba_stack = np.column_stack(proba_matrix)
    ensemble_scores_raw = np.nanmean(proba_stack, axis=1)

    if calibrator is not None:
        ensemble_scores = calibrator.predict(ensemble_scores_raw)
    else:
        ensemble_scores = ensemble_scores_raw

    ensemble_default = summarize_predictions(y_test, ensemble_scores, FRAUD_THRESHOLD)
    ensemble_default["model_name"] = "ensemble_mean"
    ensemble_default["threshold_strategy"] = "config_default"
    for k in PRECISION_AT_K:
        ensemble_default[f"precision_at_{k}"] = precision_at_k(y_test, ensemble_scores, k)
        ensemble_default[f"capture_at_{k}"] = capture_at_k(y_test, ensemble_scores, k)
    holdout_metrics.append(_augment_metrics(ensemble_default))

    threshold_analysis = optimize_thresholds(
        y_test,
        ensemble_scores,
        min_precision=THRESHOLD_MIN_PRECISION,
        grid_points=THRESHOLD_GRID_POINTS,
        default_threshold=FRAUD_THRESHOLD,
        return_grid=True,
        alert_budgets=ALERT_BUDGETS,
    )

    threshold_grid = threshold_analysis.pop("grid", [])
    metadata = threshold_analysis.setdefault("metadata", {})
    metadata["generated_at_utc"] = datetime.utcnow().isoformat() + "Z"
    metadata["strategy"] = THRESHOLD_STRATEGY
    metadata["ensemble_strategy"] = "mean_probability"
    metadata["model_names"] = models.model_names
    metadata["calibrated"] = bool(calibrator)

    active_strategy = (
        THRESHOLD_STRATEGY if THRESHOLD_STRATEGY in threshold_analysis else "default"
    )
    threshold_analysis["active_strategy"] = active_strategy
    active_metrics = threshold_analysis[active_strategy]
    active_threshold = active_metrics["threshold"]
    threshold_analysis["active_threshold"] = active_threshold

    if active_strategy != "default":
        ensemble_active = summarize_predictions(y_test, ensemble_scores, active_threshold)
        ensemble_active["model_name"] = f"ensemble_mean[{active_strategy}]"
        ensemble_active["threshold_strategy"] = active_strategy
        for k in PRECISION_AT_K:
            ensemble_active[f"precision_at_{k}"] = precision_at_k(y_test, ensemble_scores, k)
            ensemble_active[f"capture_at_{k}"] = capture_at_k(y_test, ensemble_scores, k)
        holdout_metrics.append(_augment_metrics(ensemble_active))

    budget_thresholds = threshold_analysis.get("alert_budgets", {})
    budget_metrics_payload: Dict[str, Dict[str, Any]] = {}
    for budget_key, payload in budget_thresholds.items():
        if not isinstance(payload, dict):
            threshold_value = float(payload)
            payload_metrics = None
        else:
            threshold_value = float(payload.get("threshold", FRAUD_THRESHOLD))
            payload_metrics = payload
        budget_metrics = summarize_predictions(y_test, ensemble_scores, threshold_value)
        budget_metrics["model_name"] = f"ensemble_mean[budget_{budget_key}]"
        budget_metrics["threshold_strategy"] = f"alert_budget_{budget_key}"
        for k in PRECISION_AT_K:
            budget_metrics[f"precision_at_{k}"] = precision_at_k(y_test, ensemble_scores, k)
            budget_metrics[f"capture_at_{k}"] = capture_at_k(y_test, ensemble_scores, k)
        enriched_budget_metrics = _augment_metrics(budget_metrics)
        budget_metrics_payload[budget_key] = {
            "threshold": float(threshold_value),
            "metrics": payload_metrics or enriched_budget_metrics,
        }
        holdout_metrics.append(enriched_budget_metrics)

    model_threshold_details: Dict[str, Dict[str, Any]] = {}
    for model_name, scores in per_model_scores.items():
        model_analysis = optimize_thresholds(
            y_test,
            scores,
            min_precision=THRESHOLD_MIN_PRECISION,
            grid_points=THRESHOLD_GRID_POINTS,
            default_threshold=FRAUD_THRESHOLD,
            return_grid=False,
            alert_budgets=ALERT_BUDGETS,
        )
        model_metadata = model_analysis.setdefault("metadata", {})
        model_metadata["generated_at_utc"] = datetime.utcnow().isoformat() + "Z"
        model_metadata["strategy"] = THRESHOLD_STRATEGY
        model_metadata["model_name"] = model_name

        model_active_strategy = (
            THRESHOLD_STRATEGY if THRESHOLD_STRATEGY in model_analysis else "default"
        )
        model_analysis["active_strategy"] = model_active_strategy
        model_active_threshold = model_analysis[model_active_strategy]["threshold"]
        model_analysis["active_threshold"] = model_active_threshold
        model_threshold_details[model_name] = model_analysis

        if model_active_strategy != "default":
            model_active_metrics = summarize_predictions(
                y_test, scores, model_active_threshold
            )
            model_active_metrics["model_name"] = f"{model_name}[{model_active_strategy}]"
            model_active_metrics["threshold_strategy"] = model_active_strategy
            for k in PRECISION_AT_K:
                model_active_metrics[f"precision_at_{k}"] = precision_at_k(y_test, scores, k)
                model_active_metrics[f"capture_at_{k}"] = capture_at_k(y_test, scores, k)
            holdout_metrics.append(_augment_metrics(model_active_metrics))

    print(
        f"\nSelected ensemble threshold strategy: {active_strategy} "
        f"(threshold={_format_float(active_threshold, 4)})"
    )
    print(
        "  ↳ Precision="
        f"{_format_float(active_metrics.get('precision'), 4)}, Recall="
        f"{_format_float(active_metrics.get('recall'), 4)}, F1="
        f"{_format_float(active_metrics.get('f1'), 4)}"
    )

    holdout_df = metrics_list_to_dataframe(holdout_metrics)
    if not holdout_df.empty:
        cols = ["model_name", "threshold_strategy"] + [
            c for c in holdout_df.columns if c not in {"model_name", "threshold_strategy"}
        ]
        holdout_df = holdout_df[cols]
        save_dataframe(
            holdout_df,
            Path(RESULTS_DIR) / "holdout_metrics.csv",
            "hold-out metrics",
        )
        display_holdout_summary(holdout_df)

    if threshold_grid:
        grid_df = metrics_list_to_dataframe(threshold_grid)
        save_dataframe(
            grid_df,
            Path(RESULTS_DIR) / "ensemble_threshold_grid.csv",
            "ensemble threshold grid",
        )

    threshold_payload = {
        "active_threshold": threshold_analysis["active_threshold"],
        "active_strategy": threshold_analysis["active_strategy"],
        "ensemble": threshold_analysis,
        "models": model_threshold_details,
        "alert_budgets": budget_metrics_payload,
    }

    os.makedirs(Path(THRESHOLD_FILE).parent, exist_ok=True)
    with open(THRESHOLD_FILE, "w", encoding="utf-8") as fp:
        json.dump(threshold_payload, fp, indent=2)
    print(f"[OK] Saved threshold recommendations to {THRESHOLD_FILE}")

    print("\n" + "=" * 60)
    print("[OK] Training pipeline complete!")
    print("=" * 60)
    print("\nNext steps:")
    print("  1. Evaluate models: python src/evaluate.py")
    print("  2. Refresh visual reports: python src/visualize.py")
    print("  3. Launch API for real-time scoring: python api/app.py")


if __name__ == "__main__":
    main()

