"""
Comprehensive model evaluation for Credit Card Fraud Detection.
"""

import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, precision_recall_curve, roc_curve
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

README_PATH = PROJECT_ROOT / "README.md"
README_SECTION_START = "<!-- LATEST_THRESHOLD_START -->"
README_SECTION_END = "<!-- LATEST_THRESHOLD_END -->"

from src.config import (  # noqa: E402
    AVERAGE_FRAUD_LOSS,
    FEATURE_METADATA_FILE,
    FRAUD_THRESHOLD,
    PRECISION_AT_K,
    RESULTS_DIR,
    REVIEW_COST,
    THRESHOLD_FILE,
    THRESHOLD_STRATEGY,
)
from src.data_loader import load_data, transform_with_metadata, split_with_metadata  # noqa: E402
from src.metrics import (  # noqa: E402
    capture_at_k,
    metrics_list_to_dataframe,
    precision_at_k,
    summarize_predictions,
)
from src.models import FraudDetectionModels  # noqa: E402


def _format_float(value, digits=4) -> str:
    if value is None:
        return "na"
    return f"{value:.{digits}f}"


def _compute_expected_value(metrics: Dict[str, float]) -> float:
    tp = metrics.get("tp") or 0
    fp = metrics.get("fp") or 0
    fn = metrics.get("fn") or 0
    return float(
        (tp * AVERAGE_FRAUD_LOSS)
        - (fp * REVIEW_COST)
        - (fn * AVERAGE_FRAUD_LOSS)
    )


def _augment_metrics(metrics: Dict[str, float]) -> Dict[str, float]:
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


def load_threshold_configuration() -> Tuple[float, str, Dict]:
    """Load the active ensemble threshold configuration, falling back to defaults."""
    if not os.path.exists(THRESHOLD_FILE):
        return FRAUD_THRESHOLD, "default", {}

    try:
        with open(THRESHOLD_FILE, "r", encoding="utf-8") as fp:
            payload = json.load(fp)
    except (json.JSONDecodeError, OSError) as exc:
        print(f"[WARN] Unable to read threshold file ({exc}). Using default threshold {FRAUD_THRESHOLD}.")
        return FRAUD_THRESHOLD, "default", {}

    threshold = payload.get("active_threshold", FRAUD_THRESHOLD)
    strategy = payload.get("active_strategy") or THRESHOLD_STRATEGY or "default"
    try:
        threshold_value = float(threshold)
    except (TypeError, ValueError):
        threshold_value = FRAUD_THRESHOLD

    return threshold_value, strategy, payload


def _format_percent(value: float, digits: int = 1) -> str:
    return f"{value * 100:.{digits}f}%"


def _render_threshold_markdown(summary: Dict[str, float]) -> str:
    precision = summary.get("precision", 0.0)
    recall = summary.get("recall", 0.0)
    fpr = summary.get("false_positive_rate", 0.0)
    alert_rate = summary.get("alert_rate", 0.0)
    threshold_value = summary.get("threshold") or 0.0
    return (
        f"- **Model:** {summary.get('model_name')}\n"
        f"- **Strategy:** {summary.get('threshold_strategy')}\n"
        f"- **Threshold:** {threshold_value:.4f}\n"
        f"- **Precision / Recall / FPR:** "
        f"{_format_percent(precision)} / {_format_percent(recall)} / {_format_percent(fpr, 2)}\n"
        f"- **Alerts:** {summary.get('alerts', 0):,} "
        f"({_format_percent(alert_rate)} of evaluated traffic)\n"
        f"- **Precision@100 / Capture@100:** "
        f"{_format_percent(summary.get('precision_at_100', 0.0))} / "
        f"{_format_percent(summary.get('capture_at_100', 0.0))}\n"
        f"- **Updated:** {summary.get('updated_at')}\n"
    )


def _persist_readme_summary(summary: Dict[str, float]) -> None:
    if not summary or not README_PATH.exists():
        return

    try:
        readme_text = README_PATH.read_text(encoding="utf-8")
    except OSError as exc:
        print(f"[WARN] Unable to update README ({exc}).")
        return

    snippet = _render_threshold_markdown(summary)
    block = f"{README_SECTION_START}\n{snippet}{README_SECTION_END}"

    if README_SECTION_START not in readme_text or README_SECTION_END not in readme_text:
        print("[WARN] README markers not found; skipping README update.")
        return

    start_idx = readme_text.index(README_SECTION_START)
    end_idx = readme_text.index(README_SECTION_END) + len(README_SECTION_END)
    updated_text = readme_text[:start_idx] + block + readme_text[end_idx:]

    try:
        README_PATH.write_text(updated_text, encoding="utf-8")
        print(f"[OK] Updated README summary at {README_PATH}")
    except OSError as exc:
        print(f"[WARN] Unable to write README ({exc}).")


def evaluate_scores(
    y_true,
    y_scores,
    model_name: str,
    threshold: float,
    strategy_label: str,
    show_details: bool = True,
):
    """Evaluate probability scores at a given threshold and optionally print details."""
    y_scores_arr = np.asarray(y_scores).ravel().astype(float)
    metrics = summarize_predictions(y_true, y_scores_arr, threshold)
    metrics["model_name"] = model_name
    metrics["threshold_strategy"] = strategy_label

    y_pred = (y_scores_arr >= threshold).astype(int)

    for k in PRECISION_AT_K:
        metrics[f"precision_at_{k}"] = precision_at_k(y_true, y_scores_arr, k)
        metrics[f"capture_at_{k}"] = capture_at_k(y_true, y_scores_arr, k)

    metrics = _augment_metrics(metrics)

    if show_details:
        print("\n" + "=" * 60)
        print(f"Evaluating {model_name.upper()} — threshold strategy: {strategy_label}")
        print("=" * 60)
        print(f"Threshold: {_format_float(metrics.get('threshold'), 4)}")
        print(
            "Precision: "
            f"{_format_float(metrics.get('precision'), 4)} | Recall: "
            f"{_format_float(metrics.get('recall'), 4)} | F1: "
            f"{_format_float(metrics.get('f1'), 4)} | AUC: "
            f"{_format_float(metrics.get('auc'), 4)}"
        )
        print(
            "Average Precision: "
            f"{_format_float(metrics.get('average_precision'), 4)} | "
            f"FPR: {_format_float(metrics.get('false_positive_rate'), 4)} | "
            f"FNR: {_format_float(metrics.get('false_negative_rate'), 4)}"
        )
        print(
            "Expected Value: "
            f"{_format_float(metrics.get('expected_value'), 2)} | Alerts: "
            f"{int(metrics.get('alerts', 0))} | Alert Rate: "
            f"{_format_float(metrics.get('alert_rate'), 4)}"
        )

        tn = metrics.get("tn", 0)
        fp = metrics.get("fp", 0)
        fn = metrics.get("fn", 0)
        tp = metrics.get("tp", 0)

        print("\nConfusion Matrix (actual rows vs predicted columns):")
        print(f"             Legit  Fraud")
        print(f"  Legit     {int(tn):5d} {int(fp):6d}")
        print(f"  Fraud     {int(fn):5d} {int(tp):6d}")

        print("\nClassification Report:")
        print(classification_report(y_true, y_pred, target_names=["Legitimate", "Fraud"]))

    return metrics, y_pred


def evaluate_model(
    model,
    X_test,
    y_test,
    model_name: str,
    threshold: float,
    strategy_label: str,
    show_details: bool = True,
):
    """Evaluate a single model and return metrics along with its probability scores."""
    y_scores = model.predict_proba(X_test)[:, 1]
    metrics, y_pred = evaluate_scores(
        y_test,
        y_scores,
        model_name,
        threshold,
        strategy_label,
        show_details=show_details,
    )

    fpr_curve, tpr_curve, _ = roc_curve(y_test, y_scores)
    precision_curve, recall_curve, _ = precision_recall_curve(y_test, y_scores)
    metrics["roc_curve"] = (fpr_curve, tpr_curve)
    metrics["pr_curve"] = (precision_curve, recall_curve)

    return metrics, y_scores, y_pred


def display_summary(df: pd.DataFrame) -> None:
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
        "alerts",
        "alert_rate",
        "expected_value",
        "expected_value_per_alert",
    ]
    for k in PRECISION_AT_K:
        cols.extend([f"precision_at_{k}", f"capture_at_{k}"])
    available = [c for c in cols if c in df.columns]
    summary = df[available].copy()
    for col in available:
        if col in {"model_name", "threshold_strategy"}:
            continue
        if col == "alerts":
            summary[col] = summary[col].astype(int)
            continue
        summary[col] = summary[col].apply(_format_float)
    print("\nEvaluation summary:")
    print(summary.to_string(index=False))


def main():
    """Main evaluation pipeline."""
    print("=" * 60)
    print("Credit Card Fraud Detection - Model Evaluation")
    print("=" * 60)

    print("\nLoading data...")
    df = load_data()

    if not os.path.exists(FEATURE_METADATA_FILE):
        raise FileNotFoundError(
            f"Feature metadata file not found at {FEATURE_METADATA_FILE}. "
            "Please run training first."
        )

    with open(FEATURE_METADATA_FILE, "r", encoding="utf-8") as meta_fp:
        feature_metadata = json.load(meta_fp)

    scaler_path = feature_metadata.get("scaler_path")
    if not scaler_path or not os.path.exists(scaler_path):
        raise FileNotFoundError(
            f"Scaler file missing at {scaler_path}. "
            "Please re-run training to regenerate preprocessing artefacts."
        )

    scaler = joblib.load(scaler_path)
    X_full, y_full = transform_with_metadata(df, scaler, feature_metadata)
    _, X_test_df, _, y_test = split_with_metadata(X_full, y_full, feature_metadata)
    X_test = X_test_df

    calibrator = None
    calibrator_path = feature_metadata.get("ensemble_calibrator_path")
    if calibrator_path and os.path.exists(calibrator_path):
        calibrator = joblib.load(calibrator_path)
        print(f"[OK] Loaded ensemble calibrator from {calibrator_path}")
    else:
        print("[WARN] Ensemble calibrator not found; using raw ensemble probabilities.")

    models = FraudDetectionModels()
    models.load_all_models()

    default_threshold = FRAUD_THRESHOLD
    active_threshold, active_strategy, threshold_payload = load_threshold_configuration()
    if active_strategy != "default":
        print(
            f"\nUsing ensemble threshold strategy '{active_strategy}' "
            f"with threshold {active_threshold:.4f}."
        )
    else:
        print(f"\nUsing default evaluation threshold {default_threshold:.4f}.")

    all_metrics: List[Dict] = []
    model_probabilities: Dict[str, np.ndarray] = {}
    loaded_model_names: List[str] = []

    for model_name in models.model_names:
        model = models.get_model(model_name)
        if model is None:
            continue
        loaded_model_names.append(model_name)
        metrics, y_scores, _ = evaluate_model(
            model,
            X_test,
            y_test,
            model_name,
            default_threshold,
            "config_default",
        )
        all_metrics.append(metrics)
        model_probabilities[model_name] = y_scores

    model_thresholds_payload = threshold_payload.get("models", {})
    for model_name, y_scores in model_probabilities.items():
        model_threshold_info = model_thresholds_payload.get(model_name, {})
        strategy = model_threshold_info.get("active_strategy")
        if not strategy or strategy == "default":
            continue
        strategy_details = model_threshold_info.get(strategy, {})
        threshold_value = strategy_details.get("threshold")
        if threshold_value is None:
            continue
        metrics, _ = evaluate_scores(
            y_test,
            y_scores,
            f"{model_name}[{strategy}]",
            threshold_value,
            strategy,
            show_details=False,
        )
        all_metrics.append(metrics)

    if loaded_model_names:
        proba_stack = np.column_stack([model_probabilities[name] for name in loaded_model_names])
        ensemble_scores_raw = np.nanmean(proba_stack, axis=1)
        if calibrator is not None:
            ensemble_scores = calibrator.predict(ensemble_scores_raw)
        else:
            ensemble_scores = ensemble_scores_raw

        ensemble_metrics_default, _ = evaluate_scores(
            y_test,
            ensemble_scores,
            "ensemble_mean",
            default_threshold,
            "config_default",
        )
        fpr_curve, tpr_curve, _ = roc_curve(y_test, ensemble_scores)
        precision_curve, recall_curve, _ = precision_recall_curve(y_test, ensemble_scores)
        ensemble_metrics_default["roc_curve"] = (fpr_curve, tpr_curve)
        ensemble_metrics_default["pr_curve"] = (precision_curve, recall_curve)
        all_metrics.append(ensemble_metrics_default)

        if active_strategy != "default":
            ensemble_metrics_active, _ = evaluate_scores(
                y_test,
                ensemble_scores,
                f"ensemble_mean[{active_strategy}]",
                active_threshold,
                active_strategy,
            )
            ensemble_metrics_active["roc_curve"] = (fpr_curve, tpr_curve)
            ensemble_metrics_active["pr_curve"] = (precision_curve, recall_curve)
            all_metrics.append(ensemble_metrics_active)

        budget_payload = threshold_payload.get("alert_budgets", {})
        for budget_key, payload in budget_payload.items():
            threshold_value = payload.get("threshold")
            if threshold_value is None:
                continue
            budget_metrics, _ = evaluate_scores(
                y_test,
                ensemble_scores,
                f"ensemble_mean[budget_{budget_key}]",
                threshold_value,
                f"alert_budget_{budget_key}",
                show_details=False,
            )
            all_metrics.append(budget_metrics)
    else:
        print("[WARN] No individual models loaded; ensemble metrics not computed.")

    filtered_metrics = [
        {k: v for k, v in m.items() if k not in {"roc_curve", "pr_curve"}} for m in all_metrics
    ]
    results_df = metrics_list_to_dataframe(filtered_metrics)
    results_df = results_df.sort_values(by=["model_name", "threshold_strategy"])

    os.makedirs(RESULTS_DIR, exist_ok=True)
    results_path = Path(RESULTS_DIR) / "evaluation_results.csv"
    results_df.to_csv(results_path, index=False)
    print(f"\n[OK] Saved evaluation results to {results_path}")

    display_summary(results_df)

    threshold_summary: Dict[str, float] = {}
    if not results_df.empty:
        if "auc" in results_df.columns:
            best_idx = results_df["auc"].idxmax()
            best_row = results_df.loc[best_idx]
            print(
                "\nBest performer (by AUC): "
                f"{best_row['model_name']} [{best_row.get('threshold_strategy', 'n/a')}]"
            )
            print(
                "  AUC="
                f"{_format_float(best_row.get('auc'), 4)}, Precision="
                f"{_format_float(best_row.get('precision'), 4)}, Recall="
                f"{_format_float(best_row.get('recall'), 4)}"
            )

        active_label = "config_default" if active_strategy == "default" else active_strategy
        active_model_name = (
            "ensemble_mean" if active_strategy == "default" else f"ensemble_mean[{active_strategy}]"
        )
        matching_rows = results_df[
            (results_df["model_name"] == active_model_name)
            & (results_df["threshold_strategy"] == active_label)
        ]
        if not matching_rows.empty:
            active_row = matching_rows.iloc[0]
            threshold_summary = {
                "model_name": active_row["model_name"],
                "threshold_strategy": active_row["threshold_strategy"],
                "threshold": float(active_row.get("threshold", active_threshold)),
                "precision": float(active_row.get("precision", 0.0)),
                "recall": float(active_row.get("recall", 0.0)),
                "false_positive_rate": float(active_row.get("false_positive_rate", 0.0)),
                "alerts": int(active_row.get("alerts", 0)),
                "alert_rate": float(active_row.get("alert_rate", 0.0)),
                "precision_at_50": float(active_row.get("precision_at_50", 0.0)),
                "capture_at_50": float(active_row.get("capture_at_50", 0.0)),
                "precision_at_100": float(active_row.get("precision_at_100", 0.0)),
                "capture_at_100": float(active_row.get("capture_at_100", 0.0)),
                "precision_at_200": float(active_row.get("precision_at_200", 0.0)),
                "capture_at_200": float(active_row.get("capture_at_200", 0.0)),
                "expected_value": float(active_row.get("expected_value", 0.0)),
                "expected_value_per_alert": float(active_row.get("expected_value_per_alert", 0.0)),
                "updated_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
            }

    if threshold_summary:
        summary_path = Path(RESULTS_DIR) / "latest_threshold_summary.json"
        with open(summary_path, "w", encoding="utf-8") as summary_fp:
            json.dump(threshold_summary, summary_fp, indent=2)
        print(f"[OK] Persisted threshold summary to {summary_path}")
        _persist_readme_summary(threshold_summary)

    print("\n" + "=" * 60)
    print("[OK] Evaluation complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()

