"""
Shared metrics and threshold optimization utilities for the fraud detection project.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


def _safe_ratio(numerator: float, denominator: float) -> Optional[float]:
    if denominator <= 0:
        return None
    return numerator / denominator


def _safe_float(value: Optional[float], digits: int = 6) -> Optional[float]:
    if value is None:
        return None
    try:
        val = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(val) or math.isinf(val):
        return None
    return float(round(val, digits))


def evaluate_threshold(
    y_true: Sequence[int],
    y_scores: Sequence[float],
    threshold: float,
    *,
    roc_auc: Optional[float] = None,
    average_precision: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Compute detailed classification metrics at a specific decision threshold.
    """
    y_true_arr = np.asarray(y_true).ravel().astype(int)
    y_scores_arr = np.asarray(y_scores).ravel().astype(float)

    threshold = float(max(0.0, min(1.0, threshold)))
    y_pred = (y_scores_arr >= threshold).astype(int)

    # Confusion matrix components
    tn, fp, fn, tp = map(int, confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel())

    precision = precision_score(y_true_arr, y_pred, zero_division=0)
    recall = recall_score(y_true_arr, y_pred, zero_division=0)
    f1 = f1_score(y_true_arr, y_pred, zero_division=0)
    f2 = fbeta_score(y_true_arr, y_pred, beta=2.0, zero_division=0)
    accuracy = accuracy_score(y_true_arr, y_pred)
    balanced_acc = balanced_accuracy_score(y_true_arr, y_pred)
    specificity = _safe_ratio(tn, tn + fp)
    npv = _safe_ratio(tn, tn + fn)
    fpr = _safe_ratio(fp, fp + tn)
    fnr = _safe_ratio(fn, fn + tp)

    gmean = None
    youden_j = None
    if specificity is not None:
        gmean = math.sqrt(max(recall * specificity, 0.0))
        youden_j = recall + specificity - 1

    try:
        mcc = matthews_corrcoef(y_true_arr, y_pred)
    except ValueError:
        mcc = None

    sample_size = int(len(y_true_arr))
    support_positive = int(np.sum(y_true_arr == 1))
    support_negative = sample_size - support_positive
    predicted_positives = int(np.sum(y_pred == 1))
    predicted_negatives = sample_size - predicted_positives

    prevalence = _safe_ratio(support_positive, sample_size)
    predicted_positive_rate = _safe_ratio(predicted_positives, sample_size)
    predicted_negative_rate = (
        _safe_ratio(predicted_negatives, sample_size) if sample_size > 0 else None
    )

    lift = None
    if predicted_positive_rate and predicted_positive_rate > 0:
        lift = recall / predicted_positive_rate

    false_discovery_rate = None
    if precision is not None:
        false_discovery_rate = 1 - precision

    false_omission_rate = None
    if npv is not None:
        false_omission_rate = 1 - npv

    if roc_auc is None:
        try:
            roc_auc = roc_auc_score(y_true_arr, y_scores_arr)
        except ValueError:
            roc_auc = None

    if average_precision is None:
        try:
            average_precision = average_precision_score(y_true_arr, y_scores_arr)
        except ValueError:
            average_precision = None

    metrics: Dict[str, Any] = {
        "threshold": float(round(threshold, 6)),
        "sample_size": sample_size,
        "support_positive": support_positive,
        "support_negative": support_negative,
        "predicted_positives": predicted_positives,
        "predicted_negatives": predicted_negatives,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": _safe_float(precision),
        "recall": _safe_float(recall),
        "f1": _safe_float(f1),
        "f2": _safe_float(f2),
        "accuracy": _safe_float(accuracy),
        "balanced_accuracy": _safe_float(balanced_acc),
        "specificity": _safe_float(specificity),
        "npv": _safe_float(npv),
        "false_positive_rate": _safe_float(fpr),
        "false_negative_rate": _safe_float(fnr),
        "false_discovery_rate": _safe_float(false_discovery_rate),
        "false_omission_rate": _safe_float(false_omission_rate),
        "gmean": _safe_float(gmean),
        "youden_j": _safe_float(youden_j),
        "mcc": _safe_float(mcc),
        "lift": _safe_float(lift),
        "prevalence": _safe_float(prevalence),
        "predicted_positive_rate": _safe_float(predicted_positive_rate),
        "predicted_negative_rate": _safe_float(predicted_negative_rate),
        "fraud_rate_actual": _safe_float(prevalence),
        "fraud_rate_predicted": _safe_float(predicted_positive_rate),
        "auc": _safe_float(roc_auc),
        "average_precision": _safe_float(average_precision),
    }

    return metrics


def optimize_thresholds(
    y_true: Sequence[int],
    y_scores: Sequence[float],
    *,
    min_precision: float = 0.2,
    grid_points: int = 200,
    default_threshold: float = 0.5,
    thresholds: Optional[Sequence[float]] = None,
    return_grid: bool = False,
    alert_budgets: Optional[Sequence[int]] = None,
    fraud_cost: float = 250.0,
    review_cost: float = 6.0,
) -> Dict[str, Any]:
    """
    Search across thresholds and extract the most relevant operating points.
    """
    if grid_points < 1 and not thresholds:
        raise ValueError("grid_points must be >= 1 or custom thresholds must be provided.")

    y_true_arr = np.asarray(y_true).ravel().astype(int)
    y_scores_arr = np.asarray(y_scores).ravel().astype(float)

    try:
        roc_auc_val = roc_auc_score(y_true_arr, y_scores_arr)
    except ValueError:
        roc_auc_val = None

    try:
        average_precision_val = average_precision_score(y_true_arr, y_scores_arr)
    except ValueError:
        average_precision_val = None

    if thresholds is None:
        thresholds = np.linspace(0.01, 0.99, grid_points)

    # Ensure uniqueness and inclusion of default threshold
    threshold_set = {float(round(t, 6)) for t in thresholds}
    threshold_set.add(float(round(default_threshold, 6)))
    threshold_list = sorted(threshold_set)

    grid_metrics: List[Dict[str, Any]] = []
    for threshold in threshold_list:
        metrics = evaluate_threshold(
            y_true_arr,
            y_scores_arr,
            threshold,
            roc_auc=roc_auc_val,
            average_precision=average_precision_val,
        )
        grid_metrics.append(metrics)

    default_metrics = next(
        (m for m in grid_metrics if m["threshold"] == float(round(default_threshold, 6))),
        evaluate_threshold(
            y_true_arr,
            y_scores_arr,
            default_threshold,
            roc_auc=roc_auc_val,
            average_precision=average_precision_val,
        ),
    )

    best_f1_metrics = max(
        grid_metrics,
        key=lambda m: ((m.get("f1") or 0.0), (m.get("recall") or 0.0), -m["threshold"]),
    )

    precision_key = f"recall_at_precision_{int(round(min_precision * 100))}"
    precision_candidates = [
        m for m in grid_metrics if (m.get("precision") or 0.0) >= min_precision
    ]
    if precision_candidates:
        best_recall_metrics = max(
            precision_candidates,
            key=lambda m: ((m.get("recall") or 0.0), -m["threshold"]),
        )
    else:
        best_recall_metrics = max(
            grid_metrics,
            key=lambda m: ((m.get("precision") or 0.0), (m.get("recall") or 0.0)),
        )

    results: Dict[str, Any] = {
        "default": dict(default_metrics),
        "best_f1": dict(best_f1_metrics),
        precision_key: dict(best_recall_metrics),
        "metadata": {
            "min_precision": float(round(min_precision, 4)),
            "grid_points": int(len(grid_metrics)),
            "default_threshold": float(round(default_threshold, 6)),
        },
    }

    for metrics in grid_metrics:
        tp = metrics.get("tp") or 0
        fp = metrics.get("fp") or 0
        fn = metrics.get("fn") or 0
        metrics["expected_value"] = float(
            (tp * fraud_cost) - (fp * review_cost) - (fn * fraud_cost)
        )

    if alert_budgets:
        budget_payload: Dict[str, Dict[str, Any]] = {}
        for budget in alert_budgets:
            candidates = [
                m for m in grid_metrics if (m.get("predicted_positives") or 0) <= budget
            ]
            if not candidates:
                continue
            best_candidate = max(
                candidates,
                key=lambda m: (m.get("expected_value") or 0.0, m["threshold"]),
            )
            budget_payload[str(budget)] = dict(best_candidate)
        results["alert_budgets"] = budget_payload

    if return_grid:
        results["grid"] = [dict(m) for m in grid_metrics]

    return results


def metrics_list_to_dataframe(metrics_list: Sequence[Dict[str, Any]]) -> pd.DataFrame:
    """
    Convert a list of metrics dictionaries into a DataFrame.
    """
    if not metrics_list:
        return pd.DataFrame()
    return pd.DataFrame(metrics_list)


def precision_at_k(y_true: Sequence[int], y_scores: Sequence[float], k: int) -> float:
    """Compute precision among the top-k scored observations."""
    k = int(k)
    if k <= 0:
        return 0.0

    y_true_arr = np.asarray(y_true).ravel().astype(int)
    y_scores_arr = np.asarray(y_scores).ravel().astype(float)

    n_samples = len(y_true_arr)
    if n_samples == 0:
        return 0.0

    k = min(k, n_samples)
    if k == 0:
        return 0.0

    top_indices = np.argpartition(-y_scores_arr, k - 1)[:k]
    top_labels = y_true_arr[top_indices]
    return float(top_labels.mean()) if top_labels.size else 0.0


def capture_at_k(y_true: Sequence[int], y_scores: Sequence[float], k: int) -> float:
    """Compute recall (capture rate) among the top-k scored observations."""
    k = int(k)
    if k <= 0:
        return 0.0

    y_true_arr = np.asarray(y_true).ravel().astype(int)
    positives = y_true_arr.sum()
    if positives == 0:
        return 0.0

    k = min(k, len(y_true_arr))
    if k == 0:
        return 0.0

    top_indices = np.argpartition(-np.asarray(y_scores).ravel().astype(float), k - 1)[:k]
    captured = y_true_arr[top_indices].sum()
    return float(captured / positives)


def summarize_predictions(
    y_true: Sequence[int],
    y_scores: Sequence[float],
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """
    Convenience wrapper to evaluate predictions at a given threshold.
    """
    return evaluate_threshold(y_true, y_scores, threshold)


__all__ = [
    "evaluate_threshold",
    "optimize_thresholds",
    "metrics_list_to_dataframe",
    "precision_at_k",
    "capture_at_k",
    "summarize_predictions",
]

