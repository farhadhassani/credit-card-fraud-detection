"""
Baseline vs engineered feature comparison for Logistic Regression.

This utility highlights the incremental value of the engineered feature block
used throughout the project. It trains two Logistic Regression models:
  1. Baseline — raw PCA components plus `Time` and `Amount`.
  2. Engineered — baseline features plus the engineered enrichments from
     `src.feature_engineering.add_domain_features`.

Metrics are evaluated on the chronological hold-out slice to mirror the main
training pipeline. Results are saved to `results/baseline_vs_engineered.csv`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATA_FILE, RESULTS_DIR, TEST_SIZE  # noqa: E402
from src.feature_engineering import add_domain_features  # noqa: E402
from src.metrics import capture_at_k, precision_at_k  # noqa: E402


def _load_dataset() -> pd.DataFrame:
    df = pd.read_csv(DATA_FILE)
    # Chronological ordering prevents temporal leakage.
    return df.sort_values("Time").reset_index(drop=True)


def _time_based_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cutoff = int(len(df) * (1 - TEST_SIZE))
    return df.iloc[:cutoff], df.iloc[cutoff:]


def _fit_log_reg(X_train: pd.DataFrame, y_train: pd.Series) -> tuple[LogisticRegression, StandardScaler]:
    scaler = StandardScaler().fit(X_train)
    model = LogisticRegression(max_iter=500, class_weight="balanced", solver="liblinear")
    model.fit(scaler.transform(X_train), y_train)
    return model, scaler


def _evaluate(
    model: LogisticRegression,
    scaler: StandardScaler,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    *,
    threshold: float = 0.5,
    top_k: List[int],
) -> Dict[str, float]:
    scores = model.predict_proba(scaler.transform(X_test))[:, 1]
    y_pred = (scores >= threshold).astype(int)

    metrics = {
        "roc_auc": roc_auc_score(y_test, scores),
        "average_precision": average_precision_score(y_test, scores),
        "precision_at_threshold": precision_score(y_test, y_pred, zero_division=0),
        "recall_at_threshold": recall_score(y_test, y_pred, zero_division=0),
    }

    # Top-K operating points illustrate alert-budget performance.
    for k in top_k:
        metrics[f"precision_at_{k}"] = precision_at_k(y_test, scores, k)
        metrics[f"capture_at_{k}"] = capture_at_k(y_test, scores, k)

    return metrics


def main() -> None:
    df = _load_dataset()
    train_df, test_df = _time_based_split(df)

    base_features = ["Time", "Amount"] + [c for c in df.columns if c.startswith("V")]

    # Baseline (raw)
    X_train_base = train_df[base_features]
    y_train = train_df["Class"]
    X_test_base = test_df[base_features]
    y_test = test_df["Class"]

    base_model, base_scaler = _fit_log_reg(X_train_base, y_train)
    base_metrics = _evaluate(
        base_model,
        base_scaler,
        X_test_base,
        y_test,
        top_k=[50, 100, 200],
    )

    # Engineered feature block
    X_train_eng, amount_bins = add_domain_features(X_train_base.copy())
    X_test_eng, _ = add_domain_features(X_test_base.copy(), amount_bins=amount_bins)

    eng_model, eng_scaler = _fit_log_reg(X_train_eng, y_train)
    eng_metrics = _evaluate(
        eng_model,
        eng_scaler,
        X_test_eng,
        y_test,
        top_k=[50, 100, 200],
    )

    rows = []
    for label, metrics in [
        ("Logistic (baseline)", base_metrics),
        ("Logistic (engineered)", eng_metrics),
    ]:
        row = {"model": label}
        row.update(metrics)
        rows.append(row)

    comparison_df = pd.DataFrame(rows)
    output_dir = Path(RESULTS_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "baseline_vs_engineered.csv"
    comparison_df.to_csv(output_path, index=False)

    print("[OK] Baseline vs engineered metrics saved to:", output_path)
    print(comparison_df.to_string(index=False))


if __name__ == "__main__":
    main()

