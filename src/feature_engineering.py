"""
Feature engineering utilities for the Credit Card Fraud Detection project.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# Components repeatedly identified as high signal in model diagnostics
_TOP_COMPONENTS_FOR_INTERACTIONS: Sequence[str] = ("V12", "V14", "V17", "V10")

# Names of engineered features exposed for integration with other modules
ENGINEERED_FEATURES = [
    "Amount_log1p",
    "Amount_sqrt",
    "Amount_decile",
    "Amount_rank_pct",
    "Hour",
    "Hour_sin",
    "Hour_cos",
    "Day",
    "IsNight",
    "Time_delta",
    "Time_delta_log1p",
    "TxnCount_10min",
    "TxnAmountSum_10min",
    "TxnAmountMean_10min",
    "TxnCount_60min",
    "TxnAmountSum_60min",
    "TxnAmountMean_60min",
    "Amount_to_mean_ratio_60min",
    "V12_x_Amount_log1p",
    "V14_x_Amount_log1p",
    "V17_x_Amount_log1p",
    "V10_x_Amount_log1p",
]

ANOMALY_FEATURE = "IsolationForest_score"


def _safe_log1p(series: pd.Series) -> pd.Series:
    """Apply log1p transform to non-negative values and handle negatives gracefully."""
    clipped = series.clip(lower=0)
    return np.log1p(clipped)


def _safe_sqrt(series: pd.Series) -> pd.Series:
    """Compute square root of non-negative values."""
    clipped = series.clip(lower=0)
    return np.sqrt(clipped)


def _extract_temporal_components(time_seconds: pd.Series) -> pd.DataFrame:
    """Extract meaningful temporal components from the Time feature."""
    hours = (time_seconds / 3600.0) % 24.0
    days = (time_seconds / (3600.0 * 24.0)).astype(int)

    hourly_radians = 2 * np.pi * (hours / 24.0)
    hour_sin = np.sin(hourly_radians)
    hour_cos = np.cos(hourly_radians)

    is_night = ((hours < 6) | (hours >= 22)).astype(int)

    return pd.DataFrame(
        {
            "Hour": hours,
            "Hour_sin": hour_sin,
            "Hour_cos": hour_cos,
            "Day": days,
            "IsNight": is_night,
        },
        index=time_seconds.index,
    )


def _compute_amount_bins(amount: pd.Series, q: int = 10) -> np.ndarray:
    """Compute robust quantile-based bins for the amount feature."""
    percentiles = np.linspace(0, 1, q + 1)
    bins = np.quantile(amount.values, percentiles)
    # Ensure strictly increasing edges
    bins = np.unique(bins)
    if bins.size < 2:
        bins = np.array([amount.min(), amount.max() + 1e-3])
    return bins


def _assign_amount_decile(amount: pd.Series, bins: Sequence[float]) -> pd.Series:
    """Map raw amounts into ordinal deciles based on provided bins."""
    deciles = np.digitize(amount.values, bins[1:-1], right=False)
    return pd.Series(deciles, index=amount.index, dtype=float)


def _compute_time_velocity_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute global time-ordered features (time deltas and rolling activity).

    The dataset lacks entity identifiers, so we derive population-level
    activity measures to capture bursts in transaction traffic.
    """
    required_cols = {"Time", "Amount"}
    if not required_cols.issubset(df.columns):
        return pd.DataFrame(index=df.index)

    # Preserve original order for re-alignment after sorting by Time
    working = df.reset_index().sort_values("Time").copy()
    working["Time_delta"] = working["Time"].diff().fillna(0.0)
    working["Time_delta_log1p"] = np.log1p(working["Time_delta"].clip(lower=0.0))

    time_index = pd.to_datetime(working["Time"], unit="s")
    working = working.set_index(time_index)

    amount_series = working["Amount"]
    count_10 = amount_series.rolling("10min", min_periods=1).count()
    sum_10 = amount_series.rolling("10min", min_periods=1).sum()
    mean_10 = amount_series.rolling("10min", min_periods=1).mean()

    count_60 = amount_series.rolling("60min", min_periods=1).count()
    sum_60 = amount_series.rolling("60min", min_periods=1).sum()
    mean_60 = amount_series.rolling("60min", min_periods=1).mean()

    working["TxnCount_10min"] = count_10.to_numpy()
    working["TxnAmountSum_10min"] = sum_10.to_numpy()
    working["TxnAmountMean_10min"] = mean_10.to_numpy()
    working["TxnCount_60min"] = count_60.to_numpy()
    working["TxnAmountSum_60min"] = sum_60.to_numpy()
    working["TxnAmountMean_60min"] = mean_60.to_numpy()

    # Restore original order
    restored = (
        working.reset_index(drop=True)
        .set_index("index")[
            [
                "Time_delta",
                "Time_delta_log1p",
                "TxnCount_10min",
                "TxnAmountSum_10min",
                "TxnAmountMean_10min",
                "TxnCount_60min",
                "TxnAmountSum_60min",
                "TxnAmountMean_60min",
            ]
        ]
        .reindex(df.index)
        .fillna(0.0)
    )
    return restored


def add_domain_features(
    df: pd.DataFrame,
    *,
    amount_bins: Optional[np.ndarray] = None,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    Enrich the dataset with domain-inspired engineered features.

    Args:
        df: Original dataframe containing at least Time and Amount columns.
        amount_bins: Optional precomputed amount quantile bins to ensure consistency.

    Returns:
        tuple: (DataFrame with additional engineered columns, amount_bins used)
    """
    if df.empty:
        return df, np.asarray([])

    features: dict[str, pd.Series] = {}

    if "Amount" in df.columns:
        amount_series = df["Amount"]
        features["Amount_log1p"] = _safe_log1p(amount_series)
        features["Amount_sqrt"] = _safe_sqrt(amount_series)
        features["Amount_rank_pct"] = amount_series.rank(pct=True)

        if amount_bins is None:
            amount_bins = _compute_amount_bins(amount_series)
        else:
            amount_bins = np.asarray(amount_bins)

        features["Amount_decile"] = _assign_amount_decile(amount_series, amount_bins)

    else:
        if amount_bins is None:
            amount_bins = np.asarray([])

    if "Time" in df.columns:
        temporal_df = _extract_temporal_components(df["Time"])
        for column in temporal_df.columns:
            features[column] = temporal_df[column]

        velocity_df = _compute_time_velocity_features(df[["Time", "Amount"]].copy())
        for column in velocity_df.columns:
            features[column] = velocity_df[column]

        if "Amount" in df.columns and "TxnAmountMean_60min" in velocity_df.columns:
            denom = velocity_df["TxnAmountMean_60min"].replace(0.0, np.nan)
            ratio = df["Amount"] / denom
            features["Amount_to_mean_ratio_60min"] = ratio.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        else:
            features["Amount_to_mean_ratio_60min"] = pd.Series(0.0, index=df.index)

    # Interaction terms with high-signal PCA components
    if "Amount_log1p" in features:
        amount_log1p = features["Amount_log1p"]
        for component in _TOP_COMPONENTS_FOR_INTERACTIONS:
            if component in df.columns:
                features[f"{component}_x_Amount_log1p"] = df[component] * amount_log1p

    if not features:
        return df, amount_bins

    engineered_df = pd.DataFrame(features, index=df.index)
    missing_features = [col for col in ENGINEERED_FEATURES if col not in engineered_df.columns]

    # Ensure all engineered columns are present (fill missing with zeros)
    for feature in missing_features:
        engineered_df[feature] = 0.0

    combined = pd.concat([df, engineered_df[ENGINEERED_FEATURES]], axis=1)
    return combined, amount_bins


def get_engineered_feature_names(include_anomaly: bool = True) -> list[str]:
    """Expose the engineered feature names."""
    names = ENGINEERED_FEATURES.copy()
    if include_anomaly:
        names.append(ANOMALY_FEATURE)
    return names

