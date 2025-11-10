"""
Data loading and preprocessing for Credit Card Fraud Detection
Handles imbalanced data and feature scaling
"""

import os
import json
import joblib
import sys
import shutil
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Add parent directory to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import *
from src.feature_engineering import (
    ANOMALY_FEATURE,
    add_domain_features,
    get_engineered_feature_names,
)


def _ensure_dataset(file_path: str, dataset_slug: str = "mlg-ulb/creditcardfraud") -> str:
    """
    Ensure the dataset is available locally. If missing, download it via kagglehub.

    Args:
        file_path: Desired local CSV path.
        dataset_slug: Kaggle dataset identifier to download with kagglehub.

    Returns:
        str: Path to the ensured local dataset file.

    Raises:
        FileNotFoundError: If the dataset cannot be located or downloaded.
    """
    if os.path.exists(file_path):
        return file_path

    print(f"[WARN] Dataset not found at {file_path}. Attempting download via kagglehub...")

    try:
        import kagglehub
    except ImportError as exc:
        raise FileNotFoundError(
            f"Dataset not found at {file_path} and kagglehub is not installed.\n"
            "Install kagglehub with `pip install kagglehub` or place creditcard.csv in the data/ directory."
        ) from exc

    try:
        dataset_dir = kagglehub.dataset_download(dataset_slug)
    except Exception as exc:  # noqa: BLE001
        raise FileNotFoundError(
            f"Unable to download dataset '{dataset_slug}' via kagglehub.\n"
            "Please download manually from https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud "
            "and place creditcard.csv in the data/ directory."
        ) from exc

    candidate_path: Optional[str] = None
    expected_filename = os.path.basename(file_path)

    # Search for the expected CSV file within the downloaded directory
    for root, _, files in os.walk(dataset_dir):
        if expected_filename in files:
            candidate_path = os.path.join(root, expected_filename)
            break

    if candidate_path is None:
        raise FileNotFoundError(
            f"Downloaded dataset directory '{dataset_dir}' does not contain '{expected_filename}'.\n"
            "Please verify the dataset contents or download manually from Kaggle."
        )

    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    shutil.copy(candidate_path, file_path)
    print(f"[OK] Downloaded dataset copied to {file_path}")

    return file_path


def load_data(file_path=None):
    """
    Load credit card fraud detection dataset.
    
    Args:
        file_path: Path to CSV file. If None, uses config default.
    
    Returns:
        DataFrame: Loaded dataset
    """
    if file_path is None:
        file_path = DATA_FILE

    file_path = _ensure_dataset(file_path)
    
    print(f"Loading data from {file_path}...")
    df = pd.read_csv(file_path)
    
    print(f"[OK] Loaded {len(df):,} transactions")
    print(f"  - Features: {df.shape[1] - 1}")
    print(f"  - Legitimate: {len(df[df['Class'] == 0]):,} ({len(df[df['Class'] == 0])/len(df)*100:.2f}%)")
    print(f"  - Fraudulent: {len(df[df['Class'] == 1]):,} ({len(df[df['Class'] == 1])/len(df)*100:.2f}%)")
    
    return df


def preprocess_data(
    df,
    use_smote=False,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    metadata: Optional[dict] = None,
):
    """
    Preprocess data: split, scale, engineer domain features, and compute anomaly scores.
    
    Args:
        df: Input DataFrame
        use_smote: Whether to use SMOTE for balancing
        test_size: Test set proportion
        random_state: Random seed
        metadata: Optional dict containing amount bins and Isolation Forest parameters
    
    Returns:
        tuple: (X_train, X_test, y_train, y_test, scaler, metadata)
    """
    if metadata is None:
        metadata = {}
    metadata = metadata.copy()

    print("\n" + "="*60)
    print("Data Preprocessing")
    print("="*60)
    
    X = df.drop("Class", axis=1)
    y = df["Class"]

    print(f"\nSplitting data (test_size={test_size})...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    print(f"[OK] Train set: {len(X_train):,} samples")
    print(f"  - Legitimate: {int((y_train == 0).sum()):,}")
    print(f"  - Fraudulent: {int((y_train == 1).sum()):,}")
    print(f"[OK] Test set: {len(X_test):,} samples")
    print(f"  - Legitimate: {int((y_test == 0).sum()):,}")
    print(f"  - Fraudulent: {int((y_test == 1).sum()):,}")

    train_indices = X_train.index.astype(int).tolist()
    test_indices = X_test.index.astype(int).tolist()

    if USE_FEATURE_ENGINEERING:
        print("\nApplying domain-specific feature engineering...")
        amount_bins = metadata.get("amount_bins")
        if amount_bins is not None:
            amount_bins = np.asarray(amount_bins)
        X_train_fe, amount_bins = add_domain_features(X_train.copy(), amount_bins=amount_bins)
        X_test_fe, _ = add_domain_features(X_test.copy(), amount_bins=amount_bins)
        metadata["amount_bins"] = amount_bins.tolist() if amount_bins is not None else None
        new_features = get_engineered_feature_names(include_anomaly=False)
        print(f"[OK] Added engineered features: {', '.join(new_features)}")
    else:
        X_train_fe, X_test_fe = X_train.copy(), X_test.copy()

    X_test_fe = X_test_fe.reindex(columns=X_train_fe.columns, fill_value=0)

    print("\nScaling features...")
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train_fe),
        columns=X_train_fe.columns,
        index=X_train_fe.index,
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test_fe),
        columns=X_train_fe.columns,
        index=X_test_fe.index,
    )
    print("[OK] Features scaled using StandardScaler")

    iso_path = metadata.get("iso_model_path")
    iso_mean = metadata.get("iso_mean")
    iso_std = metadata.get("iso_std")

    if iso_path and os.path.exists(iso_path):
        print("\nLoading Isolation Forest for anomaly scoring...")
        iso = joblib.load(iso_path)
        iso_mean = float(iso_mean or 0.0)
        iso_std = float(iso_std or 1.0)
    else:
        print("\nTraining Isolation Forest for anomaly scoring...")
        iso = IsolationForest(
            contamination="auto",
            random_state=random_state,
            n_estimators=200,
        )
        iso.fit(X_train_scaled[y_train == 0])
        train_scores_tmp = -iso.score_samples(X_train_scaled)
        iso_mean = float(train_scores_tmp.mean())
        iso_std = float(train_scores_tmp.std() or 1.0)
        iso_path = os.path.join(MODELS_DIR, "isolation_forest.pkl")
        joblib.dump(iso, iso_path)

    train_scores = -iso.score_samples(X_train_scaled)
    test_scores = -iso.score_samples(X_test_scaled)
    metadata["iso_model_path"] = iso_path
    metadata["iso_mean"] = float(iso_mean)
    metadata["iso_std"] = float(iso_std or 1.0)

    X_train_scaled[ANOMALY_FEATURE] = (train_scores - metadata["iso_mean"]) / metadata["iso_std"]
    X_test_scaled[ANOMALY_FEATURE] = (test_scores - metadata["iso_mean"]) / metadata["iso_std"]

    metadata["base_feature_columns"] = X_train_fe.columns.tolist()
    metadata["feature_columns"] = X_train_scaled.columns.tolist()
    metadata["train_indices"] = train_indices
    metadata["test_indices"] = test_indices

    return (
        X_train_scaled,
        X_test_scaled,
        y_train.to_numpy(),
        y_test.to_numpy(),
        scaler,
        metadata,
    )


def transform_with_metadata(df: pd.DataFrame, scaler, metadata: dict):
    """
    Apply saved feature engineering, scaling, and anomaly scoring to a dataset.
    """
    if "Class" in df.columns:
        X = df.drop("Class", axis=1)
        y = df["Class"]
    else:
        X = df.copy()
        y = None

    if USE_FEATURE_ENGINEERING:
        amount_bins = metadata.get("amount_bins")
        X, _ = add_domain_features(
            X.copy(),
            amount_bins=np.array(amount_bins) if amount_bins is not None else None,
        )

    base_cols = metadata["base_feature_columns"]
    X = X.reindex(columns=base_cols, fill_value=0)

    X_scaled = pd.DataFrame(
        scaler.transform(X),
        columns=base_cols,
        index=X.index,
    )

    iso = joblib.load(metadata["iso_model_path"])
    scores = -iso.score_samples(X_scaled)
    X_scaled[ANOMALY_FEATURE] = (scores - metadata["iso_mean"]) / metadata["iso_std"]

    feature_cols = metadata["feature_columns"]
    X_scaled = X_scaled.reindex(columns=feature_cols, fill_value=0)

    return X_scaled, y


def split_with_metadata(X: pd.DataFrame, y: pd.Series, metadata: dict):
    if y is None:
        raise ValueError("Target labels are required to split with metadata.")
    train_idx = metadata["train_indices"]
    test_idx = metadata["test_indices"]
    X_train = X.loc[train_idx]
    X_test = X.loc[test_idx]
    y_train = y.loc[train_idx].to_numpy()
    y_test = y.loc[test_idx].to_numpy()
    return X_train, X_test, y_train, y_test


def get_feature_names():
    """
    Get list of feature names from the dataset.
    
    Returns:
        list: Feature names
    """
    # Standard features in the dataset
    features = ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount']
    if USE_FEATURE_ENGINEERING:
        features += get_engineered_feature_names()
    return features


if __name__ == "__main__":
    # Test data loading
    print("Testing data loader...")
    try:
        df = load_data()
        print("\nFirst few rows:")
        print(df.head())
        print("\nData info:")
        print(df.info())
        
        # Test preprocessing
        X_train, X_test, y_train, y_test, scaler = preprocess_data(df, use_smote=True)
        print("\n[OK] Data preprocessing test successful!")
        
    except FileNotFoundError as e:
        print(f"[ERROR] {e}")

