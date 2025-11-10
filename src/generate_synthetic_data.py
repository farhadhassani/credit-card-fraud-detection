"""
Generate synthetic credit card fraud detection data for testing
This creates a dataset similar to the Kaggle Credit Card Fraud dataset structure
"""

import os
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.datasets import make_classification
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
DATA_FILE = DATA_DIR / "creditcard.csv"


def generate_synthetic_data(n_samples=100000, fraud_ratio=0.00172, random_state=42):
    """
    Generate synthetic credit card transaction data.
    
    Args:
        n_samples: Total number of transactions
        fraud_ratio: Ratio of fraudulent transactions (default matches real dataset)
        random_state: Random seed
    
    Returns:
        DataFrame: Synthetic credit card transaction data
    """
    print("="*60)
    print("Generating Synthetic Credit Card Fraud Dataset")
    print("="*60)
    
    n_fraud = int(n_samples * fraud_ratio)
    n_legitimate = n_samples - n_fraud
    
    print(f"\nGenerating {n_samples:,} transactions:")
    print(f"  - Legitimate: {n_legitimate:,}")
    print(f"  - Fraudulent: {n_fraud:,} ({fraud_ratio*100:.3f}%)")
    
    # Generate features using make_classification
    # This creates features that are correlated with the target
    X, y = make_classification(
        n_samples=n_samples,
        n_features=28,  # V1-V28 (PCA components)
        n_informative=10,
        n_redundant=5,
        n_clusters_per_class=2,
        weights=[1 - fraud_ratio, fraud_ratio],
        random_state=random_state,
        class_sep=1.5  # Make classes separable
    )
    
    # Create DataFrame with V1-V28 features
    feature_columns = [f'V{i}' for i in range(1, 29)]
    df = pd.DataFrame(X, columns=feature_columns)
    
    # Add Time feature (seconds elapsed)
    np.random.seed(random_state)
    df['Time'] = np.random.uniform(0, 172792, n_samples)  # ~48 hours
    
    # Add Amount feature (transaction amounts)
    # Legitimate transactions: mostly small amounts
    # Fraudulent transactions: can have larger amounts
    legitimate_amounts = np.random.lognormal(mean=3.5, sigma=1.0, size=n_legitimate)
    fraud_amounts = np.random.lognormal(mean=4.0, sigma=1.2, size=n_fraud)
    
    amounts = np.concatenate([legitimate_amounts, fraud_amounts])
    df['Amount'] = amounts
    
    # Add Class (target variable)
    df['Class'] = y
    
    # Shuffle the dataframe
    df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    
    # Reorder columns to match expected format: Time, V1-V28, Amount, Class
    column_order = ['Time'] + feature_columns + ['Amount', 'Class']
    df = df[column_order]
    
    print(f"\n[OK] Generated synthetic dataset:")
    print(f"  - Shape: {df.shape}")
    print(f"  - Features: {len(column_order) - 1}")
    print(f"  - Legitimate: {sum(df['Class'] == 0):,}")
    print(f"  - Fraudulent: {sum(df['Class'] == 1):,}")
    
    return df


def main():
    """Generate and save synthetic dataset"""
    print("\nGenerating synthetic data...")
    
    # Generate dataset
    df = generate_synthetic_data(n_samples=100000, fraud_ratio=0.00172)
    
    # Save to CSV
    os.makedirs(DATA_DIR, exist_ok=True)
    df.to_csv(DATA_FILE, index=False)
    
    print(f"\n[OK] Saved synthetic dataset to {DATA_FILE}")
    print(f"  File size: {os.path.getsize(DATA_FILE) / (1024*1024):.2f} MB")
    
    print("\n" + "="*60)
    print("[OK] Synthetic dataset generation complete!")
    print("="*60)
    print("\nNote: This is synthetic data for testing purposes.")
    print("For production, use the real Kaggle dataset:")
    print("  https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud")


if __name__ == "__main__":
    main()

