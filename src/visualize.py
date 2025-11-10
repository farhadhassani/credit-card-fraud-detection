"""
Data visualization for Credit Card Fraud Detection
"""

import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import precision_recall_curve, roc_curve

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_data, preprocess_data
from src.metrics import summarize_predictions
from src.models import FraudDetectionModels
from src.config import (
    RESULTS_DIR,
    FRAUD_THRESHOLD,
    THRESHOLD_FILE,
    THRESHOLD_STRATEGY,
    USE_SMOTE,
    TEST_SIZE,
    RANDOM_STATE,
)

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)


def load_threshold_configuration():
    """Load ensemble threshold configuration for annotations."""
    threshold = FRAUD_THRESHOLD
    strategy = THRESHOLD_STRATEGY or "default"

    if not os.path.exists(THRESHOLD_FILE):
        return threshold, strategy

    try:
        with open(THRESHOLD_FILE, "r", encoding="utf-8") as fp:
            payload = json.load(fp)
    except (json.JSONDecodeError, OSError):
        return threshold, strategy

    threshold = payload.get("active_threshold", threshold)
    strategy = payload.get("active_strategy", strategy)

    try:
        threshold = float(threshold)
    except (TypeError, ValueError):
        threshold = FRAUD_THRESHOLD

    return threshold, strategy


def plot_precision_recall_chart(
    y_true,
    ensemble_scores,
    default_metrics,
    active_metrics,
    save_path=None,
):
    precision, recall, _ = precision_recall_curve(y_true, ensemble_scores)

    plt.figure(figsize=(10, 6))
    plt.plot(recall, precision, label="Ensemble PR curve", color="royalblue")
    plt.fill_between(recall, precision, alpha=0.1, color="royalblue")

    plt.scatter(
        default_metrics["recall"],
        default_metrics["precision"],
        color="darkorange",
        s=80,
        label=f"Default ({default_metrics['threshold']:.2f})",
        edgecolor="black",
    )

    if active_metrics and active_metrics["threshold"] != default_metrics["threshold"]:
        plt.scatter(
            active_metrics["recall"],
            active_metrics["precision"],
            color="crimson",
            s=80,
            label=f"{active_metrics['threshold_strategy']} ({active_metrics['threshold']:.2f})",
            edgecolor="black",
        )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve (Ensemble)")
    plt.legend()
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"[OK] Saved plot to {save_path}")
    else:
        plt.show()


def plot_roc_chart(
    y_true,
    ensemble_scores,
    default_metrics,
    active_metrics,
    save_path=None,
):
    fpr, tpr, _ = roc_curve(y_true, ensemble_scores)

    plt.figure(figsize=(10, 6))
    plt.plot(fpr, tpr, label="Ensemble ROC curve", color="seagreen")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")

    plt.scatter(
        default_metrics["false_positive_rate"],
        default_metrics["recall"],
        color="darkorange",
        s=80,
        label=f"Default ({default_metrics['threshold']:.2f})",
        edgecolor="black",
    )

    if active_metrics and active_metrics["threshold"] != default_metrics["threshold"]:
        plt.scatter(
            active_metrics["false_positive_rate"],
            active_metrics["recall"],
            color="crimson",
            s=80,
            label=f"{active_metrics['threshold_strategy']} ({active_metrics['threshold']:.2f})",
            edgecolor="black",
        )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate (Recall)")
    plt.title("ROC Curve (Ensemble)")
    plt.legend()
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"[OK] Saved plot to {save_path}")
    else:
        plt.show()


def plot_class_distribution(df, save_path=None):
    """Plot distribution of fraud vs legitimate transactions"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Count plot
    class_counts = df['Class'].value_counts()
    axes[0].bar(['Legitimate', 'Fraudulent'], [class_counts[0], class_counts[1]], 
                color=['green', 'red'], alpha=0.7)
    axes[0].set_title('Transaction Class Distribution', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('Count')
    axes[0].set_ylim(0, max(class_counts) * 1.1)
    
    # Add count labels
    for i, count in enumerate([class_counts[0], class_counts[1]]):
        axes[0].text(i, count, f'{count:,}', ha='center', va='bottom', fontweight='bold')
    
    # Percentage pie chart
    axes[1].pie([class_counts[0], class_counts[1]], 
                labels=['Legitimate', 'Fraudulent'],
                colors=['green', 'red'],
                autopct='%1.3f%%',
                startangle=90)
    axes[1].set_title('Class Distribution (Percentage)', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"[OK] Saved plot to {save_path}")
    else:
        plt.show()


def plot_amount_distribution(df, save_path=None):
    """Plot transaction amount distribution"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Separate by class
    legit_amounts = df[df['Class'] == 0]['Amount']
    fraud_amounts = df[df['Class'] == 1]['Amount']
    
    # Histogram
    axes[0].hist(legit_amounts, bins=50, alpha=0.7, label='Legitimate', color='green', density=True)
    axes[0].hist(fraud_amounts, bins=50, alpha=0.7, label='Fraudulent', color='red', density=True)
    axes[0].set_xlabel('Transaction Amount')
    axes[0].set_ylabel('Density')
    axes[0].set_title('Transaction Amount Distribution', fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].set_xlim(0, min(df['Amount'].quantile(0.99), 1000))  # Limit to 99th percentile
    
    # Box plot
    data_to_plot = [legit_amounts, fraud_amounts]
    bp = axes[1].boxplot(
        data_to_plot,
        tick_labels=['Legitimate', 'Fraudulent'],
        patch_artist=True,
    )
    bp['boxes'][0].set_facecolor('green')
    bp['boxes'][1].set_facecolor('red')
    axes[1].set_ylabel('Transaction Amount')
    axes[1].set_title('Transaction Amount by Class', fontsize=14, fontweight='bold')
    axes[1].set_yscale('log')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"[OK] Saved plot to {save_path}")
    else:
        plt.show()


def plot_time_distribution(df, save_path=None):
    """Plot transaction time distribution"""
    fig, ax = plt.subplots(figsize=(12, 5))
    
    # Convert Time to hours (assuming Time is in seconds)
    hours = df['Time'] / 3600
    
    # Separate by class
    legit_hours = hours[df['Class'] == 0]
    fraud_hours = hours[df['Class'] == 1]
    
    ax.hist(legit_hours, bins=48, alpha=0.7, label='Legitimate', color='green', density=True)
    ax.hist(fraud_hours, bins=48, alpha=0.7, label='Fraudulent', color='red', density=True)
    ax.set_xlabel('Time (hours)')
    ax.set_ylabel('Density')
    ax.set_title('Transaction Time Distribution', fontsize=14, fontweight='bold')
    ax.legend()
    ax.set_xlim(0, 48)  # 48 hours (2 days)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"[OK] Saved plot to {save_path}")
    else:
        plt.show()


def plot_feature_correlation(df, save_path=None):
    """Plot correlation matrix for key features"""
    # Select key features for correlation
    key_features = ['Time', 'Amount'] + [f'V{i}' for i in range(1, 15)] + ['Class']
    
    # Calculate correlation
    corr = df[key_features].corr()
    
    # Plot
    plt.figure(figsize=(14, 12))
    sns.heatmap(corr, annot=False, cmap='coolwarm', center=0, 
                square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
    plt.title('Feature Correlation Matrix', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"[OK] Saved plot to {save_path}")
    else:
        plt.show()


def plot_model_comparison(results_df, save_path=None):
    """Plot comparison of model performance"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    models = results_df['model_name']
    
    # AUC comparison
    axes[0, 0].bar(models, results_df['auc'], color=['blue', 'green', 'orange'], alpha=0.7)
    axes[0, 0].set_ylabel('ROC-AUC Score')
    axes[0, 0].set_title('Model Comparison: ROC-AUC', fontweight='bold')
    axes[0, 0].set_ylim(0.9, 1.0)
    axes[0, 0].tick_params(axis='x', rotation=45)
    
    # Precision comparison
    axes[0, 1].bar(models, results_df['precision'], color=['blue', 'green', 'orange'], alpha=0.7)
    axes[0, 1].set_ylabel('Precision')
    axes[0, 1].set_title('Model Comparison: Precision', fontweight='bold')
    axes[0, 1].tick_params(axis='x', rotation=45)
    
    # Recall comparison
    axes[1, 0].bar(models, results_df['recall'], color=['blue', 'green', 'orange'], alpha=0.7)
    axes[1, 0].set_ylabel('Recall')
    axes[1, 0].set_title('Model Comparison: Recall', fontweight='bold')
    axes[1, 0].tick_params(axis='x', rotation=45)
    
    # F1 comparison
    axes[1, 1].bar(models, results_df['f1'], color=['blue', 'green', 'orange'], alpha=0.7)
    axes[1, 1].set_ylabel('F1-Score')
    axes[1, 1].set_title('Model Comparison: F1-Score', fontweight='bold')
    axes[1, 1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"[OK] Saved plot to {save_path}")
    else:
        plt.show()


def main():
    """Main visualization pipeline"""
    print("="*60)
    print("Credit Card Fraud Detection - Data Visualization")
    print("="*60)
    
    # Load data
    print("\nLoading data...")
    df = load_data()
    
    # Create results directory
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    # Generate visualizations
    print("\nGenerating visualizations...")
    
    plot_class_distribution(df, os.path.join(RESULTS_DIR, "class_distribution.png"))
    plot_amount_distribution(df, os.path.join(RESULTS_DIR, "amount_distribution.png"))
    plot_time_distribution(df, os.path.join(RESULTS_DIR, "time_distribution.png"))
    plot_feature_correlation(df, os.path.join(RESULTS_DIR, "feature_correlation.png"))
    
    # Try to load evaluation results and plot comparison
    results_path = os.path.join(RESULTS_DIR, "evaluation_results.csv")
    if os.path.exists(results_path):
        results_df = pd.read_csv(results_path)
        plot_model_comparison(results_df, os.path.join(RESULTS_DIR, "model_comparison.png"))

    # Ensemble precision-recall and ROC curves with threshold markers
    models = FraudDetectionModels()
    models.load_all_models()

    if models.models:
        _, X_test, _, y_test, _, _ = preprocess_data(
            df,
            use_smote=USE_SMOTE,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
        )

        probabilities = []
        for model in models.models.values():
            probabilities.append(model.predict_proba(X_test)[:, 1])

        if probabilities:
            ensemble_scores = np.column_stack(probabilities).mean(axis=1)
            active_threshold, active_strategy = load_threshold_configuration()

            default_metrics = summarize_predictions(y_test, ensemble_scores, FRAUD_THRESHOLD)
            default_metrics["threshold_strategy"] = "config_default"

            active_metrics = None
            if active_strategy != "default":
                active_metrics = summarize_predictions(y_test, ensemble_scores, active_threshold)
                active_metrics["threshold_strategy"] = active_strategy

            pr_path = os.path.join(RESULTS_DIR, "ensemble_precision_recall.png")
            plot_precision_recall_chart(
                y_test,
                ensemble_scores,
                default_metrics,
                active_metrics,
                pr_path,
            )

            roc_path = os.path.join(RESULTS_DIR, "ensemble_roc.png")
            plot_roc_chart(
                y_test,
                ensemble_scores,
                default_metrics,
                active_metrics,
                roc_path,
            )
        else:
            print("[WARN] Skipping ensemble PR/ROC plots (no model probabilities available).")
    else:
        print("[WARN] No trained models found; skipping ensemble PR/ROC plots.")
    
    print("\n" + "="*60)
    print("[OK] Visualization complete!")
    print(f"All plots saved to {RESULTS_DIR}")
    print("="*60)


if __name__ == "__main__":
    main()

