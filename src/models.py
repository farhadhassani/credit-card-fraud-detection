"""
Machine Learning Models for Credit Card Fraud Detection
"""

import os
import sys
from pathlib import Path

import joblib
import numpy as np
import xgboost as xgb
from imblearn.ensemble import BalancedRandomForestClassifier
from sklearn.base import clone as skl_clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

try:
    import lightgbm as lgb

    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False

try:
    from catboost import CatBoostClassifier

    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    CATBOOST_PARAMS,
    LIGHTGBM_PARAMS,
    LOGISTIC_REGRESSION_PARAMS,
    MODELS_DIR,
    RANDOM_FOREST_PARAMS,
    XGBOOST_PARAMS,
    BALANCED_RANDOM_FOREST_PARAMS,
)


class FraudDetectionModels:
    """Wrapper class for fraud detection models."""

    def __init__(self):
        self.models = {}
        names = [
            "logistic_regression",
            "random_forest",
            "balanced_random_forest",
            "xgboost",
        ]
        if HAS_LIGHTGBM:
            names.append("lightgbm")
        else:
            print("[WARN] lightgbm not installed; skipping LightGBM model.")
        if HAS_CATBOOST:
            names.append("catboost")
        else:
            print("[WARN] catboost not installed; skipping CatBoost model.")
        self.model_names = names

    def create_models(self):
        """Initialise estimators with config defaults."""

        self.models["logistic_regression"] = LogisticRegression(
            **LOGISTIC_REGRESSION_PARAMS
        )
        self.models["random_forest"] = RandomForestClassifier(
            **RANDOM_FOREST_PARAMS
        )
        self.models["balanced_random_forest"] = BalancedRandomForestClassifier(
            **BALANCED_RANDOM_FOREST_PARAMS
        )
        self.models["xgboost"] = xgb.XGBClassifier(**XGBOOST_PARAMS)

        if HAS_LIGHTGBM:
            self.models["lightgbm"] = lgb.LGBMClassifier(**LIGHTGBM_PARAMS)
        if HAS_CATBOOST:
            self.models["catboost"] = CatBoostClassifier(**CATBOOST_PARAMS)

        print("[OK] Initialized models:")
        for name in self.model_names:
            print(f"  - {name}")

    def _apply_class_weights(self, estimator, model_name: str, y_train: np.ndarray):
        positives = np.sum(y_train == 1)
        negatives = len(y_train) - positives
        scale_pos_weight = (negatives / positives) if positives > 0 else 1.0

        if model_name == "xgboost":
            estimator.set_params(scale_pos_weight=scale_pos_weight)
        elif model_name == "lightgbm":
            estimator.set_params(is_unbalance=False, scale_pos_weight=scale_pos_weight)
        elif model_name == "catboost":
            estimator.set_params(scale_pos_weight=scale_pos_weight)

    def clone_with_weights(self, model_name: str, y_train: np.ndarray):
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found.")
        estimator = skl_clone(self.models[model_name])
        self._apply_class_weights(estimator, model_name, y_train)
        return estimator

    def train_model(self, model_name, X_train, y_train):
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found. Available: {self.model_names}")

        print(f"\nTraining {model_name}...")
        estimator = self.models[model_name]
        self._apply_class_weights(estimator, model_name, y_train)
        estimator.fit(X_train, y_train)
        print(f"[OK] {model_name} training complete")

        return estimator

    def train_all(self, X_train, y_train):
        print("\n" + "=" * 60)
        print("Training All Models")
        print("=" * 60)

        for model_name in self.model_names:
            self.train_model(model_name, X_train, y_train)

        print("\n[OK] All models trained successfully!")

    def predict(self, model_name, X):
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found")
        return self.models[model_name].predict(X)

    def predict_proba(self, model_name, X):
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found")
        return self.models[model_name].predict_proba(X)

    def get_model(self, model_name):
        return self.models.get(model_name)

    def save_model(self, model_name, file_path=None):
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found")

        if file_path is None:
            os.makedirs(MODELS_DIR, exist_ok=True)
            file_path = os.path.join(MODELS_DIR, f"{model_name}.pkl")

        joblib.dump(self.models[model_name], file_path)
        print(f"[OK] Saved {model_name} to {file_path}")

    def save_all_models(self):
        print("\nSaving all models...")
        for model_name in self.model_names:
            self.save_model(model_name)
        print("[OK] All models saved!")

    def load_model(self, model_name, file_path=None):
        if file_path is None:
            file_path = os.path.join(MODELS_DIR, f"{model_name}.pkl")

        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Model file not found: {file_path}")

        self.models[model_name] = joblib.load(file_path)
        print(f"[OK] Loaded {model_name} from {file_path}")

    def load_all_models(self):
        print("\nLoading all models...")
        for model_name in self.model_names:
            try:
                self.load_model(model_name)
            except FileNotFoundError:
                print(f"[WARNING] Model {model_name} not found, skipping...")
        print("[OK] Models loaded!")


if __name__ == "__main__":
    print("Testing model creation...")
    models = FraudDetectionModels()
    models.create_models()
    print("\n[OK] Model creation test successful!")

