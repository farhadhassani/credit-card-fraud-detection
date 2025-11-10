"""
Configuration file for Credit Card Fraud Detection System
"""

import os

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

# Data file
DATA_FILE = os.path.join(DATA_DIR, "creditcard.csv")
THRESHOLD_FILE = os.path.join(RESULTS_DIR, "thresholds.json")
FEATURE_METADATA_FILE = os.path.join(MODELS_DIR, "feature_metadata.json")

# Model parameters
TEST_SIZE = 0.2
RANDOM_STATE = 42
CV_FOLDS = 5
CV_EMBARGO = 500  # number of samples removed from the tail of each training fold

# Sampling parameters
USE_SMOTE = False  # replaced by class-weighted training
SMOTE_RATIO = 0.5

# Feature engineering
USE_FEATURE_ENGINEERING = True

# Model hyperparameters
LOGISTIC_REGRESSION_PARAMS = {
    'C': 1.0,
    'max_iter': 1000,
    'random_state': RANDOM_STATE,
    'class_weight': 'balanced',
}

RANDOM_FOREST_PARAMS = {
    'n_estimators': 100,
    'max_depth': 10,
    'min_samples_split': 5,
    'min_samples_leaf': 2,
    'random_state': RANDOM_STATE,
    'n_jobs': -1,
    'class_weight': 'balanced',
}

XGBOOST_PARAMS = {
    'n_estimators': 100,
    'max_depth': 6,
    'learning_rate': 0.1,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'random_state': RANDOM_STATE,
    'eval_metric': 'aucpr',
}

BALANCED_RANDOM_FOREST_PARAMS = {
    'n_estimators': 200,
    'max_depth': None,
    'sampling_strategy': 'auto',
    'replacement': False,
    'random_state': RANDOM_STATE,
    'n_jobs': -1,
}

LIGHTGBM_PARAMS = {
    'objective': 'binary',
    'metric': 'average_precision',
    'is_unbalance': True,
    'num_leaves': 64,
    'learning_rate': 0.05,
    'colsample_bytree': 0.8,
    'subsample': 0.8,
    'subsample_freq': 1,
    'n_estimators': 400,
    'random_state': RANDOM_STATE,
    'verbosity': -1,
}

CATBOOST_PARAMS = {
    'loss_function': 'Logloss',
    'eval_metric': 'PRAUC',
    'depth': 6,
    'learning_rate': 0.05,
    'l2_leaf_reg': 3.0,
    'iterations': 400,
    'random_seed': RANDOM_STATE,
    'verbose': False,
}

# Evaluation metrics
METRICS = ['precision', 'recall', 'f1', 'roc_auc']
PRECISION_AT_K = [50, 100, 200]

# Threshold for fraud prediction (0.5 by default)
FRAUD_THRESHOLD = 0.5
THRESHOLD_STRATEGY = "recall_at_precision_30"
THRESHOLD_MIN_PRECISION = 0.30
THRESHOLD_GRID_POINTS = 200
ALERT_BUDGETS = [50, 100]
AVERAGE_FRAUD_LOSS = 250.0
REVIEW_COST = 6.0

