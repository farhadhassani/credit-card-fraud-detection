"""
Flask API for Real-time Credit Card Fraud Detection
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import json
import os
import sys
from pathlib import Path
import joblib
import pandas as pd
import numpy as np

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from src.config import (
    FEATURE_METADATA_FILE,
    MODELS_DIR,
    FRAUD_THRESHOLD,
    THRESHOLD_FILE,
    THRESHOLD_STRATEGY,
    USE_FEATURE_ENGINEERING,
)
from src.feature_engineering import add_domain_features, ANOMALY_FEATURE

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Global variables for loaded models and thresholds
models = {}
scaler = None
feature_metadata = {}
iso_model = None
calibrator = None
model_thresholds = {}
ensemble_threshold = FRAUD_THRESHOLD
ensemble_strategy = THRESHOLD_STRATEGY or "config_default"


def load_active_threshold():
    """Load ensemble threshold settings from disk."""
    global ensemble_threshold, ensemble_strategy, model_thresholds
    ensemble_threshold = FRAUD_THRESHOLD
    ensemble_strategy = THRESHOLD_STRATEGY or "config_default"
    model_thresholds = {}

    if not os.path.exists(THRESHOLD_FILE):
        return

    try:
        with open(THRESHOLD_FILE, "r", encoding="utf-8") as fp:
            payload = json.load(fp)
    except (json.JSONDecodeError, OSError) as exc:
        print(f"[WARN] Unable to load threshold configuration ({exc}). Using default threshold.")
        return

    ensemble_payload = payload.get("ensemble", {})
    threshold = payload.get("active_threshold", ensemble_payload.get("active_threshold", FRAUD_THRESHOLD))
    strategy = payload.get("active_strategy") or ensemble_payload.get("active_strategy") or ensemble_strategy

    try:
        ensemble_threshold = float(threshold)
    except (TypeError, ValueError):
        ensemble_threshold = FRAUD_THRESHOLD

    ensemble_strategy = strategy
    print(
        f"[OK] Ensemble threshold set to {ensemble_threshold:.4f} "
        f"(strategy: {ensemble_strategy})"
    )

    models_payload = payload.get("models", {})
    for model_name, model_info in models_payload.items():
        active_strategy = model_info.get("active_strategy") or "default"
        strategy_details = model_info.get(active_strategy, {})
        threshold_value = strategy_details.get("threshold")
        if threshold_value is None:
            continue
        try:
            model_thresholds[model_name] = float(threshold_value)
        except (TypeError, ValueError):
            continue


def load_models():
    """Load all trained models and scaler"""
    global models, scaler, feature_metadata, iso_model, calibrator
    
    print("Loading models...")
    
    if os.path.exists(FEATURE_METADATA_FILE):
        with open(FEATURE_METADATA_FILE, "r", encoding="utf-8") as fp:
            feature_metadata = json.load(fp)
        print(f"[OK] Loaded feature metadata from {FEATURE_METADATA_FILE}")
    else:
        feature_metadata = {}
        print(f"[WARN] Feature metadata file not found at {FEATURE_METADATA_FILE}")

    scaler_path = feature_metadata.get("scaler_path") or os.path.join(MODELS_DIR, "scaler.pkl")
    if not os.path.exists(scaler_path):
        print(f"[ERROR] Scaler not found at {scaler_path}")
        return False
    scaler = joblib.load(scaler_path)
    print(f"[OK] Loaded scaler from {scaler_path}")

    iso_model_path = feature_metadata.get("iso_model_path")
    if iso_model_path and os.path.exists(iso_model_path):
        iso_model = joblib.load(iso_model_path)
        print(f"[OK] Loaded Isolation Forest from {iso_model_path}")
    else:
        iso_model = None
        print("[WARN] Isolation Forest model not available; anomaly score will be zero.")

    calibrator_path = feature_metadata.get("ensemble_calibrator_path")
    if calibrator_path and os.path.exists(calibrator_path):
        calibrator = joblib.load(calibrator_path)
        print(f"[OK] Loaded ensemble calibrator from {calibrator_path}")
    else:
        calibrator = None
        print("[WARN] Ensemble calibrator not available; using raw ensemble probability.")
    
    # Load models
    configured_model_names = feature_metadata.get("model_names")
    model_names = configured_model_names or [
        "logistic_regression",
        "random_forest",
        "balanced_random_forest",
        "xgboost",
    ]
    for model_name in model_names:
        model_path = os.path.join(MODELS_DIR, f"{model_name}.pkl")
        if os.path.exists(model_path):
            models[model_name] = joblib.load(model_path)
            print(f"[OK] Loaded {model_name} from {model_path}")
        else:
            print(f"[WARNING] Model {model_name} not found at {model_path}")
    
    if len(models) == 0:
        print("[ERROR] No models loaded!")
        return False
    
    print(f"[OK] Loaded {len(models)} model(s)")
    load_active_threshold()
    return True


def validate_transaction_data(data):
    """
    Validate incoming transaction data.
    
    Args:
        data: Dictionary containing transaction features
    
    Returns:
        tuple: (is_valid, error_message, features_df)
    """
    # Required features
    required_features = ['Time', 'Amount'] + [f'V{i}' for i in range(1, 29)]
    
    # Check if all required features are present
    missing_features = [f for f in required_features if f not in data]
    if missing_features:
        return False, f"Missing features: {', '.join(missing_features)}", None
    
    # Create DataFrame
    try:
        features_dict = {f: [data[f]] for f in required_features}
        features_df = pd.DataFrame(features_dict)
        
        # Validate data types
        for col in features_df.columns:
            if col == 'Time' or col == 'Amount':
                features_df[col] = pd.to_numeric(features_df[col], errors='coerce')
            else:
                features_df[col] = pd.to_numeric(features_df[col], errors='coerce')
        
        if features_df.isnull().any().any():
            return False, "Invalid data types or missing values", None
        
        return True, None, features_df
    
    except Exception as e:
        return False, f"Error processing data: {str(e)}", None


def prepare_features(features_df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply feature engineering, scaling, and anomaly scoring to incoming data.
    """
    if scaler is None:
        raise RuntimeError("Scaler not loaded. Call load_models() first.")
    if not feature_metadata:
        raise RuntimeError("Feature metadata not loaded. Call load_models() first.")

    transformed = features_df.copy()
    if USE_FEATURE_ENGINEERING:
        amount_bins = feature_metadata.get("amount_bins")
        transformed, _ = add_domain_features(
            transformed,
            amount_bins=np.array(amount_bins) if amount_bins is not None else None,
        )

    base_columns = feature_metadata.get("base_feature_columns") or transformed.columns.tolist()
    transformed = transformed.reindex(columns=base_columns, fill_value=0.0)

    scaled_array = scaler.transform(transformed)
    scaled_df = pd.DataFrame(scaled_array, columns=base_columns, index=transformed.index)

    if iso_model is not None:
        scores = -iso_model.score_samples(scaled_df)
        iso_mean = feature_metadata.get("iso_mean", 0.0)
        iso_std = feature_metadata.get("iso_std", 1.0) or 1.0
        scaled_df[ANOMALY_FEATURE] = (scores - iso_mean) / iso_std
    else:
        scaled_df[ANOMALY_FEATURE] = 0.0

    feature_columns = feature_metadata.get("feature_columns") or list(scaled_df.columns)
    scaled_df = scaled_df.reindex(columns=feature_columns, fill_value=0.0)
    return scaled_df


@app.route('/', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'service': 'Credit Card Fraud Detection API',
        'models_loaded': len(models),
        'models_available': list(models.keys()),
        'ensemble_threshold': ensemble_threshold,
        'threshold_strategy': ensemble_strategy,
        'calibrator_loaded': calibrator is not None,
    }), 200


@app.route('/predict', methods=['POST'])
def predict():
    """
    Predict if a transaction is fraudulent.
    
    Expected JSON format:
    {
        "Time": 0.0,
        "V1": -1.359807,
        "V2": -0.072781,
        ...
        "V28": 0.133558,
        "Amount": 149.62
    }
    """
    try:
        # Get JSON data
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        # Validate data
        is_valid, error_msg, features_df = validate_transaction_data(data)
        if not is_valid:
            return jsonify({'error': error_msg}), 400
        
        # Feature engineering and scaling
        features_prepared = prepare_features(features_df)
        feature_array = features_prepared.values

        # Get predictions from all models
        predictions = {}
        probabilities = {}
        
        for model_name, model in models.items():
            proba = model.predict_proba(feature_array)[0]
            fraud_probability = proba[1]  # Probability of fraud (class 1)
            model_threshold = model_thresholds.get(model_name, FRAUD_THRESHOLD)
            is_fraud = fraud_probability >= model_threshold
            
            predictions[model_name] = {
                'is_fraud': bool(is_fraud),
                'fraud_probability': float(fraud_probability),
                'legitimate_probability': float(proba[0]),
                'threshold': float(model_threshold),
            }
            probabilities[model_name] = float(fraud_probability)
        
        # Ensemble prediction (average probability)
        avg_probability_raw = float(np.mean(list(probabilities.values())))
        if calibrator is not None:
            ensemble_probability = float(calibrator.predict(np.array([avg_probability_raw]))[0])
        else:
            ensemble_probability = avg_probability_raw
        ensemble_prediction = ensemble_probability >= ensemble_threshold
        
        # Response
        response = {
            'transaction_id': data.get('transaction_id', 'unknown'),
            'ensemble_prediction': {
                'is_fraud': bool(ensemble_prediction),
                'fraud_probability': float(ensemble_probability),
                'fraud_probability_raw': float(avg_probability_raw),
                'threshold': ensemble_threshold,
                'threshold_strategy': ensemble_strategy,
                'calibrated': calibrator is not None,
            },
            'individual_models': predictions,
            'recommendation': 'BLOCK' if ensemble_prediction else 'ALLOW'
        }
        
        return jsonify(response), 200
    
    except Exception as e:
        return jsonify({'error': f'Prediction error: {str(e)}'}), 500


@app.route('/predict/batch', methods=['POST'])
def predict_batch():
    """
    Predict fraud for multiple transactions.
    
    Expected JSON format:
    {
        "transactions": [
            {"Time": 0.0, "V1": -1.359807, ...},
            {"Time": 0.0, "V1": -1.359807, ...}
        ]
    }
    """
    try:
        data = request.get_json()
        
        if not data or 'transactions' not in data:
            return jsonify({'error': 'No transactions provided'}), 400
        
        transactions = data['transactions']
        results = []
        
        for i, transaction in enumerate(transactions):
            is_valid, error_msg, features_df = validate_transaction_data(transaction)
            if not is_valid:
                results.append({
                    'index': i,
                    'error': error_msg,
                    'is_fraud': None
                })
                continue
            
            # Scale features
            features_scaled = scaler.transform(features_df)
            features_scaled_df = pd.DataFrame(features_scaled, columns=features_df.columns)
            
            # Get ensemble prediction
            probabilities = []
            for model_name, model in models.items():
                proba = model.predict_proba(features_scaled_df)[0]
                probabilities.append(proba[1])
            
            avg_probability = np.mean(probabilities)
            is_fraud = avg_probability >= ensemble_threshold
            
            results.append({
                'index': i,
                'is_fraud': bool(is_fraud),
                'fraud_probability': float(avg_probability),
                'threshold': ensemble_threshold,
                'threshold_strategy': ensemble_strategy,
                'recommendation': 'BLOCK' if is_fraud else 'ALLOW'
            })
        
        return jsonify({
            'total_transactions': len(transactions),
            'processed': len(results),
            'results': results
        }), 200
    
    except Exception as e:
        return jsonify({'error': f'Batch prediction error: {str(e)}'}), 500


@app.route('/models', methods=['GET'])
def list_models():
    """List available models"""
    return jsonify({
        'models': list(models.keys()),
        'total_models': len(models),
        'scaler_loaded': scaler is not None,
        'ensemble_threshold': ensemble_threshold,
        'threshold_strategy': ensemble_strategy,
    }), 200


if __name__ == '__main__':
    print("="*60)
    print("Credit Card Fraud Detection API")
    print("="*60)
    
    # Load models on startup
    if not load_models():
        print("[ERROR] Failed to load models. Please train models first.")
        print("Run: python src/train.py")
        sys.exit(1)
    
    print(f"\nActive ensemble threshold: {ensemble_threshold:.4f} (strategy: {ensemble_strategy})")

    print("\nStarting Flask server...")
    print("API endpoints:")
    print("  GET  /              - Health check")
    print("  POST /predict       - Predict single transaction")
    print("  POST /predict/batch - Predict multiple transactions")
    print("  GET  /models        - List available models")
    print("\nServer starting on http://localhost:5000")
    print("="*60)
    
    app.run(debug=True, host='0.0.0.0', port=5000)

