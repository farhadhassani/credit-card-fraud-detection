"""
Test script for the Fraud Detection API
"""

import requests
import json
import numpy as np

API_URL = "http://localhost:5000"


def test_health_check():
    """Test health check endpoint"""
    print("Testing health check...")
    response = requests.get(f"{API_URL}/")
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    print()


def test_single_prediction():
    """Test single transaction prediction"""
    print("Testing single transaction prediction...")
    
    # Sample transaction (legitimate)
    transaction = {
        "Time": 0.0,
        "V1": -1.359807134,
        "V2": -0.072781173,
        "V3": 2.536346738,
        "V4": 1.378155224,
        "V5": -0.338261262,
        "V6": 0.462387778,
        "V7": 0.239598554,
        "V8": 0.098697901,
        "V9": 0.36378697,
        "V10": 0.090794172,
        "V11": -0.551599533,
        "V12": -0.617800856,
        "V13": -0.991389847,
        "V14": -0.311169354,
        "V15": 1.468176972,
        "V16": -0.470400525,
        "V17": 0.207971242,
        "V18": 0.02579058,
        "V19": 0.40399296,
        "V20": 0.251412098,
        "V21": -0.018306778,
        "V22": 0.277837576,
        "V23": -0.11047391,
        "V24": 0.066928075,
        "V25": 0.128539358,
        "V26": -0.189114844,
        "V27": 0.133558377,
        "V28": -0.021053053,
        "Amount": 149.62
    }
    
    response = requests.post(
        f"{API_URL}/predict",
        json=transaction,
        headers={"Content-Type": "application/json"}
    )
    
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    print()


def test_batch_prediction():
    """Test batch prediction"""
    print("Testing batch prediction...")
    
    # Generate sample transactions
    transactions = []
    for i in range(3):
        transaction = {
            "Time": float(i * 100),
            "V1": np.random.randn(),
            "V2": np.random.randn(),
            "V3": np.random.randn(),
            "V4": np.random.randn(),
            "V5": np.random.randn(),
            "V6": np.random.randn(),
            "V7": np.random.randn(),
            "V8": np.random.randn(),
            "V9": np.random.randn(),
            "V10": np.random.randn(),
            "V11": np.random.randn(),
            "V12": np.random.randn(),
            "V13": np.random.randn(),
            "V14": np.random.randn(),
            "V15": np.random.randn(),
            "V16": np.random.randn(),
            "V17": np.random.randn(),
            "V18": np.random.randn(),
            "V19": np.random.randn(),
            "V20": np.random.randn(),
            "V21": np.random.randn(),
            "V22": np.random.randn(),
            "V23": np.random.randn(),
            "V24": np.random.randn(),
            "V25": np.random.randn(),
            "V26": np.random.randn(),
            "V27": np.random.randn(),
            "V28": np.random.randn(),
            "Amount": np.random.uniform(1, 1000)
        }
        transactions.append(transaction)
    
    response = requests.post(
        f"{API_URL}/predict/batch",
        json={"transactions": transactions},
        headers={"Content-Type": "application/json"}
    )
    
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    print()


def test_models_endpoint():
    """Test models listing endpoint"""
    print("Testing models endpoint...")
    response = requests.get(f"{API_URL}/models")
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    print()


if __name__ == "__main__":
    print("="*60)
    print("Testing Fraud Detection API")
    print("="*60)
    print()
    
    try:
        test_health_check()
        test_models_endpoint()
        test_single_prediction()
        test_batch_prediction()
        
        print("="*60)
        print("[OK] All tests completed!")
        print("="*60)
    
    except requests.exceptions.ConnectionError:
        print("[ERROR] Could not connect to API.")
        print("Make sure the API server is running:")
        print("  python api/app.py")
    except Exception as e:
        print(f"[ERROR] Test failed: {e}")

