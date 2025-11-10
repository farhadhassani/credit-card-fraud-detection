"""
Main entry point for running the Flask API
"""

import os
import sys

# Ensure we're in the project root
project_root = os.path.dirname(os.path.abspath(__file__))
os.chdir(project_root)

# Add project root to Python path
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Now import and run
from api.app import app, load_models

if __name__ == "__main__":
    # Load models on startup
    if load_models():
        print("\nStarting Flask server...")
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        print("[ERROR] Failed to load models. Please train models first.")
        print("Run: python run_training.py")
        sys.exit(1)

