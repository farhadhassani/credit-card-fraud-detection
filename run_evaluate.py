"""
Main entry point for running model evaluation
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
from src.evaluate import main

if __name__ == "__main__":
    main()

