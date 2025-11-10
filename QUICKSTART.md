# Quick Start Guide

## Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

## Step 2: Download Dataset

1. Go to https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
2. Download `creditcard.csv`
3. Place it in `data/creditcard.csv`

## Step 3: Train Models

```bash
python src/train.py
```

This will:
- Load and preprocess the data
- Apply SMOTE to handle class imbalance
- Train 3 models (Logistic Regression, Random Forest, XGBoost)
- Save models to `models/` directory

**Expected time**: 5-10 minutes

## Step 4: Evaluate Models

```bash
python src/evaluate.py
```

This generates:
- Classification reports
- Confusion matrices
- ROC-AUC scores
- Comparison metrics saved to `results/evaluation_results.csv`

## Step 5: Visualize Data

```bash
python src/visualize.py
```

This creates visualizations:
- Class distribution
- Transaction amount distribution
- Time distribution
- Feature correlations
- Model comparison charts

Saved to `results/` directory.

## Step 6: Run API Server

```bash
python api/app.py
```

The API will start on `http://localhost:5000`

## Step 7: Test API

In another terminal:

```bash
python api/test_api.py
```

Or test manually:

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "Time": 0.0,
    "V1": -1.359807,
    "V2": -0.072781,
    "V3": 2.536347,
    "V4": 1.378155,
    "V5": -0.338261,
    "V6": 0.462388,
    "V7": 0.239599,
    "V8": 0.098698,
    "V9": 0.363787,
    "V10": 0.090794,
    "V11": -0.551600,
    "V12": -0.617801,
    "V13": -0.991390,
    "V14": -0.311169,
    "V15": 1.468177,
    "V16": -0.470401,
    "V17": 0.207971,
    "V18": 0.025791,
    "V19": 0.403993,
    "V20": 0.251412,
    "V21": -0.018307,
    "V22": 0.277838,
    "V23": -0.110474,
    "V24": 0.066928,
    "V25": 0.128539,
    "V26": -0.189115,
    "V27": 0.133558,
    "V28": -0.021053,
    "Amount": 149.62
  }'
```

## Expected Results

After training, you should see:
- **ROC-AUC**: > 0.95 for all models
- **Precision**: > 0.80 (minimize false positives)
- **Recall**: > 0.75 (catch most fraud cases)

The XGBoost model typically performs best.

## Troubleshooting

### Dataset not found
- Make sure `creditcard.csv` is in `data/` directory
- Check file name is exactly `creditcard.csv`

### Import errors
- Make sure you're in the project root directory
- Install all dependencies: `pip install -r requirements.txt`

### API won't start
- Make sure models are trained first: `python src/train.py`
- Check that `models/` directory contains `.pkl` files

### Low performance
- This is normal for imbalanced data
- Try adjusting SMOTE ratio in `src/config.py`
- Experiment with different model hyperparameters

## Next Steps

1. Experiment with different models
2. Try different sampling strategies
3. Feature engineering on Time and Amount
4. Deploy API to production (Heroku, AWS, etc.)
5. Add real-time monitoring and logging

