![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

# Credit Card Fraud Detection

Production-ready fraud analytics pipeline with business-aware decisioning, time-aware evaluation, and a turnkey reporting notebook.

## ✨ Project Snapshot
- **Data-driven thresholds:** calibrated ensemble scores optimise expected value using illustrative fraud/review costs.
- **Time-aware validation:** embargoed time-series CV prevents temporal leakage; top-K precision/capture tracked.
- **Full stack:** training + evaluation + visualisation scripts, Flask scoring API, and an analysis notebook with freshly executed outputs.

## 📊 Latest Tuned Threshold
<!-- LATEST_THRESHOLD_START -->
- **Model:** ensemble_mean[recall_at_precision_30]
- **Strategy:** recall_at_precision_30
- **Threshold:** 0.0149
- **Precision / Recall / FPR:** 5.3% / 20.3% / 2.36%
- **Alerts:** 494 (2.5% of evaluated traffic)
- **Precision@100 / Capture@100:** 18.0% / 14.1%
- **Updated:** 2025-11-10T22:58:49Z
<!-- LATEST_THRESHOLD_END -->

## 📈 Hold-out Results (20 000 transactions)

| Model & Strategy | Threshold | Precision | Recall | FPR | Precision@100 | Capture@100 |
|------------------|-----------|-----------|--------|-----|---------------|-------------|
| Ensemble (default) | 0.5000 | 1.0000 | 0.1094 | 0.0000 | 0.1700 | 0.1328 |
| Ensemble (`recall_at_precision_30`) | 0.0149 | 0.0554 | 0.2031 | 0.0223 | 0.1700 | 0.1328 |
| Balanced Random Forest (default) | 0.5000 | 0.0090 | 0.5625 | 0.3991 | 0.2000 | 0.1562 |
| XGBoost (default) | 0.5000 | 0.3721 | 0.1250 | 0.0014 | 0.1800 | 0.1406 |

Cross-validation (time-aware, 5 folds) reports ROC-AUC ≈ 0.61 ± 0.03 with Precision@100 ≈ 0.17 across models.

## 🎯 Problem Understanding
- **Streaming fraud risk:** The dataset is chronologically ordered; we treat it as a stream and evaluate models only on future transactions to avoid temporal leakage.
- **Extreme imbalance:** Genuine transactions dominate (≈ 0.6 % fraud rate), so we prioritise Precision@K and Expected Value instead of accuracy.
- **Operational costs:** Every alert consumes review capacity; false negatives incur fraud losses. Thresholds are tuned against explicit business costs and alert budgets.
- **Behavioural drift:** Fraud patterns shift over time. We calibrate probabilities, monitor drift-prone metrics (Precision@K/alert rate) and ship metadata that downstream services can audit.

## 🆚 Baseline vs Enhanced Pipeline (Hold-out)

| Approach | Alerts | Precision | Recall | FPR | Precision@100 | Capture@100 | Expected Value (USD) |
|----------|--------|-----------|--------|-----|---------------|-------------|----------------------|
| Logistic Regression (baseline) | 2 429 | 0.0095 | 0.1797 | 0.1211 | 0.0300 | 0.0234 | -34 936 |
| Balanced Random Forest (`recall_at_precision_30`) | 58 | 0.3276 | 0.1484 | 0.0020 | 0.1900 | 0.1484 | -22 734 |
| Ensemble (`alert_budget_50`) | 40 | 0.4000 | 0.1250 | 0.0012 | 0.1700 | 0.1328 | -24 144 |

**What this shows**
- The baseline logistic model floods operations with alerts (12 % of transactions) while delivering only 3 % precision at the top-100 cases.
- Cost-aware tree ensembles cut alerts by **>98 %** yet maintain materially higher capture at the same alert budgets, demonstrating the value of the engineered features and decision layer.
- Expected value remains negative under the illustrative cost model, but the gap narrows dramatically; once calibrated with real business costs the enhanced pipeline provides headroom to become profit-positive.

## 🧭 Repository Overview

```
credit-card-fraud-detection/
├── api/                     # Flask REST API for online scoring
├── data/                    # creditcard.csv (downloaded automatically)
├── notebooks/               # fraud_detection_analysis.ipynb (executed)
├── results/                 # Metrics, plots, thresholds JSON/CSV
├── src/
│   ├── data_loader.py       # IO, feature engineering hook, SMOTE pipeline
│   ├── feature_engineering.py
│   ├── models.py            # Model registry & persistence
│   ├── train.py             # Training + threshold optimisation
│   ├── evaluate.py          # Extended evaluation report
│   └── visualize.py         # Reproducible plots
├── Makefile                 # Convenience targets (install/train/evaluate/...)
├── requirements.txt
├── CONTRIBUTING.md
├── LICENSE
└── README.md
```

## 🚀 Quick Start

```bash
git clone https://github.com/farhadhassani/credit-card-fraud-detection.git
cd credit-card-fraud-detection
make install
make train
make evaluate
make visualize
make notebook
```

The dataset is automatically fetched via [kagglehub](https://github.com/Kaggle/kagglehub) if `data/creditcard.csv` is missing.

## 🛠️ Training & Evaluation Pipeline

1. **Feature engineering:** temporal cycles, global time deltas/velocity counts, amount transforms, and interaction terms with high-signal PCA components. An IsolationForest score adds unsupervised anomaly signal.
2. **Time-aware CV:** embargoed `TimeSeriesSplit` without cross-fold leakage, logging PR-AUC and top-K metrics.
3. **Model zoo:** Logistic Regression, Random Forest, Balanced Random Forest, XGBoost, LightGBM, and CatBoost.
4. **Threshold search:** ensemble and individual models optimise expected value subject to precision constraints.
5. **Reporting:** hold-out metrics + top-K analytics saved to `results/holdout_metrics.csv`.

### Business Value Lens

`results/thresholds.json` captures the selected thresholds and their economics (expected value vs. alert rate) for easy deployment into scorecards or the provided API.

## 📓 Analysis Notebook

- `notebooks/fraud_detection_analysis.ipynb` summarises business context, data insights, model performance, and expected-value curves.
- The notebook is auto-executed via `make notebook`, ensuring plots/tables sync with the latest pipeline run.

## 🌐 API Quick Demo

```bash
python api/app.py

curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d @sample_transaction.json
```

The API loads the current thresholds and returns both individual-model and ensemble decisions.

## 🧪 Monitoring & Roadmap

- Add automated PSI/Brier/alert volume monitoring for production drift.
- Expand expected-value decisioning with segment-specific costs and alert budgets.
- Extend feature store with behavioural (sequence) and network intelligence.

## 🤝 Contributing

See [CONTRIBUTING.md](./CONTRIBUTING.md) for setup, coding standards, and pull-request expectations.

## 📄 License

MIT © 2025 [Farhad Hassani](mailto:farhadh202@gmail.com)

## 🙏 Acknowledgements

- Original dataset: [Kaggle - Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- SMOTE implementation powered by [imbalanced-learn](https://imbalanced-learn.org/)

For questions or collaboration opportunities, reach out at **farhadh202@gmail.com**.

