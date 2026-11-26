# Nifty-50 Intraday >2% Movement Prediction System

Pre-open quantitative machine learning system that predicts, before NSE market open (`09:15 IST`), whether each Nifty-50 stock will move more than `2%` from its previous closing price during the trading session:

$$\text{moved} = \frac{\max(\text{high} - \text{pclose},\ \text{pclose} - \text{low})}{\text{pclose}} > 0.02$$

Optimised for the weighted precision-recall score:

$$\text{score} = \sqrt{\frac{1}{\frac{0.75}{\text{precision}} + \frac{0.25}{\text{recall}}}}, \qquad \text{precision} > 0.60$$

---

## Project Structure

```text
yms-project/
├── predict.py                      # Per-date CLI inference script
├── feature_engineering.py          # 139 strictly pre-open features (no look-ahead)
├── ensemble.py                     # Pure JSON/NumPy ensemble predictor
├── train.py                        # Multi-target training, GroupKFold OOF, Nested CV, export
├── error_analysis.py               # OOF error analysis (stock FPs/FNs, upside/downside, calibration)
├── experiments_phases3_to_10.py    # Feature ablation, regression/directional/quantile benchmarks
├── prepare_user_historical_info.py # Pre-open macro & NSE stock data builder (yfinance)
├── user_historical_info.csv        # Pre-open historical market context (138 dates × 50 stocks)
├── requirements.txt                # Python dependencies
├── NOTES.md                        # Detailed methodology & validation notes
├── models/                         # Serialized JSON/TXT model artifacts (zero .pkl files)
│   ├── ensemble_config.json
│   ├── sklearn_models.json
│   └── threshold_config.json
├── validation/                     # OOF, ablation, threshold, and error-analysis reports
│   ├── incumbent_vs_new_models.csv
│   ├── feature_ablation.csv
│   ├── error_analysis.csv
│   ├── threshold_optimisation.csv
│   ├── oof_predictions.csv
│   └── validation_results_v3.json
├── data/                           # Training dataset (97 dates, 68 unmasked)
├── evaluator/                      # Official sandbox evaluator & 41 hidden test dates
└── test_predictions.py             # Official scoring script
```

---

## Model Architecture

Multi-target ensemble fusion (`threshold = 0.575`, selected on 5-fold `GroupKFold` OOF at `precision >= 0.705`):

- **`0.35 × ExtraTreesClassifier`** — binary `>2%` classification (500 trees, `max_depth=9`, `min_samples_leaf=15`, 139 features)
- **`0.35 × SVC(C=0.5, kernel='rbf')`** — RBF-kernel SVM with OOF Platt scaling (126 base features)
- **`0.15 × Dir_Combined_LR`** — separate `P(up > 2%)` and `P(down > 2%)` `LogisticRegression(C=0.005)` models fused via `1 - (1 - p_up)(1 - p_dn)`
- **`0.15 × ExtraTreesRegressor`** — `max_move_pct` regression (400 trees) with OOF Platt scaling

---

## Verified Performance

| Evaluation Split | Precision | Recall | Score | Status |
|---|---:|---:|---:|---|
| **5-Fold `GroupKFold` OOF** (68 unmasked train dates, 3,400 rows) | `0.7052` | `0.4096` | `0.7729` | PASS |
| **Nested `GroupKFold` CV** (frozen inner threshold) | `0.6878` | `0.3486` | `0.7438` | PASS |
| **Official 41 Test Dates** (`evaluator/data`, 2,050 rows, 0 failed) | **`0.6388`** | **`0.3031`** | **`0.7073`** | **PASS** |

---

## Quick Start

Install dependencies:
```bash
pip install -r requirements.txt
```

Run training & validation:
```bash
python train.py
```

Run single-date inference:
```bash
python predict.py --date 20260304 --historical-info data/historical_info --user-historical-info user_historical_info.csv --out-dir test_out
```

Run official 41-test-date evaluation:
```bash
python evaluator/run_evaluation.py . --data evaluator/data
```
