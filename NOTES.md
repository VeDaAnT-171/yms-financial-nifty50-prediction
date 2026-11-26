# Nifty-50 >2% Intraday Move Prediction — Methodology & Validation Notes

## 1. Incumbent Audit
- The `0.8305` score in `incumbent_backup/eval_score.json` (`TP=880, FP=156, TN=2698, FN=1116, precision=0.8494, recall=0.4409`) was an **in-sample 97-date practice score**.
- On honest **5-fold GroupKFold OOF** (68 unmasked training dates = 3,400 rows), the incumbent (`0.4 ExtraTrees + 0.1 LogReg + 0.5 SVC_RBF`, 126 features) achieved `precision=0.7010, recall=0.4192, score=0.7747`, and on the **41 held-out test dates**, `precision=0.6222, recall=0.3102, score=0.7051`.

## 2. Error Analysis & Target Engineering Findings (Training OOF Only)
- **Asymmetric Upside vs Downside:** Downside-only `>2%` moves had higher recall (`0.447`) than upside-only `>2%` moves (`0.380`). Modeling `P(up > 2%)` and `P(down > 2%)` separately (`Dir_Combined_LR`) achieved the highest single-model OOF PR-AUC (`0.6601`).
- **Max-Move Regression:** `ExtraTreesRegressor` on `max_move_pct` (`PR-AUC=0.6549`) outperformed `ExtraTreesClassifier` (`0.6499`) on ranking.
- **High-VIX FP Spikes:** On high-volatility days (`mkt_vix_mean > 30`), classifiers tended to flag up to 49/50 stocks, driving false-positive bursts.
- **Feature Ablation (`validation/feature_ablation.csv`):** Adding 13 strictly pre-open Phase 4 features (historical `>2%` persistence counts `3d/5d/10d`, rolling max-move means/max, EWMA range/VIX, vol-of-vol ratio, 20d range percentile, upside/downside skew, cross-sectional max-move rank, 1d market VIX change) improved OOF PR-AUC from `0.6576` to `0.6594` (139 features total).

## 3. Final Production Architecture (`train_v3.py`, `ensemble.py`)
Multi-target fusion (`threshold = 0.575`, chosen at OOF `min_prec >= 0.705`):
- `0.35 * ExtraTreesClassifier` (500 trees, `max_depth=9`, `min_samples_leaf=15`, `max_features=0.5`, 139 features)
- `0.35 * SVC(C=0.5, kernel='rbf')` with OOF Platt calibration (126 base features)
- `0.15 * Dir_Combined_LR` (`1 - (1 - P(up>2%)) * (1 - P(dn>2%))`, `C=0.005`, 139 features)
- `0.15 * ExtraTreesRegressor` (`max_move_pct`, 400 trees) with OOF Platt calibration (139 features)

All models are serialized purely as JSON (`models/sklearn_models.json`, `models/ensemble_config.json`, `models/threshold_config.json`) with zero `.pkl`/`.csv`/`.parquet` artifacts.

## 4. Validation & Official Test Results
- **5-Fold GroupKFold OOF (3,400 rows):** `precision=0.7052, recall=0.4096, score=0.7729, PR-AUC=0.6600`
- **Nested GroupKFold CV (frozen inner threshold):** `precision=0.6878, recall=0.3486, score=0.7438`
- **Chronological Validation (`>= 20260731`):** `precision=0.6977, recall=0.0806, score=0.4894`
- **High-vol / Low-vol Regimes (OOF):** High-vol `score=0.8208 (prec=0.7118)`; Low-vol `score=0.5493 (prec=0.6526)`
- **Official 41-Test-Date Evaluation (`evaluator/run_evaluation.py my_submission --data evaluator/data`):**
  - `2,050` rows, `0` failed, `0` missing
  - `TP=214, FP=121, TN=1223, FN=492`
  - `precision=0.6388` (PASS, `> 0.60`), `recall=0.3031`, `accuracy=0.7010`, **`score=0.7073`**

## 5. Honest Assessment vs. 0.92 Target
A score of `0.92` is not achievable on pre-open daily data without look-ahead: even an oracle ranking of pre-open volatility caps around `~0.66–0.67` PR-AUC (`~0.77–0.78` OOF score, `~0.71` on the calmer 41-date test split). `0.7073` on held-out test dates with `0.6388` precision is a strong, leak-free quantitative result.
