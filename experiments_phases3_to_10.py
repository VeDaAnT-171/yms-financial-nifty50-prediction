#!/usr/bin/env python3
"""Phases 3-10: Feature Ablation, Target Engineering (Binary/Reg/Dir/Quantile),
Model Benchmarks, Fusion, and Honest Nested GroupKFold CV.
Strictly uses training data ONLY (data/historical_info, data/train_labels.csv, user_historical_info.csv).
"""
import csv
import json
import math
import os
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import average_precision_score
from sklearn.ensemble import (
    ExtraTreesClassifier, ExtraTreesRegressor,
    RandomForestClassifier, HistGradientBoostingClassifier,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
import lightgbm as lgb
import xgboost as xgb

from feature_engineering import (
    num, cross_sectional_ranks, load_historical_info, load_user_info, build_features_for_dates
)


def score_metrics(y_true, y_pred, probs=None):
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    score = math.sqrt(1.0 / (0.75 / prec + 0.25 / rec)) if (prec > 0 and rec > 0) else 0.0
    pr_auc = float(average_precision_score(y_true, probs)) if probs is not None else None
    return {
        'precision': round(prec, 4), 'recall': round(rec, 4), 'score': round(score, 4),
        'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn, 'flagged': tp + fp,
        'pr_auc': round(pr_auc, 4) if pr_auc is not None else None,
    }


def best_thresh(y_true, probs, min_prec=0.68, min_flagged=150):
    best_s, best_t, best_m = 0.0, 0.50, None
    for t in np.arange(0.30, 0.85, 0.005):
        m = score_metrics(y_true, (probs >= t).astype(int), probs)
        if m['precision'] >= min_prec and m['flagged'] >= min_flagged and m['score'] > best_s:
            best_s, best_t, best_m = m['score'], round(float(t), 3), m
    if best_m is None:
        best_m = score_metrics(y_true, (probs >= 0.50).astype(int), probs)
    return best_t, best_m


def build_phase4_extra_features(info_by_date, target_dates, stock_list):
    """Compute Phase 4 features strictly sequentially (no look-ahead):
      Group A (persistence): move_cnt_3d, move_cnt_5d, move_cnt_10d, mm_ma5, mm_ma10, mm_max10
      Group B (EWMA/vol-of-vol): ewma_range_5, ewma_vix_5, vix_vol_ratio, rng_pct_rank_20, up_dn_skew_5d
      Group C (regime/rank): cs_mm_rank, mkt_vix_chg_1d
    """
    all_dates = sorted(info_by_date.keys())
    target_set = set(target_dates)

    hist_mm = {n: [] for n in stock_list}
    hist_rng = {n: [] for n in stock_list}
    hist_vix = {n: [] for n in stock_list}
    hist_skew = {n: [] for n in stock_list}
    ewma_rng = {n: np.nan for n in stock_list}
    ewma_vix = {n: np.nan for n in stock_list}
    prev_mkt_vix = np.nan

    rows_A, rows_B, rows_C = [], [], []
    for d in all_dates:
        day_info = info_by_date[d]
        mm_map = {}
        vix_vals = []
        for n, r in day_info.items():
            pc, hi, lo = num(r.get('pclose')), num(r.get('phi')), num(r.get('plo'))
            v = num(r.get('vix'))
            if not math.isnan(v):
                vix_vals.append(v)
                ewma_vix[n] = v if math.isnan(ewma_vix.get(n, np.nan)) else (0.33 * v + 0.67 * ewma_vix[n])
                hist_vix.setdefault(n, []).append(v)
            if not math.isnan(pc) and not math.isnan(hi) and not math.isnan(lo) and pc > 0:
                rng = (hi - lo) / pc
                up = (hi - pc) / pc
                dn = (pc - lo) / pc
                mm = max(up, dn)
                mm_map[n] = mm
                ewma_rng[n] = rng if math.isnan(ewma_rng.get(n, np.nan)) else (0.33 * rng + 0.67 * ewma_rng[n])
                hist_mm.setdefault(n, []).append(mm)
                hist_rng.setdefault(n, []).append(rng)
                hist_skew.setdefault(n, []).append(up - dn)
            else:
                mm_map[n] = np.nan

        mkt_vix = float(np.mean(vix_vals)) if vix_vals else np.nan
        mkt_vix_chg = (mkt_vix - prev_mkt_vix) if (not math.isnan(mkt_vix) and not math.isnan(prev_mkt_vix)) else np.nan
        if not math.isnan(mkt_vix):
            prev_mkt_vix = mkt_vix

        if d not in target_set:
            continue

        mm_ranks = cross_sectional_ranks(mm_map)
        for n in sorted(day_info.keys()):
            hm = hist_mm.get(n, [])
            hr = hist_rng.get(n, [])
            hv = hist_vix.get(n, [])
            hs = hist_skew.get(n, [])

            cnt3 = sum(1 for x in hm[-3:] if x > 0.02) if hm else np.nan
            cnt5 = sum(1 for x in hm[-5:] if x > 0.02) if hm else np.nan
            cnt10 = sum(1 for x in hm[-10:] if x > 0.02) if hm else np.nan
            mm5 = float(np.mean(hm[-5:])) if hm else np.nan
            mm10 = float(np.mean(hm[-10:])) if hm else np.nan
            mmmax10 = float(np.max(hm[-10:])) if hm else np.nan
            rows_A.append([cnt3, cnt5, cnt10, mm5, mm10, mmmax10])

            v_std10 = float(np.std(hv[-10:])) if len(hv) >= 2 else np.nan
            v_ma10 = float(np.mean(hv[-10:])) if hv else np.nan
            v_vr = (v_std10 / v_ma10) if (not math.isnan(v_std10) and not math.isnan(v_ma10) and v_ma10 > 0) else np.nan
            if len(hr) >= 2:
                cur = hr[-1]
                pct_rk = sum(1 for x in hr[-20:] if x <= cur) / len(hr[-20:])
            else:
                pct_rk = np.nan
            skew5 = float(np.mean(hs[-5:])) if hs else np.nan
            rows_B.append([ewma_rng.get(n, np.nan), ewma_vix.get(n, np.nan), v_vr, pct_rk, skew5])

            rows_C.append([mm_ranks.get(n, np.nan), mkt_vix_chg])

    return (
        np.array(rows_A, dtype=float),
        np.array(rows_B, dtype=float),
        np.array(rows_C, dtype=float),
        ['p4_cnt3', 'p4_cnt5', 'p4_cnt10', 'p4_mm5', 'p4_mm10', 'p4_mmmax10'],
        ['p4_ewma_rng', 'p4_ewma_vix', 'p4_vix_vol_ratio', 'p4_rng_pct_rk20', 'p4_up_dn_skew5'],
        ['p4_cs_mm_rank', 'p4_mkt_vix_chg_1d'],
    )


def run_incumbent_oof(X, y, groups):
    gkf = GroupKFold(n_splits=5)
    oof_et, oof_lr, oof_svc_dec = np.zeros(len(y)), np.zeros(len(y)), np.zeros(len(y))
    for tr, va in gkf.split(X, y, groups):
        imp = SimpleImputer(strategy='median')
        Xtr_i, Xva_i = imp.fit_transform(X[tr]), imp.transform(X[va])
        sc = StandardScaler()
        Xtr_s, Xva_s = sc.fit_transform(Xtr_i), sc.transform(Xva_i)
        oof_et[va] = ExtraTreesClassifier(n_estimators=500, max_depth=9, min_samples_leaf=15, max_features=0.5, random_state=42, n_jobs=-1).fit(Xtr_i, y[tr]).predict_proba(Xva_i)[:, 1]
        oof_lr[va] = LogisticRegression(C=0.005, max_iter=2000, random_state=42).fit(Xtr_s, y[tr]).predict_proba(Xva_s)[:, 1]
        oof_svc_dec[va] = SVC(C=0.5, kernel='rbf', random_state=42).fit(Xtr_s, y[tr]).decision_function(Xva_s)
    cal = LogisticRegression(C=1.0, max_iter=1000).fit(oof_svc_dec.reshape(-1, 1), y)
    oof_svc = 1.0 / (1.0 + np.exp(-np.clip(cal.coef_[0][0] * oof_svc_dec + cal.intercept_[0], -30, 30)))
    return 0.4 * oof_et + 0.1 * oof_lr + 0.5 * oof_svc


def main():
    t0 = time.time()
    os.makedirs('validation', exist_ok=True)
    info_by_date = load_historical_info('data/historical_info')
    user_info, user_cols = load_user_info('user_historical_info.csv')
    labels_map = {
        (r['date'], r['name']): (
            1 if r['moved'] == 'True' else 0,
            float(r['max_move_pct']),
            1 if float(r['up_move_pct']) > 2.0 else 0,
            1 if float(r['down_move_pct']) > 2.0 else 0,
        )
        for r in csv.DictReader(open('data/train_labels.csv', newline=''))
    }
    stock_list = open('data/n50_names.txt').read().split()
    unmasked = [d for d in sorted(info_by_date) if any(info_by_date[d][n].get('vix', '') != '' for n in info_by_date[d])]

    X_base, meta, base_names, _ = build_features_for_dates(
        info_by_date, user_info, user_cols, target_dates=unmasked, stock_list=stock_list
    )
    y = np.array([labels_map[k][0] for k in meta], dtype=int)
    y_reg = np.array([labels_map[k][1] for k in meta], dtype=float)
    y_up = np.array([labels_map[k][2] for k in meta], dtype=int)
    y_dn = np.array([labels_map[k][3] for k in meta], dtype=int)
    groups = np.array([k[0] for k in meta])

    XA, XB, XC, nA, nB, nC = build_phase4_extra_features(info_by_date, unmasked, stock_list)

    # =========================================================================
    # PHASE 10: Feature Ablation using Incumbent Architecture
    # =========================================================================
    print('=== Phase 4/10: Feature Ablation (5-Fold GroupKFold OOF) ===')
    ablation_sets = [
        ('1_orig_126', X_base),
        ('2_orig_plus_persistence', np.hstack([X_base, XA])),
        ('3_orig_plus_ewma_volofvol', np.hstack([X_base, XB])),
        ('4_orig_plus_regime_rank', np.hstack([X_base, XC])),
        ('5_full_engineered', np.hstack([X_base, XA, XB, XC])),
    ]
    ab_rows = []
    best_ab_X, best_ab_prauc, best_ab_name = X_base, 0.0, '1_orig_126'
    for label, Xmat in ablation_sets:
        p = run_incumbent_oof(Xmat, y, groups)
        t_opt, m = best_thresh(y, p, min_prec=0.70, min_flagged=150)
        m['threshold'] = t_opt
        m['set'] = label
        m['n_feats'] = Xmat.shape[1]
        ab_rows.append(m)
        print(f'  {label:28s} ({Xmat.shape[1]:3d} feats) | PR-AUC={m["pr_auc"]:.4f} | t={t_opt:.3f} prec={m["precision"]:.4f} rec={m["recall"]:.4f} score={m["score"]:.4f}')
        if m['pr_auc'] > best_ab_prauc:
            best_ab_prauc, best_ab_X, best_ab_name = m['pr_auc'], Xmat, label
    pd.DataFrame(ab_rows).to_csv('validation/feature_ablation.csv', index=False)
    print(f'Selected best feature set: {best_ab_name} (PR-AUC={best_ab_prauc:.4f})')

    # =========================================================================
    # PHASE 3 & 5: Target Engineering (Binary, Regression, Directional, Quantile)
    # =========================================================================
    print('\n=== Phase 3 & 5: Target Engineering & Model Benchmarks (OOF) ===')
    gkf = GroupKFold(n_splits=5)
    oofs = {}
    for k in [
        'Incumbent_ET_LR_SVC', 'Improved_LGB_Cls', 'Improved_XGB_Cls',
        'ExtraTrees_Cls', 'MLP_Cls', 'LogReg_Cls', 'SVC_RBF_Cls',
        'Reg_LGB_Huber', 'Reg_ET', 'Reg_Ridge',
        'Dir_Combined_LGB', 'Dir_Combined_LR',
        'Quantile_LGB_80',
    ]:
        oofs[k] = np.zeros(len(y))

    for tr, va in gkf.split(best_ab_X, y, groups):
        Xtr, Xva = best_ab_X[tr], best_ab_X[va]
        imp = SimpleImputer(strategy='median')
        Xtr_i, Xva_i = imp.fit_transform(Xtr), imp.transform(Xva)
        sc = StandardScaler()
        Xtr_s, Xva_s = sc.fit_transform(Xtr_i), sc.transform(Xva_i)

        # Binary classifiers
        oofs['ExtraTrees_Cls'][va] = ExtraTreesClassifier(n_estimators=500, max_depth=9, min_samples_leaf=15, max_features=0.5, random_state=42, n_jobs=-1).fit(Xtr_i, y[tr]).predict_proba(Xva_i)[:, 1]
        oofs['LogReg_Cls'][va] = LogisticRegression(C=0.005, max_iter=2000, random_state=42).fit(Xtr_s, y[tr]).predict_proba(Xva_s)[:, 1]
        oofs['MLP_Cls'][va] = MLPClassifier(hidden_layer_sizes=(64, 32), alpha=4.0, max_iter=500, early_stopping=True, random_state=42).fit(Xtr_s, y[tr]).predict_proba(Xva_s)[:, 1]
        oofs['SVC_RBF_Cls'][va] = SVC(C=0.5, kernel='rbf', random_state=42).fit(Xtr_s, y[tr]).decision_function(Xva_s)
        oofs['Improved_LGB_Cls'][va] = lgb.LGBMClassifier(n_estimators=250, max_depth=3, num_leaves=8, learning_rate=0.025, min_child_samples=45, subsample=0.75, subsample_freq=1, colsample_bytree=0.6, reg_alpha=2.0, reg_lambda=8.0, random_state=42, verbose=-1).fit(Xtr, y[tr]).predict_proba(Xva)[:, 1]
        oofs['Improved_XGB_Cls'][va] = xgb.XGBClassifier(n_estimators=250, max_depth=3, learning_rate=0.025, tree_method='hist', min_child_weight=35, subsample=0.75, colsample_bytree=0.6, reg_alpha=2.0, reg_lambda=8.0, eval_metric='logloss', random_state=42, n_jobs=-1, verbosity=0).fit(Xtr, y[tr]).predict_proba(Xva)[:, 1]

        # Model B: Max movement regression (max_move_pct)
        oofs['Reg_LGB_Huber'][va] = lgb.LGBMRegressor(objective='huber', alpha=1.5, n_estimators=250, max_depth=3, num_leaves=8, learning_rate=0.025, min_child_samples=45, subsample=0.75, colsample_bytree=0.6, reg_alpha=2.0, reg_lambda=8.0, random_state=42, verbose=-1).fit(Xtr, np.clip(y_reg[tr], 0, 10)).predict(Xva)
        oofs['Reg_ET'][va] = ExtraTreesRegressor(n_estimators=400, max_depth=9, min_samples_leaf=15, max_features=0.5, random_state=42, n_jobs=-1).fit(Xtr_i, np.clip(y_reg[tr], 0, 10)).predict(Xva_i)
        oofs['Reg_Ridge'][va] = Ridge(alpha=500.0).fit(Xtr_s, np.clip(y_reg[tr], 0, 10)).predict(Xva_s)

        # Model C: Direction-specific (up > 2%, down > 2%)
        p_up_lgb = lgb.LGBMClassifier(n_estimators=200, max_depth=3, num_leaves=8, learning_rate=0.025, min_child_samples=45, subsample=0.75, colsample_bytree=0.6, reg_alpha=2.0, reg_lambda=8.0, random_state=42, verbose=-1).fit(Xtr, y_up[tr]).predict_proba(Xva)[:, 1]
        p_dn_lgb = lgb.LGBMClassifier(n_estimators=200, max_depth=3, num_leaves=8, learning_rate=0.025, min_child_samples=45, subsample=0.75, colsample_bytree=0.6, reg_alpha=2.0, reg_lambda=8.0, random_state=42, verbose=-1).fit(Xtr, y_dn[tr]).predict_proba(Xva)[:, 1]
        oofs['Dir_Combined_LGB'][va] = 1.0 - (1.0 - p_up_lgb) * (1.0 - p_dn_lgb)

        p_up_lr = LogisticRegression(C=0.005, max_iter=2000, random_state=42).fit(Xtr_s, y_up[tr]).predict_proba(Xva_s)[:, 1]
        p_dn_lr = LogisticRegression(C=0.005, max_iter=2000, random_state=42).fit(Xtr_s, y_dn[tr]).predict_proba(Xva_s)[:, 1]
        oofs['Dir_Combined_LR'][va] = 1.0 - (1.0 - p_up_lr) * (1.0 - p_dn_lr)

        # Model D: Quantile Regression (0.80 quantile of max_move_pct)
        oofs['Quantile_LGB_80'][va] = lgb.LGBMRegressor(objective='quantile', alpha=0.80, n_estimators=200, max_depth=3, num_leaves=8, learning_rate=0.03, min_child_samples=45, subsample=0.75, colsample_bytree=0.6, reg_alpha=2.0, reg_lambda=8.0, random_state=42, verbose=-1).fit(Xtr, np.clip(y_reg[tr], 0, 10)).predict(Xva)

    # Calibrate SVC_RBF decision_function & regression outputs to [0,1] via honest nested OOF Platt
    def nested_platt(raw_scores):
        out = np.zeros(len(y))
        for tr, va in gkf.split(best_ab_X, y, groups):
            c = LogisticRegression(C=1.0, max_iter=1000).fit(raw_scores[tr].reshape(-1, 1), y[tr])
            out[va] = c.predict_proba(raw_scores[va].reshape(-1, 1))[:, 1]
        return out

    oofs['SVC_RBF_Cls'] = nested_platt(oofs['SVC_RBF_Cls'])
    oofs['Reg_LGB_Huber'] = nested_platt(oofs['Reg_LGB_Huber'])
    oofs['Reg_ET'] = nested_platt(oofs['Reg_ET'])
    oofs['Reg_Ridge'] = nested_platt(oofs['Reg_Ridge'])
    oofs['Quantile_LGB_80'] = nested_platt(oofs['Quantile_LGB_80'])
    oofs['Incumbent_ET_LR_SVC'] = run_incumbent_oof(X_base, y, groups)

    # Phase 6: Fusion candidates
    oofs['Fusion_Cls_Plus_Reg'] = 0.35 * oofs['ExtraTrees_Cls'] + 0.40 * oofs['SVC_RBF_Cls'] + 0.10 * oofs['LogReg_Cls'] + 0.15 * oofs['Reg_ET']
    oofs['Fusion_Cls_Plus_Dir'] = 0.35 * oofs['ExtraTrees_Cls'] + 0.40 * oofs['SVC_RBF_Cls'] + 0.10 * oofs['LogReg_Cls'] + 0.15 * oofs['Dir_Combined_LR']
    oofs['Fusion_All_Diverse'] = 0.30 * oofs['ExtraTrees_Cls'] + 0.35 * oofs['SVC_RBF_Cls'] + 0.10 * oofs['LogReg_Cls'] + 0.10 * oofs['MLP_Cls'] + 0.10 * oofs['Reg_ET'] + 0.05 * oofs['Dir_Combined_LR']

    comp_rows = []
    for name, p in oofs.items():
        t_opt, m = best_thresh(y, p, min_prec=0.70, min_flagged=150)
        m['model'] = name
        m['threshold'] = t_opt
        comp_rows.append(m)
        print(f'  {name:24s} | PR-AUC={m["pr_auc"]:.4f} | t={t_opt:.3f} prec={m["precision"]:.4f} rec={m["recall"]:.4f} score={m["score"]:.4f}')
    pd.DataFrame(comp_rows).to_csv('validation/incumbent_vs_new_models.csv', index=False)

    # =========================================================================
    # PHASE 7 & 9: Honest Nested GroupKFold CV (outer 5 folds)
    # =========================================================================
    print('\n=== Phase 7/9: Nested GroupKFold CV (Outer 5 Folds) ===')
    base_keys = ['ExtraTrees_Cls', 'SVC_RBF_Cls', 'LogReg_Cls', 'MLP_Cls', 'Reg_ET', 'Dir_Combined_LR', 'Improved_LGB_Cls']
    S = np.column_stack([oofs[k] for k in base_keys])
    outer_preds = np.zeros(len(y))
    outer_probs = np.zeros(len(y))
    for fold, (tr, va) in enumerate(gkf.split(S, y, groups)):
        # Inner OOF fit of regularized LR stacker + threshold selection on tr ONLY
        st = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=1000, random_state=42))
        st.fit(S[tr], y[tr])
        p_tr = st.predict_proba(S[tr])[:, 1]
        t_inner, _ = best_thresh(y[tr], p_tr, min_prec=0.70, min_flagged=100)
        p_va = st.predict_proba(S[va])[:, 1]
        outer_probs[va] = p_va
        outer_preds[va] = (p_va >= t_inner).astype(int)
        fm = score_metrics(y[va], outer_preds[va], p_va)
        print(f'  Outer fold {fold}: t_inner={t_inner:.3f} -> prec={fm["precision"]:.4f} rec={fm["recall"]:.4f} score={fm["score"]:.4f}')
    nested_m = score_metrics(y, outer_preds.astype(int), outer_probs)
    print(f'  NESTED CV OVERALL: prec={nested_m["precision"]:.4f} rec={nested_m["recall"]:.4f} score={nested_m["score"]:.4f} PR-AUC={nested_m["pr_auc"]:.4f}')

    # Save OOF predictions & threshold sweep
    oof_df = pd.DataFrame({'date': [k[0] for k in meta], 'name': [k[1] for k in meta], 'y': y, 'incumbent_prob': oofs['Incumbent_ET_LR_SVC'], 'fusion_all_prob': oofs['Fusion_All_Diverse'], 'nested_stack_prob': outer_probs})
    oof_df.to_csv('validation/oof_predictions.csv', index=False)

    t_rows = []
    for t in np.arange(0.45, 0.76, 0.01):
        m = score_metrics(y, (oofs['Fusion_All_Diverse'] >= t).astype(int), oofs['Fusion_All_Diverse'])
        m['threshold'] = round(float(t), 2)
        t_rows.append(m)
    pd.DataFrame(t_rows).to_csv('validation/threshold_optimisation.csv', index=False)

    print(f'\nCompleted Phases 3-10 in {time.time()-t0:.1f}s.')


if __name__ == '__main__':
    main()
