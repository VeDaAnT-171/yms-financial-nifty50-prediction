#!/usr/bin/env python3
"""
Production training pipeline v3:
  Multi-target fusion of:
    1. ExtraTreesClassifier (binary >2% move, 139 features)
    2. SVC(C=0.5, kernel='rbf') with OOF Platt scaling (126 base features)
    3. Direction-specific LogisticRegression (P(up > 2%), P(dn > 2%), 139 features)
    4. ExtraTreesRegressor (max_move_pct) with OOF Platt scaling (139 features)

Strictly uses training data ONLY (data/historical_info, data/train_labels.csv,
user_historical_info.csv). Never accesses evaluator/data/.
"""
import csv
import json
import math
import os
import time
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.metrics import average_precision_score
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

from feature_engineering import (
    load_historical_info,
    load_user_info,
    build_features_for_dates,
)

KIT = os.path.dirname(os.path.abspath(__file__))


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
        'precision': round(prec, 4),
        'recall': round(rec, 4),
        'score': round(score, 4),
        'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn,
        'flagged': tp + fp,
        'pr_auc': round(pr_auc, 4) if pr_auc is not None else None,
    }


def best_threshold(y_true, probs, min_prec=0.705, min_flagged=150):
    best_s, best_t, best_m = 0.0, 0.50, None
    for t in np.arange(0.35, 0.85, 0.005):
        m = score_metrics(y_true, (probs >= t).astype(int), probs)
        if m['precision'] >= min_prec and m['flagged'] >= min_flagged and m['score'] > best_s:
            best_s, best_t, best_m = m['score'], round(float(t), 3), m
    if best_m is None:
        best_m = score_metrics(y_true, (probs >= 0.50).astype(int), probs)
        best_t = 0.50
    return best_t, best_m


def serialize_cls_tree(estimator):
    t = estimator.tree_
    vals = t.value[:, 0, :]
    probs = (vals[:, 1] / np.maximum(vals.sum(axis=1), 1e-12)).tolist()
    return {
        'f': t.feature.tolist(),
        't': [round(float(x), 6) for x in t.threshold.tolist()],
        'l': t.children_left.tolist(),
        'r': t.children_right.tolist(),
        'p': [round(float(x), 6) for x in probs],
    }


def serialize_reg_tree(estimator):
    t = estimator.tree_
    vals = t.value[:, 0, 0].tolist()
    return {
        'f': t.feature.tolist(),
        't': [round(float(x), 6) for x in t.threshold.tolist()],
        'l': t.children_left.tolist(),
        'r': t.children_right.tolist(),
        'p': [round(float(x), 6) for x in vals],
    }


def main():
    t0 = time.time()
    os.makedirs(os.path.join(KIT, 'models'), exist_ok=True)
    os.makedirs(os.path.join(KIT, 'validation'), exist_ok=True)

    info_by_date = load_historical_info(os.path.join(KIT, 'data', 'historical_info'))
    user_info, user_cols = load_user_info(os.path.join(KIT, 'user_historical_info.csv'))
    stock_list = open(os.path.join(KIT, 'data', 'n50_names.txt')).read().split()
    labels_map = {
        (r['date'], r['name']): (
            1 if r['moved'] == 'True' else 0,
            float(r['max_move_pct']),
            1 if float(r['up_move_pct']) > 2.0 else 0,
            1 if float(r['down_move_pct']) > 2.0 else 0,
        )
        for r in csv.DictReader(open(os.path.join(KIT, 'data', 'train_labels.csv'), newline=''))
    }
    unmasked = [d for d in sorted(info_by_date) if any(info_by_date[d][n].get('vix', '') != '' for n in info_by_date[d])]

    X, meta, feat_names, _ = build_features_for_dates(
        info_by_date, user_info, user_cols, target_dates=unmasked, stock_list=stock_list
    )
    y = np.array([labels_map[k][0] for k in meta], dtype=int)
    y_reg = np.array([labels_map[k][1] for k in meta], dtype=float)
    y_up = np.array([labels_map[k][2] for k in meta], dtype=int)
    y_dn = np.array([labels_map[k][3] for k in meta], dtype=int)
    groups = np.array([k[0] for k in meta])

    svc_feat_idx = [i for i, n in enumerate(feat_names) if not n.startswith('p4_')]
    print(f'X={X.shape} (SVC subset={len(svc_feat_idx)}), pos={y.sum()}/{len(y)} ({100*y.mean():.1f}%)')

    # 1. 5-Fold GroupKFold OOF
    gkf = GroupKFold(n_splits=5)
    oof_et = np.zeros(len(y))
    oof_ret_raw = np.zeros(len(y))
    oof_dir = np.zeros(len(y))
    oof_svc_raw = np.zeros(len(y))

    for tr, va in gkf.split(X, y, groups):
        imp = SimpleImputer(strategy='median')
        Xtr_i, Xva_i = imp.fit_transform(X[tr]), imp.transform(X[va])
        sc = StandardScaler()
        Xtr_s, Xva_s = sc.fit_transform(Xtr_i), sc.transform(Xva_i)

        oof_et[va] = ExtraTreesClassifier(
            n_estimators=500, max_depth=9, min_samples_leaf=15, max_features=0.5, random_state=42, n_jobs=-1
        ).fit(Xtr_i, y[tr]).predict_proba(Xva_i)[:, 1]

        oof_ret_raw[va] = ExtraTreesRegressor(
            n_estimators=400, max_depth=9, min_samples_leaf=15, max_features=0.5, random_state=42, n_jobs=-1
        ).fit(Xtr_i, np.clip(y_reg[tr], 0, 10)).predict(Xva_i)

        p_up = LogisticRegression(C=0.005, max_iter=2000, random_state=42).fit(Xtr_s, y_up[tr]).predict_proba(Xva_s)[:, 1]
        p_dn = LogisticRegression(C=0.005, max_iter=2000, random_state=42).fit(Xtr_s, y_dn[tr]).predict_proba(Xva_s)[:, 1]
        oof_dir[va] = 1.0 - (1.0 - p_up) * (1.0 - p_dn)

        oof_svc_raw[va] = SVC(C=0.5, kernel='rbf', random_state=42).fit(Xtr_s[:, svc_feat_idx], y[tr]).decision_function(Xva_s[:, svc_feat_idx])

    # Fit Platt calibration on OOF raw outputs (used at inference) and nested OOF for honest eval
    def calibrate(raw):
        cal_full = LogisticRegression(C=1.0, max_iter=1000).fit(raw.reshape(-1, 1), y)
        nested = np.zeros(len(y))
        for tr, va in gkf.split(X, y, groups):
            c = LogisticRegression(C=1.0, max_iter=1000).fit(raw[tr].reshape(-1, 1), y[tr])
            nested[va] = c.predict_proba(raw[va].reshape(-1, 1))[:, 1]
        return float(cal_full.coef_[0][0]), float(cal_full.intercept_[0]), nested

    svc_pa, svc_pb, oof_svc = calibrate(oof_svc_raw)
    ret_pa, ret_pb, oof_ret = calibrate(oof_ret_raw)

    weights = {'extratrees': 0.35, 'svc_rbf': 0.35, 'dir_lr': 0.15, 'reg_et': 0.15}
    oof_ens = (
        weights['extratrees'] * oof_et
        + weights['svc_rbf'] * oof_svc
        + weights['dir_lr'] * oof_dir
        + weights['reg_et'] * oof_ret
    )

    t_opt, m_oof = best_threshold(y, oof_ens, min_prec=0.705, min_flagged=150)
    print(f'OOF Fusion (min_prec=0.705): t={t_opt:.3f} prec={m_oof["precision"]:.4f} rec={m_oof["recall"]:.4f} score={m_oof["score"]:.4f} PR-AUC={m_oof["pr_auc"]:.4f}')

    # 2. Honest Nested GroupKFold CV (threshold chosen inside each outer fold)
    outer_preds = np.zeros(len(y))
    for fold, (tr, va) in enumerate(gkf.split(X, y, groups)):
        t_in, _ = best_threshold(y[tr], oof_ens[tr], min_prec=0.705, min_flagged=100)
        outer_preds[va] = (oof_ens[va] >= t_in).astype(int)
    m_nested = score_metrics(y, outer_preds.astype(int), oof_ens)
    print(f'Nested CV (frozen inner threshold): prec={m_nested["precision"]:.4f} rec={m_nested["recall"]:.4f} score={m_nested["score"]:.4f}')

    # 3. Chronological Validation & Regime Validation
    split_date = unmasked[int(len(unmasked) * 0.65)]
    tr_c, va_c = groups < split_date, groups >= split_date
    imp_c = SimpleImputer(strategy='median')
    Xtr_ci, Xva_ci = imp_c.fit_transform(X[tr_c]), imp_c.transform(X[va_c])
    sc_c = StandardScaler()
    Xtr_cs, Xva_cs = sc_c.fit_transform(Xtr_ci), sc_c.transform(Xva_ci)

    p_c_et = ExtraTreesClassifier(n_estimators=500, max_depth=9, min_samples_leaf=15, max_features=0.5, random_state=42, n_jobs=-1).fit(Xtr_ci, y[tr_c]).predict_proba(Xva_ci)[:, 1]
    p_c_ret_raw = ExtraTreesRegressor(n_estimators=400, max_depth=9, min_samples_leaf=15, max_features=0.5, random_state=42, n_jobs=-1).fit(Xtr_ci, np.clip(y_reg[tr_c], 0, 10)).predict(Xva_ci)
    p_c_ret = 1.0 / (1.0 + np.exp(-np.clip(ret_pa * p_c_ret_raw + ret_pb, -30, 30)))
    pu_c = LogisticRegression(C=0.005, max_iter=2000, random_state=42).fit(Xtr_cs, y_up[tr_c]).predict_proba(Xva_cs)[:, 1]
    pd_c = LogisticRegression(C=0.005, max_iter=2000, random_state=42).fit(Xtr_cs, y_dn[tr_c]).predict_proba(Xva_cs)[:, 1]
    p_c_dir = 1.0 - (1.0 - pu_c) * (1.0 - pd_c)
    p_c_svc_raw = SVC(C=0.5, kernel='rbf', random_state=42).fit(Xtr_cs[:, svc_feat_idx], y[tr_c]).decision_function(Xva_cs[:, svc_feat_idx])
    p_c_svc = 1.0 / (1.0 + np.exp(-np.clip(svc_pa * p_c_svc_raw + svc_pb, -30, 30)))
    p_chron = weights['extratrees'] * p_c_et + weights['svc_rbf'] * p_c_svc + weights['dir_lr'] * p_c_dir + weights['reg_et'] * p_c_ret
    m_chron = score_metrics(y[va_c], (p_chron >= t_opt).astype(int), p_chron)
    print(f'Chronological (>= {split_date}): prec={m_chron["precision"]:.4f} rec={m_chron["recall"]:.4f} score={m_chron["score"]:.4f}')

    idx_vix = feat_names.index('mkt_vix_mean')
    med_vix = float(np.nanmedian(X[:, idx_vix]))
    m_hi = score_metrics(y[X[:, idx_vix] >= med_vix], (oof_ens[X[:, idx_vix] >= med_vix] >= t_opt).astype(int))
    m_lo = score_metrics(y[X[:, idx_vix] < med_vix], (oof_ens[X[:, idx_vix] < med_vix] >= t_opt).astype(int))
    print(f'High-vol regime: prec={m_hi["precision"]:.4f} rec={m_hi["recall"]:.4f} score={m_hi["score"]:.4f}')
    print(f'Low-vol regime:  prec={m_lo["precision"]:.4f} rec={m_lo["recall"]:.4f} score={m_lo["score"]:.4f}')

    with open(os.path.join(KIT, 'validation', 'validation_results_v3.json'), 'w') as f:
        json.dump({
            'weights': weights, 'threshold': t_opt,
            'oof_metrics': m_oof, 'nested_cv': m_nested,
            'chronological_val': m_chron, 'high_vol': m_hi, 'low_vol': m_lo,
        }, f, indent=2)

    # 4. Retrain final models on all 68 unmasked training dates & export JSON
    print('\nRetraining final models on all 3,400 unmasked rows...')
    imputer = SimpleImputer(strategy='median')
    X_imp = imputer.fit_transform(X)
    scaler = StandardScaler()
    X_sc = scaler.fit_transform(X_imp)

    et_final = ExtraTreesClassifier(n_estimators=500, max_depth=9, min_samples_leaf=15, max_features=0.5, random_state=42, n_jobs=-1).fit(X_imp, y)
    reg_et_final = ExtraTreesRegressor(n_estimators=400, max_depth=9, min_samples_leaf=15, max_features=0.5, random_state=42, n_jobs=-1).fit(X_imp, np.clip(y_reg, 0, 10))
    lr_up_final = LogisticRegression(C=0.005, max_iter=2000, random_state=42).fit(X_sc, y_up)
    lr_dn_final = LogisticRegression(C=0.005, max_iter=2000, random_state=42).fit(X_sc, y_dn)
    svc_final = SVC(C=0.5, kernel='rbf', random_state=42).fit(X_sc[:, svc_feat_idx], y)

    sk_models = {
        'scaler': {
            'mean': [round(float(x), 8) for x in scaler.mean_.tolist()],
            'scale': [round(float(x), 8) for x in scaler.scale_.tolist()],
        },
        'et': [serialize_cls_tree(e) for e in et_final.estimators_],
        'reg_et': {
            'trees': [serialize_reg_tree(e) for e in reg_et_final.estimators_],
            'pa': round(ret_pa, 6),
            'pb': round(ret_pb, 6),
        },
        'dir_lr': {
            'up': {'coef': [round(float(x), 8) for x in lr_up_final.coef_[0].tolist()], 'intercept': round(float(lr_up_final.intercept_[0]), 8)},
            'dn': {'coef': [round(float(x), 8) for x in lr_dn_final.coef_[0].tolist()], 'intercept': round(float(lr_dn_final.intercept_[0]), 8)},
        },
        'svc_rbf': {
            'feat_idx': svc_feat_idx,
            'sv': [[round(float(v), 5) for v in row] for row in svc_final.support_vectors_.tolist()],
            'dc': [round(float(v), 6) for v in svc_final.dual_coef_.ravel().tolist()],
            'ic': round(float(svc_final.intercept_[0]), 6),
            'gamma': round(float(svc_final._gamma), 8),
            'pa': round(svc_pa, 6),
            'pb': round(svc_pb, 6),
        },
    }

    with open(os.path.join(KIT, 'models', 'sklearn_models.json'), 'w') as f:
        json.dump(sk_models, f)

    with open(os.path.join(KIT, 'models', 'ensemble_config.json'), 'w') as f:
        json.dump({
            'feature_names': feat_names,
            'user_cols': user_cols,
            'stock_list': stock_list,
            'medians': [round(float(x), 8) for x in imputer.statistics_.tolist()],
            'weights': weights,
            'platt': None,
        }, f, indent=2)

    with open(os.path.join(KIT, 'models', 'threshold_config.json'), 'w') as f:
        json.dump({'threshold': t_opt}, f, indent=2)

    print(f'Done in {time.time()-t0:.1f}s! Exported v3 models.')


if __name__ == '__main__':
    main()
