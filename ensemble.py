#!/usr/bin/env python3
"""Load serialized JSON/TXT model artifacts from models/ and produce ensemble probabilities."""
import json
import os
import numpy as np


def _predict_forest(trees, X):
    n = X.shape[0]
    total = np.zeros(n, dtype=float)
    for tr in trees:
        f, t, l, r, p = tr['f'], tr['t'], tr['l'], tr['r'], tr['p']
        for i in range(n):
            node = 0
            row = X[i]
            while l[node] != -1:
                node = l[node] if row[f[node]] <= t[node] else r[node]
            total[i] += p[node]
    return total / len(trees)


def _predict_lr(lr_params, X_sc):
    coef = np.array(lr_params['coef'], dtype=float)
    intercept = float(lr_params['intercept'])
    logits = np.clip(X_sc @ coef + intercept, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-logits))


def _predict_svc(svc_params, X_sc):
    idx = svc_params.get('feat_idx')
    X_in = X_sc[:, idx] if idx is not None else X_sc
    sv = np.array(svc_params['sv'], dtype=float)
    dc = np.array(svc_params['dc'], dtype=float)
    ic = float(svc_params['ic'])
    gamma = float(svc_params['gamma'])
    pa = float(svc_params['pa'])
    pb = float(svc_params['pb'])
    dist2 = np.sum(X_in ** 2, axis=1, keepdims=True) + np.sum(sv ** 2, axis=1) - 2.0 * (X_in @ sv.T)
    dec = np.exp(-gamma * np.maximum(dist2, 0.0)) @ dc + ic
    z = np.clip(pa * dec + pb, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def _predict_reg_et(reg_params, X_imp):
    raw = _predict_forest(reg_params['trees'], X_imp)
    pa = float(reg_params['pa'])
    pb = float(reg_params['pb'])
    z = np.clip(pa * raw + pb, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def _predict_mlp(mlp_params, X_sc):
    h = X_sc
    coefs = mlp_params['coefs']
    intercepts = mlp_params['intercepts']
    for i in range(len(coefs) - 1):
        W = np.array(coefs[i], dtype=float)
        b = np.array(intercepts[i], dtype=float)
        h = np.maximum(0.0, h @ W + b)
    W_out = np.array(coefs[-1], dtype=float)
    b_out = np.array(intercepts[-1], dtype=float)
    logits = np.clip((h @ W_out + b_out).ravel(), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-logits))


def _apply_platt(probs, platt_params):
    if not platt_params:
        return probs
    a = float(platt_params['a'])
    b = float(platt_params['b'])
    eps = 1e-6
    p_clip = np.clip(probs, eps, 1.0 - eps)
    logits = np.log(p_clip / (1.0 - p_clip))
    z = np.clip(a * logits + b, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


class EnsemblePredictor:
    def __init__(self, models_dir):
        self.models_dir = models_dir
        with open(os.path.join(models_dir, 'ensemble_config.json')) as f:
            self.cfg = json.load(f)
        with open(os.path.join(models_dir, 'threshold_config.json')) as f:
            self.thresh_cfg = json.load(f)

        self.feature_names = self.cfg['feature_names']
        self.user_cols = self.cfg['user_cols']
        self.stock_list = self.cfg['stock_list']
        self.weights = self.cfg['weights']
        self.medians = np.array(self.cfg['medians'], dtype=float)
        self.threshold = float(self.thresh_cfg['threshold'])
        self.platt = self.cfg.get('platt')

        self.sk_models = None
        sk_path = os.path.join(models_dir, 'sklearn_models.json')
        if os.path.exists(sk_path):
            with open(sk_path) as f:
                self.sk_models = json.load(f)

        self.cb_model = None
        cb_path = os.path.join(models_dir, 'catboost_model.json')
        if self.weights.get('catboost', 0) > 0 and os.path.exists(cb_path):
            from catboost import CatBoostClassifier
            self.cb_model = CatBoostClassifier()
            self.cb_model.load_model(cb_path, format='json')

        self.lgb_booster = None
        lgb_path = os.path.join(models_dir, 'lightgbm_model.txt')
        if self.weights.get('lightgbm', 0) > 0 and os.path.exists(lgb_path):
            import lightgbm as lgb
            self.lgb_booster = lgb.Booster(model_file=lgb_path)

        self.xgb_booster = None
        xgb_path = os.path.join(models_dir, 'xgboost_model.json')
        if self.weights.get('xgboost', 0) > 0 and os.path.exists(xgb_path):
            import xgboost as xgb
            self.xgb_booster = xgb.Booster()
            self.xgb_booster.load_model(xgb_path)

        self.histgbt_model = None
        # HistGradientBoosting not easily serializable to JSON — skip at inference time

    def predict_proba(self, X, stock_names):
        X_imp = np.where(np.isnan(X), self.medians[None, :], X)
        probs = np.zeros(X.shape[0], dtype=float)

        if self.weights.get('catboost', 0) > 0 and self.cb_model is not None:
            import pandas as pd
            df_cb = pd.DataFrame(X_imp, columns=self.feature_names)
            df_cb['stock_name'] = stock_names
            p_cb = self.cb_model.predict_proba(df_cb)[:, 1]
            probs += self.weights['catboost'] * p_cb

        if self.weights.get('lightgbm', 0) > 0 and self.lgb_booster is not None:
            p_lgb = self.lgb_booster.predict(X)
            probs += self.weights['lightgbm'] * p_lgb

        if self.weights.get('xgboost', 0) > 0 and self.xgb_booster is not None:
            import xgboost as xgb
            dmat = xgb.DMatrix(X, feature_names=self.feature_names)
            p_xgb = self.xgb_booster.predict(dmat)
            probs += self.weights['xgboost'] * p_xgb

        if self.sk_models is not None:
            sc_mean = np.array(self.sk_models['scaler']['mean'], dtype=float)
            sc_scale = np.array(self.sk_models['scaler']['scale'], dtype=float)
            X_sc = (X_imp - sc_mean) / np.where(sc_scale > 0, sc_scale, 1.0)

            if self.weights.get('extratrees', 0) > 0 and 'et' in self.sk_models:
                probs += self.weights['extratrees'] * _predict_forest(self.sk_models['et'], X_imp)
            if self.weights.get('randomforest', 0) > 0 and 'rf' in self.sk_models:
                probs += self.weights['randomforest'] * _predict_forest(self.sk_models['rf'], X_imp)
            if self.weights.get('logreg', 0) > 0 and 'lr' in self.sk_models:
                probs += self.weights['logreg'] * _predict_lr(self.sk_models['lr'], X_sc)
            if self.weights.get('lr_elasticnet', 0) > 0 and 'lr_elasticnet' in self.sk_models:
                probs += self.weights['lr_elasticnet'] * _predict_lr(self.sk_models['lr_elasticnet'], X_sc)
            if self.weights.get('svc_rbf', 0) > 0 and 'svc_rbf' in self.sk_models:
                probs += self.weights['svc_rbf'] * _predict_svc(self.sk_models['svc_rbf'], X_sc)
            if self.weights.get('dir_lr', 0) > 0 and 'dir_lr' in self.sk_models:
                p_up = _predict_lr(self.sk_models['dir_lr']['up'], X_sc)
                p_dn = _predict_lr(self.sk_models['dir_lr']['dn'], X_sc)
                probs += self.weights['dir_lr'] * (1.0 - (1.0 - p_up) * (1.0 - p_dn))
            if self.weights.get('reg_et', 0) > 0 and 'reg_et' in self.sk_models:
                probs += self.weights['reg_et'] * _predict_reg_et(self.sk_models['reg_et'], X_imp)
            if self.weights.get('mlp', 0) > 0 and 'mlp' in self.sk_models:
                probs += self.weights['mlp'] * _predict_mlp(self.sk_models['mlp'], X_sc)

        return _apply_platt(probs, self.platt)
