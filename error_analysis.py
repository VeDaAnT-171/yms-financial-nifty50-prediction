#!/usr/bin/env python3
"""Phase 2: Out-of-Fold Error Analysis (strictly training data only)."""
import csv
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from feature_engineering import load_historical_info, load_user_info, build_features_for_dates


def main():
    info_by_date = load_historical_info('data/historical_info')
    user_info, user_cols = load_user_info('user_historical_info.csv')
    labels_map = {
        (r['date'], r['name']): (
            1 if r['moved'] == 'True' else 0,
            float(r['max_move_pct']),
            float(r['up_move_pct']),
            float(r['down_move_pct']),
        )
        for r in csv.DictReader(open('data/train_labels.csv', newline=''))
    }
    stock_list = open('data/n50_names.txt').read().split()
    unmasked = [d for d in sorted(info_by_date) if any(info_by_date[d][n].get('vix', '') != '' for n in info_by_date[d])]

    X, meta, feat_names, _ = build_features_for_dates(
        info_by_date, user_info, user_cols, target_dates=unmasked, stock_list=stock_list
    )
    y = np.array([labels_map[k][0] for k in meta], dtype=int)
    up2 = np.array([1 if labels_map[k][2] > 2.0 else 0 for k in meta], dtype=int)
    dn2 = np.array([1 if labels_map[k][3] > 2.0 else 0 for k in meta], dtype=int)
    groups = np.array([k[0] for k in meta])

    gkf = GroupKFold(n_splits=5)
    oof_et, oof_lr, oof_svc_dec = np.zeros(len(y)), np.zeros(len(y)), np.zeros(len(y))
    for tr, va in gkf.split(X, y, groups):
        imp = SimpleImputer(strategy='median')
        Xtr_i, Xva_i = imp.fit_transform(X[tr]), imp.transform(X[va])
        sc = StandardScaler()
        Xtr_s, Xva_s = sc.fit_transform(Xtr_i), sc.transform(Xva_i)
        oof_et[va] = ExtraTreesClassifier(
            n_estimators=500, max_depth=9, min_samples_leaf=15, max_features=0.5, random_state=42, n_jobs=-1
        ).fit(Xtr_i, y[tr]).predict_proba(Xva_i)[:, 1]
        oof_lr[va] = LogisticRegression(C=0.005, max_iter=2000, random_state=42).fit(Xtr_s, y[tr]).predict_proba(Xva_s)[:, 1]
        oof_svc_dec[va] = SVC(C=0.5, kernel='rbf', random_state=42).fit(Xtr_s, y[tr]).decision_function(Xva_s)

    cal = LogisticRegression(C=1.0, max_iter=1000).fit(oof_svc_dec.reshape(-1, 1), y)
    oof_svc = 1.0 / (1.0 + np.exp(-np.clip(cal.coef_[0][0] * oof_svc_dec + cal.intercept_[0], -30, 30)))
    oof_p = 0.4 * oof_et + 0.1 * oof_lr + 0.5 * oof_svc
    pred = (oof_p >= 0.590).astype(int)

    df = pd.DataFrame({
        'date': [k[0] for k in meta],
        'name': [k[1] for k in meta],
        'y': y, 'up2': up2, 'dn2': dn2,
        'prob': oof_p, 'pred': pred,
        'mkt_vix': X[:, feat_names.index('mkt_vix_mean')],
    })
    df['fp'] = ((df['y'] == 0) & (df['pred'] == 1)).astype(int)
    df['fn'] = ((df['y'] == 1) & (df['pred'] == 0)).astype(int)
    df['tp'] = ((df['y'] == 1) & (df['pred'] == 1)).astype(int)

    by_stock = df.groupby('name').agg(
        pos=('y', 'sum'), pred_pos=('pred', 'sum'), tp=('tp', 'sum'), fp=('fp', 'sum'), fn=('fn', 'sum')
    ).reset_index()
    by_stock['prec'] = (by_stock['tp'] / by_stock['pred_pos'].replace(0, np.nan)).round(4)
    by_stock['rec'] = (by_stock['tp'] / by_stock['pos'].replace(0, np.nan)).round(4)
    by_stock.to_csv('validation/error_analysis.csv', index=False)

    print('Top 10 FP stocks:')
    print(by_stock.sort_values('fp', ascending=False).head(10)[['name', 'pos', 'pred_pos', 'tp', 'fp', 'prec']].to_string(index=False))
    print('\nTop 10 FN stocks:')
    print(by_stock.sort_values('fn', ascending=False).head(10)[['name', 'pos', 'pred_pos', 'tp', 'fn', 'rec']].to_string(index=False))

    u_only = (df['up2'] == 1) & (df['dn2'] == 0)
    d_only = (df['dn2'] == 1) & (df['up2'] == 0)
    both = (df['up2'] == 1) & (df['dn2'] == 1)
    print('\nUpside vs Downside recall:')
    print(f'  Upside-only:   n={u_only.sum()}, recall={df.loc[u_only, "pred"].mean():.3f}')
    print(f'  Downside-only: n={d_only.sum()}, recall={df.loc[d_only, "pred"].mean():.3f}')
    print(f'  Both (>2%):    n={both.sum()}, recall={df.loc[both, "pred"].mean():.3f}')

    print('\nCalibration by prob bin:')
    df['bin'] = pd.cut(df['prob'], [0, 0.3, 0.45, 0.59, 0.70, 1.0])
    print(df.groupby('bin', observed=False).agg(n=('y', 'count'), actual_rate=('y', 'mean'), pred_prob=('prob', 'mean')))

    by_date = df.groupby('date').agg(pos=('y', 'sum'), pred=('pred', 'sum'), tp=('tp', 'sum'), fp=('fp', 'sum'), mkt_vix=('mkt_vix', 'mean')).reset_index()
    print('\nWorst 5 FP dates:')
    print(by_date.sort_values('fp', ascending=False).head(5).to_string(index=False))


if __name__ == '__main__':
    main()
