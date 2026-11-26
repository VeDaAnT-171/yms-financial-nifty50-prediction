#!/usr/bin/env python3
"""Predict, for one trading day, which Nifty-50 stocks will move more than 2% from the previous close.

Interface:
  python predict.py --date YYYYMMDD --historical-info DIR --user-historical-info FILE --out-dir DIR
"""
import argparse
import csv
import os

from feature_engineering import (
    load_historical_info,
    load_user_info,
    build_features_for_dates,
)
from ensemble import EnsemblePredictor

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--date', required=True)
    ap.add_argument('--historical-info', required=True)
    ap.add_argument('--user-historical-info', default=None)
    ap.add_argument('--out-dir', required=True)
    a = ap.parse_args()

    predictor = EnsemblePredictor(os.path.join(HERE, 'models'))

    info_by_date = load_historical_info(a.historical_info, max_date=a.date)
    user_info, user_cols = load_user_info(a.user_historical_info, max_date=a.date)

    # Ensure user_cols matches training order even if user_historical_info is absent
    if not user_cols:
        user_cols = predictor.user_cols

    X, meta, _, stock_names = build_features_for_dates(
        info_by_date,
        user_info,
        user_cols,
        target_dates=[a.date],
        stock_list=predictor.stock_list,
    )

    probs = predictor.predict_proba(X, stock_names)
    pred_map = {name: bool(p >= predictor.threshold) for (_, name), p in zip(meta, probs)}

    # Preserve exact stock order from today's info file
    today_names = list(info_by_date[a.date].keys())
    rows = [dict(name=n, prediction=pred_map.get(n, False)) for n in today_names]

    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, a.date + '.predictions.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['name', 'prediction'])
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    main()
