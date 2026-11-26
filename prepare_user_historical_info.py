#!/usr/bin/env python3
"""Build user_historical_info.csv: pre-open market, global, and stock-level realized volatility features.

  python prepare_user_historical_info.py --dates data/all_dates.txt --names data/n50_names.txt \
                                         --out user_historical_info.csv

STRICT NO LOOK-AHEAD GUARANTEE:
For every date D in --dates, all features on row (D, name) are computed strictly from
trading days with date < D:
  - NSE indices (^NSEI, ^INDIAVIX) and NSE stocks (<NAME>.NS): strictly trading days < D
  - Global markets (^GSPC, ^IXIC, ^VIX, ^N225, BZ=F, INR=X): strictly trading days < D
    (US markets close ~01:30-02:30 IST on D, hours before 09:15 IST open; using < D is 100% pre-open)
"""
import argparse
import csv
import datetime
import math
import os
import numpy as np
import pandas as pd
import yfinance as yf


def safe_float(x, decimals=6):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return ''
    return round(float(x), decimals)


def compute_index_features(df_close, df_high, df_low, ticker, target_dates):
    """For each target date D (YYYYMMDD), compute features using only rows strictly < D."""
    if ticker not in df_close.columns:
        return {d: {} for d in target_dates}

    c = df_close[ticker].dropna()
    h = df_high[ticker].dropna() if ticker in df_high.columns else c
    l = df_low[ticker].dropna() if ticker in df_low.columns else c

    # Align index to YYYYMMDD strings
    dates_str = [idx.strftime('%Y%m%d') for idx in c.index]
    c_vals = c.values.astype(float)
    h_vals = h.reindex(c.index).ffill().values.astype(float)
    l_vals = l.reindex(c.index).ffill().values.astype(float)

    out = {}
    for d in target_dates:
        # Find last index strictly < d
        pos = -1
        for i, ds in enumerate(dates_str):
            if ds < d:
                pos = i
            else:
                break
        if pos < 1:
            out[d] = {}
            continue

        c1 = c_vals[pos]
        c2 = c_vals[pos - 1]
        h1 = h_vals[pos]
        l1 = l_vals[pos]

        ret_1d = (c1 - c2) / c2 if c2 > 0 else np.nan
        range_1d = (h1 - l1) / c2 if c2 > 0 else np.nan

        # Rolling returns up to pos
        start_20 = max(1, pos - 19)
        rets_20 = (c_vals[start_20:pos + 1] - c_vals[start_20 - 1:pos]) / c_vals[start_20 - 1:pos]
        rets_5 = rets_20[-5:] if len(rets_20) >= 5 else rets_20
        rv_5d = float(np.std(rets_5)) if len(rets_5) >= 2 else np.nan
        rv_20d = float(np.std(rets_20)) if len(rets_20) >= 2 else np.nan
        ma_20 = float(np.mean(c_vals[max(0, pos - 19):pos + 1]))
        rel_ma20 = (c1 - ma_20) / ma_20 if ma_20 > 0 else np.nan

        out[d] = {
            'close': c1,
            'ret_1d': ret_1d,
            'abs_ret_1d': abs(ret_1d) if math.isfinite(ret_1d) else np.nan,
            'range_1d': range_1d,
            'rv_5d': rv_5d,
            'rv_20d': rv_20d,
            'rel_ma20': rel_ma20,
        }
    return out


def compute_stock_features(df_close, df_high, df_low, df_vol, ticker, target_dates):
    """For each target date D, compute stock-level realized vol & price action strictly < D."""
    if ticker not in df_close.columns:
        return {d: {} for d in target_dates}

    c = df_close[ticker].dropna()
    h = df_high[ticker].reindex(c.index).ffill()
    l = df_low[ticker].reindex(c.index).ffill()
    v = df_vol[ticker].reindex(c.index).fillna(0.0)

    dates_str = [idx.strftime('%Y%m%d') for idx in c.index]
    c_vals = c.values.astype(float)
    h_vals = h.values.astype(float)
    l_vals = l.values.astype(float)
    v_vals = v.values.astype(float)

    # Precompute daily move metrics for each index i >= 1
    n = len(c_vals)
    rets = np.full(n, np.nan)
    max_moves = np.full(n, np.nan)
    ranges = np.full(n, np.nan)
    parkinson_sq = np.full(n, np.nan)

    for i in range(1, n):
        pc = c_vals[i - 1]
        if pc > 0 and c_vals[i] > 0 and h_vals[i] > 0 and l_vals[i] > 0:
            rets[i] = (c_vals[i] - pc) / pc
            max_moves[i] = max(h_vals[i] - pc, pc - l_vals[i]) / pc
            ranges[i] = (h_vals[i] - l_vals[i]) / pc
            hl_ratio = h_vals[i] / l_vals[i]
            if hl_ratio > 0:
                parkinson_sq[i] = (math.log(hl_ratio) ** 2) / (4.0 * math.log(2.0))

    out = {}
    for d in target_dates:
        pos = -1
        for i, ds in enumerate(dates_str):
            if ds < d:
                pos = i
            else:
                break
        if pos < 2:
            out[d] = {}
            continue

        # Windows ending at pos (inclusive, strictly < d)
        w5 = slice(max(1, pos - 4), pos + 1)
        w10 = slice(max(1, pos - 9), pos + 1)
        w20 = slice(max(1, pos - 19), pos + 1)
        w60 = slice(max(1, pos - 59), pos + 1)

        mm5 = max_moves[w5]
        mm20 = max_moves[w20]
        mm60 = max_moves[w60]
        r5 = rets[w5]
        r20 = rets[w20]
        pk5 = parkinson_sq[w5]
        pk20 = parkinson_sq[w20]

        mm5_valid = mm5[np.isfinite(mm5)]
        mm20_valid = mm20[np.isfinite(mm20)]
        mm60_valid = mm60[np.isfinite(mm60)]
        r5_valid = r5[np.isfinite(r5)]
        r20_valid = r20[np.isfinite(r20)]
        pk5_valid = pk5[np.isfinite(pk5)]
        pk20_valid = pk20[np.isfinite(pk20)]

        ma20 = float(np.mean(c_vals[max(0, pos - 19):pos + 1]))
        med_vol_20 = float(np.median(v_vals[max(0, pos - 19):pos + 1]))

        out[d] = {
            'yf_prev_close': c_vals[pos],
            'yf_prev_ret': rets[pos],
            'yf_prev_abs_ret': abs(rets[pos]) if math.isfinite(rets[pos]) else np.nan,
            'yf_prev_range': ranges[pos],
            'yf_prev_max_move': max_moves[pos],
            'yf_prev_moved': 1.0 if (math.isfinite(max_moves[pos]) and max_moves[pos] > 0.02) else 0.0,
            'yf_rv_5d': float(np.std(r5_valid)) if len(r5_valid) >= 2 else np.nan,
            'yf_rv_20d': float(np.std(r20_valid)) if len(r20_valid) >= 2 else np.nan,
            'yf_parkinson_5d': math.sqrt(float(np.mean(pk5_valid))) if len(pk5_valid) >= 1 else np.nan,
            'yf_parkinson_20d': math.sqrt(float(np.mean(pk20_valid))) if len(pk20_valid) >= 1 else np.nan,
            'yf_mm_mean_5d': float(np.mean(mm5_valid)) if len(mm5_valid) >= 1 else np.nan,
            'yf_mm_mean_20d': float(np.mean(mm20_valid)) if len(mm20_valid) >= 1 else np.nan,
            'yf_move_rate_5d': float(np.mean(mm5_valid > 0.02)) if len(mm5_valid) >= 1 else np.nan,
            'yf_move_rate_20d': float(np.mean(mm20_valid > 0.02)) if len(mm20_valid) >= 1 else np.nan,
            'yf_move_rate_60d': float(np.mean(mm60_valid > 0.02)) if len(mm60_valid) >= 1 else np.nan,
            'yf_dist_ma20': (c_vals[pos] - ma20) / ma20 if ma20 > 0 else np.nan,
            'yf_vol_ratio': v_vals[pos] / med_vol_20 if med_vol_20 > 0 else np.nan,
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dates', default='data/all_dates.txt')
    ap.add_argument('--names', default='data/n50_names.txt')
    ap.add_argument('--out', default='user_historical_info.csv')
    a = ap.parse_args()

    dates = sorted(open(a.dates).read().split())
    names = open(a.names).read().split()

    # Fetch 90 days before earliest date so 60-day rolling windows are full from day 1
    dt_min = datetime.datetime.strptime(dates[0], '%Y%m%d') - datetime.timedelta(days=110)
    dt_max = datetime.datetime.strptime(dates[-1], '%Y%m%d') + datetime.timedelta(days=2)
    start_str = dt_min.strftime('%Y-%m-%d')
    end_str = dt_max.strftime('%Y-%m-%d')

    idx_tickers = ['^NSEI', '^INDIAVIX', '^GSPC', '^VIX', '^IXIC', '^N225', 'BZ=F', 'INR=X']
    stk_tickers = [f'{n}.NS' for n in names]

    print(f'Downloading {len(idx_tickers)} indices and {len(stk_tickers)} stocks ({start_str} .. {end_str})...')
    raw_idx = yf.download(idx_tickers, start=start_str, end=end_str, progress=False, auto_adjust=False)
    raw_stk = yf.download(stk_tickers, start=start_str, end=end_str, progress=False, auto_adjust=False)

    # Compute index features
    idx_feats = {}
    idx_map = {
        '^NSEI': 'nifty',
        '^INDIAVIX': 'indiavix',
        '^GSPC': 'sp500',
        '^VIX': 'usvix',
        '^IXIC': 'nasdaq',
        '^N225': 'nikkei',
        'BZ=F': 'brent',
        'INR=X': 'usdinr',
    }
    for t, prefix in idx_map.items():
        idx_feats[prefix] = compute_index_features(raw_idx['Close'], raw_idx['High'], raw_idx['Low'], t, dates)

    # Compute stock features
    stk_feats = {}
    for n in names:
        stk_feats[n] = compute_stock_features(
            raw_stk['Close'], raw_stk['High'], raw_stk['Low'], raw_stk['Volume'], f'{n}.NS', dates
        )

    idx_cols = []
    for prefix in ['nifty', 'indiavix', 'sp500', 'usvix', 'nasdaq', 'nikkei', 'brent', 'usdinr']:
        if prefix in ('indiavix', 'usvix'):
            for k in ('close', 'ret_1d', 'rel_ma20'):
                idx_cols.append(f'{prefix}_{k}')
        else:
            for k in ('ret_1d', 'abs_ret_1d', 'range_1d', 'rv_5d', 'rv_20d', 'rel_ma20'):
                idx_cols.append(f'{prefix}_{k}')

    stk_cols = [
        'yf_prev_close', 'yf_prev_ret', 'yf_prev_abs_ret', 'yf_prev_range', 'yf_prev_max_move',
        'yf_prev_moved', 'yf_rv_5d', 'yf_rv_20d', 'yf_parkinson_5d', 'yf_parkinson_20d',
        'yf_mm_mean_5d', 'yf_mm_mean_20d', 'yf_move_rate_5d', 'yf_move_rate_20d', 'yf_move_rate_60d',
        'yf_dist_ma20', 'yf_vol_ratio',
    ]

    cal_cols = ['weekday', 'is_monday', 'is_tuesday', 'is_friday']
    header = ['date', 'name'] + cal_cols + idx_cols + stk_cols

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        for d in dates:
            dt = datetime.datetime.strptime(d, '%Y%m%d')
            wd = dt.weekday()
            cal_vals = [wd, 1 if wd == 0 else 0, 1 if wd == 1 else 0, 1 if wd == 4 else 0]

            idx_vals = []
            for prefix in ['nifty', 'indiavix', 'sp500', 'usvix', 'nasdaq', 'nikkei', 'brent', 'usdinr']:
                fd = idx_feats[prefix].get(d, {})
                if prefix in ('indiavix', 'usvix'):
                    keys = ('close', 'ret_1d', 'rel_ma20')
                else:
                    keys = ('ret_1d', 'abs_ret_1d', 'range_1d', 'rv_5d', 'rv_20d', 'rel_ma20')
                for k in keys:
                    idx_vals.append(safe_float(fd.get(k)))

            for n in names:
                sf = stk_feats[n].get(d, {})
                stk_vals = [safe_float(sf.get(k)) for k in stk_cols]
                w.writerow([d, n] + cal_vals + idx_vals + stk_vals)

    print(f'wrote {a.out}: {len(dates)} dates x {len(names)} names ({len(header)} cols)')


if __name__ == '__main__':
    main()
