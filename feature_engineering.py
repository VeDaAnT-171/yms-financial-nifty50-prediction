#!/usr/bin/env python3
"""Shared, strictly leak-free feature engineering for training and inference.

Every feature for (date D, stock name) is computed exclusively from:
  - <x>_n50.info.csv for x <= D (never x > D)
  - user_historical_info.csv rows for date <= D (which themselves only use market data < D)
"""
import csv
import math
import os
import numpy as np


def num(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else np.nan
    except (TypeError, ValueError):
        return np.nan


def cross_sectional_ranks(vals_dict):
    """0..1 percentile rank across stocks on a single date."""
    valid = [(k, v) for k, v in vals_dict.items() if not math.isnan(v)]
    if len(valid) <= 1:
        return {k: 0.5 for k in vals_dict}
    valid.sort(key=lambda x: x[1])
    n = len(valid)
    ranks = {k: i / (n - 1) for i, (k, _) in enumerate(valid)}
    return {k: ranks.get(k, np.nan) for k in vals_dict}


def load_historical_info(hist_dir, max_date=None):
    """Load <YYYYMMDD>_n50.info.csv files up to max_date (inclusive)."""
    info_by_date = {}
    for fn in sorted(os.listdir(hist_dir)):
        if fn.endswith('_n50.info.csv'):
            d = fn[:8]
            if max_date is not None and d > max_date:
                continue
            with open(os.path.join(hist_dir, fn), newline='') as f:
                info_by_date[d] = {r['name']: r for r in csv.DictReader(f)}
    return info_by_date


def load_user_info(user_csv_path, max_date=None):
    """Load user_historical_info.csv rows up to max_date (inclusive)."""
    user_info = {}
    user_cols = []
    if not user_csv_path or not os.path.exists(user_csv_path):
        return user_info, user_cols
    with open(user_csv_path, newline='') as f:
        reader = csv.DictReader(f)
        user_cols = [c for c in (reader.fieldnames or []) if c not in ('date', 'name', 'yf_prev_close')]
        for r in reader:
            d = r.get('date', '')
            if max_date is not None and d > max_date:
                continue
            user_info[(d, r['name'])] = r
    return user_info, user_cols


def build_features_for_dates(info_by_date, user_info, user_cols, target_dates=None, stock_list=None):
    """Build feature matrix sequentially in chronological order (strictly no look-ahead).

    Returns:
      X: np.ndarray (n_rows, n_features)
      meta: list of (date, name)
      feat_names: list of feature names (excluding categorical 'stock_name')
      stock_names: list of stock symbols aligned with rows of X
    """
    all_dates = sorted(info_by_date.keys())
    target_set = set(target_dates) if target_dates is not None else set(all_dates)

    if stock_list is None:
        names_set = set()
        for d in all_dates:
            names_set.update(info_by_date[d].keys())
        stock_list = sorted(names_set)
    stock_to_id = {n: i for i, n in enumerate(stock_list)}

    # Rolling per-stock histories updated sequentially as dates advance
    hist_vix = {n: [] for n in stock_list}
    hist_range = {n: [] for n in stock_list}
    hist_vol = {n: [] for n in stock_list}
    hist_mm = {n: [] for n in stock_list}
    hist_skew = {n: [] for n in stock_list}
    ewma_rng = {n: np.nan for n in stock_list}
    ewma_vix = {n: np.nan for n in stock_list}
    prev_mkt_vix = np.nan

    X_rows = []
    meta = []
    stock_names = []
    feat_names = None

    for d in all_dates:
        day_info = info_by_date[d]

        # Extract per-stock raw values for date d
        vix_map = {n: num(day_info[n].get('vix')) if n in day_info else np.nan for n in day_info}
        z_map = {n: num(day_info[n].get('vix_zscore_smooth')) for n in day_info}
        pr_map = {}
        vr_map = {}
        mm_map = {}
        skew_map = {}
        for n, r in day_info.items():
            pc, hi, lo = num(r.get('pclose')), num(r.get('phi')), num(r.get('plo'))
            if not math.isnan(pc) and not math.isnan(hi) and not math.isnan(lo) and pc > 0:
                pr_map[n] = (hi - lo) / pc
                up = (hi - pc) / pc
                dn = (pc - lo) / pc
                mm_map[n] = max(up, dn)
                skew_map[n] = up - dn
            else:
                pr_map[n] = np.nan
                mm_map[n] = np.nan
                skew_map[n] = np.nan
            pv, md = num(r.get('pvolume')), num(r.get('mddv_20'))
            vr_map[n] = (pv / md) if (not math.isnan(pv) and not math.isnan(md) and md > 0) else np.nan

        # Update rolling histories using today's pre-open values (known before 09:15 on date d)
        for n in day_info:
            if not math.isnan(vix_map[n]):
                hist_vix.setdefault(n, []).append(vix_map[n])
                ewma_vix[n] = vix_map[n] if math.isnan(ewma_vix.get(n, np.nan)) else (0.33 * vix_map[n] + 0.67 * ewma_vix[n])
            if not math.isnan(pr_map[n]):
                hist_range.setdefault(n, []).append(pr_map[n])
                ewma_rng[n] = pr_map[n] if math.isnan(ewma_rng.get(n, np.nan)) else (0.33 * pr_map[n] + 0.67 * ewma_rng[n])
            if not math.isnan(vr_map[n]):
                hist_vol.setdefault(n, []).append(vr_map[n])
            if not math.isnan(mm_map[n]):
                hist_mm.setdefault(n, []).append(mm_map[n])
            if not math.isnan(skew_map[n]):
                hist_skew.setdefault(n, []).append(skew_map[n])

        vix_vals_all = [v for v in vix_map.values() if not math.isnan(v)]
        cur_mkt_vix = float(np.mean(vix_vals_all)) if vix_vals_all else np.nan
        mkt_vix_chg_1d = (cur_mkt_vix - prev_mkt_vix) if (not math.isnan(cur_mkt_vix) and not math.isnan(prev_mkt_vix)) else np.nan
        if not math.isnan(cur_mkt_vix):
            prev_mkt_vix = cur_mkt_vix

        if d not in target_set:
            continue

        vix_vals = [v for v in vix_map.values() if not math.isnan(v)]
        sd_vals = [v / 100.0 / math.sqrt(252.0) for v in vix_vals]
        z_vals = [v for v in z_map.values() if not math.isnan(v)]
        pr_vals = [v for v in pr_map.values() if not math.isnan(v)]

        # Cross-sectional stats on day d
        mkt_vix_mean = float(np.mean(vix_vals)) if vix_vals else np.nan
        mkt_vix_median = float(np.median(vix_vals)) if vix_vals else np.nan
        mkt_vix_std = float(np.std(vix_vals)) if len(vix_vals) > 1 else np.nan
        mkt_vix_p75 = float(np.percentile(vix_vals, 75)) if vix_vals else np.nan
        mkt_z_mean = float(np.mean(z_vals)) if z_vals else np.nan
        mkt_pr_mean = float(np.mean(pr_vals)) if pr_vals else np.nan
        mkt_pr_median = float(np.median(pr_vals)) if pr_vals else np.nan
        n_vix_gt_2pct = sum(1 for s in sd_vals if s > 0.02) / len(sd_vals) if sd_vals else np.nan

        yf_pk5_map = {n: num(user_info.get((d, n), {}).get('yf_parkinson_5d')) for n in day_info}
        yf_mr20_map = {n: num(user_info.get((d, n), {}).get('yf_move_rate_20d')) for n in day_info}
        yf_pm_vals = [num(user_info.get((d, n), {}).get('yf_prev_moved')) for n in day_info]
        yf_pm_vals = [v for v in yf_pm_vals if not math.isnan(v)]

        pk5_valid = [v for v in yf_pk5_map.values() if not math.isnan(v)]
        mr20_valid = [v for v in yf_mr20_map.values() if not math.isnan(v)]
        mkt_pk5_mean = float(np.mean(pk5_valid)) if pk5_valid else np.nan
        mkt_mr20_mean = float(np.mean(mr20_valid)) if mr20_valid else np.nan
        mkt_yf_prev_moved = float(np.mean(yf_pm_vals)) if yf_pm_vals else np.nan

        vix_ranks = cross_sectional_ranks(vix_map)
        z_ranks = cross_sectional_ranks(z_map)
        pr_ranks = cross_sectional_ranks(pr_map)
        vr_ranks = cross_sectional_ranks(vr_map)
        pk5_ranks = cross_sectional_ranks(yf_pk5_map)
        mr20_ranks = cross_sectional_ranks(yf_mr20_map)
        mm_ranks = cross_sectional_ranks(mm_map)

        for name in sorted(day_info.keys()):
            r = day_info[name]
            ur = user_info.get((d, name), {})

            pc, hi, lo = num(r.get('pclose')), num(r.get('phi')), num(r.get('plo'))
            vix = vix_map[name]
            vix_1m = num(r.get('vix_1m'))
            vix_3m = num(r.get('vix_3m'))
            vix_6m = num(r.get('vix_6m'))
            vix_1y = num(r.get('vix_1y'))
            z_sm = z_map[name]
            z_raw = num(r.get('vix_zscore_raw'))
            pv, md = num(r.get('pvolume')), num(r.get('mddv_20'))

            daily_iv = (vix / 100.0 / math.sqrt(252.0)) if not math.isnan(vix) else np.nan
            prev_range = pr_map[name]
            prev_up = ((hi - pc) / pc) if (not math.isnan(pc) and not math.isnan(hi) and pc > 0) else np.nan
            prev_dn = ((pc - lo) / pc) if (not math.isnan(pc) and not math.isnan(lo) and pc > 0) else np.nan
            vol_ratio = vr_map[name]

            # Rolling historical features from info files <= d
            hv = hist_vix.get(name, [])
            hr = hist_range.get(name, [])
            hvr = hist_vol.get(name, [])

            vix_ma3 = float(np.mean(hv[-3:])) if hv else np.nan
            vix_ma5 = float(np.mean(hv[-5:])) if hv else np.nan
            vix_ma10 = float(np.mean(hv[-10:])) if hv else np.nan
            vix_ma20 = float(np.mean(hv[-20:])) if hv else np.nan
            vix_std10 = float(np.std(hv[-10:])) if len(hv) >= 2 else np.nan

            rng_ma5 = float(np.mean(hr[-5:])) if hr else np.nan
            rng_ma10 = float(np.mean(hr[-10:])) if hr else np.nan
            rng_ma20 = float(np.mean(hr[-20:])) if hr else np.nan
            rng_max10 = float(np.max(hr[-10:])) if hr else np.nan
            rng_min10 = float(np.min(hr[-10:])) if hr else np.nan
            rng_std10 = float(np.std(hr[-10:])) if len(hr) >= 2 else np.nan

            vol_ma5 = float(np.mean(hvr[-5:])) if hvr else np.nan

            feats = {
                # A. Volatility features
                'vix': vix,
                'daily_implied_volatility': daily_iv,
                'prob_gt_2pct_gauss': math.erfc(0.02 / (daily_iv * math.sqrt(2.0))) if (not math.isnan(daily_iv) and daily_iv > 0) else np.nan,
                'vix_1m': vix_1m,
                'vix_3m': vix_3m,
                'vix_6m': vix_6m,
                'vix_1y': vix_1y,
                'vix_change_1m': (vix - vix_1m) if (not math.isnan(vix) and not math.isnan(vix_1m)) else np.nan,
                'vix_change_3m': (vix - vix_3m) if (not math.isnan(vix) and not math.isnan(vix_3m)) else np.nan,
                'vix_ratio_1m': (vix / vix_1m) if (not math.isnan(vix) and not math.isnan(vix_1m) and vix_1m > 0) else np.nan,
                'vix_ratio_3m': (vix / vix_3m) if (not math.isnan(vix) and not math.isnan(vix_3m) and vix_3m > 0) else np.nan,
                'vix_term_1m_3m': (vix_1m - vix_3m) / vix_3m if (not math.isnan(vix_1m) and not math.isnan(vix_3m) and vix_3m > 0) else np.nan,
                'vix_zscore_smooth': z_sm,
                'vix_zscore_raw': z_raw,
                'vix_zscore_difference': (z_raw - z_sm) if (not math.isnan(z_raw) and not math.isnan(z_sm)) else np.nan,
                # B. Previous-day price features
                'previous_range_pct': prev_range,
                'previous_upside_pct': prev_up,
                'previous_downside_pct': prev_dn,
                'previous_max_move_pct': max(prev_up, prev_dn) if (not math.isnan(prev_up) and not math.isnan(prev_dn)) else np.nan,
                'prev_range_vs_sd': (prev_range / daily_iv) if (not math.isnan(prev_range) and not math.isnan(daily_iv) and daily_iv > 0) else np.nan,
                # C. Volume features
                'volume_ratio': vol_ratio,
                'log_volume_ratio': math.log(vol_ratio) if (not math.isnan(vol_ratio) and vol_ratio > 0) else np.nan,
                'log_pvolume': math.log(pv) if (not math.isnan(pv) and pv > 0) else np.nan,
                'log_mddv': math.log(md) if (not math.isnan(md) and md > 0) else np.nan,
                'vol_ma5': vol_ma5,
                'vol_accel': (vol_ratio / vol_ma5) if (not math.isnan(vol_ratio) and not math.isnan(vol_ma5) and vol_ma5 > 0) else np.nan,
                # D. Rolling historical features (from info files <= d)
                'vix_ma3': vix_ma3,
                'vix_ma5': vix_ma5,
                'vix_ma10': vix_ma10,
                'vix_ma20': vix_ma20,
                'vix_std10': vix_std10,
                'vix_accel_3_10': (vix_ma3 - vix_ma10) / vix_ma10 if (not math.isnan(vix_ma3) and not math.isnan(vix_ma10) and vix_ma10 > 0) else np.nan,
                'rng_ma5': rng_ma5,
                'rng_ma10': rng_ma10,
                'rng_ma20': rng_ma20,
                'rng_max10': rng_max10,
                'rng_min10': rng_min10,
                'rng_std10': rng_std10,
                'rng_accel_5_20': (rng_ma5 - rng_ma20) / rng_ma20 if (not math.isnan(rng_ma5) and not math.isnan(rng_ma20) and rng_ma20 > 0) else np.nan,
                # E. Cross-sectional features on day d
                'mkt_vix_mean': mkt_vix_mean,
                'mkt_vix_median': mkt_vix_median,
                'mkt_vix_std': mkt_vix_std,
                'mkt_vix_p75': mkt_vix_p75,
                'mkt_z_mean': mkt_z_mean,
                'mkt_pr_mean': mkt_pr_mean,
                'mkt_pr_median': mkt_pr_median,
                'n_vix_gt_2pct': n_vix_gt_2pct,
                'vix_rel_median': (vix / mkt_vix_median) if (not math.isnan(vix) and not math.isnan(mkt_vix_median) and mkt_vix_median > 0) else np.nan,
                'pr_rel_median': (prev_range / mkt_pr_median) if (not math.isnan(prev_range) and not math.isnan(mkt_pr_median) and mkt_pr_median > 0) else np.nan,
                'cs_vix_zscore': (vix - mkt_vix_mean) / mkt_vix_std if (not math.isnan(vix) and not math.isnan(mkt_vix_std) and mkt_vix_std > 0) else np.nan,
                'rank_vix': vix_ranks[name],
                'rank_z': z_ranks[name],
                'rank_pr': pr_ranks[name],
                'rank_vr': vr_ranks[name],
                'rank_pk5': pk5_ranks[name],
                'rank_mr20': mr20_ranks[name],
                'mkt_pk5_mean': mkt_pk5_mean,
                'mkt_mr20_mean': mkt_mr20_mean,
                'mkt_yf_prev_moved': mkt_yf_prev_moved,
                # F. Stock ID
                'stock_id': float(stock_to_id.get(name, -1)),
            }

            for uc in user_cols:
                feats[f'u_{uc}'] = num(ur.get(uc))

            pk5 = feats.get('u_yf_parkinson_5d', np.nan)
            pk20 = feats.get('u_yf_parkinson_20d', np.nan)
            feats['iv_vs_rv20'] = (daily_iv / pk20) if (not math.isnan(daily_iv) and not math.isnan(pk20) and pk20 > 0) else np.nan
            feats['pk5_vs_pk20'] = (pk5 / pk20) if (not math.isnan(pk5) and not math.isnan(pk20) and pk20 > 0) else np.nan
            ivix = feats.get('u_indiavix_close', np.nan)
            usvix = feats.get('u_usvix_close', np.nan)
            feats['vix_vs_indiavix'] = (vix / ivix) if (not math.isnan(vix) and not math.isnan(ivix) and ivix > 0) else np.nan
            feats['mkt_stress'] = (ivix * usvix) if (not math.isnan(ivix) and not math.isnan(usvix)) else np.nan

            # G. Phase 4 financial features (persistence, EWMA, vol-of-vol, regime)
            hm = hist_mm.get(name, [])
            hs = hist_skew.get(name, [])
            feats['p4_cnt3'] = float(sum(1 for x in hm[-3:] if x > 0.02)) if hm else np.nan
            feats['p4_cnt5'] = float(sum(1 for x in hm[-5:] if x > 0.02)) if hm else np.nan
            feats['p4_cnt10'] = float(sum(1 for x in hm[-10:] if x > 0.02)) if hm else np.nan
            feats['p4_mm5'] = float(np.mean(hm[-5:])) if hm else np.nan
            feats['p4_mm10'] = float(np.mean(hm[-10:])) if hm else np.nan
            feats['p4_mmmax10'] = float(np.max(hm[-10:])) if hm else np.nan
            feats['p4_ewma_rng'] = ewma_rng.get(name, np.nan)
            feats['p4_ewma_vix'] = ewma_vix.get(name, np.nan)
            feats['p4_vix_vol_ratio'] = (vix_std10 / vix_ma10) if (not math.isnan(vix_std10) and not math.isnan(vix_ma10) and vix_ma10 > 0) else np.nan
            feats['p4_rng_pct_rk20'] = (sum(1 for x in hr[-20:] if x <= hr[-1]) / len(hr[-20:])) if len(hr) >= 2 else np.nan
            feats['p4_up_dn_skew5'] = float(np.mean(hs[-5:])) if hs else np.nan
            feats['p4_cs_mm_rank'] = mm_ranks.get(name, np.nan)
            feats['p4_mkt_vix_chg_1d'] = mkt_vix_chg_1d

            if feat_names is None:
                feat_names = sorted(feats.keys())

            X_rows.append([feats[k] for k in feat_names])
            meta.append((d, name))
            stock_names.append(name)

    return np.array(X_rows, dtype=float), meta, feat_names, stock_names
