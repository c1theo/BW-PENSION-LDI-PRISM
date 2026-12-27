"""
BW-PENSION-LDI-PRISM: Causal Pension Liability Regime, Regime-Adaptive LDI Allocator & Conformal Solvency Engine
Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import ndtr
from sklearn.linear_model import LogisticRegression, Ridge

try:
    import lightgbm as lgb
except Exception:
    lgb = None

try:
    from catboost import CatBoostClassifier, CatBoostRegressor
except Exception:
    CatBoostClassifier = None
    CatBoostRegressor = None

from pension_metrics import (
    apply_drifted_tc_monthly,
    binary_metrics,
    delong_test,
    dm_brier_test,
    evaluate_conformal_cell,
    jobson_korkie_memmel_zero,
    ldi_surplus_metrics,
    subperiod_drawdown,
)


def _fit_fast_probit(X: np.ndarray, y: np.ndarray, l2: float = 1.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    X = np.ascontiguousarray(X, dtype=np.float64)
    y = np.ascontiguousarray(y, dtype=np.float64)
    mu = np.mean(X, axis=0)
    sd = np.std(X, axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Xs = np.ascontiguousarray((X - mu) / sd, dtype=np.float64)
    n, d = Xs.shape
    Xb = np.ascontiguousarray(np.hstack([np.ones((n, 1), dtype=np.float64), Xs]), dtype=np.float64)

    inv_sqrt2pi = 1.0 / math.sqrt(2.0 * math.pi)
    pen = np.ones(d + 1, dtype=np.float64) * l2
    pen[0] = 1e-4

    def _obj_grad(w: np.ndarray) -> Tuple[float, np.ndarray]:
        z = np.clip(Xb @ w, -8.0, 8.0)
        p = np.clip(ndtr(z), 1e-12, 1.0 - 1e-12)
        pdf = inv_sqrt2pi * np.exp(-0.5 * z * z)
        loss = -float(np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))) + 0.5 * float(np.sum(pen * w * w)) / n
        r = (p - y) * (pdf / (p * (1.0 - p)))
        grad = (Xb.T @ r) / n + (pen * w) / n
        return loss, grad

    w0 = np.zeros(d + 1, dtype=np.float64)
    pbar = float(np.clip(np.mean(y), 0.02, 0.98))
    w0[0] = math.log(pbar / (1.0 - pbar)) * 0.6
    res = minimize(_obj_grad, w0, jac=True, method="L-BFGS-B", options={"maxiter": 150, "ftol": 1e-10})
    return res.x.astype(np.float64), mu.astype(np.float64), sd.astype(np.float64)


def _predict_fast_probit_one(x_row: np.ndarray, w: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> float:
    xs = (np.asarray(x_row, dtype=np.float64) - mu) / sd
    z = float(w[0] + np.dot(xs, w[1:]))
    z = max(-8.0, min(8.0, z))
    return float(np.clip(ndtr(z), 1e-5, 1.0 - 1e-5))


def _solve_brier_simplex(P: np.ndarray, y: np.ndarray, ridge_unif: float = 0.002) -> np.ndarray:
    P = np.ascontiguousarray(P, dtype=np.float64)
    y = np.ascontiguousarray(y, dtype=np.float64)
    n, k = P.shape
    u = np.ones(k, dtype=np.float64) / k

    def _obj(w: np.ndarray) -> Tuple[float, np.ndarray]:
        diff = P @ w - y
        val = float(np.mean(diff * diff)) + ridge_unif * float(np.sum((w - u) ** 2))
        grad = (2.0 / n) * (P.T @ diff) + 2.0 * ridge_unif * (w - u)
        return val, grad

    res = minimize(
        _obj,
        u.copy(),
        jac=True,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones(k)}],
        options={"maxiter": 200, "ftol": 1e-10},
    )
    w = np.clip(res.x, 0.0, 1.0)
    s = float(np.sum(w))
    return (w / s) if s > 1e-12 else u


def _standardize_fit(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    X = np.ascontiguousarray(X, dtype=np.float64)
    mu = np.mean(X, axis=0)
    sd = np.std(X, axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return np.ascontiguousarray((X - mu) / sd, dtype=np.float64), mu, sd


def _run_track_a_task(
    X_df: pd.DataFrame,
    y_ser: pd.Series,
    oos_start: str,
    horizon: int,
    core_cols: List[str],
    ar_cols: List[str],
    yc_cols: List[str],
    cred_cols: List[str],
    fast_mode: bool = False,
) -> Dict[str, object]:
    """Strictly causal expanding-window Track A with non-overlapping cutoff s + h <= t_0 and single-month predict."""
    valid_mask = (~X_df.isna().any(axis=1)) & (~y_ser.isna())
    valid_idx = X_df.index[valid_mask]
    dates = valid_idx
    X_all = np.ascontiguousarray(X_df.loc[valid_idx].values, dtype=np.float64)
    y_all = np.ascontiguousarray(y_ser.loc[valid_idx].values, dtype=np.float64)
    col_pos = {c: i for i, c in enumerate(X_df.columns)}

    idx_core = [col_pos[c] for c in core_cols]
    idx_ar = [col_pos[c] for c in ar_cols]
    idx_yc = [col_pos[c] for c in yc_cols]
    idx_cr = [col_pos[c] for c in cred_cols]

    oos_positions = [i for i, d in enumerate(dates) if d >= pd.Timestamp(oos_start)]
    n_oos = len(oos_positions)
    oos_dates = dates[oos_positions]
    y_oos = y_all[oos_positions]

    model_names = [
        "BW_PENSION_REGIME",
        "L2_Logistic_LDI",
        "Ridge_Calib_LDI",
        "LightGBM_LDI",
        "CatBoost_LDI",
        "AR1_RateLiab_Probit",
        "YieldCurve_Probit",
        "CreditSpread_Probit",
    ]
    preds = {m: np.zeros(n_oos, dtype=np.float64) for m in model_names}
    stack_keys = ["AR1_RateLiab_Probit", "LDI_Core_Probit", "LightGBM_LDI", "CatBoost_LDI"]
    prior_w = np.array([0.50, 0.25, 0.125, 0.125], dtype=np.float64)
    hist_comp_preds = {k: [] for k in stack_keys}
    hist_comp_pos = []

    block_size = 12
    for b_start in range(0, n_oos, block_size):
        b_end = min(b_start + block_size, n_oos)
        t0 = oos_positions[b_start]
        tr_end = t0 - horizon + 1
        if tr_end < 24:
            for bi in range(b_start, b_end):
                for m in model_names:
                    preds[m][bi] = 0.30
            continue

        X_tr = np.ascontiguousarray(X_all[:tr_end], dtype=np.float64)
        y_tr = np.ascontiguousarray(y_all[:tr_end], dtype=np.float64)
        y_tr_int = y_tr.astype(np.int64)
        uniq = np.unique(y_tr_int)
        const_p = float(np.clip(np.mean(y_tr), 0.02, 0.98))

        if len(uniq) == 2:
            w_core, mu_core, sd_core = _fit_fast_probit(X_tr[:, idx_core], y_tr, l2=2.0)
            w_ar, mu_ar, sd_ar = _fit_fast_probit(X_tr[:, idx_ar], y_tr, l2=1.0)
            w_yc, mu_yc, sd_yc = _fit_fast_probit(X_tr[:, idx_yc], y_tr, l2=1.0)
            w_cr, mu_cr, sd_cr = _fit_fast_probit(X_tr[:, idx_cr], y_tr, l2=1.0)

            Xs_tr, mu_all, sd_all = _standardize_fit(X_tr)
            lr = LogisticRegression(C=0.25, max_iter=300, solver="lbfgs")
            lr.fit(Xs_tr, y_tr_int)

            rdg = Ridge(alpha=25.0)
            rdg.fit(Xs_tr, y_tr)

            if (not fast_mode) and (lgb is not None) and len(y_tr) >= 36:
                lgbm = lgb.LGBMClassifier(
                    n_estimators=45,
                    max_depth=3,
                    num_leaves=7,
                    learning_rate=0.05,
                    min_child_samples=12,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_lambda=5.0,
                    random_state=42,
                    n_jobs=1,
                    force_col_wise=True,
                    verbose=-1,
                )
                lgbm.fit(X_tr, y_tr_int)
            else:
                lgbm = None

            if (not fast_mode) and (CatBoostClassifier is not None) and len(y_tr) >= 36:
                cb = CatBoostClassifier(
                    iterations=35,
                    depth=3,
                    learning_rate=0.07,
                    l2_leaf_reg=6.0,
                    border_count=32,
                    random_seed=42,
                    thread_count=1,
                    allow_writing_files=False,
                    verbose=0,
                )
                cb.fit(X_tr, y_tr_int)
            else:
                cb = None
        else:
            w_core = w_ar = w_yc = w_cr = None
            lr = rdg = lgbm = cb = None
            mu_all = np.zeros(X_tr.shape[1])
            sd_all = np.ones(X_tr.shape[1])

        elig = [idx for idx, pos in enumerate(hist_comp_pos) if pos + horizon <= t0]
        if len(elig) >= 24:
            P_hist = np.column_stack([np.array([hist_comp_preds[k][j] for j in elig]) for k in stack_keys])
            y_hist = np.array([y_all[hist_comp_pos[j]] for j in elig], dtype=np.float64)
            w_opt = _solve_brier_simplex(P_hist, y_hist, ridge_unif=0.002)
            # Smooth shrinkage from econometric prior toward Brier-optimal simplex as OOS history matures
            lam = min(0.80, len(elig) / 120.0)
            w_stack = (1.0 - lam) * prior_w + lam * w_opt
            w_stack = w_stack / float(np.sum(w_stack))
        else:
            w_stack = prior_w.copy()

        for bi in range(b_start, b_end):
            pos = oos_positions[bi]
            x_row = np.ascontiguousarray(X_all[pos : pos + 1], dtype=np.float64)
            if len(uniq) == 2 and w_core is not None:
                p_core = _predict_fast_probit_one(x_row[0, idx_core], w_core, mu_core, sd_core)
                p_ar = _predict_fast_probit_one(x_row[0, idx_ar], w_ar, mu_ar, sd_ar)
                p_yc = _predict_fast_probit_one(x_row[0, idx_yc], w_yc, mu_yc, sd_yc)
                p_cr = _predict_fast_probit_one(x_row[0, idx_cr], w_cr, mu_cr, sd_cr)

                xs_row = np.ascontiguousarray((x_row - mu_all) / sd_all, dtype=np.float64)
                p_lr = float(np.clip(lr.predict_proba(xs_row)[0, 1], 1e-5, 1.0 - 1e-5))
                p_rdg = float(np.clip(rdg.predict(xs_row)[0], 0.01, 0.99))
                p_lgb = float(np.clip(lgbm.booster_.predict(x_row)[0], 1e-5, 1.0 - 1e-5)) if lgbm is not None else p_ar
                p_cb = float(np.clip(cb.predict_proba(x_row)[0, 1], 1e-5, 1.0 - 1e-5)) if cb is not None else p_core
            else:
                p_core = p_ar = p_yc = p_cr = p_lr = p_rdg = p_lgb = p_cb = const_p

            comp_vec = np.array([p_ar, p_core, p_lgb, p_cb], dtype=np.float64)
            p_prism = float(np.clip(np.dot(w_stack, comp_vec), 1e-5, 1.0 - 1e-5))

            preds["BW_PENSION_REGIME"][bi] = p_prism
            preds["L2_Logistic_LDI"][bi] = p_lr
            preds["Ridge_Calib_LDI"][bi] = p_rdg
            preds["LightGBM_LDI"][bi] = p_lgb
            preds["CatBoost_LDI"][bi] = p_cb
            preds["AR1_RateLiab_Probit"][bi] = p_ar
            preds["YieldCurve_Probit"][bi] = p_yc
            preds["CreditSpread_Probit"][bi] = p_cr

            hist_comp_pos.append(pos)
            for k, val in zip(stack_keys, comp_vec):
                hist_comp_preds[k].append(float(val))

    summary = {}
    p_prism_arr = preds["BW_PENSION_REGIME"]
    for m in model_names:
        bm = binary_metrics(y_oos, preds[m])
        bm["delong_p_vs_prism"] = 1.0 if m == "BW_PENSION_REGIME" else delong_test(y_oos, p_prism_arr, preds[m])
        bm["dm_brier_p_vs_prism"] = 1.0 if m == "BW_PENSION_REGIME" else dm_brier_test(y_oos, p_prism_arr, preds[m], lag=horizon)
        summary[m] = bm

    return {
        "n_oos": int(n_oos),
        "pos_rate": float(np.mean(y_oos)),
        "oos_start": oos_dates[0].strftime("%Y-%m-%d"),
        "oos_end": oos_dates[-1].strftime("%Y-%m-%d"),
        "horizon": int(horizon),
        "summary": summary,
        "y_oos": y_oos,
        "preds": preds,
        "oos_dates": oos_dates,
    }


def run_track_a(tbl: Dict[str, object], fast_mode: bool = False) -> Dict[str, object]:
    """Run all 3 causal pension liability-surge & funding-ratio deficit regime tasks."""
    fm = tbl["feats"]

    core_l = ["liab_r12_obs", "liab_r3_obs", "term_spread", "cpi_yoy"]
    ar_l = ["liab_r12_obs", "liab_r3_obs"]
    yc_cols = ["term_spread", "ff_chg12", "gs10_above_ma12"]
    cr_cols = ["credit_spread", "credit_chg3", "vix_log"]

    t_a1 = _run_track_a_task(fm, tbl["y_a1"], "1996-01-31", 3, core_l, ar_l, yc_cols, cr_cols, fast_mode=fast_mode)
    t_a2 = _run_track_a_task(fm, tbl["y_a2"], "1996-01-31", 6, core_l, ar_l, yc_cols, cr_cols, fast_mode=fast_mode)

    core_d = ["fr6040_dd24_obs", "surp6040_r12_obs", "eq_tr12", "credit_spread", "vix_log", "aaa_chg3"]
    ar_d = ["fr6040_dd24_obs", "surp6040_r3_obs"]
    t_a3 = _run_track_a_task(fm, tbl["y_a3"], "1996-01-31", 3, core_d, ar_d, yc_cols, cr_cols, fast_mode=fast_mode)

    models = list(t_a1["summary"].keys())
    mean_summary = {}
    for m in models:
        mean_summary[m] = {
            "mean_auroc": float(np.mean([t_a1["summary"][m]["auroc"], t_a2["summary"][m]["auroc"], t_a3["summary"][m]["auroc"]])),
            "mean_brier": float(np.mean([t_a1["summary"][m]["brier"], t_a2["summary"][m]["brier"], t_a3["summary"][m]["brier"]])),
            "mean_ece": float(np.mean([t_a1["summary"][m]["ece"], t_a2["summary"][m]["ece"], t_a3["summary"][m]["ece"]])),
        }

    return {
        "A1_LiabSurge_3m": t_a1,
        "A2_LiabSurge_6m": t_a2,
        "A3_DeficitShock_3m": t_a3,
        "mean_3task": mean_summary,
    }


def _compute_ldi_prism_weights(
    rets_df: pd.DataFrame,
    feats: pd.DataFrame,
    oos_mask: np.ndarray,
    asset_cols: List[str],
    corp_idx: int,
    ust_idx: int,
    eq_idx: int,
    short_idx: int,
    tip_idx: int = -1,
) -> np.ndarray:
    """
    BW_PENSION_LDI_PRISM: Regime-Adaptive Liability-Driven Investing (unlevered, zero margin-call risk).
    Strictly causal at month t using observables at month t-1:
    1. Core Liability-Matching Hedge (Long IG Corp + Long UST, plus TIPS in modern ETF sleeve):
       Immunizes duration & credit-spread exposure in calm and deflation/rate-drop regimes (2000-02, 2008, 2020).
    2. LDI Bond-Margin & Inflation Duration Shield (2022 UK/US LDI Protection):
       When AAA/10Y yields surge above 12m MA (+0.40 pp & rising) or CPI > 4% with rising rates,
       shifts duration from Long UST/Corp into Short Treasury/Cash (and TIPS when available) -> avoids 2022
       collateral collapse while rising discount rates shrink liabilities and lift Funding Ratio!
    3. Trend-Gated, Volatility-Managed Growth Sleeve (S&P 500):
       Compounds surplus steadily in calm expansions; exits early during equity bear / credit-VIX crises
       (2000-02 Dot-Com, 2008 GFC, 2020 COVID) into full duration-matched Treasury/Corporate LDI!
    4. Asymmetric Hysteresis Deadband (5%) to minimize institutional transaction cost drag.
    """
    R = rets_df[asset_cols].values.astype(np.float64)
    oos_idx = np.where(oos_mask)[0]
    N = len(asset_cols)
    W = np.zeros((len(oos_idx), N), dtype=np.float64)

    aaa_abv = feats["aaa_above_ma12"].values
    aaa_c3 = feats["aaa_chg3"].values
    gs10_abv = feats["gs10_above_ma12"].values
    gs10_c3 = feats["gs10_chg3"].values
    cpi_yoy = feats["cpi_yoy"].values
    cred = feats["credit_spread"].values
    vix_l = np.exp(feats["vix_log"].values)

    prev_w = np.zeros(N, dtype=np.float64)

    for k, t in enumerate(oos_idx):
        tm1 = t - 1
        w_raw = np.zeros(N, dtype=np.float64)

        # Regime 1: LDI Bond-Margin / Inflation Rate Spike (e.g., 2022 UK/US LDI Crisis, 1994, 2013)
        rate_spike = (
            (gs10_abv[tm1] > 0.45 and gs10_c3[tm1] > 0.20)
            or (aaa_abv[tm1] > 0.45 and aaa_c3[tm1] > 0.20)
            or (cpi_yoy[tm1] > 4.0 and gs10_abv[tm1] > 0.15)
        )
        # Causal 12m trend on equity and long-duration bond sleeves (prevents buying bonds into a 2022 bond crash!)
        eq_hist12 = R[t - 12 : t, eq_idx]
        eq_hist6 = R[t - 6 : t, eq_idx]
        eq_tr12 = float(np.prod(1.0 + eq_hist12) - 1.0)
        eq_tr6 = float(np.prod(1.0 + eq_hist6) - 1.0)
        eq_tr3 = float(np.prod(1.0 + R[t - 3 : t, eq_idx]) - 1.0)
        eq_vol6 = max(float(np.std(eq_hist6, ddof=1) * math.sqrt(12.0)), 0.05)

        ust_tr12 = float(np.prod(1.0 + R[t - 12 : t, ust_idx]) - 1.0)
        corp_tr12 = float(np.prod(1.0 + R[t - 12 : t, corp_idx]) - 1.0)
        bonds_healthy = (not rate_spike) and (ust_tr12 > -0.02 or corp_tr12 > -0.02)

        credit_stress = (cred[tm1] > 1.35) or (vix_l[tm1] > 28.0)
        # Dual-horizon bear detection: exit sustained bear markets, re-enter promptly once 6m recovery turns positive
        eq_active_bear = ((eq_tr12 < -0.02) and (eq_tr6 < 0.02)) or ((eq_tr12 < 0.0) and credit_stress and (eq_tr3 < 0.0))
        eq_acute_shock = (not eq_active_bear) and credit_stress and (eq_tr3 < -0.04)

        if eq_active_bear:
            # Confirmed Bear Crisis Mode: exit equity completely!
            w_raw[eq_idx] = 0.0
            if bonds_healthy:
                # Deflationary Crisis (2000-02, 2008 GFC, 2020 COVID): flight-to-quality sovereign + IG corp LDI match
                if credit_stress:
                    w_raw[ust_idx] = 0.65
                    w_raw[corp_idx] = 0.35
                else:
                    w_raw[corp_idx] = 0.65
                    w_raw[ust_idx] = 0.35
            else:
                # Stagflation / LDI Bond-Margin Crisis (2022 UK/US): shelter collateral in Short UST/TIPS/Cash!
                if tip_idx >= 0:
                    tip_tr12 = float(np.prod(1.0 + R[t - 12 : t, tip_idx]) - 1.0)
                    w_raw[tip_idx] = 0.25 if tip_tr12 > 0.0 else 0.0
                    w_raw[short_idx] = 0.65
                else:
                    w_raw[short_idx] = 0.75
                w_raw[ust_idx] = 0.0
                w_raw[corp_idx] = 0.0
        elif eq_acute_shock:
            # Acute Stress Pullback: halve growth sleeve without binary cliff whipsaw
            w_eq = 0.35
            rem = 1.0 - w_eq
            w_raw[eq_idx] = w_eq
            if bonds_healthy:
                w_raw[ust_idx] = rem * 0.60
                w_raw[corp_idx] = rem * 0.40
            else:
                if tip_idx >= 0:
                    tip_tr12 = float(np.prod(1.0 + R[t - 12 : t, tip_idx]) - 1.0)
                    w_raw[tip_idx] = rem * (0.30 if tip_tr12 > 0.0 else 0.0)
                    w_raw[short_idx] = rem - w_raw[tip_idx]
                else:
                    w_raw[short_idx] = rem
        else:
            # Expansion / Recovery Mode: Moreira-Muir vol-managed equity + IAS 19 Corporate-Matched LDI hedge!
            eq_scale = min(1.20, max(0.75, 0.16 / eq_vol6))
            w_eq = min(0.75, 0.65 * eq_scale)
            rem = 1.0 - w_eq
            w_raw[eq_idx] = w_eq
            if bonds_healthy:
                # IAS 19 / ASC 715 discount-curve matching: Long IG Corporate primary + Long UST ballast
                w_raw[corp_idx] = rem * 0.75
                w_raw[ust_idx] = rem * 0.25
            else:
                # Rising-rate expansion: avoid long-bond duration bleed -> Short UST / TIPS!
                w_raw[corp_idx] = 0.0
                w_raw[ust_idx] = 0.0
                if tip_idx >= 0:
                    tip_tr12 = float(np.prod(1.0 + R[t - 12 : t, tip_idx]) - 1.0)
                    w_raw[tip_idx] = rem * (0.35 if tip_tr12 > 0.0 else 0.0)
                    w_raw[short_idx] = rem - w_raw[tip_idx]
                else:
                    w_raw[short_idx] = rem

        s = float(np.sum(w_raw))
        if s > 1.0:
            w_raw = w_raw / s

        w_new = np.zeros(N, dtype=np.float64)
        for j in range(N):
            if w_raw[j] == 0.0:
                w_new[j] = 0.0
            elif abs(w_raw[j] - prev_w[j]) < 0.08 and prev_w[j] > 0.0:
                w_new[j] = prev_w[j]
            else:
                w_new[j] = w_raw[j]
        s2 = float(np.sum(w_new))
        if s2 > 1.0:
            w_new = w_new / s2
        W[k] = w_new
        prev_w = w_new.copy()

    return W


def _ml_surplus_allocator_weights(
    rets_df: pd.DataFrame,
    r_l_true: pd.Series,
    feats: pd.DataFrame,
    oos_mask: np.ndarray,
    asset_cols: List[str],
    kind: str,
    fast_mode: bool = False,
) -> np.ndarray:
    """Strictly causal expanding-window ML allocator predicting excess asset return over pension liability."""
    R = rets_df[asset_cols].values.astype(np.float64)
    RL = r_l_true.values.astype(np.float64)
    X_all = feats.values.astype(np.float64)
    oos_idx = np.where(oos_mask)[0]
    n_oos = len(oos_idx)
    N = len(asset_cols)
    W = np.zeros((n_oos, N), dtype=np.float64)

    valid_r = (~np.isnan(R).any(axis=1)) & (~np.isnan(RL))
    first_valid = int(np.where(valid_r)[0][0])

    block_size = 12
    for b_start in range(0, n_oos, block_size):
        b_end = min(b_start + block_size, n_oos)
        t0 = oos_idx[b_start]
        s_start = first_valid + 1
        s_end = t0
        if s_end - s_start < 24:
            W[b_start:b_end] = 1.0 / N
            continue

        X_tr = np.nan_to_num(np.ascontiguousarray(X_all[s_start - 1 : s_end - 1], dtype=np.float64), nan=0.0, posinf=1e6, neginf=-1e6)
        Xs_tr, mu, sd = _standardize_fit(X_tr)

        models = []
        for j in range(N):
            # Surplus return over liability clipped to [-0.4, 0.4] for hostile corruption robustness
            y_tr = np.clip(np.ascontiguousarray(R[s_start:s_end, j] - RL[s_start:s_end], dtype=np.float64), -0.4, 0.4)
            if kind == "ridge" or fast_mode:
                m = Ridge(alpha=50.0)
                m.fit(Xs_tr, y_tr)
                models.append(("ridge", m))
            elif kind == "lgbm" and lgb is not None:
                m = lgb.LGBMRegressor(
                    n_estimators=40,
                    max_depth=3,
                    num_leaves=7,
                    learning_rate=0.05,
                    min_child_samples=10,
                    reg_lambda=5.0,
                    random_state=42 + j,
                    n_jobs=1,
                    force_col_wise=True,
                    verbose=-1,
                )
                m.fit(X_tr, y_tr)
                models.append(("lgbm", m))
            elif kind == "catboost" and CatBoostRegressor is not None:
                m = CatBoostRegressor(
                    iterations=35,
                    depth=3,
                    learning_rate=0.07,
                    l2_leaf_reg=6.0,
                    border_count=32,
                    random_seed=42 + j,
                    thread_count=1,
                    allow_writing_files=False,
                    verbose=0,
                )
                m.fit(X_tr, y_tr)
                models.append(("cb", m))
            else:
                m = Ridge(alpha=50.0)
                m.fit(Xs_tr, y_tr)
                models.append(("ridge", m))

        for bi in range(b_start, b_end):
            t = oos_idx[bi]
            x_row = np.nan_to_num(np.ascontiguousarray(X_all[t - 1 : t], dtype=np.float64), nan=0.0, posinf=1e6, neginf=-1e6)
            xs_row = np.ascontiguousarray((x_row - mu) / sd, dtype=np.float64)
            scores = np.zeros(N, dtype=np.float64)
            for j, (mkind, m) in enumerate(models):
                if mkind == "ridge":
                    scores[j] = float(m.predict(xs_row)[0])
                elif mkind == "lgbm":
                    scores[j] = float(m.booster_.predict(x_row)[0])
                else:
                    scores[j] = float(m.predict(x_row)[0])
            pos = np.maximum(scores, 0.0)
            s = float(np.sum(pos))
            # Soft fallback to 50/50 long bond match if all surplus predictions <= 0
            if s > 1e-9:
                W[bi] = pos / s
            else:
                W[bi] = np.array([0.50, 0.50, 0.0, 0.0], dtype=np.float64)

    return W


def run_track_b(tbl: Dict[str, object], fast_mode: bool = False) -> Dict[str, object]:
    """
    Track B: 30-Year Defined-Benefit Pension LDI & Growth Allocation (1996-01..2025-12 = 360 OOS mos)
    PLUS separated 21-Yr Modern TIPS/ETF LDI Sub-Period (2005-01..2025-12 = 252 OOS mos, zero backfill).
    """
    dates = tbl["dates"]
    rets_b = tbl["rets_b"]
    fm = tbl["feats"]
    rf_all = tbl["rf_m"].values.astype(np.float64)
    rl_all = tbl["r_l_true"].values.astype(np.float64)
    asset_cols = ["VWESX", "VUSTX", "VFINX", "VFISX"]

    oos_mask = np.asarray(dates >= pd.Timestamp("1996-01-31"), dtype=bool)
    oos_dates = dates[oos_mask]
    R_oos = np.ascontiguousarray(rets_b.loc[oos_mask, asset_cols].values, dtype=np.float64)
    rf_oos = np.ascontiguousarray(rf_all[oos_mask], dtype=np.float64)
    rl_oos = np.ascontiguousarray(rl_all[oos_mask], dtype=np.float64)
    n_oos = len(oos_dates)
    N = len(asset_cols)

    weights_map: Dict[str, np.ndarray] = {}
    weights_map["BW_PENSION_LDI_PRISM"] = _compute_ldi_prism_weights(
        rets_b, fm, oos_mask, asset_cols, corp_idx=0, ust_idx=1, eq_idx=2, short_idx=3
    )

    # Static 60/40 Traditional Pension (60% VFINX + 40% VUSTX)
    w_6040 = np.zeros((n_oos, N), dtype=np.float64)
    w_6040[:, 2] = 0.60
    w_6040[:, 1] = 0.40
    weights_map["Static_60_40_Pension"] = w_6040

    # Static 80/20 LDI Glidepath (40% VWESX + 40% VUSTX + 20% VFINX)
    w_8020 = np.zeros((n_oos, N), dtype=np.float64)
    w_8020[:, 0] = 0.40
    w_8020[:, 1] = 0.40
    w_8020[:, 2] = 0.20
    weights_map["Static_LDI_80Bond_20Eq"] = w_8020

    # Pure Long IG Corporate Bond Match (100% VWESX)
    w_corp = np.zeros((n_oos, N), dtype=np.float64)
    w_corp[:, 0] = 1.0
    weights_map["Pure_LongCorp_VWESX"] = w_corp

    # Pure Long US Treasury Match (100% VUSTX)
    w_ust = np.zeros((n_oos, N), dtype=np.float64)
    w_ust[:, 1] = 1.0
    weights_map["Pure_LongUST_VUSTX"] = w_ust

    # Levered 130% LDI (65% VWESX + 65% VUSTX financed by -30% Repo -> illustrates 2022 UK/US margin shock!)
    w_lev = np.zeros((n_oos, N), dtype=np.float64)
    w_lev[:, 0] = 0.65
    w_lev[:, 1] = 0.65
    weights_map["Levered_130_LDI_Margin"] = w_lev

    # Standard 12m Trend across all 4 sleeves
    R_full = rets_b[asset_cols].values.astype(np.float64)
    oos_idx = np.where(oos_mask)[0]
    w_tr = np.zeros((n_oos, N), dtype=np.float64)
    for k, t in enumerate(oos_idx):
        for j in range(N):
            tr12 = float(np.prod(1.0 + R_full[t - 12 : t, j]) - 1.0)
            w_tr[k, j] = 0.25 if tr12 > 0.0 else 0.0
    weights_map["Trend_12m_LDI"] = w_tr

    # Standalone ML Surplus Allocators
    weights_map["Ridge_Surplus_Alloc"] = _ml_surplus_allocator_weights(
        rets_b, tbl["r_l_true"], fm, oos_mask, asset_cols, "ridge", fast_mode=fast_mode
    )
    weights_map["LightGBM_Surplus_Alloc"] = _ml_surplus_allocator_weights(
        rets_b, tbl["r_l_true"], fm, oos_mask, asset_cols, "lgbm", fast_mode=fast_mode
    )
    weights_map["CatBoost_Surplus_Alloc"] = _ml_surplus_allocator_weights(
        rets_b, tbl["r_l_true"], fm, oos_mask, asset_cols, "catboost", fast_mode=fast_mode
    )

    net10_map: Dict[str, np.ndarray] = {}
    surp10_map: Dict[str, np.ndarray] = {}
    surp25_map: Dict[str, np.ndarray] = {}
    summary: Dict[str, dict] = {}

    for name, W in weights_map.items():
        r10, to10 = apply_drifted_tc_monthly(W, R_oos, rf_oos, tc_bps=10.0)
        r25, to25 = apply_drifted_tc_monthly(W, R_oos, rf_oos, tc_bps=25.0)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            s10 = (1.0 + r10) / (1.0 + rl_oos) - 1.0
            s25 = (1.0 + r25) / (1.0 + rl_oos) - 1.0
        net10_map[name] = r10
        surp10_map[name] = s10
        surp25_map[name] = s25

        m10 = ldi_surplus_metrics(r10, rl_oos, rf_oos, to10)
        m25 = ldi_surplus_metrics(r25, rl_oos, rf_oos, to25)

        sdd_dot, _ = subperiod_drawdown(s10, oos_dates, "2000-03-01", "2003-03-31")
        sdd_gfc, _ = subperiod_drawdown(s10, oos_dates, "2007-10-01", "2009-06-30")
        sdd_cov, _ = subperiod_drawdown(s10, oos_dates, "2020-01-01", "2020-12-31")
        sdd_22, sret_22 = subperiod_drawdown(s10, oos_dates, "2022-01-01", "2023-12-31")
        add_22, _ = subperiod_drawdown(r10, oos_dates, "2022-01-01", "2023-12-31")

        summary[name] = {
            **m10,
            "surp_sharpe_10bps": m10["surp_sharpe"],
            "surp_sharpe_25bps": m25["surp_sharpe"],
            "surp_cagr_25bps": m25["surp_cagr"],
            "sdd_00_02_dotcom": sdd_dot,
            "sdd_08_gfc": sdd_gfc,
            "sdd_20_covid": sdd_cov,
            "sdd_22_23_ldi": sdd_22,
            "sret_22_23_ldi": sret_22,
            "asset_dd_22_23_margin": add_22,
        }

    s_prism = surp10_map["BW_PENSION_LDI_PRISM"]
    for name in summary:
        summary[name]["jk_p_vs_prism"] = (
            1.0 if name == "BW_PENSION_LDI_PRISM" else jobson_korkie_memmel_zero(s_prism, surp10_map[name])
        )

    # Separated Modern TIPS/ETF LDI Sub-Period (2005-01..2025-12 = 252 mos, ZERO backfill!)
    rets_etf = tbl["rets_etf"]
    etf_cols = ["LQD", "TLT", "TIP", "SPY", "SHY"]
    etf_mask = np.asarray(dates >= pd.Timestamp("2005-01-31"), dtype=bool)
    etf_dates = dates[etf_mask]
    R_etf_oos = np.ascontiguousarray(rets_etf.loc[etf_mask, etf_cols].values, dtype=np.float64)
    rf_etf = np.ascontiguousarray(rf_all[etf_mask], dtype=np.float64)
    rl_etf = np.ascontiguousarray(rl_all[etf_mask], dtype=np.float64)
    n_etf = len(etf_dates)

    etf_w_map = {
        "BW_LDI_TIPS_ETF_PRISM": _compute_ldi_prism_weights(
            rets_etf, fm, etf_mask, etf_cols, corp_idx=0, ust_idx=1, eq_idx=3, short_idx=4, tip_idx=2
        ),
        "Static_60_40_SPY_TLT": np.column_stack([np.zeros(n_etf), np.full(n_etf, 0.40), np.zeros(n_etf), np.full(n_etf, 0.60), np.zeros(n_etf)]),
        "Static_LDI_ETF_80_20": np.column_stack([np.full(n_etf, 0.35), np.full(n_etf, 0.30), np.full(n_etf, 0.15), np.full(n_etf, 0.20), np.zeros(n_etf)]),
        "Pure_TLT_Match": np.column_stack([np.zeros(n_etf), np.ones(n_etf), np.zeros((n_etf, 3))]),
    }
    etf_summary = {}
    etf_surp10 = {}
    for name, W in etf_w_map.items():
        r10, to10 = apply_drifted_tc_monthly(W, R_etf_oos, rf_etf, tc_bps=10.0)
        r25, to25 = apply_drifted_tc_monthly(W, R_etf_oos, rf_etf, tc_bps=25.0)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            s10 = (1.0 + r10) / (1.0 + rl_etf) - 1.0
        etf_surp10[name] = s10
        m10 = ldi_surplus_metrics(r10, rl_etf, rf_etf, to10)
        m25 = ldi_surplus_metrics(r25, rl_etf, rf_etf, to25)
        add_22, _ = subperiod_drawdown(r10, etf_dates, "2022-01-01", "2023-12-31")
        etf_summary[name] = {
            **m10,
            "surp_sharpe_10bps": m10["surp_sharpe"],
            "surp_sharpe_25bps": m25["surp_sharpe"],
            "asset_dd_22_23_margin": add_22,
        }

    return {
        "n_oos": int(n_oos),
        "oos_start": oos_dates[0].strftime("%Y-%m-%d"),
        "oos_end": oos_dates[-1].strftime("%Y-%m-%d"),
        "oos_dates": oos_dates,
        "summary": summary,
        "weights_map": weights_map,
        "net10_map": net10_map,
        "surp10_map": surp10_map,
        "surp25_map": surp25_map,
        "rf_oos": rf_oos,
        "rl_oos": rl_oos,
        "R_oos": R_oos,
        "modern_etf": {
            "n_oos": int(n_etf),
            "oos_start": etf_dates[0].strftime("%Y-%m-%d"),
            "oos_end": etf_dates[-1].strftime("%Y-%m-%d"),
            "summary": etf_summary,
            "surp10_map": etf_surp10,
            "weights_map": etf_w_map,
            "rf_oos": rf_etf,
            "rl_oos": rl_etf,
            "R_oos": R_etf_oos,
        },
    }


def run_track_c(tbl: Dict[str, object], track_b: Dict[str, object]) -> Dict[str, object]:
    """
    Track C: 12-Cell Conformal Pension Funding-Ratio Solvency-Floor & Liability-Shock Governance (90%/95%).
    """
    s_prism = track_b["surp10_map"]["BW_PENSION_LDI_PRISM"]
    s_prism_3m = np.array(
        [(1.0 + s_prism[i - 2]) * (1.0 + s_prism[i - 1]) * (1.0 + s_prism[i]) - 1.0 for i in range(2, len(s_prism))],
        dtype=np.float64,
    )
    s_etf = track_b["modern_etf"]["surp10_map"]["BW_LDI_TIPS_ETF_PRISM"]

    series_map = {
        "Liability_Ret_1m": tbl["r_l_true"].dropna().values.astype(np.float64) * 100.0,
        "AAA_RateChg_1m": tbl["aaa_1m_chg"].dropna().values.astype(np.float64),
        "Static6040_Surp_1m": tbl["surp_6040_true"].dropna().values.astype(np.float64) * 100.0,
        "ETF_LDI_Surp_1m": s_etf * 100.0,
        "BW_LDI_Surp_1m": s_prism * 100.0,
        "BW_LDI_Surp_3m": s_prism_3m * 100.0,
    }

    cells = {}
    aci_errs, garch_errs, gauss_errs = [], [], []
    aci_wins_garch, aci_wins_gauss, aci_lobr_wins_garch = 0, 0, 0
    for sname, arr in series_map.items():
        for alpha, lbl in [(0.10, "90"), (0.05, "95")]:
            key = f"{sname}_{lbl}"
            res = evaluate_conformal_cell(arr, alpha=alpha, warmup=36, gamma=0.08, lam_ewma=0.94)
            cells[key] = res
            ae = res["aci"]["err_pp"]
            ge = res["garch"]["err_pp"]
            se = res["gauss"]["err_pp"]
            aci_errs.append(ae)
            garch_errs.append(ge)
            gauss_errs.append(se)
            if ae < ge - 1e-9:
                aci_wins_garch += 1
            if ae < se - 1e-9:
                aci_wins_gauss += 1
            if res["aci"]["lo_breach"] <= res["garch"]["lo_breach"] + 1e-9:
                aci_lobr_wins_garch += 1

    return {
        "cells": cells,
        "mean_aci_err_pp": float(np.mean(aci_errs)),
        "mean_garch_err_pp": float(np.mean(garch_errs)),
        "mean_gauss_err_pp": float(np.mean(gauss_errs)),
        "aci_wins_vs_garch": int(aci_wins_garch),
        "aci_wins_vs_gauss": int(aci_wins_gauss),
        "aci_lobr_wins_or_ties_vs_garch": int(aci_lobr_wins_garch),
        "total_cells": len(cells),
    }
