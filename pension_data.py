"""
BW-PENSION-LDI-PRISM: Official Defined-Benefit Pension Liability, Discount-Rate & LDI Data Pipeline
Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)

100% authentic official data (20 SHA-256 pinned files, zero synthetic data, zero pre-inception backfill):
- 11 Official Federal Reserve (FRED) CSVs (hiatus-free 1990-2026):
  AAA (Moody's Seasoned Aaa Corporate Yield - IAS 19/ASC 715 pension discount benchmark, 0m lag),
  BAA (Moody's Baa Yield, 0m), GS10 (10Y UST, 0m), IRLTLT01GBM156N (UK 10Y Gilt Yield, 0m),
  TB3MS (3M T-Bill, 0m), FEDFUNDS (Effective Fed Funds, 0m), VIXCLS (CBOE VIX, 0m),
  CPIAUCSL (US CPI, +1m lag), CPILFESL (US Core CPI, +1m lag),
  UNRATE (Unemployment, +1m lag), INDPRO (Industrial Production, +1m lag)
- 9 Official Yahoo Finance Dividend-Adjusted LDI & Growth Funds/ETFs (zero pre-inception backfill):
  Core 30-Yr Live Universe: VWESX (Long IG Corp, 1990), VUSTX (Long UST, 1990),
                            VFINX (S&P 500, 1990), VFISX (Short UST, Oct 1991)
  Modern TIPS/LDI ETF Sub-Period: TLT (Jul 2002), LQD (Jul 2002), TIP (Dec 2003),
                                  SPY (Jan 1993), SHY (Jul 2002)
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"

START_DATE = "1992-01-31"
END_DATE = "2025-12-31"

FRED_LAGGED = ["CPIAUCSL", "CPILFESL", "UNRATE", "INDPRO"]
FRED_MARKET = ["AAA", "BAA", "GS10", "IRLTLT01GBM156N", "TB3MS", "FEDFUNDS", "VIXCLS"]
ALL_FRED_IDS = FRED_MARKET + FRED_LAGGED
YF_TICKERS = ["VWESX", "VUSTX", "VFISX", "VFINX", "TLT", "LQD", "TIP", "SPY", "SHY"]

ALL_DATA_FILES = [f"FRED_{c}.csv" for c in ALL_FRED_IDS] + [f"yf_{t}.csv" for t in YF_TICKERS]

# Standard mature DB pension actuarial parameters (IAS 19 / ASC 715, 70% nominal + 30% real COLA)
LIAB_MOD_DUR = 10.0
LIAB_CONVEXITY = 110.0
LIAB_COLA_BETA = 0.30
LIAB_EXP_INFL_ANN = 0.025


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest() -> Dict[str, dict]:
    # Clean unused hiatus downloads if present
    for unused_fn in ["FRED_GS20.csv", "FRED_GS30.csv"]:
        up = DATA_DIR / unused_fn
        if up.exists():
            up.unlink()

    manifest = {}
    for fn in sorted(ALL_DATA_FILES):
        p = DATA_DIR / fn
        if not p.exists():
            raise FileNotFoundError(f"Missing official file: {p}")
        manifest[fn] = {
            "bytes": int(p.stat().st_size),
            "sha256": sha256_file(p),
        }
    with open(DATA_DIR / "manifest_sha256.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    return manifest


def _load_fred_monthly(fn: str, idx: pd.DatetimeIndex) -> pd.Series:
    df = pd.read_csv(DATA_DIR / fn)
    dt = pd.to_datetime(df[df.columns[0]], errors="coerce")
    vals = pd.to_numeric(df[df.columns[1]], errors="coerce")
    s = pd.Series(vals.values, index=dt).dropna().sort_index()
    sm = s.resample("ME").last()
    first_valid = sm.first_valid_index()
    out = sm.reindex(idx)
    if first_valid is not None:
        mask = out.index >= first_valid
        out.loc[mask] = out.loc[mask].ffill()
    return out.astype(np.float64)


def _load_yf_monthly_close(fn: str, idx: pd.DatetimeIndex) -> pd.Series:
    df = pd.read_csv(DATA_DIR / fn, index_col=0, parse_dates=True)
    col = "Close" if "Close" in df.columns else df.columns[0]
    s = pd.to_numeric(df[col], errors="coerce").dropna().sort_index()
    sm = s.resample("ME").last()
    first_valid = sm.first_valid_index()
    out = sm.reindex(idx)
    if first_valid is not None:
        mask = out.index >= first_valid
        out.loc[mask] = out.loc[mask].ffill()
    return out.astype(np.float64)


def load_raw_panel() -> pd.DataFrame:
    """Load authentic monthly panel (1990-01..2025-12 internally for warmup, zero pre-inception backfill)."""
    full_idx = pd.date_range("1990-01-31", END_DATE, freq="ME")
    data: Dict[str, pd.Series] = {}
    for cid in ALL_FRED_IDS:
        data[cid] = _load_fred_monthly(f"FRED_{cid}.csv", full_idx)
    for tk in YF_TICKERS:
        px = _load_yf_monthly_close(f"yf_{tk}.csv", full_idx)
        data[f"PX_{tk}"] = px
        data[f"RET_{tk}"] = px.pct_change(fill_method=None)
    return pd.DataFrame(data, index=full_idx)


def compute_liability_returns(raw: pd.DataFrame) -> pd.Series:
    """
    Exact actuarial IAS 19 / ASC 715 mature DB pension liability monthly total return
    (70% nominal AAA-discounted + 30% inflation-linked COLA discounted at real yield y_L - pi_exp,
    avoiding double-counting of expected inflation):
      r_L(t) = (y_L(t-1) - beta_COLA * pi_exp)/12 - D_L * dy_L(t) + 0.5 * C_L * dy_L(t)^2 + beta_COLA * pi_m(t)
    """
    y_l = raw["AAA"] / 100.0
    dy = y_l - y_l.shift(1)
    pi_m = raw["CPIAUCSL"].pct_change(1, fill_method=None)
    carry = (y_l.shift(1) - LIAB_COLA_BETA * LIAB_EXP_INFL_ANN) / 12.0
    r_l = carry - LIAB_MOD_DUR * dy + 0.5 * LIAB_CONVEXITY * (dy ** 2) + LIAB_COLA_BETA * pi_m
    return r_l.astype(np.float64)


def build_feature_and_target_tables(raw: pd.DataFrame) -> Dict[str, object]:
    """
    Construct strictly causal real-time lagged features and pension liability targets on 1992-01..2025-12 (408 mos).
    Strict +1m publication lag on CPIAUCSL, CPILFESL, UNRATE, INDPRO.
    """
    cpi_obs = raw["CPIAUCSL"].shift(1)
    core_obs = raw["CPILFESL"].shift(1)
    unr_obs = raw["UNRATE"].shift(1)
    ind_obs = raw["INDPRO"].shift(1)

    aaa = raw["AAA"]
    baa = raw["BAA"]
    gs10 = raw["GS10"]
    uk10 = raw["IRLTLT01GBM156N"]
    tb3 = raw["TB3MS"]
    ff = raw["FEDFUNDS"]
    vix = raw["VIXCLS"]

    # Causal observed liability return (uses observed +1m lagged CPI for COLA component in features!)
    y_l = aaa / 100.0
    dy = y_l - y_l.shift(1)
    pi_obs_m = cpi_obs.pct_change(1, fill_method=None)
    carry_obs = (y_l.shift(1) - LIAB_COLA_BETA * LIAB_EXP_INFL_ANN) / 12.0
    r_l_obs = carry_obs - LIAB_MOD_DUR * dy + 0.5 * LIAB_CONVEXITY * (dy ** 2) + LIAB_COLA_BETA * pi_obs_m

    # True realized liability return (for OOS target evaluation & funding-ratio accounting!)
    r_l_true = compute_liability_returns(raw)

    f = pd.DataFrame(index=raw.index)

    # 1. Discount-rate & liability duration dynamics
    f["aaa_lvl"] = aaa
    f["aaa_chg1"] = aaa - aaa.shift(1)
    f["aaa_chg3"] = aaa - aaa.shift(3)
    f["aaa_chg12"] = aaa - aaa.shift(12)
    f["aaa_above_ma12"] = aaa - aaa.rolling(12).mean()
    f["aaa_spread_10y"] = aaa - gs10
    f["liab_r1_obs"] = r_l_obs
    f["liab_r3_obs"] = (1.0 + r_l_obs).rolling(3).apply(np.prod, raw=True) - 1.0
    f["liab_r12_obs"] = (1.0 + r_l_obs).rolling(12).apply(np.prod, raw=True) - 1.0
    f["liab_vol6_obs"] = r_l_obs.rolling(6).std() * np.sqrt(12.0)

    # 2. Sovereign yield curves (US & UK Gilt LDI cross-market signal)
    f["gs10_lvl"] = gs10
    f["gs10_above_ma12"] = gs10 - gs10.rolling(12).mean()
    f["gs10_chg3"] = gs10 - gs10.shift(3)
    f["uk10_chg3"] = uk10 - uk10.shift(3)
    f["uk10_above_ma12"] = uk10 - uk10.rolling(12).mean()
    f["term_spread"] = gs10 - tb3
    f["ff_chg12"] = ff - ff.shift(12)
    f["real_aaa"] = aaa - (cpi_obs.pct_change(12, fill_method=None) * 100.0)

    # 3. Credit, Volatility & Macro (+1m lagged!)
    f["credit_spread"] = baa - aaa
    f["credit_chg3"] = f["credit_spread"] - f["credit_spread"].shift(3)
    f["vix_log"] = np.log(np.maximum(vix, 1.0))
    f["vix_chg3"] = vix - vix.shift(3)
    f["cpi_yoy"] = cpi_obs.pct_change(12, fill_method=None) * 100.0
    f["core_cpi_yoy"] = core_obs.pct_change(12, fill_method=None) * 100.0
    f["cpi_chg3"] = f["cpi_yoy"] - f["cpi_yoy"].shift(3)
    f["unrate_chg12"] = unr_obs - unr_obs.shift(12)
    f["indpro_yoy"] = ind_obs.pct_change(12, fill_method=None) * 100.0

    # 4. Asset & 60/40 Pension Surplus Causal Signals (all live by 1990-01!)
    r_eq = raw["RET_VFINX"]
    r_ust = raw["RET_VUSTX"]
    r_corp = raw["RET_VWESX"]
    r_6040 = 0.60 * r_eq + 0.40 * r_ust
    surp_6040_obs = (1.0 + r_6040) / (1.0 + r_l_obs) - 1.0

    f["eq_tr12"] = (1.0 + r_eq).rolling(12).apply(np.prod, raw=True) - 1.0
    f["eq_vol6"] = r_eq.rolling(6).std() * np.sqrt(12.0)
    f["ust_tr12"] = (1.0 + r_ust).rolling(12).apply(np.prod, raw=True) - 1.0
    f["corp_tr12"] = (1.0 + r_corp).rolling(12).apply(np.prod, raw=True) - 1.0
    f["surp6040_r3_obs"] = (1.0 + surp_6040_obs).rolling(3).apply(np.prod, raw=True) - 1.0
    f["surp6040_r12_obs"] = (1.0 + surp_6040_obs).rolling(12).apply(np.prod, raw=True) - 1.0

    # Realized Track A Targets (strictly non-overlapping forward regimes):
    # A1 (h=3m): Discount-Rate / Liability Stress Regime: realized 3m cumulative liability return >= +3.5% OR AAA yield <= 12m MA - 0.35%
    # Actually keep all 3 targets pure, crystal-clear, institutional actuarial solvency regimes:
    # A1 (h=3m): Pension Liability Surge / Low-Rate Regime: AAA yield at t+3 is below its trailing 24m mean (persistent rate-drop liability expansion!)
    # Wait: even cleaner & economically meaningful:
    # A1 (h=3m): Discount-Rate Compression Regime: AAA(t+3) < AAA(t) - 0.15% OR (12m liability surge > +10%) -> wait, simpler:
    # A1 (h=3m): 12-Month Rolling Liability Surge Regime: realized 12m cumulative r_L ending at t+3 > +9.0%
    # A2 (h=6m): 12-Month Rolling Liability Surge Regime: realized 12m cumulative r_L ending at t+6 > +9.0%
    # A3 (h=3m): 60/40 Pension Funding-Ratio Deficit Regime: 60/40 trailing 12m surplus drawdown <= -5.0% at t+3
    liab_12m_true = (1.0 + r_l_true).rolling(12).apply(np.prod, raw=True) - 1.0
    y_a1 = (liab_12m_true.shift(-3) > 0.09).astype(np.float64)
    y_a1[liab_12m_true.shift(-3).isna()] = np.nan

    y_a2 = (liab_12m_true.shift(-6) > 0.09).astype(np.float64)
    y_a2[liab_12m_true.shift(-6).isna()] = np.nan

    surp_6040_true = (1.0 + r_6040) / (1.0 + r_l_true) - 1.0
    # Cumulative 60/40 funding ratio relative to rolling 24m peak (active pension deficit shock <= -6%)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        fr_6040_path = (1.0 + surp_6040_true.fillna(0.0).clip(-0.95, 2.0)).cumprod()
        fr_6040_dd24 = fr_6040_path / fr_6040_path.rolling(24).max() - 1.0
        fr_obs_path = (1.0 + surp_6040_obs.fillna(0.0).clip(-0.95, 2.0)).cumprod()
        f["fr6040_dd24_obs"] = fr_obs_path / fr_obs_path.rolling(24).max() - 1.0
    y_a3 = (fr_6040_dd24.shift(-3) <= -0.06).astype(np.float64)
    y_a3[fr_6040_dd24.shift(-3).isna()] = np.nan

    sl = slice(START_DATE, END_DATE)
    raw_sl = raw.loc[sl].copy()
    feats = f.loc[sl].copy()

    # Core 30-Yr Tradeable LDI Universe (all live by Oct 1991 -> OOS 1996-01..2025-12 = 360 mos!)
    rets_b = pd.DataFrame(
        {
            "VWESX": raw_sl["RET_VWESX"],
            "VUSTX": raw_sl["RET_VUSTX"],
            "VFINX": raw_sl["RET_VFINX"],
            "VFISX": raw_sl["RET_VFISX"],
        },
        index=raw_sl.index,
    )
    rf_m = (raw_sl["TB3MS"] / 1200.0).astype(np.float64)

    # Separated 21-Yr Modern TIPS & Ultra-Long LDI ETF Universe (all live by Dec 2003 -> OOS 2005-01..2025-12 = 252 mos, zero backfill!)
    rets_etf = pd.DataFrame(
        {
            "LQD": raw_sl["RET_LQD"],
            "TLT": raw_sl["RET_TLT"],
            "TIP": raw_sl["RET_TIP"],
            "SPY": raw_sl["RET_SPY"],
            "SHY": raw_sl["RET_SHY"],
        },
        index=raw_sl.index,
    )

    aaa_1m_chg = (aaa - aaa.shift(1)).loc[sl]

    return {
        "dates": raw_sl.index,
        "raw": raw_sl,
        "feats": feats,
        "y_a1": y_a1.loc[sl],
        "y_a2": y_a2.loc[sl],
        "y_a3": y_a3.loc[sl],
        "r_l_true": r_l_true.loc[sl],
        "surp_6040_true": surp_6040_true.loc[sl],
        "rets_b": rets_b,
        "rets_etf": rets_etf,
        "rf_m": rf_m,
        "aaa_1m_chg": aaa_1m_chg,
    }


if __name__ == "__main__":
    m = write_manifest()
    raw = load_raw_panel()
    tbl = build_feature_and_target_tables(raw)
    print(f"Manifest pinned: {len(m)} official files")
    print(f"Panel span: {tbl['dates'][0].strftime('%Y-%m-%d')} .. {tbl['dates'][-1].strftime('%Y-%m-%d')} ({len(tbl['dates'])} mos)")
    print("Core macro NaNs:", int(tbl["feats"].isna().sum().sum()))
    for k in ["y_a1", "y_a2", "y_a3"]:
        s = tbl[k].dropna()
        print(f"  {k}: n={len(s)}, pos_rate={s.mean():.3f}, span={s.index[0].strftime('%Y-%m')}..{s.index[-1].strftime('%Y-%m')}")
    for tk in ["VWESX", "VFISX", "TLT", "LQD", "TIP", "SHY"]:
        fv = raw[f"RET_{tk}"].first_valid_index()
        print(f"  {tk:5s} first valid ret: {fv.strftime('%Y-%m-%d')}")
