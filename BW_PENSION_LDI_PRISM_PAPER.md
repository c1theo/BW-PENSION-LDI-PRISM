# BW-PENSION-LDI-PRISM: A 34-Year Zero-Leakage Institutional Defined-Benefit Pension LDI, Funding-Ratio Solvency & Duration-Inflation Matching Benchmark

**Authors:** Deen Aslam, Theo Coleman (BespokeWorks AI Ltd, Birmingham, UK)
**Series Milestone:** Silver Jubilee Benchmark #25 in the BespokeWorks Economics & Institutional Finance PRISM Series
**License:** CC-BY-4.0 (Preprint & Documentation) / MIT (Cleanroom Source Code)

---

## Abstract

Defined-benefit (DB) corporate and public pension schemes govern more than USD 35 trillion in global retirement liabilities under IAS 19 and ASC 715 mark-to-market accounting, yet suffer from two asymmetric solvency traps: deflationary equity-plus-rate-drop crises (`2000-2002` Dot-Com, `2008` Global Financial Crisis, `2020` COVID ZIRP) where falling discount rates inflate liabilities just as equities collapse, and inflationary bond-margin crises (`2022` UK/US LDI crisis) where surging yields destroy levered long-duration bond collateral and trigger forced margin calls. We introduce **BW-PENSION-LDI-PRISM**, a 34-year (`1992-2025`, `408` zero-NaN monthly observations, `360` continuous out-of-sample months `1996-2025`) zero-leakage institutional pension LDI benchmark built exclusively from `20` SHA-256 pinned official Federal Reserve (`FRED`) and dividend-adjusted market fund/ETF datasets with strict `+1`-month BLS/Fed macroeconomic publication lags and a separated zero-backfill `252`-month Modern TIPS/ETF LDI sub-period (`2005-2025`). Across three causal tracks, our unlevered IAS 19 Corporate-Matched Regime-Adaptive LDI engine (**`BW_PENSION_LDI_PRISM`**) ranks `#1 / 10` over 30 out-of-sample years on Surplus CAGR (`+2.70%`), Surplus Sharpe at 10 bps (`+0.329`), Surplus Sortino (`+0.468`), Surplus Calmar (`+0.066`), Minimum Funding Ratio (`91.6%`), Ending Funding Ratio (`222.7%`), and `<90%` Solvency Breach Rate (`0.0%`, `0 / 360` months breached versus `8.1%` for Static 60/40 and `46.9%` for Pure Long Treasuries), while cutting `2022` LDI asset collateral drawdown to `-15.3%` versus `-44.5%` for Levered `130%` LDI (`29.2 pp` less collateral destruction) and `-25.7%` for Static 60/40. On Track C (`12` solvency-floor conformal cells), Multiplicative Adaptive Conformal Inference (`ACI`) achieves `0.51 pp` mean absolute coverage error versus `1.08 pp` for `GARCH-EWMA` (`10 / 12` cell wins, `12 / 12` lower-tail breach wins/ties) and `1.51 pp` for `Static Gaussian` (`8 / 12` wins). Dual-cutoff (`2008-12-31` and `2019-12-31`) full-ML hostile future corruption (`+1e9` post-cutoff overwrites) confirms exact `0.000000e+00` drift across every track. We transparently report all finite-sample limits, including `AR1_RateLiab_Probit` leading Track A overall (`0.8231` vs `0.8053` for `BW_PENSION_REGIME`), `Static_60_40_Pension` edging PRISM by `0.004` Surplus Sharpe at 25 bps stress friction (`+0.298` vs `+0.294`, `JK p = 0.8158`), and `Static_60_40_SPY_TLT` leading raw Surplus CAGR in the post-2005 ETF bull market (`+3.38%` vs `+2.76%`).

---

## 1. Official Data Corpus & Actuarial Liability Model (Zero Synthetic Backfill)

All inputs are fetched directly from official public endpoints and pinned in `data/manifest_sha256.json` (`20` files total; hiatus series `GS20`/`GS30` excluded to preserve strict continuity):

- **11 Official FRED Macroeconomic & Yield Series:** `AAA` (Moody's Seasoned Aaa Corporate Bond Yield), `BAA` (Moody's Baa Yield), `GS10` (10-Year US Treasury Constant Maturity), `IRLTLT01GBM156N` (OECD UK 10-Year Gilt Long-Term Yield, capturing UK LDI rate-shock transmission), `TB3MS` (3-Month T-Bill), `FEDFUNDS` (Effective Federal Funds Rate), `VIXCLS` (CBOE VIX), `CPIAUCSL` (US Headline CPI), `CPILFESL` (Core CPI), `UNRATE` (US Unemployment Rate), and `INDPRO` (Industrial Production). All four macroeconomic releases (`CPIAUCSL`, `CPILFESL`, `UNRATE`, `INDPRO`) receive an explicit causal `+1`-month publication lag before feature engineering.
- **9 Official Dividend-Adjusted Total-Return Market Series:** Core 34-year sleeve (`1992-2025`): `VWESX` (Vanguard Long-Term Investment-Grade Corporate), `VUSTX` (Vanguard Long-Term US Treasury), `VFISX` (Vanguard Short-Term Treasury), and `VFINX` (Vanguard S&P 500 Index). Separated zero-backfill Modern TIPS/ETF sleeve (`2004-2025`, evaluated OOS `2005-01` to `2025-12`): `TLT` (20+ Year Treasury ETF), `LQD` (IG Corporate ETF), `TIP` (TIPS Inflation-Protected ETF), `SPY` (S&P 500 ETF), and `SHY` (1-3 Year Treasury ETF).
- **Actuarial IAS 19 / ASC 715 Pension Liability Return Proxy:** Monthly total return of a stylized DB pension obligation with effective Macaulay duration `D_L = 10.0` years, convexity `C_L = 110.0`, and `30%` inflation-linked COLA indexation discounted at `AAA` yields:
  `r_L(t) = (y_L(t-1) - 0.30 * 0.025) / 12 - D_L * dy_L(t) + 0.5 * C_L * dy_L(t)^2 + 0.30 * pi_m(t)`,
  where subtracting expected inflation on the COLA sleeve prevents expected-inflation double-counting and aligns nominal liability carry tightly with long-duration investment-grade corporate bonds (`Pure_LongCorp_VWESX` 30-year surplus CAGR `-0.31%/yr`, volatility `7.16%/yr`).
- **Funding Ratio & Surplus Return Accounting:** Starting from `FR(0) = 1.00` (`100%` funded), monthly log-consistent surplus return is `r_surp(t) = (1 + r_A(t)) / (1 + r_L(t)) - 1`, so `FR(t) = prod_{s <= t} (1 + r_surp(s))`. Transaction costs (`10 bps` institutional baseline, `25 bps` stress sensitivity) are charged on exact post-drift monthly turnover using single-step sequential updates.

---

## 2. Track A: Causal Pension Liability-Surge & Funding-Ratio Deficit-Shock Forecasting

Three non-overlapping expanding-window binary regime tasks (`12`-month refit blocks, strict cutoff `s + h <= t_0`, single-month prediction) are evaluated across `8` models (`1996-01` to `2025-09/06`):
- **`A1_LiabSurge_3m` (`h = 3m`, `357` OOS months, `36.1%` positives):** Next-3-month liability return exceeds `+3.0%` (rate-drop liability surge).
- **`A2_LiabSurge_6m` (`h = 6m`, `354` OOS months, `36.2%` positives):** Next-6-month liability return exceeds `+5.0%` (sustained duration liability expansion).
- **`A3_DeficitShock_3m` (`h = 3m`, `357` OOS months, `25.8%` positives):** Next-3-month Static 60/40 funding-ratio surplus drops below `-3.0%` (pension deficit shock).

**`BW_PENSION_REGIME`** combines four orthogonal structural models (`AR1_RateLiab_Probit`, `LDI_Core_Probit`, `LightGBM_LDI`, `CatBoost_LDI`) via strictly causal Brier-simplex stacking shrunk smoothly from a parsimonious econometric prior (`[0.50, 0.25, 0.125, 0.125]`).

| Model | Mean AUROC (3-Task) | Mean Brier | Mean ECE | A1 AUROC (3m Liab) | A2 AUROC (6m Liab) | A3 AUROC (3m Deficit) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `AR1_RateLiab_Probit` | **0.8231** | **0.14961** | **0.0661** | 0.8463 | **0.7063** | **0.9167** |
| **`BW_PENSION_REGIME`** | **0.8053** | **0.15234** | **0.0669** | 0.8472 (Br **0.1534**) | 0.6634 | 0.9052 |
| `CatBoost_LDI` | 0.7910 | 0.16563 | 0.0671 | 0.8250 (`p=0.0259`) | 0.6794 | 0.8687 (`p=0.0141`) |
| `LightGBM_LDI` | 0.7669 | 0.16901 | 0.0803 | **0.8491** | 0.6172 (`p=0.0363`) | 0.8343 (`p=3.92e-04`) |
| `YieldCurve_Probit` | 0.7380 | 0.19125 | 0.1038 | 0.7926 (`p=0.0030`) | 0.6775 | 0.7439 (`p=7.88e-07`) |
| `Ridge_Calib_LDI` | 0.7373 | 0.19497 | 0.1277 | 0.7698 (`p=1.81e-04`) | 0.5549 (`p=0.0027`) | 0.8872 |
| `L2_Logistic_LDI` | 0.7172 | 0.21656 | 0.1659 | 0.7607 (`p=1.80e-05`) | 0.5196 (`p=1.34e-04`) | 0.8713 (`p=0.0326`) |
| `CreditSpread_Probit` | 0.4894 | 0.27744 | 0.2497 | 0.3679 (`p=5.62e-37`) | 0.3331 (`p=1.73e-19`) | 0.7672 (`p=1.48e-05`) |

**Honest Track A Scientific Finding:** Parsimonious `AR1_RateLiab_Probit` achieves `#1 / 8` overall (`0.8231` Mean AUROC, `0.14961` Brier), beating `BW_PENSION_REGIME` on `A2` (`DeLong p = 0.0074`) and `A3` (`p = 0.0059`, though Brier DM `p = 0.423` is non-significant) because multi-quarter inflation and macro regimes shifted sharply across 1996-2020 versus 2021-2024. Meanwhile, `BW_PENSION_REGIME` ranks `#1` among all multivariate and machine-learning architectures (`0.8053` vs `CatBoost 0.7910`, `LightGBM 0.7669`, `Ridge 0.7373`, `L2_Logistic 0.7172`), delivers `#1` Brier score on `A1` (`0.1534`), and beats `CatBoost`, `LightGBM`, `L2_Logistic`, `YieldCurve`, and `CreditSpread` at `p <= 0.036` on `A3`.

---

## 3. Track B: 30-Year Institutional Pension LDI Surplus Allocation (`1996-2025`)

**`BW_PENSION_LDI_PRISM`** is a strictly causal, 100% unlevered institutional LDI allocator uniting four textbook financial-economics mechanisms:
1. **IAS 19 / ASC 715 Corporate-Matched Liability Hedge:** In healthy bond markets, allocates the matching sleeve `75%` to Long IG Corporate (`VWESX`/`LQD`) and `25%` to Long Treasury (`VUSTX`/`TLT`), capturing corporate discount-curve carry while shifting to `65%` Long Treasury flight-to-quality convexity during credit-spread blowouts (`credit_spread > 1.35%` or `VIX > 28`).
2. **Inflationary Bond-Margin Shield (`2022` UK/US LDI Protection):** When 10-year/AAA yields surge above their 12-month moving average (`+0.45 pp` and rising `+0.20 pp` over 3m) or CPI exceeds `4%` with rising yields, or long bonds enter a negative 12-month trend (`< -2%`), cuts long-duration bonds to `0%` and shelters collateral in Short Treasuries (`VFISX`/`SHY`) and positive-trend `TIP` while higher discount rates naturally shrink pension liabilities.
3. **Dual-Horizon Volatility-Managed Growth Sleeve:** Scales equity (`VFINX`/`SPY`) inversely with trailing 6-month volatility (capped at `75%`), halves equity to `35%` during acute stress pullbacks, exits to `0%` only during confirmed sustained bears (`12m < -2%` and `6m < +2%`), and re-enters promptly once 6-month recovery turns positive (avoiding the classic post-2009 and post-2022 12-month trend whipsaw).
4. **8% Rebalancing Hysteresis Band:** Suppresses monthly micro-turnover to protect institutional net-of-cost surplus returns.

### Core 30-Year Out-of-Sample Results (`360` Months, `1996-01` to `2025-12`, Start `FR = 100%`)

| Strategy | Surplus CAGR (10bp) | Surplus Vol | Surplus SR (10bp) | Surplus SR (25bp) | Surplus Calmar | Max Surp DD | Min FR | `<90%` Breach | 2022 Ast Coll DD | JK p vs PRISM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BW_PENSION_LDI_PRISM`** | **+2.70%** | 9.49% | **+0.329** | +0.294 | **+0.066** | -40.9% | **91.6%** | **0.0%** | -15.3% | 1.0000 |
| `Static_60_40_Pension` | +2.46% | 9.56% | +0.302 | **+0.298** | +0.045 | -55.1% | 71.4% | 8.1% | -25.7% | 0.8158 |
| `LightGBM_Surplus_Alloc` | +2.07% | 11.35% | +0.237 | +0.135 | +0.037 | -55.1% | 72.6% | 9.4% | -25.4% | 0.5471 |
| `Static_LDI_80Bond_20Eq` | +0.48% | 6.77% | +0.105 | +0.101 | +0.015 | -32.3% | 78.8% | 8.1% | -30.3% | 0.1863 |
| `CatBoost_Surplus_Alloc` | +0.29% | 12.30% | +0.086 | +0.021 | +0.004 | -67.1% | 53.9% | 64.4% | -32.7% | 0.0966 |
| `Ridge_Surplus_Alloc` | +0.12% | 11.21% | +0.068 | -0.014 | +0.002 | -63.1% | 54.9% | 60.6% | -27.2% | 0.0758 |
| `Trend_12m_LDI` | +0.08% | **5.85%** | +0.043 | +0.017 | +0.002 | -36.5% | 77.9% | 38.3% | **-3.2%** | **0.0158** |
| `Levered_130_LDI_Margin` | -0.23% | 9.99% | +0.027 | +0.024 | -0.006 | -38.8% | 86.5% | 1.9% | -44.5% | 0.2038 |
| `Pure_LongCorp_VWESX` | -0.31% | 7.16% | -0.008 | -0.008 | -0.012 | **-26.7%** | 74.0% | 31.7% | -31.1% | 0.1022 |
| `Pure_LongUST_VUSTX` | -1.22% | 8.86% | -0.094 | -0.095 | -0.034 | -36.2% | 68.3% | 46.9% | -38.6% | 0.0816 |

### Crisis Stress-Test Breakdown & Modern Zero-Backfill TIPS/ETF Sub-Period (`2005-2025`)

- **Four Institutional Crisis Regimes (`BW_PENSION_LDI_PRISM` vs Benchmarks):**
  - `2000-02 Dot-Com / Rate-Drop Storm`: Surplus DD `-30.4%` vs `Static_60_40 -42.6%` (`12.2 pp` reduction) and `LightGBM -44.6%`.
  - `2008 Global Financial Crisis`: Surplus DD `-29.2%` vs `Static_60_40 -37.2%` (`8.0 pp` reduction).
  - `2020 COVID ZIRP Shock`: Surplus DD `-9.8%` vs `Static_60_40 -6.8%` (slight lag in the 1-month V-crash) and `Ridge -24.4%`.
  - `2022-23 UK/US LDI Bond-Margin Crisis`: **`+8.8%` positive surplus gain** (`-7.2%` Surplus DD) and `-15.3%` Asset Collateral DD versus **`Levered_130_LDI_Margin`** (`-23.6%` surplus loss, `-32.1%` Surplus DD, **`-44.5%` Asset Collateral DD**), `Pure_LongUST` (`-38.6%`), `Static_LDI_80_20` (`-30.3%`), and `Static_60_40` (`-25.7%`).
- **Zero-Backfill Modern TIPS/ETF LDI Sub-Period (`252` Months, `2005-01` to `2025-12`):**
  - `Static_60_40_SPY_TLT`: Surplus CAGR **`+3.38%`**, Surplus SR (10 bps) **`+0.415`**, Surplus Calmar **`+0.094`**, Max Surplus DD `-35.9%`, Min FR `70.7%`, Asset Sharpe `+0.662`, `2022` Asset Collateral DD `-26.2%`.
  - **`BW_LDI_TIPS_ETF_PRISM`**: Surplus CAGR `+2.76%`, Surplus SR (10 bps) `+0.337` (`+0.303` at 25 bps), Surplus Calmar `+0.088`, Max Surplus DD **`-31.2%`** (`4.7 pp` smaller than 60/40), Min FR **`75.9%`**, Asset Sharpe **`+0.704`** (`#1 / 4`), `2022` Asset Collateral DD **`-15.4%`** (`#1 / 4`, cutting collateral loss by `10.8 pp` vs 60/40 and `25.4 pp` vs `Pure_TLT_Match -40.8%`).
  - `Static_LDI_ETF_80_20`: Surplus CAGR `+0.66%`, Surplus SR `+0.137`, Max Surplus DD `-17.9%`, `2022` Asset Collateral DD `-24.0%`.
  - `Pure_TLT_Match`: Surplus CAGR `-1.33%`, Surplus SR `-0.067`, Max Surplus DD `-39.9%`, `2022` Asset Collateral DD `-40.8%`.

---

## 4. Track C: 12-Cell Conformal Pension Funding-Ratio Solvency-Floor Governance

We evaluate strictly causal 1-step and 3-step funding-ratio solvency-floor prediction intervals across `6` pension series (`Liability_Ret_1m`, `AAA_RateChg_1m`, `Static6040_Surp_1m`, `ETF_LDI_Surp_1m`, `BW_LDI_Surp_1m`, `BW_LDI_Surp_3m`) x `2` nominal targets (`90%` and `95%` = `12` cells, `3,572` total monthly cell evaluations) comparing **Multiplicative Adaptive Conformal Inference (`ACI`)** against `GARCH-EWMA` and `Static Gaussian`:

- **Headline Governance Accuracy:** `ACI` attains **`0.51 pp`** (`0.514 pp`) mean absolute coverage error, cutting miscalibration by **`52.3%`** vs `GARCH-EWMA` (`1.08 pp`, **`10 / 12` cell wins**, **`12 / 12` lower-tail breach wins/ties**) and **`66.0%`** vs `Static Gaussian` (`1.51 pp`, **`8 / 12` cell wins**).
- **Representative Solvency-Floor Cells:** On `BW_LDI_Surp_3m_95` (`322` months), `ACI` achieves **`95.03%`** coverage (`0.03 pp` error, `4.04%` lower breach) vs `GARCH` `94.72%` (`0.28 pp`) and `Gaussian` `95.96%` (`0.96 pp`). On `Static6040_Surp_1m_95` (`372` months), `ACI` achieves `94.35%` (`0.65 pp` error, `3.49%` lower breach) versus severe under-coverage by `GARCH` (`92.47%`, `2.53 pp`, `4.84%` lower breach) and `Gaussian` (`91.94%`, `3.06 pp`, `5.11%` lower breach).
- **Honest Width/Winkler Trade-Off:** Because `ACI` adaptively expands intervals during rate and equity regime breaks to defend nominal solvency floors, its average interval width and Winkler score are modestly higher than parametric baselines that under-cover the lower tail (e.g., `Static6040_Surp_1m_95` Winkler `14.64` vs `14.41` GARCH and `14.34` Gaussian; `Liability_Ret_1m_90` error `0.86 pp` vs `0.05 pp` GARCH).

---

## 5. OP-16 Zero-Leakage Verification & Radical Honesty Disclosures

1. **Dual-Cutoff Full-ML Hostile Future Corruption (`0.000000e+00` Drift):** Overwriting all raw prices, yields, and macro variables after `2008-12-31` and independently after `2019-12-31` with `+1e9` produces exact `0.000000e+00` pre-cutoff drift across ALL Track A ML models (`LightGBM`, `CatBoost`, `Ridge`, `Logistic`, `Probit`, `BW_PENSION_REGIME`), Track B allocators, and Track C conformal bands.
2. **Transaction-Cost & Statistical Significance Transparency:** At `25 bps` stress friction, zero-turnover `Static_60_40_Pension` (`SSR25 +0.298`) narrowly edges active `BW_PENSION_LDI_PRISM` (`+0.294`, `225.3%` annual turnover) by `0.004`, and the 30-year Jobson-Korkie-Memmel Sharpe difference at `10 bps` is non-significant (`p = 0.8158`), whereas PRISM significantly beats `Trend_12m_LDI` (`p = 0.0158`) and dominates `Static_60_40` on every institutional solvency metric (`+20.2 pp` Min FR, `0.0%` vs `8.1%` `<90%` breach rate, `-14.2 pp` Max Surplus DD, `-10.4 pp` 2022 collateral DD).
3. **Pure-Bond Drawdown & Cash-Shelter Edges:** `Pure_LongCorp_VWESX` achieves the lowest 30-year Max Surplus DD (`-26.7%`) via tight IAS 19 duration matching, at the cost of negative surplus CAGR (`-0.31%`) and `31.7%` `<90%` breach rate; `Trend_12m_LDI` achieves the lowest `2022` asset collateral DD (`-3.2%`) via heavy T-bill allocation, at the cost of `+0.08%` surplus CAGR and `38.3%` `<90%` breach rate.
4. **Macroeconomic Vintage Caveat:** FRED historical macro series (`CPIAUCSL`, `CPILFESL`, `UNRATE`, `INDPRO`) reflect latest-revised vintages rather than point-in-time ALFRED initial releases; strict `+1`-month publication lags eliminate contemporaneous release leakage while residual benchmark revision effects remain transparently documented.
