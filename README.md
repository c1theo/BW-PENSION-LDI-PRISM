# BW-PENSION-LDI-PRISM

**34-Year Zero-Leakage Institutional Defined-Benefit Pension LDI, Funding-Ratio Solvency, and Duration-Inflation Matching Benchmark (1992-2025)**

**Authors:** Deen Aslam, Theo Coleman ([BespokeWorks AI Ltd](https://bespokeworks.ai)) | **Preprint #207 (Silver Jubilee #25)** | **License:** MIT (Code) / CC-BY-4.0 (Preprint)

![BW-PENSION-LDI-PRISM Dashboard](results/bw_pension_prism_dashboard.png)

## Key Verified Results (20 Official FRED/Fund/ETF Files, 360 Core + 252 Modern TIPS/ETF OOS Months)

- **Track B (30-Year Institutional DB Pension LDI Surplus Allocation, `10/25 bps` TC, Start `FR = 100%`):** Unlevered IAS 19 Corporate-Matched `BW_PENSION_LDI_PRISM` ranks **`#1/10` on Surplus CAGR (`+2.70%`), Surplus Sharpe at 10 bps (`+0.329`), Surplus Sortino (`+0.468`), Surplus Calmar (`+0.066`), Minimum Funding Ratio (`91.6%`), Ending Funding Ratio (`222.7%`), and `<90%` Solvency Breach Rate (`0.0%`, `0 / 360` months breached** vs `8.1%` Static 60/40 and `46.9%` Pure Long UST), while slashing `2022` UK/US LDI asset collateral drawdown to **`-15.3%`** (`+8.8%` positive surplus gain!) vs **`-44.5%`** for Levered `130%` LDI (`-29.2 pp` less collateral destruction) and `-25.7%` for Static 60/40. On separated zero-backfill Modern TIPS/ETFs (`2005-2025`), `BW_LDI_TIPS_ETF_PRISM` ranks `#1/4` Asset Sharpe (`+0.704`) and `#1/4` `2022` Collateral DD (`-15.4%` vs `-26.2%` 60/40, `-40.8%` TLT).
- **Track A (Causal 3m/6m Liability-Surge & 3m Deficit-Shock Regimes):** `BW_PENSION_REGIME` achieves **`0.8053`** 3-task mean AUROC and **`0.15234`** mean Brier (`#1` among all multivariate/ML architectures; `#1` Brier `0.1534` on `A1`), transparently disclosing parsimonious `AR1_RateLiab_Probit` leading overall (`0.8231` AUROC, `0.14961` Brier).
- **Track C (`12-Cell` Conformal Pension Funding-Ratio Solvency-Floor Governance):** Multiplicative ACI attains **`0.514 pp` mean absolute coverage error** vs GARCH-EWMA `1.077 pp` (`10/12` cell wins, `12/12` lower-tail breach wins/ties) and Static Gaussian `1.511 pp` (`8/12` wins).
- **Zero-Trust Verification:** Dual-cutoff full-ML hostile future corruption (`2008-12-31`, `2019-12-31`, `+1e9`) confirms exact **`0.000000e+00`** drift; independent NPZ replay verifies **`0.000e+00`** drift across `6/6` passing tests.

## Quick Reproduction

```bash
python run_pension_prism.py
python generate_pension_plots.py
python -m pytest -v test_pension_op16.py
```

Full preprint: [`BW_PENSION_LDI_PRISM_PREPRINT.pdf`](BW_PENSION_LDI_PRISM_PREPRINT.pdf) | Manuscript: [`BW_PENSION_LDI_PRISM_PAPER.md`](BW_PENSION_LDI_PRISM_PAPER.md)
