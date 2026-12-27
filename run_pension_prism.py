"""
BW-PENSION-LDI-PRISM: Main Silver Jubilee Benchmark Runner & Dual-Cutoff Hostile Corruption Auditor
Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
"""
from __future__ import annotations

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from pension_data import build_feature_and_target_tables, load_raw_panel, write_manifest
from pension_engine import run_track_a, run_track_b, run_track_c

ROOT = Path(__file__).resolve().parent
RES_DIR = ROOT / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


def run_hostile_corruption_check(
    raw_clean: pd.DataFrame,
    track_a_clean: dict,
    track_b_clean: dict,
    track_c_clean: dict,
    cutoffs=("2008-12-31", "2019-12-31"),
    fast_mode: bool = False,
) -> dict:
    """Overwrite ALL raw observations strictly AFTER cutoff with +1e9 and verify exact 0.000000e+00 drift."""
    report = {}
    for cut in cutoffs:
        cut_ts = pd.Timestamp(cut)
        raw_bad = raw_clean.copy()
        after_mask = raw_bad.index > cut_ts
        for c in raw_bad.columns:
            raw_bad.loc[after_mask, c] = 1e9

        tbl_bad = build_feature_and_target_tables(raw_bad)
        ta_bad = run_track_a(tbl_bad, fast_mode=fast_mode)
        tb_bad = run_track_b(tbl_bad, fast_mode=fast_mode)
        tc_bad = run_track_c(tbl_bad, tb_bad)

        max_a = 0.0
        for tk in ["A1_LiabSurge_3m", "A2_LiabSurge_6m", "A3_DeficitShock_3m"]:
            dts = track_a_clean[tk]["oos_dates"]
            pre = dts <= cut_ts
            for m in track_a_clean[tk]["preds"]:
                p1 = track_a_clean[tk]["preds"][m][pre]
                p2 = ta_bad[tk]["preds"][m][pre]
                if len(p1) > 0:
                    max_a = max(max_a, float(np.max(np.abs(p1 - p2))))

        max_b = 0.0
        dts_b = track_b_clean["oos_dates"]
        pre_b = dts_b <= cut_ts
        for s in track_b_clean["surp10_map"]:
            w1 = track_b_clean["weights_map"][s][pre_b]
            w2 = tb_bad["weights_map"][s][pre_b]
            r1 = track_b_clean["surp10_map"][s][pre_b]
            r2 = tb_bad["surp10_map"][s][pre_b]
            if len(r1) > 0:
                max_b = max(max_b, float(np.max(np.abs(w1 - w2))), float(np.max(np.abs(r1 - r2))))

        etf_dates = tbl_bad["dates"][np.asarray(tbl_bad["dates"] >= pd.Timestamp("2005-01-31"), dtype=bool)]
        pre_etf = etf_dates <= cut_ts
        for s in track_b_clean["modern_etf"]["surp10_map"]:
            r1 = track_b_clean["modern_etf"]["surp10_map"][s][pre_etf]
            r2 = tb_bad["modern_etf"]["surp10_map"][s][pre_etf]
            if len(r1) > 0:
                max_b = max(max_b, float(np.max(np.abs(r1 - r2))))

        max_c = 0.0
        c_dates_1m = dts_b[36:]
        pre_c1 = c_dates_1m <= cut_ts
        for lbl in ["90", "95"]:
            k = f"BW_LDI_Surp_1m_{lbl}"
            for ak in ["aci_lo", "aci_hi", "garch_lo", "garch_hi", "gauss_lo", "gauss_hi"]:
                a1 = track_c_clean["cells"][k]["arrays"][ak][pre_c1]
                a2 = tc_bad["cells"][k]["arrays"][ak][pre_c1]
                if len(a1) > 0:
                    max_c = max(max_c, float(np.max(np.abs(a1 - a2))))

        report[cut] = {
            "track_a_max_drift": max_a,
            "track_b_max_drift": max_b,
            "track_c_max_drift": max_c,
            "overall_max_drift": max(max_a, max_b, max_c),
        }
    return report


def main():
    t0 = time.time()
    manifest = write_manifest()
    raw = load_raw_panel()
    tbl = build_feature_and_target_tables(raw)

    print("Running Track A (3 pension liability & deficit tasks x 8 models, full ML)...")
    track_a = run_track_a(tbl, fast_mode=False)

    print("Running Track B (10 institutional LDI strategies + Modern TIPS/ETF sub-period)...")
    track_b = run_track_b(tbl, fast_mode=False)

    print("Running Track C (12-cell conformal funding-ratio solvency-floor governance)...")
    track_c = run_track_c(tbl, track_b)

    print("Running Dual-Cutoff (2008-12-31, 2019-12-31) Full-ML Hostile Corruption Audit...")
    hostile = run_hostile_corruption_check(
        raw, track_a, track_b, track_c, cutoffs=("2008-12-31", "2019-12-31"), fast_mode=False
    )

    npz_payload = {
        "track_b_dates": np.array([d.strftime("%Y-%m-%d") for d in track_b["oos_dates"]]),
        "track_b_R_oos": track_b["R_oos"],
        "track_b_rf_oos": track_b["rf_oos"],
        "track_b_rl_oos": track_b["rl_oos"],
        "etf_R_oos": track_b["modern_etf"]["R_oos"],
        "etf_rf_oos": track_b["modern_etf"]["rf_oos"],
        "etf_rl_oos": track_b["modern_etf"]["rl_oos"],
    }
    for tk in ["A1_LiabSurge_3m", "A2_LiabSurge_6m", "A3_DeficitShock_3m"]:
        npz_payload[f"ta_{tk}_y"] = track_a[tk]["y_oos"]
        for m, p in track_a[tk]["preds"].items():
            npz_payload[f"ta_{tk}_p_{m}"] = p
    for s in track_b["weights_map"]:
        npz_payload[f"tb_w_{s}"] = track_b["weights_map"][s]
        npz_payload[f"tb_r10_{s}"] = track_b["net10_map"][s]
        npz_payload[f"tb_s10_{s}"] = track_b["surp10_map"][s]
        npz_payload[f"tb_s25_{s}"] = track_b["surp25_map"][s]
    for s in track_b["modern_etf"]["weights_map"]:
        npz_payload[f"etf_w_{s}"] = track_b["modern_etf"]["weights_map"][s]
        npz_payload[f"etf_s10_{s}"] = track_b["modern_etf"]["surp10_map"][s]
    for k, cell in track_c["cells"].items():
        for ak, av in cell["arrays"].items():
            npz_payload[f"tc_{k}_{ak}"] = av

    np.savez_compressed(RES_DIR / "pension_oos.npz", **npz_payload)

    summary = {
        "benchmark": "BW-PENSION-LDI-PRISM",
        "authors": "Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)",
        "official_files_count": len(manifest),
        "panel_span": [tbl["dates"][0].strftime("%Y-%m-%d"), tbl["dates"][-1].strftime("%Y-%m-%d")],
        "panel_months": len(tbl["dates"]),
        "runtime_sec": round(time.time() - t0, 2),
        "hostile_corruption": hostile,
        "track_a": {
            "mean_3task": track_a["mean_3task"],
            "tasks": {
                tk: {
                    "n_oos": track_a[tk]["n_oos"],
                    "pos_rate": track_a[tk]["pos_rate"],
                    "oos_start": track_a[tk]["oos_start"],
                    "oos_end": track_a[tk]["oos_end"],
                    "horizon": track_a[tk]["horizon"],
                    "summary": track_a[tk]["summary"],
                }
                for tk in ["A1_LiabSurge_3m", "A2_LiabSurge_6m", "A3_DeficitShock_3m"]
            },
        },
        "track_b": {
            "n_oos": track_b["n_oos"],
            "oos_start": track_b["oos_start"],
            "oos_end": track_b["oos_end"],
            "summary": track_b["summary"],
            "modern_etf": {
                "n_oos": track_b["modern_etf"]["n_oos"],
                "oos_start": track_b["modern_etf"]["oos_start"],
                "oos_end": track_b["modern_etf"]["oos_end"],
                "summary": track_b["modern_etf"]["summary"],
            },
        },
        "track_c": {
            "mean_aci_err_pp": track_c["mean_aci_err_pp"],
            "mean_garch_err_pp": track_c["mean_garch_err_pp"],
            "mean_gauss_err_pp": track_c["mean_gauss_err_pp"],
            "aci_wins_vs_garch": track_c["aci_wins_vs_garch"],
            "aci_wins_vs_gauss": track_c["aci_wins_vs_gauss"],
            "aci_lobr_wins_or_ties_vs_garch": track_c["aci_lobr_wins_or_ties_vs_garch"],
            "total_cells": track_c["total_cells"],
            "cells": {
                k: {
                    "n_eval": v["n_eval"],
                    "nominal": v["nominal"],
                    "aci": v["aci"],
                    "garch": v["garch"],
                    "gauss": v["gauss"],
                }
                for k, v in track_c["cells"].items()
            },
        },
    }

    with open(RES_DIR / "bw_pension_prism_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== TRACK A: 3-TASK MEAN AUROC & BRIER ===")
    for m, d in sorted(summary["track_a"]["mean_3task"].items(), key=lambda kv: -kv[1]["mean_auroc"]):
        a1 = summary["track_a"]["tasks"]["A1_LiabSurge_3m"]["summary"][m]["auroc"]
        a2 = summary["track_a"]["tasks"]["A2_LiabSurge_6m"]["summary"][m]["auroc"]
        a3 = summary["track_a"]["tasks"]["A3_DeficitShock_3m"]["summary"][m]["auroc"]
        print(f"  {m:24s} | MeanAUC={d['mean_auroc']:.4f} ({a1:.4f}/{a2:.4f}/{a3:.4f}) | MeanBr={d['mean_brier']:.5f}")

    print("\n=== TRACK B: 30-YR PENSION LDI SURPLUS ALLOCATION (10 bps / 25 bps) ===")
    for s, d in sorted(summary["track_b"]["summary"].items(), key=lambda kv: -kv[1]["surp_sharpe_10bps"]):
        print(
            f"  {s:24s} | SCAGR={d['surp_cagr']*100:+5.2f}% | SVol={d['surp_vol']*100:4.1f}% | "
            f"SSR10={d['surp_sharpe_10bps']:+.3f} | SSR25={d['surp_sharpe_25bps']:+.3f} | SCal={d['surp_calmar']:+.2f} | "
            f"MaxSDD={d['max_surp_dd']*100:5.1f}% | MinFR={d['min_fr']*100:5.1f}% | Br90={d['breach_90_pct']*100:4.1f}% | "
            f"22AstDD={d['asset_dd_22_23_margin']*100:5.1f}% | JK={d['jk_p_vs_prism']:.4f}"
        )

    print("\n=== TRACK B MODERN TIPS/ETF LDI (2005-01..2025-12, ZERO BACKFILL) ===")
    for s, d in sorted(summary["track_b"]["modern_etf"]["summary"].items(), key=lambda kv: -kv[1]["surp_sharpe_10bps"]):
        print(
            f"  {s:24s} | SCAGR={d['surp_cagr']*100:+5.2f}% | SSR10={d['surp_sharpe_10bps']:+.3f} | "
            f"SCal={d['surp_calmar']:+.2f} | MaxSDD={d['max_surp_dd']*100:5.1f}% | 22AstDD={d['asset_dd_22_23_margin']*100:5.1f}%"
        )

    print("\n=== TRACK C: 12-CELL CONFORMAL SOLVENCY-FLOOR GOVERNANCE ===")
    tc = summary["track_c"]
    print(
        f"  ACI Mean Err = {tc['mean_aci_err_pp']:.2f} pp vs GARCH {tc['mean_garch_err_pp']:.2f} pp "
        f"({tc['aci_wins_vs_garch']}/12 wins) vs Gauss {tc['mean_gauss_err_pp']:.2f} pp ({tc['aci_wins_vs_gauss']}/12 wins)"
    )

    print("\n=== DUAL-CUTOFF HOSTILE CORRUPTION ===")
    for cut, d in hostile.items():
        print(f"  {cut}: max_drift = {d['overall_max_drift']:.6e}")
    print(f"DONE in {summary['runtime_sec']:.1f}s")


if __name__ == "__main__":
    main()
