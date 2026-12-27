"""
BW-PENSION-LDI-PRISM: Publication-Grade 300-DPI 4-Panel Silver Jubilee Dashboard
Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RES_DIR = ROOT / "results"


def build_dashboard():
    with open(RES_DIR / "bw_pension_prism_summary.json", "r", encoding="utf-8") as f:
        s = json.load(f)
    npz = np.load(RES_DIR / "pension_oos.npz", allow_pickle=False)
    dates = pd.to_datetime(npz["track_b_dates"])

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "axes.edgecolor": "#444444",
            "axes.linewidth": 0.7,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel A: 30-Yr Pension Funding Ratio Path (FR_0 = 100%) Across 4 Crises
    ax = axes[0, 0]
    curves = [
        ("BW_PENSION_LDI_PRISM", "BW-PENSION-LDI-PRISM", "#0b3c5d", 2.2, "-"),
        ("Static_LDI_80Bond_20Eq", "Static LDI 80/20", "#1f78b4", 1.25, "--"),
        ("Static_60_40_Pension", "Static 60/40 Pension", "#6a3d9a", 1.2, "-."),
        ("Pure_LongUST_VUSTX", "Pure Long UST (VUSTX)", "#e67e22", 1.1, ":"),
        ("Levered_130_LDI_Margin", "Levered 130% LDI", "#c0392b", 1.0, "-"),
    ]
    for key, lbl, col, lw, ls in curves:
        rs = npz[f"tb_s10_{key}"]
        fr = np.cumprod(1.0 + rs) * 100.0
        d = s["track_b"]["summary"][key]
        ax.plot(dates, fr, label=f"{lbl} (SSR {d['surp_sharpe_10bps']:+.2f}, MinFR {d['min_fr']*100:.0f}%)", color=col, lw=lw, ls=ls)

    ax.axhline(100.0, color="#333333", lw=0.8, ls="--", alpha=0.6)
    ax.axhline(90.0, color="#c0392b", lw=0.8, ls=":", alpha=0.7)
    crises = [
        ("2000-03-01", "2003-03-31", "#f8d7da", "00-02\nStorm"),
        ("2007-10-01", "2009-06-30", "#fdebd0", "08\nGFC"),
        ("2020-01-01", "2020-12-31", "#fff3cd", "20\nZIRP"),
        ("2022-01-01", "2023-12-31", "#d6eaf8", "22-23\nLDI"),
    ]
    ax.set_ylim(54.0, 234.0)
    for c0, c1, col, txt in crises:
        ax.axvspan(pd.Timestamp(c0), pd.Timestamp(c1), color=col, alpha=0.42, zorder=0)
        mid = pd.Timestamp(c0) + (pd.Timestamp(c1) - pd.Timestamp(c0)) / 2
        ax.text(mid, 56.5, txt, ha="center", va="bottom", fontsize=6.4, color="#333333", fontweight="bold")
    ax.set_title("A. Track B: 30-Yr DB Pension Funding Ratio Path (Start 100%)")
    ax.set_ylabel("Funding Ratio A(t)/L(t) (%)")
    ax.grid(True, alpha=0.25, ls="--")
    ax.legend(loc="upper left", fontsize=6.5, framealpha=0.92)

    # Panel B: All 10 LDI Strategies Ranked by Surplus Sharpe (10 bps)
    ax = axes[0, 1]
    tb_sorted = sorted(s["track_b"]["summary"].items(), key=lambda kv: kv[1]["surp_sharpe_10bps"])
    names_b = [k.replace("_", " ") for k, _ in tb_sorted]
    srs = [v["surp_sharpe_10bps"] for _, v in tb_sorted]
    colors_b = ["#0b3c5d" if k == "BW_PENSION_LDI_PRISM" else "#5dade2" for k, _ in tb_sorted]
    y_pos = np.arange(len(names_b))
    ax.barh(y_pos, srs, color=colors_b, height=0.66, edgecolor="none")
    ax.axvline(0.0, color="#444444", lw=0.7)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names_b, fontsize=7.3)
    lo_x = min(0.0, min(srs) - 0.05)
    hi_x = max(srs) * 1.95
    for idx, (k, v) in enumerate(tb_sorted):
        fw = "bold" if k == "BW_PENSION_LDI_PRISM" else "normal"
        txt = f" {v['surp_sharpe_10bps']:+.3f} (SDD {v['max_surp_dd']*100:.1f}%, 22Ast:{v['asset_dd_22_23_margin']*100:.0f}%)"
        ax.text(max(0.0, v["surp_sharpe_10bps"]) + 0.01, idx, txt, va="center", fontsize=6.3, fontweight=fw, color="#1a1a1a")
    ax.set_xlim(lo_x, hi_x)
    ax.set_xlabel("Annualized Surplus Sharpe Ratio (10 bps TC, 360 OOS Months)")
    ax.set_title("B. Track B: All 10 Pension LDI Allocators (Surplus SR & 2022 Margin)")
    ax.grid(True, axis="x", alpha=0.25, ls="--")

    # Panel C: Track A Liability Surge & Deficit Shock AUROC (8 Models)
    ax = axes[1, 0]
    ta_mean = s["track_a"]["mean_3task"]
    ta_sorted = sorted(ta_mean.items(), key=lambda kv: kv[1]["mean_auroc"])
    names_a = [k.replace("_", " ") for k, _ in ta_sorted]
    a1_vals = [s["track_a"]["tasks"]["A1_LiabSurge_3m"]["summary"][k]["auroc"] for k, _ in ta_sorted]
    a2_vals = [s["track_a"]["tasks"]["A2_LiabSurge_6m"]["summary"][k]["auroc"] for k, _ in ta_sorted]
    a3_vals = [s["track_a"]["tasks"]["A3_DeficitShock_3m"]["summary"][k]["auroc"] for k, _ in ta_sorted]
    yp = np.arange(len(names_a))
    h = 0.25
    ax.barh(yp + h, a1_vals, height=h, color="#0b3c5d", label="Liab Surge (h=3m)")
    ax.barh(yp, a2_vals, height=h, color="#2e86c1", label="Liab Surge (h=6m)")
    ax.barh(yp - h, a3_vals, height=h, color="#e67e22", label="60/40 Deficit (h=3m)")
    ax.set_yticks(yp)
    ax.set_yticklabels(names_a, fontsize=7.5)
    for i, (k, _) in enumerate(ta_sorted):
        fw = "bold" if k == "BW_PENSION_REGIME" else "normal"
        m_auc = ta_mean[k]["mean_auroc"]
        ax.text(max(a1_vals[i], a2_vals[i], a3_vals[i]) + 0.008, i, f"Mean {m_auc:.3f}", va="center", fontsize=6.6, fontweight=fw)
    ax.set_xlim(0.45, 1.07)
    ax.set_ylim(-0.6, len(names_a) + 0.35)
    ax.set_xlabel("Out-of-Sample AUROC (Strict +1m BLS/Fed Publication Lags)")
    ax.set_title("C. Track A: Liability Surge & Deficit-Shock Regime AUROC (8 Models)")
    ax.grid(True, axis="x", alpha=0.25, ls="--")
    ax.legend(loc="upper center", ncol=3, fontsize=6.2, framealpha=0.94, handlelength=1.4, columnspacing=0.9)

    # Panel D: Track C 12-Cell Pension Solvency-Floor Conformal Error
    ax = axes[1, 1]
    cell_keys = list(s["track_c"]["cells"].keys())
    short_lbls = [
        k.replace("Liability_Ret_1m_", "Liab ")
        .replace("AAA_RateChg_1m_", "AAA ")
        .replace("Static6040_Surp_1m_", "6040 ")
        .replace("ETF_LDI_Surp_1m_", "ETF ")
        .replace("BW_LDI_Surp_1m_", "S1m ")
        .replace("BW_LDI_Surp_3m_", "S3m ")
        + "%"
        for k in cell_keys
    ]
    aci_e = [s["track_c"]["cells"][k]["aci"]["err_pp"] for k in cell_keys]
    garch_e = [s["track_c"]["cells"][k]["garch"]["err_pp"] for k in cell_keys]
    gauss_e = [s["track_c"]["cells"][k]["gauss"]["err_pp"] for k in cell_keys]
    x = np.arange(len(cell_keys))
    w_bar = 0.27
    ax.bar(x - w_bar, aci_e, width=w_bar, color="#0b3c5d", label=f"Multiplicative ACI (Mean {s['track_c']['mean_aci_err_pp']:.2f} pp)")
    ax.bar(x, garch_e, width=w_bar, color="#e67e22", label=f"GARCH-EWMA (Mean {s['track_c']['mean_garch_err_pp']:.2f} pp)")
    ax.bar(x + w_bar, gauss_e, width=w_bar, color="#95a5a6", label=f"Static Gaussian (Mean {s['track_c']['mean_gauss_err_pp']:.2f} pp)")
    ax.set_xticks(x)
    ax.set_xticklabels(short_lbls, rotation=32, ha="right", fontsize=6.6)
    ax.set_ylabel("|Empirical Coverage - Nominal| (pp, Lower = Better)")
    ax.set_title("D. Track C: 12-Cell Pension Solvency-Floor Conformal Error")
    ax.set_ylim(0.0, 3.90)
    ax.grid(True, axis="y", alpha=0.25, ls="--")
    ax.legend(loc="upper left", fontsize=6.8, framealpha=0.94)

    drift_max = max(v["overall_max_drift"] for v in s["hostile_corruption"].values())
    fig.suptitle(
        "BW-PENSION-LDI-PRISM: 34-Year Zero-Leakage DB Pension LDI, Solvency & Duration-Inflation Benchmark\n"
        f"Deen Aslam, Theo Coleman (BespokeWorks AI Ltd) | Silver Jubilee #25 | 20 Official Files | 360 OOS Mos | Dual Drift = {drift_max:.6e}",
        fontsize=10.3,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.935])
    out_path = RES_DIR / "bw_pension_prism_dashboard.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved dashboard -> {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    build_dashboard()
