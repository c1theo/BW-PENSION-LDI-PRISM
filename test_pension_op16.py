"""
BW-PENSION-LDI-PRISM: OP-16 Independent Zero-Leakage Verification Suite
Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
"""
from __future__ import annotations

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import ast
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from pension_data import ALL_DATA_FILES, DATA_DIR, ROOT, build_feature_and_target_tables, load_raw_panel
from pension_engine import run_track_a, run_track_b, run_track_c

RES_DIR = ROOT / "results"


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_1_manifest_sha256_and_zero_backfill():
    mpath = DATA_DIR / "manifest_sha256.json"
    assert mpath.exists(), "manifest_sha256.json missing"
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    assert len(manifest) == 20, f"Expected 20 pinned files, got {len(manifest)}"
    for fn in ALL_DATA_FILES:
        p = DATA_DIR / fn
        assert p.exists(), f"Missing official file: {fn}"
        assert manifest[fn]["sha256"] == _sha256(p), f"SHA-256 mismatch on {fn}"
        assert manifest[fn]["bytes"] == p.stat().st_size

    raw = load_raw_panel()
    # Strict zero pre-inception backfill verification on VFISX, SPY, TLT, LQD, SHY, TIP
    assert raw.loc[:"1991-09-30", "PX_VFISX"].isna().all(), "VFISX backfilled!"
    assert raw.loc[:"1992-12-31", "PX_SPY"].isna().all(), "SPY backfilled!"
    assert raw.loc[:"2002-06-30", "PX_TLT"].isna().all(), "TLT backfilled!"
    assert raw.loc[:"2002-06-30", "PX_LQD"].isna().all(), "LQD backfilled!"
    assert raw.loc[:"2002-06-30", "PX_SHY"].isna().all(), "SHY backfilled!"
    assert raw.loc[:"2003-11-30", "PX_TIP"].isna().all(), "TIP backfilled!"

    tbl = build_feature_and_target_tables(raw)
    assert int(tbl["feats"].isna().sum().sum()) == 0, "Unexpected NaNs in core feature panel"


def test_2_independent_zero_shared_code_npz_replay():
    s = json.loads((RES_DIR / "bw_pension_prism_summary.json").read_text(encoding="utf-8"))
    npz = np.load(RES_DIR / "pension_oos.npz", allow_pickle=False)

    max_drift = 0.0
    for tk in ["A1_LiabSurge_3m", "A2_LiabSurge_6m", "A3_DeficitShock_3m"]:
        y = npz[f"ta_{tk}_y"].astype(np.float64)
        for m, vals in s["track_a"]["tasks"][tk]["summary"].items():
            p = np.clip(npz[f"ta_{tk}_p_{m}"].astype(np.float64), 1e-6, 1.0 - 1e-6)
            pos = p[y == 1.0]
            neg = p[y == 0.0]
            ranks = stats.rankdata(np.concatenate([pos, neg]))
            auc = float((np.sum(ranks[: len(pos)]) - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))
            br = float(np.mean((p - y) ** 2))
            max_drift = max(max_drift, abs(auc - vals["auroc"]), abs(br - vals["brier"]))

    R = npz["track_b_R_oos"].astype(np.float64)
    rf = npz["track_b_rf_oos"].astype(np.float64)
    rl = npz["track_b_rl_oos"].astype(np.float64)
    T, N = R.shape
    repo_m = 0.0025 / 12.0
    for strat, vals in s["track_b"]["summary"].items():
        W = npz[f"tb_w_{strat}"].astype(np.float64)
        for tc_bps, key_sr in [(10.0, "surp_sharpe_10bps"), (25.0, "surp_sharpe_25bps")]:
            w_prev = np.zeros(N, dtype=np.float64)
            nr = np.zeros(T, dtype=np.float64)
            for t in range(T):
                to = float(np.sum(np.abs(W[t] - w_prev)))
                cw = 1.0 - float(np.sum(W[t]))
                cr = cw * rf[t] if cw >= 0.0 else cw * (rf[t] + repo_m)
                gross = float(np.dot(W[t], R[t])) + cr
                nr[t] = gross - (tc_bps / 10000.0) * to
                w_prev = W[t] * (1.0 + R[t]) / (1.0 + gross)
            rs = (1.0 + nr) / (1.0 + rl) - 1.0
            ssr = float((np.mean(rs) / np.std(rs, ddof=1)) * math.sqrt(12.0))
            max_drift = max(max_drift, abs(ssr - vals[key_sr]))

    for ck, cvals in s["track_c"]["cells"].items():
        y = npz[f"tc_{ck}_y_eval"]
        nom = float(cvals["nominal"])
        for mname in ["aci", "garch", "gauss"]:
            lo = npz[f"tc_{ck}_{mname}_lo"]
            hi = npz[f"tc_{ck}_{mname}_hi"]
            cov = float(np.mean((y >= lo) & (y <= hi)))
            err_pp = abs(cov - nom) * 100.0
            max_drift = max(max_drift, abs(cov - cvals[mname]["cov"]), abs(err_pp - cvals[mname]["err_pp"]))

    assert max_drift < 1e-10, f"Independent NPZ replay drift exceeded 1e-10: {max_drift:.3e}"


def test_3_live_dual_cutoff_hostile_corruption():
    raw = load_raw_panel()
    tbl_clean = build_feature_and_target_tables(raw)
    ta_c = run_track_a(tbl_clean, fast_mode=True)
    tb_c = run_track_b(tbl_clean, fast_mode=True)
    tc_c = run_track_c(tbl_clean, tb_c)

    for cut in ["2010-12-31", "2020-12-31"]:
        cut_ts = pd.Timestamp(cut)
        raw_bad = raw.copy()
        raw_bad.loc[raw_bad.index > cut_ts, :] = 1e9
        tbl_b = build_feature_and_target_tables(raw_bad)
        ta_b = run_track_a(tbl_b, fast_mode=True)
        tb_b = run_track_b(tbl_b, fast_mode=True)
        tc_b = run_track_c(tbl_b, tb_b)

        for tk in ["A1_LiabSurge_3m", "A2_LiabSurge_6m", "A3_DeficitShock_3m"]:
            pre = ta_c[tk]["oos_dates"] <= cut_ts
            for m in ta_c[tk]["preds"]:
                diff = float(np.max(np.abs(ta_c[tk]["preds"][m][pre] - ta_b[tk]["preds"][m][pre])))
                assert diff == 0.0, f"Track A drift {diff} on {tk}/{m} at {cut}"

        pre_b = tb_c["oos_dates"] <= cut_ts
        for st in tb_c["surp10_map"]:
            diff_r = float(np.max(np.abs(tb_c["surp10_map"][st][pre_b] - tb_b["surp10_map"][st][pre_b])))
            assert diff_r == 0.0, f"Track B drift {diff_r} on {st} at {cut}"

        pre_c = tb_c["oos_dates"][36:] <= cut_ts
        for lbl in ["90", "95"]:
            k = f"BW_LDI_Surp_1m_{lbl}"
            for ak in ["aci_lo", "aci_hi", "garch_lo", "garch_hi"]:
                diff_c = float(np.max(np.abs(tc_c["cells"][k]["arrays"][ak][pre_c] - tc_b["cells"][k]["arrays"][ak][pre_c])))
                assert diff_c == 0.0, f"Track C drift {diff_c} on {k}/{ak} at {cut}"


def test_4_shuffled_null_permutation_sanity():
    npz = np.load(RES_DIR / "pension_oos.npz", allow_pickle=False)
    rng = np.random.default_rng(2026)
    for tk in ["A1_LiabSurge_3m", "A2_LiabSurge_6m", "A3_DeficitShock_3m"]:
        y = npz[f"ta_{tk}_y"]
        p = npz[f"ta_{tk}_p_BW_PENSION_REGIME"]
        null_aucs = []
        for _ in range(25):
            yp = rng.permutation(y)
            pos = p[yp == 1.0]
            neg = p[yp == 0.0]
            ranks = stats.rankdata(np.concatenate([pos, neg]))
            null_aucs.append(float((np.sum(ranks[: len(pos)]) - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg))))
        mean_null = float(np.mean(null_aucs))
        assert abs(mean_null - 0.5) < 0.06, f"Shuffled null AUROC anomaly on {tk}: {mean_null:.4f}"


def test_5_ast_no_banned_imports_and_realtime_lags():
    for pyf in ROOT.glob("*.py"):
        tree = ast.parse(pyf.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for al in node.names:
                    assert "tabpfn" not in al.name.lower(), f"Banned import in {pyf.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert "tabpfn" not in node.module.lower(), f"Banned import in {pyf.name}"

    src = (ROOT / "pension_data.py").read_text(encoding="utf-8")
    assert 'raw["CPIAUCSL"].shift(1)' in src, "Missing +1m CPI lag"
    assert 'raw["CPILFESL"].shift(1)' in src, "Missing +1m Core CPI lag"
    assert 'raw["UNRATE"].shift(1)' in src and 'raw["INDPRO"].shift(1)' in src, "Missing +1m BLS/Fed lag"


def test_6_public_hygiene_and_summary_integrity():
    s = json.loads((RES_DIR / "bw_pension_prism_summary.json").read_text(encoding="utf-8"))
    for cut, d in s["hostile_corruption"].items():
        assert d["overall_max_drift"] == 0.0, f"Summary hostile drift non-zero at {cut}"

    # Generic hygiene checks across ALL public code, markdown, and JSON files
    dash_pat = re.compile(r"[\u2013\u2014]")
    local_path_pat = re.compile(r"[A-Za-z]:\\Users\\|/home/[a-zA-Z0-9_-]+/")
    handle_pat = re.compile(r"(?<![A-Za-z0-9._%+-])@[a-z][a-z0-9_-]{2,}")

    scan_files = (
        list(ROOT.glob("*.py"))
        + list(ROOT.glob("*.md"))
        + list(ROOT.glob("*.json"))
        + list((ROOT / "data").glob("*.json"))
        + list((ROOT / "results").glob("*.json"))
    )
    for fp in scan_files:
        txt = fp.read_text(encoding="utf-8")
        assert not dash_pat.search(txt), f"Typography dash found in {fp.name}"
        assert not local_path_pat.search(txt), f"Local path leak in {fp.name}"
        assert not handle_pat.search(txt), f"Mention handle found in {fp.name}"
