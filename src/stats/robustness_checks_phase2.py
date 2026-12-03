#!/usr/bin/env python3
"""
Phase 2B-1: Reviewer-Proof Robustness Checks.

Executes three critical reviewer-proof validations on Phase 2 global metrics:
  1. ERA5-Land Permafrost / Cold-Dry Artifact Masking:
     Computes multi-year mean_annual_t2m (2000-2024) from aligned dataset (cached in
     /tmp/smm_nc_cache/), tests masks (mean_annual_t2m > 273.15 K & root_tau <= 24;
     mean_annual_t2m > 278.15 K & root_tau <= 24), and checks convergence with
     GLEAM v4.3a gleam_root_tau.
  2. Spatial-Cluster Robust Standard Errors (2 deg x 2 deg and 5 deg x 5 deg):
     Re-runs core double-edged trade-off regressions and greening + GLEAM transpiration
     interaction regressions with statsmodels cov_type="cluster" to account for spatial
     autocorrelation.
  3. GLEAM-Based Aridity x PFT Stratification:
     Full 4 Climate Zones x 4 Natural PFTs (crop_pct <= 20%) stratification using
     gleam_root_tau with 2 deg x 2 deg spatial-cluster SEs.

Outputs:
  - Log: outputs/logs/robustness_checks_phase2.log
  - Tables:
      outputs/tables/phase2b1_permafrost_convergence.csv
      outputs/tables/phase2b1_spatial_cluster_regressions.csv
      outputs/tables/phase2b1_gleam_aridity_pft_stratification.csv
"""

from __future__ import annotations

import gc
import logging
import resource
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import netCDF4 as nc4
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ALIGNED_NC = PROJECT_ROOT / "data" / "processed" / "global_phase2_aligned_0p25.nc"
METRICS_NC = PROJECT_ROOT / "data" / "processed" / "global_phase2_metrics_0p25.nc"
CACHE_ROOT = Path("/tmp/smm_nc_cache")
T2M_CACHE = CACHE_ROOT / "mean_annual_t2m_0p25.npy"

LOG_PATH = PROJECT_ROOT / "outputs" / "logs" / "robustness_checks_phase2.log"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"

AI_DRYLAND_THRESH = 0.65
CROP_NATURAL_MAX = 20.0
MIN_ANNUAL_GPP = 150.0

COV_COLS = [
    "mean_vpd",
    "mean_annual_tp",
    "aridity_index_oudin",
    "sev_dur_mean",
    "sev_peak_spei_mean",
]

PFT_LABELS = {1: "Forest", 2: "Shrubland", 3: "Savanna", 4: "Grassland"}
CLIMATE_ZONES = [
    ("Arid", 0.0, 0.20),
    ("Semi-arid", 0.20, 0.50),
    ("Dry sub-humid", 0.50, 0.65),
    ("Humid", 0.65, np.inf),
]


def setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("robustness_checks_phase2")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(log_path, mode="w", encoding="utf-8")):
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


def get_peak_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _read_2d(ds: nc4.Dataset, name: str) -> np.ndarray:
    raw = ds.variables[name][:, :]
    if np.ma.isMaskedArray(raw):
        return np.ma.filled(raw, np.nan).astype(np.float64)
    return np.asarray(raw, dtype=np.float64)


def load_or_compute_mean_annual_t2m(logger: logging.Logger) -> np.ndarray:
    """Compute 2000-2024 mean_annual_t2m (K) in 30-row strips and cache under /tmp/smm_nc_cache/."""
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    if T2M_CACHE.exists():
        arr = np.load(T2M_CACHE)
        logger.info("Loaded cached mean_annual_t2m from %s (shape=%s)", T2M_CACHE, arr.shape)
        return arr.astype(np.float64)

    logger.info("Computing multi-year mean_annual_t2m (2000-2024) in 30-row strips from %s ...", ALIGNED_NC.name)
    with nc4.Dataset(ALIGNED_NC, mode="r") as ds:
        n_lat = ds.dimensions["lat"].size
        n_lon = ds.dimensions["lon"].size
        out = np.full((n_lat, n_lon), np.nan, dtype=np.float32)
        for r0 in range(0, n_lat, 30):
            r1 = min(r0 + 30, n_lat)
            raw = ds.variables["t2m"][:, r0:r1, :]
            arr = np.ma.filled(raw, np.nan).astype(np.float32) if np.ma.isMaskedArray(raw) else np.asarray(raw, dtype=np.float32)
            with np.errstate(invalid="ignore"):
                out[r0:r1, :] = np.nanmean(arr, axis=0).astype(np.float32)
            del raw, arr
        gc.collect()
    np.save(T2M_CACHE, out)
    logger.info("Cached mean_annual_t2m to %s (p50=%.2f K)", T2M_CACHE, float(np.nanmedian(out)))
    return out.astype(np.float64)


def make_cluster_ids(lat: np.ndarray, lon: np.ndarray, deg: float) -> np.ndarray:
    lat_b = np.floor((lat + 90.0) / deg).astype(np.int64)
    lon_b = np.floor((lon + 180.0) / deg).astype(np.int64)
    return lat_b * 10000 + lon_b


def fit_ols_multi_se(
    y: np.ndarray,
    X: np.ndarray,
    col_names: List[str],
    cl2: np.ndarray,
    cl5: np.ndarray,
    target_var_name: str,
) -> Dict[str, float]:
    """Fit OLS and extract coefficient + HC3, 2x2 deg cluster, and 5x5 deg cluster SEs & p-values."""
    idx = col_names.index(target_var_name)
    model = sm.OLS(y, X)
    res_hc3 = model.fit(cov_type="HC3")
    res_cl2 = model.fit(cov_type="cluster", cov_kwds={"groups": cl2})
    res_cl5 = model.fit(cov_type="cluster", cov_kwds={"groups": cl5})
    return {
        "n": int(len(y)),
        "n_cl2": int(len(np.unique(cl2))),
        "n_cl5": int(len(np.unique(cl5))),
        "coef": float(res_hc3.params[idx]),
        "se_hc3": float(res_hc3.bse[idx]),
        "p_hc3": float(res_hc3.pvalues[idx]),
        "se_cl2": float(res_cl2.bse[idx]),
        "t_cl2": float(res_cl2.tvalues[idx]),
        "p_cl2": float(res_cl2.pvalues[idx]),
        "se_cl5": float(res_cl5.bse[idx]),
        "t_cl5": float(res_cl5.tvalues[idx]),
        "p_cl5": float(res_cl5.pvalues[idx]),
        "r2": float(res_hc3.rsquared),
    }


def main() -> int:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(LOG_PATH)
    logger.info("Starting Phase 2B-1: Permafrost Masking, Spatial-Cluster SEs & GLEAM Aridity x PFT")

    t2m_mean_2d = load_or_compute_mean_annual_t2m(logger)

    with nc4.Dataset(METRICS_NC, mode="r") as ds:
        lats = np.asarray(ds.variables["lat"][:], dtype=np.float64)
        lons = np.asarray(ds.variables["lon"][:], dtype=np.float64)
        mean_gpp = _read_2d(ds, "mean_annual_gpp")
        veg_mask = np.isfinite(mean_gpp) & (mean_gpp >= MIN_ANNUAL_GPP)
        vr, vc = np.where(veg_mask)

        cols = [
            "root_tau", "gleam_root_tau",
            "sev_res_mean", "sev_rec_mean", "sev_rec_p90", "sev_ext6_frac",
            "sev_dur_mean", "sev_peak_spei_mean",
            "aridity_index_oudin", "mean_vpd", "mean_annual_tp", "mean_annual_gpp",
            "gpp_trend", "gpp_trend_p", "gleam_et_trend", "gleam_et_trend_p",
            "crop_pct", "pft_group",
        ]
        d: Dict[str, np.ndarray] = {
            "lat": lats[vr],
            "lon": lons[vc],
            "mean_annual_t2m": t2m_mean_2d[vr, vc],
        }
        for c in cols:
            d[c] = _read_2d(ds, c)[vr, vc]

    df = pd.DataFrame(d)
    df["pft_int"] = np.where(np.isfinite(df["pft_group"]), np.rint(df["pft_group"]), -1).astype(int)
    df["pft_name"] = df["pft_int"].map(PFT_LABELS).fillna("Other")
    df["is_dryland"] = np.isfinite(df["aridity_index_oudin"]) & (df["aridity_index_oudin"] < AI_DRYLAND_THRESH)
    df["is_natural"] = np.isfinite(df["crop_pct"]) & (df["crop_pct"] <= CROP_NATURAL_MAX)

    def _cz(ai: float) -> str:
        if not np.isfinite(ai):
            return "Unknown"
        for name, lo, hi in CLIMATE_ZONES:
            if lo <= ai < hi:
                return name
        return "Humid"

    df["climate_zone"] = [_cz(v) for v in df["aridity_index_oudin"].values]
    df_dry = df[df["is_dryland"]].copy()
    df_dry_nat = df[df["is_dryland"] & df["is_natural"]].copy()
    df_nat = df[df["is_natural"]].copy()

    # =========================================================================
    # 1. ERA5-Land Permafrost / Cold-Dry Masking & Convergence with GLEAM
    # =========================================================================
    logger.info("=" * 106)
    logger.info("2B-1A: ERA5-Land PERMAFROST / COLD-DRY MASKING & CONVERGENCE WITH GLEAM v4.3a")
    logger.info("-" * 106)

    conv_rows: List[Dict[str, object]] = []
    masks = [
        ("Unmasked (tau<=36)", lambda s: (s["root_tau"] > 0) & (s["root_tau"] <= 36.0)),
        ("T2m > 273.15K (0C) & tau<=24", lambda s: (s["mean_annual_t2m"] > 273.15) & (s["root_tau"] > 0) & (s["root_tau"] <= 24.0)),
        ("T2m > 278.15K (5C) & tau<=24", lambda s: (s["mean_annual_t2m"] > 278.15) & (s["root_tau"] > 0) & (s["root_tau"] <= 24.0)),
        ("T2m > 283.15K (10C) & tau<=24", lambda s: (s["mean_annual_t2m"] > 283.15) & (s["root_tau"] > 0) & (s["root_tau"] <= 24.0)),
    ]

    for m_label, m_fn in masks:
        for dom_label, base_df in (("Global_Natural", df_nat), ("UNEP_Natural_Drylands", df_dry_nat)):
            s = base_df.dropna(subset=["root_tau", "gleam_root_tau", "mean_annual_t2m"])
            s = s[m_fn(s) & (s["gleam_root_tau"] > 0)]
            a = s["root_tau"].values
            b = s["gleam_root_tau"].values
            rs, ps = stats.spearmanr(a, b)
            rp, pp = stats.pearsonr(a, b)
            rlog, plog = stats.pearsonr(np.log(a), np.log(b))
            conv_rows.append(
                {
                    "domain": dom_label,
                    "mask": m_label,
                    "n": int(len(s)),
                    "era5_tau_med": float(np.median(a)),
                    "gleam_tau_med": float(np.median(b)),
                    "spearman_rho": float(rs),
                    "spearman_p": float(ps),
                    "pearson_r": float(rp),
                    "pearson_log_r": float(rlog),
                }
            )
            logger.info(
                "  %-22s | %-30s | n=%6d | ERA5_med=%5.2f | GLEAM_med=%5.2f | Spearman=%+.4f (p=%.1e) | Pearson_log=%+.4f",
                dom_label, m_label, len(s), np.median(a), np.median(b), rs, ps, rlog,
            )

    pd.DataFrame(conv_rows).to_csv(TABLE_DIR / "phase2b1_permafrost_convergence.csv", index=False)

    # =========================================================================
    # 2. Spatial-Cluster Robust Regressions (2x2 deg & 5x5 deg)
    # =========================================================================
    logger.info("=" * 106)
    logger.info("2B-1B: SPATIAL-CLUSTER ROBUST REGRESSIONS (HC3 vs 2x2 deg vs 5x5 deg CLUSTERS)")
    logger.info("-" * 106)

    cl_rows: List[Dict[str, object]] = []

    def _run_tradeoff_cluster(sub_df: pd.DataFrame, tau_col: str, spec_label: str) -> None:
        req = [tau_col, "sev_res_mean", "sev_rec_mean", "sev_rec_p90", "sev_ext6_frac"] + COV_COLS
        s = sub_df.dropna(subset=req).copy()
        if len(s) < 100:
            return
        tau = s[tau_col].values
        tau_c = tau - tau.mean()
        cov_m = s[COV_COLS].values
        cov_z = (cov_m - cov_m.mean(axis=0, keepdims=True)) / np.maximum(cov_m.std(axis=0, ddof=1, keepdims=True), 1e-9)
        X = np.column_stack([np.ones(len(s)), tau_c, cov_z])
        names = ["intercept", "tau_c"] + COV_COLS
        cl2 = make_cluster_ids(s["lat"].values, s["lon"].values, 2.0)
        cl5 = make_cluster_ids(s["lat"].values, s["lon"].values, 5.0)

        for target in ("sev_res_mean", "sev_rec_mean", "sev_rec_p90", "sev_ext6_frac"):
            st = fit_ols_multi_se(s[target].values, X, names, cl2, cl5, "tau_c")
            row = {"model_group": "Tradeoff", "spec": spec_label, "tau_var": tau_col, "target": target, **st}
            cl_rows.append(row)
            logger.info(
                "  %-36s | %-13s | n=%6d (c2=%4d, c5=%3d) | b=%+.4f | p_HC3=%.1e | p_cl2=%.1e | p_cl5=%.1e",
                spec_label, target, st["n"], st["n_cl2"], st["n_cl5"], st["coef"], st["p_hc3"], st["p_cl2"], st["p_cl5"],
            )

    # GLEAM v4.3a main specs
    _run_tradeoff_cluster(df_dry[df_dry["gleam_root_tau"] <= 36.0], "gleam_root_tau", "GLEAM_UNEP_Drylands")
    _run_tradeoff_cluster(df_dry_nat[df_dry_nat["gleam_root_tau"] <= 36.0], "gleam_root_tau", "GLEAM_UNEP_Nat_Drylands")

    # ERA5-Land permafrost-masked specs
    _run_tradeoff_cluster(
        df_dry_nat[(df_dry_nat["mean_annual_t2m"] > 273.15) & (df_dry_nat["root_tau"] <= 24.0)],
        "root_tau", "ERA5_NatDry_T273_tau24",
    )
    _run_tradeoff_cluster(
        df_dry_nat[(df_dry_nat["mean_annual_t2m"] > 278.15) & (df_dry_nat["root_tau"] <= 24.0)],
        "root_tau", "ERA5_NatDry_T278_tau24",
    )
    _run_tradeoff_cluster(
        df_dry_nat[(df_dry_nat["mean_annual_t2m"] > 283.15) & (df_dry_nat["root_tau"] <= 24.0)],
        "root_tau", "ERA5_NatDry_T283_tau24",
    )

    # Greening + GLEAM Transpiration Interaction with Spatial-Cluster SEs
    logger.info("--- Greening + GLEAM Et Interaction (Spatial-Cluster SEs, UNEP Natural Drylands) ---")
    for tau_col, spec_lbl, flt in (
        ("gleam_root_tau", "GLEAM_NatDry_Interact", lambda s: s["gleam_root_tau"] <= 36.0),
        ("root_tau", "ERA5_NatDry_T278_Interact", lambda s: (s["mean_annual_t2m"] > 278.15) & (s["root_tau"] <= 24.0)),
        ("root_tau", "ERA5_NatDry_All_Interact", lambda s: s["root_tau"] <= 36.0),
    ):
        req = [tau_col, "sev_rec_mean", "sev_rec_p90", "sev_ext6_frac", "gpp_trend", "gpp_trend_p", "gleam_et_trend", "gleam_et_trend_p", "pft_int"] + COV_COLS
        s = df_dry_nat.dropna(subset=req).copy()
        s = s[flt(s)]
        tau_z = (s[tau_col].values - s[tau_col].mean()) / max(s[tau_col].std(ddof=1), 1e-9)
        flag = (
            (s["gpp_trend"].values > 0) & (s["gpp_trend_p"].values < 0.05)
            & (s["gleam_et_trend"].values > 0) & (s["gleam_et_trend_p"].values < 0.05)
        ).astype(float)
        et_z = (s["gleam_et_trend"].values - s["gleam_et_trend"].mean()) / max(s["gleam_et_trend"].std(ddof=1), 1e-9)
        gpp_z = (s["gpp_trend"].values - s["gpp_trend"].mean()) / max(s["gpp_trend"].std(ddof=1), 1e-9)
        cov_m = s[COV_COLS].values
        cov_z = (cov_m - cov_m.mean(axis=0, keepdims=True)) / np.maximum(cov_m.std(axis=0, ddof=1, keepdims=True), 1e-9)
        pft_d = np.column_stack([(s["pft_int"].values == k).astype(float) for k in (1, 2, 3, 4)])
        cl2 = make_cluster_ids(s["lat"].values, s["lon"].values, 2.0)
        cl5 = make_cluster_ids(s["lat"].values, s["lon"].values, 5.0)

        X_bin = np.column_stack([np.ones(len(s)), tau_z, flag, tau_z * flag, cov_z, pft_d])
        names_bin = ["intercept", "tau_z", "flag", "tau_x_flag"] + COV_COLS + ["p1", "p2", "p3", "p4"]
        X_cnt = np.column_stack([np.ones(len(s)), tau_z, gpp_z, et_z, tau_z * gpp_z, tau_z * et_z, cov_z, pft_d])
        names_cnt = ["intercept", "tau_z", "gpp_z", "et_z", "tau_x_gpp", "tau_x_et"] + COV_COLS + ["p1", "p2", "p3", "p4"]

        for target in ("sev_rec_mean", "sev_rec_p90", "sev_ext6_frac"):
            st_b = fit_ols_multi_se(s[target].values, X_bin, names_bin, cl2, cl5, "tau_x_flag")
            cl_rows.append({"model_group": "Interact_Binary", "spec": spec_lbl, "tau_var": tau_col, "target": target, **st_b})
            st_c = fit_ols_multi_se(s[target].values, X_cnt, names_cnt, cl2, cl5, "tau_x_et")
            cl_rows.append({"model_group": "Interact_Cont_Et", "spec": spec_lbl, "tau_var": tau_col, "target": target, **st_c})
            logger.info(
                "  %-26s | %-13s | Bin(tau*sig)=%+.4f (p2=%.1e, p5=%.1e) | Cont(tau*Et)=%+.4f (p2=%.1e, p5=%.1e)",
                spec_lbl, target, st_b["coef"], st_b["p_cl2"], st_b["p_cl5"], st_c["coef"], st_c["p_cl2"], st_c["p_cl5"],
            )

    pd.DataFrame(cl_rows).to_csv(TABLE_DIR / "phase2b1_spatial_cluster_regressions.csv", index=False)

    # =========================================================================
    # 3. GLEAM-Based Aridity x PFT Stratification (crop_pct <= 20%)
    # =========================================================================
    logger.info("=" * 106)
    logger.info("2B-1C: GLEAM v4.3a ARIDITY x PFT STRATIFICATION (crop_pct <= 20%%, 2x2 deg Cluster SEs)")
    logger.info("-" * 106)

    strat_rows: List[Dict[str, object]] = []

    def _eval_gleam_stratum(sub_s: pd.DataFrame, stype: str, cz_lbl: str, pft_lbl: str) -> None:
        req = ["gleam_root_tau", "sev_res_mean", "sev_rec_mean", "sev_rec_p90", "sev_ext6_frac"] + COV_COLS
        s = sub_s.dropna(subset=req).copy()
        s = s[(s["gleam_root_tau"] > 0) & (s["gleam_root_tau"] <= 36.0)]
        if len(s) < 50:
            return
        tau_c = s["gleam_root_tau"].values - s["gleam_root_tau"].mean()
        cov_m = s[COV_COLS].values
        cov_z = (cov_m - cov_m.mean(axis=0, keepdims=True)) / np.maximum(cov_m.std(axis=0, ddof=1, keepdims=True), 1e-9)
        X = np.column_stack([np.ones(len(s)), tau_c, cov_z])
        names = ["intercept", "tau_c"] + COV_COLS
        cl2 = make_cluster_ids(s["lat"].values, s["lon"].values, 2.0)
        cl5 = make_cluster_ids(s["lat"].values, s["lon"].values, 5.0)

        st_res = fit_ols_multi_se(s["sev_res_mean"].values, X, names, cl2, cl5, "tau_c")
        st_rec = fit_ols_multi_se(s["sev_rec_mean"].values, X, names, cl2, cl5, "tau_c")
        st_p90 = fit_ols_multi_se(s["sev_rec_p90"].values, X, names, cl2, cl5, "tau_c")
        st_ex6 = fit_ols_multi_se(s["sev_ext6_frac"].values, X, names, cl2, cl5, "tau_c")

        strat_rows.append(
            {
                "stratum_type": stype,
                "climate_zone": cz_lbl,
                "pft": pft_lbl,
                "n_pixels": int(len(s)),
                "gleam_tau_med": float(s["gleam_root_tau"].median()),
                "sev_res_mean": float(s["sev_res_mean"].mean()),
                "sev_rec_mean": float(s["sev_rec_mean"].mean()),
                "sev_rec_p90_mean": float(s["sev_rec_p90"].mean()),
                "sev_ext6_pct": float(100.0 * s["sev_ext6_frac"].mean()),
                "beta_res": st_res["coef"], "p_res_cl2": st_res["p_cl2"], "p_res_cl5": st_res["p_cl5"],
                "beta_rec": st_rec["coef"], "p_rec_cl2": st_rec["p_cl2"], "p_rec_cl5": st_rec["p_cl5"],
                "beta_p90": st_p90["coef"], "p_p90_cl2": st_p90["p_cl2"], "p_p90_cl5": st_p90["p_cl5"],
                "beta_ext6": st_ex6["coef"], "p_ext6_cl2": st_ex6["p_cl2"], "p_ext6_cl5": st_ex6["p_cl5"],
            }
        )

    for pft_name in ("Forest", "Shrubland", "Savanna", "Grassland"):
        _eval_gleam_stratum(df_dry_nat[df_dry_nat["pft_name"] == pft_name], "PFT_Dryland", "UNEP_Dryland", pft_name)

    df_nat_pft4 = df_nat[df_nat["pft_int"].isin([1, 2, 3, 4])].copy()
    for cz_name, _, _ in CLIMATE_ZONES:
        _eval_gleam_stratum(df_nat_pft4[df_nat_pft4["climate_zone"] == cz_name], "Climate_Zone", cz_name, "All_Natural_PFT")

    for cz_name, _, _ in CLIMATE_ZONES:
        for pft_name in ("Forest", "Shrubland", "Savanna", "Grassland"):
            _eval_gleam_stratum(
                df_nat_pft4[(df_nat_pft4["climate_zone"] == cz_name) & (df_nat_pft4["pft_name"] == pft_name)],
                "Aridity_x_PFT", cz_name, pft_name,
            )

    gstrat_df = pd.DataFrame(strat_rows)
    gstrat_df.to_csv(TABLE_DIR / "phase2b1_gleam_aridity_pft_stratification.csv", index=False)

    for stype in ("PFT_Dryland", "Climate_Zone", "Aridity_x_PFT"):
        logger.info("--- GLEAM Stratification: %s ---", stype)
        for _, r in gstrat_df[gstrat_df["stratum_type"] == stype].iterrows():
            logger.info(
                "  %-14s | %-15s | n=%6d | g_tau=%4.2f | P90=%5.2f | Ext6=%4.1f%% | b_res=%+.4f (p2=%.1e) | b_p90=%+.4f (p2=%.1e) | b_ex6=%+.4f (p2=%.1e)",
                r["climate_zone"], r["pft"], int(r["n_pixels"]), r["gleam_tau_med"],
                r["sev_rec_p90_mean"], r["sev_ext6_pct"],
                r["beta_res"], r["p_res_cl2"], r["beta_p90"], r["p_p90_cl2"], r["beta_ext6"], r["p_ext6_cl2"],
            )

    peak_mb = get_peak_mb()
    logger.info("=" * 106)
    logger.info("Step 2B-1 completed cleanly. Peak RSS = %.1f MB (%.2f GB) | Safe (<6 GB): %s", peak_mb, peak_mb / 1024.0, peak_mb < 6144.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
