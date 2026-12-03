#!/usr/bin/env python3
"""
Phase 2B-3: 45-Year GLEAM Soil Moisture Memory Evolution (1980-2024),
Nonlinear GBDT Attribution (HistGradientBoosting + Permutation Importance),
and Standardized Path Analysis / SEM.

1. 1980-2024 GLEAM v4.3a SMrz Evolution:
   Directly reads yearly files 1980..2024 from data/raw/gleam/SMrz/, resamples to
   0.25 deg reference grid over global vegetated pixels, compares 1980-2001 vs.
   2002-2024 (Fisher's z-test on lag-1 r1 & delta tau), computes area-weighted
   significant strengthening share, and tests spatial coupling with greening/transpiration.
2. Nonlinear Attribution:
   sklearn HistGradientBoostingRegressor with spatial-block held-out evaluation and
   permutation importance for sev_res_mean and sev_rec_p90 in UNEP Natural Drylands.
3. Structural Equation Modeling / Path Analysis (SEM):
   Standardized recursive path model with 2x2 deg spatial-cluster SEs quantifying
   direct, indirect, and total effects of gleam_root_tau, mean_vpd, AI_oudin,
   gleam_et_trend, and gpp_trend on Resistance and P90 Recovery Lag.

Outputs:
  - NetCDF4: data/processed/global_phase2b_gleam_45yr_evolution_0p25.nc
  - Tables:
      outputs/tables/phase2b3_gleam_45yr_evolution.csv
      outputs/tables/phase2b3_gbdt_permutation_importance.csv
      outputs/tables/phase2b3_sem_path_effects.csv
  - Log: outputs/logs/analyze_evolution_attribution.log
"""

from __future__ import annotations

import gc
import logging
import os
import resource
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import netCDF4 as nc4
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
import statsmodels.api as sm
import xarray as xr

PROJECT_ROOT = Path(__file__).resolve().parents[2]
METRICS_NC = PROJECT_ROOT / "data" / "processed" / "global_phase2_metrics_0p25.nc"
GLEAM_SMRZ_DIR = PROJECT_ROOT / "data" / "raw" / "gleam" / "SMrz"
OUT_NC = PROJECT_ROOT / "data" / "processed" / "global_phase2b_gleam_45yr_evolution_0p25.nc"
CACHE_ROOT = Path("/tmp/smm_nc_cache")
LOG_PATH = PROJECT_ROOT / "outputs" / "logs" / "analyze_evolution_attribution.log"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"

MIN_ANNUAL_GPP = 150.0
AI_DRYLAND_THRESH = 0.65
CROP_NATURAL_MAX = 20.0
MIN_VALID_MONTHS = 36
SMM_P_ALPHA = 0.05


def setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("analyze_evolution_attribution")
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


def make_cluster_ids(lat: np.ndarray, lon: np.ndarray, deg: float = 2.0) -> np.ndarray:
    return np.floor((lat + 90.0) / deg).astype(np.int64) * 10000 + np.floor((lon + 180.0) / deg).astype(np.int64)


def compute_window_smm_1d(arr_nt: np.ndarray, months_1d: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Vectorized detrend + monthly z-score + lag-1 r1, n_pairs, and tau (months) on shape (N_pix, T).
    """
    n_pix, n_t = arr_nt.shape
    y = arr_nt.astype(np.float64, copy=False)
    finite = np.isfinite(y)
    n_valid = finite.sum(axis=1)

    det = np.full((n_pix, n_t), np.nan, dtype=np.float64)
    x = np.arange(n_t, dtype=np.float64)
    x_c = x - x.mean()
    sxx = float(np.sum(x_c * x_c))

    full_m = n_valid == n_t
    if full_m.any():
        yf = y[full_m]
        ym = yf.mean(axis=1, keepdims=True)
        b = ((yf - ym) @ x_c) / sxx
        det[full_m] = (yf - ym) - b[:, None] * x_c[None, :]

    for idx in np.where((n_valid >= MIN_VALID_MONTHS) & (~full_m))[0]:
        m = finite[idx]
        xm = x[m]
        ym_v = y[idx, m]
        xm_c = xm - xm.mean()
        ym_c = ym_v - ym_v.mean()
        den = float(np.sum(xm_c * xm_c))
        if den > 1e-12:
            det[idx, m] = ym_c - (float(np.sum(xm_c * ym_c)) / den) * xm_c

    anom = np.full((n_pix, n_t), np.nan, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        for mo in range(1, 13):
            mi = np.where(months_1d == mo)[0]
            if mi.size < 2:
                continue
            sub = det[:, mi]
            cnt = np.isfinite(sub).sum(axis=1)
            mu = np.nanmean(sub, axis=1)
            sd = np.nanstd(sub, axis=1, ddof=1)
            ok = (cnt >= 2) & np.isfinite(sd) & (sd > 1e-6)
            anom[:, mi] = np.where(ok[:, None], (sub - mu[:, None]) / sd[:, None], np.nan)

        x0, x1 = anom[:, :-1], anom[:, 1:]
        vp = np.isfinite(x0) & np.isfinite(x1)
        npairs = vp.sum(axis=1)
        a = np.where(vp, x0, 0.0)
        b = np.where(vp, x1, 0.0)
        ma = np.where(npairs > 0, a.sum(axis=1) / npairs, np.nan)
        mb = np.where(npairs > 0, b.sum(axis=1) / npairs, np.nan)
        da = np.where(vp, x0 - ma[:, None], 0.0)
        db = np.where(vp, x1 - mb[:, None], 0.0)
        num = (da * db).sum(axis=1)
        den = np.sqrt((da * da).sum(axis=1) * (db * db).sum(axis=1))
        r1 = np.where((npairs >= MIN_VALID_MONTHS - 1) & (den > 1e-12), num / den, np.nan)
        r1 = np.clip(r1, -0.9999, 0.9999)
        dof = np.maximum(npairs - 2, 1)
        t_st = r1 * np.sqrt(dof / np.maximum(1.0 - r1 * r1, 1e-15))
        p1 = np.where(np.isfinite(r1), 2.0 * stats.t.sf(np.abs(t_st), df=dof), np.nan)
        ok_t = np.isfinite(r1) & (r1 > 0.0) & (r1 < 1.0) & np.isfinite(p1) & (p1 < SMM_P_ALPHA)
        tau = np.where(ok_t, -1.0 / np.log(np.where(ok_t, r1, 0.5)), np.nan)

    return r1.astype(np.float32), npairs.astype(np.int32), tau.astype(np.float32)


def run_gleam_45yr_evolution(
    lats: np.ndarray,
    lons: np.ndarray,
    vr: np.ndarray,
    vc: np.ndarray,
    logger: logging.Logger,
) -> Dict[str, np.ndarray]:
    """
    Read 1980..2024 GLEAM v4.3a SMrz yearly files, interpolate onto 0.25 deg grid,
    extract vegetated pixels (N_veg ~ 203k), and compare 1980-2001 vs. 2002-2024.
    """
    n_veg = len(vr)
    lat_min, lat_max = float(lats[0]) - 0.5, float(lats[-1]) + 0.5

    def _load_window(yr_start: int, yr_end: int) -> Tuple[np.ndarray, np.ndarray]:
        n_yrs = yr_end - yr_start + 1
        buf = np.full((n_veg, n_yrs * 12), np.nan, dtype=np.float32)
        months = np.tile(np.arange(1, 13, dtype=np.int32), n_yrs)
        for yi, yr in enumerate(range(yr_start, yr_end + 1)):
            matches = sorted(GLEAM_SMRZ_DIR.glob(f"*_{yr}_*.nc"))
            if not matches:
                logger.warning("Missing GLEAM SMrz file for %d", yr)
                continue
            with xr.open_dataset(matches[0], engine="netcdf4") as ds_y:
                v_in = "SMrz" if "SMrz" in ds_y.data_vars else list(ds_y.data_vars)[0]
                da = ds_y[v_in]
                if float(da["lat"][0]) > float(da["lat"][-1]):
                    da = da.sortby("lat")
                if float(da["lon"][0]) > float(da["lon"][-1]):
                    da = da.sortby("lon")
                da = da.sel(lat=slice(lat_min, lat_max))
                da_i = da.interp(lat=lats, lon=lons, method="linear").values.astype(np.float32)
                n_mo = min(12, da_i.shape[0])
                buf[:, yi * 12 : yi * 12 + n_mo] = da_i[:n_mo, vr, vc].T
                del da, da_i
        gc.collect()
        return buf, months

    logger.info("Loading GLEAM v4.3a SMrz Window 1: 1980-2001 (22 yr, 264 mo) ...")
    buf1, mo1 = _load_window(1980, 2001)
    r1_e, n_e, tau_e = compute_window_smm_1d(buf1, mo1)
    del buf1
    gc.collect()
    logger.info("Computed 1980-2001 GLEAM tau (valid=%d, p50=%.2f mo) | Peak RSS=%.1f MB",
                int(np.isfinite(tau_e).sum()), float(np.nanmedian(tau_e)), get_peak_mb())

    logger.info("Loading GLEAM v4.3a SMrz Window 2: 2002-2024 (23 yr, 276 mo) ...")
    buf2, mo2 = _load_window(2002, 2024)
    r1_l, n_l, tau_l = compute_window_smm_1d(buf2, mo2)
    del buf2
    gc.collect()
    logger.info("Computed 2002-2024 GLEAM tau (valid=%d, p50=%.2f mo) | Peak RSS=%.1f MB",
                int(np.isfinite(tau_l).sum()), float(np.nanmedian(tau_l)), get_peak_mb())

    # Fisher's z-test on difference in lag-1 autocorrelation (r1_late vs r1_early)
    with np.errstate(invalid="ignore", divide="ignore"):
        z_e = np.arctanh(np.clip(r1_e.astype(np.float64), -0.9999, 0.9999))
        z_l = np.arctanh(np.clip(r1_l.astype(np.float64), -0.9999, 0.9999))
        se_z = np.sqrt(1.0 / np.maximum(n_e - 3, 1) + 1.0 / np.maximum(n_l - 3, 1))
        z_diff = (z_l - z_e) / se_z
        p_diff = np.where(np.isfinite(z_diff) & np.isfinite(tau_e) & np.isfinite(tau_l), 2.0 * stats.norm.sf(np.abs(z_diff)), np.nan)
        delta_tau = np.where(np.isfinite(tau_e) & np.isfinite(tau_l), tau_l - tau_e, np.nan)

    return {
        "tau_1980_2001": tau_e.astype(np.float32),
        "tau_2002_2024": tau_l.astype(np.float32),
        "delta_tau": delta_tau.astype(np.float32),
        "delta_tau_p": p_diff.astype(np.float32),
    }


def main() -> int:
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(LOG_PATH)
    logger.info("Starting Phase 2B-3: 45-Year GLEAM Evolution, GBDT Nonlinear Attribution & SEM Path Analysis")

    with nc4.Dataset(METRICS_NC, mode="r") as ds:
        lats = np.asarray(ds.variables["lat"][:], dtype=np.float64)
        lons = np.asarray(ds.variables["lon"][:], dtype=np.float64)
        n_lat, n_lon = len(lats), len(lons)
        cos_lat_2d = np.broadcast_to(np.cos(np.deg2rad(lats))[:, None], (n_lat, n_lon))

        mean_gpp = _read_2d(ds, "mean_annual_gpp")
        veg_mask = np.isfinite(mean_gpp) & (mean_gpp >= MIN_ANNUAL_GPP)
        vr, vc = np.where(veg_mask)

        cols = [
            "gleam_root_tau", "root_tau",
            "sev_res_mean", "sev_rec_mean", "sev_rec_p90", "sev_ext6_frac",
            "sev_dur_mean", "sev_peak_spei_mean",
            "aridity_index_oudin", "mean_vpd", "mean_annual_tp", "mean_annual_gpp",
            "gpp_trend", "gpp_trend_p", "gleam_et_trend", "gleam_et_trend_p", "gleam_e_trend",
            "crop_pct", "pft_group",
        ]
        d: Dict[str, np.ndarray] = {
            "lat": lats[vr],
            "lon": lons[vc],
            "cos_lat": cos_lat_2d[vr, vc],
        }
        for c in cols:
            d[c] = _read_2d(ds, c)[vr, vc]

    # =========================================================================
    # PART 1: 1980-2024 GLEAM v4.3a 45-Year Memory Evolution
    # =========================================================================
    logger.info("=" * 106)
    logger.info("2B-3A: 45-YEAR GLEAM v4.3a SOIL MOISTURE MEMORY EVOLUTION (1980-2001 vs. 2002-2024)")
    logger.info("-" * 106)

    evo = run_gleam_45yr_evolution(lats, lons, vr, vc, logger)
    for k, v in evo.items():
        d[k] = v

    # Save 2D NetCDF4 of 45-year evolution via /tmp/smm_nc_cache/
    staged = CACHE_ROOT / f"staged_{OUT_NC.name}"
    if staged.exists():
        staged.unlink()
    with nc4.Dataset(staged, mode="w", format="NETCDF4") as dso:
        dso.createDimension("lat", n_lat)
        dso.createDimension("lon", n_lon)
        vlat = dso.createVariable("lat", "f4", ("lat",))
        vlat[:] = lats.astype(np.float32)
        vlon = dso.createVariable("lon", "f4", ("lon",))
        vlon[:] = lons.astype(np.float32)
        for k, lname, units in (
            ("tau_1980_2001", "GLEAM v4.3a root-zone SMM (1980-2001)", "months"),
            ("tau_2002_2024", "GLEAM v4.3a root-zone SMM (2002-2024)", "months"),
            ("delta_tau", "Change in GLEAM root-zone SMM (2002-2024 minus 1980-2001)", "months"),
            ("delta_tau_p", "Fisher z-test p-value for lag-1 autocorrelation shift", "1"),
        ):
            grid = np.full((n_lat, n_lon), np.nan, dtype=np.float32)
            grid[vr, vc] = evo[k]
            var = dso.createVariable(k, "f4", ("lat", "lon"), zlib=True, complevel=4, fill_value=np.float32(np.nan))
            var.long_name = lname
            var.units = units
            var[:, :] = grid
        dso.title = "Phase 2B-3 GLEAM v4.3a 45-Year Soil Moisture Memory Evolution (1980-2024)"
        dso.created_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    tmp_dst = OUT_NC.with_suffix(".nc.tmp")
    if tmp_dst.exists():
        tmp_dst.unlink()
    shutil.move(str(staged), str(tmp_dst))
    os.replace(tmp_dst, OUT_NC)
    logger.info("Saved %s (%.2f MB)", OUT_NC, OUT_NC.stat().st_size / (1024 * 1024))

    df = pd.DataFrame(d)
    df["is_dryland"] = np.isfinite(df["aridity_index_oudin"]) & (df["aridity_index_oudin"] < AI_DRYLAND_THRESH)
    df["is_natural"] = np.isfinite(df["crop_pct"]) & (df["crop_pct"] <= CROP_NATURAL_MAX)

    evo_rows = []
    for dom_name, mask_dom in (
        ("Global_Vegetated", np.ones(len(df), dtype=bool)),
        ("UNEP_Drylands", df["is_dryland"].values),
        ("UNEP_Natural_Drylands", (df["is_dryland"] & df["is_natural"]).values),
    ):
        s = df[mask_dom].dropna(subset=["tau_1980_2001", "tau_2002_2024", "delta_tau", "delta_tau_p"])
        w = s["cos_lat"].values
        w_sum = float(w.sum())
        dt = s["delta_tau"].values
        dp = s["delta_tau_p"].values
        t1 = s["tau_1980_2001"].values
        t2 = s["tau_2002_2024"].values

        area_inc = 100.0 * float(w[dt > 0].sum()) / w_sum
        area_sig_inc = 100.0 * float(w[(dt > 0) & (dp < 0.05)].sum()) / w_sum
        area_sig_dec = 100.0 * float(w[(dt < 0) & (dp < 0.05)].sum()) / w_sum
        # Spatial coupling with gpp_trend & gleam_et_trend
        sg = s.dropna(subset=["gpp_trend", "gleam_et_trend", "gleam_e_trend"])
        rho_gpp, p_gpp = stats.spearmanr(sg["delta_tau"], sg["gpp_trend"])
        rho_et, p_et = stats.spearmanr(sg["delta_tau"], sg["gleam_et_trend"])
        rho_e, p_e = stats.spearmanr(sg["delta_tau"], sg["gleam_e_trend"])

        row = {
            "domain": dom_name,
            "n_pixels": int(len(s)),
            "tau_1980_2001_mean": float(np.average(t1, weights=w)),
            "tau_1980_2001_med": float(np.median(t1)),
            "tau_2002_2024_mean": float(np.average(t2, weights=w)),
            "tau_2002_2024_med": float(np.median(t2)),
            "delta_tau_wmean": float(np.average(dt, weights=w)),
            "delta_tau_med": float(np.median(dt)),
            "pct_change_wmean": float(100.0 * np.average(dt, weights=w) / np.average(t1, weights=w)),
            "area_inc_pct": area_inc,
            "area_sig_inc_pct": area_sig_inc,
            "area_sig_dec_pct": area_sig_dec,
            "spearman_dtau_gpp_trend": float(rho_gpp),
            "p_dtau_gpp_trend": float(p_gpp),
            "spearman_dtau_gleam_et_trend": float(rho_et),
            "p_dtau_gleam_et_trend": float(p_et),
            "spearman_dtau_gleam_e_trend": float(rho_e),
            "p_dtau_gleam_e_trend": float(p_e),
        }
        evo_rows.append(row)
        logger.info(
            "  %-22s (n=%6d) | tau: %.2f -> %.2f mo (d=%.3f mo, %+.1f%%) | Area inc=%.1f%% (sig+=%.1f%%, sig-=%.1f%%) | rho(dTau,dGPP)=%+.3f (p=%.1e) | rho(dTau,dEt)=%+.3f (p=%.1e)",
            dom_name, row["n_pixels"], row["tau_1980_2001_mean"], row["tau_2002_2024_mean"],
            row["delta_tau_wmean"], row["pct_change_wmean"], area_inc, area_sig_inc, area_sig_dec,
            rho_gpp, p_gpp, rho_et, p_et,
        )
    pd.DataFrame(evo_rows).to_csv(TABLE_DIR / "phase2b3_gleam_45yr_evolution.csv", index=False)

    # =========================================================================
    # PART 2: Nonlinear Attribution (HistGradientBoosting + Permutation Importance)
    # =========================================================================
    logger.info("=" * 106)
    logger.info("2B-3B: NONLINEAR GBDT ATTRIBUTION (HistGradientBoosting + Permutation Importance, UNEP Natural Drylands)")
    logger.info("-" * 106)

    feat_cols = [
        "gleam_root_tau", "mean_vpd", "aridity_index_oudin",
        "gleam_et_trend", "gpp_trend", "sev_dur_mean", "sev_peak_spei_mean",
    ]
    sub_ml = df[df["is_dryland"] & df["is_natural"]].dropna(subset=feat_cols + ["sev_res_mean", "sev_rec_p90"]).copy()
    sub_ml = sub_ml[(sub_ml["gleam_root_tau"] > 0) & (sub_ml["gleam_root_tau"] <= 36.0)]

    # Spatial-block 80/20 split using 2 deg x 2 deg blocks to prevent spatial leakage
    cl2 = make_cluster_ids(sub_ml["lat"].values, sub_ml["lon"].values, 2.0)
    uniq_cl = np.unique(cl2)
    rng = np.random.default_rng(42)
    test_cl = set(rng.choice(uniq_cl, size=int(0.20 * len(uniq_cl)), replace=False))
    is_test = np.array([c in test_cl for c in cl2])
    is_train = ~is_test

    X_tr = sub_ml.loc[is_train, feat_cols].values
    X_te = sub_ml.loc[is_test, feat_cols].values

    gbdt_rows = []
    for target in ("sev_res_mean", "sev_rec_p90"):
        y_tr = sub_ml.loc[is_train, target].values
        y_te = sub_ml.loc[is_test, target].values
        model = HistGradientBoostingRegressor(
            max_iter=300, max_depth=6, learning_rate=0.05, min_samples_leaf=30, random_state=42
        )
        model.fit(X_tr, y_tr)
        r2_tr = float(model.score(X_tr, y_tr))
        r2_te = float(model.score(X_te, y_te))
        perm = permutation_importance(model, X_te, y_te, n_repeats=15, random_state=42, scoring="r2")
        imp_m = perm.importances_mean
        imp_s = perm.importances_std
        imp_sum = float(np.sum(np.maximum(imp_m, 0.0)))

        logger.info("  Target=%-13s | n_train=%d, n_test=%d | Train R2=%.3f | Spatial-Block Test R2=%.3f",
                    target, len(y_tr), len(y_te), r2_tr, r2_te)
        order = np.argsort(-imp_m)
        for rank, fi in enumerate(order, 1):
            rel_pct = 100.0 * max(imp_m[fi], 0.0) / max(imp_sum, 1e-9)
            gbdt_rows.append(
                {
                    "target": target,
                    "rank": rank,
                    "feature": feat_cols[fi],
                    "perm_imp_r2_mean": float(imp_m[fi]),
                    "perm_imp_r2_std": float(imp_s[fi]),
                    "rel_importance_pct": rel_pct,
                    "test_r2_spatial_block": r2_te,
                    "train_r2": r2_tr,
                }
            )
            logger.info("    #%d %-22s | PermImp (dR2) = %.4f +/- %.4f (%5.1f%%)",
                        rank, feat_cols[fi], imp_m[fi], imp_s[fi], rel_pct)

    pd.DataFrame(gbdt_rows).to_csv(TABLE_DIR / "phase2b3_gbdt_permutation_importance.csv", index=False)

    # =========================================================================
    # PART 3: Standardized Path Analysis / SEM (2x2 deg Cluster SEs)
    # =========================================================================
    logger.info("=" * 106)
    logger.info("2B-3C: STANDARDIZED PATH ANALYSIS / SEM (UNEP Natural Drylands, 2x2 deg Cluster SEs)")
    logger.info("-" * 106)

    zdf = pd.DataFrame(index=sub_ml.index)
    for col in feat_cols + ["sev_res_mean", "sev_rec_p90"]:
        v = sub_ml[col].values
        zdf[col] = (v - v.mean()) / max(v.std(ddof=1), 1e-9)

    def _fit_path(y_col: str, x_cols: List[str]) -> Tuple[Dict[str, Tuple[float, float]], float]:
        X = sm.add_constant(zdf[x_cols].values)
        res = sm.OLS(zdf[y_col].values, X).fit(cov_type="cluster", cov_kwds={"groups": cl2})
        coefs = {xc: (float(res.params[i + 1]), float(res.pvalues[i + 1])) for i, xc in enumerate(x_cols)}
        return coefs, float(res.rsquared)

    # Recursive DAG equations
    p_gpp, r2_gpp = _fit_path("gpp_trend", ["aridity_index_oudin", "mean_vpd"])
    p_et, r2_et = _fit_path("gleam_et_trend", ["aridity_index_oudin", "mean_vpd", "gpp_trend"])
    p_tau, r2_tau = _fit_path("gleam_root_tau", ["aridity_index_oudin", "mean_vpd", "gpp_trend", "gleam_et_trend"])
    p_res, r2_res = _fit_path(
        "sev_res_mean",
        ["gleam_root_tau", "aridity_index_oudin", "mean_vpd", "gpp_trend", "gleam_et_trend", "sev_dur_mean", "sev_peak_spei_mean"],
    )
    p_p90, r2_p90 = _fit_path(
        "sev_rec_p90",
        ["gleam_root_tau", "sev_res_mean", "aridity_index_oudin", "mean_vpd", "gpp_trend", "gleam_et_trend", "sev_dur_mean", "sev_peak_spei_mean"],
    )

    logger.info("  SEM Equation R2 | gpp_trend=%.3f | gleam_et_trend=%.3f | gleam_root_tau=%.3f | sev_res_mean=%.3f | sev_rec_p90=%.3f",
                r2_gpp, r2_et, r2_tau, r2_res, r2_p90)

    # Compute exact Direct, Indirect, and Total standardized effects for the 5 core drivers
    def _c(d_p: Dict[str, Tuple[float, float]], k: str) -> float:
        return d_p[k][0]

    def _p(d_p: Dict[str, Tuple[float, float]], k: str) -> float:
        return d_p[k][1]

    # Helper: total effect of driver on mediator tau
    tot_on_et = {
        "gpp_trend": _c(p_et, "gpp_trend"),
        "aridity_index_oudin": _c(p_et, "aridity_index_oudin") + _c(p_gpp, "aridity_index_oudin") * _c(p_et, "gpp_trend"),
        "mean_vpd": _c(p_et, "mean_vpd") + _c(p_gpp, "mean_vpd") * _c(p_et, "gpp_trend"),
    }
    tot_on_tau = {
        "gleam_et_trend": _c(p_tau, "gleam_et_trend"),
        "gpp_trend": _c(p_tau, "gpp_trend") + _c(p_et, "gpp_trend") * _c(p_tau, "gleam_et_trend"),
        "aridity_index_oudin": _c(p_tau, "aridity_index_oudin") + _c(p_gpp, "aridity_index_oudin") * _c(p_tau, "gpp_trend") + tot_on_et["aridity_index_oudin"] * _c(p_tau, "gleam_et_trend"),
        "mean_vpd": _c(p_tau, "mean_vpd") + _c(p_gpp, "mean_vpd") * _c(p_tau, "gpp_trend") + tot_on_et["mean_vpd"] * _c(p_tau, "gleam_et_trend"),
    }

    sem_rows = []
    core5 = ["gleam_root_tau", "mean_vpd", "aridity_index_oudin", "gleam_et_trend", "gpp_trend"]

    # Effects on Resistance (sev_res_mean)
    tot_on_res: Dict[str, float] = {}
    for drv in core5:
        direct = _c(p_res, drv)
        pval_d = _p(p_res, drv)
        if drv == "gleam_root_tau":
            indirect = 0.0
        elif drv == "gleam_et_trend":
            indirect = tot_on_tau[drv] * _c(p_res, "gleam_root_tau")
        elif drv == "gpp_trend":
            indirect = _c(p_et, drv) * _c(p_res, "gleam_et_trend") + tot_on_tau[drv] * _c(p_res, "gleam_root_tau")
        else:
            indirect = (
                _c(p_gpp, drv) * _c(p_res, "gpp_trend")
                + tot_on_et[drv] * _c(p_res, "gleam_et_trend")
                + tot_on_tau[drv] * _c(p_res, "gleam_root_tau")
            )
        total = direct + indirect
        tot_on_res[drv] = total
        sem_rows.append(
            {"outcome": "sev_res_mean", "predictor": drv, "direct_beta": direct, "direct_p_cl2": pval_d, "indirect_beta": indirect, "total_beta": total}
        )

    # Effects on P90 Recovery Lag (sev_rec_p90)
    for drv in core5:
        direct = _c(p_p90, drv)
        pval_d = _p(p_p90, drv)
        if drv == "gleam_root_tau":
            indirect = _c(p_res, drv) * _c(p_p90, "sev_res_mean")
        elif drv == "gleam_et_trend":
            indirect = tot_on_tau[drv] * _c(p_p90, "gleam_root_tau") + tot_on_res[drv] * _c(p_p90, "sev_res_mean")
        elif drv == "gpp_trend":
            indirect = (
                _c(p_et, drv) * _c(p_p90, "gleam_et_trend")
                + tot_on_tau[drv] * _c(p_p90, "gleam_root_tau")
                + tot_on_res[drv] * _c(p_p90, "sev_res_mean")
            )
        else:
            indirect = (
                _c(p_gpp, drv) * _c(p_p90, "gpp_trend")
                + tot_on_et[drv] * _c(p_p90, "gleam_et_trend")
                + tot_on_tau[drv] * _c(p_p90, "gleam_root_tau")
                + tot_on_res[drv] * _c(p_p90, "sev_res_mean")
            )
        total = direct + indirect
        sem_rows.append(
            {"outcome": "sev_rec_p90", "predictor": drv, "direct_beta": direct, "direct_p_cl2": pval_d, "indirect_beta": indirect, "total_beta": total}
        )

    sem_df = pd.DataFrame(sem_rows)
    sem_df.to_csv(TABLE_DIR / "phase2b3_sem_path_effects.csv", index=False)

    for _, r in sem_df.iterrows():
        logger.info(
            "  SEM %-12s <- %-20s | Direct=%+.4f (p2=%.1e) | Indirect=%+.4f | Total=%+.4f",
            r["outcome"], r["predictor"], r["direct_beta"], r["direct_p_cl2"], r["indirect_beta"], r["total_beta"],
        )

    logger.info("=" * 106)
    logger.info("Step 2B-3 completed cleanly. Peak RSS = %.1f MB (%.2f GB) | Safe (<6 GB): %s", get_peak_mb(), get_peak_mb() / 1024.0, get_peak_mb() < 6144.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
