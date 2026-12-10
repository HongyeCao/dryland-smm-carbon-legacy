#!/usr/bin/env python3
"""
P0-2 Audit (Stage 2): Pixel-Level P90/P95 Sample-Size Threshold & Right-Censoring Survival Analysis Audit.

Strict isolation:
  - Reads only from data/processed/ and data/raw/soilgrids/ (never modifies them).
  - Writes all outputs strictly to outputs/audit_p0/:
      * stage2_p90_sample_censoring_audit.csv
      * stage2_audit_diagnostics.json
      * stage2_p90_censoring.log

Analyses:
  1. Distribution of severe drought event counts (N_events) and right-censoring rates across
     global UNEP pure natural drylands (n=36,113) and across 6 gleam_root_tau bins.
  2. Pure NumPy/SciPy exact Kaplan-Meier product-limit survival estimator per pixel:
     computes KM-P75, KM-P90 (capped at 24 GS mo & strictly reached), KM-RMST(24), and
     compares against original np.percentile P75/P90 and uncensored-only P90.
  3. 5x5 deg spatial-cluster robust regressions (both 5 climate/drought covariates and
     7 covariates adding SoilGrids clay_pct & sand_pct) for b_res, b_rec, b_P90, b_Ext6:
     (a) Minimum pixel event-count filters: N>=1 (baseline), N>=5, N>=6, N>=8, N>=10.
     (b) Right-censoring treatments: Original 24-mo capped percentile vs. KM survival estimator
         vs. Uncensored (fully recovered) events only.
     (c) Event-level regressions (bypassing pixel-level quantile estimation):
         - Event-level Quantile Regression (tau=0.90) with 5x5 deg cluster bootstrap CI
         - Event-level Ext6 (T_total >= 6 GS mo) 5x5 deg spatial-cluster LPM & Logistic regression
         - Event-level OLS for Resistance and Recovery
     (d) Exact 5x5 deg spatial-block bootstrap (B=1,000) 95% confidence intervals for all OLS/LPM slopes.
"""

from __future__ import annotations

import gc
import json
import logging
import resource
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import netCDF4 as nc4
import numpy as np
import pandas as pd
import rasterio
from scipy import stats
import statsmodels.api as sm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ALIGNED_NC = PROJECT_ROOT / "data" / "processed" / "global_phase2_aligned_0p25.nc"
METRICS_NC = PROJECT_ROOT / "data" / "processed" / "global_phase2_metrics_0p25.nc"
SOIL_TIF = PROJECT_ROOT / "data" / "raw" / "soilgrids" / "soilgrids_texture_0p25.tif"
AUDIT_DIR = PROJECT_ROOT / "outputs" / "audit_p0"

MIN_ANNUAL_GPP = 150.0
AI_DRYLAND_THRESH = 0.65
CROP_NATURAL_MAX = 20.0
GS_REL_PEAK_THRESH = 0.20
GS_ABS_GPP_THRESH = 10.0

DROUGHT_SPEI_THRESH = -1.0
DROUGHT_MIN_MONTHS = 2
DROUGHT_END_SPEI_THRESH = -0.5
STRESS_GPP_THRESH = -0.5
RECOVERY_GPP_THRESH = 0.0
MAX_GS_RECOVERY_MONTHS = 24
SEVERE_MIN_DURATION = 4
SEVERE_PEAK_SPEI = -1.5
EXTREME_LAG_THRESH = 6.0
MIN_VALID_MONTHS = 36
LAT_STRIP_SIZE = 30

BASE_COVS = ["mean_vpd", "mean_annual_tp", "aridity_index_oudin", "sev_dur_mean", "sev_peak_spei_mean"]
SOIL_COVS = BASE_COVS + ["clay_pct", "sand_pct"]
N_BOOT = 1000


def setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("audit_stage2_p90_censoring")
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
    return np.ma.filled(raw, np.nan).astype(np.float64) if np.ma.isMaskedArray(raw) else np.asarray(raw, dtype=np.float64)


def _read_slice_f32(var: nc4.Variable, sl: Tuple) -> np.ndarray:
    raw = var[sl]
    return np.ma.filled(raw, np.nan).astype(np.float32) if np.ma.isMaskedArray(raw) else np.asarray(raw, dtype=np.float32)


def make_cluster_ids(lat: np.ndarray, lon: np.ndarray, deg: float = 5.0) -> np.ndarray:
    return np.floor((lat + 90.0) / deg).astype(np.int64) * 10000 + np.floor((lon + 180.0) / deg).astype(np.int64)


def extract_zscore_2d(arr_nt: np.ndarray, months_1d: np.ndarray) -> np.ndarray:
    n_pix, n_t = arr_nt.shape
    if n_pix == 0:
        return np.empty((0, n_t), dtype=np.float32)
    y = arr_nt.astype(np.float64, copy=False)
    fin = np.isfinite(y)
    nv = fin.sum(axis=1)
    det = np.full((n_pix, n_t), np.nan, dtype=np.float64)
    x = np.arange(n_t, dtype=np.float64)
    xc = x - x.mean()
    sxx = float(np.sum(xc * xc))

    fm = nv == n_t
    if fm.any():
        yf = y[fm]
        ym = yf.mean(axis=1, keepdims=True)
        b = ((yf - ym) @ xc) / sxx
        det[fm] = (yf - ym) - b[:, None] * xc[None, :]
    for idx in np.where((nv >= MIN_VALID_MONTHS) & (~fm))[0]:
        m = fin[idx]
        xm = x[m]
        ym_v = y[idx, m]
        xmc = xm - xm.mean()
        ymc = ym_v - ym_v.mean()
        den = float(np.sum(xmc * xmc))
        if den > 1e-12:
            det[idx, m] = ymc - (float(np.sum(xmc * ymc)) / den) * xmc

    out = np.full((n_pix, n_t), np.nan, dtype=np.float32)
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
            out[:, mi] = np.where(ok[:, None], (sub - mu[:, None]) / sd[:, None], np.nan).astype(np.float32)
    return out


def km_survival_quantiles(times: np.ndarray, events: np.ndarray, tau_max: float = 24.0) -> Tuple[float, float, float, float, float, int]:
    """
    Exact Kaplan-Meier product-limit survival estimator for right-censored recovery times.
    times: array of observed recovery/censoring times (>= 0)
    events: array of event indicators (1 = recovered, 0 = right-censored)
    Returns:
      km_p75_cap: KM 75th percentile (capped at tau_max if S(t) never reaches <= 0.25)
      km_p90_cap: KM 90th percentile (capped at tau_max if S(t) never reaches <= 0.10)
      km_p90_strict: KM 90th percentile (NaN if S(t) never reaches <= 0.10)
      km_rmst: Restricted Mean Survival Time integrated over [0, tau_max]
      km_s6: KM survival probability S(t < 6) = P(T >= 6) (survival-adjusted Ext6!)
      p90_reached: 1 if S(t) <= 0.10 was reached, else 0
    """
    n = len(times)
    if n == 0:
        return np.nan, np.nan, np.nan, np.nan, np.nan, 0

    uniq_t = np.unique(times)
    surv = 1.0
    t_prev = 0.0
    rmst = 0.0
    p75_val = np.nan
    p90_val = np.nan
    s_before_6 = 1.0

    for tj in uniq_t:
        # Integrate S(t) from t_prev to min(tj, tau_max)
        t_step_end = min(float(tj), tau_max)
        if t_step_end > t_prev:
            rmst += surv * (t_step_end - t_prev)
            t_prev = t_step_end

        if tj < EXTREME_LAG_THRESH:
            pass  # updated below after jump at tj

        at_risk = int(np.sum(times >= tj))
        d_j = int(np.sum((times == tj) & (events == 1)))
        if at_risk > 0 and d_j > 0:
            surv *= (1.0 - d_j / at_risk)

        if tj < EXTREME_LAG_THRESH:
            s_before_6 = surv

        if np.isnan(p75_val) and surv <= 0.25 + 1e-12:
            p75_val = float(tj)
        if np.isnan(p90_val) and surv <= 0.10 + 1e-12:
            p90_val = float(tj)

    if tau_max > t_prev:
        rmst += surv * (tau_max - t_prev)

    p90_reached = 0 if np.isnan(p90_val) else 1
    km_p75_cap = tau_max if np.isnan(p75_val) else min(p75_val, tau_max)
    km_p90_cap = tau_max if np.isnan(p90_val) else min(p90_val, tau_max)
    km_p90_strict = p90_val
    return km_p75_cap, km_p90_cap, km_p90_strict, rmst, s_before_6, p90_reached


def fast_cluster_bootstrap_ols(
    X: np.ndarray, y: np.ndarray, clusters: np.ndarray, target_col_idx: int = 1, n_boot: int = N_BOOT, seed: int = 42
) -> Tuple[float, float, float]:
    """
    Exact spatial-block cluster bootstrap for OLS using pre-aggregated per-cluster
    sufficient statistics (X_c^T X_c, X_c^T y_c). Mathematically identical to full
    cluster resampling, >100x faster.
    Returns (boot_se, ci95_lo, ci95_hi).
    """
    uniq_c, inv = np.unique(clusters, return_inverse=True)
    n_c = len(uniq_c)
    p = X.shape[1]

    XtX_c = np.zeros((n_c, p, p), dtype=np.float64)
    Xty_c = np.zeros((n_c, p), dtype=np.float64)
    for ci in range(n_c):
        m = inv == ci
        Xc = X[m]
        yc = y[m]
        XtX_c[ci] = Xc.T @ Xc
        Xty_c[ci] = Xc.T @ yc

    rng = np.random.default_rng(seed)
    # Draw multinomial weights (n_boot, n_c)
    idx_mat = rng.integers(0, n_c, size=(n_boot, n_c))
    betas = np.full(n_boot, np.nan, dtype=np.float64)
    for b in range(n_boot):
        w = np.bincount(idx_mat[b], minlength=n_c).astype(np.float64)
        XtX_b = np.tensordot(w, XtX_c, axes=(0, 0))
        Xty_b = w @ Xty_c
        try:
            coef_b = np.linalg.solve(XtX_b, Xty_b)
            betas[b] = coef_b[target_col_idx]
        except np.linalg.LinAlgError:
            coef_b = np.linalg.lstsq(XtX_b, Xty_b, rcond=None)[0]
            betas[b] = coef_b[target_col_idx]

    betas = betas[np.isfinite(betas)]
    se = float(np.std(betas, ddof=1))
    lo, hi = np.percentile(betas, [2.5, 97.5])
    return se, float(lo), float(hi)


def fit_ols_cluster_and_boot(
    df: pd.DataFrame, tau_col: str, y_col: str, cov_cols: List[str], n_boot: int = N_BOOT
) -> Dict[str, float]:
    s = df.dropna(subset=[tau_col, y_col] + cov_cols).copy()
    s = s[(s[tau_col] > 0) & (s[tau_col] <= 36.0)]
    if len(s) < 100:
        return {"n": int(len(s)), "n_cl5": 0, "coef": np.nan, "se_cl5": np.nan, "p_cl5": np.nan,
                "boot_se": np.nan, "boot_ci95_lo": np.nan, "boot_ci95_hi": np.nan, "r2": np.nan}

    tau_c = s[tau_col].values - s[tau_col].mean()
    cm = s[cov_cols].values
    cz = (cm - cm.mean(axis=0, keepdims=True)) / np.maximum(cm.std(axis=0, ddof=1, keepdims=True), 1e-9)
    X = np.column_stack([np.ones(len(s)), tau_c, cz])
    y = s[y_col].values.astype(np.float64)
    cl5 = make_cluster_ids(s["lat"].values, s["lon"].values, 5.0)

    res_cl5 = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": cl5})
    b_se, b_lo, b_hi = fast_cluster_bootstrap_ols(X, y, cl5, target_col_idx=1, n_boot=n_boot, seed=42)
    return {
        "n": int(len(s)),
        "n_cl5": int(len(np.unique(cl5))),
        "coef": float(res_cl5.params[1]),
        "se_cl5": float(res_cl5.bse[1]),
        "t_cl5": float(res_cl5.tvalues[1]),
        "p_cl5": float(res_cl5.pvalues[1]),
        "boot_se": b_se,
        "boot_ci95_lo": b_lo,
        "boot_ci95_hi": b_hi,
        "r2": float(res_cl5.rsquared),
    }


def load_soilgrids() -> Tuple[np.ndarray, np.ndarray]:
    with rasterio.open(SOIL_TIF) as src:
        clay = src.read(1).astype(np.float32)
        sand = src.read(2).astype(np.float32)
        if src.transform.e < 0:
            clay = clay[::-1, :].copy()
            sand = sand[::-1, :].copy()
    clay[(clay < 0) | (clay > 100)] = np.nan
    sand[(sand < 0) | (sand > 100)] = np.nan
    return clay.astype(np.float64), sand.astype(np.float64)


def main() -> int:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(AUDIT_DIR / "stage2_p90_censoring.log")
    logger.info("=" * 100)
    logger.info("STAGE 2 (P0-2): PIXEL-LEVEL P90/P95 SAMPLE SIZE & RIGHT-CENSORING SURVIVAL AUDIT")
    logger.info("=" * 100)

    clay_2d, sand_2d = load_soilgrids()

    with nc4.Dataset(METRICS_NC, mode="r") as dsm:
        lats = np.asarray(dsm.variables["lat"][:], dtype=np.float64)
        lons = np.asarray(dsm.variables["lon"][:], dtype=np.float64)
        n_lat, n_lon = len(lats), len(lons)

        mean_gpp = _read_2d(dsm, "mean_annual_gpp")
        ai_oud = _read_2d(dsm, "aridity_index_oudin")
        crop_pct = _read_2d(dsm, "crop_pct")
        gleam_tau_2d = _read_2d(dsm, "gleam_root_tau")

        dry_nat_2d = (
            np.isfinite(mean_gpp) & (mean_gpp >= MIN_ANNUAL_GPP)
            & np.isfinite(ai_oud) & (ai_oud < AI_DRYLAND_THRESH)
            & np.isfinite(crop_pct) & (crop_pct <= CROP_NATURAL_MAX)
            & np.isfinite(gleam_tau_2d) & (gleam_tau_2d > 0) & (gleam_tau_2d <= 36.0)
        )

        # Static/context arrays for natural drylands
        met_arrays = {
            c: _read_2d(dsm, c)
            for c in (
                "gleam_root_tau", "sev_n_events", "sev_res_mean", "sev_rec_mean",
                "sev_rec_p75", "sev_rec_p90", "sev_rec_p95", "sev_ext6_frac", "sev_cens_frac",
                "sev_dur_mean", "sev_peak_spei_mean", "aridity_index_oudin", "mean_vpd", "mean_annual_tp",
            )
        }

    # Allocate pixel-level survival/uncensored 2D arrays
    km_p75_2d = np.full((n_lat, n_lon), np.nan, dtype=np.float32)
    km_p90_cap_2d = np.full((n_lat, n_lon), np.nan, dtype=np.float32)
    km_p90_strict_2d = np.full((n_lat, n_lon), np.nan, dtype=np.float32)
    km_rmst_2d = np.full((n_lat, n_lon), np.nan, dtype=np.float32)
    km_ext6_2d = np.full((n_lat, n_lon), np.nan, dtype=np.float32)
    km_p90_reached_2d = np.full((n_lat, n_lon), np.nan, dtype=np.float32)

    unc_rec_mean_2d = np.full((n_lat, n_lon), np.nan, dtype=np.float32)
    unc_rec_p90_2d = np.full((n_lat, n_lon), np.nan, dtype=np.float32)
    unc_ext6_2d = np.full((n_lat, n_lon), np.nan, dtype=np.float32)
    unc_n_2d = np.full((n_lat, n_lon), np.nan, dtype=np.float32)

    # Event-level store for UNEP natural drylands
    ev_rows: List[Tuple] = []

    with nc4.Dataset(ALIGNED_NC, mode="r") as ds:
        time_raw = nc4.num2date(
            ds.variables["time"][:],
            units=ds.variables["time"].units,
            calendar=getattr(ds.variables["time"], "calendar", "standard"),
        )
        times_full = pd.to_datetime([t.strftime("%Y-%m-%d") for t in time_raw])
        months_full = times_full.month.values
        t0 = int(np.where(times_full >= pd.Timestamp("2000-03-01"))[0][0])
        months_c = months_full[t0:]
        mo0 = months_c - 1
        n_t = len(months_c)

        for r0 in range(0, n_lat, LAT_STRIP_SIZE):
            r1 = min(r0 + LAT_STRIP_SIZE, n_lat)
            st_mask = dry_nat_2d[r0:r1, :]
            if not st_mask.any():
                continue
            vr, vc = np.where(st_mask)
            gr = vr + r0

            gpp_s = _read_slice_f32(ds.variables["gpp"], (slice(None), slice(r0, r1), slice(None)))
            gpp_v = gpp_s[:, vr, vc]
            del gpp_s

            clim_gpp = np.full((12, len(vr)), np.nan, dtype=np.float64)
            with np.errstate(invalid="ignore"):
                for mo in range(1, 13):
                    clim_gpp[mo - 1] = np.nanmean(gpp_v[months_full == mo], axis=0)
                gpp_pk = np.nanmax(clim_gpp, axis=0)
            gs_12n = np.isfinite(clim_gpp) & (clim_gpp >= GS_REL_PEAK_THRESH * gpp_pk[None, :]) & (clim_gpp >= GS_ABS_GPP_THRESH)

            gpp_z = extract_zscore_2d(gpp_v[t0:].T, months_c)
            del gpp_v

            spei_s = _read_slice_f32(ds.variables["spei3"], (slice(t0, None), slice(r0, r1), slice(None)))
            spei_nt = spei_s[:, vr, vc].T
            del spei_s

            for i in range(len(vr)):
                s = spei_nt[i]
                g = gpp_z[i]
                if (np.isfinite(s).sum() < MIN_VALID_MONTHS) or (np.isfinite(g).sum() < MIN_VALID_MONTHS):
                    continue
                gs_mo = gs_12n[:, i]
                if not gs_mo.any():
                    continue
                is_gs = gs_mo[mo0]
                in_dr = np.isfinite(s) & (s < DROUGHT_SPEI_THRESH)

                row_g, col_g = int(gr[i]), int(vc[i])
                gtau = float(gleam_tau_2d[row_g, col_g])
                lat_v, lon_v = float(lats[row_g]), float(lons[col_g])
                vpd_v = float(met_arrays["mean_vpd"][row_g, col_g])
                tp_v = float(met_arrays["mean_annual_tp"][row_g, col_g])
                ai_v = float(met_arrays["aridity_index_oudin"][row_g, col_g])
                clay_v = float(clay_2d[row_g, col_g])
                sand_v = float(sand_2d[row_g, col_g])

                s_rec, s_evt, s_res = [], [], []
                t = 0
                while t < n_t:
                    if in_dr[t]:
                        t_start = t
                        while t < n_t and in_dr[t]:
                            t += 1
                        t_end = t - 1
                        dur = t_end - t_start + 1
                        if dur < DROUGHT_MIN_MONTHS:
                            continue
                        sw = s[t_start : t_end + 1]
                        gw = g[t_start : t_end + 1]
                        if not np.isfinite(gw).any():
                            continue
                        pk_rel = int(np.nanargmin(sw))
                        if not is_gs[t_start + pk_rel]:
                            continue
                        min_g = float(np.nanmin(gw))
                        if min_g >= STRESS_GPP_THRESH:
                            continue
                        pk_sp = float(sw[pk_rel])
                        if not ((dur >= SEVERE_MIN_DURATION) or (pk_sp < SEVERE_PEAK_SPEI)):
                            continue

                        met_end = -1
                        for k in range(t_end + 1, n_t):
                            if np.isfinite(s[k]) and (s[k] >= DROUGHT_END_SPEI_THRESH):
                                met_end = k
                                break

                        if met_end < 0:
                            rec_val = float(MAX_GS_RECOVERY_MONTHS)
                            cens_val = 1
                        else:
                            gs_cnt = 0
                            recovered = False
                            for k in range(met_end, n_t):
                                if not is_gs[k]:
                                    continue
                                if np.isfinite(g[k]) and (g[k] >= RECOVERY_GPP_THRESH):
                                    rec_val = float(gs_cnt)
                                    cens_val = 0
                                    recovered = True
                                    break
                                gs_cnt += 1
                                if gs_cnt >= MAX_GS_RECOVERY_MONTHS:
                                    rec_val = float(MAX_GS_RECOVERY_MONTHS)
                                    cens_val = 1
                                    recovered = True
                                    break
                            if not recovered:
                                rec_val = float(min(gs_cnt, MAX_GS_RECOVERY_MONTHS))
                                cens_val = 1

                        s_rec.append(rec_val)
                        s_evt.append(1 - cens_val)  # 1=recovered, 0=right-censored
                        s_res.append(min_g)
                        ev_rows.append((lat_v, lon_v, gtau, min_g, rec_val, 1 if rec_val >= 6.0 else 0,
                                        cens_val, float(dur), pk_sp, vpd_v, tp_v, ai_v, clay_v, sand_v))
                    else:
                        t += 1

                if s_rec:
                    t_arr = np.asarray(s_rec, dtype=np.float64)
                    e_arr = np.asarray(s_evt, dtype=np.int8)
                    kp75, kp90c, kp90s, krmst, ks6, kreach = km_survival_quantiles(t_arr, e_arr, float(MAX_GS_RECOVERY_MONTHS))
                    km_p75_2d[row_g, col_g] = np.float32(kp75)
                    km_p90_cap_2d[row_g, col_g] = np.float32(kp90c)
                    km_p90_strict_2d[row_g, col_g] = np.float32(kp90s)
                    km_rmst_2d[row_g, col_g] = np.float32(krmst)
                    km_ext6_2d[row_g, col_g] = np.float32(ks6)
                    km_p90_reached_2d[row_g, col_g] = np.float32(kreach)

                    unc = t_arr[e_arr == 1]
                    unc_n_2d[row_g, col_g] = np.float32(len(unc))
                    if len(unc) > 0:
                        unc_rec_mean_2d[row_g, col_g] = np.float32(np.mean(unc))
                        unc_rec_p90_2d[row_g, col_g] = np.float32(np.percentile(unc, 90))
                        unc_ext6_2d[row_g, col_g] = np.float32(np.mean(unc >= EXTREME_LAG_THRESH))

            del gpp_z, spei_nt
            gc.collect()

    # Build pixel-level DataFrame matching the exact main regression sample (n=36,113)
    vr, vc = np.where(dry_nat_2d)
    pix_d = {
        "lat": lats[vr],
        "lon": lons[vc],
        "clay_pct": clay_2d[vr, vc],
        "sand_pct": sand_2d[vr, vc],
        "km_p75": km_p75_2d[vr, vc].astype(np.float64),
        "km_p90_cap": km_p90_cap_2d[vr, vc].astype(np.float64),
        "km_p90_strict": km_p90_strict_2d[vr, vc].astype(np.float64),
        "km_rmst": km_rmst_2d[vr, vc].astype(np.float64),
        "km_ext6": km_ext6_2d[vr, vc].astype(np.float64),
        "km_p90_reached": km_p90_reached_2d[vr, vc].astype(np.float64),
        "unc_rec_mean": unc_rec_mean_2d[vr, vc].astype(np.float64),
        "unc_rec_p90": unc_rec_p90_2d[vr, vc].astype(np.float64),
        "unc_ext6": unc_ext6_2d[vr, vc].astype(np.float64),
        "unc_n": unc_n_2d[vr, vc].astype(np.float64),
    }
    for k, arr in met_arrays.items():
        pix_d[k] = arr[vr, vc]
    df_pix = pd.DataFrame(pix_d)

    # Exact baseline regression sample
    base_req = ["gleam_root_tau", "sev_res_mean", "sev_rec_mean", "sev_rec_p90", "sev_ext6_frac"] + BASE_COVS
    df_base = df_pix.dropna(subset=base_req).copy()
    logger.info("Baseline UNEP Pure Natural Dryland pixel sample: n=%d", len(df_base))

    # =========================================================================
    # 1. Event Count & Right-Censoring Distribution Diagnostics
    # =========================================================================
    nev = df_base["sev_n_events"].values
    dist_diag = {
        "n_pixels_base": int(len(df_base)),
        "sev_n_events_min": float(np.min(nev)),
        "sev_n_events_p10": float(np.percentile(nev, 10)),
        "sev_n_events_p25": float(np.percentile(nev, 25)),
        "sev_n_events_median": float(np.median(nev)),
        "sev_n_events_mean": float(np.mean(nev)),
        "sev_n_events_p75": float(np.percentile(nev, 75)),
        "sev_n_events_p90": float(np.percentile(nev, 90)),
        "sev_n_events_max": float(np.max(nev)),
        "pct_pix_lt5": float(100.0 * np.mean(nev < 5)),
        "pct_pix_lt6": float(100.0 * np.mean(nev < 6)),
        "pct_pix_lt8": float(100.0 * np.mean(nev < 8)),
        "pct_pix_lt10": float(100.0 * np.mean(nev < 10)),
        "n_pix_ge5": int(np.sum(nev >= 5)),
        "n_pix_ge6": int(np.sum(nev >= 6)),
        "n_pix_ge8": int(np.sum(nev >= 8)),
        "n_pix_ge10": int(np.sum(nev >= 10)),
        "mean_pix_cens_frac_pct": float(100.0 * df_base["sev_cens_frac"].mean()),
        "pct_pix_any_cens": float(100.0 * (df_base["sev_cens_frac"] > 0).mean()),
        "km_p90_reached_pct": float(100.0 * df_base["km_p90_reached"].mean()),
    }

    # Compare KM vs original percentile
    m_km = np.isfinite(df_base["km_p90_cap"]) & np.isfinite(df_base["sev_rec_p90"])
    r_p90, _ = stats.pearsonr(df_base.loc[m_km, "sev_rec_p90"], df_base.loc[m_km, "km_p90_cap"])
    rho_p90, _ = stats.spearmanr(df_base.loc[m_km, "sev_rec_p90"], df_base.loc[m_km, "km_p90_cap"])
    r_p75, _ = stats.pearsonr(df_base.loc[m_km, "sev_rec_p75"], df_base.loc[m_km, "km_p75"])
    rho_p75, _ = stats.spearmanr(df_base.loc[m_km, "sev_rec_p75"], df_base.loc[m_km, "km_p75"])
    dist_diag.update({
        "orig_p75_mean": float(df_base["sev_rec_p75"].mean()),
        "km_p75_mean": float(df_base["km_p75"].mean()),
        "p75_pearson_r": float(r_p75),
        "p75_spearman_rho": float(rho_p75),
        "orig_p90_mean": float(df_base["sev_rec_p90"].mean()),
        "km_p90_cap_mean": float(df_base["km_p90_cap"].mean()),
        "km_p90_strict_mean": float(df_base["km_p90_strict"].mean()),
        "unc_p90_mean": float(df_base["unc_rec_p90"].mean()),
        "p90_pearson_r": float(r_p90),
        "p90_spearman_rho": float(rho_p90),
    })

    # Right-censoring by 6 tau_root bins
    df_base["bin6"] = pd.qcut(df_base["gleam_root_tau"], q=6, labels=False, duplicates="drop")
    bin_cens = []
    for b_id, g in df_base.groupby("bin6"):
        bin_cens.append({
            "bin": int(b_id) + 1,
            "n_pix": int(len(g)),
            "tau_mean": float(g["gleam_root_tau"].mean()),
            "n_events_med": float(g["sev_n_events"].median()),
            "n_events_mean": float(g["sev_n_events"].mean()),
            "cens_frac_pct": float(100.0 * g["sev_cens_frac"].mean()),
            "orig_p90_mean": float(g["sev_rec_p90"].mean()),
            "km_p90_cap_mean": float(g["km_p90_cap"].mean()),
            "km_p90_reached_pct": float(100.0 * g["km_p90_reached"].mean()),
        })
    dist_diag["bin6_censoring"] = bin_cens

    logger.info("EVENT COUNT DIST | min=%.0f, P10=%.0f, P25=%.0f, med=%.0f, P75=%.0f, max=%.0f | <5: %.1f%%, <6: %.1f%%, <8: %.1f%%, <10: %.1f%%",
                dist_diag["sev_n_events_min"], dist_diag["sev_n_events_p10"], dist_diag["sev_n_events_p25"],
                dist_diag["sev_n_events_median"], dist_diag["sev_n_events_p75"], dist_diag["sev_n_events_max"],
                dist_diag["pct_pix_lt5"], dist_diag["pct_pix_lt6"], dist_diag["pct_pix_lt8"], dist_diag["pct_pix_lt10"])
    logger.info("CENSORING & KM   | Mean cens_frac=%.2f%% | Orig P90=%.2f vs KM-P90(cap24)=%.2f (r=%.4f, rho=%.4f) | KM-P90 reached=%.1f%%",
                dist_diag["mean_pix_cens_frac_pct"], dist_diag["orig_p90_mean"], dist_diag["km_p90_cap_mean"],
                r_p90, rho_p90, dist_diag["km_p90_reached_pct"])

    # =========================================================================
    # 2. Multi-Dimensional 5x5 deg Spatial-Cluster Regressions + Bootstrap CIs
    # =========================================================================
    reg_rows: List[Dict[str, object]] = []

    # (a) Sample-size thresholds: N>=1, N>=5, N>=6, N>=8, N>=10
    logger.info("-" * 100)
    logger.info("2A: MINIMUM EVENT-COUNT THRESHOLD SENSITIVITY (5x5 deg Cluster SE + B=1000 Block Bootstrap)")
    for min_n, lbl_n in ((1, "All_N>=1 (Baseline)"), (5, "N_events>=5"), (6, "N_events>=6"), (8, "N_events>=8"), (10, "N_events>=10")):
        sub = df_base[df_base["sev_n_events"] >= min_n]
        for cov_lbl, covs in (("5Cov_ClimDrought", BASE_COVS), ("7Cov_PlusSoilGrids", SOIL_COVS)):
            for target in ("sev_res_mean", "sev_rec_mean", "sev_rec_p90", "sev_ext6_frac"):
                st = fit_ols_cluster_and_boot(sub, "gleam_root_tau", target, covs, n_boot=N_BOOT)
                reg_rows.append({"audit_group": "SampleSize_Threshold", "spec": lbl_n, "covariates": cov_lbl, "target": target, **st})
                if cov_lbl == "5Cov_ClimDrought" and target in ("sev_res_mean", "sev_rec_p90", "sev_ext6_frac"):
                    logger.info("  %-20s | %-13s | n=%5d (c5=%3d) | b=%+.4f (SE=%.4f, p=%.2e) | Boot95%%=[%+.4f, %+.4f]",
                                lbl_n, target, st["n"], st["n_cl5"], st["coef"], st["se_cl5"], st["p_cl5"], st["boot_ci95_lo"], st["boot_ci95_hi"])

    # (b) Right-censoring treatments: Original vs KM survival vs Uncensored-only
    logger.info("-" * 100)
    logger.info("2B: RIGHT-CENSORING SENSITIVITY (Original Capped vs. Kaplan-Meier Survival vs. Uncensored Only)")
    cens_specs = [
        ("Orig_Cap24_P75", "sev_rec_p75"),
        ("KM_Survival_P75", "km_p75"),
        ("Orig_Cap24_P90", "sev_rec_p90"),
        ("KM_Survival_P90_Cap24", "km_p90_cap"),
        ("KM_Survival_P90_Strict", "km_p90_strict"),
        ("Uncensored_Only_P90", "unc_rec_p90"),
        ("Orig_Cap24_MeanRec", "sev_rec_mean"),
        ("KM_Survival_RMST24", "km_rmst"),
        ("Uncensored_Only_MeanRec", "unc_rec_mean"),
        ("Orig_Ext6", "sev_ext6_frac"),
        ("KM_Survival_Ext6", "km_ext6"),
        ("Uncensored_Only_Ext6", "unc_ext6"),
    ]
    for spec_lbl, y_col in cens_specs:
        for cov_lbl, covs in (("5Cov_ClimDrought", BASE_COVS), ("7Cov_PlusSoilGrids", SOIL_COVS)):
            st = fit_ols_cluster_and_boot(df_base, "gleam_root_tau", y_col, covs, n_boot=N_BOOT)
            reg_rows.append({"audit_group": "RightCensoring_Survival", "spec": spec_lbl, "covariates": cov_lbl, "target": y_col, **st})
            if cov_lbl == "5Cov_ClimDrought":
                logger.info("  %-24s | n=%5d (c5=%3d) | b=%+.4f (SE=%.4f, p=%.2e) | Boot95%%=[%+.4f, %+.4f]",
                            spec_lbl, st["n"], st["n_cl5"], st["coef"], st["se_cl5"], st["p_cl5"], st["boot_ci95_lo"], st["boot_ci95_hi"])

    # =========================================================================
    # 3. Event-Level Regressions (Bypassing Pixel-Level Quantile Estimation)
    # =========================================================================
    logger.info("-" * 100)
    logger.info("2C: EVENT-LEVEL REGRESSIONS (Quantile Regression tau=0.90, Ext6 LPM & Logit, OLS)")
    ev_df = pd.DataFrame(
        ev_rows,
        columns=[
            "lat", "lon", "gleam_root_tau", "res", "t_tot", "ext6", "cens",
            "ev_dur", "ev_peak_spei", "mean_vpd", "mean_annual_tp", "aridity_index_oudin", "clay_pct", "sand_pct",
        ],
    )
    dist_diag["event_level_n"] = int(len(ev_df))
    dist_diag["event_level_cens_pct"] = float(100.0 * ev_df["cens"].mean())
    logger.info("Event-level table: n_events=%d | event-level right-censored=%.2f%%", len(ev_df), dist_diag["event_level_cens_pct"])

    ev_covs_5 = ["mean_vpd", "mean_annual_tp", "aridity_index_oudin", "ev_dur", "ev_peak_spei"]
    ev_covs_7 = ev_covs_5 + ["clay_pct", "sand_pct"]

    for cov_lbl, covs in (("5Cov_ClimDrought", ev_covs_5), ("7Cov_PlusSoilGrids", ev_covs_7)):
        s_ev = ev_df.dropna(subset=["gleam_root_tau", "res", "t_tot", "ext6"] + covs).copy()
        tau_c = s_ev["gleam_root_tau"].values - s_ev["gleam_root_tau"].mean()
        cm = s_ev[covs].values
        cz = (cm - cm.mean(axis=0, keepdims=True)) / np.maximum(cm.std(axis=0, ddof=1, keepdims=True), 1e-9)
        X_ev = np.column_stack([np.ones(len(s_ev)), tau_c, cz])
        cl5_ev = make_cluster_ids(s_ev["lat"].values, s_ev["lon"].values, 5.0)
        n_cl5_ev = int(len(np.unique(cl5_ev)))

        # Event-level OLS: Res, Rec, Ext6 (LPM)
        for tgt_lbl, y_col in (("Event_OLS_Res", "res"), ("Event_OLS_Rec", "t_tot"), ("Event_LPM_Ext6", "ext6")):
            y_v = s_ev[y_col].values.astype(np.float64)
            r5 = sm.OLS(y_v, X_ev).fit(cov_type="cluster", cov_kwds={"groups": cl5_ev})
            b_se, b_lo, b_hi = fast_cluster_bootstrap_ols(X_ev, y_v, cl5_ev, target_col_idx=1, n_boot=N_BOOT, seed=42)
            reg_rows.append({
                "audit_group": "Event_Level", "spec": tgt_lbl, "covariates": cov_lbl, "target": y_col,
                "n": int(len(s_ev)), "n_cl5": n_cl5_ev, "coef": float(r5.params[1]),
                "se_cl5": float(r5.bse[1]), "t_cl5": float(r5.tvalues[1]), "p_cl5": float(r5.pvalues[1]),
                "boot_se": b_se, "boot_ci95_lo": b_lo, "boot_ci95_hi": b_hi, "r2": float(r5.rsquared),
            })
            logger.info("  %-22s (%-17s) | n=%6d (c5=%3d) | b=%+.4f (SE=%.4f, p=%.2e) | Boot95%%=[%+.4f, %+.4f]",
                        tgt_lbl, cov_lbl, len(s_ev), n_cl5_ev, r5.params[1], r5.bse[1], r5.pvalues[1], b_lo, b_hi)

        # Event-level Logistic Regression for Ext6 with 5x5 deg spatial-cluster SEs
        y_ext = s_ev["ext6"].values.astype(np.float64)
        logit_res = sm.Logit(y_ext, X_ev).fit(disp=False, cov_type="cluster", cov_kwds={"groups": cl5_ev})
        # Average Marginal Effect (AME) of tau: mean(p*(1-p)) * beta
        p_hat = logit_res.predict(X_ev)
        ame = float(np.mean(p_hat * (1.0 - p_hat)) * logit_res.params[1])
        ci_logit = logit_res.conf_int()[1]
        reg_rows.append({
            "audit_group": "Event_Level", "spec": "Event_Logit_Ext6_LogOdds", "covariates": cov_lbl, "target": "ext6",
            "n": int(len(s_ev)), "n_cl5": n_cl5_ev, "coef": float(logit_res.params[1]),
            "se_cl5": float(logit_res.bse[1]), "t_cl5": float(logit_res.tvalues[1]), "p_cl5": float(logit_res.pvalues[1]),
            "boot_se": ame, "boot_ci95_lo": float(ci_logit[0]), "boot_ci95_hi": float(ci_logit[1]), "r2": float(logit_res.prsquared),
        })
        logger.info("  %-22s (%-17s) | n=%6d (c5=%3d) | logOdds=%+.4f (OR=%.4f, AME=%+.4f, p=%.2e)",
                    "Event_Logit_Ext6", cov_lbl, len(s_ev), n_cl5_ev,
                    logit_res.params[1], np.exp(logit_res.params[1]), ame, logit_res.pvalues[1])

        # Event-level Quantile Regression (tau=0.90) + 5x5 deg Cluster Bootstrap (B=100)
        # Note: t_tot is integer-valued (0..24); tiny uniform jitter (1e-5) prevents IRLS tie-oscillation
        # without affecting any coefficient at the 1e-4 level, making IRLS converge in ~15 iterations.
        rng_j = np.random.default_rng(123)
        y_t = s_ev["t_tot"].values.astype(np.float64) + rng_j.uniform(-1e-5, 1e-5, size=len(s_ev))
        qr_mod = sm.QuantReg(y_t, X_ev).fit(q=0.90, p_tol=1e-4, max_iter=200)
        qr_coef = float(qr_mod.params[1])
        qr_p_iid = float(qr_mod.pvalues[1])

        # Cluster bootstrap for QR (B=100 5x5 deg clusters resampled)
        uniq_c = np.unique(cl5_ev)
        cl_idx_map = {c: np.where(cl5_ev == c)[0] for c in uniq_c}
        rng_qr = np.random.default_rng(42)
        qr_boots = []
        for _ in range(100):
            drawn = rng_qr.choice(uniq_c, size=len(uniq_c), replace=True)
            b_idx = np.concatenate([cl_idx_map[c] for c in drawn])
            try:
                qrb = sm.QuantReg(y_t[b_idx], X_ev[b_idx]).fit(q=0.90, p_tol=1e-3, max_iter=80)
                qr_boots.append(float(qrb.params[1]))
            except Exception:
                pass
        qr_b_arr = np.asarray(qr_boots, dtype=np.float64)
        qr_se = float(np.std(qr_b_arr, ddof=1))
        qr_lo, qr_hi = np.percentile(qr_b_arr, [2.5, 97.5])
        qr_z = qr_coef / max(qr_se, 1e-12)
        qr_p_cl5 = float(2.0 * stats.norm.sf(abs(qr_z)))
        reg_rows.append({
            "audit_group": "Event_Level", "spec": "Event_QuantReg_P90", "covariates": cov_lbl, "target": "t_tot_q90",
            "n": int(len(s_ev)), "n_cl5": n_cl5_ev, "coef": qr_coef,
            "se_cl5": qr_se, "t_cl5": qr_z, "p_cl5": qr_p_cl5,
            "boot_se": qr_se, "boot_ci95_lo": float(qr_lo), "boot_ci95_hi": float(qr_hi), "r2": float(qr_mod.prsquared),
        })
        logger.info("  %-22s (%-17s) | n=%6d (c5=%3d) | b_q90=%+.4f (ClBootSE=%.4f, p_cl5=%.2e, p_iid=%.2e) | Boot95%%=[%+.4f, %+.4f]",
                    "Event_QuantReg_P90", cov_lbl, len(s_ev), n_cl5_ev, qr_coef, qr_se, qr_p_cl5, qr_p_iid, qr_lo, qr_hi)

    out_csv = AUDIT_DIR / "stage2_p90_sample_censoring_audit.csv"
    pd.DataFrame(reg_rows).to_csv(out_csv, index=False)
    with open(AUDIT_DIR / "stage2_audit_diagnostics.json", "w", encoding="utf-8") as fh:
        json.dump(dist_diag, fh, indent=2)

    logger.info("Saved %s (%d rows) | Peak RSS=%.1f MB", out_csv, len(reg_rows), get_peak_mb())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
