#!/usr/bin/env python3
"""
Phase 2 (Global 0.25 deg) Core Soil Moisture Memory, Ecological Drought Stability,
UNEP-Compatible Oudin Aridity, and Dynamic Transpiration Trend Calculation.

Reads data/processed/global_phase2_aligned_0p25.nc in memory-safe 30-row latitude
strips (peak RSS strictly < 6 GB) and computes all pixel-level 2D metrics over
global vegetated land pixels (mean_annual_gpp >= 150 g C m-2 yr-1), while computing
Oudin PET & aridity_index_oudin over all valid global land pixels to verify classic
UNEP dryland coverage (~41-45% of global land).

Outputs:
  - Compressed NetCDF4 (staged in /tmp/smm_nc_cache/):
    data/processed/global_phase2_metrics_0p25.nc
  - QC & summary log:
    outputs/logs/calc_smm_global_qc.log
"""

from __future__ import annotations

import argparse
import gc
import logging
import os
import resource
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import netCDF4 as nc4
import numpy as np
import pandas as pd
from scipy import stats

# ---------------------------------------------------------------------------
# Project Paths & Constants
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
LOG_DIR = PROJECT_ROOT / "outputs" / "logs"
CACHE_ROOT = Path("/tmp/smm_nc_cache")

MIN_ANNUAL_GPP = 150.0
AI_DRYLAND_THRESH = 0.65

# Data-driven active growing season thresholds
GS_REL_PEAK_THRESH = 0.20
GS_ABS_GPP_THRESH = 10.0  # g C m-2 month-1

# Drought & SMM thresholds (PROJECT_SPEC.md Section 4)
DROUGHT_SPEI_THRESH = -1.0
DROUGHT_MIN_MONTHS = 2
DROUGHT_END_SPEI_THRESH = -0.5
STRESS_GPP_THRESH = -0.5
RECOVERY_GPP_THRESH = 0.0
MAX_GS_RECOVERY_MONTHS = 24
SEVERE_MIN_DURATION = 4
SEVERE_PEAK_SPEI = -1.5
EXTREME_LAG_THRESH = 6.0
SMM_P_ALPHA = 0.05
MIN_VALID_MONTHS = 36

LAT_STRIP_SIZE = 30  # 18 strips x 30 rows = 540 rows; keeps peak RSS < 1.5 GB


# ---------------------------------------------------------------------------
# Logging & Memory Helpers
# ---------------------------------------------------------------------------
def setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("calc_smm_global")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(log_path, mode="w", encoding="utf-8")):
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


def get_memory_mb() -> Tuple[float, float]:
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    curr_mb = peak_mb
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    curr_mb = float(line.split()[1]) / 1024.0
                    break
    except OSError:
        pass
    return curr_mb, peak_mb


def log_memory(logger: logging.Logger, stage: str) -> None:
    curr_mb, peak_mb = get_memory_mb()
    logger.info(
        "[MEM] %-42s | Current RSS: %7.1f MB | Peak RSS: %7.1f MB (%.2f GB)",
        stage, curr_mb, peak_mb, peak_mb / 1024.0,
    )


def _read_nc_float32(var: nc4.Variable, slices: Tuple) -> np.ndarray:
    """Safely read NetCDF4 slice as float32 with masked values filled by NaN."""
    raw = var[slices]
    if np.ma.isMaskedArray(raw):
        return np.ma.filled(raw, np.nan).astype(np.float32)
    return np.asarray(raw, dtype=np.float32)


# ---------------------------------------------------------------------------
# Vectorized Core Math: Anomaly, SMM, Oudin PET, VPD, Linear Trends
# ---------------------------------------------------------------------------
def extract_zscore_anomalies_2d(arr_nt: np.ndarray, months_1d: np.ndarray) -> np.ndarray:
    """
    Fast vectorized per-pixel anomaly extraction on shape (N_pix, T):
      1. Linear detrend (fast vectorized OLS for complete series, masked OLS fallback for partial NaNs).
      2. Calendar-month climatology mean removal & std (ddof=1, > 1e-6 guardrail) standardization.
    Returns float32 array of shape (N_pix, T).
    """
    n_pix, n_t = arr_nt.shape
    if n_pix == 0:
        return np.empty((0, n_t), dtype=np.float32)

    y = arr_nt.astype(np.float64, copy=False)
    finite = np.isfinite(y)
    n_valid = finite.sum(axis=1)

    detrended = np.full((n_pix, n_t), np.nan, dtype=np.float64)
    x = np.arange(n_t, dtype=np.float64)
    x_c = x - x.mean()
    sxx = float(np.sum(x_c * x_c))

    # Fast path: pixels with zero NaNs
    full_mask = n_valid == n_t
    if full_mask.any():
        yf = y[full_mask]
        yf_mean = yf.mean(axis=1, keepdims=True)
        slope = ((yf - yf_mean) @ x_c) / sxx
        detrended[full_mask] = (yf - yf_mean) - slope[:, None] * x_c[None, :]

    # Fallback path: pixels with partial NaNs (>= MIN_VALID_MONTHS)
    part_idx = np.where((n_valid >= MIN_VALID_MONTHS) & (~full_mask))[0]
    for idx in part_idx:
        m = finite[idx]
        xm = x[m]
        ym = y[idx, m]
        xm_c = xm - xm.mean()
        ym_c = ym - ym.mean()
        denom = float(np.sum(xm_c * xm_c))
        if denom > 1e-12:
            b = float(np.sum(xm_c * ym_c) / denom)
            detrended[idx, m] = ym_c - b * xm_c

    # Calendar-month climatology mean & std (ddof=1)
    anom = np.full((n_pix, n_t), np.nan, dtype=np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        for mo in range(1, 13):
            mo_idx = np.where(months_1d == mo)[0]
            if mo_idx.size < 2:
                continue
            sub = detrended[:, mo_idx]
            cnt = np.isfinite(sub).sum(axis=1)
            mu = np.nanmean(sub, axis=1)
            sd = np.nanstd(sub, axis=1, ddof=1)
            valid_mo = (cnt >= 2) & np.isfinite(sd) & (sd > 1e-6)
            z = np.where(valid_mo[:, None], (sub - mu[:, None]) / sd[:, None], np.nan)
            anom[:, mo_idx] = z.astype(np.float32)

    return anom


def _lag_corr_vectorized(x0: np.ndarray, x1: np.ndarray, min_pairs: int) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized NaN-safe Pearson correlation along axis=1 for shape (N_pix, L). Returns (r, n_pairs)."""
    valid = np.isfinite(x0) & np.isfinite(x1)
    n_p = valid.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        a = np.where(valid, x0, 0.0)
        b = np.where(valid, x1, 0.0)
        mean_a = np.where(n_p > 0, a.sum(axis=1) / n_p, np.nan)
        mean_b = np.where(n_p > 0, b.sum(axis=1) / n_p, np.nan)
        da = np.where(valid, x0 - mean_a[:, None], 0.0)
        db = np.where(valid, x1 - mean_b[:, None], 0.0)
        num = (da * db).sum(axis=1)
        den = np.sqrt((da * da).sum(axis=1) * (db * db).sum(axis=1))
        r = np.where((n_p >= min_pairs) & (den > 1e-12), num / den, np.nan)
    return r, n_p


def compute_smm_vectorized(
    anom_nt: np.ndarray, compute_exp6: bool = False
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Vectorized SMM calculation on shape (N_pix, T):
      - r1, p1 (exact two-sided Student-t p-value), tau = -1/ln(r1) where 0 < r1 < 1 & p1 < 0.05
      - Optionally tau_exp6 and exp6_r2 across lags 1..6 months.
    """
    n_pix, n_t = anom_nt.shape
    if n_pix == 0:
        empty = np.empty(0, dtype=np.float32)
        return empty, empty, empty, (empty if compute_exp6 else None), (empty if compute_exp6 else None)

    x = anom_nt.astype(np.float64, copy=False)
    r1, n_p = _lag_corr_vectorized(x[:, :-1], x[:, 1:], MIN_VALID_MONTHS - 1)
    r1 = np.clip(r1, -1.0, 1.0)

    with np.errstate(invalid="ignore", divide="ignore"):
        dof = np.maximum(n_p - 2, 1)
        t_stat = r1 * np.sqrt(dof / np.maximum(1.0 - r1 * r1, 1e-15))
        p1 = np.where(np.isfinite(r1) & (n_p >= MIN_VALID_MONTHS - 1), 2.0 * stats.t.sf(np.abs(t_stat), df=dof), np.nan)
        valid_tau = np.isfinite(r1) & (r1 > 0.0) & (r1 < 1.0) & np.isfinite(p1) & (p1 < SMM_P_ALPHA)
        tau = np.where(valid_tau, -1.0 / np.log(np.where(valid_tau, r1, 0.5)), np.nan)

    tau_exp6: Optional[np.ndarray] = None
    exp6_r2: Optional[np.ndarray] = None

    if compute_exp6:
        rk_mat = np.full((n_pix, 6), np.nan, dtype=np.float64)
        rk_mat[:, 0] = r1
        for k in range(2, 7):
            rk, _ = _lag_corr_vectorized(x[:, :-k], x[:, k:], 24)
            rk_mat[:, k - 1] = rk

        tau_e_arr = np.full(n_pix, np.nan, dtype=np.float32)
        r2_arr = np.full(n_pix, np.nan, dtype=np.float32)
        valid_idx = np.where(valid_tau)[0]
        for i in valid_idx:
            lags_k = []
            lags_r = []
            for k in range(1, 7):
                rv = rk_mat[i, k - 1]
                if np.isfinite(rv) and (0.0 < rv < 1.0):
                    lags_k.append(float(k))
                    lags_r.append(float(rv))
                else:
                    break
            if len(lags_k) >= 2:
                k_a = np.asarray(lags_k, dtype=np.float64)
                r_a = np.asarray(lags_r, dtype=np.float64)
                denom = float(np.sum(k_a * np.log(r_a)))
                if denom < -1e-12:
                    te = -float(np.sum(k_a * k_a)) / denom
                    pred = np.exp(-k_a / te)
                    ss_res = float(np.sum((r_a - pred) ** 2))
                    ss_tot = float(np.sum((r_a - np.mean(r_a)) ** 2))
                    tau_e_arr[i] = np.float32(te)
                    r2_arr[i] = np.float32(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else np.nan
        tau_exp6 = tau_e_arr
        exp6_r2 = r2_arr

    return r1.astype(np.float32), p1.astype(np.float32), tau.astype(np.float32), tau_exp6, exp6_r2


def compute_extraterrestrial_rad_monthly(lats_deg: np.ndarray, times: pd.DatetimeIndex) -> np.ndarray:
    """
    Compute monthly extraterrestrial radiation Re (MJ m-2 day-1) per FAO-56 Eq. 21-25
    for each (time, lat) pair using mid-month day-of-year.
    Returns shape (T, N_lat) float64.
    """
    # Mid-month day of year
    doy = (times.dayofyear.values + (times.days_in_month.values - 1) / 2.0).astype(np.float64)  # (T,)
    dr = 1.0 + 0.033 * np.cos(2.0 * np.pi * doy / 365.0)  # (T,)
    delta = 0.409 * np.sin(2.0 * np.pi * doy / 365.0 - 1.39)  # (T,)

    phi = np.deg2rad(lats_deg.astype(np.float64))  # (N_lat,)
    # Broadcast (T, N_lat)
    tan_prod = -np.tan(phi)[None, :] * np.tan(delta)[:, None]
    ws = np.arccos(np.clip(tan_prod, -1.0, 1.0))
    sin_part = ws * np.sin(phi)[None, :] * np.sin(delta)[:, None]
    cos_part = np.cos(phi)[None, :] * np.cos(delta)[:, None] * np.sin(ws)
    g_sc = 0.0820  # MJ m-2 min-1
    re = (24.0 * 60.0 / np.pi) * g_sc * dr[:, None] * (sin_part + cos_part)
    return np.maximum(re, 0.0)


def compute_vpd_kpa(t2m_k: np.ndarray, d2m_k: np.ndarray) -> np.ndarray:
    """Compute Vapor Pressure Deficit (kPa) from 2m temperature and dewpoint (K)."""
    tc = t2m_k - 273.15
    td = d2m_k - 273.15
    es = 0.6108 * np.exp((17.27 * tc) / (tc + 237.3))
    ea = 0.6108 * np.exp((17.27 * td) / (td + 237.3))
    return np.maximum(es - ea, 0.0)


def compute_annual_trend_vectorized(
    monthly_t_n: np.ndarray, years_1d: np.ndarray, start_yr: int = 2001, end_yr: int = 2024
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute per-pixel annual total linear OLS trend (units/yr) and two-sided p-value
    over complete years [start_yr .. end_yr] for shape (T, N_pix).
    """
    n_pix = monthly_t_n.shape[1]
    if n_pix == 0:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)

    yrs = list(range(start_yr, end_yr + 1))
    n_yr = len(yrs)
    ann = np.full((n_yr, n_pix), np.nan, dtype=np.float64)
    for yi, yr in enumerate(yrs):
        idx = np.where(years_1d == yr)[0]
        if idx.size == 12:
            sl = monthly_t_n[idx, :]  # (12, N_pix)
            all_fin = np.isfinite(sl).all(axis=0)
            ann[yi, all_fin] = sl[:, all_fin].sum(axis=0)

    valid_pix = np.isfinite(ann).all(axis=0)
    slope = np.full(n_pix, np.nan, dtype=np.float32)
    pval = np.full(n_pix, np.nan, dtype=np.float32)

    if valid_pix.any():
        x = np.arange(n_yr, dtype=np.float64)
        x_c = x - x.mean()
        sxx = float(np.sum(x_c * x_c))
        yv = ann[:, valid_pix]  # (n_yr, N_valid)
        yv_c = yv - yv.mean(axis=0, keepdims=True)
        b = (x_c @ yv_c) / sxx
        resid = yv_c - np.outer(x_c, b)
        dof = n_yr - 2
        s2 = np.sum(resid * resid, axis=0) / dof
        se = np.sqrt(np.maximum(s2 / sxx, 0.0))
        with np.errstate(invalid="ignore", divide="ignore"):
            t_stat = np.where(se > 1e-12, b / se, 0.0)
            p = np.where(se > 1e-12, 2.0 * stats.t.sf(np.abs(t_stat), df=dof), 1.0)
        slope[valid_pix] = b.astype(np.float32)
        pval[valid_pix] = p.astype(np.float32)

    return slope, pval


# ---------------------------------------------------------------------------
# Per-Pixel Active Growing Season & Mild/Short vs Severe/Prolonged Droughts
# ---------------------------------------------------------------------------
def compute_drought_stability_for_strip(
    spei_nt: np.ndarray,
    gpp_anom_nt: np.ndarray,
    gs_mask_12n: np.ndarray,
    months_1d: np.ndarray,
) -> Dict[str, np.ndarray]:
    """
    Compute Mild/Short vs Severe/Prolonged ecological drought stability & long-tail
    recovery metrics for N_veg pixels (shape (N_veg, T)).
    Active growing season is pixel-specific: gs_mask_12n[month-1, pix] == True.
    """
    n_pix, n_t = spei_nt.shape
    month_idx_0 = months_1d - 1  # 0..11

    out_keys = (
        "mild_n_events", "mild_res_mean", "mild_rec_mean", "mild_rec_med",
        "mild_rec_p75", "mild_rec_p90", "mild_rec_p95", "mild_ext6_frac", "mild_cens_frac",
        "sev_n_events", "sev_res_mean", "sev_rec_mean", "sev_rec_med",
        "sev_rec_p75", "sev_rec_p90", "sev_rec_p95", "sev_ext6_frac", "sev_cens_frac",
        "sev_dur_mean", "sev_peak_spei_mean",
    )
    out = {k: np.full(n_pix, np.nan, dtype=np.float32) for k in out_keys}

    for i in range(n_pix):
        s = spei_nt[i]
        g = gpp_anom_nt[i]
        if (np.isfinite(s).sum() < MIN_VALID_MONTHS) or (np.isfinite(g).sum() < MIN_VALID_MONTHS):
            continue

        gs_mo_flags = gs_mask_12n[:, i]
        if not gs_mo_flags.any():
            continue
        is_gs = gs_mo_flags[month_idx_0]

        in_drought = np.isfinite(s) & (s < DROUGHT_SPEI_THRESH)

        m_res, m_rec, m_cens = [], [], []
        s_res, s_rec, s_cens, s_dur, s_peak = [], [], [], [], []

        t = 0
        while t < n_t:
            if in_drought[t]:
                t_start = t
                while t < n_t and in_drought[t]:
                    t += 1
                t_end = t - 1
                dur = t_end - t_start + 1
                if dur < DROUGHT_MIN_MONTHS:
                    continue

                s_win = s[t_start : t_end + 1]
                g_win = g[t_start : t_end + 1]
                if not np.isfinite(g_win).any():
                    continue

                peak_rel = int(np.nanargmin(s_win))
                peak_idx = t_start + peak_rel
                if not is_gs[peak_idx]:
                    continue

                min_gpp = float(np.nanmin(g_win))
                if min_gpp >= STRESS_GPP_THRESH:
                    continue

                peak_spei = float(s_win[peak_rel])
                is_severe = (dur >= SEVERE_MIN_DURATION) or (peak_spei < SEVERE_PEAK_SPEI)

                # Meteorological drought end: first month after t_end with SPEI-3 >= -0.5
                met_end = -1
                for k in range(t_end + 1, n_t):
                    if np.isfinite(s[k]) and (s[k] >= DROUGHT_END_SPEI_THRESH):
                        met_end = k
                        break

                if met_end < 0:
                    rec_val = float(MAX_GS_RECOVERY_MONTHS)
                    cens_val = 1.0
                else:
                    gs_count = 0
                    recovered = False
                    for k in range(met_end, n_t):
                        if not is_gs[k]:
                            continue
                        if np.isfinite(g[k]) and (g[k] >= RECOVERY_GPP_THRESH):
                            rec_val = float(gs_count)
                            cens_val = 0.0
                            recovered = True
                            break
                        gs_count += 1
                        if gs_count >= MAX_GS_RECOVERY_MONTHS:
                            rec_val = float(MAX_GS_RECOVERY_MONTHS)
                            cens_val = 1.0
                            recovered = True
                            break
                    if not recovered:
                        rec_val = float(min(gs_count, MAX_GS_RECOVERY_MONTHS))
                        cens_val = 1.0

                if is_severe:
                    s_res.append(min_gpp)
                    s_rec.append(rec_val)
                    s_cens.append(cens_val)
                    s_dur.append(float(dur))
                    s_peak.append(peak_spei)
                else:
                    m_res.append(min_gpp)
                    m_rec.append(rec_val)
                    m_cens.append(cens_val)
            else:
                t += 1

        out["mild_n_events"][i] = np.float32(len(m_res))
        if m_res:
            ra = np.asarray(m_rec, dtype=np.float64)
            out["mild_res_mean"][i] = np.float32(np.mean(m_res))
            out["mild_rec_mean"][i] = np.float32(np.mean(ra))
            out["mild_rec_med"][i] = np.float32(np.median(ra))
            out["mild_rec_p75"][i] = np.float32(np.percentile(ra, 75))
            out["mild_rec_p90"][i] = np.float32(np.percentile(ra, 90))
            out["mild_rec_p95"][i] = np.float32(np.percentile(ra, 95))
            out["mild_ext6_frac"][i] = np.float32(np.mean(ra >= EXTREME_LAG_THRESH))
            out["mild_cens_frac"][i] = np.float32(np.mean(m_cens))

        out["sev_n_events"][i] = np.float32(len(s_res))
        if s_res:
            ra = np.asarray(s_rec, dtype=np.float64)
            out["sev_res_mean"][i] = np.float32(np.mean(s_res))
            out["sev_rec_mean"][i] = np.float32(np.mean(ra))
            out["sev_rec_med"][i] = np.float32(np.median(ra))
            out["sev_rec_p75"][i] = np.float32(np.percentile(ra, 75))
            out["sev_rec_p90"][i] = np.float32(np.percentile(ra, 90))
            out["sev_rec_p95"][i] = np.float32(np.percentile(ra, 95))
            out["sev_ext6_frac"][i] = np.float32(np.mean(ra >= EXTREME_LAG_THRESH))
            out["sev_cens_frac"][i] = np.float32(np.mean(s_cens))
            out["sev_dur_mean"][i] = np.float32(np.mean(s_dur))
            out["sev_peak_spei_mean"][i] = np.float32(np.mean(s_peak))

    return out


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------
def run_pipeline(input_nc: Path, out_nc: Path, log_path: Path) -> int:
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(log_path)
    logger.info("Starting Phase 2 Global Core Metrics Pipeline")
    logger.info("Input aligned dataset: %s", input_nc)
    log_memory(logger, "Startup")

    with nc4.Dataset(input_nc, mode="r") as ds:
        lats = _read_nc_float32(ds.variables["lat"], (slice(None),)).astype(np.float64)
        lons = _read_nc_float32(ds.variables["lon"], (slice(None),)).astype(np.float64)
        n_lat, n_lon = len(lats), len(lons)

        time_raw = nc4.num2date(
            ds.variables["time"][:],
            units=ds.variables["time"].units,
            calendar=getattr(ds.variables["time"], "calendar", "standard"),
        )
        times_full = pd.to_datetime([t.strftime("%Y-%m-%d") for t in time_raw])
        months_full = times_full.month.values
        years_full = times_full.year.values
        days_full = times_full.days_in_month.values.astype(np.float64)

        # Common valid analysis window: 2000-03 .. 2024-12 (298 months)
        common_mask_t = times_full >= pd.Timestamp("2000-03-01")
        common_idx_t = np.where(common_mask_t)[0]
        t_start_common = int(common_idx_t[0])
        months_common = months_full[t_start_common:]
        logger.info(
            "Full time: %s..%s (%d mo) | Common valid window: %s..%s (%d mo)",
            times_full[0].strftime("%Y-%m"), times_full[-1].strftime("%Y-%m"), len(times_full),
            times_full[t_start_common].strftime("%Y-%m"), times_full[-1].strftime("%Y-%m"), len(months_common),
        )

        # Load compact static 2D layers
        mean_annual_gpp = _read_nc_float32(ds.variables["mean_annual_gpp"], (slice(None), slice(None)))
        mean_annual_tp = _read_nc_float32(ds.variables["mean_annual_tp"], (slice(None), slice(None)))
        igbp_mode = _read_nc_float32(ds.variables["igbp_mode"], (slice(None), slice(None)))
        crop_pct = _read_nc_float32(ds.variables["crop_pct"], (slice(None), slice(None)))
        pft_group = _read_nc_float32(ds.variables["pft_group"], (slice(None), slice(None)))
        cropland_mask = _read_nc_float32(ds.variables["cropland_mask"], (slice(None), slice(None)))

        veg_mask_2d = np.isfinite(mean_annual_gpp) & (mean_annual_gpp >= MIN_ANNUAL_GPP)
        land_mask_2d = np.isfinite(mean_annual_tp)
        logger.info(
            "Global 0.25 deg Mask | Valid land pixels: %d | Vegetated pixels (GPP >= %.0f): %d",
            int(land_mask_2d.sum()), MIN_ANNUAL_GPP, int(veg_mask_2d.sum()),
        )

        # Precompute extraterrestrial radiation Re (MJ m-2 day-1) for all (time, lat)
        re_full = compute_extraterrestrial_rad_monthly(lats, times_full)  # (300, 540)

        # Allocate 2D output arrays (each 540 x 1440 float32 = 3.1 MB; ~40 arrays = 125 MB total)
        out_meta: Dict[str, Tuple[str, str]] = {
            "shallow_tau": ("ERA5-Land shallow (0-7 cm) soil moisture memory", "months"),
            "shallow_r1": ("ERA5-Land shallow lag-1 autocorrelation", "1"),
            "shallow_p1": ("ERA5-Land shallow lag-1 p-value", "1"),
            "root_tau": ("ERA5-Land root-zone (7-100 cm) soil moisture memory", "months"),
            "root_r1": ("ERA5-Land root-zone lag-1 autocorrelation", "1"),
            "root_p1": ("ERA5-Land root-zone lag-1 p-value", "1"),
            "root_tau_exp6": ("ERA5-Land root-zone SMM (lags 1-6 exponential decay fit)", "months"),
            "root_exp6_r2": ("ERA5-Land root-zone lags 1-6 exponential fit R-squared", "1"),
            "deep4_tau": ("ERA5-Land deep layer 4 (100-289 cm) soil moisture memory", "months"),
            "deep4_r1": ("ERA5-Land deep layer 4 lag-1 autocorrelation", "1"),
            "deep4_p1": ("ERA5-Land deep layer 4 lag-1 p-value", "1"),
            "gleam_root_tau": ("GLEAM v4.3a root-zone soil moisture memory", "months"),
            "gleam_root_r1": ("GLEAM v4.3a root-zone lag-1 autocorrelation", "1"),
            "gleam_root_p1": ("GLEAM v4.3a root-zone lag-1 p-value", "1"),
            "active_gs_months": ("Number of active growing-season months per year (GPP>=0.2*max & >=10)", "months"),
            "mild_n_events": ("Count of mild/short ecological droughts in active growing season", "count"),
            "mild_res_mean": ("Mean GPP resistance under mild/short droughts", "1 (z-score)"),
            "mild_rec_mean": ("Mean active-GS GPP recovery time under mild/short droughts", "GS months"),
            "mild_rec_med": ("Median active-GS GPP recovery time under mild/short droughts", "GS months"),
            "mild_rec_p75": ("P75 active-GS GPP recovery time under mild/short droughts", "GS months"),
            "mild_rec_p90": ("P90 active-GS GPP recovery time under mild/short droughts", "GS months"),
            "mild_rec_p95": ("P95 active-GS GPP recovery time under mild/short droughts", "GS months"),
            "mild_ext6_frac": ("Fraction of mild/short droughts with recovery >= 6 active-GS months", "1 (0-1)"),
            "mild_cens_frac": ("Fraction of right-censored mild/short drought recoveries", "1 (0-1)"),
            "sev_n_events": ("Count of severe/prolonged ecological droughts in active growing season", "count"),
            "sev_res_mean": ("Mean GPP resistance under severe/prolonged droughts", "1 (z-score)"),
            "sev_rec_mean": ("Mean active-GS GPP recovery time under severe/prolonged droughts", "GS months"),
            "sev_rec_med": ("Median active-GS GPP recovery time under severe/prolonged droughts", "GS months"),
            "sev_rec_p75": ("P75 active-GS GPP recovery time under severe/prolonged droughts", "GS months"),
            "sev_rec_p90": ("P90 active-GS GPP recovery time under severe/prolonged droughts", "GS months"),
            "sev_rec_p95": ("P95 active-GS GPP recovery time under severe/prolonged droughts", "GS months"),
            "sev_ext6_frac": ("Fraction of severe/prolonged droughts with recovery >= 6 active-GS months", "1 (0-1)"),
            "sev_cens_frac": ("Fraction of right-censored severe/prolonged drought recoveries", "1 (0-1)"),
            "sev_dur_mean": ("Mean duration of severe/prolonged droughts", "months"),
            "sev_peak_spei_mean": ("Mean peak SPEI-3 of severe/prolonged droughts", "1 (z-score)"),
            "mean_annual_pet_oudin": ("Multi-year mean annual Oudin PET (2000-2024)", "mm yr-1"),
            "aridity_index_oudin": ("UNEP-compatible Aridity Index (mean_annual_tp / mean_annual_pet_oudin)", "1"),
            "dryland_mask_oudin": ("UNEP-compatible global dryland mask (aridity_index_oudin < 0.65)", "1 (0/1)"),
            "dryland_veg_mask_oudin": ("UNEP-compatible dryland vegetated mask (AI_oudin < 0.65 & GPP >= 150)", "1 (0/1)"),
            "mean_vpd": ("Multi-year mean Vapor Pressure Deficit (2000-2024)", "kPa"),
            "gpp_trend": ("Linear trend of annual GOSIF GPP (2001-2024)", "g C m-2 yr-2"),
            "gpp_trend_p": ("Two-sided p-value of annual GOSIF GPP trend (2001-2024)", "1"),
            "gleam_et_trend": ("Linear trend of annual GLEAM v4.3a transpiration (2001-2024)", "mm yr-2"),
            "gleam_et_trend_p": ("Two-sided p-value of annual GLEAM v4.3a transpiration trend (2001-2024)", "1"),
            "gleam_e_trend": ("Linear trend of annual GLEAM v4.3a total evaporation (2001-2024)", "mm yr-2"),
            "gleam_e_trend_p": ("Two-sided p-value of annual GLEAM v4.3a total evaporation trend (2001-2024)", "1"),
        }
        out_2d: Dict[str, np.ndarray] = {k: np.full((n_lat, n_lon), np.nan, dtype=np.float32) for k in out_meta}

        n_strips = (n_lat + LAT_STRIP_SIZE - 1) // LAT_STRIP_SIZE
        for s_idx in range(n_strips):
            r0 = s_idx * LAT_STRIP_SIZE
            r1 = min(r0 + LAT_STRIP_SIZE, n_lat)

            strip_land = land_mask_2d[r0:r1, :]
            strip_veg = veg_mask_2d[r0:r1, :]
            if not strip_land.any():
                continue

            # --- Part A: Oudin PET & VPD over ALL valid land pixels in strip ---
            t2m_s = _read_nc_float32(ds.variables["t2m"], (slice(None), slice(r0, r1), slice(None)))
            d2m_s = _read_nc_float32(ds.variables["d2m"], (slice(None), slice(r0, r1), slice(None)))

            tc = t2m_s - 273.15
            # Oudin (2005): PET_daily = (Re / 2.45) * (Tc + 5) / 100 if Tc + 5 > 0 else 0
            re_strip = re_full[:, r0:r1, None]  # (300, dlat, 1)
            pet_oudin_mo = np.where(
                np.isfinite(tc),
                np.where(tc + 5.0 > 0.0, (re_strip / 2.45) * ((tc + 5.0) / 100.0) * days_full[:, None, None], 0.0),
                np.nan,
            )
            with np.errstate(invalid="ignore"):
                pet_clim = np.empty((12, r1 - r0, n_lon), dtype=np.float64)
                for mo in range(1, 13):
                    pet_clim[mo - 1] = np.nanmean(pet_oudin_mo[months_full == mo], axis=0)
                ann_pet_oudin = (np.nanmean(pet_clim, axis=0) * 12.0).astype(np.float32)
                vpd_s = compute_vpd_kpa(t2m_s, d2m_s)
                mean_vpd_strip = np.nanmean(vpd_s, axis=0).astype(np.float32)

            out_2d["mean_annual_pet_oudin"][r0:r1, :] = ann_pet_oudin
            out_2d["mean_vpd"][r0:r1, :] = mean_vpd_strip
            del t2m_s, d2m_s, tc, pet_oudin_mo, pet_clim, vpd_s

            if not strip_veg.any():
                continue

            vr, vc = np.where(strip_veg)
            gr = vr + r0  # global row indices

            # --- Part B: Dual-source SMM (ERA5-Land swvl1, swvl_root, swvl4 + GLEAM gleam_smrz) ---
            for src_name, pref, do_exp6 in (
                ("swvl1", "shallow", False),
                ("swvl_root", "root", True),
                ("swvl4", "deep4", False),
                ("gleam_smrz", "gleam_root", False),
            ):
                arr3d = _read_nc_float32(ds.variables[src_name], (slice(t_start_common, None), slice(r0, r1), slice(None)))
                sub_nt = arr3d[:, vr, vc].T  # (N_veg, 298)
                del arr3d
                anom_nt = extract_zscore_anomalies_2d(sub_nt, months_common)
                del sub_nt
                r1_v, p1_v, tau_v, tau6_v, r2_v = compute_smm_vectorized(anom_nt, compute_exp6=do_exp6)
                del anom_nt
                out_2d[f"{pref}_r1"][gr, vc] = r1_v
                out_2d[f"{pref}_p1"][gr, vc] = p1_v
                out_2d[f"{pref}_tau"][gr, vc] = tau_v
                if do_exp6 and tau6_v is not None and r2_v is not None:
                    out_2d["root_tau_exp6"][gr, vc] = tau6_v
                    out_2d["root_exp6_r2"][gr, vc] = r2_v

            # --- Part C: Data-driven active growing season, GPP anomalies & Drought stability ---
            gpp_full_s = _read_nc_float32(ds.variables["gpp"], (slice(None), slice(r0, r1), slice(None)))
            gpp_veg_full = gpp_full_s[:, vr, vc]  # (300, N_veg)
            del gpp_full_s

            # Active growing season per pixel from 2000-2024 monthly climatology GPP
            clim_gpp = np.full((12, len(vr)), np.nan, dtype=np.float64)
            with np.errstate(invalid="ignore"):
                for mo in range(1, 13):
                    clim_gpp[mo - 1] = np.nanmean(gpp_veg_full[months_full == mo], axis=0)
                gpp_peak = np.nanmax(clim_gpp, axis=0)
            gs_mask_12n = (
                np.isfinite(clim_gpp)
                & (clim_gpp >= GS_REL_PEAK_THRESH * gpp_peak[None, :])
                & (clim_gpp >= GS_ABS_GPP_THRESH)
            )
            out_2d["active_gs_months"][gr, vc] = gs_mask_12n.sum(axis=0).astype(np.float32)

            # GOSIF GPP annual trend (2001-2024)
            gpp_tr, gpp_tp = compute_annual_trend_vectorized(gpp_veg_full, years_full, 2001, 2024)
            out_2d["gpp_trend"][gr, vc] = gpp_tr
            out_2d["gpp_trend_p"][gr, vc] = gpp_tp

            # GPP anomaly & SPEI-3 drought stability (common window 2000-03..2024-12)
            gpp_anom_nt = extract_zscore_anomalies_2d(gpp_veg_full[t_start_common:].T, months_common)
            del gpp_veg_full

            spei_s = _read_nc_float32(ds.variables["spei3"], (slice(t_start_common, None), slice(r0, r1), slice(None)))
            spei_nt = spei_s[:, vr, vc].T  # (N_veg, 298)
            del spei_s

            d_res = compute_drought_stability_for_strip(spei_nt, gpp_anom_nt, gs_mask_12n, months_common)
            for dk, dv in d_res.items():
                out_2d[dk][gr, vc] = dv
            del spei_nt, gpp_anom_nt, d_res

            # --- Part D: GLEAM dynamic transpiration (gleam_et) & actual ET (gleam_e) trends ---
            for src_g, dst_t, dst_p in (
                ("gleam_et", "gleam_et_trend", "gleam_et_trend_p"),
                ("gleam_e", "gleam_e_trend", "gleam_e_trend_p"),
            ):
                g_s = _read_nc_float32(ds.variables[src_g], (slice(None), slice(r0, r1), slice(None)))
                g_veg = g_s[:, vr, vc]
                del g_s
                slp, pv = compute_annual_trend_vectorized(g_veg, years_full, 2001, 2024)
                out_2d[dst_t][gr, vc] = slp
                out_2d[dst_p][gr, vc] = pv
                del g_veg

            gc.collect()
            if (s_idx + 1) % 3 == 0 or (s_idx + 1) == n_strips:
                logger.info(
                    "Processed strip %2d/%2d (lat %.2f..%.2f) | strip veg pixels=%d",
                    s_idx + 1, n_strips, lats[r0], lats[r1 - 1], len(vr),
                )

    # --- Compute UNEP-compatible Oudin Aridity Index & Masks ---
    with np.errstate(invalid="ignore", divide="ignore"):
        pet_oud = out_2d["mean_annual_pet_oudin"]
        ai_oud = np.where(
            np.isfinite(mean_annual_tp) & np.isfinite(pet_oud) & (pet_oud > 1.0),
            mean_annual_tp / pet_oud,
            np.nan,
        ).astype(np.float32)
    dry_oud = (np.isfinite(ai_oud) & (ai_oud < AI_DRYLAND_THRESH)).astype(np.float32)
    dry_veg_oud = ((dry_oud > 0.5) & veg_mask_2d).astype(np.float32)

    out_2d["aridity_index_oudin"] = ai_oud
    out_2d["dryland_mask_oudin"] = dry_oud
    out_2d["dryland_veg_mask_oudin"] = dry_veg_oud

    log_memory(logger, "After all 18 latitude strips")

    # --- Save compressed NetCDF4 via /tmp/smm_nc_cache/ atomic staging ---
    staged_path = CACHE_ROOT / f"staged_{out_nc.name}"
    if staged_path.exists():
        staged_path.unlink()

    with nc4.Dataset(staged_path, mode="w", format="NETCDF4") as dso:
        dso.createDimension("lat", n_lat)
        dso.createDimension("lon", n_lon)

        v_lat = dso.createVariable("lat", "f4", ("lat",))
        v_lat.units = "degrees_north"
        v_lat[:] = lats.astype(np.float32)

        v_lon = dso.createVariable("lon", "f4", ("lon",))
        v_lon.units = "degrees_east"
        v_lon[:] = lons.astype(np.float32)

        def _write_2d(name: str, data: np.ndarray, long_name: str, units: str) -> None:
            v = dso.createVariable(
                name, "f4", ("lat", "lon"),
                zlib=True, complevel=4, chunksizes=(min(270, n_lat), min(360, n_lon)),
                fill_value=np.float32(np.nan),
            )
            v.long_name = long_name
            v.units = units
            v[:, :] = data.astype(np.float32)

        for k, (lname, units) in out_meta.items():
            _write_2d(k, out_2d[k], lname, units)

        # Carry forward key static context layers for Step 2
        _write_2d("mean_annual_tp", mean_annual_tp, "Multi-year mean annual precipitation (2000-2024)", "mm yr-1")
        _write_2d("mean_annual_gpp", mean_annual_gpp, "Multi-year mean annual GOSIF GPP (2000-2024)", "g C m-2 yr-1")
        _write_2d("igbp_mode", igbp_mode, "MODIS MCD12C1 majority IGBP class (0-16)", "class_id (0-16)")
        _write_2d("crop_pct", crop_pct, "MODIS MCD12C1 cropland fractional cover", "%")
        _write_2d("pft_group", pft_group, "Natural vegetation PFT group (1=Forest,2=Shrub,3=Savanna,4=Grass,0=Other)", "group_id (0-4)")
        _write_2d("cropland_mask", cropland_mask, "MODIS cropland mask (crop_pct > 20%)", "1 (0/1)")

        dso.title = "Phase 2 Global 0.25 deg Soil Moisture Memory, Drought Stability & Mechanism Metrics"
        dso.source_aligned = str(input_nc.name)
        dso.time_window = "2000-03..2024-12 (trends: 2001-2024)"
        dso.crs = "EPSG:4326 (WGS84)"
        dso.created_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    out_nc.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = out_nc.with_suffix(".nc.tmp")
    if tmp_dst.exists():
        tmp_dst.unlink()
    shutil.move(str(staged_path), str(tmp_dst))
    os.replace(tmp_dst, out_nc)
    size_mb = out_nc.stat().st_size / (1024 * 1024)
    logger.info("Saved global Phase 2 metrics NetCDF4: %s (%.2f MB)", out_nc, size_mb)

    # --- Comprehensive QC & Cross-Validation Summary ---
    logger.info("=" * 106)
    logger.info("QC SUMMARY: Global Phase 2 Core Metrics (0.25 deg)")
    logger.info("-" * 106)

    n_valid_land_oud = int(np.isfinite(ai_oud).sum())
    n_dry_oud = int((dry_oud > 0.5).sum())
    n_dry_veg_oud = int((dry_veg_oud > 0.5).sum())
    n_dry_veg_nat = int(((dry_veg_oud > 0.5) & np.isfinite(crop_pct) & (crop_pct <= 20.0)).sum())
    logger.info(
        "UNEP-Compatible Oudin Aridity | Valid land=%d | Drylands (AI_oudin<0.65)=%d (%.2f%% of land) | Dryland Veg (GPP>=150)=%d | Dryland Veg Natural (crop<=20%%)=%d",
        n_valid_land_oud, n_dry_oud, 100.0 * n_dry_oud / max(1, n_valid_land_oud), n_dry_veg_oud, n_dry_veg_nat,
    )

    # Climate zone breakdown (all vegetated pixels)
    for label, cond in (
        ("Hyper-arid/Arid (AI_oudin < 0.20)", veg_mask_2d & np.isfinite(ai_oud) & (ai_oud < 0.20)),
        ("Semi-arid (0.20 <= AI_oudin < 0.50)", veg_mask_2d & np.isfinite(ai_oud) & (ai_oud >= 0.20) & (ai_oud < 0.50)),
        ("Dry sub-humid (0.50 <= AI_oudin < 0.65)", veg_mask_2d & np.isfinite(ai_oud) & (ai_oud >= 0.50) & (ai_oud < 0.65)),
        ("Humid (AI_oudin >= 0.65)", veg_mask_2d & np.isfinite(ai_oud) & (ai_oud >= 0.65)),
    ):
        logger.info("Climate Zone (Vegetated) | %-40s : n=%d", label, int(cond.sum()))

    # Dual-source SMM spatial cross-validation (ERA5-Land vs GLEAM v4.3a & lag-1 vs exp6)
    rt = out_2d["root_tau"].ravel()
    rt6 = out_2d["root_tau_exp6"].ravel()
    gt = out_2d["gleam_root_tau"].ravel()
    m_exp = np.isfinite(rt) & np.isfinite(rt6)
    if m_exp.sum() >= 10:
        rp, pp = stats.pearsonr(rt[m_exp], rt6[m_exp])
        rs, ps = stats.spearmanr(rt[m_exp], rt6[m_exp])
        logger.info("Robustness (root_tau vs root_tau_exp6) | n=%d | Pearson r=%.4f (p=%.2e) | Spearman rho=%.4f (p=%.2e)", int(m_exp.sum()), rp, pp, rs, ps)
    m_gl = np.isfinite(rt) & np.isfinite(gt)
    if m_gl.sum() >= 10:
        rp, pp = stats.pearsonr(rt[m_gl], gt[m_gl])
        rs, ps = stats.spearmanr(rt[m_gl], gt[m_gl])
        logger.info("Cross-Source Validation (ERA5 root_tau vs GLEAM gleam_root_tau) | n=%d | Pearson r=%.4f (p=%.2e) | Spearman rho=%.4f (p=%.2e)", int(m_gl.sum()), rp, pp, rs, ps)

    for k, (_, units) in out_meta.items():
        arr = out_2d[k]
        fin = arr[np.isfinite(arr)]
        nan_pct = 100.0 * (1.0 - fin.size / arr.size)
        if fin.size == 0:
            logger.warning("Var %-24s | ALL NaN", k)
        else:
            p01, p50, p99 = [float(x) for x in np.percentile(fin, [1, 50, 99])]
            logger.info(
                "Var %-24s | units=%-14s | n_valid=%7d | min=%8.3f | p01=%8.3f | p50=%8.3f | p99=%8.3f | max=%8.3f | NaN=%5.1f%%",
                k, units, fin.size, float(fin.min()), p01, p50, p99, float(fin.max()), nan_pct,
            )

    logger.info("=" * 106)
    _, peak_mb = get_memory_mb()
    logger.info("Step 1 completed cleanly. Peak RSS = %.1f MB (%.2f GB) | Safe (<6 GB): %s", peak_mb, peak_mb / 1024.0, peak_mb < 6144.0)
    return 0


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 2 Global 0.25 deg Core SMM & Drought Stability Metrics.")
    parser.add_argument("--input-nc", type=Path, default=PROCESSED_DIR / "global_phase2_aligned_0p25.nc")
    parser.add_argument("--out-nc", type=Path, default=PROCESSED_DIR / "global_phase2_metrics_0p25.nc")
    parser.add_argument("--log-file", type=Path, default=LOG_DIR / "calc_smm_global_qc.log")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    raise SystemExit(run_pipeline(args.input_nc, args.out_nc, args.log_file))
