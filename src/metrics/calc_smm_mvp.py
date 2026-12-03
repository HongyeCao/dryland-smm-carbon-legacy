#!/usr/bin/env python3
"""
Phase 1 (Loess Plateau MVP) Core Metrics & Diagnostic Figure Script.

Implements strictly per PROJECT_SPEC.md:
  1. Anomaly Extraction: per-pixel linear detrending (scipy.signal.detrend),
     monthly climatology removal, and monthly standard deviation z-score.
  2. Soil Moisture Memory (SMM, tau):
     - Shallow (swvl1, 0-7 cm) and Deep/Root-zone (depth-weighted swvl2 & swvl3,
       7-100 cm; plus optional swvl4 100-289 cm sensitivity).
     - Lag-1 autocorrelation r1 and two-sided p-value; tau = -1 / ln(r1) (months),
       strictly valid when 0 < r1 < 1 and p < 0.05 (else NaN).
     - Secondary robustness check: exponential decay fit across lags 1-6 months.
  3. SPEI-3 Drought Events & GPP Stability:
     - Drought event: >= 2 consecutive months with SPEI-3 < -1.0.
     - GPP Resistance: minimum standardized GPP anomaly during drought window.
     - GPP Recovery Time: months after meteorological drought ends (SPEI-3 >= -0.5)
       until GPP anomaly >= 0 (capped at 24 months; censoring flag recorded).
  4. Quality-Control logging to outputs/logs/ and publication-standard diagnostic
     figure to outputs/figures/mvp_smm_diag.pdf (and 600 dpi .png).
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import dask
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from scipy import signal, stats
import xarray as xr

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
LOG_DIR = PROJECT_ROOT / "outputs" / "logs"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"

CACHE_ROOT = Path("/tmp/smm_nc_cache")
DASK_TMP_DIR = CACHE_ROOT / "dask_spill"

NC_ENCODING_BASE = {"zlib": True, "complevel": 4, "dtype": "float32"}

# Drought & SMM thresholds (PROJECT_SPEC.md Section 4)
DROUGHT_SPEI_THRESH = -1.0
DROUGHT_MIN_MONTHS = 2
DROUGHT_END_SPEI_THRESH = -0.5
RECOVERY_GPP_THRESH = 0.0
MAX_RECOVERY_MONTHS = 24
SMM_P_ALPHA = 0.05
MIN_VALID_MONTHS = 36


def configure_runtime_cache() -> None:
    """Configure WSL native temp cache for Dask spill and atomic NetCDF staging."""
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    DASK_TMP_DIR.mkdir(parents=True, exist_ok=True)
    dask.config.set({"temporary-directory": str(DASK_TMP_DIR)})


def setup_logger(log_path: Path) -> logging.Logger:
    """Create a logger outputting to stdout and outputs/logs/."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("calc_smm_mvp")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)

    logger.addHandler(sh)
    logger.addHandler(fh)
    return logger


# ---------------------------------------------------------------------------
# 1. Anomaly Extraction (Linear Detrend + Monthly Climatology + Z-score)
# ---------------------------------------------------------------------------
def _detrend_1d_nan_safe(arr: np.ndarray) -> np.ndarray:
    """
    Linearly detrend a 1D time series using scipy.signal.detrend.
    Handles leading/trailing or isolated NaNs safely; returns all-NaN if
    fewer than MIN_VALID_MONTHS finite values exist.
    """
    out = np.full_like(arr, np.nan, dtype=np.float64)
    finite = np.isfinite(arr)
    n_valid = int(finite.sum())
    if n_valid < MIN_VALID_MONTHS:
        return out

    if n_valid == arr.size:
        out[:] = signal.detrend(arr.astype(np.float64), type="linear")
    else:
        idx = np.arange(arr.size, dtype=np.float64)
        x = idx[finite]
        y = arr[finite].astype(np.float64)
        # Fit OLS linear trend over actual time indices to avoid distorting gaps
        slope, intercept = np.polyfit(x, y, 1)
        out[finite] = y - (slope * x + intercept)
    return out


def _detrend_block(data: np.ndarray) -> np.ndarray:
    """Apply NaN-safe linear detrend along the last axis (time) for a 3D block."""
    orig_shape = data.shape
    n_time = orig_shape[-1]
    flat = data.reshape(-1, n_time)
    out = np.full(flat.shape, np.nan, dtype=np.float64)
    for i in range(flat.shape[0]):
        out[i] = _detrend_1d_nan_safe(flat[i])
    return out.reshape(orig_shape)


def extract_monthly_zscore_anomaly(da: xr.DataArray) -> xr.DataArray:
    """
    Vectorized xarray anomaly extraction per PROJECT_SPEC.md Section 4.1:
      1. Remove linear trend per grid cell (scipy.signal.detrend).
      2. Remove monthly climatology (calendar-month mean).
      3. Standardize by monthly standard deviation (ddof=1) to z-score.
    """
    if da.chunks is not None:
        da = da.chunk({"time": -1})

    detrended = xr.apply_ufunc(
        _detrend_block,
        da.astype("float64"),
        input_core_dims=[["time"]],
        output_core_dims=[["time"]],
        dask="parallelized",
        output_dtypes=[np.float64],
    )
    # Preserve original dimension order (time, lat, lon)
    detrended = detrended.transpose(*da.dims)

    month_grp = detrended.groupby("time.month")
    clim_mean = month_grp.mean("time", skipna=True)
    clim_std = month_grp.std("time", ddof=1, skipna=True)
    clim_std = clim_std.where(clim_std > 1e-6)

    anom = (detrended.groupby("time.month") - clim_mean).groupby("time.month") / clim_std
    anom = anom.drop_vars("month", errors="ignore").astype("float32")
    if anom.chunks is not None:
        anom = anom.chunk({"time": -1})
    anom.attrs = {
        "long_name": f"Standardized monthly anomaly of {da.name}",
        "units": "1 (z-score)",
        "method": "linear detrend + calendar-month climatology removal + monthly z-score",
    }
    return anom


# ---------------------------------------------------------------------------
# 2. Soil Moisture Memory (SMM, tau) & Lag 1-6 Exponential Decay Check
# ---------------------------------------------------------------------------
def _smm_block(anom: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute per-pixel SMM metrics along the last axis (time):
      - r1: lag-1 Pearson autocorrelation
      - p1: two-sided p-value for r1
      - tau: -1 / ln(r1) (months), valid strictly when 0 < r1 < 1 and p1 < 0.05
      - tau_exp6: exponential decay fit across lags 1..6 months (robustness check)
      - exp6_r2: R^2 of the lag 1..6 exponential decay fit
    """
    spatial_shape = anom.shape[:-1]
    n_time = anom.shape[-1]
    flat = anom.reshape(-1, n_time)
    n_pix = flat.shape[0]

    r1_out = np.full(n_pix, np.nan, dtype=np.float32)
    p1_out = np.full(n_pix, np.nan, dtype=np.float32)
    tau_out = np.full(n_pix, np.nan, dtype=np.float32)
    tau_exp6_out = np.full(n_pix, np.nan, dtype=np.float32)
    exp6_r2_out = np.full(n_pix, np.nan, dtype=np.float32)

    for i in range(n_pix):
        x = flat[i]
        if np.isfinite(x).sum() < MIN_VALID_MONTHS:
            continue

        # Lag-1 autocorrelation & two-sided p-value
        x0 = x[:-1]
        x1 = x[1:]
        valid = np.isfinite(x0) & np.isfinite(x1)
        n_pair = int(valid.sum())
        if n_pair < MIN_VALID_MONTHS - 1:
            continue
        a = x0[valid]
        b = x1[valid]
        if np.std(a) <= 1e-12 or np.std(b) <= 1e-12:
            continue

        r1, p1 = stats.pearsonr(a, b)
        r1_out[i] = np.float32(r1)
        p1_out[i] = np.float32(p1)

        # Strict validity rule: 0 < r1 < 1 and p < 0.05
        if (0.0 < r1 < 1.0) and (p1 < SMM_P_ALPHA):
            tau_out[i] = np.float32(-1.0 / np.log(r1))

        # Secondary check: exponential decay fit across lags 1..6 months
        lags_k = []
        lags_r = []
        for k in range(1, 7):
            if n_time - k < MIN_VALID_MONTHS - 6:
                break
            yk0 = x[:-k]
            yk1 = x[k:]
            vk = np.isfinite(yk0) & np.isfinite(yk1)
            if int(vk.sum()) < 24:
                break
            ak = yk0[vk]
            bk = yk1[vk]
            if np.std(ak) <= 1e-12 or np.std(bk) <= 1e-12:
                break
            rk = float(np.corrcoef(ak, bk)[0, 1])
            if 0.0 < rk < 1.0:
                lags_k.append(float(k))
                lags_r.append(rk)
            else:
                # Stop at first non-positive lag for physical exponential decay fit
                break

        if len(lags_k) >= 2 and (0.0 < r1 < 1.0) and (p1 < SMM_P_ALPHA):
            k_arr = np.asarray(lags_k, dtype=np.float64)
            r_arr = np.asarray(lags_r, dtype=np.float64)
            ln_r = np.log(r_arr)
            # OLS through origin: ln(r_k) = -k / tau_exp6 => tau_exp6 = -sum(k^2) / sum(k * ln(r_k))
            denom = float(np.sum(k_arr * ln_r))
            if denom < -1e-12:
                tau_e = -float(np.sum(k_arr * k_arr)) / denom
                pred = np.exp(-k_arr / tau_e)
                ss_res = float(np.sum((r_arr - pred) ** 2))
                ss_tot = float(np.sum((r_arr - np.mean(r_arr)) ** 2))
                r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else np.nan
                tau_exp6_out[i] = np.float32(tau_e)
                exp6_r2_out[i] = np.float32(r2)

    return (
        r1_out.reshape(spatial_shape),
        p1_out.reshape(spatial_shape),
        tau_out.reshape(spatial_shape),
        tau_exp6_out.reshape(spatial_shape),
        exp6_r2_out.reshape(spatial_shape),
    )


def compute_smm_metrics(anom_da: xr.DataArray, prefix: str) -> xr.Dataset:
    """Vectorized xarray wrapper for SMM metrics (r1, p1, tau, tau_exp6, exp6_r2)."""
    if anom_da.chunks is not None:
        anom_da = anom_da.chunk({"time": -1})
    r1, p1, tau, tau_exp6, exp6_r2 = xr.apply_ufunc(
        _smm_block,
        anom_da.astype("float64"),
        input_core_dims=[["time"]],
        output_core_dims=[[], [], [], [], []],
        dask="parallelized",
        output_dtypes=[np.float32, np.float32, np.float32, np.float32, np.float32],
    )

    ds = xr.Dataset(
        {
            f"{prefix}_r1": r1,
            f"{prefix}_p1": p1,
            f"{prefix}_tau": tau,
            f"{prefix}_tau_exp6": tau_exp6,
            f"{prefix}_exp6_r2": exp6_r2,
        }
    )
    ds[f"{prefix}_r1"].attrs = {"long_name": f"{prefix} lag-1 autocorrelation", "units": "1"}
    ds[f"{prefix}_p1"].attrs = {"long_name": f"{prefix} lag-1 two-sided p-value", "units": "1"}
    ds[f"{prefix}_tau"].attrs = {
        "long_name": f"{prefix} soil moisture memory e-folding timescale",
        "units": "months",
        "validity": "0 < r1 < 1 and p < 0.05",
    }
    ds[f"{prefix}_tau_exp6"].attrs = {
        "long_name": f"{prefix} soil moisture memory (lags 1-6 exponential decay fit)",
        "units": "months",
    }
    ds[f"{prefix}_exp6_r2"].attrs = {
        "long_name": f"{prefix} lags 1-6 exponential decay fit R-squared",
        "units": "1",
    }
    return ds


# ---------------------------------------------------------------------------
# 3. SPEI-3 Drought Events & GPP Resistance / Recovery Time
# ---------------------------------------------------------------------------
def _drought_gpp_block(
    spei3: np.ndarray, gpp_anom: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute per-pixel drought event statistics & GPP stability along last axis (time):
      - n_events: number of SPEI-3 drought events (>= 2 consecutive months SPEI-3 < -1.0)
      - mean_resistance: mean of per-event minimum GPP anomaly during drought window
      - min_resistance: worst-case minimum GPP anomaly across drought windows
      - mean_recovery: mean recovery time (months after SPEI-3 >= -0.5 until GPP_anom >= 0, capped at 24)
      - median_recovery: median recovery time (months)
      - censored_frac: fraction of drought events that were unrecovered (right-censored)
    """
    spatial_shape = spei3.shape[:-1]
    n_time = spei3.shape[-1]
    s_flat = spei3.reshape(-1, n_time)
    g_flat = gpp_anom.reshape(-1, n_time)
    n_pix = s_flat.shape[0]

    n_events_out = np.full(n_pix, np.nan, dtype=np.float32)
    mean_res_out = np.full(n_pix, np.nan, dtype=np.float32)
    min_res_out = np.full(n_pix, np.nan, dtype=np.float32)
    mean_rec_out = np.full(n_pix, np.nan, dtype=np.float32)
    med_rec_out = np.full(n_pix, np.nan, dtype=np.float32)
    cens_frac_out = np.full(n_pix, np.nan, dtype=np.float32)

    for i in range(n_pix):
        s = s_flat[i]
        g = g_flat[i]
        if (np.isfinite(s).sum() < MIN_VALID_MONTHS) or (np.isfinite(g).sum() < MIN_VALID_MONTHS):
            continue

        # Identify consecutive runs with SPEI-3 < -1.0 of length >= 2 months
        in_drought = np.isfinite(s) & (s < DROUGHT_SPEI_THRESH)
        events = []
        t = 0
        while t < n_time:
            if in_drought[t]:
                t_start = t
                while t < n_time and in_drought[t]:
                    t += 1
                t_end = t - 1  # inclusive last month of SPEI-3 < -1.0
                if (t_end - t_start + 1) >= DROUGHT_MIN_MONTHS:
                    events.append((t_start, t_end))
            else:
                t += 1

        n_events_out[i] = np.float32(len(events))
        if not events:
            continue

        res_list = []
        rec_list = []
        cens_list = []

        for t_start, t_end in events:
            # GPP Resistance: minimum standardized GPP anomaly during drought window
            g_win = g[t_start : t_end + 1]
            if np.isfinite(g_win).any():
                res_list.append(float(np.nanmin(g_win)))

            # Meteorological drought end: first month after t_end where SPEI-3 >= -0.5
            met_end = None
            for k in range(t_end + 1, n_time):
                if np.isfinite(s[k]) and (s[k] >= DROUGHT_END_SPEI_THRESH):
                    met_end = k
                    break

            if met_end is None:
                # Meteorological drought never ended before record ended -> right-censored
                rec_list.append(float(MAX_RECOVERY_MONTHS))
                cens_list.append(1.0)
                continue

            # GPP Recovery Time: months from met_end until GPP anomaly >= 0 (capped at 24)
            recovered = False
            max_search = min(n_time, met_end + MAX_RECOVERY_MONTHS + 1)
            for k in range(met_end, max_search):
                if np.isfinite(g[k]) and (g[k] >= RECOVERY_GPP_THRESH):
                    rec_list.append(float(k - met_end))
                    cens_list.append(0.0)
                    recovered = True
                    break

            if not recovered:
                # Unrecovered within 24 months or truncated by end of time series -> cap & flag
                elapsed = min(MAX_RECOVERY_MONTHS, max(0, n_time - 1 - met_end))
                rec_val = float(MAX_RECOVERY_MONTHS) if (n_time - 1 - met_end) >= MAX_RECOVERY_MONTHS else float(elapsed)
                rec_list.append(rec_val)
                cens_list.append(1.0)

        if res_list:
            mean_res_out[i] = np.float32(np.mean(res_list))
            min_res_out[i] = np.float32(np.min(res_list))
        if rec_list:
            mean_rec_out[i] = np.float32(np.mean(rec_list))
            med_rec_out[i] = np.float32(np.median(rec_list))
            cens_frac_out[i] = np.float32(np.mean(cens_list))

    return (
        n_events_out.reshape(spatial_shape),
        mean_res_out.reshape(spatial_shape),
        min_res_out.reshape(spatial_shape),
        mean_rec_out.reshape(spatial_shape),
        med_rec_out.reshape(spatial_shape),
        cens_frac_out.reshape(spatial_shape),
    )


def compute_drought_gpp_stability(spei3_da: xr.DataArray, gpp_anom_da: xr.DataArray) -> xr.Dataset:
    """Vectorized xarray wrapper for SPEI-3 drought events and GPP resistance/recovery."""
    if spei3_da.chunks is not None:
        spei3_da = spei3_da.chunk({"time": -1})
    if gpp_anom_da.chunks is not None:
        gpp_anom_da = gpp_anom_da.chunk({"time": -1})
    n_ev, mean_res, min_res, mean_rec, med_rec, cens_frac = xr.apply_ufunc(
        _drought_gpp_block,
        spei3_da.astype("float64"),
        gpp_anom_da.astype("float64"),
        input_core_dims=[["time"], ["time"]],
        output_core_dims=[[], [], [], [], [], []],
        dask="parallelized",
        output_dtypes=[np.float32] * 6,
    )
    ds = xr.Dataset(
        {
            "drought_n_events": n_ev,
            "gpp_resistance_mean": mean_res,
            "gpp_resistance_min": min_res,
            "gpp_recovery_mean": mean_rec,
            "gpp_recovery_median": med_rec,
            "gpp_recovery_censored_frac": cens_frac,
        }
    )
    ds["drought_n_events"].attrs = {
        "long_name": "Number of SPEI-3 drought events (>=2 consecutive months SPEI-3 < -1.0)",
        "units": "count",
    }
    ds["gpp_resistance_mean"].attrs = {
        "long_name": "Mean GPP drought resistance (mean of min standardized GPP anomaly per drought)",
        "units": "1 (z-score)",
    }
    ds["gpp_resistance_min"].attrs = {
        "long_name": "Minimum GPP drought resistance across all drought events",
        "units": "1 (z-score)",
    }
    ds["gpp_recovery_mean"].attrs = {
        "long_name": "Mean GPP recovery time after meteorological drought end (capped at 24 months)",
        "units": "months",
    }
    ds["gpp_recovery_median"].attrs = {
        "long_name": "Median GPP recovery time after meteorological drought end (capped at 24 months)",
        "units": "months",
    }
    ds["gpp_recovery_censored_frac"].attrs = {
        "long_name": "Fraction of drought events with right-censored (unrecovered) GPP recovery",
        "units": "1 (fraction 0-1)",
    }
    return ds


# ---------------------------------------------------------------------------
# 4. Quality-Control Logging & Publication Diagnostic Figure
# ---------------------------------------------------------------------------
def log_qc_summary(ds: xr.Dataset, logger: logging.Logger, label: str = "SMM Metrics") -> None:
    """Log mandatory QC summary (PROJECT_SPEC.md Section 5) to outputs/logs/."""
    logger.info("=" * 76)
    logger.info("QC SUMMARY: %s", label)
    logger.info("-" * 76)

    lat_vals = ds["lat"].values
    lon_vals = ds["lon"].values
    logger.info(
        "Spatial Grid | lat: %.3f .. %.3f (n=%d, asc=%s) | lon: %.3f .. %.3f (n=%d, asc=%s)",
        float(lat_vals.min()),
        float(lat_vals.max()),
        len(lat_vals),
        bool(np.all(np.diff(lat_vals) > 0)),
        float(lon_vals.min()),
        float(lon_vals.max()),
        len(lon_vals),
        bool(np.all(np.diff(lon_vals) > 0)),
    )

    for var_name, da in ds.data_vars.items():
        vals = da.values.astype("float64")
        total = vals.size
        finite = vals[np.isfinite(vals)]
        nan_pct = 100.0 * (1.0 - finite.size / total) if total > 0 else 100.0
        units = da.attrs.get("units", "unknown")
        if finite.size == 0:
            logger.warning("Var %-26s | shape=%-10s | ALL NaN (100.00%%)", var_name, str(da.shape))
            continue
        vmin = float(np.min(finite))
        p01, p50, p99 = [float(x) for x in np.percentile(finite, [1, 50, 99])]
        vmax = float(np.max(finite))
        logger.info(
            "Var %-26s | shape=%-10s | units=%-16s | min=%8.3f | p01=%8.3f | p50=%8.3f | p99=%8.3f | max=%8.3f | NaN=%6.2f%%",
            var_name,
            str(da.shape),
            units,
            vmin,
            p01,
            p50,
            p99,
            vmax,
            nan_pct,
        )

    # Secondary robustness check: correlation between lag-1 tau and lag 1-6 exponential tau
    for prefix in ("shallow", "root"):
        t1_name, t6_name = f"{prefix}_tau", f"{prefix}_tau_exp6"
        if t1_name in ds and t6_name in ds:
            a = ds[t1_name].values.ravel()
            b = ds[t6_name].values.ravel()
            m = np.isfinite(a) & np.isfinite(b)
            if m.sum() >= 3:
                r_chk, p_chk = stats.pearsonr(a[m], b[m])
                logger.info(
                    "Robustness Check (%s) | n=%d | corr(tau_lag1, tau_exp6) = %.4f (p = %.2e)",
                    prefix,
                    int(m.sum()),
                    r_chk,
                    p_chk,
                )
    logger.info("=" * 76)


def plot_mvp_diagnostic(ds: xr.Dataset, out_pdf: Path, logger: logging.Logger) -> None:
    """
    Generate publication-standard 2x2 diagnostic figure (PROJECT_SPEC.md Section 6):
      - Font: Times New Roman (with serif fallback if unavailable in container).
      - Palette: Low-saturation Morandi palettes & colorblind-safe diverging colormap.
      - Clean vector .pdf + 600 dpi .png, minimal spines, NO embedded math formulas.
    """
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
            "axes.edgecolor": "#4A4E54",
            "axes.linewidth": 0.8,
            "xtick.color": "#33363A",
            "ytick.color": "#33363A",
            "text.color": "#22252A",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    # Low-saturation Morandi sequential palette (sand -> sage -> muted teal-slate)
    morandi_seq = LinearSegmentedColormap.from_list(
        "morandi_smm",
        ["#EFECE6", "#D4C9B4", "#9BB0A5", "#6B8B8E", "#446273"],
    )
    # Colorblind-safe low-saturation diverging palette (muted terracotta -> cream -> muted slate blue)
    morandi_div = LinearSegmentedColormap.from_list(
        "morandi_div",
        ["#A85D51", "#D49B8B", "#F3EFEA", "#8CA8BE", "#4A6E8A"],
    )

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    out_png = out_pdf.with_suffix(".png")

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.6), dpi=150)
    plt.subplots_adjust(left=0.07, right=0.95, top=0.93, bottom=0.08, wspace=0.28, hspace=0.30)

    lon = ds["lon"].values
    lat = ds["lat"].values

    def _style_map_ax(ax: plt.Axes, title: str) -> None:
        ax.set_title(title, fontsize=11.5, fontweight="bold", loc="left", pad=6)
        ax.set_xlabel("Longitude (deg E)", fontsize=9.5)
        ax.set_ylabel("Latitude (deg N)", fontsize=9.5)
        ax.tick_params(labelsize=8.5, direction="out", length=3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Panel (a): Shallow SMM (own p98 color scale to preserve shallow spatial contrast)
    ax = axes[0, 0]
    s_tau = ds["shallow_tau"].values
    vmax_s = float(np.nanpercentile(s_tau, 98)) if np.isfinite(s_tau).any() else 3.0
    vmax_s = max(vmax_s, 1.0)
    im_a = ax.pcolormesh(lon, lat, s_tau, cmap=morandi_seq, vmin=0.0, vmax=vmax_s, shading="auto")
    _style_map_ax(ax, "(a) Shallow Soil Moisture Memory (0-7 cm)")
    cb_a = fig.colorbar(im_a, ax=ax, fraction=0.046, pad=0.04)
    cb_a.set_label("Memory timescale (months)", fontsize=9)
    cb_a.ax.tick_params(labelsize=8.5)

    # Panel (b): Root-zone SMM (own p98 color scale)
    ax = axes[0, 1]
    r_tau = ds["root_tau"].values
    vmax_r = float(np.nanpercentile(r_tau, 98)) if np.isfinite(r_tau).any() else 15.0
    vmax_r = max(vmax_r, 1.0)
    im_b = ax.pcolormesh(lon, lat, r_tau, cmap=morandi_seq, vmin=0.0, vmax=vmax_r, shading="auto")
    _style_map_ax(ax, "(b) Root-zone Soil Moisture Memory (7-100 cm)")
    cb_b = fig.colorbar(im_b, ax=ax, fraction=0.046, pad=0.04)
    cb_b.set_label("Memory timescale (months)", fontsize=9)
    cb_b.ax.tick_params(labelsize=8.5)

    # Panel (c): Mean GPP Drought Resistance
    ax = axes[1, 0]
    g_res = ds["gpp_resistance_mean"].values
    lim_res = float(np.nanpercentile(np.abs(g_res), 98)) if np.isfinite(g_res).any() else 2.5
    lim_res = max(lim_res, 1.0)
    im_c = ax.pcolormesh(lon, lat, g_res, cmap=morandi_div, vmin=-lim_res, vmax=lim_res, shading="auto")
    _style_map_ax(ax, "(c) Mean GPP Drought Resistance")
    cb_c = fig.colorbar(im_c, ax=ax, fraction=0.046, pad=0.04)
    cb_c.set_label("Minimum GPP anomaly (z-score)", fontsize=9)
    cb_c.ax.tick_params(labelsize=8.5)

    # Panel (d): Root-zone SMM vs Mean GPP Recovery Time
    ax = axes[1, 1]
    x_vals = r_tau.ravel()
    y_vals = ds["gpp_recovery_mean"].values.ravel()
    c_vals = ds["gpp_recovery_censored_frac"].values.ravel()
    valid = np.isfinite(x_vals) & np.isfinite(y_vals)

    if valid.sum() >= 3:
        sc = ax.scatter(
            x_vals[valid],
            y_vals[valid],
            c=c_vals[valid],
            cmap=LinearSegmentedColormap.from_list("morandi_cens", ["#7D9D8C", "#C9B79C", "#B06D61"]),
            vmin=0.0,
            vmax=1.0,
            s=28,
            alpha=0.82,
            edgecolors="#3F474E",
            linewidths=0.35,
        )
        cb_d = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
        cb_d.set_label("Censored event fraction", fontsize=9)
        cb_d.ax.tick_params(labelsize=8.5)

        slope, intercept, r_val, p_val, _ = stats.linregress(x_vals[valid], y_vals[valid])
        x_line = np.linspace(float(np.min(x_vals[valid])), float(np.max(x_vals[valid])), 100)
        ax.plot(x_line, slope * x_line + intercept, color="#446273", linewidth=1.6, linestyle="--")
        p_txt = "p < 0.001" if p_val < 0.001 else f"p = {p_val:.3f}"
        ax.text(
            0.04,
            0.93,
            f"Pearson r = {r_val:.2f} ({p_txt}, n = {int(valid.sum())})",
            transform=ax.transAxes,
            fontsize=9,
            verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#F7F5F0", edgecolor="#C5C2BA", alpha=0.9),
        )
    else:
        ax.text(0.5, 0.5, "Insufficient valid pixels", ha="center", va="center", transform=ax.transAxes)

    ax.set_title("(d) Root-zone Memory vs. GPP Recovery Time", fontsize=11.5, fontweight="bold", loc="left", pad=6)
    ax.set_xlabel("Root-zone soil moisture memory (months)", fontsize=9.5)
    ax.set_ylabel("Mean GPP recovery time (months)", fontsize=9.5)
    ax.tick_params(labelsize=8.5, direction="out", length=3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle=":", linewidth=0.5, color="#C8C6C0", alpha=0.7)

    fig.savefig(out_pdf, format="pdf", bbox_inches="tight")
    fig.savefig(out_png, format="png", dpi=600, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved diagnostic figures: %s and %s (600 dpi)", out_pdf, out_png)


def save_compressed_netcdf(ds: xr.Dataset, out_path: Path, logger: logging.Logger) -> None:
    """Write consolidated compressed NetCDF4 (zlib=True, complevel=4) via /tmp staging."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    staged = CACHE_ROOT / f"staged_{out_path.name}"
    encoding = {v: NC_ENCODING_BASE for v in ds.data_vars}
    ds.to_netcdf(staged, engine="netcdf4", encoding=encoding)
    shutil.move(str(staged), str(out_path))
    size_kb = out_path.stat().st_size / 1024.0
    logger.info("Saved metrics NetCDF4: %s (%.1f KB)", out_path, size_kb)


def run_pipeline(
    input_nc: Path,
    out_nc: Path,
    out_fig: Path,
    log_path: Path,
) -> xr.Dataset:
    """Run full Phase 1 SMM & GPP drought stability calculation pipeline."""
    configure_runtime_cache()
    logger = setup_logger(log_path)

    logger.info("Opening aligned input dataset: %s", input_nc)
    ds_in = xr.open_dataset(input_nc, chunks={"lat": 40, "lon": 40}, engine="netcdf4")

    # Ensure root-zone soil moisture exists
    if "swvl_root" not in ds_in:
        if "swvl2" in ds_in and "swvl3" in ds_in:
            ds_in["swvl_root"] = ((21.0 * ds_in["swvl2"] + 72.0 * ds_in["swvl3"]) / 93.0).astype("float32")
            logger.info("Computed swvl_root as depth-weighted average of swvl2 (21 cm) & swvl3 (72 cm).")
        else:
            raise KeyError("Input dataset must contain 'swvl_root' or both 'swvl2' and 'swvl3'.")

    for req in ("swvl1", "swvl_root", "gpp", "spei3"):
        if req not in ds_in:
            raise KeyError(f"Required variable '{req}' missing from {input_nc}")

    # Clip to common valid time window if recorded or auto-detected
    times = pd.to_datetime(ds_in["time"].values)
    core_vars = ["swvl1", "swvl_root", "gpp", "spei3"]
    valid_starts, valid_ends = [], []
    for v in core_vars:
        arr = ds_in[v].values
        has_valid = np.isfinite(arr).any(axis=(1, 2))
        if has_valid.any():
            valid_starts.append(times[has_valid][0])
            valid_ends.append(times[has_valid][-1])
    if valid_starts and valid_ends:
        c_start, c_end = max(valid_starts), min(valid_ends)
        logger.info(
            "Using common valid time window: %s .. %s",
            c_start.strftime("%Y-%m"),
            c_end.strftime("%Y-%m"),
        )
        ds_in = ds_in.sel(time=slice(c_start, c_end))

    logger.info("Step 1/3: Extracting detrended monthly z-score anomalies...")
    anom_shallow = extract_monthly_zscore_anomaly(ds_in["swvl1"])
    anom_root = extract_monthly_zscore_anomaly(ds_in["swvl_root"])
    anom_gpp = extract_monthly_zscore_anomaly(ds_in["gpp"])

    logger.info("Step 2/3: Computing shallow & root-zone Soil Moisture Memory (tau)...")
    ds_smm_shallow = compute_smm_metrics(anom_shallow, prefix="shallow")
    ds_smm_root = compute_smm_metrics(anom_root, prefix="root")
    parts = [ds_smm_shallow, ds_smm_root]

    if "swvl4" in ds_in:
        logger.info("Computing optional swvl4 (100-289 cm) sensitivity SMM...")
        anom_swvl4 = extract_monthly_zscore_anomaly(ds_in["swvl4"])
        parts.append(compute_smm_metrics(anom_swvl4, prefix="deep4"))

    logger.info("Step 3/3: Detecting SPEI-3 drought events & GPP resistance/recovery...")
    ds_drought = compute_drought_gpp_stability(ds_in["spei3"], anom_gpp)
    parts.append(ds_drought)

    ds_out = xr.merge(parts).compute()
    ds_out.attrs = {
        "title": "Loess Plateau MVP Soil Moisture Memory & GPP Drought Stability Metrics",
        "source_input": str(input_nc.name),
        "time_window": f"{pd.to_datetime(ds_in['time'].values[0]).strftime('%Y-%m')}..{pd.to_datetime(ds_in['time'].values[-1]).strftime('%Y-%m')}",
        "created_utc": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
    }

    log_qc_summary(ds_out, logger, label="Loess Plateau MVP SMM & GPP Stability Metrics")
    save_compressed_netcdf(ds_out, out_nc, logger)
    plot_mvp_diagnostic(ds_out, out_fig, logger)

    ds_in.close()
    return ds_out


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 1 Loess Plateau MVP: Calculate SMM (tau), SPEI-3 drought events & GPP stability."
    )
    parser.add_argument(
        "--input-nc",
        type=Path,
        default=PROCESSED_DIR / "loess_mvp_aligned_0p1.nc",
        help="Input aligned 0.1 deg NetCDF4 dataset",
    )
    parser.add_argument(
        "--out-nc",
        type=Path,
        default=PROCESSED_DIR / "loess_mvp_smm_metrics.nc",
        help="Output metrics NetCDF4 path",
    )
    parser.add_argument(
        "--out-fig",
        type=Path,
        default=FIG_DIR / "mvp_smm_diag.pdf",
        help="Output diagnostic figure (.pdf; 600 dpi .png saved alongside)",
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        default=LOG_DIR / "calc_smm_mvp_qc.log",
        help="Output QC log path",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    run_pipeline(
        input_nc=args.input_nc,
        out_nc=args.out_nc,
        out_fig=args.out_fig,
        log_path=args.log_file,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
