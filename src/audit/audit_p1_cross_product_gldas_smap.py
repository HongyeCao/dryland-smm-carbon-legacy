#!/usr/bin/env python3
"""
Module 1 (P1 Cross-Product): Independent Satellite / Land-Assimilation Root-Zone Soil Moisture
Validation using GLDAS-2.1 Noah (2000-03..2024-12) and SMAP L4 (2015-04..2024-12).

Strict isolation:
  - Reads only from GEE (cached under /tmp/smm_nc_cache/p1_gee_cache/), data/processed/,
    data/raw/soilgrids/, and data/raw/modis_nirv/.
  - Writes all outputs strictly to outputs/audit_p1/:
      * p1_gldas_smap_vs_gleam_corr.csv
      * p1_gldas_smap_regressions.csv
      * p1_gldas_smap.log

Grid Alignment:
  - Exact 0.25 deg x 0.25 deg WGS84 grid (540 x 1440, lat -59.875..74.875 ascending,
    lon -179.875..179.875 ascending) matching global_phase2_aligned_0p25.nc.
  - Evaluated strictly within UNEP Pure Natural Drylands (n=36,113) & permafrost-masked subset.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import gc
import io
import logging
import resource
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import ee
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
NIRV_TIF = PROJECT_ROOT / "data" / "raw" / "modis_nirv" / "modis_nirv_2000_2024_0p25.tif"
OUT_DIR = PROJECT_ROOT / "outputs" / "audit_p1"
CACHE_DIR = Path("/tmp/smm_nc_cache/p1_gee_cache")

MIN_ANNUAL_GPP = 150.0
AI_DRYLAND_THRESH = 0.65
CROP_NATURAL_MAX = 20.0
GS_REL_PEAK_THRESH = 0.20
GS_ABS_GPP_THRESH = 10.0

DROUGHT_SPEI_THRESH = -1.0
DROUGHT_MIN_MONTHS = 2
DROUGHT_END_SPEI_THRESH = -0.5
STRESS_THRESH = -0.5
RECOVERY_THRESH = 0.0
MAX_GS_RECOVERY = 24
SEVERE_MIN_DURATION = 4
SEVERE_PEAK_SPEI = -1.5
MIN_VALID_MONTHS = 36
SMM_P_ALPHA = 0.05

BASE_COVS = ["mean_vpd", "mean_annual_tp", "aridity_index_oudin", "sev_dur_mean", "sev_peak_spei_mean"]
SOIL_COVS = BASE_COVS + ["clay_pct", "sand_pct"]

PFT_LABELS = {1: "Forest", 2: "Shrubland", 3: "Savanna", 4: "Grassland"}
ARIDITY_ZONES = [("Arid", 0.0, 0.20), ("Semi-arid", 0.20, 0.50), ("Dry sub-humid", 0.50, 0.65)]
REGIONS: List[Tuple[str, float, float, float, float]] = [
    ("Western North America", 20.0, 55.0, -128.0, -95.0),
    ("South America Drylands", -55.0, -5.0, -82.0, -34.0),
    ("Sahel & North Africa", 5.0, 37.0, -18.0, 52.0),
    ("Southern Africa", -35.0, -10.0, 10.0, 42.0),
    ("Central & East Asia / Loess Plateau", 28.0, 55.0, 45.0, 128.0),
    ("Australia", -40.0, -10.0, 112.0, 155.0),
]

GEE_GRID_0P25 = {
    "dimensions": {"width": 1440, "height": 540},
    "affineTransform": {
        "scaleX": 0.25, "shearX": 0.0, "translateX": -180.0,
        "shearY": 0.0, "scaleY": -0.25, "translateY": 75.0,
    },
    "crsCode": "EPSG:4326",
}


def setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("audit_p1_cross_product_gldas_smap")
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


def extract_zscore_2d(arr_nt: np.ndarray, months_1d: np.ndarray, min_valid: int = MIN_VALID_MONTHS) -> np.ndarray:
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
    for idx in np.where((nv >= min_valid) & (~fm))[0]:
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


def compute_tau_ar1(anom_nt: np.ndarray, min_pairs: int = MIN_VALID_MONTHS - 1) -> Tuple[np.ndarray, np.ndarray]:
    """Compute lag-1 autocorrelation r1 and tau = -1/ln(r1) where 0 < r1 < 1 & p < 0.05."""
    x = anom_nt.astype(np.float64, copy=False)
    x0, x1 = x[:, :-1], x[:, 1:]
    vp = np.isfinite(x0) & np.isfinite(x1)
    npairs = vp.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        a = np.where(vp, x0, 0.0)
        b = np.where(vp, x1, 0.0)
        ma = np.where(npairs > 0, a.sum(axis=1) / npairs, np.nan)
        mb = np.where(npairs > 0, b.sum(axis=1) / npairs, np.nan)
        da = np.where(vp, x0 - ma[:, None], 0.0)
        db = np.where(vp, x1 - mb[:, None], 0.0)
        num = (da * db).sum(axis=1)
        den = np.sqrt((da * da).sum(axis=1) * (db * db).sum(axis=1))
        r1 = np.where((npairs >= min_pairs) & (den > 1e-12), num / den, np.nan)
        r1 = np.clip(r1, -0.9999, 0.9999)
        dof = np.maximum(npairs - 2, 1)
        t_st = r1 * np.sqrt(dof / np.maximum(1.0 - r1 * r1, 1e-15))
        p1 = np.where(np.isfinite(r1), 2.0 * stats.t.sf(np.abs(t_st), df=dof), np.nan)
        ok = np.isfinite(r1) & (r1 > 0.0) & (r1 < 1.0) & np.isfinite(p1) & (p1 < SMM_P_ALPHA)
        tau = np.where(ok, -1.0 / np.log(np.where(ok, r1, 0.5)), np.nan)
    return r1.astype(np.float32), tau.astype(np.float32)


def _fetch_gldas_chunk(ym_list: List[Tuple[int, int]]) -> Tuple[List[Tuple[int, int]], np.ndarray, np.ndarray]:
    """Fetch a chunk of months (<= 3) of GLDAS-2.1 sm_0_100cm and RootMoist_inst via computePixels."""
    ic = ee.ImageCollection("NASA/GLDAS/V021/NOAH/G025/T3H")
    imgs = []
    bnames_sm, bnames_rm = [], []
    for y, m in ym_list:
        t0 = ee.Date.fromYMD(y, m, 1)
        t1 = t0.advance(1, "month")
        sub = ic.filterDate(t0, t1).select(
            ["SoilMoi0_10cm_inst", "SoilMoi10_40cm_inst", "SoilMoi40_100cm_inst", "RootMoist_inst"]
        ).mean()
        sm100 = sub.select("SoilMoi0_10cm_inst").add(sub.select("SoilMoi10_40cm_inst")).add(sub.select("SoilMoi40_100cm_inst"))
        rm = sub.select("RootMoist_inst")
        bs = f"sm_{y}_{m:02d}"
        br = f"rm_{y}_{m:02d}"
        bnames_sm.append(bs)
        bnames_rm.append(br)
        imgs.append(sm100.rename(bs).addBands(rm.rename(br)).toFloat())

    stacked = ee.Image.cat(imgs)
    raw_bytes = ee.data.computePixels({
        "expression": stacked,
        "fileFormat": "NPY",
        "grid": GEE_GRID_0P25,
    })
    arr_struct = np.load(io.BytesIO(raw_bytes))
    n_c = len(ym_list)
    sm_out = np.empty((n_c, 540, 1440), dtype=np.float32)
    rm_out = np.empty((n_c, 540, 1440), dtype=np.float32)
    for j, (bs, br) in enumerate(zip(bnames_sm, bnames_rm)):
        # Flip vertically to strictly ascending lat (-59.875..74.875)
        s_img = arr_struct[bs][::-1, :].astype(np.float32)
        r_img = arr_struct[br][::-1, :].astype(np.float32)
        s_img[s_img <= 0.0] = np.nan
        r_img[r_img <= 0.0] = np.nan
        sm_out[j] = s_img
        rm_out[j] = r_img
    return ym_list, sm_out, rm_out


def fetch_or_load_gldas(logger: logging.Logger, max_workers: int = 10) -> Tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_sm = CACHE_DIR / "gldas21_sm0_100cm_2000_03_2024_12.npy"
    cache_rm = CACHE_DIR / "gldas21_rootmoist_2000_03_2024_12.npy"
    times = pd.date_range("2000-03-01", "2024-12-01", freq="MS")

    if cache_sm.exists() and cache_rm.exists():
        logger.info("Loaded cached GLDAS-2.1 arrays from %s", CACHE_DIR)
        return np.load(cache_sm), np.load(cache_rm), times

    ym_all = [(t.year, t.month) for t in times]
    chunks = [ym_all[i : i + 3] for i in range(0, len(ym_all), 3)]
    logger.info("Fetching GLDAS-2.1 (298 months, %d chunks) via GEE computePixels ...", len(chunks))

    sm_full = np.full((len(ym_all), 540, 1440), np.nan, dtype=np.float32)
    rm_full = np.full((len(ym_all), 540, 1440), np.nan, dtype=np.float32)
    ym_to_idx = {ym: idx for idx, ym in enumerate(ym_all)}

    done_cnt = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_fetch_gldas_chunk, ch): ch for ch in chunks}
        for fut in as_completed(futs):
            ch, sm_c, rm_c = fut.result()
            for j, ym in enumerate(ch):
                idx = ym_to_idx[ym]
                sm_full[idx] = sm_c[j]
                rm_full[idx] = rm_c[j]
            done_cnt += 1
            if done_cnt % 10 == 0 or done_cnt == len(chunks):
                logger.info("  GLDAS-2.1 fetched %d/%d chunks", done_cnt, len(chunks))

    np.save(cache_sm, sm_full)
    np.save(cache_rm, rm_full)
    logger.info("Cached GLDAS-2.1 arrays to %s", CACHE_DIR)
    return sm_full, rm_full, times


def _fetch_smap_chunk(col_id: str, ym_list: List[Tuple[int, int]]) -> Tuple[List[Tuple[int, int]], np.ndarray]:
    ic = ee.ImageCollection(col_id)
    imgs = []
    bnames = []
    for y, m in ym_list:
        t0 = ee.Date.fromYMD(y, m, 1)
        t1 = t0.advance(1, "month")
        sub = ic.filterDate(t0, t1).select("sm_rootzone").mean()
        bn = f"smap_{y}_{m:02d}"
        bnames.append(bn)
        imgs.append(sub.rename(bn).toFloat())

    stacked = ee.Image.cat(imgs)
    raw_bytes = ee.data.computePixels({
        "expression": stacked,
        "fileFormat": "NPY",
        "grid": GEE_GRID_0P25,
    })
    arr_struct = np.load(io.BytesIO(raw_bytes))
    out = np.empty((len(ym_list), 540, 1440), dtype=np.float32)
    for j, bn in enumerate(bnames):
        img = arr_struct[bn][::-1, :].astype(np.float32)
        img[(img <= 0.0) | (img > 1.0)] = np.nan
        out[j] = img
    return ym_list, out


def fetch_or_load_smap(logger: logging.Logger, max_workers: int = 6) -> Tuple[np.ndarray, pd.DatetimeIndex, str]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_smap = CACHE_DIR / "smap_l4_smrz_2015_04_2024_12.npy"
    times = pd.date_range("2015-04-01", "2024-12-01", freq="MS")

    # Determine available SMAP L4 collection (v008 preferred, fallback v007)
    col_id = "NASA/SMAP/SPL4SMGP/008"
    try:
        cnt = ee.ImageCollection(col_id).filterDate("2015-04-01", "2015-05-01").size().getInfo()
        if cnt == 0:
            col_id = "NASA/SMAP/SPL4SMGP/007"
    except Exception:
        col_id = "NASA/SMAP/SPL4SMGP/007"
    logger.info("Using SMAP L4 GEE collection: %s", col_id)

    if cache_smap.exists():
        logger.info("Loaded cached SMAP L4 array from %s", cache_smap)
        return np.load(cache_smap), times, col_id

    ym_all = [(t.year, t.month) for t in times]
    chunks = [ym_all[i : i + 6] for i in range(0, len(ym_all), 6)]
    logger.info("Fetching SMAP L4 (117 months, %d chunks) via GEE computePixels ...", len(chunks))

    smap_full = np.full((len(ym_all), 540, 1440), np.nan, dtype=np.float32)
    ym_to_idx = {ym: idx for idx, ym in enumerate(ym_all)}

    done_cnt = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_fetch_smap_chunk, col_id, ch): ch for ch in chunks}
        for fut in as_completed(futs):
            ch, arr_c = fut.result()
            for j, ym in enumerate(ch):
                smap_full[ym_to_idx[ym]] = arr_c[j]
            done_cnt += 1
            if done_cnt % 5 == 0 or done_cnt == len(chunks):
                logger.info("  SMAP L4 fetched %d/%d chunks", done_cnt, len(chunks))

    np.save(cache_smap, smap_full)
    logger.info("Cached SMAP L4 array to %s", cache_smap)
    return smap_full, times, col_id


def corr_stats(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    m = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
    n = int(m.sum())
    if n < 20:
        return {"n": n, "gleam_med": np.nan, "other_med": np.nan, "bias_med": np.nan,
                "spearman_rho": np.nan, "spearman_p": np.nan, "pearson_r": np.nan, "log10_r": np.nan}
    av, bv = a[m], b[m]
    rs, ps = stats.spearmanr(av, bv)
    rp, _ = stats.pearsonr(av, bv)
    rlog, _ = stats.pearsonr(np.log10(av), np.log10(bv))
    return {
        "n": n,
        "gleam_med": float(np.median(av)),
        "other_med": float(np.median(bv)),
        "bias_med": float(np.median(bv - av)),
        "spearman_rho": float(rs),
        "spearman_p": float(ps),
        "pearson_r": float(rp),
        "log10_r": float(rlog),
    }


def fit_cluster_reg(df: pd.DataFrame, tau_col: str, y_col: str, cov_cols: List[str], tau_max: float = 24.0) -> Dict[str, float]:
    s = df.dropna(subset=[tau_col, y_col] + cov_cols).copy()
    s = s[(s[tau_col] > 0) & (s[tau_col] <= tau_max)]
    if len(s) < 100:
        return {"n": int(len(s)), "n_cl5": 0, "coef": np.nan, "se_cl5": np.nan, "p_cl2": np.nan, "p_cl5": np.nan, "r2": np.nan}
    tau_c = s[tau_col].values - s[tau_col].mean()
    cm = s[cov_cols].values
    cz = (cm - cm.mean(axis=0, keepdims=True)) / np.maximum(cm.std(axis=0, ddof=1, keepdims=True), 1e-9)
    X = np.column_stack([np.ones(len(s)), tau_c, cz])
    y = s[y_col].values.astype(np.float64)
    cl2 = make_cluster_ids(s["lat"].values, s["lon"].values, 2.0)
    cl5 = make_cluster_ids(s["lat"].values, s["lon"].values, 5.0)
    mod = sm.OLS(y, X)
    r2 = mod.fit(cov_type="cluster", cov_kwds={"groups": cl2})
    r5 = mod.fit(cov_type="cluster", cov_kwds={"groups": cl5})
    return {
        "n": int(len(s)), "n_cl5": int(len(np.unique(cl5))),
        "coef": float(r5.params[1]), "se_cl5": float(r5.bse[1]),
        "p_cl2": float(r2.pvalues[1]), "p_cl5": float(r5.pvalues[1]), "r2": float(r5.rsquared),
    }


def compute_window_drought_metrics(
    dry_nat_2d: np.ndarray, start_date: str, use_nirv: bool, logger: logging.Logger
) -> Dict[str, np.ndarray]:
    """Compute severe drought stability metrics on [start_date..2024-12] for GOSIF GPP or MODIS NIRv."""
    n_lat, n_lon = dry_nat_2d.shape
    keys = ("res_mean", "rec_mean", "rec_p90", "ext6_frac", "dur_mean", "peak_spei_mean")
    out = {k: np.full((n_lat, n_lon), np.nan, dtype=np.float32) for k in keys}

    with nc4.Dataset(ALIGNED_NC, mode="r") as dsa:
        time_raw = nc4.num2date(
            dsa.variables["time"][:],
            units=dsa.variables["time"].units,
            calendar=getattr(dsa.variables["time"], "calendar", "standard"),
        )
        times_full = pd.to_datetime([t.strftime("%Y-%m-%d") for t in time_raw])
        months_full = times_full.month.values
        t0_common = int(np.where(times_full >= pd.Timestamp("2000-03-01"))[0][0])
        t0_win = int(np.where(times_full >= pd.Timestamp(start_date))[0][0])
        rel_win = t0_win - t0_common
        months_c = months_full[t0_common:]
        months_w = months_full[t0_win:]
        mo0_w = months_w - 1
        n_tw = len(months_w)

        nirv_src = rasterio.open(NIRV_TIF) if use_nirv else None
        flip_nirv = (nirv_src.transform.e < 0) if nirv_src is not None else False

        try:
            for r0 in range(0, n_lat, 30):
                r1 = min(r0 + 30, n_lat)
                st_mask = dry_nat_2d[r0:r1, :]
                if not st_mask.any():
                    continue
                svr, svc = np.where(st_mask)
                gr = svr + r0

                gpp_s = _read_slice_f32(dsa.variables["gpp"], (slice(None), slice(r0, r1), slice(None)))
                gpp_v = gpp_s[:, svr, svc]
                del gpp_s
                clim_gpp = np.full((12, len(svr)), np.nan, dtype=np.float64)
                with np.errstate(invalid="ignore"):
                    for mo in range(1, 13):
                        clim_gpp[mo - 1] = np.nanmean(gpp_v[months_full == mo], axis=0)
                    gpp_pk = np.nanmax(clim_gpp, axis=0)
                gs_12n = np.isfinite(clim_gpp) & (clim_gpp >= GS_REL_PEAK_THRESH * gpp_pk[None, :]) & (clim_gpp >= GS_ABS_GPP_THRESH)

                if use_nirv and nirv_src is not None:
                    del gpp_v
                    src_r0 = (n_lat - r1) if flip_nirv else r0
                    win = rasterio.windows.Window(0, src_r0, n_lon, r1 - r0)
                    ns = nirv_src.read(window=win).astype(np.float32)
                    if flip_nirv:
                        ns = ns[:, ::-1, :]
                    veg_nt = ns[:, svr, svc].T
                    del ns
                    veg_nt[(veg_nt < 0.0) | (~np.isfinite(veg_nt))] = np.nan
                    veg_z = extract_zscore_2d(veg_nt, months_c)[:, rel_win:]
                    del veg_nt
                else:
                    veg_z = extract_zscore_2d(gpp_v[t0_common:].T, months_c)[:, rel_win:]
                    del gpp_v

                spei_s = _read_slice_f32(dsa.variables["spei3"], (slice(t0_win, None), slice(r0, r1), slice(None)))
                spei_nt = spei_s[:, svr, svc].T
                del spei_s

                for i in range(len(svr)):
                    s = spei_nt[i]
                    vz = veg_z[i]
                    if (np.isfinite(s).sum() < MIN_VALID_MONTHS) or (np.isfinite(vz).sum() < MIN_VALID_MONTHS):
                        continue
                    gs_mo = gs_12n[:, i]
                    if not gs_mo.any():
                        continue
                    is_gs = gs_mo[mo0_w]
                    in_dr = np.isfinite(s) & (s < DROUGHT_SPEI_THRESH)

                    res_l, rec_l, dur_l, pk_l = [], [], [], []
                    t = 0
                    while t < n_tw:
                        if in_dr[t]:
                            t_start = t
                            while t < n_tw and in_dr[t]:
                                t += 1
                            t_end = t - 1
                            dur = t_end - t_start + 1
                            if dur < DROUGHT_MIN_MONTHS:
                                continue
                            sw = s[t_start : t_end + 1]
                            vw = vz[t_start : t_end + 1]
                            if not np.isfinite(vw).any():
                                continue
                            pk_rel = int(np.nanargmin(sw))
                            if not is_gs[t_start + pk_rel]:
                                continue
                            min_v = float(np.nanmin(vw))
                            if min_v >= STRESS_THRESH:
                                continue
                            pk_sp = float(sw[pk_rel])
                            if not ((dur >= SEVERE_MIN_DURATION) or (pk_sp < SEVERE_PEAK_SPEI)):
                                continue

                            met_end = -1
                            for k in range(t_end + 1, n_tw):
                                if np.isfinite(s[k]) and (s[k] >= DROUGHT_END_SPEI_THRESH):
                                    met_end = k
                                    break
                            if met_end < 0:
                                t_tot = float(MAX_GS_RECOVERY)
                            else:
                                gc_n = 0
                                found = False
                                for k in range(met_end, n_tw):
                                    if not is_gs[k]:
                                        continue
                                    if np.isfinite(vz[k]) and (vz[k] >= RECOVERY_THRESH):
                                        t_tot = float(gc_n)
                                        found = True
                                        break
                                    gc_n += 1
                                    if gc_n >= MAX_GS_RECOVERY:
                                        t_tot = float(MAX_GS_RECOVERY)
                                        found = True
                                        break
                                if not found:
                                    t_tot = float(min(gc_n, MAX_GS_RECOVERY))
                            res_l.append(min_v)
                            rec_l.append(t_tot)
                            dur_l.append(float(dur))
                            pk_l.append(pk_sp)
                        else:
                            t += 1

                    if res_l:
                        rg, cg = int(gr[i]), int(svc[i])
                        ra = np.asarray(rec_l, dtype=np.float64)
                        out["res_mean"][rg, cg] = np.float32(np.mean(res_l))
                        out["rec_mean"][rg, cg] = np.float32(np.mean(ra))
                        out["rec_p90"][rg, cg] = np.float32(np.percentile(ra, 90))
                        out["ext6_frac"][rg, cg] = np.float32(np.mean(ra >= 6.0))
                        out["dur_mean"][rg, cg] = np.float32(np.mean(dur_l))
                        out["peak_spei_mean"][rg, cg] = np.float32(np.mean(pk_l))
                del veg_z, spei_nt
                gc.collect()
        finally:
            if nirv_src is not None:
                nirv_src.close()

    return {k: v.astype(np.float64) for k, v in out.items()}


def main() -> int:
    parser = argparse.ArgumentParser(description="Module 1: GLDAS-2.1 & SMAP L4 Cross-Product Validation")
    parser.add_argument("--gee-project", required=True, help="Registered Google Cloud Project ID for Earth Engine")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(OUT_DIR / "p1_gldas_smap.log")
    logger.info("=" * 100)
    logger.info("MODULE 1 (P1 CROSS-PRODUCT): GLDAS-2.1 & SMAP L4 VALIDATION IN UNEP NATURAL DRYLANDS")
    logger.info("=" * 100)

    ee.Initialize(project=args.gee_project, opt_url="https://earthengine-highvolume.googleapis.com")
    logger.info("GEE initialized with project=%s (high-volume endpoint)", args.gee_project)

    # Load SoilGrids & static dryland context
    with rasterio.open(SOIL_TIF) as src:
        clay_2d = src.read(1).astype(np.float32)
        sand_2d = src.read(2).astype(np.float32)
        if src.transform.e < 0:
            clay_2d, sand_2d = clay_2d[::-1, :].copy(), sand_2d[::-1, :].copy()
    clay_2d[(clay_2d < 0) | (clay_2d > 100)] = np.nan
    sand_2d[(sand_2d < 0) | (sand_2d > 100)] = np.nan

    # Compute mean_annual_t2m
    with nc4.Dataset(ALIGNED_NC, mode="r") as dsa:
        t2m_mean_2d = np.full((540, 1440), np.nan, dtype=np.float32)
        for r0 in range(0, 540, 30):
            r1 = min(r0 + 30, 540)
            arr = _read_slice_f32(dsa.variables["t2m"], (slice(None), slice(r0, r1), slice(None)))
            with np.errstate(invalid="ignore"):
                t2m_mean_2d[r0:r1, :] = np.nanmean(arr, axis=0).astype(np.float32)
            del arr

    with nc4.Dataset(METRICS_NC, mode="r") as dsm:
        lats = np.asarray(dsm.variables["lat"][:], dtype=np.float64)
        lons = np.asarray(dsm.variables["lon"][:], dtype=np.float64)
        mean_gpp = _read_2d(dsm, "mean_annual_gpp")
        ai_oud = _read_2d(dsm, "aridity_index_oudin")
        crop_pct = _read_2d(dsm, "crop_pct")
        gleam_tau_2d = _read_2d(dsm, "gleam_root_tau")

        dry_nat_2d = (
            np.isfinite(mean_gpp) & (mean_gpp >= MIN_ANNUAL_GPP)
            & np.isfinite(ai_oud) & (ai_oud < AI_DRYLAND_THRESH)
            & np.isfinite(crop_pct) & (crop_pct <= CROP_NATURAL_MAX)
        )
        vr, vc = np.where(dry_nat_2d)

        ctx_cols = [
            "gleam_root_tau", "root_tau", "sev_res_mean", "sev_rec_mean", "sev_rec_p90",
            "sev_ext6_frac", "sev_dur_mean", "sev_peak_spei_mean",
            "aridity_index_oudin", "mean_vpd", "mean_annual_tp", "pft_group",
        ]
        d = {
            "lat": lats[vr], "lon": lons[vc],
            "mean_annual_t2m": t2m_mean_2d[vr, vc].astype(np.float64),
            "clay_pct": clay_2d[vr, vc].astype(np.float64),
            "sand_pct": sand_2d[vr, vc].astype(np.float64),
        }
        for c in ctx_cols:
            d[c] = _read_2d(dsm, c)[vr, vc]

    # Fetch GLDAS-2.1 (2000-03..2024-12) and compute tau_root & tau_rootmoist
    gldas_sm, gldas_rm, t_gldas = fetch_or_load_gldas(logger)
    gldas_sm_nt = gldas_sm[:, vr, vc].T
    gldas_rm_nt = gldas_rm[:, vr, vc].T
    del gldas_sm, gldas_rm
    gc.collect()

    _, d["gldas_sm100_tau"] = compute_tau_ar1(extract_zscore_2d(gldas_sm_nt, t_gldas.month.values))
    _, d["gldas_rm_tau"] = compute_tau_ar1(extract_zscore_2d(gldas_rm_nt, t_gldas.month.values))
    del gldas_sm_nt, gldas_rm_nt
    gc.collect()

    # Fetch SMAP L4 (2015-04..2024-12) & compute SMAP tau + GLEAM 2015-2024 overlap tau
    smap_arr, t_smap, smap_col = fetch_or_load_smap(logger)
    smap_nt = smap_arr[:, vr, vc].T
    del smap_arr
    _, d["smap_tau_1524"] = compute_tau_ar1(extract_zscore_2d(smap_nt, t_smap.month.values))
    del smap_nt

    with nc4.Dataset(ALIGNED_NC, mode="r") as dsa:
        time_raw = nc4.num2date(dsa.variables["time"][:], units=dsa.variables["time"].units,
                                calendar=getattr(dsa.variables["time"], "calendar", "standard"))
        times_full = pd.to_datetime([t.strftime("%Y-%m-%d") for t in time_raw])
        t0_15 = int(np.where(times_full >= pd.Timestamp("2015-04-01"))[0][0])
        gleam_1524_nt = np.full((len(vr), len(times_full) - t0_15), np.nan, dtype=np.float32)
        for r0 in range(0, 540, 30):
            r1 = min(r0 + 30, 540)
            in_strip = (vr >= r0) & (vr < r1)
            if not in_strip.any():
                continue
            idx_s = np.where(in_strip)[0]
            arr = _read_slice_f32(dsa.variables["gleam_smrz"], (slice(t0_15, None), slice(r0, r1), slice(None)))
            gleam_1524_nt[idx_s] = arr[:, vr[idx_s] - r0, vc[idx_s]].T
            del arr
    _, d["gleam_tau_1524"] = compute_tau_ar1(extract_zscore_2d(gleam_1524_nt, times_full[t0_15:].month.values))
    del gleam_1524_nt
    gc.collect()

    # Compute MODIS NIRv 2000-2024 and GOSIF + NIRv 2015-2024 drought metrics
    logger.info("Computing MODIS NIRv (2000-2024) and GOSIF/NIRv (2015-2024) drought stability metrics ...")
    nirv_0024 = compute_window_drought_metrics(dry_nat_2d, "2000-03-01", use_nirv=True, logger=logger)
    gpp_1524 = compute_window_drought_metrics(dry_nat_2d, "2015-04-01", use_nirv=False, logger=logger)
    nirv_1524 = compute_window_drought_metrics(dry_nat_2d, "2015-04-01", use_nirv=True, logger=logger)

    for k, arr in nirv_0024.items():
        d[f"nirv0024_{k}"] = arr[vr, vc]
    for k, arr in gpp_1524.items():
        d[f"gpp1524_{k}"] = arr[vr, vc]
    for k, arr in nirv_1524.items():
        d[f"nirv1524_{k}"] = arr[vr, vc]

    df = pd.DataFrame(d)
    df["pft_int"] = np.where(np.isfinite(df["pft_group"]), np.rint(df["pft_group"]), -1).astype(int)
    df["pft_name"] = df["pft_int"].map(PFT_LABELS).fillna("Other")
    df["aridity_zone"] = [next((nm for nm, lo, hi in ARIDITY_ZONES if lo <= v < hi), "Other") for v in df["aridity_index_oudin"].values]

    # Exact target domain n=36,113
    m_base = df["gleam_root_tau"].notna() & (df["gleam_root_tau"] > 0) & (df["gleam_root_tau"] <= 36.0) & df["sev_res_mean"].notna() & df["sev_rec_p90"].notna()
    df_base = df[m_base].copy()
    df_nf = df_base[df_base["mean_annual_t2m"] > 273.15].copy()
    logger.info("Target UNEP Natural Drylands: n_base=%d | NoFreeze (T2m>273.15K)=%d", len(df_base), len(df_nf))

    # =========================================================================
    # 1. Stratified Cross-Product Correlations (GLDAS-2.1 & SMAP L4 vs GLEAM)
    # =========================================================================
    corr_rows: List[Dict[str, object]] = []
    pair_specs = [
        ("GLDAS21_SM0_100cm_vs_GLEAM", "gleam_root_tau", "gldas_sm100_tau", 24.0),
        ("GLDAS21_RootMoist_vs_GLEAM", "gleam_root_tau", "gldas_rm_tau", 24.0),
        ("SMAP_L4_1524_vs_GLEAM_1524", "gleam_tau_1524", "smap_tau_1524", 24.0),
        ("SMAP_L4_1524_vs_GLEAM_Full", "gleam_root_tau", "smap_tau_1524", 24.0),
    ]

    for dom_lbl, sub_d in (("All_NatDry_n36113", df_base), ("NoFreeze_T273K", df_nf)):
        for plbl, ca, cb, cap in pair_specs:
            s = sub_d[(sub_d[ca] <= cap) & (sub_d[cb] <= cap)]
            st = corr_stats(s[ca].values, s[cb].values)
            corr_rows.append({"stratum_type": "Domain", "stratum": dom_lbl, "pair": plbl, **st})
            logger.info("  %-20s | %-28s | n=%5d | med: %.2f vs %.2f | rho=%+.4f | r=%+.4f | log10_r=%+.4f",
                        dom_lbl, plbl, st["n"], st["gleam_med"], st["other_med"], st["spearman_rho"], st["pearson_r"], st["log10_r"])

    for grp_t, col_s, vals in (
        ("Aridity_Zone", "aridity_zone", ["Arid", "Semi-arid", "Dry sub-humid"]),
        ("PFT", "pft_name", ["Forest", "Shrubland", "Savanna", "Grassland"]),
    ):
        for v in vals:
            sub_d = df_nf[df_nf[col_s] == v]
            for plbl, ca, cb, cap in pair_specs[:3]:
                s = sub_d[(sub_d[ca] <= cap) & (sub_d[cb] <= cap)]
                st = corr_stats(s[ca].values, s[cb].values)
                corr_rows.append({"stratum_type": grp_t, "stratum": v, "pair": plbl, **st})

    for reg_name, lat0, lat1, lon0, lon1 in REGIONS:
        sub_d = df_nf[(df_nf["lat"] >= lat0) & (df_nf["lat"] <= lat1) & (df_nf["lon"] >= lon0) & (df_nf["lon"] <= lon1)]
        for plbl, ca, cb, cap in pair_specs[:3]:
            s = sub_d[(sub_d[ca] <= cap) & (sub_d[cb] <= cap)]
            st = corr_stats(s[ca].values, s[cb].values)
            corr_rows.append({"stratum_type": "Continent", "stratum": reg_name, "pair": plbl, **st})

    pd.DataFrame(corr_rows).to_csv(OUT_DIR / "p1_gldas_smap_vs_gleam_corr.csv", index=False)

    # =========================================================================
    # 2. Independent Double-Edged Regressions (5x5 deg Spatial Cluster SEs)
    # =========================================================================
    logger.info("-" * 100)
    logger.info("INDEPENDENT DOUBLE-EDGED REGRESSIONS: GLDAS-2.1 (2000-2024) & SMAP L4 (2015-2024)")
    reg_rows: List[Dict[str, object]] = []

    nirv0024_cov5 = ["mean_vpd", "mean_annual_tp", "aridity_index_oudin", "nirv0024_dur_mean", "nirv0024_peak_spei_mean"]
    nirv0024_cov7 = nirv0024_cov5 + ["clay_pct", "sand_pct"]
    gpp1524_cov5 = ["mean_vpd", "mean_annual_tp", "aridity_index_oudin", "gpp1524_dur_mean", "gpp1524_peak_spei_mean"]
    gpp1524_cov7 = gpp1524_cov5 + ["clay_pct", "sand_pct"]
    nirv1524_cov5 = ["mean_vpd", "mean_annual_tp", "aridity_index_oudin", "nirv1524_dur_mean", "nirv1524_peak_spei_mean"]
    nirv1524_cov7 = nirv1524_cov5 + ["clay_pct", "sand_pct"]

    # 2A. 2000-2024 Full Window: GLDAS-2.1 (sm100 & RootMoist) vs GLEAM Ref
    for spec_lbl, sub_d, tau_col, tmax in (
        ("GLEAM_Ref_0024_AllNatDry", df_base, "gleam_root_tau", 24.0),
        ("GLDAS21_SM100_0024_AllNatDry", df_base, "gldas_sm100_tau", 24.0),
        ("GLDAS21_SM100_0024_NoFreeze", df_nf, "gldas_sm100_tau", 24.0),
        ("GLDAS21_RootMoist_0024_AllNatDry", df_base, "gldas_rm_tau", 24.0),
        ("GLDAS21_RootMoist_0024_NoFreeze", df_nf, "gldas_rm_tau", 24.0),
    ):
        for prod_lbl, tgt_map, c5, c7 in (
            ("GOSIF_GPP_0024", {"b_res": "sev_res_mean", "b_rec": "sev_rec_mean", "b_p90": "sev_rec_p90", "b_ext6": "sev_ext6_frac"}, BASE_COVS, SOIL_COVS),
            ("MODIS_NIRv_0024", {"b_res": "nirv0024_res_mean", "b_rec": "nirv0024_rec_mean", "b_p90": "nirv0024_rec_p90", "b_ext6": "nirv0024_ext6_frac"}, nirv0024_cov5, nirv0024_cov7),
        ):
            for cov_lbl, covs in (("5Cov", c5), ("7Cov_Soil", c7)):
                for mkey, ycol in tgt_map.items():
                    st = fit_cluster_reg(sub_d, tau_col, ycol, covs, tau_max=tmax)
                    reg_rows.append({"window": "2000-2024", "veg_product": prod_lbl, "spec": spec_lbl, "tau_var": tau_col, "covariates": cov_lbl, "metric": mkey, **st})
                    if cov_lbl == "5Cov" and mkey in ("b_res", "b_p90", "b_ext6"):
                        logger.info("  %-15s | %-34s | %-6s | n=%5d | b=%+.4f (SE=%.4f, p5=%.2e)",
                                    prod_lbl, spec_lbl, mkey, st["n"], st["coef"], st["se_cl5"], st["p_cl5"])

    # 2B. 2015-2024 Overlap Window: SMAP L4 vs GLEAM 2015-2024 Ref
    for spec_lbl, sub_d, tau_col in (
        ("GLEAM_1524_AllNatDry", df_base, "gleam_tau_1524"),
        ("SMAP_L4_1524_AllNatDry", df_base, "smap_tau_1524"),
        ("SMAP_L4_1524_NoFreeze", df_nf, "smap_tau_1524"),
    ):
        for prod_lbl, tgt_map, c5, c7 in (
            ("GOSIF_GPP_1524", {"b_res": "gpp1524_res_mean", "b_rec": "gpp1524_rec_mean", "b_p90": "gpp1524_rec_p90", "b_ext6": "gpp1524_ext6_frac"}, gpp1524_cov5, gpp1524_cov7),
            ("MODIS_NIRv_1524", {"b_res": "nirv1524_res_mean", "b_rec": "nirv1524_rec_mean", "b_p90": "nirv1524_rec_p90", "b_ext6": "nirv1524_ext6_frac"}, nirv1524_cov5, nirv1524_cov7),
        ):
            for cov_lbl, covs in (("5Cov", c5), ("7Cov_Soil", c7)):
                for mkey, ycol in tgt_map.items():
                    st = fit_cluster_reg(sub_d, tau_col, ycol, covs, tau_max=24.0)
                    reg_rows.append({"window": "2015-2024", "veg_product": prod_lbl, "spec": spec_lbl, "tau_var": tau_col, "covariates": cov_lbl, "metric": mkey, **st})
                    if cov_lbl == "5Cov" and mkey in ("b_res", "b_p90", "b_ext6"):
                        logger.info("  %-15s | %-34s | %-6s | n=%5d | b=%+.4f (SE=%.4f, p5=%.2e)",
                                    prod_lbl, spec_lbl, mkey, st["n"], st["coef"], st["se_cl5"], st["p_cl5"])

    pd.DataFrame(reg_rows).to_csv(OUT_DIR / "p1_gldas_smap_regressions.csv", index=False)
    logger.info("Saved p1_gldas_smap_vs_gleam_corr.csv (%d rows) & p1_gldas_smap_regressions.csv (%d rows) | Peak RSS=%.1f MB",
                len(corr_rows), len(reg_rows), get_peak_mb())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
