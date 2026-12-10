#!/usr/bin/env python3
"""
Module 3 (P1-2): MODIS MCD64A1 v6.1 Burned-Area Wildfire Disturbance Control Audit.

Tests whether wildfire destruction of vegetation (especially in Australia and semi-arid
savannas) drives spurious long-tail drought recovery lags.

Controls implemented (all strictly aligned to 0.25 deg WGS84 grid, UNEP natural drylands):
  - Control 1 (Event-Level Fire Exclusion): Exclude any severe drought event where monthly
    burned area fraction > 1% occurred within 12 months before onset, during drought, or
    during post-drought recovery; recompute pixel metrics & 5x5 deg spatial-cluster regressions.
  - Control 2 (Fire-Free Pixel Mask): Exclude pixels with 2000-2024 cumulative burned area
    fraction > 5% (evaluated globally, in Australia, and in Savanna); rerun regressions and
    High-vs-Low memory comparisons.
  - Control 3 (8th Covariate Control): Add 25-yr cumulative burned area fraction as the 8th
    covariate alongside 5 climate/drought + 2 SoilGrids covariates in 5x5 deg cluster regressions.

Outputs (strictly isolated in outputs/audit_p1/):
  - outputs/audit_p1/p1_fire_disturbance_control.csv
  - outputs/audit_p1/p1_fire_control.log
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
from typing import Dict, List, Tuple

import ee
import netCDF4 as nc4
import numpy as np
import pandas as pd
import rasterio
import statsmodels.api as sm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ALIGNED_NC = PROJECT_ROOT / "data" / "processed" / "global_phase2_aligned_0p25.nc"
METRICS_NC = PROJECT_ROOT / "data" / "processed" / "global_phase2_metrics_0p25.nc"
SOIL_TIF = PROJECT_ROOT / "data" / "raw" / "soilgrids" / "soilgrids_texture_0p25.tif"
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

BASE_COVS = ["mean_vpd", "mean_annual_tp", "aridity_index_oudin", "sev_dur_mean", "sev_peak_spei_mean"]
SOIL_COVS = BASE_COVS + ["clay_pct", "sand_pct"]
FIRE_COVS = SOIL_COVS + ["cum_burn_frac"]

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
    logger = logging.getLogger("audit_p1_fire_control")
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


def _fetch_mcd64a1_tile_period(
    y0: int, y1: int, r_north0: int, c0: int, h: int, w: int
) -> Tuple[int, int, Dict[Tuple[int, int], np.ndarray]]:
    """
    Fetch multi-year chunk [y0..y1] inclusive of MODIS MCD64A1 fractional burned area
    for one (90 x 120) 0.25 deg tile using fast server-side ic.map().toBands() (no ee.Algorithms.If).
    """
    t_start = "2000-11-01" if y0 == 2000 else f"{y0:04d}-01-01"
    t_end = f"{y1 + 1:04d}-01-01"
    ic = ee.ImageCollection("MODIS/061/MCD64A1").filterDate(t_start, t_end).select("BurnDate")

    def _to_bf(img: ee.Image) -> ee.Image:
        return img.gt(0).unmask(0).toFloat().reduceResolution(
            reducer=ee.Reducer.mean(), maxPixels=1024, bestEffort=True
        )

    stacked = ic.map(_to_bf).toBands()
    lat_top = 75.0 - r_north0 * 0.25
    lon_left = -180.0 + c0 * 0.25
    grid_tile = {
        "dimensions": {"width": w, "height": h},
        "affineTransform": {
            "scaleX": 0.25, "shearX": 0.0, "translateX": lon_left,
            "shearY": 0.0, "scaleY": -0.25, "translateY": lat_top,
        },
        "crsCode": "EPSG:4326",
    }
    raw_bytes = ee.data.computePixels({
        "expression": stacked,
        "fileFormat": "NPY",
        "grid": grid_tile,
    })
    arr_struct = np.load(io.BytesIO(raw_bytes))
    res_map: Dict[Tuple[int, int], np.ndarray] = {}
    for bn in arr_struct.dtype.names:
        # Band names are e.g. '2019_01_01_BurnDate'
        parts = bn.split("_")
        yy, mm = int(parts[0]), int(parts[1])
        img = arr_struct[bn].astype(np.float32)
        res_map[(yy, mm)] = np.where(np.isfinite(img) & (img >= 0.0), np.clip(img, 0.0, 1.0), 0.0)
    return r_north0, c0, res_map


def fetch_or_load_mcd64a1(
    dry_nat_2d: np.ndarray, logger: logging.Logger, max_workers: int = 10
) -> Tuple[np.ndarray, pd.DatetimeIndex]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / "mcd64a1_burn_frac_2000_03_2024_12.npy"
    times = pd.date_range("2000-03-01", "2024-12-01", freq="MS")
    if cache_path.exists():
        logger.info("Loaded cached MCD64A1 monthly burn_frac from %s", cache_path)
        return np.load(cache_path), times

    # Identify only 90x120 tiles (in north-up coordinates) that overlap dry_nat_2d
    dry_north = dry_nat_2d[::-1, :]
    tile_h, tile_w = 90, 120
    active_tiles = []
    for r0 in range(0, 540, tile_h):
        for c0 in range(0, 1440, tile_w):
            if dry_north[r0 : r0 + tile_h, c0 : c0 + tile_w].any():
                active_tiles.append((r0, c0))

    ym_all = [(t.year, t.month) for t in times]
    ym_to_idx = {ym: idx for idx, ym in enumerate(ym_all)}

    # Group into 3-year chunks (2000-2002, 2003-2005, ..., 2024)
    yr_ranges = [(y, min(y + 2, 2024)) for y in range(2000, 2025, 3)]
    tasks = [(y0, y1, r0, c0) for (y0, y1) in yr_ranges for (r0, c0) in active_tiles]
    logger.info(
        "Fetching MODIS MCD64A1 v6.1 burned fraction: %d active 90x120 dryland tiles x %d 3-yr blocks = %d calls (%d workers) ...",
        len(active_tiles), len(yr_ranges), len(tasks), max_workers,
    )

    bf_north = np.zeros((len(ym_all), 540, 1440), dtype=np.float32)
    done_cnt = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_fetch_mcd64a1_tile_period, y0, y1, r0, c0, tile_h, tile_w): (y0, y1, r0, c0) for (y0, y1, r0, c0) in tasks}
        for fut in as_completed(futs):
            r0, c0, res_map = fut.result()
            for ym, arr_m in res_map.items():
                if ym in ym_to_idx:
                    bf_north[ym_to_idx[ym], r0 : r0 + tile_h, c0 : c0 + tile_w] = arr_m
            done_cnt += 1
            if done_cnt % 30 == 0 or done_cnt == len(tasks):
                logger.info("  MCD64A1 fetched %d/%d tile-blocks", done_cnt, len(tasks))

    bf_full = bf_north[:, ::-1, :].copy()
    del bf_north
    np.save(cache_path, bf_full)
    logger.info("Cached MCD64A1 burn_frac to %s", cache_path)
    return bf_full, times


def fit_cluster_reg(df: pd.DataFrame, tau_col: str, y_col: str, cov_cols: List[str], deg: float = 5.0) -> Dict[str, float]:
    s = df.dropna(subset=[tau_col, y_col] + cov_cols).copy()
    s = s[(s[tau_col] > 0) & (s[tau_col] <= 36.0)]
    if len(s) < 60:
        return {"n": int(len(s)), "n_cl": 0, "coef": np.nan, "se_cl": np.nan, "p_cl": np.nan, "r2": np.nan}
    tau_c = s[tau_col].values - s[tau_col].mean()
    cm = s[cov_cols].values
    cz = (cm - cm.mean(axis=0, keepdims=True)) / np.maximum(cm.std(axis=0, ddof=1, keepdims=True), 1e-9)
    X = np.column_stack([np.ones(len(s)), tau_c, cz])
    y = s[y_col].values.astype(np.float64)
    cl = make_cluster_ids(s["lat"].values, s["lon"].values, deg)
    res = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": cl})
    return {
        "n": int(len(s)), "n_cl": int(len(np.unique(cl))),
        "coef": float(res.params[1]), "se_cl": float(res.bse[1]),
        "p_cl": float(res.pvalues[1]), "r2": float(res.rsquared),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Module 3 (P1-2): MODIS MCD64A1 Wildfire Control Audit")
    parser.add_argument("--gee-project", required=True, help="Registered Google Cloud Project ID for Earth Engine")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(OUT_DIR / "p1_fire_control.log")
    logger.info("=" * 100)
    logger.info("MODULE 3 (P1-2): MODIS MCD64A1 WILDFIRE DISTURBANCE CONTROL AUDIT")
    logger.info("=" * 100)

    ee.Initialize(project=args.gee_project, opt_url="https://earthengine-highvolume.googleapis.com")

    with rasterio.open(SOIL_TIF) as src:
        clay_2d = src.read(1).astype(np.float32)
        sand_2d = src.read(2).astype(np.float32)
        if src.transform.e < 0:
            clay_2d, sand_2d = clay_2d[::-1, :].copy(), sand_2d[::-1, :].copy()
    clay_2d[(clay_2d < 0) | (clay_2d > 100)] = np.nan
    sand_2d[(sand_2d < 0) | (sand_2d > 100)] = np.nan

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
        ctx = {
            c: _read_2d(dsm, c)
            for c in ("gleam_root_tau", "sev_res_mean", "sev_rec_mean", "sev_rec_p90", "sev_ext6_frac",
                      "sev_dur_mean", "sev_peak_spei_mean", "aridity_index_oudin", "mean_vpd", "mean_annual_tp", "pft_group")
        }

    bf_3d, _ = fetch_or_load_mcd64a1(dry_nat_2d, logger)
    cum_burn_2d = np.nansum(bf_3d, axis=0).astype(np.float64)  # 25-yr cumulative burned area fraction
    n_fire_mo_2d = np.sum(bf_3d > 0.01, axis=0).astype(np.float64)

    # Control 1: Event-level fire exclusion (no burn_frac > 1% in [t_start-12 .. rec_end])
    logger.info("Running Control 1: Event-level wildfire exclusion (burn_frac > 1% in [t_start-12 .. rec_end]) ...")
    nf_res_2d = np.full((n_lat, n_lon), np.nan, dtype=np.float32)
    nf_rec_2d = np.full((n_lat, n_lon), np.nan, dtype=np.float32)
    nf_p90_2d = np.full((n_lat, n_lon), np.nan, dtype=np.float32)
    nf_ext6_2d = np.full((n_lat, n_lon), np.nan, dtype=np.float32)
    nf_dur_2d = np.full((n_lat, n_lon), np.nan, dtype=np.float32)
    nf_pk_2d = np.full((n_lat, n_lon), np.nan, dtype=np.float32)

    tot_events_all = 0
    tot_events_fired = 0

    with nc4.Dataset(ALIGNED_NC, mode="r") as ds:
        time_raw = nc4.num2date(ds.variables["time"][:], units=ds.variables["time"].units,
                                calendar=getattr(ds.variables["time"], "calendar", "standard"))
        times_full = pd.to_datetime([t.strftime("%Y-%m-%d") for t in time_raw])
        months_full = times_full.month.values
        t0 = int(np.where(times_full >= pd.Timestamp("2000-03-01"))[0][0])
        months_c = months_full[t0:]
        mo0 = months_c - 1
        n_t = len(months_c)

        for r0 in range(0, n_lat, 30):
            r1 = min(r0 + 30, n_lat)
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

            bf_nt = bf_3d[:, gr, vc].T  # (N_pix, 298)

            for i in range(len(vr)):
                s = spei_nt[i]
                gz = gpp_z[i]
                bf = bf_nt[i]
                if (np.isfinite(s).sum() < MIN_VALID_MONTHS) or (np.isfinite(gz).sum() < MIN_VALID_MONTHS):
                    continue
                gs_mo = gs_12n[:, i]
                if not gs_mo.any():
                    continue
                is_gs = gs_mo[mo0]
                in_dr = np.isfinite(s) & (s < DROUGHT_SPEI_THRESH)

                res_l, rec_l, dur_l, pk_l = [], [], [], []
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
                        gw = gz[t_start : t_end + 1]
                        if not np.isfinite(gw).any():
                            continue
                        pk_rel = int(np.nanargmin(sw))
                        if not is_gs[t_start + pk_rel]:
                            continue
                        min_g = float(np.nanmin(gw))
                        if min_g >= STRESS_THRESH:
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
                            t_tot = float(MAX_GS_RECOVERY)
                            rec_end_idx = n_t
                        else:
                            gc_n = 0
                            found = False
                            rec_end_idx = n_t
                            for k in range(met_end, n_t):
                                if not is_gs[k]:
                                    continue
                                if np.isfinite(gz[k]) and (gz[k] >= RECOVERY_THRESH):
                                    t_tot = float(gc_n)
                                    rec_end_idx = k + 1
                                    found = True
                                    break
                                gc_n += 1
                                if gc_n >= MAX_GS_RECOVERY:
                                    t_tot = float(MAX_GS_RECOVERY)
                                    rec_end_idx = k + 1
                                    found = True
                                    break
                            if not found:
                                t_tot = float(min(gc_n, MAX_GS_RECOVERY))

                        tot_events_all += 1
                        w0 = max(0, t_start - 12)
                        w1 = min(n_t, rec_end_idx)
                        if np.any(bf[w0:w1] > 0.01):
                            tot_events_fired += 1
                            continue

                        res_l.append(min_g)
                        rec_l.append(t_tot)
                        dur_l.append(float(dur))
                        pk_l.append(pk_sp)
                    else:
                        t += 1

                if res_l:
                    rg, cg = int(gr[i]), int(vc[i])
                    ra = np.asarray(rec_l, dtype=np.float64)
                    nf_res_2d[rg, cg] = np.float32(np.mean(res_l))
                    nf_rec_2d[rg, cg] = np.float32(np.mean(ra))
                    nf_p90_2d[rg, cg] = np.float32(np.percentile(ra, 90))
                    nf_ext6_2d[rg, cg] = np.float32(np.mean(ra >= 6.0))
                    nf_dur_2d[rg, cg] = np.float32(np.mean(dur_l))
                    nf_pk_2d[rg, cg] = np.float32(np.mean(pk_l))

            del gpp_z, spei_nt, bf_nt
            gc.collect()

    del bf_3d
    gc.collect()

    logger.info("Event-level fire exclusion: excluded %d / %d severe droughts (%.2f%%)",
                tot_events_fired, tot_events_all, 100.0 * tot_events_fired / max(1, tot_events_all))

    # Build pixel DataFrame
    vr, vc = np.where(dry_nat_2d)
    d = {
        "lat": lats[vr], "lon": lons[vc],
        "clay_pct": clay_2d[vr, vc].astype(np.float64),
        "sand_pct": sand_2d[vr, vc].astype(np.float64),
        "cum_burn_frac": cum_burn_2d[vr, vc],
        "n_fire_months": n_fire_mo_2d[vr, vc],
        "nf_res_mean": nf_res_2d[vr, vc].astype(np.float64),
        "nf_rec_mean": nf_rec_2d[vr, vc].astype(np.float64),
        "nf_rec_p90": nf_p90_2d[vr, vc].astype(np.float64),
        "nf_ext6_frac": nf_ext6_2d[vr, vc].astype(np.float64),
        "nf_dur_mean": nf_dur_2d[vr, vc].astype(np.float64),
        "nf_peak_spei_mean": nf_pk_2d[vr, vc].astype(np.float64),
    }
    for c, arr in ctx.items():
        d[c] = arr[vr, vc]

    df = pd.DataFrame(d)
    df["pft_int"] = np.where(np.isfinite(df["pft_group"]), np.rint(df["pft_group"]), -1).astype(int)
    df_base = df.dropna(subset=["gleam_root_tau", "sev_res_mean", "sev_rec_p90"] + BASE_COVS).copy()
    is_aus = (df_base["lat"] >= -40.0) & (df_base["lat"] <= -10.0) & (df_base["lon"] >= 112.0) & (df_base["lon"] <= 155.0)
    is_sav = df_base["pft_int"] == 3
    pct_pix_gt5 = 100.0 * float((df_base["cum_burn_frac"] > 0.05).mean())
    logger.info("Pixels with 25-yr cum_burn_frac > 5%%: Global=%.2f%% | Australia=%.2f%% | Savanna=%.2f%%",
                pct_pix_gt5, 100.0 * float((df_base.loc[is_aus, "cum_burn_frac"] > 0.05).mean()),
                100.0 * float((df_base.loc[is_sav, "cum_burn_frac"] > 0.05).mean()))

    nf_cov5 = ["mean_vpd", "mean_annual_tp", "aridity_index_oudin", "nf_dur_mean", "nf_peak_spei_mean"]
    nf_cov7 = nf_cov5 + ["clay_pct", "sand_pct"]

    rows: List[Dict[str, object]] = []

    def _run_suite(ctrl_lbl: str, domain_lbl: str, sub_df: pd.DataFrame, cov_lbl: str, covs: List[str],
                   y_map: Dict[str, str], deg: float = 5.0) -> None:
        st_res = fit_cluster_reg(sub_df, "gleam_root_tau", y_map["res"], covs, deg=deg)
        st_rec = fit_cluster_reg(sub_df, "gleam_root_tau", y_map["rec"], covs, deg=deg)
        st_p90 = fit_cluster_reg(sub_df, "gleam_root_tau", y_map["p90"], covs, deg=deg)
        st_ex6 = fit_cluster_reg(sub_df, "gleam_root_tau", y_map["ext6"], covs, deg=deg)

        # High vs Low memory P90 contrast
        s_ok = sub_df.dropna(subset=["gleam_root_tau", y_map["p90"], y_map["ext6"]])
        med_t = float(s_ok["gleam_root_tau"].median()) if len(s_ok) > 0 else np.nan
        hi_p90 = float(s_ok.loc[s_ok["gleam_root_tau"] >= med_t, y_map["p90"]].mean()) if len(s_ok) > 0 else np.nan
        lo_p90 = float(s_ok.loc[s_ok["gleam_root_tau"] < med_t, y_map["p90"]].mean()) if len(s_ok) > 0 else np.nan

        row = {
            "control": ctrl_lbl, "domain": domain_lbl, "covariates": cov_lbl, "cluster_deg": deg,
            "n_pix": st_p90["n"], "n_cl": st_p90["n_cl"],
            "events_excluded_pct": 100.0 * tot_events_fired / max(1, tot_events_all) if ctrl_lbl.startswith("Control1") else np.nan,
            "hi_mem_p90_mean": hi_p90, "lo_mem_p90_mean": lo_p90, "hi_minus_lo_p90": hi_p90 - lo_p90,
            "b_res": st_res["coef"], "se_res": st_res["se_cl"], "p_res": st_res["p_cl"],
            "b_rec": st_rec["coef"], "se_rec": st_rec["se_cl"], "p_rec": st_rec["p_cl"],
            "b_p90": st_p90["coef"], "se_p90": st_p90["se_cl"], "p_p90": st_p90["p_cl"],
            "b_ext6": st_ex6["coef"], "se_ext6": st_ex6["se_cl"], "p_ext6": st_ex6["p_cl"],
        }
        rows.append(row)
        logger.info(
            "  %-28s | %-18s | %-10s | n=%5d | b_res=%+.4f (%.1e) | b_p90=%+.4f (%.1e) | b_ext6=%+.4f (%.1e)",
            ctrl_lbl, domain_lbl, cov_lbl, row["n_pix"], row["b_res"], row["p_res"],
            row["b_p90"], row["p_p90"], row["b_ext6"], row["p_ext6"],
        )

    orig_y = {"res": "sev_res_mean", "rec": "sev_rec_mean", "p90": "sev_rec_p90", "ext6": "sev_ext6_frac"}
    nf_y = {"res": "nf_res_mean", "rec": "nf_rec_mean", "p90": "nf_rec_p90", "ext6": "nf_ext6_frac"}

    # Baseline (unfiltered)
    _run_suite("Baseline_Unfiltered", "Global_NatDry", df_base, "5Cov", BASE_COVS, orig_y, 5.0)
    _run_suite("Baseline_Unfiltered", "Global_NatDry", df_base, "7Cov_Soil", SOIL_COVS, orig_y, 5.0)
    _run_suite("Baseline_Unfiltered", "Australia", df_base[is_aus], "5Cov", BASE_COVS, orig_y, 2.0)
    _run_suite("Baseline_Unfiltered", "Savanna", df_base[is_sav], "5Cov", BASE_COVS, orig_y, 2.0)

    # Control 1: Event-level fire exclusion
    _run_suite("Control1_EventFireExcl", "Global_NatDry", df_base, "5Cov", nf_cov5, nf_y, 5.0)
    _run_suite("Control1_EventFireExcl", "Global_NatDry", df_base, "7Cov_Soil", nf_cov7, nf_y, 5.0)
    _run_suite("Control1_EventFireExcl", "Australia", df_base[is_aus], "5Cov", nf_cov5, nf_y, 2.0)
    _run_suite("Control1_EventFireExcl", "Savanna", df_base[is_sav], "5Cov", nf_cov5, nf_y, 2.0)

    # Control 2: Fire-free pixel mask (cum_burn_frac <= 5%)
    m_ff = df_base["cum_burn_frac"] <= 0.05
    _run_suite("Control2_FireFreePix_le5pct", "Global_NatDry", df_base[m_ff], "5Cov", BASE_COVS, orig_y, 5.0)
    _run_suite("Control2_FireFreePix_le5pct", "Global_NatDry", df_base[m_ff], "7Cov_Soil", SOIL_COVS, orig_y, 5.0)
    _run_suite("Control2_FireFreePix_le5pct", "Australia", df_base[is_aus & m_ff], "5Cov", BASE_COVS, orig_y, 2.0)
    _run_suite("Control2_FireFreePix_le5pct", "Savanna", df_base[is_sav & m_ff], "5Cov", BASE_COVS, orig_y, 2.0)

    # Control 3: 8th covariate (cum_burn_frac) in 5x5 deg cluster regression
    _run_suite("Control3_8Cov_PlusBurnFrac", "Global_NatDry", df_base, "8Cov_Fire", FIRE_COVS, orig_y, 5.0)
    _run_suite("Control3_8Cov_PlusBurnFrac", "Australia", df_base[is_aus], "8Cov_Fire", FIRE_COVS, orig_y, 2.0)
    _run_suite("Control3_8Cov_PlusBurnFrac", "Savanna", df_base[is_sav], "8Cov_Fire", FIRE_COVS, orig_y, 2.0)

    out_csv = OUT_DIR / "p1_fire_disturbance_control.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    logger.info("Saved %s (%d rows) | Peak RSS=%.1f MB", out_csv, len(rows), get_peak_mb())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
