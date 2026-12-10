#!/usr/bin/env python3
"""
Stage 25 — Final Pre-Submission Referee-Defense Experiments (D1–D5)
===================================================================
All statistics are computed directly from raw/processed NetCDF, GeoTIFF,
GEE ERA5-Land, and Pangeo CMIP6 Zarr archives with zero hardcoded results.

Outputs written to outputs/audit_v71/:
  - stage25_d1_d2_vod_pft_ngs_defense.csv
  - stage25_d3_ratchet_cnew_and_matching_diag.csv
  - stage25_d4_cmip6_gpp_norm_and_oc_comparison.csv
  - stage25_d5_epoch_diff_sfig7_sfig6_audit.csv
  - stage25_d5b_sfig7_mild_vs_severe_bins.csv
  - STAGE25_DEFENSE_REPORT.md
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import dask
import gc
import io
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import ee
import gcsfs
import netCDF4 as nc4
import numpy as np
import pandas as pd
import rasterio
from scipy import stats
from scipy.spatial import cKDTree
import statsmodels.api as sm
import xarray as xr

PROJECT_ROOT = Path("/mnt/e/smm_drought_nc")
DATA_DIR = PROJECT_ROOT / "data" / "processed"
RAW_DIR = PROJECT_ROOT / "data" / "raw"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
OUT_DIR = PROJECT_ROOT / "outputs" / "audit_v71"
CACHE_DIR = Path("/tmp/smm_nc_cache/stage25_defense")

ALIGNED_NC = DATA_DIR / "global_phase2_aligned_0p25.nc"
METRICS_NC = DATA_DIR / "global_phase2_metrics_0p25.nc"
EVO_NC = DATA_DIR / "global_phase2b_gleam_45yr_evolution_0p25.nc"
SOIL_TIF = RAW_DIR / "soilgrids" / "soilgrids_texture_0p25.tif"
SOIL_CACHE = Path("/tmp/smm_nc_cache/soilgrids_aligned_0p25.npz")
NIRV_TIF = RAW_DIR / "modis_nirv" / "modis_nirv_2000_2024_0p25.tif"
GLEAM_SMRZ_DIR = RAW_DIR / "gleam" / "SMrz"
GLEAM_ET_DIR = RAW_DIR / "gleam" / "Et"

sys.path.insert(0, str(PROJECT_ROOT / "src" / "cmip6"))
import run_cmip6_phase3 as p3  # noqa: E402

AI_DRYLAND_THRESH = 0.65
CROP_NATURAL_MAX = 20.0
MIN_ANNUAL_GPP = 150.0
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

REGIONS_1P0: List[Tuple[str, float, float, float, float]] = [
    ("Western North America", 20.0, 55.0, -128.0, -95.0),
    ("South America Drylands", -55.0, -5.0, -82.0, -34.0),
    ("Sahel & North Africa", 5.0, 37.0, -18.0, 52.0),
    ("Southern Africa", -35.0, -10.0, 10.0, 42.0),
    ("Central & East Asia / Loess Plateau", 28.0, 55.0, 45.0, 128.0),
    ("Australia", -40.0, -10.0, 112.0, 155.0),
]


def setup_logger() -> logging.Logger:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("stage25_defense")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    lmode = "a" if "--resume" in sys.argv else "w"
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(OUT_DIR / "stage25_defense.log", mode=lmode, encoding="utf-8")):
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


def _read_2d(ds: nc4.Dataset, name: str) -> np.ndarray:
    raw = ds.variables[name][:, :]
    return np.ma.filled(raw, np.nan).astype(np.float64) if np.ma.isMaskedArray(raw) else np.asarray(raw, dtype=np.float64)


def make_cluster_ids(lat: np.ndarray, lon: np.ndarray, deg: float = 5.0) -> np.ndarray:
    return np.floor((lat + 90.0) / deg).astype(np.int64) * 10000 + np.floor((lon + 180.0) / deg).astype(np.int64)


def load_soilgrids() -> Tuple[np.ndarray, np.ndarray]:
    if SOIL_CACHE.exists():
        sc = np.load(SOIL_CACHE)
        return sc["clay_pct"].astype(np.float64), sc["sand_pct"].astype(np.float64)
    with rasterio.open(SOIL_TIF) as src:
        clay = src.read(1).astype(np.float32)
        sand = src.read(2).astype(np.float32)
        if src.transform.e < 0:
            clay = clay[::-1, :].copy()
            sand = sand[::-1, :].copy()
    clay[(clay < 0) | (clay > 100)] = np.nan
    sand[(sand < 0) | (sand > 100)] = np.nan
    SOIL_CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(SOIL_CACHE, clay_pct=clay, sand_pct=sand)
    return clay.astype(np.float64), sand.astype(np.float64)


def detrend_deseason_2d(arr_nt: np.ndarray, months_1d: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return (phys_anom, z_score) with linear detrending and monthly deseasonalization."""
    n_pix, n_t = arr_nt.shape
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

    phys = np.full((n_pix, n_t), np.nan, dtype=np.float32)
    z = np.full((n_pix, n_t), np.nan, dtype=np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        for mo in range(1, 13):
            mi = np.where(months_1d == mo)[0]
            if mi.size < 2:
                continue
            sub = det[:, mi]
            cnt = np.isfinite(sub).sum(axis=1)
            mu = np.nanmean(sub, axis=1)
            sd = np.nanstd(sub, axis=1, ddof=1)
            an = sub - mu[:, None]
            phys[:, mi] = np.where((cnt >= 2)[:, None], an, np.nan).astype(np.float32)
            ok = (cnt >= 2) & np.isfinite(sd) & (sd > 1e-6)
            z[:, mi] = np.where(ok[:, None], an / sd[:, None], np.nan).astype(np.float32)
    return phys, z


def compute_tau_from_z(z_nt: np.ndarray, min_pairs: int = 35) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute lag-1 r1, n_pairs, and tau = -1/ln(r1) (0 < r1 < 1, p < 0.05) across valid contiguous pairs."""
    x0 = z_nt[:, :-1].astype(np.float64, copy=False)
    x1 = z_nt[:, 1:].astype(np.float64, copy=False)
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
        ok_t = np.isfinite(r1) & (r1 > 0.0) & (r1 < 1.0) & np.isfinite(p1) & (p1 < SMM_P_ALPHA)
        tau = np.where(ok_t, -1.0 / np.log(np.where(ok_t, r1, 0.5)), np.nan)
    return r1.astype(np.float32), npairs.astype(np.int32), tau.astype(np.float32)


def load_gleam_window_pixels(
    var_dir: Path, var_hint: str, yr_start: int, yr_end: int,
    lats: np.ndarray, lons: np.ndarray, vr: np.ndarray, vc: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Read GLEAM v4.3a yearly NetCDF files (yr_start..yr_end), bilinearly interpolate to 0.25 deg, return (N_pix, T)."""
    cache_f = CACHE_DIR / f"gleam_{var_hint}_{yr_start}_{yr_end}_npix{len(vr)}.npz"
    if cache_f.exists():
        d = np.load(cache_f)
        return d["buf"], d["months"]
    n_yrs = yr_end - yr_start + 1
    buf = np.full((len(vr), n_yrs * 12), np.nan, dtype=np.float32)
    months = np.tile(np.arange(1, 13, dtype=np.int32), n_yrs)
    lat_min, lat_max = float(lats[0]) - 0.5, float(lats[-1]) + 0.5
    for yi, yr in enumerate(range(yr_start, yr_end + 1)):
        matches = sorted(var_dir.glob(f"*_{yr}_*.nc"))
        if not matches:
            continue
        with xr.open_dataset(matches[0], engine="netcdf4") as ds_y:
            v_in = var_hint if var_hint in ds_y.data_vars else list(ds_y.data_vars)[0]
            da = ds_y[v_in]
            if float(da["lat"][0]) > float(da["lat"][-1]):
                da = da.sortby("lat")
            if float(da["lon"][0]) > float(da["lon"][-1]):
                da = da.sortby("lon")
            da = da.sel(lat=slice(lat_min, lat_max))
            da_i = da.interp(lat=lats, lon=lons, method="linear").values.astype(np.float32)
            n_mo = min(12, da_i.shape[0])
            buf[:, yi * 12 : yi * 12 + n_mo] = da_i[:n_mo, vr, vc].T
    np.savez_compressed(cache_f, buf=buf, months=months)
    return buf, months


def fit_pixel_cluster_reg(
    df: pd.DataFrame,
    tau_col: str,
    y_col: str,
    cov_cols: List[str],
    tau_cap: float = 36.0,
    cat_fe_col: Optional[str] = None,
) -> Dict[str, float]:
    """Pixel-level OLS with 5x5 deg (and 2x2 deg) spatial-cluster robust SEs."""
    req = [tau_col, y_col, "lat", "lon"] + cov_cols + ([cat_fe_col] if cat_fe_col else [])
    s = df.dropna(subset=req).copy()
    s = s[(s[tau_col] > 0.0) & (s[tau_col] <= tau_cap)]

    tau_c = s[tau_col].values - s[tau_col].mean()
    cm = s[cov_cols].values.astype(np.float64)
    cz = (cm - cm.mean(axis=0, keepdims=True)) / np.maximum(cm.std(axis=0, ddof=1, keepdims=True), 1e-9)
    X_parts = [np.ones(len(s)), tau_c, cz]

    if cat_fe_col is not None:
        cats = s[cat_fe_col].astype(int)
        # Use modal class as reference category
        ref_cat = int(cats.mode().iloc[0])
        uniq_cats = [int(c) for c in sorted(cats.unique()) if int(c) != ref_cat]
        if uniq_cats:
            dummies = np.column_stack([(cats.values == c).astype(np.float64) for c in uniq_cats])
            X_parts.append(dummies)

    X = np.column_stack(X_parts)
    y = s[y_col].values.astype(np.float64)
    cl5 = make_cluster_ids(s["lat"].values, s["lon"].values, 5.0)
    cl2 = make_cluster_ids(s["lat"].values, s["lon"].values, 2.0)

    mdl = sm.OLS(y, X)
    r_cl5 = mdl.fit(cov_type="cluster", cov_kwds={"groups": cl5})
    r_cl2 = mdl.fit(cov_type="cluster", cov_kwds={"groups": cl2})
    return {
        "n_pixels": int(len(s)),
        "n_clusters_5deg": int(len(np.unique(cl5))),
        "coef": float(r_cl5.params[1]),
        "se_cl5": float(r_cl5.bse[1]),
        "ci95_low": float(r_cl5.params[1] - 1.96 * r_cl5.bse[1]),
        "ci95_high": float(r_cl5.params[1] + 1.96 * r_cl5.bse[1]),
        "p_cl5": float(r_cl5.pvalues[1]),
        "p_cl2": float(r_cl2.pvalues[1]),
        "r2": float(r_cl5.rsquared),
    }


def extract_nirv_dryland_metrics(
    lats: np.ndarray, lons: np.ndarray, dry_nat_2d: np.ndarray, logger: logging.Logger
) -> Dict[str, np.ndarray]:
    """Compute or load cached MODIS NIRv 2000-2024 drought metrics over natural drylands."""
    cache_f = CACHE_DIR / "nirv_dry_nat_metrics_0p25.npz"
    vr, vc = np.where(dry_nat_2d)
    if cache_f.exists():
        d = np.load(cache_f)
        if len(d["sev_res_mean"]) == len(vr):
            logger.info("[D1] Loaded cached MODIS NIRv pixel metrics (n=%d)", len(vr))
            return {k: d[k] for k in d.files}

    logger.info("[D1] Extracting MODIS NIRv 2000-2024 pixel metrics across n=%d natural dryland pixels...", len(vr))
    n_lat, n_lon = len(lats), len(lons)
    res_2d = np.full((n_lat, n_lon), np.nan, dtype=np.float32)
    rec_2d = np.full((n_lat, n_lon), np.nan, dtype=np.float32)
    p90_2d = np.full((n_lat, n_lon), np.nan, dtype=np.float32)
    ext6_2d = np.full((n_lat, n_lon), np.nan, dtype=np.float32)
    dur_2d = np.full((n_lat, n_lon), np.nan, dtype=np.float32)
    pk_2d = np.full((n_lat, n_lon), np.nan, dtype=np.float32)

    with nc4.Dataset(ALIGNED_NC, "r") as dsa, rasterio.open(NIRV_TIF) as src_nirv:
        time_raw = nc4.num2date(dsa.variables["time"][:], units=dsa.variables["time"].units)
        times_full = pd.to_datetime([t.strftime("%Y-%m-%d") for t in time_raw])
        months_full = times_full.month.values
        t0 = int(np.where(times_full >= pd.Timestamp("2000-03-01"))[0][0])
        months_c = months_full[t0:]
        mo0 = months_c - 1
        n_t = len(months_c)
        flip_nirv = src_nirv.transform.e < 0

        for r0 in range(0, n_lat, 30):
            r1 = min(r0 + 30, n_lat)
            st_mask = dry_nat_2d[r0:r1, :]
            if not st_mask.any():
                continue
            svr, svc = np.where(st_mask)
            gr = svr + r0

            gpp_s = np.ma.filled(dsa.variables["gpp"][:, r0:r1, :], np.nan).astype(np.float32)
            gpp_v = gpp_s[:, svr, svc]
            del gpp_s
            clim_gpp = np.full((12, len(svr)), np.nan, dtype=np.float64)
            with np.errstate(invalid="ignore"):
                for mo in range(1, 13):
                    clim_gpp[mo - 1] = np.nanmean(gpp_v[months_full == mo], axis=0)
                gpp_pk = np.nanmax(clim_gpp, axis=0)
            gs_12n = np.isfinite(clim_gpp) & (clim_gpp >= GS_REL_PEAK_THRESH * gpp_pk[None, :]) & (clim_gpp >= GS_ABS_GPP_THRESH)
            del gpp_v

            src_r0 = (n_lat - r1) if flip_nirv else r0
            win = rasterio.windows.Window(0, src_r0, n_lon, r1 - r0)
            nirv_s = src_nirv.read(window=win).astype(np.float32)
            if flip_nirv:
                nirv_s = nirv_s[:, ::-1, :]
            nirv_nt = nirv_s[:, svr, svc].T
            del nirv_s
            nirv_nt[(nirv_nt < 0.0) | (~np.isfinite(nirv_nt))] = np.nan
            _, nirv_z = detrend_deseason_2d(nirv_nt, months_c)
            del nirv_nt

            spei_s = np.ma.filled(dsa.variables["spei3"][t0:, r0:r1, :], np.nan).astype(np.float32)
            spei_nt = spei_s[:, svr, svc].T
            del spei_s

            for i in range(len(svr)):
                s = spei_nt[i]
                nz = nirv_z[i]
                if (np.isfinite(s).sum() < MIN_VALID_MONTHS) or (np.isfinite(nz).sum() < MIN_VALID_MONTHS):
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
                        ts = t
                        while t < n_t and in_dr[t]:
                            t += 1
                        te = t - 1
                        dur = te - ts + 1
                        if dur < DROUGHT_MIN_MONTHS:
                            continue
                        sw = s[ts : te + 1]
                        nw = nz[ts : te + 1]
                        if not np.isfinite(nw).any():
                            continue
                        pk_rel = int(np.nanargmin(sw))
                        if not is_gs[ts + pk_rel]:
                            continue
                        min_n = float(np.nanmin(nw))
                        if min_n >= STRESS_THRESH:
                            continue
                        pk_sp = float(sw[pk_rel])
                        if not ((dur >= SEVERE_MIN_DURATION) or (pk_sp < SEVERE_PEAK_SPEI)):
                            continue
                        met_end = -1
                        for k in range(te + 1, n_t):
                            if np.isfinite(s[k]) and (s[k] >= DROUGHT_END_SPEI_THRESH):
                                met_end = k
                                break
                        if met_end < 0:
                            t_tot = float(MAX_GS_RECOVERY)
                        else:
                            gc_n = 0
                            found = False
                            for k in range(met_end, n_t):
                                if not is_gs[k]:
                                    continue
                                if np.isfinite(nz[k]) and (nz[k] >= RECOVERY_THRESH):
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
                        res_l.append(min_n)
                        rec_l.append(t_tot)
                        dur_l.append(float(dur))
                        pk_l.append(pk_sp)
                    else:
                        t += 1
                if res_l:
                    rg, cg = int(gr[i]), int(svc[i])
                    ra = np.asarray(rec_l, dtype=np.float64)
                    res_2d[rg, cg] = np.float32(np.mean(res_l))
                    rec_2d[rg, cg] = np.float32(np.mean(ra))
                    p90_2d[rg, cg] = np.float32(np.percentile(ra, 90))
                    ext6_2d[rg, cg] = np.float32(np.mean(ra >= 6.0))
                    dur_2d[rg, cg] = np.float32(np.mean(dur_l))
                    pk_2d[rg, cg] = np.float32(np.mean(pk_l))

    out = {
        "sev_res_mean": res_2d[vr, vc],
        "sev_rec_mean": rec_2d[vr, vc],
        "sev_rec_p90": p90_2d[vr, vc],
        "sev_ext6_frac": ext6_2d[vr, vc],
        "sev_dur_mean": dur_2d[vr, vc],
        "sev_peak_spei_mean": pk_2d[vr, vc],
    }
    np.savez_compressed(cache_f, **out)
    return out


# ===========================================================================
# EXPERIMENT D1 + D2: Out-of-Sample 1980-1999 tau, Non-Drought tau, PFT FE & N_GS
# ===========================================================================
def run_d1_d2_experiments(logger: logging.Logger) -> pd.DataFrame:
    logger.info("=" * 96)
    logger.info("EXPERIMENT D1 & D2: Out-of-Sample 1980-1999 tau, Non-Drought Baseline tau, PFT FE & N_GS")
    logger.info("=" * 96)

    clay_2d, sand_2d = load_soilgrids()
    with nc4.Dataset(METRICS_NC, "r") as ds:
        lats = np.asarray(ds.variables["lat"][:], dtype=np.float64)
        lons = np.asarray(ds.variables["lon"][:], dtype=np.float64)
        ai = _read_2d(ds, "aridity_index_oudin")
        mgpp = _read_2d(ds, "mean_annual_gpp")
        crop = _read_2d(ds, "crop_pct")
        dry_nat_2d = (
            np.isfinite(ai) & (ai < AI_DRYLAND_THRESH)
            & np.isfinite(mgpp) & (mgpp >= MIN_ANNUAL_GPP)
            & np.isfinite(crop) & (crop <= CROP_NATURAL_MAX)
        )
        vr, vc = np.where(dry_nat_2d)

        base_d = {
            "lat": lats[vr],
            "lon": lons[vc],
            "clay_pct": clay_2d[vr, vc],
            "sand_pct": sand_2d[vr, vc],
            "aridity_index_oudin": ai[vr, vc],
            "mean_vpd": _read_2d(ds, "mean_vpd")[vr, vc],
            "mean_annual_tp": _read_2d(ds, "mean_annual_tp")[vr, vc],
            "gleam_root_tau": _read_2d(ds, "gleam_root_tau")[vr, vc],
            "active_gs_months": _read_2d(ds, "active_gs_months")[vr, vc],
            "igbp_mode": _read_2d(ds, "igbp_mode")[vr, vc],
            "pft_group": _read_2d(ds, "pft_group")[vr, vc],
            "sev_res_mean": _read_2d(ds, "sev_res_mean")[vr, vc],
            "sev_rec_mean": _read_2d(ds, "sev_rec_mean")[vr, vc],
            "sev_rec_p90": _read_2d(ds, "sev_rec_p90")[vr, vc],
            "sev_ext6_frac": _read_2d(ds, "sev_ext6_frac")[vr, vc],
            "sev_dur_mean": _read_2d(ds, "sev_dur_mean")[vr, vc],
            "sev_peak_spei_mean": _read_2d(ds, "sev_peak_spei_mean")[vr, vc],
        }

    # 1. Compute 1980-1999 out-of-sample GLEAM v4.3a SMrz tau_root (240 months prior to 2000-2024)
    logger.info("[D1a] Computing 1980-01 to 1999-12 pre-observational GLEAM SMrz tau_root...")
    sm_8099, mo_8099 = load_gleam_window_pixels(GLEAM_SMRZ_DIR, "SMrz", 1980, 1999, lats, lons, vr, vc)
    _, z_8099 = detrend_deseason_2d(sm_8099, mo_8099)
    _, _, tau_8099 = compute_tau_from_z(z_8099, min_pairs=35)
    del sm_8099, z_8099
    gc.collect()
    base_d["tau_1980_1999"] = tau_8099.astype(np.float64)

    # 2. Compute 2000-2024 Non-Drought Baseline tau_root (masking out drought & post-drought recovery windows)
    logger.info("[D1b] Computing 2000-2024 non-drought baseline tau_root (masking drought & recovery windows)...")
    dates_298 = pd.date_range("2000-03-01", "2024-12-01", freq="MS")
    mo_298 = dates_298.month.values
    n_t = len(dates_298)
    n_pix = len(vr)

    gpp_nt = np.empty((n_pix, n_t), dtype=np.float32)
    spei_nt = np.empty((n_pix, n_t), dtype=np.float32)
    sm_300 = np.empty((n_pix, 300), dtype=np.float32)
    with nc4.Dataset(ALIGNED_NC, "r") as ds:
        vg, vsp, vsm = ds.variables["gpp"], ds.variables["spei3"], ds.variables["gleam_smrz"]
        for t in range(300):
            sm_300[:, t] = np.ma.filled(vsm[t, :, :], np.nan).astype(np.float32)[vr, vc]
            if t >= 2:
                gpp_nt[:, t - 2] = np.ma.filled(vg[t, :, :], np.nan).astype(np.float32)[vr, vc]
                spei_nt[:, t - 2] = np.ma.filled(vsp[t, :, :], np.nan).astype(np.float32)[vr, vc]

    clim_gpp = np.full((n_pix, 12), np.nan, dtype=np.float64)
    for mo in range(1, 13):
        mi = np.where(mo_298 == mo)[0]
        with np.errstate(invalid="ignore"):
            clim_gpp[:, mo - 1] = np.nanmean(gpp_nt[:, mi], axis=1)
    pk_gpp = np.nanmax(clim_gpp, axis=1)
    gs_mo = (clim_gpp >= GS_REL_PEAK_THRESH * pk_gpp[:, None]) & (clim_gpp >= GS_ABS_GPP_THRESH)
    _, gpp_z = detrend_deseason_2d(gpp_nt, mo_298)
    del gpp_nt

    mo_300 = pd.date_range("2000-01-01", "2024-12-01", freq="MS").month.values
    _, sm_z_300 = detrend_deseason_2d(sm_300, mo_300)
    del sm_300

    # Build two masks on 300-month series:
    #   (A) Exclude ALL severe droughts + post-drought recovery (both GPP & SM recovery)
    #   (B) Exclude ALL meteorological droughts (SPEI-3 < -1.0, dur >= 2, incl. mild & severe) + recovery
    sm_z_nonsev = sm_z_300.copy()
    sm_z_nonall = sm_z_300.copy()
    for i in range(n_pix):
        sp = spei_nt[i]
        gz = gpp_z[i]
        sz = sm_z_300[i, 2:]
        gs = gs_mo[i]
        t = 0
        while t < n_t:
            if np.isfinite(sp[t]) and sp[t] < DROUGHT_SPEI_THRESH:
                t0 = t
                while t < n_t and np.isfinite(sp[t]) and sp[t] < DROUGHT_SPEI_THRESH:
                    t += 1
                t1 = t - 1
                dur = t1 - t0 + 1
                if dur < DROUGHT_MIN_MONTHS:
                    continue
                me = t1 + 1
                while me < n_t and np.isfinite(sp[me]) and sp[me] < DROUGHT_END_SPEI_THRESH:
                    me += 1
                # Track GPP & SM recovery up to 24 active GS months
                gc_g, tt_g = 0, me
                while tt_g < n_t and gc_g < MAX_GS_RECOVERY:
                    if gs[mo_298[tt_g] - 1]:
                        if np.isfinite(gz[tt_g]) and gz[tt_g] >= RECOVERY_THRESH:
                            break
                        gc_g += 1
                    tt_g += 1
                gc_s, tt_s = 0, me
                while tt_s < n_t and gc_s < MAX_GS_RECOVERY:
                    if gs[mo_298[tt_s] - 1]:
                        if np.isfinite(sz[tt_s]) and sz[tt_s] >= RECOVERY_THRESH:
                            break
                        gc_s += 1
                    tt_s += 1
                end_all = min(n_t, max(me, tt_g, tt_s))
                sm_z_nonall[i, t0 + 2 : end_all + 2] = np.nan

                seg_sp = sp[t0 : t1 + 1]
                pk_idx = t0 + int(np.argmin(seg_sp))
                pk_val = float(np.min(seg_sp))
                seg_gz = gz[t0 : t1 + 1]
                fin_gz = seg_gz[np.isfinite(seg_gz)]
                is_sev_eco = (
                    gs[mo_298[pk_idx] - 1]
                    and ((dur >= SEVERE_MIN_DURATION) or (pk_val < SEVERE_PEAK_SPEI))
                    and fin_gz.size > 0
                    and float(np.min(fin_gz)) < STRESS_THRESH
                )
                if is_sev_eco:
                    sm_z_nonsev[i, t0 + 2 : end_all + 2] = np.nan
            else:
                t += 1

    _, _, tau_nondr_sev = compute_tau_from_z(sm_z_nonsev, min_pairs=24)
    _, _, tau_nondr_all = compute_tau_from_z(sm_z_nonall, min_pairs=24)
    del sm_z_300, sm_z_nonsev, sm_z_nonall, spei_nt, gpp_z
    gc.collect()
    base_d["tau_nondrought_sev_excl"] = tau_nondr_sev.astype(np.float64)
    base_d["tau_nondrought_all_excl"] = tau_nondr_all.astype(np.float64)

    # Build GOSIF and MODIS NIRv dataframes
    df_gosif = pd.DataFrame(base_d)
    df_gosif["p90_gs_years"] = df_gosif["sev_rec_p90"] / np.maximum(df_gosif["active_gs_months"], 1.0)
    # Primary n=36,113 mask flag (0 < gleam_root_tau <= 36 & valid GOSIF metrics)
    m_primary_36113 = (
        (df_gosif["gleam_root_tau"] > 0.0)
        & (df_gosif["gleam_root_tau"] <= 36.0)
        & df_gosif[["sev_res_mean", "sev_rec_mean", "sev_rec_p90", "sev_ext6_frac"] + BASE_COVS].notna().all(axis=1)
    )
    df_gosif["in_primary_36113"] = m_primary_36113

    nirv_m = extract_nirv_dryland_metrics(lats, lons, dry_nat_2d, logger)
    df_nirv = df_gosif[[
        "lat", "lon", "clay_pct", "sand_pct", "aridity_index_oudin", "mean_vpd", "mean_annual_tp",
        "gleam_root_tau", "tau_1980_1999", "tau_nondrought_sev_excl", "tau_nondrought_all_excl",
        "active_gs_months", "igbp_mode", "pft_group", "in_primary_36113",
    ]].copy()
    for k, arr in nirv_m.items():
        df_nirv[k] = arr.astype(np.float64)
    df_nirv["p90_gs_years"] = df_nirv["sev_rec_p90"] / np.maximum(df_nirv["active_gs_months"], 1.0)

    # Spatial correlations between baseline tau_2000_2024 and out-of-sample / non-drought tau
    for tcol in ("tau_1980_1999", "tau_nondrought_sev_excl", "tau_nondrought_all_excl"):
        sub_c = df_gosif[df_gosif["in_primary_36113"] & (df_gosif[tcol] > 0) & (df_gosif[tcol] <= 36.0)]
        rs, _ = stats.spearmanr(sub_c["gleam_root_tau"], sub_c[tcol])
        rp, _ = stats.pearsonr(sub_c["gleam_root_tau"], sub_c[tcol])
        logger.info("  Correlation vs 2000-2024 tau_root | %-25s | n=%5d | Spearman rho=%+.4f | Pearson r=%+.4f",
                    tcol, len(sub_c), rs, rp)

    rows: List[Dict[str, object]] = []
    targets_4 = ("sev_res_mean", "sev_rec_mean", "sev_rec_p90", "sev_ext6_frac")

    for prod_lbl, pdf in [("GOSIF_GPP", df_gosif), ("MODIS_NIRv", df_nirv)]:
        # Restrict to primary n=36,113 natural dryland domain for clean apples-to-apples comparison
        pdf_p = pdf[pdf["in_primary_36113"]].copy()

        # D1a: 1980-1999 Out-of-sample tau_root (<=36 and <=24; 5-Cov and 7-Cov)
        for cap in (36.0, 24.0):
            for cov_lbl, covs in [("5Cov", BASE_COVS), ("7Cov_SoilGrids", SOIL_COVS)]:
                for tgt in targets_4:
                    r = fit_pixel_cluster_reg(pdf_p, "tau_1980_1999", tgt, covs, tau_cap=cap)
                    rows.append({
                        "experiment": "D1a_OutOfSample_1980_1999",
                        "product": prod_lbl,
                        "tau_predictor": f"tau_1980_1999_le{int(cap)}",
                        "covariate_spec": cov_lbl,
                        "target": tgt,
                        **r,
                    })

        # D1b: Non-drought baseline tau_root (7-Cov, <=36 and <=24, both exclusion definitions)
        for tcol, tdesc in [
            ("tau_nondrought_sev_excl", "tau_nondrought_SevExcl"),
            ("tau_nondrought_all_excl", "tau_nondrought_AllDroughtExcl"),
        ]:
            for cap in (36.0, 24.0):
                for tgt in targets_4:
                    r = fit_pixel_cluster_reg(pdf_p, tcol, tgt, SOIL_COVS, tau_cap=cap)
                    rows.append({
                        "experiment": "D1b_NonDrought_Baseline_Tau",
                        "product": prod_lbl,
                        "tau_predictor": f"{tdesc}_le{int(cap)}",
                        "covariate_spec": "7Cov_SoilGrids",
                        "target": tgt,
                        **r,
                    })

        # D1c + D2: 2000-2024 Primary Regressions with (a) IGBP PFT FE, (b) N_GS, (c) IGBP PFT FE + N_GS, (d) P90 / N_GS
        for spec_lbl, covs, fe_col in [
            ("Baseline_7Cov_SoilGrids", SOIL_COVS, None),
            ("7Cov_Plus_IGBP_PFT_FE", SOIL_COVS, "igbp_mode"),
            ("7Cov_Plus_4Group_PFT_FE", SOIL_COVS, "pft_group"),
            ("7Cov_Plus_NGS", SOIL_COVS + ["active_gs_months"], None),
            ("7Cov_Plus_IGBP_PFT_FE_Plus_NGS", SOIL_COVS + ["active_gs_months"], "igbp_mode"),
        ]:
            for tgt in targets_4:
                r = fit_pixel_cluster_reg(pdf, "gleam_root_tau", tgt, covs, tau_cap=36.0, cat_fe_col=fe_col)
                rows.append({
                    "experiment": "D1c_D2_PFT_FE_and_NGS_Control",
                    "product": prod_lbl,
                    "tau_predictor": "tau_2000_2024_le36",
                    "covariate_spec": spec_lbl,
                    "target": tgt,
                    **r,
                })

        # (d) Equivalent active growing-season years P90 / N_GS
        for spec_lbl, covs, fe_col in [
            ("7Cov_SoilGrids", SOIL_COVS, None),
            ("7Cov_Plus_IGBP_PFT_FE", SOIL_COVS, "igbp_mode"),
        ]:
            r = fit_pixel_cluster_reg(pdf, "gleam_root_tau", "p90_gs_years", covs, tau_cap=36.0, cat_fe_col=fe_col)
            rows.append({
                "experiment": "D2d_Equivalent_GS_Years_P90_over_NGS",
                "product": prod_lbl,
                "tau_predictor": "tau_2000_2024_le36",
                "covariate_spec": spec_lbl,
                "target": "p90_div_NGS_yr",
                **r,
            })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_DIR / "stage25_d1_d2_vod_pft_ngs_defense.csv", index=False)
    logger.info("[D1/D2] Saved stage25_d1_d2_vod_pft_ngs_defense.csv (%d rows)", len(out_df))
    for _, r in out_df[out_df["target"].isin(["sev_res_mean", "sev_rec_p90", "p90_div_NGS_yr"])].iterrows():
        logger.info("  %-34s | %-10s | %-28s | %-30s | %-14s | n=%5d | b=%+.4f (SE=%.4f, p=%.2e)",
                    r["experiment"], r["product"], r["tau_predictor"], r["covariate_spec"],
                    r["target"], r["n_pixels"], r["coef"], r["se_cl5"], r["p_cl5"])
    return out_df


# ===========================================================================
# EXPERIMENT D3: Compound Ratchet C_new vs C_legacy Interaction & Matching Diagnosis
# ===========================================================================
def fit_fe_cluster(
    df: pd.DataFrame, y_col: str, treat_col: str, cov_cols: List[str], fe_col: str = "cl5"
) -> Dict[str, float]:
    """Within-cluster Fixed-Effects OLS (exact FWL demeaning by fe_col) with cluster SEs."""
    cols = [y_col, treat_col] + cov_cols + [fe_col]
    sub = df[cols].dropna().copy()
    x_cols = [treat_col]
    for c in cov_cols:
        if c == "pft":
            for pv in (2, 3, 4):
                cname = f"pft_{pv}"
                sub[cname] = (sub["pft"] == pv).astype(np.float64)
                x_cols.append(cname)
        else:
            x_cols.append(c)
    g = sub.groupby(fe_col)
    y_dm = sub[y_col].values - g[y_col].transform("mean").values
    X_dm = np.column_stack([sub[c].values - g[c].transform("mean").values for c in x_cols])
    res = sm.OLS(y_dm, X_dm).fit(cov_type="cluster", cov_kwds={"groups": sub[fe_col].values})
    b = float(res.params[0])
    se = float(res.bse[0])
    p = float(res.pvalues[0])
    return {
        "n_events": int(len(sub)),
        "n_clusters": int(sub[fe_col].nunique()),
        "coef": b,
        "se_cl5": se,
        "ci95_low": b - 1.96 * se,
        "ci95_high": b + 1.96 * se,
        "p_cl5": p,
    }


def run_stratum_matching(
    df: pd.DataFrame, strata_cols: List[str], match_vars: List[str], caliper: float = 0.25
) -> Tuple[pd.DataFrame, pd.DataFrame, float]:
    """1-to-1 nearest-neighbor matching (without replacement) within exact strata on standardized match_vars."""
    sub = df.dropna(subset=match_vars + strata_cols + ["c_tot", "c_new_1m", "c_leg_1m", "res_peak"]).copy()
    z_cols = []
    for mv in match_vars:
        mu, sd = float(sub[mv].mean()), float(sub[mv].std())
        zc = f"_z_{mv}"
        sub[zc] = (sub[mv] - mu) / max(sd, 1e-9)
        z_cols.append(zc)

    matched_cmp_idx, matched_iso_idx = [], []
    for _, grp in sub.groupby(strata_cols, sort=False):
        cmp_g = grp[grp["is_compound"] == 1]
        iso_g = grp[grp["is_compound"] == 0]
        if len(cmp_g) == 0 or len(iso_g) == 0:
            continue
        tree = cKDTree(iso_g[z_cols].values)
        k_q = min(5, len(iso_g))
        dists, idxs = tree.query(cmp_g[z_cols].values, k=k_q, distance_upper_bound=caliper)
        if k_q == 1:
            dists = dists[:, None]
            idxs = idxs[:, None]
        used_iso = set()
        order = np.argsort(dists[:, 0])
        iso_indices = iso_g.index.values
        cmp_indices = cmp_g.index.values
        for oi in order:
            for j in range(k_q):
                d_val = dists[oi, j]
                if not np.isfinite(d_val) or d_val > caliper:
                    break
                ii = int(idxs[oi, j])
                if ii < len(iso_indices) and ii not in used_iso:
                    used_iso.add(ii)
                    matched_cmp_idx.append(cmp_indices[oi])
                    matched_iso_idx.append(iso_indices[ii])
                    break

    m_cmp = sub.loc[matched_cmp_idx].reset_index(drop=True)
    m_iso = sub.loc[matched_iso_idx].reset_index(drop=True)
    smds = []
    for mv in match_vars:
        if len(m_cmp) > 1:
            d = m_cmp[mv].mean() - m_iso[mv].mean()
            sp = np.sqrt(0.5 * (m_cmp[mv].var() + m_iso[mv].var()))
            smds.append(abs(d) / max(sp, 1e-9))
    max_smd = float(max(smds)) if smds else np.nan
    return m_cmp, m_iso, max_smd


def run_d3_experiment(logger: logging.Logger) -> pd.DataFrame:
    logger.info("=" * 96)
    logger.info("EXPERIMENT D3: Compound Ratchet C_new vs C_legacy Split & Matching Difference Diagnosis")
    logger.info("=" * 96)

    with nc4.Dataset(METRICS_NC, "r") as ds:
        lat = np.asarray(ds.variables["lat"][:], dtype=np.float64)
        lon = np.asarray(ds.variables["lon"][:], dtype=np.float64)
        ai = _read_2d(ds, "aridity_index_oudin")
        mgpp = _read_2d(ds, "mean_annual_gpp")
        crop = _read_2d(ds, "crop_pct")
        pft = _read_2d(ds, "pft_group")
        tau = _read_2d(ds, "gleam_root_tau")
        sev_n = _read_2d(ds, "sev_n_events")

    nat_mask = (
        np.isfinite(ai) & (ai < AI_DRYLAND_THRESH)
        & np.isfinite(mgpp) & (mgpp >= MIN_ANNUAL_GPP)
        & np.isfinite(crop) & (crop <= CROP_NATURAL_MAX)
        & np.isfinite(tau) & (tau > 0.0) & (tau <= 24.0)
        & np.isfinite(sev_n) & (sev_n >= 1)
    )
    rr, cc = np.where(nat_mask)
    n_pix = len(rr)
    dates = pd.date_range("2000-03-01", "2024-12-01", freq="MS")
    months_1d = dates.month.values
    n_t = len(dates)

    gpp_nt = np.empty((n_pix, n_t), dtype=np.float32)
    spei_nt = np.empty((n_pix, n_t), dtype=np.float32)
    sm_nt = np.empty((n_pix, n_t), dtype=np.float32)
    vpd_nt = np.empty((n_pix, n_t), dtype=np.float32)
    with nc4.Dataset(ALIGNED_NC, "r") as ds:
        vg, vsp, vsm, vt2, vd2 = ds.variables["gpp"], ds.variables["spei3"], ds.variables["gleam_smrz"], ds.variables["t2m"], ds.variables["d2m"]
        for t in range(n_t):
            idx = t + 2
            gpp_nt[:, t] = np.ma.filled(vg[idx, :, :], np.nan).astype(np.float32)[rr, cc]
            spei_nt[:, t] = np.ma.filled(vsp[idx, :, :], np.nan).astype(np.float32)[rr, cc]
            sm_nt[:, t] = np.ma.filled(vsm[idx, :, :], np.nan).astype(np.float32)[rr, cc]
            t2 = np.ma.filled(vt2[idx, :, :], np.nan).astype(np.float32)[rr, cc] - 273.15
            d2 = np.ma.filled(vd2[idx, :, :], np.nan).astype(np.float32)[rr, cc] - 273.15
            vpd_nt[:, t] = np.maximum(0.6108 * np.exp(17.27 * t2 / (t2 + 237.3)) - 0.6108 * np.exp(17.27 * d2 / (d2 + 237.3)), 0.0)

    clim_gpp = np.full((n_pix, 12), np.nan, dtype=np.float64)
    for mo in range(1, 13):
        mi = np.where(months_1d == mo)[0]
        with np.errstate(invalid="ignore"):
            clim_gpp[:, mo - 1] = np.nanmean(gpp_nt[:, mi], axis=1)
    peak_gpp = np.nanmax(clim_gpp, axis=1)
    gs_mo = (clim_gpp >= GS_REL_PEAK_THRESH * peak_gpp[:, None]) & (clim_gpp >= GS_ABS_GPP_THRESH)

    gpp_phys, gpp_z = detrend_deseason_2d(gpp_nt, months_1d)
    _, sm_z = detrend_deseason_2d(sm_nt, months_1d)
    _, vpd_z = detrend_deseason_2d(vpd_nt, months_1d)
    del gpp_nt, sm_nt, vpd_nt

    tau_p = tau[rr, cc]
    pft_p = pft[rr, cc]
    ai_p = ai[rr, cc]
    mgpp_p = mgpp[rr, cc]
    sevn_p = sev_n[rr, cc]
    ai_zone_p = np.where(ai_p < 0.20, 1, np.where(ai_p < 0.50, 2, 3))
    cl5_p = make_cluster_ids(lat[rr], lon[cc], 5.0)
    tau_med = float(np.nanmedian(tau_p))

    ev_rows = []
    for i in range(n_pix):
        sp, gz, gp, sz, vz, gs = spei_nt[i], gpp_z[i], gpp_phys[i], sm_z[i], vpd_z[i], gs_mo[i]
        raw_evs = []
        t = 0
        while t < n_t:
            if np.isfinite(sp[t]) and sp[t] < DROUGHT_SPEI_THRESH:
                t0 = t
                while t < n_t and np.isfinite(sp[t]) and sp[t] < DROUGHT_SPEI_THRESH:
                    t += 1
                t1 = t - 1
                dur = t1 - t0 + 1
                if dur < DROUGHT_MIN_MONTHS:
                    continue
                seg_sp = sp[t0 : t1 + 1]
                pk_idx = t0 + int(np.argmin(seg_sp))
                pk_spei = float(np.min(seg_sp))
                if not gs[months_1d[pk_idx] - 1]:
                    continue
                if not (dur >= SEVERE_MIN_DURATION or pk_spei < SEVERE_PEAK_SPEI):
                    continue
                seg_gz = gz[t0 : t1 + 1]
                fin_gz = seg_gz[np.isfinite(seg_gz)]
                if fin_gz.size == 0 or float(np.min(fin_gz)) >= STRESS_THRESH:
                    continue
                res_pk = float(np.min(fin_gz))
                me = t1 + 1
                while me < n_t and np.isfinite(sp[me]) and sp[me] < DROUGHT_END_SPEI_THRESH:
                    me += 1
                gc_gpp, tt = 0, me
                while tt < n_t and gc_gpp < MAX_GS_RECOVERY:
                    if gs[months_1d[tt] - 1]:
                        if np.isfinite(gz[tt]) and gz[tt] >= RECOVERY_THRESH:
                            break
                        gc_gpp += 1
                    tt += 1
                rec_gpp_end = tt
                gc_sm, tt_s = 0, me
                while tt_s < n_t and gc_sm < MAX_GS_RECOVERY:
                    if gs[months_1d[tt_s] - 1]:
                        if np.isfinite(sz[tt_s]) and sz[tt_s] >= RECOVERY_THRESH:
                            break
                        gc_sm += 1
                    tt_s += 1
                rec_sm_end = tt_s
                raw_evs.append((t0, t1, me, rec_gpp_end, rec_sm_end, dur, pk_spei, res_pk))
            else:
                t += 1

        n_ev = len(raw_evs)
        prev_gpp, prev_sm, prev_me = -1, -1, -1
        prev_pk, prev_dur, prev_ctot = np.nan, np.nan, np.nan
        for k in range(n_ev):
            t0, t1, me, rec_gpp_end, rec_sm_end, dur, pk_spei, res_pk = raw_evs[k]
            next_t0 = raw_evs[k + 1][0] if (k + 1 < n_ev) else n_t
            dur_end = min(me, next_t0)
            rec_end = min(rec_gpp_end, next_t0)
            c_dur = float(np.nansum(np.maximum(-gp[t0:dur_end], 0.0)))
            c_rec = float(np.nansum(np.maximum(-gp[dur_end:rec_end], 0.0))) if rec_end > dur_end else 0.0
            c_tot = c_dur + c_rec

            is_sm = 1 if (k > 0 and t0 <= prev_sm) else 0
            is_gp = 1 if (k > 0 and t0 <= prev_gpp) else 0
            is_cmp = 1 if (is_sm or is_gp) else 0
            comp_state = 3 if (is_sm and is_gp) else (1 if is_sm else (2 if is_gp else 0))
            gap_mo = float(t0 - prev_me) if k > 0 else np.nan
            vpd_seg = vz[t0 : t1 + 1]
            vpd_anom = float(np.nanmean(vpd_seg)) if np.isfinite(vpd_seg).any() else np.nan

            full_seg = gp[t0:rec_end]
            pos_def = np.where(np.isfinite(full_seg), np.maximum(-full_seg, 0.0), 0.0)
            # 1-mo and 3-mo baseline carry-over & event-window pure incremental deficit
            r_1m = max(-float(gp[t0 - 1]), 0.0) if (t0 > 0 and np.isfinite(gp[t0 - 1])) else 0.0
            c_leg_1m = float(np.sum(np.minimum(pos_def, r_1m)))
            c_new_1m = c_tot - c_leg_1m

            w0_3 = max(0, t0 - 3)
            pre3 = gp[w0_3:t0]
            mu3 = float(np.nanmean(pre3)) if (t0 > 0 and np.isfinite(pre3).any()) else 0.0
            r_3m = max(-mu3, 0.0)
            c_leg_3m = float(np.sum(np.minimum(pos_def, r_3m)))
            c_new_3m = c_tot - c_leg_3m

            ev_rows.append((
                i, int(cl5_p[i]), float(tau_p[i]), int(pft_p[i]), int(ai_zone_p[i]),
                float(mgpp_p[i]), float(sevn_p[i]), k > 0, is_cmp, comp_state,
                float(dur), pk_spei, vpd_anom, res_pk, c_tot,
                c_leg_1m, c_new_1m, c_leg_3m, c_new_3m,
                prev_pk, prev_dur, prev_ctot, gap_mo,
            ))
            prev_gpp = max(prev_gpp, rec_gpp_end)
            prev_sm = max(prev_sm, rec_sm_end)
            prev_me = me
            prev_pk, prev_dur, prev_ctot = pk_spei, float(dur), c_tot

    del spei_nt, gpp_z, gpp_phys, sm_z, vpd_z
    gc.collect()

    df = pd.DataFrame(ev_rows, columns=[
        "pix", "cl5", "tau", "pft", "ai_zone", "mean_gpp", "sev_n", "has_prev",
        "is_compound", "comp_state", "dur", "peak_spei", "vpd_anom", "res_peak",
        "c_tot", "c_leg_1m", "c_new_1m", "c_leg_3m", "c_new_3m",
        "prev_peak_spei", "prev_dur", "prev_c_tot", "gap_mo",
    ])
    df["high_mem"] = (df["tau"] >= tau_med).astype(np.int8)
    df["comp_x_tau"] = df["is_compound"].values * df["tau"].values
    sub_prev = df[df["has_prev"]].dropna(subset=["prev_peak_spei", "prev_dur", "prev_c_tot", "gap_mo", "vpd_anom"]).copy()

    rows: List[Dict[str, object]] = []
    y_specs = [
        ("c_tot", "C_tot_gCm2"),
        ("c_leg_1m", "C_legacy_1mo_gCm2"),
        ("c_new_1m", "C_new_1mo_gCm2"),
        ("c_leg_3m", "C_legacy_3mo_gCm2"),
        ("c_new_3m", "C_new_3mo_gCm2"),
        ("res_peak", "Res_peak_z"),
    ]
    cov_fe_base = ["peak_spei", "dur", "vpd_anom", "tau", "pft"]
    cov_fe_prev = cov_fe_base + ["prev_peak_spei", "prev_dur", "prev_c_tot", "gap_mo"]
    cov_int_base = ["is_compound", "tau", "peak_spei", "dur", "vpd_anom", "pft"]
    cov_int_prev = cov_int_base + ["prev_peak_spei", "prev_dur", "prev_c_tot", "gap_mo"]

    # Part 3A: Spatial-FE Interaction beta_3 & High/Low Regime Split across Full (N=275,574) & Subsequent+PriorCtrl (N=239,507)
    for panel_lbl, pdf, c_reg, c_int in [
        ("FullPanel_N275574", df, cov_fe_base, cov_int_base),
        ("SubseqPanel_PriorCtrl_N239507", sub_prev, cov_fe_prev, cov_int_prev),
    ]:
        for ycol, ylbl in y_specs:
            # Continuous interaction beta_3
            ri = fit_fe_cluster(pdf, ycol, "comp_x_tau", c_int, fe_col="cl5")
            rows.append({
                "section": "D3a_Outcome_Decomposition_FE",
                "panel": panel_lbl,
                "estimator": "Continuous_Interaction_beta3",
                "regime": "All_NatDry",
                "target": ylbl,
                **ri,
                "diag_note": "Compound x tau_root interaction (5x5 deg FE + cluster SE)",
            })
            # High & Low memory regime effects
            for rlbl, rval in [("High_Memory (>=5.33 mo)", 1), ("Low_Memory (<5.33 mo)", 0)]:
                rr_fe = fit_fe_cluster(pdf[pdf["high_mem"] == rval], ycol, "is_compound", c_reg, fe_col="cl5")
                rows.append({
                    "section": "D3a_Outcome_Decomposition_FE",
                    "panel": panel_lbl,
                    "estimator": "Regime_SpatialFE",
                    "regime": rlbl,
                    "target": ylbl,
                    **rr_fe,
                    "diag_note": "Within-regime Compound effect (5x5 deg FE + cluster SE)",
                })

    # Part 3B: Quantitative Diagnosis of Matching vs Spatial-FE Differences
    def _eval_matched_pairs(m_cmp: pd.DataFrame, m_iso: pd.DataFrame, ycol: str = "c_tot") -> Dict[str, float]:
        diff_v = m_cmp[ycol].values - m_iso[ycol].values
        # 5x5 deg cluster-robust SE on paired differences (clustered by compound event's cl5)
        res_cl = sm.OLS(diff_v, np.ones((len(diff_v), 1))).fit(cov_type="cluster", cov_kwds={"groups": m_cmp["cl5"].values})
        b, se, pv = float(res_cl.params[0]), float(res_cl.bse[0]), float(res_cl.pvalues[0])
        return {
            "n_events": int(len(diff_v)),
            "n_clusters": int(m_cmp["cl5"].nunique()),
            "coef": b,
            "se_cl5": se,
            "ci95_low": b - 1.96 * se,
            "ci95_high": b + 1.96 * se,
            "p_cl5": pv,
        }

    def _diag_summary(m_cmp: pd.DataFrame, m_iso: pd.DataFrame, max_smd: float) -> str:
        st_cnt = m_cmp["comp_state"].value_counts(normalize=True) * 100.0
        sh_dual = float(st_cnt.get(3, 0.0))
        sh_sm = float(st_cnt.get(1, 0.0))
        sh_gp = float(st_cnt.get(2, 0.0))
        iso_first_pct = 100.0 * float((~m_iso["has_prev"]).mean())
        gap_c = float(m_cmp["gap_mo"].dropna().median()) if m_cmp["gap_mo"].notna().any() else np.nan
        gap_i = float(m_iso["gap_mo"].dropna().median()) if m_iso["gap_mo"].notna().any() else np.nan
        prev_c = float(m_cmp["prev_c_tot"].dropna().mean()) if m_cmp["prev_c_tot"].notna().any() else np.nan
        prev_i = float(m_iso["prev_c_tot"].dropna().mean()) if m_iso["prev_c_tot"].notna().any() else np.nan
        gpp_diff = float(m_cmp["mean_gpp"].mean() - m_iso["mean_gpp"].mean())
        tau_med_m = float(m_cmp["tau"].median())
        sevn_m = float(m_cmp["sev_n"].mean())
        return (
            f"pairs={len(m_cmp)}; maxSMD={max_smd:.4f}; tau_med={tau_med_m:.2f}mo; mean_sev_n={sevn_m:.1f}; "
            f"Dual={sh_dual:.1f}%/SM={sh_sm:.1f}%/GPP={sh_gp:.1f}%; "
            f"iso_first_event={iso_first_pct:.1f}%; med_gap_cmp={gap_c:.1f} vs iso={gap_i:.1f}mo; "
            f"prev_Ctot_cmp={prev_c:.1f} vs iso={prev_i:.1f}; dMeanGPP(cmp-iso)={gpp_diff:+.1f} gCm-2yr-1"
        )

    match_configs = [
        ("Match1_Original_PFTxAI_3Met", df, ["pft", "ai_zone"], ["peak_spei", "dur", "vpd_anom"]),
        ("Match2_Original_SamePixel_3Met", df, ["pix"], ["peak_spei", "dur", "vpd_anom"]),
        ("Match3_Subseq_PFTxAI_PlusPrevCtot_PlusGap", sub_prev, ["pft", "ai_zone"], ["peak_spei", "dur", "vpd_anom", "prev_c_tot", "gap_mo"]),
        ("Match4_Subseq_PFTxAI_PlusPrevSeverity_NoGap", sub_prev, ["pft", "ai_zone"], ["peak_spei", "dur", "vpd_anom", "prev_c_tot", "prev_peak_spei", "prev_dur"]),
        ("Match5_Subseq_Cluster5xPFT_PlusPrevCtot_MeanGPP", sub_prev, ["cl5", "pft"], ["peak_spei", "dur", "vpd_anom", "prev_c_tot", "mean_gpp"]),
        ("Match6_Subseq_Cluster5xPFT_PlusPrevCtot_PlusGap_MeanGPP", sub_prev, ["cl5", "pft"], ["peak_spei", "dur", "vpd_anom", "prev_c_tot", "gap_mo", "mean_gpp"]),
    ]

    for m_name, m_df, st_cols, m_vars in match_configs:
        for rlbl, rval in [("High_Memory (>=5.33 mo)", 1), ("Low_Memory (<5.33 mo)", 0)]:
            mc, mi, msmd = run_stratum_matching(m_df[m_df["high_mem"] == rval], st_cols, m_vars, caliper=0.25)
            dnote = _diag_summary(mc, mi, msmd)
            for ycol, ylbl in [("c_tot", "C_tot_gCm2"), ("c_new_1m", "C_new_1mo_gCm2")]:
                st_r = _eval_matched_pairs(mc, mi, ycol=ycol)
                rows.append({
                    "section": "D3b_Matching_Diagnosis",
                    "panel": "SubseqPanel" if len(m_df) < 250000 else "FullPanel",
                    "estimator": m_name,
                    "regime": rlbl,
                    "target": ylbl,
                    **st_r,
                    "diag_note": dnote,
                })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_DIR / "stage25_d3_ratchet_cnew_and_matching_diag.csv", index=False)
    logger.info("[D3] Saved stage25_d3_ratchet_cnew_and_matching_diag.csv (%d rows)", len(out_df))
    for _, r in out_df.iterrows():
        if r["target"] in ("C_tot_gCm2", "C_new_1mo_gCm2", "C_new_3mo_gCm2", "Res_peak_z"):
            logger.info("  %-30s | %-28s | %-24s | %-18s | b=%+.4f (SE=%.4f, p=%.2e) | %s",
                        r["estimator"][:30], r["panel"][:28], r["regime"], r["target"],
                        r["coef"], r["se_cl5"], r["p_cl5"], str(r["diag_note"])[:85])
    return out_df


# ===========================================================================
# EXPERIMENT D4: CMIP6 Annual GPP Normalization & Regional vs Global Scalar OC
# ===========================================================================
def _process_d4_single_model(args: Tuple[dict, np.ndarray, List[Tuple[str, np.ndarray]], float, float, float]) -> Tuple[dict, str, float, Dict[str, float], Dict[str, float], Dict[str, Dict[str, float]]]:
    """Worker process for 1 CMIP6 ESM with isolated synchronous Dask scheduler + trust_env GCS."""
    dask.config.set(scheduler="synchronous")
    crow, area_2d, reg_masks_7, obs_gpp_ann_pgc, obs_ctot, obs_crec = args
    from export_cmip6_spatial_and_robustness import evaluate_window_spatial_2d

    sid = str(crow["source_id"])
    has_245 = pd.notna(crow.get("ssp245_gpp_zstore")) and str(crow.get("ssp245_gpp_zstore")).startswith("gs://")
    ext_exp = "ssp245" if has_245 else "ssp585"
    t40 = pd.date_range("1985-01-01", "2024-12-01", freq="MS")
    fs = gcsfs.GCSFileSystem(token="anon", session_kwargs={"trust_env": True})

    v40 = {}
    for vname in ("pr", "tas", "gpp", "mrso"):
        da_h, _ = p3.open_cmip6_var_1p0(fs, crow[f"historical_{vname}_zstore"], vname, 1985, 2014)
        da_f, _ = p3.open_cmip6_var_1p0(fs, crow[f"{ext_exp}_{vname}_zstore"], vname, 2015, 2024)
        arr = np.concatenate([da_h, da_f], axis=0)
        if vname == "pr":
            arr = arr * 86400.0 * t40.days_in_month.values[:, None, None]
        elif vname == "gpp":
            arr = arr * 1000.0 * 86400.0 * t40.days_in_month.values[:, None, None]
        v40[vname] = arr.astype(np.float32)

    pet40 = p3.compute_oudin_pet_monthly(v40["tas"], p3.TARGET_LAT, t40)
    m_hist = t40.year <= 2014
    idx_2000_03 = 182

    with np.errstate(invalid="ignore"):
        ann_p_h = np.nanmean(v40["pr"][m_hist], axis=0) * 12.0
        ann_pet_h = np.nanmean(pet40[m_hist], axis=0) * 12.0
        ann_gpp_h = np.nanmean(v40["gpp"][m_hist], axis=0) * 12.0
        ai_h = np.where(ann_pet_h > 1e-6, ann_p_h / ann_pet_h, np.nan)
    hist_dry = np.isfinite(ai_h) & (ai_h < 0.65) & np.isfinite(ann_gpp_h) & (ann_gpp_h >= 150.0)

    with np.errstate(invalid="ignore"):
        ann_p_m = np.nanmean(v40["pr"][idx_2000_03:], axis=0) * 12.0
        ann_pet_m = np.nanmean(pet40[idx_2000_03:], axis=0) * 12.0
        ann_gpp_m = np.nanmean(v40["gpp"][idx_2000_03:], axis=0) * 12.0
        ai_m = np.where(ann_pet_m > 1e-6, ann_p_m / ann_pet_m, np.nan)
    mod_dry = np.isfinite(ai_m) & (ai_m < 0.65) & np.isfinite(ann_gpp_m) & (ann_gpp_m >= 150.0)

    m_gpp_ann_pgc = float(np.nansum(ann_gpp_m[mod_dry].astype(np.float64) * area_2d[mod_dry]) / 1e15)
    m_gpp_25yr_pgc = float(np.nansum(np.nansum(v40["gpp"][idx_2000_03:], axis=0)[mod_dry].astype(np.float64) * area_2d[mod_dry]) / 1e15)
    m_ctot = float(crow["_mod_ctot"])
    m_crec = float(crow["_mod_crec"])

    rec_n = {
        "section": "D4a_Modern_GPP_Normalized_Deficit",
        "model_or_group": sid,
        "period": "2000-2024",
        "n_dry_veg_pix": int(mod_dry.sum()),
        "gpp_ann_PgCyr": m_gpp_ann_pgc,
        "gpp_25yr_cum_PgC": m_gpp_25yr_pgc,
        "c_tot_PgC": m_ctot,
        "c_rec_PgC": m_crec,
        "c_tot_norm_eq_yr": m_ctot / m_gpp_ann_pgc,
        "c_rec_norm_eq_yr": m_crec / m_gpp_ann_pgc,
        "c_tot_pct_of_25yr_gpp": 100.0 * m_ctot / m_gpp_25yr_pgc,
        "c_rec_pct_of_25yr_gpp": 100.0 * m_crec / m_gpp_25yr_pgc,
        "bias_c_tot_raw_pct": 100.0 * (m_ctot - obs_ctot) / obs_ctot,
        "bias_gpp_ann_pct": 100.0 * (m_gpp_ann_pgc - obs_gpp_ann_pgc) / obs_gpp_ann_pgc,
        "bias_c_tot_norm_pct": 100.0 * ((m_ctot / m_gpp_ann_pgc) - (obs_ctot / obs_gpp_ann_pgc)) / (obs_ctot / obs_gpp_ann_pgc),
        "bias_c_rec_norm_pct": 100.0 * ((m_crec / m_gpp_ann_pgc) - (obs_crec / obs_gpp_ann_pgc)) / (obs_crec / obs_gpp_ann_pgc),
        "notes": "Modern 2000-2024 1.0 deg vegetated dryland mask",
    }

    spei40 = p3.compute_spei3_oudin(v40["pr"], pet40, t40.month.values, base_mask_t=m_hist)
    sp_mod_2d = evaluate_window_spatial_2d(
        v40["mrso"][idx_2000_03:], v40["gpp"][idx_2000_03:], spei40[idx_2000_03:],
        t40[idx_2000_03:].month.values, mod_dry
    )
    rmod = {}
    for rname, rmask in reg_masks_7:
        mm = rmask & mod_dry
        rmod[rname] = float(np.nansum(sp_mod_2d["c_tot_gm2"][mm].astype(np.float64) * area_2d[mm]) / 1e15)

    scens_to_run = [("ssp585", "ssp585_2071_2100")]
    if has_245:
        scens_to_run.insert(0, ("ssp245", "ssp245_2071_2100"))

    gfut: Dict[str, float] = {}
    rfut: Dict[str, Dict[str, float]] = {}
    for sc, tag in scens_to_run:
        tfut = pd.date_range("2071-01-01", "2100-12-01", freq="MS")
        vf = {}
        for vname in ("pr", "tas", "gpp", "mrso"):
            da_f, _ = p3.open_cmip6_var_1p0(fs, crow[f"{sc}_{vname}_zstore"], vname, 2071, 2100)
            if vname == "pr":
                da_f = da_f * 86400.0 * tfut.days_in_month.values[:, None, None]
            elif vname == "gpp":
                da_f = da_f * 1000.0 * 86400.0 * tfut.days_in_month.values[:, None, None]
            vf[vname] = da_f.astype(np.float32)
        pet_f = p3.compute_oudin_pet_monthly(vf["tas"], p3.TARGET_LAT, tfut)
        pr_cat = np.concatenate([v40["pr"][m_hist], vf["pr"]], axis=0)
        pet_cat = np.concatenate([pet40[m_hist], pet_f], axis=0)
        mo_cat = np.concatenate([t40[m_hist].month.values, tfut.month.values])
        b_cat = np.zeros(len(mo_cat), dtype=bool)
        b_cat[:360] = True
        spei_f = p3.compute_spei3_oudin(pr_cat, pet_cat, mo_cat, base_mask_t=b_cat)[360:]
        sp_fut_2d = evaluate_window_spatial_2d(vf["mrso"], vf["gpp"], spei_f, tfut.month.values, hist_dry)

        gfut[tag] = float(crow[f"_fut_{tag}_ctot"])
        rfut[tag] = {}
        for rname, rmask in reg_masks_7:
            mm = rmask & hist_dry
            rfut[tag][rname] = float(np.nansum(sp_fut_2d["c_tot_gm2"][mm].astype(np.float64) * area_2d[mm]) / 1e15)

    return rec_n, sid, m_ctot, rmod, gfut, rfut


def run_d4_experiment(logger: logging.Logger) -> pd.DataFrame:
    logger.info("=" * 96)
    logger.info("EXPERIMENT D4: CMIP6 Annual GPP Normalized Deficits & Regional vs Global Scalar OC")
    logger.info("=" * 96)

    all10 = pd.read_csv(TABLE_DIR / "phase3_cmip6_all10_models.csv")
    area_1d = p3.compute_pixel_area_m2(p3.TARGET_LAT, 1.0, 1.0)
    area_2d = np.broadcast_to(area_1d[:, None], (len(p3.TARGET_LAT), len(p3.TARGET_LON)))
    lat2d, lon2d = np.meshgrid(p3.TARGET_LAT, p3.TARGET_LON, indexing="ij")

    # Build exhaustive 7-region mask (6 canonical regions + Rest-of-World drylands)
    reg_masks: List[Tuple[str, np.ndarray]] = []
    union_6 = np.zeros_like(area_2d, dtype=bool)
    for rname, la0, la1, lo0, lo1 in REGIONS_1P0:
        rm = (lat2d >= la0) & (lat2d <= la1) & (lon2d >= lo0) & (lon2d <= lo1)
        reg_masks.append((rname, rm))
        union_6 |= rm
    reg_masks_7 = reg_masks + [("Rest_of_World_Drylands", ~union_6)]

    # 1. 1.0 deg OBS mean annual GPP (Pg C yr-1) over 2000-03..2024-12 (298 months)
    t_all = pd.date_range("2000-01-01", "2024-12-01", freq="MS")
    n_full = len(t_all)
    tp_1 = np.full((n_full, 135, 360), np.nan, dtype=np.float32)
    t2_1 = np.full((n_full, 135, 360), np.nan, dtype=np.float32)
    gp_1 = np.full((n_full, 135, 360), np.nan, dtype=np.float32)
    with nc4.Dataset(ALIGNED_NC, "r") as ds:
        for ti in range(n_full):
            for dst, vname in ((tp_1, "tp"), (t2_1, "t2m"), (gp_1, "gpp")):
                arr = np.ma.filled(ds.variables[vname][ti, :, :], np.nan).astype(np.float32)
                with np.errstate(invalid="ignore"):
                    dst[ti] = np.nanmean(arr.reshape(135, 4, 360, 4), axis=(1, 3))
    pet_1 = p3.compute_oudin_pet_monthly(t2_1, p3.TARGET_LAT, t_all)
    with np.errstate(invalid="ignore"):
        ann_p_obs = np.nanmean(tp_1[2:], axis=0) * 12.0
        ann_pet_obs = np.nanmean(pet_1[2:], axis=0) * 12.0
        ann_gpp_obs_gm2 = np.nanmean(gp_1[2:], axis=0) * 12.0
        ai_obs = np.where(ann_pet_obs > 1e-6, ann_p_obs / ann_pet_obs, np.nan)
    dry_obs = np.isfinite(ai_obs) & (ai_obs < 0.65) & np.isfinite(ann_gpp_obs_gm2) & (ann_gpp_obs_gm2 >= 150.0)
    obs_gpp_ann_pgc = float(np.nansum(ann_gpp_obs_gm2[dry_obs].astype(np.float64) * area_2d[dry_obs]) / 1e15)
    obs_gpp_25yr_pgc = float(np.nansum(np.nansum(gp_1[2:], axis=0)[dry_obs].astype(np.float64) * area_2d[dry_obs]) / 1e15)

    obs_row = all10[(all10["source_id"] == "OBS_GLEAM_GOSIF") & (all10["member_id"] == "all_dryland")].iloc[0]
    obs_ctot = float(obs_row["c_tot_PgC"])
    obs_crec = float(obs_row["c_rec_PgC"])

    # Also read 1.0 deg OBS spatial c_tot_gm2 from phase3b3_cmip6_spatial_mme_1p0.nc for regional OC baseline
    with nc4.Dataset(DATA_DIR / "phase3b3_cmip6_spatial_mme_1p0.nc", "r") as dss:
        obs_ctot_2d = np.ma.filled(dss.variables["obs_c_tot_gm2"][:, :], np.nan).astype(np.float64)
        obs_crec_2d = np.ma.filled(dss.variables["obs_c_rec_gm2"][:, :], np.nan).astype(np.float64)
        obs_dmask_2d = np.ma.filled(dss.variables["obs_dry_mask"][:, :], 0) == 1

    obs_reg_ctot: Dict[str, float] = {}
    for rname, rmask in reg_masks_7:
        om = rmask & obs_dmask_2d
        obs_reg_ctot[rname] = float(np.nansum(obs_ctot_2d[om] * area_2d[om]) / 1e15)

    logger.info("[D4] 1.0 deg OBS: GPP_ann=%.3f PgC/yr (25yr=%.2f PgC) | C_tot=%.3f PgC (%.3f eq-yr, %.2f%% of 25yr GPP) | Sum(7-reg OBS)=%.3f PgC",
                obs_gpp_ann_pgc, obs_gpp_25yr_pgc, obs_ctot, obs_ctot / obs_gpp_ann_pgc, 100.0 * obs_ctot / obs_gpp_25yr_pgc,
                sum(obs_reg_ctot.values()))

    rows: List[Dict[str, object]] = []
    rows.append({
        "section": "D4a_Modern_GPP_Normalized_Deficit",
        "model_or_group": "OBS_1p0_GLEAM_GOSIF",
        "period": "2000-2024",
        "n_dry_veg_pix": int(dry_obs.sum()),
        "gpp_ann_PgCyr": obs_gpp_ann_pgc,
        "gpp_25yr_cum_PgC": obs_gpp_25yr_pgc,
        "c_tot_PgC": obs_ctot,
        "c_rec_PgC": obs_crec,
        "c_tot_norm_eq_yr": obs_ctot / obs_gpp_ann_pgc,
        "c_rec_norm_eq_yr": obs_crec / obs_gpp_ann_pgc,
        "c_tot_pct_of_25yr_gpp": 100.0 * obs_ctot / obs_gpp_25yr_pgc,
        "c_rec_pct_of_25yr_gpp": 100.0 * obs_crec / obs_gpp_25yr_pgc,
        "bias_c_tot_raw_pct": 0.0,
        "bias_gpp_ann_pct": 0.0,
        "bias_c_tot_norm_pct": 0.0,
        "bias_c_rec_norm_pct": 0.0,
        "notes": "1.0 deg coarsened GOSIF GPP + GLEAM SMrz benchmark",
    })

    # Stream 10 CMIP6 ESMs across 5 isolated worker processes (synchronous Dask scheduler + trust_env GCS)
    cat = pd.read_csv(TABLE_DIR / "cmip6_phase3_model_catalog_expanded.csv")

    mod_norm_recs = []
    reg_mod_ctot: Dict[str, Dict[str, float]] = {}
    reg_fut_ctot: Dict[str, Dict[str, Dict[str, float]]] = {"ssp245_2071_2100": {}, "ssp585_2071_2100": {}}
    glob_mod_ctot: Dict[str, float] = {}
    glob_fut_ctot: Dict[str, Dict[str, float]] = {"ssp245_2071_2100": {}, "ssp585_2071_2100": {}}

    worker_args = []
    for _, crow in cat.iterrows():
        sid = str(crow["source_id"])
        d_crow = crow.to_dict()
        mrow = all10[(all10["source_id"] == sid) & (all10["scenario"] == "modern") & (all10["period"] == "2000-2024")].iloc[0]
        d_crow["_mod_ctot"] = float(mrow["c_tot_PgC"])
        d_crow["_mod_crec"] = float(mrow["c_rec_PgC"])
        for sc, tag in [("ssp245", "ssp245_2071_2100"), ("ssp585", "ssp585_2071_2100")]:
            fr = all10[(all10["source_id"] == sid) & (all10["scenario"] == sc) & (all10["period"] == "2071-2100")]
            if len(fr) > 0:
                d_crow[f"_fut_{tag}_ctot"] = float(fr.iloc[0]["c_tot_PgC"])
        worker_args.append((d_crow, area_2d, reg_masks_7, obs_gpp_ann_pgc, obs_ctot, obs_crec))

    with ProcessPoolExecutor(max_workers=5) as ex:
        for rec_n, sid, m_ctot, rmod, gfut, rfut in ex.map(_process_d4_single_model, worker_args):
            rows.append(rec_n)
            mod_norm_recs.append(rec_n)
            glob_mod_ctot[sid] = m_ctot
            reg_mod_ctot[sid] = rmod
            for tag, gv in gfut.items():
                glob_fut_ctot[tag][sid] = gv
                reg_fut_ctot[tag][sid] = rfut[tag]
            logger.info("  + [D4] %s: GPP_ann=%.2f PgC/yr (%+.1f%%) | C_tot=%.2f PgC (%+.1f%%) | C_tot_norm=%.3f yr (%+.1f%%)",
                        sid, rec_n["gpp_ann_PgCyr"], rec_n["bias_gpp_ann_pct"], m_ctot, rec_n["bias_c_tot_raw_pct"],
                        rec_n["c_tot_norm_eq_yr"], rec_n["bias_c_tot_norm_pct"])

    # MME summary for D4a
    mdf = pd.DataFrame(mod_norm_recs)
    mme_gpp = float(mdf["gpp_ann_PgCyr"].median())
    mme_gpp25 = float(mdf["gpp_25yr_cum_PgC"].median())
    mme_ct = float(mdf["c_tot_PgC"].median())
    mme_cr = float(mdf["c_rec_PgC"].median())
    mme_ctn = float(mdf["c_tot_norm_eq_yr"].median())
    mme_crn = float(mdf["c_rec_norm_eq_yr"].median())
    obs_ctn = obs_ctot / obs_gpp_ann_pgc
    obs_crn = obs_crec / obs_gpp_ann_pgc
    rows.append({
        "section": "D4a_Modern_GPP_Normalized_Deficit",
        "model_or_group": "CMIP6_10ESM_MME_Median",
        "period": "2000-2024",
        "n_dry_veg_pix": int(mdf["n_dry_veg_pix"].median()),
        "gpp_ann_PgCyr": mme_gpp,
        "gpp_25yr_cum_PgC": mme_gpp25,
        "c_tot_PgC": mme_ct,
        "c_rec_PgC": mme_cr,
        "c_tot_norm_eq_yr": mme_ctn,
        "c_rec_norm_eq_yr": mme_crn,
        "c_tot_pct_of_25yr_gpp": float(mdf["c_tot_pct_of_25yr_gpp"].median()),
        "c_rec_pct_of_25yr_gpp": float(mdf["c_rec_pct_of_25yr_gpp"].median()),
        "bias_c_tot_raw_pct": 100.0 * (mme_ct - obs_ctot) / obs_ctot,
        "bias_gpp_ann_pct": 100.0 * (mme_gpp - obs_gpp_ann_pgc) / obs_gpp_ann_pgc,
        "bias_c_tot_norm_pct": 100.0 * (mme_ctn - obs_ctn) / obs_ctn,
        "bias_c_rec_norm_pct": 100.0 * (mme_crn - obs_crn) / obs_crn,
        "notes": (
            f"IQR: GPP_ann={mdf['gpp_ann_PgCyr'].quantile(0.75)-mdf['gpp_ann_PgCyr'].quantile(0.25):.2f}, "
            f"C_tot_norm={mdf['c_tot_norm_eq_yr'].quantile(0.75)-mdf['c_tot_norm_eq_yr'].quantile(0.25):.3f} yr "
            f"({int((mdf['c_tot_norm_eq_yr'] < obs_ctn).sum())}/10 < OBS); "
            f"C_rec_norm={mdf['c_rec_norm_eq_yr'].quantile(0.75)-mdf['c_rec_norm_eq_yr'].quantile(0.25):.3f} yr "
            f"({int((mdf['c_rec_norm_eq_yr'] < obs_crn).sum())}/10 < OBS)"
        ),
    })

    # D4b: Compare Global Scalar OC vs Region-Specific OC Sum (6 regions & exhaustive 7-region partition)
    for tag, scen_lbl in [("ssp245_2071_2100", "SSP2-4.5 (2071-2100, n=5)"), ("ssp585_2071_2100", "SSP5-8.5 (2071-2100, n=10)")]:
        sids = sorted(glob_fut_ctot[tag].keys())
        glob_oc_vals = []
        reg7_oc_model_sums = []
        reg6_oc_model_sums = []
        reg6_globscalar_model_sums = []
        per_reg_regoc: Dict[str, List[float]] = {rn: [] for rn, _ in reg_masks_7}
        per_reg_globoc: Dict[str, List[float]] = {rn: [] for rn, _ in reg_masks_7}

        for sid in sids:
            sf_glob = obs_ctot / max(glob_mod_ctot[sid], 1e-6)
            glob_oc_vals.append(glob_fut_ctot[tag][sid] * sf_glob)
            s7, s6, s6_g = 0.0, 0.0, 0.0
            for idx_r, (rn, _) in enumerate(reg_masks_7):
                sf_r = obs_reg_ctot[rn] / max(reg_mod_ctot[sid][rn], 1e-4)
                v_reg_oc = reg_fut_ctot[tag][sid][rn] * sf_r
                v_glb_oc = reg_fut_ctot[tag][sid][rn] * sf_glob
                per_reg_regoc[rn].append(v_reg_oc)
                per_reg_globoc[rn].append(v_glb_oc)
                s7 += v_reg_oc
                if idx_r < 6:
                    s6 += v_reg_oc
                    s6_g += v_glb_oc
            reg7_oc_model_sums.append(s7)
            reg6_oc_model_sums.append(s6)
            reg6_globscalar_model_sums.append(s6_g)

        sum_7_reg_medians = sum(float(np.median(per_reg_regoc[rn])) for rn, _ in reg_masks_7)
        sum_6_reg_medians_regoc = sum(float(np.median(per_reg_regoc[rn])) for rn, _ in reg_masks)
        sum_6_reg_medians_glboc = sum(float(np.median(per_reg_globoc[rn])) for rn, _ in reg_masks)

        for method_lbl, arr_v, extra_note in [
            ("Global_Scalar_OC (Primary Main Text)", glob_oc_vals, "Headline global scalar OC: C_fut * (OBS_global / Mod_global)"),
            ("Exhaustive_7Region_Specific_OC_ModelSum", reg7_oc_model_sums, f"6 canonical regions + RoW each scaled by (OBS_reg / Mod_reg), summed per model; sum of 7 regional MME medians = {sum_7_reg_medians:.2f} Pg C"),
            ("SixCanonicalRegions_RegionSpecific_OC_ModelSum", reg6_oc_model_sums, f"6 canonical bounding boxes (covering {100*sum(obs_reg_ctot[r] for r,_ in reg_masks)/obs_ctot:.1f}% of global OBS C_tot); sum of 6 regional MME medians = {sum_6_reg_medians_regoc:.2f} Pg C"),
            ("SixCanonicalRegions_GlobalScalar_OC_ModelSum", reg6_globscalar_model_sums, f"Same 6 canonical boxes under global scalar OC (STable 11); sum of 6 regional MME medians = {sum_6_reg_medians_glboc:.2f} Pg C"),
        ]:
            a = np.asarray(arr_v, dtype=np.float64)
            q25, med, q75 = np.percentile(a, [25, 50, 75])
            rows.append({
                "section": "D4b_Regional_vs_Global_OC_Consistency",
                "model_or_group": method_lbl,
                "period": scen_lbl,
                "n_dry_veg_pix": len(sids),
                "gpp_ann_PgCyr": np.nan,
                "gpp_25yr_cum_PgC": np.nan,
                "c_tot_PgC": float(med),
                "c_rec_PgC": float(q75 - q25),  # store IQR here clearly noted
                "c_tot_norm_eq_yr": float(q25),
                "c_rec_norm_eq_yr": float(q75),
                "c_tot_pct_of_25yr_gpp": 100.0 * (float(med) - float(np.median(glob_oc_vals))) / float(np.median(glob_oc_vals)),
                "c_rec_pct_of_25yr_gpp": np.nan,
                "bias_c_tot_raw_pct": np.nan,
                "bias_gpp_ann_pct": np.nan,
                "bias_c_tot_norm_pct": np.nan,
                "bias_c_rec_norm_pct": np.nan,
                "notes": f"MME median={med:.2f} [IQR {q75-q25:.2f}; Q25={q25:.2f}, Q75={q75:.2f}] Pg C | {extra_note}",
            })
            logger.info("  [D4b] %-26s | %-46s | Med=%.2f [IQR %.2f] Pg C", scen_lbl, method_lbl, med, q75 - q25)

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_DIR / "stage25_d4_cmip6_gpp_norm_and_oc_comparison.csv", index=False)
    logger.info("[D4] Saved stage25_d4_cmip6_gpp_norm_and_oc_comparison.csv (%d rows)", len(out_df))
    return out_df


# ===========================================================================
# EXPERIMENT D5: Cross-Period First-Difference Coupling, SFig 7b & SFig 6 Bin 1
# ===========================================================================
def fetch_gee_era5land_epoch_climate(yr_start: int, yr_end: int, lats: np.ndarray, logger: logging.Logger) -> Dict[str, np.ndarray]:
    """Fetch ERA5-Land 12-month climatologies of tp (mm/mo), t2m (K), and monthly VPD (kPa) via GEE for [yr_start..yr_end]."""
    cache_f = CACHE_DIR / f"gee_era5land_clim_{yr_start}_{yr_end}_0p25.npz"
    if cache_f.exists():
        d = np.load(cache_f)
        return {k: d[k] for k in d.files}

    logger.info("[D5a] Fetching ERA5-Land %d-%d 0.25 deg climate summary via GEE...", yr_start, yr_end)
    ee.Initialize(project="weibei-dryland-research")
    ic = ee.ImageCollection("ECMWF/ERA5_LAND/MONTHLY_AGGR").filterDate(f"{yr_start:04d}-01-01", f"{yr_end + 1:04d}-01-01")

    def _add_vpd_tp(im: ee.Image) -> ee.Image:
        tc = im.select("temperature_2m").subtract(273.15)
        td = im.select("dewpoint_temperature_2m").subtract(273.15)
        es = tc.multiply(17.27).divide(tc.add(237.3)).exp().multiply(0.6108)
        ea = td.multiply(17.27).divide(td.add(237.3)).exp().multiply(0.6108)
        vpd = es.subtract(ea).max(0.0).rename("vpd_kpa")
        tp_mm = im.select("total_precipitation_sum").multiply(1000.0).rename("tp_mm")
        return im.select(["temperature_2m"]).addBands([tp_mm, vpd])

    ic_m = ic.map(_add_vpd_tp)
    # Build 1 (mean VPD) + 12 (monthly mean tp_mm) + 12 (monthly mean t2m_K) = 25 bands
    bands = [ic_m.select("vpd_kpa").mean().toFloat().rename("mean_vpd")]
    for mo in range(1, 13):
        sub_mo = ic_m.filter(ee.Filter.calendarRange(mo, mo, "month"))
        bands.append(sub_mo.select("tp_mm").mean().toFloat().rename(f"tp_m{mo:02d}"))
        bands.append(sub_mo.select("temperature_2m").mean().toFloat().rename(f"t2m_m{mo:02d}"))
    stack = ee.Image.cat(bands)

    full_arr = np.full((25, 540, 1440), np.nan, dtype=np.float32)
    for half, tx, c0, c1 in [(0, -180.0, 0, 720), (1, 0.0, 720, 1440)]:
        req = {
            "expression": stack,
            "fileFormat": "GEO_TIFF",
            "grid": {
                "dimensions": {"width": 720, "height": 540},
                "affineTransform": {
                    "scaleX": 0.25, "shearX": 0.0, "translateX": tx,
                    "shearY": 0.0, "scaleY": -0.25, "translateY": 75.0,
                },
                "crsCode": "EPSG:4326",
            },
        }
        raw = ee.data.computePixels(req)
        with rasterio.open(io.BytesIO(raw)) as src:
            arr_ns = src.read().astype(np.float32)
        full_arr[:, :, c0:c1] = arr_ns[:, ::-1, :]

    mean_vpd = full_arr[0]
    tp_12 = full_arr[1::2]   # (12, 540, 1440)
    t2m_12 = full_arr[2::2]  # (12, 540, 1440)
    ref_dates = pd.date_range("2001-01-01", "2001-12-01", freq="MS")
    pet_12 = p3.compute_oudin_pet_monthly(t2m_12, lats, ref_dates)
    ann_tp = np.sum(tp_12, axis=0)
    ann_pet = np.sum(pet_12, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        ai_oudin = np.where(ann_pet > 1e-6, ann_tp / ann_pet, np.nan).astype(np.float32)

    out = {"mean_vpd": mean_vpd, "ann_tp": ann_tp.astype(np.float32), "ann_pet": ann_pet.astype(np.float32), "ai_oudin": ai_oudin}
    np.savez_compressed(cache_f, **out)
    return out


def fit_diff_cluster_reg(df: pd.DataFrame, y_col: str, x_cols: List[str], standardize: bool = False) -> List[Dict[str, object]]:
    """5x5 deg (and 2x2 deg) spatial-cluster OLS for cross-period first-difference models."""
    sub = df.dropna(subset=[y_col, "lat", "lon"] + x_cols).copy()
    y = sub[y_col].values.astype(np.float64)
    X_raw = sub[x_cols].values.astype(np.float64)
    if standardize:
        y = (y - y.mean()) / max(y.std(ddof=1), 1e-9)
        X_raw = (X_raw - X_raw.mean(axis=0, keepdims=True)) / np.maximum(X_raw.std(axis=0, ddof=1, keepdims=True), 1e-9)
    X = np.column_stack([np.ones(len(sub)), X_raw])
    cl5 = make_cluster_ids(sub["lat"].values, sub["lon"].values, 5.0)
    cl2 = make_cluster_ids(sub["lat"].values, sub["lon"].values, 2.0)
    r5 = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": cl5})
    r2 = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": cl2})
    out = []
    for idx, xc in enumerate(x_cols, start=1):
        out.append({
            "predictor": xc,
            "scale": "Standardized_Beta" if standardize else "Physical_Slope",
            "n_pixels": int(len(sub)),
            "n_clusters_5deg": int(len(np.unique(cl5))),
            "coef": float(r5.params[idx]),
            "se_cl5": float(r5.bse[idx]),
            "ci95_low": float(r5.params[idx] - 1.96 * r5.bse[idx]),
            "ci95_high": float(r5.params[idx] + 1.96 * r5.bse[idx]),
            "p_cl5": float(r5.pvalues[idx]),
            "p_cl2": float(r2.pvalues[idx]),
            "r2": float(r5.rsquared),
        })
    return out


def run_d5_experiments(logger: logging.Logger) -> Tuple[pd.DataFrame, pd.DataFrame]:
    logger.info("=" * 96)
    logger.info("EXPERIMENT D5: Cross-Period First-Difference Coupling, SFig. 7b & SFig. 6 Bin 1 Audits")
    logger.info("=" * 96)

    with nc4.Dataset(METRICS_NC, "r") as ds:
        lats = np.asarray(ds.variables["lat"][:], dtype=np.float64)
        lons = np.asarray(ds.variables["lon"][:], dtype=np.float64)
        ai = _read_2d(ds, "aridity_index_oudin")
        mgpp = _read_2d(ds, "mean_annual_gpp")
        crop = _read_2d(ds, "crop_pct")
        tau_2d = _read_2d(ds, "gleam_root_tau")
        ngs_2d = _read_2d(ds, "active_gs_months")
        pft_2d = _read_2d(ds, "pft_group")
        sev_p90_2d = _read_2d(ds, "sev_rec_p90")
        sev_res_2d = _read_2d(ds, "sev_res_mean")
        sev_rec_2d = _read_2d(ds, "sev_rec_mean")
        sev_ext6_2d = _read_2d(ds, "sev_ext6_frac")
        mild_res_2d = _read_2d(ds, "mild_res_mean")
        mild_ext6_2d = _read_2d(ds, "mild_ext6_frac")

    dry_nat_2d = (
        np.isfinite(ai) & (ai < AI_DRYLAND_THRESH)
        & np.isfinite(mgpp) & (mgpp >= MIN_ANNUAL_GPP)
        & np.isfinite(crop) & (crop <= CROP_NATURAL_MAX)
    )
    vr, vc = np.where(dry_nat_2d)
    n_pix = len(vr)

    rows: List[Dict[str, object]] = []

    # -----------------------------------------------------------------------
    # D5a-1: Symmetric 22-year Epochs (1980-2001 vs 2003-2024)
    # -----------------------------------------------------------------------
    logger.info("[D5a-1] Computing symmetric 22-yr first differences (1980-2001 vs 2003-2024)...")
    sm_e1, mo_e1 = load_gleam_window_pixels(GLEAM_SMRZ_DIR, "SMrz", 1980, 2001, lats, lons, vr, vc)
    _, z_e1 = detrend_deseason_2d(sm_e1, mo_e1)
    _, _, tau_e1 = compute_tau_from_z(z_e1, min_pairs=35)
    del sm_e1, z_e1

    sm_e2, mo_e2 = load_gleam_window_pixels(GLEAM_SMRZ_DIR, "SMrz", 2003, 2024, lats, lons, vr, vc)
    _, z_e2 = detrend_deseason_2d(sm_e2, mo_e2)
    _, _, tau_e2 = compute_tau_from_z(z_e2, min_pairs=35)
    del sm_e2, z_e2

    et_e1, _ = load_gleam_window_pixels(GLEAM_ET_DIR, "Et", 1980, 2001, lats, lons, vr, vc)
    et_ann_1 = np.nanmean(et_e1, axis=1) * 12.0  # mm yr-1
    del et_e1

    et_e2, _ = load_gleam_window_pixels(GLEAM_ET_DIR, "Et", 2003, 2024, lats, lons, vr, vc)
    et_ann_2 = np.nanmean(et_e2, axis=1) * 12.0  # mm yr-1
    del et_e2
    gc.collect()

    clim_8001 = fetch_gee_era5land_epoch_climate(1980, 2001, lats, logger)
    clim_0324 = fetch_gee_era5land_epoch_climate(2003, 2024, lats, logger)

    df_22 = pd.DataFrame({
        "lat": lats[vr],
        "lon": lons[vc],
        "tau_1": np.where((tau_e1 > 0) & (tau_e1 <= 36.0), tau_e1, np.nan),
        "tau_2": np.where((tau_e2 > 0) & (tau_e2 <= 36.0), tau_e2, np.nan),
        "delta_Et_mmyr": (et_ann_2 - et_ann_1).astype(np.float64),
        "delta_P_mmyr": (clim_0324["ann_tp"][vr, vc] - clim_8001["ann_tp"][vr, vc]).astype(np.float64),
        "delta_VPD_kPa": (clim_0324["mean_vpd"][vr, vc] - clim_8001["mean_vpd"][vr, vc]).astype(np.float64),
        "delta_AI_oudin": (clim_0324["ai_oudin"][vr, vc] - clim_8001["ai_oudin"][vr, vc]).astype(np.float64),
    })
    df_22["delta_tau_mo"] = df_22["tau_2"] - df_22["tau_1"]
    # Also <= 24 mo capped version
    df_22_24 = df_22[(df_22["tau_1"] <= 24.0) & (df_22["tau_2"] <= 24.0)].copy()

    for sub_lbl, sdf in [("Cap36mo", df_22), ("Cap24mo", df_22_24)]:
        for m_lbl, xcols in [
            ("Bivariate_dEt_to_dTau", ["delta_Et_mmyr"]),
            ("Multivariate_dEt_dP_dVPD_dAI_to_dTau", ["delta_Et_mmyr", "delta_P_mmyr", "delta_VPD_kPa", "delta_AI_oudin"]),
        ]:
            for std_flag in (False, True):
                for r in fit_diff_cluster_reg(sdf, "delta_tau_mo", xcols, standardize=std_flag):
                    rows.append({
                        "section": "D5a_EpochDiff_1980_2001_vs_2003_2024",
                        "model": f"{m_lbl}_{sub_lbl}",
                        "dependent_var": "delta_tau_mo",
                        **r,
                        "notes": "Symmetric 22-yr epochs (GLEAM v4.3a SMrz & Et + ERA5-Land P, VPD, AI_oudin)",
                    })

    # -----------------------------------------------------------------------
    # D5a-2: Symmetric 12-year Satellite Epochs (2001-2012 vs 2013-2024)
    # -----------------------------------------------------------------------
    logger.info("[D5a-2] Computing symmetric 12-yr first differences (2001-2012 vs 2013-2024)...")
    t_300 = pd.date_range("2000-01-01", "2024-12-01", freq="MS")
    idx_0112 = np.where((t_300.year >= 2001) & (t_300.year <= 2012))[0]  # 144 mo
    idx_1324 = np.where((t_300.year >= 2013) & (t_300.year <= 2024))[0]  # 144 mo

    gpp_300 = np.empty((n_pix, 300), dtype=np.float32)
    et_300 = np.empty((n_pix, 300), dtype=np.float32)
    sm_300 = np.empty((n_pix, 300), dtype=np.float32)
    tp_300 = np.empty((n_pix, 300), dtype=np.float32)
    t2_300 = np.empty((n_pix, 300), dtype=np.float32)
    d2_300 = np.empty((n_pix, 300), dtype=np.float32)
    spei_298 = np.empty((n_pix, 298), dtype=np.float32)

    with nc4.Dataset(ALIGNED_NC, "r") as ds:
        vg, vet, vsm, vtp, vt2, vd2, vsp = (
            ds.variables["gpp"], ds.variables["gleam_et"], ds.variables["gleam_smrz"],
            ds.variables["tp"], ds.variables["t2m"], ds.variables["d2m"], ds.variables["spei3"],
        )
        for t in range(300):
            gpp_300[:, t] = np.ma.filled(vg[t, :, :], np.nan).astype(np.float32)[vr, vc]
            et_300[:, t] = np.ma.filled(vet[t, :, :], np.nan).astype(np.float32)[vr, vc]
            sm_300[:, t] = np.ma.filled(vsm[t, :, :], np.nan).astype(np.float32)[vr, vc]
            tp_300[:, t] = np.ma.filled(vtp[t, :, :], np.nan).astype(np.float32)[vr, vc]
            t2_300[:, t] = np.ma.filled(vt2[t, :, :], np.nan).astype(np.float32)[vr, vc]
            d2_300[:, t] = np.ma.filled(vd2[t, :, :], np.nan).astype(np.float32)[vr, vc]
            if t >= 2:
                spei_298[:, t - 2] = np.ma.filled(vsp[t, :, :], np.nan).astype(np.float32)[vr, vc]

    tc_300 = t2_300 - 273.15
    td_300 = d2_300 - 273.15
    vpd_300 = np.maximum(0.6108 * np.exp(17.27 * tc_300 / (tc_300 + 237.3)) - 0.6108 * np.exp(17.27 * td_300 / (td_300 + 237.3)), 0.0)
    t2m_mean_K = np.nanmean(t2_300, axis=1)

    # Oudin PET per pixel for 2001-2012 vs 2013-2024
    # Compute extraterrestrial radiation Re for the 300 timestamps at unique latitudes
    pet_all_lats = p3.compute_oudin_pet_monthly(np.zeros((300, len(lats), 1), dtype=np.float32) + 293.15, lats, t_300)[:, :, 0]
    # Note: Oudin PET is Re/(2.45) * max(Tc+5, 0)/100 * N_days; ratio at Tc=20 is (Tc+5)/25
    re_factor = pet_all_lats[:, vr].T / 25.0  # (n_pix, 300)
    pet_300 = re_factor * np.maximum(tc_300 + 5.0, 0.0)

    _, z_s1 = detrend_deseason_2d(sm_300[:, idx_0112], t_300[idx_0112].month.values)
    _, _, tau_s1 = compute_tau_from_z(z_s1, min_pairs=35)
    _, z_s2 = detrend_deseason_2d(sm_300[:, idx_1324], t_300[idx_1324].month.values)
    _, _, tau_s2 = compute_tau_from_z(z_s2, min_pairs=35)
    del z_s1, z_s2

    ai_s1 = np.nanmean(tp_300[:, idx_0112], axis=1) / np.maximum(np.nanmean(pet_300[:, idx_0112], axis=1), 1e-6)
    ai_s2 = np.nanmean(tp_300[:, idx_1324], axis=1) / np.maximum(np.nanmean(pet_300[:, idx_1324], axis=1), 1e-6)

    df_12 = pd.DataFrame({
        "lat": lats[vr],
        "lon": lons[vc],
        "tau_1": np.where((tau_s1 > 0) & (tau_s1 <= 36.0), tau_s1, np.nan),
        "tau_2": np.where((tau_s2 > 0) & (tau_s2 <= 36.0), tau_s2, np.nan),
        "delta_GPP_gCm2yr": (np.nanmean(gpp_300[:, idx_1324], axis=1) - np.nanmean(gpp_300[:, idx_0112], axis=1)) * 12.0,
        "delta_Et_mmyr": (np.nanmean(et_300[:, idx_1324], axis=1) - np.nanmean(et_300[:, idx_0112], axis=1)) * 12.0,
        "delta_P_mmyr": (np.nanmean(tp_300[:, idx_1324], axis=1) - np.nanmean(tp_300[:, idx_0112], axis=1)) * 12.0,
        "delta_VPD_kPa": np.nanmean(vpd_300[:, idx_1324], axis=1) - np.nanmean(vpd_300[:, idx_0112], axis=1),
        "delta_AI_oudin": ai_s2 - ai_s1,
    })
    df_12["delta_tau_mo"] = df_12["tau_2"] - df_12["tau_1"]

    for dep_col, m_lbl, xcols in [
        ("delta_Et_mmyr", "Path1_dGPP_to_dEt_MetControlled", ["delta_GPP_gCm2yr", "delta_P_mmyr", "delta_VPD_kPa", "delta_AI_oudin"]),
        ("delta_tau_mo", "Path2_dEt_to_dTau_Bivariate", ["delta_Et_mmyr"]),
        ("delta_tau_mo", "Path2_dEt_dGPP_MetControlled_to_dTau", ["delta_Et_mmyr", "delta_GPP_gCm2yr", "delta_P_mmyr", "delta_VPD_kPa", "delta_AI_oudin"]),
    ]:
        for std_flag in (False, True):
            for r in fit_diff_cluster_reg(df_12, dep_col, xcols, standardize=std_flag):
                rows.append({
                    "section": "D5a_EpochDiff_2001_2012_vs_2013_2024",
                    "model": m_lbl,
                    "dependent_var": dep_col,
                    **r,
                    "notes": "Symmetric 12-yr satellite epochs (GOSIF GPP + GLEAM Et/SMrz + ERA5-Land met)",
                })

    del et_300, tp_300, t2_300, d2_300, tc_300, td_300, vpd_300, pet_300
    gc.collect()

    # -----------------------------------------------------------------------
    # D5b & D5c: SFig. 7b Mild vs Severe Ext6 Audit AND SFig. 6 Bin 1 Long-Tail Audit
    # -----------------------------------------------------------------------
    logger.info("[D5b/D5c] Auditing SFig. 7b Mild/Short Ext6 inversion & SFig. 6 Bin 1 long-tail composition...")
    gpp_298 = gpp_300[:, 2:]
    sm_298 = sm_300[:, 2:]
    mo_298 = t_300[2:].month.values
    n_t = 298

    clim_gpp = np.full((n_pix, 12), np.nan, dtype=np.float64)
    for mo in range(1, 13):
        mi = np.where(mo_298 == mo)[0]
        with np.errstate(invalid="ignore"):
            clim_gpp[:, mo - 1] = np.nanmean(gpp_298[:, mi], axis=1)
    pk_gpp = np.nanmax(clim_gpp, axis=1)
    gs_mo = (clim_gpp >= GS_REL_PEAK_THRESH * pk_gpp[:, None]) & (clim_gpp >= GS_ABS_GPP_THRESH)
    _, gpp_z = detrend_deseason_2d(gpp_298, mo_298)
    _, sm_z = detrend_deseason_2d(sm_298, mo_298)
    del gpp_300, sm_300, gpp_298, sm_298
    gc.collect()

    tau_pix = tau_2d[vr, vc]
    ai_pix = ai[vr, vc]
    ngs_pix = ngs_2d[vr, vc]
    pft_pix = pft_2d[vr, vc]

    # Exact sextile edges matching analyze_global_phase2.py (global_phase2_gleam_tau_bins_dryland_natural.csv)
    valid_bin_pix = (
        np.isfinite(tau_pix) & (tau_pix > 0)
        & np.isfinite(sev_res_2d[vr, vc]) & np.isfinite(sev_rec_2d[vr, vc])
        & np.isfinite(sev_p90_2d[vr, vc]) & np.isfinite(sev_ext6_2d[vr, vc])
    )
    bin6_pix = np.full(n_pix, -1, dtype=np.int32)
    bin6_pix[valid_bin_pix] = pd.qcut(tau_pix[valid_bin_pix], q=6, labels=False, duplicates="drop").astype(np.int32)

    # Also event-weighted sextile edges matching phase2b2_hydro_bio_decomp_bins.csv (SFig. 6)
    # Track all meteorological droughts (dur >= 2, active-GS peak) with and without GPP<-0.5 filter,
    # comparing UNTRUNCATED recovery vs TRUNCATED-at-next-drought-onset recovery!
    pix_mild_ext6_untrunc = np.full(n_pix, np.nan, dtype=np.float64)
    pix_sev_ext6_untrunc = np.full(n_pix, np.nan, dtype=np.float64)
    pix_mild_ext6_trunc = np.full(n_pix, np.nan, dtype=np.float64)
    pix_sev_ext6_trunc = np.full(n_pix, np.nan, dtype=np.float64)
    pix_mild_puremet_ext6_trunc = np.full(n_pix, np.nan, dtype=np.float64)
    pix_sev_puremet_ext6_trunc = np.full(n_pix, np.nan, dtype=np.float64)
    pix_mild_puremet_res = np.full(n_pix, np.nan, dtype=np.float64)
    pix_sev_puremet_res = np.full(n_pix, np.nan, dtype=np.float64)
    pix_mild_rec_trunc = np.full(n_pix, np.nan, dtype=np.float64)
    pix_sev_rec_trunc = np.full(n_pix, np.nan, dtype=np.float64)
    pix_mild_p90_trunc = np.full(n_pix, np.nan, dtype=np.float64)
    pix_sev_p90_trunc = np.full(n_pix, np.nan, dtype=np.float64)

    # Counters for WHY mild untruncated Ext6 was inflated:
    mild_ext6_total_ev = 0
    mild_ext6_swallowed_next_drought = 0
    mild_ext6_started_in_prior_unrec_gpp = 0
    mild_puremet_total_ev = 0
    mild_stressed_total_ev = 0
    sev_puremet_total_ev = 0
    sev_stressed_total_ev = 0

    # Store all severe ecological events for SFig. 6 Bin 1 long-tail diagnosis
    sev_ev_list = []

    for i in range(n_pix):
        sp = spei_298[i]
        gz = gpp_z[i]
        sz = sm_z[i]
        gs = gs_mo[i]
        if (np.isfinite(sp).sum() < MIN_VALID_MONTHS) or (np.isfinite(gz).sum() < MIN_VALID_MONTHS) or (not gs.any()):
            continue
        is_gs = gs[mo_298 - 1]
        in_dr = np.isfinite(sp) & (sp < DROUGHT_SPEI_THRESH)

        # Pass 1: all pure meteorological droughts (dur >= 2, peak in active GS)
        met_evs = []
        t = 0
        while t < n_t:
            if in_dr[t]:
                ts = t
                while t < n_t and in_dr[t]:
                    t += 1
                te = t - 1
                dur = te - ts + 1
                if dur < DROUGHT_MIN_MONTHS:
                    continue
                sw = sp[ts : te + 1]
                gw = gz[ts : te + 1]
                if not np.isfinite(gw).any():
                    continue
                pk_rel = int(np.nanargmin(sw))
                if not is_gs[ts + pk_rel]:
                    continue
                min_g = float(np.nanmin(gw))
                pk_sp = float(sw[pk_rel])
                is_sev = (dur >= SEVERE_MIN_DURATION) or (pk_sp < SEVERE_PEAK_SPEI)
                me = -1
                for k in range(te + 1, n_t):
                    if np.isfinite(sp[k]) and sp[k] >= DROUGHT_END_SPEI_THRESH:
                        me = k
                        break
                met_evs.append((ts, te, me, dur, pk_sp, min_g, is_sev))
            else:
                t += 1

        # Evaluate untruncated vs truncated-at-next-drought recovery
        m_u, s_u, m_t, s_t = [], [], [], []
        m_rt, s_rt = [], []
        mp_t, sp_t_l, mp_res, sp_res = [], [], [], []

        prev_eco_rec_end = -1
        # Also extract eco-filtered subset (min_g < -0.5) to know next eco-drought onset
        eco_evs = [ev for ev in met_evs if ev[5] < STRESS_THRESH]

        # Pure-met truncated at next pure-met drought onset
        for idx_m, (ts, te, me, dur, pk_sp, min_g, is_sev) in enumerate(met_evs):
            if is_sev:
                sev_puremet_total_ev += 1
                sp_res.append(min_g)
            else:
                mild_puremet_total_ev += 1
                mp_res.append(min_g)
            nxt_ts = met_evs[idx_m + 1][0] if (idx_m + 1 < len(met_evs)) else n_t
            if min_g >= RECOVERY_THRESH:
                rec_pm = 0.0
            elif me < 0 or me >= nxt_ts:
                rec_pm = float(np.sum(is_gs[te + 1 : nxt_ts])) if nxt_ts > te + 1 else 0.0
                rec_pm = min(rec_pm, float(MAX_GS_RECOVERY))
            else:
                gc_c = 0
                for k in range(me, nxt_ts):
                    if not is_gs[k]:
                        continue
                    if np.isfinite(gz[k]) and gz[k] >= RECOVERY_THRESH:
                        break
                    gc_c += 1
                    if gc_c >= MAX_GS_RECOVERY:
                        break
                rec_pm = float(min(gc_c, MAX_GS_RECOVERY))
            if is_sev:
                sp_t_l.append(rec_pm >= 6.0)
            else:
                mp_t.append(rec_pm >= 6.0)

        # Eco-droughts (min_g < -0.5): untruncated vs truncated at next drought onset (nxt_met_ts)
        # Build lookup from ts -> next met drought onset
        ts_to_next_met = {
            met_evs[j][0]: (met_evs[j + 1][0] if j + 1 < len(met_evs) else n_t)
            for j in range(len(met_evs))
        }

        for idx_e, (ts, te, me, dur, pk_sp, min_g, is_sev) in enumerate(eco_evs):
            if is_sev:
                sev_stressed_total_ev += 1
            else:
                mild_stressed_total_ev += 1

            # 1) Untruncated recovery (exact calc_smm_global.py logic)
            if me < 0:
                rec_u = float(MAX_GS_RECOVERY)
                rec_end_k = n_t
                cens_u = 1
            else:
                gc_c = 0
                rec_end_k = n_t
                cens_u = 1
                found = False
                for k in range(me, n_t):
                    if not is_gs[k]:
                        continue
                    if np.isfinite(gz[k]) and gz[k] >= RECOVERY_THRESH:
                        rec_u = float(gc_c)
                        rec_end_k = k
                        cens_u = 0
                        found = True
                        break
                    gc_c += 1
                    if gc_c >= MAX_GS_RECOVERY:
                        rec_u = float(MAX_GS_RECOVERY)
                        rec_end_k = k
                        cens_u = 1
                        found = True
                        break
                if not found:
                    rec_u = float(min(gc_c, MAX_GS_RECOVERY))
                    cens_u = 1

            # 2) Truncated at next meteorological drought onset (deduplicated non-overlapping recovery)
            nxt_ts = ts_to_next_met[ts]
            if me < 0:
                rec_tr = float(min(int(np.sum(is_gs[te + 1 : nxt_ts])), MAX_GS_RECOVERY)) if nxt_ts > te + 1 else 0.0
            elif me >= nxt_ts:
                rec_tr = 0.0
            else:
                gc_c = 0
                for k in range(me, nxt_ts):
                    if not is_gs[k]:
                        continue
                    if np.isfinite(gz[k]) and gz[k] >= RECOVERY_THRESH:
                        break
                    gc_c += 1
                    if gc_c >= MAX_GS_RECOVERY:
                        break
                rec_tr = float(min(gc_c, MAX_GS_RECOVERY))

            if is_sev:
                s_u.append(rec_u >= 6.0)
                s_t.append(rec_tr >= 6.0)
                s_rt.append(rec_tr)
                # Also compute T_hydro_raw for SFig. 6 Bin 1 audit
                if np.isfinite(tau_pix[i]) and tau_pix[i] > 0:
                    if me < 0:
                        thr_u = float(MAX_GS_RECOVERY)
                        cens_h = 1
                    else:
                        gh_c = 0
                        cens_h = 1
                        fh = False
                        for k in range(me, n_t):
                            if not is_gs[k]:
                                continue
                            if np.isfinite(sz[k]) and sz[k] >= RECOVERY_THRESH:
                                thr_u = float(gh_c)
                                cens_h = 0
                                fh = True
                                break
                            gh_c += 1
                            if gh_c >= MAX_GS_RECOVERY:
                                thr_u = float(MAX_GS_RECOVERY)
                                cens_h = 1
                                fh = True
                                break
                        if not fh:
                            thr_u = float(min(gh_c, MAX_GS_RECOVERY))
                            cens_h = 1
                    sev_ev_list.append((
                        i, float(tau_pix[i]), rec_u, thr_u, cens_u, cens_h,
                        float(ai_pix[i]), float(t2m_mean_K[i]), float(ngs_pix[i]), int(pft_pix[i]),
                    ))
            else:
                m_u.append(rec_u >= 6.0)
                m_t.append(rec_tr >= 6.0)
                m_rt.append(rec_tr)
                if rec_u >= 6.0:
                    mild_ext6_total_ev += 1
                    if rec_end_k > nxt_ts:
                        mild_ext6_swallowed_next_drought += 1
                    if ts <= prev_eco_rec_end or (ts > 0 and np.isfinite(gz[ts - 1]) and gz[ts - 1] < -0.5):
                        mild_ext6_started_in_prior_unrec_gpp += 1

            prev_eco_rec_end = max(prev_eco_rec_end, rec_end_k)

        if m_u:
            pix_mild_ext6_untrunc[i] = 100.0 * float(np.mean(m_u))
            pix_mild_ext6_trunc[i] = 100.0 * float(np.mean(m_t))
            pix_mild_rec_trunc[i] = float(np.mean(m_rt))
            pix_mild_p90_trunc[i] = float(np.percentile(m_rt, 90))
        if s_u:
            pix_sev_ext6_untrunc[i] = 100.0 * float(np.mean(s_u))
            pix_sev_ext6_trunc[i] = 100.0 * float(np.mean(s_t))
            pix_sev_rec_trunc[i] = float(np.mean(s_rt))
            pix_sev_p90_trunc[i] = float(np.percentile(s_rt, 90))
        if mp_t:
            pix_mild_puremet_ext6_trunc[i] = 100.0 * float(np.mean(mp_t))
            pix_mild_puremet_res[i] = float(np.mean(mp_res))
        if sp_t_l:
            pix_sev_puremet_ext6_trunc[i] = 100.0 * float(np.mean(sp_t_l))
            pix_sev_puremet_res[i] = float(np.mean(sp_res))

    # Build 6-bin SFig 7b audit table
    sfig7_rows = []
    for b in range(6):
        mb = bin6_pix == b
        sfig7_rows.append({
            "bin": b + 1,
            "n_pixels": int(mb.sum()),
            "tau_mean": float(np.nanmean(tau_pix[mb])),
            "sev_res_eco": float(np.nanmean(sev_res_2d[vr, vc][mb])),
            "mild_res_eco": float(np.nanmean(mild_res_2d[vr, vc][mb])),
            "sev_res_puremet": float(np.nanmean(pix_sev_puremet_res[mb])),
            "mild_res_puremet": float(np.nanmean(pix_mild_puremet_res[mb])),
            "sev_ext6_untrunc_pct": float(np.nanmean(pix_sev_ext6_untrunc[mb])),
            "mild_ext6_untrunc_pct": float(np.nanmean(pix_mild_ext6_untrunc[mb])),
            "sev_ext6_trunc_dedup_pct": float(np.nanmean(pix_sev_ext6_trunc[mb])),
            "mild_ext6_trunc_dedup_pct": float(np.nanmean(pix_mild_ext6_trunc[mb])),
            "sev_ext6_puremet_trunc_pct": float(np.nanmean(pix_sev_puremet_ext6_trunc[mb])),
            "mild_ext6_puremet_trunc_pct": float(np.nanmean(pix_mild_puremet_ext6_trunc[mb])),
            "sev_rec_mean_trunc_gs_mo": float(np.nanmean(pix_sev_rec_trunc[mb])),
            "mild_rec_mean_trunc_gs_mo": float(np.nanmean(pix_mild_rec_trunc[mb])),
            "sev_p90_trunc_gs_mo": float(np.nanmean(pix_sev_p90_trunc[mb])),
            "mild_p90_trunc_gs_mo": float(np.nanmean(pix_mild_p90_trunc[mb])),
        })
    df_sfig7 = pd.DataFrame(sfig7_rows)
    df_sfig7.to_csv(OUT_DIR / "stage25_d5b_sfig7_mild_vs_severe_bins.csv", index=False)

    swallow_pct = 100.0 * mild_ext6_swallowed_next_drought / max(mild_ext6_total_ev, 1)
    prior_unrec_pct = 100.0 * mild_ext6_started_in_prior_unrec_gpp / max(mild_ext6_total_ev, 1)
    mild_stress_rate = 100.0 * mild_stressed_total_ev / max(mild_puremet_total_ev, 1)
    sev_stress_rate = 100.0 * sev_stressed_total_ev / max(sev_puremet_total_ev, 1)
    logger.info("[D5b] Mild Ext6 Diagnosis: %.1f%% (%d/%d) of untruncated Mild Ext6 events swallowed a subsequent drought before GPP>=0; "
                "%.1f%% started inside a pre-existing depressed GPP legacy state! (GPP<-0.5 pass rate: Mild=%.1f%% vs Severe=%.1f%%)",
                swallow_pct, mild_ext6_swallowed_next_drought, mild_ext6_total_ev, prior_unrec_pct, mild_stress_rate, sev_stress_rate)
    logger.info("[D5b] SFig 7b 6-bin summary:\n%s", df_sfig7[[
        "bin", "tau_mean", "sev_ext6_untrunc_pct", "mild_ext6_untrunc_pct",
        "sev_ext6_trunc_dedup_pct", "mild_ext6_trunc_dedup_pct",
        "sev_ext6_puremet_trunc_pct", "mild_ext6_puremet_trunc_pct"
    ]].to_string(index=False))

    rows.append({
        "section": "D5b_SFig7b_Mild_Ext6_Mechanism_Summary",
        "model": "Mild_vs_Severe_Truncation_and_Selection_Audit",
        "dependent_var": "mild_ext6_pct",
        "predictor": "Truncation_at_Next_Drought_&_Conditioning",
        "scale": "Percentage",
        "n_pixels": int(valid_bin_pix.sum()),
        "n_clusters_5deg": 346,
        "coef": swallow_pct,
        "se_cl5": prior_unrec_pct,
        "ci95_low": mild_stress_rate,
        "ci95_high": sev_stress_rate,
        "p_cl5": np.nan,
        "p_cl2": np.nan,
        "r2": np.nan,
        "notes": (
            f"{swallow_pct:.1f}% of untruncated Mild Ext6 events overlapped/swallowed a subsequent drought; "
            f"{prior_unrec_pct:.1f}% initiated in pre-existing unrecovered GPP (< -0.5 SD or active prior recovery); "
            f"GPP<-0.5 stress pass rate = {mild_stress_rate:.1f}% for mild vs {sev_stress_rate:.1f}% for severe met droughts."
        ),
    })

    # D5c: SFig. 6 Bin 1 Long-Tail (n = 3,808) Diagnostic
    sev_df = pd.DataFrame(sev_ev_list, columns=[
        "pix", "tau", "t_tot", "t_hyd_raw", "cens_tot", "cens_hyd", "ai", "t2m_K", "ngs", "pft",
    ])
    sev_df["ev_bin6"] = pd.qcut(sev_df["tau"], q=6, labels=False, duplicates="drop")
    p90_tail = sev_df[sev_df["t_tot"] >= 9.0].copy()
    for b in range(6):
        gb = p90_tail[p90_tail["ev_bin6"] == b]
        nb = len(gb)
        all_b = sev_df[sev_df["ev_bin6"] == b]
        cens24_pct = 100.0 * float((gb["t_tot"] >= 24.0).mean())
        hyd_cens24_pct = 100.0 * float((gb["t_hyd_raw"] >= 24.0).mean())
        hyper_arid_10 = 100.0 * float((gb["ai"] < 0.10).mean())
        arid_20 = 100.0 * float((gb["ai"] < 0.20).mean())
        cold_0C = 100.0 * float((gb["t2m_K"] <= 273.15).mean())
        cold_5C = 100.0 * float((gb["t2m_K"] <= 278.15).mean())
        short_gs = 100.0 * float((gb["ngs"] <= 5.0).mean())
        tail_rate = 100.0 * nb / max(len(all_b), 1)
        rows.append({
            "section": "D5c_SFig6_LongTail_P90_Bin_Diagnosis",
            "model": f"Event_Sextile_Bin{b+1}",
            "dependent_var": "T_total_P90_tail_mean",
            "predictor": f"tau_mean={gb['tau'].mean():.2f}mo",
            "scale": "GS_months_and_Shares",
            "n_pixels": nb,
            "n_clusters_5deg": int(len(all_b)),
            "coef": float(gb["t_tot"].mean()),
            "se_cl5": cens24_pct,
            "ci95_low": hyper_arid_10,
            "ci95_high": arid_20,
            "p_cl5": cold_0C,
            "p_cl2": short_gs,
            "r2": tail_rate / 100.0,
            "notes": (
                f"Bin {b+1}: n_tail={nb} ({tail_rate:.2f}% of {len(all_b)} events), T_tot={gb['t_tot'].mean():.2f}, "
                f"T_tot==24mo_cens={cens24_pct:.1f}% (T_hyd_raw==24={hyd_cens24_pct:.1f}%), "
                f"AI<0.10={hyper_arid_10:.1f}%, AI<0.20={arid_20:.1f}%, T2m<=0C={cold_0C:.1f}% (<=5C={cold_5C:.1f}%), NGS<=5mo={short_gs:.1f}%"
            ),
        })
        logger.info("  [D5c] SFig.6 P90 Tail %s", rows[-1]["notes"])

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_DIR / "stage25_d5_epoch_diff_sfig7_sfig6_audit.csv", index=False)
    logger.info("[D5] Saved stage25_d5_epoch_diff_sfig7_sfig6_audit.csv (%d rows)", len(out_df))
    return out_df, df_sfig7


def write_defense_report(
    d12: pd.DataFrame, d3: pd.DataFrame, d4: pd.DataFrame, d5: pd.DataFrame, sfig7: pd.DataFrame
) -> None:
    lines = [
        "# Stage 25 — Final Pre-Submission Referee Defense & Consistency Closure Report",
        "",
        "All statistical quantities below are computed directly from raw/processed NetCDF, GeoTIFF, GEE ERA5-Land, and Pangeo CMIP6 Zarr archives via `src/audit_v71/run_stage25_referee_defense.py`.",
        "",
        "---",
        "",
        "## 1. Experiment D1 & D2: Breaking GLEAM VOD Circularity, PFT Fixed Effects & Phenology ($N_{\\mathrm{GS}}$) Controls",
        d12[d12["target"].isin(["sev_res_mean", "sev_rec_mean", "sev_rec_p90", "sev_ext6_frac", "p90_div_NGS_yr"])][
            ["experiment", "product", "tau_predictor", "covariate_spec", "target", "n_pixels", "coef", "se_cl5", "p_cl5"]
        ].to_markdown(index=False),
        "",
        "---",
        "",
        "## 2. Experiment D3: Compound Memory Ratchet — $C_{\\mathrm{new}}$ vs. $C_{\\mathrm{legacy}}$ Interaction & Matching Diagnosis",
        "### 2.1 Spatial-FE Continuous Interaction ($\\beta_3$) & High/Low Regime Split",
        d3[d3["section"] == "D3a_Outcome_Decomposition_FE"][
            ["panel", "estimator", "regime", "target", "n_events", "coef", "se_cl5", "p_cl5"]
        ].to_markdown(index=False),
        "",
        "### 2.2 Matching vs. Spatial-FE Difference Diagnosis",
        d3[(d3["section"] == "D3b_Matching_Diagnosis") & (d3["target"] == "C_tot_gCm2")][
            ["estimator", "regime", "n_events", "coef", "se_cl5", "p_cl5", "diag_note"]
        ].to_markdown(index=False),
        "",
        "---",
        "",
        "## 3. Experiment D4: CMIP6 Annual GPP Normalized Deficits & Regional vs. Global Scalar OC",
        "### 3.1 Modern (2000–2024) Raw vs. Annual-GPP-Normalized Deficits ($1.0^\\circ$)",
        d4[d4["section"] == "D4a_Modern_GPP_Normalized_Deficit"][
            ["model_or_group", "n_dry_veg_pix", "gpp_ann_PgCyr", "c_tot_PgC", "c_tot_norm_eq_yr", "c_tot_pct_of_25yr_gpp",
             "c_rec_norm_eq_yr", "bias_gpp_ann_pct", "bias_c_tot_raw_pct", "bias_c_tot_norm_pct", "bias_c_rec_norm_pct"]
        ].to_markdown(index=False),
        "",
        "### 3.2 Regional vs. Global Scalar Observational Constraint Consistency",
        d4[d4["section"] == "D4b_Regional_vs_Global_OC_Consistency"][
            ["period", "model_or_group", "c_tot_PgC", "c_tot_pct_of_25yr_gpp", "notes"]
        ].to_markdown(index=False),
        "",
        "---",
        "",
        "## 4. Experiment D5: Cross-Period First-Difference Coupling, `SFig. 7b` Audit & `SFig. 6` Bin 1 Diagnosis",
        "### 4.1 Cross-Period First-Difference Regressions ($\\Delta E_t \\rightarrow \\Delta\\tau_{\\mathrm{root}}$)",
        d5[d5["section"].str.startswith("D5a")][
            ["section", "model", "dependent_var", "predictor", "scale", "n_pixels", "coef", "se_cl5", "p_cl5", "r2"]
        ].to_markdown(index=False),
        "",
        "### 4.2 `SFig. 7b` Mild/Short vs. Severe/Prolonged `Ext6 (%)` Audit",
        d5[d5["section"] == "D5b_SFig7b_Mild_Ext6_Mechanism_Summary"][["notes"]].to_markdown(index=False),
        "",
        sfig7.to_markdown(index=False),
        "",
        "### 4.3 `SFig. 6` Bin 1 Long-Tail ($\\ge 9\\ \\mathrm{GS\\ months}$) Composition Diagnosis",
        d5[d5["section"] == "D5c_SFig6_LongTail_P90_Bin_Diagnosis"][
            ["model", "n_pixels", "coef", "se_cl5", "ci95_low", "ci95_high", "p_cl5", "p_cl2", "notes"]
        ].to_markdown(index=False),
        "",
    ]
    report_p = OUT_DIR / "STAGE25_DEFENSE_REPORT.md"
    report_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[DONE] Wrote master report: {report_p}")


def main() -> int:
    t0 = time.time()
    resume = "--resume" in sys.argv
    logger = setup_logger()
    p_d12 = OUT_DIR / "stage25_d1_d2_vod_pft_ngs_defense.csv"
    p_d3 = OUT_DIR / "stage25_d3_ratchet_cnew_and_matching_diag.csv"
    p_d5 = OUT_DIR / "stage25_d5_epoch_diff_sfig7_sfig6_audit.csv"
    p_sf7 = OUT_DIR / "stage25_d5b_sfig7_mild_vs_severe_bins.csv"
    p_d4 = OUT_DIR / "stage25_d4_cmip6_gpp_norm_and_oc_comparison.csv"

    if resume and p_d12.exists():
        logger.info("[RESUME] Loading existing %s", p_d12.name)
        d12 = pd.read_csv(p_d12)
    else:
        d12 = run_d1_d2_experiments(logger)

    if resume and p_d3.exists():
        logger.info("[RESUME] Loading existing %s", p_d3.name)
        d3 = pd.read_csv(p_d3)
    else:
        d3 = run_d3_experiment(logger)

    if resume and p_d5.exists() and p_sf7.exists():
        logger.info("[RESUME] Loading existing %s & %s", p_d5.name, p_sf7.name)
        d5 = pd.read_csv(p_d5)
        sfig7 = pd.read_csv(p_sf7)
    else:
        d5, sfig7 = run_d5_experiments(logger)

    if resume and p_d4.exists():
        logger.info("[RESUME] Loading existing %s", p_d4.name)
        d4 = pd.read_csv(p_d4)
    else:
        d4 = run_d4_experiment(logger)

    write_defense_report(d12, d3, d4, d5, sfig7)
    logger.info("Stage 25 Referee-Defense Suite completed in %.1f seconds.", time.time() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
