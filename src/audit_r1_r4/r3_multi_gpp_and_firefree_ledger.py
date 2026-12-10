#!/usr/bin/env python3
"""
Module R3: Multi-Source Independent GPP Products Carbon-Deficit Cross-Validation
& MODIS MCD64A1 Fire-Free Deduplicated GPP Deficit Ledger.

Part 1 (Fire-free dedup ledger):
  - Reuses /tmp/smm_nc_cache/p1_gee_cache/mcd64a1_burn_frac_2000_03_2024_12.npy
  - Caliber A: Event-level exclusion (burn_frac > 1% in [t_start-12 .. rec_end])
  - Caliber B: Fire-free pixel mask (25-yr cumulative burn_frac <= 5%)
  - Strict Stage 1 calendar-month deduplication (global + 6 canonical regions)

Part 2 (Multi-source independent GPP products via GEE):
  - MODIS MOD17A2HGF v061 (MODIS/061/MOD17A2HGF, 2000-03..2024-12, 298 months)
  - PML_V2 v018 (CAS/IGSNRR/PML/V2_v018, 2000-03..2023-12, 286 months)
  - Apples-to-apples GOSIF GPP v2 benchmark (both 2000-2024 and 2000-2023)
  - Cached under /tmp/smm_nc_cache/r1_r4_gee_cache/

Outputs strictly to outputs/audit_r1_r4/:
  - r3_multi_gpp_and_firefree_carbon_ledger.csv
  - r3_multi_gpp_firefree.log
"""

from __future__ import annotations

import calendar
from concurrent.futures import ThreadPoolExecutor, as_completed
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

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ALIGNED_NC = PROJECT_ROOT / "data" / "processed" / "global_phase2_aligned_0p25.nc"
METRICS_NC = PROJECT_ROOT / "data" / "processed" / "global_phase2_metrics_0p25.nc"
P1_CACHE = Path("/tmp/smm_nc_cache/p1_gee_cache")
R3_CACHE = Path("/tmp/smm_nc_cache/r1_r4_gee_cache")
OUT_DIR = PROJECT_ROOT / "outputs" / "audit_r1_r4"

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

REGIONS: List[Tuple[str, float, float, float, float]] = [
    ("Western North America", 20.0, 55.0, -128.0, -95.0),
    ("South America Drylands", -55.0, -5.0, -82.0, -34.0),
    ("Sahel & North Africa", 5.0, 37.0, -18.0, 52.0),
    ("Southern Africa", -35.0, -10.0, 10.0, 42.0),
    ("Central & East Asia / Loess Plateau", 28.0, 55.0, 45.0, 128.0),
    ("Australia", -40.0, -10.0, 112.0, 155.0),
]


def setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("r3_multi_gpp_firefree")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(log_path, mode="w", encoding="utf-8")):
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


def _read_2d(ds: nc4.Dataset, name: str) -> np.ndarray:
    raw = ds.variables[name][:, :]
    return np.ma.filled(raw, np.nan).astype(np.float64) if np.ma.isMaskedArray(raw) else np.asarray(raw, dtype=np.float64)


def calc_cell_area_m2(lat: np.ndarray, dlat: float = 0.25, dlon: float = 0.25) -> np.ndarray:
    R = 6371000.0
    lat_n = np.deg2rad(lat + 0.5 * dlat)
    lat_s = np.deg2rad(lat - 0.5 * dlat)
    return (R ** 2) * np.deg2rad(dlon) * np.abs(np.sin(lat_n) - np.sin(lat_s))


def detrend_deseason_2d(arr_nt: np.ndarray, months_1d: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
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


def _fetch_monthly_gpp_gee(
    product_key: str,
    collection_id: str,
    band_name: str,
    scale_to_daily_gCm2: float,
    valid_max: float,
    y_start: int,
    y_end: int,
    cache_path: Path,
    logger: logging.Logger,
) -> np.ndarray:
    """
    Fetch monthly GPP (g C m^-2 month^-1) on exact 0.25 deg (540 x 1440, south-to-north) grid
    for (y_start-03 .. y_end-12) via multi-threaded ee.data.computePixels.
    """
    dates = pd.date_range(f"{y_start}-03-01", f"{y_end}-12-01", freq="MS")
    n_t = len(dates)
    if cache_path.exists():
        arr = np.load(cache_path)
        if arr.shape == (n_t, 540, 1440):
            logger.info("[%s] Loaded cached cube %s (shape=%s)", product_key, cache_path, arr.shape)
            return arr

    logger.info("[%s] Fetching %d monthly 0.25 deg images (%d-03..%d-12) from GEE %s ...",
                product_key, n_t, y_start, y_end, collection_id)

    # Fetch 1 year at a time as a multi-band GeoTIFF on the full 540x1440 grid (12 bands x 540x1440 float32 = ~37 MB -> split into 2 halves of 720x540 = ~18 MB each, well under GEE 48 MB limit!)
    cube = np.full((n_t, 540, 1440), np.nan, dtype=np.float32)
    date_to_idx = {(d.year, d.month): idx for idx, d in enumerate(dates)}

    def _fetch_year_half(yr: int, half: int) -> Tuple[int, int, List[Tuple[int, int]], np.ndarray]:
        m0 = 3 if yr == y_start else 1
        ms = list(range(m0, 13))
        imgs = []
        ym_list = []
        ic = ee.ImageCollection(collection_id).select(band_name)
        for mo in ms:
            t0 = f"{yr:04d}-{mo:02d}-01"
            ndays = calendar.monthrange(yr, mo)[1]
            t1 = f"{yr + 1:04d}-01-01" if mo == 12 else f"{yr:04d}-{mo + 1:02d}-01"
            sub_ic = ic.filterDate(t0, t1).map(
                lambda im: im.updateMask(im.lt(valid_max).And(im.gte(0)))
            )
            # Monthly mean daily rate * ndays -> g C m^-2 month^-1
            m_img = sub_ic.mean().multiply(scale_to_daily_gCm2 * float(ndays)).toFloat().rename(f"b_{yr}_{mo:02d}")
            imgs.append(m_img)
            ym_list.append((yr, mo))
        stack = ee.Image.cat(imgs)
        tx = -180.0 if half == 0 else 0.0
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
            arr_ns = src.read().astype(np.float32)  # (nbands, 540, 720) north-to-south
        arr_sn = arr_ns[:, ::-1, :]  # flip to south-to-north (-59.875..74.875)
        return yr, half, ym_list, arr_sn

    tasks = [(yr, half) for yr in range(y_start, y_end + 1) for half in (0, 1)]
    done_cnt = 0
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(_fetch_year_half, yr, h): (yr, h) for yr, h in tasks}
        for fut in as_completed(futs):
            yr, half, ym_list, arr_sn = fut.result()
            c0, c1 = (0, 720) if half == 0 else (720, 1440)
            for bi, (yy, mm) in enumerate(ym_list):
                t_idx = date_to_idx[(yy, mm)]
                cube[t_idx, :, c0:c1] = arr_sn[bi]
            done_cnt += 1
            if done_cnt % 10 == 0 or done_cnt == len(tasks):
                logger.info("[%s] Fetched %d/%d year-halves ...", product_key, done_cnt, len(tasks))

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, cube)
    logger.info("[%s] Saved cache %s (%.1f MB)", product_key, cache_path, cache_path.stat().st_size / 1e6)
    return cube


def run_dedup_ledger(
    gpp_nt: np.ndarray,
    spei_nt: np.ndarray,
    months_1d: np.ndarray,
    tau_p: np.ndarray,
    area_p: np.ndarray,
    lat_p: np.ndarray,
    lon_p: np.ndarray,
    burn_nt: Optional[np.ndarray] = None,
    exclude_event_fire: bool = False,
    pix_keep_mask: Optional[np.ndarray] = None,
) -> List[Dict[str, object]]:
    """
    Compute Stage 1 calendar-month deduplicated GPP deficit ledger (global + 6 regions)
    for any GPP product (and optional fire exclusion / pixel mask).
    """
    n_pix, n_t = gpp_nt.shape
    if pix_keep_mask is None:
        pix_keep_mask = np.ones(n_pix, dtype=bool)

    # Active GS mask from this GPP product's climatology
    clim_gpp = np.full((n_pix, 12), np.nan, dtype=np.float64)
    for mo in range(1, 13):
        mi = np.where(months_1d == mo)[0]
        with np.errstate(invalid="ignore"):
            clim_gpp[:, mo - 1] = np.nanmean(gpp_nt[:, mi], axis=1)
    peak_gpp = np.nanmax(clim_gpp, axis=1)
    gs_mo = (clim_gpp >= GS_REL_PEAK_THRESH * peak_gpp[:, None]) & (clim_gpp >= GS_ABS_GPP_THRESH)
    mean_ann_gpp = np.nansum(clim_gpp, axis=1)

    gpp_phys, gpp_z = detrend_deseason_2d(gpp_nt, months_1d)

    pix_cdur = np.zeros(n_pix, dtype=np.float64)  # g C m^-2 total over period
    pix_crec = np.zeros(n_pix, dtype=np.float64)
    pix_nev = np.zeros(n_pix, dtype=np.int32)
    pix_nfire_excl = 0

    for i in range(n_pix):
        if not pix_keep_mask[i]:
            continue
        sp = spei_nt[i]
        gz = gpp_z[i]
        gp = gpp_phys[i]
        gs = gs_mo[i]
        bf = burn_nt[i] if burn_nt is not None else None

        # Pass 1: collect severe events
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
                seg_sp = sp[t0:t1 + 1]
                pk_idx = t0 + int(np.argmin(seg_sp))
                pk_spei = float(np.min(seg_sp))
                if not gs[months_1d[pk_idx] - 1]:
                    continue
                if not (dur >= SEVERE_MIN_DURATION or pk_spei < SEVERE_PEAK_SPEI):
                    continue
                seg_gz = gz[t0:t1 + 1]
                fin_gz = seg_gz[np.isfinite(seg_gz)]
                if fin_gz.size == 0 or float(np.min(fin_gz)) >= STRESS_THRESH:
                    continue
                me = t1 + 1
                while me < n_t and np.isfinite(sp[me]) and sp[me] < DROUGHT_END_SPEI_THRESH:
                    me += 1
                gc_gpp = 0
                tt = me
                while tt < n_t and gc_gpp < MAX_GS_RECOVERY:
                    if gs[months_1d[tt] - 1]:
                        if np.isfinite(gz[tt]) and gz[tt] >= RECOVERY_THRESH:
                            break
                        gc_gpp += 1
                    tt += 1
                rec_end = tt

                if exclude_event_fire and bf is not None:
                    f0 = max(0, t0 - 12)
                    f1 = min(n_t, rec_end + 1)
                    if np.nanmax(bf[f0:f1]) > 0.01:
                        pix_nfire_excl += 1
                        continue
                raw_evs.append((t0, me, rec_end))
            else:
                t += 1

        # Pass 2: strict calendar-month deduplication (state 2=dur > 1=rec > 0=none)
        state = np.zeros(n_t, dtype=np.int8)
        for t0, me, rec_end in raw_evs:
            d_end = min(me, n_t)
            r_end = min(rec_end, n_t)
            state[t0:d_end] = 2
            if r_end > d_end:
                rec_slice = state[d_end:r_end]
                rec_slice[rec_slice == 0] = 1

        pos_def = np.where(np.isfinite(gp), np.maximum(-gp, 0.0), 0.0)
        pix_cdur[i] = float(np.sum(pos_def[state == 2]))
        pix_crec[i] = float(np.sum(pos_def[state == 1]))
        pix_nev[i] = len(raw_evs)

    # Convert to Pg C per pixel (g C m^-2 * m^2 / 1e15)
    cdur_pgc = pix_cdur * area_p / 1e15
    crec_pgc = pix_crec * area_p / 1e15
    ctot_pgc = cdur_pgc + crec_pgc

    tau_med = float(np.nanmedian(tau_p[pix_keep_mask]))
    hi_mask = pix_keep_mask & (tau_p >= tau_med)

    results = []
    domains = [("Global_NatDry", pix_keep_mask)]
    for rname, la0, la1, lo0, lo1 in REGIONS:
        rm = pix_keep_mask & (lat_p >= la0) & (lat_p <= la1) & (lon_p >= lo0) & (lon_p <= lo1)
        domains.append((rname, rm))

    for dname, dm in domains:
        cd = float(np.sum(cdur_pgc[dm]))
        cr = float(np.sum(crec_pgc[dm]))
        ct = cd + cr
        hi_ct = float(np.sum(ctot_pgc[dm & (tau_p >= tau_med)]))
        results.append({
            "domain": dname,
            "n_pixels": int(dm.sum()),
            "n_events": int(np.sum(pix_nev[dm])),
            "mean_annual_gpp_gCm2yr": float(np.nanmean(mean_ann_gpp[dm])) if dm.any() else np.nan,
            "c_dur_PgC": cd,
            "c_rec_PgC": cr,
            "c_tot_PgC": ct,
            "post_drought_share_pct": 100.0 * cr / max(ct, 1e-12),
            "high_mem_share_pct": 100.0 * hi_ct / max(ct, 1e-12),
            "n_fire_events_excluded": pix_nfire_excl if dname == "Global_NatDry" else np.nan,
        })
    return results


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    R3_CACHE.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(OUT_DIR / "r3_multi_gpp_firefree.log")
    logger.info("Starting Module R3: Multi-Source GPP Cross-Validation & Fire-Free Deduplicated Ledger")

    ee.Initialize(project="weibei-dryland-research")

    with nc4.Dataset(METRICS_NC, "r") as ds:
        lat = np.asarray(ds.variables["lat"][:], dtype=np.float64)
        lon = np.asarray(ds.variables["lon"][:], dtype=np.float64)
        ai = _read_2d(ds, "aridity_index_oudin")
        mgpp = _read_2d(ds, "mean_annual_gpp")
        crop = _read_2d(ds, "crop_pct")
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
    lat_p = lat[rr]
    lon_p = lon[cc]
    tau_p = tau[rr, cc]
    area_1d = calc_cell_area_m2(lat)
    area_p = area_1d[rr]

    dates_298 = pd.date_range("2000-03-01", "2024-12-01", freq="MS")
    months_298 = dates_298.month.values
    n_t = len(dates_298)

    # Load GOSIF GPP & SPEI-3
    gosif_nt = np.empty((n_pix, n_t), dtype=np.float32)
    spei_nt = np.empty((n_pix, n_t), dtype=np.float32)
    with nc4.Dataset(ALIGNED_NC, "r") as ds:
        v_gpp = ds.variables["gpp"]
        v_spei = ds.variables["spei3"]
        for t in range(n_t):
            gosif_nt[:, t] = np.ma.filled(v_gpp[t + 2, :, :], np.nan).astype(np.float32)[rr, cc]
            spei_nt[:, t] = np.ma.filled(v_spei[t + 2, :, :], np.nan).astype(np.float32)[rr, cc]

    # Load cached MCD64A1 burn fraction
    burn_cube = np.load(P1_CACHE / "mcd64a1_burn_frac_2000_03_2024_12.npy", mmap_mode="r")
    burn_nt = np.empty((n_pix, n_t), dtype=np.float32)
    for t in range(n_t):
        burn_nt[:, t] = burn_cube[t, rr, cc]
    cum_burn = np.nansum(burn_nt, axis=1)
    fire_free_pix = cum_burn <= 0.05
    logger.info("MCD64A1 loaded | Fire-free pixels (cum_burn <= 5%%): %d / %d (%.1f%%)",
                int(fire_free_pix.sum()), n_pix, 100.0 * fire_free_pix.mean())

    all_rows = []

    def _run_and_record(section: str, product: str, period: str, gpp_arr, sp_arr, mo_arr, **kwargs):
        res_list = run_dedup_ledger(gpp_arr, sp_arr, mo_arr, tau_p, area_p, lat_p, lon_p, **kwargs)
        for r in res_list:
            all_rows.append({"section": section, "product": product, "period": period, **r})
        g0 = res_list[0]
        logger.info("  %-18s | %-28s | %s | C_tot=%6.2f PgC (C_dur=%5.2f, C_rec=%5.2f, Post=%5.1f%%, HiMem=%5.1f%%, annGPP=%.0f)",
                    section, product, period, g0["c_tot_PgC"], g0["c_dur_PgC"], g0["c_rec_PgC"],
                    g0["post_drought_share_pct"], g0["high_mem_share_pct"], g0["mean_annual_gpp_gCm2yr"])

    # --- PART 1: Baseline + Fire-Free Ledgers (GOSIF 2000-2024) ---
    logger.info("=== PART 1: GOSIF Baseline & MODIS MCD64A1 Fire-Free Deduplicated Ledgers ===")
    _run_and_record("Part1_FireFree", "GOSIF_Baseline_All", "2000-2024", gosif_nt, spei_nt, months_298)
    _run_and_record("Part1_FireFree", "GOSIF_CaliberA_EventFireExcl", "2000-2024", gosif_nt, spei_nt, months_298,
                    burn_nt=burn_nt, exclude_event_fire=True)
    _run_and_record("Part1_FireFree", "GOSIF_CaliberB_FireFreePix_le5pct", "2000-2024", gosif_nt, spei_nt, months_298,
                    pix_keep_mask=fire_free_pix)

    # --- PART 2: Independent Multi-Source GPP Products ---
    logger.info("=== PART 2: Fetching Independent MODIS MOD17A2HGF & PML_V2 v018 GPP ===")
    # MODIS MOD17A2HGF: Gpp scale = 0.0001 kg C m^-2 / 8d = 0.1 g C m^-2 / 8d = 0.0125 g C m^-2 d^-1
    mod17_cube = _fetch_monthly_gpp_gee(
        "MODIS_MOD17A2HGF", "MODIS/061/MOD17A2HGF", "Gpp",
        scale_to_daily_gCm2=0.1 / 8.0, valid_max=30000.0,
        y_start=2000, y_end=2024,
        cache_path=R3_CACHE / "mod17a2hgf_gpp_2000_03_2024_12.npy",
        logger=logger,
    )
    mod17_nt = np.empty((n_pix, n_t), dtype=np.float32)
    for t in range(n_t):
        v = mod17_cube[t, rr, cc]
        mod17_nt[:, t] = np.where(np.isfinite(v) & (v >= 0.0) & (v < 2000.0), v, np.nan)
    del mod17_cube

    # PML_V2 v018: GPP native unit = g C m^-2 d^-1 (valid 2000-03..2023-12 = 286 months)
    pml_cube = _fetch_monthly_gpp_gee(
        "PML_V2_v018", "CAS/IGSNRR/PML/V2_v018", "GPP",
        scale_to_daily_gCm2=1.0, valid_max=100.0,
        y_start=2000, y_end=2023,
        cache_path=R3_CACHE / "pml_v2_gpp_2000_03_2023_12.npy",
        logger=logger,
    )
    n_t_23 = pml_cube.shape[0]
    pml_nt = np.empty((n_pix, n_t_23), dtype=np.float32)
    for t in range(n_t_23):
        v = pml_cube[t, rr, cc]
        pml_nt[:, t] = np.where(np.isfinite(v) & (v >= 0.0) & (v < 2000.0), v, np.nan)
    del pml_cube

    _run_and_record("Part2_MultiGPP", "MODIS_MOD17A2HGF_v061", "2000-2024", mod17_nt, spei_nt, months_298)
    _run_and_record("Part2_MultiGPP", "GOSIF_GPP_v2_Overlap", "2000-2023", gosif_nt[:, :n_t_23], spei_nt[:, :n_t_23], months_298[:n_t_23])
    _run_and_record("Part2_MultiGPP", "MODIS_MOD17A2HGF_Overlap", "2000-2023", mod17_nt[:, :n_t_23], spei_nt[:, :n_t_23], months_298[:n_t_23])
    _run_and_record("Part2_MultiGPP", "PML_V2_v018", "2000-2023", pml_nt, spei_nt[:, :n_t_23], months_298[:n_t_23])

    out_df = pd.DataFrame(all_rows)

    # Append Multi-GPP 3-product summary (Global 2000-2023 overlap: GOSIF, MODIS, PML_V2)
    g23 = out_df[(out_df["domain"] == "Global_NatDry") & (out_df["period"] == "2000-2023")]
    summary_rows = []
    for stat_lbl, fn in [("MultiGPP_3Prod_Mean", np.mean), ("MultiGPP_3Prod_SD", np.std), ("MultiGPP_3Prod_Min", np.min), ("MultiGPP_3Prod_Max", np.max)]:
        summary_rows.append({
            "section": "Part2_MultiGPP_Summary", "product": stat_lbl, "period": "2000-2023",
            "domain": "Global_NatDry", "n_pixels": int(g23["n_pixels"].mean()), "n_events": int(g23["n_events"].mean()),
            "mean_annual_gpp_gCm2yr": float(fn(g23["mean_annual_gpp_gCm2yr"])),
            "c_dur_PgC": float(fn(g23["c_dur_PgC"])),
            "c_rec_PgC": float(fn(g23["c_rec_PgC"])),
            "c_tot_PgC": float(fn(g23["c_tot_PgC"])),
            "post_drought_share_pct": float(fn(g23["post_drought_share_pct"])),
            "high_mem_share_pct": float(fn(g23["high_mem_share_pct"])),
            "n_fire_events_excluded": np.nan,
        })
    out_df = pd.concat([out_df, pd.DataFrame(summary_rows)], ignore_index=True)

    out_csv = OUT_DIR / "r3_multi_gpp_and_firefree_carbon_ledger.csv"
    out_df.to_csv(out_csv, index=False)
    logger.info("Saved %s (%d rows) | Peak RSS = %.1f MB", out_csv, len(out_df), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
