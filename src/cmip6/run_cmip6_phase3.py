#!/usr/bin/env python3
"""
Phase 3: CMIP6 Earth System Model Diagnosis & Future Projections (1.0 deg Global Grid).

Features:
  1. Standardized 1.0 deg x 1.0 deg global grid (lat: -59.5..74.5, lon: -179.5..179.5).
  2. Exact 1.0 deg Observational Benchmark (2000-03..2024-12) aggregated 4x4 from local
     global_phase2_aligned_0p25.nc (GLEAM SMrz + GOSIF GPP + ERA5-Land T2m/P) using the
     identical Oudin PET + SPEI-3 + hydro/bio recovery + Pg C ledger + compound ratchet
     pipeline, including cold-dry/permafrost sensitivity (tas > 273.15 K & tau <= 24 mo).
  3. CMIP6 Cloud Streaming via Pangeo GCS Zarr (gcsfs anonymous access) across all 10
     independent GPP models:
     - Converts gpp (kg C m-2 s-1 -> g C m-2 month-1) and pr (kg m-2 s-1 -> mm month-1).
     - Modern Benchmark (2000-03..2024-12): stitches historical (2000-2014) + ssp245
       (2015-2024; fallback ssp585 for the 5 models without ssp245 gpp).
     - Future Projections (ssp245 & ssp585): compares 1985-2014 vs. 2041-2070 vs. 2071-2100
       using SPEI-3 standardized against the 1985-2014 historical baseline and a fixed
       historical dryland vegetated mask (AI_oudin_hist < 0.65 & GPP_hist >= 150).
  4. Full MME Aggregation (Median, Q25, Q75, IQR), Historical Bias Diagnosis (OBS vs. MME),
     and Observationally Constrained Future Projections (P90 lag & Pg C carbon loss).
  5. Strict WSL /tmp/smm_nc_cache/ caching and peak RSS < 6 GB monitoring.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import resource
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import gcsfs
import netCDF4 as nc4
import numpy as np
import pandas as pd
from scipy import stats
import xarray as xr

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ALIGNED_NC = PROJECT_ROOT / "data" / "processed" / "global_phase2_aligned_0p25.nc"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
LOG_DIR = PROJECT_ROOT / "outputs" / "logs"
CACHE_ROOT = Path("/tmp/smm_nc_cache")
CMIP6_CACHE_DIR = CACHE_ROOT / "cmip6_phase3_v3_dedup"
OBS_1P0_CACHE = CMIP6_CACHE_DIR / "obs_1p0_benchmark_v3_dedup.json"

PANGEO_CATALOG_URL = "https://storage.googleapis.com/cmip6/pangeo-cmip6.csv"

# Target 1.0 deg global grid: 135 x 360
TARGET_LAT = np.arange(-59.5, 75.0, 1.0, dtype=np.float64)
TARGET_LON = np.arange(-179.5, 180.0, 1.0, dtype=np.float64)
EARTH_RADIUS_M = 6371000.0

AI_DRYLAND_THRESH = 0.65
MIN_ANNUAL_GPP = 150.0
GS_REL_PEAK_THRESH = 0.20
GS_ABS_GPP_THRESH = 10.0

DROUGHT_SPEI_THRESH = -1.0
DROUGHT_MIN_MONTHS = 2
DROUGHT_END_SPEI_THRESH = -0.5
STRESS_GPP_THRESH = -0.5
RECOVERY_THRESH = 0.0
MAX_GS_RECOVERY_MONTHS = 24
SEVERE_MIN_DURATION = 4
SEVERE_PEAK_SPEI = -1.5
MIN_VALID_MONTHS = 36
SMM_P_ALPHA = 0.05

NOFREEZE_TAS_K = 273.15
NOFREEZE_TAU_MAX = 24.0


def setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("run_cmip6_phase3")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(log_path, mode="w", encoding="utf-8")):
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


def get_peak_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def compute_pixel_area_m2(lats_deg: np.ndarray, dlat: float = 1.0, dlon: float = 1.0) -> np.ndarray:
    lat_s = np.deg2rad(lats_deg - dlat / 2.0)
    lat_n = np.deg2rad(lats_deg + dlat / 2.0)
    return (EARTH_RADIUS_M ** 2) * np.deg2rad(dlon) * np.abs(np.sin(lat_n) - np.sin(lat_s))


def compute_oudin_pet_monthly(tas_k: np.ndarray, lats_deg: np.ndarray, times: pd.DatetimeIndex) -> np.ndarray:
    """Compute monthly Oudin (2005) PET (mm month-1) for shape (T, n_lat, n_lon)."""
    days = times.days_in_month.values.astype(np.float64)
    doy = (times.day_of_year.values + (days - 1.0) / 2.0).astype(np.float64)
    dr = 1.0 + 0.033 * np.cos(2.0 * np.pi * doy / 365.0)
    delta = 0.409 * np.sin(2.0 * np.pi * doy / 365.0 - 1.39)
    phi = np.deg2rad(lats_deg)
    ws = np.arccos(np.clip(-np.tan(phi)[None, :] * np.tan(delta)[:, None], -1.0, 1.0))
    re = (24.0 * 60.0 / np.pi) * 0.0820 * dr[:, None] * (
        ws * np.sin(phi)[None, :] * np.sin(delta)[:, None]
        + np.cos(phi)[None, :] * np.cos(delta)[:, None] * np.sin(ws)
    )
    re = np.maximum(re, 0.0)[:, :, None]
    tc = tas_k.astype(np.float64) - 273.15
    pet = np.where(
        np.isfinite(tc),
        np.where(tc + 5.0 > 0.0, (re / 2.45) * ((tc + 5.0) / 100.0) * days[:, None, None], 0.0),
        np.nan,
    )
    return pet.astype(np.float32)


def compute_spei3_oudin(
    pr_mm: np.ndarray,
    pet_mm: np.ndarray,
    months_1d: np.ndarray,
    base_mask_t: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute 3-month water balance (P - PET_oudin) standardized per calendar month against baseline."""
    wb = pr_mm.astype(np.float64) - pet_mm.astype(np.float64)
    n_t = wb.shape[0]
    wb3 = np.full_like(wb, np.nan)
    wb3[2:] = wb[2:] + wb[1:-1] + wb[:-2]

    if base_mask_t is None:
        base_mask_t = np.ones(n_t, dtype=bool)

    spei3 = np.full_like(wb, np.nan, dtype=np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        for mo in range(1, 13):
            b_idx = np.where((months_1d == mo) & base_mask_t)[0]
            a_idx = np.where(months_1d == mo)[0]
            if b_idx.size < 5 or a_idx.size == 0:
                continue
            mu = np.nanmean(wb3[b_idx], axis=0)
            sd = np.nanstd(wb3[b_idx], axis=0, ddof=1)
            ok = np.isfinite(sd) & (sd > 1e-6)
            spei3[a_idx] = np.where(ok[None, :, :], (wb3[a_idx] - mu[None, :, :]) / sd[None, :, :], np.nan).astype(np.float32)
    return spei3


def extract_anomalies_nt(arr_nt: np.ndarray, months_1d: np.ndarray, standardize: bool = True) -> np.ndarray:
    """Vectorized linear detrend + monthly climatology removal (+ optional z-score) on (N_pix, T)."""
    n_pix, n_t = arr_nt.shape
    if n_pix == 0:
        return np.empty((0, n_t), dtype=np.float32)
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

    out = np.full((n_pix, n_t), np.nan, dtype=np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        for mo in range(1, 13):
            mi = np.where(months_1d == mo)[0]
            if mi.size < 2:
                continue
            sub = det[:, mi]
            cnt = np.isfinite(sub).sum(axis=1)
            mu = np.nanmean(sub, axis=1)
            if standardize:
                sd = np.nanstd(sub, axis=1, ddof=1)
                ok = (cnt >= 2) & np.isfinite(sd) & (sd > 1e-6)
                out[:, mi] = np.where(ok[:, None], (sub - mu[:, None]) / sd[:, None], np.nan).astype(np.float32)
            else:
                ok = cnt >= 2
                out[:, mi] = np.where(ok[:, None], sub - mu[:, None], np.nan).astype(np.float32)
    return out


def compute_tau_nt(anom_nt: np.ndarray) -> np.ndarray:
    """Vectorized lag-1 tau (months) on (N_pix, T), valid where 0 < r1 < 1 & p < 0.05."""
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
        r1 = np.where((npairs >= MIN_VALID_MONTHS - 1) & (den > 1e-12), num / den, np.nan)
        r1 = np.clip(r1, -0.9999, 0.9999)
        dof = np.maximum(npairs - 2, 1)
        t_st = r1 * np.sqrt(dof / np.maximum(1.0 - r1 * r1, 1e-15))
        p1 = np.where(np.isfinite(r1), 2.0 * stats.t.sf(np.abs(t_st), df=dof), np.nan)
        ok = np.isfinite(r1) & (r1 > 0.0) & (r1 < 1.0) & np.isfinite(p1) & (p1 < SMM_P_ALPHA)
        tau = np.where(ok, -1.0 / np.log(np.where(ok, r1, 0.5)), np.nan)
    return tau.astype(np.float32)


def evaluate_window_metrics(
    sm_3d: np.ndarray,
    gpp_3d: np.ndarray,
    spei3_3d: np.ndarray,
    tas_mean_2d: np.ndarray,
    months_1d: np.ndarray,
    dryland_veg_mask: np.ndarray,
    area_1d: np.ndarray,
    label: str,
) -> Dict[str, float]:
    """
    Core standardized Phase 3 evaluator on a 1.0 deg (T, 135, 360) window over
    dryland vegetated pixels. Includes cold-dry/permafrost sensitivity columns
    (tas_mean > 273.15 K & tau <= 24 mo) for b_res and b_p90.
    """
    vr, vc = np.where(dryland_veg_mask)
    n_pix = len(vr)
    if n_pix == 0:
        return {"label": label, "n_dry_veg_pix": 0}

    sm_nt = sm_3d[:, vr, vc].T
    gpp_nt = gpp_3d[:, vr, vc].T
    spei_nt = spei3_3d[:, vr, vc].T
    tas_pix = tas_mean_2d[vr, vc].astype(np.float64)
    areas = area_1d[vr]
    n_t = sm_nt.shape[1]
    mo0 = months_1d - 1

    # Active growing season per pixel
    clim_gpp = np.full((12, n_pix), np.nan, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        for mo in range(1, 13):
            mi = np.where(months_1d == mo)[0]
            if mi.size > 0:
                clim_gpp[mo - 1] = np.nanmean(gpp_nt[:, mi], axis=1)
        gpp_peak = np.nanmax(clim_gpp, axis=0)
    gs_mask_12n = (
        np.isfinite(clim_gpp)
        & (clim_gpp >= GS_REL_PEAK_THRESH * gpp_peak[None, :])
        & (clim_gpp >= GS_ABS_GPP_THRESH)
    )

    sm_z = extract_anomalies_nt(sm_nt, months_1d, standardize=True)
    gpp_z = extract_anomalies_nt(gpp_nt, months_1d, standardize=True)
    gpp_phys = extract_anomalies_nt(gpp_nt, months_1d, standardize=False)
    tau_arr = compute_tau_nt(sm_z)

    pix_res = np.full(n_pix, np.nan, dtype=np.float64)
    pix_p90 = np.full(n_pix, np.nan, dtype=np.float64)

    ev_rows: List[Tuple[float, float, float, float, float, float, float, float, int]] = []

    for i in range(n_pix):
        s = spei_nt[i]
        gz = gpp_z[i]
        gp = gpp_phys[i]
        sz = sm_z[i]
        tv = float(tau_arr[i])
        if not np.isfinite(tv) or tv <= 0.0 or tv > 36.0:
            continue
        if (np.isfinite(s).sum() < MIN_VALID_MONTHS) or (np.isfinite(gz).sum() < MIN_VALID_MONTHS):
            continue
        gs_mo = gs_mask_12n[:, i]
        if not gs_mo.any():
            continue
        is_gs = gs_mo[mo0]
        in_dr = np.isfinite(s) & (s < DROUGHT_SPEI_THRESH)

        p_res_l, p_rec_l = [], []
        raw_events: List[Tuple[int, int, int, int, float, float, float, float, int]] = []
        prev_gpp_rec_idx = -1
        prev_sm_rec_idx = -1
        has_prev = False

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
                s_win = s[t_start : t_end + 1]
                g_win = gz[t_start : t_end + 1]
                if not np.isfinite(g_win).any():
                    continue
                peak_rel = int(np.nanargmin(s_win))
                if not is_gs[t_start + peak_rel]:
                    continue
                min_gpp = float(np.nanmin(g_win))
                if min_gpp >= STRESS_GPP_THRESH:
                    continue
                peak_spei = float(s_win[peak_rel])
                if not ((dur >= SEVERE_MIN_DURATION) or (peak_spei < SEVERE_PEAK_SPEI)):
                    continue

                is_comp = 1 if (has_prev and ((t_start <= prev_gpp_rec_idx) or (t_start <= prev_sm_rec_idx))) else 0

                met_end = -1
                for k in range(t_end + 1, n_t):
                    if np.isfinite(s[k]) and (s[k] >= DROUGHT_END_SPEI_THRESH):
                        met_end = k
                        break

                if met_end < 0:
                    t_tot = float(MAX_GS_RECOVERY_MONTHS)
                    gpp_rec_idx = n_t
                    t_hyd_raw = float(MAX_GS_RECOVERY_MONTHS)
                    sm_rec_idx = n_t
                    c_dur_end = n_t
                    c_rec_end = n_t
                else:
                    c_dur_end = met_end
                    gs_c = 0
                    gpp_rec_idx = n_t
                    found = False
                    for k in range(met_end, n_t):
                        if not is_gs[k]:
                            continue
                        if np.isfinite(gz[k]) and (gz[k] >= RECOVERY_THRESH):
                            t_tot = float(gs_c)
                            gpp_rec_idx = k
                            found = True
                            break
                        gs_c += 1
                        if gs_c >= MAX_GS_RECOVERY_MONTHS:
                            t_tot = float(MAX_GS_RECOVERY_MONTHS)
                            gpp_rec_idx = k + 1
                            found = True
                            break
                    if not found:
                        t_tot = float(min(gs_c, MAX_GS_RECOVERY_MONTHS))
                        gpp_rec_idx = n_t
                    c_rec_end = gpp_rec_idx

                    gs_h = 0
                    sm_rec_idx = n_t
                    h_found = False
                    for k in range(met_end, n_t):
                        if not is_gs[k]:
                            continue
                        if np.isfinite(sz[k]) and (sz[k] >= RECOVERY_THRESH):
                            t_hyd_raw = float(gs_h)
                            sm_rec_idx = k
                            h_found = True
                            break
                        gs_h += 1
                        if gs_h >= MAX_GS_RECOVERY_MONTHS:
                            t_hyd_raw = float(MAX_GS_RECOVERY_MONTHS)
                            sm_rec_idx = k + 1
                            h_found = True
                            break
                    if not h_found:
                        t_hyd_raw = float(min(gs_h, MAX_GS_RECOVERY_MONTHS))
                        sm_rec_idx = n_t

                t_hyd = min(t_hyd_raw, t_tot)
                t_bio = max(0.0, t_tot - t_hyd_raw)

                raw_events.append((t_start, met_end, c_dur_end, c_rec_end, min_gpp, t_tot, t_hyd, t_bio, is_comp))
                has_prev = True
                prev_gpp_rec_idx = gpp_rec_idx
                prev_sm_rec_idx = sm_rec_idx
            else:
                t += 1

        # Strictly deduplicated monthly GPP deficit integration (in-drought precedes recovery)
        if raw_events:
            neg_gp = np.where(np.isfinite(gp), np.maximum(-gp.astype(np.float64), 0.0), 0.0)
            phase_timeline = np.zeros(n_t, dtype=np.int8)
            n_ev_pix = len(raw_events)
            for ev_i, (t_start, met_end, c_dur_end, c_rec_end, min_gpp, t_tot, t_hyd, t_bio, is_comp) in enumerate(raw_events):
                next_start = raw_events[ev_i + 1][0] if (ev_i + 1 < n_ev_pix) else n_t
                c_dur_end_d = min(c_dur_end, next_start)
                c_dur = float(neg_gp[t_start:c_dur_end_d].sum()) if c_dur_end_d > t_start else 0.0

                if met_end >= 0 and met_end < next_start and c_rec_end > met_end:
                    c_rec_end_d = min(c_rec_end, next_start)
                    c_rec = float(neg_gp[met_end:c_rec_end_d].sum()) if c_rec_end_d > met_end else 0.0
                else:
                    c_rec_end_d = met_end if met_end >= 0 else n_t
                    c_rec = 0.0

                if c_dur_end_d > t_start:
                    assert np.all(phase_timeline[t_start:c_dur_end_d] == 0), "Overlap in dedup dur!"
                    phase_timeline[t_start:c_dur_end_d] = 1
                if met_end >= 0 and met_end < next_start and c_rec_end_d > met_end:
                    assert np.all(phase_timeline[met_end:c_rec_end_d] == 0), "Overlap in dedup rec!"
                    phase_timeline[met_end:c_rec_end_d] = 2

                p_res_l.append(min_gpp)
                p_rec_l.append(t_tot)
                ev_rows.append((tv, float(areas[i]), min_gpp, t_tot, t_hyd, t_bio, c_dur, c_rec, is_comp))

        if p_res_l:
            pix_res[i] = float(np.mean(p_res_l))
            pix_p90[i] = float(np.percentile(p_rec_l, 90))

    ev = pd.DataFrame(ev_rows, columns=["tau", "area_m2", "res", "t_tot", "t_hyd", "t_bio", "c_dur", "c_rec", "is_comp"])
    if len(ev) == 0:
        return {"label": label, "n_dry_veg_pix": int(n_pix), "n_events": 0}

    ev["c_tot"] = ev["c_dur"] + ev["c_rec"]
    ev["c_dur_pg"] = (ev["c_dur"] * ev["area_m2"]) / 1e15
    ev["c_rec_pg"] = (ev["c_rec"] * ev["area_m2"]) / 1e15
    ev["c_tot_pg"] = (ev["c_tot"] * ev["area_m2"]) / 1e15

    valid_tau = tau_arr[np.isfinite(tau_arr) & (tau_arr > 0) & (tau_arr <= 36.0)]
    pos_t = ev[ev["t_tot"] > 0]
    hydro_share = float((pos_t["t_hyd"] / pos_t["t_tot"]).mean() * 100.0) if len(pos_t) > 0 else np.nan
    c_dur_pg = float(ev["c_dur_pg"].sum())
    c_rec_pg = float(ev["c_rec_pg"].sum())
    c_tot_pg = float(ev["c_tot_pg"].sum())
    legacy_share = 100.0 * c_rec_pg / max(c_tot_pg, 1e-9)

    tau_med_ev = float(ev["tau"].median())
    hi = ev[ev["tau"] >= tau_med_ev]
    hi_iso = hi[hi["is_comp"] == 0]
    hi_cmp = hi[hi["is_comp"] == 1]
    ratchet_c_ratio = float(hi_cmp["c_tot"].mean() / max(hi_iso["c_tot"].mean(), 1e-6)) if (len(hi_cmp) > 5 and len(hi_iso) > 5) else np.nan
    ratchet_res_drop = float(hi_cmp["res"].mean() - hi_iso["res"].mean()) if (len(hi_cmp) > 5 and len(hi_iso) > 5) else np.nan

    # Pixel-level trade-off slopes (All vs Cold-Dry/Permafrost Masked: tas > 273.15 K & tau <= 24 mo)
    m_all = np.isfinite(tau_arr) & (tau_arr > 0) & (tau_arr <= 36.0) & np.isfinite(pix_res) & np.isfinite(pix_p90)
    m_nf = (
        np.isfinite(tau_arr) & (tau_arr > 0) & (tau_arr <= NOFREEZE_TAU_MAX)
        & np.isfinite(tas_pix) & (tas_pix > NOFREEZE_TAS_K)
        & np.isfinite(pix_res) & np.isfinite(pix_p90)
    )

    def _lin(mask_v: np.ndarray) -> Tuple[float, float, float, float, int]:
        cnt = int(mask_v.sum())
        if cnt < 30:
            return np.nan, np.nan, np.nan, np.nan, cnt
        sr, _, _, pr, _ = stats.linregress(tau_arr[mask_v], pix_res[mask_v])
        sp, _, _, pp, _ = stats.linregress(tau_arr[mask_v], pix_p90[mask_v])
        return float(sr), float(pr), float(sp), float(pp), cnt

    sl_res, p_res, sl_p90, p_p90, _ = _lin(m_all)
    sl_res_nf, p_res_nf, sl_p90_nf, p_p90_nf, n_nf = _lin(m_nf)

    return {
        "label": label,
        "n_dry_veg_pix": int(n_pix),
        "n_pix_nofreeze": int(n_nf),
        "n_events": int(len(ev)),
        "tau_root_med": float(np.median(valid_tau)),
        "tau_root_mean": float(np.mean(valid_tau)),
        "t_total_mean": float(ev["t_tot"].mean()),
        "t_hydro_mean": float(ev["t_hyd"].mean()),
        "t_bio_mean": float(ev["t_bio"].mean()),
        "hydro_share_pct": hydro_share,
        "p90_rec_pix_mean": float(np.nanmean(pix_p90)),
        "ext6_pct": float(100.0 * (ev["t_tot"] >= 6.0).mean()),
        "c_dur_PgC": c_dur_pg,
        "c_rec_PgC": c_rec_pg,
        "c_tot_PgC": c_tot_pg,
        "legacy_carbon_pct": legacy_share,
        "compound_frac_pct": float(100.0 * ev["is_comp"].mean()),
        "ratchet_hi_c_ratio": ratchet_c_ratio,
        "ratchet_hi_res_drop": ratchet_res_drop,
        "slope_res_tau": sl_res,
        "p_res_tau": p_res,
        "slope_p90_tau": sl_p90,
        "p_p90_tau": p_p90,
        "slope_res_tau_nofreeze": sl_res_nf,
        "p_res_tau_nofreeze": p_res_nf,
        "slope_p90_tau_nofreeze": sl_p90_nf,
        "p_p90_tau_nofreeze": p_p90_nf,
    }


def compute_obs_1p0_benchmark(logger: logging.Logger) -> Dict[str, Dict[str, float]]:
    """Aggregate local 0.25 deg observations (GLEAM + GOSIF + ERA5 T2m/P) to exact 1.0 deg (4x4)."""
    CMIP6_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if OBS_1P0_CACHE.exists():
        with open(OBS_1P0_CACHE, "r", encoding="utf-8") as fh:
            res = json.load(fh)
        logger.info("Loaded cached 1.0 deg observation benchmark from %s", OBS_1P0_CACHE)
        return res

    logger.info("Building 1.0 deg Observational Benchmark (2000-03..2024-12) via 4x4 block coarsening ...")
    def _coarsen4(arr: np.ndarray) -> np.ndarray:
        if arr.ndim == 3:
            t, h, w = arr.shape
            with np.errstate(invalid="ignore"):
                return np.nanmean(arr.reshape(t, h // 4, 4, w // 4, 4), axis=(2, 4)).astype(np.float32)
        h, w = arr.shape
        with np.errstate(invalid="ignore"):
            return np.nanmean(arr.reshape(h // 4, 4, w // 4, 4), axis=(1, 3)).astype(np.float32)

    with nc4.Dataset(ALIGNED_NC, mode="r") as ds:
        time_raw = nc4.num2date(
            ds.variables["time"][:],
            units=ds.variables["time"].units,
            calendar=getattr(ds.variables["time"], "calendar", "standard"),
        )
        times_full = pd.to_datetime([t.strftime("%Y-%m-%d") for t in time_raw])
        t0 = int(np.where(times_full >= pd.Timestamp("2000-03-01"))[0][0])
        times_c = times_full[t0:]

        def _load_c(vname: str, sl_t: slice) -> np.ndarray:
            raw = ds.variables[vname][sl_t, :, :]
            a = np.ma.filled(raw, np.nan).astype(np.float32) if np.ma.isMaskedArray(raw) else np.asarray(raw, dtype=np.float32)
            out = _coarsen4(a)
            del raw, a
            return out

        tp_1 = _load_c("tp", slice(t0, None))
        t2m_1 = _load_c("t2m", slice(t0, None))
        gpp_1 = _load_c("gpp", slice(t0, None))
        smrz_1 = _load_c("gleam_smrz", slice(t0, None))
        crop_raw = ds.variables["crop_pct"][:, :]
        crop_1 = _coarsen4(np.ma.filled(crop_raw, np.nan).astype(np.float32) if np.ma.isMaskedArray(crop_raw) else np.asarray(crop_raw, dtype=np.float32))

    pet_1 = compute_oudin_pet_monthly(t2m_1, TARGET_LAT, times_c)
    spei3_1 = compute_spei3_oudin(tp_1, pet_1, times_c.month.values)

    with np.errstate(invalid="ignore"):
        ann_tp = np.nanmean(tp_1, axis=0) * 12.0
        ann_pet = np.nanmean(pet_1, axis=0) * 12.0
        ann_gpp = np.nanmean(gpp_1, axis=0) * 12.0
        tas_mean_1 = np.nanmean(t2m_1, axis=0)
        ai_oud = np.where(ann_pet > 1.0, ann_tp / ann_pet, np.nan)

    dry_veg_all = np.isfinite(ai_oud) & (ai_oud < AI_DRYLAND_THRESH) & np.isfinite(ann_gpp) & (ann_gpp >= MIN_ANNUAL_GPP)
    dry_veg_nat = dry_veg_all & np.isfinite(crop_1) & (crop_1 <= 20.0)
    area_1d = compute_pixel_area_m2(TARGET_LAT, 1.0, 1.0)

    res_all = evaluate_window_metrics(smrz_1, gpp_1, spei3_1, tas_mean_1, times_c.month.values, dry_veg_all, area_1d, "OBS_1p0_Dryland_All")
    res_nat = evaluate_window_metrics(smrz_1, gpp_1, spei3_1, tas_mean_1, times_c.month.values, dry_veg_nat, area_1d, "OBS_1p0_Dryland_Nat")
    bundle = {"all_dryland": res_all, "natural_dryland": res_nat}
    with open(OBS_1P0_CACHE, "w", encoding="utf-8") as fh:
        json.dump(bundle, fh, indent=2)
    del tp_1, t2m_1, gpp_1, smrz_1, pet_1, spei3_1
    gc.collect()
    return bundle


def open_cmip6_var_1p0(
    fs: gcsfs.GCSFileSystem,
    zstore: str,
    var_name: str,
    start_yr: int,
    end_yr: int,
) -> Tuple[np.ndarray, pd.DatetimeIndex]:
    """Lazily open CMIP6 Zarr from GCS, slice [start_yr..end_yr], and regrid to 1.0 deg."""
    time_coder = xr.coders.CFDatetimeCoder(use_cftime=True)
    ds = xr.open_zarr(fs.get_mapper(zstore), consolidated=True, decode_times=time_coder)
    da = ds[var_name]

    ren = {}
    if "latitude" in da.dims and "lat" not in da.dims:
        ren["latitude"] = "lat"
    if "longitude" in da.dims and "lon" not in da.dims:
        ren["longitude"] = "lon"
    if ren:
        da = da.rename(ren)

    yrs = np.array([int(t.year) for t in da["time"].values])
    mos = np.array([int(t.month) for t in da["time"].values])
    sel_idx = np.where((yrs >= start_yr) & (yrs <= end_yr))[0]
    da = da.isel(time=sel_idx)
    yrs = yrs[sel_idx]
    mos = mos[sel_idx]

    lon_vals = ((da["lon"].values.astype(np.float64) + 180.0) % 360.0) - 180.0
    da = da.assign_coords(lon=lon_vals).sortby("lon")
    _, uniq_lon = np.unique(da["lon"].values, return_index=True)
    if len(uniq_lon) < da.sizes["lon"]:
        da = da.isel(lon=uniq_lon)
    da = da.sortby("lat").sel(lat=slice(-64.0, 79.0))

    da = da.load().astype(np.float32)

    west = da.isel(lon=-1).assign_coords(lon=float(da["lon"].values[-1]) - 360.0)
    east = da.isel(lon=0).assign_coords(lon=float(da["lon"].values[0]) + 360.0)
    da_pad = xr.concat([west, da, east], dim="lon")
    da_1p0 = da_pad.interp(lat=TARGET_LAT, lon=TARGET_LON, method="linear").astype(np.float32)
    arr = da_1p0.values
    times = pd.to_datetime([f"{y:04d}-{m:02d}-01" for y, m in zip(yrs, mos)])
    ds.close()
    del da, west, east, da_pad, da_1p0
    return arr, times


def build_cmip6_catalog(logger: logging.Logger) -> pd.DataFrame:
    cat_path = TABLE_DIR / "cmip6_phase3_model_catalog_expanded.csv"
    if cat_path.exists():
        cat = pd.read_csv(cat_path)
        logger.info("Loaded expanded CMIP6 catalog (%d models, %d with ssp245) from %s",
                    len(cat), int(cat["has_ssp245"].sum()), cat_path)
        return cat
    raise FileNotFoundError(f"Expected catalog at {cat_path}")


def process_single_model(row: pd.Series, fs: gcsfs.GCSFileSystem, logger: logging.Logger) -> List[Dict[str, object]]:
    """Run full Phase 3 benchmark + ssp245/ssp585 projection pipeline for one CMIP6 model."""
    src = str(row["source_id"])
    mem = str(row["member_id"])
    has_245 = bool(row["has_ssp245"])
    area_1d = compute_pixel_area_m2(TARGET_LAT, 1.0, 1.0)
    logger.info("-" * 104)
    logger.info("Processing CMIP6 Model: %s (%s) | has_ssp245=%s", src, mem, has_245)

    def _load_bundle(exp: str, y0: int, y1: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.DatetimeIndex]:
        gpp_raw, t_idx = open_cmip6_var_1p0(fs, str(row[f"{exp}_gpp_zstore"]), "gpp", y0, y1)
        pr_raw, _ = open_cmip6_var_1p0(fs, str(row[f"{exp}_pr_zstore"]), "pr", y0, y1)
        tas_k, _ = open_cmip6_var_1p0(fs, str(row[f"{exp}_tas_zstore"]), "tas", y0, y1)
        sm_raw, _ = open_cmip6_var_1p0(fs, str(row[f"{exp}_mrso_zstore"]), "mrso", y0, y1)

        days = t_idx.days_in_month.values.astype(np.float32)[:, None, None]
        gpp_mo = np.maximum(gpp_raw * np.float32(1000.0 * 86400.0) * days, 0.0)
        pr_mo = np.maximum(pr_raw * np.float32(86400.0) * days, 0.0)
        sm_mo = np.where(np.isfinite(sm_raw) & (sm_raw > 0.0), sm_raw, np.nan).astype(np.float32)
        del gpp_raw, pr_raw, sm_raw
        return sm_mo, gpp_mo, pr_mo, tas_k, t_idx

    # 1. Historical Baseline (1985-2014, 30 yr)
    sm_h, gpp_h, pr_h, tas_h, t_h = _load_bundle("historical", 1985, 2014)
    pet_h = compute_oudin_pet_monthly(tas_h, TARGET_LAT, t_h)

    with np.errstate(invalid="ignore"):
        ann_p_h = np.nanmean(pr_h, axis=0) * 12.0
        ann_pet_h = np.nanmean(pet_h, axis=0) * 12.0
        ann_gpp_h = np.nanmean(gpp_h, axis=0) * 12.0
        tas_mean_h = np.nanmean(tas_h, axis=0)
        ai_h = np.where(ann_pet_h > 1.0, ann_p_h / ann_pet_h, np.nan)
    dry_veg_hist = (
        np.isfinite(ai_h) & (ai_h < AI_DRYLAND_THRESH)
        & np.isfinite(ann_gpp_h) & (ann_gpp_h >= MIN_ANNUAL_GPP)
        & np.isfinite(sm_h).any(axis=0)
    )
    spei_h = compute_spei3_oudin(pr_h, pet_h, t_h.month.values)

    results: List[Dict[str, object]] = []
    r_hist = evaluate_window_metrics(sm_h, gpp_h, spei_h, tas_mean_h, t_h.month.values, dry_veg_hist, area_1d, "Hist_1985_2014")
    results.append({"source_id": src, "member_id": mem, "has_ssp245": has_245, "scenario": "historical", "period": "1985-2014", **r_hist})

    # 2. Modern Benchmark (2000-03..2024-12): historical (2000-2014) + ssp245 (or ssp585) (2015-2024)
    stitch_exp = "ssp245" if has_245 else "ssp585"
    sm_f1, gpp_f1, pr_f1, tas_f1, t_f1 = _load_bundle(stitch_exp, 2015, 2024)
    idx_2000 = np.where(t_h >= pd.Timestamp("2000-03-01"))[0]
    sm_mod = np.concatenate([sm_h[idx_2000], sm_f1], axis=0)
    gpp_mod = np.concatenate([gpp_h[idx_2000], gpp_f1], axis=0)
    pr_mod = np.concatenate([pr_h[idx_2000], pr_f1], axis=0)
    tas_mod = np.concatenate([tas_h[idx_2000], tas_f1], axis=0)
    t_mod = t_h[idx_2000].append(t_f1)
    pet_mod = compute_oudin_pet_monthly(tas_mod, TARGET_LAT, t_mod)
    spei_mod = compute_spei3_oudin(pr_mod, pet_mod, t_mod.month.values)

    with np.errstate(invalid="ignore"):
        ai_mod = np.where(np.nanmean(pet_mod, axis=0) * 12.0 > 1.0, (np.nanmean(pr_mod, axis=0) * 12.0) / (np.nanmean(pet_mod, axis=0) * 12.0), np.nan)
        ann_gpp_mod = np.nanmean(gpp_mod, axis=0) * 12.0
        tas_mean_mod = np.nanmean(tas_mod, axis=0)
    dry_veg_mod = np.isfinite(ai_mod) & (ai_mod < AI_DRYLAND_THRESH) & np.isfinite(ann_gpp_mod) & (ann_gpp_mod >= MIN_ANNUAL_GPP) & np.isfinite(sm_mod).any(axis=0)

    r_mod = evaluate_window_metrics(sm_mod, gpp_mod, spei_mod, tas_mean_mod, t_mod.month.values, dry_veg_mod, area_1d, "Modern_2000_2024")
    results.append({"source_id": src, "member_id": mem, "has_ssp245": has_245, "scenario": "modern", "period": "2000-2024", **r_mod})
    del sm_f1, gpp_f1, pr_f1, tas_f1, sm_mod, gpp_mod, pr_mod, tas_mod, pet_mod, spei_mod
    gc.collect()

    # 3. Future Scenarios (ssp245 & ssp585): Mid (2041-2070) & Late (2071-2100)
    #    SPEI-3 standardized against 1985-2014 historical baseline; fixed historical dryland mask.
    for scen in (["ssp245", "ssp585"] if has_245 else ["ssp585"]):
        for p_lbl, y0, y1 in (("2041-2070", 2041, 2070), ("2071-2100", 2071, 2100)):
            sm_f, gpp_f, pr_f, tas_f, t_f = _load_bundle(scen, y0, y1)
            pet_f = compute_oudin_pet_monthly(tas_f, TARGET_LAT, t_f)
            with np.errstate(invalid="ignore"):
                tas_mean_f = np.nanmean(tas_f, axis=0)

            pr_cat = np.concatenate([pr_h, pr_f], axis=0)
            pet_cat = np.concatenate([pet_h, pet_f], axis=0)
            mo_cat = np.concatenate([t_h.month.values, t_f.month.values])
            base_m = np.zeros(len(mo_cat), dtype=bool)
            base_m[: len(t_h)] = True
            spei_cat = compute_spei3_oudin(pr_cat, pet_cat, mo_cat, base_mask_t=base_m)
            spei_f = spei_cat[len(t_h) :]
            del pr_cat, pet_cat, spei_cat

            r_fut = evaluate_window_metrics(sm_f, gpp_f, spei_f, tas_mean_f, t_f.month.values, dry_veg_hist, area_1d, f"{scen}_{p_lbl}")
            results.append({"source_id": src, "member_id": mem, "has_ssp245": has_245, "scenario": scen, "period": p_lbl, **r_fut})
            del sm_f, gpp_f, pr_f, tas_f, pet_f, spei_f
            gc.collect()

    del sm_h, gpp_h, pr_h, tas_h, pet_h, spei_h
    gc.collect()
    logger.info("  [%s] Done | Modern tau=%.2f, T_hyd=%.2f, T_bio=%.2f, P90=%.2f, b_p90(nf)=%+.3f | Peak RSS=%.1f MB (%.2f GB)",
                src, r_mod["tau_root_med"], r_mod["t_hydro_mean"], r_mod["t_bio_mean"],
                r_mod["p90_rec_pix_mean"], r_mod["slope_p90_tau_nofreeze"], get_peak_mb(), get_peak_mb() / 1024.0)
    return results


def summarize_mme_and_constraints(
    out_df: pd.DataFrame,
    obs_all: Dict[str, float],
    obs_nat: Dict[str, float],
    logger: logging.Logger,
) -> None:
    """Compute MME Median/IQR, OBS-vs-MME Bias Diagnosis, and Observationally Constrained Projections."""
    cmip = out_df[out_df["source_id"] != "OBS_GLEAM_GOSIF"].copy()
    metrics = [
        "tau_root_med", "t_total_mean", "t_hydro_mean", "hydro_share_pct", "t_bio_mean",
        "p90_rec_pix_mean", "ext6_pct", "c_dur_PgC", "c_rec_PgC", "c_tot_PgC",
        "legacy_carbon_pct", "compound_frac_pct", "ratchet_hi_c_ratio", "ratchet_hi_res_drop",
        "slope_res_tau", "slope_p90_tau", "slope_res_tau_nofreeze", "slope_p90_tau_nofreeze",
    ]

    # 1. MME Summary (Median, Q25, Q75, IQR, Mean)
    mme_rows = []
    for (scen, per), g in cmip.groupby(["scenario", "period"]):
        row: Dict[str, object] = {"scenario": scen, "period": per, "n_models": int(g["source_id"].nunique())}
        for m in metrics:
            v = g[m].dropna().values
            if v.size == 0:
                row[f"{m}_med"] = row[f"{m}_q25"] = row[f"{m}_q75"] = row[f"{m}_iqr"] = np.nan
            else:
                q25, med, q75 = np.percentile(v, [25, 50, 75])
                row[f"{m}_med"] = float(med)
                row[f"{m}_q25"] = float(q25)
                row[f"{m}_q75"] = float(q75)
                row[f"{m}_iqr"] = float(q75 - q25)
        mme_rows.append(row)

    mme_df = pd.DataFrame(mme_rows)
    mme_path = TABLE_DIR / "phase3_cmip6_mme_summary.csv"
    mme_df.to_csv(mme_path, index=False)

    logger.info("=" * 112)
    logger.info("MME SUMMARY (MEDIAN [IQR]):")
    for _, r in mme_df.iterrows():
        logger.info(
            "  %-10s | %-9s (n=%2d) | tau=%.2f [%.2f] | Hyd=%.2f(%.0f%%) Bio=%.2f | P90=%.2f [%.2f] | Ext6=%.1f%% | C_tot=%.2f [%.2f] PgC (C_rec=%.2f, Leg=%.1f%%) | Comp=%.1f%% | RatC=%.2fx | b_p90_nf=%+.3f",
            r["scenario"], r["period"], int(r["n_models"]),
            r["tau_root_med_med"], r["tau_root_med_iqr"],
            r["t_hydro_mean_med"], r["hydro_share_pct_med"], r["t_bio_mean_med"],
            r["p90_rec_pix_mean_med"], r["p90_rec_pix_mean_iqr"],
            r["ext6_pct_med"], r["c_tot_PgC_med"], r["c_tot_PgC_iqr"],
            r["c_rec_PgC_med"], r["legacy_carbon_pct_med"],
            r["compound_frac_pct_med"], r["ratchet_hi_c_ratio_med"], r["slope_p90_tau_nofreeze_med"],
        )

    # 2. Historical Bias Diagnosis (OBS 1.0 deg All Dryland vs. MME 2000-2024)
    mod_mme = mme_df[(mme_df["scenario"] == "modern") & (mme_df["period"] == "2000-2024")].iloc[0]
    bias_rows = []
    for m in metrics:
        o_all = float(obs_all.get(m, np.nan))
        o_nat = float(obs_nat.get(m, np.nan))
        m_med = float(mod_mme[f"{m}_med"])
        m_iqr = float(mod_mme[f"{m}_iqr"])
        bias = m_med - o_all
        pct_bias = 100.0 * bias / abs(o_all) if np.isfinite(o_all) and abs(o_all) > 1e-6 else np.nan
        ratio = o_all / m_med if np.isfinite(m_med) and abs(m_med) > 1e-6 else np.nan
        bias_rows.append(
            {
                "metric": m,
                "obs_all_dryland": o_all,
                "obs_nat_dryland": o_nat,
                "mme_2000_2024_med": m_med,
                "mme_2000_2024_iqr": m_iqr,
                "bias_mme_minus_obs": bias,
                "pct_bias_vs_obs": pct_bias,
                "obs_over_mme_ratio": ratio,
            }
        )
    bias_df = pd.DataFrame(bias_rows)
    bias_path = TABLE_DIR / "phase3_cmip6_bias_diagnosis.csv"
    bias_df.to_csv(bias_path, index=False)

    logger.info("=" * 112)
    logger.info("HISTORICAL BIAS DIAGNOSIS (OBS 1.0 deg All-Dryland vs. 10-Model MME 2000-2024):")
    for _, r in bias_df.iterrows():
        logger.info(
            "  %-24s | OBS_all=%7.3f | OBS_nat=%7.3f | MME=%7.3f (IQR=%6.3f) | Bias=%+7.3f (%+6.1f%%) | OBS/MME=%.2fx",
            r["metric"], r["obs_all_dryland"], r["obs_nat_dryland"],
            r["mme_2000_2024_med"], r["mme_2000_2024_iqr"],
            r["bias_mme_minus_obs"], r["pct_bias_vs_obs"], r["obs_over_mme_ratio"],
        )

    # 3. Observationally Constrained Future Projections (Per-Model Ratio Scaling -> MME Median & IQR)
    mod_by_src = cmip[(cmip["scenario"] == "modern") & (cmip["period"] == "2000-2024")].set_index("source_id")
    oc_indiv_rows = []
    for _, r in cmip[cmip["scenario"].isin(["ssp245", "ssp585"])].iterrows():
        src = str(r["source_id"])
        if src not in mod_by_src.index:
            continue
        m0 = mod_by_src.loc[src]
        sf_p90 = obs_all["p90_rec_pix_mean"] / max(float(m0["p90_rec_pix_mean"]), 1e-6)
        sf_tbio = obs_all["t_bio_mean"] / max(float(m0["t_bio_mean"]), 1e-6)
        sf_crec = obs_all["c_rec_PgC"] / max(float(m0["c_rec_PgC"]), 1e-6)
        sf_ctot = obs_all["c_tot_PgC"] / max(float(m0["c_tot_PgC"]), 1e-6)
        sf_leg = obs_all["legacy_carbon_pct"] / max(float(m0["legacy_carbon_pct"]), 1e-6)

        oc_indiv_rows.append(
            {
                "source_id": src,
                "scenario": r["scenario"],
                "period": r["period"],
                "raw_p90": float(r["p90_rec_pix_mean"]),
                "oc_p90": float(r["p90_rec_pix_mean"]) * sf_p90,
                "raw_t_bio": float(r["t_bio_mean"]),
                "oc_t_bio": float(r["t_bio_mean"]) * sf_tbio,
                "raw_c_rec_PgC": float(r["c_rec_PgC"]),
                "oc_c_rec_PgC_ratio": float(r["c_rec_PgC"]) * sf_crec,
                "oc_c_rec_PgC_legshare": float(r["c_rec_PgC"]) * sf_leg,
                "raw_c_tot_PgC": float(r["c_tot_PgC"]),
                "oc_c_tot_PgC": float(r["c_tot_PgC"]) * sf_ctot,
            }
        )
    oc_indiv = pd.DataFrame(oc_indiv_rows)

    oc_sum_rows = []
    for (scen, per), g in oc_indiv.groupby(["scenario", "period"]):
        row_s: Dict[str, object] = {"scenario": scen, "period": per, "n_models": int(len(g))}
        for col in ("raw_p90", "oc_p90", "raw_t_bio", "oc_t_bio", "raw_c_rec_PgC", "oc_c_rec_PgC_ratio", "oc_c_rec_PgC_legshare", "raw_c_tot_PgC", "oc_c_tot_PgC"):
            q25, med, q75 = np.percentile(g[col].dropna().values, [25, 50, 75])
            row_s[f"{col}_med"] = float(med)
            row_s[f"{col}_iqr"] = float(q75 - q25)
        oc_sum_rows.append(row_s)

    oc_df = pd.DataFrame(oc_sum_rows)
    oc_path = TABLE_DIR / "phase3_cmip6_obs_constrained_projections.csv"
    oc_df.to_csv(oc_path, index=False)

    logger.info("=" * 112)
    logger.info("OBSERVATIONALLY CONSTRAINED FUTURE PROJECTIONS (OBS/Model Ratio Scaling -> MME Median [IQR]):")
    for _, r in oc_df.iterrows():
        logger.info(
            "  %-7s | %-9s (n=%2d) | P90: raw=%.2f -> OC=%.2f [%.2f] GS mo | T_bio: raw=%.2f -> OC=%.2f GS mo | C_rec: raw=%.2f -> OC_ratio=%.2f [%.2f] / OC_leg=%.2f PgC | C_tot: raw=%.2f -> OC=%.2f [%.2f] PgC",
            r["scenario"], r["period"], int(r["n_models"]),
            r["raw_p90_med"], r["oc_p90_med"], r["oc_p90_iqr"],
            r["raw_t_bio_med"], r["oc_t_bio_med"],
            r["raw_c_rec_PgC_med"], r["oc_c_rec_PgC_ratio_med"], r["oc_c_rec_PgC_ratio_iqr"],
            r["oc_c_rec_PgC_legshare_med"], r["raw_c_tot_PgC_med"], r["oc_c_tot_PgC_med"], r["oc_c_tot_PgC_iqr"],
        )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 3 CMIP6 ESM Diagnosis & Future Projections (1.0 deg).")
    p.add_argument("--models", nargs="+", default=None, help="Specific source_id(s) to run")
    p.add_argument("--all", action="store_true", help="Run all 10 qualifying GPP models in catalog")
    p.add_argument("--out-csv", type=Path, default=TABLE_DIR / "phase3_cmip6_all10_models.csv")
    p.add_argument("--log-file", type=Path, default=LOG_DIR / "run_cmip6_phase3_mme.log")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    CMIP6_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(args.log_file)

    logger.info("Starting Phase 3 CMIP6 Full Multi-Model Ensemble (MME) Diagnosis & Projections")
    logger.info("METHODOLOGY SPEC | Future SPEI-3 standardization baseline: 1985-2014 (30-yr historical calendar-month mean & std)")
    logger.info("METHODOLOGY SPEC | Future spatial domain: Fixed historical dryland vegetated mask (AI_oudin_1985_2014 < 0.65 & GPP_1985_2014 >= 150 g C m-2 yr-1)")
    logger.info("METHODOLOGY SPEC | Cold-dry/permafrost sensitivity filter: mean_annual_tas > 273.15 K & tau <= 24.0 mo")

    obs_bundle = compute_obs_1p0_benchmark(logger)
    obs_all = obs_bundle["all_dryland"]
    obs_nat = obs_bundle["natural_dryland"]

    logger.info("=" * 112)
    logger.info("OBSERVATION BENCHMARK AT 1.0 DEG (2000-03..2024-12, GLEAM SMrz + GOSIF GPP + Oudin SPEI-3)")
    for tag, ob in (("OBS_All_Dryland", obs_all), ("OBS_Nat_Dryland", obs_nat)):
        logger.info(
            "  %-16s | pix=%4d (nf=%4d) | tau=%.2f | Hyd=%.2f(%.0f%%) Bio=%.2f | P90=%.2f | Ext6=%.1f%% | C_tot=%.2f PgC (C_rec=%.2f, Leg=%.1f%%) | b_res_nf=%+.3f b_p90_nf=%+.3f",
            tag, ob["n_dry_veg_pix"], ob["n_pix_nofreeze"], ob["tau_root_med"],
            ob["t_hydro_mean"], ob["hydro_share_pct"], ob["t_bio_mean"], ob["p90_rec_pix_mean"],
            ob["ext6_pct"], ob["c_tot_PgC"], ob["c_rec_PgC"], ob["legacy_carbon_pct"],
            ob["slope_res_tau_nofreeze"], ob["slope_p90_tau_nofreeze"],
        )

    cat = build_cmip6_catalog(logger)
    if args.models:
        cat_run = cat[cat["source_id"].isin(args.models)].copy()
    elif args.all:
        cat_run = cat.copy()
    else:
        cat_run = cat.head(1).copy()

    fs = gcsfs.GCSFileSystem(token="anon", session_kwargs={"trust_env": True})
    all_rows: List[Dict[str, object]] = [
        {"source_id": "OBS_GLEAM_GOSIF", "member_id": "all_dryland", "has_ssp245": True, "scenario": "obs", "period": "2000-2024", **obs_all},
        {"source_id": "OBS_GLEAM_GOSIF", "member_id": "nat_dryland", "has_ssp245": True, "scenario": "obs", "period": "2000-2024", **obs_nat},
    ]

    failed_models: List[str] = []
    for _, row in cat_run.iterrows():
        src = str(row["source_id"])
        m_cache = CMIP6_CACHE_DIR / f"cmip6_v2_{src}_{row['member_id']}.json"
        if m_cache.exists():
            with open(m_cache, "r", encoding="utf-8") as fh:
                m_res = json.load(fh)
            logger.info("[RESUME] Loaded cached v2 results for %s", src)
            all_rows.extend(m_res)
            continue
        try:
            m_res = process_single_model(row, fs, logger)
            with open(m_cache, "w", encoding="utf-8") as fh:
                json.dump(m_res, fh, indent=2)
            all_rows.extend(m_res)
        except Exception as exc:
            logger.error("FAILED processing %s: %s", src, exc)
            failed_models.append(src)

    out_df = pd.DataFrame(all_rows)
    out_df.to_csv(args.out_csv, index=False)
    logger.info("Saved all individual model results to %s (n_rows=%d, failed=%s)", args.out_csv, len(out_df), failed_models)

    if len(out_df[out_df["source_id"] != "OBS_GLEAM_GOSIF"]) > 0:
        summarize_mme_and_constraints(out_df, obs_all, obs_nat, logger)

    logger.info("=" * 112)
    logger.info("Phase 3 MME completed cleanly. Peak RSS = %.1f MB (%.2f GB) | Safe (<6 GB): %s",
                get_peak_mb(), get_peak_mb() / 1024.0, get_peak_mb() < 6144.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
