#!/usr/bin/env python3
"""
P0-1 Audit (Stage 1): Compound Drought Window Overlap & Negative GPP Deficit Double-Counting Audit.

Strict isolation:
  - Reads only from data/processed/ and outputs/tables/ (never modifies them).
  - Writes all outputs strictly to outputs/audit_p0/:
      * stage1_carbon_dedup_comparison.csv
      * stage1_cmip6_dedup_comparison.csv
      * stage1_audit_diagnostics.json

Core Audit Logic:
  1. Observational 0.25 deg global pure natural drylands (n=36,113, 2000-03..2024-12, 298 months):
     - Replicates exact event detection of src/metrics/calc_mechanism_carbon_global.py.
     - Computes BOTH:
         (a) Original event-loop integration (allowing overlap when event k+1 starts before event k ends/recovers)
         (b) Strict non-overlapping unique monthly timeline (298 months):
             Once event k+1 triggers at t_start_{k+1}, event k's during-drought and recovery windows are
             strictly truncated at t_start_{k+1} - 1 (exclusive bound = t_start_{k+1}), enforcing:
               * every pixel-month negative dGPP_phys is attributed at most once
               * in-drought (phase=1) strictly takes precedence over post-drought recovery (phase=2)
     - Tracks exact overlapping pixel-months (rec-overlap vs dur-overlap) and exact double-counted Tg/Pg C.
     - Compares Grand Total, 6 tau_root bins, High/Low memory regimes, and Memory Ratchet (Isolated vs Compound).
  2. CMIP6 1.0 deg (10 models, historical 1985-2014, modern 2000-2024, ssp245/ssp585 2041-2070 & 2071-2100)
     plus OBS 1.0 deg benchmark:
     - Runs identical side-by-side Original vs Dedup carbon accounting and outputs per-model + MME comparison.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import resource
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import netCDF4 as nc4
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ALIGNED_NC = PROJECT_ROOT / "data" / "processed" / "global_phase2_aligned_0p25.nc"
METRICS_NC = PROJECT_ROOT / "data" / "processed" / "global_phase2_metrics_0p25.nc"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
AUDIT_DIR = PROJECT_ROOT / "outputs" / "audit_p0"

# Exact constants from calc_mechanism_carbon_global.py
MIN_ANNUAL_GPP = 150.0
AI_DRYLAND_THRESH = 0.65
CROP_NATURAL_MAX = 20.0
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
LAT_STRIP_SIZE = 30
EARTH_RADIUS_M = 6371000.0


def setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("audit_stage1_carbon_dedup")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(log_path, mode="w", encoding="utf-8")):
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


def get_peak_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _read_nc_f32(var: nc4.Variable, slices: Tuple) -> np.ndarray:
    raw = var[slices]
    if np.ma.isMaskedArray(raw):
        return np.ma.filled(raw, np.nan).astype(np.float32)
    return np.asarray(raw, dtype=np.float32)


def compute_pixel_area_m2(lats_deg: np.ndarray, dlat: float = 0.25, dlon: float = 0.25) -> np.ndarray:
    lat_s = np.deg2rad(lats_deg - dlat / 2.0)
    lat_n = np.deg2rad(lats_deg + dlat / 2.0)
    dlon_rad = np.deg2rad(dlon)
    return (EARTH_RADIUS_M ** 2) * dlon_rad * np.abs(np.sin(lat_n) - np.sin(lat_s))


def extract_anomalies_2d(
    arr_nt: np.ndarray, months_1d: np.ndarray, standardize: bool = True
) -> np.ndarray:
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

    full_mask = n_valid == n_t
    if full_mask.any():
        yf = y[full_mask]
        yf_m = yf.mean(axis=1, keepdims=True)
        slope = ((yf - yf_m) @ x_c) / sxx
        detrended[full_mask] = (yf - yf_m) - slope[:, None] * x_c[None, :]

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

    out = np.full((n_pix, n_t), np.nan, dtype=np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        for mo in range(1, 13):
            mo_idx = np.where(months_1d == mo)[0]
            if mo_idx.size < 2:
                continue
            sub = detrended[:, mo_idx]
            cnt = np.isfinite(sub).sum(axis=1)
            mu = np.nanmean(sub, axis=1)
            if standardize:
                sd = np.nanstd(sub, axis=1, ddof=1)
                ok = (cnt >= 2) & np.isfinite(sd) & (sd > 1e-6)
                val = np.where(ok[:, None], (sub - mu[:, None]) / sd[:, None], np.nan)
            else:
                ok = cnt >= 2
                val = np.where(ok[:, None], sub - mu[:, None], np.nan)
            out[:, mo_idx] = val.astype(np.float32)

    return out


def extract_pixel_events_and_dedup(
    s: np.ndarray,
    gz: np.ndarray,
    gp: np.ndarray,
    sz: np.ndarray,
    is_gs: np.ndarray,
    has_smrz: bool,
) -> Tuple[List[Dict[str, float]], Dict[str, float]]:
    """
    Extract severe drought events for a single pixel, compute BOTH original and strictly
    deduplicated carbon losses on the unique monthly timeline, and return exact overlap diagnostics.
    """
    n_t = len(s)
    in_dr = np.isfinite(s) & (s < DROUGHT_SPEI_THRESH)

    raw_events: List[Dict[str, float]] = []
    prev_gpp_rec_idx = -1
    prev_smrz_rec_idx = -1
    has_prev_severe = False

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

            is_compound = 0
            if has_prev_severe:
                if (t_start <= prev_gpp_rec_idx) or (has_smrz and t_start <= prev_smrz_rec_idx):
                    is_compound = 1

            met_end = -1
            for k in range(t_end + 1, n_t):
                if np.isfinite(s[k]) and (s[k] >= DROUGHT_END_SPEI_THRESH):
                    met_end = k
                    break

            if met_end < 0:
                t_tot = float(MAX_GS_RECOVERY_MONTHS)
                gpp_rec_idx = n_t
                c_dur_end = n_t
                c_rec_end = n_t
            else:
                c_dur_end = met_end
                gs_cnt = 0
                gpp_rec_idx = n_t
                rec_found = False
                for k in range(met_end, n_t):
                    if not is_gs[k]:
                        continue
                    if np.isfinite(gz[k]) and (gz[k] >= RECOVERY_THRESH):
                        t_tot = float(gs_cnt)
                        gpp_rec_idx = k
                        rec_found = True
                        break
                    gs_cnt += 1
                    if gs_cnt >= MAX_GS_RECOVERY_MONTHS:
                        t_tot = float(MAX_GS_RECOVERY_MONTHS)
                        gpp_rec_idx = k + 1
                        rec_found = True
                        break
                if not rec_found:
                    t_tot = float(min(gs_cnt, MAX_GS_RECOVERY_MONTHS))
                    gpp_rec_idx = n_t
                c_rec_end = gpp_rec_idx

            if has_smrz:
                if met_end < 0:
                    t_hyd_raw = float(MAX_GS_RECOVERY_MONTHS)
                    smrz_rec_idx = n_t
                else:
                    gs_h = 0
                    smrz_rec_idx = n_t
                    h_found = False
                    for k in range(met_end, n_t):
                        if not is_gs[k]:
                            continue
                        if np.isfinite(sz[k]) and (sz[k] >= RECOVERY_THRESH):
                            t_hyd_raw = float(gs_h)
                            smrz_rec_idx = k
                            h_found = True
                            break
                        gs_h += 1
                        if gs_h >= MAX_GS_RECOVERY_MONTHS:
                            t_hyd_raw = float(MAX_GS_RECOVERY_MONTHS)
                            smrz_rec_idx = k + 1
                            h_found = True
                            break
                    if not h_found:
                        t_hyd_raw = float(min(gs_h, MAX_GS_RECOVERY_MONTHS))
                        smrz_rec_idx = n_t
                t_hyd_eff = min(t_hyd_raw, t_tot)
                t_bio = max(0.0, t_tot - t_hyd_raw)
            else:
                t_hyd_raw = np.nan
                t_hyd_eff = np.nan
                t_bio = np.nan
                smrz_rec_idx = -1

            raw_events.append(
                {
                    "t_start": t_start,
                    "t_end": t_end,
                    "met_end": met_end,
                    "c_dur_end": c_dur_end,
                    "c_rec_end": c_rec_end,
                    "res": min_gpp,
                    "t_tot": t_tot,
                    "t_hyd": t_hyd_eff,
                    "t_bio": t_bio,
                    "t_hyd_raw": t_hyd_raw,
                    "is_compound": is_compound,
                }
            )
            has_prev_severe = True
            prev_gpp_rec_idx = gpp_rec_idx
            prev_smrz_rec_idx = smrz_rec_idx
        else:
            t += 1

    diag = {
        "n_overlap_months_total": 0,
        "n_overlap_months_rec": 0,
        "n_overlap_months_dur": 0,
        "n_events_truncated": 0,
        "n_events_rec_truncated": 0,
        "n_events_dur_truncated": 0,
        "double_counted_dur_gCm2": 0.0,
        "double_counted_rec_gCm2": 0.0,
        "double_counted_tot_gCm2": 0.0,
    }
    if not raw_events:
        return raw_events, diag

    # Precompute non-negative deficit per month on unique timeline
    neg_gp = np.where(np.isfinite(gp), np.maximum(-gp.astype(np.float64), 0.0), 0.0)
    phase_timeline = np.zeros(n_t, dtype=np.int8)  # 0=none, 1=dur, 2=rec

    n_ev = len(raw_events)
    for idx, ev in enumerate(raw_events):
        t_start = int(ev["t_start"])
        met_end = int(ev["met_end"])
        c_dur_end = int(ev["c_dur_end"])
        c_rec_end = int(ev["c_rec_end"])
        next_start = int(raw_events[idx + 1]["t_start"]) if (idx + 1 < n_ev) else n_t

        # Original (untruncated)
        c_dur_orig = float(neg_gp[t_start:c_dur_end].sum()) if c_dur_end > t_start else 0.0
        if met_end >= 0 and c_rec_end > met_end:
            c_rec_orig = float(neg_gp[met_end:c_rec_end].sum())
        else:
            c_rec_orig = 0.0

        # Deduplicated (strictly truncated at next_start)
        c_dur_end_dedup = min(c_dur_end, next_start)
        c_dur_dedup = float(neg_gp[t_start:c_dur_end_dedup].sum()) if c_dur_end_dedup > t_start else 0.0

        if met_end >= 0 and met_end < next_start and c_rec_end > met_end:
            c_rec_end_dedup = min(c_rec_end, next_start)
            c_rec_dedup = float(neg_gp[met_end:c_rec_end_dedup].sum()) if c_rec_end_dedup > met_end else 0.0
        else:
            c_rec_end_dedup = met_end if met_end >= 0 else n_t
            c_rec_dedup = 0.0

        # Verify strict uniqueness on pixel timeline
        if c_dur_end_dedup > t_start:
            assert np.all(phase_timeline[t_start:c_dur_end_dedup] == 0), "Overlap in dedup dur!"
            phase_timeline[t_start:c_dur_end_dedup] = 1
        if met_end >= 0 and met_end < next_start and c_rec_end_dedup > met_end:
            assert np.all(phase_timeline[met_end:c_rec_end_dedup] == 0), "Overlap in dedup rec!"
            phase_timeline[met_end:c_rec_end_dedup] = 2

        # Overlap diagnostics
        dur_ov_mo = max(0, c_dur_end - c_dur_end_dedup)
        if met_end >= 0 and c_rec_end > met_end:
            if met_end >= next_start:
                rec_ov_mo = c_rec_end - met_end
            else:
                rec_ov_mo = max(0, c_rec_end - c_rec_end_dedup)
        else:
            rec_ov_mo = 0

        if dur_ov_mo > 0:
            diag["n_overlap_months_dur"] += dur_ov_mo
            diag["n_events_dur_truncated"] += 1
        if rec_ov_mo > 0:
            diag["n_overlap_months_rec"] += rec_ov_mo
            diag["n_events_rec_truncated"] += 1
        if (dur_ov_mo > 0) or (rec_ov_mo > 0):
            diag["n_overlap_months_total"] += (dur_ov_mo + rec_ov_mo)
            diag["n_events_truncated"] += 1

        ev["c_dur_orig"] = c_dur_orig
        ev["c_rec_orig"] = c_rec_orig
        ev["c_dur_dedup"] = c_dur_dedup
        ev["c_rec_dedup"] = c_rec_dedup
        diag["double_counted_dur_gCm2"] += (c_dur_orig - c_dur_dedup)
        diag["double_counted_rec_gCm2"] += (c_rec_orig - c_rec_dedup)
        diag["double_counted_tot_gCm2"] += ((c_dur_orig + c_rec_orig) - (c_dur_dedup + c_rec_dedup))

    # Sanity check: total dedup carbon equals sum over phase_timeline > 0
    sum_dedup = sum(e["c_dur_dedup"] + e["c_rec_dedup"] for e in raw_events)
    sum_timeline = float(neg_gp[phase_timeline > 0].sum())
    assert abs(sum_dedup - sum_timeline) < 1e-4, f"Timeline mismatch: {sum_dedup} vs {sum_timeline}"

    return raw_events, diag


def run_obs_0p25_audit(logger: logging.Logger) -> Dict[str, object]:
    logger.info("=" * 100)
    logger.info("STAGE 1A: OBSERVATIONAL 0.25 deg GLOBAL NATURAL DRYLANDS CARBON DEDUP AUDIT")
    logger.info("=" * 100)

    with nc4.Dataset(METRICS_NC, mode="r") as dsm:
        lats = _read_nc_f32(dsm.variables["lat"], (slice(None),)).astype(np.float64)
        lons = _read_nc_f32(dsm.variables["lon"], (slice(None),)).astype(np.float64)
        n_lat, n_lon = len(lats), len(lons)

        mean_gpp = _read_nc_f32(dsm.variables["mean_annual_gpp"], (slice(None), slice(None)))
        ai_oud = _read_nc_f32(dsm.variables["aridity_index_oudin"], (slice(None), slice(None)))
        crop_pct = _read_nc_f32(dsm.variables["crop_pct"], (slice(None), slice(None)))
        gleam_tau_2d = _read_nc_f32(dsm.variables["gleam_root_tau"], (slice(None), slice(None)))

    dry_nat_mask_2d = (
        np.isfinite(mean_gpp) & (mean_gpp >= MIN_ANNUAL_GPP)
        & np.isfinite(ai_oud) & (ai_oud < AI_DRYLAND_THRESH)
        & np.isfinite(crop_pct) & (crop_pct <= CROP_NATURAL_MAX)
        & np.isfinite(gleam_tau_2d) & (gleam_tau_2d > 0)
    )
    pixel_area_1d = compute_pixel_area_m2(lats)
    n_dry_nat = int(dry_nat_mask_2d.sum())
    logger.info("UNEP Pure Natural Drylands mask count: n=%d", n_dry_nat)

    ev_records: List[Tuple] = []
    tot_diag = {
        "n_pixels_processed": 0,
        "n_pixels_with_events": 0,
        "n_pixels_with_overlap": 0,
        "n_overlap_months_total": 0,
        "n_overlap_months_rec": 0,
        "n_overlap_months_dur": 0,
        "n_events_truncated": 0,
        "n_events_rec_truncated": 0,
        "n_events_dur_truncated": 0,
        "double_counted_dur_PgC": 0.0,
        "double_counted_rec_PgC": 0.0,
        "double_counted_tot_PgC": 0.0,
    }

    with nc4.Dataset(ALIGNED_NC, mode="r") as ds:
        time_raw = nc4.num2date(
            ds.variables["time"][:],
            units=ds.variables["time"].units,
            calendar=getattr(ds.variables["time"], "calendar", "standard"),
        )
        times_full = pd.to_datetime([t.strftime("%Y-%m-%d") for t in time_raw])
        months_full = times_full.month.values
        t_start_common = int(np.where(times_full >= pd.Timestamp("2000-03-01"))[0][0])
        months_common = months_full[t_start_common:]
        month_idx_0 = months_common - 1
        assert len(months_common) == 298, f"Expected 298 months, got {len(months_common)}"

        n_strips = (n_lat + LAT_STRIP_SIZE - 1) // LAT_STRIP_SIZE
        for s_idx in range(n_strips):
            r0 = s_idx * LAT_STRIP_SIZE
            r1 = min(r0 + LAT_STRIP_SIZE, n_lat)
            strip_mask = dry_nat_mask_2d[r0:r1, :]
            if not strip_mask.any():
                continue

            vr, vc = np.where(strip_mask)
            gr = vr + r0

            gpp_s = _read_nc_f32(ds.variables["gpp"], (slice(None), slice(r0, r1), slice(None)))
            gpp_veg = gpp_s[:, vr, vc]
            del gpp_s

            clim_gpp = np.full((12, len(vr)), np.nan, dtype=np.float64)
            with np.errstate(invalid="ignore"):
                for mo in range(1, 13):
                    clim_gpp[mo - 1] = np.nanmean(gpp_veg[months_full == mo], axis=0)
                gpp_peak = np.nanmax(clim_gpp, axis=0)
            gs_mask_12n = (
                np.isfinite(clim_gpp)
                & (clim_gpp >= GS_REL_PEAK_THRESH * gpp_peak[None, :])
                & (clim_gpp >= GS_ABS_GPP_THRESH)
            )

            gpp_common_nt = gpp_veg[t_start_common:].T
            del gpp_veg
            gpp_z_nt = extract_anomalies_2d(gpp_common_nt, months_common, standardize=True)
            gpp_phys_nt = extract_anomalies_2d(gpp_common_nt, months_common, standardize=False)
            del gpp_common_nt

            spei_s = _read_nc_f32(ds.variables["spei3"], (slice(t_start_common, None), slice(r0, r1), slice(None)))
            spei_nt = spei_s[:, vr, vc].T
            del spei_s

            smrz_s = _read_nc_f32(ds.variables["gleam_smrz"], (slice(t_start_common, None), slice(r0, r1), slice(None)))
            smrz_nt = smrz_s[:, vr, vc].T
            del smrz_s
            smrz_z_nt = extract_anomalies_2d(smrz_nt, months_common, standardize=True)
            del smrz_nt

            for i in range(len(vr)):
                s = spei_nt[i]
                gz = gpp_z_nt[i]
                gp = gpp_phys_nt[i]
                sz = smrz_z_nt[i]
                if (np.isfinite(s).sum() < MIN_VALID_MONTHS) or (np.isfinite(gz).sum() < MIN_VALID_MONTHS):
                    continue
                gs_mo = gs_mask_12n[:, i]
                if not gs_mo.any():
                    continue
                is_gs = gs_mo[month_idx_0]
                has_smrz = np.isfinite(sz).sum() >= MIN_VALID_MONTHS

                row_g = int(gr[i])
                col_g = int(vc[i])
                gtau_val = float(gleam_tau_2d[row_g, col_g])
                area_val = float(pixel_area_1d[row_g])

                evs, diag = extract_pixel_events_and_dedup(s, gz, gp, sz, is_gs, has_smrz)
                tot_diag["n_pixels_processed"] += 1
                if evs:
                    tot_diag["n_pixels_with_events"] += 1
                if diag["n_overlap_months_total"] > 0:
                    tot_diag["n_pixels_with_overlap"] += 1
                    tot_diag["n_overlap_months_total"] += diag["n_overlap_months_total"]
                    tot_diag["n_overlap_months_rec"] += diag["n_overlap_months_rec"]
                    tot_diag["n_overlap_months_dur"] += diag["n_overlap_months_dur"]
                    tot_diag["n_events_truncated"] += diag["n_events_truncated"]
                    tot_diag["n_events_rec_truncated"] += diag["n_events_rec_truncated"]
                    tot_diag["n_events_dur_truncated"] += diag["n_events_dur_truncated"]
                    tot_diag["double_counted_dur_PgC"] += (diag["double_counted_dur_gCm2"] * area_val) / 1e15
                    tot_diag["double_counted_rec_PgC"] += (diag["double_counted_rec_gCm2"] * area_val) / 1e15
                    tot_diag["double_counted_tot_PgC"] += (diag["double_counted_tot_gCm2"] * area_val) / 1e15

                for ev in evs:
                    ev_records.append(
                        (
                            gtau_val,
                            area_val,
                            ev["res"],
                            ev["t_tot"],
                            ev["t_hyd"],
                            ev["t_bio"],
                            ev["c_dur_orig"],
                            ev["c_rec_orig"],
                            ev["c_dur_dedup"],
                            ev["c_rec_dedup"],
                            ev["is_compound"],
                        )
                    )

            del gpp_z_nt, gpp_phys_nt, spei_nt, smrz_z_nt
            gc.collect()

    ev_df = pd.DataFrame(
        ev_records,
        columns=[
            "gleam_tau", "area_m2", "res", "t_tot", "t_hyd", "t_bio",
            "c_dur_orig", "c_rec_orig", "c_dur_dedup", "c_rec_dedup", "is_compound",
        ],
    )
    for tag in ("orig", "dedup"):
        ev_df[f"c_tot_{tag}"] = ev_df[f"c_dur_{tag}"] + ev_df[f"c_rec_{tag}"]
        ev_df[f"c_dur_{tag}_pg"] = (ev_df[f"c_dur_{tag}"] * ev_df["area_m2"]) / 1e15
        ev_df[f"c_rec_{tag}_pg"] = (ev_df[f"c_rec_{tag}"] * ev_df["area_m2"]) / 1e15
        ev_df[f"c_tot_{tag}_pg"] = (ev_df[f"c_tot_{tag}"] * ev_df["area_m2"]) / 1e15

    ev_df["bin6"] = pd.qcut(ev_df["gleam_tau"], q=6, labels=False, duplicates="drop")
    tau_med = float(ev_df["gleam_tau"].median())
    ev_df["regime"] = np.where(ev_df["gleam_tau"] >= tau_med, "High_Memory (>=med)", "Low_Memory (<med)")

    # Build comprehensive comparison table
    rows: List[Dict[str, object]] = []

    def _summarize_group(section: str, group_name: str, g: pd.DataFrame) -> Dict[str, object]:
        o_dur = float(g["c_dur_orig_pg"].sum())
        o_rec = float(g["c_rec_orig_pg"].sum())
        o_tot = float(g["c_tot_orig_pg"].sum())
        o_leg = 100.0 * o_rec / max(o_tot, 1e-12)

        d_dur = float(g["c_dur_dedup_pg"].sum())
        d_rec = float(g["c_rec_dedup_pg"].sum())
        d_tot = float(g["c_tot_dedup_pg"].sum())
        d_leg = 100.0 * d_rec / max(d_tot, 1e-12)

        return {
            "section": section,
            "group": group_name,
            "n_events": int(len(g)),
            "gleam_tau_mean": float(g["gleam_tau"].mean()),
            "res_mean": float(g["res"].mean()),
            "t_tot_mean": float(g["t_tot"].mean()),
            "ext6_pct": float(100.0 * (g["t_tot"] >= 6.0).mean()),
            "c_dur_per_ev_orig_gCm2": float(g["c_dur_orig"].mean()),
            "c_rec_per_ev_orig_gCm2": float(g["c_rec_orig"].mean()),
            "c_tot_per_ev_orig_gCm2": float(g["c_tot_orig"].mean()),
            "c_dur_per_ev_dedup_gCm2": float(g["c_dur_dedup"].mean()),
            "c_rec_per_ev_dedup_gCm2": float(g["c_rec_dedup"].mean()),
            "c_tot_per_ev_dedup_gCm2": float(g["c_tot_dedup"].mean()),
            "c_dur_orig_PgC": o_dur,
            "c_rec_orig_PgC": o_rec,
            "c_tot_orig_PgC": o_tot,
            "legacy_share_orig_pct": o_leg,
            "c_dur_dedup_PgC": d_dur,
            "c_rec_dedup_PgC": d_rec,
            "c_tot_dedup_PgC": d_tot,
            "legacy_share_dedup_pct": d_leg,
            "double_counted_dur_PgC": o_dur - d_dur,
            "double_counted_rec_PgC": o_rec - d_rec,
            "double_counted_tot_PgC": o_tot - d_tot,
            "double_counted_tot_TgC": (o_tot - d_tot) * 1000.0,
            "pct_change_c_tot": 100.0 * (d_tot - o_tot) / max(o_tot, 1e-12),
            "pct_change_c_rec": 100.0 * (d_rec - o_rec) / max(o_rec, 1e-12),
            "delta_legacy_share_pp": d_leg - o_leg,
        }

    # 1. Grand Total
    rows.append(_summarize_group("Grand_Total", "All_Natural_Drylands", ev_df))

    # 2. 6 Bins
    for b_id, g in ev_df.groupby("bin6"):
        rows.append(_summarize_group("Tau_Bin6", f"Bin_{int(b_id)+1}", g))

    # 3. High vs Low Memory Regime
    for reg in ("Low_Memory (<med)", "High_Memory (>=med)"):
        rows.append(_summarize_group("Memory_Regime", reg, ev_df[ev_df["regime"] == reg]))

    # 4. Compound Ratchet (Isolated vs Compound_Unrecovered per regime)
    for reg in ("Low_Memory (<med)", "High_Memory (>=med)"):
        sub_r = ev_df[ev_df["regime"] == reg]
        for c_flag, lbl in ((0, "Isolated"), (1, "Compound_Unrecovered")):
            g = sub_r[sub_r["is_compound"] == c_flag]
            rows.append(_summarize_group("Compound_Ratchet", f"{reg} | {lbl}", g))

    comp_df = pd.DataFrame(rows)
    out_csv = AUDIT_DIR / "stage1_carbon_dedup_comparison.csv"
    comp_df.to_csv(out_csv, index=False)

    # Compute Ratchet summary deltas for High Memory
    hi = ev_df[ev_df["regime"] == "High_Memory (>=med)"]
    hi_iso = hi[hi["is_compound"] == 0]
    hi_cmp = hi[hi["is_compound"] == 1]
    ratchet_summary = {
        "hi_iso_n": int(len(hi_iso)),
        "hi_cmp_n": int(len(hi_cmp)),
        "hi_delta_res": float(hi_cmp["res"].mean() - hi_iso["res"].mean()),
        "hi_ext6_iso_pct": float(100.0 * (hi_iso["t_tot"] >= 6.0).mean()),
        "hi_ext6_cmp_pct": float(100.0 * (hi_cmp["t_tot"] >= 6.0).mean()),
        "hi_delta_ext6_pp": float(100.0 * (hi_cmp["t_tot"] >= 6.0).mean() - 100.0 * (hi_iso["t_tot"] >= 6.0).mean()),
        "hi_ctot_per_ev_iso_orig": float(hi_iso["c_tot_orig"].mean()),
        "hi_ctot_per_ev_cmp_orig": float(hi_cmp["c_tot_orig"].mean()),
        "hi_ctot_pct_diff_orig": float(100.0 * (hi_cmp["c_tot_orig"].mean() / hi_iso["c_tot_orig"].mean() - 1.0)),
        "hi_ctot_per_ev_iso_dedup": float(hi_iso["c_tot_dedup"].mean()),
        "hi_ctot_per_ev_cmp_dedup": float(hi_cmp["c_tot_dedup"].mean()),
        "hi_ctot_pct_diff_dedup": float(100.0 * (hi_cmp["c_tot_dedup"].mean() / hi_iso["c_tot_dedup"].mean() - 1.0)),
        "hi_cdur_per_ev_iso_dedup": float(hi_iso["c_dur_dedup"].mean()),
        "hi_cdur_per_ev_cmp_dedup": float(hi_cmp["c_dur_dedup"].mean()),
        "hi_crec_per_ev_iso_dedup": float(hi_iso["c_rec_dedup"].mean()),
        "hi_crec_per_ev_cmp_dedup": float(hi_cmp["c_rec_dedup"].mean()),
    }

    gt = comp_df[comp_df["section"] == "Grand_Total"].iloc[0]
    logger.info("-" * 100)
    logger.info(
        "GRAND TOTAL | n_events=%d | Orig: C_dur=%.3f, C_rec=%.3f, C_tot=%.3f PgC (Legacy=%.2f%%)",
        int(gt["n_events"]), gt["c_dur_orig_PgC"], gt["c_rec_orig_PgC"], gt["c_tot_orig_PgC"], gt["legacy_share_orig_pct"],
    )
    logger.info(
        "GRAND TOTAL | Dedup: C_dur=%.3f, C_rec=%.3f, C_tot=%.3f PgC (Legacy=%.2f%%) | Double-counted=%.3f PgC (%.1f TgC, %+.2f%%)",
        gt["c_dur_dedup_PgC"], gt["c_rec_dedup_PgC"], gt["c_tot_dedup_PgC"], gt["legacy_share_dedup_pct"],
        gt["double_counted_tot_PgC"], gt["double_counted_tot_TgC"], gt["pct_change_c_tot"],
    )
    logger.info(
        "OVERLAP DIAG | pixels_with_overlap=%d/%d | overlap_months=%d (rec=%d, dur=%d) | truncated_events=%d (rec=%d, dur=%d)",
        tot_diag["n_pixels_with_overlap"], tot_diag["n_pixels_with_events"],
        tot_diag["n_overlap_months_total"], tot_diag["n_overlap_months_rec"], tot_diag["n_overlap_months_dur"],
        tot_diag["n_events_truncated"], tot_diag["n_events_rec_truncated"], tot_diag["n_events_dur_truncated"],
    )
    logger.info(
        "HIGH-MEM RATCHET | dRes=%+.4f | Ext6: %.2f%% -> %.2f%% (%+.2f pp) | Per-ev C_tot: Orig %+.2f%% (%.1f vs %.1f) | Dedup %+.2f%% (%.1f vs %.1f gC/m2)",
        ratchet_summary["hi_delta_res"],
        ratchet_summary["hi_ext6_iso_pct"], ratchet_summary["hi_ext6_cmp_pct"], ratchet_summary["hi_delta_ext6_pp"],
        ratchet_summary["hi_ctot_pct_diff_orig"], ratchet_summary["hi_ctot_per_ev_iso_orig"], ratchet_summary["hi_ctot_per_ev_cmp_orig"],
        ratchet_summary["hi_ctot_pct_diff_dedup"], ratchet_summary["hi_ctot_per_ev_iso_dedup"], ratchet_summary["hi_ctot_per_ev_cmp_dedup"],
    )
    logger.info("Saved %s | Peak RSS=%.1f MB", out_csv, get_peak_mb())
    return {"obs_diag": tot_diag, "obs_ratchet": ratchet_summary}


def evaluate_cmip6_window_dedup(
    sm_3d: np.ndarray,
    gpp_3d: np.ndarray,
    spei3_3d: np.ndarray,
    months_1d: np.ndarray,
    dryland_veg_mask: np.ndarray,
    area_1d: np.ndarray,
    label: str,
) -> Dict[str, float]:
    """Side-by-side Original vs Deduplicated carbon accounting on a 1.0 deg CMIP6/OBS window."""
    # Import helper from run_cmip6_phase3 without modifying it
    sys.path.insert(0, str(PROJECT_ROOT / "src" / "cmip6"))
    from run_cmip6_phase3 import compute_tau_nt, extract_anomalies_nt

    vr, vc = np.where(dryland_veg_mask)
    n_pix = len(vr)
    if n_pix == 0:
        return {"label": label, "n_dry_veg_pix": 0, "n_events": 0}

    sm_nt = sm_3d[:, vr, vc].T
    gpp_nt = gpp_3d[:, vr, vc].T
    spei_nt = spei3_3d[:, vr, vc].T
    areas = area_1d[vr]
    mo0 = months_1d - 1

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

    ev_rows: List[Tuple] = []
    ov_mo_tot = 0
    ov_mo_rec = 0
    ov_mo_dur = 0

    for i in range(n_pix):
        tv = float(tau_arr[i])
        if not np.isfinite(tv) or tv <= 0.0 or tv > 36.0:
            continue
        s = spei_nt[i]
        gz = gpp_z[i]
        gp = gpp_phys[i]
        sz = sm_z[i]
        if (np.isfinite(s).sum() < MIN_VALID_MONTHS) or (np.isfinite(gz).sum() < MIN_VALID_MONTHS):
            continue
        gs_mo = gs_mask_12n[:, i]
        if not gs_mo.any():
            continue
        is_gs = gs_mo[mo0]
        evs, diag = extract_pixel_events_and_dedup(s, gz, gp, sz, is_gs, has_smrz=True)
        ov_mo_tot += diag["n_overlap_months_total"]
        ov_mo_rec += diag["n_overlap_months_rec"]
        ov_mo_dur += diag["n_overlap_months_dur"]
        area_v = float(areas[i])
        for ev in evs:
            ev_rows.append(
                (tv, area_v, ev["res"], ev["t_tot"], ev["c_dur_orig"], ev["c_rec_orig"],
                 ev["c_dur_dedup"], ev["c_rec_dedup"], ev["is_compound"])
            )

    if not ev_rows:
        return {"label": label, "n_dry_veg_pix": int(n_pix), "n_events": 0}

    ev = pd.DataFrame(
        ev_rows,
        columns=["tau", "area_m2", "res", "t_tot", "c_dur_orig", "c_rec_orig", "c_dur_dedup", "c_rec_dedup", "is_comp"],
    )
    for tag in ("orig", "dedup"):
        ev[f"c_tot_{tag}"] = ev[f"c_dur_{tag}"] + ev[f"c_rec_{tag}"]
        ev[f"c_dur_{tag}_pg"] = (ev[f"c_dur_{tag}"] * ev["area_m2"]) / 1e15
        ev[f"c_rec_{tag}_pg"] = (ev[f"c_rec_{tag}"] * ev["area_m2"]) / 1e15
        ev[f"c_tot_{tag}_pg"] = (ev[f"c_tot_{tag}"] * ev["area_m2"]) / 1e15

    o_dur = float(ev["c_dur_orig_pg"].sum())
    o_rec = float(ev["c_rec_orig_pg"].sum())
    o_tot = float(ev["c_tot_orig_pg"].sum())
    o_leg = 100.0 * o_rec / max(o_tot, 1e-12)

    d_dur = float(ev["c_dur_dedup_pg"].sum())
    d_rec = float(ev["c_rec_dedup_pg"].sum())
    d_tot = float(ev["c_tot_dedup_pg"].sum())
    d_leg = 100.0 * d_rec / max(d_tot, 1e-12)

    tau_med_ev = float(ev["tau"].median())
    hi = ev[ev["tau"] >= tau_med_ev]
    hi_iso = hi[hi["is_comp"] == 0]
    hi_cmp = hi[hi["is_comp"] == 1]
    rat_orig = float(hi_cmp["c_tot_orig"].mean() / max(hi_iso["c_tot_orig"].mean(), 1e-6)) if (len(hi_cmp) > 5 and len(hi_iso) > 5) else np.nan
    rat_dedup = float(hi_cmp["c_tot_dedup"].mean() / max(hi_iso["c_tot_dedup"].mean(), 1e-6)) if (len(hi_cmp) > 5 and len(hi_iso) > 5) else np.nan

    return {
        "label": label,
        "n_dry_veg_pix": int(n_pix),
        "n_events": int(len(ev)),
        "compound_frac_pct": float(100.0 * ev["is_comp"].mean()),
        "overlap_months_total": int(ov_mo_tot),
        "overlap_months_rec": int(ov_mo_rec),
        "overlap_months_dur": int(ov_mo_dur),
        "c_dur_orig_PgC": o_dur,
        "c_rec_orig_PgC": o_rec,
        "c_tot_orig_PgC": o_tot,
        "legacy_share_orig_pct": o_leg,
        "c_dur_dedup_PgC": d_dur,
        "c_rec_dedup_PgC": d_rec,
        "c_tot_dedup_PgC": d_tot,
        "legacy_share_dedup_pct": d_leg,
        "double_counted_tot_PgC": o_tot - d_tot,
        "pct_change_c_tot": 100.0 * (d_tot - o_tot) / max(o_tot, 1e-12),
        "delta_legacy_share_pp": d_leg - o_leg,
        "ratchet_hi_c_ratio_orig": rat_orig,
        "ratchet_hi_c_ratio_dedup": rat_dedup,
    }


def run_cmip6_audit(logger: logging.Logger, max_models: Optional[int] = None) -> None:
    logger.info("=" * 100)
    logger.info("STAGE 1B: CMIP6 1.0 deg (HISTORICAL / SSP2-4.5 / SSP5-8.5) CARBON DEDUP AUDIT")
    logger.info("=" * 100)

    sys.path.insert(0, str(PROJECT_ROOT / "src" / "cmip6"))
    import gcsfs
    from run_cmip6_phase3 import (
        TARGET_LAT,
        compute_oudin_pet_monthly,
        compute_spei3_oudin,
        open_cmip6_var_1p0,
    )

    cat = pd.read_csv(TABLE_DIR / "cmip6_phase3_model_catalog_expanded.csv")
    if max_models is not None:
        cat = cat.head(max_models)
    area_1d = compute_pixel_area_m2(TARGET_LAT, 1.0, 1.0)

    # First run OBS 1.0 deg benchmark
    all_rows: List[Dict[str, object]] = []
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
        ai_oud = np.where(np.nanmean(pet_1, axis=0) * 12.0 > 1.0, (np.nanmean(tp_1, axis=0) * 12.0) / (np.nanmean(pet_1, axis=0) * 12.0), np.nan)
        ann_gpp = np.nanmean(gpp_1, axis=0) * 12.0
    dry_veg_all = np.isfinite(ai_oud) & (ai_oud < AI_DRYLAND_THRESH) & np.isfinite(ann_gpp) & (ann_gpp >= MIN_ANNUAL_GPP)
    dry_veg_nat = dry_veg_all & np.isfinite(crop_1) & (crop_1 <= 20.0)

    r_obs_all = evaluate_cmip6_window_dedup(smrz_1, gpp_1, spei3_1, times_c.month.values, dry_veg_all, area_1d, "OBS_1p0_Dryland_All")
    r_obs_nat = evaluate_cmip6_window_dedup(smrz_1, gpp_1, spei3_1, times_c.month.values, dry_veg_nat, area_1d, "OBS_1p0_Dryland_Nat")
    all_rows.append({"row_type": "OBS", "source_id": "OBS_GLEAM_GOSIF_All", "scenario": "modern", "period": "2000-2024", **r_obs_all})
    all_rows.append({"row_type": "OBS", "source_id": "OBS_GLEAM_GOSIF_Nat", "scenario": "modern", "period": "2000-2024", **r_obs_nat})
    logger.info(
        "OBS 1.0 deg All | Orig=%.3f PgC (Leg=%.1f%%) -> Dedup=%.3f PgC (Leg=%.1f%%) | diff=%+.2f%%",
        r_obs_all["c_tot_orig_PgC"], r_obs_all["legacy_share_orig_pct"],
        r_obs_all["c_tot_dedup_PgC"], r_obs_all["legacy_share_dedup_pct"], r_obs_all["pct_change_c_tot"],
    )
    del tp_1, t2m_1, gpp_1, smrz_1, pet_1, spei3_1
    gc.collect()

    # Now stream CMIP6 models from Pangeo GCS
    fs = gcsfs.GCSFileSystem(token="anon", session_kwargs={"trust_env": True})
    for idx, row in cat.iterrows():
        src = str(row["source_id"])
        has_245 = bool(row["has_ssp245"])
        logger.info("[%d/%d] Streaming CMIP6 model: %s (has_ssp245=%s) ...", idx + 1, len(cat), src, has_245)

        def _load_bundle(exp: str, y0: int, y1: int):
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

        try:
            sm_h, gpp_h, pr_h, tas_h, t_h = _load_bundle("historical", 1985, 2014)
            pet_h = compute_oudin_pet_monthly(tas_h, TARGET_LAT, t_h)
            with np.errstate(invalid="ignore"):
                ann_p_h = np.nanmean(pr_h, axis=0) * 12.0
                ann_pet_h = np.nanmean(pet_h, axis=0) * 12.0
                ann_gpp_h = np.nanmean(gpp_h, axis=0) * 12.0
                ai_h = np.where(ann_pet_h > 1.0, ann_p_h / ann_pet_h, np.nan)
            dry_veg_hist = (
                np.isfinite(ai_h) & (ai_h < AI_DRYLAND_THRESH)
                & np.isfinite(ann_gpp_h) & (ann_gpp_h >= MIN_ANNUAL_GPP)
                & np.isfinite(sm_h).any(axis=0)
            )
            spei_h = compute_spei3_oudin(pr_h, pet_h, t_h.month.values)

            r_hist = evaluate_cmip6_window_dedup(sm_h, gpp_h, spei_h, t_h.month.values, dry_veg_hist, area_1d, "Hist_1985_2014")
            all_rows.append({"row_type": "Model", "source_id": src, "scenario": "historical", "period": "1985-2014", **r_hist})
            logger.info(
                "  %s hist: Orig=%.2f -> Dedup=%.2f PgC (%+.1f%%) | Leg: %.1f%% -> %.1f%%",
                src, r_hist["c_tot_orig_PgC"], r_hist["c_tot_dedup_PgC"], r_hist["pct_change_c_tot"],
                r_hist["legacy_share_orig_pct"], r_hist["legacy_share_dedup_pct"],
            )

            for scen in (["ssp245", "ssp585"] if has_245 else ["ssp585"]):
                for p_lbl, y0, y1 in (("2041-2070", 2041, 2070), ("2071-2100", 2071, 2100)):
                    sm_f, gpp_f, pr_f, tas_f, t_f = _load_bundle(scen, y0, y1)
                    pet_f = compute_oudin_pet_monthly(tas_f, TARGET_LAT, t_f)
                    pr_cat = np.concatenate([pr_h, pr_f], axis=0)
                    pet_cat = np.concatenate([pet_h, pet_f], axis=0)
                    mo_cat = np.concatenate([t_h.month.values, t_f.month.values])
                    base_m = np.zeros(len(mo_cat), dtype=bool)
                    base_m[: len(t_h)] = True
                    spei_cat = compute_spei3_oudin(pr_cat, pet_cat, mo_cat, base_mask_t=base_m)
                    spei_f = spei_cat[len(t_h) :]
                    del pr_cat, pet_cat, spei_cat

                    r_fut = evaluate_cmip6_window_dedup(sm_f, gpp_f, spei_f, t_f.month.values, dry_veg_hist, area_1d, f"{scen}_{p_lbl}")
                    all_rows.append({"row_type": "Model", "source_id": src, "scenario": scen, "period": p_lbl, **r_fut})
                    logger.info(
                        "  %s %s %s: Orig=%.2f -> Dedup=%.2f PgC (%+.1f%%) | Leg: %.1f%% -> %.1f%%",
                        src, scen, p_lbl, r_fut["c_tot_orig_PgC"], r_fut["c_tot_dedup_PgC"], r_fut["pct_change_c_tot"],
                        r_fut["legacy_share_orig_pct"], r_fut["legacy_share_dedup_pct"],
                    )
                    del sm_f, gpp_f, pr_f, tas_f, pet_f, spei_f
                    gc.collect()

            del sm_h, gpp_h, pr_h, tas_h, pet_h, spei_h
            gc.collect()
        except Exception as exc:
            logger.error("  Failed CMIP6 model %s: %s", src, exc)

    # Compute MME median summary rows
    df_all = pd.DataFrame(all_rows)
    mod_df = df_all[df_all["row_type"] == "Model"]
    mme_rows = []
    num_cols = [
        "n_events", "compound_frac_pct", "overlap_months_total", "overlap_months_rec", "overlap_months_dur",
        "c_dur_orig_PgC", "c_rec_orig_PgC", "c_tot_orig_PgC", "legacy_share_orig_pct",
        "c_dur_dedup_PgC", "c_rec_dedup_PgC", "c_tot_dedup_PgC", "legacy_share_dedup_pct",
        "double_counted_tot_PgC", "pct_change_c_tot", "delta_legacy_share_pp",
        "ratchet_hi_c_ratio_orig", "ratchet_hi_c_ratio_dedup",
    ]
    for (scen, per), g in mod_df.groupby(["scenario", "period"]):
        row_m = {
            "row_type": "MME_Median",
            "source_id": f"MME_Median (n={g['source_id'].nunique()})",
            "scenario": scen,
            "period": per,
            "label": f"MME_{scen}_{per}",
            "n_dry_veg_pix": float(g["n_dry_veg_pix"].median()),
        }
        for c in num_cols:
            row_m[c] = float(g[c].median())
        mme_rows.append(row_m)

    out_df = pd.concat([pd.DataFrame(mme_rows), df_all], ignore_index=True)
    out_csv = AUDIT_DIR / "stage1_cmip6_dedup_comparison.csv"
    out_df.to_csv(out_csv, index=False)
    logger.info("Saved %s (%d rows)", out_csv, len(out_df))


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 1 (P0-1) Carbon Deduplication Audit")
    parser.add_argument("--skip-obs", action="store_true", help="Skip 0.25 deg obs audit")
    parser.add_argument("--skip-cmip6", action="store_true", help="Skip CMIP6 audit")
    parser.add_argument("--max-cmip6-models", type=int, default=None, help="Limit CMIP6 models for testing")
    args = parser.parse_args()

    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    log_name = "stage1_cmip6_dedup.log" if args.skip_obs else "stage1_carbon_dedup.log"
    logger = setup_logger(AUDIT_DIR / log_name)

    diag_bundle = {}
    if not args.skip_obs:
        diag_bundle.update(run_obs_0p25_audit(logger))
        with open(AUDIT_DIR / "stage1_audit_diagnostics.json", "w", encoding="utf-8") as fh:
            json.dump(diag_bundle, fh, indent=2)

    if not args.skip_cmip6:
        run_cmip6_audit(logger, max_models=args.max_cmip6_models)

    logger.info("Stage 1 audit finished cleanly. Peak RSS=%.1f MB", get_peak_mb())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
