#!/usr/bin/env python3
"""
Phase 2B-2: Physical Mechanism Decomposition (Hydrological vs. Physiological Lag),
Global Dryland Physical Carbon Sink Ledger (Pg C), and Compound Drought "Memory Ratchet".

Streams data/processed/global_phase2_aligned_0p25.nc in 30-row latitude strips
(peak RSS strictly < 6 GB) over global vegetated pixels (mean_annual_gpp >= 150)
to quantify:
  1. Hydrological vs. Physiological Recovery Decomposition:
     For each active-GS severe/prolonged drought, decomposes total active-GS recovery
     T_total into hydrological lock-in T_hydro (met_end -> gleam_smrz anomaly >= 0)
     and physiological legacy T_bio = max(0, T_total - T_hydro_raw), summarized across
     gleam_root_tau 6 bins (all events & P90/P95 long-tail events).
  2. Physical Carbon Sink Net Ledger (Pg C):
     Integrates detrended, deseasonalized physical GPP anomaly (g C m-2 month-1) into
     during-drought carbon loss (C_dur) and post-drought recovery legacy loss (C_rec),
     plus legacy share C_rec / (C_dur + C_rec), aggregated area-weighted in Pg C across
     global pure natural drylands (AI_oudin < 0.65 & crop_pct <= 20%) by memory regime.
  3. Compound Drought "Memory Ratchet" (Unrecovered Back-to-Back Severe Droughts):
     Identifies compound severe droughts triggered while prior severe drought's
     gleam_smrz or gpp anomaly had not yet recovered (>= 0), and compares isolated vs.
     compound events across Low vs. High gleam_root_tau regimes.

Outputs:
  - NetCDF4: data/processed/global_phase2b_mechanism_carbon_0p25.nc
  - Tables:
      outputs/tables/phase2b2_hydro_bio_decomp_bins.csv
      outputs/tables/phase2b2_carbon_ledger_pgc.csv
      outputs/tables/phase2b2_compound_ratchet.csv
  - Log: outputs/logs/calc_mechanism_carbon_global.log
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

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ALIGNED_NC = PROJECT_ROOT / "data" / "processed" / "global_phase2_aligned_0p25.nc"
METRICS_NC = PROJECT_ROOT / "data" / "processed" / "global_phase2_metrics_0p25.nc"
OUT_NC = PROJECT_ROOT / "data" / "processed" / "global_phase2b_mechanism_carbon_0p25.nc"
CACHE_ROOT = Path("/tmp/smm_nc_cache")
LOG_PATH = PROJECT_ROOT / "outputs" / "logs" / "calc_mechanism_carbon_global.log"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"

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
    logger = logging.getLogger("calc_mechanism_carbon_global")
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
    """Exact spherical grid cell area (m^2) for each latitude center."""
    lat_s = np.deg2rad(lats_deg - dlat / 2.0)
    lat_n = np.deg2rad(lats_deg + dlat / 2.0)
    dlon_rad = np.deg2rad(dlon)
    return (EARTH_RADIUS_M ** 2) * dlon_rad * np.abs(np.sin(lat_n) - np.sin(lat_s))


def extract_anomalies_2d(
    arr_nt: np.ndarray, months_1d: np.ndarray, standardize: bool = True
) -> np.ndarray:
    """
    Vectorized detrend + calendar-month climatology removal on shape (N_pix, T).
    If standardize=True, divides by calendar-month std (z-score).
    If standardize=False, returns physical anomaly in original units (e.g. g C m-2 month-1).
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


def main() -> int:
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(LOG_PATH)
    logger.info("Starting Phase 2B-2: Hydro/Bio Lag Decomposition, Carbon Ledger (Pg C) & Compound Ratchet")

    with nc4.Dataset(METRICS_NC, mode="r") as dsm:
        lats = _read_nc_f32(dsm.variables["lat"], (slice(None),)).astype(np.float64)
        lons = _read_nc_f32(dsm.variables["lon"], (slice(None),)).astype(np.float64)
        n_lat, n_lon = len(lats), len(lons)

        mean_gpp = _read_nc_f32(dsm.variables["mean_annual_gpp"], (slice(None), slice(None)))
        ai_oud = _read_nc_f32(dsm.variables["aridity_index_oudin"], (slice(None), slice(None)))
        crop_pct = _read_nc_f32(dsm.variables["crop_pct"], (slice(None), slice(None)))
        gleam_tau_2d = _read_nc_f32(dsm.variables["gleam_root_tau"], (slice(None), slice(None)))
        era5_tau_2d = _read_nc_f32(dsm.variables["root_tau"], (slice(None), slice(None)))

    veg_mask_2d = np.isfinite(mean_gpp) & (mean_gpp >= MIN_ANNUAL_GPP)
    dry_nat_mask_2d = (
        veg_mask_2d
        & np.isfinite(ai_oud) & (ai_oud < AI_DRYLAND_THRESH)
        & np.isfinite(crop_pct) & (crop_pct <= CROP_NATURAL_MAX)
        & np.isfinite(gleam_tau_2d) & (gleam_tau_2d > 0)
    )
    pixel_area_1d = compute_pixel_area_m2(lats)  # (540,)

    logger.info(
        "Mask counts | Global Vegetated=%d | UNEP Pure Natural Drylands (valid GLEAM tau)=%d",
        int(veg_mask_2d.sum()), int(dry_nat_mask_2d.sum()),
    )

    # Pre-allocate 2D output maps (strictly deduplicated monthly GPP deficit timeline)
    out_meta = {
        "sev_t_total_mean": ("Mean total active-GS recovery time (severe droughts)", "GS months"),
        "sev_t_hydro_mean": ("Mean hydrological lock-in time (met_end -> gleam_smrz>=0)", "GS months"),
        "sev_t_bio_mean": ("Mean post-rewetting residual lag T_resid = max(0, T_total - T_hydro_raw)", "GS months"),
        "sev_hydro_share": ("Mean hydrological share of recovery time (where T_total > 0)", "1 (0-1)"),
        "c_dur_event_mean": ("Mean during-drought deduplicated physical GPP deficit per severe drought", "g C m-2"),
        "c_rec_event_mean": ("Mean post-drought recovery deduplicated GPP deficit per severe drought", "g C m-2"),
        "c_legacy_share": ("Mean post-drought GPP deficit share C_rec / (C_dur + C_rec)", "1 (0-1)"),
        "c_dur_total_25yr": ("Cumulative 2000-2024 deduplicated during-drought GPP deficit (severe droughts)", "g C m-2"),
        "c_rec_total_25yr": ("Cumulative 2000-2024 deduplicated post-drought GPP deficit (severe droughts)", "g C m-2"),
        "compound_n_events": ("Count of compound unrecovered severe droughts (memory ratchet)", "count"),
        "isolated_n_events": ("Count of isolated severe droughts", "count"),
        "compound_frac": ("Fraction of severe droughts that are compound unrecovered", "1 (0-1)"),
    }
    out_2d = {k: np.full((n_lat, n_lon), np.nan, dtype=np.float32) for k in out_meta}

    # Collect event-level records strictly for UNEP Pure Natural Drylands (~150k-250k events -> ~25 MB in RAM)
    ev_records: List[Tuple[float, float, float, float, float, float, float, float, float, int]] = []
    # Tuple fields:
    # (gleam_tau, area_m2, res, t_tot, t_hydro_eff, t_bio, c_dur, c_rec, t_hydro_raw, is_compound)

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
        n_t = len(months_common)

        n_strips = (n_lat + LAT_STRIP_SIZE - 1) // LAT_STRIP_SIZE
        for s_idx in range(n_strips):
            r0 = s_idx * LAT_STRIP_SIZE
            r1 = min(r0 + LAT_STRIP_SIZE, n_lat)
            strip_veg = veg_mask_2d[r0:r1, :]
            if not strip_veg.any():
                continue

            vr, vc = np.where(strip_veg)
            gr = vr + r0

            # Read GPP (full for active GS), SPEI-3, and GLEAM SMrz
            gpp_s = _read_nc_f32(ds.variables["gpp"], (slice(None), slice(r0, r1), slice(None)))
            gpp_veg = gpp_s[:, vr, vc]  # (300, N_veg)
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

            gpp_common_nt = gpp_veg[t_start_common:].T  # (N_veg, 298)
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

            # Per-pixel severe drought event loop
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

                in_dr = np.isfinite(s) & (s < DROUGHT_SPEI_THRESH)
                row_g = int(gr[i])
                col_g = int(vc[i])
                is_dry_nat_pix = bool(dry_nat_mask_2d[row_g, col_g])
                gtau_val = float(gleam_tau_2d[row_g, col_g])
                area_val = float(pixel_area_1d[row_g])

                t_tot_l, t_hyd_l, t_bio_l, hyd_sh_l = [], [], [], []
                c_dur_l, c_rec_l, c_sh_l = [], [], []
                n_comp, n_iso = 0, 0

                raw_events: List[Tuple[int, int, int, int, float, float, float, float, float, int]] = []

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

                        # Compound unrecovered drought ("Memory Ratchet"):
                        # triggered while prior severe drought's GPP or GLEAM SMrz had not recovered
                        is_compound = 0
                        if has_prev_severe:
                            if (t_start <= prev_gpp_rec_idx) or (has_smrz and t_start <= prev_smrz_rec_idx):
                                is_compound = 1

                        # Meteorological drought end
                        met_end = -1
                        for k in range(t_end + 1, n_t):
                            if np.isfinite(s[k]) and (s[k] >= DROUGHT_END_SPEI_THRESH):
                                met_end = k
                                break

                        # 1. Total active-GS GPP recovery time & calendar recovery index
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

                        # 2. Hydrological lock-in time T_hydro (met_end -> gleam_smrz anomaly >= 0)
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
                            (t_start, met_end, c_dur_end, c_rec_end, min_gpp, t_tot, t_hyd_eff, t_bio, t_hyd_raw, is_compound)
                        )

                        has_prev_severe = True
                        prev_gpp_rec_idx = gpp_rec_idx
                        prev_smrz_rec_idx = smrz_rec_idx
                    else:
                        t += 1

                # 3. Strictly deduplicated physical GPP deficit integration on unique monthly timeline
                #    (in-drought precedes post-drought recovery; event k truncated at next_start - 1)
                if raw_events:
                    neg_gp = np.where(np.isfinite(gp), np.maximum(-gp.astype(np.float64), 0.0), 0.0)
                    phase_timeline = np.zeros(n_t, dtype=np.int8)
                    n_ev_pix = len(raw_events)
                    for ev_i, (t_start, met_end, c_dur_end, c_rec_end, min_gpp, t_tot, t_hyd_eff, t_bio, t_hyd_raw, is_compound) in enumerate(raw_events):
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

                        c_tot = c_dur + c_rec
                        c_sh = (c_rec / c_tot) if c_tot > 1e-6 else np.nan

                        t_tot_l.append(t_tot)
                        if np.isfinite(t_hyd_eff):
                            t_hyd_l.append(t_hyd_eff)
                            t_bio_l.append(t_bio)
                            if t_tot > 0.0:
                                hyd_sh_l.append(t_hyd_eff / t_tot)
                        c_dur_l.append(c_dur)
                        c_rec_l.append(c_rec)
                        if np.isfinite(c_sh):
                            c_sh_l.append(c_sh)

                        if is_compound:
                            n_comp += 1
                        else:
                            n_iso += 1

                        if is_dry_nat_pix:
                            ev_records.append(
                                (gtau_val, area_val, min_gpp, t_tot, t_hyd_eff, t_bio, c_dur, c_rec, t_hyd_raw, is_compound)
                            )

                n_all = n_comp + n_iso
                if n_all > 0:
                    out_2d["sev_t_total_mean"][row_g, col_g] = np.float32(np.mean(t_tot_l))
                    if t_hyd_l:
                        out_2d["sev_t_hydro_mean"][row_g, col_g] = np.float32(np.mean(t_hyd_l))
                        out_2d["sev_t_bio_mean"][row_g, col_g] = np.float32(np.mean(t_bio_l))
                    if hyd_sh_l:
                        out_2d["sev_hydro_share"][row_g, col_g] = np.float32(np.mean(hyd_sh_l))
                    out_2d["c_dur_event_mean"][row_g, col_g] = np.float32(np.mean(c_dur_l))
                    out_2d["c_rec_event_mean"][row_g, col_g] = np.float32(np.mean(c_rec_l))
                    if c_sh_l:
                        out_2d["c_legacy_share"][row_g, col_g] = np.float32(np.mean(c_sh_l))
                    out_2d["c_dur_total_25yr"][row_g, col_g] = np.float32(np.sum(c_dur_l))
                    out_2d["c_rec_total_25yr"][row_g, col_g] = np.float32(np.sum(c_rec_l))
                    out_2d["compound_n_events"][row_g, col_g] = np.float32(n_comp)
                    out_2d["isolated_n_events"][row_g, col_g] = np.float32(n_iso)
                    out_2d["compound_frac"][row_g, col_g] = np.float32(n_comp / n_all)

            del gpp_z_nt, gpp_phys_nt, spei_nt, smrz_z_nt
            gc.collect()
            if (s_idx + 1) % 6 == 0 or (s_idx + 1) == n_strips:
                logger.info("Processed strip %2d/%2d | accumulated dryland-natural events=%d | Peak RSS=%.1f MB",
                            s_idx + 1, n_strips, len(ev_records), get_peak_mb())

    # --- Save NetCDF4 via /tmp/smm_nc_cache/ ---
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
        for k, (lname, units) in out_meta.items():
            v = dso.createVariable(
                k, "f4", ("lat", "lon"), zlib=True, complevel=4,
                chunksizes=(min(270, n_lat), min(360, n_lon)), fill_value=np.float32(np.nan),
            )
            v.long_name = lname
            v.units = units
            v[:, :] = out_2d[k]
        dso.title = "Phase 2B-2 Global Hydro/Bio Recovery Decomposition, Carbon Ledger & Compound Ratchet"
        dso.created_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    tmp_dst = OUT_NC.with_suffix(".nc.tmp")
    if tmp_dst.exists():
        tmp_dst.unlink()
    shutil.move(str(staged), str(tmp_dst))
    os.replace(tmp_dst, OUT_NC)
    logger.info("Saved %s (%.2f MB)", OUT_NC, OUT_NC.stat().st_size / (1024 * 1024))

    # =========================================================================
    # Event-Level Tables over UNEP Pure Natural Drylands
    # =========================================================================
    ev_df = pd.DataFrame(
        ev_records,
        columns=["gleam_tau", "area_m2", "res", "t_tot", "t_hyd", "t_bio", "c_dur", "c_rec", "t_hyd_raw", "is_compound"],
    )
    ev_df["c_tot"] = ev_df["c_dur"] + ev_df["c_rec"]
    ev_df["c_dur_pg"] = (ev_df["c_dur"] * ev_df["area_m2"]) / 1e15
    ev_df["c_rec_pg"] = (ev_df["c_rec"] * ev_df["area_m2"]) / 1e15
    ev_df["c_tot_pg"] = (ev_df["c_tot"] * ev_df["area_m2"]) / 1e15
    ev_df["bin6"] = pd.qcut(ev_df["gleam_tau"], q=6, labels=False, duplicates="drop")

    # Table 1: Hydro vs. Bio Lag Decomposition across 6 gleam_root_tau bins (All vs Long-Tail P90/Ext6)
    logger.info("=" * 106)
    logger.info("2B-2A: HYDROLOGICAL vs. PHYSIOLOGICAL LAG DECOMPOSITION (UNEP Pure Natural Drylands, n_events=%d)", len(ev_df))
    logger.info("-" * 106)
    p90_global = float(np.percentile(ev_df["t_tot"], 90))
    p95_global = float(np.percentile(ev_df["t_tot"], 95))
    logger.info("Event-level Global Natural Dryland Recovery Thresholds | P90 = %.1f GS mo | P95 = %.1f GS mo", p90_global, p95_global)

    hb_rows = []
    for subset_name, mask_s in (
        ("All_Severe_Events", np.ones(len(ev_df), dtype=bool)),
        ("LongTail_P90_Events", ev_df["t_tot"].values >= p90_global),
        ("LongTail_P95_Events", ev_df["t_tot"].values >= p95_global),
    ):
        sub_e = ev_df[mask_s]
        for b_id, g in sub_e.groupby("bin6"):
            pos = g[g["t_tot"] > 0]
            hyd_share = float((pos["t_hyd"] / pos["t_tot"]).mean() * 100.0) if len(pos) > 0 else np.nan
            bio_share = float((pos["t_bio"] / pos["t_tot"]).mean() * 100.0) if len(pos) > 0 else np.nan
            row = {
                "event_subset": subset_name,
                "bin": int(b_id) + 1,
                "n_events": int(len(g)),
                "gleam_tau_mean": float(g["gleam_tau"].mean()),
                "t_total_mean": float(g["t_tot"].mean()),
                "t_hydro_mean": float(g["t_hyd"].mean()),
                "t_bio_mean": float(g["t_bio"].mean()),
                "hydro_share_pct": hyd_share,
                "bio_share_pct": bio_share,
                "t_hydro_raw_mean": float(g["t_hyd_raw"].mean()),
            }
            hb_rows.append(row)
            logger.info(
                "  %-20s | Bin %d (tau=%5.2f, n=%6d) | T_tot=%5.2f | T_hydro=%5.2f (%5.1f%%) | T_bio=%5.2f (%5.1f%%) | T_hydro_raw=%5.2f",
                subset_name, row["bin"], row["gleam_tau_mean"], row["n_events"],
                row["t_total_mean"], row["t_hydro_mean"], row["hydro_share_pct"],
                row["t_bio_mean"], row["bio_share_pct"], row["t_hydro_raw_mean"],
            )
    pd.DataFrame(hb_rows).to_csv(TABLE_DIR / "phase2b2_hydro_bio_decomp_bins.csv", index=False)

    # Table 2: Physical Carbon Sink Net Ledger (Pg C) across 6 bins & High vs Low Memory
    logger.info("=" * 106)
    logger.info("2B-2B: GLOBAL PURE NATURAL DRYLAND PHYSICAL CARBON LEDGER (2000-2024, Pg C)")
    logger.info("-" * 106)

    tau_med = float(ev_df["gleam_tau"].median())
    ev_df["regime"] = np.where(ev_df["gleam_tau"] >= tau_med, "High_Memory (>=med)", "Low_Memory (<med)")

    carb_rows = []
    for grp_type, col_g in (("Bin6", "bin6"), ("Regime", "regime")):
        for key, g in ev_df.groupby(col_g):
            c_dur_pg = float(g["c_dur_pg"].sum())
            c_rec_pg = float(g["c_rec_pg"].sum())
            c_tot_pg = float(g["c_tot_pg"].sum())
            leg_share = 100.0 * c_rec_pg / max(c_tot_pg, 1e-9)
            row = {
                "group_type": grp_type,
                "group": f"Bin_{int(key)+1}" if grp_type == "Bin6" else str(key),
                "n_events": int(len(g)),
                "gleam_tau_mean": float(g["gleam_tau"].mean()),
                "c_dur_per_event_gCm2": float(g["c_dur"].mean()),
                "c_rec_per_event_gCm2": float(g["c_rec"].mean()),
                "c_tot_per_event_gCm2": float(g["c_tot"].mean()),
                "c_dur_total_PgC": c_dur_pg,
                "c_rec_total_PgC": c_rec_pg,
                "c_tot_total_PgC": c_tot_pg,
                "legacy_share_pct": leg_share,
            }
            carb_rows.append(row)
            logger.info(
                "  %-20s (n=%6d, tau=%5.2f) | Per-ev: C_dur=%6.1f, C_rec=%6.1f gC/m2 | Total: C_dur=%6.3f, C_rec=%6.3f, C_tot=%6.3f Pg C | Legacy=%5.1f%%",
                row["group"], row["n_events"], row["gleam_tau_mean"],
                row["c_dur_per_event_gCm2"], row["c_rec_per_event_gCm2"],
                c_dur_pg, c_rec_pg, c_tot_pg, leg_share,
            )

    # Grand total
    tot_dur = float(ev_df["c_dur_pg"].sum())
    tot_rec = float(ev_df["c_rec_pg"].sum())
    tot_all = float(ev_df["c_tot_pg"].sum())
    logger.info(
        "  GRAND TOTAL (All UNEP Natural Drylands, 2000-2024): C_dur=%.3f Pg C | C_rec=%.3f Pg C | C_total=%.3f Pg C | Legacy Share=%.1f%%",
        tot_dur, tot_rec, tot_all, 100.0 * tot_rec / max(tot_all, 1e-9),
    )
    pd.DataFrame(carb_rows).to_csv(TABLE_DIR / "phase2b2_carbon_ledger_pgc.csv", index=False)

    # Table 3: Compound Drought "Memory Ratchet" (Isolated vs Unrecovered Compound)
    logger.info("=" * 106)
    logger.info("2B-2C: COMPOUND DROUGHT 'MEMORY RATCHET' (Isolated vs. Unrecovered Back-to-Back Severe Droughts)")
    logger.info("-" * 106)

    rat_rows = []
    for reg in ("Low_Memory (<med)", "High_Memory (>=med)"):
        sub_r = ev_df[ev_df["regime"] == reg]
        comp_frac = 100.0 * float(sub_r["is_compound"].mean())
        for c_flag, lbl in ((0, "Isolated"), (1, "Compound_Unrecovered")):
            g = sub_r[sub_r["is_compound"] == c_flag]
            if len(g) == 0:
                continue
            row = {
                "regime": reg,
                "event_type": lbl,
                "n_events": int(len(g)),
                "compound_share_in_regime_pct": comp_frac,
                "res_mean": float(g["res"].mean()),
                "t_tot_mean": float(g["t_tot"].mean()),
                "t_hyd_mean": float(g["t_hyd"].mean()),
                "t_bio_mean": float(g["t_bio"].mean()),
                "ext6_pct": float(100.0 * (g["t_tot"] >= 6.0).mean()),
                "c_dur_gCm2": float(g["c_dur"].mean()),
                "c_rec_gCm2": float(g["c_rec"].mean()),
                "c_tot_gCm2": float(g["c_tot"].mean()),
                "c_tot_PgC": float(g["c_tot_pg"].sum()),
            }
            rat_rows.append(row)
            logger.info(
                "  %-20s | %-20s | n=%6d (comp_rate=%4.1f%%) | Res=%+.3f | T_tot=%4.2f (Hyd=%4.2f, Bio=%4.2f) | Ext6=%4.1f%% | C_tot=%6.1f gC/m2 (%.3f Pg C)",
                reg, lbl, row["n_events"], comp_frac, row["res_mean"],
                row["t_tot_mean"], row["t_hyd_mean"], row["t_bio_mean"],
                row["ext6_pct"], row["c_tot_gCm2"], row["c_tot_PgC"],
            )
    pd.DataFrame(rat_rows).to_csv(TABLE_DIR / "phase2b2_compound_ratchet.csv", index=False)

    peak_mb = get_peak_mb()
    logger.info("=" * 106)
    logger.info("Step 2B-2 completed cleanly. Peak RSS = %.1f MB (%.2f GB) | Safe (<6 GB): %s", peak_mb, peak_mb / 1024.0, peak_mb < 6144.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
