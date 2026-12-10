#!/usr/bin/env python3
"""
Phase 3B-3: CMIP6 1.0 deg Spatial MME Fields, Inter-Model Sigma & Directional Agreement,
6-Region CMIP6 Projections (1:1 identical mask to Step 3B-2), Leave-One-Model-Out (LOMO)
Cross-Validation, and Fixed Historical vs. Dynamic Expanding Dryland Mask Comparison.

Outputs:
  - data/processed/phase3b3_cmip6_spatial_mme_1p0.nc
  - outputs/tables/phase3b3_regional_cmip6_summary.csv
  - outputs/tables/phase3b3_cmip6_lomo.csv
  - outputs/tables/phase3b3_cmip6_dynamic_mask.csv
  - outputs/logs/export_cmip6_spatial_and_robustness.log
"""

from __future__ import annotations

import gc
import logging
import resource
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import gcsfs
import netCDF4 as nc4
import numpy as np
import pandas as pd

# Reuse exact Phase 3 core functions to guarantee 100% methodological consistency
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_cmip6_phase3 import (  # noqa: E402
    AI_DRYLAND_THRESH,
    DROUGHT_END_SPEI_THRESH,
    DROUGHT_MIN_MONTHS,
    DROUGHT_SPEI_THRESH,
    GS_ABS_GPP_THRESH,
    GS_REL_PEAK_THRESH,
    MAX_GS_RECOVERY_MONTHS,
    MIN_ANNUAL_GPP,
    MIN_VALID_MONTHS,
    RECOVERY_THRESH,
    SEVERE_MIN_DURATION,
    SEVERE_PEAK_SPEI,
    STRESS_GPP_THRESH,
    TARGET_LAT,
    TARGET_LON,
    compute_obs_1p0_benchmark,
    compute_oudin_pet_monthly,
    compute_pixel_area_m2,
    compute_spei3_oudin,
    compute_tau_nt,
    evaluate_window_metrics,
    extract_anomalies_nt,
    open_cmip6_var_1p0,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ALIGNED_NC = PROJECT_ROOT / "data" / "processed" / "global_phase2_aligned_0p25.nc"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
LOG_PATH = PROJECT_ROOT / "outputs" / "logs" / "export_cmip6_spatial_and_robustness.log"
SPATIAL_NC_OUT = PROJECT_ROOT / "data" / "processed" / "phase3b3_cmip6_spatial_mme_1p0.nc"
CACHE_DIR = Path("/tmp/smm_nc_cache/cmip6_3b3_spatial_v2_dedup")

# 100% IDENTICAL 6-region definitions to Step 3B-2 (calc_regional_and_sensitivity.py)
REGIONS: List[Tuple[str, float, float, float, float]] = [
    ("Western North America", 20.0, 55.0, -128.0, -95.0),
    ("South America Drylands", -55.0, -5.0, -82.0, -34.0),
    ("Sahel & North Africa", 5.0, 37.0, -18.0, 52.0),
    ("Southern Africa", -35.0, -10.0, 10.0, 42.0),
    ("Central & East Asia / Loess Plateau", 28.0, 55.0, 45.0, 128.0),
    ("Australia", -40.0, -10.0, 112.0, 155.0),
]

N_LAT = len(TARGET_LAT)  # 135
N_LON = len(TARGET_LON)  # 360


def setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("export_cmip6_spatial_3b3")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(log_path, mode="w", encoding="utf-8")):
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


def get_peak_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def open_var_retry(
    fs: gcsfs.GCSFileSystem, zstore: str, var_name: str, y0: int, y1: int, logger: logging.Logger, retries: int = 4
) -> Tuple[np.ndarray, pd.DatetimeIndex]:
    for attempt in range(1, retries + 1):
        try:
            return open_cmip6_var_1p0(fs, zstore, var_name, y0, y1)
        except Exception as exc:
            if attempt == retries:
                raise
            wait = 5 * attempt
            logger.warning("  Retry %d/%d for %s (%s): %s (sleep %ds)", attempt, retries, var_name, zstore, exc, wait)
            time.sleep(wait)
    raise RuntimeError("Unreachable")


def evaluate_window_spatial_2d(
    sm_3d: np.ndarray,
    gpp_3d: np.ndarray,
    spei3_3d: np.ndarray,
    months_1d: np.ndarray,
    dryland_veg_mask: np.ndarray,
) -> Dict[str, np.ndarray]:
    """
    Compute 1.0 deg (135, 360) pixel-level maps of:
      tau_root, t_hyd, t_bio, p90_rec, comp_frac_pct, c_dur_gm2, c_rec_gm2, c_tot_gm2
    using the exact Phase 3 severe-drought & hydro/bio decomposition logic.
    """
    vr, vc = np.where(dryland_veg_mask)
    n_pix = len(vr)

    out_tau = np.full((N_LAT, N_LON), np.nan, dtype=np.float32)
    out_thyd = np.full((N_LAT, N_LON), np.nan, dtype=np.float32)
    out_tbio = np.full((N_LAT, N_LON), np.nan, dtype=np.float32)
    out_p90 = np.full((N_LAT, N_LON), np.nan, dtype=np.float32)
    out_comp = np.full((N_LAT, N_LON), np.nan, dtype=np.float32)
    out_cdur = np.full((N_LAT, N_LON), np.nan, dtype=np.float32)
    out_crec = np.full((N_LAT, N_LON), np.nan, dtype=np.float32)
    out_ctot = np.full((N_LAT, N_LON), np.nan, dtype=np.float32)

    if n_pix == 0:
        return {
            "tau": out_tau, "t_hyd": out_thyd, "t_bio": out_tbio, "p90": out_p90,
            "comp_frac": out_comp, "c_dur_gm2": out_cdur, "c_rec_gm2": out_crec, "c_tot_gm2": out_ctot,
        }

    sm_nt = sm_3d[:, vr, vc].T
    gpp_nt = gpp_3d[:, vr, vc].T
    spei_nt = spei3_3d[:, vr, vc].T
    n_t = sm_nt.shape[1]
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

    for i in range(n_pix):
        r, c = int(vr[i]), int(vc[i])
        tv = float(tau_arr[i])
        if not np.isfinite(tv) or tv <= 0.0 or tv > 36.0:
            continue
        out_tau[r, c] = np.float32(tv)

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
        in_dr = np.isfinite(s) & (s < DROUGHT_SPEI_THRESH)

        p_rec, p_hyd, p_bio, p_cmp = [], [], [], []
        raw_events: List[Tuple[int, int, int, int, float, float, float, int]] = []
        c_dur_sum = 0.0
        c_rec_sum = 0.0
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

                raw_events.append((t_start, met_end, c_dur_end, c_rec_end, t_tot, t_hyd, t_bio, is_comp))
                has_prev = True
                prev_gpp_rec_idx = gpp_rec_idx
                prev_sm_rec_idx = sm_rec_idx
            else:
                t += 1

        if raw_events:
            neg_gp = np.where(np.isfinite(gp), np.maximum(-gp.astype(np.float64), 0.0), 0.0)
            phase_timeline = np.zeros(n_t, dtype=np.int8)
            n_ev_pix = len(raw_events)
            for ev_i, (t_start, met_end, c_dur_end, c_rec_end, t_tot, t_hyd, t_bio, is_comp) in enumerate(raw_events):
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

                p_rec.append(t_tot)
                p_hyd.append(t_hyd)
                p_bio.append(t_bio)
                p_cmp.append(is_comp)
                c_dur_sum += c_dur
                c_rec_sum += c_rec

        if p_rec:
            out_thyd[r, c] = np.float32(np.mean(p_hyd))
            out_tbio[r, c] = np.float32(np.mean(p_bio))
            out_p90[r, c] = np.float32(np.percentile(p_rec, 90))
            out_comp[r, c] = np.float32(100.0 * np.mean(p_cmp))
            out_cdur[r, c] = np.float32(c_dur_sum)
            out_crec[r, c] = np.float32(c_rec_sum)
            out_ctot[r, c] = np.float32(c_dur_sum + c_rec_sum)

    return {
        "tau": out_tau, "t_hyd": out_thyd, "t_bio": out_tbio, "p90": out_p90,
        "comp_frac": out_comp, "c_dur_gm2": out_cdur, "c_rec_gm2": out_crec, "c_tot_gm2": out_ctot,
    }


def compute_obs_1p0_spatial(logger: logging.Logger) -> Dict[str, np.ndarray]:
    obs_npz = CACHE_DIR / "obs_1p0_spatial.npz"
    if obs_npz.exists():
        logger.info("Loaded cached 1.0 deg observation spatial maps from %s", obs_npz)
        d = np.load(obs_npz)
        return {k: d[k] for k in d.files}

    logger.info("Computing 1.0 deg Observation spatial maps (2000-03..2024-12) ...")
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

        def _load_c(vname: str) -> np.ndarray:
            raw = ds.variables[vname][t0:, :, :]
            a = np.ma.filled(raw, np.nan).astype(np.float32) if np.ma.isMaskedArray(raw) else np.asarray(raw, dtype=np.float32)
            out = _coarsen4(a)
            del raw, a
            return out

        tp_1 = _load_c("tp")
        t2m_1 = _load_c("t2m")
        gpp_1 = _load_c("gpp")
        smrz_1 = _load_c("gleam_smrz")

    pet_1 = compute_oudin_pet_monthly(t2m_1, TARGET_LAT, times_c)
    spei3_1 = compute_spei3_oudin(tp_1, pet_1, times_c.month.values)
    with np.errstate(invalid="ignore"):
        ann_tp = np.nanmean(tp_1, axis=0) * 12.0
        ann_pet = np.nanmean(pet_1, axis=0) * 12.0
        ann_gpp = np.nanmean(gpp_1, axis=0) * 12.0
        ai_oud = np.where(ann_pet > 1.0, ann_tp / ann_pet, np.nan)
    dry_all = np.isfinite(ai_oud) & (ai_oud < AI_DRYLAND_THRESH) & np.isfinite(ann_gpp) & (ann_gpp >= MIN_ANNUAL_GPP)

    sp = evaluate_window_spatial_2d(smrz_1, gpp_1, spei3_1, times_c.month.values, dry_all)
    sp["dry_mask"] = dry_all.astype(np.uint8)
    np.savez_compressed(obs_npz, **sp)
    del tp_1, t2m_1, gpp_1, smrz_1, pet_1, spei3_1
    gc.collect()
    return sp


def process_model_spatial_and_dynamic(
    row: pd.Series,
    fs: gcsfs.GCSFileSystem,
    obs_all_ctot: float,
    obs_all_crec: float,
    logger: logging.Logger,
) -> Tuple[Dict[str, np.ndarray], List[Dict[str, object]]]:
    """Stream one CMIP6 model, export 2D spatial grids + fixed vs. dynamic dryland mask metrics."""
    src = str(row["source_id"])
    mem = str(row["member_id"])
    has_245 = bool(row["has_ssp245"])
    npz_cache = CACHE_DIR / f"spatial_{src}_{mem}.npz"
    dyn_cache = CACHE_DIR / f"dynamic_{src}_{mem}.csv"

    if npz_cache.exists() and dyn_cache.exists():
        logger.info("[RESUME] Loaded cached 3B-3 spatial & dynamic outputs for %s", src)
        d = np.load(npz_cache)
        sp_dict = {k: d[k] for k in d.files}
        dyn_rows = pd.read_csv(dyn_cache).to_dict(orient="records")
        return sp_dict, dyn_rows

    logger.info("Streaming 3B-3 spatial + dynamic mask for %s (%s, has_ssp245=%s) ...", src, mem, has_245)
    area_1d = compute_pixel_area_m2(TARGET_LAT, 1.0, 1.0)

    def _load_bundle(exp: str, y0: int, y1: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.DatetimeIndex]:
        gpp_raw, t_idx = open_var_retry(fs, str(row[f"{exp}_gpp_zstore"]), "gpp", y0, y1, logger)
        pr_raw, _ = open_var_retry(fs, str(row[f"{exp}_pr_zstore"]), "pr", y0, y1, logger)
        tas_k, _ = open_var_retry(fs, str(row[f"{exp}_tas_zstore"]), "tas", y0, y1, logger)
        sm_raw, _ = open_var_retry(fs, str(row[f"{exp}_mrso_zstore"]), "mrso", y0, y1, logger)
        days = t_idx.days_in_month.values.astype(np.float32)[:, None, None]
        gpp_mo = np.maximum(gpp_raw * np.float32(1000.0 * 86400.0) * days, 0.0)
        pr_mo = np.maximum(pr_raw * np.float32(86400.0) * days, 0.0)
        sm_mo = np.where(np.isfinite(sm_raw) & (sm_raw > 0.0), sm_raw, np.nan).astype(np.float32)
        del gpp_raw, pr_raw, sm_raw
        return sm_mo, gpp_mo, pr_mo, tas_k, t_idx

    sp_out: Dict[str, np.ndarray] = {}
    dyn_rows: List[Dict[str, object]] = []

    # 1. Historical (1985-2014)
    sm_h, gpp_h, pr_h, tas_h, t_h = _load_bundle("historical", 1985, 2014)
    pet_h = compute_oudin_pet_monthly(tas_h, TARGET_LAT, t_h)
    with np.errstate(invalid="ignore"):
        ann_p_h = np.nanmean(pr_h, axis=0) * 12.0
        ann_pet_h = np.nanmean(pet_h, axis=0) * 12.0
        ann_gpp_h = np.nanmean(gpp_h, axis=0) * 12.0
        ai_h = np.where(ann_pet_h > 1.0, ann_p_h / ann_pet_h, np.nan)
    dry_hist = (
        np.isfinite(ai_h) & (ai_h < AI_DRYLAND_THRESH)
        & np.isfinite(ann_gpp_h) & (ann_gpp_h >= MIN_ANNUAL_GPP)
        & np.isfinite(sm_h).any(axis=0)
    )
    spei_h = compute_spei3_oudin(pr_h, pet_h, t_h.month.values)
    sp_h = evaluate_window_spatial_2d(sm_h, gpp_h, spei_h, t_h.month.values, dry_hist)
    for k, v in sp_h.items():
        sp_out[f"hist_{k}"] = v
    sp_out["hist_dry_mask"] = dry_hist.astype(np.uint8)

    # 2. Modern (2000-03..2024-12)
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
        ann_pet_m = np.nanmean(pet_mod, axis=0) * 12.0
        ai_mod = np.where(ann_pet_m > 1.0, (np.nanmean(pr_mod, axis=0) * 12.0) / ann_pet_m, np.nan)
        ann_gpp_m = np.nanmean(gpp_mod, axis=0) * 12.0
    dry_mod = np.isfinite(ai_mod) & (ai_mod < AI_DRYLAND_THRESH) & np.isfinite(ann_gpp_m) & (ann_gpp_m >= MIN_ANNUAL_GPP) & np.isfinite(sm_mod).any(axis=0)
    sp_m = evaluate_window_spatial_2d(sm_mod, gpp_mod, spei_mod, t_mod.month.values, dry_mod)
    for k, v in sp_m.items():
        sp_out[f"mod_{k}"] = v
    sp_out["mod_dry_mask"] = dry_mod.astype(np.uint8)

    # Model-specific global OC scaling factors (exact match to Phase 3)
    area_2d = area_1d[:, None]
    mod_ctot_pg = float(np.nansum(sp_m["c_tot_gm2"].astype(np.float64) * area_2d) / 1e15)
    mod_crec_pg = float(np.nansum(sp_m["c_rec_gm2"].astype(np.float64) * area_2d) / 1e15)
    sf_ctot = obs_all_ctot / max(mod_ctot_pg, 1e-6)
    sf_crec = obs_all_crec / max(mod_crec_pg, 1e-6)
    sp_out["sf_ctot"] = np.array([sf_ctot], dtype=np.float32)
    sp_out["sf_crec"] = np.array([sf_crec], dtype=np.float32)

    del sm_f1, gpp_f1, pr_f1, tas_f1, sm_mod, gpp_mod, pr_mod, tas_mod, pet_mod, spei_mod
    gc.collect()

    # 3. Future Scenarios: Fixed Historical Mask (2D + scalar) AND Dynamic Expanding Mask (scalar)
    for scen in (["ssp245", "ssp585"] if has_245 else ["ssp585"]):
        for p_lbl, y0, y1 in (("2041-2070", 2041, 2070), ("2071-2100", 2071, 2100)):
            tag = f"{scen}_{p_lbl.replace('-', '_')}"
            sm_f, gpp_f, pr_f, tas_f, t_f = _load_bundle(scen, y0, y1)
            pet_f = compute_oudin_pet_monthly(tas_f, TARGET_LAT, t_f)
            with np.errstate(invalid="ignore"):
                tas_mean_f = np.nanmean(tas_f, axis=0)
                ann_p_f = np.nanmean(pr_f, axis=0) * 12.0
                ann_pet_f = np.nanmean(pet_f, axis=0) * 12.0
                ann_gpp_f = np.nanmean(gpp_f, axis=0) * 12.0
                ai_f = np.where(ann_pet_f > 1.0, ann_p_f / ann_pet_f, np.nan)
            dry_dyn = (
                np.isfinite(ai_f) & (ai_f < AI_DRYLAND_THRESH)
                & np.isfinite(ann_gpp_f) & (ann_gpp_f >= MIN_ANNUAL_GPP)
                & np.isfinite(sm_f).any(axis=0)
            )

            pr_cat = np.concatenate([pr_h, pr_f], axis=0)
            pet_cat = np.concatenate([pet_h, pet_f], axis=0)
            mo_cat = np.concatenate([t_h.month.values, t_f.month.values])
            base_m = np.zeros(len(mo_cat), dtype=bool)
            base_m[: len(t_h)] = True
            spei_cat = compute_spei3_oudin(pr_cat, pet_cat, mo_cat, base_mask_t=base_m)
            spei_f = spei_cat[len(t_h) :]
            del pr_cat, pet_cat, spei_cat

            # Fixed historical mask spatial maps
            sp_f = evaluate_window_spatial_2d(sm_f, gpp_f, spei_f, t_f.month.values, dry_hist)
            for k, v in sp_f.items():
                sp_out[f"{tag}_{k}"] = v

            # Fixed vs Dynamic scalar comparison
            r_fix = evaluate_window_metrics(sm_f, gpp_f, spei_f, tas_mean_f, t_f.month.values, dry_hist, area_1d, f"{tag}_fixed")
            r_dyn = evaluate_window_metrics(sm_f, gpp_f, spei_f, tas_mean_f, t_f.month.values, dry_dyn, area_1d, f"{tag}_dynamic")
            for mtype, rr in (("fixed_hist_mask", r_fix), ("dynamic_future_mask", r_dyn)):
                dyn_rows.append(
                    {
                        "source_id": src,
                        "scenario": scen,
                        "period": p_lbl,
                        "mask_type": mtype,
                        "n_dry_veg_pix": int(rr["n_dry_veg_pix"]),
                        "tau_root_med": float(rr["tau_root_med"]),
                        "p90_rec_pix_mean": float(rr["p90_rec_pix_mean"]),
                        "compound_frac_pct": float(rr["compound_frac_pct"]),
                        "raw_c_dur_PgC": float(rr["c_dur_PgC"]),
                        "raw_c_rec_PgC": float(rr["c_rec_PgC"]),
                        "raw_c_tot_PgC": float(rr["c_tot_PgC"]),
                        "legacy_carbon_pct": float(rr["legacy_carbon_pct"]),
                        "oc_c_rec_PgC": float(rr["c_rec_PgC"]) * sf_crec,
                        "oc_c_tot_PgC": float(rr["c_tot_PgC"]) * sf_ctot,
                    }
                )
            del sm_f, gpp_f, pr_f, tas_f, pet_f, spei_f
            gc.collect()

    np.savez_compressed(npz_cache, **sp_out)
    pd.DataFrame(dyn_rows).to_csv(dyn_cache, index=False)
    del sm_h, gpp_h, pr_h, tas_h, pet_h, spei_h
    gc.collect()
    logger.info("  [%s] Spatial + dynamic mask cached | Peak RSS=%.1f MB (%.2f GB)", src, get_peak_mb(), get_peak_mb() / 1024.0)
    return sp_out, dyn_rows


def compute_lomo_table(logger: logging.Logger) -> pd.DataFrame:
    """Compute Leave-One-Model-Out (LOMO) cross-validation from phase3_cmip6_all10_models.csv."""
    df = pd.read_csv(TABLE_DIR / "phase3_cmip6_all10_models.csv")
    obs_all = df[(df["source_id"] == "OBS_GLEAM_GOSIF") & (df["member_id"] == "all_dryland")].iloc[0]
    cmip = df[df["source_id"] != "OBS_GLEAM_GOSIF"].copy()
    mod_by_src = cmip[(cmip["scenario"] == "modern") & (cmip["period"] == "2000-2024")].set_index("source_id")

    def _calc_summary(sub_df: pd.DataFrame, scen: str, per: str) -> Dict[str, float]:
        g = sub_df[(sub_df["scenario"] == scen) & (sub_df["period"] == per)]
        if scen == "modern":
            tb_med = float(g["t_bio_mean"].median())
            p90_med = float(g["p90_rec_pix_mean"].median())
            return {
                "t_bio_med": tb_med,
                "t_bio_bias_pct": 100.0 * (tb_med - float(obs_all["t_bio_mean"])) / float(obs_all["t_bio_mean"]),
                "p90_med": p90_med,
                "p90_bias_pct": 100.0 * (p90_med - float(obs_all["p90_rec_pix_mean"])) / float(obs_all["p90_rec_pix_mean"]),
            }
        oc_ctot, oc_crec, oc_p90 = [], [], []
        for _, r in g.iterrows():
            m0 = mod_by_src.loc[r["source_id"]]
            oc_ctot.append(float(r["c_tot_PgC"]) * (float(obs_all["c_tot_PgC"]) / max(float(m0["c_tot_PgC"]), 1e-6)))
            oc_crec.append(float(r["c_rec_PgC"]) * (float(obs_all["c_rec_PgC"]) / max(float(m0["c_rec_PgC"]), 1e-6)))
            oc_p90.append(float(r["p90_rec_pix_mean"]) * (float(obs_all["p90_rec_pix_mean"]) / max(float(m0["p90_rec_pix_mean"]), 1e-6)))
        return {
            "raw_c_tot_PgC": float(g["c_tot_PgC"].median()),
            "oc_c_tot_PgC": float(np.median(oc_ctot)),
            "oc_c_rec_PgC": float(np.median(oc_crec)),
            "oc_p90": float(np.median(oc_p90)),
            "compound_frac_pct": float(g["compound_frac_pct"].median()),
        }

    lomo_rows = []
    for scen, per in (
        ("modern", "2000-2024"),
        ("ssp245", "2041-2070"),
        ("ssp245", "2071-2100"),
        ("ssp585", "2041-2070"),
        ("ssp585", "2071-2100"),
    ):
        models = sorted(cmip[(cmip["scenario"] == scen) & (cmip["period"] == per)]["source_id"].unique())
        full = _calc_summary(cmip, scen, per)
        loo_list = [_calc_summary(cmip[cmip["source_id"] != m], scen, per) for m in models]
        loo_df = pd.DataFrame(loo_list)
        for k, full_v in full.items():
            vals = loo_df[k].values
            lomo_rows.append(
                {
                    "scenario": scen,
                    "period": per,
                    "n_models_full": len(models),
                    "metric": k,
                    "full_mme_median": full_v,
                    "lomo_min": float(np.min(vals)),
                    "lomo_max": float(np.max(vals)),
                    "lomo_std": float(np.std(vals, ddof=1)),
                    "max_abs_shift_pct": float(100.0 * np.max(np.abs(vals - full_v)) / max(abs(full_v), 1e-6)),
                }
            )
    lomo_df = pd.DataFrame(lomo_rows)
    out_p = TABLE_DIR / "phase3b3_cmip6_lomo.csv"
    lomo_df.to_csv(out_p, index=False)
    logger.info("Saved Leave-One-Model-Out (LOMO) validation table to %s (%d rows)", out_p, len(lomo_df))
    return lomo_df


def aggregate_spatial_and_regions(
    obs_sp: Dict[str, np.ndarray],
    model_sp: Dict[str, Dict[str, np.ndarray]],
    logger: logging.Logger,
) -> pd.DataFrame:
    """Build 1.0 deg MME spatial NetCDF4 + 6-region CMIP6 summary CSV (1:1 identical masks to Step 3B-2)."""
    area_1d = compute_pixel_area_m2(TARGET_LAT, 1.0, 1.0)
    area_2d = np.broadcast_to(area_1d[:, None], (N_LAT, N_LON))
    lat2d, lon2d = np.meshgrid(TARGET_LAT, TARGET_LON, indexing="ij")

    # 1. Write 1.0 deg spatial NetCDF4 (staged in /tmp/smm_nc_cache)
    tmp_nc = CACHE_DIR / "phase3b3_cmip6_spatial_mme_1p0.nc"
    SPATIAL_NC_OUT.parent.mkdir(parents=True, exist_ok=True)

    def _stack_stats(arr_list: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        st = np.stack(arr_list, axis=0).astype(np.float64)
        cnt = np.isfinite(st).sum(axis=0).astype(np.int16)
        with np.errstate(invalid="ignore"):
            med = np.where(cnt >= 2, np.nanmedian(st, axis=0), np.nan).astype(np.float32)
            sd = np.where(cnt >= 2, np.nanstd(st, axis=0, ddof=1), np.nan).astype(np.float32)
        return med, sd, cnt

    def _agree_pct(arr_list: List[np.ndarray], op: str, thresh: float = 0.0) -> np.ndarray:
        st = np.stack(arr_list, axis=0).astype(np.float64)
        fin = np.isfinite(st)
        cnt = fin.sum(axis=0)
        if op == "gt":
            hit = (st > thresh) & fin
        else:
            hit = (st < thresh) & fin
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(cnt >= 2, 100.0 * hit.sum(axis=0) / np.maximum(cnt, 1), np.nan).astype(np.float32)

    all_models = sorted(model_sp.keys())
    ssp245_models = [m for m in all_models if "ssp245_2071_2100_tau" in model_sp[m]]

    with nc4.Dataset(tmp_nc, mode="w", format="NETCDF4") as ds:
        ds.createDimension("lat", N_LAT)
        ds.createDimension("lon", N_LON)
        vlat = ds.createVariable("lat", "f4", ("lat",))
        vlon = ds.createVariable("lon", "f4", ("lon",))
        vlat[:] = TARGET_LAT.astype(np.float32)
        vlon[:] = TARGET_LON.astype(np.float32)
        vlat.units = "degrees_north"
        vlon.units = "degrees_east"
        ds.title = "Phase 3B-3 CMIP6 1.0 deg MME Spatial Fields, Inter-Model Sigma & Directional Agreement"
        ds.n_models_ssp585 = len(all_models)
        ds.n_models_ssp245 = len(ssp245_models)

        def _put(name: str, data: np.ndarray, units: str = "") -> None:
            dt = "i2" if data.dtype == np.int16 else ("u1" if data.dtype == np.uint8 else "f4")
            fv = -1 if dt == "i2" else (255 if dt == "u1" else np.float32(np.nan))
            v = ds.createVariable(name, dt, ("lat", "lon"), zlib=True, complevel=4, fill_value=fv)
            v[:] = data
            if units:
                v.units = units

        # Observation 1.0 deg benchmark
        for k, u in (("tau", "months"), ("t_hyd", "GS months"), ("t_bio", "GS months"), ("p90", "GS months"),
                     ("comp_frac", "percent"), ("c_tot_gm2", "g C m-2"), ("c_rec_gm2", "g C m-2"), ("dry_mask", "1")):
            _put(f"obs_{k}", obs_sp[k], u)

        # Modern 2000-2024 (n=10)
        mod_tau_med, mod_tau_sd, mod_cnt = _stack_stats([model_sp[m]["mod_tau"] for m in all_models])
        mod_tbio_med, mod_tbio_sd, _ = _stack_stats([model_sp[m]["mod_t_bio"] for m in all_models])
        tbio_biases = [model_sp[m]["mod_t_bio"] - obs_sp["t_bio"] for m in all_models]
        tbio_bias_med, tbio_bias_sd, _ = _stack_stats(tbio_biases)
        tbio_agree_neg = _agree_pct(tbio_biases, "lt", 0.0)
        mod_p90_med, mod_p90_sd, _ = _stack_stats([model_sp[m]["mod_p90"] for m in all_models])

        _put("mod_tau_med", mod_tau_med, "months")
        _put("mod_tau_sd", mod_tau_sd, "months")
        _put("mod_t_bio_med", mod_tbio_med, "GS months")
        _put("mod_t_bio_sd", mod_tbio_sd, "GS months")
        _put("mod_t_bio_bias_med", tbio_bias_med, "GS months")
        _put("mod_t_bio_bias_sd", tbio_bias_sd, "GS months")
        _put("mod_t_bio_agree_neg_pct", tbio_agree_neg, "percent")
        _put("mod_p90_med", mod_p90_med, "GS months")
        _put("mod_p90_sd", mod_p90_sd, "GS months")
        _put("mod_n_models", mod_cnt, "count")

        # Future windows
        for tag, mlist in (
            ("ssp245_2041_2070", ssp245_models),
            ("ssp245_2071_2100", ssp245_models),
            ("ssp585_2041_2070", all_models),
            ("ssp585_2071_2100", all_models),
        ):
            dtau = [model_sp[m][f"{tag}_tau"] - model_sp[m]["hist_tau"] for m in mlist]
            dcmp = [model_sp[m][f"{tag}_comp_frac"] - model_sp[m]["hist_comp_frac"] for m in mlist]
            with np.errstate(invalid="ignore", divide="ignore"):
                crat = [
                    np.where(model_sp[m]["hist_c_tot_gm2"] > 1.0, model_sp[m][f"{tag}_c_tot_gm2"] / model_sp[m]["hist_c_tot_gm2"], np.nan)
                    for m in mlist
                ]
            oc_ctot = [model_sp[m][f"{tag}_c_tot_gm2"] * float(model_sp[m]["sf_ctot"][0]) for m in mlist]
            oc_crec = [model_sp[m][f"{tag}_c_rec_gm2"] * float(model_sp[m]["sf_crec"][0]) for m in mlist]

            tau_m, tau_s, cnt_m = _stack_stats([model_sp[m][f"{tag}_tau"] for m in mlist])
            dtau_m, dtau_s, _ = _stack_stats(dtau)
            cmp_m, cmp_s, _ = _stack_stats([model_sp[m][f"{tag}_comp_frac"] for m in mlist])
            dcmp_m, dcmp_s, _ = _stack_stats(dcmp)
            crat_m, crat_s, _ = _stack_stats(crat)
            oc_ct_m, oc_ct_s, _ = _stack_stats(oc_ctot)
            oc_cr_m, oc_cr_s, _ = _stack_stats(oc_crec)

            _put(f"{tag}_tau_med", tau_m, "months")
            _put(f"{tag}_tau_sd", tau_s, "months")
            _put(f"{tag}_delta_tau_med", dtau_m, "months")
            _put(f"{tag}_delta_tau_sd", dtau_s, "months")
            _put(f"{tag}_delta_tau_agree_pos_pct", _agree_pct(dtau, "gt", 0.0), "percent")
            _put(f"{tag}_comp_frac_med", cmp_m, "percent")
            _put(f"{tag}_comp_frac_sd", cmp_s, "percent")
            _put(f"{tag}_delta_comp_med", dcmp_m, "percent")
            _put(f"{tag}_delta_comp_agree_pos_pct", _agree_pct(dcmp, "gt", 0.0), "percent")
            _put(f"{tag}_c_tot_ratio_med", crat_m, "ratio")
            _put(f"{tag}_c_tot_ratio_sd", crat_s, "ratio")
            _put(f"{tag}_c_tot_ratio_agree_gt1_pct", _agree_pct(crat, "gt", 1.0), "percent")
            _put(f"{tag}_oc_c_tot_gm2_med", oc_ct_m, "g C m-2")
            _put(f"{tag}_oc_c_tot_gm2_sd", oc_ct_s, "g C m-2")
            _put(f"{tag}_oc_c_rec_gm2_med", oc_cr_m, "g C m-2")
            _put(f"{tag}_n_models", cnt_m, "count")

    shutil.move(str(tmp_nc), str(SPATIAL_NC_OUT))
    logger.info("Saved 1.0 deg CMIP6 MME spatial NetCDF4 to %s (%.2f MB)", SPATIAL_NC_OUT, SPATIAL_NC_OUT.stat().st_size / (1024 * 1024))

    # 2. 6-Region CMIP6 Summary (1:1 identical bounding boxes to Step 3B-2)
    reg_rows = []
    for rname, lat0, lat1, lon0, lon1 in REGIONS:
        rmask = (lat2d >= lat0) & (lat2d <= lat1) & (lon2d >= lon0) & (lon2d <= lon1)

        # Observation 1.0 deg benchmark for this region
        om = rmask & (obs_sp["dry_mask"] == 1)
        reg_rows.append(
            {
                "region": rname,
                "lat_min": lat0, "lat_max": lat1, "lon_min": lon0, "lon_max": lon1,
                "scenario": "obs", "period": "2000-2024", "n_models": 1,
                "tau_med": float(np.nanmedian(obs_sp["tau"][om])) if om.any() else np.nan,
                "tau_iqr": np.nan,
                "t_bio_med": float(np.nanmean(obs_sp["t_bio"][om])) if om.any() else np.nan,
                "p90_med": float(np.nanmean(obs_sp["p90"][om])) if om.any() else np.nan,
                "comp_frac_med": float(np.nanmean(obs_sp["comp_frac"][om])) if om.any() else np.nan,
                "comp_frac_sd": np.nan,
                "raw_c_tot_PgC_med": float(np.nansum(obs_sp["c_tot_gm2"][om].astype(np.float64) * area_2d[om]) / 1e15),
                "oc_c_tot_PgC_med": float(np.nansum(obs_sp["c_tot_gm2"][om].astype(np.float64) * area_2d[om]) / 1e15),
                "oc_c_tot_PgC_iqr": np.nan,
                "oc_c_tot_PgC_sd": np.nan,
                "oc_c_rec_PgC_med": float(np.nansum(obs_sp["c_rec_gm2"][om].astype(np.float64) * area_2d[om]) / 1e15),
                "c_tot_mult_vs_hist_med": 1.0,
                "agree_c_tot_gt_hist_pct": np.nan,
            }
        )

        for scen, per, tag, mlist in (
            ("historical", "1985-2014", "hist", all_models),
            ("modern", "2000-2024", "mod", all_models),
            ("ssp245", "2041-2070", "ssp245_2041_2070", ssp245_models),
            ("ssp245", "2071-2100", "ssp245_2071_2100", ssp245_models),
            ("ssp585", "2041-2070", "ssp585_2041_2070", all_models),
            ("ssp585", "2071-2100", "ssp585_2071_2100", all_models),
        ):
            taus, tbios, p90s, cmps, raw_cts, oc_cts, oc_crs, mults = [], [], [], [], [], [], [], []
            for m in mlist:
                sp = model_sp[m]
                dmask = sp["mod_dry_mask"] == 1 if tag == "mod" else sp["hist_dry_mask"] == 1
                mm = rmask & dmask
                if not mm.any():
                    continue
                sf_ct = float(sp["sf_ctot"][0])
                sf_cr = float(sp["sf_crec"][0])
                taus.append(float(np.nanmedian(sp[f"{tag}_tau"][mm])))
                tbios.append(float(np.nanmean(sp[f"{tag}_t_bio"][mm])))
                p90s.append(float(np.nanmean(sp[f"{tag}_p90"][mm])))
                cmps.append(float(np.nanmean(sp[f"{tag}_comp_frac"][mm])))
                rct = float(np.nansum(sp[f"{tag}_c_tot_gm2"][mm].astype(np.float64) * area_2d[mm]) / 1e15)
                rcr = float(np.nansum(sp[f"{tag}_c_rec_gm2"][mm].astype(np.float64) * area_2d[mm]) / 1e15)
                hct = float(np.nansum(sp["hist_c_tot_gm2"][rmask & (sp["hist_dry_mask"] == 1)].astype(np.float64) * area_2d[rmask & (sp["hist_dry_mask"] == 1)]) / 1e15)
                raw_cts.append(rct)
                oc_cts.append(rct * sf_ct)
                oc_crs.append(rcr * sf_cr)
                mults.append(rct / max(hct, 1e-6))

            def _med_iqr_sd(arr: List[float]) -> Tuple[float, float, float]:
                a = np.asarray([x for x in arr if np.isfinite(x)], dtype=np.float64)
                if a.size == 0:
                    return np.nan, np.nan, np.nan
                q25, med, q75 = np.percentile(a, [25, 50, 75])
                sd = float(np.std(a, ddof=1)) if a.size >= 2 else np.nan
                return float(med), float(q75 - q25), sd

            t_m, t_iqr, _ = _med_iqr_sd(taus)
            tb_m, _, _ = _med_iqr_sd(tbios)
            p9_m, _, _ = _med_iqr_sd(p90s)
            cm_m, _, cm_sd = _med_iqr_sd(cmps)
            rct_m, _, _ = _med_iqr_sd(raw_cts)
            oct_m, oct_iqr, oct_sd = _med_iqr_sd(oc_cts)
            ocr_m, _, _ = _med_iqr_sd(oc_crs)
            mlt_m, _, _ = _med_iqr_sd(mults)
            agree_gt1 = float(100.0 * np.mean([x > 1.0 for x in mults])) if mults else np.nan

            reg_rows.append(
                {
                    "region": rname,
                    "lat_min": lat0, "lat_max": lat1, "lon_min": lon0, "lon_max": lon1,
                    "scenario": scen, "period": per, "n_models": len(mlist),
                    "tau_med": t_m, "tau_iqr": t_iqr,
                    "t_bio_med": tb_m, "p90_med": p9_m,
                    "comp_frac_med": cm_m, "comp_frac_sd": cm_sd,
                    "raw_c_tot_PgC_med": rct_m,
                    "oc_c_tot_PgC_med": oct_m, "oc_c_tot_PgC_iqr": oct_iqr, "oc_c_tot_PgC_sd": oct_sd,
                    "oc_c_rec_PgC_med": ocr_m,
                    "c_tot_mult_vs_hist_med": mlt_m,
                    "agree_c_tot_gt_hist_pct": agree_gt1,
                }
            )

    reg_df = pd.DataFrame(reg_rows)
    reg_out = TABLE_DIR / "phase3b3_regional_cmip6_summary.csv"
    reg_df.to_csv(reg_out, index=False)
    logger.info("Saved 6-region CMIP6 summary to %s (%d rows)", reg_out, len(reg_df))
    return reg_df


def summarize_dynamic_mask(dyn_all: List[Dict[str, object]], logger: logging.Logger) -> pd.DataFrame:
    df = pd.DataFrame(dyn_all)
    sum_rows = []
    for (scen, per), g in df.groupby(["scenario", "period"]):
        gf = g[g["mask_type"] == "fixed_hist_mask"].set_index("source_id")
        gd = g[g["mask_type"] == "dynamic_future_mask"].set_index("source_id")
        common = sorted(set(gf.index) & set(gd.index))
        gf, gd = gf.loc[common], gd.loc[common]

        def _ms(s: pd.Series) -> Tuple[float, float]:
            q25, med, q75 = np.percentile(s.values, [25, 50, 75])
            return float(med), float(q75 - q25)

        f_pix, _ = _ms(gf["n_dry_veg_pix"])
        d_pix, _ = _ms(gd["n_dry_veg_pix"])
        f_rct, f_rct_iqr = _ms(gf["raw_c_tot_PgC"])
        d_rct, d_rct_iqr = _ms(gd["raw_c_tot_PgC"])
        f_oct, f_oct_iqr = _ms(gf["oc_c_tot_PgC"])
        d_oct, d_oct_iqr = _ms(gd["oc_c_tot_PgC"])
        f_ocr, _ = _ms(gf["oc_c_rec_PgC"])
        d_ocr, _ = _ms(gd["oc_c_rec_PgC"])
        f_cmp, _ = _ms(gf["compound_frac_pct"])
        d_cmp, _ = _ms(gd["compound_frac_pct"])
        diff_oc = (gd["oc_c_tot_PgC"] - gf["oc_c_tot_PgC"])
        diff_med, diff_iqr = _ms(diff_oc)
        pct_diff = float(100.0 * np.median(diff_oc.values / np.maximum(gf["oc_c_tot_PgC"].values, 1e-6)))

        sum_rows.append(
            {
                "scenario": scen, "period": per, "n_models": len(common),
                "fixed_pix_med": f_pix, "dynamic_pix_med": d_pix,
                "pix_change_pct": 100.0 * (d_pix - f_pix) / max(f_pix, 1.0),
                "fixed_raw_c_tot_PgC_med": f_rct, "fixed_raw_c_tot_PgC_iqr": f_rct_iqr,
                "dynamic_raw_c_tot_PgC_med": d_rct, "dynamic_raw_c_tot_PgC_iqr": d_rct_iqr,
                "fixed_oc_c_tot_PgC_med": f_oct, "fixed_oc_c_tot_PgC_iqr": f_oct_iqr,
                "dynamic_oc_c_tot_PgC_med": d_oct, "dynamic_oc_c_tot_PgC_iqr": d_oct_iqr,
                "fixed_oc_c_rec_PgC_med": f_ocr, "dynamic_oc_c_rec_PgC_med": d_ocr,
                "delta_oc_c_tot_PgC_med": diff_med, "delta_oc_c_tot_PgC_iqr": diff_iqr,
                "delta_oc_c_tot_pct": pct_diff,
                "fixed_comp_frac_med": f_cmp, "dynamic_comp_frac_med": d_cmp,
            }
        )
    out_df = pd.DataFrame(sum_rows)
    out_p = TABLE_DIR / "phase3b3_cmip6_dynamic_mask.csv"
    out_df.to_csv(out_p, index=False)
    logger.info("Saved Fixed vs. Dynamic Dryland Mask comparison to %s", out_p)
    return out_df


def main() -> int:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(LOG_PATH)
    logger.info("Starting Step 3B-3: CMIP6 1.0 deg Spatial MME, 6-Region Summary, LOMO & Dynamic Mask")

    # 1. LOMO Cross-Validation (fast, from Phase 3 CSV)
    lomo_df = compute_lomo_table(logger)
    logger.info("=" * 108)
    logger.info("3B-3A: LEAVE-ONE-MODEL-OUT (LOMO) STABILITY SUMMARY")
    for _, r in lomo_df.iterrows():
        logger.info(
            "  %-7s | %-9s (n=%2d) | %-18s | Full=%8.2f | LOMO=[%7.2f, %7.2f] | max_shift=%.1f%%",
            r["scenario"], r["period"], int(r["n_models_full"]), r["metric"],
            r["full_mme_median"], r["lomo_min"], r["lomo_max"], r["max_abs_shift_pct"],
        )

    # 2. Observation 1.0 deg spatial maps & scalar benchmark
    obs_bundle = compute_obs_1p0_benchmark(logger)
    obs_all = obs_bundle["all_dryland"]
    obs_sp = compute_obs_1p0_spatial(logger)

    # 3. Stream all 10 CMIP6 models for spatial maps + dynamic dryland mask
    cat = pd.read_csv(TABLE_DIR / "cmip6_phase3_model_catalog_expanded.csv")
    fs = gcsfs.GCSFileSystem(token="anon", session_kwargs={"trust_env": True})
    model_sp: Dict[str, Dict[str, np.ndarray]] = {}
    dyn_all: List[Dict[str, object]] = []
    for _, row in cat.iterrows():
        src = str(row["source_id"])
        sp_m, dyn_m = process_model_spatial_and_dynamic(
            row, fs, float(obs_all["c_tot_PgC"]), float(obs_all["c_rec_PgC"]), logger
        )
        model_sp[src] = sp_m
        dyn_all.extend(dyn_m)

    # 4. Aggregate 1.0 deg spatial NetCDF4 + 6-region CMIP6 summary
    reg_df = aggregate_spatial_and_regions(obs_sp, model_sp, logger)
    logger.info("=" * 108)
    logger.info("3B-3B: 6 CANONICAL DRYLAND REGIONS CMIP6 SUMMARY (SSP5-8.5 2071-2100 vs. OBS 1.0 deg)")
    for rname, _, _, _, _ in REGIONS:
        ro = reg_df[(reg_df["region"] == rname) & (reg_df["scenario"] == "obs")].iloc[0]
        rs5 = reg_df[(reg_df["region"] == rname) & (reg_df["scenario"] == "ssp585") & (reg_df["period"] == "2071-2100")].iloc[0]
        logger.info(
            "  %-35s | OBS_1p0 C_tot=%5.2f PgC | SSP585_Late OC_C_tot=%6.2f [IQR=%.2f] PgC (%.2fx hist, agree=%.0f%%) | Comp=%.1f%%",
            rname, ro["oc_c_tot_PgC_med"], rs5["oc_c_tot_PgC_med"], rs5["oc_c_tot_PgC_iqr"],
            rs5["c_tot_mult_vs_hist_med"], rs5["agree_c_tot_gt_hist_pct"], rs5["comp_frac_med"],
        )

    # 5. Fixed vs. Dynamic Expanding Dryland Mask comparison
    dyn_df = summarize_dynamic_mask(dyn_all, logger)
    logger.info("=" * 108)
    logger.info("3B-3C: FIXED HISTORICAL vs. DYNAMIC EXPANDING DRYLAND MASK COMPARISON")
    for _, r in dyn_df.iterrows():
        logger.info(
            "  %-7s | %-9s (n=%2d) | Pix: %.0f -> %.0f (%+.1f%%) | OC_C_tot: Fix=%.2f -> Dyn=%.2f PgC (Delta=%+.2f PgC, %+.1f%%) | Comp: %.1f%% -> %.1f%%",
            r["scenario"], r["period"], int(r["n_models"]),
            r["fixed_pix_med"], r["dynamic_pix_med"], r["pix_change_pct"],
            r["fixed_oc_c_tot_PgC_med"], r["dynamic_oc_c_tot_PgC_med"],
            r["delta_oc_c_tot_PgC_med"], r["delta_oc_c_tot_pct"],
            r["fixed_comp_frac_med"], r["dynamic_comp_frac_med"],
        )

    logger.info("=" * 108)
    logger.info("Step 3B-3 completed cleanly. Peak RSS = %.1f MB (%.2f GB) | Safe (<6 GB): %s",
                get_peak_mb(), get_peak_mb() / 1024.0, get_peak_mb() < 6144.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
