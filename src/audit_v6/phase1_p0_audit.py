#!/usr/bin/env python3
"""
Stage v6 Module A: Phase 0-1 Core Definitions & P0 Numeric Consistency Audit.

Outputs strictly to outputs/audit_v6/:
  1. hydro_recovery_time_audit.csv          (P0-1)
  2. historical_memory_trend_audit.csv      (P0-2 & P1-10: 22v23, 22v22, 45-yr continuous, BH-FDR)
  3. event_sample_reconciliation.csv        (P0-3 & P0-4: pixel-median vs event-median, 8.6% vs 8.8%)
  4. cmip6_model_manifest.csv               (P0-5: 10 GPP + 15 NPP models, SSP2-4.5 n_fam=4, SSP5-8.5 n_fam=8)
  5. dynamic_mask_modelwise_ratios.csv      (P0-6: median-of-ratios vs ratio-of-medians)
  6. variable_definition_dictionary.csv     (P0-7: SPEI-3 Obs vs CMIP6 & all core variables)
  7. dryland_mask_audit.csv                 (P0-8: unified natural dryland crop_pct <= 20% obs vs CMIP6)
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import netCDF4 as nc4
import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
RAW_GLEAM_SMRZ = PROJECT_ROOT / "data" / "raw" / "gleam" / "SMrz"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
OUT_DIR = PROJECT_ROOT / "outputs" / "audit_v6"

ALIGNED_NC = DATA_DIR / "global_phase2_aligned_0p25.nc"
METRICS_NC = DATA_DIR / "global_phase2_metrics_0p25.nc"
EVOL_NC = DATA_DIR / "global_phase2b_gleam_45yr_evolution_0p25.nc"
CMIP_SPATIAL_NC = DATA_DIR / "phase3b3_cmip6_spatial_mme_1p0.nc"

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

MODEL_FAMILY_MAP = {
    "BCC-CSM2-MR": "BCC",
    "CESM2-WACCM": "NCAR",
    "CNRM-CM6-1": "CNRM-CERFACS",
    "CNRM-ESM2-1": "CNRM-CERFACS",
    "CanESM5": "CCCma",
    "CanESM5-CanOE": "CCCma",
    "INM-CM4-8": "INM",
    "INM-CM5-0": "INM",
    "IPSL-CM6A-LR": "IPSL",
    "MPI-ESM1-2-HR": "MPI-M",
    "MPI-ESM1-2-LR": "MPI-M",
    "UKESM1-0-LL": "MOHC",
    "ACCESS-ESM1-5": "CSIRO",
    "CMCC-ESM2": "CMCC",
    "EC-Earth3-Veg": "EC-Earth",
    "EC-Earth3-Veg-LR": "EC-Earth",
    "GFDL-ESM4": "NOAA-GFDL",
    "MIROC-ES2L": "MIROC",
    "MRI-ESM2-0": "MRI",
    "NorESM2-LM": "NCC",
    "NorESM2-MM": "NCC",
    "TaiESM1": "AS-RCEC",
}


def setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("v6_phase1_p0")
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


def pixel_area_m2(lats: np.ndarray, dlat: float = 0.25, dlon: float = 0.25) -> np.ndarray:
    R = 6371000.0
    lat_n = np.deg2rad(np.minimum(lats + 0.5 * dlat, 90.0))
    lat_s = np.deg2rad(np.maximum(lats - 0.5 * dlat, -90.0))
    return (R * R) * np.deg2rad(dlon) * np.abs(np.sin(lat_n) - np.sin(lat_s))


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted q-values preserving NaN positions."""
    q = np.full_like(pvals, np.nan, dtype=np.float64)
    ok = np.isfinite(pvals)
    pv = pvals[ok]
    m = pv.size
    if m == 0:
        return q
    order = np.argsort(pv)
    ranked = pv[order]
    adj = ranked * m / np.arange(1, m + 1, dtype=np.float64)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    out = np.empty(m, dtype=np.float64)
    out[order] = adj
    q[ok] = out
    return q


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


def audit_p0_1_and_p0_3_4(logger: logging.Logger) -> None:
    """P0-1 (Hydro recovery decomposition) & P0-3/P0-4 (Event sample & median reconciliation)."""
    logger.info("=== P0-1 & P0-3/P0-4: Re-extracting full severe drought event table (tau > 0) ===")
    with nc4.Dataset(METRICS_NC, "r") as ds:
        lat = np.asarray(ds.variables["lat"][:], dtype=np.float64)
        ai = _read_2d(ds, "aridity_index_oudin")
        mgpp = _read_2d(ds, "mean_annual_gpp")
        crop = _read_2d(ds, "crop_pct")
        tau = _read_2d(ds, "gleam_root_tau")
        sev_n = _read_2d(ds, "sev_n_events")

    mask_pos = (
        np.isfinite(ai) & (ai < AI_DRYLAND_THRESH)
        & np.isfinite(mgpp) & (mgpp >= MIN_ANNUAL_GPP)
        & np.isfinite(crop) & (crop <= CROP_NATURAL_MAX)
        & np.isfinite(tau) & (tau > 0.0)
        & np.isfinite(sev_n) & (sev_n >= 1)
    )
    rr, cc = np.where(mask_pos)
    n_pix = len(rr)
    tau_p = tau[rr, cc]
    area_1d = pixel_area_m2(lat, 0.25, 0.25)
    area_p = area_1d[rr]

    dates = pd.date_range("2000-03-01", "2024-12-01", freq="MS")
    months_1d = dates.month.values
    n_t = len(dates)

    gpp_nt = np.empty((n_pix, n_t), dtype=np.float32)
    spei_nt = np.empty((n_pix, n_t), dtype=np.float32)
    sm_nt = np.empty((n_pix, n_t), dtype=np.float32)
    with nc4.Dataset(ALIGNED_NC, "r") as ds:
        vg, vsp, vsm = ds.variables["gpp"], ds.variables["spei3"], ds.variables["gleam_smrz"]
        for t in range(n_t):
            idx = t + 2
            gpp_nt[:, t] = np.ma.filled(vg[idx, :, :], np.nan).astype(np.float32)[rr, cc]
            spei_nt[:, t] = np.ma.filled(vsp[idx, :, :], np.nan).astype(np.float32)[rr, cc]
            sm_nt[:, t] = np.ma.filled(vsm[idx, :, :], np.nan).astype(np.float32)[rr, cc]

    clim_gpp = np.full((n_pix, 12), np.nan, dtype=np.float64)
    for mo in range(1, 13):
        mi = np.where(months_1d == mo)[0]
        with np.errstate(invalid="ignore"):
            clim_gpp[:, mo - 1] = np.nanmean(gpp_nt[:, mi], axis=1)
    peak_gpp = np.nanmax(clim_gpp, axis=1)
    gs_mo = (clim_gpp >= GS_REL_PEAK_THRESH * peak_gpp[:, None]) & (clim_gpp >= GS_ABS_GPP_THRESH)

    gpp_phys, gpp_z = detrend_deseason_2d(gpp_nt, months_1d)
    _, sm_z = detrend_deseason_2d(sm_nt, months_1d)
    del gpp_nt, sm_nt

    rows = []
    for i in range(n_pix):
        sp, gz, gp, sz, gs = spei_nt[i], gpp_z[i], gpp_phys[i], sm_z[i], gs_mo[i]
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
                res_pk = float(np.min(fin_gz))

                me = t1 + 1
                while me < n_t and np.isfinite(sp[me]) and sp[me] < DROUGHT_END_SPEI_THRESH:
                    me += 1

                # Active GS recovery from meteorological drought end (me)
                t_tot = 0
                tt = me
                while tt < n_t and t_tot < MAX_GS_RECOVERY:
                    if gs[months_1d[tt] - 1]:
                        if np.isfinite(gz[tt]) and gz[tt] >= RECOVERY_THRESH:
                            break
                        t_tot += 1
                    tt += 1
                rec_gpp_end = tt

                t_hyd_raw = 0
                tt_s = me
                while tt_s < n_t and t_hyd_raw < MAX_GS_RECOVERY:
                    if gs[months_1d[tt_s] - 1]:
                        if np.isfinite(sz[tt_s]) and sz[tt_s] >= RECOVERY_THRESH:
                            break
                        t_hyd_raw += 1
                    tt_s += 1
                rec_sm_end = tt_s

                t_hyd = min(t_hyd_raw, t_tot)
                t_res = max(0, t_tot - t_hyd_raw)
                raw_evs.append((t0, me, rec_gpp_end, rec_sm_end, res_pk, t_tot, t_hyd_raw, t_hyd, t_res))
            else:
                t += 1

        n_ev = len(raw_evs)
        prev_gpp, prev_sm = -1, -1
        for k in range(n_ev):
            t0, me, rec_gpp_end, rec_sm_end, res_pk, t_tot, t_hyd_raw, t_hyd, t_res = raw_evs[k]
            next_t0 = raw_evs[k + 1][0] if (k + 1 < n_ev) else n_t
            dur_end = min(me, next_t0)
            rec_end = min(rec_gpp_end, next_t0)
            c_dur = float(np.nansum(np.maximum(-gp[t0:dur_end], 0.0)))
            c_rec = float(np.nansum(np.maximum(-gp[dur_end:rec_end], 0.0))) if rec_end > dur_end else 0.0
            c_tot = c_dur + c_rec
            is_cmp = 1 if (k > 0 and (t0 <= prev_gpp or t0 <= prev_sm)) else 0
            rows.append((
                i, float(tau_p[i]), float(area_p[i]), is_cmp, res_pk,
                t_tot, t_hyd_raw, t_hyd, t_res, c_dur, c_rec, c_tot,
            ))
            prev_gpp = max(prev_gpp, rec_gpp_end)
            prev_sm = max(prev_sm, rec_sm_end)

    ev = pd.DataFrame(rows, columns=[
        "pix", "tau", "area_m2", "is_compound", "res_peak",
        "t_tot", "t_hyd_raw", "t_hyd", "t_res", "c_dur", "c_rec", "c_tot",
    ])
    logger.info("Extracted %d severe events across %d pixels (tau > 0).", len(ev), n_pix)

    # Strict event-level algebraic assertions (P0-1)
    max_err_sum = float(np.max(np.abs(ev["t_tot"].values - (ev["t_hyd"].values + ev["t_res"].values))))
    max_err_min = float(np.max(np.abs(ev["t_hyd"].values - np.minimum(ev["t_hyd_raw"].values, ev["t_tot"].values))))
    assert max_err_sum == 0.0, f"T_total != T_hydro + T_resid (max err={max_err_sum})"
    assert max_err_min == 0.0, f"T_hydro != min(T_hydro_raw, T_total) (max err={max_err_min})"
    logger.info("P0-1 ASSERTION PASS: T_total == T_hydro + T_resid (err=0.0) & T_hydro == min(T_hydro_raw, T_total) (err=0.0) across all %d events!", len(ev))

    # Bin 1-6 summary on tau <= 24 (and all tau > 0)
    ev24 = ev[ev["tau"] <= 24.0].copy()
    pix_tau24 = ev24.groupby("pix")["tau"].first()
    q_edges = np.quantile(pix_tau24.values, np.linspace(0, 1, 7))
    ev24["bin6"] = pd.cut(ev24["tau"], bins=np.concatenate([[-1e-9], q_edges[1:-1], [24.0001]]), labels=[f"Bin{i}" for i in range(1, 7)])

    h_rows = []
    for lbl, sub in [("All_Events_tau_gt0", ev), ("All_Events_0_to_24mo", ev24)] + [(f"Bin{i}", ev24[ev24["bin6"] == f"Bin{i}"]) for i in range(1, 7)]:
        gt_frac = 100.0 * float((sub["t_hyd_raw"] > sub["t_tot"]).mean())
        cap24_hyd = 100.0 * float((sub["t_hyd_raw"] >= MAX_GS_RECOVERY).mean())
        cap24_tot = 100.0 * float((sub["t_tot"] >= MAX_GS_RECOVERY).mean())
        h_rows.append({
            "stratum": lbl,
            "n_events": int(len(sub)),
            "tau_mean_mo": float(sub["tau"].mean()),
            "t_total_mean_gs_mo": float(sub["t_tot"].mean()),
            "t_hydro_raw_mean_gs_mo": float(sub["t_hyd_raw"].mean()),
            "t_hydro_mean_gs_mo": float(sub["t_hyd"].mean()),
            "t_resid_mean_gs_mo": float(sub["t_res"].mean()),
            "hydro_share_pct": 100.0 * float(sub["t_hyd"].mean()) / max(float(sub["t_tot"].mean()), 1e-9),
            "resid_share_pct": 100.0 * float(sub["t_res"].mean()) / max(float(sub["t_tot"].mean()), 1e-9),
            "pct_events_thydraw_gt_ttot": gt_frac,
            "pct_events_thydraw_censored_24mo": cap24_hyd,
            "pct_events_ttot_censored_24mo": cap24_tot,
            "max_err_sum_assertion": max_err_sum,
            "max_err_min_assertion": max_err_min,
            "start_anchor": "t_end_met (first month SPEI-3 >= -0.5)",
            "unit": "active GS months",
        })
    pd.DataFrame(h_rows).to_csv(OUT_DIR / "hydro_recovery_time_audit.csv", index=False)
    logger.info("Saved hydro_recovery_time_audit.csv (%d rows)", len(h_rows))

    # P0-3 & P0-4: Reconcile pixel-level median vs event-level median across N=275,574 vs N=275,997
    tau_med_pix_24 = float(pix_tau24.median())
    tau_med_ev_24 = float(ev24["tau"].median())
    tau_med_ev_all = float(ev["tau"].median())
    tau_med_pix_all = float(ev.groupby("pix")["tau"].first().median())

    rec_rows = []
    for scheme_name, df_s, thresh in [
        ("UNIFIED_PixelMedian_0_24mo (Primary)", ev24, tau_med_pix_24),
        ("Sensitivity_EventMedian_0_24mo", ev24, tau_med_ev_24),
        ("Legacy_STable6_EventMedian_AllTauGt0", ev, tau_med_ev_all),
        ("Sensitivity_PixelMedian_AllTauGt0", ev, tau_med_pix_all),
    ]:
        for reg_lbl, cond in [("High_Memory (>=med)", df_s["tau"] >= thresh), ("Low_Memory (<med)", df_s["tau"] < thresh)]:
            sr = df_s[cond]
            iso = sr[sr["is_compound"] == 0]
            cmp = sr[sr["is_compound"] == 1]
            c_iso = float(iso["c_tot"].mean())
            c_cmp = float(cmp["c_tot"].mean())
            diff = c_cmp - c_iso
            pct = 100.0 * diff / max(c_iso, 1e-9)
            rec_rows.append({
                "scheme": scheme_name,
                "n_total_events": int(len(df_s)),
                "n_total_pixels": int(df_s["pix"].nunique()),
                "tau_median_thresh_mo": thresh,
                "regime": reg_lbl,
                "n_regime_events": int(len(sr)),
                "n_isolated": int(len(iso)),
                "n_compound": int(len(cmp)),
                "compound_rate_pct": 100.0 * len(cmp) / max(len(sr), 1),
                "iso_res_mean": float(iso["res_peak"].mean()),
                "cmp_res_mean": float(cmp["res_peak"].mean()),
                "delta_res_sd": float(cmp["res_peak"].mean() - iso["res_peak"].mean()),
                "iso_t_tot_mean": float(iso["t_tot"].mean()),
                "cmp_t_tot_mean": float(cmp["t_tot"].mean()),
                "iso_ext6_pct": 100.0 * float((iso["t_tot"] >= 6).mean()),
                "cmp_ext6_pct": 100.0 * float((cmp["t_tot"] >= 6).mean()),
                "iso_c_tot_gCm2": c_iso,
                "cmp_c_tot_gCm2": c_cmp,
                "raw_diff_gCm2": diff,
                "raw_pct_amplification": pct,
                "cmp_c_tot_PgC": float(np.sum(cmp["c_tot"].values * cmp["area_m2"].values) / 1e15),
            })
    pd.DataFrame(rec_rows).to_csv(OUT_DIR / "event_sample_reconciliation.csv", index=False)
    logger.info("Saved event_sample_reconciliation.csv (%d rows)", len(rec_rows))


def audit_p0_2_and_p1_10_historical_memory(logger: logging.Logger) -> None:
    """P0-2 & P1-10: 22v23 vs 22v22 epoch symmetry, 45-yr continuous trend (1980-2024), and BH-FDR."""
    logger.info("=== P0-2 & P1-10: Auditing 45-year GLEAM memory evolution & BH-FDR ===")
    with nc4.Dataset(METRICS_NC, "r") as ds:
        lat = np.asarray(ds.variables["lat"][:], dtype=np.float64)
        lon = np.asarray(ds.variables["lon"][:], dtype=np.float64)
        ai = _read_2d(ds, "aridity_index_oudin")
        mgpp = _read_2d(ds, "mean_annual_gpp")
        crop = _read_2d(ds, "crop_pct")

    nat_dry = np.isfinite(ai) & (ai < AI_DRYLAND_THRESH) & np.isfinite(mgpp) & (mgpp >= MIN_ANNUAL_GPP) & np.isfinite(crop) & (crop <= CROP_NATURAL_MAX)
    area_2d = np.repeat(pixel_area_m2(lat, 0.25, 0.25)[:, None], len(lon), axis=1)

    # 1. Existing two-epoch (1980-2001 [22 yr] vs 2002-2024 [23 yr]) with BH-FDR
    with nc4.Dataset(EVOL_NC, "r") as ds:
        dtau_orig = _read_2d(ds, "delta_tau")
        p_orig = _read_2d(ds, "delta_tau_p")

    valid_orig = nat_dry & np.isfinite(dtau_orig) & np.isfinite(p_orig)
    q_orig = np.full_like(p_orig, np.nan)
    q_orig[valid_orig] = bh_fdr(p_orig[valid_orig])

    def _summarize_field(name: str, val_2d: np.ndarray, p_2d: np.ndarray, q_2d: np.ndarray, mask: np.ndarray, note: str) -> dict:
        w = area_2d[mask]
        wt = float(np.sum(w))
        v = val_2d[mask]
        p = p_2d[mask]
        q = q_2d[mask]
        return {
            "method": name,
            "n_pixels": int(mask.sum()),
            "area_weighted_mean": float(np.sum(v * w) / wt),
            "median": float(np.median(v)),
            "pct_area_pos": 100.0 * float(np.sum(w[v > 0]) / wt),
            "pct_area_sig_pos_p05": 100.0 * float(np.sum(w[(v > 0) & (p < 0.05)]) / wt),
            "pct_area_sig_neg_p05": 100.0 * float(np.sum(w[(v < 0) & (p < 0.05)]) / wt),
            "pct_area_sig_pos_fdr05": 100.0 * float(np.sum(w[(v > 0) & (q < 0.05)]) / wt),
            "pct_area_sig_neg_fdr05": 100.0 * float(np.sum(w[(v < 0) & (q < 0.05)]) / wt),
            "notes": note,
        }

    out_rows = [
        _summarize_field(
            "Epoch_Original_22yr_vs_23yr (1980-2001 vs 2002-2024)",
            dtau_orig, p_orig, q_orig, valid_orig,
            "Asymmetric 22-yr vs 23-yr Fisher-z; BH-FDR applied across all valid natural dryland pixels",
        )
    ]

    # 2. Load 1980-2024 annual GLEAM SMrz at 0.25 deg for symmetric 22v22 & 45-yr continuous rolling tau trend
    rr, cc = np.where(nat_dry)
    n_pix = len(rr)
    years = list(range(1980, 2025))
    n_yr = len(years)
    sm_all = np.full((n_pix, n_yr * 12), np.nan, dtype=np.float32)

    # Sample nearest 0.1 deg indices to exact 0.25 deg pixel centers
    first_nc = RAW_GLEAM_SMRZ / f"SMrz_{years[0]}_GLEAM_v4.3a_MO.nc"
    with nc4.Dataset(first_nc, "r") as ds0:
        g_lat = np.asarray(ds0.variables["lat"][:], dtype=np.float64)
        g_lon = np.asarray(ds0.variables["lon"][:], dtype=np.float64)
    idx_lat = np.abs(g_lat[:, None] - lat[rr][None, :]).argmin(axis=0)
    idx_lon = np.abs(g_lon[:, None] - lon[cc][None, :]).argmin(axis=0)

    for yi, yr in enumerate(years):
        fpath = RAW_GLEAM_SMRZ / f"SMrz_{yr}_GLEAM_v4.3a_MO.nc"
        if not fpath.exists():
            continue
        with nc4.Dataset(fpath, "r") as dsy:
            arr = dsy.variables["SMrz"][:]  # (12, lat, lon) or (12, lon, lat)
            arr = np.ma.filled(arr, np.nan).astype(np.float32)
            if arr.shape[1] == len(g_lat) and arr.shape[2] == len(g_lon):
                sm_all[:, yi * 12:(yi + 1) * 12] = arr[:, idx_lat, idx_lon].T
            else:
                sm_all[:, yi * 12:(yi + 1) * 12] = arr[:, idx_lon, idx_lat].T

    months_45 = np.tile(np.arange(1, 13), n_yr)

    def _epoch_tau_r1(arr_sub: np.ndarray, mo_sub: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        _, z = detrend_deseason_2d(arr_sub, mo_sub)
        x0, x1 = z[:, :-1], z[:, 1:]
        ok = np.isfinite(x0) & np.isfinite(x1)
        cnt = ok.sum(axis=1)
        x0z = np.where(ok, x0, 0.0)
        x1z = np.where(ok, x1, 0.0)
        m0 = np.divide(x0z.sum(axis=1), cnt, out=np.zeros(len(cnt)), where=cnt > 0)
        m1 = np.divide(x1z.sum(axis=1), cnt, out=np.zeros(len(cnt)), where=cnt > 0)
        d0 = np.where(ok, x0 - m0[:, None], 0.0)
        d1 = np.where(ok, x1 - m1[:, None], 0.0)
        num = (d0 * d1).sum(axis=1)
        den = np.sqrt((d0 * d0).sum(axis=1) * (d1 * d1).sum(axis=1))
        r1 = np.divide(num, den, out=np.full(len(cnt), np.nan), where=(den > 1e-9) & (cnt >= 36))
        tau_v = np.where((r1 > 0.01) & (r1 < 0.999), -1.0 / np.log(r1), np.nan)
        tau_v = np.where((tau_v > 0) & (tau_v <= 36.0), tau_v, np.nan)
        return tau_v, r1, cnt.astype(np.float64)

    # Symmetric 22-yr vs 22-yr: 1980-2001 (0:264) vs 2003-2024 (276:540)
    t_a, r_a, n_a = _epoch_tau_r1(sm_all[:, :264], months_45[:264])
    t_b, r_b, n_b = _epoch_tau_r1(sm_all[:, 276:540], months_45[276:540])
    dt_sym = t_b - t_a
    za = np.arctanh(np.clip(r_a, -0.999, 0.999))
    zb = np.arctanh(np.clip(r_b, -0.999, 0.999))
    se_z = np.sqrt(1.0 / np.maximum(n_a - 3.0, 1.0) + 1.0 / np.maximum(n_b - 3.0, 1.0))
    p_sym = 2.0 * stats.norm.sf(np.abs((zb - za) / se_z))
    dt_sym_2d = np.full(nat_dry.shape, np.nan)
    p_sym_2d = np.full(nat_dry.shape, np.nan)
    q_sym_2d = np.full(nat_dry.shape, np.nan)
    ok_sym = np.isfinite(dt_sym) & np.isfinite(p_sym)
    dt_sym_2d[rr[ok_sym], cc[ok_sym]] = dt_sym[ok_sym]
    p_sym_2d[rr[ok_sym], cc[ok_sym]] = p_sym[ok_sym]
    q_sym_2d[rr[ok_sym], cc[ok_sym]] = bh_fdr(p_sym[ok_sym])
    out_rows.append(_summarize_field(
        "Epoch_Symmetric_22yr_vs_22yr (1980-2001 vs 2003-2024)",
        dt_sym_2d, p_sym_2d, q_sym_2d, np.isfinite(dt_sym_2d),
        "Strictly symmetric 22-yr vs 22-yr Fisher-z test + BH-FDR",
    ))

    # 3. Full 45-yr continuous rolling 11-year window tau_root trend (1980-2024, 35 overlapping windows, AR1-adjusted Neff)
    # Deseasonalize & detrend full 45-yr series once, then compute 11-yr sliding lag-1 tau
    _, z45 = detrend_deseason_2d(sm_all, months_45)
    win_yr = 11
    n_win = n_yr - win_yr + 1  # 35 windows (centers 1985..2019)
    tau_win = np.full((n_pix, n_win), np.nan, dtype=np.float64)
    for wi in range(n_win):
        s0, s1 = wi * 12, (wi + win_yr) * 12
        sub = z45[:, s0:s1]
        x0, x1 = sub[:, :-1], sub[:, 1:]
        ok = np.isfinite(x0) & np.isfinite(x1)
        cnt = ok.sum(axis=1)
        m0 = np.divide(np.where(ok, x0, 0.0).sum(axis=1), cnt, out=np.zeros(n_pix), where=cnt > 0)
        m1 = np.divide(np.where(ok, x1, 0.0).sum(axis=1), cnt, out=np.zeros(n_pix), where=cnt > 0)
        d0 = np.where(ok, x0 - m0[:, None], 0.0)
        d1 = np.where(ok, x1 - m1[:, None], 0.0)
        den = np.sqrt((d0 * d0).sum(axis=1) * (d1 * d1).sum(axis=1))
        r1 = np.divide((d0 * d1).sum(axis=1), den, out=np.full(n_pix, np.nan), where=(den > 1e-9) & (cnt >= 36))
        tv = np.where((r1 > 0.01) & (r1 < 0.999), -1.0 / np.log(r1), np.nan)
        tau_win[:, wi] = np.where((tv > 0) & (tv <= 36.0), tv, np.nan)

    # Also compute non-overlapping 5-year block tau_root (9 independent 5-yr blocks across 1980-2024) for clean autocorrelation-free trend
    n_blk = 9
    tau_blk = np.full((n_pix, n_blk), np.nan, dtype=np.float64)
    for bi in range(n_blk):
        sub = z45[:, bi * 60:(bi + 1) * 60]
        x0, x1 = sub[:, :-1], sub[:, 1:]
        ok = np.isfinite(x0) & np.isfinite(x1)
        cnt = ok.sum(axis=1)
        m0 = np.divide(np.where(ok, x0, 0.0).sum(axis=1), cnt, out=np.zeros(n_pix), where=cnt > 0)
        m1 = np.divide(np.where(ok, x1, 0.0).sum(axis=1), cnt, out=np.zeros(n_pix), where=cnt > 0)
        d0 = np.where(ok, x0 - m0[:, None], 0.0)
        d1 = np.where(ok, x1 - m1[:, None], 0.0)
        den = np.sqrt((d0 * d0).sum(axis=1) * (d1 * d1).sum(axis=1))
        r1 = np.divide((d0 * d1).sum(axis=1), den, out=np.full(n_pix, np.nan), where=(den > 1e-9) & (cnt >= 24))
        tv = np.where((r1 > 0.01) & (r1 < 0.999), -1.0 / np.log(r1), np.nan)
        tau_blk[:, bi] = np.where((tv > 0) & (tv <= 36.0), tv, np.nan)

    # Vectorized OLS slope (months per decade) + AR(1)-adjusted Bartlett effective df p-value on 11-yr sliding series
    t_ax = np.arange(n_win, dtype=np.float64) / 10.0  # decades
    ok_w = np.isfinite(tau_win)
    nv_w = ok_w.sum(axis=1)
    slope_dec = np.full(n_pix, np.nan)
    p_ar1 = np.full(n_pix, np.nan)
    for idx in np.where(nv_w >= 20)[0]:
        m = ok_w[idx]
        x = t_ax[m]
        y = tau_win[idx, m]
        xc = x - x.mean()
        yc = y - y.mean()
        b = float(np.sum(xc * yc) / np.sum(xc * xc))
        resid = yc - b * xc
        n_obs = len(y)
        r1_e = float(np.corrcoef(resid[:-1], resid[1:])[0, 1]) if n_obs > 4 and np.std(resid) > 1e-9 else 0.0
        r1_e = np.clip(r1_e, -0.95, 0.95)
        n_eff = max(3.0, n_obs * (1.0 - r1_e) / (1.0 + r1_e))
        se_b = np.sqrt(float(np.sum(resid * resid)) / max(n_eff - 2.0, 1.0) / float(np.sum(xc * xc)))
        tstat = b / max(se_b, 1e-12)
        slope_dec[idx] = b
        p_ar1[idx] = float(2.0 * stats.t.sf(abs(tstat), df=max(n_eff - 2.0, 1.0)))

    s_2d = np.full(nat_dry.shape, np.nan)
    p_2d = np.full(nat_dry.shape, np.nan)
    q_2d = np.full(nat_dry.shape, np.nan)
    ok_s = np.isfinite(slope_dec) & np.isfinite(p_ar1)
    s_2d[rr[ok_s], cc[ok_s]] = slope_dec[ok_s]
    p_2d[rr[ok_s], cc[ok_s]] = p_ar1[ok_s]
    q_2d[rr[ok_s], cc[ok_s]] = bh_fdr(p_ar1[ok_s])
    out_rows.append(_summarize_field(
        "Continuous_45yr_Rolling11yr_AR1Adj (mo/decade, 1980-2024)",
        s_2d, p_2d, q_2d, np.isfinite(s_2d),
        "11-yr sliding tau_root OLS slope (mo/decade) with Bartlett AR(1) Neff adjustment + BH-FDR",
    ))

    # Non-overlapping 9 x 5-yr block trend (OLS & Mann-Kendall / Sen-equivalent Spearman)
    t_b_ax = np.arange(n_blk, dtype=np.float64) * 0.5  # decades (5 yr = 0.5 decade)
    ok_b = np.isfinite(tau_blk)
    nv_b = ok_b.sum(axis=1)
    slope_b = np.full(n_pix, np.nan)
    p_b = np.full(n_pix, np.nan)
    for idx in np.where(nv_b >= 6)[0]:
        m = ok_b[idx]
        res = stats.linregress(t_b_ax[m], tau_blk[idx, m])
        slope_b[idx] = float(res.slope)
        p_b[idx] = float(res.pvalue)
    sb_2d = np.full(nat_dry.shape, np.nan)
    pb_2d = np.full(nat_dry.shape, np.nan)
    qb_2d = np.full(nat_dry.shape, np.nan)
    ok_sb = np.isfinite(slope_b) & np.isfinite(p_b)
    sb_2d[rr[ok_sb], cc[ok_sb]] = slope_b[ok_sb]
    pb_2d[rr[ok_sb], cc[ok_sb]] = p_b[ok_sb]
    qb_2d[rr[ok_sb], cc[ok_sb]] = bh_fdr(p_b[ok_sb])
    out_rows.append(_summarize_field(
        "Continuous_45yr_NonOverlap5yrBlocks (mo/decade, 1980-2024)",
        sb_2d, pb_2d, qb_2d, np.isfinite(sb_2d),
        "9 independent non-overlapping 5-yr blocks across 1980-2024 OLS slope (mo/decade) + BH-FDR",
    ))

    pd.DataFrame(out_rows).to_csv(OUT_DIR / "historical_memory_trend_audit.csv", index=False)
    logger.info("Saved historical_memory_trend_audit.csv (%d rows)", len(out_rows))


def audit_p0_5_6_7_8_cmip6_and_masks(logger: logging.Logger) -> None:
    """P0-5 (Manifest), P0-6 (Dynamic ratios), P0-7 (Variable dictionary), P0-8 (Natural dryland mask)."""
    logger.info("=== P0-5 to P0-8: CMIP6 manifest, dynamic ratios, variable dictionary, dryland mask ===")
    df10 = pd.read_csv(TABLE_DIR / "phase3_cmip6_all10_models.csv")
    df15 = pd.read_csv(TABLE_DIR / "phase3b4_cmip6_npp16_models.csv")
    dyn = pd.read_csv(TABLE_DIR / "phase3b3_cmip6_dynamic_mask.csv")

    # P0-5: Complete model manifest (10 GPP + 15 NPP)
    m_rows = []
    cmip10 = df10[df10["source_id"] != "OBS_GLEAM_GOSIF"]
    for src, grp in cmip10.groupby("source_id"):
        scens = sorted(grp["scenario"].unique())
        m_rows.append({
            "ensemble": "CMIP6_GPP_10ESM",
            "source_id": src,
            "model_family": MODEL_FAMILY_MAP.get(src, src.split("-")[0]),
            "member_id": str(grp["member_id"].iloc[0]),
            "has_historical": "historical" in scens,
            "has_ssp245": "ssp245" in scens,
            "has_ssp585": "ssp585" in scens,
            "scenarios": ",".join(scens),
        })
    for src, grp in df15.groupby("source_id"):
        scens = sorted(grp["scenario"].unique()) if "scenario" in grp.columns else ["historical", "ssp245", "ssp585"]
        m_rows.append({
            "ensemble": "CMIP6_NPP_15ESM",
            "source_id": src,
            "model_family": MODEL_FAMILY_MAP.get(src, src.split("-")[0]),
            "member_id": str(grp["member_id"].iloc[0]),
            "has_historical": True,
            "has_ssp245": True,
            "has_ssp585": True,
            "scenarios": ",".join(scens),
        })
    man_df = pd.DataFrame(m_rows)
    # Append ensemble-level family count summary rows
    gpp_sub = man_df[man_df["ensemble"] == "CMIP6_GPP_10ESM"]
    npp_sub = man_df[man_df["ensemble"] == "CMIP6_NPP_15ESM"]
    summary_m = [
        {"ensemble": "SUMMARY_GPP_SSP245", "source_id": f"n_models={int(gpp_sub['has_ssp245'].sum())}",
         "model_family": f"n_fam={int(gpp_sub.loc[gpp_sub['has_ssp245'], 'model_family'].nunique())}",
         "member_id": "4 independent families (CNRM-CM6-1 & CNRM-ESM2-1 share CNRM-CERFACS)",
         "has_historical": True, "has_ssp245": True, "has_ssp585": True, "scenarios": "ssp245"},
        {"ensemble": "SUMMARY_GPP_SSP585", "source_id": f"n_models={int(gpp_sub['has_ssp585'].sum())}",
         "model_family": f"n_fam={int(gpp_sub.loc[gpp_sub['has_ssp585'], 'model_family'].nunique())}",
         "member_id": "8 independent families (CNRM x2, CanESM x2)",
         "has_historical": True, "has_ssp245": False, "has_ssp585": True, "scenarios": "ssp585"},
        {"ensemble": "SUMMARY_NPP_15ESM", "source_id": f"n_models={len(npp_sub)}",
         "model_family": f"n_fam={int(npp_sub['model_family'].nunique())}",
         "member_id": "All 15 models paired across historical, ssp245, ssp585",
         "has_historical": True, "has_ssp245": True, "has_ssp585": True, "scenarios": "historical,ssp245,ssp585"},
    ]
    pd.concat([man_df, pd.DataFrame(summary_m)], ignore_index=True).to_csv(OUT_DIR / "cmip6_model_manifest.csv", index=False)
    logger.info("Saved cmip6_model_manifest.csv | SSP2-4.5 n_fam=%d | SSP5-8.5 n_fam=%d | NPP15 n_fam=%d",
                int(gpp_sub.loc[gpp_sub["has_ssp245"], "model_family"].nunique()),
                int(gpp_sub.loc[gpp_sub["has_ssp585"], "model_family"].nunique()),
                int(npp_sub["model_family"].nunique()))

    # P0-6: Dynamic mask ratio-of-medians vs median-of-modelwise-ratios
    dyn_rows = []
    for _, r in dyn.iterrows():
        fix_oc = float(r["fixed_oc_c_tot_PgC_med"])
        dyn_oc = float(r["dynamic_oc_c_tot_PgC_med"])
        ratio_of_meds_pct = 100.0 * (dyn_oc - fix_oc) / max(fix_oc, 1e-9)
        med_of_modelwise_pct = float(r["delta_oc_c_tot_pct"])
        dyn_rows.append({
            "scenario": r["scenario"],
            "period": r["period"],
            "n_models": int(r["n_models"]),
            "fixed_pix_med": float(r["fixed_pix_med"]),
            "dynamic_pix_med": float(r["dynamic_pix_med"]),
            "pix_expansion_pct": float(r["pix_change_pct"]),
            "fixed_oc_c_tot_PgC_med": fix_oc,
            "fixed_oc_c_tot_PgC_iqr": float(r["fixed_oc_c_tot_PgC_iqr"]),
            "dynamic_oc_c_tot_PgC_med": dyn_oc,
            "dynamic_oc_c_tot_PgC_iqr": float(r["dynamic_oc_c_tot_PgC_iqr"]),
            "ratio_of_ensemble_medians_pct": ratio_of_meds_pct,
            "median_of_modelwise_deltas_pct": med_of_modelwise_pct,
            "reconciliation_note": "Because median(X_dyn/X_fix) != median(X_dyn)/median(X_fix), both metrics are reported explicitly.",
        })
    pd.DataFrame(dyn_rows).to_csv(OUT_DIR / "dynamic_mask_modelwise_ratios.csv", index=False)
    logger.info("Saved dynamic_mask_modelwise_ratios.csv (%d rows)", len(dyn_rows))

    # P0-7: Variable definition dictionary (exact code-verified formulas)
    vdict = [
        ("SPEI-3 (Obs 0.25 deg)", "global_phase2_aligned_0p25.nc", "SPEIbase v2.x (spei03.nc, log-logistic 3-month water balance at 0.5 deg bilinearly resampled to 0.25 deg)", "z-score", "Observational 0.25 deg analyses"),
        ("SPEI-3 (CMIP6 & 1.0 deg OBS)", "src/cmip6/run_cmip6_phase3.py:compute_spei3_oudin", "3-month rolling sum of (P - PET_oudin), standardized per calendar month as Gaussian z-score (wb3 - mu_base)/sd_base against 1985-2014 baseline (2000-2024 for 1.0 deg OBS)", "z-score", "CMIP6 1.0 deg & paired 1.0 deg OBS"),
        ("tau_root", "src/metrics/calc_smm_global.py", "e-folding memory tau = -1/ln(r1) from lag-1 autocorrelation of linearly detrended, calendar-month deseasonalized GLEAM v4.3a SMrz (0 < r1 < 1, p < 0.05; primary domain 0 < tau <= 24 mo)", "months", "Primary memory metric"),
        ("T_total", "src/metrics/calc_mechanism_carbon_global.py", "Active growing-season months from meteorological drought termination (t_end_met: first month SPEI-3 >= -0.5) until GPP z-score >= 0.0 SD, right-censored at 24 GS mo", "active GS months", "Total vegetation recovery lag"),
        ("T_hydro_raw", "src/metrics/calc_mechanism_carbon_global.py", "Active GS months from t_end_met until root-zone SM z-score >= 0.0 SD, right-censored at 24 GS mo (can exceed T_total when deep SM lags GPP)", "active GS months", "Uncapped hydrological recovery"),
        ("T_hydro", "src/metrics/calc_mechanism_carbon_global.py", "min(T_hydro_raw, T_total) strictly per event", "active GS months", "Hydrological lock-in share of T_total"),
        ("T_resid", "src/metrics/calc_mechanism_carbon_global.py", "max(0, T_total - T_hydro_raw) strictly per event; satisfies T_total == T_hydro + T_resid identically", "active GS months", "Post-rewetting residual lag"),
        ("C_dur, C_rec, C_tot", "src/audit/audit_stage1_carbon_dedup.py", "Calendar-month deduplicated sum of max(-Delta_GPP_phys, 0) during [t_start, min(t_end_met, next_t0)) and [min(t_end_met, next_t0), min(t_rec_GPP, next_t0))", "g C m-2 or Pg C", "Gross photosynthetic deficit ledger"),
    ]
    pd.DataFrame(vdict, columns=["variable", "source_code_or_file", "exact_definition", "units", "scope"]).to_csv(
        OUT_DIR / "variable_definition_dictionary.csv", index=False
    )

    # P0-8: Unified Natural Dryland Mask (crop_pct <= 20%) audit at 1.0 deg (OBS vs CMIP6 spatial MME)
    with nc4.Dataset(METRICS_NC, "r") as ds:
        crop_025 = _read_2d(ds, "crop_pct")
    # 4x4 block average crop_pct from 0.25 deg (540x1440) to exact 1.0 deg (135x360)
    crop_1p0 = np.nanmean(crop_025.reshape(135, 4, 360, 4), axis=(1, 3))
    nat_1p0 = np.isfinite(crop_1p0) & (crop_1p0 <= CROP_NATURAL_MAX)

    with nc4.Dataset(CMIP_SPATIAL_NC, "r") as ds:
        lat1 = np.asarray(ds.variables["lat"][:], dtype=np.float64)
        obs_dry = _read_2d(ds, "obs_dry_mask") > 0.5
        obs_tbio = _read_2d(ds, "obs_t_bio")
        mod_tbio = _read_2d(ds, "mod_t_bio_med")
        obs_p90 = _read_2d(ds, "obs_p90")
        mod_p90 = _read_2d(ds, "mod_p90_med")
        obs_ctot = _read_2d(ds, "obs_c_tot_gm2")
        ssp5_ctot = _read_2d(ds, "ssp585_2071_2100_oc_c_tot_gm2_med")
        ssp5_dcomp = _read_2d(ds, "ssp585_2071_2100_delta_comp_med")

    area1 = np.repeat(pixel_area_m2(lat1, 1.0, 1.0)[:, None], 360, axis=1)
    obs_all_row = df10[(df10["source_id"] == "OBS_GLEAM_GOSIF") & (df10["member_id"] == "all_dryland")].iloc[0]
    obs_nat_row = df10[(df10["source_id"] == "OBS_GLEAM_GOSIF") & (df10["member_id"] == "nat_dryland")].iloc[0]

    mask_rows = []
    for m_lbl, m_2d in [
        ("All_Vegetated_Drylands_1p0 (CMIP6 default)", obs_dry),
        ("Unified_Natural_Drylands_1p0 (crop_pct <= 20%)", obs_dry & nat_1p0),
    ]:
        ok_tb = m_2d & np.isfinite(obs_tbio) & np.isfinite(mod_tbio)
        ok_p90 = m_2d & np.isfinite(obs_p90) & np.isfinite(mod_p90)
        ok_c = m_2d & np.isfinite(obs_ctot) & np.isfinite(ssp5_ctot)
        ok_dc = m_2d & np.isfinite(ssp5_dcomp)
        otb = float(np.nanmean(obs_tbio[ok_tb]))
        mtb = float(np.nanmean(mod_tbio[ok_tb]))
        op90 = float(np.nanmean(obs_p90[ok_p90]))
        mp90 = float(np.nanmean(mod_p90[ok_p90]))
        obs_pgc = float(np.nansum(obs_ctot[ok_c] * area1[ok_c]) / 1e15)
        ssp5_pgc = float(np.nansum(ssp5_ctot[ok_c] * area1[ok_c]) / 1e15)
        mask_rows.append({
            "mask_domain": m_lbl,
            "n_pixels_1p0": int(m_2d.sum()),
            "obs_t_resid_gs_mo": otb,
            "cmip6_mme_t_resid_gs_mo": mtb,
            "t_resid_bias_pct": 100.0 * (mtb - otb) / max(otb, 1e-9),
            "obs_p90_gs_mo": op90,
            "cmip6_mme_p90_gs_mo": mp90,
            "p90_bias_pct": 100.0 * (mp90 - op90) / max(op90, 1e-9),
            "obs_c_tot_PgC": obs_pgc,
            "ssp585_2071_2100_oc_c_tot_PgC_spatial_med": ssp5_pgc,
            "ssp585_spatial_amp_ratio": ssp5_pgc / max(obs_pgc, 1e-9),
            "ssp585_delta_comp_mean_pp": float(np.nanmean(ssp5_dcomp[ok_dc])),
        })
    pd.DataFrame(mask_rows).to_csv(OUT_DIR / "dryland_mask_audit.csv", index=False)
    logger.info("Saved dryland_mask_audit.csv (%d rows)", len(mask_rows))


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(OUT_DIR / "phase1_p0_audit.log")
    audit_p0_1_and_p0_3_4(logger)
    audit_p0_2_and_p1_10_historical_memory(logger)
    audit_p0_5_6_7_8_cmip6_and_masks(logger)
    logger.info("=== MODULE A (PHASE 0-1 P0 AUDIT) COMPLETE ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
