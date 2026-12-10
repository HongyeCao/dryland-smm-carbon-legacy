#!/usr/bin/env python3
"""
Module R4: Memory Ratchet (+8.8%) Event-Level Covariate Matching & Meteorological Severity Deconfounding.

Strict isolation:
  - Read-only on data/processed/.
  - Outputs strictly to outputs/audit_r1_r4/:
      * r4_memory_ratchet_deconfounded.csv
      * r4_memory_ratchet.log
"""

from __future__ import annotations

import logging
import resource
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import netCDF4 as nc4
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import cKDTree
import statsmodels.api as sm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ALIGNED_NC = PROJECT_ROOT / "data" / "processed" / "global_phase2_aligned_0p25.nc"
METRICS_NC = PROJECT_ROOT / "data" / "processed" / "global_phase2_metrics_0p25.nc"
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


def setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("r4_memory_ratchet")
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


def make_cluster_ids(lat: np.ndarray, lon: np.ndarray, deg: float = 5.0) -> np.ndarray:
    return np.floor((lat + 90.0) / deg).astype(np.int64) * 10000 + np.floor((lon + 180.0) / deg).astype(np.int64)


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


def fit_fe_cluster(df: pd.DataFrame, y_col: str, treat_col: str, cov_cols: List[str], fe_col: str = "cl5") -> Dict[str, float]:
    """Within-cluster Fixed-Effects OLS (exact Frisch-Waugh-Lovell demeaning by fe_col) with cluster SEs."""
    cols = [y_col, treat_col] + cov_cols + [fe_col]
    sub = df[cols].dropna().copy()
    # Add PFT dummies if 'pft' in cov_cols
    x_cols = [treat_col]
    for c in cov_cols:
        if c == "pft":
            for pv in (2, 3, 4):
                cname = f"pft_{pv}"
                sub[cname] = (sub["pft"] == pv).astype(np.float64)
                x_cols.append(cname)
        else:
            x_cols.append(c)

    # Demean y and X by fe_col (exact 5x5 deg spatial FE)
    g = sub.groupby(fe_col)
    y_dm = sub[y_col].values - g[y_col].transform("mean").values
    X_dm = np.column_stack([sub[c].values - g[c].transform("mean").values for c in x_cols])

    res = sm.OLS(y_dm, X_dm).fit(cov_type="cluster", cov_kwds={"groups": sub[fe_col].values})
    b = float(res.params[0])
    se = float(res.bse[0])
    p = float(res.pvalues[0])
    iso_mean = float(sub.loc[sub[treat_col] == 0, y_col].mean())
    cmp_mean = float(sub.loc[sub[treat_col] == 1, y_col].mean())
    return {
        "n_total": int(len(sub)),
        "n_compound": int((sub[treat_col] == 1).sum()),
        "n_isolated": int((sub[treat_col] == 0).sum()),
        "n_clusters": int(sub[fe_col].nunique()),
        "isolated_mean": iso_mean,
        "compound_mean_raw": cmp_mean,
        "effect_gCm2_or_unit": b,
        "se_cl5": se,
        "p_val": p,
        "effect_pct_vs_iso": 100.0 * b / max(abs(iso_mean), 1e-9),
        "max_post_smd": np.nan,
    }


def run_stratum_matching(df: pd.DataFrame, strata_cols: List[str], match_vars: List[str], caliper: float = 0.25) -> Tuple[pd.DataFrame, pd.DataFrame, float]:
    """1-to-1 nearest-neighbor matching (without replacement) within exact strata on standardized match_vars."""
    sub = df.dropna(subset=match_vars + strata_cols + ["c_tot", "c_dur", "c_rec", "res_peak"]).copy()
    # Global standardization of matching covariates
    z_cols = []
    for mv in match_vars:
        mu, sd = float(sub[mv].mean()), float(sub[mv].std())
        zc = f"_z_{mv}"
        sub[zc] = (sub[mv] - mu) / max(sd, 1e-9)
        z_cols.append(zc)

    matched_cmp_idx = []
    matched_iso_idx = []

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
        # Greedy order by closest match first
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
    # Post-matching max |SMD|
    smds = []
    for mv in match_vars:
        d = m_cmp[mv].mean() - m_iso[mv].mean()
        sp = np.sqrt(0.5 * (m_cmp[mv].var() + m_iso[mv].var()))
        smds.append(abs(d) / max(sp, 1e-9))
    max_smd = float(max(smds)) if smds else np.nan
    return m_cmp, m_iso, max_smd


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(OUT_DIR / "r4_memory_ratchet.log")
    logger.info("Starting Module R4: Memory Ratchet (+8.8%) Event-Level Deconfounding & Matching")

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

    # Load aligned monthly GPP, SPEI-3, GLEAM SMrz, t2m, d2m (for VPD anomaly)
    gpp_nt = np.empty((n_pix, n_t), dtype=np.float32)
    spei_nt = np.empty((n_pix, n_t), dtype=np.float32)
    sm_nt = np.empty((n_pix, n_t), dtype=np.float32)
    vpd_nt = np.empty((n_pix, n_t), dtype=np.float32)
    with nc4.Dataset(ALIGNED_NC, "r") as ds:
        v_gpp = ds.variables["gpp"]
        v_spei = ds.variables["spei3"]
        v_sm = ds.variables["gleam_smrz"]
        v_t2m = ds.variables["t2m"]
        v_d2m = ds.variables["d2m"]
        for t in range(n_t):
            idx = t + 2
            gpp_nt[:, t] = np.ma.filled(v_gpp[idx, :, :], np.nan).astype(np.float32)[rr, cc]
            spei_nt[:, t] = np.ma.filled(v_spei[idx, :, :], np.nan).astype(np.float32)[rr, cc]
            sm_nt[:, t] = np.ma.filled(v_sm[idx, :, :], np.nan).astype(np.float32)[rr, cc]
            t2 = np.ma.filled(v_t2m[idx, :, :], np.nan).astype(np.float32)[rr, cc] - 273.15
            d2 = np.ma.filled(v_d2m[idx, :, :], np.nan).astype(np.float32)[rr, cc] - 273.15
            es = 0.6108 * np.exp(17.27 * t2 / (t2 + 237.3))
            ea = 0.6108 * np.exp(17.27 * d2 / (d2 + 237.3))
            vpd_nt[:, t] = np.maximum(es - ea, 0.0)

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
    ai_zone_p = np.where(ai_p < 0.20, 1, np.where(ai_p < 0.50, 2, 3))
    cl5_p = make_cluster_ids(lat[rr], lon[cc], 5.0)
    tau_med = float(np.nanmedian(tau_p))
    logger.info("Natural drylands n=%d | tau_root median = %.3f mo", n_pix, tau_med)

    # Extract event-level table with exact Stage 1 calendar-month deduplication
    ev_rows = []
    for i in range(n_pix):
        sp = spei_nt[i]
        gz = gpp_z[i]
        gp = gpp_phys[i]
        sz = sm_z[i]
        vz = vpd_z[i]
        gs = gs_mo[i]

        # First pass: collect raw severe events for pixel i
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

                # Track GPP recovery
                gc_gpp = 0
                tt = me
                while tt < n_t and gc_gpp < MAX_GS_RECOVERY:
                    if gs[months_1d[tt] - 1]:
                        if np.isfinite(gz[tt]) and gz[tt] >= RECOVERY_THRESH:
                            break
                        gc_gpp += 1
                    tt += 1
                rec_gpp_end = tt

                # Track SM recovery
                gc_sm = 0
                tt_s = me
                while tt_s < n_t and gc_sm < MAX_GS_RECOVERY:
                    if gs[months_1d[tt_s] - 1]:
                        if np.isfinite(sz[tt_s]) and sz[tt_s] >= RECOVERY_THRESH:
                            break
                        gc_sm += 1
                    tt_s += 1
                rec_sm_end = tt_s

                raw_evs.append((t0, t1, me, rec_gpp_end, rec_sm_end, dur, pk_spei, res_pk, gc_gpp))
            else:
                t += 1

        # Second pass: Stage 1 deduplication (truncate windows at next event t0) & extract covariates
        n_ev = len(raw_evs)
        prev_rec_gpp = -1
        prev_rec_sm = -1
        prev_me = -1
        for k in range(n_ev):
            t0, t1, me, rec_gpp_end, rec_sm_end, dur, pk_spei, res_pk, gc_gpp = raw_evs[k]
            next_t0 = raw_evs[k + 1][0] if (k + 1 < n_ev) else n_t

            dur_end = min(me, next_t0)
            rec_end = min(rec_gpp_end, next_t0)

            d_seg = gp[t0:dur_end]
            r_seg = gp[dur_end:rec_end] if rec_end > dur_end else np.empty(0, dtype=np.float32)
            c_dur = float(np.nansum(np.maximum(-d_seg, 0.0)))
            c_rec = float(np.nansum(np.maximum(-r_seg, 0.0)))
            c_tot = c_dur + c_rec

            is_sm_unrec = 1 if (k > 0 and t0 <= prev_rec_sm) else 0
            is_gpp_unrec = 1 if (k > 0 and t0 <= prev_rec_gpp) else 0
            is_comp_unrec = 1 if (is_sm_unrec or is_gpp_unrec) else 0
            # Mutually exclusive 3-way compound state: 0=Isolated, 1=SM_only, 2=GPP_only, 3=Dual_lock
            if is_sm_unrec and is_gpp_unrec:
                comp_state = 3
            elif is_sm_unrec:
                comp_state = 1
            elif is_gpp_unrec:
                comp_state = 2
            else:
                comp_state = 0
            gap_mo = float(t0 - prev_me) if k > 0 else np.nan
            is_comp_12m = 1 if (k > 0 and (is_comp_unrec == 1 or gap_mo <= 12.0)) else 0

            sm_pre = float(sz[t0 - 1]) if t0 > 0 and np.isfinite(sz[t0 - 1]) else np.nan
            gpp_pre_z = float(gz[t0 - 1]) if t0 > 0 and np.isfinite(gz[t0 - 1]) else np.nan
            gpp_pre_phys = float(gp[t0 - 1]) if t0 > 0 and np.isfinite(gp[t0 - 1]) else np.nan
            vpd_seg = vz[t0:t1 + 1]
            vpd_anom = float(np.nanmean(vpd_seg)) if np.isfinite(vpd_seg).any() else np.nan

            # Legacy baseline carry-over vs new incremental deficit decomposition:
            # Pre-existing monthly deficit rate = max(-gpp_pre_phys, 0).
            # In each month of the event window, the portion <= pre_rate is pre-existing carry-over;
            # the excess above pre_rate is new drought-induced incremental deficit.
            pre_rate = max(-gpp_pre_phys, 0.0) if np.isfinite(gpp_pre_phys) else 0.0
            full_seg = gp[t0:rec_end]
            pos_def = np.where(np.isfinite(full_seg), np.maximum(-full_seg, 0.0), 0.0)
            c_legacy_base = float(np.sum(np.minimum(pos_def, pre_rate)))
            c_new_incr = c_tot - c_legacy_base

            ev_rows.append((
                i, int(cl5_p[i]), float(tau_p[i]), int(pft_p[i]), int(ai_zone_p[i]),
                is_comp_unrec, is_comp_12m, comp_state, gap_mo, sm_pre, gpp_pre_z, gpp_pre_phys,
                float(dur), pk_spei, vpd_anom, res_pk, float(gc_gpp),
                c_dur, c_rec, c_tot, c_legacy_base, c_new_incr,
            ))
            prev_rec_gpp = max(prev_rec_gpp, rec_gpp_end)
            prev_rec_sm = max(prev_rec_sm, rec_sm_end)
            prev_me = me

    df = pd.DataFrame(ev_rows, columns=[
        "pix", "cl5", "tau", "pft", "ai_zone",
        "is_compound", "is_comp_12m", "comp_state", "gap_mo", "sm_pre", "gpp_pre_z", "gpp_pre_phys",
        "dur", "peak_spei", "vpd_anom", "res_peak", "t_tot",
        "c_dur", "c_rec", "c_tot", "c_legacy_base", "c_new_incr",
    ])
    df["high_mem"] = (df["tau"] >= tau_med).astype(np.int8)
    logger.info("Built deduplicated event table: n = %d events (High-mem=%d, Low-mem=%d)",
                len(df), int((df["high_mem"] == 1).sum()), int((df["high_mem"] == 0).sum()))

    out_rows = []
    for reg_lbl, reg_val in [("High_Memory (>=med)", 1), ("Low_Memory (<med)", 0)]:
        sub_r = df[df["high_mem"] == reg_val]

        # Raw unadjusted comparison
        iso_r = sub_r[sub_r["is_compound"] == 0]
        cmp_r = sub_r[sub_r["is_compound"] == 1]
        for ycol in ("c_tot", "c_dur", "c_rec", "res_peak"):
            im, cm = float(iso_r[ycol].mean()), float(cmp_r[ycol].mean())
            diff = cm - im
            tstat, pv = stats.ttest_ind(cmp_r[ycol].dropna(), iso_r[ycol].dropna(), equal_var=False)
            out_rows.append({
                "test": "0_Raw_Unadjusted", "regime": reg_lbl, "compound_def": "Unrecovered",
                "target": ycol, "n_total": len(sub_r), "n_compound": len(cmp_r), "n_isolated": len(iso_r),
                "n_clusters": int(sub_r["cl5"].nunique()),
                "isolated_mean": im, "compound_mean_raw": cm,
                "effect_gCm2_or_unit": diff, "se_cl5": np.nan, "p_val": float(pv),
                "effect_pct_vs_iso": 100.0 * diff / max(abs(im), 1e-9), "max_post_smd": np.nan,
            })

        # Test 1: Multivariate Spatial-FE Regression (5x5 deg FE + cluster SE)
        covs_fe = ["peak_spei", "dur", "vpd_anom", "tau", "pft"]
        for cdef, tcol in [("Unrecovered", "is_compound"), ("Unrec_or_12mo", "is_comp_12m")]:
            for ycol in ("c_tot", "c_dur", "c_rec", "res_peak"):
                r_fe = fit_fe_cluster(sub_r, ycol, tcol, covs_fe, fe_col="cl5")
                out_rows.append({
                    "test": "1_SpatialFE_MetDeconfounded", "regime": reg_lbl, "compound_def": cdef,
                    "target": ycol, **r_fe,
                })

        # Test 2A: Exact PFT x AI_Zone 1-to-1 Nearest-Neighbor Matching (caliper <= 0.25 SD)
        m_cmp, m_iso, max_smd = run_stratum_matching(sub_r, ["pft", "ai_zone"], ["peak_spei", "dur", "vpd_anom"], caliper=0.25)
        for ycol in ("c_tot", "c_dur", "c_rec", "res_peak"):
            diff_v = m_cmp[ycol].values - m_iso[ycol].values
            tstat, pv = stats.ttest_rel(m_cmp[ycol].values, m_iso[ycol].values)
            im, cm = float(m_iso[ycol].mean()), float(m_cmp[ycol].mean())
            out_rows.append({
                "test": "2A_Matching_PFTxAI_Cal025", "regime": reg_lbl, "compound_def": "Unrecovered",
                "target": ycol, "n_total": 2 * len(m_cmp), "n_compound": len(m_cmp), "n_isolated": len(m_iso),
                "n_clusters": int(m_cmp["cl5"].nunique()),
                "isolated_mean": im, "compound_mean_raw": cm,
                "effect_gCm2_or_unit": float(np.mean(diff_v)), "se_cl5": float(np.std(diff_v, ddof=1) / np.sqrt(len(diff_v))),
                "p_val": float(pv), "effect_pct_vs_iso": 100.0 * float(np.mean(diff_v)) / max(abs(im), 1e-9),
                "max_post_smd": max_smd,
            })

        # Test 2B: Strict Within-Same-Pixel 1-to-1 Matching (caliper <= 0.25 SD)
        mp_cmp, mp_iso, max_smd_p = run_stratum_matching(sub_r, ["pix"], ["peak_spei", "dur", "vpd_anom"], caliper=0.25)
        for ycol in ("c_tot", "c_dur", "c_rec", "res_peak"):
            diff_v = mp_cmp[ycol].values - mp_iso[ycol].values
            tstat, pv = stats.ttest_rel(mp_cmp[ycol].values, mp_iso[ycol].values)
            im, cm = float(mp_iso[ycol].mean()), float(mp_cmp[ycol].mean())
            out_rows.append({
                "test": "2B_Matching_SamePixel_Cal025", "regime": reg_lbl, "compound_def": "Unrecovered",
                "target": ycol, "n_total": 2 * len(mp_cmp), "n_compound": len(mp_cmp), "n_isolated": len(mp_iso),
                "n_clusters": int(mp_cmp["cl5"].nunique()),
                "isolated_mean": im, "compound_mean_raw": cm,
                "effect_gCm2_or_unit": float(np.mean(diff_v)), "se_cl5": float(np.std(diff_v, ddof=1) / np.sqrt(len(diff_v))),
                "p_val": float(pv), "effect_pct_vs_iso": 100.0 * float(np.mean(diff_v)) / max(abs(im), 1e-9),
                "max_post_smd": max_smd_p,
            })

        # Test 3: Legacy Baseline Carry-Over vs New Incremental Deficit Decomposition
        for grp_lbl, gdf in [("Compound_All", cmp_r), ("Compound_GPPpre_Neg", cmp_r[cmp_r["gpp_pre_phys"] < 0]), ("Compound_GPPpre_Pos_SMOnly", cmp_r[cmp_r["gpp_pre_phys"] >= 0]), ("Isolated_All", iso_r)]:
            tot_m = float(gdf["c_tot"].mean())
            leg_m = float(gdf["c_legacy_base"].mean())
            new_m = float(gdf["c_new_incr"].mean())
            out_rows.append({
                "test": "3_Legacy_vs_NewIncr_Decomp", "regime": reg_lbl, "compound_def": grp_lbl,
                "target": "c_legacy_base_share_of_ctot", "n_total": len(gdf), "n_compound": len(gdf), "n_isolated": 0,
                "n_clusters": int(gdf["cl5"].nunique()),
                "isolated_mean": new_m, "compound_mean_raw": tot_m,
                "effect_gCm2_or_unit": leg_m, "se_cl5": np.nan, "p_val": np.nan,
                "effect_pct_vs_iso": 100.0 * leg_m / max(tot_m, 1e-9), "max_post_smd": np.nan,
            })

        # Test 5: 3-Way Mutually Exclusive Compound State Split (vs. Isolated)
        n_cmp_tot = max(int((sub_r["is_compound"] == 1).sum()), 1)
        for st_code, st_lbl in [(1, "SM_Only_Unrecovered"), (2, "GPP_Only_Unrecovered"), (3, "Dual_Lock_SM_and_GPP")]:
            sub_st = sub_r[sub_r["comp_state"].isin([0, st_code])].copy()
            sub_st["treat_st"] = (sub_st["comp_state"] == st_code).astype(np.int8)
            r_st = fit_fe_cluster(sub_st, "c_tot", "treat_st", covs_fe, fe_col="cl5")
            r_st["max_post_smd"] = 100.0 * r_st["n_compound"] / n_cmp_tot  # store share of compound events (%)
            out_rows.append({
                "test": "5_ThreeWay_Compound_State", "regime": reg_lbl, "compound_def": st_lbl,
                "target": "c_tot", **r_st,
            })

    # Test 4A: Continuous Interaction Model across ALL Natural Drylands (Physical C_tot & log(C_tot+1))
    df["log_ctot"] = np.log(np.maximum(df["c_tot"].values, 0.0) + 1.0)
    df["comp_x_tau"] = df["is_compound"].values * df["tau"].values
    covs_int = ["is_compound", "tau", "peak_spei", "dur", "vpd_anom", "pft"]
    for y_lbl, y_col in [("c_tot_phys", "c_tot"), ("log_ctot", "log_ctot")]:
        r_int = fit_fe_cluster(df, y_col, "comp_x_tau", covs_int, fe_col="cl5")
        out_rows.append({
            "test": "4A_Continuous_Interaction_b3", "regime": "All_NatDry", "compound_def": "Compound_x_TauRoot",
            "target": y_lbl, **r_int,
        })

    # Test 4B: Spatial-Block Bootstrap (B=1,000, 5x5 deg clusters) for High vs. Low Memory Difference
    logger.info("Running B=1,000 spatial-block bootstrap for High vs. Low Memory difference ...")
    sub_b = df[["c_tot", "is_compound", "high_mem", "peak_spei", "dur", "vpd_anom", "tau", "pft", "cl5"]].dropna().copy()
    for pv in (2, 3, 4):
        sub_b[f"pft_{pv}"] = (sub_b["pft"] == pv).astype(np.float64)
    # Pre-group by 5x5 deg cluster for fast vectorized block resampling
    g = sub_b.groupby("cl5")
    sub_b["y_dm"] = sub_b["c_tot"].values - g["c_tot"].transform("mean").values
    x_names = ["is_compound", "peak_spei", "dur", "vpd_anom", "tau", "pft_2", "pft_3", "pft_4"]
    for xn in x_names:
        sub_b[f"dm_{xn}"] = sub_b[xn].values - g[xn].transform("mean").values
    dm_cols = [f"dm_{xn}" for xn in x_names]

    # Pre-aggregate sufficient statistics (X'X, X'y, iso sum/cnt) per cluster for High and Low memory
    cl_ids = sub_b["cl5"].unique()
    n_cl = len(cl_ids)
    k_dim = len(dm_cols)
    cl_stats = []
    for cid, grp in sub_b.groupby("cl5", sort=False):
        rec = {}
        for hm in (0, 1):
            gh = grp[grp["high_mem"] == hm]
            if len(gh) > 0:
                X = gh[dm_cols].values
                y = gh["y_dm"].values
                iso_y = gh.loc[gh["is_compound"] == 0, "c_tot"].values
                rec[hm] = (X.T @ X, X.T @ y, float(np.sum(iso_y)), len(iso_y))
            else:
                rec[hm] = (np.zeros((k_dim, k_dim)), np.zeros(k_dim), 0.0, 0)
        cl_stats.append(rec)

    rng = np.random.default_rng(2026)
    B = 1000
    diff_abs_b = np.empty(B, dtype=np.float64)
    diff_pct_b = np.empty(B, dtype=np.float64)
    hi_abs_b = np.empty(B, dtype=np.float64)
    lo_abs_b = np.empty(B, dtype=np.float64)
    for b_i in range(B):
        draw = rng.integers(0, n_cl, size=n_cl)
        res_hm = {}
        for hm in (0, 1):
            xtx = np.zeros((k_dim, k_dim))
            xty = np.zeros(k_dim)
            isum, icnt = 0.0, 0
            for idx_c in draw:
                a, b_v, s0, n0 = cl_stats[idx_c][hm]
                xtx += a
                xty += b_v
                isum += s0
                icnt += n0
            coef = np.linalg.lstsq(xtx, xty, rcond=None)[0][0]
            imean = isum / max(icnt, 1)
            res_hm[hm] = (float(coef), 100.0 * float(coef) / max(imean, 1e-6))
        hi_abs_b[b_i] = res_hm[1][0]
        lo_abs_b[b_i] = res_hm[0][0]
        diff_abs_b[b_i] = res_hm[1][0] - res_hm[0][0]
        diff_pct_b[b_i] = res_hm[1][1] - res_hm[0][1]

    for lbl_b, arr_b, unit_note in [
        ("Boot_Diff_HiMinusLo_Abs_gCm2", diff_abs_b, "gCm2"),
        ("Boot_Diff_HiMinusLo_Rel_pp", diff_pct_b, "pp"),
    ]:
        mu_b = float(np.mean(arr_b))
        se_b = float(np.std(arr_b, ddof=1))
        lo95, hi95 = np.percentile(arr_b, [2.5, 97.5])
        p_two = float(2.0 * min(np.mean(arr_b <= 0.0), np.mean(arr_b >= 0.0)))
        out_rows.append({
            "test": "4B_SpatialBlock_Boot1000", "regime": "High_vs_Low_Diff", "compound_def": lbl_b,
            "target": unit_note, "n_total": len(sub_b), "n_compound": B, "n_isolated": n_cl,
            "n_clusters": n_cl, "isolated_mean": float(lo95), "compound_mean_raw": float(hi95),
            "effect_gCm2_or_unit": mu_b, "se_cl5": se_b, "p_val": max(p_two, 1.0 / B),
            "effect_pct_vs_iso": mu_b, "max_post_smd": np.nan,
        })

    out_df = pd.DataFrame(out_rows)
    out_csv = OUT_DIR / "r4_memory_ratchet_deconfounded.csv"
    out_df.to_csv(out_csv, index=False)
    logger.info("Saved %s (%d rows) | Peak RSS = %.1f MB", out_csv, len(out_df), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0)

    for _, r in out_df[out_df["test"].str.startswith(("4", "5"))].iterrows():
        logger.info("  %-28s | %-18s | %-26s | eff=%+.4f (SE=%.4f, p=%.2e, pct/share=%.2f)",
                    r["test"], r["regime"], r["compound_def"], r["effect_gCm2_or_unit"],
                    r["se_cl5"] if pd.notna(r["se_cl5"]) else 0.0,
                    r["p_val"] if pd.notna(r["p_val"]) else 0.0,
                    r["max_post_smd"] if pd.notna(r["max_post_smd"]) else r["effect_pct_vs_iso"])

    for _, r in out_df[out_df["target"].isin(["c_tot", "c_legacy_base_share_of_ctot"])].iterrows():
        logger.info("  %-28s | %-20s | %-24s | iso=%.2f | cmp=%.2f | eff=%+.2f (%+.1f%%) | p=%.2e | SMD=%.3f",
                    r["test"], r["regime"], r["compound_def"], r["isolated_mean"], r["compound_mean_raw"],
                    r["effect_gCm2_or_unit"], r["effect_pct_vs_iso"], r["p_val"] if pd.notna(r["p_val"]) else 0.0,
                    r["max_post_smd"] if pd.notna(r["max_post_smd"]) else 0.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
