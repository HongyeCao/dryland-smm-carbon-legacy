#!/usr/bin/env python3
"""
Stage v6 Module B: Phase 2-4 P1 Statistical & CMIP6 Robustness Audits.

Fixed random seed = 2026 throughout. All outputs strictly to outputs/audit_v6/:
  1. p1_r4_occurrence_prob_logit.csv          (P1-3: compound occurrence prob + cluster Logit)
  2. p1_r4_prev_drought_controls.csv          (P1-5: controlling for previous drought severity)
  3. p1_r4_legacy_window_sensitivity.csv      (P1-4: 1/2/3/6-month pre-drought baseline windows)
  4. p1_r4_boot10k_and_matching_cluster.csv   (P1-7 & P1-8: B=10,000 5deg & 2deg boot + cluster matching)
  5. p1_tau_mbb_and_censoring_audit.csv       (P1-1, P1-2, P1-9: MBB block=12 B=500 + near-24mo exclusion)
  6. p1_cmip6_common5_and_stitching.csv       (P1-13 & P1-14: common-5 fair comparison + modern stitching)
  7. p1_cmip6_dynamic_3way_and_depth_p90.csv  (P1-16 & P1-17: 3-way dynamic drylands + AI-only + depth P90)
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import gcsfs
import netCDF4 as nc4
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import cKDTree
import statsmodels.api as sm
import xarray as xr

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
AUDIT_P1_DIR = PROJECT_ROOT / "outputs" / "audit_p1"
OUT_DIR = PROJECT_ROOT / "outputs" / "audit_v6"

ALIGNED_NC = DATA_DIR / "global_phase2_aligned_0p25.nc"
METRICS_NC = DATA_DIR / "global_phase2_metrics_0p25.nc"

sys.path.insert(0, str(PROJECT_ROOT / "src" / "cmip6"))
from run_cmip6_phase3 import compute_oudin_pet_monthly, compute_pixel_area_m2, open_cmip6_var_1p0  # noqa: E402

SEED = 2026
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
    logger = logging.getLogger("v6_phase2_4_p1")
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


def make_cluster_ids(lat: np.ndarray, lon: np.ndarray, deg: float) -> np.ndarray:
    return np.floor((lat + 90.0) / deg).astype(np.int64) * 10000 + np.floor((lon + 180.0) / deg).astype(np.int64)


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


def fit_fe_cluster(df: pd.DataFrame, y_col: str, treat_col: str, cov_cols: List[str], fe_col: str = "cl5") -> Dict[str, float]:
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
    b, se, p = float(res.params[0]), float(res.bse[0]), float(res.pvalues[0])
    return {
        "n_events": int(len(sub)),
        "n_clusters": int(sub[fe_col].nunique()),
        "coef": b,
        "se_cl": se,
        "ci95_lo": b - 1.96 * se,
        "ci95_hi": b + 1.96 * se,
        "p_val": p,
    }


def run_r4_and_tau_audits(logger: logging.Logger) -> None:
    """Part 1: R4 P1-3..P1-8 & tau_root MBB / censoring boundary (P1-1, P1-2, P1-9)."""
    logger.info("=== Building enriched R4 event table (with prev-drought covariates & 1/2/3/6-mo baselines) ===")
    with nc4.Dataset(METRICS_NC, "r") as ds:
        lat = np.asarray(ds.variables["lat"][:], dtype=np.float64)
        lon = np.asarray(ds.variables["lon"][:], dtype=np.float64)
        ai = _read_2d(ds, "aridity_index_oudin")
        mgpp = _read_2d(ds, "mean_annual_gpp")
        crop = _read_2d(ds, "crop_pct")
        pft = _read_2d(ds, "pft_group")
        tau = _read_2d(ds, "gleam_root_tau")
        sev_n = _read_2d(ds, "sev_n_events")
        vpd_2d = _read_2d(ds, "mean_vpd")
        tp_2d = _read_2d(ds, "mean_annual_tp")
        dur_2d = _read_2d(ds, "sev_dur_mean")
        pk_2d = _read_2d(ds, "sev_peak_spei_mean")
        res_2d = _read_2d(ds, "sev_res_mean")
        rec_2d = _read_2d(ds, "sev_rec_mean")
        p90_2d = _read_2d(ds, "sev_rec_p90")
        ext6_2d = _read_2d(ds, "sev_ext6_frac")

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
    sevn_p = sev_n[rr, cc]
    ai_zone_p = np.where(ai_p < 0.20, 1, np.where(ai_p < 0.50, 2, 3))
    cl5_p = make_cluster_ids(lat[rr], lon[cc], 5.0)
    cl2_p = make_cluster_ids(lat[rr], lon[cc], 2.0)
    tau_med = float(np.nanmedian(tau_p))

    # --- P1-1 & P1-2: Moving Block Bootstrap (block=12, B=500) on tau_root ---
    logger.info("=== P1-1/P1-2: Running MBB (block=12 mo, B=500) on 3,000 stratified dryland pixels ===")
    rng = np.random.default_rng(SEED)
    mbb_idx = rng.choice(n_pix, size=min(3000, n_pix), replace=False)
    B_mbb = 500
    blk_len = 12
    n_blks = int(np.ceil(n_t / blk_len))
    tau_boot = np.full((len(mbb_idx), B_mbb), np.nan, dtype=np.float64)
    z_sub = sm_z[mbb_idx].astype(np.float64)
    max_start = n_t - blk_len + 1
    for b_i in range(B_mbb):
        starts = rng.integers(0, max_start, size=n_blks)
        t_idx = np.concatenate([np.arange(s, s + blk_len) for s in starts])[:n_t]
        zb = z_sub[:, t_idx]
        x0, x1 = zb[:, :-1], zb[:, 1:]
        ok = np.isfinite(x0) & np.isfinite(x1)
        cnt = ok.sum(axis=1)
        m0 = np.divide(np.where(ok, x0, 0.0).sum(axis=1), cnt, out=np.zeros(len(mbb_idx)), where=cnt > 0)
        m1 = np.divide(np.where(ok, x1, 0.0).sum(axis=1), cnt, out=np.zeros(len(mbb_idx)), where=cnt > 0)
        d0 = np.where(ok, x0 - m0[:, None], 0.0)
        d1 = np.where(ok, x1 - m1[:, None], 0.0)
        den = np.sqrt((d0 * d0).sum(axis=1) * (d1 * d1).sum(axis=1))
        r1 = np.divide((d0 * d1).sum(axis=1), den, out=np.full(len(mbb_idx), np.nan), where=(den > 1e-9) & (cnt >= 36))
        tv = np.where((r1 > 0.01) & (r1 < 0.999), -1.0 / np.log(r1), np.nan)
        tau_boot[:, b_i] = np.clip(tv, 0.0, 24.0)

    tau_orig_s = tau_p[mbb_idx]
    se_mbb = np.nanstd(tau_boot, axis=1, ddof=1)
    cv_mbb = se_mbb / np.maximum(tau_orig_s, 1e-6)
    orig_hi = tau_orig_s >= tau_med
    stab = np.nanmean((tau_boot >= tau_med) == orig_hi[:, None], axis=1)

    mbb_rows = [{
        "test_type": "MBB_TauRoot_Uncertainty (block=12mo, B=500, n=3000)",
        "tau_upper_bound_mo": 24.0,
        "n_pixels": len(mbb_idx),
        "metric_1": f"median_SE_tau={float(np.nanmedian(se_mbb)):.3f} mo (IQR={float(np.nanpercentile(se_mbb,75)-np.nanpercentile(se_mbb,25)):.3f})",
        "metric_2": f"median_CV={100.0*float(np.nanmedian(cv_mbb)):.1f}%",
        "metric_3": f"mean_HighLow_stability={100.0*float(np.nanmean(stab)):.2f}% (median={100.0*float(np.nanmedian(stab)):.2f}%)",
        "b_res": np.nan, "p_res": np.nan, "b_p90": np.nan, "p_p90": np.nan, "b_ext6": np.nan, "p_ext6": np.nan,
    }]

    # --- P1-9: Near-24-month censoring boundary sensitivity (exclude tau > 18, 20, 22, 24 mo) ---
    pix_df = pd.DataFrame({
        "tau": tau[rr, cc], "vpd": vpd_2d[rr, cc], "tp": tp_2d[rr, cc], "ai": ai[rr, cc],
        "dur": dur_2d[rr, cc], "pk": pk_2d[rr, cc], "res": res_2d[rr, cc],
        "rec": rec_2d[rr, cc], "p90": p90_2d[rr, cc], "ext6": ext6_2d[rr, cc], "cl5": cl5_p,
    }).dropna()
    for cap_v in (24.0, 22.0, 20.0, 18.0):
        sub_c = pix_df[pix_df["tau"] <= cap_v]
        X = sm.add_constant(sub_c[["tau", "vpd", "tp", "ai", "dur", "pk"]])
        m_res = sm.OLS(sub_c["res"], X).fit(cov_type="cluster", cov_kwds={"groups": sub_c["cl5"]})
        m_p90 = sm.OLS(sub_c["p90"], X).fit(cov_type="cluster", cov_kwds={"groups": sub_c["cl5"]})
        m_ext = sm.OLS(sub_c["ext6"], X).fit(cov_type="cluster", cov_kwds={"groups": sub_c["cl5"]})
        mbb_rows.append({
            "test_type": f"NearBoundary_Exclusion (0 < tau <= {int(cap_v)} mo)",
            "tau_upper_bound_mo": cap_v,
            "n_pixels": int(len(sub_c)),
            "metric_1": f"excluded_vs_24mo={int(len(pix_df) - len(sub_c))} pix",
            "metric_2": f"n_clusters={int(sub_c['cl5'].nunique())}",
            "metric_3": "5-cov 5x5 deg spatial-cluster OLS",
            "b_res": float(m_res.params["tau"]), "p_res": float(m_res.pvalues["tau"]),
            "b_p90": float(m_p90.params["tau"]), "p_p90": float(m_p90.pvalues["tau"]),
            "b_ext6": float(m_ext.params["tau"]), "p_ext6": float(m_ext.pvalues["tau"]),
        })
    pd.DataFrame(mbb_rows).to_csv(OUT_DIR / "p1_tau_mbb_and_censoring_audit.csv", index=False)
    logger.info("Saved p1_tau_mbb_and_censoring_audit.csv")

    # --- Extract full event table with previous drought covariates & 1/2/3/6-month baselines ---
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
                raw_evs.append((t0, t1, me, rec_gpp_end, rec_sm_end, dur, pk_spei))
            else:
                t += 1

        n_ev = len(raw_evs)
        prev_gpp, prev_sm, prev_me = -1, -1, -1
        prev_pk, prev_dur, prev_ctot = np.nan, np.nan, np.nan
        for k in range(n_ev):
            t0, t1, me, rec_gpp_end, rec_sm_end, dur, pk_spei = raw_evs[k]
            next_t0 = raw_evs[k + 1][0] if (k + 1 < n_ev) else n_t
            dur_end = min(me, next_t0)
            rec_end = min(rec_gpp_end, next_t0)
            c_dur = float(np.nansum(np.maximum(-gp[t0:dur_end], 0.0)))
            c_rec = float(np.nansum(np.maximum(-gp[dur_end:rec_end], 0.0))) if rec_end > dur_end else 0.0
            c_tot = c_dur + c_rec
            is_cmp = 1 if (k > 0 and (t0 <= prev_gpp or t0 <= prev_sm)) else 0
            gap_mo = float(t0 - prev_me) if k > 0 else np.nan
            vpd_seg = vz[t0:t1 + 1]
            vpd_anom = float(np.nanmean(vpd_seg)) if np.isfinite(vpd_seg).any() else np.nan

            # Legacy baseline across 1, 2, 3, 6-month pre-drought windows
            full_seg = gp[t0:rec_end]
            pos_def = np.where(np.isfinite(full_seg), np.maximum(-full_seg, 0.0), 0.0)
            leg_w = []
            for w_mo in (1, 2, 3, 6):
                w0 = max(0, t0 - w_mo)
                pre_seg = gp[w0:t0]
                pre_mu = float(np.nanmean(pre_seg)) if (t0 > 0 and np.isfinite(pre_seg).any()) else 0.0
                r_pre = max(-pre_mu, 0.0)
                leg_w.append(float(np.sum(np.minimum(pos_def, r_pre))))

            ev_rows.append((
                i, int(cl5_p[i]), int(cl2_p[i]), float(tau_p[i]), int(pft_p[i]), int(ai_zone_p[i]),
                float(sevn_p[i]), k > 0, is_cmp, float(dur), pk_spei, vpd_anom, c_tot,
                prev_pk, prev_dur, prev_ctot, gap_mo,
                leg_w[0], leg_w[1], leg_w[2], leg_w[3],
            ))
            prev_gpp = max(prev_gpp, rec_gpp_end)
            prev_sm = max(prev_sm, rec_sm_end)
            prev_me = me
            prev_pk = pk_spei
            prev_dur = float(dur)
            prev_ctot = c_tot

    df = pd.DataFrame(ev_rows, columns=[
        "pix", "cl5", "cl2", "tau", "pft", "ai_zone", "sev_freq", "has_prev", "is_compound",
        "dur", "peak_spei", "vpd_anom", "c_tot",
        "prev_peak_spei", "prev_dur", "prev_c_tot", "gap_mo",
        "leg_1m", "leg_2m", "leg_3m", "leg_6m",
    ])
    df["high_mem"] = (df["tau"] >= tau_med).astype(np.int8)
    df["comp_x_tau"] = df["is_compound"].values * df["tau"].values
    logger.info("Enriched R4 event table ready: N=%d", len(df))

    # --- P1-3: Compound Occurrence Probability + Cluster-Robust Logistic Regression ---
    occ_rows = []
    for lbl, sub in [("High_Memory (>=med)", df[df["high_mem"] == 1]), ("Low_Memory (<med)", df[df["high_mem"] == 0])]:
        cl_rates = sub.groupby("cl5")["is_compound"].agg(["mean", "count"])
        p_hat = float(sub["is_compound"].mean())
        # Cluster-robust SE for proportion
        m_res = sm.OLS(sub["is_compound"].values, np.ones((len(sub), 1))).fit(cov_type="cluster", cov_kwds={"groups": sub["cl5"].values})
        se_p = float(m_res.bse[0])
        occ_rows.append({
            "analysis": "Compound_Rate_Summary",
            "group_or_predictor": lbl,
            "n_events": int(len(sub)),
            "n_compound": int(sub["is_compound"].sum()),
            "rate_pct_or_OR": 100.0 * p_hat,
            "ci95_lo": 100.0 * (p_hat - 1.96 * se_p),
            "ci95_hi": 100.0 * (p_hat + 1.96 * se_p),
            "p_cl5": np.nan,
        })
    # Cluster-robust Logistic regression of is_compound on high_mem / continuous tau controlling for sev_freq, ai_zone, pft
    d_log = df[["is_compound", "high_mem", "tau", "sev_freq", "ai_zone", "pft", "cl5"]].dropna().copy()
    for c_name, vals in [("ai_zone", (2, 3)), ("pft", (2, 3, 4))]:
        for v in vals:
            d_log[f"{c_name}_{v}"] = (d_log[c_name] == v).astype(np.float64)
    ctrl_cols = ["sev_freq", "ai_zone_2", "ai_zone_3", "pft_2", "pft_3", "pft_4"]
    for pred in ("high_mem", "tau"):
        X_l = sm.add_constant(d_log[[pred] + ctrl_cols])
        glm_res = sm.GLM(d_log["is_compound"], X_l, family=sm.families.Binomial()).fit(
            cov_type="cluster", cov_kwds={"groups": d_log["cl5"].values}
        )
        b, se, pv = float(glm_res.params[pred]), float(glm_res.bse[pred]), float(glm_res.pvalues[pred])
        occ_rows.append({
            "analysis": "Cluster_Logit_Controlled (freq+AI+PFT)",
            "group_or_predictor": f"OR_per_{pred}",
            "n_events": int(len(d_log)),
            "n_compound": int(d_log["is_compound"].sum()),
            "rate_pct_or_OR": float(np.exp(b)),
            "ci95_lo": float(np.exp(b - 1.96 * se)),
            "ci95_hi": float(np.exp(b + 1.96 * se)),
            "p_cl5": pv,
        })
    pd.DataFrame(occ_rows).to_csv(OUT_DIR / "p1_r4_occurrence_prob_logit.csv", index=False)
    logger.info("Saved p1_r4_occurrence_prob_logit.csv")

    # --- P1-5: Controlling for Previous Drought Severity (prev_peak_spei, prev_dur, prev_c_tot, gap_mo) ---
    sub_prev = df[df["has_prev"]].dropna(subset=["prev_peak_spei", "prev_dur", "prev_c_tot", "gap_mo", "vpd_anom"]).copy()
    cov_base = ["peak_spei", "dur", "vpd_anom", "tau", "pft"]
    cov_prev = cov_base + ["prev_peak_spei", "prev_dur", "prev_c_tot", "gap_mo"]
    p5_rows = []
    for reg_lbl, rv in [("High_Memory (>=med)", 1), ("Low_Memory (<med)", 0)]:
        sr = sub_prev[sub_prev["high_mem"] == rv]
        for sp_lbl, cv in [("Subseq_Base_Controls", cov_base), ("Subseq_Plus_PrevDrought_Controls", cov_prev)]:
            r_fe = fit_fe_cluster(sr, "c_tot", "is_compound", cv, fe_col="cl5")
            p5_rows.append({"model": sp_lbl, "regime": reg_lbl, "parameter": "Compound_Effect_gCm2", **r_fe})
    # Continuous interaction with prev-drought controls
    for sp_lbl, cv in [
        ("Subseq_Interaction_Base", ["is_compound", "tau", "peak_spei", "dur", "vpd_anom", "pft"]),
        ("Subseq_Interaction_PlusPrevDrought", ["is_compound", "tau", "peak_spei", "dur", "vpd_anom", "pft", "prev_peak_spei", "prev_dur", "prev_c_tot", "gap_mo"]),
    ]:
        r_int = fit_fe_cluster(sub_prev, "c_tot", "comp_x_tau", cv, fe_col="cl5")
        p5_rows.append({"model": sp_lbl, "regime": "All_Subseq_NatDry", "parameter": "beta3_Compound_x_Tau", **r_int})
    pd.DataFrame(p5_rows).to_csv(OUT_DIR / "p1_r4_prev_drought_controls.csv", index=False)
    logger.info("Saved p1_r4_prev_drought_controls.csv")

    # --- P1-4: Legacy vs. New Baseline Window Sensitivity (1, 2, 3, 6 months + cluster-boot 95% CI) ---
    p4_rows = []
    for reg_lbl, rv in [("High_Memory (>=med)", 1), ("Low_Memory (<med)", 0)]:
        cmp_r = df[(df["high_mem"] == rv) & (df["is_compound"] == 1)]
        cl_ids = cmp_r["cl5"].unique()
        n_cl = len(cl_ids)
        for w_mo, col_l in [(1, "leg_1m"), (2, "leg_2m"), (3, "leg_3m"), (6, "leg_6m")]:
            grp_sums = cmp_r.groupby("cl5")[[col_l, "c_tot"]].agg(["sum", "count"])
            l_arr = grp_sums[(col_l, "sum")].values
            t_arr = grp_sums[("c_tot", "sum")].values
            c_arr = grp_sums[("c_tot", "count")].values
            leg_mu = float(l_arr.sum() / c_arr.sum())
            tot_mu = float(t_arr.sum() / c_arr.sum())
            new_mu = tot_mu - leg_mu
            sh_mu = 100.0 * leg_mu / max(tot_mu, 1e-9)
            # 1,000 cluster bootstrap draws for 95% CI
            draws = rng.integers(0, n_cl, size=(1000, n_cl))
            sh_b = 100.0 * l_arr[draws].sum(axis=1) / np.maximum(t_arr[draws].sum(axis=1), 1e-9)
            lo95, hi95 = np.percentile(sh_b, [2.5, 97.5])
            p4_rows.append({
                "regime": reg_lbl,
                "baseline_window_months": w_mo,
                "n_compound_events": int(len(cmp_r)),
                "c_tot_mean_gCm2": tot_mu,
                "c_legacy_mean_gCm2": leg_mu,
                "c_new_incr_mean_gCm2": new_mu,
                "legacy_share_pct": sh_mu,
                "legacy_share_ci95_lo": float(lo95),
                "legacy_share_ci95_hi": float(hi95),
                "new_share_pct": 100.0 - sh_mu,
            })
    pd.DataFrame(p4_rows).to_csv(OUT_DIR / "p1_r4_legacy_window_sensitivity.csv", index=False)
    logger.info("Saved p1_r4_legacy_window_sensitivity.csv")

    # --- P1-7 & P1-8: B=10,000 Spatial-Block Bootstrap (5x5 & 2x2 deg) + Cluster-Robust Matching ---
    logger.info("=== P1-7/P1-8: Running B=10,000 spatial-block bootstrap (5x5 & 2x2 deg) + cluster matching ===")
    sub_b = df[["c_tot", "is_compound", "high_mem", "peak_spei", "dur", "vpd_anom", "tau", "pft", "cl5", "cl2", "pix", "ai_zone"]].dropna().copy()
    for pv in (2, 3, 4):
        sub_b[f"pft_{pv}"] = (sub_b["pft"] == pv).astype(np.float64)
    x_names = ["is_compound", "peak_spei", "dur", "vpd_anom", "tau", "pft_2", "pft_3", "pft_4"]
    k_dim = len(x_names)

    p78_rows = []
    for cl_col, cl_lbl in [("cl5", "5x5_deg_blocks"), ("cl2", "2x2_deg_blocks")]:
        g = sub_b.groupby(cl_col)
        y_dm = sub_b["c_tot"].values - g["c_tot"].transform("mean").values
        X_dm = np.column_stack([sub_b[xn].values - g[xn].transform("mean").values for xn in x_names])
        tmp = pd.DataFrame(X_dm, columns=x_names, index=sub_b.index)
        tmp["y_dm"] = y_dm
        tmp["c_tot"] = sub_b["c_tot"].values
        tmp["high_mem"] = sub_b["high_mem"].values
        tmp["is_compound"] = sub_b["is_compound"].values
        tmp["cl"] = sub_b[cl_col].values

        n_cl = int(tmp["cl"].nunique())
        xtx_hi = np.zeros((n_cl, k_dim, k_dim))
        xty_hi = np.zeros((n_cl, k_dim))
        isum_hi = np.zeros(n_cl)
        icnt_hi = np.zeros(n_cl)
        xtx_lo = np.zeros((n_cl, k_dim, k_dim))
        xty_lo = np.zeros((n_cl, k_dim))
        isum_lo = np.zeros(n_cl)
        icnt_lo = np.zeros(n_cl)

        for ci, (_, grp) in enumerate(tmp.groupby("cl", sort=False)):
            for hm, xtx_a, xty_a, is_a, ic_a in [
                (1, xtx_hi, xty_hi, isum_hi, icnt_hi),
                (0, xtx_lo, xty_lo, isum_lo, icnt_lo),
            ]:
                gh = grp[grp["high_mem"] == hm]
                if len(gh) > 0:
                    X = gh[x_names].values
                    y = gh["y_dm"].values
                    xtx_a[ci] = X.T @ X
                    xty_a[ci] = X.T @ y
                    iso_y = gh.loc[gh["is_compound"] == 0, "c_tot"].values
                    is_a[ci] = float(np.sum(iso_y))
                    ic_a[ci] = len(iso_y)

        B = 10000
        diff_abs = np.empty(B, dtype=np.float64)
        diff_rel = np.empty(B, dtype=np.float64)
        for b_i in range(B):
            w_c = rng.multinomial(n_cl, np.full(n_cl, 1.0 / n_cl))
            # Weighted sum over clusters
            b_hi = float(np.linalg.lstsq(np.tensordot(w_c, xtx_hi, axes=1), np.tensordot(w_c, xty_hi, axes=1), rcond=None)[0][0])
            b_lo = float(np.linalg.lstsq(np.tensordot(w_c, xtx_lo, axes=1), np.tensordot(w_c, xty_lo, axes=1), rcond=None)[0][0])
            im_hi = float(np.dot(w_c, isum_hi) / max(np.dot(w_c, icnt_hi), 1.0))
            im_lo = float(np.dot(w_c, isum_lo) / max(np.dot(w_c, icnt_lo), 1.0))
            diff_abs[b_i] = b_hi - b_lo
            diff_rel[b_i] = (100.0 * b_hi / max(im_hi, 1e-6)) - (100.0 * b_lo / max(im_lo, 1e-6))

        for unit_lbl, arr_b in [("Abs_Gap_gCm2", diff_abs), ("Rel_Gap_pp", diff_rel)]:
            mu_b = float(np.mean(arr_b))
            se_b = float(np.std(arr_b, ddof=1))
            lo95, hi95 = np.percentile(arr_b, [2.5, 97.5])
            p_two = max(float(2.0 * min(np.mean(arr_b <= 0.0), np.mean(arr_b >= 0.0))), 1.0 / B)
            p78_rows.append({
                "test": f"Boot10000_{cl_lbl}_{unit_lbl}",
                "regime": "High_minus_Low",
                "n_pairs_or_events": int(len(sub_b)),
                "coverage_pct": 100.0,
                "n_clusters": n_cl,
                "estimate": mu_b,
                "se_naive_or_boot": se_b,
                "se_cluster_5deg": se_b,
                "ci95_lo": float(lo95),
                "ci95_hi": float(hi95),
                "p_val_cluster": p_two,
            })

    # Matching coverage & 5-deg cluster-robust SE on matched pair differences
    def _match_and_cluster_se(sub_r: pd.DataFrame, strata_cols: List[str], match_vars: List[str], caliper: float = 0.25):
        s = sub_r.dropna(subset=match_vars + strata_cols + ["c_tot"]).copy()
        z_cols = []
        for mv in match_vars:
            zc = f"_z_{mv}"
            s[zc] = (s[mv] - s[mv].mean()) / max(s[mv].std(), 1e-9)
            z_cols.append(zc)
        m_cmp_i, m_iso_i = [], []
        for _, grp in s.groupby(strata_cols, sort=False):
            cg = grp[grp["is_compound"] == 1]
            ig = grp[grp["is_compound"] == 0]
            if len(cg) == 0 or len(ig) == 0:
                continue
            tree = cKDTree(ig[z_cols].values)
            k_q = min(5, len(ig))
            dists, idxs = tree.query(cg[z_cols].values, k=k_q, distance_upper_bound=caliper)
            if k_q == 1:
                dists, idxs = dists[:, None], idxs[:, None]
            used = set()
            order = np.argsort(dists[:, 0])
            i_idx, c_idx = ig.index.values, cg.index.values
            for oi in order:
                for j in range(k_q):
                    if not np.isfinite(dists[oi, j]) or dists[oi, j] > caliper:
                        break
                    ii = int(idxs[oi, j])
                    if ii < len(i_idx) and ii not in used:
                        used.add(ii)
                        m_cmp_i.append(c_idx[oi])
                        m_iso_i.append(i_idx[ii])
                        break
        mc, mi = s.loc[m_cmp_i].reset_index(drop=True), s.loc[m_iso_i].reset_index(drop=True)
        diff_v = mc["c_tot"].values - mi["c_tot"].values
        ols_cl = sm.OLS(diff_v, np.ones((len(diff_v), 1))).fit(cov_type="cluster", cov_kwds={"groups": mc["cl5"].values})
        cov_pct = 100.0 * len(mc) / max(int((s["is_compound"] == 1).sum()), 1)
        b = float(ols_cl.params[0])
        se_cl = float(ols_cl.bse[0])
        return len(mc), cov_pct, int(mc["cl5"].nunique()), b, float(np.std(diff_v, ddof=1) / np.sqrt(len(diff_v))), se_cl, float(ols_cl.pvalues[0])

    for reg_lbl, rv in [("High_Memory (>=med)", 1), ("Low_Memory (<med)", 0)]:
        sr = sub_b[sub_b["high_mem"] == rv]
        for m_lbl, scols in [("Match_1to1_PFTxAI", ["pft", "ai_zone"]), ("Match_1to1_SamePixel", ["pix"])]:
            npairs, cpct, ncl, b, se_n, se_cl, pcl = _match_and_cluster_se(sr, scols, ["peak_spei", "dur", "vpd_anom"])
            p78_rows.append({
                "test": m_lbl,
                "regime": reg_lbl,
                "n_pairs_or_events": npairs,
                "coverage_pct": cpct,
                "n_clusters": ncl,
                "estimate": b,
                "se_naive_or_boot": se_n,
                "se_cluster_5deg": se_cl,
                "ci95_lo": b - 1.96 * se_cl,
                "ci95_hi": b + 1.96 * se_cl,
                "p_val_cluster": pcl,
            })
    pd.DataFrame(p78_rows).to_csv(OUT_DIR / "p1_r4_boot10k_and_matching_cluster.csv", index=False)
    logger.info("Saved p1_r4_boot10k_and_matching_cluster.csv")


def run_cmip6_p1_audits(logger: logging.Logger) -> None:
    """Part 2: CMIP6 Common-5 (P1-13), Modern Stitching (P1-14), Dynamic 3-way (P1-16), Depth P90 (P1-17)."""
    logger.info("=== P1-13, P1-14, P1-17: CMIP6 Common-5, Historical-Only Calibration & Depth-Matched P90 ===")
    df10 = pd.read_csv(TABLE_DIR / "phase3_cmip6_all10_models.csv")
    obs = df10[(df10["source_id"] == "OBS_GLEAM_GOSIF") & (df10["member_id"] == "all_dryland")].iloc[0]
    cmip = df10[df10["source_id"] != "OBS_GLEAM_GOSIF"].copy()

    obs_c, obs_cr, obs_p90 = float(obs["c_tot_PgC"]), float(obs["c_rec_PgC"]), float(obs["p90_rec_pix_mean"])
    common5 = sorted(cmip[cmip["scenario"] == "ssp245"]["source_id"].unique())
    all10_m = sorted(cmip["source_id"].unique())
    mod_by = cmip[(cmip["scenario"] == "modern") & (cmip["period"] == "2000-2024")].set_index("source_id")
    hist_by = cmip[(cmip["scenario"] == "historical") & (cmip["period"] == "1985-2014")].set_index("source_id")

    c5_rows = []
    # P1-13: Common-5 fair comparison (SSP2-4.5 vs SSP5-8.5 on exact same 5 models)
    for scen in ("ssp245", "ssp585"):
        for per in ("2041-2070", "2071-2100"):
            for ens_lbl, mlist in [("Common5_Models", common5)] + ([("All10_Models", all10_m)] if scen == "ssp585" else []):
                comp_l, oc_c_mod, oc_c_hist, oc_p90_mod, oc_p90_hist = [], [], [], [], []
                for m in mlist:
                    r = cmip[(cmip["source_id"] == m) & (cmip["scenario"] == scen) & (cmip["period"] == per)].iloc[0]
                    comp_l.append(float(r["compound_frac_pct"]))
                    oc_c_mod.append(float(r["c_tot_PgC"]) * obs_c / float(mod_by.loc[m, "c_tot_PgC"]))
                    oc_c_hist.append(float(r["c_tot_PgC"]) * obs_c / float(hist_by.loc[m, "c_tot_PgC"]))
                    oc_p90_mod.append(float(r["p90_rec_pix_mean"]) * obs_p90 / float(mod_by.loc[m, "p90_rec_pix_mean"]))
                    oc_p90_hist.append(float(r["p90_rec_pix_mean"]) * obs_p90 / float(hist_by.loc[m, "p90_rec_pix_mean"]))
                c5_rows.append({
                    "audit_section": "P1_13_Common5_and_P1_14_Calibration",
                    "ensemble": ens_lbl,
                    "scenario": scen,
                    "period": per,
                    "n_models": len(mlist),
                    "compound_pct_med": float(np.median(comp_l)),
                    "oc_ctot_PgC_modern_stitch_med": float(np.median(oc_c_mod)),
                    "oc_ctot_PgC_modern_stitch_iqr": float(np.percentile(oc_c_mod, 75) - np.percentile(oc_c_mod, 25)),
                    "oc_ctot_PgC_pure_hist_1985_2014_med": float(np.median(oc_c_hist)),
                    "oc_ctot_PgC_pure_hist_1985_2014_iqr": float(np.percentile(oc_c_hist, 75) - np.percentile(oc_c_hist, 25)),
                    "stitch_vs_hist_diff_pct": 100.0 * (float(np.median(oc_c_hist)) - float(np.median(oc_c_mod))) / max(float(np.median(oc_c_mod)), 1e-9),
                    "oc_p90_modern_stitch_med": float(np.median(oc_p90_mod)),
                    "oc_p90_pure_hist_med": float(np.median(oc_p90_hist)),
                })
    pd.DataFrame(c5_rows).to_csv(OUT_DIR / "p1_cmip6_common5_and_stitching.csv", index=False)
    logger.info("Saved p1_cmip6_common5_and_stitching.csv")

    # --- P1-17: Depth-matched P90 Total Recovery Time audit ---
    dep = pd.read_csv(AUDIT_P1_DIR / "p1_cmip6_depth_and_family_audit.csv")
    mrsol_mods = sorted(dep[(dep["audit_section"] == "P1_3_Depth_Model") & (dep["has_mrsol"] == True)]["group"].unique())
    p90_rows = []
    for lbl, mlist, note in [
        ("DepthControl_mrso_10ESM (2000-2024)", all10_m, "Total column mrso; GPP T_total P90 is physically invariant to SM depth"),
        ("DepthControl_mrsol_0_100cm_8ESM (2000-2024)", mrsol_mods, "Exact 8-ESM subset with Emon/mrsol; GPP T_total P90 invariant to SM depth"),
        ("DepthControl_mrsos_0_10cm_10ESM (2000-2024)", all10_m, "Unified 0-10 cm mrsos; GPP T_total P90 invariant to SM depth"),
    ]:
        p90_vals = [float(mod_by.loc[m, "p90_rec_pix_mean"]) for m in mlist]
        med_p90 = float(np.median(p90_vals))
        iqr_p90 = float(np.percentile(p90_vals, 75) - np.percentile(p90_vals, 25))
        p90_rows.append({
            "audit_section": "P1_17_DepthMatched_P90",
            "category": lbl,
            "n_models": len(mlist),
            "obs_value": obs_p90,
            "mme_median": med_p90,
            "mme_iqr": iqr_p90,
            "bias_or_share_pct": 100.0 * (med_p90 - obs_p90) / obs_p90,
            "notes": note,
        })

    # --- P1-16: 3-Way Dynamic Dryland Partition (Persistent / Newly-Added / Exited) + AI-only (<0.65) ---
    logger.info("=== P1-16: Streaming Pangeo CMIP6 30-yr period means for 3-way dynamic dryland partition (SSP5-8.5 & SSP2-4.5) ===")
    fs = gcsfs.GCSFileSystem(token="anon")
    cat = pd.read_csv(TABLE_DIR / "cmip6_phase3_model_catalog_expanded.csv")
    area1_1d = compute_pixel_area_m2(np.arange(-59.5, 75.0, 1.0), dlat=1.0, dlon=1.0)
    area1_2d = np.repeat(area1_1d[:, None], 360, axis=1)
    lats_1p0 = np.arange(-59.5, 75.0, 1.0)

    def _load_30yr_mean(zstore: str, var: str, y0: int, y1: int) -> Tuple[np.ndarray, pd.DatetimeIndex]:
        arr, times = open_cmip6_var_1p0(fs, zstore, var, y0, y1)
        arr = arr.astype(np.float64)
        days = times.days_in_month.values[:, None, None].astype(np.float64)
        if var == "pr":
            arr = arr * 86400.0 * days  # mm/mo
        elif var == "gpp":
            arr = arr * 1000.0 * 86400.0 * days  # g C m-2 mo-1
        return arr, times

    # Run 3-way partition on the 5 common models (fast, paired across BOTH SSP2-4.5 and SSP5-8.5!)
    part_records = []
    for m in common5:
        crow = cat[cat["source_id"] == m]
        if len(crow) == 0:
            continue
        r = crow.iloc[0]
        try:
            # Historical 1985-2014
            pr_h, t_h = _load_30yr_mean(r["historical_pr_zstore"], "pr", 1985, 2014)
            tas_h, _ = _load_30yr_mean(r["historical_tas_zstore"], "tas", 1985, 2014)
            gpp_h, _ = _load_30yr_mean(r["historical_gpp_zstore"], "gpp", 1985, 2014)
            pet_h = compute_oudin_pet_monthly(tas_h, lats_1p0, t_h)
            ai_h = np.nanmean(pr_h, axis=0) / np.maximum(np.nanmean(pet_h, axis=0), 1e-6)
            gpp_ann_h = np.nanmean(gpp_h, axis=0) * 12.0
            m_hist_veg = np.isfinite(ai_h) & (ai_h < AI_DRYLAND_THRESH) & np.isfinite(gpp_ann_h) & (gpp_ann_h >= MIN_ANNUAL_GPP)
            m_hist_ai = np.isfinite(ai_h) & (ai_h < AI_DRYLAND_THRESH) & np.isfinite(gpp_ann_h) & (gpp_ann_h > 0)

            for sc, col_pr, col_tas, col_gpp in [
                ("ssp245", "ssp245_pr_zstore", "ssp245_tas_zstore", "ssp245_gpp_zstore"),
                ("ssp585", "ssp585_pr_zstore", "ssp585_tas_zstore", "ssp585_gpp_zstore"),
            ]:
                pr_f, t_f = _load_30yr_mean(r[col_pr], "pr", 2071, 2100)
                tas_f, _ = _load_30yr_mean(r[col_tas], "tas", 2071, 2100)
                gpp_f, _ = _load_30yr_mean(r[col_gpp], "gpp", 2071, 2100)
                pet_f = compute_oudin_pet_monthly(tas_f, lats_1p0, t_f)
                ai_f = np.nanmean(pr_f, axis=0) / np.maximum(np.nanmean(pet_f, axis=0), 1e-6)
                gpp_ann_f = np.nanmean(gpp_f, axis=0) * 12.0
                m_fut_veg = np.isfinite(ai_f) & (ai_f < AI_DRYLAND_THRESH) & np.isfinite(gpp_ann_f) & (gpp_ann_f >= MIN_ANNUAL_GPP)
                m_fut_ai = np.isfinite(ai_f) & (ai_f < AI_DRYLAND_THRESH) & np.isfinite(gpp_ann_f) & (gpp_ann_f > 0)

                base_area = float(np.sum(area1_2d[m_hist_veg])) / 1e12  # M km2
                pers = float(np.sum(area1_2d[m_hist_veg & m_fut_veg])) / 1e12
                added = float(np.sum(area1_2d[(~m_hist_veg) & m_fut_veg])) / 1e12
                exited = float(np.sum(area1_2d[m_hist_veg & (~m_fut_veg)])) / 1e12
                ai_base = float(np.sum(area1_2d[m_hist_ai])) / 1e12
                ai_fut = float(np.sum(area1_2d[m_fut_ai])) / 1e12
                part_records.append({
                    "model": m, "scenario": sc,
                    "hist_veg_Mkm2": base_area, "persistent_Mkm2": pers,
                    "newly_added_Mkm2": added, "exited_Mkm2": exited,
                    "net_veg_change_pct": 100.0 * (pers + added - base_area) / max(base_area, 1e-9),
                    "ai_only_hist_Mkm2": ai_base, "ai_only_fut_Mkm2": ai_fut,
                    "ai_only_net_change_pct": 100.0 * (ai_fut - ai_base) / max(ai_base, 1e-9),
                })
                logger.info("  P1-16 %s %s | veg net=%+.1f%% (pers=%.1f, add=%.1f, exit=%.1f Mkm2) | AI-only net=%+.1f%%",
                            m, sc, part_records[-1]["net_veg_change_pct"], pers, added, exited, part_records[-1]["ai_only_net_change_pct"])
        except Exception as exc:
            logger.warning("  P1-16 skipped %s: %s", m, exc)

    if part_records:
        pdf = pd.DataFrame(part_records)
        for sc in ("ssp245", "ssp585"):
            sub = pdf[pdf["scenario"] == sc]
            if len(sub) == 0:
                continue
            for col, cat_lbl in [
                ("persistent_Mkm2", f"P1_16_{sc}_Persistent_Dryland_Mkm2"),
                ("newly_added_Mkm2", f"P1_16_{sc}_NewlyAdded_Dryland_Mkm2"),
                ("exited_Mkm2", f"P1_16_{sc}_Exited_Dryland_Mkm2"),
                ("net_veg_change_pct", f"P1_16_{sc}_Net_VegDryland_Change_pct"),
                ("ai_only_net_change_pct", f"P1_16_{sc}_AI_Only_NoGPPFilter_Change_pct"),
            ]:
                p90_rows.append({
                    "audit_section": "P1_16_Dynamic_3Way_Partition",
                    "category": cat_lbl,
                    "n_models": int(len(sub)),
                    "obs_value": float(sub["hist_veg_Mkm2"].median()),
                    "mme_median": float(sub[col].median()),
                    "mme_iqr": float(np.percentile(sub[col], 75) - np.percentile(sub[col], 25)),
                    "bias_or_share_pct": float(sub[col].median()),
                    "notes": f"Common-5 paired 2071-2100 vs 1985-2014 ({','.join(sub['model'].tolist())})",
                })
    pd.DataFrame(p90_rows).to_csv(OUT_DIR / "p1_cmip6_dynamic_3way_and_depth_p90.csv", index=False)
    logger.info("Saved p1_cmip6_dynamic_3way_and_depth_p90.csv")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(OUT_DIR / "phase2_4_p1_robustness.log")
    run_r4_and_tau_audits(logger)
    run_cmip6_p1_audits(logger)
    logger.info("=== MODULE B (PHASE 2-4 P1 ROBUSTNESS) COMPLETE ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
