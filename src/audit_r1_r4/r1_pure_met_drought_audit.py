#!/usr/bin/env python3
"""
Module R1: Pure Meteorological Drought Event Identification & Selection-Bias Audit
(Two-Part Statistical Model: Extensive Margin + Intensive Margin).

Strict isolation:
  - Read-only on data/processed/ and data/raw/soilgrids/.
  - Outputs strictly to outputs/audit_r1_r4/:
      * r1_pure_met_drought_twopart.csv
      * r1_pure_met_drought.log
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
import rasterio
import statsmodels.api as sm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ALIGNED_NC = PROJECT_ROOT / "data" / "processed" / "global_phase2_aligned_0p25.nc"
METRICS_NC = PROJECT_ROOT / "data" / "processed" / "global_phase2_metrics_0p25.nc"
SOIL_TIF = PROJECT_ROOT / "data" / "raw" / "soilgrids" / "soilgrids_texture_0p25.tif"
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
    logger = logging.getLogger("r1_pure_met_drought")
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


def extract_zscore_2d(arr_nt: np.ndarray, months_1d: np.ndarray) -> np.ndarray:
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


def load_soilgrids() -> Tuple[np.ndarray, np.ndarray]:
    with rasterio.open(SOIL_TIF) as src:
        clay_ns = src.read(1).astype(np.float64)
        sand_ns = src.read(2).astype(np.float64)
    # Flip north-to-south to south-to-north ascending lat (-59.875..74.875)
    clay = np.flipud(clay_ns)
    sand = np.flipud(sand_ns)
    clay = np.where((clay >= 0) & (clay <= 100), clay, np.nan)
    sand = np.where((sand >= 0) & (sand <= 100), sand, np.nan)
    return clay, sand


def fit_ols_cluster(df: pd.DataFrame, y_col: str, x_cols: List[str], cl_col: str = "cl5") -> Dict[str, float]:
    sub = df[[y_col] + x_cols + [cl_col]].dropna()
    X = sm.add_constant(sub[x_cols].values, has_constant="add")
    y = sub[y_col].values
    cl = sub[cl_col].values
    res = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": cl})
    b = float(res.params[1])
    se = float(res.bse[1])
    p = float(res.pvalues[1])
    return {
        "n": int(len(sub)),
        "n_clusters": int(len(np.unique(cl))),
        "coef": b,
        "se_cl5": se,
        "p_cl5": p,
        "ci95_lo": b - 1.96 * se,
        "ci95_hi": b + 1.96 * se,
        "or_per_mo": np.nan,
        "mean_y": float(np.mean(y)),
    }


def fit_logit_cluster(df: pd.DataFrame, y_col: str, x_cols: List[str], cl_col: str = "cl5") -> Dict[str, float]:
    sub = df[[y_col] + x_cols + [cl_col]].dropna()
    X = sm.add_constant(sub[x_cols].values, has_constant="add")
    y = sub[y_col].values
    cl = sub[cl_col].values
    res_cl = sm.Logit(y, X).fit(disp=False, maxiter=100, cov_type="cluster", cov_kwds={"groups": cl})
    b = float(res_cl.params[1])
    se = float(res_cl.bse[1])
    p = float(res_cl.pvalues[1])
    return {
        "n": int(len(sub)),
        "n_clusters": int(len(np.unique(cl))),
        "coef": b,
        "se_cl5": se,
        "p_cl5": p,
        "ci95_lo": b - 1.96 * se,
        "ci95_hi": b + 1.96 * se,
        "or_per_mo": float(np.exp(b)),
        "mean_y": float(np.mean(y)),
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(OUT_DIR / "r1_pure_met_drought.log")
    logger.info("Starting Module R1: Pure Meteorological Drought Event Identification & Two-Part Selection-Bias Audit")

    with nc4.Dataset(METRICS_NC, "r") as ds:
        lat = np.asarray(ds.variables["lat"][:], dtype=np.float64)
        lon = np.asarray(ds.variables["lon"][:], dtype=np.float64)
        ai = _read_2d(ds, "aridity_index_oudin")
        mgpp = _read_2d(ds, "mean_annual_gpp")
        crop = _read_2d(ds, "crop_pct")
        tau = _read_2d(ds, "gleam_root_tau")
        vpd = _read_2d(ds, "mean_vpd")
        tp = _read_2d(ds, "mean_annual_tp")
        sev_n = _read_2d(ds, "sev_n_events")
        sev_res_base = _read_2d(ds, "sev_res_mean")
        sev_rec_base = _read_2d(ds, "sev_rec_mean")
        sev_p90_base = _read_2d(ds, "sev_rec_p90")
        sev_ext6_base = _read_2d(ds, "sev_ext6_frac")
        sev_dur_base = _read_2d(ds, "sev_dur_mean")
        sev_pk_base = _read_2d(ds, "sev_peak_spei_mean")

    clay, sand = load_soilgrids()

    # Exact n=36,113 UNEP Pure Natural Dryland domain mask
    nat_mask = (
        np.isfinite(ai) & (ai < AI_DRYLAND_THRESH)
        & np.isfinite(mgpp) & (mgpp >= MIN_ANNUAL_GPP)
        & np.isfinite(crop) & (crop <= CROP_NATURAL_MAX)
        & np.isfinite(tau) & (tau > 0.0) & (tau <= 24.0)
        & np.isfinite(vpd) & np.isfinite(tp)
        & np.isfinite(sev_n) & (sev_n >= 1)
        & np.isfinite(sev_p90_base)
    )
    rr, cc = np.where(nat_mask)
    n_pix = len(rr)
    logger.info("Target UNEP Natural Dryland mask: n = %d pixels", n_pix)

    # Load aligned monthly GPP and SPEI-3 for 2000-03..2024-12 (indices 2..299 -> 298 months)
    dates = pd.date_range("2000-03-01", "2024-12-01", freq="MS")
    months_1d = dates.month.values
    n_t = len(dates)

    gpp_nt = np.empty((n_pix, n_t), dtype=np.float32)
    spei_nt = np.empty((n_pix, n_t), dtype=np.float32)
    with nc4.Dataset(ALIGNED_NC, "r") as ds:
        v_gpp = ds.variables["gpp"]
        v_spei = ds.variables["spei3"]
        for t in range(n_t):
            g2 = np.ma.filled(v_gpp[t + 2, :, :], np.nan).astype(np.float32)
            s2 = np.ma.filled(v_spei[t + 2, :, :], np.nan).astype(np.float32)
            gpp_nt[:, t] = g2[rr, cc]
            spei_nt[:, t] = s2[rr, cc]

    # Data-driven active growing season mask (per pixel x 12 calendar months)
    clim_gpp = np.full((n_pix, 12), np.nan, dtype=np.float64)
    for mo in range(1, 13):
        mi = np.where(months_1d == mo)[0]
        with np.errstate(invalid="ignore"):
            clim_gpp[:, mo - 1] = np.nanmean(gpp_nt[:, mi], axis=1)
    peak_gpp = np.nanmax(clim_gpp, axis=1)
    gs_mo = (clim_gpp >= GS_REL_PEAK_THRESH * peak_gpp[:, None]) & (clim_gpp >= GS_ABS_GPP_THRESH)

    gpp_z = extract_zscore_2d(gpp_nt, months_1d)
    del gpp_nt

    lat_p = lat[rr]
    lon_p = lon[cc]
    cl5_p = make_cluster_ids(lat_p, lon_p, 5.0)
    tau_p = tau[rr, cc]
    vpd_p = vpd[rr, cc]
    tp_p = tp[rr, cc]
    ai_p = ai[rr, cc]
    clay_p = clay[rr, cc]
    sand_p = sand[rr, cc]

    # Scan ALL pure meteorological droughts (no GPP < -0.5 SD filter!)
    ev_pix = []
    ev_is_sev = []
    ev_dur = []
    ev_peak_spei = []
    ev_y_impact = []
    ev_res_peak = []
    ev_res_mean = []
    ev_rec_all = []      # 0 if res_peak >= 0, else tracked active GS months to >= 0
    ev_rec_neg = []      # NaN if res_peak >= 0, else tracked active GS months to >= 0
    ev_ext6_all = []
    ev_ext6_neg = []

    # Per-pixel summaries
    pix_stats = {
        k: np.full(n_pix, np.nan, dtype=np.float64)
        for k in [
            "all_met_n", "all_met_imp_rate", "all_met_dur", "all_met_pk",
            "all_met_res_peak", "all_met_res_mean", "all_met_rec_mean", "all_met_p90", "all_met_ext6",
            "sev_met_n", "sev_met_imp_rate", "sev_met_dur", "sev_met_pk",
            "sev_met_res_peak", "sev_met_res_mean", "sev_met_rec_mean", "sev_met_p90", "sev_met_ext6",
            "sev_neg_rec_mean", "sev_neg_p90", "sev_neg_ext6",
            "sev_imp_res_peak", "sev_imp_rec_mean", "sev_imp_p90", "sev_imp_ext6",
        ]
    }

    for i in range(n_pix):
        sp = spei_nt[i]
        gz = gpp_z[i]
        gs = gs_mo[i]

        all_imp, all_dur, all_pk, all_rp, all_rm, all_rec = [], [], [], [], [], []
        sev_imp, sev_dur, sev_pk, sev_rp, sev_rm, sev_rec = [], [], [], [], [], []
        sev_neg_rec = []
        sev_imp_rp, sev_imp_rec = [], []

        t = 0
        while t < n_t:
            if np.isfinite(sp[t]) and sp[t] < DROUGHT_SPEI_THRESH:
                t_start = t
                while t < n_t and np.isfinite(sp[t]) and sp[t] < DROUGHT_SPEI_THRESH:
                    t += 1
                t_end = t - 1
                dur = t_end - t_start + 1
                if dur < DROUGHT_MIN_MONTHS:
                    continue
                seg_sp = sp[t_start:t_end + 1]
                pk_rel = int(np.argmin(seg_sp))
                pk_idx = t_start + pk_rel
                pk_spei = float(seg_sp[pk_rel])
                if not gs[months_1d[pk_idx] - 1]:
                    continue

                seg_gz = gz[t_start:t_end + 1]
                fin_gz = seg_gz[np.isfinite(seg_gz)]
                if fin_gz.size == 0:
                    continue
                res_pk = float(np.min(fin_gz))
                res_mn = float(np.mean(fin_gz))
                y_imp = 1 if res_pk < STRESS_THRESH else 0
                is_sev = 1 if (dur >= SEVERE_MIN_DURATION or pk_spei < SEVERE_PEAK_SPEI) else 0

                # Meteorological end
                met_end = t_end + 1
                while met_end < n_t and np.isfinite(sp[met_end]) and sp[met_end] < DROUGHT_END_SPEI_THRESH:
                    met_end += 1

                # Track recovery if any negative GPP anomaly occurred
                if res_pk < RECOVERY_THRESH:
                    gs_cnt = 0
                    tt = met_end
                    while tt < n_t and gs_cnt < MAX_GS_RECOVERY:
                        if gs[months_1d[tt] - 1]:
                            if np.isfinite(gz[tt]) and gz[tt] >= RECOVERY_THRESH:
                                break
                            gs_cnt += 1
                        tt += 1
                    rec_all = float(gs_cnt)
                    rec_neg = float(gs_cnt)
                else:
                    rec_all = 0.0
                    rec_neg = np.nan

                ev_pix.append(i)
                ev_is_sev.append(is_sev)
                ev_dur.append(float(dur))
                ev_peak_spei.append(pk_spei)
                ev_y_impact.append(y_imp)
                ev_res_peak.append(res_pk)
                ev_res_mean.append(res_mn)
                ev_rec_all.append(rec_all)
                ev_rec_neg.append(rec_neg)
                ev_ext6_all.append(1.0 if rec_all >= 6.0 else 0.0)
                ev_ext6_neg.append(np.nan if np.isnan(rec_neg) else (1.0 if rec_neg >= 6.0 else 0.0))

                all_imp.append(y_imp); all_dur.append(dur); all_pk.append(pk_spei)
                all_rp.append(res_pk); all_rm.append(res_mn); all_rec.append(rec_all)

                if is_sev:
                    sev_imp.append(y_imp); sev_dur.append(dur); sev_pk.append(pk_spei)
                    sev_rp.append(res_pk); sev_rm.append(res_mn); sev_rec.append(rec_all)
                    if np.isfinite(rec_neg):
                        sev_neg_rec.append(rec_neg)
                    if y_imp:
                        sev_imp_rp.append(res_pk); sev_imp_rec.append(rec_all)
            else:
                t += 1

        if all_imp:
            ar = np.asarray(all_rec, dtype=np.float64)
            pix_stats["all_met_n"][i] = len(all_imp)
            pix_stats["all_met_imp_rate"][i] = np.mean(all_imp)
            pix_stats["all_met_dur"][i] = np.mean(all_dur)
            pix_stats["all_met_pk"][i] = np.mean(all_pk)
            pix_stats["all_met_res_peak"][i] = np.mean(all_rp)
            pix_stats["all_met_res_mean"][i] = np.mean(all_rm)
            pix_stats["all_met_rec_mean"][i] = np.mean(ar)
            pix_stats["all_met_p90"][i] = np.percentile(ar, 90)
            pix_stats["all_met_ext6"][i] = np.mean(ar >= 6.0)
        if sev_imp:
            sr = np.asarray(sev_rec, dtype=np.float64)
            pix_stats["sev_met_n"][i] = len(sev_imp)
            pix_stats["sev_met_imp_rate"][i] = np.mean(sev_imp)
            pix_stats["sev_met_dur"][i] = np.mean(sev_dur)
            pix_stats["sev_met_pk"][i] = np.mean(sev_pk)
            pix_stats["sev_met_res_peak"][i] = np.mean(sev_rp)
            pix_stats["sev_met_res_mean"][i] = np.mean(sev_rm)
            pix_stats["sev_met_rec_mean"][i] = np.mean(sr)
            pix_stats["sev_met_p90"][i] = np.percentile(sr, 90)
            pix_stats["sev_met_ext6"][i] = np.mean(sr >= 6.0)
        if sev_neg_rec:
            nr = np.asarray(sev_neg_rec, dtype=np.float64)
            pix_stats["sev_neg_rec_mean"][i] = np.mean(nr)
            pix_stats["sev_neg_p90"][i] = np.percentile(nr, 90)
            pix_stats["sev_neg_ext6"][i] = np.mean(nr >= 6.0)
        if sev_imp_rec:
            ir = np.asarray(sev_imp_rec, dtype=np.float64)
            pix_stats["sev_imp_res_peak"][i] = np.mean(sev_imp_rp)
            pix_stats["sev_imp_rec_mean"][i] = np.mean(ir)
            pix_stats["sev_imp_p90"][i] = np.percentile(ir, 90)
            pix_stats["sev_imp_ext6"][i] = np.mean(ir >= 6.0)

    ev_df = pd.DataFrame({
        "pix": np.asarray(ev_pix, dtype=np.int32),
        "is_sev": np.asarray(ev_is_sev, dtype=np.int8),
        "dur": np.asarray(ev_dur, dtype=np.float64),
        "peak_spei": np.asarray(ev_peak_spei, dtype=np.float64),
        "y_impact": np.asarray(ev_y_impact, dtype=np.int8),
        "res_peak": np.asarray(ev_res_peak, dtype=np.float64),
        "res_mean": np.asarray(ev_res_mean, dtype=np.float64),
        "rec_all": np.asarray(ev_rec_all, dtype=np.float64),
        "rec_neg": np.asarray(ev_rec_neg, dtype=np.float64),
        "ext6_all": np.asarray(ev_ext6_all, dtype=np.float64),
        "ext6_neg": np.asarray(ev_ext6_neg, dtype=np.float64),
    })
    ev_df["tau"] = tau_p[ev_df["pix"].values]
    ev_df["vpd"] = vpd_p[ev_df["pix"].values]
    ev_df["tp"] = tp_p[ev_df["pix"].values]
    ev_df["ai"] = ai_p[ev_df["pix"].values]
    ev_df["clay"] = clay_p[ev_df["pix"].values]
    ev_df["sand"] = sand_p[ev_df["pix"].values]
    ev_df["cl5"] = cl5_p[ev_df["pix"].values]

    n_all_met = len(ev_df)
    sev_ev = ev_df[ev_df["is_sev"] == 1]
    n_sev_met = len(sev_ev)
    logger.info(
        "Pure Met Events: ALL=%d (impacted=%.2f%%) | SEVERE=%d (impacted=%.2f%%, neg_anom=%.2f%%)",
        n_all_met, 100.0 * ev_df["y_impact"].mean(),
        n_sev_met, 100.0 * sev_ev["y_impact"].mean(),
        100.0 * np.isfinite(sev_ev["rec_neg"]).mean(),
    )

    pix_df = pd.DataFrame({
        "tau": tau_p, "vpd": vpd_p, "tp": tp_p, "ai": ai_p,
        "clay": clay_p, "sand": sand_p, "cl5": cl5_p,
        "base_dur": sev_dur_base[rr, cc], "base_pk": sev_pk_base[rr, cc],
        "base_res": sev_res_base[rr, cc], "base_rec": sev_rec_base[rr, cc],
        "base_p90": sev_p90_base[rr, cc], "base_ext6": sev_ext6_base[rr, cc],
        **pix_stats,
    })

    rows = []

    def _add(part, level, sample, model_type, cov_set, target, res_dict):
        rows.append({
            "part": part, "level": level, "sample": sample, "model_type": model_type,
            "covariates": cov_set, "target": target, **res_dict,
        })

    # --- PART 1: EXTENSIVE MARGIN P(Y_impact = 1) ---
    for sample_name, sub_ev, p_dur, p_pk, p_imp in [
        ("PureMet_Severe", sev_ev, "sev_met_dur", "sev_met_pk", "sev_met_imp_rate"),
        ("PureMet_All", ev_df, "all_met_dur", "all_met_pk", "all_met_imp_rate"),
    ]:
        for cov_lbl, ev_covs, pix_covs in [
            ("5Cov_ClimDrought", ["tau", "vpd", "tp", "ai", "dur", "peak_spei"], ["tau", "vpd", "tp", "ai", p_dur, p_pk]),
            ("7Cov_PlusSoil", ["tau", "vpd", "tp", "ai", "dur", "peak_spei", "clay", "sand"], ["tau", "vpd", "tp", "ai", p_dur, p_pk, "clay", "sand"]),
        ]:
            _add("Part1_Extensive", "Event", sample_name, "Logit_Cl5", cov_lbl, "P(Y_impact=1)", fit_logit_cluster(sub_ev, "y_impact", ev_covs))
            _add("Part1_Extensive", "Event", sample_name, "LPM_Cl5", cov_lbl, "P(Y_impact=1)", fit_ols_cluster(sub_ev, "y_impact", ev_covs))
            _add("Part1_Extensive", "Pixel", sample_name, "OLS_Cl5", cov_lbl, "pixel_impact_rate", fit_ols_cluster(pix_df, p_imp, pix_covs))

    # --- PART 2: INTENSIVE & UNCONDITIONAL MARGIN (Pixel-level & Event-level) ---
    pixel_specs = [
        ("Baseline_Impacted_Orig", "base_dur", "base_pk", [("b_res_peak", "base_res"), ("b_rec_mean", "base_rec"), ("b_P90", "base_p90"), ("b_Ext6", "base_ext6")]),
        ("PureMet_Severe_Uncond", "sev_met_dur", "sev_met_pk", [("b_res_peak", "sev_met_res_peak"), ("b_res_mean", "sev_met_res_mean"), ("b_rec_mean", "sev_met_rec_mean"), ("b_P90", "sev_met_p90"), ("b_Ext6", "sev_met_ext6")]),
        ("PureMet_Severe_NegAnom", "sev_met_dur", "sev_met_pk", [("b_rec_mean", "sev_neg_rec_mean"), ("b_P90", "sev_neg_p90"), ("b_Ext6", "sev_neg_ext6")]),
        ("PureMet_Severe_Impacted", "sev_met_dur", "sev_met_pk", [("b_res_peak", "sev_imp_res_peak"), ("b_rec_mean", "sev_imp_rec_mean"), ("b_P90", "sev_imp_p90"), ("b_Ext6", "sev_imp_ext6")]),
        ("PureMet_All_Uncond", "all_met_dur", "all_met_pk", [("b_res_peak", "all_met_res_peak"), ("b_res_mean", "all_met_res_mean"), ("b_rec_mean", "all_met_rec_mean"), ("b_P90", "all_met_p90"), ("b_Ext6", "all_met_ext6")]),
    ]
    for s_name, c_dur, c_pk, targets in pixel_specs:
        for cov_lbl, extra in [("5Cov_ClimDrought", []), ("7Cov_PlusSoil", ["clay", "sand"])]:
            xcols = ["tau", "vpd", "tp", "ai", c_dur, c_pk] + extra
            for t_lbl, y_col in targets:
                _add("Part2_Intensive", "Pixel", s_name, "OLS_Cl5", cov_lbl, t_lbl, fit_ols_cluster(pix_df, y_col, xcols))

    # Event-level OLS & Logit(Ext6) on PureMet_Severe (Unconditional vs Impacted)
    for s_name, sub_e, rec_c, ext_c in [
        ("PureMet_Severe_Uncond", sev_ev, "rec_all", "ext6_all"),
        ("PureMet_Severe_NegAnom", sev_ev[np.isfinite(sev_ev["rec_neg"])], "rec_neg", "ext6_neg"),
        ("PureMet_Severe_Impacted", sev_ev[sev_ev["y_impact"] == 1], "rec_all", "ext6_all"),
    ]:
        for cov_lbl, extra in [("5Cov_ClimDrought", []), ("7Cov_PlusSoil", ["clay", "sand"])]:
            xcols = ["tau", "vpd", "tp", "ai", "dur", "peak_spei"] + extra
            _add("Part2_Intensive", "Event", s_name, "OLS_Cl5", cov_lbl, "b_res_peak", fit_ols_cluster(sub_e, "res_peak", xcols))
            _add("Part2_Intensive", "Event", s_name, "OLS_Cl5", cov_lbl, "b_res_mean", fit_ols_cluster(sub_e, "res_mean", xcols))
            _add("Part2_Intensive", "Event", s_name, "OLS_Cl5", cov_lbl, "b_rec_mean", fit_ols_cluster(sub_e, rec_c, xcols))
            _add("Part2_Intensive", "Event", s_name, "OLS_Cl5", cov_lbl, "b_Ext6_LPM", fit_ols_cluster(sub_e, ext_c, xcols))
            _add("Part2_Intensive", "Event", s_name, "Logit_Cl5", cov_lbl, "b_Ext6_Logit", fit_logit_cluster(sub_e, ext_c, xcols))

    out_df = pd.DataFrame(rows)
    out_csv = OUT_DIR / "r1_pure_met_drought_twopart.csv"
    out_df.to_csv(out_csv, index=False)
    logger.info("Saved %s (%d rows) | Peak RSS = %.1f MB", out_csv, len(out_df), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0)

    # Print key headline summary
    for _, r in out_df[(out_df["covariates"] == "5Cov_ClimDrought") & (out_df["level"] == "Pixel")].iterrows():
        logger.info("  %-14s | %-24s | %-18s | coef=%+.5f (SE=%.5f, p=%.2e, mean=%.3f)",
                    r["part"], r["sample"], r["target"], r["coef"], r["se_cl5"], r["p_cl5"], r["mean_y"])
    for _, r in out_df[(out_df["covariates"] == "5Cov_ClimDrought") & (out_df["part"] == "Part1_Extensive") & (out_df["level"] == "Event")].iterrows():
        logger.info("  %-14s | %-24s | %-10s | coef=%+.5f (OR=%.4f, p=%.2e, mean=%.3f)",
                    r["part"], r["sample"], r["model_type"], r["coef"], r["or_per_mo"], r["p_cl5"], r["mean_y"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
