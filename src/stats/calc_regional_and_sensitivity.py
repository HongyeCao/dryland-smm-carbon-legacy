#!/usr/bin/env python3
"""
Phase 3B-2: 6 Canonical Global Dryland Regions Breakdown, Multi-Dimensional Sensitivity
Matrix, and GBDT Single-Variable Shapley (SHAP) Dependence Sample Export.

1. 6 Canonical Dryland Regions (UNEP Pure Natural Drylands, crop_pct <= 20%):
   Western North America, South America Drylands, Sahel & North Africa, Southern Africa,
   Central & East Asia / Loess Plateau, Australia.
   Reports double-edged slopes (2x2 deg cluster SEs), 2000-2024 Pg C carbon ledger,
   compound ratchet ratio, and 1980-2024 45-yr delta_tau.
   -> outputs/tables/phase3b2_regional_obs_summary.csv

2. Multi-Dimensional Sensitivity Matrix (5x5 deg Spatial-Cluster SEs):
   Cross-tests:
     - 3 drought intensity thresholds (SPEI-3 < -1.0, -1.5, -2.0)
     - 2 recovery thresholds (0.0 SD, -0.25 SD)
     - 3 cropland masks (All drylands, crop_pct <= 20%, crop_pct == 0%)
     - 2 aridity definitions (Oudin AI < 0.65 vs. ERA5-Land AI < 0.65)
   -> outputs/tables/phase3b2_sensitivity_matrix.csv

3. GBDT Shapley (SHAP) Dependence Samples (with SoilGrids clay_pct & sand_pct):
   Computes unbiased Monte Carlo Shapley values (M = 64 permutations, exact additivity)
   for 10,000 sampled UNEP pure natural dryland pixels across all 9 features for both
   Resistance (sev_res_mean) and P90 Recovery Lag (sev_rec_p90).
   -> data/processed/phase3b2_gbdt_shap_samples.npz
"""

from __future__ import annotations

import gc
import logging
import resource
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import netCDF4 as nc4
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
import statsmodels.api as sm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ALIGNED_NC = PROJECT_ROOT / "data" / "processed" / "global_phase2_aligned_0p25.nc"
METRICS_NC = PROJECT_ROOT / "data" / "processed" / "global_phase2_metrics_0p25.nc"
MECH_NC = PROJECT_ROOT / "data" / "processed" / "global_phase2b_mechanism_carbon_0p25.nc"
EVO_NC = PROJECT_ROOT / "data" / "processed" / "global_phase2b_gleam_45yr_evolution_0p25.nc"
SOIL_CACHE = Path("/tmp/smm_nc_cache/soilgrids_aligned_0p25.npz")
SHAP_OUT = PROJECT_ROOT / "data" / "processed" / "phase3b2_gbdt_shap_samples.npz"

TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
LOG_PATH = PROJECT_ROOT / "outputs" / "logs" / "calc_regional_and_sensitivity.log"

MIN_ANNUAL_GPP = 150.0
AI_DRYLAND_THRESH = 0.65
CROP_NATURAL_MAX = 20.0
GS_REL_PEAK_THRESH = 0.20
GS_ABS_GPP_THRESH = 10.0
DROUGHT_MIN_MONTHS = 2
DROUGHT_END_SPEI_THRESH = -0.5
STRESS_THRESH = -0.5
MAX_GS_RECOVERY = 24
SEVERE_MIN_DURATION = 4
SEVERE_PEAK_SPEI = -1.5
MIN_VALID_MONTHS = 36
LAT_STRIP_SIZE = 30
EARTH_RADIUS_M = 6371000.0

REGIONS: List[Tuple[str, float, float, float, float]] = [
    ("Western North America", 20.0, 55.0, -128.0, -95.0),
    ("South America Drylands", -55.0, -5.0, -82.0, -34.0),
    ("Sahel & North Africa", 5.0, 37.0, -18.0, 52.0),
    ("Southern Africa", -35.0, -10.0, 10.0, 42.0),
    ("Central & East Asia / Loess Plateau", 28.0, 55.0, 45.0, 128.0),
    ("Australia", -40.0, -10.0, 112.0, 155.0),
]

BASE_COVS = ["mean_vpd", "mean_annual_tp", "aridity_index_oudin", "sev_dur_mean", "sev_peak_spei_mean"]


def setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("calc_regional_and_sensitivity")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(log_path, mode="w", encoding="utf-8")):
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


def get_peak_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _read_2d(ds: nc4.Dataset, name: str) -> np.ndarray:
    raw = ds.variables[name][:, :]
    return np.ma.filled(raw, np.nan).astype(np.float64) if np.ma.isMaskedArray(raw) else np.asarray(raw, dtype=np.float64)


def _read_slice_f32(var: nc4.Variable, sl: Tuple) -> np.ndarray:
    raw = var[sl]
    return np.ma.filled(raw, np.nan).astype(np.float32) if np.ma.isMaskedArray(raw) else np.asarray(raw, dtype=np.float32)


def compute_pixel_area_m2(lats_deg: np.ndarray, dlat: float = 0.25, dlon: float = 0.25) -> np.ndarray:
    lat_s = np.deg2rad(lats_deg - dlat / 2.0)
    lat_n = np.deg2rad(lats_deg + dlat / 2.0)
    return (EARTH_RADIUS_M ** 2) * np.deg2rad(dlon) * np.abs(np.sin(lat_n) - np.sin(lat_s))


def make_cluster_ids(lat: np.ndarray, lon: np.ndarray, deg: float) -> np.ndarray:
    return np.floor((lat + 90.0) / deg).astype(np.int64) * 10000 + np.floor((lon + 180.0) / deg).astype(np.int64)


def fit_cluster(df: pd.DataFrame, tau_col: str, y_col: str, cov_cols: List[str], deg: float = 5.0) -> Tuple[float, float, int]:
    s = df.dropna(subset=[tau_col, y_col] + cov_cols).copy()
    s = s[(s[tau_col] > 0) & (s[tau_col] <= 36.0)]
    if len(s) < 60:
        return np.nan, np.nan, int(len(s))
    tau_c = s[tau_col].values - s[tau_col].mean()
    cm = s[cov_cols].values
    cz = (cm - cm.mean(axis=0, keepdims=True)) / np.maximum(cm.std(axis=0, ddof=1, keepdims=True), 1e-9)
    X = np.column_stack([np.ones(len(s)), tau_c, cz])
    cl = make_cluster_ids(s["lat"].values, s["lon"].values, deg)
    res = sm.OLS(s[y_col].values, X).fit(cov_type="cluster", cov_kwds={"groups": cl})
    return float(res.params[1]), float(res.pvalues[1]), int(len(s))


def extract_zscore_2d(arr_nt: np.ndarray, months_1d: np.ndarray) -> np.ndarray:
    n_pix, n_t = arr_nt.shape
    if n_pix == 0:
        return np.empty((0, n_t), dtype=np.float32)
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


def compute_mc_shapley(
    model: HistGradientBoostingRegressor,
    X_sample: np.ndarray,
    X_bg: np.ndarray,
    n_perm: int = 64,
    seed: int = 42,
) -> np.ndarray:
    """
    Fast vectorized Monte Carlo Shapley values (unbiased, exact additivity)
    for shape (N_sample, P) using background reference pool X_bg.
    """
    rng = np.random.default_rng(seed)
    n_s, p = X_sample.shape
    n_bg = X_bg.shape[0]
    shap_vals = np.zeros((n_s, p), dtype=np.float64)

    for _ in range(n_perm):
        perm = rng.permutation(p)
        bg_idx = rng.integers(0, n_bg, size=n_s)
        X_curr = X_bg[bg_idx].copy()
        prev_pred = model.predict(X_curr)
        for feat in perm:
            X_curr[:, feat] = X_sample[:, feat]
            new_pred = model.predict(X_curr)
            shap_vals[:, feat] += (new_pred - prev_pred)
            prev_pred = new_pred

    shap_vals /= float(n_perm)
    return shap_vals.astype(np.float32)


def main() -> int:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(LOG_PATH)
    logger.info("Starting Step 3B-2: 6 Dryland Regions + Multi-Dim Sensitivity Matrix + SHAP Export")

    with nc4.Dataset(METRICS_NC, mode="r") as dsm, nc4.Dataset(MECH_NC, mode="r") as dsc, nc4.Dataset(EVO_NC, mode="r") as dse, nc4.Dataset(ALIGNED_NC, mode="r") as dsa:
        lats = np.asarray(dsm.variables["lat"][:], dtype=np.float64)
        lons = np.asarray(dsm.variables["lon"][:], dtype=np.float64)
        n_lat, n_lon = len(lats), len(lons)
        area_2d = np.broadcast_to(compute_pixel_area_m2(lats)[:, None], (n_lat, n_lon))
        cos_2d = np.broadcast_to(np.cos(np.deg2rad(lats))[:, None], (n_lat, n_lon))
        lat_2d = np.broadcast_to(lats[:, None], (n_lat, n_lon))
        lon_2d = np.broadcast_to(lons[None, :], (n_lat, n_lon))

        mean_gpp = _read_2d(dsm, "mean_annual_gpp")
        ai_oud = _read_2d(dsm, "aridity_index_oudin")
        ai_era5 = _read_2d(dsa, "aridity_index")
        crop_pct = _read_2d(dsm, "crop_pct")
        gleam_tau = _read_2d(dsm, "gleam_root_tau")
        sev_res = _read_2d(dsm, "sev_res_mean")
        sev_rec = _read_2d(dsm, "sev_rec_mean")
        sev_p90 = _read_2d(dsm, "sev_rec_p90")
        sev_ext6 = _read_2d(dsm, "sev_ext6_frac")
        sev_dur = _read_2d(dsm, "sev_dur_mean")
        sev_peak = _read_2d(dsm, "sev_peak_spei_mean")
        mean_vpd = _read_2d(dsm, "mean_vpd")
        mean_tp = _read_2d(dsm, "mean_annual_tp")
        gpp_tr = _read_2d(dsm, "gpp_trend")
        et_tr = _read_2d(dsm, "gleam_et_trend")

        t_hyd = _read_2d(dsc, "sev_t_hydro_mean")
        t_bio = _read_2d(dsc, "sev_t_bio_mean")
        h_sh = _read_2d(dsc, "sev_hydro_share")
        c_dur_25 = _read_2d(dsc, "c_dur_total_25yr")
        c_rec_25 = _read_2d(dsc, "c_rec_total_25yr")
        comp_frac = _read_2d(dsc, "compound_frac")
        dtau_45 = _read_2d(dse, "delta_tau")
        dtau_p = _read_2d(dse, "delta_tau_p")

    # =========================================================================
    # PART A: 6 Canonical Global Dryland Regions (UNEP Pure Natural Drylands)
    # =========================================================================
    logger.info("=" * 106)
    logger.info("3B-2A: 6 CANONICAL GLOBAL DRYLAND REGIONS (UNEP Pure Natural Drylands, crop_pct <= 20%%)")
    logger.info("-" * 106)

    dry_nat_2d = (
        np.isfinite(mean_gpp) & (mean_gpp >= MIN_ANNUAL_GPP)
        & np.isfinite(ai_oud) & (ai_oud < AI_DRYLAND_THRESH)
        & np.isfinite(crop_pct) & (crop_pct <= CROP_NATURAL_MAX)
    )

    reg_rows = []
    for rname, la0, la1, lo0, lo1 in REGIONS:
        rmask = dry_nat_2d & (lat_2d >= la0) & (lat_2d <= la1) & (lon_2d >= lo0) & (lon_2d <= lo1)
        rr, rc = np.where(rmask)
        rdf = pd.DataFrame({
            "lat": lats[rr], "lon": lons[rc], "area_m2": area_2d[rr, rc], "cos_lat": cos_2d[rr, rc],
            "gleam_root_tau": gleam_tau[rr, rc], "sev_res_mean": sev_res[rr, rc],
            "sev_rec_mean": sev_rec[rr, rc], "sev_rec_p90": sev_p90[rr, rc],
            "sev_ext6_frac": sev_ext6[rr, rc], "sev_dur_mean": sev_dur[rr, rc],
            "sev_peak_spei_mean": sev_peak[rr, rc], "mean_vpd": mean_vpd[rr, rc],
            "mean_annual_tp": mean_tp[rr, rc], "aridity_index_oudin": ai_oud[rr, rc],
            "t_hydro": t_hyd[rr, rc], "t_bio": t_bio[rr, rc], "h_sh": h_sh[rr, rc],
            "c_dur_25": c_dur_25[rr, rc], "c_rec_25": c_rec_25[rr, rc],
            "comp_frac": comp_frac[rr, rc], "dtau_45": dtau_45[rr, rc], "dtau_p": dtau_p[rr, rc],
        })

        b_res, p_res, n_reg = fit_cluster(rdf, "gleam_root_tau", "sev_res_mean", BASE_COVS, deg=2.0)
        b_p90, p_p90, _ = fit_cluster(rdf, "gleam_root_tau", "sev_rec_p90", BASE_COVS, deg=2.0)

        c_dur_pg = float(np.nansum(rdf["c_dur_25"].values * rdf["area_m2"].values) / 1e15)
        c_rec_pg = float(np.nansum(rdf["c_rec_25"].values * rdf["area_m2"].values) / 1e15)
        c_tot_pg = c_dur_pg + c_rec_pg
        leg_pct = 100.0 * c_rec_pg / max(c_tot_pg, 1e-9)

        ev_v = rdf.dropna(subset=["dtau_45", "dtau_p"])
        w = ev_v["cos_lat"].values
        wsum = float(w.sum()) if len(w) > 0 else 1.0
        dt_wmean = float(np.average(ev_v["dtau_45"].values, weights=w)) if len(w) > 0 else np.nan
        area_inc = 100.0 * float(w[ev_v["dtau_45"].values > 0].sum()) / wsum if len(w) > 0 else np.nan
        area_sig_inc = 100.0 * float(w[(ev_v["dtau_45"].values > 0) & (ev_v["dtau_p"].values < 0.05)].sum()) / wsum if len(w) > 0 else np.nan

        row = {
            "region": rname, "n_pixels": int(len(rdf)), "n_reg_valid": int(n_reg),
            "gleam_tau_med": float(rdf["gleam_root_tau"].median()),
            "p90_rec_mean": float(rdf["sev_rec_p90"].mean()),
            "ext6_pct": float(100.0 * rdf["sev_ext6_frac"].mean()),
            "t_hydro_mean": float(rdf["t_hydro"].mean()),
            "t_bio_mean": float(rdf["t_bio"].mean()),
            "hydro_share_pct": float(100.0 * rdf["h_sh"].mean()),
            "b_res_cl2": b_res, "p_res_cl2": p_res,
            "b_p90_cl2": b_p90, "p_p90_cl2": p_p90,
            "c_dur_PgC": c_dur_pg, "c_rec_PgC": c_rec_pg, "c_tot_PgC": c_tot_pg,
            "legacy_carbon_pct": leg_pct,
            "compound_frac_pct": float(100.0 * rdf["comp_frac"].mean()),
            "delta_tau_45yr_wmean": dt_wmean,
            "area_tau_inc_pct": area_inc,
            "area_tau_sig_inc_pct": area_sig_inc,
        }
        reg_rows.append(row)
        logger.info(
            "  %-35s (n=%5d) | tau=%4.2f | P90=%4.2f Ext6=%4.1f%% | b_res=%+.4f(p=%.1e) b_p90=%+.3f(p=%.1e) | C_tot=%5.2f PgC (Leg=%4.1f%%) | dTau45=%+.2f (sig+=%4.1f%%)",
            rname, row["n_pixels"], row["gleam_tau_med"], row["p90_rec_mean"], row["ext6_pct"],
            b_res, p_res, b_p90, p_p90, c_tot_pg, leg_pct, dt_wmean, area_sig_inc,
        )
    pd.DataFrame(reg_rows).to_csv(TABLE_DIR / "phase3b2_regional_obs_summary.csv", index=False)
    if "--part-a-only" in sys.argv:
        logger.info("Part A only requested; updated phase3b2_regional_obs_summary.csv cleanly.")
        return 0

    # =========================================================================
    # PART B: Multi-Dimensional Sensitivity Matrix (5x5 deg Spatial-Cluster SEs)
    # =========================================================================
    logger.info("=" * 106)
    logger.info("3B-2B: MULTI-DIMENSIONAL SENSITIVITY MATRIX (SPEI-3 x Recovery x Cropland x Aridity)")
    logger.info("-" * 106)

    # Compute 4 event-definition variants in ONE streaming pass over union of Oudin & ERA5 drylands (GPP >= 150)
    union_dry = np.isfinite(mean_gpp) & (mean_gpp >= MIN_ANNUAL_GPP) & (
        (np.isfinite(ai_oud) & (ai_oud < AI_DRYLAND_THRESH)) | (np.isfinite(ai_era5) & (ai_era5 < AI_DRYLAND_THRESH))
    )
    variants = [
        ("SPEI_lt_1p0_Rec_0p00", -1.0, 0.0),
        ("SPEI_lt_1p5_Rec_0p00", -1.5, 0.0),
        ("SPEI_lt_2p0_Rec_0p00", -2.0, 0.0),
        ("SPEI_lt_1p0_Rec_m0p25", -1.0, -0.25),
    ]
    v_maps = {
        vname: {k: np.full((n_lat, n_lon), np.nan, dtype=np.float32) for k in ("res", "rec", "p90", "ext6", "dur", "peak")}
        for vname, _, _ in variants
    }

    with nc4.Dataset(ALIGNED_NC, mode="r") as dsa:
        time_raw = nc4.num2date(
            dsa.variables["time"][:],
            units=dsa.variables["time"].units,
            calendar=getattr(dsa.variables["time"], "calendar", "standard"),
        )
        times_full = pd.to_datetime([t.strftime("%Y-%m-%d") for t in time_raw])
        months_full = times_full.month.values
        t0 = int(np.where(times_full >= pd.Timestamp("2000-03-01"))[0][0])
        months_c = months_full[t0:]
        mo0 = months_c - 1
        n_t = len(months_c)

        for r0 in range(0, n_lat, LAT_STRIP_SIZE):
            r1 = min(r0 + LAT_STRIP_SIZE, n_lat)
            st_m = union_dry[r0:r1, :]
            if not st_m.any():
                continue
            svr, svc = np.where(st_m)
            gr = svr + r0

            gpp_s = _read_slice_f32(dsa.variables["gpp"], (slice(None), slice(r0, r1), slice(None)))
            gpp_v = gpp_s[:, svr, svc]
            del gpp_s
            clim_gpp = np.full((12, len(svr)), np.nan, dtype=np.float64)
            with np.errstate(invalid="ignore"):
                for mo in range(1, 13):
                    clim_gpp[mo - 1] = np.nanmean(gpp_v[months_full == mo], axis=0)
                gpp_pk = np.nanmax(clim_gpp, axis=0)
            gs_12n = np.isfinite(clim_gpp) & (clim_gpp >= GS_REL_PEAK_THRESH * gpp_pk[None, :]) & (clim_gpp >= GS_ABS_GPP_THRESH)
            gpp_z = extract_zscore_2d(gpp_v[t0:].T, months_c)
            del gpp_v

            spei_s = _read_slice_f32(dsa.variables["spei3"], (slice(t0, None), slice(r0, r1), slice(None)))
            spei_nt = spei_s[:, svr, svc].T
            del spei_s

            for i in range(len(svr)):
                s = spei_nt[i]
                gz = gpp_z[i]
                if (np.isfinite(s).sum() < MIN_VALID_MONTHS) or (np.isfinite(gz).sum() < MIN_VALID_MONTHS):
                    continue
                gs_mo = gs_12n[:, i]
                if not gs_mo.any():
                    continue
                is_gs = gs_mo[mo0]
                rg, cg = int(gr[i]), int(svc[i])

                for vname, sp_th, rec_th in variants:
                    in_dr = np.isfinite(s) & (s < sp_th)
                    res_l, rec_l, dur_l, pk_l = [], [], [], []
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
                            sw = s[t_start : t_end + 1]
                            gw = gz[t_start : t_end + 1]
                            if not np.isfinite(gw).any():
                                continue
                            pk_rel = int(np.nanargmin(sw))
                            if not is_gs[t_start + pk_rel]:
                                continue
                            min_g = float(np.nanmin(gw))
                            if min_g >= STRESS_THRESH:
                                continue
                            pk_sp = float(sw[pk_rel])
                            # For -1.0 threshold keep severe/prolonged filter; for -1.5/-2.0 all runs are already severe
                            if sp_th == -1.0 and not ((dur >= SEVERE_MIN_DURATION) or (pk_sp < SEVERE_PEAK_SPEI)):
                                continue

                            met_end = -1
                            for k in range(t_end + 1, n_t):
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
                                    if np.isfinite(gz[k]) and (gz[k] >= rec_th):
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

                            res_l.append(min_g)
                            rec_l.append(t_tot)
                            dur_l.append(float(dur))
                            pk_l.append(pk_sp)
                        else:
                            t += 1

                    if res_l:
                        ra = np.asarray(rec_l, dtype=np.float64)
                        v_maps[vname]["res"][rg, cg] = np.float32(np.mean(res_l))
                        v_maps[vname]["rec"][rg, cg] = np.float32(np.mean(ra))
                        v_maps[vname]["p90"][rg, cg] = np.float32(np.percentile(ra, 90))
                        v_maps[vname]["ext6"][rg, cg] = np.float32(np.mean(ra >= 6.0))
                        v_maps[vname]["dur"][rg, cg] = np.float32(np.mean(dur_l))
                        v_maps[vname]["peak"][rg, cg] = np.float32(np.mean(pk_l))

            del gpp_z, spei_nt
            gc.collect()

    # Evaluate sensitivity rows (5x5 deg spatial-cluster SEs)
    sens_specs = [
        ("Baseline (Oudin AI, crop<=20%, SPEI<-1.0, Rec>=0)", "SPEI_lt_1p0_Rec_0p00", "oudin", "crop_le_20"),
        ("Drought Threshold: SPEI-3 < -1.5", "SPEI_lt_1p5_Rec_0p00", "oudin", "crop_le_20"),
        ("Drought Threshold: SPEI-3 < -2.0", "SPEI_lt_2p0_Rec_0p00", "oudin", "crop_le_20"),
        ("Recovery Threshold: GPP >= -0.25 SD", "SPEI_lt_1p0_Rec_m0p25", "oudin", "crop_le_20"),
        ("Cropland Mask: All Drylands (incl. crops)", "SPEI_lt_1p0_Rec_0p00", "oudin", "all"),
        ("Cropland Mask: Strict Pristine (crop == 0%)", "SPEI_lt_1p0_Rec_0p00", "oudin", "crop_eq_0"),
        ("Aridity Boundary: ERA5-Land AI < 0.65", "SPEI_lt_1p0_Rec_0p00", "era5", "crop_le_20"),
    ]
    sens_rows = []
    for label, vname, ai_mode, cr_mode in sens_specs:
        ai_arr = ai_oud if ai_mode == "oudin" else ai_era5
        m = np.isfinite(mean_gpp) & (mean_gpp >= MIN_ANNUAL_GPP) & np.isfinite(ai_arr) & (ai_arr < AI_DRYLAND_THRESH)
        if cr_mode == "crop_le_20":
            m &= np.isfinite(crop_pct) & (crop_pct <= 20.0)
        elif cr_mode == "crop_eq_0":
            m &= np.isfinite(crop_pct) & (crop_pct == 0.0)
        rr, rc = np.where(m)
        sdf = pd.DataFrame({
            "lat": lats[rr], "lon": lons[rc], "gleam_root_tau": gleam_tau[rr, rc],
            "res": v_maps[vname]["res"][rr, rc], "rec": v_maps[vname]["rec"][rr, rc],
            "p90": v_maps[vname]["p90"][rr, rc], "ext6": v_maps[vname]["ext6"][rr, rc],
            "dur": v_maps[vname]["dur"][rr, rc], "peak": v_maps[vname]["peak"][rr, rc],
            "mean_vpd": mean_vpd[rr, rc], "mean_annual_tp": mean_tp[rr, rc], "ai": ai_arr[rr, rc],
        })
        covs_s = ["mean_vpd", "mean_annual_tp", "ai", "dur", "peak"]
        b_res, p_res, n_s = fit_cluster(sdf, "gleam_root_tau", "res", covs_s, deg=5.0)
        b_p90, p_p90, _ = fit_cluster(sdf, "gleam_root_tau", "p90", covs_s, deg=5.0)
        b_ex6, p_ex6, _ = fit_cluster(sdf, "gleam_root_tau", "ext6", covs_s, deg=5.0)
        row = {
            "sensitivity_case": label, "n_pixels": int(n_s),
            "p90_mean": float(sdf["p90"].mean()), "ext6_pct": float(100.0 * sdf["ext6"].mean()),
            "b_res_cl5": b_res, "p_res_cl5": p_res,
            "b_p90_cl5": b_p90, "p_p90_cl5": p_p90,
            "b_ext6_cl5": b_ex6, "p_ext6_cl5": p_ex6,
        }
        sens_rows.append(row)
        logger.info(
            "  %-46s | n=%6d | P90=%4.2f Ext6=%4.1f%% | b_res=%+.4f(p5=%.1e) | b_p90=%+.3f(p5=%.1e) | b_ex6=%+.4f(p5=%.1e)",
            label, n_s, row["p90_mean"], row["ext6_pct"], b_res, p_res, b_p90, p_p90, b_ex6, p_ex6,
        )
    pd.DataFrame(sens_rows).to_csv(TABLE_DIR / "phase3b2_sensitivity_matrix.csv", index=False)

    # =========================================================================
    # PART C: GBDT Single-Variable Shapley (SHAP) Dependence Samples (10,000 pix)
    # =========================================================================
    logger.info("=" * 106)
    logger.info("3B-2C: COMPUTING UNBIASED MONTE CARLO SHAPLEY VALUES (N=10,000, M=64 PERMS, 9 FEATURES)")
    soil_npz = np.load(SOIL_CACHE)
    clay_2d, sand_2d = soil_npz["clay_pct"].astype(np.float64), soil_npz["sand_pct"].astype(np.float64)

    rr, rc = np.where(dry_nat_2d)
    feat_names = [
        "gleam_root_tau", "mean_vpd", "aridity_index_oudin", "gleam_et_trend",
        "gpp_trend", "sev_dur_mean", "sev_peak_spei_mean", "clay_pct", "sand_pct",
    ]
    df_sh = pd.DataFrame({
        "lat": lats[rr], "lon": lons[rc],
        "gleam_root_tau": gleam_tau[rr, rc], "mean_vpd": mean_vpd[rr, rc],
        "aridity_index_oudin": ai_oud[rr, rc], "gleam_et_trend": et_tr[rr, rc],
        "gpp_trend": gpp_tr[rr, rc], "sev_dur_mean": sev_dur[rr, rc],
        "sev_peak_spei_mean": sev_peak[rr, rc], "clay_pct": clay_2d[rr, rc],
        "sand_pct": sand_2d[rr, rc], "sev_res_mean": sev_res[rr, rc], "sev_rec_p90": sev_p90[rr, rc],
    }).dropna()
    df_sh = df_sh[(df_sh["gleam_root_tau"] > 0) & (df_sh["gleam_root_tau"] <= 36.0)].reset_index(drop=True)

    cl2 = make_cluster_ids(df_sh["lat"].values, df_sh["lon"].values, 2.0)
    uniq_cl = np.unique(cl2)
    rng = np.random.default_rng(42)
    test_cl = set(rng.choice(uniq_cl, size=int(0.20 * len(uniq_cl)), replace=False))
    is_te = np.array([c in test_cl for c in cl2])

    X_all = df_sh[feat_names].values.astype(np.float32)
    X_tr = X_all[~is_te]
    n_samp = min(10000, len(df_sh))
    samp_idx = rng.choice(len(df_sh), size=n_samp, replace=False)
    X_samp = X_all[samp_idx]
    bg_idx = rng.choice(len(X_tr), size=min(4000, len(X_tr)), replace=False)
    X_bg = X_tr[bg_idx]

    mdl_res = HistGradientBoostingRegressor(max_iter=300, max_depth=6, learning_rate=0.05, min_samples_leaf=30, random_state=42)
    mdl_res.fit(X_tr, df_sh.loc[~is_te, "sev_res_mean"].values)
    shap_res = compute_mc_shapley(mdl_res, X_samp, X_bg, n_perm=64, seed=42)

    mdl_p90 = HistGradientBoostingRegressor(max_iter=300, max_depth=6, learning_rate=0.05, min_samples_leaf=30, random_state=42)
    mdl_p90.fit(X_tr, df_sh.loc[~is_te, "sev_rec_p90"].values)
    shap_p90 = compute_mc_shapley(mdl_p90, X_samp, X_bg, n_perm=64, seed=43)

    np.savez_compressed(
        SHAP_OUT,
        feature_names=np.array(feat_names),
        X_sample=X_samp,
        shap_res=shap_res,
        shap_p90=shap_p90,
        y_res=df_sh.loc[samp_idx, "sev_res_mean"].values.astype(np.float32),
        y_p90=df_sh.loc[samp_idx, "sev_rec_p90"].values.astype(np.float32),
    )
    mean_abs_p90 = np.mean(np.abs(shap_p90), axis=0)
    logger.info("Saved SHAP samples (%d pixels x %d features) to %s (%.2f MB)",
                n_samp, len(feat_names), SHAP_OUT, SHAP_OUT.stat().st_size / (1024 * 1024))
    for fn, mv in sorted(zip(feat_names, mean_abs_p90), key=lambda z: -z[1]):
        logger.info("  Mean |SHAP| (P90 lag) | %-22s = %.4f GS months", fn, float(mv))

    logger.info("=" * 106)
    logger.info("Step 3B-2 completed cleanly. Peak RSS = %.1f MB (%.2f GB) | Safe (<6 GB): %s",
                get_peak_mb(), get_peak_mb() / 1024.0, get_peak_mb() < 6144.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
