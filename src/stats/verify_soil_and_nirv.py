#!/usr/bin/env python3
"""
Phase 3B-1: Soil Texture Covariate Control (SoilGrids clay_pct & sand_pct) and
Independent Pure-Optical MODIS NIRv Cross-Validation.

1. SoilGrids Texture Control:
   - Reads data/raw/soilgrids/soilgrids_texture_0p25.tif (Band 1: clay_pct, Band 2: sand_pct),
     flips latitude to ascending (-59.875..74.875), caches to /tmp/smm_nc_cache/.
   - Adds clay_pct & sand_pct into 5x5 deg (and 2x2 deg) spatial-cluster regressions
     and 2x2 deg spatial-block GBDT attribution over UNEP Pure Natural Drylands.
2. Pure-Optical MODIS NIRv Independent Validation:
   - Streams data/raw/modis_nirv/modis_nirv_2000_2024_0p25.tif (298 bands = 2000-03..2024-12),
     masks negative/NaN values, extracts detrended monthly z-score anomalies.
   - Runs identical severe/prolonged active-GS ecological drought pipeline + T_hydro/T_bio
     decomposition (with GLEAM SMrz), 6-bin gleam_root_tau summary, and 5x5 deg spatial-cluster
     regressions controlling for climate, drought severity, and soil texture.

Outputs:
  - outputs/tables/phase3b1_soil_and_nirv_checks.csv
  - outputs/tables/phase3b1_nirv_6bins.csv
  - outputs/logs/verify_soil_and_nirv.log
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
import rasterio
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
import statsmodels.api as sm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ALIGNED_NC = PROJECT_ROOT / "data" / "processed" / "global_phase2_aligned_0p25.nc"
METRICS_NC = PROJECT_ROOT / "data" / "processed" / "global_phase2_metrics_0p25.nc"
SOIL_TIF = PROJECT_ROOT / "data" / "raw" / "soilgrids" / "soilgrids_texture_0p25.tif"
NIRV_TIF = PROJECT_ROOT / "data" / "raw" / "modis_nirv" / "modis_nirv_2000_2024_0p25.tif"
CACHE_ROOT = Path("/tmp/smm_nc_cache")
SOIL_CACHE = CACHE_ROOT / "soilgrids_aligned_0p25.npz"

TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
LOG_PATH = PROJECT_ROOT / "outputs" / "logs" / "verify_soil_and_nirv.log"

AI_DRYLAND_THRESH = 0.65
CROP_NATURAL_MAX = 20.0
MIN_ANNUAL_GPP = 150.0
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
LAT_STRIP_SIZE = 30

BASE_COVS = ["mean_vpd", "mean_annual_tp", "aridity_index_oudin", "sev_dur_mean", "sev_peak_spei_mean"]
SOIL_COVS = BASE_COVS + ["clay_pct", "sand_pct"]


def setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("verify_soil_and_nirv")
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


def make_cluster_ids(lat: np.ndarray, lon: np.ndarray, deg: float) -> np.ndarray:
    return np.floor((lat + 90.0) / deg).astype(np.int64) * 10000 + np.floor((lon + 180.0) / deg).astype(np.int64)


def load_soilgrids(logger: logging.Logger) -> Tuple[np.ndarray, np.ndarray]:
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    with rasterio.open(SOIL_TIF) as src:
        clay = src.read(1).astype(np.float32)
        sand = src.read(2).astype(np.float32)
        if src.transform.e < 0:
            clay = clay[::-1, :].copy()
            sand = sand[::-1, :].copy()
    clay[(clay < 0) | (clay > 100)] = np.nan
    sand[(sand < 0) | (sand > 100)] = np.nan
    np.savez_compressed(SOIL_CACHE, clay_pct=clay, sand_pct=sand)
    logger.info("Loaded & cached SoilGrids (lat-ascending 540x1440) | clay p50=%.1f%% | sand p50=%.1f%%",
                float(np.nanmedian(clay)), float(np.nanmedian(sand)))
    return clay.astype(np.float64), sand.astype(np.float64)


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


def fit_cluster_reg(df: pd.DataFrame, tau_col: str, y_col: str, cov_cols: List[str]) -> Dict[str, float]:
    s = df.dropna(subset=[tau_col, y_col] + cov_cols).copy()
    s = s[(s[tau_col] > 0) & (s[tau_col] <= 36.0)]
    tau_c = s[tau_col].values - s[tau_col].mean()
    cm = s[cov_cols].values
    cz = (cm - cm.mean(axis=0, keepdims=True)) / np.maximum(cm.std(axis=0, ddof=1, keepdims=True), 1e-9)
    X = np.column_stack([np.ones(len(s)), tau_c, cz])
    y = s[y_col].values
    cl2 = make_cluster_ids(s["lat"].values, s["lon"].values, 2.0)
    cl5 = make_cluster_ids(s["lat"].values, s["lon"].values, 5.0)
    m = sm.OLS(y, X)
    r_hc3 = m.fit(cov_type="HC3")
    r_cl2 = m.fit(cov_type="cluster", cov_kwds={"groups": cl2})
    r_cl5 = m.fit(cov_type="cluster", cov_kwds={"groups": cl5})
    return {
        "n": int(len(s)),
        "n_cl5": int(len(np.unique(cl5))),
        "coef": float(r_hc3.params[1]),
        "se_cl5": float(r_cl5.bse[1]),
        "p_hc3": float(r_hc3.pvalues[1]),
        "p_cl2": float(r_cl2.pvalues[1]),
        "p_cl5": float(r_cl5.pvalues[1]),
        "r2": float(r_hc3.rsquared),
    }


def main() -> int:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(LOG_PATH)
    logger.info("Starting Step 3B-1: SoilGrids Texture Control + Pure-Optical MODIS NIRv Validation")

    clay_2d, sand_2d = load_soilgrids(logger)

    with nc4.Dataset(METRICS_NC, mode="r") as ds:
        lats = np.asarray(ds.variables["lat"][:], dtype=np.float64)
        lons = np.asarray(ds.variables["lon"][:], dtype=np.float64)
        n_lat, n_lon = len(lats), len(lons)

        mean_gpp = _read_2d(ds, "mean_annual_gpp")
        ai_oud = _read_2d(ds, "aridity_index_oudin")
        crop_pct = _read_2d(ds, "crop_pct")
        gleam_tau_2d = _read_2d(ds, "gleam_root_tau")

        dry_nat_2d = (
            np.isfinite(mean_gpp) & (mean_gpp >= MIN_ANNUAL_GPP)
            & np.isfinite(ai_oud) & (ai_oud < AI_DRYLAND_THRESH)
            & np.isfinite(crop_pct) & (crop_pct <= CROP_NATURAL_MAX)
        )
        vr, vc = np.where(dry_nat_2d)

        cols = [
            "gleam_root_tau", "sev_res_mean", "sev_rec_mean", "sev_rec_p90", "sev_ext6_frac",
            "sev_dur_mean", "sev_peak_spei_mean", "aridity_index_oudin", "mean_vpd",
            "mean_annual_tp", "gpp_trend", "gleam_et_trend",
        ]
        d = {
            "lat": lats[vr], "lon": lons[vc],
            "clay_pct": clay_2d[vr, vc], "sand_pct": sand_2d[vr, vc],
        }
        for c in cols:
            d[c] = _read_2d(ds, c)[vr, vc]

    df_gosif = pd.DataFrame(d)
    summary_rows: List[Dict[str, object]] = []

    # =========================================================================
    # PART A: SoilGrids Texture Control (5x5 deg Cluster Regressions & GBDT)
    # =========================================================================
    logger.info("=" * 106)
    logger.info("3B-1A: SOILGRIDS TEXTURE CONTROL (clay_pct, sand_pct) IN 5x5 DEG CLUSTER REGRESSIONS")
    logger.info("-" * 106)

    for spec_name, covs in (("GOSIF_Base_5Cov", BASE_COVS), ("GOSIF_Plus_SoilGrids_7Cov", SOIL_COVS)):
        for target in ("sev_res_mean", "sev_rec_mean", "sev_rec_p90", "sev_ext6_frac"):
            st = fit_cluster_reg(df_gosif, "gleam_root_tau", target, covs)
            summary_rows.append({"test": "SoilTexture_ClusterReg", "spec": spec_name, "target": target, **st})
            logger.info(
                "  %-28s | %-13s | n=%5d (c5=%3d) | b=%+.4f | p_cl2=%.1e | p_cl5=%.1e | R2=%.3f",
                spec_name, target, st["n"], st["n_cl5"], st["coef"], st["p_cl2"], st["p_cl5"], st["r2"],
            )

    # GBDT spatial-block permutation importance with SoilGrids added (9 features)
    logger.info("-" * 106)
    logger.info("3B-1A (cont.): GBDT SPATIAL-BLOCK ATTRIBUTION WITH SOILGRIDS TEXTURE (9 FEATURES)")
    gbdt_feats = [
        "gleam_root_tau", "mean_vpd", "aridity_index_oudin", "gleam_et_trend",
        "gpp_trend", "sev_dur_mean", "sev_peak_spei_mean", "clay_pct", "sand_pct",
    ]
    sub_ml = df_gosif.dropna(subset=gbdt_feats + ["sev_res_mean", "sev_rec_p90"]).copy()
    sub_ml = sub_ml[(sub_ml["gleam_root_tau"] > 0) & (sub_ml["gleam_root_tau"] <= 36.0)]
    cl2 = make_cluster_ids(sub_ml["lat"].values, sub_ml["lon"].values, 2.0)
    uniq_cl = np.unique(cl2)
    rng = np.random.default_rng(42)
    test_cl = set(rng.choice(uniq_cl, size=int(0.20 * len(uniq_cl)), replace=False))
    is_te = np.array([c in test_cl for c in cl2])
    X_tr, X_te = sub_ml.loc[~is_te, gbdt_feats].values, sub_ml.loc[is_te, gbdt_feats].values

    for target in ("sev_res_mean", "sev_rec_p90"):
        y_tr, y_te = sub_ml.loc[~is_te, target].values, sub_ml.loc[is_te, target].values
        mdl = HistGradientBoostingRegressor(max_iter=300, max_depth=6, learning_rate=0.05, min_samples_leaf=30, random_state=42)
        mdl.fit(X_tr, y_tr)
        r2_te = float(mdl.score(X_te, y_te))
        perm = permutation_importance(mdl, X_te, y_te, n_repeats=15, random_state=42, scoring="r2")
        imp_m = perm.importances_mean
        imp_sum = float(np.sum(np.maximum(imp_m, 0.0)))
        order = np.argsort(-imp_m)
        logger.info("  GBDT+SoilGrids Target=%-13s | Spatial-Block Test R2=%.3f", target, r2_te)
        for rk, fi in enumerate(order, 1):
            rel = 100.0 * max(imp_m[fi], 0.0) / max(imp_sum, 1e-9)
            logger.info("    #%d %-22s | dR2=%.4f (%5.1f%%)", rk, gbdt_feats[fi], imp_m[fi], rel)
            if gbdt_feats[fi] in ("gleam_root_tau", "clay_pct", "sand_pct"):
                summary_rows.append(
                    {"test": "GBDT_Plus_SoilGrids", "spec": f"rank_{rk}_{gbdt_feats[fi]}", "target": target,
                     "n": int(len(sub_ml)), "n_cl5": 0, "coef": float(imp_m[fi]), "se_cl5": rel,
                     "p_hc3": np.nan, "p_cl2": np.nan, "p_cl5": np.nan, "r2": r2_te}
                )

    # =========================================================================
    # PART B: Independent Pure-Optical MODIS NIRv Cross-Validation
    # =========================================================================
    logger.info("=" * 106)
    logger.info("3B-1B: PURE-OPTICAL MODIS NIRv INDEPENDENT CROSS-VALIDATION (UNEP Pure Natural Drylands)")
    logger.info("-" * 106)

    nirv_res_2d = np.full((n_lat, n_lon), np.nan, dtype=np.float32)
    nirv_rec_2d = np.full((n_lat, n_lon), np.nan, dtype=np.float32)
    nirv_p90_2d = np.full((n_lat, n_lon), np.nan, dtype=np.float32)
    nirv_ext6_2d = np.full((n_lat, n_lon), np.nan, dtype=np.float32)
    nirv_dur_2d = np.full((n_lat, n_lon), np.nan, dtype=np.float32)
    nirv_peak_2d = np.full((n_lat, n_lon), np.nan, dtype=np.float32)
    nirv_thyd_2d = np.full((n_lat, n_lon), np.nan, dtype=np.float32)
    nirv_tbio_2d = np.full((n_lat, n_lon), np.nan, dtype=np.float32)
    nirv_hsh_2d = np.full((n_lat, n_lon), np.nan, dtype=np.float32)

    with nc4.Dataset(ALIGNED_NC, mode="r") as dsa, rasterio.open(NIRV_TIF) as src_nirv:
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
        flip_nirv = src_nirv.transform.e < 0

        for r0 in range(0, n_lat, LAT_STRIP_SIZE):
            r1 = min(r0 + LAT_STRIP_SIZE, n_lat)
            st_mask = dry_nat_2d[r0:r1, :]
            if not st_mask.any():
                continue
            svr, svc = np.where(st_mask)
            gr = svr + r0

            # Active GS from GOSIF GPP climatology (identical to main analysis)
            gpp_s = _read_slice_f32(dsa.variables["gpp"], (slice(None), slice(r0, r1), slice(None)))
            gpp_v = gpp_s[:, svr, svc]
            del gpp_s
            clim_gpp = np.full((12, len(svr)), np.nan, dtype=np.float64)
            with np.errstate(invalid="ignore"):
                for mo in range(1, 13):
                    clim_gpp[mo - 1] = np.nanmean(gpp_v[months_full == mo], axis=0)
                gpp_pk = np.nanmax(clim_gpp, axis=0)
            gs_12n = np.isfinite(clim_gpp) & (clim_gpp >= GS_REL_PEAK_THRESH * gpp_pk[None, :]) & (clim_gpp >= GS_ABS_GPP_THRESH)
            del gpp_v

            # Read MODIS NIRv strip (flip rows if north-up)
            src_r0 = (n_lat - r1) if flip_nirv else r0
            win = rasterio.windows.Window(0, src_r0, n_lon, r1 - r0)
            nirv_s = src_nirv.read(window=win).astype(np.float32)  # (298, dlat, 1440)
            if flip_nirv:
                nirv_s = nirv_s[:, ::-1, :]
            nirv_nt = nirv_s[:, svr, svc].T
            del nirv_s
            nirv_nt[(nirv_nt < 0.0) | (~np.isfinite(nirv_nt))] = np.nan
            nirv_z = extract_zscore_2d(nirv_nt, months_c)
            del nirv_nt

            spei_s = _read_slice_f32(dsa.variables["spei3"], (slice(t0, None), slice(r0, r1), slice(None)))
            spei_nt = spei_s[:, svr, svc].T
            del spei_s

            sm_s = _read_slice_f32(dsa.variables["gleam_smrz"], (slice(t0, None), slice(r0, r1), slice(None)))
            sm_nt = sm_s[:, svr, svc].T
            del sm_s
            sm_z = extract_zscore_2d(sm_nt, months_c)
            del sm_nt

            for i in range(len(svr)):
                s = spei_nt[i]
                nz = nirv_z[i]
                sz = sm_z[i]
                if (np.isfinite(s).sum() < MIN_VALID_MONTHS) or (np.isfinite(nz).sum() < MIN_VALID_MONTHS):
                    continue
                gs_mo = gs_12n[:, i]
                if not gs_mo.any():
                    continue
                is_gs = gs_mo[mo0]
                has_sm = np.isfinite(sz).sum() >= MIN_VALID_MONTHS
                in_dr = np.isfinite(s) & (s < DROUGHT_SPEI_THRESH)

                res_l, rec_l, dur_l, pk_l, th_l, tb_l, hs_l = [], [], [], [], [], [], []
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
                        nw = nz[t_start : t_end + 1]
                        if not np.isfinite(nw).any():
                            continue
                        pk_rel = int(np.nanargmin(sw))
                        if not is_gs[t_start + pk_rel]:
                            continue
                        min_n = float(np.nanmin(nw))
                        if min_n >= STRESS_THRESH:
                            continue
                        pk_sp = float(sw[pk_rel])
                        if not ((dur >= SEVERE_MIN_DURATION) or (pk_sp < SEVERE_PEAK_SPEI)):
                            continue

                        met_end = -1
                        for k in range(t_end + 1, n_t):
                            if np.isfinite(s[k]) and (s[k] >= DROUGHT_END_SPEI_THRESH):
                                met_end = k
                                break

                        if met_end < 0:
                            t_tot = float(MAX_GS_RECOVERY)
                            t_hr = float(MAX_GS_RECOVERY) if has_sm else np.nan
                        else:
                            gc_n = 0
                            found = False
                            for k in range(met_end, n_t):
                                if not is_gs[k]:
                                    continue
                                if np.isfinite(nz[k]) and (nz[k] >= RECOVERY_THRESH):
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

                            if has_sm:
                                gc_h = 0
                                hf = False
                                for k in range(met_end, n_t):
                                    if not is_gs[k]:
                                        continue
                                    if np.isfinite(sz[k]) and (sz[k] >= RECOVERY_THRESH):
                                        t_hr = float(gc_h)
                                        hf = True
                                        break
                                    gc_h += 1
                                    if gc_h >= MAX_GS_RECOVERY:
                                        t_hr = float(MAX_GS_RECOVERY)
                                        hf = True
                                        break
                                if not hf:
                                    t_hr = float(min(gc_h, MAX_GS_RECOVERY))
                            else:
                                t_hr = np.nan

                        res_l.append(min_n)
                        rec_l.append(t_tot)
                        dur_l.append(float(dur))
                        pk_l.append(pk_sp)
                        if np.isfinite(t_hr):
                            th_eff = min(t_hr, t_tot)
                            tb_eff = max(0.0, t_tot - t_hr)
                            th_l.append(th_eff)
                            tb_l.append(tb_eff)
                            if t_tot > 0.0:
                                hs_l.append(th_eff / t_tot)
                    else:
                        t += 1

                if res_l:
                    rg, cg = int(gr[i]), int(svc[i])
                    ra = np.asarray(rec_l, dtype=np.float64)
                    nirv_res_2d[rg, cg] = np.float32(np.mean(res_l))
                    nirv_rec_2d[rg, cg] = np.float32(np.mean(ra))
                    nirv_p90_2d[rg, cg] = np.float32(np.percentile(ra, 90))
                    nirv_ext6_2d[rg, cg] = np.float32(np.mean(ra >= 6.0))
                    nirv_dur_2d[rg, cg] = np.float32(np.mean(dur_l))
                    nirv_peak_2d[rg, cg] = np.float32(np.mean(pk_l))
                    if th_l:
                        nirv_thyd_2d[rg, cg] = np.float32(np.mean(th_l))
                        nirv_tbio_2d[rg, cg] = np.float32(np.mean(tb_l))
                    if hs_l:
                        nirv_hsh_2d[rg, cg] = np.float32(np.mean(hs_l))

            del nirv_z, spei_nt, sm_z
            gc.collect()

    df_nirv = df_gosif[["lat", "lon", "gleam_root_tau", "mean_vpd", "mean_annual_tp", "aridity_index_oudin", "clay_pct", "sand_pct"]].copy()
    df_nirv["sev_res_mean"] = nirv_res_2d[vr, vc]
    df_nirv["sev_rec_mean"] = nirv_rec_2d[vr, vc]
    df_nirv["sev_rec_p90"] = nirv_p90_2d[vr, vc]
    df_nirv["sev_ext6_frac"] = nirv_ext6_2d[vr, vc]
    df_nirv["sev_dur_mean"] = nirv_dur_2d[vr, vc]
    df_nirv["sev_peak_spei_mean"] = nirv_peak_2d[vr, vc]
    df_nirv["t_hydro"] = nirv_thyd_2d[vr, vc]
    df_nirv["t_bio"] = nirv_tbio_2d[vr, vc]
    df_nirv["hydro_share"] = nirv_hsh_2d[vr, vc]

    # 6-bin table for MODIS NIRv
    sub_b = df_nirv.dropna(subset=["gleam_root_tau", "sev_res_mean", "sev_rec_mean", "sev_rec_p90", "sev_ext6_frac", "t_hydro", "t_bio"]).copy()
    sub_b = sub_b[(sub_b["gleam_root_tau"] > 0) & (sub_b["gleam_root_tau"] <= 36.0)]
    sub_b["bin6"] = pd.qcut(sub_b["gleam_root_tau"], q=6, labels=False, duplicates="drop")

    bin_rows = []
    for bid, g in sub_b.groupby("bin6"):
        row = {
            "bin": int(bid) + 1, "n_pixels": int(len(g)),
            "gleam_tau_mean": float(g["gleam_root_tau"].mean()),
            "nirv_res_mean": float(g["sev_res_mean"].mean()),
            "nirv_rec_mean": float(g["sev_rec_mean"].mean()),
            "nirv_p90_mean": float(g["sev_rec_p90"].mean()),
            "nirv_ext6_pct": float(100.0 * g["sev_ext6_frac"].mean()),
            "nirv_t_hydro": float(g["t_hydro"].mean()),
            "nirv_t_bio": float(g["t_bio"].mean()),
            "nirv_hydro_share_pct": float(100.0 * g["hydro_share"].mean()),
        }
        bin_rows.append(row)
        logger.info(
            "  NIRv Bin %d (tau=%5.2f, n=%5d) | Res=%+.3f | Rec=%.2f (Hyd=%.2f [%.0f%%], Bio=%.2f) | P90=%.2f | Ext6=%.1f%%",
            row["bin"], row["gleam_tau_mean"], row["n_pixels"], row["nirv_res_mean"],
            row["nirv_rec_mean"], row["nirv_t_hydro"], row["nirv_hydro_share_pct"],
            row["nirv_t_bio"], row["nirv_p90_mean"], row["nirv_ext6_pct"],
        )
    pd.DataFrame(bin_rows).to_csv(TABLE_DIR / "phase3b1_nirv_6bins.csv", index=False)

    # 5x5 deg spatial-cluster regressions for MODIS NIRv (5 covs & 7 covs with SoilGrids)
    for spec_name, covs in (("MODIS_NIRv_5Cov", BASE_COVS), ("MODIS_NIRv_Plus_SoilGrids_7Cov", SOIL_COVS)):
        for target in ("sev_res_mean", "sev_rec_mean", "sev_rec_p90", "sev_ext6_frac"):
            st = fit_cluster_reg(df_nirv, "gleam_root_tau", target, covs)
            summary_rows.append({"test": "NIRv_ClusterReg", "spec": spec_name, "target": target, **st})
            logger.info(
                "  %-30s | %-13s | n=%5d (c5=%3d) | b=%+.4f | p_cl2=%.1e | p_cl5=%.1e | R2=%.3f",
                spec_name, target, st["n"], st["n_cl5"], st["coef"], st["p_cl2"], st["p_cl5"], st["r2"],
            )

    pd.DataFrame(summary_rows).to_csv(TABLE_DIR / "phase3b1_soil_and_nirv_checks.csv", index=False)
    logger.info("=" * 106)
    logger.info("Step 3B-1 completed cleanly. Peak RSS = %.1f MB (%.2f GB) | Safe (<6 GB): %s",
                get_peak_mb(), get_peak_mb() / 1024.0, get_peak_mb() < 6144.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
