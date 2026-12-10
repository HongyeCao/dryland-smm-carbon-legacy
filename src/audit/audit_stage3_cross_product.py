#!/usr/bin/env python3
"""
P0-3 Audit (Stage 3): GLEAM v4.3a vs. ERA5-Land Soil Moisture Memory Cross-Product Validation
within Target UNEP Pure Natural Drylands.

Strict isolation:
  - Reads only from data/processed/, data/raw/soilgrids/, data/raw/modis_nirv/ (never modifies them).
  - Writes all outputs strictly to outputs/audit_p0/:
      * stage3_gleam_vs_era5_dryland_corr.csv
      * stage3_era5_independent_regressions.csv
      * stage3_era5_6bin_profiles.csv
      * stage3_audit_diagnostics.json
      * stage3_cross_product.log

Part 1: Correlation & Discrepancy Diagnosis
  - Compares GLEAM v4.3a SMrz (gleam_root_tau) vs ERA5-Land swvl_root (root_tau, root_tau_exp6),
    swvl1 (shallow_tau, 0-7 cm), and swvl4 (deep4_tau, 100-289 cm) strictly within UNEP pure
    natural drylands (n=36,113 & permafrost-masked T2m > 273.15 K, tau <= 24 mo).
  - Stratified by: Aridity zone (Arid / Semi-arid / Dry sub-humid), PFT (Forest / Shrubland /
    Savanna / Grassland), and 6 dryland continents.
  - Technical root-cause diagnosis: raw lag-1 r1 vs nonlinear tau, AR(1) p<0.05 filtering
    mismatch, truncation ceilings, and physical/environmental correlates of (ERA5_tau - GLEAM_tau).

Part 2: Independent Double-Edged Regressions & 6-Bin Profiles using ERA5-Land SMM
  - Replaces predictor completely with ERA5-Land root_tau and root_tau_exp6 (plus shallow_tau
    and GLEAM baseline for side-by-side comparison).
  - Runs on BOTH GOSIF GPP and pure-optical MODIS NIRv across identical natural dryland pixels
    (and valid intersection + permafrost-masked subset), with 5x5 deg spatial-cluster SEs
    controlling for 5 climate/drought covariates and 7 (+SoilGrids) covariates.
"""

from __future__ import annotations

import gc
import json
import logging
import resource
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import netCDF4 as nc4
import numpy as np
import pandas as pd
import rasterio
from scipy import stats
import statsmodels.api as sm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ALIGNED_NC = PROJECT_ROOT / "data" / "processed" / "global_phase2_aligned_0p25.nc"
METRICS_NC = PROJECT_ROOT / "data" / "processed" / "global_phase2_metrics_0p25.nc"
SOIL_TIF = PROJECT_ROOT / "data" / "raw" / "soilgrids" / "soilgrids_texture_0p25.tif"
NIRV_TIF = PROJECT_ROOT / "data" / "raw" / "modis_nirv" / "modis_nirv_2000_2024_0p25.tif"
AUDIT_DIR = PROJECT_ROOT / "outputs" / "audit_p0"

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
LAT_STRIP_SIZE = 30

BASE_COVS = ["mean_vpd", "mean_annual_tp", "aridity_index_oudin", "sev_dur_mean", "sev_peak_spei_mean"]
SOIL_COVS = BASE_COVS + ["clay_pct", "sand_pct"]

PFT_LABELS = {1: "Forest", 2: "Shrubland", 3: "Savanna", 4: "Grassland"}
ARIDITY_ZONES = [
    ("Arid", 0.0, 0.20),
    ("Semi-arid", 0.20, 0.50),
    ("Dry sub-humid", 0.50, 0.65),
]
REGIONS: List[Tuple[str, float, float, float, float]] = [
    ("Western North America", 20.0, 55.0, -128.0, -95.0),
    ("South America Drylands", -55.0, -5.0, -82.0, -34.0),
    ("Sahel & North Africa", 5.0, 37.0, -18.0, 52.0),
    ("Southern Africa", -35.0, -10.0, 10.0, 42.0),
    ("Central & East Asia / Loess Plateau", 28.0, 55.0, 45.0, 128.0),
    ("Australia", -40.0, -10.0, 112.0, 155.0),
]


def setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("audit_stage3_cross_product")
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


def make_cluster_ids(lat: np.ndarray, lon: np.ndarray, deg: float = 5.0) -> np.ndarray:
    return np.floor((lat + 90.0) / deg).astype(np.int64) * 10000 + np.floor((lon + 180.0) / deg).astype(np.int64)


def compute_mean_annual_t2m(logger: logging.Logger) -> np.ndarray:
    logger.info("Computing 2000-2024 mean_annual_t2m in 30-row strips from %s ...", ALIGNED_NC.name)
    with nc4.Dataset(ALIGNED_NC, mode="r") as ds:
        n_lat = ds.dimensions["lat"].size
        n_lon = ds.dimensions["lon"].size
        out = np.full((n_lat, n_lon), np.nan, dtype=np.float32)
        for r0 in range(0, n_lat, 30):
            r1 = min(r0 + 30, n_lat)
            arr = _read_slice_f32(ds.variables["t2m"], (slice(None), slice(r0, r1), slice(None)))
            with np.errstate(invalid="ignore"):
                out[r0:r1, :] = np.nanmean(arr, axis=0).astype(np.float32)
            del arr
        gc.collect()
    return out.astype(np.float64)


def load_soilgrids() -> Tuple[np.ndarray, np.ndarray]:
    with rasterio.open(SOIL_TIF) as src:
        clay = src.read(1).astype(np.float32)
        sand = src.read(2).astype(np.float32)
        if src.transform.e < 0:
            clay = clay[::-1, :].copy()
            sand = sand[::-1, :].copy()
    clay[(clay < 0) | (clay > 100)] = np.nan
    sand[(sand < 0) | (sand > 100)] = np.nan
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


def compute_nirv_metrics_2d(dry_nat_2d: np.ndarray, n_lat: int, n_lon: int, logger: logging.Logger) -> Dict[str, np.ndarray]:
    """Compute pixel-level MODIS NIRv severe drought stability metrics over natural drylands."""
    logger.info("Computing MODIS NIRv severe drought stability metrics over UNEP natural drylands ...")
    keys = ("nirv_res_mean", "nirv_rec_mean", "nirv_rec_p90", "nirv_ext6_frac", "nirv_dur_mean", "nirv_peak_spei_mean")
    out = {k: np.full((n_lat, n_lon), np.nan, dtype=np.float32) for k in keys}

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

            src_r0 = (n_lat - r1) if flip_nirv else r0
            win = rasterio.windows.Window(0, src_r0, n_lon, r1 - r0)
            nirv_s = src_nirv.read(window=win).astype(np.float32)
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

            for i in range(len(svr)):
                s = spei_nt[i]
                nz = nirv_z[i]
                if (np.isfinite(s).sum() < MIN_VALID_MONTHS) or (np.isfinite(nz).sum() < MIN_VALID_MONTHS):
                    continue
                gs_mo = gs_12n[:, i]
                if not gs_mo.any():
                    continue
                is_gs = gs_mo[mo0]
                in_dr = np.isfinite(s) & (s < DROUGHT_SPEI_THRESH)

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

                        res_l.append(min_n)
                        rec_l.append(t_tot)
                        dur_l.append(float(dur))
                        pk_l.append(pk_sp)
                    else:
                        t += 1

                if res_l:
                    rg, cg = int(gr[i]), int(svc[i])
                    ra = np.asarray(rec_l, dtype=np.float64)
                    out["nirv_res_mean"][rg, cg] = np.float32(np.mean(res_l))
                    out["nirv_rec_mean"][rg, cg] = np.float32(np.mean(ra))
                    out["nirv_rec_p90"][rg, cg] = np.float32(np.percentile(ra, 90))
                    out["nirv_ext6_frac"][rg, cg] = np.float32(np.mean(ra >= 6.0))
                    out["nirv_dur_mean"][rg, cg] = np.float32(np.mean(dur_l))
                    out["nirv_peak_spei_mean"][rg, cg] = np.float32(np.mean(pk_l))

            del nirv_z, spei_nt
            gc.collect()
    return {k: v.astype(np.float64) for k, v in out.items()}


def corr_stats(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    m = np.isfinite(a) & np.isfinite(b)
    n = int(m.sum())
    if n < 20:
        return {"n": n, "a_med": np.nan, "a_mean": np.nan, "a_skew": np.nan,
                "b_med": np.nan, "b_mean": np.nan, "b_skew": np.nan,
                "bias_b_minus_a_med": np.nan, "bias_b_minus_a_mean": np.nan,
                "spearman_rho": np.nan, "spearman_p": np.nan, "pearson_r": np.nan, "log10_r": np.nan}
    av, bv = a[m], b[m]
    rs, ps = stats.spearmanr(av, bv)
    rp, _ = stats.pearsonr(av, bv)
    mp = (av > 0) & (bv > 0)
    rlog = float(stats.pearsonr(np.log10(av[mp]), np.log10(bv[mp]))[0]) if mp.sum() >= 20 else np.nan
    return {
        "n": n,
        "a_med": float(np.median(av)),
        "a_mean": float(np.mean(av)),
        "a_skew": float(stats.skew(av)),
        "b_med": float(np.median(bv)),
        "b_mean": float(np.mean(bv)),
        "b_skew": float(stats.skew(bv)),
        "bias_b_minus_a_med": float(np.median(bv - av)),
        "bias_b_minus_a_mean": float(np.mean(bv - av)),
        "spearman_rho": float(rs),
        "spearman_p": float(ps),
        "pearson_r": float(rp),
        "log10_r": rlog,
    }


def fit_cluster_reg(df: pd.DataFrame, tau_col: str, y_col: str, cov_cols: List[str], tau_max: float = 36.0) -> Dict[str, float]:
    s = df.dropna(subset=[tau_col, y_col] + cov_cols).copy()
    s = s[(s[tau_col] > 0) & (s[tau_col] <= tau_max)]
    if len(s) < 100:
        return {"n": int(len(s)), "n_cl5": 0, "coef": np.nan, "se_cl5": np.nan, "t_cl5": np.nan, "p_cl5": np.nan, "r2": np.nan}
    tau_c = s[tau_col].values - s[tau_col].mean()
    cm = s[cov_cols].values
    cz = (cm - cm.mean(axis=0, keepdims=True)) / np.maximum(cm.std(axis=0, ddof=1, keepdims=True), 1e-9)
    X = np.column_stack([np.ones(len(s)), tau_c, cz])
    y = s[y_col].values
    cl2 = make_cluster_ids(s["lat"].values, s["lon"].values, 2.0)
    cl5 = make_cluster_ids(s["lat"].values, s["lon"].values, 5.0)
    mod = sm.OLS(y, X)
    r2 = mod.fit(cov_type="cluster", cov_kwds={"groups": cl2})
    r5 = mod.fit(cov_type="cluster", cov_kwds={"groups": cl5})
    return {
        "n": int(len(s)),
        "n_cl5": int(len(np.unique(cl5))),
        "coef": float(r5.params[1]),
        "se_cl5": float(r5.bse[1]),
        "t_cl5": float(r5.tvalues[1]),
        "p_cl2": float(r2.pvalues[1]),
        "p_cl5": float(r5.pvalues[1]),
        "r2": float(r5.rsquared),
    }


def main() -> int:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(AUDIT_DIR / "stage3_cross_product.log")
    logger.info("=" * 100)
    logger.info("STAGE 3 (P0-3): GLEAM v4.3a vs. ERA5-LAND CROSS-PRODUCT DRYLAND AUDIT")
    logger.info("=" * 100)

    t2m_2d = compute_mean_annual_t2m(logger)
    clay_2d, sand_2d = load_soilgrids()

    with nc4.Dataset(METRICS_NC, mode="r") as ds:
        lats = np.asarray(ds.variables["lat"][:], dtype=np.float64)
        lons = np.asarray(ds.variables["lon"][:], dtype=np.float64)
        n_lat, n_lon = len(lats), len(lons)

        mean_gpp = _read_2d(ds, "mean_annual_gpp")
        ai_oud = _read_2d(ds, "aridity_index_oudin")
        crop_pct = _read_2d(ds, "crop_pct")

        dry_nat_2d = (
            np.isfinite(mean_gpp) & (mean_gpp >= MIN_ANNUAL_GPP)
            & np.isfinite(ai_oud) & (ai_oud < AI_DRYLAND_THRESH)
            & np.isfinite(crop_pct) & (crop_pct <= CROP_NATURAL_MAX)
        )
        vr, vc = np.where(dry_nat_2d)

        cols = [
            "gleam_root_tau", "gleam_root_r1", "gleam_root_p1",
            "root_tau", "root_r1", "root_p1", "root_tau_exp6", "root_exp6_r2",
            "shallow_tau", "shallow_r1", "shallow_p1",
            "deep4_tau", "deep4_r1", "deep4_p1",
            "sev_res_mean", "sev_rec_mean", "sev_rec_p90", "sev_ext6_frac",
            "sev_dur_mean", "sev_peak_spei_mean", "active_gs_months",
            "aridity_index_oudin", "mean_vpd", "mean_annual_tp", "mean_annual_gpp",
            "gpp_trend", "gleam_et_trend", "pft_group",
        ]
        d = {
            "lat": lats[vr],
            "lon": lons[vc],
            "mean_annual_t2m": t2m_2d[vr, vc],
            "clay_pct": clay_2d[vr, vc],
            "sand_pct": sand_2d[vr, vc],
        }
        for c in cols:
            d[c] = _read_2d(ds, c)[vr, vc]

    nirv_2d = compute_nirv_metrics_2d(dry_nat_2d, n_lat, n_lon, logger)
    for k, arr in nirv_2d.items():
        d[k] = arr[vr, vc]

    df = pd.DataFrame(d)
    df["pft_int"] = np.where(np.isfinite(df["pft_group"]), np.rint(df["pft_group"]), -1).astype(int)
    df["pft_name"] = df["pft_int"].map(PFT_LABELS).fillna("Other")

    def _az(ai: float) -> str:
        for name, lo, hi in ARIDITY_ZONES:
            if lo <= ai < hi:
                return name
        return "Other"

    df["aridity_zone"] = [_az(v) for v in df["aridity_index_oudin"].values]

    # Exact baseline mask (n=36,113)
    m_base = df["gleam_root_tau"].notna() & (df["gleam_root_tau"] > 0) & (df["gleam_root_tau"] <= 36.0) & df["sev_res_mean"].notna() & df["sev_rec_p90"].notna()
    df_base = df[m_base].copy()
    df_nf = df_base[(df_base["mean_annual_t2m"] > 273.15) & (df_base["root_tau"] > 0) & (df_base["root_tau"] <= 24.0)].copy()

    logger.info("UNEP Natural Drylands | Total valid=%d | GLEAM-valid base=%d | NoFreeze (T2m>273.15K, ERA5 tau<=24)=%d",
                len(df), len(df_base), len(df_nf))

    # =========================================================================
    # PART 1: Stratified GLEAM vs ERA5-Land Correlation & Root-Cause Diagnosis
    # =========================================================================
    corr_rows: List[Dict[str, object]] = []
    pairs = [
        ("gleam_root_tau", "root_tau", "GLEAM_SMrz_vs_ERA5_root"),
        ("gleam_root_tau", "root_tau_exp6", "GLEAM_SMrz_vs_ERA5_root_exp6"),
        ("gleam_root_tau", "shallow_tau", "GLEAM_SMrz_vs_ERA5_swvl1"),
        ("gleam_root_tau", "deep4_tau", "GLEAM_SMrz_vs_ERA5_swvl4"),
        ("gleam_root_r1", "root_r1", "GLEAM_r1_vs_ERA5_root_r1"),
        ("gleam_root_r1", "shallow_r1", "GLEAM_r1_vs_ERA5_swvl1_r1"),
    ]

    # 1A. Overall domain masks
    domain_subsets = [
        ("Domain", "All_Natural_Drylands_Unfiltered", df),
        ("Domain", "Target_Drylands_n36113_tau<=36", df_base[df_base["root_tau"] <= 36.0]),
        ("Domain", "NoFreeze_T273K_tau<=24", df_nf),
        ("Domain", "Warm_T283K_tau<=24", df_base[(df_base["mean_annual_t2m"] > 283.15) & (df_base["root_tau"] <= 24.0)]),
        ("Domain", "Tau_Both<=12mo_T273K", df_nf[(df_nf["gleam_root_tau"] <= 12.0) & (df_nf["root_tau"] <= 12.0)]),
    ]
    for grp_t, sub_lbl, sub_df in domain_subsets:
        for col_a, col_b, plbl in pairs:
            st = corr_stats(sub_df[col_a].values, sub_df[col_b].values)
            corr_rows.append({"stratum_type": grp_t, "stratum": sub_lbl, "pair": plbl, **st})
            if plbl in ("GLEAM_SMrz_vs_ERA5_root", "GLEAM_SMrz_vs_ERA5_swvl1", "GLEAM_r1_vs_ERA5_root_r1"):
                logger.info("  %-32s | %-28s | n=%5d | med: %.2f vs %.2f | rho=%+.4f | r=%+.4f | log10_r=%+.4f",
                            sub_lbl, plbl, st["n"], st["a_med"], st["b_med"], st["spearman_rho"], st["pearson_r"], st["log10_r"])

    # 1B. Stratified by Aridity Zone, PFT, and 6 Dryland Continents (on NoFreeze T2m>273.15K, tau<=24)
    for grp_t, col_s, vals in (
        ("Aridity_Zone", "aridity_zone", ["Arid", "Semi-arid", "Dry sub-humid"]),
        ("PFT", "pft_name", ["Forest", "Shrubland", "Savanna", "Grassland"]),
    ):
        for v in vals:
            sub_df = df_nf[df_nf[col_s] == v]
            for col_a, col_b, plbl in pairs[:4]:
                st = corr_stats(sub_df[col_a].values, sub_df[col_b].values)
                corr_rows.append({"stratum_type": grp_t, "stratum": v, "pair": plbl, **st})
                if plbl in ("GLEAM_SMrz_vs_ERA5_root", "GLEAM_SMrz_vs_ERA5_swvl1"):
                    logger.info("  %-14s %-17s | %-28s | n=%5d | med: %.2f vs %.2f | rho=%+.4f | r=%+.4f | log10_r=%+.4f",
                                grp_t, v, plbl, st["n"], st["a_med"], st["b_med"], st["spearman_rho"], st["pearson_r"], st["log10_r"])

    for reg_name, lat0, lat1, lon0, lon1 in REGIONS:
        sub_df = df_nf[(df_nf["lat"] >= lat0) & (df_nf["lat"] <= lat1) & (df_nf["lon"] >= lon0) & (df_nf["lon"] <= lon1)]
        for col_a, col_b, plbl in pairs[:4]:
            st = corr_stats(sub_df[col_a].values, sub_df[col_b].values)
            corr_rows.append({"stratum_type": "Continent", "stratum": reg_name, "pair": plbl, **st})
            if plbl in ("GLEAM_SMrz_vs_ERA5_root", "GLEAM_SMrz_vs_ERA5_swvl1"):
                logger.info("  Continent %-26s | %-28s | n=%5d | med: %.2f vs %.2f | rho=%+.4f | r=%+.4f | log10_r=%+.4f",
                            reg_name[:26], plbl, st["n"], st["a_med"], st["b_med"], st["spearman_rho"], st["pearson_r"], st["log10_r"])

    # 1C. Root-cause diagnostics: AR(1) p<0.05 filtering & physical correlates of (ERA5_tau - GLEAM_tau)
    diag = {
        "n_dry_nat_total": int(len(df)),
        "pct_gleam_p05_valid": float(100.0 * df["gleam_root_tau"].notna().mean()),
        "pct_era5_root_p05_valid": float(100.0 * df["root_tau"].notna().mean()),
        "pct_era5_swvl1_p05_valid": float(100.0 * df["shallow_tau"].notna().mean()),
        "pct_era5_root_gt24": float(100.0 * (df["root_tau"] > 24.0).mean()),
        "pct_gleam_gt24": float(100.0 * (df["gleam_root_tau"] > 24.0).mean()),
    }
    diff_tau = df_nf["root_tau"].values - df_nf["gleam_root_tau"].values
    discrep_corrs = {}
    for feat in ("aridity_index_oudin", "mean_annual_tp", "mean_annual_gpp", "mean_vpd",
                 "mean_annual_t2m", "clay_pct", "sand_pct", "active_gs_months", "gleam_et_trend", "gpp_trend"):
        fv = df_nf[feat].values
        m = np.isfinite(fv) & np.isfinite(diff_tau)
        rs_d, _ = stats.spearmanr(fv[m], diff_tau[m])
        rs_g, _ = stats.spearmanr(fv[m], df_nf["gleam_root_tau"].values[m])
        rs_e, _ = stats.spearmanr(fv[m], df_nf["root_tau"].values[m])
        rs_s, _ = stats.spearmanr(fv[m], df_nf["shallow_tau"].values[m])
        discrep_corrs[feat] = {
            "rho_diff_era5_minus_gleam": float(rs_d),
            "rho_with_gleam_tau": float(rs_g),
            "rho_with_era5_root_tau": float(rs_e),
            "rho_with_era5_swvl1_tau": float(rs_s),
        }
    diag["physical_correlates_of_discrepancy"] = discrep_corrs

    logger.info("-" * 100)
    logger.info("PHYSICAL CORRELATES OF GLEAM vs ERA5-LAND MEMORY (NoFreeze Drylands, n=%d):", len(df_nf))
    for feat, vals in discrep_corrs.items():
        logger.info("  %-22s | rho(GLEAM)=%+.3f | rho(ERA5_root)=%+.3f | rho(ERA5_swvl1)=%+.3f | rho(ERA5-GLEAM)=%+.3f",
                    feat, vals["rho_with_gleam_tau"], vals["rho_with_era5_root_tau"],
                    vals["rho_with_era5_swvl1_tau"], vals["rho_diff_era5_minus_gleam"])

    out_corr = AUDIT_DIR / "stage3_gleam_vs_era5_dryland_corr.csv"
    pd.DataFrame(corr_rows).to_csv(out_corr, index=False)

    # =========================================================================
    # PART 2: Independent Double-Edged Regressions & 6-Bin Profiles (ERA5-Land)
    # =========================================================================
    logger.info("=" * 100)
    logger.info("PART 2: INDEPENDENT DOUBLE-EDGED REGRESSIONS WITH ERA5-LAND SMM (GOSIF GPP & MODIS NIRv)")
    logger.info("=" * 100)

    nirv_base_covs = ["mean_vpd", "mean_annual_tp", "aridity_index_oudin", "nirv_dur_mean", "nirv_peak_spei_mean"]
    nirv_soil_covs = nirv_base_covs + ["clay_pct", "sand_pct"]

    reg_rows: List[Dict[str, object]] = []
    bin_rows: List[Dict[str, object]] = []

    reg_configs = [
        # (spec_label, subset_df, tau_col, tau_max)
        ("GLEAM_Ref_AllNatDry", df_base, "gleam_root_tau", 36.0),
        ("ERA5_root_tau_AllNatDry", df_base, "root_tau", 36.0),
        ("ERA5_root_tau_NoFreeze_T273_tau24", df_nf, "root_tau", 24.0),
        ("ERA5_root_tau_exp6_AllNatDry", df_base, "root_tau_exp6", 36.0),
        ("ERA5_root_tau_exp6_NoFreeze_T273_tau24", df_nf, "root_tau_exp6", 24.0),
        ("ERA5_swvl1_shallow_AllNatDry", df_base, "shallow_tau", 36.0),
        ("ERA5_swvl1_shallow_NoFreeze_T273_tau24", df_nf, "shallow_tau", 24.0),
    ]

    for spec_lbl, sub_df, tau_col, tmax in reg_configs:
        for prod_lbl, tgt_map, cov5, cov7 in (
            ("GOSIF_GPP", {"b_res": "sev_res_mean", "b_rec": "sev_rec_mean", "b_p90": "sev_rec_p90", "b_ext6": "sev_ext6_frac"}, BASE_COVS, SOIL_COVS),
            ("MODIS_NIRv", {"b_res": "nirv_res_mean", "b_rec": "nirv_rec_mean", "b_p90": "nirv_rec_p90", "b_ext6": "nirv_ext6_frac"}, nirv_base_covs, nirv_soil_covs),
        ):
            for cov_lbl, covs in (("5Cov_ClimDrought", cov5), ("7Cov_PlusSoilGrids", cov7)):
                for m_key, y_col in tgt_map.items():
                    st = fit_cluster_reg(sub_df, tau_col, y_col, covs, tau_max=tmax)
                    reg_rows.append({
                        "veg_product": prod_lbl, "spec": spec_lbl, "tau_var": tau_col,
                        "covariates": cov_lbl, "metric": m_key, "target": y_col, **st,
                    })
                    if cov_lbl == "5Cov_ClimDrought" and m_key in ("b_res", "b_p90", "b_ext6"):
                        logger.info("  %-10s | %-38s | %-6s | n=%5d | b=%+.4f (SE=%.4f, p5=%.2e)",
                                    prod_lbl, spec_lbl, m_key, st["n"], st["coef"], st["se_cl5"], st["p_cl5"])

            # 6-bin profile for this spec & veg product
            req_b = [tau_col, tgt_map["b_res"], tgt_map["b_rec"], tgt_map["b_p90"], tgt_map["b_ext6"]]
            sb = sub_df.dropna(subset=req_b).copy()
            sb = sb[(sb[tau_col] > 0) & (sb[tau_col] <= tmax)]
            if len(sb) >= 100:
                sb["bin6"] = pd.qcut(sb[tau_col], q=6, labels=False, duplicates="drop")
                for b_id, g in sb.groupby("bin6"):
                    bin_rows.append({
                        "veg_product": prod_lbl, "spec": spec_lbl, "tau_var": tau_col,
                        "bin": int(b_id) + 1, "n_pix": int(len(g)),
                        "tau_mean": float(g[tau_col].mean()), "tau_med": float(g[tau_col].median()),
                        "res_mean": float(g[tgt_map["b_res"]].mean()),
                        "rec_mean": float(g[tgt_map["b_rec"]].mean()),
                        "p90_mean": float(g[tgt_map["b_p90"]].mean()),
                        "ext6_pct": float(100.0 * g[tgt_map["b_ext6"]].mean()),
                    })

    out_reg = AUDIT_DIR / "stage3_era5_independent_regressions.csv"
    out_bins = AUDIT_DIR / "stage3_era5_6bin_profiles.csv"
    pd.DataFrame(reg_rows).to_csv(out_reg, index=False)
    pd.DataFrame(bin_rows).to_csv(out_bins, index=False)
    with open(AUDIT_DIR / "stage3_audit_diagnostics.json", "w", encoding="utf-8") as fh:
        json.dump(diag, fh, indent=2)

    logger.info("Saved %s (%d rows) and %s (%d rows) | Peak RSS=%.1f MB",
                out_corr.name, len(corr_rows), out_reg.name, len(reg_rows), get_peak_mb())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
