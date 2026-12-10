#!/usr/bin/env python3
"""
Module R2: GLDAS-2.1 RootMoist_inst Stratified Regional & Biome Independent Validation.

Reuses cached 0.25 deg monthly soil moisture arrays from /tmp/smm_nc_cache/p1_gee_cache/:
  - gldas21_rootmoist_2000_03_2024_12.npy
  - gldas21_sm0_100cm_2000_03_2024_12.npy
  - smap_l4_smrz_2015_04_2024_12.npy
plus GLEAM v4.3a & ERA5-Land from data/processed/global_phase2_metrics_0p25.nc,
and evaluates both GOSIF GPP v2 and MODIS NIRv across:
  1. Aridity zones (Hyper-arid AI<0.05, Arid 0.05-0.20, Arid_all <0.20, Semi-arid 0.20-0.50, Dry sub-humid 0.50-0.65)
  2. PFTs (Forest, Shrubland, Savanna, Grassland, Cropland)
  3. Six canonical dryland regions
  4. High cross-product agreement masks (|tau_GLDAS - tau_GLEAM|/tau_GLEAM < 30%, and Arid+Savanna core)

Outputs strictly to outputs/audit_r1_r4/:
  - r2_gldas_rootmoist_stratified_validation.csv
  - r2_gldas_rootmoist.log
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
from scipy import stats
import statsmodels.api as sm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ALIGNED_NC = PROJECT_ROOT / "data" / "processed" / "global_phase2_aligned_0p25.nc"
METRICS_NC = PROJECT_ROOT / "data" / "processed" / "global_phase2_metrics_0p25.nc"
SOIL_TIF = PROJECT_ROOT / "data" / "raw" / "soilgrids" / "soilgrids_texture_0p25.tif"
NIRV_TIF = PROJECT_ROOT / "data" / "raw" / "modis_nirv" / "modis_nirv_2000_2024_0p25.tif"
P1_CACHE = Path("/tmp/smm_nc_cache/p1_gee_cache")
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
SMM_P_ALPHA = 0.05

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
    logger = logging.getLogger("r2_gldas_rootmoist")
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


def extract_zscore_2d(arr_nt: np.ndarray, months_1d: np.ndarray, min_valid: int = MIN_VALID_MONTHS) -> np.ndarray:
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
    for idx in np.where((nv >= min_valid) & (~fm))[0]:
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


def calc_tau_from_z(z_nt: np.ndarray, max_tau: float = 24.0) -> np.ndarray:
    a = z_nt[:, :-1].astype(np.float64)
    b = z_nt[:, 1:].astype(np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    n = ok.sum(axis=1)
    a0 = np.where(ok, a, 0.0)
    b0 = np.where(ok, b, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        ma = a0.sum(axis=1) / n
        mb = b0.sum(axis=1) / n
        da = np.where(ok, a - ma[:, None], 0.0)
        db = np.where(ok, b - mb[:, None], 0.0)
        r1 = (da * db).sum(axis=1) / np.sqrt((da * da).sum(axis=1) * (db * db).sum(axis=1))
        df = np.maximum(n - 2, 1)
        tstat = r1 * np.sqrt(df / np.maximum(1.0 - r1 * r1, 1e-12))
        pval = 2.0 * stats.t.sf(np.abs(tstat), df)
        valid = (n >= MIN_VALID_MONTHS) & (r1 > 0.0) & (r1 < 1.0) & (pval < SMM_P_ALPHA)
        tau = np.where(valid, -1.0 / np.log(np.clip(r1, 1e-9, 1.0 - 1e-9)), np.nan)
        tau = np.where(tau <= max_tau, tau, np.nan)
    return tau


def compute_nirv_metrics(rr: np.ndarray, cc: np.ndarray, months_1d: np.ndarray, gs_mo: np.ndarray, spei_nt: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_pix, n_t = len(rr), len(months_1d)
    with rasterio.open(NIRV_TIF) as src:
        # Single bulk read (100x faster on WSL2 NTFS than 298 per-band reads!)
        arr_all = src.read()  # (298, 540, 1440) north-to-south
    rr_ns = 539 - rr
    nirv_nt = arr_all[:n_t, rr_ns, cc].T.astype(np.float32)
    del arr_all
    nirv_nt = np.where(nirv_nt > 0.0, nirv_nt, np.nan)
    nz = extract_zscore_2d(nirv_nt, months_1d)
    del nirv_nt

    res_m = np.full(n_pix, np.nan, dtype=np.float64)
    rec_m = np.full(n_pix, np.nan, dtype=np.float64)
    p90_m = np.full(n_pix, np.nan, dtype=np.float64)
    for i in range(n_pix):
        sp = spei_nt[i]
        vz = nz[i]
        gs = gs_mo[i]
        rs, rcs = [], []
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
                seg_v = vz[t0:t1 + 1]
                fin_v = seg_v[np.isfinite(seg_v)]
                if fin_v.size == 0:
                    continue
                rv = float(np.min(fin_v))
                if rv >= STRESS_THRESH:
                    continue
                me = t1 + 1
                while me < n_t and np.isfinite(sp[me]) and sp[me] < DROUGHT_END_SPEI_THRESH:
                    me += 1
                gc_cnt = 0
                tt = me
                while tt < n_t and gc_cnt < MAX_GS_RECOVERY:
                    if gs[months_1d[tt] - 1]:
                        if np.isfinite(vz[tt]) and vz[tt] >= RECOVERY_THRESH:
                            break
                        gc_cnt += 1
                    tt += 1
                rs.append(rv)
                rcs.append(float(gc_cnt))
            else:
                t += 1
        if rs:
            res_m[i] = float(np.mean(rs))
            rec_m[i] = float(np.mean(rcs))
            p90_m[i] = float(np.percentile(rcs, 90))
    return res_m, rec_m, p90_m


def fit_cluster_slopes(df: pd.DataFrame, x_col: str, y_cols: Tuple[str, str, str], covs: List[str]) -> Dict[str, float]:
    out = {}
    for lbl, yc in zip(("res", "mean", "p90"), y_cols):
        sub = df[[yc, x_col] + covs + ["cl5"]].dropna()
        if len(sub) < 50 or sub["cl5"].nunique() < 5:
            out.update({f"n_{lbl}": len(sub), f"b_{lbl}": np.nan, f"se_{lbl}": np.nan, f"p_{lbl}": np.nan})
            continue
        X = sm.add_constant(sub[[x_col] + covs].values, has_constant="add")
        res = sm.OLS(sub[yc].values, X).fit(cov_type="cluster", cov_kwds={"groups": sub["cl5"].values})
        out.update({
            f"n_{lbl}": int(len(sub)),
            f"b_{lbl}": float(res.params[1]),
            f"se_{lbl}": float(res.bse[1]),
            f"p_{lbl}": float(res.pvalues[1]),
        })
    return out


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(OUT_DIR / "r2_gldas_rootmoist.log")
    logger.info("Starting Module R2: GLDAS-2.1 RootMoist_inst Stratified Regional & Biome Independent Validation")

    with nc4.Dataset(METRICS_NC, "r") as ds:
        lat = np.asarray(ds.variables["lat"][:], dtype=np.float64)
        lon = np.asarray(ds.variables["lon"][:], dtype=np.float64)
        ai = _read_2d(ds, "aridity_index_oudin")
        mgpp = _read_2d(ds, "mean_annual_gpp")
        crop = _read_2d(ds, "crop_pct")
        pft = _read_2d(ds, "pft_group")
        tau_gleam = _read_2d(ds, "gleam_root_tau")
        tau_era5 = _read_2d(ds, "root_tau")
        vpd = _read_2d(ds, "mean_vpd")
        tp = _read_2d(ds, "mean_annual_tp")
        sev_dur = _read_2d(ds, "sev_dur_mean")
        sev_pk = _read_2d(ds, "sev_peak_spei_mean")
        sev_res = _read_2d(ds, "sev_res_mean")
        sev_rec = _read_2d(ds, "sev_rec_mean")
        sev_p90 = _read_2d(ds, "sev_rec_p90")

    with rasterio.open(SOIL_TIF) as src:
        clay = np.flipud(src.read(1).astype(np.float64))
        sand = np.flipud(src.read(2).astype(np.float64))
    clay = np.where((clay >= 0) & (clay <= 100), clay, np.nan)
    sand = np.where((sand >= 0) & (sand <= 100), sand, np.nan)

    # Include ALL vegetated drylands (including Croplands for the PFT Cropland stratum!)
    # while flagging natural drylands (crop <= 20%) as primary domain.
    veg_dry_mask = (
        np.isfinite(ai) & (ai < AI_DRYLAND_THRESH)
        & np.isfinite(mgpp) & (mgpp >= MIN_ANNUAL_GPP)
        & np.isfinite(crop)
        & np.isfinite(vpd) & np.isfinite(tp)
        & np.isfinite(sev_dur) & np.isfinite(sev_pk)
        & np.isfinite(sev_p90)
    )
    rr, cc = np.where(veg_dry_mask)
    n_pix = len(rr)
    logger.info("All vegetated drylands: n=%d (natural crop<=20%%: n=%d)", n_pix, int((crop[rr, cc] <= CROP_NATURAL_MAX).sum()))

    dates = pd.date_range("2000-03-01", "2024-12-01", freq="MS")
    months_1d = dates.month.values
    n_t = len(dates)

    # Load cached GLDAS-2.1 RootMoist, GLDAS 0-100cm, SMAP L4
    logger.info("Computing tau_root from cached GLDAS-2.1 RootMoist, GLDAS 0-100cm, and SMAP L4 ...")
    rm_cube = np.load(P1_CACHE / "gldas21_rootmoist_2000_03_2024_12.npy", mmap_mode="r")
    sm1m_cube = np.load(P1_CACHE / "gldas21_sm0_100cm_2000_03_2024_12.npy", mmap_mode="r")
    smap_cube = np.load(P1_CACHE / "smap_l4_smrz_2015_04_2024_12.npy", mmap_mode="r")

    rm_nt = np.empty((n_pix, n_t), dtype=np.float32)
    sm1m_nt = np.empty((n_pix, n_t), dtype=np.float32)
    for t in range(n_t):
        rm_nt[:, t] = rm_cube[t, rr, cc]
        sm1m_nt[:, t] = sm1m_cube[t, rr, cc]
    tau_gld_rm = calc_tau_from_z(extract_zscore_2d(rm_nt, months_1d))
    tau_gld_1m = calc_tau_from_z(extract_zscore_2d(sm1m_nt, months_1d))
    del rm_nt, sm1m_nt

    smap_dates = pd.date_range("2015-04-01", "2024-12-01", freq="MS")
    smap_nt = np.empty((n_pix, len(smap_dates)), dtype=np.float32)
    for t in range(len(smap_dates)):
        smap_nt[:, t] = smap_cube[t, rr, cc]
    tau_smap = calc_tau_from_z(extract_zscore_2d(smap_nt, smap_dates.month.values))
    del smap_nt

    # Compute MODIS NIRv severe-drought metrics on the exact same pixels
    logger.info("Computing MODIS NIRv severe-drought resistance/recovery metrics ...")
    gpp_nt = np.empty((n_pix, n_t), dtype=np.float32)
    spei_nt = np.empty((n_pix, n_t), dtype=np.float32)
    with nc4.Dataset(ALIGNED_NC, "r") as ds:
        v_gpp = ds.variables["gpp"]
        v_spei = ds.variables["spei3"]
        for t in range(n_t):
            gpp_nt[:, t] = np.ma.filled(v_gpp[t + 2, :, :], np.nan).astype(np.float32)[rr, cc]
            spei_nt[:, t] = np.ma.filled(v_spei[t + 2, :, :], np.nan).astype(np.float32)[rr, cc]
    clim_gpp = np.full((n_pix, 12), np.nan, dtype=np.float64)
    for mo in range(1, 13):
        mi = np.where(months_1d == mo)[0]
        with np.errstate(invalid="ignore"):
            clim_gpp[:, mo - 1] = np.nanmean(gpp_nt[:, mi], axis=1)
    peak_gpp = np.nanmax(clim_gpp, axis=1)
    gs_mo = (clim_gpp >= GS_REL_PEAK_THRESH * peak_gpp[:, None]) & (clim_gpp >= GS_ABS_GPP_THRESH)
    del gpp_nt
    nirv_res, nirv_rec, nirv_p90 = compute_nirv_metrics(rr, cc, months_1d, gs_mo, spei_nt)
    del spei_nt

    df = pd.DataFrame({
        "lat": lat[rr], "lon": lon[cc], "cl5": make_cluster_ids(lat[rr], lon[cc], 5.0),
        "ai": ai[rr, cc], "crop": crop[rr, cc], "pft": pft[rr, cc],
        "vpd": vpd[rr, cc], "tp": tp[rr, cc], "sev_dur": sev_dur[rr, cc], "sev_pk": sev_pk[rr, cc],
        "clay": clay[rr, cc], "sand": sand[rr, cc],
        "tau_gleam": np.where((tau_gleam[rr, cc] > 0) & (tau_gleam[rr, cc] <= 24), tau_gleam[rr, cc], np.nan),
        "tau_gld_rm": tau_gld_rm,
        "tau_gld_1m": tau_gld_1m,
        "tau_smap": tau_smap,
        "tau_era5": np.where((tau_era5[rr, cc] > 0) & (tau_era5[rr, cc] <= 24), tau_era5[rr, cc], np.nan),
        "gpp_res": sev_res[rr, cc], "gpp_rec": sev_rec[rr, cc], "gpp_p90": sev_p90[rr, cc],
        "nirv_res": nirv_res, "nirv_rec": nirv_rec, "nirv_p90": nirv_p90,
    })

    nat = df["crop"] <= CROP_NATURAL_MAX
    rel_err = np.abs(df["tau_gld_rm"] - df["tau_gleam"]) / np.maximum(df["tau_gleam"], 1e-6)

    strata: List[Tuple[str, str, pd.Series]] = [
        ("Domain", "All_Natural_Drylands", nat),
        ("Aridity", "Hyper-arid (AI<0.05)", nat & (df["ai"] < 0.05)),
        ("Aridity", "Arid (0.05<=AI<0.20)", nat & (df["ai"] >= 0.05) & (df["ai"] < 0.20)),
        ("Aridity", "Arid_All (AI<0.20)", nat & (df["ai"] < 0.20)),
        ("Aridity", "Semi-arid (0.20<=AI<0.50)", nat & (df["ai"] >= 0.20) & (df["ai"] < 0.50)),
        ("Aridity", "Dry sub-humid (0.50<=AI<0.65)", nat & (df["ai"] >= 0.50) & (df["ai"] < 0.65)),
        ("PFT", "Forest", nat & (df["pft"] == 1)),
        ("PFT", "Shrubland", nat & (df["pft"] == 2)),
        ("PFT", "Savanna", nat & (df["pft"] == 3)),
        ("PFT", "Grassland", nat & (df["pft"] == 4)),
        ("PFT", "Cropland (crop>20%)", ~nat),
        ("Agreement_Mask", "RelErr_GLDAS_GLEAM_lt30pct", nat & (rel_err < 0.30)),
        ("Agreement_Mask", "Arid_or_Savanna_Core", nat & ((df["ai"] < 0.20) | (df["pft"] == 3))),
    ]
    for rname, la0, la1, lo0, lo1 in REGIONS:
        strata.append(("Region", rname, nat & (df["lat"] >= la0) & (df["lat"] <= la1) & (df["lon"] >= lo0) & (df["lon"] <= lo1)))

    products = [
        ("GLDAS21_RootMoist", "tau_gld_rm"),
        ("GLEAM_v43a", "tau_gleam"),
        ("GLDAS21_SM0_100cm", "tau_gld_1m"),
        ("SMAP_L4", "tau_smap"),
        ("ERA5_Land_0_100cm", "tau_era5"),
    ]
    base_covs = ["vpd", "tp", "ai", "sev_dur", "sev_pk"]

    rows = []
    for stype, sname, mask in strata:
        sub_s = df[mask]
        for prod_name, tcol in products:
            # Cross-product correlation vs GLEAM in this stratum
            if tcol == "tau_gleam":
                rho_vs_gleam = 1.0
            else:
                pair = sub_s[["tau_gleam", tcol]].dropna()
                rho_vs_gleam = float(stats.spearmanr(pair["tau_gleam"].values, pair[tcol].values).statistic) if len(pair) >= 20 else np.nan
            for veg_name, ycols in [("GOSIF_GPP", ("gpp_res", "gpp_rec", "gpp_p90")), ("MODIS_NIRv", ("nirv_res", "nirv_rec", "nirv_p90"))]:
                sl = fit_cluster_slopes(sub_s, tcol, ycols, base_covs)
                is_de = bool(
                    np.isfinite(sl["b_res"]) and np.isfinite(sl["b_p90"])
                    and (sl["b_res"] > 0) and (sl["p_res"] < 0.05)
                    and (sl["b_p90"] > 0) and (sl["p_p90"] < 0.05)
                )
                rows.append({
                    "stratum_type": stype, "stratum": sname, "sm_product": prod_name, "veg_product": veg_name,
                    "n_stratum_pix": int(len(sub_s)), "rho_vs_gleam": rho_vs_gleam,
                    "n_reg": sl["n_p90"],
                    "b_res": sl["b_res"], "se_res": sl["se_res"], "p_res": sl["p_res"],
                    "b_mean": sl["b_mean"], "se_mean": sl["se_mean"], "p_mean": sl["p_mean"],
                    "b_p90": sl["b_p90"], "se_p90": sl["se_p90"], "p_p90": sl["p_p90"],
                    "double_edged_sig": is_de,
                })

    out_df = pd.DataFrame(rows)
    out_csv = OUT_DIR / "r2_gldas_rootmoist_stratified_validation.csv"
    out_df.to_csv(out_csv, index=False)
    logger.info("Saved %s (%d rows) | Peak RSS = %.1f MB", out_csv, len(out_df), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0)

    # Print GLDAS21_RootMoist summary
    grm = out_df[(out_df["sm_product"] == "GLDAS21_RootMoist") & (out_df["veg_product"] == "GOSIF_GPP")]
    logger.info("=== GLDAS-2.1 RootMoist_inst (GOSIF GPP) Stratified Summary ===")
    for _, r in grm.iterrows():
        logger.info("  %-14s | %-34s | rho=%+.3f | b_res=%+.4f (p=%.2e) | b_mean=%+.4f (p=%.2e) | b_p90=%+.4f (p=%.2e) | DE=%s",
                    r["stratum_type"], r["stratum"], r["rho_vs_gleam"],
                    r["b_res"], r["p_res"], r["b_mean"], r["p_mean"], r["b_p90"], r["p_p90"], r["double_edged_sig"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
