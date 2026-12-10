#!/usr/bin/env python3
"""
Module 4 (P1-3 & P1-4): CMIP6 Soil Depth Matching (mrsol 0-100 cm vs mrso vs mrsos)
& Model-Family Non-Independence Weighting Audit (combined with Stage 1 Dedup Carbon).

Strict isolation:
  - Reads only from Pangeo GCS (anonymous Zarr), outputs/tables/, and outputs/audit_p0/.
  - Writes all outputs strictly to outputs/audit_p1/:
      * p1_cmip6_depth_and_family_audit.csv
      * p1_cmip6_depth_family.log

Part 1 (P1-3): Physical Soil Depth Matching (mrsol 0-100 cm)
  - Queries Pangeo CMIP6 catalog for Emon/mrsol across the 10 core models.
  - For each model providing mrsol (8/10 models in historical 1985-2014), inspects exact
    soil layer depth bounds (sdepth/depth_bnds), integrates exact 0-100 cm root-zone soil
    moisture (kg m-2) accounting for partial boundary layer overlap, and runs the exact
    1.0 deg drought recovery decomposition (tau_root, T_total, T_hydro, T_resid, Hydro_Share).
  - Builds 3-way parallel comparison: full-column mrso vs. 0-100 cm mrsol vs. 0-10 cm mrsos.

Part 2 (P1-4): Model-Family Non-Independence Audit (8 Independent Families)
  - CCCma family: CanESM5 + CanESM5-CanOE
  - CNRM-CERFACS family: CNRM-CM6-1 + CNRM-ESM2-1
  - 6 independent models: BCC-CSM2-MR, CESM2-WACCM, INM-CM4-8, IPSL-CM6A-LR, MPI-ESM1-2-HR, UKESM1-0-LL
  - Evaluates 3 weighting schemes:
      (1) All_10_Unweighted (baseline)
      (2) Family_Equal_Weighted (0.5 each for sibling pairs, 1.0 for independent models)
      (3) Single_Rep_Independent (n=8: CanESM5-CanOE & CNRM-ESM2-1; for ssp245 n=4 with CanESM5)
  - Combines with Stage 1 strict non-overlapping deduplicated carbon ledger to report:
      * T_resid underestimation under mrso, mrsol (0-100 cm), and mrsos (0-10 cm)
      * Compound drought surge (historical -> ssp245 / ssp585)
      * Unconstrained & observationally constrained late-21st-century deduplicated C_tot (Pg C)
"""

from __future__ import annotations

import gc
import logging
import resource
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import gcsfs
import numpy as np
import pandas as pd
import xarray as xr

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src" / "cmip6"))
from run_cmip6_phase3 import (
    AI_DRYLAND_THRESH,
    MIN_ANNUAL_GPP,
    TARGET_LAT,
    TARGET_LON,
    compute_oudin_pet_monthly,
    compute_pixel_area_m2,
    compute_spei3_oudin,
    evaluate_window_metrics,
    open_cmip6_var_1p0,
)

TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
P0_DIR = PROJECT_ROOT / "outputs" / "audit_p0"
OUT_DIR = PROJECT_ROOT / "outputs" / "audit_p1"

# Documented total soil column depths for CMIP6 land models (m)
MODEL_TOTAL_DEPTH_M = {
    "BCC-CSM2-MR": 3.80,
    "CESM2-WACCM": 8.60,
    "CNRM-CM6-1": 12.00,
    "CNRM-ESM2-1": 12.00,
    "CanESM5": 4.10,
    "CanESM5-CanOE": 4.10,
    "INM-CM4-8": 10.00,
    "IPSL-CM6A-LR": 2.00,
    "MPI-ESM1-2-HR": 9.83,
    "UKESM1-0-LL": 3.00,
}

# Family assignment
MODEL_FAMILY = {
    "BCC-CSM2-MR": "BCC",
    "CESM2-WACCM": "NCAR",
    "CNRM-CM6-1": "CNRM-CERFACS",
    "CNRM-ESM2-1": "CNRM-CERFACS",
    "CanESM5": "CCCma",
    "CanESM5-CanOE": "CCCma",
    "INM-CM4-8": "INM",
    "IPSL-CM6A-LR": "IPSL",
    "MPI-ESM1-2-HR": "MPI-M",
    "UKESM1-0-LL": "MOHC",
}


def setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("audit_p1_cmip6_depth_family")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(log_path, mode="w", encoding="utf-8")):
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


def get_peak_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    m = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not m.any():
        return np.nan
    v = values[m]
    w = weights[m]
    order = np.argsort(v)
    v, w = v[order], w[order]
    cw = np.cumsum(w) / np.sum(w)
    return float(np.interp(0.5, cw, v))


def weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    m = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not m.any():
        return np.nan
    return float(np.sum(values[m] * weights[m]) / np.sum(weights[m]))


def open_mrsol_0_100cm_1p0(
    fs: gcsfs.GCSFileSystem, zstore: str, start_yr: int, end_yr: int, logger: logging.Logger
) -> Tuple[np.ndarray, pd.DatetimeIndex, float, int]:
    """
    Open CMIP6 Emon/mrsol Zarr, inspect vertical soil depth coordinate & bounds,
    integrate exact 0-100 cm (0.0-1.0 m) soil moisture (kg m-2) with proportional
    weighting for any boundary layer straddling 1.0 m, and regrid to 1.0 deg.
    Returns (arr_1p0, times, max_depth_m, n_layers_used).
    """
    time_coder = xr.coders.CFDatetimeCoder(use_cftime=True)
    ds = xr.open_zarr(fs.get_mapper(zstore), consolidated=True, decode_times=time_coder)
    da = ds["mrsol"]

    # Identify vertical depth dimension
    depth_dim = None
    for cand in ("depth", "sdepth", "lev", "soil_layer", "depth_2"):
        if cand in da.dims:
            depth_dim = cand
            break
    if depth_dim is None:
        for d in da.dims:
            if d not in ("time", "lat", "lon", "latitude", "longitude"):
                depth_dim = d
                break
    assert depth_dim is not None, f"Could not find depth dim in {da.dims}"

    depths = np.asarray(ds[depth_dim].values, dtype=np.float64)
    units_d = str(ds[depth_dim].attrs.get("units", "m")).lower()
    scale_m = 0.01 if "cm" in units_d else 1.0
    depths_m = depths * scale_m

    # Check depth bounds
    bnds_name = ds[depth_dim].attrs.get("bounds", f"{depth_dim}_bnds")
    if bnds_name in ds:
        bnds = np.asarray(ds[bnds_name].values, dtype=np.float64) * scale_m
        if bnds.ndim == 2 and bnds.shape[0] == len(depths_m):
            z_top = np.minimum(bnds[:, 0], bnds[:, 1])
            z_bot = np.maximum(bnds[:, 0], bnds[:, 1])
        else:
            bnds = None
    else:
        bnds = None

    if bnds is None:
        # Infer layer boundaries from midpoints
        z_top = np.zeros_like(depths_m)
        z_bot = np.zeros_like(depths_m)
        for j in range(len(depths_m)):
            z_top[j] = 0.0 if j == 0 else 0.5 * (depths_m[j - 1] + depths_m[j])
            z_bot[j] = (2.0 * depths_m[j] - z_top[j]) if j == len(depths_m) - 1 else 0.5 * (depths_m[j] + depths_m[j + 1])

    max_depth_m = float(np.nanmax(z_bot))
    # Fraction of each layer overlapping [0.0, 1.0] m
    dz = np.maximum(z_bot - z_top, 1e-6)
    overlap = np.maximum(0.0, np.minimum(z_bot, 1.0) - np.maximum(z_top, 0.0))
    frac = overlap / dz
    use_idx = np.where(frac > 1e-6)[0]
    use_frac = frac[use_idx]

    logger.info(
        "    mrsol vertical grid: dim=%s, n_tot=%d, max_depth=%.2fm | 0-1m layers=%s (fracs=%s)",
        depth_dim, len(depths_m), max_depth_m, use_idx.tolist(), [round(float(x), 3) for x in use_frac],
    )

    ren = {}
    if "latitude" in da.dims and "lat" not in da.dims:
        ren["latitude"] = "lat"
    if "longitude" in da.dims and "lon" not in da.dims:
        ren["longitude"] = "lon"
    if ren:
        da = da.rename(ren)

    yrs = np.array([int(t.year) for t in da["time"].values])
    mos = np.array([int(t.month) for t in da["time"].values])
    sel_t = np.where((yrs >= start_yr) & (yrs <= end_yr))[0]
    da = da.isel(time=sel_t, **{depth_dim: use_idx})
    yrs = yrs[sel_t]
    mos = mos[sel_t]

    lon_vals = ((da["lon"].values.astype(np.float64) + 180.0) % 360.0) - 180.0
    da = da.assign_coords(lon=lon_vals).sortby("lon")
    _, uniq_lon = np.unique(da["lon"].values, return_index=True)
    if len(uniq_lon) < da.sizes["lon"]:
        da = da.isel(lon=uniq_lon)
    da = da.sortby("lat").sel(lat=slice(-64.0, 79.0))

    # Load and sum weighted layers to exact 0-100 cm total (kg m-2)
    da = da.load().astype(np.float32)
    w_da = xr.DataArray(use_frac.astype(np.float32), dims=(depth_dim,), coords={depth_dim: da[depth_dim]})
    # Sum across depth_dim; preserve NaN where all layers are NaN
    valid_any = np.isfinite(da).any(dim=depth_dim)
    da_0_1m = (da.fillna(0.0) * w_da).sum(dim=depth_dim).where(valid_any)

    west = da_0_1m.isel(lon=-1).assign_coords(lon=float(da_0_1m["lon"].values[-1]) - 360.0)
    east = da_0_1m.isel(lon=0).assign_coords(lon=float(da_0_1m["lon"].values[0]) + 360.0)
    da_pad = xr.concat([west, da_0_1m, east], dim="lon")
    da_1p0 = da_pad.interp(lat=TARGET_LAT, lon=TARGET_LON, method="linear").astype(np.float32)
    arr = da_1p0.values
    arr = np.where(np.isfinite(arr) & (arr > 0.0), arr, np.nan).astype(np.float32)
    times = pd.to_datetime([f"{y:04d}-{m:02d}-01" for y, m in zip(yrs, mos)])
    ds.close()
    del da, da_0_1m, west, east, da_pad, da_1p0
    return arr, times, max_depth_m, int(len(use_idx))


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(OUT_DIR / "p1_cmip6_depth_family.log")
    logger.info("=" * 100)
    logger.info("MODULE 4 (P1-3 & P1-4): CMIP6 SOIL DEPTH MATCHING (mrsol 0-100cm) & FAMILY WEIGHTING AUDIT")
    logger.info("=" * 100)

    cat10 = pd.read_csv(TABLE_DIR / "cmip6_phase3_model_catalog_expanded.csv")
    mrsos_df = pd.read_csv(TABLE_DIR / "si" / "STable13_cmip6_mrsos_depth_control.csv")
    orig10_df = pd.read_csv(TABLE_DIR / "phase3_cmip6_all10_models.csv")
    dedup_df = pd.read_csv(P0_DIR / "stage1_cmip6_dedup_comparison.csv")

    obs_all_orig = orig10_df[(orig10_df["source_id"] == "OBS_GLEAM_GOSIF") & (orig10_df["member_id"] == "all_dryland")].iloc[0]
    obs_tbio_mrso = float(obs_all_orig["t_bio_mean"])  # 1.6785 GS mo
    obs_tbio_mrsos = float(mrsos_df[mrsos_df["Model"] == "OBS 1.0 deg (All Dryland)"]["T_bio_mrsos_mo"].iloc[0])  # 2.40 GS mo
    obs_dedup_ctot = float(dedup_df[dedup_df["source_id"] == "OBS_GLEAM_GOSIF_All"]["c_tot_dedup_PgC"].iloc[0])

    # Query Pangeo catalog for Emon/mrsol zstores
    fs = gcsfs.GCSFileSystem(token="anon", session_kwargs={"trust_env": True})
    logger.info("Querying Pangeo CMIP6 catalog for Emon/mrsol historical zstores ...")
    with fs.open("gs://cmip6/pangeo-cmip6.csv", "rb") as fh:
        pcat = pd.read_csv(fh, usecols=["source_id", "member_id", "experiment_id", "table_id", "variable_id", "zstore"])
    mrsol_cat = pcat[(pcat["variable_id"] == "mrsol") & (pcat["table_id"] == "Emon") & (pcat["experiment_id"] == "historical")]

    area_1d = compute_pixel_area_m2(TARGET_LAT, 1.0, 1.0)
    audit_rows: List[Dict[str, object]] = []

    # =========================================================================
    # PART 1 (P1-3): 3-Way Soil Depth Comparison (mrso vs mrsol 0-100cm vs mrsos)
    # =========================================================================
    logger.info("-" * 100)
    logger.info("PART 1 (P1-3): EXACT 0-100 cm mrsol INTEGRATION FOR 8/10 AVAILABLE MODELS (1985-2014)")
    logger.info("-" * 100)

    mrsol_model_rows: List[Dict[str, object]] = []
    for _, r in cat10.iterrows():
        src = str(r["source_id"])
        mem = str(r["member_id"])
        fam = MODEL_FAMILY[src]

        # Reference mrso (historical 1985-2014) and mrsos (modern 2000-2024)
        h_orig = orig10_df[(orig10_df["source_id"] == src) & (orig10_df["scenario"] == "historical")].iloc[0]
        m_surf = mrsos_df[mrsos_df["Model"] == src].iloc[0]

        sub_z = mrsol_cat[(mrsol_cat["source_id"] == src) & (mrsol_cat["member_id"] == mem)]
        if len(sub_z) == 0:
            logger.info("  %-16s (%s) | No Emon/mrsol in Pangeo archive (mrso T_resid=%.2f, mrsos T_resid=%.2f)",
                        src, mem, float(h_orig["t_bio_mean"]), float(m_surf["T_bio_mrsos_mo"]))
            mrsol_model_rows.append({
                "audit_section": "P1_3_Depth_Model",
                "group": src,
                "family": fam,
                "scenario": "historical",
                "period": "1985-2014",
                "has_mrsol": False,
                "model_total_depth_m": MODEL_TOTAL_DEPTH_M[src],
                "mrsol_n_layers_0_1m": np.nan,
                "tau_mrso_mo": float(h_orig["tau_root_med"]),
                "tau_mrsol_1m_mo": np.nan,
                "tau_mrsos_10cm_mo": float(m_surf["tau_surf_mrsos_mo"]),
                "t_hydro_mrso": float(h_orig["t_hydro_mean"]),
                "t_resid_mrso": float(h_orig["t_bio_mean"]),
                "t_resid_bias_mrso_pct": 100.0 * (float(h_orig["t_bio_mean"]) - obs_tbio_mrso) / obs_tbio_mrso,
                "t_hydro_mrsol_1m": np.nan,
                "t_resid_mrsol_1m": np.nan,
                "t_resid_bias_mrsol_1m_pct": np.nan,
                "t_hydro_mrsos_10cm": float(m_surf["T_hydro_mrsos_mo"]),
                "t_resid_mrsos_10cm": float(m_surf["T_bio_mrsos_mo"]),
                "t_resid_bias_mrsos_10cm_pct": float(m_surf["T_bio_Bias_mrsos_pct"]),
            })
            continue

        z_mrsol = str(sub_z.iloc[0]["zstore"])
        logger.info("  %-16s (%s) | Streaming Emon/mrsol + gpp/pr/tas (1985-2014) ...", src, mem)
        try:
            sm1m, t_sm, max_dm, n_lay = open_mrsol_0_100cm_1p0(fs, z_mrsol, 1985, 2014, logger)
            gpp_raw, t_h = open_cmip6_var_1p0(fs, str(r["historical_gpp_zstore"]), "gpp", 1985, 2014)
            pr_raw, _ = open_cmip6_var_1p0(fs, str(r["historical_pr_zstore"]), "pr", 1985, 2014)
            tas_k, _ = open_cmip6_var_1p0(fs, str(r["historical_tas_zstore"]), "tas", 1985, 2014)

            days = t_h.days_in_month.values.astype(np.float32)[:, None, None]
            gpp_h = np.maximum(gpp_raw * np.float32(1000.0 * 86400.0) * days, 0.0)
            pr_h = np.maximum(pr_raw * np.float32(86400.0) * days, 0.0)
            pet_h = compute_oudin_pet_monthly(tas_k, TARGET_LAT, t_h)
            with np.errstate(invalid="ignore"):
                ai_h = np.where(np.nanmean(pet_h, axis=0) * 12.0 > 1.0, (np.nanmean(pr_h, axis=0) * 12.0) / (np.nanmean(pet_h, axis=0) * 12.0), np.nan)
                ann_gpp_h = np.nanmean(gpp_h, axis=0) * 12.0
                tas_mean_h = np.nanmean(tas_k, axis=0)
            dry_veg_h = np.isfinite(ai_h) & (ai_h < AI_DRYLAND_THRESH) & np.isfinite(ann_gpp_h) & (ann_gpp_h >= MIN_ANNUAL_GPP) & np.isfinite(sm1m).any(axis=0)
            spei_h = compute_spei3_oudin(pr_h, pet_h, t_h.month.values)

            res_1m = evaluate_window_metrics(sm1m, gpp_h, spei_h, tas_mean_h, t_h.month.values, dry_veg_h, area_1d, f"{src}_mrsol_0_1m")
            bias_1m = 100.0 * (float(res_1m["t_bio_mean"]) - obs_tbio_mrso) / obs_tbio_mrso
            bias_mrso = 100.0 * (float(h_orig["t_bio_mean"]) - obs_tbio_mrso) / obs_tbio_mrso
            logger.info(
                "    -> %s (col=%.1fm): tau mrso=%.2f -> mrsol_1m=%.2f -> mrsos=%.2f | T_resid: mrso=%.2f (%+.1f%%) -> mrsol_1m=%.2f (%+.1f%%) -> mrsos=%.2f (%+.1f%%)",
                src, max_dm, float(h_orig["tau_root_med"]), float(res_1m["tau_root_med"]), float(m_surf["tau_surf_mrsos_mo"]),
                float(h_orig["t_bio_mean"]), bias_mrso, float(res_1m["t_bio_mean"]), bias_1m,
                float(m_surf["T_bio_mrsos_mo"]), float(m_surf["T_bio_Bias_mrsos_pct"]),
            )
            mrsol_model_rows.append({
                "audit_section": "P1_3_Depth_Model",
                "group": src,
                "family": fam,
                "scenario": "historical",
                "period": "1985-2014",
                "has_mrsol": True,
                "model_total_depth_m": round(max_dm, 2),
                "mrsol_n_layers_0_1m": n_lay,
                "tau_mrso_mo": float(h_orig["tau_root_med"]),
                "tau_mrsol_1m_mo": float(res_1m["tau_root_med"]),
                "tau_mrsos_10cm_mo": float(m_surf["tau_surf_mrsos_mo"]),
                "t_hydro_mrso": float(h_orig["t_hydro_mean"]),
                "t_resid_mrso": float(h_orig["t_bio_mean"]),
                "t_resid_bias_mrso_pct": bias_mrso,
                "t_hydro_mrsol_1m": float(res_1m["t_hydro_mean"]),
                "t_resid_mrsol_1m": float(res_1m["t_bio_mean"]),
                "t_resid_bias_mrsol_1m_pct": bias_1m,
                "t_hydro_mrsos_10cm": float(m_surf["T_hydro_mrsos_mo"]),
                "t_resid_mrsos_10cm": float(m_surf["T_bio_mrsos_mo"]),
                "t_resid_bias_mrsos_10cm_pct": float(m_surf["T_bio_Bias_mrsos_pct"]),
            })
            del sm1m, gpp_raw, pr_raw, tas_k, gpp_h, pr_h, pet_h, spei_h
            gc.collect()
        except Exception as exc:
            logger.error("    Failed mrsol for %s: %s", src, exc)

    df_depth = pd.DataFrame(mrsol_model_rows)
    audit_rows.extend(mrsol_model_rows)

    # Summarize 8-model mrsol MME Median (Unweighted, Family-Weighted, Single-Rep)
    df_m8 = df_depth[df_depth["has_mrsol"] == True].copy()
    if len(df_m8) > 0:
        w_m8 = df_m8["group"].map(lambda m: 0.5 if m in ("CNRM-CM6-1", "CNRM-ESM2-1") else 1.0).values
        df_m7_rep = df_m8[df_m8["group"] != "CNRM-CM6-1"]
        for s_lbl, sub_d, w_arr in (
            ("MME_mrsol_8Models_Unweighted", df_m8, np.ones(len(df_m8))),
            ("MME_mrsol_7Families_Weighted", df_m8, w_m8),
            ("MME_mrsol_7Families_SingleRep", df_m7_rep, np.ones(len(df_m7_rep))),
        ):
            r_sum = {
                "audit_section": "P1_3_Depth_MME",
                "group": s_lbl,
                "family": f"n={len(sub_d)}",
                "scenario": "historical",
                "period": "1985-2014",
                "has_mrsol": True,
                "model_total_depth_m": np.nan,
                "mrsol_n_layers_0_1m": np.nan,
                "tau_mrso_mo": weighted_median(sub_d["tau_mrso_mo"].values, w_arr),
                "tau_mrsol_1m_mo": weighted_median(sub_d["tau_mrsol_1m_mo"].values, w_arr),
                "tau_mrsos_10cm_mo": weighted_median(sub_d["tau_mrsos_10cm_mo"].values, w_arr),
                "t_hydro_mrso": weighted_median(sub_d["t_hydro_mrso"].values, w_arr),
                "t_resid_mrso": weighted_median(sub_d["t_resid_mrso"].values, w_arr),
                "t_resid_bias_mrso_pct": weighted_median(sub_d["t_resid_bias_mrso_pct"].values, w_arr),
                "t_hydro_mrsol_1m": weighted_median(sub_d["t_hydro_mrsol_1m"].values, w_arr),
                "t_resid_mrsol_1m": weighted_median(sub_d["t_resid_mrsol_1m"].values, w_arr),
                "t_resid_bias_mrsol_1m_pct": weighted_median(sub_d["t_resid_bias_mrsol_1m_pct"].values, w_arr),
                "t_hydro_mrsos_10cm": weighted_median(sub_d["t_hydro_mrsos_10cm"].values, w_arr),
                "t_resid_mrsos_10cm": weighted_median(sub_d["t_resid_mrsos_10cm"].values, w_arr),
                "t_resid_bias_mrsos_10cm_pct": weighted_median(sub_d["t_resid_bias_mrsos_10cm_pct"].values, w_arr),
            }
            audit_rows.append(r_sum)
            logger.info(
                "  %-30s | tau: mrso=%.2f, mrsol_1m=%.2f, mrsos=%.2f | T_resid bias: mrso=%+.1f%%, mrsol_1m=%+.1f%%, mrsos=%+.1f%%",
                s_lbl, r_sum["tau_mrso_mo"], r_sum["tau_mrsol_1m_mo"], r_sum["tau_mrsos_10cm_mo"],
                r_sum["t_resid_bias_mrso_pct"], r_sum["t_resid_bias_mrsol_1m_pct"], r_sum["t_resid_bias_mrsos_10cm_pct"],
            )

    # =========================================================================
    # PART 2 (P1-4): Model-Family Weighting & Single-Rep Independent Subsets
    #                (Combined with Stage 1 Deduplicated Carbon Accounting)
    # =========================================================================
    logger.info("-" * 100)
    logger.info("PART 2 (P1-4): MODEL-FAMILY NON-INDEPENDENCE WEIGHTING & DEDUP CARBON PROJECTIONS")
    logger.info("-" * 100)

    # Merge Stage 1 dedup model table with original modern/historical T_bio & mrsos
    mod_dedup = dedup_df[dedup_df["row_type"] == "Model"].copy()
    hist_dedup_by_src = mod_dedup[mod_dedup["scenario"] == "historical"].set_index("source_id")["c_tot_dedup_PgC"].to_dict()

    # For obs-constrained scaling: use historical 1985-2014 dedup C_tot vs OBS 1.0 deg dedup C_tot (12.677 Pg C, scaled 30/24.83 yr = 15.314 Pg C for 30-yr equivalent?
    # Wait: in original run_cmip6_phase3.py, scaling factor was OBS_25yr / model_modern_25yr. Here we compute both raw dedup C_tot and obs-constrained using ratio OBS_dedup_all / model_hist_dedup * (30/24.833) -> actually use exact same ratio: model_fut_dedup / model_hist_dedup * OBS_30yr_equiv!)
    obs_30yr_equiv_dedup = obs_dedup_ctot * (360.0 / 298.0)  # 12.677 * 1.208 = 15.314 Pg C per 30 yr

    # Build family-weighted & single-rep summaries across all scenarios/periods
    for (scen, per), g in mod_dedup.groupby(["scenario", "period"]):
        g = g.copy()
        g["family"] = g["source_id"].map(MODEL_FAMILY)
        # Observationally constrained 30-yr dedup C_tot per model: (fut_dedup / hist_dedup) * obs_30yr_equiv_dedup
        g["c_tot_dedup_obs_constrained_PgC"] = [
            float(r["c_tot_dedup_PgC"]) / max(hist_dedup_by_src[str(r["source_id"])], 1e-6) * obs_30yr_equiv_dedup
            for _, r in g.iterrows()
        ]
        # Merge T_bio from orig10_df
        orig_sub = orig10_df[(orig10_df["scenario"] == scen) & (orig10_df["period"] == per)].set_index("source_id")
        g["t_resid_mrso"] = g["source_id"].map(orig_sub["t_bio_mean"])
        g["t_resid_bias_mrso_pct"] = 100.0 * (g["t_resid_mrso"] - obs_tbio_mrso) / obs_tbio_mrso

        # Compute family weights (1 / count_in_family within this scenario)
        fam_counts = g["family"].value_counts().to_dict()
        w_fam = g["family"].map(lambda f: 1.0 / fam_counts[f]).values

        # Single-representative subset: drop CNRM-CM6-1 always; drop CanESM5 if CanESM5-CanOE is present in this scenario
        drop_list = ["CNRM-CM6-1"]
        if "CanESM5-CanOE" in g["source_id"].values:
            drop_list.append("CanESM5")
        g_rep = g[~g["source_id"].isin(drop_list)].copy()

        for scheme_lbl, sub_g, w_g in (
            ("All_Unweighted", g, np.ones(len(g))),
            ("Family_Equal_Weighted", g, w_fam),
            ("Single_Rep_Independent", g_rep, np.ones(len(g_rep))),
        ):
            r_fam = {
                "audit_section": "P1_4_Family_Weighting",
                "group": scheme_lbl,
                "family": f"n_mod={len(sub_g)}, n_fam={sub_g['family'].nunique()}",
                "scenario": scen,
                "period": per,
                "has_mrsol": np.nan,
                "t_resid_mrso": weighted_median(sub_g["t_resid_mrso"].values, w_g),
                "t_resid_bias_mrso_pct": weighted_median(sub_g["t_resid_bias_mrso_pct"].values, w_g),
                "compound_frac_pct_wmed": weighted_median(sub_g["compound_frac_pct"].values, w_g),
                "compound_frac_pct_wmean": weighted_mean(sub_g["compound_frac_pct"].values, w_g),
                "c_tot_orig_PgC_wmed": weighted_median(sub_g["c_tot_orig_PgC"].values, w_g),
                "c_tot_dedup_PgC_wmed": weighted_median(sub_g["c_tot_dedup_PgC"].values, w_g),
                "legacy_share_dedup_pct_wmed": weighted_median(sub_g["legacy_share_dedup_pct"].values, w_g),
                "c_tot_dedup_obs_constrained_PgC_wmed": weighted_median(sub_g["c_tot_dedup_obs_constrained_PgC"].values, w_g),
            }
            audit_rows.append(r_fam)
            logger.info(
                "  %-10s %-9s | %-22s (%-17s) | T_resid_bias=%+5.1f%% | Comp=%4.1f%% | Dedup C_tot=%5.2f PgC | ObsConst=%5.2f PgC",
                scen, per, scheme_lbl, r_fam["family"], r_fam["t_resid_bias_mrso_pct"],
                r_fam["compound_frac_pct_wmed"], r_fam["c_tot_dedup_PgC_wmed"], r_fam["c_tot_dedup_obs_constrained_PgC_wmed"],
            )

    # Also add modern mrsos family-weighted & single-rep T_resid underestimation
    m10 = mrsos_df[mrsos_df["Model"].isin(MODEL_FAMILY.keys())].copy()
    m10["family"] = m10["Model"].map(MODEL_FAMILY)
    fc10 = m10["family"].value_counts().to_dict()
    w10 = m10["family"].map(lambda f: 1.0 / fc10[f]).values
    m8_rep = m10[~m10["Model"].isin(["CNRM-CM6-1", "CanESM5"])].copy()
    for scheme_lbl, sub_m, w_m in (
        ("All_Unweighted", m10, np.ones(len(m10))),
        ("Family_Equal_Weighted", m10, w10),
        ("Single_Rep_Independent", m8_rep, np.ones(len(m8_rep))),
    ):
        r_ms = {
            "audit_section": "P1_4_Family_mrsos_Modern",
            "group": scheme_lbl,
            "family": f"n_mod={len(sub_m)}, n_fam={sub_m['family'].nunique()}",
            "scenario": "modern",
            "period": "2000-2024",
            "t_resid_mrso": weighted_median(sub_m["T_bio_mrso_mo"].values, w_m),
            "t_resid_bias_mrso_pct": weighted_median(sub_m["T_bio_Bias_mrso_pct"].values, w_m),
            "t_resid_mrsos_10cm": weighted_median(sub_m["T_bio_mrsos_mo"].values, w_m),
            "t_resid_bias_mrsos_10cm_pct": weighted_median(sub_m["T_bio_Bias_mrsos_pct"].values, w_m),
        }
        audit_rows.append(r_ms)
        logger.info(
            "  MODERN mrsos vs mrso | %-22s (%-17s) | mrso T_resid bias=%+5.1f%% | mrsos T_resid bias=%+5.1f%%",
            scheme_lbl, r_ms["family"], r_ms["t_resid_bias_mrso_pct"], r_ms["t_resid_bias_mrsos_10cm_pct"],
        )

    out_csv = OUT_DIR / "p1_cmip6_depth_and_family_audit.csv"
    pd.DataFrame(audit_rows).to_csv(out_csv, index=False)
    logger.info("Saved %s (%d rows) | Peak RSS=%.1f MB", out_csv, len(audit_rows), get_peak_mb())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
