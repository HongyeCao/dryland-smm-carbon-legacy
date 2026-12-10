#!/usr/bin/env python3
"""
Strategy B: CMIP6 Unified Soil Depth (mrsos, 0-10 cm) vs. ERA5-Land swvl1 (0-7 cm)
Modern-Period (2000-03..2024-12) Sensitivity Control Experiment.

Reuses the exact Pangeo GCS Zarr anonymous streaming pipeline, 1.0 deg x 1.0 deg
dryland vegetated grid, Oudin PET, SPEI-3, active growing season, and
T_hydro / T_bio decomposition from src/cmip6/run_cmip6_phase3.py.
"""

from __future__ import annotations

import gc
import json
import logging
import resource
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import gcsfs
import netCDF4 as nc4
import numpy as np
import pandas as pd
from scipy import stats
import xarray as xr

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cmip6.run_cmip6_phase3 import (
    AI_DRYLAND_THRESH,
    ALIGNED_NC,
    MIN_ANNUAL_GPP,
    PANGEO_CATALOG_URL,
    TARGET_LAT,
    TARGET_LON,
    compute_oudin_pet_monthly,
    compute_pixel_area_m2,
    compute_spei3_oudin,
    evaluate_window_metrics,
    open_cmip6_var_1p0,
)

TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
SI_TABLE_DIR = TABLE_DIR / "si"
LOG_DIR = PROJECT_ROOT / "outputs" / "logs"
CACHE_DIR = Path("/tmp/smm_nc_cache/cmip6_mrsos_control")

CATALOG_CSV = TABLE_DIR / "cmip6_phase3_model_catalog_expanded.csv"
ORIG_ALL10_CSV = TABLE_DIR / "phase3_cmip6_all10_models.csv"
OUT_CSV = SI_TABLE_DIR / "STable13_cmip6_mrsos_depth_control.csv"
OUT_MD = SI_TABLE_DIR / "STable13_cmip6_mrsos_depth_control.md"
LOG_FILE = LOG_DIR / "cmip6_mrsos_depth_control.log"


def setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("cmip6_mrsos_depth_control")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(log_path, mode="w", encoding="utf-8")):
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


def get_peak_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def compute_obs_swvl1_1p0(logger: logging.Logger) -> Dict[str, Dict[str, float]]:
    """Aggregate local 0.25 deg ERA5-Land swvl1 (0-7 cm) + GOSIF GPP + ERA5 T2m/P to 1.0 deg (4x4)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / "obs_swvl1_1p0_benchmark.json"
    if cache_path.exists():
        with open(cache_path, "r", encoding="utf-8") as fh:
            res = json.load(fh)
        logger.info("Loaded cached 1.0 deg ERA5-Land swvl1 obs benchmark from %s", cache_path)
        return res

    logger.info("Building 1.0 deg ERA5-Land swvl1 (0-7 cm) Observational Benchmark (2000-03..2024-12) ...")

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

        def _load_c(vname: str, sl_t: slice) -> np.ndarray:
            raw = ds.variables[vname][sl_t, :, :]
            a = np.ma.filled(raw, np.nan).astype(np.float32) if np.ma.isMaskedArray(raw) else np.asarray(raw, dtype=np.float32)
            out = _coarsen4(a)
            del raw, a
            return out

        tp_1 = _load_c("tp", slice(t0, None))
        t2m_1 = _load_c("t2m", slice(t0, None))
        gpp_1 = _load_c("gpp", slice(t0, None))
        swvl1_1 = _load_c("swvl1", slice(t0, None))
        crop_raw = ds.variables["crop_pct"][:, :]
        crop_1 = _coarsen4(
            np.ma.filled(crop_raw, np.nan).astype(np.float32)
            if np.ma.isMaskedArray(crop_raw)
            else np.asarray(crop_raw, dtype=np.float32)
        )

    pet_1 = compute_oudin_pet_monthly(t2m_1, TARGET_LAT, times_c)
    spei3_1 = compute_spei3_oudin(tp_1, pet_1, times_c.month.values)

    with np.errstate(invalid="ignore"):
        ann_tp = np.nanmean(tp_1, axis=0) * 12.0
        ann_pet = np.nanmean(pet_1, axis=0) * 12.0
        ann_gpp = np.nanmean(gpp_1, axis=0) * 12.0
        tas_mean_1 = np.nanmean(t2m_1, axis=0)
        ai_oud = np.where(ann_pet > 1.0, ann_tp / ann_pet, np.nan)

    dry_veg_all = np.isfinite(ai_oud) & (ai_oud < AI_DRYLAND_THRESH) & np.isfinite(ann_gpp) & (ann_gpp >= MIN_ANNUAL_GPP)
    dry_veg_nat = dry_veg_all & np.isfinite(crop_1) & (crop_1 <= 20.0)
    area_1d = compute_pixel_area_m2(TARGET_LAT, 1.0, 1.0)

    res_all = evaluate_window_metrics(
        swvl1_1, gpp_1, spei3_1, tas_mean_1, times_c.month.values, dry_veg_all, area_1d, "OBS_swvl1_1p0_Dryland_All"
    )
    res_nat = evaluate_window_metrics(
        swvl1_1, gpp_1, spei3_1, tas_mean_1, times_c.month.values, dry_veg_nat, area_1d, "OBS_swvl1_1p0_Dryland_Nat"
    )
    bundle = {"all_dryland": res_all, "natural_dryland": res_nat}
    with open(cache_path, "w", encoding="utf-8") as fh:
        json.dump(bundle, fh, indent=2)

    del tp_1, t2m_1, gpp_1, swvl1_1, pet_1, spei3_1
    gc.collect()
    return bundle


def open_cmip6_daily_to_monthly_1p0(
    fs: gcsfs.GCSFileSystem,
    zstore: str,
    var_name: str,
    start_yr: int,
    end_yr: int,
) -> Tuple[np.ndarray, pd.DatetimeIndex]:
    """Open daily CMIP6 Zarr, aggregate to calendar-month means over [start_yr..end_yr], and regrid to 1.0 deg."""
    time_coder = xr.coders.CFDatetimeCoder(use_cftime=True)
    ds = xr.open_zarr(fs.get_mapper(zstore), consolidated=True, decode_times=time_coder)
    da = ds[var_name]

    ren = {}
    if "latitude" in da.dims and "lat" not in da.dims:
        ren["latitude"] = "lat"
    if "longitude" in da.dims and "lon" not in da.dims:
        ren["longitude"] = "lon"
    if ren:
        da = da.rename(ren)

    yrs = np.array([int(t.year) for t in da["time"].values])
    mos = np.array([int(t.month) for t in da["time"].values])
    sel_idx = np.where((yrs >= start_yr) & (yrs <= end_yr))[0]
    da = da.isel(time=sel_idx)
    yrs = yrs[sel_idx]
    mos = mos[sel_idx]

    lon_vals = ((da["lon"].values.astype(np.float64) + 180.0) % 360.0) - 180.0
    da = da.assign_coords(lon=lon_vals).sortby("lon")
    _, uniq_lon = np.unique(da["lon"].values, return_index=True)
    if len(uniq_lon) < da.sizes["lon"]:
        da = da.isel(lon=uniq_lon)
    da = da.sortby("lat").sel(lat=slice(-64.0, 79.0))

    # Load and average daily steps into monthly means
    arr_d = da.load().values.astype(np.float32)
    ym_keys = yrs * 100 + mos
    uniq_ym = np.unique(ym_keys)
    n_mo = len(uniq_ym)
    arr_m = np.full((n_mo, arr_d.shape[1], arr_d.shape[2]), np.nan, dtype=np.float32)
    with np.errstate(invalid="ignore"):
        for idx, ym in enumerate(uniq_ym):
            arr_m[idx] = np.nanmean(arr_d[ym_keys == ym], axis=0)

    times = pd.to_datetime([f"{ym // 100:04d}-{ym % 100:02d}-01" for ym in uniq_ym])
    da_m = xr.DataArray(
        arr_m,
        coords={"time": times, "lat": da["lat"].values, "lon": da["lon"].values},
        dims=("time", "lat", "lon"),
    )
    west = da_m.isel(lon=-1).assign_coords(lon=float(da_m["lon"].values[-1]) - 360.0)
    east = da_m.isel(lon=0).assign_coords(lon=float(da_m["lon"].values[0]) + 360.0)
    da_pad = xr.concat([west, da_m, east], dim="lon")
    da_1p0 = da_pad.interp(lat=TARGET_LAT, lon=TARGET_LON, method="linear").astype(np.float32)
    arr = da_1p0.values
    ds.close()
    del da, arr_d, arr_m, da_m, west, east, da_pad, da_1p0
    return arr, times


def lookup_mrsos_stores(cat: pd.DataFrame, logger: logging.Logger) -> Dict[str, Dict[str, str]]:
    """Lookup mrsos (Lmon preferred; day fallback if Lmon absent) zstores from Pangeo CMIP6 catalog."""
    pangeo_cache = CACHE_DIR / "pangeo_cmip6_mrsos_subset.csv"
    if pangeo_cache.exists():
        sub = pd.read_csv(pangeo_cache)
    else:
        logger.info("Fetching Pangeo CMIP6 catalog for mrsos lookup ...")
        pangeo = pd.read_csv(PANGEO_CATALOG_URL)
        sub = pangeo[(pangeo["variable_id"] == "mrsos") & (pangeo["table_id"].isin(["Lmon", "day"]))].copy()
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        sub.to_csv(pangeo_cache, index=False)

    stores: Dict[str, Dict[str, str]] = {}
    for _, r in cat.iterrows():
        src = str(r["source_id"])
        mem = str(r["member_id"])
        stitch_exp = "ssp245" if bool(r["has_ssp245"]) else "ssp585"

        def _pick(exp: str) -> Tuple[str, str]:
            for tbl in ("Lmon", "day"):
                m = sub[
                    (sub["source_id"] == src)
                    & (sub["member_id"] == mem)
                    & (sub["experiment_id"] == exp)
                    & (sub["table_id"] == tbl)
                ]
                if len(m) > 0:
                    return str(m.iloc[-1]["zstore"]), tbl
            raise KeyError(f"No mrsos store found for {src} {mem} {exp}")

        h_store, h_tbl = _pick("historical")
        f_store, f_tbl = _pick(stitch_exp)
        stores[src] = {
            "stitch_exp": stitch_exp,
            "hist_zstore": h_store,
            "hist_table": h_tbl,
            "fut_zstore": f_store,
            "fut_table": f_tbl,
        }
        logger.info("  Catalog mrsos | %-14s (%s) | hist=%s | %s=%s", src, mem, h_tbl, stitch_exp, f_tbl)
    return stores


def process_model_mrsos(
    row: pd.Series,
    mrsos_info: Dict[str, str],
    fs: gcsfs.GCSFileSystem,
    logger: logging.Logger,
) -> Dict[str, object]:
    """Run 2000-03..2024-12 modern benchmark using mrsos (0-10 cm) for one CMIP6 ESM."""
    src = str(row["source_id"])
    mem = str(row["member_id"])
    stitch_exp = mrsos_info["stitch_exp"]
    area_1d = compute_pixel_area_m2(TARGET_LAT, 1.0, 1.0)
    logger.info("Processing mrsos modern control: %s (%s) [hist + %s]", src, mem, stitch_exp)

    def _load_mrsos(zstore: str, tbl: str, y0: int, y1: int) -> Tuple[np.ndarray, pd.DatetimeIndex]:
        if tbl == "Lmon":
            raw, t_idx = open_cmip6_var_1p0(fs, zstore, "mrsos", y0, y1)
        else:
            raw, t_idx = open_cmip6_daily_to_monthly_1p0(fs, zstore, "mrsos", y0, y1)
        sm = np.where(np.isfinite(raw) & (raw > 0.0), raw, np.nan).astype(np.float32)
        del raw
        return sm, t_idx

    def _load_other(exp: str, y0: int, y1: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, pd.DatetimeIndex]:
        gpp_raw, t_idx = open_cmip6_var_1p0(fs, str(row[f"{exp}_gpp_zstore"]), "gpp", y0, y1)
        pr_raw, _ = open_cmip6_var_1p0(fs, str(row[f"{exp}_pr_zstore"]), "pr", y0, y1)
        tas_k, _ = open_cmip6_var_1p0(fs, str(row[f"{exp}_tas_zstore"]), "tas", y0, y1)
        days = t_idx.days_in_month.values.astype(np.float32)[:, None, None]
        gpp_mo = np.maximum(gpp_raw * np.float32(1000.0 * 86400.0) * days, 0.0)
        pr_mo = np.maximum(pr_raw * np.float32(86400.0) * days, 0.0)
        del gpp_raw, pr_raw
        return gpp_mo, pr_mo, tas_k, t_idx

    sm_h, t_h = _load_mrsos(mrsos_info["hist_zstore"], mrsos_info["hist_table"], 2000, 2014)
    gpp_h, pr_h, tas_h, _ = _load_other("historical", 2000, 2014)

    sm_f, t_f = _load_mrsos(mrsos_info["fut_zstore"], mrsos_info["fut_table"], 2015, 2024)
    gpp_f, pr_f, tas_f, _ = _load_other(stitch_exp, 2015, 2024)

    idx_2000 = np.where(t_h >= pd.Timestamp("2000-03-01"))[0]
    sm_mod = np.concatenate([sm_h[idx_2000], sm_f], axis=0)
    gpp_mod = np.concatenate([gpp_h[idx_2000], gpp_f], axis=0)
    pr_mod = np.concatenate([pr_h[idx_2000], pr_f], axis=0)
    tas_mod = np.concatenate([tas_h[idx_2000], tas_f], axis=0)
    t_mod = t_h[idx_2000].append(t_f)

    pet_mod = compute_oudin_pet_monthly(tas_mod, TARGET_LAT, t_mod)
    spei_mod = compute_spei3_oudin(pr_mod, pet_mod, t_mod.month.values)

    with np.errstate(invalid="ignore"):
        ann_pet = np.nanmean(pet_mod, axis=0) * 12.0
        ann_pr = np.nanmean(pr_mod, axis=0) * 12.0
        ai_mod = np.where(ann_pet > 1.0, ann_pr / ann_pet, np.nan)
        ann_gpp_mod = np.nanmean(gpp_mod, axis=0) * 12.0
        tas_mean_mod = np.nanmean(tas_mod, axis=0)

    dry_veg_mod = (
        np.isfinite(ai_mod)
        & (ai_mod < AI_DRYLAND_THRESH)
        & np.isfinite(ann_gpp_mod)
        & (ann_gpp_mod >= MIN_ANNUAL_GPP)
        & np.isfinite(sm_mod).any(axis=0)
    )

    metrics = evaluate_window_metrics(
        sm_mod, gpp_mod, spei_mod, tas_mean_mod, t_mod.month.values, dry_veg_mod, area_1d, f"Modern_mrsos_{src}"
    )

    del sm_h, gpp_h, pr_h, tas_h, sm_f, gpp_f, pr_f, tas_f, sm_mod, gpp_mod, pr_mod, tas_mod, pet_mod, spei_mod
    gc.collect()

    logger.info(
        "  [%s] mrsos (%s) | pix=%d | tau_surf=%.2f | T_tot=%.2f | T_hyd=%.2f (%.1f%%) | T_bio=%.2f | RSS=%.1f MB",
        src,
        mrsos_info["hist_table"],
        metrics["n_dry_veg_pix"],
        metrics["tau_root_med"],
        metrics["t_total_mean"],
        metrics["t_hydro_mean"],
        metrics["hydro_share_pct"],
        metrics["t_bio_mean"],
        get_peak_mb(),
    )
    return {
        "source_id": src,
        "member_id": mem,
        "stitch_exp": stitch_exp,
        "mrsos_table": mrsos_info["hist_table"],
        **metrics,
    }


def main() -> int:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    SI_TABLE_DIR.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(LOG_FILE)

    logger.info("=" * 100)
    logger.info("CMIP6 Unified Surface Soil Depth (mrsos 0-10 cm) vs. ERA5-Land swvl1 (0-7 cm) Control Experiment")
    logger.info("=" * 100)

    # 1. Observational 1.0 deg swvl1 benchmark
    obs_swvl1 = compute_obs_swvl1_1p0(logger)
    obs_swvl1_all = obs_swvl1["all_dryland"]
    obs_swvl1_nat = obs_swvl1["natural_dryland"]

    # Load original 1.0 deg GLEAM SMrz obs & CMIP6 mrso modern results
    orig_df = pd.read_csv(ORIG_ALL10_CSV)
    obs_gleam_all = orig_df[(orig_df["source_id"] == "OBS_GLEAM_GOSIF") & (orig_df["member_id"] == "all_dryland")].iloc[0]
    cmip_mrso_mod = orig_df[(orig_df["source_id"] != "OBS_GLEAM_GOSIF") & (orig_df["scenario"] == "modern")].set_index("source_id")

    logger.info(
        "OBS 1.0 deg ERA5-Land swvl1 (0-7 cm) All Dryland: pix=%d | tau_surf=%.2f | T_tot=%.2f | T_hyd=%.2f (%.1f%%) | T_bio=%.2f",
        obs_swvl1_all["n_dry_veg_pix"],
        obs_swvl1_all["tau_root_med"],
        obs_swvl1_all["t_total_mean"],
        obs_swvl1_all["t_hydro_mean"],
        obs_swvl1_all["hydro_share_pct"],
        obs_swvl1_all["t_bio_mean"],
    )
    logger.info(
        "OBS 1.0 deg GLEAM SMrz (Root-Zone)   All Dryland: pix=%d | tau_root=%.2f | T_tot=%.2f | T_hyd=%.2f (%.1f%%) | T_bio=%.2f",
        int(obs_gleam_all["n_dry_veg_pix"]),
        float(obs_gleam_all["tau_root_med"]),
        float(obs_gleam_all["t_total_mean"]),
        float(obs_gleam_all["t_hydro_mean"]),
        float(obs_gleam_all["hydro_share_pct"]),
        float(obs_gleam_all["t_bio_mean"]),
    )

    # 2. Run all 10 CMIP6 ESMs with mrsos
    cat = pd.read_csv(CATALOG_CSV)
    mrsos_stores = lookup_mrsos_stores(cat, logger)
    fs = gcsfs.GCSFileSystem(token="anon")

    model_rows: List[Dict[str, object]] = []
    for _, row in cat.iterrows():
        src = str(row["source_id"])
        mem = str(row["member_id"])
        m_cache = CACHE_DIR / f"mrsos_{src}_{mem}.json"
        if m_cache.exists():
            with open(m_cache, "r", encoding="utf-8") as fh:
                res = json.load(fh)
            logger.info("[CACHE] Loaded mrsos results for %s", src)
        else:
            res = process_model_mrsos(row, mrsos_stores[src], fs, logger)
            with open(m_cache, "w", encoding="utf-8") as fh:
                json.dump(res, fh, indent=2)
        model_rows.append(res)

    # 3. Assemble side-by-side comparison table (STable 13)
    obs_tbio_swvl1 = float(obs_swvl1_all["t_bio_mean"])
    obs_tbio_gleam = float(obs_gleam_all["t_bio_mean"])

    comp_rows: List[Dict[str, object]] = []
    for r in model_rows:
        src = str(r["source_id"])
        mr = cmip_mrso_mod.loc[src]
        tbio_mrsos = float(r["t_bio_mean"])
        tbio_mrso = float(mr["t_bio_mean"])
        bias_mrsos_pct = 100.0 * (tbio_mrsos - obs_tbio_swvl1) / obs_tbio_swvl1
        bias_mrso_pct = 100.0 * (tbio_mrso - obs_tbio_gleam) / obs_tbio_gleam

        comp_rows.append(
            {
                "Model": src,
                "Member": str(r["member_id"]),
                "mrsos_Source": f"{r['mrsos_table']} ({r['stitch_exp']})",
                "tau_surf_mrsos_mo": round(float(r["tau_root_med"]), 2),
                "T_total_mrsos_mo": round(float(r["t_total_mean"]), 2),
                "T_hydro_mrsos_mo": round(float(r["t_hydro_mean"]), 2),
                "Hydro_Share_mrsos_pct": round(float(r["hydro_share_pct"]), 1),
                "T_bio_mrsos_mo": round(tbio_mrsos, 2),
                "T_bio_Bias_mrsos_pct": round(bias_mrsos_pct, 1),
                "tau_root_mrso_mo": round(float(mr["tau_root_med"]), 2),
                "T_hydro_mrso_mo": round(float(mr["t_hydro_mean"]), 2),
                "Hydro_Share_mrso_pct": round(float(mr["hydro_share_pct"]), 1),
                "T_bio_mrso_mo": round(tbio_mrso, 2),
                "T_bio_Bias_mrso_pct": round(bias_mrso_pct, 1),
                "Underestimates_T_bio_mrsos": "Yes" if tbio_mrsos < obs_tbio_swvl1 else "No",
            }
        )

    esm_df = pd.DataFrame(comp_rows)

    # Summary statistics across 10 ESMs
    n_under_mrsos = int((esm_df["T_bio_mrsos_mo"] < obs_tbio_swvl1).sum())
    n_under_mrso = int((esm_df["T_bio_mrso_mo"] < obs_tbio_gleam).sum())

    r_pear, p_pear = stats.pearsonr(esm_df["T_bio_mrso_mo"], esm_df["T_bio_mrsos_mo"])
    rho_spear, p_spear = stats.spearmanr(esm_df["T_bio_mrso_mo"], esm_df["T_bio_mrsos_mo"])

    med_tau_s = float(esm_df["tau_surf_mrsos_mo"].median())
    iqr_tau_s = float(np.subtract(*np.percentile(esm_df["tau_surf_mrsos_mo"], [75, 25])))
    med_ttot_s = float(esm_df["T_total_mrsos_mo"].median())
    med_thyd_s = float(esm_df["T_hydro_mrsos_mo"].median())
    med_hsh_s = float(esm_df["Hydro_Share_mrsos_pct"].median())
    med_tbio_s = float(esm_df["T_bio_mrsos_mo"].median())
    iqr_tbio_s = float(np.subtract(*np.percentile(esm_df["T_bio_mrsos_mo"], [75, 25])))
    med_bias_s = 100.0 * (med_tbio_s - obs_tbio_swvl1) / obs_tbio_swvl1

    med_tau_r = float(esm_df["tau_root_mrso_mo"].median())
    med_thyd_r = float(esm_df["T_hydro_mrso_mo"].median())
    med_hsh_r = float(esm_df["Hydro_Share_mrso_pct"].median())
    med_tbio_r = float(esm_df["T_bio_mrso_mo"].median())
    iqr_tbio_r = float(np.subtract(*np.percentile(esm_df["T_bio_mrso_mo"], [75, 25])))
    med_bias_r = 100.0 * (med_tbio_r - obs_tbio_gleam) / obs_tbio_gleam

    summary_rows = [
        {
            "Model": "CMIP6 MME Median",
            "Member": "10 ESMs",
            "mrsos_Source": f"r={r_pear:.2f}, rho={rho_spear:.2f}",
            "tau_surf_mrsos_mo": round(med_tau_s, 2),
            "T_total_mrsos_mo": round(med_ttot_s, 2),
            "T_hydro_mrsos_mo": round(med_thyd_s, 2),
            "Hydro_Share_mrsos_pct": round(med_hsh_s, 1),
            "T_bio_mrsos_mo": round(med_tbio_s, 2),
            "T_bio_Bias_mrsos_pct": round(med_bias_s, 1),
            "tau_root_mrso_mo": round(med_tau_r, 2),
            "T_hydro_mrso_mo": round(med_thyd_r, 2),
            "Hydro_Share_mrso_pct": round(med_hsh_r, 1),
            "T_bio_mrso_mo": round(med_tbio_r, 2),
            "T_bio_Bias_mrso_pct": round(med_bias_r, 1),
            "Underestimates_T_bio_mrsos": f"{n_under_mrsos}/10",
        },
        {
            "Model": "CMIP6 MME IQR",
            "Member": "Q75-Q25",
            "mrsos_Source": "-",
            "tau_surf_mrsos_mo": round(iqr_tau_s, 2),
            "T_total_mrsos_mo": round(float(np.subtract(*np.percentile(esm_df["T_total_mrsos_mo"], [75, 25]))), 2),
            "T_hydro_mrsos_mo": round(float(np.subtract(*np.percentile(esm_df["T_hydro_mrsos_mo"], [75, 25]))), 2),
            "Hydro_Share_mrsos_pct": round(float(np.subtract(*np.percentile(esm_df["Hydro_Share_mrsos_pct"], [75, 25]))), 1),
            "T_bio_mrsos_mo": round(iqr_tbio_s, 2),
            "T_bio_Bias_mrsos_pct": round(float(np.subtract(*np.percentile(esm_df["T_bio_Bias_mrsos_pct"], [75, 25]))), 1),
            "tau_root_mrso_mo": round(float(np.subtract(*np.percentile(esm_df["tau_root_mrso_mo"], [75, 25]))), 2),
            "T_hydro_mrso_mo": round(float(np.subtract(*np.percentile(esm_df["T_hydro_mrso_mo"], [75, 25]))), 2),
            "Hydro_Share_mrso_pct": round(float(np.subtract(*np.percentile(esm_df["Hydro_Share_mrso_pct"], [75, 25]))), 1),
            "T_bio_mrso_mo": round(iqr_tbio_r, 2),
            "T_bio_Bias_mrso_pct": round(float(np.subtract(*np.percentile(esm_df["T_bio_Bias_mrso_pct"], [75, 25]))), 1),
            "Underestimates_T_bio_mrsos": "-",
        },
        {
            "Model": "OBS 1.0 deg (All Dryland)",
            "Member": "ERA5 swvl1 / GLEAM SMrz",
            "mrsos_Source": "0-7 cm / Root-Zone",
            "tau_surf_mrsos_mo": round(float(obs_swvl1_all["tau_root_med"]), 2),
            "T_total_mrsos_mo": round(float(obs_swvl1_all["t_total_mean"]), 2),
            "T_hydro_mrsos_mo": round(float(obs_swvl1_all["t_hydro_mean"]), 2),
            "Hydro_Share_mrsos_pct": round(float(obs_swvl1_all["hydro_share_pct"]), 1),
            "T_bio_mrsos_mo": round(obs_tbio_swvl1, 2),
            "T_bio_Bias_mrsos_pct": 0.0,
            "tau_root_mrso_mo": round(float(obs_gleam_all["tau_root_med"]), 2),
            "T_hydro_mrso_mo": round(float(obs_gleam_all["t_hydro_mean"]), 2),
            "Hydro_Share_mrso_pct": round(float(obs_gleam_all["hydro_share_pct"]), 1),
            "T_bio_mrso_mo": round(obs_tbio_gleam, 2),
            "T_bio_Bias_mrso_pct": 0.0,
            "Underestimates_T_bio_mrsos": "Ref",
        },
        {
            "Model": "OBS 1.0 deg (Nat Dryland)",
            "Member": "crop <= 20%",
            "mrsos_Source": "0-7 cm / Root-Zone",
            "tau_surf_mrsos_mo": round(float(obs_swvl1_nat["tau_root_med"]), 2),
            "T_total_mrsos_mo": round(float(obs_swvl1_nat["t_total_mean"]), 2),
            "T_hydro_mrsos_mo": round(float(obs_swvl1_nat["t_hydro_mean"]), 2),
            "Hydro_Share_mrsos_pct": round(float(obs_swvl1_nat["hydro_share_pct"]), 1),
            "T_bio_mrsos_mo": round(float(obs_swvl1_nat["t_bio_mean"]), 2),
            "T_bio_Bias_mrsos_pct": np.nan,
            "tau_root_mrso_mo": round(float(orig_df[(orig_df["source_id"] == "OBS_GLEAM_GOSIF") & (orig_df["member_id"] == "nat_dryland")].iloc[0]["tau_root_med"]), 2),
            "T_hydro_mrso_mo": round(float(orig_df[(orig_df["source_id"] == "OBS_GLEAM_GOSIF") & (orig_df["member_id"] == "nat_dryland")].iloc[0]["t_hydro_mean"]), 2),
            "Hydro_Share_mrso_pct": round(float(orig_df[(orig_df["source_id"] == "OBS_GLEAM_GOSIF") & (orig_df["member_id"] == "nat_dryland")].iloc[0]["hydro_share_pct"]), 1),
            "T_bio_mrso_mo": round(float(orig_df[(orig_df["source_id"] == "OBS_GLEAM_GOSIF") & (orig_df["member_id"] == "nat_dryland")].iloc[0]["t_bio_mean"]), 2),
            "T_bio_Bias_mrso_pct": np.nan,
            "Underestimates_T_bio_mrsos": "Ref (Nat)",
        },
    ]

    full_df = pd.concat([esm_df, pd.DataFrame(summary_rows)], ignore_index=True)
    full_df.to_csv(OUT_CSV, index=False)

    # Save markdown table (pure Python formatter, no tabulate dependency)
    cols = list(full_df.columns)
    md_rows = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for _, row in full_df.iterrows():
        vals = ["--" if pd.isna(row[c]) else str(row[c]) for c in cols]
        md_rows.append("| " + " | ".join(vals) + " |")
    md_table = "\n".join(md_rows)

    md_lines = [
        "# Supplementary Table 13 | CMIP6 Unified Soil Depth Control (`mrsos` 0–10 cm vs. `mrso` Total Column; 2000–2024)",
        "",
        "Comparison of modern-period (2000–2024) soil moisture memory, hydrological lock-in ($T_{\\mathrm{hydro}}$), "
        "and physiological legacy ($T_{\\mathrm{bio}}$) across all 10 independent CMIP6 ESMs at $1.0^\\circ \\times 1.0^\\circ$ "
        "under physically standardized surface soil moisture (`mrsos`, 0–10 cm; benchmarked against $4\\times 4$ coarsened "
        "ERA5-Land `swvl1`, 0–7 cm) versus total-column soil moisture (`mrso`; benchmarked against GLEAM v4.3a `SMrz`).",
        "",
        md_table,
        "",
        f"**Cross-model summary:** Under unified 0–10 cm `mrsos`, **{n_under_mrsos}/10** ESMs underestimate $T_{{\\mathrm{{bio}}}}$ "
        f"(vs. {n_under_mrso}/10 under `mrso`). MME median $T_{{\\mathrm{{bio}}}}$ is **{med_tbio_s:.2f}** (IQR {iqr_tbio_s:.2f}) GS months "
        f"vs. ERA5-Land `swvl1` observation **{obs_tbio_swvl1:.2f}** GS months (**{med_bias_s:+.1f}%** bias; compared with "
        f"{med_tbio_r:.2f} vs. {obs_tbio_gleam:.2f} GS months, **{med_bias_r:+.1f}%** under `mrso`). "
        f"Inter-model $T_{{\\mathrm{{bio}}}}$ rankings are strongly preserved (Pearson $r = {r_pear:.2f}$, $P = {p_pear:.3g}$; "
        f"Spearman $\\rho = {rho_spear:.2f}$, $P = {p_spear:.3g}$).",
    ]
    OUT_MD.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Save exact summary stats JSON for plotting script
    stats_json = CACHE_DIR / "mrsos_control_summary_stats.json"
    with open(stats_json, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "n_models": int(len(esm_df)),
                "n_under_mrsos": n_under_mrsos,
                "n_under_mrso": n_under_mrso,
                "obs_swvl1_t_bio": obs_tbio_swvl1,
                "obs_swvl1_t_hydro": float(obs_swvl1_all["t_hydro_mean"]),
                "obs_swvl1_tau": float(obs_swvl1_all["tau_root_med"]),
                "obs_gleam_t_bio": obs_tbio_gleam,
                "obs_gleam_t_hydro": float(obs_gleam_all["t_hydro_mean"]),
                "obs_gleam_tau": float(obs_gleam_all["tau_root_med"]),
                "mme_mrsos_t_bio_med": med_tbio_s,
                "mme_mrsos_t_bio_iqr": iqr_tbio_s,
                "mme_mrsos_t_bio_bias_pct": med_bias_s,
                "mme_mrso_t_bio_med": med_tbio_r,
                "mme_mrso_t_bio_iqr": iqr_tbio_r,
                "mme_mrso_t_bio_bias_pct": med_bias_r,
                "pearson_r": float(r_pear),
                "pearson_p": float(p_pear),
                "spearman_rho": float(rho_spear),
                "spearman_p": float(p_spear),
            },
            fh,
            indent=2,
        )

    logger.info("=" * 100)
    logger.info("SUMMARY | mrsos (0-10 cm) vs. ERA5-Land swvl1 (0-7 cm):")
    logger.info("  OBS swvl1 T_bio = %.2f GS mo | MME mrsos T_bio = %.2f (IQR %.2f) GS mo | Bias = %+.1f%% | Underestimating = %d/10",
                obs_tbio_swvl1, med_tbio_s, iqr_tbio_s, med_bias_s, n_under_mrsos)
    logger.info("  OBS GLEAM T_bio = %.2f GS mo | MME mrso  T_bio = %.2f (IQR %.2f) GS mo | Bias = %+.1f%% | Underestimating = %d/10",
                obs_tbio_gleam, med_tbio_r, iqr_tbio_r, med_bias_r, n_under_mrso)
    logger.info("  Inter-model correlation (mrso vs mrsos T_bio): Pearson r=%.3f (p=%.3g), Spearman rho=%.3f (p=%.3g)",
                r_pear, p_pear, rho_spear, p_spear)
    logger.info("Saved %s and %s | Peak RSS = %.1f MB", OUT_CSV, OUT_MD, get_peak_mb())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
