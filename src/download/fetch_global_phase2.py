#!/usr/bin/env python3
"""
Phase 2 (Global Drylands 0.25 deg) Multi-Source Local Data Alignment Script.

Reads all pre-downloaded local Phase 2 datasets directly and aligns them onto the
exact ERA5-Land GEE 0.25 deg reference grid (1440 x 540, lat -59.875..74.875 ascending,
lon -179.875..179.875 ascending, monthly 2000-01..2024-12):

  1. ERA5-Land (GEE GeoTIFFs, reference grid):
     data/raw/era5_gee/era5land_{swvl1,swvl_root,swvl4,et,pet,tp,t2m,d2m}_2000_2024_0p25.tif
     - 300 bands (2000-01..2024-12).
     - et/pet/tp are ALREADY positive mm month-1 and swvl_root is ALREADY depth-weighted
       from GEE (do NOT multiply by days_in_month or flip signs).
     - Latitudes flipped to strictly ascending (-59.875..74.875).
  2. GLEAM v4.3a (yearly 0.1 deg NetCDF4):
     data/raw/gleam/{E,Et,SMrz}/
     - Filters strictly to 2000..2024, resamples bilinearly to 0.25 deg reference grid,
       normalizes month-end timestamps to month-start YYYY-MM-01.
     - Outputs: gleam_e, gleam_et, gleam_smrz (records actual valid end date in QC).
  3. MODIS MCD12C1 PFT (0.25 deg GeoTIFF):
     data/raw/modis/modis_mcd12c1_pft_0p25.tif (Band 1: igbp_mode, Band 2: crop_pct)
     - igbp_mode aligned via nearest-neighbor; crop_pct via bilinear interpolation.
     - Generates natural vegetation pft_group (1=Forest 1-5, 2=Shrubland 6-7,
       3=Savanna 8-9, 4=Grassland 10, 0=Other) and cropland_mask (crop_pct > 20).
  4. GOSIF GPP (0.05 deg monthly .tif.gz):
     data/raw/gosif/
     - Masks raw < 0 and >= 65534 to NaN BEFORE coarsening, applies scale_factor=0.01,
       5x5 area-preserving block nanmean to exact 0.25 deg grid.
  5. SPEIbase (0.5 deg monthly NetCDF):
     data/raw/spei/spei03.nc
     - Bilinearly interpolated (with periodic lon padding) to 0.25 deg reference grid.
  6. Global Dryland & Vegetated Masks:
     - aridity_index = mean_annual_tp / mean_annual_pet
     - mean_annual_gpp (calendar-month climatology sum, g C m-2 yr-1)
     - dryland_mask (AI < 0.65)
     - dryland_veg_mask (AI < 0.65 & mean_annual_gpp >= 150)

Engineering Guardrails (PROJECT_SPEC.md):
  - All temporary caches and NetCDF4 staging live in WSL native /tmp/smm_nc_cache/.
  - Streams all 3D variables in 12-month chunks directly to staged NetCDF4 (float32,
    zlib=True, complevel=4) to keep peak RSS strictly < 6 GB, then atomically moves
    to data/processed/global_phase2_aligned_0p25.nc.
"""

from __future__ import annotations

import argparse
import gc
import logging
import os
import re
import resource
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import dask
import netCDF4 as nc4
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window, from_bounds
import xarray as xr

# ---------------------------------------------------------------------------
# Project Paths & Constants
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
LOG_DIR = PROJECT_ROOT / "outputs" / "logs"

CACHE_ROOT = Path("/tmp/smm_nc_cache")
DASK_TMP_DIR = CACHE_ROOT / "dask_spill"
GOSIF_CACHE_DIR = CACHE_ROOT / "gosif_global_yearly_0p25"

START_YEAR = 2000
END_YEAR = 2024

AI_DRYLAND_THRESH = 0.65
MIN_ANNUAL_GPP = 150.0
CROPLAND_PCT_THRESH = 20.0

ERA5_GEE_SPECS: List[Tuple[str, str, str]] = [
    ("swvl1", "Volumetric soil water layer 1 (0-7 cm, ERA5-Land GEE)", "m3 m-3"),
    ("swvl_root", "Root-zone volumetric soil water (depth-weighted 7-100 cm, ERA5-Land GEE)", "m3 m-3"),
    ("swvl4", "Volumetric soil water layer 4 (100-289 cm, ERA5-Land GEE)", "m3 m-3"),
    ("et", "Total evapotranspiration (positive upward, pre-converted in GEE)", "mm month-1"),
    ("pet", "Potential evapotranspiration (positive upward, pre-converted in GEE)", "mm month-1"),
    ("tp", "Total precipitation (pre-converted in GEE)", "mm month-1"),
    ("t2m", "2m air temperature (ERA5-Land GEE)", "K"),
    ("d2m", "2m dewpoint temperature (ERA5-Land GEE)", "K"),
]

GLEAM_SPECS: List[Tuple[str, str, str, str]] = [
    ("E", "gleam_e", "GLEAM v4.3a total evaporation", "mm month-1"),
    ("Et", "gleam_et", "GLEAM v4.3a vegetation transpiration", "mm month-1"),
    ("SMrz", "gleam_smrz", "GLEAM v4.3a root-zone soil moisture", "m3 m-3"),
]

CHUNK_TIME = 12
CHUNK_LAT = 270
CHUNK_LON = 360


# ---------------------------------------------------------------------------
# Runtime, Logging & Memory Monitoring
# ---------------------------------------------------------------------------
def configure_runtime_cache() -> None:
    """Configure WSL native temp cache and Dask spill directory under /tmp/smm_nc_cache."""
    for d in (CACHE_ROOT, DASK_TMP_DIR, GOSIF_CACHE_DIR):
        d.mkdir(parents=True, exist_ok=True)
    dask.config.set({"temporary-directory": str(DASK_TMP_DIR)})


def setup_logger(log_path: Path) -> logging.Logger:
    """Create logger writing to stdout and outputs/logs/."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("fetch_global_phase2")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(log_path, mode="w", encoding="utf-8")):
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


def get_memory_mb() -> Tuple[float, float]:
    """Return (current_rss_mb, peak_rss_mb) on Linux/WSL."""
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    curr_mb = peak_mb
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    curr_mb = float(line.split()[1]) / 1024.0
                    break
    except OSError:
        pass
    return curr_mb, peak_mb


def log_memory(logger: logging.Logger, stage: str) -> None:
    curr_mb, peak_mb = get_memory_mb()
    logger.info(
        "[MEM] %-40s | Current RSS: %7.1f MB | Peak RSS: %7.1f MB (%.2f GB)",
        stage, curr_mb, peak_mb, peak_mb / 1024.0,
    )


def build_target_time(start_year: int, end_year: int) -> pd.DatetimeIndex:
    return pd.date_range(f"{start_year}-01-01", f"{end_year}-12-01", freq="MS")


def read_reference_grid(era5_dir: Path, logger: logging.Logger) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Read exact 0.25 deg reference grid from ERA5-Land GEE GeoTIFF and return
    strictly ascending (target_lat, target_lon, n_bands).
    """
    ref_tif = era5_dir / "era5land_swvl1_2000_2024_0p25.tif"
    if not ref_tif.exists():
        raise FileNotFoundError(f"Reference ERA5-Land GeoTIFF not found: {ref_tif}")

    with rasterio.open(ref_tif) as src:
        t = src.transform
        lons = np.round(t.c + (np.arange(src.width, dtype=np.float64) + 0.5) * t.a, 4)
        lats_raw = np.round(t.f + (np.arange(src.height, dtype=np.float64) + 0.5) * t.e, 4)
        n_bands = src.count

    if lats_raw[0] > lats_raw[-1]:
        lats = lats_raw[::-1].copy()
    else:
        lats = lats_raw.copy()

    if not (np.all(np.diff(lats) > 0) and np.all(np.diff(lons) > 0)):
        raise ValueError("Reference grid coordinates are not strictly ascending after flip.")

    logger.info(
        "Reference grid from %s | shape=(%d, %d) | bands=%d | lat=[%.3f .. %.3f] | lon=[%.3f .. %.3f]",
        ref_tif.name, len(lats), len(lons), n_bands, lats[0], lats[-1], lons[0], lons[-1],
    )
    return lats.astype(np.float64), lons.astype(np.float64), n_bands


def init_staged_netcdf(
    staged_path: Path,
    target_time: pd.DatetimeIndex,
    target_lat: np.ndarray,
    target_lon: np.ndarray,
) -> nc4.Dataset:
    """Create compressed NetCDF4 dataset in /tmp/smm_nc_cache/ with CF-compliant coordinates."""
    if staged_path.exists():
        staged_path.unlink()
    ds = nc4.Dataset(staged_path, mode="w", format="NETCDF4")

    ds.createDimension("time", len(target_time))
    ds.createDimension("lat", len(target_lat))
    ds.createDimension("lon", len(target_lon))

    v_time = ds.createVariable("time", "f8", ("time",))
    v_time.units = "days since 2000-01-01 00:00:00"
    v_time.calendar = "standard"
    v_time.standard_name = "time"
    v_time[:] = nc4.date2num(target_time.to_pydatetime(), units=v_time.units, calendar=v_time.calendar)

    v_lat = ds.createVariable("lat", "f4", ("lat",))
    v_lat.units = "degrees_north"
    v_lat.standard_name = "latitude"
    v_lat[:] = target_lat.astype(np.float32)

    v_lon = ds.createVariable("lon", "f4", ("lon",))
    v_lon.units = "degrees_east"
    v_lon.standard_name = "longitude"
    v_lon[:] = target_lon.astype(np.float32)

    return ds


def create_nc_var(
    ds: nc4.Dataset,
    name: str,
    dims: Tuple[str, ...],
    attrs: Dict[str, object],
) -> nc4.Variable:
    """Create a compressed float32 NetCDF4 variable with NaN fill value."""
    if len(dims) == 3:
        chunksizes = (
            min(CHUNK_TIME, ds.dimensions[dims[0]].size),
            min(CHUNK_LAT, ds.dimensions[dims[1]].size),
            min(CHUNK_LON, ds.dimensions[dims[2]].size),
        )
    else:
        chunksizes = (
            min(CHUNK_LAT, ds.dimensions[dims[0]].size),
            min(CHUNK_LON, ds.dimensions[dims[1]].size),
        )
    var = ds.createVariable(
        name,
        "f4",
        dims,
        zlib=True,
        complevel=4,
        chunksizes=chunksizes,
        fill_value=np.float32(np.nan),
    )
    for k, v in attrs.items():
        setattr(var, k, v)
    return var


# ---------------------------------------------------------------------------
# 1. ERA5-Land (GEE) Streaming Ingestion
# ---------------------------------------------------------------------------
def ingest_era5_gee(
    nc_ds: nc4.Dataset,
    era5_dir: Path,
    target_time: pd.DatetimeIndex,
    target_lat: np.ndarray,
    target_lon: np.ndarray,
    start_year: int,
    end_year: int,
    logger: logging.Logger,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Stream 8 ERA5-Land GEE GeoTIFFs (12 bands at a time) directly into staged NetCDF4.
    Flips latitude to strictly ascending (-59.875..74.875). Does NOT modify sign or
    multiply by days_in_month (already converted in GEE).
    Returns (mean_annual_tp, mean_annual_pet) in mm yr-1.
    """
    n_time = len(target_time)
    n_lat = len(target_lat)
    n_lon = len(target_lon)
    base_offset = (start_year - 2000) * 12

    tp_clim_sum = np.zeros((12, n_lat, n_lon), dtype=np.float64)
    tp_clim_cnt = np.zeros((12, n_lat, n_lon), dtype=np.int32)
    pet_clim_sum = np.zeros((12, n_lat, n_lon), dtype=np.float64)
    pet_clim_cnt = np.zeros((12, n_lat, n_lon), dtype=np.int32)

    for vname, long_name, units in ERA5_GEE_SPECS:
        tif_path = era5_dir / f"era5land_{vname}_2000_2024_0p25.tif"
        if not tif_path.exists():
            raise FileNotFoundError(f"ERA5-Land GEE GeoTIFF missing: {tif_path}")

        nc_var = create_nc_var(
            nc_ds,
            vname,
            ("time", "lat", "lon"),
            {
                "long_name": long_name,
                "units": units,
                "source": f"ERA5-Land GEE ({tif_path.name})",
                "note": "Values used as exported from GEE (no sign flip or days_in_month rescaling).",
            },
        )

        with rasterio.open(tif_path) as src:
            if src.height != n_lat or src.width != n_lon:
                raise ValueError(f"{tif_path.name} grid ({src.height},{src.width}) != reference ({n_lat},{n_lon})")
            flip_lat = src.transform.e < 0
            nodata = src.nodata

            for yr_idx, yr in enumerate(range(start_year, end_year + 1)):
                t0 = yr_idx * 12
                t1 = min(t0 + 12, n_time)
                n_mo = t1 - t0
                band_indices = list(range(base_offset + t0 + 1, base_offset + t1 + 1))
                arr = src.read(band_indices).astype(np.float32)
                if nodata is not None and not np.isnan(nodata):
                    arr[arr == np.float32(nodata)] = np.nan
                if flip_lat:
                    arr = arr[:, ::-1, :]

                nc_var[t0:t1, :, :] = arr

                if vname == "tp":
                    for m in range(n_mo):
                        sl = arr[m]
                        valid = np.isfinite(sl)
                        tp_clim_sum[m] += np.where(valid, sl, 0.0)
                        tp_clim_cnt[m] += valid.astype(np.int32)
                elif vname == "pet":
                    for m in range(n_mo):
                        sl = arr[m]
                        valid = np.isfinite(sl)
                        pet_clim_sum[m] += np.where(valid, sl, 0.0)
                        pet_clim_cnt[m] += valid.astype(np.int32)

                del arr

        logger.info("Ingested ERA5-Land GEE variable %-10s (%d months) from %s", vname, n_time, tif_path.name)
        gc.collect()

    with np.errstate(invalid="ignore", divide="ignore"):
        tp_clim = np.where(tp_clim_cnt > 0, tp_clim_sum / tp_clim_cnt, np.nan)
        pet_clim = np.where(pet_clim_cnt > 0, pet_clim_sum / pet_clim_cnt, np.nan)
        mean_annual_tp = (np.nanmean(tp_clim, axis=0) * 12.0).astype(np.float32)
        mean_annual_pet = (np.nanmean(pet_clim, axis=0) * 12.0).astype(np.float32)

    del tp_clim_sum, tp_clim_cnt, pet_clim_sum, pet_clim_cnt, tp_clim, pet_clim
    gc.collect()
    log_memory(logger, "After ERA5-Land GEE ingestion")
    return mean_annual_tp, mean_annual_pet


# ---------------------------------------------------------------------------
# 2. GLEAM v4.3a Streaming Alignment (2000..2024 -> 0.25 deg)
# ---------------------------------------------------------------------------
def ingest_gleam_v43a(
    nc_ds: nc4.Dataset,
    gleam_dir: Path,
    target_time: pd.DatetimeIndex,
    target_lat: np.ndarray,
    target_lon: np.ndarray,
    start_year: int,
    end_year: int,
    logger: logging.Logger,
) -> Dict[str, Tuple[Optional[str], Optional[str], int]]:
    """
    Read GLEAM v4.3a yearly files for 2000..2024 only, normalize month-end timestamps
    to YYYY-MM-01, bilinearly resample from 0.1 deg to exact 0.25 deg reference grid,
    and write directly to staged NetCDF4.
    Returns dict mapping dst_var -> (first_valid_month, last_valid_month, n_valid_months).
    """
    time_to_idx = {ts: i for i, ts in enumerate(target_time)}
    lat_min, lat_max = float(target_lat[0]) - 0.5, float(target_lat[-1]) + 0.5
    valid_spans: Dict[str, Tuple[Optional[str], Optional[str], int]] = {}

    for src_sub, dst_var, long_name, units in GLEAM_SPECS:
        sub_dir = gleam_dir / src_sub
        if not sub_dir.exists():
            raise FileNotFoundError(f"GLEAM v4.3a subdirectory missing: {sub_dir}")

        nc_var = create_nc_var(
            nc_ds,
            dst_var,
            ("time", "lat", "lon"),
            {
                "long_name": long_name,
                "units": units,
                "source": f"GLEAM v4.3a ({src_sub}, 2000-{end_year})",
                "resampling": "bilinear 0.1 deg -> 0.25 deg reference grid",
                "timestamp_normalization": "month-end -> YYYY-MM-01",
            },
        )

        valid_months: List[pd.Timestamp] = []
        for yr in range(start_year, end_year + 1):
            matches = sorted(sub_dir.glob(f"*_{yr}_*.nc"))
            if not matches:
                logger.warning("GLEAM %s missing file for year %d; leaving NaN.", src_sub, yr)
                continue
            fpath = matches[0]

            with xr.open_dataset(fpath, engine="netcdf4") as ds_yr:
                v_in = src_sub if src_sub in ds_yr.data_vars else list(ds_yr.data_vars)[0]
                da = ds_yr[v_in]
                if "lat" in da.dims and float(da["lat"][0]) > float(da["lat"][-1]):
                    da = da.sortby("lat")
                if "lon" in da.dims and float(da["lon"][0]) > float(da["lon"][-1]):
                    da = da.sortby("lon")

                da = da.sel(lat=slice(lat_min, lat_max))
                t_raw = pd.to_datetime(da["time"].values)
                t_ms = pd.to_datetime(t_raw.strftime("%Y-%m-01"))
                da = da.assign_coords(time=t_ms)

                da_interp = da.interp(lat=target_lat, lon=target_lon, method="linear").astype(np.float32)
                arr = da_interp.values  # shape (n_mo, 540, 1440)

                for i_mo, ts in enumerate(t_ms):
                    t_idx = time_to_idx.get(ts)
                    if t_idx is None:
                        continue
                    sl = arr[i_mo]
                    nc_var[t_idx, :, :] = sl
                    if np.isfinite(sl).any():
                        valid_months.append(ts)

                del da, da_interp, arr

        if valid_months:
            valid_months.sort()
            first_m = valid_months[0].strftime("%Y-%m-%d")
            last_m = valid_months[-1].strftime("%Y-%m-%d")
            valid_spans[dst_var] = (first_m, last_m, len(valid_months))
            setattr(nc_var, "valid_time_range", f"{first_m}..{last_m}")
            setattr(nc_var, "valid_months_count", int(len(valid_months)))
        else:
            valid_spans[dst_var] = (None, None, 0)

        logger.info(
            "Ingested GLEAM v4.3a %-10s (from %s) | valid_months=%d | span=%s..%s",
            dst_var, src_sub, valid_spans[dst_var][2], valid_spans[dst_var][0], valid_spans[dst_var][1],
        )
        gc.collect()

    log_memory(logger, "After GLEAM v4.3a alignment")
    return valid_spans


# ---------------------------------------------------------------------------
# 3. MODIS MCD12C1 PFT & Cropland Alignment
# ---------------------------------------------------------------------------
def ingest_modis_mcd12c1(
    nc_ds: nc4.Dataset,
    modis_tif: Path,
    target_lat: np.ndarray,
    target_lon: np.ndarray,
    logger: logging.Logger,
) -> Dict[str, np.ndarray]:
    """
    Align MODIS MCD12C1 (Band 1: igbp_mode via nearest-neighbor, Band 2: crop_pct via bilinear)
    to reference 0.25 deg grid, and derive natural vegetation pft_group and cropland_mask.
    """
    if not modis_tif.exists():
        raise FileNotFoundError(f"MODIS MCD12C1 GeoTIFF not found: {modis_tif}")

    with rasterio.open(modis_tif) as src:
        t = src.transform
        lons = np.round(t.c + (np.arange(src.width, dtype=np.float64) + 0.5) * t.a, 6)
        lats = np.round(t.f + (np.arange(src.height, dtype=np.float64) + 0.5) * t.e, 6)
        b1 = src.read(1).astype(np.float32)
        b2 = src.read(2).astype(np.float32)
        nodata = src.nodata

    if nodata is not None and not np.isnan(nodata):
        b1[b1 == np.float32(nodata)] = np.nan
        b2[b2 == np.float32(nodata)] = np.nan

    if lats[0] > lats[-1]:
        lats = lats[::-1].copy()
        b1 = b1[::-1, :]
        b2 = b2[::-1, :]

    da_igbp = xr.DataArray(b1, dims=("lat", "lon"), coords={"lat": lats, "lon": lons})
    da_crop = xr.DataArray(b2, dims=("lat", "lon"), coords={"lat": lats, "lon": lons})

    igbp_aligned = (
        da_igbp.interp(lat=target_lat, lon=target_lon, method="nearest", kwargs={"fill_value": "extrapolate"})
        .values.astype(np.float32)
    )
    crop_aligned = (
        da_crop.interp(lat=target_lat, lon=target_lon, method="linear", kwargs={"fill_value": "extrapolate"})
        .values.astype(np.float32)
    )
    crop_aligned = np.clip(crop_aligned, 0.0, 100.0)

    # Natural vegetation PFT grouping:
    #   1 = Forest (IGBP 1-5)
    #   2 = Shrubland (IGBP 6-7)
    #   3 = Savanna (IGBP 8-9)
    #   4 = Grassland (IGBP 10)
    #   0 = Other / Non-natural (IGBP 0, 11-16)
    pft_group = np.full_like(igbp_aligned, np.nan, dtype=np.float32)
    valid_igbp = np.isfinite(igbp_aligned)
    igbp_int = np.where(valid_igbp, np.rint(igbp_aligned), -1).astype(np.int32)
    pft_group[valid_igbp] = 0.0
    pft_group[(igbp_int >= 1) & (igbp_int <= 5)] = 1.0
    pft_group[(igbp_int >= 6) & (igbp_int <= 7)] = 2.0
    pft_group[(igbp_int >= 8) & (igbp_int <= 9)] = 3.0
    pft_group[igbp_int == 10] = 4.0

    cropland_mask = np.where(np.isfinite(crop_aligned), (crop_aligned > CROPLAND_PCT_THRESH).astype(np.float32), np.nan).astype(np.float32)

    create_nc_var(
        nc_ds,
        "igbp_mode",
        ("lat", "lon"),
        {
            "long_name": "MODIS MCD12C1 majority IGBP land cover class (0-16)",
            "units": "class_id (0-16)",
            "resampling": "nearest-neighbor",
            "source": modis_tif.name,
        },
    )[:, :] = igbp_aligned

    create_nc_var(
        nc_ds,
        "crop_pct",
        ("lat", "lon"),
        {
            "long_name": "MODIS MCD12C1 cropland fractional cover",
            "units": "%",
            "resampling": "bilinear",
            "source": modis_tif.name,
        },
    )[:, :] = crop_aligned

    create_nc_var(
        nc_ds,
        "pft_group",
        ("lat", "lon"),
        {
            "long_name": "Natural vegetation PFT group derived from MODIS IGBP",
            "units": "group_id (0-4)",
            "flag_values": "0, 1, 2, 3, 4",
            "flag_meanings": "0=other_non_natural 1=forest(IGBP_1-5) 2=shrubland(IGBP_6-7) 3=savanna(IGBP_8-9) 4=grassland(IGBP_10)",
            "source": modis_tif.name,
        },
    )[:, :] = pft_group

    create_nc_var(
        nc_ds,
        "cropland_mask",
        ("lat", "lon"),
        {
            "long_name": f"MODIS cropland mask (crop_pct > {CROPLAND_PCT_THRESH:g}%)",
            "units": "1 (0/1)",
            "threshold_pct": float(CROPLAND_PCT_THRESH),
            "source": modis_tif.name,
        },
    )[:, :] = cropland_mask

    logger.info(
        "Ingested MODIS MCD12C1 | Forest=%d | Shrubland=%d | Savanna=%d | Grassland=%d | Cropland(>20%%)=%d",
        int((pft_group == 1).sum()),
        int((pft_group == 2).sum()),
        int((pft_group == 3).sum()),
        int((pft_group == 4).sum()),
        int((cropland_mask > 0.5).sum()),
    )
    log_memory(logger, "After MODIS MCD12C1 alignment")
    return {"pft_group": pft_group, "cropland_mask": cropland_mask}


# ---------------------------------------------------------------------------
# 4. GOSIF GPP 5x5 Block Aggregation (0.05 deg -> 0.25 deg)
# ---------------------------------------------------------------------------
def ingest_gosif_gpp(
    nc_ds: nc4.Dataset,
    gosif_dir: Path,
    target_time: pd.DatetimeIndex,
    target_lat: np.ndarray,
    target_lon: np.ndarray,
    start_year: int,
    end_year: int,
    logger: logging.Logger,
    scale_factor: float = 0.01,
    fill_threshold: float = 65534.0,
) -> np.ndarray:
    """
    Coarsen local GOSIF GPP (0.05 deg .tif.gz via /vsigzip/) by exact 5x5 block nanmean
    onto the 0.25 deg reference grid (masking < 0 and >= 65534 BEFORE coarsening),
    cache yearly files in /tmp/smm_nc_cache/gosif_global_yearly_0p25/, stream into staged
    NetCDF4, and return mean_annual_gpp (g C m-2 yr-1).
    """
    if not gosif_dir.exists():
        raise FileNotFoundError(f"GOSIF directory not found: {gosif_dir}")

    tif_files = sorted(gosif_dir.glob("*.tif.gz")) + sorted(gosif_dir.glob("*.tif"))
    date_pat = re.compile(r"(20\d{2})[._-]?M?(\d{2})")
    by_year: Dict[int, List[Tuple[int, Path]]] = {}
    for tf in tif_files:
        m = date_pat.search(tf.name)
        if not m:
            continue
        yr, mo = int(m.group(1)), int(m.group(2))
        if start_year <= yr <= end_year and 1 <= mo <= 12:
            by_year.setdefault(yr, []).append((mo, tf))

    n_lat, n_lon = len(target_lat), len(target_lon)
    time_to_idx = {ts: i for i, ts in enumerate(target_time)}

    gpp_clim_sum = np.zeros((12, n_lat, n_lon), dtype=np.float64)
    gpp_clim_cnt = np.zeros((12, n_lat, n_lon), dtype=np.int32)

    nc_var = create_nc_var(
        nc_ds,
        "gpp",
        ("time", "lat", "lon"),
        {
            "long_name": "GOSIF Gross Primary Productivity (5x5 block-aggregated 0.05 -> 0.25 deg)",
            "units": "g C m-2 month-1",
            "scale_factor_applied": float(scale_factor),
            "fill_mask_rule": f"NaN where raw < 0 or raw >= {fill_threshold}",
            "source": str(gosif_dir.name),
        },
    )

    lat_south = float(target_lat[0]) - 0.125
    lat_north = float(target_lat[-1]) + 0.125
    lon_west = float(target_lon[0]) - 0.125
    lon_east = float(target_lon[-1]) + 0.125

    total_months = 0
    for yr in range(start_year, end_year + 1):
        month_files = sorted(by_year.get(yr, []))
        if not month_files:
            logger.warning("No GOSIF files for year %d.", yr)
            continue

        yr_cache = GOSIF_CACHE_DIR / f"gosif_0p25_{yr}.npz"
        if yr_cache.exists():
            with np.load(yr_cache) as cached:
                cached_months = cached["months"]
                cached_data = cached["gpp"]
            if len(cached_months) == len(month_files) and cached_data.shape[1:] == (n_lat, n_lon):
                for i_mo, mo in enumerate(cached_months):
                    ts = pd.Timestamp(year=yr, month=int(mo), day=1)
                    t_idx = time_to_idx[ts]
                    sl = cached_data[i_mo].astype(np.float32)
                    nc_var[t_idx, :, :] = sl
                    valid = np.isfinite(sl)
                    gpp_clim_sum[int(mo) - 1] += np.where(valid, sl, 0.0)
                    gpp_clim_cnt[int(mo) - 1] += valid.astype(np.int32)
                    total_months += 1
                logger.info("[RESUME] GOSIF year %d loaded from cache (%d months)", yr, len(cached_months))
                continue

        yr_months: List[int] = []
        yr_stack: List[np.ndarray] = []

        for mo, tf in month_files:
            uri = f"/vsigzip/{tf}" if tf.name.endswith(".gz") else str(tf)
            with rasterio.open(uri) as src:
                win = from_bounds(lon_west, lat_south, lon_east, lat_north, src.transform)
                row_off = int(round(win.row_off))
                col_off = int(round(win.col_off))
                h5 = (int(round(win.height)) // 5) * 5
                w5 = (int(round(win.width)) // 5) * 5
                win = Window(col_off, row_off, w5, h5)
                raw = src.read(1, window=win).astype(np.float32)
                wt = src.window_transform(win)

            raw[(raw < 0.0) | (raw >= fill_threshold)] = np.nan
            if scale_factor != 1.0:
                raw *= np.float32(scale_factor)

            blk = raw.reshape(h5 // 5, 5, w5 // 5, 5)
            with np.errstate(invalid="ignore"):
                coarse = np.nanmean(blk, axis=(1, 3)).astype(np.float32)

            lons_c = np.round(wt.c + (np.arange(w5 // 5) * 5 + 2.5) * wt.a, 4)
            lats_c = np.round(wt.f + (np.arange(h5 // 5) * 5 + 2.5) * wt.e, 4)

            if lats_c[0] > lats_c[-1]:
                lats_c = lats_c[::-1]
                coarse = coarse[::-1, :]

            if not (
                coarse.shape == (n_lat, n_lon)
                and np.allclose(lats_c, target_lat, atol=1e-3)
                and np.allclose(lons_c, target_lon, atol=1e-3)
            ):
                da_tmp = xr.DataArray(coarse, dims=("lat", "lon"), coords={"lat": lats_c, "lon": lons_c})
                coarse = (
                    da_tmp.interp(lat=target_lat, lon=target_lon, method="linear", kwargs={"fill_value": "extrapolate"})
                    .values.astype(np.float32)
                )
                coarse[coarse < 0.0] = np.nan

            ts = pd.Timestamp(year=yr, month=mo, day=1)
            t_idx = time_to_idx[ts]
            nc_var[t_idx, :, :] = coarse

            valid = np.isfinite(coarse)
            gpp_clim_sum[mo - 1] += np.where(valid, coarse, 0.0)
            gpp_clim_cnt[mo - 1] += valid.astype(np.int32)

            yr_months.append(mo)
            yr_stack.append(coarse)
            total_months += 1
            del raw, blk

        tmp_npz = yr_cache.with_suffix(".tmp.npz")
        np.savez_compressed(tmp_npz, months=np.array(yr_months, dtype=np.int32), gpp=np.stack(yr_stack, axis=0))
        tmp_npz.replace(yr_cache)
        logger.info("Ingested & cached GOSIF year %d (%d months)", yr, len(yr_months))
        del yr_stack
        gc.collect()

    with np.errstate(invalid="ignore", divide="ignore"):
        gpp_clim = np.where(gpp_clim_cnt > 0, gpp_clim_sum / gpp_clim_cnt, np.nan)
        mean_annual_gpp = (np.nanmean(gpp_clim, axis=0) * 12.0).astype(np.float32)

    del gpp_clim_sum, gpp_clim_cnt, gpp_clim
    gc.collect()
    logger.info("GOSIF GPP complete: %d valid monthly layers written.", total_months)
    log_memory(logger, "After GOSIF GPP 5x5 aggregation")
    return mean_annual_gpp


# ---------------------------------------------------------------------------
# 5. SPEIbase (SPEI-3) Bilinear Alignment (0.5 deg -> 0.25 deg)
# ---------------------------------------------------------------------------
def ingest_speibase(
    nc_ds: nc4.Dataset,
    spei_path: Path,
    target_time: pd.DatetimeIndex,
    target_lat: np.ndarray,
    target_lon: np.ndarray,
    start_year: int,
    end_year: int,
    logger: logging.Logger,
) -> None:
    """
    Bilinearly interpolate SPEIbase (0.5 deg) onto exact 0.25 deg reference grid in
    12-month chunks with periodic longitude padding at +/-180 deg.
    """
    if not spei_path.exists():
        raise FileNotFoundError(f"SPEIbase file not found: {spei_path}")

    time_to_idx = {ts: i for i, ts in enumerate(target_time)}
    lat_min, lat_max = float(target_lat[0]) - 1.0, float(target_lat[-1]) + 1.0

    nc_var = create_nc_var(
        nc_ds,
        "spei3",
        ("time", "lat", "lon"),
        {
            "long_name": "Standardized Precipitation-Evapotranspiration Index (3-month scale)",
            "units": "1 (z-score)",
            "resampling": "bilinear 0.5 deg -> 0.25 deg (periodic lon wrap)",
            "source": spei_path.name,
        },
    )

    with xr.open_dataset(spei_path, engine="netcdf4") as ds:
        vname = "spei" if "spei" in ds.data_vars else next(v for v in ds.data_vars if v.lower() != "crs")
        da = ds[vname]
        if float(da["lat"][0]) > float(da["lat"][-1]):
            da = da.sortby("lat")
        if float(da["lon"][0]) > float(da["lon"][-1]):
            da = da.sortby("lon")

        t_raw = pd.to_datetime(da["time"].values)
        t_ms = pd.to_datetime(t_raw.strftime("%Y-%m-01"))
        da = da.assign_coords(time=t_ms)
        da = da.sel(time=slice(target_time[0], target_time[-1]), lat=slice(lat_min, lat_max))

        n_written = 0
        for yr in range(start_year, end_year + 1):
            da_yr = da.sel(time=slice(f"{yr}-01-01", f"{yr}-12-01"))
            if da_yr.sizes["time"] == 0:
                continue

            # Periodic longitude padding so -179.875 and +179.875 interpolate cleanly across antimeridian
            west_pad = da_yr.isel(lon=-1).assign_coords(lon=float(da_yr["lon"].values[-1]) - 360.0)
            east_pad = da_yr.isel(lon=0).assign_coords(lon=float(da_yr["lon"].values[0]) + 360.0)
            da_pad = xr.concat([west_pad, da_yr, east_pad], dim="lon")

            da_interp = da_pad.interp(lat=target_lat, lon=target_lon, method="linear").astype(np.float32)
            arr = da_interp.values
            for i_mo, ts in enumerate(pd.to_datetime(da_interp["time"].values)):
                t_idx = time_to_idx.get(ts)
                if t_idx is not None:
                    nc_var[t_idx, :, :] = arr[i_mo]
                    n_written += 1

            del da_yr, west_pad, east_pad, da_pad, da_interp, arr

    logger.info("Ingested SPEIbase (spei3): %d monthly layers written.", n_written)
    gc.collect()
    log_memory(logger, "After SPEIbase alignment")


# ---------------------------------------------------------------------------
# 6. Global Dryland & Vegetated Masks
# ---------------------------------------------------------------------------
def write_dryland_masks(
    nc_ds: nc4.Dataset,
    mean_annual_tp: np.ndarray,
    mean_annual_pet: np.ndarray,
    mean_annual_gpp: np.ndarray,
    modis_arrays: Dict[str, np.ndarray],
    logger: logging.Logger,
) -> Dict[str, int]:
    """Compute and write aridity_index, mean_annual_gpp, dryland_mask, and dryland_veg_mask."""
    with np.errstate(invalid="ignore", divide="ignore"):
        aridity_index = np.where(
            np.isfinite(mean_annual_tp) & np.isfinite(mean_annual_pet) & (mean_annual_pet > 1.0),
            mean_annual_tp / mean_annual_pet,
            np.nan,
        ).astype(np.float32)

    dryland_mask = (np.isfinite(aridity_index) & (aridity_index < AI_DRYLAND_THRESH)).astype(np.float32)
    dryland_veg_mask = (
        (dryland_mask > 0.5) & np.isfinite(mean_annual_gpp) & (mean_annual_gpp >= MIN_ANNUAL_GPP)
    ).astype(np.float32)

    create_nc_var(
        nc_ds,
        "mean_annual_tp",
        ("lat", "lon"),
        {"long_name": "Multi-year mean annual total precipitation (2000-2024)", "units": "mm yr-1"},
    )[:, :] = mean_annual_tp

    create_nc_var(
        nc_ds,
        "mean_annual_pet",
        ("lat", "lon"),
        {"long_name": "Multi-year mean annual potential evapotranspiration (2000-2024)", "units": "mm yr-1"},
    )[:, :] = mean_annual_pet

    create_nc_var(
        nc_ds,
        "aridity_index",
        ("lat", "lon"),
        {"long_name": "Aridity Index (mean_annual_tp / mean_annual_pet)", "units": "1"},
    )[:, :] = aridity_index

    create_nc_var(
        nc_ds,
        "mean_annual_gpp",
        ("lat", "lon"),
        {"long_name": "Multi-year mean annual GOSIF GPP (2000-2024 climatology sum)", "units": "g C m-2 yr-1"},
    )[:, :] = mean_annual_gpp

    create_nc_var(
        nc_ds,
        "dryland_mask",
        ("lat", "lon"),
        {"long_name": f"Global dryland mask (aridity_index < {AI_DRYLAND_THRESH})", "units": "1 (0/1)"},
    )[:, :] = dryland_mask

    create_nc_var(
        nc_ds,
        "dryland_veg_mask",
        ("lat", "lon"),
        {
            "long_name": f"Global dryland vegetated mask (AI < {AI_DRYLAND_THRESH} & mean_annual_gpp >= {MIN_ANNUAL_GPP})",
            "units": "1 (0/1)",
        },
    )[:, :] = dryland_veg_mask

    pft = modis_arrays["pft_group"]
    crop = modis_arrays["cropland_mask"]
    veg_bool = dryland_veg_mask > 0.5

    counts = {
        "total_grid": int(aridity_index.size),
        "valid_land": int(np.isfinite(aridity_index).sum()),
        "dryland": int((dryland_mask > 0.5).sum()),
        "dryland_veg": int(veg_bool.sum()),
        "dryland_veg_forest": int((veg_bool & (pft == 1)).sum()),
        "dryland_veg_shrub": int((veg_bool & (pft == 2)).sum()),
        "dryland_veg_savanna": int((veg_bool & (pft == 3)).sum()),
        "dryland_veg_grass": int((veg_bool & (pft == 4)).sum()),
        "dryland_veg_other_pft": int((veg_bool & (pft == 0)).sum()),
        "dryland_veg_cropland_gt20": int((veg_bool & (crop > 0.5)).sum()),
        "dryland_veg_natural_noncrop": int((veg_bool & (pft >= 1) & (crop <= 0.5)).sum()),
    }

    logger.info(
        "Global 0.25 deg Mask Counts | Land=%d | Drylands (AI<0.65)=%d (%.1f%% of land) | Dryland Vegetated (GPP>=150)=%d (%.1f%% of drylands)",
        counts["valid_land"],
        counts["dryland"],
        100.0 * counts["dryland"] / max(1, counts["valid_land"]),
        counts["dryland_veg"],
        100.0 * counts["dryland_veg"] / max(1, counts["dryland"]),
    )
    logger.info(
        "Dryland Vegetated PFT Breakdown | Forest=%d | Shrubland=%d | Savanna=%d | Grassland=%d | Other=%d | Cropland(>20%%)=%d | Natural(non-crop)=%d",
        counts["dryland_veg_forest"],
        counts["dryland_veg_shrub"],
        counts["dryland_veg_savanna"],
        counts["dryland_veg_grass"],
        counts["dryland_veg_other_pft"],
        counts["dryland_veg_cropland_gt20"],
        counts["dryland_veg_natural_noncrop"],
    )
    log_memory(logger, "After dryland & vegetation masks")
    return counts


# ---------------------------------------------------------------------------
# 7. Per-Variable Memory-Safe QC & Atomic Move
# ---------------------------------------------------------------------------
def run_qc_on_netcdf(nc_path: Path, logger: logging.Logger) -> Tuple[Optional[str], Optional[str], int]:
    """
    Run per-variable QC directly on disk (reading one variable at a time in float32
    to keep RSS well below 6 GB). Returns common valid time window across all 3D vars.
    """
    logger.info("=" * 112)
    logger.info("QC SUMMARY: Global Phase 2 Aligned Dataset (0.25 deg) | File: %s", nc_path)
    logger.info("-" * 112)

    common_valid_mask: Optional[np.ndarray] = None
    with nc4.Dataset(nc_path, mode="r") as ds:
        lat_v = np.asarray(ds.variables["lat"][:], dtype=np.float64)
        lon_v = np.asarray(ds.variables["lon"][:], dtype=np.float64)
        time_raw = nc4.num2date(
            ds.variables["time"][:],
            units=ds.variables["time"].units,
            calendar=getattr(ds.variables["time"], "calendar", "standard"),
        )
        time_v = pd.to_datetime([t.strftime("%Y-%m-%d") for t in time_raw])

        logger.info(
            "Coords | time: %s .. %s (n=%d) | lat: %.3f .. %.3f (n=%d, asc=%s) | lon: %.3f .. %.3f (n=%d, asc=%s)",
            time_v[0].strftime("%Y-%m-%d"), time_v[-1].strftime("%Y-%m-%d"), len(time_v),
            float(lat_v.min()), float(lat_v.max()), len(lat_v), bool(np.all(np.diff(lat_v) > 0)),
            float(lon_v.min()), float(lon_v.max()), len(lon_v), bool(np.all(np.diff(lon_v) > 0)),
        )

        coord_names = {"time", "lat", "lon"}
        for vname, var in ds.variables.items():
            if vname in coord_names:
                continue
            units = getattr(var, "units", "unknown")
            shape = var.shape
            arr = np.ma.filled(var[:], np.nan).astype(np.float32)

            if arr.ndim == 3:
                has_finite_t = np.isfinite(arr).any(axis=(1, 2))
                if common_valid_mask is None:
                    common_valid_mask = has_finite_t.copy()
                else:
                    common_valid_mask &= has_finite_t
                valid_idx = np.where(has_finite_t)[0]
                if valid_idx.size > 0:
                    span_str = f"{time_v[valid_idx[0]].strftime('%Y-%m')}..{time_v[valid_idx[-1]].strftime('%Y-%m')}({valid_idx.size})"
                else:
                    span_str = "NONE"
            else:
                span_str = "static(2D)"

            finite = arr[np.isfinite(arr)]
            nan_pct = 100.0 * (1.0 - finite.size / arr.size) if arr.size > 0 else 100.0
            if finite.size == 0:
                logger.warning("Var %-18s | shape=%-15s | units=%-14s | span=%-20s | ALL NaN", vname, str(shape), units, span_str)
            else:
                p01, p50, p99 = [float(x) for x in np.percentile(finite, [1, 50, 99])]
                logger.info(
                    "Var %-18s | shape=%-15s | units=%-14s | span=%-20s | min=%8.3f | p01=%8.3f | p50=%8.3f | p99=%8.3f | max=%8.3f | NaN=%5.1f%%",
                    vname, str(shape), units, span_str,
                    float(finite.min()), p01, p50, p99, float(finite.max()), nan_pct,
                )
            del arr, finite
            gc.collect()

        common_start, common_end, common_n = None, None, 0
        if common_valid_mask is not None and common_valid_mask.any():
            c_idx = np.where(common_valid_mask)[0]
            common_start = time_v[c_idx[0]].strftime("%Y-%m-%d")
            common_end = time_v[c_idx[-1]].strftime("%Y-%m-%d")
            common_n = int(c_idx.size)
            logger.info("Common Valid Time Window (all 3D variables): %s .. %s (%d months)", common_start, common_end, common_n)

    logger.info("=" * 112)
    log_memory(logger, "After per-variable QC summary")
    return common_start, common_end, common_n


def atomic_move_to_destination(staged_path: Path, out_path: Path, logger: logging.Logger) -> None:
    """Copy/move staged NetCDF4 from /tmp/smm_nc_cache/ to final project destination atomically."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = out_path.with_suffix(".nc.tmp")
    if tmp_dst.exists():
        tmp_dst.unlink()
    logger.info("Moving staged NetCDF4 %s -> %s ...", staged_path, out_path)
    shutil.move(str(staged_path), str(tmp_dst))
    os.replace(tmp_dst, out_path)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    logger.info("Consolidated global output ready: %s (%.2f MB / %.2f GB)", out_path, size_mb, size_mb / 1024.0)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 2 Global Drylands (0.25 deg): Align local ERA5-Land GEE, GLEAM v4.3a, MODIS MCD12C1, GOSIF GPP & SPEIbase."
    )
    parser.add_argument("--start-year", type=int, default=START_YEAR)
    parser.add_argument("--end-year", type=int, default=END_YEAR)
    parser.add_argument("--era5-gee-dir", type=Path, default=RAW_DIR / "era5_gee")
    parser.add_argument("--gleam-dir", type=Path, default=RAW_DIR / "gleam")
    parser.add_argument("--modis-path", type=Path, default=RAW_DIR / "modis" / "modis_mcd12c1_pft_0p25.tif")
    parser.add_argument("--gosif-dir", type=Path, default=RAW_DIR / "gosif")
    parser.add_argument("--gosif-scale", type=float, default=0.01)
    parser.add_argument("--spei-path", type=Path, default=RAW_DIR / "spei" / "spei03.nc")
    parser.add_argument("--out-file", type=Path, default=PROCESSED_DIR / "global_phase2_aligned_0p25.nc")
    parser.add_argument("--log-file", type=Path, default=LOG_DIR / "fetch_global_phase2_qc.log")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    configure_runtime_cache()
    logger = setup_logger(args.log_file)

    logger.info("Starting Phase 2 Global 0.25 deg Local Multi-Source Alignment (%d..%d)", args.start_year, args.end_year)
    log_memory(logger, "Startup")

    target_lat, target_lon, _ = read_reference_grid(args.era5_gee_dir, logger)
    target_time = build_target_time(args.start_year, args.end_year)

    staged_path = CACHE_ROOT / f"staged_{args.out_file.name}"
    nc_ds = init_staged_netcdf(staged_path, target_time, target_lat, target_lon)
    try:
        # 1. ERA5-Land (GEE) reference grid variables
        mean_annual_tp, mean_annual_pet = ingest_era5_gee(
            nc_ds, args.era5_gee_dir, target_time, target_lat, target_lon, args.start_year, args.end_year, logger
        )

        # 2. GLEAM v4.3a (E -> gleam_e, Et -> gleam_et, SMrz -> gleam_smrz)
        ingest_gleam_v43a(
            nc_ds, args.gleam_dir, target_time, target_lat, target_lon, args.start_year, args.end_year, logger
        )

        # 3. MODIS MCD12C1 PFT & Cropland mask
        modis_arrays = ingest_modis_mcd12c1(nc_ds, args.modis_path, target_lat, target_lon, logger)

        # 4. GOSIF GPP (5x5 block aggregation 0.05 -> 0.25 deg)
        mean_annual_gpp = ingest_gosif_gpp(
            nc_ds, args.gosif_dir, target_time, target_lat, target_lon, args.start_year, args.end_year, logger,
            scale_factor=args.gosif_scale,
        )

        # 5. SPEIbase (SPEI-3 bilinear interpolation 0.5 -> 0.25 deg)
        ingest_speibase(
            nc_ds, args.spei_path, target_time, target_lat, target_lon, args.start_year, args.end_year, logger
        )

        # 6. Global Dryland & Vegetated Masks
        write_dryland_masks(nc_ds, mean_annual_tp, mean_annual_pet, mean_annual_gpp, modis_arrays, logger)

        # Global metadata
        nc_ds.title = "Phase 2 Global Drylands Multi-Source Aligned Dataset (0.25 deg)"
        nc_ds.domain = f"lat [{float(target_lat[0]):.3f}, {float(target_lat[-1]):.3f}], lon [{float(target_lon[0]):.3f}, {float(target_lon[-1]):.3f}]"
        nc_ds.time_range = f"{args.start_year}-01-01..{args.end_year}-12-01"
        nc_ds.crs = "EPSG:4326 (WGS84)"
        nc_ds.sources = "ERA5-Land (GEE 0.25 deg), GLEAM v4.3a (0.1 deg), MODIS MCD12C1 (0.25 deg), GOSIF GPP (0.05 deg), SPEIbase v2.10 (0.5 deg)"
        nc_ds.created_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    finally:
        nc_ds.close()

    # 7. Run per-variable QC on staged fast-I/O file in /tmp/smm_nc_cache/, then atomically move to project destination
    run_qc_on_netcdf(staged_path, logger)
    atomic_move_to_destination(staged_path, args.out_file, logger)

    _, peak_mb = get_memory_mb()
    logger.info(
        "Pipeline completed cleanly. Peak RSS = %.1f MB (%.2f GB) | Safe (<6 GB): %s",
        peak_mb, peak_mb / 1024.0, peak_mb < 6144.0,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
