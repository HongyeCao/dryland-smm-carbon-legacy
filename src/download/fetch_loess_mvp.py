#!/usr/bin/env python3
"""
Phase 1 (Loess Plateau MVP) Data Acquisition & Spatial-Temporal Alignment Script.

Features:
  1. Resumable year-by-year ERA5-Land monthly means download via Copernicus CDS API
     (compatible with the new CDS API: auto-extracts .zip payloads, normalizes
     valid_time/time & latitude/longitude, sorts lat ascending 33.5 -> 41.5).
  2. Strict WSL 9P I/O guardrail: all Dask spill files and intermediate/yearly
     temporary files live under /tmp/smm_nc_cache; only consolidated compressed
     NetCDF4 files and QC logs are written to the project root directory.
  3. Unified 0.1 deg x 0.1 deg (WGS84, lon in [-180, 180], lat ascending)
     resampling & alignment interfaces for local GOSIF GPP and SPEIbase (SPEI-3).
  4. Mandatory QC summary logging (shape, coord ranges, min/p01/p50/p99/max, NaN%).
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import shutil
import sys
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import dask
import numpy as np
import pandas as pd
import xarray as xr

# ---------------------------------------------------------------------------
# Constants & Project Paths (Strict adherence to PROJECT_SPEC.md)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
LOG_DIR = PROJECT_ROOT / "outputs" / "logs"

CACHE_ROOT = Path("/tmp/smm_nc_cache")
DASK_TMP_DIR = CACHE_ROOT / "dask_spill"
ERA5_YEARLY_CACHE = CACHE_ROOT / "era5_yearly"
EXTRACT_TMP_DIR = CACHE_ROOT / "extract_tmp"

# Loess Plateau MVP bounding box & target 0.1 deg grid
LAT_MIN, LAT_MAX = 33.5, 41.5
LON_MIN, LON_MAX = 100.5, 114.5
GRID_RES = 0.1

START_YEAR = 2000
END_YEAR = 2024

# ERA5-Land CDS API dataset & variable mapping
CDS_DATASET = "reanalysis-era5-land-monthly-means"
ERA5_CDS_VARIABLES = [
    "volumetric_soil_water_layer_1",
    "volumetric_soil_water_layer_2",
    "volumetric_soil_water_layer_3",
    "volumetric_soil_water_layer_4",
    "total_evaporation",
    "total_precipitation",
    "2m_temperature",
    "2m_dewpoint_temperature",
]

# Expected short names in downloaded NetCDF files
ERA5_EXPECTED_VARS = ("swvl1", "swvl2", "swvl3", "swvl4", "e", "tp", "t2m", "d2m")

# NetCDF4 compression settings (PROJECT_SPEC.md Section 5)
NC_ENCODING_BASE = {"zlib": True, "complevel": 4, "dtype": "float32"}


def configure_runtime_cache() -> None:
    """Configure Dask and local WSL native cache directories under /tmp/smm_nc_cache."""
    for directory in (CACHE_ROOT, DASK_TMP_DIR, ERA5_YEARLY_CACHE, EXTRACT_TMP_DIR):
        directory.mkdir(parents=True, exist_ok=True)
    dask.config.set({"temporary-directory": str(DASK_TMP_DIR)})


def setup_logger(log_path: Path) -> logging.Logger:
    """Create a logger that writes both to stdout and to outputs/logs/."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("fetch_loess_mvp")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)

    logger.addHandler(sh)
    logger.addHandler(fh)
    return logger


def build_target_grid(
    lat_min: float = LAT_MIN,
    lat_max: float = LAT_MAX,
    lon_min: float = LON_MIN,
    lon_max: float = LON_MAX,
    res: float = GRID_RES,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build exact 0.1 deg WGS84 target coordinates (lat ascending, lon in [-180, 180])."""
    n_lat = int(round((lat_max - lat_min) / res)) + 1
    n_lon = int(round((lon_max - lon_min) / res)) + 1
    target_lat = np.round(np.linspace(lat_min, lat_max, n_lat), 4)
    target_lon = np.round(np.linspace(lon_min, lon_max, n_lon), 4)
    return target_lat, target_lon


def build_target_time(start_year: int = START_YEAR, end_year: int = END_YEAR) -> pd.DatetimeIndex:
    """Build monthly start-of-month timestamps from start_year-01-01 to end_year-12-01."""
    return pd.date_range(f"{start_year}-01-01", f"{end_year}-12-01", freq="MS")


def standardize_coords(ds: xr.Dataset) -> xr.Dataset:
    """
    Standardize coordinate/dimension names and ordering:
      - valid_time / date -> time (normalized to month-start YYYY-MM-01)
      - latitude / y -> lat (strictly ascending)
      - longitude / x -> lon (normalized to [-180, 180], strictly ascending)
      - Drop auxiliary CDS scalar coordinates (number, expver, step, surface, etc.)
    """
    rename_map: Dict[str, str] = {}
    for cand in ("valid_time", "date", "t"):
        if cand in ds.dims or cand in ds.coords:
            if "time" not in ds.dims and "time" not in ds.coords:
                rename_map[cand] = "time"
    for cand in ("latitude", "y"):
        if cand in ds.dims or cand in ds.coords:
            if "lat" not in ds.dims and "lat" not in ds.coords:
                rename_map[cand] = "lat"
    for cand in ("longitude", "x"):
        if cand in ds.dims or cand in ds.coords:
            if "lon" not in ds.dims and "lon" not in ds.coords:
                rename_map[cand] = "lon"

    if rename_map:
        ds = ds.rename(rename_map)

    # Drop auxiliary CDS dimensions/coordinates if present
    drop_coords = [c for c in ("number", "expver", "step", "surface", "spatial_ref") if c in ds.coords]
    if drop_coords:
        ds = ds.reset_coords(drop_coords, drop=True)

    # Handle expver dimension (ERA5 / ERA5T dual stream in some legacy/new responses)
    if "expver" in ds.dims:
        ds = ds.bfill("expver").isel(expver=0, drop=True)

    # Normalize longitude to [-180, 180]
    if "lon" in ds.coords:
        lon_vals = ((ds["lon"].values + 180.0) % 360.0) - 180.0
        ds = ds.assign_coords(lon=np.round(lon_vals, 6))
        ds = ds.sortby("lon")

    # Ensure latitude is strictly ascending
    if "lat" in ds.coords:
        ds = ds.sortby("lat")

    # Normalize monthly time coordinate to YYYY-MM-01
    if "time" in ds.coords:
        t_idx = pd.to_datetime(ds["time"].values)
        t_ms = pd.to_datetime(t_idx.strftime("%Y-%m-01"))
        ds = ds.assign_coords(time=t_ms)
        ds = ds.sortby("time")

    return ds


def _is_valid_netcdf(nc_path: Path, expected_months: Optional[int] = None) -> bool:
    """Check whether a cached NetCDF file exists, is non-empty, and opens cleanly."""
    if not nc_path.exists() or nc_path.stat().st_size < 1024:
        return False
    try:
        with xr.open_dataset(nc_path, engine="netcdf4") as ds:
            ds_std = standardize_coords(ds)
            if "time" not in ds_std.dims:
                return False
            if expected_months is not None and ds_std.sizes["time"] < expected_months:
                return False
        return True
    except Exception:
        return False


def _unpack_cds_payload(raw_path: Path, target_nc: Path, logger: logging.Logger) -> None:
    """
    Handle new CDS API response payload:
      - If raw_path is a .zip archive, extract contained .nc file(s) into /tmp/smm_nc_cache/extract_tmp,
        merge if multiple .nc files exist, standardize coordinates, and write target_nc.
      - If raw_path is already a NetCDF file, standardize and move/save to target_nc.
    """
    work_dir = EXTRACT_TMP_DIR / f"unpack_{target_nc.stem}"
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    try:
        if zipfile.is_zipfile(raw_path):
            logger.info("Detected ZIP archive from CDS API: %s -> extracting in %s", raw_path.name, work_dir)
            with zipfile.ZipFile(raw_path, "r") as zf:
                zf.extractall(work_dir)
            nc_files = sorted(work_dir.rglob("*.nc"))
            if not nc_files:
                raise RuntimeError(f"ZIP archive {raw_path} contained no .nc files.")

            datasets = []
            try:
                for ncf in nc_files:
                    d = xr.open_dataset(ncf, engine="netcdf4")
                    datasets.append(standardize_coords(d))
                merged = xr.merge(datasets, compat="override") if len(datasets) > 1 else datasets[0]
                encoding = {v: NC_ENCODING_BASE for v in merged.data_vars}
                tmp_out = target_nc.with_suffix(".tmp.nc")
                merged.to_netcdf(tmp_out, engine="netcdf4", encoding=encoding)
                tmp_out.replace(target_nc)
            finally:
                for d in datasets:
                    d.close()
        else:
            with xr.open_dataset(raw_path, engine="netcdf4") as ds:
                ds_std = standardize_coords(ds)
                encoding = {v: NC_ENCODING_BASE for v in ds_std.data_vars}
                tmp_out = target_nc.with_suffix(".tmp.nc")
                ds_std.to_netcdf(tmp_out, engine="netcdf4", encoding=encoding)
                tmp_out.replace(target_nc)
    finally:
        if work_dir.exists():
            shutil.rmtree(work_dir)
        if raw_path.exists():
            raw_path.unlink()


def download_era5_land_yearly(
    start_year: int,
    end_year: int,
    logger: logging.Logger,
    force: bool = False,
) -> List[Path]:
    """
    Download ERA5-Land monthly means year-by-year with resume support.
    All raw/yearly files are cached under /tmp/smm_nc_cache/era5_yearly/.
    """
    try:
        import cdsapi
    except ImportError as exc:
        raise ImportError("cdsapi is not installed in the active environment (smm_nc).") from exc

    cdsapirc = Path.home() / ".cdsapirc"
    if not cdsapirc.exists() and not os.environ.get("CDSAPI_KEY"):
        raise FileNotFoundError(
            "Copernicus CDS API credentials not found (~/.cdsapirc). "
            "Configure ~/.cdsapirc first or run with --skip-download."
        )

    client = cdsapi.Client()
    yearly_files: List[Path] = []
    # Pad bbox slightly by 0.2 deg to ensure clean boundary interpolation onto 0.1 deg target grid
    area = [LAT_MAX + 0.2, LON_MIN - 0.2, LAT_MIN - 0.2, LON_MAX + 0.2]

    for year in range(start_year, end_year + 1):
        target_nc = ERA5_YEARLY_CACHE / f"era5_land_loess_{year}.nc"
        if not force and _is_valid_netcdf(target_nc, expected_months=12):
            logger.info("[RESUME] Year %d already cached and valid: %s", year, target_nc)
            yearly_files.append(target_nc)
            continue

        raw_part = ERA5_YEARLY_CACHE / f"era5_land_loess_{year}.download.part"
        if raw_part.exists():
            raw_part.unlink()

        request = {
            "product_type": ["monthly_averaged_reanalysis"],
            "variable": ERA5_CDS_VARIABLES,
            "year": [str(year)],
            "month": [f"{m:02d}" for m in range(1, 13)],
            "time": ["00:00"],
            "data_format": "netcdf",
            "download_format": "unarchived",
            "area": area,
        }
        logger.info("[CDS] Requesting ERA5-Land monthly means for year %d ...", year)
        client.retrieve(CDS_DATASET, request, str(raw_part))
        _unpack_cds_payload(raw_part, target_nc, logger)
        logger.info("[CDS] Year %d saved to cache: %s", year, target_nc)
        yearly_files.append(target_nc)

    return yearly_files


def process_and_align_era5(
    yearly_files: Sequence[Path],
    target_lat: np.ndarray,
    target_lon: np.ndarray,
    logger: logging.Logger,
) -> xr.Dataset:
    """
    Merge yearly ERA5-Land NetCDF files lazily with Dask, apply physical unit
    guardrails from PROJECT_SPEC.md, and align onto the exact 0.1 deg target grid.
    """
    logger.info("Opening %d yearly ERA5-Land files with Dask chunking...", len(yearly_files))
    ds = xr.open_mfdataset(
        [str(p) for p in yearly_files],
        combine="by_coords",
        chunks={"time": 60, "lat": 81, "lon": 141},
        preprocess=standardize_coords,
        engine="netcdf4",
    )
    ds = standardize_coords(ds)

    # Interpolate onto exact 0.1 deg Loess Plateau grid (lat ascending 33.5 -> 41.5)
    ds_aligned = ds.interp(lat=target_lat, lon=target_lon, method="linear")

    # Apply PROJECT_SPEC.md Section 3 unit guardrails
    days_in_month = ds_aligned["time"].dt.days_in_month.astype("float32")
    out_vars: Dict[str, xr.DataArray] = {}

    for sw_var, depth_desc in (
        ("swvl1", "0-7 cm"),
        ("swvl2", "7-28 cm"),
        ("swvl3", "28-100 cm"),
        ("swvl4", "100-289 cm"),
    ):
        if sw_var in ds_aligned:
            da = ds_aligned[sw_var].astype("float32")
            da.attrs = {
                "long_name": f"Volumetric soil water layer ({depth_desc})",
                "units": "m3 m-3",
                "source": "ERA5-Land",
            }
            out_vars[sw_var] = da

    # Root-zone soil moisture: depth-weighted average of swvl2 (21 cm) & swvl3 (72 cm)
    if "swvl2" in out_vars and "swvl3" in out_vars:
        swvl_root = ((21.0 * out_vars["swvl2"] + 72.0 * out_vars["swvl3"]) / 93.0).astype("float32")
        swvl_root.attrs = {
            "long_name": "Root-zone volumetric soil water (depth-weighted swvl2 7-28cm & swvl3 28-100cm)",
            "units": "m3 m-3",
            "source": "ERA5-Land",
        }
        out_vars["swvl_root"] = swvl_root

    # GUARDRAIL: ERA5-Land `e` is negative for upward flux, in m/day (monthly mean).
    # Convert to positive upward evapotranspiration in mm/month: -e * 1000 * days_in_month
    if "e" in ds_aligned:
        et_mm_month = (-ds_aligned["e"] * 1000.0 * days_in_month).astype("float32")
        et_mm_month.attrs = {
            "long_name": "Total evapotranspiration (positive upward, converted from ERA5-Land e)",
            "units": "mm month-1",
            "conversion": "et = -e * 1000 * days_in_month",
            "source": "ERA5-Land",
        }
        out_vars["et"] = et_mm_month

    # Total precipitation: m/day (monthly mean) -> mm/month
    if "tp" in ds_aligned:
        tp_mm_month = (ds_aligned["tp"] * 1000.0 * days_in_month).astype("float32")
        tp_mm_month.attrs = {
            "long_name": "Total precipitation (converted from ERA5-Land tp)",
            "units": "mm month-1",
            "conversion": "tp_mm = tp * 1000 * days_in_month",
            "source": "ERA5-Land",
        }
        out_vars["tp"] = tp_mm_month

    # 2m temperature & dewpoint temperature (keep in K with explicit CF attributes)
    for t_var, lname in (("t2m", "2m air temperature"), ("d2m", "2m dewpoint temperature")):
        if t_var in ds_aligned:
            da = ds_aligned[t_var].astype("float32")
            da.attrs = {"long_name": lname, "units": "K", "source": "ERA5-Land"}
            out_vars[t_var] = da

    out_ds = xr.Dataset(out_vars)
    out_ds.attrs = {
        "title": "Loess Plateau MVP ERA5-Land Monthly Aligned Dataset (0.1 deg)",
        "domain": f"lat [{LAT_MIN}, {LAT_MAX}], lon [{LON_MIN}, {LON_MAX}]",
        "crs": "EPSG:4326 (WGS84)",
        "created_utc": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    return out_ds


def align_gosif_gpp(
    gosif_source: Path,
    target_lat: np.ndarray,
    target_lon: np.ndarray,
    target_time: pd.DatetimeIndex,
    logger: logging.Logger,
    scale_factor: float = 0.01,
    fill_threshold: float = 65534.0,
) -> xr.DataArray:
    """
    Unified alignment interface for local GOSIF GPP monthly data
    (.tif.gz via /vsigzip/, .tif/.tiff directory, or pre-stacked NetCDF).
    Strictly masks fill values (>= 65534, covering 65534/65535) and negative
    values (< 0) as NaN BEFORE spatial resampling to the 0.1 deg target grid,
    and applies scale_factor (default 0.01 for uint16 GOSIF v2 -> g C m-2 month-1).
    """
    logger.info(
        "Aligning local GOSIF GPP from: %s (scale_factor=%s, fill_threshold=%s)",
        gosif_source,
        scale_factor,
        fill_threshold,
    )
    if gosif_source.is_file() and gosif_source.suffix.lower() in (".nc", ".nc4"):
        ds = xr.open_dataset(gosif_source, chunks={"time": 60})
        ds = standardize_coords(ds)
        var_name = "gpp" if "gpp" in ds.data_vars else list(ds.data_vars)[0]
        da = ds[var_name]
    elif gosif_source.is_dir():
        try:
            import rasterio
            from rasterio.windows import from_bounds
        except ImportError as exc:
            raise ImportError(
                "Reading GOSIF GeoTIFF / .tif.gz files requires `rasterio` in smm_nc."
            ) from exc

        tif_files = (
            sorted(gosif_source.glob("*.tif.gz"))
            + sorted(gosif_source.glob("*.tif"))
            + sorted(gosif_source.glob("*.tiff"))
        )
        if not tif_files:
            raise FileNotFoundError(f"No .tif.gz / .tif / .tiff files found in {gosif_source}")

        slices: List[xr.DataArray] = []
        times: List[pd.Timestamp] = []
        date_pat = re.compile(r"(20\d{2})[._-]?M?(\d{2})")
        for tf in tif_files:
            m = date_pat.search(tf.name)
            if not m:
                logger.warning("Skipping GOSIF file with unrecognized YYYYMM pattern: %s", tf.name)
                continue
            yr, mo = int(m.group(1)), int(m.group(2))
            if not (1 <= mo <= 12):
                continue
            ts = pd.Timestamp(year=yr, month=mo, day=1)
            if ts < target_time[0] or ts > target_time[-1]:
                continue

            open_uri = f"/vsigzip/{tf}" if tf.name.endswith(".gz") else str(tf)
            with rasterio.open(open_uri) as src:
                win = from_bounds(
                    LON_MIN - 0.2, LAT_MIN - 0.2, LON_MAX + 0.2, LAT_MAX + 0.2, src.transform
                )
                win = win.round_offsets().round_lengths()
                data = src.read(1, window=win).astype("float32")
                win_transform = src.window_transform(win)
                nrows, ncols = data.shape
                # Pixel center coordinates from affine transform
                lons = win_transform.c + (np.arange(ncols) + 0.5) * win_transform.a
                lats = win_transform.f + (np.arange(nrows) + 0.5) * win_transform.e

            arr = xr.DataArray(
                data,
                dims=("lat", "lon"),
                coords={"lat": np.round(lats, 6), "lon": np.round(lons, 6)},
            )
            arr = arr.sortby("lat").sortby("lon")
            slices.append(arr)
            times.append(ts)

        if not slices:
            raise RuntimeError(f"No valid monthly GOSIF files matched {target_time[0]}..{target_time[-1]}")
        logger.info("Loaded %d monthly GOSIF slices (%s .. %s)", len(slices), min(times).strftime("%Y-%m"), max(times).strftime("%Y-%m"))
        da = xr.concat(slices, dim=pd.Index(times, name="time")).sortby("time")
    else:
        raise FileNotFoundError(f"GOSIF GPP path not found or unsupported: {gosif_source}")

    # Mandatory guardrail: mask fill values (65534, 65535) and negative values as NaN BEFORE resampling
    da = da.astype("float32")
    da = da.where((da >= 0.0) & (da < fill_threshold))
    if scale_factor != 1.0:
        da = da * np.float32(scale_factor)

    # Subset time window and resample onto exact 0.1 deg grid
    da = da.sel(time=slice(target_time[0], target_time[-1]))
    da_aligned = da.interp(lat=target_lat, lon=target_lon, method="linear")
    da_aligned = da_aligned.reindex(time=target_time)
    da_aligned.name = "gpp"
    da_aligned.attrs = {
        "long_name": "GOSIF Gross Primary Productivity (aligned to 0.1 deg)",
        "units": "g C m-2 month-1",
        "scale_factor_applied": float(scale_factor),
        "fill_mask_rule": f"NaN where raw < 0 or raw >= {fill_threshold}",
        "source": str(gosif_source.name),
    }
    return da_aligned.astype("float32")


def align_speibase(
    spei_path: Path,
    target_lat: np.ndarray,
    target_lon: np.ndarray,
    target_time: pd.DatetimeIndex,
    logger: logging.Logger,
    var_name: str = "spei",
) -> xr.DataArray:
    """
    Unified alignment interface for local SPEIbase (3-month scale, SPEI-3) NetCDF file.
    Standardizes coordinates, subsets to the Loess Plateau domain & 2000-2024 period,
    and interpolates onto the exact 0.1 deg target grid.
    """
    if not spei_path.exists():
        raise FileNotFoundError(f"SPEIbase file not found: {spei_path}")

    logger.info("Aligning local SPEIbase (SPEI-3) from: %s", spei_path)
    ds = xr.open_dataset(spei_path, chunks={"time": 120})
    ds = standardize_coords(ds)

    if var_name not in ds.data_vars:
        candidates = [v for v in ds.data_vars if v.lower() != "crs"]
        var_name = candidates[0] if candidates else list(ds.data_vars)[0]
        logger.info("Using variable '%s' from SPEIbase file.", var_name)

    t_all = pd.to_datetime(ds["time"].values)
    logger.info(
        "SPEIbase source time span: %s .. %s (n=%d months)",
        t_all.min().strftime("%Y-%m"),
        t_all.max().strftime("%Y-%m"),
        len(t_all),
    )

    da = ds[var_name].sel(
        time=slice(target_time[0], target_time[-1]),
        lat=slice(LAT_MIN - 1.0, LAT_MAX + 1.0),
        lon=slice(LON_MIN - 1.0, LON_MAX + 1.0),
    )
    da_aligned = da.interp(lat=target_lat, lon=target_lon, method="linear")
    da_aligned = da_aligned.reindex(time=target_time)
    da_aligned.name = "spei3"
    da_aligned.attrs = {
        "long_name": "Standardized Precipitation-Evapotranspiration Index (3-month scale)",
        "units": "1 (z-score)",
        "source": str(spei_path.name),
    }
    return da_aligned.astype("float32")


def record_common_valid_window(ds: xr.Dataset, logger: logging.Logger) -> xr.Dataset:
    """
    Detect and record the common valid (non-all-NaN) monthly time window across all
    data variables in the merged dataset, storing metadata in global NetCDF attrs.
    """
    times = pd.to_datetime(ds["time"].values)
    starts: List[pd.Timestamp] = []
    ends: List[pd.Timestamp] = []
    per_var_ranges: Dict[str, str] = {}

    for var_name, da in ds.data_vars.items():
        if "time" not in da.dims:
            continue
        valid_mask = np.isfinite(da.values).any(axis=tuple(i for i, d in enumerate(da.dims) if d != "time"))
        if valid_mask.any():
            v_start = times[valid_mask][0]
            v_end = times[valid_mask][-1]
            starts.append(v_start)
            ends.append(v_end)
            per_var_ranges[var_name] = f"{v_start.strftime('%Y-%m')}..{v_end.strftime('%Y-%m')}"
        else:
            per_var_ranges[var_name] = "ALL_NAN"

    if starts and ends:
        common_start = max(starts)
        common_end = min(ends)
        common_n = int(((times >= common_start) & (times <= common_end)).sum()) if common_start <= common_end else 0
        ds.attrs["common_valid_time_start"] = common_start.strftime("%Y-%m-%d")
        ds.attrs["common_valid_time_end"] = common_end.strftime("%Y-%m-%d")
        ds.attrs["common_valid_months"] = common_n
        logger.info(
            "Common valid time window across %d variables: %s .. %s (%d months)",
            len(starts),
            common_start.strftime("%Y-%m"),
            common_end.strftime("%Y-%m"),
            common_n,
        )
        for v, rng in per_var_ranges.items():
            logger.info("  Valid time span | %-10s : %s", v, rng)
    return ds


def apply_loess_mask(ds: xr.Dataset, shapefile: Path, logger: logging.Logger) -> xr.Dataset:
    """Optionally mask aligned dataset using a Loess Plateau boundary shapefile."""
    if not shapefile.exists():
        logger.warning("Shapefile not found (%s); skipping polygon mask.", shapefile)
        return ds
    try:
        import geopandas as gpd
        import regionmask
    except ImportError:
        logger.warning("geopandas/regionmask not installed; skipping polygon mask.")
        return ds

    logger.info("Applying Loess Plateau shapefile mask: %s", shapefile)
    gdf = gpd.read_file(shapefile).to_crs("EPSG:4326")
    mask = regionmask.mask_geopandas(gdf, ds["lon"], ds["lat"])
    return ds.where(mask.notnull())


def log_qc_summary(ds: xr.Dataset, logger: logging.Logger, label: str = "Dataset") -> None:
    """
    Log mandatory QC summary (PROJECT_SPEC.md Section 5):
      - Variable shape, coordinate ranges, min/p01/p50/p99/max, NaN percentage.
      - Coordinate monotonicity and physical sanity checks.
    """
    logger.info("=" * 72)
    logger.info("QC SUMMARY: %s", label)
    logger.info("-" * 72)

    lat_vals = ds["lat"].values
    lon_vals = ds["lon"].values
    time_vals = pd.to_datetime(ds["time"].values)

    lat_asc = bool(np.all(np.diff(lat_vals) > 0))
    lon_asc = bool(np.all(np.diff(lon_vals) > 0))
    lon_in_range = bool((lon_vals.min() >= -180.0) and (lon_vals.max() <= 180.0))

    logger.info(
        "Coords | time: %s .. %s (n=%d) | lat: %.3f .. %.3f (n=%d, asc=%s) | lon: %.3f .. %.3f (n=%d, asc=%s, [-180,180]=%s)",
        time_vals.min().strftime("%Y-%m-%d"),
        time_vals.max().strftime("%Y-%m-%d"),
        len(time_vals),
        float(lat_vals.min()),
        float(lat_vals.max()),
        len(lat_vals),
        lat_asc,
        float(lon_vals.min()),
        float(lon_vals.max()),
        len(lon_vals),
        lon_asc,
        lon_in_range,
    )

    if not lat_asc:
        logger.error("QC FAIL: latitude coordinate is NOT strictly ascending!")
    if not lon_in_range:
        logger.error("QC FAIL: longitude coordinate outside [-180, 180]!")

    for var_name, da in ds.data_vars.items():
        vals = da.values.astype("float64")
        total = vals.size
        finite = vals[np.isfinite(vals)]
        nan_pct = 100.0 * (1.0 - finite.size / total) if total > 0 else 100.0
        if finite.size == 0:
            logger.warning("Var %-10s | shape=%-15s | ALL NaN (100.00%%)", var_name, str(da.shape))
            continue
        vmin = float(np.min(finite))
        p01, p50, p99 = [float(x) for x in np.percentile(finite, [1, 50, 99])]
        vmax = float(np.max(finite))
        units = da.attrs.get("units", "unknown")
        logger.info(
            "Var %-10s | shape=%-15s | units=%-14s | min=%9.4f | p01=%9.4f | p50=%9.4f | p99=%9.4f | max=%9.4f | NaN=%6.2f%%",
            var_name,
            str(da.shape),
            units,
            vmin,
            p01,
            p50,
            p99,
            vmax,
            nan_pct,
        )
    logger.info("=" * 72)


def save_compressed_netcdf(ds: xr.Dataset, out_path: Path, logger: logging.Logger) -> None:
    """Write consolidated compressed NetCDF4 (zlib=True, complevel=4) via atomic /tmp staging."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    staged_tmp = CACHE_ROOT / f"staged_{out_path.name}"
    encoding = {v: NC_ENCODING_BASE for v in ds.data_vars}
    logger.info("Writing compressed NetCDF4 to staging %s ...", staged_tmp)
    ds.to_netcdf(staged_tmp, engine="netcdf4", encoding=encoding)
    shutil.move(str(staged_tmp), str(out_path))
    size_mb = out_path.stat().st_size / (1024 * 1024)
    logger.info("Saved consolidated output: %s (%.2f MB)", out_path, size_mb)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 1 Loess Plateau MVP: Fetch ERA5-Land & align GOSIF GPP / SPEIbase to 0.1 deg."
    )
    parser.add_argument("--start-year", type=int, default=START_YEAR, help="Start year (default: 2000)")
    parser.add_argument("--end-year", type=int, default=END_YEAR, help="End year (default: 2024)")
    parser.add_argument("--force-download", action="store_true", help="Re-download existing yearly ERA5 cache")
    parser.add_argument("--skip-download", action="store_true", help="Skip CDS download and use cached yearly files")
    parser.add_argument("--gosif-path", type=Path, default=None, help="Local GOSIF GPP .nc file or .tif.gz/.tif folder")
    parser.add_argument("--gosif-scale", type=float, default=0.01, help="Scale factor for GOSIF GPP (default: 0.01 for uint16 -> g C m-2 month-1)")
    parser.add_argument("--spei-path", type=Path, default=None, help="Local SPEIbase SPEI-3 NetCDF file")
    parser.add_argument("--shapefile", type=Path, default=None, help="Optional Loess Plateau boundary shapefile")
    parser.add_argument(
        "--out-file",
        type=Path,
        default=PROCESSED_DIR / "loess_mvp_aligned_0p1.nc",
        help="Consolidated output NetCDF4 path",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    configure_runtime_cache()
    log_path = LOG_DIR / "fetch_loess_mvp_qc.log"
    logger = setup_logger(log_path)

    logger.info("Starting Phase 1 Loess Plateau MVP Data Acquisition & Alignment")
    logger.info("WSL Cache Root: %s | Dask Temp: %s", CACHE_ROOT, DASK_TMP_DIR)

    target_lat, target_lon = build_target_grid()
    target_time = build_target_time(args.start_year, args.end_year)
    datasets_to_merge: List[xr.Dataset] = []

    # 1. ERA5-Land (resumable yearly download or cached files)
    if args.skip_download:
        yearly_files = [
            ERA5_YEARLY_CACHE / f"era5_land_loess_{y}.nc"
            for y in range(args.start_year, args.end_year + 1)
            if (ERA5_YEARLY_CACHE / f"era5_land_loess_{y}.nc").exists()
        ]
        if yearly_files:
            logger.info("Found %d cached yearly ERA5-Land files.", len(yearly_files))
        else:
            logger.warning("--skip-download set and no cached ERA5-Land files found in %s.", ERA5_YEARLY_CACHE)
    else:
        yearly_files = download_era5_land_yearly(
            start_year=args.start_year,
            end_year=args.end_year,
            logger=logger,
            force=args.force_download,
        )

    if yearly_files:
        ds_era5 = process_and_align_era5(yearly_files, target_lat, target_lon, logger)
        datasets_to_merge.append(ds_era5)

    # 2. Local GOSIF GPP alignment interface (optional until local data is placed)
    if args.gosif_path is not None:
        da_gpp = align_gosif_gpp(
            gosif_source=args.gosif_path,
            target_lat=target_lat,
            target_lon=target_lon,
            target_time=target_time,
            logger=logger,
            scale_factor=args.gosif_scale,
        )
        datasets_to_merge.append(da_gpp.to_dataset())

    # 3. Local SPEIbase (SPEI-3) alignment interface (optional until local data is placed)
    if args.spei_path is not None:
        da_spei = align_speibase(
            spei_path=args.spei_path,
            target_lat=target_lat,
            target_lon=target_lon,
            target_time=target_time,
            logger=logger,
        )
        datasets_to_merge.append(da_spei.to_dataset())

    if not datasets_to_merge:
        logger.error("No input datasets were available to align. Provide CDS credentials or local GOSIF/SPEI paths.")
        return 1

    ds_final = xr.merge(datasets_to_merge, compat="override")
    if args.shapefile is not None:
        ds_final = apply_loess_mask(ds_final, args.shapefile, logger)

    # Compute lazily, record common valid time window, and run mandatory QC summary
    ds_final = ds_final.compute()
    ds_final = record_common_valid_window(ds_final, logger)
    log_qc_summary(ds_final, logger, label="Loess Plateau MVP Aligned Dataset (0.1 deg)")
    save_compressed_netcdf(ds_final, args.out_file, logger)
    logger.info("Done. QC log written to %s", log_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
