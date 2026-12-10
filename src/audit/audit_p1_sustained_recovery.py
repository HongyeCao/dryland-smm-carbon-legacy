#!/usr/bin/env python3
"""
P1-1 Audit (Module 2): Sustained Recovery Threshold Sensitivity Analysis.

Tests whether single-month precipitation pulses causing "false instantaneous recovery"
affect the double-edged soil moisture memory trade-off, hydro-vs-residual lag partitioning,
or deduplicated physical carbon sink ledger.

Standards tested (applied identically to both GPP and GLEAM SMrz recovery):
  - Baseline (K=1): >= 1 consecutive active-GS month >= 0.0 SD
  - Standard A (K=2): >= 2 consecutive active-GS months >= 0.0 SD (recovery onset = 1st qualifying month)
  - Standard B (K=3): >= 3 consecutive active-GS months >= 0.0 SD (recovery onset = 1st qualifying month)

All carbon loss calculations use the Stage 1 strict non-overlapping unique 298-month timeline
(in-drought takes precedence over post-drought recovery; event k truncated at t_start_{k+1} - 1).

Outputs (strictly isolated in outputs/audit_p1/):
  - outputs/audit_p1/p1_sustained_recovery_sensitivity.csv
  - outputs/audit_p1/p1_sustained_recovery.log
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
import statsmodels.api as sm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ALIGNED_NC = PROJECT_ROOT / "data" / "processed" / "global_phase2_aligned_0p25.nc"
METRICS_NC = PROJECT_ROOT / "data" / "processed" / "global_phase2_metrics_0p25.nc"
SOIL_TIF = PROJECT_ROOT / "data" / "raw" / "soilgrids" / "soilgrids_texture_0p25.tif"
OUT_DIR = PROJECT_ROOT / "outputs" / "audit_p1"

MIN_ANNUAL_GPP = 150.0
AI_DRYLAND_THRESH = 0.65
CROP_NATURAL_MAX = 20.0
GS_REL_PEAK_THRESH = 0.20
GS_ABS_GPP_THRESH = 10.0

DROUGHT_SPEI_THRESH = -1.0
DROUGHT_MIN_MONTHS = 2
DROUGHT_END_SPEI_THRESH = -0.5
STRESS_GPP_THRESH = -0.5
RECOVERY_THRESH = 0.0
MAX_GS_RECOVERY_MONTHS = 24
SEVERE_MIN_DURATION = 4
SEVERE_PEAK_SPEI = -1.5
MIN_VALID_MONTHS = 36
LAT_STRIP_SIZE = 30
EARTH_RADIUS_M = 6371000.0

BASE_COVS = ["mean_vpd", "mean_annual_tp", "aridity_index_oudin", "sev_dur_mean", "sev_peak_spei_mean"]
SOIL_COVS = BASE_COVS + ["clay_pct", "sand_pct"]


def setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("audit_p1_sustained_recovery")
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


def make_cluster_ids(lat: np.ndarray, lon: np.ndarray, deg: float = 5.0) -> np.ndarray:
    return np.floor((lat + 90.0) / deg).astype(np.int64) * 10000 + np.floor((lon + 180.0) / deg).astype(np.int64)


def extract_anomalies_2d(arr_nt: np.ndarray, months_1d: np.ndarray, standardize: bool = True) -> np.ndarray:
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
            if standardize:
                sd = np.nanstd(sub, axis=1, ddof=1)
                ok = (cnt >= 2) & np.isfinite(sd) & (sd > 1e-6)
                out[:, mi] = np.where(ok[:, None], (sub - mu[:, None]) / sd[:, None], np.nan).astype(np.float32)
            else:
                ok = cnt >= 2
                out[:, mi] = np.where(ok[:, None], sub - mu[:, None], np.nan).astype(np.float32)
    return out


def find_sustained_recovery(
    z_arr: np.ndarray, is_gs: np.ndarray, met_end: int, k_consec: int
) -> Tuple[float, int, int]:
    """
    Find recovery time (in active-GS months) requiring `k_consec` consecutive active-GS months
    with z_arr >= RECOVERY_THRESH (0.0 SD). Recovery time and calendar index are recorded at
    the FIRST month of the qualifying sustained streak.
    Returns (t_rec_gs, rec_cal_idx, is_censored).
    """
    n_t = len(z_arr)
    if met_end < 0:
        return float(MAX_GS_RECOVERY_MONTHS), n_t, 1

    # Gather active-GS calendar indices from met_end onward
    gs_indices = [k for k in range(met_end, n_t) if is_gs[k]]
    n_gs = len(gs_indices)
    if n_gs == 0:
        return 0.0, n_t, 1

    # Scan candidate onset positions j = 0 .. min(n_gs, MAX_GS_RECOVERY_MONTHS) - 1
    max_j = min(n_gs, MAX_GS_RECOVERY_MONTHS)
    for j in range(max_j):
        if j + k_consec > n_gs:
            # Not enough remaining active-GS months in record to confirm k_consec streak
            return float(min(n_gs, MAX_GS_RECOVERY_MONTHS)), n_t, 1
        ok = True
        for offset in range(k_consec):
            val = z_arr[gs_indices[j + offset]]
            if not (np.isfinite(val) and (val >= RECOVERY_THRESH)):
                ok = False
                break
        if ok:
            return float(j), int(gs_indices[j]), 0

    # Reached MAX_GS_RECOVERY_MONTHS without sustained recovery -> right-censored at 24
    if n_gs >= MAX_GS_RECOVERY_MONTHS:
        return float(MAX_GS_RECOVERY_MONTHS), int(gs_indices[MAX_GS_RECOVERY_MONTHS - 1] + 1), 1
    return float(n_gs), n_t, 1


def fit_cluster_ols(df: pd.DataFrame, tau_col: str, y_col: str, cov_cols: List[str]) -> Dict[str, float]:
    s = df.dropna(subset=[tau_col, y_col] + cov_cols).copy()
    s = s[(s[tau_col] > 0) & (s[tau_col] <= 36.0)]
    tau_c = s[tau_col].values - s[tau_col].mean()
    cm = s[cov_cols].values
    cz = (cm - cm.mean(axis=0, keepdims=True)) / np.maximum(cm.std(axis=0, ddof=1, keepdims=True), 1e-9)
    X = np.column_stack([np.ones(len(s)), tau_c, cz])
    y = s[y_col].values.astype(np.float64)
    cl5 = make_cluster_ids(s["lat"].values, s["lon"].values, 5.0)
    r5 = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": cl5})
    return {
        "n_pix": int(len(s)),
        "n_cl5": int(len(np.unique(cl5))),
        "coef": float(r5.params[1]),
        "se_cl5": float(r5.bse[1]),
        "p_cl5": float(r5.pvalues[1]),
    }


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


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(OUT_DIR / "p1_sustained_recovery.log")
    logger.info("=" * 100)
    logger.info("MODULE 2 (P1-1): SUSTAINED RECOVERY THRESHOLD SENSITIVITY (K=1 vs K=2 vs K=3 GS MONTHS)")
    logger.info("=" * 100)

    clay_2d, sand_2d = load_soilgrids()

    with nc4.Dataset(METRICS_NC, mode="r") as dsm:
        lats = np.asarray(dsm.variables["lat"][:], dtype=np.float64)
        lons = np.asarray(dsm.variables["lon"][:], dtype=np.float64)
        n_lat, n_lon = len(lats), len(lons)

        mean_gpp = _read_2d(dsm, "mean_annual_gpp")
        ai_oud = _read_2d(dsm, "aridity_index_oudin")
        crop_pct = _read_2d(dsm, "crop_pct")
        gleam_tau_2d = _read_2d(dsm, "gleam_root_tau")

        dry_nat_2d = (
            np.isfinite(mean_gpp) & (mean_gpp >= MIN_ANNUAL_GPP)
            & np.isfinite(ai_oud) & (ai_oud < AI_DRYLAND_THRESH)
            & np.isfinite(crop_pct) & (crop_pct <= CROP_NATURAL_MAX)
            & np.isfinite(gleam_tau_2d) & (gleam_tau_2d > 0) & (gleam_tau_2d <= 36.0)
        )
        met_ctx = {
            c: _read_2d(dsm, c)
            for c in ("gleam_root_tau", "sev_res_mean", "sev_dur_mean", "sev_peak_spei_mean",
                      "aridity_index_oudin", "mean_vpd", "mean_annual_tp")
        }

    area_1d = compute_pixel_area_m2(lats)
    ks = (1, 2, 3)

    # Pixel-level arrays for each K
    pix_maps = {
        k: {
            "rec_mean": np.full((n_lat, n_lon), np.nan, dtype=np.float32),
            "rec_p90": np.full((n_lat, n_lon), np.nan, dtype=np.float32),
            "ext6_frac": np.full((n_lat, n_lon), np.nan, dtype=np.float32),
            "cens_frac": np.full((n_lat, n_lon), np.nan, dtype=np.float32),
        }
        for k in ks
    }

    # Event-level accumulators per K
    ev_store: Dict[int, List[Tuple]] = {k: [] for k in ks}

    with nc4.Dataset(ALIGNED_NC, mode="r") as ds:
        time_raw = nc4.num2date(
            ds.variables["time"][:],
            units=ds.variables["time"].units,
            calendar=getattr(ds.variables["time"], "calendar", "standard"),
        )
        times_full = pd.to_datetime([t.strftime("%Y-%m-%d") for t in time_raw])
        months_full = times_full.month.values
        t0 = int(np.where(times_full >= pd.Timestamp("2000-03-01"))[0][0])
        months_c = months_full[t0:]
        mo0 = months_c - 1
        n_t = len(months_c)

        for r0 in range(0, n_lat, LAT_STRIP_SIZE):
            r1 = min(r0 + LAT_STRIP_SIZE, n_lat)
            st_mask = dry_nat_2d[r0:r1, :]
            if not st_mask.any():
                continue
            vr, vc = np.where(st_mask)
            gr = vr + r0

            gpp_s = _read_slice_f32(ds.variables["gpp"], (slice(None), slice(r0, r1), slice(None)))
            gpp_v = gpp_s[:, vr, vc]
            del gpp_s

            clim_gpp = np.full((12, len(vr)), np.nan, dtype=np.float64)
            with np.errstate(invalid="ignore"):
                for mo in range(1, 13):
                    clim_gpp[mo - 1] = np.nanmean(gpp_v[months_full == mo], axis=0)
                gpp_pk = np.nanmax(clim_gpp, axis=0)
            gs_12n = np.isfinite(clim_gpp) & (clim_gpp >= GS_REL_PEAK_THRESH * gpp_pk[None, :]) & (clim_gpp >= GS_ABS_GPP_THRESH)

            gpp_c_nt = gpp_v[t0:].T
            del gpp_v
            gpp_z = extract_anomalies_2d(gpp_c_nt, months_c, standardize=True)
            gpp_phys = extract_anomalies_2d(gpp_c_nt, months_c, standardize=False)
            del gpp_c_nt

            spei_s = _read_slice_f32(ds.variables["spei3"], (slice(t0, None), slice(r0, r1), slice(None)))
            spei_nt = spei_s[:, vr, vc].T
            del spei_s

            sm_s = _read_slice_f32(ds.variables["gleam_smrz"], (slice(t0, None), slice(r0, r1), slice(None)))
            sm_nt = sm_s[:, vr, vc].T
            del sm_s
            sm_z = extract_anomalies_2d(sm_nt, months_c, standardize=True)
            del sm_nt

            for i in range(len(vr)):
                s = spei_nt[i]
                gz = gpp_z[i]
                gp = gpp_phys[i]
                sz = sm_z[i]
                if (np.isfinite(s).sum() < MIN_VALID_MONTHS) or (np.isfinite(gz).sum() < MIN_VALID_MONTHS):
                    continue
                gs_mo = gs_12n[:, i]
                if not gs_mo.any():
                    continue
                is_gs = gs_mo[mo0]
                has_sm = np.isfinite(sz).sum() >= MIN_VALID_MONTHS
                in_dr = np.isfinite(s) & (s < DROUGHT_SPEI_THRESH)

                row_g, col_g = int(gr[i]), int(vc[i])
                gtau = float(gleam_tau_2d[row_g, col_g])
                area_v = float(area_1d[row_g])
                neg_gp = np.where(np.isfinite(gp), np.maximum(-gp.astype(np.float64), 0.0), 0.0)

                # First extract all severe drought core windows
                base_events: List[Tuple[int, int, int, float]] = []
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
                        if min_g >= STRESS_GPP_THRESH:
                            continue
                        pk_sp = float(sw[pk_rel])
                        if not ((dur >= SEVERE_MIN_DURATION) or (pk_sp < SEVERE_PEAK_SPEI)):
                            continue

                        met_end = -1
                        for k_idx in range(t_end + 1, n_t):
                            if np.isfinite(s[k_idx]) and (s[k_idx] >= DROUGHT_END_SPEI_THRESH):
                                met_end = k_idx
                                break
                        base_events.append((t_start, t_end, met_end, min_g))
                    else:
                        t += 1

                if not base_events:
                    continue

                n_ev = len(base_events)
                for k_consec in ks:
                    t_tot_l, cens_l = [], []
                    for idx_e, (t_start, t_end, met_end, min_g) in enumerate(base_events):
                        next_start = base_events[idx_e + 1][0] if (idx_e + 1 < n_ev) else n_t
                        t_tot, gpp_rec_idx, is_cens = find_sustained_recovery(gz, is_gs, met_end, k_consec)
                        if has_sm:
                            t_hyd_raw, _, _ = find_sustained_recovery(sz, is_gs, met_end, k_consec)
                            t_hyd_eff = min(t_hyd_raw, t_tot)
                            t_resid = max(0.0, t_tot - t_hyd_raw)
                        else:
                            t_hyd_raw = t_hyd_eff = t_resid = np.nan

                        # Strict deduplicated unique timeline carbon integration
                        c_dur_end = min(met_end if met_end >= 0 else n_t, next_start)
                        c_dur = float(neg_gp[t_start:c_dur_end].sum()) if c_dur_end > t_start else 0.0
                        if met_end >= 0 and met_end < next_start and gpp_rec_idx > met_end:
                            c_rec_end = min(gpp_rec_idx, next_start)
                            c_rec = float(neg_gp[met_end:c_rec_end].sum()) if c_rec_end > met_end else 0.0
                        else:
                            c_rec = 0.0

                        t_tot_l.append(t_tot)
                        cens_l.append(is_cens)
                        ev_store[k_consec].append((gtau, area_v, t_tot, t_hyd_eff, t_resid, c_dur, c_rec, is_cens))

                    ra = np.asarray(t_tot_l, dtype=np.float64)
                    pix_maps[k_consec]["rec_mean"][row_g, col_g] = np.float32(np.mean(ra))
                    pix_maps[k_consec]["rec_p90"][row_g, col_g] = np.float32(np.percentile(ra, 90))
                    pix_maps[k_consec]["ext6_frac"][row_g, col_g] = np.float32(np.mean(ra >= 6.0))
                    pix_maps[k_consec]["cens_frac"][row_g, col_g] = np.float32(np.mean(cens_l))

            del gpp_z, gpp_phys, spei_nt, sm_z
            gc.collect()

    # Build pixel DataFrame & summarize all 3 standards
    vr, vc = np.where(dry_nat_2d)
    base_d = {
        "lat": lats[vr], "lon": lons[vc],
        "clay_pct": clay_2d[vr, vc], "sand_pct": sand_2d[vr, vc],
    }
    for c, arr in met_ctx.items():
        base_d[c] = arr[vr, vc]
    df_base = pd.DataFrame(base_d)

    out_rows: List[Dict[str, object]] = []
    for k_consec, std_lbl in ((1, "Baseline_K1_1mo"), (2, "StandardA_K2_2mo"), (3, "StandardB_K3_3mo")):
        ev_df = pd.DataFrame(
            ev_store[k_consec],
            columns=["gleam_tau", "area_m2", "t_tot", "t_hyd", "t_resid", "c_dur", "c_rec", "is_cens"],
        )
        ev_df["c_tot"] = ev_df["c_dur"] + ev_df["c_rec"]
        c_dur_pg = float((ev_df["c_dur"] * ev_df["area_m2"]).sum() / 1e15)
        c_rec_pg = float((ev_df["c_rec"] * ev_df["area_m2"]).sum() / 1e15)
        c_tot_pg = float((ev_df["c_tot"] * ev_df["area_m2"]).sum() / 1e15)
        leg_share = 100.0 * c_rec_pg / max(c_tot_pg, 1e-12)

        pos = ev_df[ev_df["t_tot"] > 0]
        hyd_share_all = float((pos["t_hyd"] / pos["t_tot"]).mean() * 100.0)
        res_share_all = float((pos["t_resid"] / pos["t_tot"]).mean() * 100.0)
        p90_thr = float(np.percentile(ev_df["t_tot"], 90))
        lt = ev_df[(ev_df["t_tot"] >= p90_thr) & (ev_df["t_tot"] > 0)]
        hyd_share_p90 = float((lt["t_hyd"] / lt["t_tot"]).mean() * 100.0)
        res_share_p90 = float((lt["t_resid"] / lt["t_tot"]).mean() * 100.0)

        df_k = df_base.copy()
        df_k["rec_mean"] = pix_maps[k_consec]["rec_mean"][vr, vc].astype(np.float64)
        df_k["rec_p90"] = pix_maps[k_consec]["rec_p90"][vr, vc].astype(np.float64)
        df_k["ext6_frac"] = pix_maps[k_consec]["ext6_frac"][vr, vc].astype(np.float64)
        df_k["cens_frac"] = pix_maps[k_consec]["cens_frac"][vr, vc].astype(np.float64)

        for cov_lbl, covs in (("5Cov_ClimDrought", BASE_COVS), ("7Cov_PlusSoilGrids", SOIL_COVS)):
            st_rec = fit_cluster_ols(df_k, "gleam_root_tau", "rec_mean", covs)
            st_p90 = fit_cluster_ols(df_k, "gleam_root_tau", "rec_p90", covs)
            st_ex6 = fit_cluster_ols(df_k, "gleam_root_tau", "ext6_frac", covs)

            row = {
                "standard": std_lbl,
                "k_consec_gs_months": k_consec,
                "covariates": cov_lbl,
                "n_pix": st_p90["n_pix"],
                "n_cl5": st_p90["n_cl5"],
                "n_events": int(len(ev_df)),
                "event_cens_pct": float(100.0 * ev_df["is_cens"].mean()),
                "t_total_mean": float(ev_df["t_tot"].mean()),
                "t_hydro_mean": float(ev_df["t_hyd"].mean()),
                "t_resid_mean": float(ev_df["t_resid"].mean()),
                "hydro_share_all_pct": hyd_share_all,
                "resid_share_all_pct": res_share_all,
                "hydro_share_p90_pct": hyd_share_p90,
                "resid_share_p90_pct": res_share_p90,
                "pix_p90_mean": float(df_k["rec_p90"].mean()),
                "pix_ext6_pct": float(100.0 * df_k["ext6_frac"].mean()),
                "b_rec": st_rec["coef"], "se_rec_cl5": st_rec["se_cl5"], "p_rec_cl5": st_rec["p_cl5"],
                "b_p90": st_p90["coef"], "se_p90_cl5": st_p90["se_cl5"], "p_p90_cl5": st_p90["p_cl5"],
                "b_ext6": st_ex6["coef"], "se_ext6_cl5": st_ex6["se_cl5"], "p_ext6_cl5": st_ex6["p_cl5"],
                "c_dur_dedup_PgC": c_dur_pg,
                "c_rec_dedup_PgC": c_rec_pg,
                "c_tot_dedup_PgC": c_tot_pg,
                "legacy_share_dedup_pct": leg_share,
            }
            out_rows.append(row)
            if cov_lbl == "5Cov_ClimDrought":
                logger.info(
                    "  %-18s | T_tot=%.2f (Hyd=%.2f [%.1f%%], Resid=%.2f [%.1f%%]) | Cens=%.1f%% | b_p90=%+.4f (p=%.2e) | b_ext6=%+.4f (p=%.2e) | Dedup C_tot=%.3f PgC (C_rec=%.3f, Leg=%.2f%%)",
                    std_lbl, row["t_total_mean"], row["t_hydro_mean"], hyd_share_all,
                    row["t_resid_mean"], res_share_all, row["event_cens_pct"],
                    row["b_p90"], row["p_p90_cl5"], row["b_ext6"], row["p_ext6_cl5"],
                    c_tot_pg, c_rec_pg, leg_share,
                )

    out_csv = OUT_DIR / "p1_sustained_recovery_sensitivity.csv"
    pd.DataFrame(out_rows).to_csv(out_csv, index=False)
    logger.info("Saved %s (%d rows) | Peak RSS=%.1f MB", out_csv, len(out_rows), get_peak_mb())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
