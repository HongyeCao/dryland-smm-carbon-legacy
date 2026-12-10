#!/usr/bin/env python3
"""
Phase 3B-4: Streamlined 16-Model CMIP6 NPP Independent Expanded Validation
(historical 1985-2014 + ssp245 + ssp585 across all qualifying independent ESMs).

Purpose:
  Addresses potential reviewer concern that only n=5 GPP models have SSP2-4.5 in Pangeo GCS.
  Using Lmon `npp` + `mrso` + Amon `pr` + `tas` unlocks >=16 independent ESMs that ALL have
  paired `historical + ssp245 + ssp585` under the same `member_id`.

Outputs:
  - outputs/tables/cmip6_phase3b4_npp_catalog.csv
  - outputs/tables/phase3b4_cmip6_npp16_models.csv
  - outputs/tables/phase3b4_cmip6_npp16_summary.csv
  - outputs/logs/run_cmip6_npp16.log
"""

from __future__ import annotations

import gc
import json
import logging
import resource
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import gcsfs
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_cmip6_phase3 import (  # noqa: E402
    AI_DRYLAND_THRESH,
    PANGEO_CATALOG_URL,
    TARGET_LAT,
    compute_oudin_pet_monthly,
    compute_pixel_area_m2,
    compute_spei3_oudin,
    evaluate_window_metrics,
    open_cmip6_var_1p0,
)
import run_cmip6_phase3 as p3  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
LOG_PATH = PROJECT_ROOT / "outputs" / "logs" / "run_cmip6_npp16.log"
CACHE_ROOT = Path("/tmp/smm_nc_cache")
NPP_CACHE_DIR = CACHE_ROOT / "cmip6_3b4_npp16_v2_dedup"
PANGEO_CSV_CACHE = CACHE_ROOT / "pangeo-cmip6.csv"

# Global dryland NPP ≈ 0.5 * GPP -> 75 g C m-2 yr-1 (and growing-season abs threshold 5.0 g C m-2 mo-1)
MIN_ANNUAL_NPP = 75.0
GS_ABS_NPP_THRESH = 5.0


def setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("run_cmip6_npp16")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(log_path, mode="w", encoding="utf-8")):
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


def get_peak_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def discover_npp_catalog(logger: logging.Logger) -> pd.DataFrame:
    cat_out = TABLE_DIR / "cmip6_phase3b4_npp_catalog.csv"
    if cat_out.exists():
        df = pd.read_csv(cat_out)
        logger.info("Loaded cached NPP CMIP6 catalog (%d models) from %s", len(df), cat_out)
        return df

    if not PANGEO_CSV_CACHE.exists():
        logger.info("Downloading Pangeo CMIP6 catalog to %s ...", PANGEO_CSV_CACHE)
        fs = gcsfs.GCSFileSystem(token="anon", session_kwargs={"trust_env": True})
        with fs.open("cmip6/pangeo-cmip6.csv", "rb") as src_f, open(PANGEO_CSV_CACHE, "wb") as dst_f:
            dst_f.write(src_f.read())

    logger.info("Scanning Pangeo CMIP6 catalog for independent ESMs with historical+ssp245+ssp585 (npp, mrso, pr, tas) ...")
    raw = pd.read_csv(
        PANGEO_CSV_CACHE,
        usecols=["source_id", "experiment_id", "member_id", "table_id", "variable_id", "zstore", "version"],
    )
    sub = raw[
        raw["experiment_id"].isin(["historical", "ssp245", "ssp585"])
        & (
            ((raw["table_id"] == "Lmon") & raw["variable_id"].isin(["npp", "mrso"]))
            | ((raw["table_id"] == "Amon") & raw["variable_id"].isin(["pr", "tas"]))
        )
    ].copy()
    sub = sub.sort_values("version").drop_duplicates(
        subset=["source_id", "experiment_id", "member_id", "variable_id"], keep="last"
    )

    piv = sub.pivot_table(
        index=["source_id", "member_id"],
        columns=["experiment_id", "variable_id"],
        values="zstore",
        aggfunc="first",
    )
    req_cols = [
        (exp, var)
        for exp in ("historical", "ssp245", "ssp585")
        for var in ("npp", "mrso", "pr", "tas")
    ]
    for c in req_cols:
        if c not in piv.columns:
            piv[c] = np.nan
    qual = piv.dropna(subset=req_cols).reset_index()
    qual.columns = [
        f"{c[0]}_{c[1]}_zstore" if (isinstance(c, tuple) and c[1] != "") else (c[0] if isinstance(c, tuple) else str(c))
        for c in qual.columns
    ]

    # Pick 1 canonical member per source_id (prefer r1i1p1f1 -> r1i1p1f2 -> r1i1p1f3 -> lexicographic)
    pref = {"r1i1p1f1": 0, "r1i1p1f2": 1, "r1i1p1f3": 2, "r1i1p2f1": 3}
    qual["mem_rank"] = qual["member_id"].map(lambda m: pref.get(str(m), 99))
    qual = qual.sort_values(["source_id", "mem_rank", "member_id"]).drop_duplicates(subset=["source_id"], keep="first")

    keep_cols = ["source_id", "member_id"] + [f"{exp}_{var}_zstore" for exp, var in req_cols]
    cat = qual[keep_cols].sort_values("source_id").reset_index(drop=True)
    cat.to_csv(cat_out, index=False)
    logger.info("Discovered %d independent CMIP6 ESMs with full historical+ssp245+ssp585 (npp, mrso, pr, tas): %s",
                len(cat), list(cat["source_id"]))
    return cat


def open_var_retry(
    fs: gcsfs.GCSFileSystem, zstore: str, var_name: str, y0: int, y1: int, logger: logging.Logger, retries: int = 4
) -> Tuple[np.ndarray, pd.DatetimeIndex]:
    for attempt in range(1, retries + 1):
        try:
            return open_cmip6_var_1p0(fs, zstore, var_name, y0, y1)
        except Exception as exc:
            if attempt == retries:
                raise
            wait = 5 * attempt
            logger.warning("  Retry %d/%d for %s: %s (sleep %ds)", attempt, retries, var_name, exc, wait)
            time.sleep(wait)
    raise RuntimeError("Unreachable")


def process_npp_model(row: pd.Series, fs: gcsfs.GCSFileSystem, logger: logging.Logger) -> List[Dict[str, object]]:
    src = str(row["source_id"])
    mem = str(row["member_id"])
    area_1d = compute_pixel_area_m2(TARGET_LAT, 1.0, 1.0)
    logger.info("Processing NPP Model: %s (%s)", src, mem)

    def _load_bundle(exp: str, y0: int, y1: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.DatetimeIndex]:
        npp_raw, t_idx = open_var_retry(fs, str(row[f"{exp}_npp_zstore"]), "npp", y0, y1, logger)
        pr_raw, _ = open_var_retry(fs, str(row[f"{exp}_pr_zstore"]), "pr", y0, y1, logger)
        tas_k, _ = open_var_retry(fs, str(row[f"{exp}_tas_zstore"]), "tas", y0, y1, logger)
        sm_raw, _ = open_var_retry(fs, str(row[f"{exp}_mrso_zstore"]), "mrso", y0, y1, logger)
        days = t_idx.days_in_month.values.astype(np.float32)[:, None, None]
        # NPP can be slightly negative in dormant months; keep physical values for carbon anomaly, clip >=0 for annual/GS mask
        npp_mo = (npp_raw * np.float32(1000.0 * 86400.0) * days).astype(np.float32)
        pr_mo = np.maximum(pr_raw * np.float32(86400.0) * days, 0.0)
        sm_mo = np.where(np.isfinite(sm_raw) & (sm_raw > 0.0), sm_raw, np.nan).astype(np.float32)
        del npp_raw, pr_raw, sm_raw
        return sm_mo, npp_mo, pr_mo, tas_k, t_idx

    # Temporarily align growing-season abs threshold for NPP (5.0 g C m-2 mo-1)
    old_abs = p3.GS_ABS_GPP_THRESH
    p3.GS_ABS_GPP_THRESH = GS_ABS_NPP_THRESH
    try:
        sm_h, npp_h, pr_h, tas_h, t_h = _load_bundle("historical", 1985, 2014)
        pet_h = compute_oudin_pet_monthly(tas_h, TARGET_LAT, t_h)
        with np.errstate(invalid="ignore"):
            ann_p_h = np.nanmean(pr_h, axis=0) * 12.0
            ann_pet_h = np.nanmean(pet_h, axis=0) * 12.0
            ann_npp_h = np.nanmean(npp_h, axis=0) * 12.0
            tas_mean_h = np.nanmean(tas_h, axis=0)
            ai_h = np.where(ann_pet_h > 1.0, ann_p_h / ann_pet_h, np.nan)
        dry_hist = (
            np.isfinite(ai_h) & (ai_h < AI_DRYLAND_THRESH)
            & np.isfinite(ann_npp_h) & (ann_npp_h >= MIN_ANNUAL_NPP)
            & np.isfinite(sm_h).any(axis=0)
        )
        spei_h = compute_spei3_oudin(pr_h, pet_h, t_h.month.values)

        results: List[Dict[str, object]] = []
        r_hist = evaluate_window_metrics(sm_h, np.maximum(npp_h, 0.0), spei_h, tas_mean_h, t_h.month.values, dry_hist, area_1d, "Hist_1985_2014")
        results.append({"source_id": src, "member_id": mem, "scenario": "historical", "period": "1985-2014", **r_hist})

        for scen in ("ssp245", "ssp585"):
            for p_lbl, y0, y1 in (("2041-2070", 2041, 2070), ("2071-2100", 2071, 2100)):
                sm_f, npp_f, pr_f, tas_f, t_f = _load_bundle(scen, y0, y1)
                pet_f = compute_oudin_pet_monthly(tas_f, TARGET_LAT, t_f)
                with np.errstate(invalid="ignore"):
                    tas_mean_f = np.nanmean(tas_f, axis=0)
                pr_cat = np.concatenate([pr_h, pr_f], axis=0)
                pet_cat = np.concatenate([pet_h, pet_f], axis=0)
                mo_cat = np.concatenate([t_h.month.values, t_f.month.values])
                base_m = np.zeros(len(mo_cat), dtype=bool)
                base_m[: len(t_h)] = True
                spei_cat = compute_spei3_oudin(pr_cat, pet_cat, mo_cat, base_mask_t=base_m)
                spei_f = spei_cat[len(t_h) :]
                del pr_cat, pet_cat, spei_cat

                r_fut = evaluate_window_metrics(sm_f, np.maximum(npp_f, 0.0), spei_f, tas_mean_f, t_f.month.values, dry_hist, area_1d, f"{scen}_{p_lbl}")
                results.append({"source_id": src, "member_id": mem, "scenario": scen, "period": p_lbl, **r_fut})
                del sm_f, npp_f, pr_f, tas_f, pet_f, spei_f
                gc.collect()

        del sm_h, npp_h, pr_h, tas_h, pet_h, spei_h
        gc.collect()
    finally:
        p3.GS_ABS_GPP_THRESH = old_abs

    logger.info("  [%s] Done | Hist tau=%.2f, T_bio=%.2f, Comp=%.1f%%, C_tot=%.2f PgC | Peak RSS=%.1f MB",
                src, r_hist["tau_root_med"], r_hist["t_bio_mean"], r_hist["compound_frac_pct"], r_hist["c_tot_PgC"], get_peak_mb())
    return results


def main() -> int:
    NPP_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(LOG_PATH)
    logger.info("Starting Step 3B-4: 16-Model CMIP6 NPP Independent Expanded Validation (historical + ssp245 + ssp585)")

    cat = discover_npp_catalog(logger)
    fs = gcsfs.GCSFileSystem(token="anon", session_kwargs={"trust_env": True})
    all_rows: List[Dict[str, object]] = []
    failed: List[str] = []

    for _, row in cat.iterrows():
        src = str(row["source_id"])
        mem = str(row["member_id"])
        cpath = NPP_CACHE_DIR / f"npp_{src}_{mem}.json"
        if cpath.exists():
            with open(cpath, "r", encoding="utf-8") as fh:
                m_res = json.load(fh)
            logger.info("[RESUME] Loaded cached NPP results for %s", src)
            all_rows.extend(m_res)
            continue
        try:
            m_res = process_npp_model(row, fs, logger)
            with open(cpath, "w", encoding="utf-8") as fh:
                json.dump(m_res, fh, indent=2)
            all_rows.extend(m_res)
        except Exception as exc:
            logger.error("FAILED NPP model %s: %s", src, exc)
            failed.append(src)

    mod_df = pd.DataFrame(all_rows)
    mod_out = TABLE_DIR / "phase3b4_cmip6_npp16_models.csv"
    mod_df.to_csv(mod_out, index=False)
    logger.info("Saved %d individual NPP model rows (failed=%s) to %s", len(mod_df), failed, mod_out)

    # MME summary + paired multipliers vs historical
    hist_by_src = mod_df[mod_df["scenario"] == "historical"].set_index("source_id")
    sum_rows = []
    metrics = [
        "tau_root_med", "t_total_mean", "t_hydro_mean", "t_bio_mean", "hydro_share_pct",
        "p90_rec_pix_mean", "ext6_pct", "c_dur_PgC", "c_rec_PgC", "c_tot_PgC",
        "legacy_carbon_pct", "compound_frac_pct", "slope_p90_tau_nofreeze",
    ]
    for (scen, per), g in mod_df.groupby(["scenario", "period"]):
        rec: Dict[str, object] = {"scenario": scen, "period": per, "n_models": int(g["source_id"].nunique())}
        for m in metrics:
            v = g[m].dropna().values
            if v.size == 0:
                rec[f"{m}_med"] = rec[f"{m}_iqr"] = rec[f"{m}_sd"] = np.nan
            else:
                q25, med, q75 = np.percentile(v, [25, 50, 75])
                rec[f"{m}_med"] = float(med)
                rec[f"{m}_iqr"] = float(q75 - q25)
                rec[f"{m}_sd"] = float(np.std(v, ddof=1)) if v.size >= 2 else np.nan
        # Paired ratio vs historical for c_tot_PgC and compound_frac_pct delta
        mult_ct, d_cmp = [], []
        for _, r in g.iterrows():
            s_id = r["source_id"]
            if s_id in hist_by_src.index:
                h = hist_by_src.loc[s_id]
                mult_ct.append(float(r["c_tot_PgC"]) / max(float(h["c_tot_PgC"]), 1e-6))
                d_cmp.append(float(r["compound_frac_pct"]) - float(h["compound_frac_pct"]))
        rec["c_tot_mult_vs_hist_med"] = float(np.median(mult_ct)) if mult_ct else np.nan
        rec["c_tot_mult_vs_hist_iqr"] = float(np.subtract(*np.percentile(mult_ct, [75, 25]))) if len(mult_ct) >= 2 else np.nan
        rec["agree_c_tot_gt_hist_pct"] = float(100.0 * np.mean([x > 1.0 for x in mult_ct])) if mult_ct else np.nan
        rec["delta_comp_pp_med"] = float(np.median(d_cmp)) if d_cmp else np.nan
        rec["agree_comp_gt_hist_pct"] = float(100.0 * np.mean([x > 0.0 for x in d_cmp])) if d_cmp else np.nan
        sum_rows.append(rec)

    sum_df = pd.DataFrame(sum_rows)
    sum_out = TABLE_DIR / "phase3b4_cmip6_npp16_summary.csv"
    sum_df.to_csv(sum_out, index=False)

    logger.info("=" * 112)
    logger.info("3B-4: EXPANDED CMIP6 NPP MME SUMMARY (ALL PAIRED MODELS WITH HISTORICAL + SSP2-4.5 + SSP5-8.5):")
    for _, r in sum_df.iterrows():
        logger.info(
            "  %-10s | %-9s (n=%2d) | tau=%.2f [%.2f] | T_hyd=%.2f T_bio=%.2f (Hyd=%.0f%%) | P90=%.2f | Comp=%.1f%% (%+.1f pp, agree=%.0f%%) | C_tot=%.2f [%.2f] PgC (%.2fx hist, agree=%.0f%%)",
            r["scenario"], r["period"], int(r["n_models"]),
            r["tau_root_med_med"], r["tau_root_med_iqr"],
            r["t_hydro_mean_med"], r["t_bio_mean_med"], r["hydro_share_pct_med"],
            r["p90_rec_pix_mean_med"], r["compound_frac_pct_med"], r["delta_comp_pp_med"], r["agree_comp_gt_hist_pct"],
            r["c_tot_PgC_med"], r["c_tot_PgC_iqr"], r["c_tot_mult_vs_hist_med"], r["agree_c_tot_gt_hist_pct"],
        )

    logger.info("=" * 112)
    logger.info("Step 3B-4 completed cleanly. Peak RSS = %.1f MB (%.2f GB) | Safe (<6 GB): %s",
                get_peak_mb(), get_peak_mb() / 1024.0, get_peak_mb() < 6144.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
