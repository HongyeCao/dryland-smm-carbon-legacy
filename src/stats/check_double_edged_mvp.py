#!/usr/bin/env python3
"""
Phase 1 (Loess Plateau MVP) De-confounded Double-Edged Sword Diagnostic:
  1. Vegetation Mask: retains only vegetated pixels with multi-year mean annual
     GPP >= 150 g C m-2 yr-1 (excluding NW barren/desert margins).
  2. Growing-Season Ecological Drought Filter:
     - Drought event: >= 2 consecutive months with SPEI-3 < -1.0.
     - Peak month (min SPEI-3 in drought window) falls in growing season (Apr-Oct).
     - Actual vegetation stress: min standardized GPP anomaly in drought window < -0.5.
     - Recovery time: effective growing-season months (Apr-Oct only, excluding winter
       dormancy) after meteorological drought ends (SPEI-3 >= -0.5) until GPP anomaly >= 0,
       capped at 24 effective growing-season months with censoring flag recorded.
  3. Mild/Short vs. Severe/Prolonged Stratification:
     - Mild/Short: duration 2-3 months AND peak SPEI-3 >= -1.5.
     - Severe/Prolonged: duration >= 4 months OR peak SPEI-3 < -1.5.
  4. Outputs 6-quantile root_tau bin tables, Spearman rank correlations across soil
     layers, and publication-grade comparison figure outputs/figures/mvp_double_edged_gs.png.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import xarray as xr

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src" / "metrics"))
from calc_smm_mvp import extract_monthly_zscore_anomaly  # noqa: E402

DEFAULT_ALIGNED_NC = PROJECT_ROOT / "data" / "processed" / "loess_mvp_aligned_real.nc"
DEFAULT_METRICS_NC = PROJECT_ROOT / "data" / "processed" / "loess_mvp_smm_metrics_real.nc"
DEFAULT_TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
DEFAULT_FIG_PNG = PROJECT_ROOT / "outputs" / "figures" / "mvp_double_edged_gs.png"
DEFAULT_LOG = PROJECT_ROOT / "outputs" / "logs" / "check_double_edged_gs.log"

# Scientific thresholds
MIN_ANNUAL_GPP = 150.0          # g C m-2 yr-1 vegetation mask
GS_MONTHS = {4, 5, 6, 7, 8, 9, 10}
DROUGHT_SPEI_THRESH = -1.0
DROUGHT_MIN_MONTHS = 2
DROUGHT_END_SPEI_THRESH = -0.5
STRESS_GPP_THRESH = -0.5
RECOVERY_GPP_THRESH = 0.0
MAX_GS_RECOVERY_MONTHS = 24
SEVERE_MIN_DURATION = 4
SEVERE_PEAK_SPEI = -1.5


def setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("check_double_edged_gs")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(log_path, mode="w", encoding="utf-8")):
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


def compute_growing_season_stratified_metrics(
    spei3_3d: np.ndarray,
    gpp_anom_3d: np.ndarray,
    months_1d: np.ndarray,
    veg_mask_2d: np.ndarray,
) -> Dict[str, Dict[str, np.ndarray]]:
    """
    Detect growing-season ecological droughts and compute per-pixel metrics
    separately for 'all', 'mild', and 'severe' drought strata.
    """
    n_time, n_lat, n_lon = spei3_3d.shape
    is_gs = np.isin(months_1d, list(GS_MONTHS))

    strata = ("all", "mild", "severe")
    out: Dict[str, Dict[str, np.ndarray]] = {}
    for st in strata:
        out[st] = {
            "n_events": np.full((n_lat, n_lon), np.nan, dtype=np.float32),
            "resistance_mean": np.full((n_lat, n_lon), np.nan, dtype=np.float32),
            "recovery_mean": np.full((n_lat, n_lon), np.nan, dtype=np.float32),
            "recovery_median": np.full((n_lat, n_lon), np.nan, dtype=np.float32),
            "censored_frac": np.full((n_lat, n_lon), np.nan, dtype=np.float32),
        }

    event_counts = {st: 0 for st in strata}

    for i in range(n_lat):
        for j in range(n_lon):
            if not veg_mask_2d[i, j]:
                continue
            s = spei3_3d[:, i, j]
            g = gpp_anom_3d[:, i, j]
            if (np.isfinite(s).sum() < 36) or (np.isfinite(g).sum() < 36):
                continue

            in_drought = np.isfinite(s) & (s < DROUGHT_SPEI_THRESH)
            buckets: Dict[str, Tuple[List[float], List[float], List[float]]] = {
                st: ([], [], []) for st in strata
            }

            t = 0
            while t < n_time:
                if in_drought[t]:
                    t_start = t
                    while t < n_time and in_drought[t]:
                        t += 1
                    t_end = t - 1
                    dur = t_end - t_start + 1
                    if dur < DROUGHT_MIN_MONTHS:
                        continue

                    s_win = s[t_start : t_end + 1]
                    g_win = g[t_start : t_end + 1]
                    if not np.isfinite(g_win).any():
                        continue

                    # Peak month must fall in growing season (Apr-Oct)
                    peak_rel = int(np.nanargmin(s_win))
                    peak_idx = t_start + peak_rel
                    if not is_gs[peak_idx]:
                        continue

                    # Must cause actual vegetation stress (min GPP anom < -0.5)
                    min_gpp = float(np.nanmin(g_win))
                    if min_gpp >= STRESS_GPP_THRESH:
                        continue

                    peak_spei = float(s_win[peak_rel])
                    is_severe = (dur >= SEVERE_MIN_DURATION) or (peak_spei < SEVERE_PEAK_SPEI)
                    stratum_key = "severe" if is_severe else "mild"

                    # Meteorological drought end: first month after t_end with SPEI-3 >= -0.5
                    met_end = None
                    for k in range(t_end + 1, n_time):
                        if np.isfinite(s[k]) and (s[k] >= DROUGHT_END_SPEI_THRESH):
                            met_end = k
                            break

                    if met_end is None:
                        rec_val = float(MAX_GS_RECOVERY_MONTHS)
                        cens_val = 1.0
                    else:
                        # Count effective growing-season months (Apr-Oct) until GPP_anom >= 0
                        gs_count = 0
                        recovered = False
                        for k in range(met_end, n_time):
                            if not is_gs[k]:
                                continue
                            if np.isfinite(g[k]) and (g[k] >= RECOVERY_GPP_THRESH):
                                rec_val = float(gs_count)
                                cens_val = 0.0
                                recovered = True
                                break
                            gs_count += 1
                            if gs_count >= MAX_GS_RECOVERY_MONTHS:
                                rec_val = float(MAX_GS_RECOVERY_MONTHS)
                                cens_val = 1.0
                                recovered = True
                                break
                        if not recovered:
                            rec_val = float(min(gs_count, MAX_GS_RECOVERY_MONTHS))
                            cens_val = 1.0

                    for target_st in ("all", stratum_key):
                        buckets[target_st][0].append(min_gpp)
                        buckets[target_st][1].append(rec_val)
                        buckets[target_st][2].append(cens_val)
                        event_counts[target_st] += 1
                else:
                    t += 1

            for st in strata:
                res_l, rec_l, cen_l = buckets[st]
                out[st]["n_events"][i, j] = np.float32(len(res_l))
                if res_l:
                    out[st]["resistance_mean"][i, j] = np.float32(np.mean(res_l))
                    out[st]["recovery_mean"][i, j] = np.float32(np.mean(rec_l))
                    out[st]["recovery_median"][i, j] = np.float32(np.median(rec_l))
                    out[st]["censored_frac"][i, j] = np.float32(np.mean(cen_l))

    out["_event_counts"] = event_counts  # type: ignore[assignment]
    return out


def summarize_stratum(
    stratum_name: str,
    tau_dict: Dict[str, np.ndarray],
    st_metrics: Dict[str, np.ndarray],
    n_bins: int,
    out_csv: Path,
    logger: logging.Logger,
) -> Tuple[pd.DataFrame, Dict[str, Tuple[float, float]]]:
    """Build 6-quantile root_tau table and Spearman correlation summary for one stratum."""
    df_all = pd.DataFrame(
        {
            "shallow_tau": tau_dict["shallow_tau"].ravel(),
            "root_tau": tau_dict["root_tau"].ravel(),
            "deep4_tau": tau_dict["deep4_tau"].ravel(),
            "n_events": st_metrics["n_events"].ravel(),
            "resistance_mean": st_metrics["resistance_mean"].ravel(),
            "recovery_mean": st_metrics["recovery_mean"].ravel(),
            "recovery_median": st_metrics["recovery_median"].ravel(),
            "censored_frac": st_metrics["censored_frac"].ravel(),
        }
    )
    df = df_all.dropna(subset=["root_tau", "resistance_mean", "recovery_mean", "censored_frac"]).copy()
    df["bin_idx"] = pd.qcut(df["root_tau"], q=n_bins, labels=False, duplicates="drop")

    rows = []
    for b_idx, grp in df.groupby("bin_idx"):
        n_b = len(grp)
        rows.append(
            {
                "bin": int(b_idx) + 1,
                "n_pixels": int(n_b),
                "root_tau_min": float(grp["root_tau"].min()),
                "root_tau_max": float(grp["root_tau"].max()),
                "root_tau_mean": float(grp["root_tau"].mean()),
                "resistance_mean": float(grp["resistance_mean"].mean()),
                "resistance_se": float(grp["resistance_mean"].std(ddof=1) / np.sqrt(n_b)),
                "recovery_mean": float(grp["recovery_mean"].mean()),
                "recovery_se": float(grp["recovery_mean"].std(ddof=1) / np.sqrt(n_b)),
                "recovery_median": float(grp["recovery_median"].mean()),
                "censored_frac_mean": float(grp["censored_frac"].mean()),
                "censored_frac_se": float(grp["censored_frac"].std(ddof=1) / np.sqrt(n_b)),
                "n_events_mean": float(grp["n_events"].mean()),
            }
        )
    summary_df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(out_csv, index=False, float_format="%.4f")

    logger.info("=" * 98)
    logger.info("STRATUM: %s | Valid vegetated pixels with >=1 event: n = %d", stratum_name.upper(), len(df))
    logger.info("-" * 98)
    logger.info(
        "%3s | %5s | %15s | %8s | %9s | %9s | %9s | %8s | %7s",
        "Bin", "N", "root_tau range", "tau_mean", "Res_mean", "Rec_gs", "Rec_med", "CensFrac", "Ev/pix",
    )
    for _, r in summary_df.iterrows():
        logger.info(
            "%3d | %5d | [%5.2f, %6.2f] | %8.3f | %9.4f | %9.3f | %9.3f | %8.4f | %7.2f",
            int(r["bin"]),
            int(r["n_pixels"]),
            r["root_tau_min"],
            r["root_tau_max"],
            r["root_tau_mean"],
            r["resistance_mean"],
            r["recovery_mean"],
            r["recovery_median"],
            r["censored_frac_mean"],
            r["n_events_mean"],
        )
    logger.info("-" * 98)

    root_corrs: Dict[str, Tuple[float, float]] = {}
    for tau_col in ("shallow_tau", "root_tau", "deep4_tau"):
        sub = df_all.dropna(subset=[tau_col, "resistance_mean", "recovery_mean", "censored_frac"])
        r_res, p_res = stats.spearmanr(sub[tau_col], sub["resistance_mean"])
        r_rec, p_rec = stats.spearmanr(sub[tau_col], sub["recovery_mean"])
        r_cen, p_cen = stats.spearmanr(sub[tau_col], sub["censored_frac"])
        logger.info(
            "  %-11s (n=%4d) | Resistance: rho=%+.4f (p=%.2e) | Recovery(GS): rho=%+.4f (p=%.2e) | CensFrac: rho=%+.4f (p=%.2e)",
            tau_col,
            len(sub),
            r_res,
            p_res,
            r_rec,
            p_rec,
            r_cen,
            p_cen,
        )
        if tau_col == "root_tau":
            root_corrs = {
                "resistance": (float(r_res), float(p_res)),
                "recovery": (float(r_rec), float(p_rec)),
                "censored": (float(r_cen), float(p_cen)),
            }
    logger.info("=" * 98)
    return summary_df, root_corrs


def plot_mild_vs_severe(
    mild_df: pd.DataFrame,
    severe_df: pd.DataFrame,
    mild_corrs: Dict[str, Tuple[float, float]],
    severe_corrs: Dict[str, Tuple[float, float]],
    out_png: Path,
    logger: logging.Logger,
) -> None:
    """
    Plot publication-grade 1x3 comparison figure (Mild/Short vs. Severe/Prolonged Droughts)
    strictly following PROJECT_SPEC.md Section 6.
    """
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
            "axes.edgecolor": "#4A4E54",
            "axes.linewidth": 0.85,
            "xtick.color": "#33363A",
            "ytick.color": "#33363A",
            "text.color": "#22252A",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    # Low-saturation Morandi colors
    c_mild = "#6E9482"     # muted sage
    c_severe = "#B56B5E"   # muted terracotta

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), dpi=150)
    plt.subplots_adjust(left=0.06, right=0.98, top=0.84, bottom=0.16, wspace=0.28)

    def _fmt_p(p: float) -> str:
        if p < 0.001:
            return "p < 0.001"
        return f"p = {p:.3f}"

    panels = [
        (
            axes[0],
            "(a) GPP Drought Resistance",
            "resistance_mean",
            "resistance_se",
            "Mean minimum GPP anomaly (z-score)",
            "resistance",
        ),
        (
            axes[1],
            "(b) Growing-Season Recovery Time",
            "recovery_mean",
            "recovery_se",
            "Mean recovery time (growing-season months)",
            "recovery",
        ),
        (
            axes[2],
            "(c) Unrecovered Drought Legacy",
            "censored_frac_mean",
            "censored_frac_se",
            "Right-censored event fraction",
            "censored",
        ),
    ]

    for ax, title, y_col, se_col, ylabel, key in panels:
        ax.errorbar(
            mild_df["root_tau_mean"],
            mild_df[y_col],
            yerr=1.96 * mild_df[se_col],
            fmt="o-",
            color=c_mild,
            ecolor=c_mild,
            elinewidth=1.2,
            capsize=3,
            markersize=6,
            linewidth=1.8,
            label="Mild / Short drought (2-3 mo)",
        )
        ax.errorbar(
            severe_df["root_tau_mean"],
            severe_df[y_col],
            yerr=1.96 * severe_df[se_col],
            fmt="s-",
            color=c_severe,
            ecolor=c_severe,
            elinewidth=1.2,
            capsize=3,
            markersize=6,
            linewidth=1.8,
            label="Severe / Prolonged drought (>=4 mo or peak < -1.5)",
        )

        rm, pm = mild_corrs[key]
        rs, ps = severe_corrs[key]
        note = (
            f"Mild: Spearman r = {rm:+.2f} ({_fmt_p(pm)})\n"
            f"Severe: Spearman r = {rs:+.2f} ({_fmt_p(ps)})"
        )
        ax.text(
            0.04,
            0.95,
            note,
            transform=ax.transAxes,
            fontsize=8.5,
            verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#F7F5F0", edgecolor="#C5C2BA", alpha=0.92),
        )

        ax.set_title(title, fontsize=11.0, fontweight="bold", loc="left", pad=8)
        ax.set_xlabel("Root-zone soil moisture memory (months)", fontsize=9.5)
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.tick_params(labelsize=8.5, direction="out", length=3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, linestyle=":", linewidth=0.5, color="#C8C6C0", alpha=0.7)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=2,
        frameon=False,
        fontsize=9.5,
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    out_pdf = out_png.with_suffix(".pdf")
    fig.savefig(out_png, format="png", dpi=600, bbox_inches="tight")
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved comparison figures: %s (600 dpi) and %s", out_png, out_pdf)


def run_check(
    aligned_nc: Path,
    metrics_nc: Path,
    table_dir: Path,
    out_png: Path,
    log_path: Path,
    n_bins: int = 6,
    min_annual_gpp: float = MIN_ANNUAL_GPP,
) -> None:
    logger = setup_logger(log_path)
    logger.info("Loading aligned dataset: %s", aligned_nc)
    logger.info("Loading SMM metrics dataset: %s", metrics_nc)

    ds_in = xr.open_dataset(aligned_nc, engine="netcdf4")
    ds_met = xr.open_dataset(metrics_nc, engine="netcdf4")

    # Clip to common valid window
    times = pd.to_datetime(ds_in["time"].values)
    starts, ends = [], []
    for v in ("swvl1", "swvl_root", "gpp", "spei3"):
        arr = ds_in[v].values
        ok = np.isfinite(arr).any(axis=(1, 2))
        if ok.any():
            starts.append(times[ok][0])
            ends.append(times[ok][-1])
    c_start, c_end = max(starts), min(ends)
    ds_sub = ds_in.sel(time=slice(c_start, c_end))
    sub_times = pd.to_datetime(ds_sub["time"].values)
    logger.info(
        "Analysis time window: %s .. %s (%d months)",
        c_start.strftime("%Y-%m"),
        c_end.strftime("%Y-%m"),
        len(sub_times),
    )

    # 1. Vegetation mask: multi-year mean annual GPP >= 150 g C m-2 yr-1
    # Compute sum of 12 calendar-month climatology means to avoid partial-year bias (2000-03..12)
    annual_gpp = ds_sub["gpp"].groupby("time.month").mean("time", skipna=True).sum("month", skipna=False)
    annual_gpp_2d = annual_gpp.values.astype(np.float64)
    root_tau_2d = ds_met["root_tau"].values.astype(np.float64)

    total_pixels = annual_gpp_2d.size
    valid_smm_pixels = int(np.isfinite(root_tau_2d).sum())
    veg_mask = np.isfinite(annual_gpp_2d) & (annual_gpp_2d >= min_annual_gpp) & np.isfinite(root_tau_2d)
    veg_pixels = int(veg_mask.sum())
    logger.info(
        "VEGETATION MASK (mean annual GPP >= %.1f g C m-2 yr-1): Total=%d | Valid SMM=%d | Retained Vegetated=%d (%.1f%% of valid SMM, removed %d barren/desert pixels)",
        min_annual_gpp,
        total_pixels,
        valid_smm_pixels,
        veg_pixels,
        100.0 * veg_pixels / max(1, valid_smm_pixels),
        valid_smm_pixels - veg_pixels,
    )
    logger.info(
        "Vegetated root_tau stats: min=%.2f, p01=%.2f, p50=%.2f, p99=%.2f, max=%.2f months",
        float(np.nanmin(root_tau_2d[veg_mask])),
        float(np.nanpercentile(root_tau_2d[veg_mask], 1)),
        float(np.nanpercentile(root_tau_2d[veg_mask], 50)),
        float(np.nanpercentile(root_tau_2d[veg_mask], 99)),
        float(np.nanmax(root_tau_2d[veg_mask])),
    )

    # 2. Extract detrended monthly z-score GPP anomaly & run growing-season stratified detection
    logger.info("Extracting detrended monthly z-score GPP anomalies...")
    gpp_anom = extract_monthly_zscore_anomaly(ds_sub["gpp"]).values
    spei3_arr = ds_sub["spei3"].values
    months_arr = sub_times.month.values

    logger.info("Detecting growing-season ecological droughts (Apr-Oct peak, GPP anom < -0.5) & stratifying Mild vs. Severe...")
    strat_out = compute_growing_season_stratified_metrics(spei3_arr, gpp_anom, months_arr, veg_mask)
    ev_counts = strat_out["_event_counts"]
    logger.info(
        "Total ecological drought events across vegetated pixels | All=%d | Mild/Short=%d | Severe/Prolonged=%d",
        ev_counts["all"],
        ev_counts["mild"],
        ev_counts["severe"],
    )

    tau_dict = {
        "shallow_tau": np.where(veg_mask, ds_met["shallow_tau"].values, np.nan),
        "root_tau": np.where(veg_mask, ds_met["root_tau"].values, np.nan),
        "deep4_tau": np.where(veg_mask, ds_met["deep4_tau"].values, np.nan)
        if "deep4_tau" in ds_met
        else np.full_like(root_tau_2d, np.nan),
    }

    # 3. Quantile bin tables & Spearman tests for All, Mild/Short, and Severe/Prolonged
    summarize_stratum(
        "All Growing-Season Ecological Droughts",
        tau_dict,
        strat_out["all"],
        n_bins,
        table_dir / "mvp_double_edged_gs_all.csv",
        logger,
    )
    mild_df, mild_corrs = summarize_stratum(
        "Mild / Short Droughts (2-3 mo & peak SPEI-3 >= -1.5)",
        tau_dict,
        strat_out["mild"],
        n_bins,
        table_dir / "mvp_double_edged_gs_mild.csv",
        logger,
    )
    severe_df, severe_corrs = summarize_stratum(
        "Severe / Prolonged Droughts (>=4 mo OR peak SPEI-3 < -1.5)",
        tau_dict,
        strat_out["severe"],
        n_bins,
        table_dir / "mvp_double_edged_gs_severe.csv",
        logger,
    )

    # 4. Plot publication-grade comparison diagnostic figure
    plot_mild_vs_severe(mild_df, severe_df, mild_corrs, severe_corrs, out_png, logger)

    ds_in.close()
    ds_met.close()


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="De-confounded growing-season & mild/severe stratified double-edged sword check."
    )
    parser.add_argument("--aligned-nc", type=Path, default=DEFAULT_ALIGNED_NC)
    parser.add_argument("--metrics-nc", type=Path, default=DEFAULT_METRICS_NC)
    parser.add_argument("--table-dir", type=Path, default=DEFAULT_TABLE_DIR)
    parser.add_argument("--out-png", type=Path, default=DEFAULT_FIG_PNG)
    parser.add_argument("--log-file", type=Path, default=DEFAULT_LOG)
    parser.add_argument("--n-bins", type=int, default=6)
    parser.add_argument("--min-annual-gpp", type=float, default=MIN_ANNUAL_GPP)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    run_check(
        aligned_nc=args.aligned_nc,
        metrics_nc=args.metrics_nc,
        table_dir=args.table_dir,
        out_png=args.out_png,
        log_path=args.log_file,
        n_bins=args.n_bins,
        min_annual_gpp=args.min_annual_gpp,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
