#!/usr/bin/env python3
"""
Phase 1 (Loess Plateau MVP) Reviewer-Proof Confounder & Mechanism Verification.

Performs three diagnostic tests on the 8,586 vegetated Loess Plateau pixels
(mean annual GPP >= 150 g C m-2 yr-1, 2000-03..2024-12):
  1. Long-Tail Risk Decomposition: P75, P90, P95 of growing-season recovery time
     and extreme lag fraction (recovery >= 6 growing-season months) across 6 root_tau
     quantile bins under severe/prolonged droughts.
  2. Climate & Drought Covariate Control (Core Anti-Confounding Check):
     Controls for multi-year mean VPD (from t2m & d2m), mean annual P, evaporative
     ratio (ET/P), pixel-mean severe drought duration, and pixel-mean peak SPEI-3
     via multivariate quadratic regression + partial-residual curves, plus separate
     Semi-arid (P < 450 mm/yr) vs. Sub-humid (P >= 450 mm/yr) stratification.
  3. Greening-ET Enhancement Amplification Test:
     Computes 2001-2024 annual linear trends of GPP and ET per pixel, compares
     severe drought recovery (mean, P90, extreme lag >= 6 mo) between strong
     greening + rising ET zones vs. weak-change zones, and tests interaction with root_tau.

Outputs:
  - Log: outputs/logs/verify_mechanism_mvp.log
  - Tables: outputs/tables/mvp_mechanism_tail_bins.csv
  - Figure: outputs/figures/mvp_mechanism_control.png (600 dpi) & .pdf
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Dict, List, Tuple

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

ALIGNED_NC = PROJECT_ROOT / "data" / "processed" / "loess_mvp_aligned_real.nc"
METRICS_NC = PROJECT_ROOT / "data" / "processed" / "loess_mvp_smm_metrics_real.nc"
LOG_PATH = PROJECT_ROOT / "outputs" / "logs" / "verify_mechanism_mvp.log"
TABLE_PATH = PROJECT_ROOT / "outputs" / "tables" / "mvp_mechanism_tail_bins.csv"
FIG_PNG = PROJECT_ROOT / "outputs" / "figures" / "mvp_mechanism_control.png"

MIN_ANNUAL_GPP = 150.0
GS_MONTHS = {4, 5, 6, 7, 8, 9, 10}
DROUGHT_SPEI_THRESH = -1.0
DROUGHT_MIN_MONTHS = 2
DROUGHT_END_SPEI_THRESH = -0.5
STRESS_GPP_THRESH = -0.5
RECOVERY_GPP_THRESH = 0.0
MAX_GS_RECOVERY_MONTHS = 24
SEVERE_MIN_DURATION = 4
SEVERE_PEAK_SPEI = -1.5
EXTREME_LAG_THRESH = 6.0
SEMIARID_P_SPLIT = 450.0  # mm yr-1 classic Loess Plateau semi-arid / sub-humid boundary


def setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("verify_mechanism_mvp")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(log_path, mode="w", encoding="utf-8")):
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


def compute_vpd_kpa(t2m_k: np.ndarray, d2m_k: np.ndarray) -> np.ndarray:
    """Compute monthly Vapor Pressure Deficit (kPa) from 2m temperature and dewpoint (K)."""
    tc = t2m_k - 273.15
    td = d2m_k - 273.15
    es = 0.6108 * np.exp((17.27 * tc) / (tc + 237.3))
    ea = 0.6108 * np.exp((17.27 * td) / (td + 237.3))
    return np.maximum(es - ea, 0.0)


def compute_annual_linear_trend(da_monthly: xr.DataArray, start_yr: int = 2001, end_yr: int = 2024) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-pixel OLS annual linear slope (units/yr) and two-sided p-value over complete years."""
    sub = da_monthly.sel(time=slice(f"{start_yr}-01-01", f"{end_yr}-12-01"))
    ann = sub.groupby("time.year").sum("time", skipna=False).values.astype(np.float64)  # (n_yr, lat, lon)
    n_yr, n_lat, n_lon = ann.shape
    x = np.arange(n_yr, dtype=np.float64)
    x_c = x - x.mean()
    sxx = float(np.sum(x_c ** 2))

    slope = np.full((n_lat, n_lon), np.nan, dtype=np.float32)
    pval = np.full((n_lat, n_lon), np.nan, dtype=np.float32)

    for i in range(n_lat):
        for j in range(n_lon):
            y = ann[:, i, j]
            if not np.isfinite(y).all():
                continue
            y_c = y - y.mean()
            b = float(np.sum(x_c * y_c) / sxx)
            resid = y_c - b * x_c
            dof = n_yr - 2
            s2 = float(np.sum(resid ** 2) / dof)
            se = np.sqrt(s2 / sxx) if s2 > 0 else 0.0
            if se > 1e-12:
                t_stat = b / se
                p = float(2.0 * (1.0 - stats.t.cdf(abs(t_stat), df=dof)))
            else:
                p = 1.0
            slope[i, j] = np.float32(b)
            pval[i, j] = np.float32(p)
    return slope, pval


def extract_severe_drought_pixel_and_events(
    spei3_3d: np.ndarray,
    gpp_anom_3d: np.ndarray,
    months_1d: np.ndarray,
    veg_mask_2d: np.ndarray,
    root_tau_2d: np.ndarray,
) -> Tuple[Dict[str, np.ndarray], pd.DataFrame]:
    """
    Extract pixel-level severe/prolonged drought summaries (including P75, P90, P95,
    extreme lag >= 6 GS months, mean duration, mean peak SPEI-3) AND the pooled
    event-level DataFrame for exact long-tail quantile inspection.
    """
    n_time, n_lat, n_lon = spei3_3d.shape
    is_gs = np.isin(months_1d, list(GS_MONTHS))

    keys = (
        "sev_n_events",
        "sev_res_mean",
        "sev_rec_mean",
        "sev_rec_med",
        "sev_rec_p75",
        "sev_rec_p90",
        "sev_rec_p95",
        "sev_ext6_frac",
        "sev_cens_frac",
        "sev_dur_mean",
        "sev_peak_spei_mean",
    )
    pix = {k: np.full((n_lat, n_lon), np.nan, dtype=np.float32) for k in keys}
    ev_rows: List[Tuple[float, float, float, float, float]] = []  # (root_tau, res, rec_gs, dur, peak_spei)

    for i in range(n_lat):
        for j in range(n_lon):
            if not veg_mask_2d[i, j]:
                continue
            s = spei3_3d[:, i, j]
            g = gpp_anom_3d[:, i, j]
            if (np.isfinite(s).sum() < 36) or (np.isfinite(g).sum() < 36):
                continue

            in_drought = np.isfinite(s) & (s < DROUGHT_SPEI_THRESH)
            res_l, rec_l, cens_l, dur_l, peak_l = [], [], [], [], []
            rtau = float(root_tau_2d[i, j])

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

                    peak_rel = int(np.nanargmin(s_win))
                    peak_idx = t_start + peak_rel
                    if not is_gs[peak_idx]:
                        continue

                    min_gpp = float(np.nanmin(g_win))
                    if min_gpp >= STRESS_GPP_THRESH:
                        continue

                    peak_spei = float(s_win[peak_rel])
                    if not ((dur >= SEVERE_MIN_DURATION) or (peak_spei < SEVERE_PEAK_SPEI)):
                        continue

                    met_end = None
                    for k in range(t_end + 1, n_time):
                        if np.isfinite(s[k]) and (s[k] >= DROUGHT_END_SPEI_THRESH):
                            met_end = k
                            break

                    if met_end is None:
                        rec_val = float(MAX_GS_RECOVERY_MONTHS)
                        cens_val = 1.0
                    else:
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

                    res_l.append(min_gpp)
                    rec_l.append(rec_val)
                    cens_l.append(cens_val)
                    dur_l.append(float(dur))
                    peak_l.append(peak_spei)
                    ev_rows.append((rtau, min_gpp, rec_val, float(dur), peak_spei))
                else:
                    t += 1

            pix["sev_n_events"][i, j] = np.float32(len(res_l))
            if res_l:
                rec_arr = np.asarray(rec_l, dtype=np.float64)
                pix["sev_res_mean"][i, j] = np.float32(np.mean(res_l))
                pix["sev_rec_mean"][i, j] = np.float32(np.mean(rec_arr))
                pix["sev_rec_med"][i, j] = np.float32(np.median(rec_arr))
                pix["sev_rec_p75"][i, j] = np.float32(np.percentile(rec_arr, 75))
                pix["sev_rec_p90"][i, j] = np.float32(np.percentile(rec_arr, 90))
                pix["sev_rec_p95"][i, j] = np.float32(np.percentile(rec_arr, 95))
                pix["sev_ext6_frac"][i, j] = np.float32(np.mean(rec_arr >= EXTREME_LAG_THRESH))
                pix["sev_cens_frac"][i, j] = np.float32(np.mean(cens_l))
                pix["sev_dur_mean"][i, j] = np.float32(np.mean(dur_l))
                pix["sev_peak_spei_mean"][i, j] = np.float32(np.mean(peak_l))

    ev_df = pd.DataFrame(ev_rows, columns=["root_tau", "res", "rec_gs", "dur", "peak_spei"])
    return pix, ev_df


def fit_ols_hc3(y: np.ndarray, X: np.ndarray, col_names: List[str]) -> Dict[str, Dict[str, float]]:
    """
    Fit OLS regression with HC3 heteroskedasticity-robust standard errors.
    Returns dict mapping col_name -> {coef, se, t, p}, plus '_meta' -> {r2, adj_r2, n}.
    """
    n, k = X.shape
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ (X.T @ y)
    yhat = X @ beta
    resid = y - yhat

    # Leverage h_ii and HC3 covariance
    h = np.sum((X @ xtx_inv) * X, axis=1)
    scale = (resid / np.maximum(1.0 - h, 1e-6)) ** 2
    meat = X.T @ (X * scale[:, None])
    cov_hc3 = xtx_inv @ meat @ xtx_inv
    se = np.sqrt(np.maximum(np.diag(cov_hc3), 1e-18))
    t_vals = beta / se
    p_vals = 2.0 * (1.0 - stats.t.cdf(np.abs(t_vals), df=n - k))

    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / (n - k)

    res: Dict[str, Dict[str, float]] = {}
    for name, b, s, t, p in zip(col_names, beta, se, t_vals, p_vals):
        res[name] = {"coef": float(b), "se": float(s), "t": float(t), "p": float(p)}
    res["_meta"] = {"r2": float(r2), "adj_r2": float(adj_r2), "n": float(n)}
    return res


def compute_partial_adjusted_y(df: pd.DataFrame, y_col: str, cov_cols: List[str]) -> np.ndarray:
    """
    Remove linear effects of climate & drought covariates while keeping the intercept
    (mean y) intact: y_adj = y - X_cov_centered @ beta_cov_from_full_quadratic_model.
    """
    tau = df["root_tau"].values
    tau_c = tau - tau.mean()
    cov_mat = df[cov_cols].values
    cov_c = cov_mat - cov_mat.mean(axis=0, keepdims=True)
    X = np.column_stack([np.ones(len(df)), tau_c, tau_c ** 2, cov_c])
    y = df[y_col].values
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    beta_cov = beta[3:]
    return y - cov_c @ beta_cov


def plot_mechanism_3panel(
    tail_df: pd.DataFrame,
    df_pix: pd.DataFrame,
    cov_cols: List[str],
    reg_rec_mean: Dict[str, Dict[str, float]],
    reg_semi: Dict[str, Dict[str, float]],
    reg_subh: Dict[str, Dict[str, float]],
    green_summary: pd.DataFrame,
    out_png: Path,
    logger: logging.Logger,
) -> None:
    """Generate publication-grade 3-panel mechanism & anti-confounding figure."""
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

    c_teal = "#4E7280"
    c_terra = "#B56B5E"
    c_sage = "#6E9482"
    c_ochre = "#C29B61"
    c_slate = "#6E7F91"

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6), dpi=150)
    plt.subplots_adjust(left=0.055, right=0.96, top=0.86, bottom=0.16, wspace=0.33)

    def _fmt_p(p: float) -> str:
        return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"

    # --- Panel (a): Long-Tail Recovery Risk across root_tau bins ---
    ax = axes[0]
    x_tau = tail_df["root_tau_mean"].values
    ax.errorbar(
        x_tau, tail_df["rec_mean"], yerr=1.96 * tail_df["rec_mean_se"],
        fmt="o-", color=c_teal, linewidth=1.8, markersize=5.5, capsize=3, label="Mean recovery (GS mo)"
    )
    ax.errorbar(
        x_tau, tail_df["rec_p90_pix"], yerr=1.96 * tail_df["rec_p90_se"],
        fmt="s-", color=c_terra, linewidth=1.8, markersize=5.5, capsize=3, label="P90 recovery (GS mo)"
    )
    ax.set_title("(a) Long-Tail Recovery Risk (Severe Drought)", fontsize=10.8, fontweight="bold", loc="left", pad=8)
    ax.set_xlabel("Root-zone soil moisture memory (months)", fontsize=9.5)
    ax.set_ylabel("Recovery time (growing-season months)", fontsize=9.5)
    ax.tick_params(labelsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.grid(True, linestyle=":", linewidth=0.5, color="#C8C6C0", alpha=0.7)

    ax2 = ax.twinx()
    ax2.plot(
        x_tau, 100.0 * tail_df["ext6_pct_events"], "D--",
        color=c_ochre, linewidth=1.6, markersize=5.2, label="Extreme lag >=6 GS mo (%)"
    )
    ax2.set_ylabel("Extreme lag >= 6 GS months (%)", fontsize=9.0, color=c_ochre)
    ax2.tick_params(axis="y", labelcolor=c_ochre, labelsize=8.5)
    ax2.spines["top"].set_visible(False)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, facecolor="#F7F5F0", edgecolor="#C5C2BA", fontsize=7.8)

    # --- Panel (b): Covariate-Controlled Partial Effect (All + Semi-arid vs Sub-humid) ---
    ax = axes[1]
    y_adj_all = compute_partial_adjusted_y(df_pix, "sev_rec_mean", cov_cols)
    df_tmp = df_pix.copy()
    df_tmp["y_adj"] = y_adj_all
    df_tmp["bin6"] = pd.qcut(df_tmp["root_tau"], q=6, labels=False, duplicates="drop")

    # Plot covariate-adjusted bins for All, Semi-arid, and Sub-humid
    for label, sub_df, col, mk in (
        ("All vegetated (cov-adjusted)", df_tmp, c_teal, "o"),
        ("Semi-arid (P < 450 mm)", df_tmp[df_tmp["annual_p"] < SEMIARID_P_SPLIT], c_terra, "s"),
        ("Sub-humid (P >= 450 mm)", df_tmp[df_tmp["annual_p"] >= SEMIARID_P_SPLIT], c_sage, "^"),
    ):
        sub_b = sub_df.copy()
        sub_b["b_local"] = pd.qcut(sub_b["root_tau"], q=6, labels=False, duplicates="drop")
        g = sub_b.groupby("b_local").agg(
            tau_m=("root_tau", "mean"),
            y_m=("y_adj", "mean"),
            y_se=("y_adj", lambda s: s.std(ddof=1) / np.sqrt(len(s))),
        )
        ax.errorbar(
            g["tau_m"], g["y_m"], yerr=1.96 * g["y_se"],
            fmt=f"{mk}-", color=col, linewidth=1.7, markersize=5.2, capsize=2.8, label=label
        )

    b2_all = reg_rec_mean["tau_c2"]["coef"]
    p2_all = reg_rec_mean["tau_c2"]["p"]
    b2_sa = reg_semi["tau_c2"]["coef"]
    p2_sa = reg_semi["tau_c2"]["p"]
    b2_sh = reg_subh["tau_c2"]["coef"]
    p2_sh = reg_subh["tau_c2"]["p"]
    note_b = (
        f"Cov-adjusted quadratic term:\n"
        f"All: {b2_all:+.4f} ({_fmt_p(p2_all)})\n"
        f"Semi-arid: {b2_sa:+.4f} ({_fmt_p(p2_sa)})\n"
        f"Sub-humid: {b2_sh:+.4f} ({_fmt_p(p2_sh)})"
    )
    ax.text(
        0.03, 0.96, note_b, transform=ax.transAxes, fontsize=7.8, verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#F7F5F0", edgecolor="#C5C2BA", alpha=0.92),
    )
    ax.set_title("(b) Climate & Drought Controlled U-Curve", fontsize=10.8, fontweight="bold", loc="left", pad=8)
    ax.set_xlabel("Root-zone soil moisture memory (months)", fontsize=9.5)
    ax.set_ylabel("Adjusted recovery time (GS months)", fontsize=9.5)
    ax.tick_params(labelsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle=":", linewidth=0.5, color="#C8C6C0", alpha=0.7)
    ax.legend(loc="lower right", frameon=True, facecolor="#F7F5F0", edgecolor="#C5C2BA", fontsize=7.6)

    # --- Panel (c): Greening Amplification across Memory Regimes ---
    ax = axes[2]
    regimes = ["Low memory\n(< 6 mo)", "High memory\n(>= 6 mo)"]
    x_pos = np.arange(len(regimes))
    width = 0.34

    weak_vals = green_summary[green_summary["group"] == "Weak Greening (bottom 33%)"].set_index("regime")
    strong_vals = green_summary[green_summary["group"] == "Strong Greening (top 33%)"].set_index("regime")

    y_w = [weak_vals.loc["Low", "rec_mean"], weak_vals.loc["High", "rec_mean"]]
    se_w = [1.96 * weak_vals.loc["Low", "rec_se"], 1.96 * weak_vals.loc["High", "rec_se"]]
    y_s = [strong_vals.loc["Low", "rec_mean"], strong_vals.loc["High", "rec_mean"]]
    se_s = [1.96 * strong_vals.loc["Low", "rec_se"], 1.96 * strong_vals.loc["High", "rec_se"]]

    ax.bar(x_pos - width / 2, y_w, width, yerr=se_w, capsize=3.5, color=c_slate, alpha=0.88, edgecolor="#3F474E", linewidth=0.6, label="Weak greening (bottom 33%)")
    ax.bar(x_pos + width / 2, y_s, width, yerr=se_s, capsize=3.5, color=c_terra, alpha=0.88, edgecolor="#3F474E", linewidth=0.6, label="Strong greening (top 33%)")

    # Annotate bar values and extreme lag %
    for idx, reg_key in enumerate(("Low", "High")):
        ext_w = 100.0 * weak_vals.loc[reg_key, "ext6_frac"]
        ext_s = 100.0 * strong_vals.loc[reg_key, "ext6_frac"]
        ax.text(x_pos[idx] - width / 2, y_w[idx] + se_w[idx] + 0.04, f"{y_w[idx]:.2f}\n({ext_w:.1f}%)", ha="center", va="bottom", fontsize=7.8)
        ax.text(x_pos[idx] + width / 2, y_s[idx] + se_s[idx] + 0.04, f"{y_s[idx]:.2f}\n({ext_s:.1f}%)", ha="center", va="bottom", fontsize=7.8)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(regimes, fontsize=9.0)
    ax.set_ylim(0, max(y_w + y_s) * 1.35)
    ax.set_title("(c) Greening Amplification of Recovery Lag", fontsize=10.8, fontweight="bold", loc="left", pad=8)
    ax.set_ylabel("Severe drought recovery time (GS months)", fontsize=9.5)
    ax.tick_params(labelsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", linestyle=":", linewidth=0.5, color="#C8C6C0", alpha=0.7)
    ax.legend(loc="upper left", frameon=True, facecolor="#F7F5F0", edgecolor="#C5C2BA", fontsize=7.8)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    out_pdf = out_png.with_suffix(".pdf")
    fig.savefig(out_png, format="png", dpi=600, bbox_inches="tight")
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved 3-panel mechanism figure: %s (600 dpi) and %s", out_png, out_pdf)


def main() -> int:
    logger = setup_logger(LOG_PATH)
    logger.info("Starting Reviewer-Proof Mechanism & Anti-Confounding Verification (Loess Plateau MVP)")

    ds_in = xr.open_dataset(ALIGNED_NC, engine="netcdf4")
    ds_met = xr.open_dataset(METRICS_NC, engine="netcdf4")

    # Clip to common valid window 2000-03 .. 2024-12
    ds_sub = ds_in.sel(time=slice("2000-03-01", "2024-12-01"))
    times = pd.to_datetime(ds_sub["time"].values)
    months_arr = times.month.values

    # Vegetation mask (mean annual GPP >= 150 g C m-2 yr-1)
    annual_gpp = ds_sub["gpp"].groupby("time.month").mean("time", skipna=True).sum("month", skipna=False).values
    root_tau_2d = ds_met["root_tau"].values.astype(np.float64)
    veg_mask = np.isfinite(annual_gpp) & (annual_gpp >= MIN_ANNUAL_GPP) & np.isfinite(root_tau_2d)
    logger.info("Vegetated pixels retained (mean annual GPP >= 150): %d", int(veg_mask.sum()))

    # Climate covariates
    logger.info("Computing climate covariates (VPD, Annual P, ET/P) and 2001-2024 GPP & ET trends...")
    vpd_3d = compute_vpd_kpa(ds_sub["t2m"].values.astype(np.float64), ds_sub["d2m"].values.astype(np.float64))
    mean_vpd = np.nanmean(vpd_3d, axis=0)
    annual_p = ds_sub["tp"].groupby("time.month").mean("time", skipna=True).sum("month", skipna=False).values
    annual_et = ds_sub["et"].groupby("time.month").mean("time", skipna=True).sum("month", skipna=False).values
    et_over_p = np.where(annual_p > 1e-3, annual_et / annual_p, np.nan)

    gpp_slope, gpp_p = compute_annual_linear_trend(ds_in["gpp"], 2001, 2024)
    et_slope, et_p = compute_annual_linear_trend(ds_in["et"], 2001, 2024)

    # Extract severe drought pixel summaries & pooled event table
    logger.info("Extracting severe/prolonged growing-season ecological drought metrics & long-tail quantiles...")
    gpp_anom = extract_monthly_zscore_anomaly(ds_sub["gpp"]).values
    pix_sev, ev_df = extract_severe_drought_pixel_and_events(
        ds_sub["spei3"].values, gpp_anom, months_arr, veg_mask, root_tau_2d
    )

    df_pix = pd.DataFrame(
        {
            "root_tau": np.where(veg_mask, root_tau_2d, np.nan).ravel(),
            "annual_gpp": annual_gpp.ravel(),
            "mean_vpd": mean_vpd.ravel(),
            "annual_p": annual_p.ravel(),
            "annual_et": annual_et.ravel(),
            "et_over_p": et_over_p.ravel(),
            "gpp_slope": gpp_slope.ravel(),
            "gpp_p": gpp_p.ravel(),
            "et_slope": et_slope.ravel(),
            "et_p": et_p.ravel(),
            **{k: v.ravel() for k, v in pix_sev.items()},
        }
    ).dropna(
        subset=[
            "root_tau", "mean_vpd", "annual_p", "et_over_p",
            "gpp_slope", "et_slope",
            "sev_res_mean", "sev_rec_mean", "sev_rec_p90", "sev_dur_mean", "sev_peak_spei_mean",
        ]
    ).copy()

    logger.info("Complete vegetated pixels for mechanism verification: n = %d | Total severe events: %d", len(df_pix), len(ev_df))

    # =========================================================================
    # TEST 1: Long-Tail Risk Decomposition across 6 root_tau Quantile Bins
    # =========================================================================
    df_pix["bin6"], bin_edges = pd.qcut(df_pix["root_tau"], q=6, labels=False, retbins=True, duplicates="drop")
    ev_df["bin6"] = pd.cut(ev_df["root_tau"], bins=bin_edges, labels=False, include_lowest=True)

    tail_rows = []
    for b_idx in range(6):
        gp = df_pix[df_pix["bin6"] == b_idx]
        ge = ev_df[ev_df["bin6"] == b_idx]
        n_p = len(gp)
        rec_e = ge["rec_gs"].values
        tail_rows.append(
            {
                "bin": b_idx + 1,
                "n_pixels": n_p,
                "n_events": len(ge),
                "root_tau_min": float(gp["root_tau"].min()),
                "root_tau_max": float(gp["root_tau"].max()),
                "root_tau_mean": float(gp["root_tau"].mean()),
                "res_mean": float(gp["sev_res_mean"].mean()),
                "rec_mean": float(gp["sev_rec_mean"].mean()),
                "rec_mean_se": float(gp["sev_rec_mean"].std(ddof=1) / np.sqrt(n_p)),
                "rec_med_pix": float(gp["sev_rec_med"].mean()),
                "rec_p75_pix": float(gp["sev_rec_p75"].mean()),
                "rec_p90_pix": float(gp["sev_rec_p90"].mean()),
                "rec_p90_se": float(gp["sev_rec_p90"].std(ddof=1) / np.sqrt(n_p)),
                "rec_p95_pix": float(gp["sev_rec_p95"].mean()),
                "ext6_frac_pix": float(gp["sev_ext6_frac"].mean()),
                "ev_p75": float(np.percentile(rec_e, 75)),
                "ev_p90": float(np.percentile(rec_e, 90)),
                "ev_p95": float(np.percentile(rec_e, 95)),
                "ext6_pct_events": float(np.mean(rec_e >= EXTREME_LAG_THRESH)),
            }
        )
    tail_df = pd.DataFrame(tail_rows)
    TABLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tail_df.to_csv(TABLE_PATH, index=False, float_format="%.4f")

    logger.info("=" * 112)
    logger.info("TEST 1: LONG-TAIL RISK DECOMPOSITION (SEVERE/PROLONGED DROUGHTS, 6 root_tau BINS)")
    logger.info("-" * 112)
    logger.info(
        "%3s | %5s | %14s | %7s | %8s | %7s | %7s | %7s | %7s | %9s | %11s",
        "Bin", "N_pix", "root_tau", "MeanRec", "MedRec", "PixP75", "PixP90", "PixP95", "EvP90", "EvP95", "Ext>=6mo(%)",
    )
    for _, r in tail_df.iterrows():
        logger.info(
            "%3d | %5d | [%4.2f, %5.2f] | %7.3f | %8.3f | %7.3f | %7.3f | %7.3f | %7.1f | %9.1f | %10.2f%%",
            int(r["bin"]), int(r["n_pixels"]), r["root_tau_min"], r["root_tau_max"],
            r["rec_mean"], r["rec_med_pix"], r["rec_p75_pix"], r["rec_p90_pix"], r["rec_p95_pix"],
            r["ev_p90"], r["ev_p95"], 100.0 * r["ext6_pct_events"],
        )
    # High-memory branch (Bin 4-6, root_tau >= 5.55 mo) Spearman check for upward tail reversal
    hi_df = df_pix[df_pix["root_tau"] >= float(bin_edges[3])]
    for col, lbl in (
        ("sev_rec_mean", "Mean Recovery"),
        ("sev_rec_p90", "Pixel P90 Recovery"),
        ("sev_ext6_frac", "Extreme Lag >=6 mo Frac"),
    ):
        r_hi, p_hi = stats.spearmanr(hi_df["root_tau"], hi_df[col])
        logger.info("  High-memory branch (root_tau >= %.2f mo, n=%d) | %-24s: Spearman rho = %+.4f (p = %.2e)", bin_edges[3], len(hi_df), lbl, r_hi, p_hi)
    logger.info("=" * 112)

    # =========================================================================
    # TEST 2: Covariate-Controlled Multivariate Quadratic Regression (HC3 SE)
    # =========================================================================
    cov_cols = ["mean_vpd", "annual_p", "et_over_p", "sev_dur_mean", "sev_peak_spei_mean"]

    def _run_quad_model(sub_df: pd.DataFrame, y_col: str, label: str) -> Dict[str, Dict[str, float]]:
        tau = sub_df["root_tau"].values
        tau_mean = float(tau.mean())
        tau_c = tau - tau_mean
        cov_z = (sub_df[cov_cols].values - sub_df[cov_cols].values.mean(axis=0)) / sub_df[cov_cols].values.std(axis=0)
        X = np.column_stack([np.ones(len(sub_df)), tau_c, tau_c ** 2, cov_z])
        names = ["intercept", "tau_c", "tau_c2"] + [f"z_{c}" for c in cov_cols]
        res = fit_ols_hc3(sub_df[y_col].values, X, names)
        b1, p1 = res["tau_c"]["coef"], res["tau_c"]["p"]
        b2, p2 = res["tau_c2"]["coef"], res["tau_c2"]["p"]
        vertex = tau_mean - b1 / (2.0 * b2) if abs(b2) > 1e-12 else np.nan
        logger.info(
            "  %-36s (n=%4d, R2=%.3f) | b1(tau)=%+.5f (p=%.2e) | b2(tau^2)=%+.5f (p=%.2e) | vertex=%.2f mo",
            label, int(res["_meta"]["n"]), res["_meta"]["r2"], b1, p1, b2, p2, vertex,
        )
        return res

    logger.info("TEST 2: COVARIATE-CONTROLLED QUADRATIC REGRESSION (HC3 Robust SE)")
    logger.info("  Covariates controlled: VPD (kPa), Annual P (mm), ET/P, Mean Severe Duration (mo), Mean Peak SPEI-3")
    logger.info("-" * 112)
    _run_quad_model(df_pix, "sev_res_mean", "All Veg -> GPP Resistance (mean)")
    reg_rec_mean = _run_quad_model(df_pix, "sev_rec_mean", "All Veg -> GPP Recovery (mean)")
    _run_quad_model(df_pix, "sev_rec_p90", "All Veg -> GPP Recovery (P90)")
    _run_quad_model(df_pix, "sev_ext6_frac", "All Veg -> Extreme Lag >=6 mo Frac")

    df_semi = df_pix[df_pix["annual_p"] < SEMIARID_P_SPLIT]
    df_subh = df_pix[df_pix["annual_p"] >= SEMIARID_P_SPLIT]
    logger.info("-" * 112)
    logger.info("  Climate-Zone Stratification: Semi-arid (P < 450 mm, n=%d) vs. Sub-humid (P >= 450 mm, n=%d)", len(df_semi), len(df_subh))
    _run_quad_model(df_semi, "sev_res_mean", "Semi-arid -> GPP Resistance (mean)")
    reg_semi = _run_quad_model(df_semi, "sev_rec_mean", "Semi-arid -> GPP Recovery (mean)")
    _run_quad_model(df_semi, "sev_rec_p90", "Semi-arid -> GPP Recovery (P90)")
    _run_quad_model(df_subh, "sev_res_mean", "Sub-humid -> GPP Resistance (mean)")
    reg_subh = _run_quad_model(df_subh, "sev_rec_mean", "Sub-humid -> GPP Recovery (mean)")
    _run_quad_model(df_subh, "sev_rec_p90", "Sub-humid -> GPP Recovery (P90)")
    logger.info("=" * 112)

    # =========================================================================
    # TEST 3: Greening + ET Enhancement Amplification Mechanism (2001-2024)
    # =========================================================================
    logger.info("TEST 3: GREENING + ET ENHANCEMENT AMPLIFICATION (2001-2024 LINEAR TRENDS)")
    logger.info("-" * 112)
    gpp_q33, gpp_med_slope, gpp_q67 = [float(x) for x in np.percentile(df_pix["gpp_slope"], [33.33, 50.0, 66.67])]
    df_pix["green_group"] = np.where(
        df_pix["gpp_slope"] >= gpp_q67,
        "Strong Greening (top 33%)",
        np.where(df_pix["gpp_slope"] <= gpp_q33, "Weak Greening (bottom 33%)", "Moderate"),
    )
    df_pix["mem_regime"] = np.where(df_pix["root_tau"] >= 6.0, "High", "Low")

    logger.info(
        "  2001-2024 Trends | GPP slope median = %+.2f g C m-2 yr-2 (Q33=%+.2f, Q67=%+.2f, sig+ = %.1f%%)",
        gpp_med_slope, gpp_q33, gpp_q67,
        100.0 * float(((df_pix["gpp_slope"] > 0) & (df_pix["gpp_p"] < 0.05)).mean()),
    )
    logger.info(
        "  2001-2024 Trends | ERA5-Land ET slope median = %+.2f mm yr-2 (sig+ = %.1f%%; NOTE: ERA5-Land uses static climatological LAI)",
        float(df_pix["et_slope"].median()),
        100.0 * float(((df_pix["et_slope"] > 0) & (df_pix["et_p"] < 0.05)).mean()),
    )

    g_rows = []
    for reg_key, reg_lbl in (("ALL", "All Vegetated"), ("Low", "Low Memory (<6 mo)"), ("High", "High Memory (>=6 mo)")):
        sub = df_pix if reg_key == "ALL" else df_pix[df_pix["mem_regime"] == reg_key]
        g_strong = sub[sub["green_group"] == "Strong Greening (top 33%)"]
        g_weak = sub[sub["green_group"] == "Weak Greening (bottom 33%)"]
        _, p_mw_rec = stats.mannwhitneyu(g_strong["sev_rec_mean"], g_weak["sev_rec_mean"], alternative="two-sided")
        _, p_mw_p90 = stats.mannwhitneyu(g_strong["sev_rec_p90"], g_weak["sev_rec_p90"], alternative="two-sided")
        _, p_mw_ext = stats.mannwhitneyu(g_strong["sev_ext6_frac"], g_weak["sev_ext6_frac"], alternative="two-sided")
        logger.info(
            "  %-20s | Strong(n=%4d) vs Weak(n=%4d) | RecMean: %.3f vs %.3f (p=%.2e) | P90: %.3f vs %.3f (p=%.2e) | Ext>=6mo: %.2f%% vs %.2f%% (p=%.2e)",
            reg_lbl, len(g_strong), len(g_weak),
            g_strong["sev_rec_mean"].mean(), g_weak["sev_rec_mean"].mean(), p_mw_rec,
            g_strong["sev_rec_p90"].mean(), g_weak["sev_rec_p90"].mean(), p_mw_p90,
            100.0 * g_strong["sev_ext6_frac"].mean(), 100.0 * g_weak["sev_ext6_frac"].mean(), p_mw_ext,
        )
        if reg_key in ("Low", "High"):
            for grp_name, gdf in (("Strong Greening (top 33%)", g_strong), ("Weak Greening (bottom 33%)", g_weak)):
                g_rows.append(
                    {
                        "regime": reg_key,
                        "group": grp_name,
                        "n": len(gdf),
                        "rec_mean": float(gdf["sev_rec_mean"].mean()),
                        "rec_se": float(gdf["sev_rec_mean"].std(ddof=1) / np.sqrt(len(gdf))),
                        "rec_p90": float(gdf["sev_rec_p90"].mean()),
                        "ext6_frac": float(gdf["sev_ext6_frac"].mean()),
                    }
                )

    # Covariate-controlled OLS interaction: root_tau * gpp_slope & root_tau * et_slope
    tau_z = (df_pix["root_tau"].values - df_pix["root_tau"].mean()) / df_pix["root_tau"].std()
    et_z = (df_pix["et_slope"].values - df_pix["et_slope"].mean()) / df_pix["et_slope"].std()
    gpp_z = (df_pix["gpp_slope"].values - df_pix["gpp_slope"].mean()) / df_pix["gpp_slope"].std()
    cov_z = (df_pix[cov_cols].values - df_pix[cov_cols].values.mean(axis=0)) / df_pix[cov_cols].values.std(axis=0)
    X_int = np.column_stack([np.ones(len(df_pix)), tau_z, tau_z ** 2, gpp_z, et_z, tau_z * gpp_z, tau_z * et_z, cov_z])
    int_names = ["intercept", "z_tau", "z_tau2", "z_gpp_slope", "z_et_slope", "tau_x_gpp_slope", "tau_x_et_slope"] + [f"z_{c}" for c in cov_cols]
    res_int = fit_ols_hc3(df_pix["sev_rec_mean"].values, X_int, int_names)
    logger.info(
        "  Cov-controlled Interaction OLS (RecMean) | z_gpp_slope=%+.4f (p=%.2e) | z_et_slope=%+.4f (p=%.2e) | tau*gpp_slope=%+.4f (p=%.2e) | tau*et_slope=%+.4f (p=%.2e)",
        res_int["z_gpp_slope"]["coef"], res_int["z_gpp_slope"]["p"],
        res_int["z_et_slope"]["coef"], res_int["z_et_slope"]["p"],
        res_int["tau_x_gpp_slope"]["coef"], res_int["tau_x_gpp_slope"]["p"],
        res_int["tau_x_et_slope"]["coef"], res_int["tau_x_et_slope"]["p"],
    )
    logger.info("=" * 112)

    green_summary = pd.DataFrame(g_rows)
    plot_mechanism_3panel(tail_df, df_pix, cov_cols, reg_rec_mean, reg_semi, reg_subh, green_summary, FIG_PNG, logger)

    ds_in.close()
    ds_met.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
