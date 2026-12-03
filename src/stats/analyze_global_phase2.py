#!/usr/bin/env python3
"""
Phase 2 Global Mechanism & Reviewer-Proof Verification Script.

Reads data/processed/global_phase2_metrics_0p25.nc and executes four core
global statistical tests:
  1. Global Double-Edged Trade-off & Long-Tail Risk (UNEP-compatible drylands
     AI_oudin < 0.65 & pure natural vegetation subset crop_pct <= 20%):
     - 6-quantile binning of ERA5-Land root_tau (mean, median, P90, P95, >=6 GS mo
       extreme lag %, right-censoring %).
     - Multivariate OLS with HC3 robust SEs controlling for 5 covariates
       (mean_vpd, mean_annual_tp, aridity_index_oudin, sev_dur_mean, sev_peak_spei_mean).
  2. Independent Cross-Source Validation (ERA5-Land root_tau vs. GLEAM v4.3a gleam_root_tau):
     - Global & dryland spatial correlations (Spearman rho, Pearson r on raw & log tau).
     - Re-runs 6-bin and 5-covariate HC3 regressions replacing root_tau with gleam_root_tau.
  3. Aridity Gradient x Natural PFT Stratification (crop_pct <= 20%):
     - 4 Natural PFTs (Forest, Shrubland, Savanna, Grassland) x 4 Climate Zones
       (Arid, Semi-arid, Dry sub-humid, Humid) to pinpoint the highest-risk ecological zone.
  4. GLEAM Dynamic Transpiration-Mediated Greening Amplification (crop_pct <= 20%):
     - Controlling for aridity (AI_oudin), PFT fixed effects, and climate/drought covariates,
       tests whether significant greening (gpp_trend > 0, p < 0.05) + rising GLEAM
       transpiration (gleam_et_trend > 0, p < 0.05) amplifies severe-drought long-tail
       recovery lags in high-memory zones.

Outputs:
  - Log: outputs/logs/analyze_global_phase2.log
  - Tables: outputs/tables/global_phase2_*.csv
  - Figure: outputs/figures/global_phase2_core_diag.png (600 dpi) & .pdf
"""

from __future__ import annotations

import logging
import resource
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import netCDF4 as nc4
import numpy as np
import pandas as pd
from scipy import stats

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
METRICS_NC = PROJECT_ROOT / "data" / "processed" / "global_phase2_metrics_0p25.nc"
LOG_PATH = PROJECT_ROOT / "outputs" / "logs" / "analyze_global_phase2.log"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
FIG_PNG = FIG_DIR / "global_phase2_core_diag.png"
FIG_PDF = FIG_DIR / "global_phase2_core_diag.pdf"

AI_DRYLAND_THRESH = 0.65
CROP_NATURAL_MAX = 20.0
MIN_ANNUAL_GPP = 150.0
TAU_CAP_MONTHS = 36.0  # Cap extreme permafrost/r1->1 outliers (>3 yr) for stable linear OLS

PFT_LABELS = {
    1: "Forest",
    2: "Shrubland",
    3: "Savanna",
    4: "Grassland",
}

CLIMATE_ZONES = [
    ("Arid", 0.0, 0.20),
    ("Semi-arid", 0.20, 0.50),
    ("Dry sub-humid", 0.50, 0.65),
    ("Humid", 0.65, np.inf),
]

COV_COLS = [
    "mean_vpd",
    "mean_annual_tp",
    "aridity_index_oudin",
    "sev_dur_mean",
    "sev_peak_spei_mean",
]


def setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("analyze_global_phase2")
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
    if np.ma.isMaskedArray(raw):
        return np.ma.filled(raw, np.nan).astype(np.float64)
    return np.asarray(raw, dtype=np.float64)


def fit_ols_hc3(y: np.ndarray, X: np.ndarray, col_names: List[str]) -> Dict[str, Dict[str, float]]:
    """OLS with HC3 heteroskedasticity-robust standard errors."""
    n, k = X.shape
    if n <= k + 5:
        return {"_meta": {"r2": np.nan, "adj_r2": np.nan, "n": float(n)}}
    xtx_inv = np.linalg.pinv(X.T @ X)
    beta = xtx_inv @ (X.T @ y)
    resid = y - X @ beta
    h = np.sum((X @ xtx_inv) * X, axis=1)
    scale = (resid / np.maximum(1.0 - h, 1e-6)) ** 2
    meat = X.T @ (X * scale[:, None])
    cov_hc3 = xtx_inv @ meat @ xtx_inv
    se = np.sqrt(np.maximum(np.diag(cov_hc3), 1e-18))
    t_vals = beta / se
    p_vals = 2.0 * stats.t.sf(np.abs(t_vals), df=n - k)

    ss_res = float(np.sum(resid * resid))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / (n - k) if np.isfinite(r2) else np.nan

    res: Dict[str, Dict[str, float]] = {}
    for name, b, s, t, p in zip(col_names, beta, se, t_vals, p_vals):
        res[name] = {"coef": float(b), "se": float(s), "t": float(t), "p": float(p)}
    res["_meta"] = {"r2": float(r2), "adj_r2": float(adj_r2), "n": float(n)}
    return res


def build_6bin_table(df: pd.DataFrame, tau_col: str) -> pd.DataFrame:
    """Compute 6-quantile bin summary for severe & mild drought resistance/recovery/long-tail risk."""
    sub = df.dropna(subset=[tau_col, "sev_res_mean", "sev_rec_mean", "sev_rec_p90", "sev_ext6_frac"]).copy()
    sub["bin6"] = pd.qcut(sub[tau_col], q=6, labels=False, duplicates="drop")
    rows = []
    for b_id, g in sub.groupby("bin6"):
        n = len(g)
        rows.append(
            {
                "bin": int(b_id) + 1,
                "n_pixels": int(n),
                "tau_min": float(g[tau_col].min()),
                "tau_max": float(g[tau_col].max()),
                "tau_mean": float(g[tau_col].mean()),
                "tau_median": float(g[tau_col].median()),
                "sev_res_mean": float(g["sev_res_mean"].mean()),
                "sev_res_se": float(g["sev_res_mean"].std(ddof=1) / np.sqrt(n)),
                "sev_rec_mean": float(g["sev_rec_mean"].mean()),
                "sev_rec_se": float(g["sev_rec_mean"].std(ddof=1) / np.sqrt(n)),
                "sev_rec_median": float(g["sev_rec_med"].median()),
                "sev_rec_p75_mean": float(g["sev_rec_p75"].mean()),
                "sev_rec_p90_mean": float(g["sev_rec_p90"].mean()),
                "sev_rec_p90_se": float(g["sev_rec_p90"].std(ddof=1) / np.sqrt(n)),
                "sev_rec_p95_mean": float(g["sev_rec_p95"].mean()),
                "sev_ext6_pct": float(100.0 * g["sev_ext6_frac"].mean()),
                "sev_ext6_se_pct": float(100.0 * g["sev_ext6_frac"].std(ddof=1) / np.sqrt(n)),
                "sev_cens_pct": float(100.0 * g["sev_cens_frac"].mean()),
                "mild_res_mean": float(g["mild_res_mean"].mean()),
                "mild_rec_mean": float(g["mild_rec_mean"].mean()),
                "mild_ext6_pct": float(100.0 * g["mild_ext6_frac"].mean()),
            }
        )
    return pd.DataFrame(rows)


def run_hc3_suite(
    df: pd.DataFrame,
    tau_col: str,
    subset_name: str,
    y_targets: List[str],
    cov_cols: List[str],
    extra_dummies: Optional[np.ndarray] = None,
    extra_names: Optional[List[str]] = None,
) -> List[Dict[str, object]]:
    """Run standardized linear + quadratic HC3 models controlling for covariates."""
    req_cols = [tau_col] + y_targets + cov_cols
    sub = df.dropna(subset=req_cols).copy()
    sub = sub[(sub[tau_col] > 0.0) & (sub[tau_col] <= TAU_CAP_MONTHS)]
    if len(sub) < 50:
        return []

    tau = sub[tau_col].values
    tau_c = tau - tau.mean()
    tau_z = tau_c / max(tau.std(ddof=1), 1e-9)
    log_tau = np.log(tau)
    log_tau_c = log_tau - log_tau.mean()

    cov_mat = sub[cov_cols].values
    cov_c = cov_mat - cov_mat.mean(axis=0, keepdims=True)
    cov_z = cov_c / np.maximum(cov_mat.std(axis=0, ddof=1, keepdims=True), 1e-9)

    results: List[Dict[str, object]] = []
    for y_col in y_targets:
        y = sub[y_col].values

        # Model 1: Linear in tau (months) + 5 covariates
        X_lin = np.column_stack([np.ones(len(sub)), tau_c, cov_z])
        names_lin = ["intercept", "tau_c"] + cov_cols
        if extra_dummies is not None and extra_names is not None:
            X_lin = np.column_stack([X_lin, extra_dummies])
            names_lin = names_lin + extra_names
        r_lin = fit_ols_hc3(y, X_lin, names_lin)

        # Model 2: Quadratic in tau (months) + 5 covariates
        X_q = np.column_stack([np.ones(len(sub)), tau_c, tau_c ** 2, cov_z])
        names_q = ["intercept", "tau_c", "tau_c2"] + cov_cols
        if extra_dummies is not None and extra_names is not None:
            X_q = np.column_stack([X_q, extra_dummies])
            names_q = names_q + extra_names
        r_q = fit_ols_hc3(y, X_q, names_q)

        # Model 3: Linear in ln(tau) + 5 covariates (scale-invariant robustness check)
        X_log = np.column_stack([np.ones(len(sub)), log_tau_c, cov_z])
        names_log = ["intercept", "log_tau_c"] + cov_cols
        r_log = fit_ols_hc3(y, X_log, names_log)

        # Also compute standardized beta (per 1 SD of tau)
        X_z = np.column_stack([np.ones(len(sub)), tau_z, cov_z])
        r_z = fit_ols_hc3(y, X_z, ["intercept", "tau_z"] + cov_cols)

        results.append(
            {
                "subset": subset_name,
                "tau_var": tau_col,
                "target": y_col,
                "n": int(r_lin["_meta"]["n"]),
                "beta_tau_lin": r_lin["tau_c"]["coef"],
                "se_tau_lin": r_lin["tau_c"]["se"],
                "t_tau_lin": r_lin["tau_c"]["t"],
                "p_tau_lin": r_lin["tau_c"]["p"],
                "beta_tau_1sd": r_z["tau_z"]["coef"],
                "beta_log_tau": r_log["log_tau_c"]["coef"],
                "p_log_tau": r_log["log_tau_c"]["p"],
                "beta_tau_q1": r_q["tau_c"]["coef"],
                "p_tau_q1": r_q["tau_c"]["p"],
                "beta_tau_q2": r_q["tau_c2"]["coef"],
                "p_tau_q2": r_q["tau_c2"]["p"],
                "r2_lin": r_lin["_meta"]["r2"],
                "r2_quad": r_q["_meta"]["r2"],
            }
        )
    return results


# ---------------------------------------------------------------------------
# Publication Figure (2x2 Global Core Diagnostics)
# ---------------------------------------------------------------------------
def plot_global_4panel(
    bins_era5_nat: pd.DataFrame,
    bins_gleam_nat: pd.DataFrame,
    strat_df: pd.DataFrame,
    green_df: pd.DataFrame,
    cross_corr: Dict[str, float],
    hc3_summary: Dict[str, Dict[str, float]],
    out_png: Path,
    out_pdf: Path,
    logger: logging.Logger,
) -> None:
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

    c_teal = "#4A6E7D"
    c_terra = "#B06558"
    c_ochre = "#C0985B"
    c_sage = "#6E927E"
    c_slate = "#7C8C9B"

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 10.2), dpi=150)
    plt.subplots_adjust(left=0.07, right=0.93, top=0.93, bottom=0.08, wspace=0.32, hspace=0.32)

    def _fmt_p(p: float) -> str:
        return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"

    # --- Panel (a): ERA5-Land root_tau 6-bin Double-Edged Trade-off (UNEP Natural Drylands) ---
    ax = axes[0, 0]
    x = bins_era5_nat["tau_mean"].values
    ax.errorbar(
        x, bins_era5_nat["sev_rec_p90_mean"], yerr=1.96 * bins_era5_nat["sev_rec_p90_se"],
        fmt="s-", color=c_terra, linewidth=1.8, markersize=5.5, capsize=3, label="P90 recovery (GS mo)"
    )
    ax.errorbar(
        x, bins_era5_nat["sev_rec_mean"], yerr=1.96 * bins_era5_nat["sev_rec_se"],
        fmt="o-", color=c_teal, linewidth=1.8, markersize=5.5, capsize=3, label="Mean recovery (GS mo)"
    )
    ax.set_title("(a) ERA5-Land Memory vs. Severe Drought Long-Tail Risk", fontsize=11.0, fontweight="bold", loc="left", pad=8)
    ax.set_xlabel("ERA5-Land root-zone memory (months)", fontsize=9.5)
    ax.set_ylabel("Recovery time (active GS months)", fontsize=9.5)
    ax.tick_params(labelsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.grid(True, linestyle=":", linewidth=0.5, color="#C8C6C0", alpha=0.7)

    ax2 = ax.twinx()
    ax2.errorbar(
        x, bins_era5_nat["sev_ext6_pct"], yerr=1.96 * bins_era5_nat["sev_ext6_se_pct"],
        fmt="D--", color=c_ochre, linewidth=1.6, markersize=5.0, capsize=2.5, label="Extreme lag >=6 GS mo (%)"
    )
    ax2.set_ylabel("Extreme lag >= 6 GS months (%)", fontsize=9.0, color=c_ochre)
    ax2.tick_params(axis="y", labelcolor=c_ochre, labelsize=8.5)
    ax2.spines["top"].set_visible(False)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, facecolor="#F7F5F0", edgecolor="#C5C2BA", fontsize=7.8)

    era_res = hc3_summary.get("era5_nat_res", {})
    era_p90 = hc3_summary.get("era5_nat_p90", {})
    if era_res and era_p90:
        note_a = (
            f"UNEP Natural Drylands (HC3, 5 covs):\n"
            f"Resistance slope: {era_res['beta_tau_lin']:+.4f} ({_fmt_p(era_res['p_tau_lin'])})\n"
            f"P90 recovery slope: {era_p90['beta_tau_lin']:+.4f} ({_fmt_p(era_p90['p_tau_lin'])})"
        )
        ax.text(
            0.97, 0.05, note_a, transform=ax.transAxes, fontsize=7.8,
            ha="right", va="bottom",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#F7F5F0", edgecolor="#C5C2BA", alpha=0.92),
        )

    # --- Panel (b): Independent GLEAM v4.3a Cross-Validation ---
    ax = axes[0, 1]
    xg = bins_gleam_nat["tau_mean"].values
    ax.errorbar(
        xg, bins_gleam_nat["sev_rec_p90_mean"], yerr=1.96 * bins_gleam_nat["sev_rec_p90_se"],
        fmt="s-", color=c_terra, linewidth=1.8, markersize=5.5, capsize=3, label="P90 recovery (GS mo)"
    )
    ax.errorbar(
        xg, bins_gleam_nat["sev_rec_mean"], yerr=1.96 * bins_gleam_nat["sev_rec_se"],
        fmt="o-", color=c_sage, linewidth=1.8, markersize=5.5, capsize=3, label="Mean recovery (GS mo)"
    )
    ax.set_title("(b) GLEAM v4.3a Independent Memory Cross-Validation", fontsize=11.0, fontweight="bold", loc="left", pad=8)
    ax.set_xlabel("GLEAM v4.3a root-zone memory (months)", fontsize=9.5)
    ax.set_ylabel("Recovery time (active GS months)", fontsize=9.5)
    ax.tick_params(labelsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.grid(True, linestyle=":", linewidth=0.5, color="#C8C6C0", alpha=0.7)

    ax2b = ax.twinx()
    ax2b.errorbar(
        xg, bins_gleam_nat["sev_ext6_pct"], yerr=1.96 * bins_gleam_nat["sev_ext6_se_pct"],
        fmt="D--", color=c_ochre, linewidth=1.6, markersize=5.0, capsize=2.5, label="Extreme lag >=6 GS mo (%)"
    )
    ax2b.set_ylabel("Extreme lag >= 6 GS months (%)", fontsize=9.0, color=c_ochre)
    ax2b.tick_params(axis="y", labelcolor=c_ochre, labelsize=8.5)
    ax2b.spines["top"].set_visible(False)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2b.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, facecolor="#F7F5F0", edgecolor="#C5C2BA", fontsize=7.8)

    gl_res = hc3_summary.get("gleam_nat_res", {})
    gl_p90 = hc3_summary.get("gleam_nat_p90", {})
    if gl_res and gl_p90:
        note_b = (
            f"ERA5 vs GLEAM Spearman rho = {cross_corr.get('global_spearman', np.nan):.3f}\n"
            f"Resistance slope: {gl_res['beta_tau_lin']:+.4f} ({_fmt_p(gl_res['p_tau_lin'])})\n"
            f"P90 recovery slope: {gl_p90['beta_tau_lin']:+.4f} ({_fmt_p(gl_p90['p_tau_lin'])})"
        )
        ax.text(
            0.97, 0.05, note_b, transform=ax.transAxes, fontsize=7.8,
            ha="right", va="bottom",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#F7F5F0", edgecolor="#C5C2BA", alpha=0.92),
        )

    # --- Panel (c): Aridity x PFT Heatmap of Covariate-Controlled P90 Recovery Slope ---
    ax = axes[1, 0]
    cz_order = [z[0] for z in CLIMATE_ZONES]
    pft_order = ["Forest", "Shrubland", "Savanna", "Grassland"]
    cross_df = strat_df[strat_df["stratum_type"] == "Aridity_x_PFT"]
    mat_val = np.full((len(cz_order), len(pft_order)), np.nan)
    mat_p = np.full((len(cz_order), len(pft_order)), np.nan)
    mat_ext = np.full((len(cz_order), len(pft_order)), np.nan)

    for r_i, cz in enumerate(cz_order):
        for c_i, pft in enumerate(pft_order):
            hit = cross_df[(cross_df["climate_zone"] == cz) & (cross_df["pft"] == pft)]
            if len(hit) == 1:
                mat_val[r_i, c_i] = float(hit["beta_p90_tau"].iloc[0])
                mat_p[r_i, c_i] = float(hit["p_p90_tau"].iloc[0])
                mat_ext[r_i, c_i] = float(hit["sev_ext6_pct"].iloc[0])

    morandi_div = LinearSegmentedColormap.from_list(
        "morandi_heat", ["#4A6E8A", "#93AEC0", "#F3EFEA", "#D49B8B", "#A85D51"]
    )
    lim = float(np.nanmax(np.abs(mat_val))) if np.isfinite(mat_val).any() else 0.1
    lim = max(lim, 0.05)
    im = ax.imshow(mat_val, cmap=morandi_div, vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(np.arange(len(pft_order)))
    ax.set_xticklabels(pft_order, fontsize=9.0)
    ax.set_yticks(np.arange(len(cz_order)))
    ax.set_yticklabels(cz_order, fontsize=9.0)
    ax.set_title("(c) Aridity x PFT: P90 Recovery Lag Sensitivity to Memory", fontsize=11.0, fontweight="bold", loc="left", pad=8)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("HC3 P90 recovery slope (GS mo / mo tau)", fontsize=8.5)
    cb.ax.tick_params(labelsize=8.0)

    for r_i in range(len(cz_order)):
        for c_i in range(len(pft_order)):
            v = mat_val[r_i, c_i]
            pv = mat_p[r_i, c_i]
            ex = mat_ext[r_i, c_i]
            if np.isfinite(v):
                sig = "***" if pv < 0.001 else ("**" if pv < 0.01 else ("*" if pv < 0.05 else ""))
                txt_col = "#FFFFFF" if abs(v) > 0.6 * lim else "#22252A"
                ax.text(
                    c_i, r_i, f"{v:+.3f}{sig}\n(ext6: {ex:.1f}%)",
                    ha="center", va="center", fontsize=8.0, color=txt_col, fontweight="bold" if sig else "normal",
                )
            else:
                ax.text(c_i, r_i, "n<50", ha="center", va="center", fontsize=8.0, color="#777777")

    # --- Panel (d): GLEAM Transpiration-Mediated Greening Amplification ---
    ax = axes[1, 1]
    regimes = ["Low memory\n(< median)", "High memory\n(>= median)"]
    x_pos = np.arange(len(regimes))
    width = 0.34

    sub_g = green_df[green_df["domain"] == "UNEP_Natural_Drylands"]
    g_base = sub_g[sub_g["group"] == "Other / Non-rising"].set_index("regime")
    g_amp = sub_g[sub_g["group"] == "Sig. Greening + Rising GLEAM Et"].set_index("regime")

    y_b = [g_base.loc["Low", "sev_rec_p90_mean"], g_base.loc["High", "sev_rec_p90_mean"]]
    se_b = [1.96 * g_base.loc["Low", "sev_rec_p90_se"], 1.96 * g_base.loc["High", "sev_rec_p90_se"]]
    y_a = [g_amp.loc["Low", "sev_rec_p90_mean"], g_amp.loc["High", "sev_rec_p90_mean"]]
    se_a = [1.96 * g_amp.loc["Low", "sev_rec_p90_se"], 1.96 * g_amp.loc["High", "sev_rec_p90_se"]]

    ax.bar(x_pos - width / 2, y_b, width, yerr=se_b, capsize=3.5, color=c_slate, alpha=0.88, edgecolor="#3F474E", linewidth=0.6, label="Other / Non-rising baseline")
    ax.bar(x_pos + width / 2, y_a, width, yerr=se_a, capsize=3.5, color=c_terra, alpha=0.88, edgecolor="#3F474E", linewidth=0.6, label="Sig. greening + rising GLEAM Et")

    for idx, rk in enumerate(("Low", "High")):
        eb = g_base.loc[rk, "sev_ext6_pct"]
        ea = g_amp.loc[rk, "sev_ext6_pct"]
        ax.text(x_pos[idx] - width / 2, y_b[idx] + se_b[idx] + 0.08, f"{y_b[idx]:.2f}\n({eb:.1f}%)", ha="center", va="bottom", fontsize=8.0)
        ax.text(x_pos[idx] + width / 2, y_a[idx] + se_a[idx] + 0.08, f"{y_a[idx]:.2f}\n({ea:.1f}%)", ha="center", va="bottom", fontsize=8.0)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(regimes, fontsize=9.0)
    ax.set_ylim(0, max(y_b + y_a) * 1.32)
    ax.set_title("(d) Greening & GLEAM Transpiration Amplification (Natural Drylands)", fontsize=11.0, fontweight="bold", loc="left", pad=8)
    ax.set_ylabel("Severe drought P90 recovery (active GS months)", fontsize=9.5)
    ax.tick_params(labelsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", linestyle=":", linewidth=0.5, color="#C8C6C0", alpha=0.7)
    ax.legend(loc="upper left", frameon=True, facecolor="#F7F5F0", edgecolor="#C5C2BA", fontsize=7.8)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight")
    fig.savefig(out_png, format="png", dpi=600, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved global 4-panel diagnostic figure: %s (600 dpi) and %s", out_png, out_pdf)


# ---------------------------------------------------------------------------
# Main Analysis Pipeline
# ---------------------------------------------------------------------------
def main() -> int:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(LOG_PATH)

    logger.info("Starting Phase 2 Global Mechanism & Reviewer-Proof Verification")
    logger.info("Reading metrics dataset: %s", METRICS_NC)

    with nc4.Dataset(METRICS_NC, mode="r") as ds:
        lats = np.asarray(ds.variables["lat"][:], dtype=np.float64)
        lons = np.asarray(ds.variables["lon"][:], dtype=np.float64)
        cos_lat_2d = np.broadcast_to(np.cos(np.deg2rad(lats))[:, None], (len(lats), len(lons)))

        ai_oud = _read_2d(ds, "aridity_index_oudin")
        dry_oud = _read_2d(ds, "dryland_mask_oudin")
        mean_gpp = _read_2d(ds, "mean_annual_gpp")

        # Area-weighted UNEP dryland check
        valid_land = np.isfinite(ai_oud)
        area_land = float(cos_lat_2d[valid_land].sum())
        area_dry = float(cos_lat_2d[valid_land & (ai_oud < AI_DRYLAND_THRESH)].sum())
        logger.info(
            "UNEP Oudin Dryland Coverage | Pixel fraction=%.2f%% (%d/%d) | Cosine-lat Area-Weighted=%.2f%%",
            100.0 * float((valid_land & (ai_oud < AI_DRYLAND_THRESH)).sum()) / max(1, int(valid_land.sum())),
            int((valid_land & (ai_oud < AI_DRYLAND_THRESH)).sum()),
            int(valid_land.sum()),
            100.0 * area_dry / max(area_land, 1e-9),
        )

        # Build pixel-level DataFrame strictly over vegetated pixels (GPP >= 150)
        veg_mask = np.isfinite(mean_gpp) & (mean_gpp >= MIN_ANNUAL_GPP)
        vr, vc = np.where(veg_mask)

        cols_to_load = [
            "shallow_tau", "root_tau", "root_tau_exp6", "root_exp6_r2", "deep4_tau", "gleam_root_tau",
            "active_gs_months",
            "mild_n_events", "mild_res_mean", "mild_rec_mean", "mild_rec_med", "mild_rec_p90", "mild_ext6_frac", "mild_cens_frac",
            "sev_n_events", "sev_res_mean", "sev_rec_mean", "sev_rec_med", "sev_rec_p75", "sev_rec_p90", "sev_rec_p95",
            "sev_ext6_frac", "sev_cens_frac", "sev_dur_mean", "sev_peak_spei_mean",
            "aridity_index_oudin", "mean_annual_pet_oudin", "mean_vpd", "mean_annual_tp", "mean_annual_gpp",
            "gpp_trend", "gpp_trend_p", "gleam_et_trend", "gleam_et_trend_p", "gleam_e_trend", "gleam_e_trend_p",
            "igbp_mode", "crop_pct", "pft_group", "cropland_mask",
        ]
        data_dict: Dict[str, np.ndarray] = {
            "lat": lats[vr],
            "lon": lons[vc],
            "cos_lat": cos_lat_2d[vr, vc],
        }
        for c in cols_to_load:
            data_dict[c] = _read_2d(ds, c)[vr, vc]

    df = pd.DataFrame(data_dict)
    df["pft_int"] = np.where(np.isfinite(df["pft_group"]), np.rint(df["pft_group"]), -1).astype(int)
    df["pft_name"] = df["pft_int"].map(PFT_LABELS).fillna("Other")
    df["is_dryland"] = np.isfinite(df["aridity_index_oudin"]) & (df["aridity_index_oudin"] < AI_DRYLAND_THRESH)
    df["is_natural"] = np.isfinite(df["crop_pct"]) & (df["crop_pct"] <= CROP_NATURAL_MAX)

    def _assign_cz(ai: float) -> str:
        if not np.isfinite(ai):
            return "Unknown"
        for name, lo, hi in CLIMATE_ZONES:
            if lo <= ai < hi:
                return name
        return "Humid"

    df["climate_zone"] = [_assign_cz(v) for v in df["aridity_index_oudin"].values]

    df_dry = df[df["is_dryland"]].copy()
    df_dry_nat = df[df["is_dryland"] & df["is_natural"]].copy()
    df_nat = df[df["is_natural"]].copy()

    logger.info(
        "Sample Sizes (Vegetated GPP>=150) | Global=%d | Global Natural=%d | UNEP Dryland=%d | UNEP Natural Dryland=%d",
        len(df), len(df_nat), len(df_dry), len(df_dry_nat),
    )

    # =========================================================================
    # TEST 1: Global Double-Edged Trade-off & Long-Tail Risk (UNEP Drylands)
    # =========================================================================
    logger.info("=" * 100)
    logger.info("TEST 1: GLOBAL DOUBLE-EDGED TRADE-OFF & LONG-TAIL RISK (ERA5-Land root_tau)")
    logger.info("-" * 100)

    bins_dry = build_6bin_table(df_dry, "root_tau")
    bins_dry_nat = build_6bin_table(df_dry_nat, "root_tau")
    bins_dry.to_csv(TABLE_DIR / "global_phase2_root_tau_bins_dryland.csv", index=False)
    bins_dry_nat.to_csv(TABLE_DIR / "global_phase2_root_tau_bins_dryland_natural.csv", index=False)

    for label, bdf in (("UNEP Drylands (All Veg)", bins_dry), ("UNEP Natural Drylands (crop<=20%)", bins_dry_nat)):
        logger.info("[%s] 6-Quantile root_tau Bins (Severe/Prolonged Droughts):", label)
        for _, r in bdf.iterrows():
            logger.info(
                "  Bin %d (n=%5d, tau=%.2f [%.2f..%.2f]) | Res=%+.3f | RecMean=%.2f | RecMed=%.2f | P90=%.2f | P95=%.2f | Ext6=%.1f%% | Cens=%.1f%%",
                int(r["bin"]), int(r["n_pixels"]), r["tau_mean"], r["tau_min"], r["tau_max"],
                r["sev_res_mean"], r["sev_rec_mean"], r["sev_rec_median"], r["sev_rec_p90_mean"],
                r["sev_rec_p95_mean"], r["sev_ext6_pct"], r["sev_cens_pct"],
            )

    y_targets = ["sev_res_mean", "sev_rec_mean", "sev_rec_p90", "sev_ext6_frac"]
    hc3_rows: List[Dict[str, object]] = []
    hc3_rows.extend(run_hc3_suite(df_dry, "root_tau", "UNEP_Drylands", y_targets, COV_COLS))
    hc3_rows.extend(run_hc3_suite(df_dry_nat, "root_tau", "UNEP_Natural_Drylands", y_targets, COV_COLS))
    hc3_rows.extend(run_hc3_suite(df_nat, "root_tau", "Global_Natural_All", y_targets, COV_COLS))

    # =========================================================================
    # TEST 2: ERA5-Land vs. GLEAM v4.3a Independent Cross-Validation
    # =========================================================================
    logger.info("=" * 100)
    logger.info("TEST 2: INDEPENDENT CROSS-VALIDATION (ERA5-Land root_tau vs. GLEAM v4.3a gleam_root_tau)")
    logger.info("-" * 100)

    cross_corr: Dict[str, float] = {}
    for s_name, s_df, key_p in (
        ("Global Vegetated", df, "global"),
        ("UNEP Drylands", df_dry, "dry"),
        ("UNEP Natural Drylands", df_dry_nat, "dry_nat"),
    ):
        m = np.isfinite(s_df["root_tau"]) & np.isfinite(s_df["gleam_root_tau"]) & (s_df["root_tau"] > 0) & (s_df["gleam_root_tau"] > 0)
        a = s_df.loc[m, "root_tau"].values
        b = s_df.loc[m, "gleam_root_tau"].values
        rs, ps = stats.spearmanr(a, b)
        rp_log, pp_log = stats.pearsonr(np.log(a), np.log(b))
        # Also Pearson on capped <= 36 mo
        mc = (a <= TAU_CAP_MONTHS) & (b <= TAU_CAP_MONTHS)
        rp_cap, pp_cap = stats.pearsonr(a[mc], b[mc])
        cross_corr[f"{key_p}_spearman"] = float(rs)
        logger.info(
            "Spatial Consistency [%s] (n=%d) | Spearman rho=%.4f (p=%.2e) | Pearson ln(tau) r=%.4f (p=%.2e) | Pearson (<=36m) r=%.4f (p=%.2e)",
            s_name, int(m.sum()), rs, ps, rp_log, pp_log, rp_cap, pp_cap,
        )

    bins_gleam_nat = build_6bin_table(df_dry_nat, "gleam_root_tau")
    bins_gleam_nat.to_csv(TABLE_DIR / "global_phase2_gleam_tau_bins_dryland_natural.csv", index=False)
    logger.info("[UNEP Natural Drylands] 6-Quantile gleam_root_tau Bins (Severe/Prolonged Droughts):")
    for _, r in bins_gleam_nat.iterrows():
        logger.info(
            "  Bin %d (n=%5d, g_tau=%.2f [%.2f..%.2f]) | Res=%+.3f | RecMean=%.2f | RecMed=%.2f | P90=%.2f | P95=%.2f | Ext6=%.1f%%",
            int(r["bin"]), int(r["n_pixels"]), r["tau_mean"], r["tau_min"], r["tau_max"],
            r["sev_res_mean"], r["sev_rec_mean"], r["sev_rec_median"], r["sev_rec_p90_mean"],
            r["sev_rec_p95_mean"], r["sev_ext6_pct"],
        )

    hc3_rows.extend(run_hc3_suite(df_dry, "gleam_root_tau", "UNEP_Drylands", y_targets, COV_COLS))
    hc3_rows.extend(run_hc3_suite(df_dry_nat, "gleam_root_tau", "UNEP_Natural_Drylands", y_targets, COV_COLS))

    hc3_df = pd.DataFrame(hc3_rows)
    hc3_df.to_csv(TABLE_DIR / "global_phase2_hc3_regressions.csv", index=False)

    logger.info("HC3 5-Covariate Robust Regression Summary (Linear & Quadratic):")
    for _, r in hc3_df.iterrows():
        logger.info(
            "  %-22s | %-14s | %-14s | n=%6d | lin=%+.4f (p=%.2e) | 1SD=%+.4f | log=%+.4f (p=%.2e) | quad_b2=%+.5f (p=%.2e) | R2=%.3f",
            r["subset"], r["tau_var"], r["target"], int(r["n"]),
            r["beta_tau_lin"], r["p_tau_lin"], r["beta_tau_1sd"],
            r["beta_log_tau"], r["p_log_tau"], r["beta_tau_q2"], r["p_tau_q2"], r["r2_lin"],
        )

    # Extract key HC3 records for figure annotations
    hc3_summary: Dict[str, Dict[str, float]] = {}
    for key, sub_n, tv, tg in (
        ("era5_nat_res", "UNEP_Natural_Drylands", "root_tau", "sev_res_mean"),
        ("era5_nat_p90", "UNEP_Natural_Drylands", "root_tau", "sev_rec_p90"),
        ("gleam_nat_res", "UNEP_Natural_Drylands", "gleam_root_tau", "sev_res_mean"),
        ("gleam_nat_p90", "UNEP_Natural_Drylands", "gleam_root_tau", "sev_rec_p90"),
    ):
        hit = hc3_df[(hc3_df["subset"] == sub_n) & (hc3_df["tau_var"] == tv) & (hc3_df["target"] == tg)]
        if len(hit) == 1:
            hc3_summary[key] = hit.iloc[0].to_dict()

    # =========================================================================
    # TEST 3: Aridity Gradient x Natural PFT Stratification (crop_pct <= 20%)
    # =========================================================================
    logger.info("=" * 100)
    logger.info("TEST 3: ARIDITY GRADIENT x NATURAL PFT STRATIFICATION (crop_pct <= 20%%)")
    logger.info("-" * 100)

    strat_rows: List[Dict[str, object]] = []

    def _eval_stratum(sub_s: pd.DataFrame, stype: str, cz_lbl: str, pft_lbl: str) -> None:
        req = ["root_tau", "sev_res_mean", "sev_rec_mean", "sev_rec_p90", "sev_ext6_frac"] + COV_COLS
        s = sub_s.dropna(subset=req)
        s = s[(s["root_tau"] > 0.0) & (s["root_tau"] <= TAU_CAP_MONTHS)]
        if len(s) < 50:
            return
        r_res = run_hc3_suite(s, "root_tau", f"{cz_lbl}_{pft_lbl}", ["sev_res_mean"], COV_COLS)[0]
        r_rec = run_hc3_suite(s, "root_tau", f"{cz_lbl}_{pft_lbl}", ["sev_rec_mean"], COV_COLS)[0]
        r_p90 = run_hc3_suite(s, "root_tau", f"{cz_lbl}_{pft_lbl}", ["sev_rec_p90"], COV_COLS)[0]
        r_ex6 = run_hc3_suite(s, "root_tau", f"{cz_lbl}_{pft_lbl}", ["sev_ext6_frac"], COV_COLS)[0]
        strat_rows.append(
            {
                "stratum_type": stype,
                "climate_zone": cz_lbl,
                "pft": pft_lbl,
                "n_pixels": int(len(s)),
                "root_tau_median": float(s["root_tau"].median()),
                "sev_res_mean": float(s["sev_res_mean"].mean()),
                "sev_rec_mean": float(s["sev_rec_mean"].mean()),
                "sev_rec_p90_mean": float(s["sev_rec_p90"].mean()),
                "sev_ext6_pct": float(100.0 * s["sev_ext6_frac"].mean()),
                "beta_res_tau": r_res["beta_tau_lin"],
                "p_res_tau": r_res["p_tau_lin"],
                "beta_rec_tau": r_rec["beta_tau_lin"],
                "p_rec_tau": r_rec["p_tau_lin"],
                "beta_p90_tau": r_p90["beta_tau_lin"],
                "p_p90_tau": r_p90["p_tau_lin"],
                "beta_ext6_tau": r_ex6["beta_tau_lin"],
                "p_ext6_tau": r_ex6["p_tau_lin"],
            }
        )

    # 3a. By Natural PFT (within UNEP Natural Drylands & Global Natural)
    for pft_name in ("Forest", "Shrubland", "Savanna", "Grassland"):
        _eval_stratum(df_dry_nat[df_dry_nat["pft_name"] == pft_name], "PFT_Dryland", "UNEP_Dryland", pft_name)
        _eval_stratum(df_nat[df_nat["pft_name"] == pft_name], "PFT_Global", "Global_Natural", pft_name)

    # 3b. By Climate Zone (Natural Vegetation, PFT 1-4)
    df_nat_pft4 = df_nat[df_nat["pft_int"].isin([1, 2, 3, 4])].copy()
    for cz_name, _, _ in CLIMATE_ZONES:
        _eval_stratum(df_nat_pft4[df_nat_pft4["climate_zone"] == cz_name], "Climate_Zone", cz_name, "All_Natural_PFT")

    # 3c. 4 x 4 Aridity x PFT Cross-Stratification
    for cz_name, _, _ in CLIMATE_ZONES:
        for pft_name in ("Forest", "Shrubland", "Savanna", "Grassland"):
            _eval_stratum(
                df_nat_pft4[(df_nat_pft4["climate_zone"] == cz_name) & (df_nat_pft4["pft_name"] == pft_name)],
                "Aridity_x_PFT", cz_name, pft_name,
            )

    strat_df = pd.DataFrame(strat_rows)
    strat_df.to_csv(TABLE_DIR / "global_phase2_aridity_pft_stratification.csv", index=False)

    for stype in ("PFT_Dryland", "Climate_Zone", "Aridity_x_PFT"):
        logger.info("--- Stratification: %s ---", stype)
        for _, r in strat_df[strat_df["stratum_type"] == stype].iterrows():
            logger.info(
                "  %-14s | %-15s | n=%6d | tau_med=%5.2f | P90=%4.2f | Ext6=%5.1f%% | beta_res=%+.4f (p=%.1e) | beta_p90=%+.4f (p=%.1e) | beta_ext6=%+.4f (p=%.1e)",
                r["climate_zone"], r["pft"], int(r["n_pixels"]), r["root_tau_median"],
                r["sev_rec_p90_mean"], r["sev_ext6_pct"],
                r["beta_res_tau"], r["p_res_tau"], r["beta_p90_tau"], r["p_p90_tau"], r["beta_ext6_tau"], r["p_ext6_tau"],
            )

    # =========================================================================
    # TEST 4: GLEAM Dynamic Transpiration-Mediated Greening Amplification
    # =========================================================================
    logger.info("=" * 100)
    logger.info("TEST 4: GLEAM DYNAMIC TRANSPIRATION (gleam_et) WATER-CONSUMPTION AMPLIFICATION (crop<=20%%)")
    logger.info("-" * 100)

    green_rows: List[Dict[str, object]] = []
    for dom_name, dom_df in (("UNEP_Natural_Drylands", df_dry_nat), ("Global_Natural_All", df_nat)):
        req = [
            "root_tau", "sev_rec_mean", "sev_rec_p90", "sev_ext6_frac",
            "gpp_trend", "gpp_trend_p", "gleam_et_trend", "gleam_et_trend_p",
            "pft_int",
        ] + COV_COLS
        sub = dom_df.dropna(subset=req).copy()
        sub = sub[(sub["root_tau"] > 0.0) & (sub["root_tau"] <= TAU_CAP_MONTHS)]
        sub["sig_green_et"] = (
            (sub["gpp_trend"] > 0.0) & (sub["gpp_trend_p"] < 0.05)
            & (sub["gleam_et_trend"] > 0.0) & (sub["gleam_et_trend_p"] < 0.05)
        ).astype(float)

        tau_med = float(sub["root_tau"].median())
        sub["regime"] = np.where(sub["root_tau"] >= tau_med, "High", "Low")
        sub["group"] = np.where(sub["sig_green_et"] > 0.5, "Sig. Greening + Rising GLEAM Et", "Other / Non-rising")

        logger.info("[%s] (n=%d, tau_median=%.2f mo, sig_green+gleam_et_up=%d [%.1f%%]):",
                    dom_name, len(sub), tau_med, int(sub["sig_green_et"].sum()), 100.0 * sub["sig_green_et"].mean())
        for reg in ("Low", "High"):
            for grp in ("Other / Non-rising", "Sig. Greening + Rising GLEAM Et"):
                g = sub[(sub["regime"] == reg) & (sub["group"] == grp)]
                n = len(g)
                if n < 10:
                    continue
                row = {
                    "domain": dom_name,
                    "regime": reg,
                    "group": grp,
                    "n_pixels": int(n),
                    "tau_median_split": tau_med,
                    "sev_rec_mean": float(g["sev_rec_mean"].mean()),
                    "sev_rec_se": float(g["sev_rec_mean"].std(ddof=1) / np.sqrt(n)),
                    "sev_rec_p90_mean": float(g["sev_rec_p90"].mean()),
                    "sev_rec_p90_se": float(g["sev_rec_p90"].std(ddof=1) / np.sqrt(n)),
                    "sev_ext6_pct": float(100.0 * g["sev_ext6_frac"].mean()),
                    "gpp_trend_mean": float(g["gpp_trend"].mean()),
                    "gleam_et_trend_mean": float(g["gleam_et_trend"].mean()),
                }
                green_rows.append(row)
                logger.info(
                    "  Regime=%-4s | %-32s | n=%6d | RecMean=%.2f | P90=%.2f | Ext6=%.1f%% | dGPP=%+.2f | dGLEAM_Et=%+.2f",
                    reg, grp, n, row["sev_rec_mean"], row["sev_rec_p90_mean"],
                    row["sev_ext6_pct"], row["gpp_trend_mean"], row["gleam_et_trend_mean"],
                )

        # Formal HC3 Interaction Regression controlling for Aridity (AI_oudin), PFT fixed effects, & climate/drought covariates
        tau_z = (sub["root_tau"].values - sub["root_tau"].mean()) / max(sub["root_tau"].std(ddof=1), 1e-9)
        flag = sub["sig_green_et"].values
        gpp_z = (sub["gpp_trend"].values - sub["gpp_trend"].mean()) / max(sub["gpp_trend"].std(ddof=1), 1e-9)
        et_z = (sub["gleam_et_trend"].values - sub["gleam_et_trend"].mean()) / max(sub["gleam_et_trend"].std(ddof=1), 1e-9)

        cov_mat = sub[COV_COLS].values
        cov_z = (cov_mat - cov_mat.mean(axis=0, keepdims=True)) / np.maximum(cov_mat.std(axis=0, ddof=1, keepdims=True), 1e-9)
        # PFT fixed-effect dummies (reference = Other / 0)
        pft_d = np.column_stack([(sub["pft_int"].values == k).astype(float) for k in (1, 2, 3, 4)])

        for y_col in ("sev_rec_mean", "sev_rec_p90", "sev_ext6_frac"):
            y = sub[y_col].values
            # Binary interaction: tau_z * I(sig_green_et)
            X_bin = np.column_stack([np.ones(len(sub)), tau_z, flag, tau_z * flag, cov_z, pft_d])
            names_bin = ["intercept", "tau_z", "sig_green_et", "tau_z_x_sig_green_et"] + COV_COLS + ["pft1", "pft2", "pft3", "pft4"]
            rb = fit_ols_hc3(y, X_bin, names_bin)

            # Continuous interaction: tau_z * gpp_z + tau_z * gleam_et_z
            X_cnt = np.column_stack([np.ones(len(sub)), tau_z, gpp_z, et_z, tau_z * gpp_z, tau_z * et_z, cov_z, pft_d])
            names_cnt = ["intercept", "tau_z", "gpp_z", "gleam_et_z", "tau_z_x_gpp_z", "tau_z_x_gleam_et_z"] + COV_COLS + ["pft1", "pft2", "pft3", "pft4"]
            rc = fit_ols_hc3(y, X_cnt, names_cnt)

            logger.info(
                "  HC3 Interaction [%s | %-13s] | Binary(tau_z x sig_green_et)=%+.4f (p=%.2e) | Cont(tau_z x gpp_z)=%+.4f (p=%.2e), Cont(tau_z x gleam_et_z)=%+.4f (p=%.2e)",
                dom_name, y_col,
                rb["tau_z_x_sig_green_et"]["coef"], rb["tau_z_x_sig_green_et"]["p"],
                rc["tau_z_x_gpp_z"]["coef"], rc["tau_z_x_gpp_z"]["p"],
                rc["tau_z_x_gleam_et_z"]["coef"], rc["tau_z_x_gleam_et_z"]["p"],
            )

    green_df = pd.DataFrame(green_rows)
    green_df.to_csv(TABLE_DIR / "global_phase2_greening_gleam_et_mechanism.csv", index=False)

    # =========================================================================
    # Plot Publication-Grade 2x2 Global Core Diagnostic Figure
    # =========================================================================
    plot_global_4panel(
        bins_dry_nat, bins_gleam_nat, strat_df, green_df, cross_corr, hc3_summary, FIG_PNG, FIG_PDF, logger
    )

    peak_mb = get_peak_mb()
    logger.info("=" * 100)
    logger.info("Step 2 completed cleanly. Peak RSS = %.1f MB (%.2f GB) | Safe (<6 GB): %s", peak_mb, peak_mb / 1024.0, peak_mb < 6144.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
