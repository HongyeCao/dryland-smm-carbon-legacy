#!/usr/bin/env python3
"""
Generate Supplementary Fig. 19: CMIP6 Unified Surface Soil Depth (mrsos 0-10 cm)
vs. Total-Column Soil Moisture (mrso) Physiological Legacy (T_bio) Control.

Outputs:
  - outputs/figures/si/SFig19.pdf
  - outputs/figures/si/SFig19.png (300 dpi)
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.viz.style_nc import (
    PALETTE,
    add_panel_label,
    apply_nc_style,
    figsize_mm,
    style_axes,
)

SI_FIG_DIR = PROJECT_ROOT / "outputs" / "figures" / "si"
STABLE13_CSV = PROJECT_ROOT / "outputs" / "tables" / "si" / "STable13_cmip6_mrsos_depth_control.csv"
STATS_JSON = Path("/tmp/smm_nc_cache/cmip6_mrsos_control/mrsos_control_summary_stats.json")


def main() -> int:
    apply_nc_style()
    df = pd.read_csv(STABLE13_CSV)

    esm = df[~df["Model"].str.startswith(("CMIP6 MME", "OBS"))].copy()
    esm = esm.sort_values("T_resid_mrsos_mo", ascending=True).reset_index(drop=True)

    obs_row = df[df["Model"] == "OBS 1.0 deg (All Dryland)"].iloc[0]
    mme_row = df[df["Model"] == "CMIP6 MME Median"].iloc[0]
    obs_gleam_tbio = float(obs_row["T_resid_mrso_mo"])
    obs_swvl1_tbio = float(obs_row["T_resid_mrsos_mo"])
    mme_mrso_med = float(mme_row["T_resid_mrso_mo"])
    mme_mrsos_med = float(mme_row["T_resid_mrsos_mo"])
    mme_mrso_bias = float(mme_row["T_resid_Bias_mrso_pct"])
    mme_mrsos_bias = float(mme_row["T_resid_Bias_mrsos_pct"])
    n_under_mrsos = int((esm["Underestimates_T_resid_mrsos"] == "Yes").sum())
    n_under_mrso = int((esm["T_resid_Bias_mrso_pct"] < 0).sum())

    # Correlation of T_bio bias (%) across 10 ESMs (identical to T_bio correlation up to affine scaling)
    r_val, p_r = stats.pearsonr(esm["T_resid_Bias_mrso_pct"], esm["T_resid_Bias_mrsos_pct"])
    rho_val, p_rho = stats.spearmanr(esm["T_resid_Bias_mrso_pct"], esm["T_resid_Bias_mrsos_pct"])

    fig = plt.figure(figsize=figsize_mm(88, 180))
    gs = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.22, 1.0], wspace=0.30, left=0.14, right=0.98, top=0.81, bottom=0.14)

    # -------------------------------------------------------------------------
    # Panel a: Paired horizontal bar chart (mrso vs mrsos T_bio + OBS vlines)
    # -------------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    style_axes(ax_a, grid_axis="x")

    models = list(esm["Model"]) + ["MME Median"]
    y_pos = np.arange(len(models), dtype=float)
    # Add a small visual gap before MME Median at the top
    y_pos[-1] += 0.35

    mrso_vals = list(esm["T_resid_mrso_mo"]) + [mme_mrso_med]
    mrsos_vals = list(esm["T_resid_mrsos_mo"]) + [mme_mrsos_med]

    bar_h = 0.35
    ax_a.barh(
        y_pos - bar_h / 2,
        mrso_vals,
        height=bar_h,
        color=PALETTE["slate_blue"],
        alpha=0.88,
        edgecolor="white",
        linewidth=0.4,
        label=r"Total-column $\mathit{mrso}$",
        zorder=3,
    )
    ax_a.barh(
        y_pos + bar_h / 2,
        mrsos_vals,
        height=bar_h,
        color=PALETTE["terracotta"],
        alpha=0.90,
        edgecolor="white",
        linewidth=0.4,
        label=r"Unified 0–10 cm $\mathit{mrsos}$",
        zorder=3,
    )

    # Horizontal divider separating individual ESMs from MME Median
    ax_a.axhline(len(esm) - 0.32, color="#9EA3AA", linestyle=":", linewidth=0.7, zorder=2)

    # Observational 1.0 deg benchmark vertical lines
    ax_a.axvline(
        obs_gleam_tbio,
        color=PALETTE["slate_blue"],
        linestyle="--",
        linewidth=1.15,
        zorder=4,
    )
    ax_a.axvline(
        obs_swvl1_tbio,
        color=PALETTE["terracotta"],
        linestyle="--",
        linewidth=1.15,
        zorder=4,
    )

    # Direct labels for observational reference lines at top
    ax_a.text(
        obs_gleam_tbio - 0.04,
        y_pos[-1] + 0.62,
        f"OBS GLEAM\n({obs_gleam_tbio:.2f})",
        color=PALETTE["slate_blue"],
        fontsize=6.1,
        fontweight="bold",
        ha="right",
        va="bottom",
    )
    ax_a.text(
        obs_swvl1_tbio - 0.04,
        y_pos[-1] + 0.62,
        f"OBS ERA5\n0–7 cm ({obs_swvl1_tbio:.2f})",
        color=PALETTE["terracotta"],
        fontsize=6.0,
        fontweight="bold",
        ha="right",
        va="bottom",
    )

    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(models, fontsize=6.4)
    ax_a.get_yticklabels()[-1].set_fontweight("bold")
    ax_a.set_ylim(-0.65, y_pos[-1] + 0.72)
    xmax_a = max(obs_swvl1_tbio * 1.24, max(mrsos_vals) * 1.15)
    ax_a.set_xlim(0.0, xmax_a)
    ax_a.set_xlabel(r"Post-rewetting residual lag, $T_{\mathrm{resid}}$ (GS months)")
    ax_a.legend(
        loc="lower right",
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.92,
        fontsize=6.3,
        handlelength=1.4,
    )
    add_panel_label(ax_a, "a", x=-0.28, y=1.08)

    # -------------------------------------------------------------------------
    # Panel b: Cross-model T_bio bias (%) comparison (mrso vs mrsos)
    # -------------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    style_axes(ax_b, grid_axis="both")

    x_b = esm["T_resid_Bias_mrso_pct"].values
    y_b = esm["T_resid_Bias_mrsos_pct"].values

    lo_lim = min(float(x_b.min()), float(y_b.min()), -100.0) - 5.0
    lo_lim = max(-105.0, np.floor(lo_lim / 10.0) * 10.0)
    hi_lim = max(float(x_b.max()), float(y_b.max()), 5.0) + 8.0
    hi_lim = min(20.0, np.ceil(hi_lim / 10.0) * 10.0)

    # Shade consistent underestimation quadrant (x < 0, y < 0)
    ax_b.fill_between([lo_lim, 0.0], lo_lim, 0.0, color=PALETTE["terracotta"], alpha=0.06, zorder=0)
    ax_b.axhline(0.0, color="#6E7278", linestyle=":", linewidth=0.7, zorder=1)
    ax_b.axvline(0.0, color="#6E7278", linestyle=":", linewidth=0.7, zorder=1)
    ax_b.plot([lo_lim, hi_lim], [lo_lim, hi_lim], color="#8C9197", linestyle="--", linewidth=0.85, zorder=2, label="1:1 line")

    # OLS trend line across 10 ESMs
    sl, ic = np.polyfit(x_b, y_b, 1)
    xx = np.linspace(float(x_b.min()) - 3.0, float(x_b.max()) + 3.0, 50)
    ax_b.plot(xx, sl * xx + ic, color=PALETTE["charcoal"], linewidth=1.0, alpha=0.75, zorder=3)

    # Individual ESM scatter points
    ax_b.scatter(
        x_b,
        y_b,
        s=44,
        color=PALETTE["terracotta"],
        edgecolor="white",
        linewidth=0.65,
        zorder=5,
        label="Individual CMIP6 ESMs",
    )

    # MME Median diamond
    ax_b.scatter(
        [mme_mrso_bias],
        [mme_mrsos_bias],
        s=70,
        marker="D",
        color=PALETTE["slate_blue"],
        edgecolor="white",
        linewidth=0.75,
        zorder=6,
        label="MME Median",
    )

    # Bespoke non-overlapping label offsets (dx, dy, ha) for all 10 ESMs
    label_cfg = {
        "UKESM1-0-LL": ("UKESM1", 7.0, 2.5, "left"),
        "MPI-ESM1-2-HR": ("MPI-HR", -4.0, 7.5, "right"),
        "IPSL-CM6A-LR": ("IPSL", -1.5, 9.5, "center"),
        "CanESM5-CanOE": ("CanOE", 7.5, -1.0, "left"),
        "CNRM-ESM2-1": ("CNRM-ESM2", 4.5, 16.0, "left"),
        "CanESM5": ("CanESM5", 6.5, -5.5, "left"),
        "CESM2-WACCM": ("CESM2", -8.5, 1.5, "right"),
        "BCC-CSM2-MR": ("BCC", 6.5, -6.0, "left"),
        "CNRM-CM6-1": ("CNRM-CM6", -1.0, 10.0, "left"),
        "INM-CM4-8": ("INM", 6.0, -7.5, "left"),
    }
    for idx in range(len(esm)):
        m_name = str(esm.loc[idx, "Model"])
        lbl, dx, dy, ha = label_cfg[m_name]
        ax_b.annotate(
            lbl,
            xy=(x_b[idx], y_b[idx]),
            xytext=(x_b[idx] + dx, y_b[idx] + dy),
            fontsize=5.6,
            color="#30343A",
            ha=ha,
            va="center",
            arrowprops=dict(arrowstyle="-", color="#9EA3AA", lw=0.45, shrinkA=0, shrinkB=2.8),
            zorder=7,
        )

    # Frameless summary statistics annotation placed cleanly in open lower-right area
    p_r_str = f"{p_r:.1e}" if p_r < 0.001 else f"{p_r:.3f}"
    stat_txt = (
        f"Pearson $r = {r_val:.2f}$ ($P = {p_r_str}$)\n"
        f"Spearman $\\rho = {rho_val:.2f}$\n"
        f"MME bias: {mme_mrso_bias:+.1f}% ($\\mathit{{mrso}}$)\n"
        f"vs. {mme_mrsos_bias:+.1f}% ($\\mathit{{mrsos}}$)\n"
        f"Underestimating: {n_under_mrsos}/10 ($\\mathit{{mrsos}}$)"
    )
    ax_b.text(
        0.96,
        0.24,
        stat_txt,
        transform=ax_b.transAxes,
        fontsize=6.0,
        va="bottom",
        ha="right",
        color=PALETTE["charcoal"],
        linespacing=1.32,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.90, pad=2.5),
        zorder=8,
    )

    ax_b.set_xlim(lo_lim, hi_lim)
    ax_b.set_ylim(lo_lim, hi_lim)
    ax_b.set_xlabel(r"Total-column $\mathit{mrso}$ $T_{\mathrm{resid}}$ bias (% vs. GLEAM)")
    ax_b.set_ylabel(r"Unified 0–10 cm $\mathit{mrsos}$ $T_{\mathrm{resid}}$ bias (% vs. ERA5)")
    ax_b.legend(
        loc="lower right",
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.92,
        fontsize=5.9,
        handletextpad=0.4,
        borderaxespad=0.35,
    )
    add_panel_label(ax_b, "b", x=-0.16, y=1.08)

    SI_FIG_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = SI_FIG_DIR / "SFig19.pdf"
    png_path = SI_FIG_DIR / "SFig19.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.10)
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    print(f"Saved: {pdf_path} & {png_path} (300 dpi)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
