#!/usr/bin/env python3
"""
Figure 6 (Stage 10 Nature Communications Compact Aspect Ratio):
  figsize = (10.5, 6.2) in (~1.4 : 1 subplot aspect ratio).
  Distinct thin colored CMIP6 lines (lw=1.1, alpha=0.68) + light scenario IQR shading +
  ultra-bold pure black MME Median (lw=3.4), crisp row-side scenario labels
  (SSP2-4.5 n=5 / SSP5-8.5 n=10), frameless annotations, and neat 5-column bottom legend.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style_nc import (
    PALETTE,
    PROJECT_ROOT,
    TABLE_DIR,
    apply_nc_style,
    save_nc_figure,
    style_axes,
)

MODEL_COLORS = {
    "BCC-CSM2-MR": "#1F77B4",
    "CESM2-WACCM": "#FF7F0E",
    "CNRM-CM6-1": "#2CA02C",
    "CNRM-ESM2-1": "#D62728",
    "CanESM5": "#9467BD",
    "CanESM5-CanOE": "#8C564B",
    "INM-CM4-8": "#E377C2",
    "IPSL-CM6A-LR": "#17BECF",
    "MPI-ESM1-2-HR": "#BCBD22",
    "UKESM1-0-LL": "#393B79",
}


def main() -> int:
    apply_nc_style()
    plt.rcParams.update({
        "font.size": 10.8,
        "axes.labelsize": 11.2,
        "xtick.labelsize": 10.2,
        "ytick.labelsize": 10.2,
        "legend.fontsize": 10.0,
    })

    all10 = pd.read_csv(TABLE_DIR / "phase3_cmip6_all10_models.csv")
    dyn = pd.read_csv(TABLE_DIR / "phase3b3_cmip6_dynamic_mask.csv")
    obs = all10[(all10["source_id"] == "OBS_GLEAM_GOSIF") & (all10["member_id"] == "all_dryland")].iloc[0]
    cmip = all10[all10["source_id"] != "OBS_GLEAM_GOSIF"].copy()
    mod_by_src = cmip[(cmip["scenario"] == "modern") & (cmip["period"] == "2000-2024")].set_index("source_id")

    obs_c = float(obs["c_tot_PgC"])
    obs_p90 = float(obs["p90_rec_pix_mean"])
    obs_comp = float(obs["compound_frac_pct"])

    fig = plt.figure(figsize=(10.5, 6.2), facecolor="white")
    gs = gridspec.GridSpec(2, 3, height_ratios=[1.0, 1.0], hspace=0.40, wspace=0.34)
    x3 = np.array([0, 1, 2], dtype=float)
    x_lbls = ["1985–\n2014", "2041–\n2070", "2071–\n2100"]

    scen_rows = [
        ("ssp245", "SSP2-4.5\n(n=5, 4 fam.)", "SSP2-4.5 (n=5, 4 fam.)", PALETTE["ssp245"]),
        ("ssp585", "SSP5-8.5\n(n=10, 8 fam.)", "SSP5-8.5 (n=10, 8 fam.)", PALETTE["ssp585"]),
    ]
    all_models_seen = sorted(cmip["source_id"].unique())

    for row_i, (scen, side_lbl, scen_lbl, band_col) in enumerate(scen_rows):
        mlist = sorted(cmip[cmip["scenario"] == scen]["source_id"].unique())
        mat_comp = np.full((len(mlist), 3), np.nan)
        mat_ctot = np.full((len(mlist), 3), np.nan)
        mat_p90 = np.full((len(mlist), 3), np.nan)

        for mi, m in enumerate(mlist):
            m0 = mod_by_src.loc[m]
            sf_c = obs_c / max(float(m0["c_tot_PgC"]), 1e-6)
            sf_p = obs_p90 / max(float(m0["p90_rec_pix_mean"]), 1e-6)
            for ti, (sc_p, per) in enumerate([("historical", "1985-2014"), (scen, "2041-2070"), (scen, "2071-2100")]):
                sub = cmip[(cmip["source_id"] == m) & (cmip["scenario"] == sc_p) & (cmip["period"] == per)]
                if len(sub) > 0:
                    r = sub.iloc[0]
                    mat_comp[mi, ti] = float(r["compound_frac_pct"])
                    mat_ctot[mi, ti] = float(r["c_tot_PgC"]) * sf_c
                    mat_p90[mi, ti] = float(r["p90_rec_pix_mean"]) * sf_p

        panels = [
            (0, mat_comp, obs_comp, (5, 47), "Compound share (%)", "a" if row_i == 0 else "d"),
            (1, mat_ctot, obs_c, (0, 114), "OC 30-yr GPP deficit (Pg C)", "b" if row_i == 0 else "e"),
            (2, mat_p90, obs_p90, (3.8, 11.4), "OC P90 lag (GS mo)", "c" if row_i == 0 else "f"),
        ]

        for col_i, mat, obs_v, ylim, ylabel, plbl in panels:
            ax = fig.add_subplot(gs[row_i, col_i])
            ax.axhline(obs_v, color="#333333", lw=1.0, ls="--", zorder=1)
            q25 = np.nanpercentile(mat, 25, axis=0)
            med = np.nanpercentile(mat, 50, axis=0)
            q75 = np.nanpercentile(mat, 75, axis=0)
            ax.fill_between(x3, q25, q75, color=band_col, alpha=0.18, lw=0, zorder=2)

            for mi, m in enumerate(mlist):
                mc = MODEL_COLORS.get(m, "#777F91")
                ax.plot(x3, mat[mi], "-", color=mc, lw=1.15, alpha=0.68, zorder=3)

            ax.plot(x3, med, "-o", color="#000000", lw=3.4, ms=5.8, mfc="#000000", mec="white", mew=0.8, zorder=6)

            for ti in (1, 2):
                fmt_s = f"{med[ti]:.1f}%" if col_i == 0 else (f"{med[ti]:.1f}" if col_i == 1 else f"{med[ti]:.2f}")
                ax.text(x3[ti], med[ti] + 0.075 * (ylim[1] - ylim[0]), fmt_s,
                        ha="center", va="bottom", fontsize=10.2, fontweight="bold", color="#000000", zorder=7)

            if col_i == 0:
                ax.text(-0.34, 0.50, side_lbl, transform=ax.transAxes, va="center", ha="center",
                        rotation=90, fontsize=11.0, fontweight="bold", color=band_col)
                ax.text(0.04, 0.94, scen_lbl, transform=ax.transAxes, va="top", ha="left", fontsize=10.2, fontweight="bold", color=band_col)
            if col_i == 1:
                d_late = float(dyn[(dyn["scenario"] == scen) & (dyn["period"] == "2071-2100")]["dynamic_oc_c_tot_PgC_med"].iloc[0])
                ax.text(0.04, 0.94, f"Dynamic mask: {d_late:.1f} Pg C", transform=ax.transAxes, va="top", ha="left",
                        fontsize=10.0, color="#22252A", fontweight="bold")
            if col_i == 2 and row_i == 1:
                ax.text(0.04, 0.94, "Late dip: compound\nright-truncation (35%)", transform=ax.transAxes,
                        va="top", ha="left", fontsize=9.6, color="#444444")

            ax.set_xticks(x3)
            ax.set_xticklabels(x_lbls)
            ax.set_xlim(-0.22, 2.28)
            ax.set_ylim(*ylim)
            ax.set_ylabel(ylabel)
            style_axes(ax, grid_axis="y")
            ax.text(-0.22, 1.04, plbl, transform=ax.transAxes, fontsize=15.0, fontweight="bold", va="bottom", ha="left", color="#141619")

    handles = [
        plt.Line2D([0], [0], color="#000000", lw=3.4, marker="o", ms=5.2, mfc="#000000", mec="white", label="MME Median"),
        plt.Line2D([0], [0], color="#333333", lw=1.0, ls="--", label="1.0° OBS (2000–2024)"),
        plt.Rectangle((0, 0), 1, 1, fc=PALETTE["ssp245"], alpha=0.22, label="SSP2-4.5 IQR"),
        plt.Rectangle((0, 0), 1, 1, fc=PALETTE["ssp585"], alpha=0.22, label="SSP5-8.5 IQR"),
    ]
    for m in all_models_seen:
        handles.append(plt.Line2D([0], [0], color=MODEL_COLORS.get(m, "#777F91"), lw=1.4, alpha=0.82, label=m))

    fig.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(0.50, -0.145),
        ncol=5, frameon=False, fontsize=9.8, columnspacing=1.0, handlelength=1.5,
    )

    save_nc_figure(fig, "Fig6_future_compound_carbon_projections")
    shutil.copy2(PROJECT_ROOT / "outputs/figures/manuscript/Fig6_future_compound_carbon_projections.pdf",
                 PROJECT_ROOT / "latex_submission/figures/main/Fig6.pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
