#!/usr/bin/env python3
"""
Figure 3 (1x2 layout, 0 bar charts, diversified NC visual grammar):
  a: GLEAM AI x PFT risk matrix (#F2F2F2 for n < 100).
  b: 2D Multivariate Bubble Quadrant Plot (x = Legacy carbon share %, y = P90 sensitivity b_P90,
     bubble area proportional to 2000-2024 C_tot Pg C; warm-rose upper-right hotspot quadrant
     highlighting Australia).
"""

from __future__ import annotations

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from style_nc import (
    PALETTE,
    TABLE_DIR,
    add_panel_label,
    apply_nc_style,
    figsize_mm,
    get_cmaps,
    save_nc_figure,
    style_axes,
)


def main() -> int:
    apply_nc_style()
    cmaps = get_cmaps()

    strat = pd.read_csv(TABLE_DIR / "phase2b1_gleam_aridity_pft_stratification.csv")
    axp = strat[strat["stratum_type"] == "Aridity_x_PFT"].copy()
    reg = pd.read_csv(TABLE_DIR / "phase3b2_regional_obs_summary.csv")

    fig = plt.figure(figsize=figsize_mm(84.0))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.0, 1.18], wspace=0.34)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    # Panel a: GLEAM AI x PFT Heatmap Matrix (unchanged, #F2F2F2 for n < 100)
    zones = ["Arid", "Semi-arid", "Dry sub-humid", "Humid"]
    pfts = ["Shrubland", "Savanna", "Grassland", "Forest"]
    mat_b = np.full((len(zones), len(pfts)), np.nan)
    mat_e = np.full((len(zones), len(pfts)), np.nan)
    mat_p = np.full((len(zones), len(pfts)), np.nan)

    for i, z in enumerate(zones):
        for j, p in enumerate(pfts):
            sub = axp[(axp["climate_zone"] == z) & (axp["pft"] == p)]
            if len(sub) > 0 and int(sub.iloc[0]["n_pixels"]) >= 100:
                mat_b[i, j] = float(sub.iloc[0]["beta_p90"])
                mat_e[i, j] = float(sub.iloc[0]["sev_ext6_pct"])
                mat_p[i, j] = float(sub.iloc[0]["p_p90_cl2"])

    cmap_m = cmaps["div_shift"].copy()
    cmap_m.set_bad(color="#F2F2F2")
    im = ax_a.imshow(mat_b, cmap=cmap_m, vmin=-0.30, vmax=0.30, aspect="auto")
    ax_a.set_xticks(np.arange(len(pfts)))
    ax_a.set_xticklabels(pfts, fontsize=6.4)
    ax_a.set_yticks(np.arange(len(zones)))
    ax_a.set_yticklabels(zones, fontsize=6.4)
    for sp in ax_a.spines.values():
        sp.set_linewidth(0.6)
        sp.set_edgecolor("#7C8086")

    for i in range(len(zones)):
        for j in range(len(pfts)):
            if np.isfinite(mat_b[i, j]):
                pv = mat_p[i, j]
                stars = "***" if pv < 1e-3 else ("**" if pv < 1e-2 else ("*" if pv < 0.05 else ""))
                txt_col = "white" if abs(mat_b[i, j]) > 0.20 else PALETTE["charcoal"]
                ax_a.text(
                    j, i, f"{mat_b[i, j]:+.2f}{stars}\n({mat_e[i, j]:.1f}%)",
                    ha="center", va="center", fontsize=5.8, color=txt_col,
                    fontweight="bold" if (i <= 1 and j <= 1) else "normal",
                )
            else:
                ax_a.text(j, i, "n < 100", ha="center", va="center", fontsize=5.4, color="#9AA0A6")

    cb = fig.colorbar(im, ax=ax_a, orientation="horizontal", fraction=0.058, pad=0.14, aspect=26)
    cb.set_label(r"$b_{\mathrm{P90}}$ (GS mo / mo)", fontsize=6.4)
    cb.outline.set_linewidth(0.5)
    cb.ax.tick_params(labelsize=5.9, width=0.55)
    ax_a.set_title(r"AI $\times$ PFT risk matrix", pad=5)
    add_panel_label(ax_a, "a", x=-0.22, y=1.06)

    # Panel b: 2D Multivariate Bubble Quadrant Plot (Legacy % vs. b_P90, size ~ C_tot Pg C)
    x_mid, y_mid = 34.3, 0.0
    ax_b.axvspan(x_mid, 46.5, ymin=(y_mid - (-0.24)) / (0.58 - (-0.24)), ymax=1.0,
                 color="#F9EAE6", alpha=0.72, zorder=0)
    ax_b.axvline(x_mid, color="#7C8086", lw=0.7, ls="--", zorder=1)
    ax_b.axhline(y_mid, color="#7C8086", lw=0.7, ls="--", zorder=1)

    ax_b.text(35.0, 0.55, "High-legacy &\nhigh-sensitivity\nhotspot", ha="left", va="top",
              fontsize=5.6, color=PALETTE["burgundy"], style="italic")
    ax_b.text(x_mid - 0.35, 0.55, "Global mean\n34.3%", ha="right", va="top",
              fontsize=5.4, color=PALETTE["mid_gray"])

    # Clean per-region label offsets (dx, dy, ha, va) with zero text overlap
    lbl_cfg = {
        "Australia": ("Australia ★", 0.0, -0.068, "center", "top"),
        "Sahel & North Africa": ("Sahel & N. Africa", 1.1, 0.035, "left", "bottom"),
        "Central & East Asia / Loess Plateau": ("C. & E. Asia", -0.8, 0.055, "right", "bottom"),
        "Southern Africa": ("S. Africa", 1.15, -0.042, "left", "top"),
        "Western North America": ("W. N. America", -0.5, -0.045, "left", "top"),
        "South America Drylands": ("S. America", 1.3, 0.00, "left", "center"),
    }

    for _, r in reg.iterrows():
        rname = str(r["region"])
        xv = float(r["legacy_carbon_pct"])
        yv = float(r["b_p90_cl2"])
        cv = float(r["c_tot_PgC"])
        is_aus = (rname == "Australia")
        b_size = cv * 75.0
        col = PALETTE["terracotta"] if is_aus else (PALETTE["slate_blue"] if yv >= 0 else PALETTE["light_blue"])

        ax_b.scatter([xv], [yv], s=b_size, color=col, alpha=0.86, edgecolor="white", lw=0.9, zorder=4)
        short, dx, dy, ha, va = lbl_cfg[rname]
        ax_b.text(
            xv + dx, yv + dy, f"{short}\n({cv:.2f} Pg C)",
            ha=ha, va=va, fontsize=5.8,
            fontweight="bold" if is_aus else "normal",
            color=PALETTE["burgundy"] if is_aus else PALETTE["charcoal"],
            zorder=5,
        )

    # Minimal bubble-size legend in lower-right open space
    for sz_pg, sx in ((1.5, 38.2), (3.5, 42.5)):
        ax_b.scatter([sx], [-0.155], s=sz_pg * 75.0, facecolor="none", edgecolor="#7C8086", lw=0.75, zorder=3)
        ax_b.text(sx, -0.215, f"{sz_pg:.1f} Pg C", ha="center", va="top", fontsize=5.3, color=PALETTE["mid_gray"])

    ax_b.set_xlim(25.0, 46.5)
    ax_b.set_ylim(-0.24, 0.58)
    ax_b.set_xlabel("Post-drought legacy carbon share (%)")
    ax_b.set_ylabel(r"P90 recovery sensitivity, $b_{\mathrm{P90}}$ (GS mo / mo)")
    style_axes(ax_b)
    ax_b.set_title("Regional carbon-legacy risk space", pad=5)
    add_panel_label(ax_b, "b", x=-0.18, y=1.06)

    save_nc_figure(fig, "Fig3_ecological_hotspots_regional_verification")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
