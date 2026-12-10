#!/usr/bin/env python3
"""
Figure 3 (Stage 10 Nature Communications Refactor):
  a: Compact rectangular PlateCarree (-58S to 65N) global hotspot map + 5 uniform thick
     black solid boxes (c-g).
  b: Compact horizontal violin-boxplots of regional P90 lag with GPP deficit annotations.
  c-g: Five equal-height local 0.25 deg zoom-in insets with width_ratios dynamically
       proportional to each window's true geographic aspect ratio (dlon * cos(lat) / dlat),
       tightened C. & E. Asia crop focusing on the Loess Plateau–semi-arid belt, uniform
       solid black borders, and bottom-right 100 km scalebars.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
import netCDF4 as nc4
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style_nc import (
    DATA_DIR,
    PROJECT_ROOT,
    TABLE_DIR,
    add_panel_label,
    apply_nc_style,
    figsize_mm,
    get_cmaps,
    save_nc_figure,
    setup_rect_map,
    style_axes,
)


def _add_100km_scalebar(ax: plt.Axes, lon0: float, lon1: float, lat0: float, lat1: float) -> None:
    """Draw a uniform 100 km scalebar in bottom-right corner of a PlateCarree inset."""
    mid_lat = 0.5 * (lat0 + lat1)
    deg_100km = 100.0 / (111.32 * max(np.cos(np.deg2rad(mid_lat)), 0.2))
    x_end = lon1 - 0.06 * (lon1 - lon0)
    x_start = x_end - deg_100km
    y_bar = lat0 + 0.09 * (lat1 - lat0)
    ax.plot([x_start, x_end], [y_bar, y_bar], color="#111111", lw=1.8, transform=ccrs.PlateCarree(), zorder=12)
    ax.text(
        0.5 * (x_start + x_end), y_bar + 0.04 * (lat1 - lat0), "100 km",
        ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#111111",
        transform=ccrs.PlateCarree(), zorder=12,
        bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.88),
    )


def main() -> int:
    apply_nc_style()
    cmaps = get_cmaps()
    reg_df = pd.read_csv(TABLE_DIR / "phase3b2_regional_obs_summary.csv").set_index("region")

    with nc4.Dataset(DATA_DIR / "global_phase2_metrics_0p25.nc", "r") as ds:
        lat = np.asarray(ds.variables["lat"][:], dtype=np.float64)
        lon = np.asarray(ds.variables["lon"][:], dtype=np.float64)
        ai = np.ma.filled(ds.variables["aridity_index_oudin"][:, :], np.nan).astype(np.float32)
        gpp = np.ma.filled(ds.variables["mean_annual_gpp"][:, :], np.nan).astype(np.float32)
        crop = np.ma.filled(ds.variables["crop_pct"][:, :], np.nan).astype(np.float32)
        p90 = np.ma.filled(ds.variables["sev_rec_p90"][:, :], np.nan).astype(np.float32)

    nat_dry = np.isfinite(ai) & (ai < 0.65) & np.isfinite(gpp) & (gpp >= 150.0) & np.isfinite(crop) & (crop <= 20.0)
    p90_map = np.where(nat_dry & np.isfinite(p90), p90, np.nan)

    # Tightened C. & E. Asia crop focusing on the Loess Plateau–semi-arid transition belt
    hotspots = [
        ("Australia", "Australia", "#C0392B", [134, 150, -32, -19], (-40, -10, 112, 155)),
        ("Sahel & North Africa", "Sahel", "#E67E22", [-10, 12, 10, 19.5], (5, 37, -18, 52)),
        ("Southern Africa", "S. Africa", "#7D3C98", [16, 32, -29, -17], (-35, -10, 10, 42)),
        ("Central & East Asia / Loess Plateau", "C. & E. Asia", "#1E8449", [103.5, 113.5, 34.5, 41.2], (28, 55, 45, 128)),
        ("Western North America", "W. N. America", "#2874A6", [-118, -102, 31, 43], (20, 55, -128, -95)),
    ]

    # Dynamic width_ratios proportional to true geographic aspect ratio (dlon * cos(mid_lat) / dlat)
    aspect_ratios = []
    for _, _, _, (x0, x1, y0, y1), _ in hotspots:
        mid_lat = 0.5 * (y0 + y1)
        ar = ((x1 - x0) * np.cos(np.deg2rad(mid_lat))) / max(y1 - y0, 1e-6)
        aspect_ratios.append(ar)

    bounds = [0, 3, 6, 9, 12, 15, 18]
    cmap = cmaps["seq_lag"]
    norm = BoundaryNorm(bounds, cmap.N, extend="max")

    fig = plt.figure(figsize=figsize_mm(134.0), facecolor="white")
    outer = gridspec.GridSpec(2, 1, height_ratios=[1.42, 0.78], hspace=0.26)

    # Top row: Rectangular global map (left) + Regional violin-boxplots (right)
    top = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], width_ratios=[1.30, 1.0], wspace=0.38)
    map_slot = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=top[0, 0], height_ratios=[1.0, 0.085], hspace=0.22)
    ax_m = fig.add_subplot(map_slot[0, 0], projection=ccrs.PlateCarree())
    cax = fig.add_subplot(map_slot[1, 0])
    ax_v = fig.add_subplot(top[0, 1])

    setup_rect_map(ax_m, show_lon_ticks=True, show_lat_ticks=True, tick_fs=6.2)
    qm = ax_m.pcolormesh(lon, lat, p90_map, transform=ccrs.PlateCarree(), cmap=cmap, norm=norm, shading="auto", rasterized=True, zorder=3)

    for idx_h, (rk, sname, col, zext, _) in enumerate(hotspots):
        x0, x1, y0, y1 = zext
        rect = mpatches.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="#111111", lw=1.35, transform=ccrs.PlateCarree(), zorder=11)
        ax_m.add_patch(rect)
        lbl_char = chr(ord("c") + idx_h)
        ax_m.text(
            x0, y1 + 1.8, lbl_char, fontsize=7.2, fontweight="bold", color="#111111",
            transform=ccrs.PlateCarree(), zorder=12,
            bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.88),
        )

    cb = fig.colorbar(qm, cax=cax, orientation="horizontal", extend="max", ticks=bounds)
    cb.set_label("Severe-drought P90 recovery lag (GS months)", fontsize=7.4, labelpad=2.0)
    cb.ax.tick_params(labelsize=6.4, length=2.2, width=0.55)
    cb.outline.set_linewidth(0.55)
    cb.outline.set_edgecolor("#333333")
    add_panel_label(ax_m, "a", x=-0.07, y=1.04)

    # Panel b: Regional horizontal violin + white narrow boxplot
    lat2d, lon2d = np.meshgrid(lat, lon, indexing="ij")
    reg_order = hotspots + [("South America Drylands", "S. America", "#7F8C8D", None, (-55, -5, -82, -34))]
    y_pos = np.arange(len(reg_order))[::-1]
    for yi, (rk, sname, col, _, rbox) in zip(y_pos, reg_order):
        la0, la1, lo0, lo1 = rbox
        m = nat_dry & np.isfinite(p90) & (lat2d >= la0) & (lat2d <= la1) & (lon2d >= lo0) & (lon2d <= lo1)
        vals = p90[m]
        vp = ax_v.violinplot([vals], positions=[yi], orientation="horizontal", widths=0.68, showmeans=False, showmedians=False, showextrema=False)
        for body in vp["bodies"]:
            body.set_facecolor(col)
            body.set_edgecolor("#222222")
            body.set_linewidth(0.65)
            body.set_alpha(0.52)
        q25, med, q75 = np.percentile(vals, [25, 50, 75])
        q10, q90v = np.percentile(vals, [10, 90])
        ax_v.plot([q10, q90v], [yi, yi], color="#111111", lw=0.8, zorder=3)
        ax_v.barh(yi, q75 - q25, left=q25, height=0.20, color="white", edgecolor="#111111", lw=0.7, zorder=4)
        ax_v.plot([med, med], [yi - 0.10, yi + 0.10], color="#111111", lw=1.2, zorder=5)
        rrow = reg_df.loc[rk]
        ax_v.text(24.6, yi, f"{rrow['c_tot_PgC']:.2f} Pg C ({rrow['legacy_carbon_pct']:.0f}%)",
                  va="center", ha="left", fontsize=6.4, color=col, fontweight="bold")

    ax_v.set_yticks(y_pos)
    ax_v.set_yticklabels([x[1] for x in reg_order], fontsize=6.8)
    ax_v.set_xlim(0, 39.5)
    ax_v.set_xticks([0, 6, 12, 18, 24])
    ax_v.set_xlabel("P90 recovery lag (GS months)")
    style_axes(ax_v, grid_axis="x")
    add_panel_label(ax_v, "b", x=-0.24, y=1.04)

    # Bottom row: 5 equal-height insets with true-aspect dynamic width_ratios
    bot = gridspec.GridSpecFromSubplotSpec(1, 5, subplot_spec=outer[1], width_ratios=aspect_ratios, wspace=0.07)
    for idx_h, (rk, sname, col, zext, _) in enumerate(hotspots):
        ax_i = fig.add_subplot(bot[0, idx_h], projection=ccrs.PlateCarree())
        x0, x1, y0, y1 = zext
        ax_i.set_extent([x0, x1, y0, y1], crs=ccrs.PlateCarree())
        ax_i.set_aspect("auto")
        ax_i.set_facecolor("white")
        ax_i.add_feature(cfeature.LAND, facecolor="#E5E5E5", edgecolor="none", zorder=1)
        ax_i.pcolormesh(lon, lat, p90_map, transform=ccrs.PlateCarree(), cmap=cmap, norm=norm, shading="auto", rasterized=True, zorder=3)
        ax_i.coastlines(resolution="50m", color="#333333", linewidth=0.45, zorder=10)
        ax_i.add_feature(cfeature.BORDERS, edgecolor="#666666", linewidth=0.35, zorder=9)
        for sp in ax_i.spines.values():
            sp.set_edgecolor("#111111")
            sp.set_linewidth(1.05)
            sp.set_linestyle("-")
        _add_100km_scalebar(ax_i, x0, x1, y0, y1)
        lbl_char = chr(ord("c") + idx_h)
        ax_i.text(
            0.03, 0.96, f"{lbl_char}  {sname}",
            transform=ax_i.transAxes, ha="left", va="top",
            fontsize=6.6, fontweight="bold", color="#111111", zorder=13,
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88),
        )

    save_nc_figure(fig, "Fig3_ecological_hotspots_regional_verification")
    shutil.copy2(PROJECT_ROOT / "outputs/figures/manuscript/Fig3_ecological_hotspots_regional_verification.pdf",
                 PROJECT_ROOT / "latex_submission/figures/main/Fig3.pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
