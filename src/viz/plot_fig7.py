#!/usr/bin/env python3
"""
Figure 7 (Stage 10 Nature Communications Four-Column Matrix — Exact Row Height Locking):
  figsize = (11.5, 6.8) in, width_ratios = [1.65, 1.65, 0.65, 1.15], hspace = 0.50.
  a, b, e, f: Rectangular PlateCarree (-58S to 65N) global maps maximizing land detail.
  c, g & d, h: Strictly locked to the exact vertical [y0, height] of the row's maps via
               align_zonal_to_map + lock_height_to_ref, with 35 deg rotated regional labels.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import cartopy.crs as ccrs
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
import netCDF4 as nc4
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style_nc import (
    DATA_DIR,
    PALETTE,
    PROJECT_ROOT,
    align_zonal_to_map,
    apply_nc_style,
    get_cmaps,
    lock_height_to_ref,
    save_nc_figure,
    setup_rect_map,
    style_axes,
)


def _zonal_stats(lat: np.ndarray, arr2d: np.ndarray):
    edges = np.arange(-58.0, 66.0, 4.0)
    cs, ms, sds = [], [], []
    for k in range(len(edges) - 1):
        m = (lat >= edges[k]) & (lat < edges[k + 1])
        v = arr2d[m, :]
        v = v[np.isfinite(v)]
        if v.size >= 5:
            cs.append(0.5 * (edges[k] + edges[k + 1]))
            ms.append(float(np.mean(v)))
            sds.append(float(np.std(v)))
    return np.asarray(cs), np.asarray(ms), np.asarray(sds)


def _draw_rect_step(ax, lon, lat, arr2d, cmap, bounds, extend, plbl, tag, show_lat=True):
    setup_rect_map(
        ax,
        show_lon_ticks=True,
        show_lat_ticks=show_lat,
        tick_fs=9.6,
        lon_ticks=(-120, 0, 120),
        lat_ticks=(-40, 0, 40),
    )
    norm = BoundaryNorm(bounds, cmap.N, extend=extend)
    qm = ax.pcolormesh(lon, lat, arr2d, transform=ccrs.PlateCarree(), cmap=cmap, norm=norm, shading="auto", rasterized=True, zorder=3)
    ax.text(0.02, 0.04, tag, transform=ax.transAxes, ha="left", va="bottom", fontsize=10.2, fontweight="bold", color="#111111",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.84), zorder=12)
    ax.text(-0.06, 1.05, plbl, transform=ax.transAxes, fontsize=15.5, fontweight="bold", va="bottom", ha="left", color="#141619")
    return qm


def main() -> int:
    apply_nc_style()
    plt.rcParams.update({
        "font.size": 10.8,
        "axes.labelsize": 11.2,
        "xtick.labelsize": 9.8,
        "ytick.labelsize": 9.8,
        "legend.fontsize": 10.0,
    })
    cmaps = get_cmaps()

    with nc4.Dataset(DATA_DIR / "phase3b3_cmip6_spatial_mme_1p0.nc", "r") as ds:
        lat = np.asarray(ds.variables["lat"][:], dtype=np.float64)
        lon = np.asarray(ds.variables["lon"][:], dtype=np.float64)
        oc_245 = np.ma.filled(ds.variables["ssp245_2071_2100_oc_c_tot_gm2_med"][:, :], np.nan).astype(np.float32)
        oc_585 = np.ma.filled(ds.variables["ssp585_2071_2100_oc_c_tot_gm2_med"][:, :], np.nan).astype(np.float32)
        dc_245 = np.ma.filled(ds.variables["ssp245_2071_2100_delta_comp_med"][:, :], np.nan).astype(np.float32)
        dc_585 = np.ma.filled(ds.variables["ssp585_2071_2100_delta_comp_med"][:, :], np.nan).astype(np.float32)

    lat2d, lon2d = np.meshgrid(lat, lon, indexing="ij")
    reg_boxes = [
        ("AUS", -40, -10, 112, 155),
        ("WNA", 20, 55, -128, -95),
        ("SAM", -55, -5, -82, -34),
        ("SAF", -35, -10, 10, 42),
        ("SAH", 5, 37, -18, 52),
        ("CEA", 28, 55, 45, 128),
        ("GLB", -60, 75, -180, 180),
    ]

    fig = plt.figure(figsize=(11.5, 7.2), facecolor="white")
    gs = gridspec.GridSpec(2, 4, width_ratios=[1.65, 1.65, 0.65, 1.15], height_ratios=[1.0, 1.0], hspace=0.64, wspace=0.22)

    col_245 = PALETTE["ssp245"]
    col_585 = PALETTE["ssp585"]

    row_specs = [
        (0, oc_245, oc_585, cmaps["seq_lag"], [0, 400, 800, 1200, 1600, 2000, 2400], "max",
         r"OC 30-yr GPP deficit ($\mathrm{g\ C\ m^{-2}}$)", (0, 2600), ("a", "b", "c", "d"), 0.0),
        (1, dc_245, dc_585, cmaps["div_shift"], [-10, 0, 10, 20, 30, 40], "both",
         r"Compound drought surge, $\Delta$Comp (pp)", (-10, 45), ("e", "f", "g", "h"), 0.0),
    ]

    lock_rows = []
    for row_i, arr2, arr5, cmap, bounds, ext, cblbl, xlim_z, plbls, vzero in row_specs:
        ax1 = fig.add_subplot(gs[row_i, 0], projection=ccrs.PlateCarree())
        ax2 = fig.add_subplot(gs[row_i, 1], projection=ccrs.PlateCarree())
        ax3 = fig.add_subplot(gs[row_i, 2])
        ax4 = fig.add_subplot(gs[row_i, 3])

        _draw_rect_step(ax1, lon, lat, arr2, cmap, bounds, ext, plbls[0], "SSP2-4.5 (n=5, 4 fam.)", show_lat=True)
        qm2 = _draw_rect_step(ax2, lon, lat, arr5, cmap, bounds, ext, plbls[1], "SSP5-8.5 (n=10, 8 fam.)", show_lat=False)

        pos1 = ax1.get_position()
        pos2 = ax2.get_position()
        cax = fig.add_axes([pos1.x0 + 0.015, pos1.y0 - 0.064, (pos2.x1 - pos1.x0) - 0.03, 0.018])
        cb = fig.colorbar(qm2, cax=cax, orientation="horizontal", extend=ext, ticks=bounds)
        cb.set_label(cblbl, fontsize=12.6, labelpad=2.5)
        cb.ax.tick_params(labelsize=9.8, length=2.8, width=0.6)
        cb.outline.set_linewidth(0.6)
        cb.outline.set_edgecolor("#333333")

        # Col 3: Dual-scenario zonal profile (with soft pos/neg tinting in row 1 inspired by Liu et al. 2025 CEE Fig. 6)
        c2, m2, s2 = _zonal_stats(lat, arr2)
        c5, m5, s5 = _zonal_stats(lat, arr5)
        if row_i == 1:
            ax3.axvspan(0.0, xlim_z[1], color="#FDECEA", alpha=0.40, zorder=0)
            ax3.axvspan(xlim_z[0], 0.0, color="#EBF5FB", alpha=0.40, zorder=0)
        ax3.axvline(vzero, color="#555555", lw=0.75, ls="--")
        ax3.fill_betweenx(c2, np.clip(m2 - 0.5 * s2, *xlim_z), np.clip(m2 + 0.5 * s2, *xlim_z), color=col_245, alpha=0.22, lw=0)
        ax3.fill_betweenx(c5, np.clip(m5 - 0.5 * s5, *xlim_z), np.clip(m5 + 0.5 * s5, *xlim_z), color=col_585, alpha=0.22, lw=0)
        ax3.plot(m2, c2, color=col_245, lw=1.9, label="SSP2-4.5")
        ax3.plot(m5, c5, color=col_585, lw=1.9, label="SSP5-8.5")
        ax3.set_ylim(-58, 65)
        ax3.set_xlim(*xlim_z)
        ax3.set_yticks([-40, 0, 40])
        ax3.set_yticklabels([])
        ax3.yaxis.tick_right()
        ax3.tick_params(axis="x", labelsize=9.6)
        if row_i == 0:
            ax3.legend(loc="upper right", frameon=False, fontsize=9.8, handlelength=1.1)
        ax3.spines["top"].set_visible(False)
        ax3.spines["left"].set_visible(False)
        ax3.spines["right"].set_linewidth(0.65)
        ax3.spines["bottom"].set_linewidth(0.65)
        ax3.grid(axis="y", lw=0.4, alpha=0.25)
        ax3.text(-0.10, 1.05, plbls[2], transform=ax3.transAxes, fontsize=15.5, fontweight="bold", va="bottom", ha="left", color="#141619")

        # Col 4: Regional + Global boxplots
        ax4.axhline(0.0, color="#666666", lw=0.8, ls="--", zorder=1)
        x_r = np.arange(len(reg_boxes)) * 1.18
        w = 0.40
        for ri, (rcode, la0, la1, lo0, lo1) in enumerate(reg_boxes):
            rm = (lat2d >= la0) & (lat2d <= la1) & (lon2d >= lo0) & (lon2d <= lo1)
            for arr_s, col_s, off in [(arr2, col_245, -w / 2), (arr5, col_585, +w / 2)]:
                vals = arr_s[rm]
                vals = vals[np.isfinite(vals)]
                if vals.size < 3:
                    continue
                q10, q25, med, q75, q90 = np.percentile(vals, [10, 25, 50, 75, 90])
                mu = float(np.mean(vals))
                xp = x_r[ri] + off
                ax4.plot([xp, xp], [q10, q90], color=col_s, lw=1.0, zorder=2)
                ax4.bar(xp, q75 - q25, bottom=q25, width=w * 0.82, color=col_s, alpha=0.58, edgecolor="#222222", lw=0.75, zorder=3)
                ax4.plot([xp - w * 0.4, xp + w * 0.4], [med, med], color="#111111", lw=1.5, zorder=4)
                ax4.scatter([xp], [mu], s=22, marker="x", color="#111111", lw=1.1, zorder=5)

        ax4.set_xticks(x_r)
        ax4.set_xticklabels([b[0] for b in reg_boxes], fontsize=9.8, rotation=35, ha="right")
        ax4.set_ylim(*xlim_z)
        ax4.tick_params(axis="y", labelsize=9.8)
        style_axes(ax4, grid_axis="y")
        ax4.text(-0.22, 1.05, plbls[3], transform=ax4.transAxes, fontsize=15.5, fontweight="bold", va="bottom", ha="left", color="#141619")

        lock_rows.append((ax2, ax3, ax4))

    # Strict vertical [y0, height] locking across every row: a,b,c,d and e,f,g,h flush!
    for ax_m_ref, ax_z_ref, ax_box_ref in lock_rows:
        align_zonal_to_map(fig, ax_m_ref, ax_z_ref, pad=0.008, width=0.088)
        lock_height_to_ref(fig, ax_m_ref, ax_box_ref)

    save_nc_figure(fig, "Fig7_future_spatial_hotspots_regions")
    shutil.copy2(PROJECT_ROOT / "outputs/figures/manuscript/Fig7_future_spatial_hotspots_regions.pdf",
                 PROJECT_ROOT / "latex_submission/figures/main/Fig7.pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
