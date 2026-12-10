#!/usr/bin/env python3
"""
Figure 4 (Stage 9 Nature Communications Refactor):
  a: Compact rectangular PlateCarree (-58S to 65N) 45-yr delta_tau_root diverging map
     (deep blue - white - brick red) + exact-height seamlessly aligned right-side zonal profile.
  b: Clean 4-layer ridgeline KDE across GLEAM Et trend quartiles (Q1-Q4).
  c: Replicated figure04_2.jpg vector SEM layout: 5 spacious high-contrast rounded nodes,
     wide smooth curved arrows routing around nodes, linewidths proportional to |beta|,
     white-backed path labels strictly outside arrows, frameless fit summary in bottom-right.
  No redundant subplot titles or grey boxes.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import cartopy.crs as ccrs
import matplotlib.gridspec as gridspec
from matplotlib.colors import BoundaryNorm
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import matplotlib.pyplot as plt
import netCDF4 as nc4
import numpy as np
from scipy.stats import gaussian_kde

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style_nc import (
    DATA_DIR,
    PALETTE,
    PROJECT_ROOT,
    add_panel_label,
    align_zonal_to_map,
    apply_nc_style,
    figsize_mm,
    get_cmaps,
    save_nc_figure,
    setup_rect_map,
    style_axes,
)


def main() -> int:
    apply_nc_style()
    cmaps = get_cmaps()

    with nc4.Dataset(DATA_DIR / "global_phase2b_gleam_45yr_evolution_0p25.nc", "r") as ds:
        lat = np.asarray(ds.variables["lat"][:], dtype=np.float64)
        lon = np.asarray(ds.variables["lon"][:], dtype=np.float64)
        dtau = np.ma.filled(ds.variables["delta_tau"][:, :], np.nan).astype(np.float32)

    tr_npz = np.load(PROJECT_ROOT / "outputs/audit_v6/gleam_45yr_trend_fdr_maps.npz")
    slope_dec = tr_npz["slope_dec"]
    q_fdr = tr_npz["q_fdr"]

    with nc4.Dataset(DATA_DIR / "global_phase2_metrics_0p25.nc", "r") as ds:
        ai = np.ma.filled(ds.variables["aridity_index_oudin"][:, :], np.nan).astype(np.float32)
        gpp = np.ma.filled(ds.variables["mean_annual_gpp"][:, :], np.nan).astype(np.float32)
        crop = np.ma.filled(ds.variables["crop_pct"][:, :], np.nan).astype(np.float32)
        et_tr = np.ma.filled(ds.variables["gleam_et_trend"][:, :], np.nan).astype(np.float32)

    nat_dry = np.isfinite(ai) & (ai < 0.65) & np.isfinite(gpp) & (gpp >= 150.0) & np.isfinite(crop) & (crop <= 20.0)
    slope_map = np.where(nat_dry & np.isfinite(slope_dec), slope_dec, np.nan)
    fdr_sig = nat_dry & np.isfinite(q_fdr) & (q_fdr < 0.05)

    fig = plt.figure(figsize=figsize_mm(162.0), facecolor="white")
    outer = gridspec.GridSpec(2, 1, height_ratios=[1.05, 1.02], hspace=0.34)

    # Top row: Panel a (45-yr continuous trend map + flush zonal profile) | Panel b (ridgeline KDE)
    top_row = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], width_ratios=[1.62, 0.72], wspace=0.34)
    top_map = gridspec.GridSpecFromSubplotSpec(
        2, 2, subplot_spec=top_row[0, 0],
        height_ratios=[1.0, 0.085], width_ratios=[1.0, 0.21],
        hspace=0.24, wspace=0.04,
    )
    ax_m = fig.add_subplot(top_map[0, 0], projection=ccrs.PlateCarree())
    ax_z = fig.add_subplot(top_map[0, 1])
    cax = fig.add_subplot(top_map[1, 0])
    ax_b = fig.add_subplot(top_row[0, 1])

    bounds = [-1.5, -0.75, -0.25, 0.0, 0.25, 0.75, 1.5]
    cmap = cmaps["div_shift"]
    norm = BoundaryNorm(bounds, cmap.N, extend="both")
    setup_rect_map(ax_m, show_lon_ticks=True, show_lat_ticks=True, tick_fs=6.4)
    qm = ax_m.pcolormesh(lon, lat, slope_map, transform=ccrs.PlateCarree(), cmap=cmap, norm=norm, shading="auto", rasterized=True, zorder=3)
    # Overlay BH-FDR (q < 0.05) significance stippling (strided slightly for crisp legibility)
    sr, sc = np.where(fdr_sig)
    if len(sr) > 0:
        ax_m.scatter(lon[sc], lat[sr], s=0.55, c="#111111", marker=".", linewidths=0, alpha=0.82,
                     transform=ccrs.PlateCarree(), rasterized=True, zorder=5)
    ax_m.text(0.015, 0.04, r"Dots: BH-FDR $q < 0.05$ (AR1-adj)", transform=ax_m.transAxes,
              ha="left", va="bottom", fontsize=6.4, fontweight="bold", color="#111111",
              bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.84), zorder=12)

    cb = fig.colorbar(qm, cax=cax, orientation="horizontal", extend="both", ticks=bounds)
    cb.set_label(r"45-year continuous $\tau_{\mathrm{root}}$ trend (months decade$^{-1}$; 1980–2024, 11-yr sliding)", fontsize=7.5, labelpad=2.0)
    cb.ax.tick_params(labelsize=6.6, length=2.4, width=0.55)
    cb.outline.set_linewidth(0.55)
    cb.outline.set_edgecolor("#333333")
    add_panel_label(ax_m, "a", x=-0.06, y=1.04)

    edges = np.arange(-58.0, 65.5, 2.5)
    centers, means, sds = [], [], []
    for k in range(len(edges) - 1):
        m = (lat >= edges[k]) & (lat < edges[k + 1])
        v = slope_map[m, :]
        v = v[np.isfinite(v)]
        if v.size >= 15:
            centers.append(0.5 * (edges[k] + edges[k + 1]))
            means.append(float(np.mean(v)))
            sds.append(float(np.std(v)))
    centers, means, sds = np.asarray(centers), np.asarray(means), np.asarray(sds)
    ax_z.axvline(0.0, color="#555555", lw=0.65, ls="--")
    ax_z.fill_betweenx(centers, np.clip(means - sds, -1.6, 1.6), np.clip(means + sds, -1.6, 1.6), color="#B2182B", alpha=0.20, lw=0)
    ax_z.plot(means, centers, color="#B2182B", lw=1.3)
    ax_z.set_ylim(-58, 65)
    ax_z.set_xlim(-1.6, 1.6)
    ax_z.set_yticks([-40, 0, 40])
    ax_z.set_yticklabels([])
    ax_z.yaxis.tick_right()
    ax_z.xaxis.tick_top()
    ax_z.xaxis.set_label_position("top")
    ax_z.set_xlabel(r"mo dec$^{-1}$", fontsize=6.8, labelpad=2.0)
    ax_z.tick_params(axis="x", labelsize=6.4, length=2.2, width=0.55)
    ax_z.spines["left"].set_visible(False)
    ax_z.spines["bottom"].set_visible(False)
    ax_z.spines["top"].set_linewidth(0.6)
    ax_z.spines["right"].set_linewidth(0.6)
    ax_z.grid(axis="y", lw=0.35, alpha=0.25)

    # Bottom row: Full-width spacious 3-column vector SEM (Panel c)
    ax_c = fig.add_subplot(outer[1])

    # Panel b: Clean ridgeline KDE across GLEAM Et trend quartiles
    m_q = nat_dry & np.isfinite(dtau) & np.isfinite(et_tr)
    et_v, dt_v = et_tr[m_q], dtau[m_q]
    q_edges = np.quantile(et_v, [0.0, 0.25, 0.50, 0.75, 1.0])
    x_grid = np.linspace(-5.5, 5.5, 220)
    q_cols = ["#1B4F8A", "#5B9BD5", "#E67E22", "#B2182B"]
    q_lbls = ["Q1 (Drying)", "Q2", "Q3", "Q4 (Wetting)"]

    ax_b.axvline(0.0, color="#555555", lw=0.75, ls="--", zorder=1)
    for qi in range(4):
        mq = (et_v >= q_edges[qi]) & (et_v <= q_edges[qi + 1] if qi == 3 else et_v < q_edges[qi + 1])
        vals = dt_v[mq]
        vc = vals[(vals >= -7.5) & (vals <= 7.5)]
        dens = gaussian_kde(vc, bw_method=0.32)(x_grid)
        ridge = 0.84 * dens / max(np.max(dens), 1e-6)
        base = qi * 1.0
        ax_b.fill_between(x_grid, base, base + ridge, color=q_cols[qi], alpha=0.58, lw=0, zorder=2 + qi)
        ax_b.plot(x_grid, base + ridge, color=q_cols[qi], lw=1.2, zorder=3 + qi)
        mu = float(np.mean(vals))
        ax_b.plot([mu, mu], [base, base + 0.55], color="#111111", lw=1.35, zorder=6 + qi)
        ax_b.text(5.3, base + 0.22, f"{mu:+.2f} mo", ha="right", va="bottom", fontsize=6.8, fontweight="bold", color=q_cols[qi])

    ax_b.set_yticks([0.25, 1.25, 2.25, 3.25])
    ax_b.set_yticklabels(q_lbls, fontsize=7.0)
    ax_b.set_xlim(-5.5, 5.5)
    ax_b.set_ylim(-0.05, 4.15)
    ax_b.set_xlabel(r"45-yr $\Delta\tau_{\mathrm{root}}$ (months)")
    ax_b.text(0.04, 0.97, r"$\rho = +0.222$***", transform=ax_b.transAxes, ha="left", va="top", fontsize=7.0, fontweight="bold", color="#22252A")
    style_axes(ax_b, grid_axis="x")
    add_panel_label(ax_b, "b", x=-0.26, y=1.04)

    # Panel c: Full-width spacious 3-column vector SEM with zero arrow/node/label overlaps
    ax_c.set_xlim(0.0, 16.0)
    ax_c.set_ylim(-0.35, 7.25)
    ax_c.axis("off")

    nodes = {
        "gpp": (1.85, 4.10, 3.00, 1.32, "#1E8449", "Greening\n(GPP trend)"),
        "et":  (7.90, 6.15, 3.20, 1.32, "#1F618D", "Transpiration\n($E_{\\mathrm{t}}$ trend)"),
        "tau": (7.90, 2.95, 3.20, 1.32, "#D35400", "Soil memory\n($\\tau_{\\mathrm{root}}$)"),
        "res": (14.05, 6.15, 3.20, 1.32, "#148F77", "Drought\nresistance"),
        "p90": (14.05, 2.65, 3.20, 1.32, "#B03A2E", "P90 recovery\nlag"),
    }
    for k, (cx, cy, w, h, col, txt) in nodes.items():
        ax_c.add_patch(FancyBboxPatch((cx - w/2, cy - h/2), w, h, boxstyle="round,pad=0.06,rounding_size=0.25",
                                      facecolor=col, edgecolor=col, alpha=0.18, linewidth=0, zorder=2))
        ax_c.add_patch(FancyBboxPatch((cx - w/2, cy - h/2), w, h, boxstyle="round,pad=0.06,rounding_size=0.25",
                                      facecolor="none", edgecolor=col, linewidth=1.6, zorder=3))
        ax_c.text(cx, cy, txt, ha="center", va="center", fontsize=8.2, fontweight="bold", color="#111111", zorder=4)

    def _arrow(p0, p1, beta, lbl, col, rad=0.0, ls="-", lpos=None):
        lw = max(1.20, 1.00 + 5.6 * abs(beta))
        ax_c.add_patch(FancyArrowPatch(
            p0, p1, connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=6.4,head_width=3.4",
            color=col, lw=lw, linestyle=ls, zorder=5,
        ))
        lx, ly = lpos if lpos is not None else (0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1]) + 0.25)
        ax_c.text(lx, ly, lbl, ha="center", va="center", fontsize=7.8, fontweight="bold", color=col, zorder=7,
                  bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="none", alpha=0.98))

    # Wide smooth curved arrows strictly routing around nodes; uniform 3-decimal labels & clean spacing
    _arrow((3.42, 4.50), (6.22, 6.00), +0.440, "+0.440***", "#D35400", rad=-0.14, lpos=(4.45, 5.88))
    _arrow((7.90, 5.42), (7.90, 3.68), +0.110, "+0.110***", "#D35400", rad=0.0, lpos=(6.55, 4.55))
    _arrow((9.58, 5.90), (12.38, 3.22), +0.049, "+0.049**", "#D35400", rad=-0.18, lpos=(11.45, 5.25))
    _arrow((9.58, 3.45), (12.38, 5.82), +0.114, "+0.114***", "#D35400", rad=0.18, lpos=(10.35, 4.10))
    _arrow((9.58, 2.82), (12.38, 2.66), +0.157, "+0.157***", "#D35400", rad=0.0, lpos=(10.98, 2.08))
    _arrow((2.05, 3.38), (12.38, 2.05), -0.072, "Direct −0.072***", "#1F618D", rad=0.22, ls="--", lpos=(5.80, 1.05))

    # Frameless fit & indirect summary strictly inside Panel c bottom-right
    ax_c.text(
        15.85, -0.25,
        r"SEM ($n = 36,113$; $2^\circ$ cluster SE; VPD, $\mathrm{AI}_{\mathrm{oudin}}$)" "\n"
        r"Indirect penalty: $+0.026$ (36%) | GBDT $R^2$: 0.315 / 0.234",
        ha="right", va="bottom", fontsize=7.6, color="#22252A",
    )
    add_panel_label(ax_c, "c", x=-0.03, y=1.02)

    # Seamless exact-height alignment of right-side zonal profile and Panel b to rectangular map
    align_zonal_to_map(fig, ax_m, ax_z, pad=0.005, width=0.075)

    save_nc_figure(fig, "Fig4_evolution_attribution_sem")
    shutil.copy2(PROJECT_ROOT / "outputs/figures/manuscript/Fig4_evolution_attribution_sem.pdf",
                 PROJECT_ROOT / "latex_submission/figures/main/Fig4.pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
