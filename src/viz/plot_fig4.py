#!/usr/bin/env python3
"""
Figure 4 (1+2 layout, 0 bar charts, diversified NC visual grammar):
  a: 1980-2024 GLEAM delta_tau_root panoramic map (#D6D6D6 land, top-layer coastlines) + Zonal profile.
  b: 4-Layer Ridgeline KDE Plot across GLEAM Et trend quartiles (Q1-Q4) with delta_tau = 0 reference
     and mean markers (-1.52, -1.05, -0.13, +0.49).
  c: Mathematically planar 3-column zero-crossing SEM (+0.44*** placed cleanly below solid red arrow).
"""

from __future__ import annotations

import cartopy.crs as ccrs
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import matplotlib.pyplot as plt
import netCDF4 as nc4
import numpy as np
from scipy.stats import gaussian_kde

from style_nc import (
    DATA_DIR,
    PALETTE,
    add_panel_label,
    align_zonal_to_map,
    apply_nc_style,
    figsize_mm,
    get_cmaps,
    plot_zonal_profile,
    save_nc_figure,
    setup_robinson_map,
    style_axes,
)


def main() -> int:
    apply_nc_style()
    cmaps = get_cmaps()

    with nc4.Dataset(DATA_DIR / "global_phase2b_gleam_45yr_evolution_0p25.nc", "r") as ds:
        lat = np.asarray(ds.variables["lat"][:], dtype=np.float64)
        lon = np.asarray(ds.variables["lon"][:], dtype=np.float64)
        dtau = np.ma.filled(ds.variables["delta_tau"][:, :], np.nan).astype(np.float32)

    with nc4.Dataset(DATA_DIR / "global_phase2_metrics_0p25.nc", "r") as ds:
        ai = np.ma.filled(ds.variables["aridity_index_oudin"][:, :], np.nan).astype(np.float32)
        gpp = np.ma.filled(ds.variables["mean_annual_gpp"][:, :], np.nan).astype(np.float32)
        crop = np.ma.filled(ds.variables["crop_pct"][:, :], np.nan).astype(np.float32)
        et_tr = np.ma.filled(ds.variables["gleam_et_trend"][:, :], np.nan).astype(np.float32)

    nat_dry = np.isfinite(ai) & (ai < 0.65) & np.isfinite(gpp) & (gpp >= 150.0) & np.isfinite(crop) & (crop <= 20.0)
    dtau_map = np.where(nat_dry & np.isfinite(dtau), dtau, np.nan)

    m_q = nat_dry & np.isfinite(dtau) & np.isfinite(et_tr)
    et_v, dt_v = et_tr[m_q], dtau[m_q]
    q_edges = np.quantile(et_v, [0.0, 0.25, 0.50, 0.75, 1.0])

    fig = plt.figure(figsize=figsize_mm(148.0))
    outer = gridspec.GridSpec(2, 1, height_ratios=[1.22, 1.0], hspace=0.34)

    # Top row: Panoramic map a + Zonal profile (unchanged)
    top = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], width_ratios=[1.0, 0.16], wspace=0.03)
    ax_a = fig.add_subplot(top[0, 0], projection=ccrs.Robinson())
    ax_az = fig.add_subplot(top[0, 1])

    setup_robinson_map(ax_a, clip_antarctica=True)
    im_a = ax_a.pcolormesh(
        lon, lat, dtau_map, transform=ccrs.PlateCarree(),
        cmap=cmaps["div_shift"], vmin=-3.0, vmax=3.0, shading="auto", rasterized=True, zorder=3
    )
    ax_a.set_title(r"45-yr soil moisture memory shift, $\Delta\tau_{\mathrm{root}}$ (2002–2024 vs. 1980–2001)", pad=6)
    add_panel_label(ax_a, "a", x=-0.06, y=1.06)
    cb_a = fig.colorbar(im_a, ax=ax_a, orientation="horizontal", pad=0.04, fraction=0.046, shrink=0.68, aspect=34, extend="both")
    cb_a.set_label(r"$\Delta\tau_{\mathrm{root}}$ (months)", fontsize=6.9)
    cb_a.outline.set_linewidth(0.5)
    cb_a.ax.tick_params(labelsize=6.3, width=0.55)
    plot_zonal_profile(ax_az, lat, dtau_map, PALETTE["terracotta"], r"$\Delta\tau$" + "\n(mo)", xlim=(-3.5, 3.5), vline=0.0)

    # Bottom row: 4-Layer Ridgeline KDE b | Planar 3-column SEM c
    bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], width_ratios=[0.90, 1.26], wspace=0.22)
    ax_b = fig.add_subplot(bot[0, 0])
    ax_c = fig.add_subplot(bot[0, 1])

    # Panel b: 4-Layer Ridgeline KDE Plot (Q1-Q4)
    x_grid = np.linspace(-6.0, 6.0, 260)
    ridge_cols = ["#355C7D", "#6C8EA4", "#B88C7A", "#B84A39"]
    q_lbls = ["Q1 (Drying)", "Q2", "Q3", "Q4 (Wetting)"]
    ax_b.axvline(0.0, color="#4A4E54", lw=0.75, ls="--", zorder=1)

    for qi in range(4):
        mq = (et_v >= q_edges[qi]) & (et_v <= q_edges[qi + 1] if qi == 3 else et_v < q_edges[qi + 1])
        vals = dt_v[mq]
        mean_v = float(np.mean(vals))
        vals_clip = vals[(vals >= -8.0) & (vals <= 8.0)]
        kde = gaussian_kde(vals_clip, bw_method=0.32)
        dens = kde(x_grid)
        dens_n = 0.88 * dens / max(np.max(dens), 1e-6)
        base = float(qi)
        col = ridge_cols[qi]
        ax_b.fill_between(x_grid, base, base + dens_n, color=col, alpha=0.45, edgecolor="none", zorder=2 + qi)
        ax_b.plot(x_grid, base + dens_n, color=col, lw=1.15, zorder=3 + qi)
        ax_b.plot([x_grid[0], x_grid[-1]], [base, base], color="#BDBEC2", lw=0.45, zorder=2 + qi)
        # Mean vertical tick inside the ridge
        h_m = float(0.88 * kde([mean_v])[0] / max(np.max(dens), 1e-6))
        ax_b.plot([mean_v, mean_v], [base, base + h_m], color="#1D1F23", lw=1.2, zorder=8)
        tx = mean_v + 0.25 if mean_v >= 0 else mean_v - 0.25
        ha = "left" if mean_v >= 0 else "right"
        ax_b.text(tx, base + 0.42, f"{mean_v:+.2f}", ha=ha, va="center", fontsize=6.0, fontweight="bold", color=col, zorder=9)

    ax_b.set_yticks([0.25, 1.25, 2.25, 3.25])
    ax_b.set_yticklabels(q_lbls, fontsize=6.2)
    ax_b.set_xlim(-5.5, 5.5)
    ax_b.set_ylim(-0.08, 4.15)
    ax_b.set_xlabel(r"45-yr memory shift, $\Delta\tau_{\mathrm{root}}$ (months)")
    ax_b.text(0.03, 0.96, r"$\rho = +0.222$" + "\n" + r"$p < 10^{-300}$",
              transform=ax_b.transAxes, ha="left", va="top", fontsize=5.8, color=PALETTE["mid_gray"])
    style_axes(ax_b, grid_axis="x")
    ax_b.spines["left"].set_visible(False)
    ax_b.tick_params(axis="y", length=0)
    ax_b.set_title(r"$\Delta\tau_{\mathrm{root}}$ density by $E_{\mathrm{t}}$ quartiles", pad=5)
    add_panel_label(ax_b, "b", x=-0.24, y=1.06)

    # Panel c: Planar 3-column zero-crossing SEM (+0.44*** below solid red arrow!)
    ax_c.set_xlim(0.0, 11.6)
    ax_c.set_ylim(0.2, 7.6)
    ax_c.axis("off")

    nodes = {
        "gpp": (1.45, 3.60, "Greening\n(GPP trend)", PALETTE["sage"]),
        "et": (5.60, 5.20, "Transpiration\n" + r"($E_{\mathrm{t}}$ trend)", PALETTE["teal"]),
        "tau": (5.60, 1.70, "Soil Moisture\nMemory " + r"($\tau_{\mathrm{root}}$)", PALETTE["slate_blue"]),
        "p90": (10.05, 5.20, "P90 Recovery\nLag", PALETTE["terracotta"]),
        "res": (10.05, 1.70, "Drought\nResistance", PALETTE["ochre"]),
    }

    bw, bh = 2.45, 1.24
    for _, (nx, ny, text, col) in nodes.items():
        box = FancyBboxPatch(
            (nx - bw / 2, ny - bh / 2), bw, bh,
            boxstyle="round,pad=0.06,rounding_size=0.18",
            facecolor="white", edgecolor=col, linewidth=1.25, zorder=4
        )
        ax_c.add_patch(box)
        ax_c.text(nx, ny, text, ha="center", va="center", fontsize=6.3, fontweight="bold", color=PALETTE["charcoal"], zorder=5)

    def _path(p1, p2, beta_abs, sign, label, lx, ly, rad=0.0, ls="-"):
        col = PALETTE["terracotta"] if sign > 0 else PALETTE["slate_blue"]
        lw = 0.85 + 3.6 * beta_abs
        ax_c.annotate(
            "", xy=p2, xytext=p1,
            arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.24", color=col, lw=lw, ls=ls,
                            connectionstyle=f"arc3,rad={rad}"),
            zorder=3,
        )
        ax_c.text(lx, ly, label, ha="center", va="center", fontsize=5.9, fontweight="bold", color=col, zorder=6)

    # +0.44*** placed cleanly BELOW the solid red arrow, completely clear of the top blue dashed arc!
    _path((2.70, 4.10), (4.32, 5.05), 0.44, +1, "+0.44***", 3.68, 4.18)
    _path((5.60, 4.52), (5.60, 2.38), 0.11, +1, "+0.11***", 4.65, 3.45)
    _path((6.88, 5.20), (8.77, 5.20), 0.049, +1, "+0.049**", 7.82, 5.56)
    _path((6.88, 2.15), (8.82, 4.58), 0.157, +1, "+0.157***\n(Tot +0.167)", 8.72, 3.05)
    _path((6.88, 1.70), (8.77, 1.70), 0.114, +1, "+0.114***", 7.82, 1.24)
    _path((1.45, 4.28), (10.05, 5.88), 0.072, -1, r"Direct $-0.072^{***}$ (Indirect $+0.026$)", 5.75, 7.12, rad=-0.22, ls="--")

    ax_c.set_title(r"Standardized SEM ($2^\circ\times 2^\circ$ cluster SEs)", pad=5)
    add_panel_label(ax_c, "c", x=-0.04, y=1.06)

    align_zonal_to_map(fig, ax_a, ax_az, pad=0.012, width=0.095)
    save_nc_figure(fig, "Fig4_evolution_attribution_sem")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
