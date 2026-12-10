#!/usr/bin/env python3
"""
Figure 1 Pilot (Nature Portfolio Print-Scale Rebuild, 180 mm = 7.09 in):
  figsize = (7.09, 5.40) in, 2x2 golden grid.
  a: Global root-zone soil moisture memory (tau_root) on Robinson projection
     with cool teal-blue stepped palette + pixel-locked 2.5 deg zonal profile.
  b: Global severe-drought P90 recovery lag on Robinson projection with pure-warm
     lajolla risk palette + pixel-locked 2.5 deg zonal profile.
  c: Minimalist hairline 4-sided dual-axis trade-off (GOSIF GPP solid, MODIS NIRv dashed).
  d: Refined raincloud plot (right half-violin + left narrow boxplot + mean diamonds
     and connecting trend line, ylim=(-0.5, 29.5), B1 vs B6 bracket at y=26.2).
"""

from __future__ import annotations

import sys
from pathlib import Path

import cartopy.crs as ccrs
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
import netCDF4 as nc4
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style_nature import (
    DATA_DIR,
    NC_WIDTH,
    PILOT_DIR,
    SEMANTIC,
    TABLE_DIR,
    add_panel_tag,
    align_cbar_to_map,
    align_zonal_to_map,
    apply_nature_style,
    get_nature_cmaps,
    save_nature_fig,
    setup_robinson_map,
    style_clean_axes,
)


def _compute_zonal_2p5(lat: np.ndarray, arr2d: np.ndarray):
    edges = np.arange(-58.0, 65.5, 2.5)
    centers, means, sds = [], [], []
    for k in range(len(edges) - 1):
        m = (lat >= edges[k]) & (lat < edges[k + 1])
        v = arr2d[m, :]
        v = v[np.isfinite(v)]
        if v.size >= 15:
            centers.append(0.5 * (edges[k] + edges[k + 1]))
            means.append(float(np.mean(v)))
            sds.append(float(np.std(v)))
    return np.asarray(centers), np.asarray(means), np.asarray(sds)


def _style_zonal_axis(
    ax_z: plt.Axes,
    centers: np.ndarray,
    means: np.ndarray,
    sds: np.ndarray,
    color: str,
    xlim: tuple[float, float],
    xlabel: str,
    xticks: list[float],
) -> None:
    ax_z.fill_betweenx(
        centers,
        np.clip(means - sds, xlim[0], xlim[1]),
        np.clip(means + sds, xlim[0], xlim[1]),
        color=color, alpha=0.20, lw=0, zorder=2,
    )
    ax_z.plot(means, centers, color=color, lw=1.15, zorder=3)
    ax_z.set_ylim(-90.0, 90.0)
    ax_z.set_xlim(*xlim)
    ax_z.set_xticks(xticks)
    ax_z.set_yticks([-60, -30, 0, 30, 60])
    ax_z.set_yticklabels(["60°S", "30°S", "0°", "30°N", "60°N"], fontsize=6.0)
    ax_z.yaxis.tick_right()
    ax_z.xaxis.tick_top()
    ax_z.xaxis.set_label_position("top")
    ax_z.set_xlabel(xlabel, fontsize=6.5, labelpad=2.2)
    ax_z.tick_params(axis="x", labelsize=6.0, length=2.0, width=0.55, pad=1.5)
    ax_z.tick_params(axis="y", labelsize=6.0, length=2.0, width=0.55, pad=1.5)
    ax_z.spines["left"].set_visible(False)
    ax_z.spines["bottom"].set_visible(False)
    ax_z.spines["top"].set_linewidth(0.55)
    ax_z.spines["right"].set_linewidth(0.55)
    ax_z.spines["top"].set_color("#444444")
    ax_z.spines["right"].set_color("#444444")
    ax_z.grid(axis="y", color="#EBEBEB", lw=0.45, zorder=0)
    ax_z.set_axisbelow(True)


def main() -> int:
    apply_nature_style()
    cmaps = get_nature_cmaps()

    with nc4.Dataset(DATA_DIR / "global_phase2_metrics_0p25.nc", "r") as ds:
        lat = np.asarray(ds.variables["lat"][:], dtype=np.float64)
        lon = np.asarray(ds.variables["lon"][:], dtype=np.float64)
        ai = np.ma.filled(ds.variables["aridity_index_oudin"][:, :], np.nan).astype(np.float32)
        gpp = np.ma.filled(ds.variables["mean_annual_gpp"][:, :], np.nan).astype(np.float32)
        crop = np.ma.filled(ds.variables["crop_pct"][:, :], np.nan).astype(np.float32)
        tau = np.ma.filled(ds.variables["gleam_root_tau"][:, :], np.nan).astype(np.float32)
        vpd = np.ma.filled(ds.variables["mean_vpd"][:, :], np.nan).astype(np.float32)
        tp = np.ma.filled(ds.variables["mean_annual_tp"][:, :], np.nan).astype(np.float32)
        dur = np.ma.filled(ds.variables["sev_dur_mean"][:, :], np.nan).astype(np.float32)
        pk = np.ma.filled(ds.variables["sev_peak_spei_mean"][:, :], np.nan).astype(np.float32)
        p90 = np.ma.filled(ds.variables["sev_rec_p90"][:, :], np.nan).astype(np.float32)

    nat_dry = np.isfinite(ai) & (ai < 0.65) & np.isfinite(gpp) & (gpp >= 150.0) & np.isfinite(crop) & (crop <= 20.0)
    tau_map = np.where(nat_dry & np.isfinite(tau) & (tau > 0) & (tau <= 24), tau, np.nan)
    p90_map = np.where(nat_dry & np.isfinite(p90), p90, np.nan)

    g_bins = pd.read_csv(TABLE_DIR / "global_phase2_gleam_tau_bins_dryland_natural.csv")
    n_bins = pd.read_csv(TABLE_DIR / "phase3b1_nirv_6bins.csv")

    fig = plt.figure(figsize=(NC_WIDTH, 5.40), facecolor="white")
    outer = gridspec.GridSpec(2, 1, height_ratios=[1.02, 1.0], hspace=0.40)
    top_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], wspace=0.30)
    bot_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], wspace=0.42)

    # --- Panel a: Global tau_root (Robinson + cool teal-blue + flush zonal) ---
    sub_a = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=top_gs[0, 0], width_ratios=[1.0, 0.22], wspace=0.03)
    ax_ma = fig.add_subplot(sub_a[0, 0], projection=ccrs.Robinson())
    ax_za = fig.add_subplot(sub_a[0, 1])
    cax_a = fig.add_axes([0.1, 0.5, 0.2, 0.015])  # repositioned tightly after draw

    setup_robinson_map(ax_ma)
    bounds_a = [0, 2, 4, 6, 8, 12, 16]
    norm_a = BoundaryNorm(bounds_a, cmaps["tau"].N, extend="neither")
    qm_a = ax_ma.pcolormesh(
        lon, lat, tau_map, transform=ccrs.PlateCarree(),
        cmap=cmaps["tau"], norm=norm_a, shading="auto", rasterized=True, zorder=2,
    )
    add_panel_tag(ax_ma, "a", x=-0.04, y=1.05)

    ca, ma, sa = _compute_zonal_2p5(lat, tau_map)
    _style_zonal_axis(ax_za, ca, ma, sa, SEMANTIC["hydro"], (0, 14), r"$\tau_{\mathrm{root}}$ (mo)", [0, 7, 14])

    # --- Panel b: Global P90 lag (Robinson + pure-warm lajolla + flush zonal) ---
    sub_b = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=top_gs[0, 1], width_ratios=[1.0, 0.22], wspace=0.03)
    ax_mb = fig.add_subplot(sub_b[0, 0], projection=ccrs.Robinson())
    ax_zb = fig.add_subplot(sub_b[0, 1])
    cax_b = fig.add_axes([0.5, 0.5, 0.2, 0.015])

    setup_robinson_map(ax_mb)
    bounds_b = [0, 3, 6, 9, 12, 15, 18]
    norm_b = BoundaryNorm(bounds_b, cmaps["risk"].N, extend="neither")
    qm_b = ax_mb.pcolormesh(
        lon, lat, p90_map, transform=ccrs.PlateCarree(),
        cmap=cmaps["risk"], norm=norm_b, shading="auto", rasterized=True, zorder=2,
    )
    add_panel_tag(ax_mb, "b", x=-0.04, y=1.05)

    cb_lat, mb_lat, sb_lat = _compute_zonal_2p5(lat, p90_map)
    _style_zonal_axis(ax_zb, cb_lat, mb_lat, sb_lat, "#BE311E", (0, 16), "P90 (GS mo)", [0, 8, 16])

    # --- Panel c: Minimalist 4-sided hairline dual-axis trade-off ---
    ax_c = fig.add_subplot(bot_gs[0, 0])
    ax_c2 = ax_c.twinx()
    xg = g_bins["tau_mean"].values
    xn = n_bins["gleam_tau_mean"].values

    l1, = ax_c.plot(xg, g_bins["sev_res_mean"].values, "-o", color=SEMANTIC["veg"], lw=1.45, ms=4.2,
                    mfc=SEMANTIC["veg"], mec="white", mew=0.55, label="Resistance (GOSIF GPP)")
    l2, = ax_c.plot(xn, n_bins["nirv_res_mean"].values, "--s", color=SEMANTIC["veg"], lw=1.10, ms=3.5,
                    mfc="white", mec=SEMANTIC["veg"], mew=0.80, label="Resistance (MODIS NIRv)")
    l3, = ax_c2.plot(xg, g_bins["sev_rec_p90_mean"].values, "-^", color=SEMANTIC["risk"], lw=1.45, ms=4.5,
                     mfc=SEMANTIC["risk"], mec="white", mew=0.55, label="P90 lag (GOSIF GPP)")
    l4, = ax_c2.plot(xn, n_bins["nirv_p90_mean"].values, "--v", color=SEMANTIC["risk"], lw=1.10, ms=3.6,
                     mfc="white", mec=SEMANTIC["risk"], mew=0.80, label="P90 lag (MODIS NIRv)")

    ax_c.set_xlabel(r"Mean $\tau_{\mathrm{root}}$ across sextiles (months)")
    ax_c.set_ylabel("Drought resistance (z-score)", color=SEMANTIC["veg"])
    ax_c2.set_ylabel("P90 recovery lag (GS months)", color=SEMANTIC["risk"], labelpad=3.5)
    ax_c.tick_params(axis="y", colors=SEMANTIC["veg"])
    ax_c2.tick_params(axis="y", colors=SEMANTIC["risk"])
    ax_c.set_ylim(-1.42, -1.07)
    ax_c2.set_ylim(5.6, 9.7)
    style_clean_axes(ax_c, grid_axis="y", box=True)
    for sp in ax_c2.spines.values():
        sp.set_linewidth(0.65)
        sp.set_color("#222222")
    ax_c.legend(handles=[l1, l2, l3, l4], loc="upper left", frameon=False, fontsize=6.2,
                handlelength=1.6, labelspacing=0.35, borderaxespad=0.45)
    add_panel_tag(ax_c, "c", x=-0.18, y=1.05)

    # --- Panel d: Refined Raincloud Plot (right half-violin + left narrow boxplot + mean trend) ---
    ax_d = fig.add_subplot(bot_gs[0, 1])
    valid = (
        nat_dry & np.isfinite(tau) & (tau > 0) & (tau <= 24)
        & np.isfinite(vpd) & np.isfinite(tp) & np.isfinite(dur) & np.isfinite(pk) & np.isfinite(p90)
    )
    X_cov = np.column_stack([np.ones(valid.sum()), vpd[valid], tp[valid], ai[valid], dur[valid], pk[valid]])
    y_p90 = p90[valid]
    beta, _, _, _ = np.linalg.lstsq(X_cov, y_p90, rcond=None)
    p90_adj = np.clip(y_p90 - (X_cov @ beta) + np.mean(y_p90), 0.0, 24.0)
    t_v = tau[valid]
    q_edges = np.quantile(t_v, np.linspace(0, 1, 7))

    bin_data = []
    for bi in range(6):
        m = (t_v >= q_edges[bi]) & (t_v <= q_edges[bi + 1] if bi == 5 else t_v < q_edges[bi + 1])
        bin_data.append(p90_adj[m])

    pos = np.arange(1, 7, dtype=float)
    # Soft cool-blue to warm-terracotta transition
    rc_cols = ["#7BAFD4", "#8EC5C5", "#D6D8C2", "#F4C28C", "#E88B5A", "#C84B31"]

    # Right half-violins
    vp = ax_d.violinplot(bin_data, positions=pos + 0.05, widths=0.68, showmeans=False, showmedians=False, showextrema=False)
    for body, col, xi in zip(vp["bodies"], rc_cols, pos + 0.05):
        verts = body.get_paths()[0].vertices
        verts[:, 0] = np.clip(verts[:, 0], xi, np.inf)
        body.set_facecolor(col)
        body.set_edgecolor("#444444")
        body.set_linewidth(0.55)
        body.set_alpha(0.72)

    # Left narrow boxplots + mean diamonds + connecting trend line
    means_d = []
    for bi, (arr, col) in enumerate(zip(bin_data, rc_cols), start=1):
        q10, q25, med, q75, q90_v = np.percentile(arr, [10, 25, 50, 75, 90])
        mu = float(np.mean(arr))
        means_d.append(mu)
        xb = bi - 0.14
        ax_d.plot([xb, xb], [q10, q90_v], color="#222222", lw=0.70, zorder=3)
        ax_d.bar(xb, q75 - q25, bottom=q25, width=0.16, color="white", edgecolor="#222222", lw=0.65, zorder=4)
        ax_d.plot([xb - 0.08, xb + 0.08], [med, med], color="#222222", lw=1.05, zorder=5)

    ax_d.plot(pos + 0.05, means_d, "-", color="#222222", lw=0.95, alpha=0.85, zorder=6)
    ax_d.scatter(pos + 0.05, means_d, s=16, marker="D", color="#BE311E", edgecolor="white", lw=0.45, zorder=7)

    # Floating B1 vs B6 significance bracket at y = 26.2 (well above y = 24 cap)
    y_brk = 26.2
    ax_d.plot([1.0, 1.0, 6.0, 6.0], [y_brk - 0.8, y_brk, y_brk, y_brk - 0.8], color="#222222", lw=0.75)
    ax_d.text(3.5, y_brk + 0.55, r"$b_{\mathrm{P90}} = +0.270$*** ($p = 1.2 \times 10^{-6}$)",
              ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#222222")

    ax_d.set_xticks(pos)
    ax_d.set_xticklabels([f"B{i}\n({g_bins['tau_mean'].iloc[i-1]:.1f})" for i in range(1, 7)], fontsize=6.4)
    ax_d.set_xlabel(r"$\tau_{\mathrm{root}}$ sextile (mean months)")
    ax_d.set_ylabel("Adjusted P90 lag (GS months)")
    ax_d.set_xlim(0.45, 6.65)
    ax_d.set_ylim(-0.5, 29.5)
    ax_d.set_yticks([0, 6, 12, 18, 24])
    style_clean_axes(ax_d, grid_axis="y", box=False)
    add_panel_tag(ax_d, "d", x=-0.16, y=1.05)

    # Pixel-exact alignment of zonal profiles & sleek horizontal colorbars to Robinson maps
    align_zonal_to_map(fig, ax_ma, ax_za, pad=0.008, width=0.064)
    align_zonal_to_map(fig, ax_mb, ax_zb, pad=0.008, width=0.064)
    align_cbar_to_map(fig, ax_ma, cax_a, pad=0.016, height=0.015, inset_frac=0.04)
    align_cbar_to_map(fig, ax_mb, cax_b, pad=0.016, height=0.015, inset_frac=0.04)

    cb1 = fig.colorbar(qm_a, cax=cax_a, orientation="horizontal", extend="max", ticks=bounds_a)
    cb1.set_label(r"Root-zone memory, $\tau_{\mathrm{root}}$ (months)", fontsize=6.8, labelpad=2.0)
    cb1.ax.tick_params(labelsize=6.2, length=2.0, width=0.55, pad=1.5)
    cb1.outline.set_linewidth(0.50)
    cb1.outline.set_edgecolor("#444444")

    cb2 = fig.colorbar(qm_b, cax=cax_b, orientation="horizontal", extend="max", ticks=bounds_b)
    cb2.set_label("Severe-drought P90 lag (GS months)", fontsize=6.8, labelpad=2.0)
    cb2.ax.tick_params(labelsize=6.2, length=2.0, width=0.55, pad=1.5)
    cb2.outline.set_linewidth(0.50)
    cb2.outline.set_edgecolor("#444444")

    save_nature_fig(fig, PILOT_DIR / "Fig1_pilot")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
