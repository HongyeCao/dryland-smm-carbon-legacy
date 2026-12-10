#!/usr/bin/env python3
"""
Figure 1 (Stage 9 Nature Communications Refactor):
  a, b: Compact rectangular PlateCarree (-58S to 65N) global maps of tau_root and P90 lag
        with high-contrast stepped colorbars (triangular endcaps) and exact-height seamlessly
        aligned 2.5 deg zonal profiles (top x-axis). No redundant subplot titles.
  c: Double-edged resistance vs. P90 recovery trade-off across sextiles (GOSIF + MODIS NIRv).
  d: Black-edged violin plots + embedded white narrow boxplots + clean top significance bracket,
     with generous horizontal separation from panel c.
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
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style_nc import (
    DATA_DIR,
    PALETTE,
    PROJECT_ROOT,
    TABLE_DIR,
    add_panel_label,
    align_zonal_to_map,
    apply_nc_style,
    figsize_mm,
    get_cmaps,
    save_nc_figure,
    setup_rect_map,
    style_axes,
)


def _draw_rect_map_with_zonal(
    fig: plt.Figure,
    slot,
    lon: np.ndarray,
    lat: np.ndarray,
    arr2d: np.ndarray,
    cmap,
    bounds: list[float],
    extend: str,
    cb_label: str,
    panel_lbl: str,
    z_col: str,
    z_xlim: tuple[float, float],
    z_xlabel: str,
) -> tuple[plt.Axes, plt.Axes, plt.Axes]:
    sub = gridspec.GridSpecFromSubplotSpec(
        2, 2, subplot_spec=slot,
        height_ratios=[1.0, 0.085], width_ratios=[1.0, 0.21],
        hspace=0.22, wspace=0.03,
    )
    ax_m = fig.add_subplot(sub[0, 0], projection=ccrs.PlateCarree())
    ax_z = fig.add_subplot(sub[0, 1])
    cax = fig.add_subplot(sub[1, 0])

    setup_rect_map(
        ax_m,
        show_lon_ticks=True,
        show_lat_ticks=True,
        tick_fs=6.0,
        lon_ticks=(-120, -60, 0, 60, 120),
        lat_ticks=(-40, 0, 40),
    )
    norm = BoundaryNorm(bounds, cmap.N, extend=extend)
    qm = ax_m.pcolormesh(
        lon, lat, arr2d, transform=ccrs.PlateCarree(),
        cmap=cmap, norm=norm, shading="auto", rasterized=True, zorder=3,
    )
    add_panel_label(ax_m, panel_lbl, x=-0.09, y=1.05)

    cb = fig.colorbar(qm, cax=cax, orientation="horizontal", extend=extend, ticks=bounds)
    cb.set_label(cb_label, fontsize=7.6, labelpad=2.0)
    cb.ax.tick_params(labelsize=6.4, length=2.2, width=0.55)
    cb.outline.set_linewidth(0.55)
    cb.outline.set_edgecolor("#333333")

    # 2.5 deg zonal mean +/- 1 SD with top independent x-axis
    edges = np.arange(-58.0, 65.5, 2.5)
    centers, means, sds = [], [], []
    for k in range(len(edges) - 1):
        m = (lat >= edges[k]) & (lat < edges[k + 1])
        vals = arr2d[m, :]
        vals = vals[np.isfinite(vals)]
        if vals.size >= 15:
            centers.append(0.5 * (edges[k] + edges[k + 1]))
            means.append(float(np.mean(vals)))
            sds.append(float(np.std(vals)))
    centers = np.asarray(centers)
    means = np.asarray(means)
    sds = np.asarray(sds)

    ax_z.fill_betweenx(
        centers,
        np.maximum(means - sds, z_xlim[0]),
        np.minimum(means + sds, z_xlim[1]),
        color=z_col, alpha=0.22, lw=0,
    )
    ax_z.plot(means, centers, color=z_col, lw=1.25)
    ax_z.set_ylim(-58, 65)
    ax_z.set_xlim(*z_xlim)
    ax_z.set_yticks([-40, 0, 40])
    ax_z.set_yticklabels(["40°S", "0°", "40°N"], fontsize=6.0)
    ax_z.yaxis.tick_right()
    ax_z.xaxis.tick_top()
    ax_z.xaxis.set_label_position("top")
    ax_z.set_xlabel(z_xlabel, fontsize=7.4, labelpad=2.0)
    ax_z.tick_params(axis="x", labelsize=6.0, length=2.2, width=0.55)
    ax_z.tick_params(axis="y", length=2.0, width=0.55)
    ax_z.spines["left"].set_visible(False)
    ax_z.spines["bottom"].set_visible(False)
    ax_z.spines["top"].set_linewidth(0.6)
    ax_z.spines["right"].set_linewidth(0.6)
    ax_z.grid(axis="y", lw=0.35, alpha=0.25, color="#888888")

    return ax_m, ax_z, cax


def main() -> int:
    apply_nc_style()
    cmaps = get_cmaps()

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

    fig = plt.figure(figsize=figsize_mm(146.0), facecolor="white")
    outer = gridspec.GridSpec(2, 1, height_ratios=[1.15, 1.0], hspace=0.34)
    top_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], wspace=0.28)
    bot_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], wspace=0.52)

    # Panel a: Global tau_root map + exact-height zonal profile
    ax_ma, ax_za, _ = _draw_rect_map_with_zonal(
        fig, top_gs[0, 0], lon, lat, tau_map,
        cmap=cmaps["seq_tau"], bounds=[0, 2, 4, 6, 8, 12, 16], extend="max",
        cb_label=r"Root-zone memory, $\tau_{\mathrm{root}}$ (months)",
        panel_lbl="a", z_col="#1B7F6B", z_xlim=(0, 14), z_xlabel=r"$\tau_{\mathrm{root}}$ (mo)",
    )

    # Panel b: Global P90 lag map + exact-height zonal profile
    ax_mb, ax_zb, _ = _draw_rect_map_with_zonal(
        fig, top_gs[0, 1], lon, lat, p90_map,
        cmap=cmaps["seq_lag"], bounds=[0, 3, 6, 9, 12, 15, 18], extend="max",
        cb_label="Severe-drought P90 lag (GS months)",
        panel_lbl="b", z_col="#C0392B", z_xlim=(0, 16), z_xlabel="P90 (GS mo)",
    )
    ax_mb.set_yticklabels([])

    # Panel c: Double-edged trade-off across sextiles (GOSIF + MODIS NIRv)
    ax_c = fig.add_subplot(bot_gs[0, 0])
    ax_c2 = ax_c.twinx()
    xg = g_bins["tau_mean"].values
    xn = n_bins["gleam_tau_mean"].values

    l1, = ax_c.plot(xg, g_bins["sev_res_mean"].values, "-o", color=PALETTE["gpp"], lw=1.8, ms=4.8, mfc=PALETTE["gpp"], mec="white", mew=0.6, label="Resistance (GOSIF GPP)")
    l2, = ax_c.plot(xn, n_bins["nirv_res_mean"].values, "--s", color=PALETTE["gpp"], lw=1.25, ms=4.0, mfc="white", mec=PALETTE["gpp"], mew=0.9, label="Resistance (MODIS NIRv)")
    l3, = ax_c2.plot(xg, g_bins["sev_rec_p90_mean"].values, "-^", color=PALETTE["resid"], lw=1.8, ms=5.2, mfc=PALETTE["resid"], mec="white", mew=0.6, label="P90 lag (GOSIF GPP)")
    l4, = ax_c2.plot(xn, n_bins["nirv_p90_mean"].values, "--v", color=PALETTE["resid"], lw=1.25, ms=4.2, mfc="white", mec=PALETTE["resid"], mew=0.9, label="P90 lag (MODIS NIRv)")

    ax_c.set_xlabel(r"Mean $\tau_{\mathrm{root}}$ across sextiles (months)")
    ax_c.set_ylabel("Drought resistance (z-score)", color=PALETTE["gpp"])
    ax_c2.set_ylabel("P90 recovery lag (GS months)", color=PALETTE["resid"], labelpad=4)
    ax_c.tick_params(axis="y", colors=PALETTE["gpp"])
    ax_c2.tick_params(axis="y", colors=PALETTE["resid"])
    ax_c.set_ylim(-1.42, -1.08)
    ax_c2.set_ylim(5.6, 9.7)
    ax_c.spines["top"].set_visible(False)
    ax_c2.spines["top"].set_visible(False)
    ax_c.grid(axis="y", lw=0.35, alpha=0.25)
    ax_c.legend(handles=[l1, l2, l3, l4], loc="upper left", frameon=False, fontsize=6.4, ncol=1)
    add_panel_label(ax_c, "c", x=-0.18, y=1.05)

    # Panel d: Black-edged violins + embedded white narrow boxplots + clean top bracket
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

    pos = np.arange(1, 7)
    v_cols = ["#4EB3D3", "#7BCCC4", "#CCEBC5", "#FED976", "#FD8D3C", "#E31A1C"]
    vp = ax_d.violinplot(bin_data, positions=pos, widths=0.72, showmeans=False, showmedians=False, showextrema=False)
    for body, col in zip(vp["bodies"], v_cols):
        body.set_facecolor(col)
        body.set_edgecolor("#222222")
        body.set_linewidth(0.75)
        body.set_alpha(0.65)

    # Embedded white narrow boxplot + mean diamonds
    for bi, arr in enumerate(bin_data, start=1):
        q25, med, q75 = np.percentile(arr, [25, 50, 75])
        q10, q90_v = np.percentile(arr, [10, 90])
        mu = float(np.mean(arr))
        ax_d.plot([bi, bi], [q10, q90_v], color="#111111", lw=0.85, zorder=3)
        ax_d.bar(bi, q75 - q25, bottom=q25, width=0.18, color="white", edgecolor="#111111", lw=0.75, zorder=4)
        ax_d.plot([bi - 0.09, bi + 0.09], [med, med], color="#111111", lw=1.2, zorder=5)
        ax_d.scatter([bi], [mu], s=18, marker="D", color="#C0392B", edgecolor="white", lw=0.45, zorder=6)

    # Clean top significance bracket B1 vs B6 (strictly above all violin tips)
    y_brk = 24.4
    ax_d.plot([1, 1, 6, 6], [y_brk - 0.7, y_brk, y_brk, y_brk - 0.7], color="#111111", lw=0.9)
    ax_d.text(3.5, y_brk + 0.5, r"$b_{\mathrm{P90}} = +0.270$*** ($p = 1.2 \times 10^{-6}$, 5° cluster)",
              ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#111111")

    ax_d.set_xticks(pos)
    ax_d.set_xticklabels([f"B{i}\n({g_bins['tau_mean'].iloc[i-1]:.1f})" for i in range(1, 7)], fontsize=6.5)
    ax_d.set_xlabel(r"$\tau_{\mathrm{root}}$ sextile (mean months)")
    ax_d.set_ylabel("Adjusted P90 lag (GS mo)")
    ax_d.set_ylim(0, 28.0)
    style_axes(ax_d, grid_axis="y")
    add_panel_label(ax_d, "d", x=-0.18, y=1.05)

    # Seamless exact-height alignment of zonal profiles to rectangular maps
    align_zonal_to_map(fig, ax_ma, ax_za, pad=0.004, width=0.072)
    align_zonal_to_map(fig, ax_mb, ax_zb, pad=0.004, width=0.072)

    save_nc_figure(fig, "Fig1_global_double_edged_tradeoff")
    shutil.copy2(PROJECT_ROOT / "outputs/figures/manuscript/Fig1_global_double_edged_tradeoff.pdf",
                 PROJECT_ROOT / "latex_submission/figures/main/Fig1.pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
