#!/usr/bin/env python3
"""
Figure 1 (1+2 layout, 0 bar charts, frameless NC editorial polish):
  a: Global severe-drought P90 recovery lag (60S-75N, #D6D6D6 land, top-layer coastlines) + Zonal profile.
  b: 6-bin dual-axis double-edged trade-off (GOSIF + MODIS NIRv) with frameless legend & corner note.
  c: Covariate-adjusted partial dependence with direct right-end curve labels (P95 / P90 / Median)
     and a clean vertical double-arrow showing tail divergence at tau = 11.7 mo.
"""

from __future__ import annotations

import cartopy.crs as ccrs
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import netCDF4 as nc4
import numpy as np
import pandas as pd

from style_nc import (
    DATA_DIR,
    PALETTE,
    TABLE_DIR,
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

    with nc4.Dataset(DATA_DIR / "global_phase2_metrics_0p25.nc", "r") as ds:
        lat = np.asarray(ds.variables["lat"][:], dtype=np.float64)
        lon = np.asarray(ds.variables["lon"][:], dtype=np.float64)
        tau = np.ma.filled(ds.variables["gleam_root_tau"][:, :], np.nan).astype(np.float32)
        p90 = np.ma.filled(ds.variables["sev_rec_p90"][:, :], np.nan).astype(np.float32)
        ai = np.ma.filled(ds.variables["aridity_index_oudin"][:, :], np.nan).astype(np.float32)
        gpp = np.ma.filled(ds.variables["mean_annual_gpp"][:, :], np.nan).astype(np.float32)
        crop = np.ma.filled(ds.variables["crop_pct"][:, :], np.nan).astype(np.float32)
        vpd = np.ma.filled(ds.variables["mean_vpd"][:, :], np.nan).astype(np.float32)
        tp = np.ma.filled(ds.variables["mean_annual_tp"][:, :], np.nan).astype(np.float32)
        dur = np.ma.filled(ds.variables["sev_dur_mean"][:, :], np.nan).astype(np.float32)
        pk = np.ma.filled(ds.variables["sev_peak_spei_mean"][:, :], np.nan).astype(np.float32)
        rec_med = np.ma.filled(ds.variables["sev_rec_med"][:, :], np.nan).astype(np.float32)
        rec_p95 = np.ma.filled(ds.variables["sev_rec_p95"][:, :], np.nan).astype(np.float32)

    nat_dry = np.isfinite(ai) & (ai < 0.65) & np.isfinite(gpp) & (gpp >= 150.0) & np.isfinite(crop) & (crop <= 20.0)
    p90_map = np.where(nat_dry & np.isfinite(p90), p90, np.nan)

    bins_df = pd.read_csv(TABLE_DIR / "global_phase2_gleam_tau_bins_dryland_natural.csv")
    nirv_df = pd.read_csv(TABLE_DIR / "phase3b1_nirv_6bins.csv")

    fig = plt.figure(figsize=figsize_mm(148.0))
    outer = gridspec.GridSpec(2, 1, height_ratios=[1.22, 1.0], hspace=0.33)

    # Top row: Panoramic map a + Zonal profile
    top = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], width_ratios=[1.0, 0.16], wspace=0.03)
    ax_a = fig.add_subplot(top[0, 0], projection=ccrs.Robinson())
    ax_az = fig.add_subplot(top[0, 1])

    setup_robinson_map(ax_a, clip_antarctica=True)
    im_a = ax_a.pcolormesh(
        lon, lat, p90_map, transform=ccrs.PlateCarree(),
        cmap=cmaps["seq_lag"], vmin=0.0, vmax=16.0, shading="auto", rasterized=True, zorder=3
    )
    ax_a.set_title("Severe-drought P90 recovery lag (natural drylands)", pad=6)
    add_panel_label(ax_a, "a", x=-0.06, y=1.06)
    cb_a = fig.colorbar(im_a, ax=ax_a, orientation="horizontal", pad=0.04, fraction=0.046, shrink=0.68, aspect=34, extend="max")
    cb_a.set_label("P90 recovery lag (GS months)", fontsize=6.9)
    cb_a.outline.set_linewidth(0.5)
    cb_a.ax.tick_params(labelsize=6.3, width=0.55)
    plot_zonal_profile(ax_az, lat, p90_map, PALETTE["terracotta"], "P90\n(GS mo)", xlim=(0, 15.5))

    # Bottom row: b & c
    bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], wspace=0.45)
    ax_b = fig.add_subplot(bot[0, 0])
    ax_c = fig.add_subplot(bot[0, 1])

    # Panel b: 6-bin dual-axis trade-off + MODIS NIRv dashed overlay (frameless)
    x_g = bins_df["tau_mean"].values
    x_n = nirv_df["gleam_tau_mean"].values

    l1, = ax_b.plot(x_g, bins_df["sev_res_mean"].values, "-o", color=PALETTE["slate_blue"], lw=1.6, ms=4.8, label="Res. (GOSIF GPP)")
    l2, = ax_b.plot(x_n, nirv_df["nirv_res_mean"].values, "--s", color=PALETTE["light_blue"], lw=1.2, ms=3.8, label="Res. (MODIS NIRv)")
    ax_b.set_xlabel(r"Root-zone soil moisture memory, $\tau_{\mathrm{root}}$ (months)")
    ax_b.set_ylabel("Drought resistance (z-score)", color=PALETTE["slate_blue"])
    ax_b.tick_params(axis="y", labelcolor=PALETTE["slate_blue"])
    ax_b.set_ylim(-1.40, -1.09)
    style_axes(ax_b, grid_axis="x")

    ax_b2 = ax_b.twinx()
    l3, = ax_b2.plot(x_g, bins_df["sev_rec_p90_mean"].values, "-^", color=PALETTE["terracotta"], lw=1.6, ms=5.0, label="P90 (GOSIF GPP)")
    l4, = ax_b2.plot(x_n, nirv_df["nirv_p90_mean"].values, "--d", color=PALETTE["ochre"], lw=1.2, ms=3.8, label="P90 (MODIS NIRv)")
    ax_b2.set_ylabel("P90 recovery lag (GS months)", color=PALETTE["terracotta"])
    ax_b2.tick_params(axis="y", labelcolor=PALETTE["terracotta"])
    ax_b2.spines["top"].set_visible(False)
    ax_b2.spines["right"].set_linewidth(0.7)
    ax_b2.set_ylim(5.8, 10.3)

    ax_b.legend(
        [l1, l2, l3, l4], [h.get_label() for h in (l1, l2, l3, l4)],
        loc="upper left", ncol=2, columnspacing=0.8, handlelength=1.8, frameon=False, fontsize=5.8,
    )
    ax_b.text(
        0.98, 0.04,
        r"$5^\circ\times 5^\circ$ cluster SEs + SoilGrids" + "\n" + r"GPP & NIRv: $p < 10^{-4}$",
        transform=ax_b.transAxes, ha="right", va="bottom", fontsize=5.9, color=PALETTE["mid_gray"],
    )
    ax_b.set_title("Double-edged trade-off", pad=5)
    add_panel_label(ax_b, "b", x=-0.16, y=1.06)

    # Panel c: Covariate-adjusted partial dependence with direct right-end labels + tail gap arrow
    valid = (
        nat_dry & np.isfinite(tau) & (tau > 0) & (tau <= 24)
        & np.isfinite(vpd) & np.isfinite(tp) & np.isfinite(dur) & np.isfinite(pk)
        & np.isfinite(rec_med) & np.isfinite(p90) & np.isfinite(rec_p95)
    )
    X_cov = np.column_stack([np.ones(valid.sum()), vpd[valid], tp[valid], ai[valid], dur[valid], pk[valid]])
    t_v = tau[valid]
    q_edges = np.quantile(t_v, np.linspace(0, 1, 7))
    bx = []
    pd_curves = {k: [] for k in ("med", "p90", "p95")}
    pd_se = {k: [] for k in ("med", "p90", "p95")}

    for name, arr in (("med", rec_med[valid]), ("p90", p90[valid]), ("p95", rec_p95[valid])):
        beta, _, _, _ = np.linalg.lstsq(X_cov, arr, rcond=None)
        adj = arr - (X_cov @ beta) + np.mean(arr)
        for bi in range(6):
            m = (t_v >= q_edges[bi]) & (t_v <= q_edges[bi + 1] if bi == 5 else t_v < q_edges[bi + 1])
            if name == "med":
                bx.append(float(np.mean(t_v[m])))
            pd_curves[name].append(float(np.mean(adj[m])))
            pd_se[name].append(float(np.std(adj[m]) / np.sqrt(m.sum())))

    bx_arr = np.asarray(bx)
    for key, col, lbl, mk in (
        ("p95", PALETTE["burgundy"], "P95", "s"),
        ("p90", PALETTE["terracotta"], "P90", "^"),
        ("med", PALETTE["sage"], "Median", "o"),
    ):
        y = np.asarray(pd_curves[key])
        se = np.asarray(pd_se[key]) * 1.96
        ax_c.fill_between(bx_arr, y - se, y + se, color=col, alpha=0.15, edgecolor="none")
        ax_c.plot(bx_arr, y, f"-{mk}", color=col, lw=1.6, ms=4.6)
        ax_c.text(bx_arr[-1] + 0.35, y[-1], lbl, va="center", ha="left", fontsize=6.5, fontweight="bold", color=col)

    # Minimal vertical double-headed arrow showing tail-vs-median divergence at tau = 11.7 mo
    y_med_end, y_p90_end = pd_curves["med"][-1], pd_curves["p90"][-1]
    x_arr = bx_arr[-1] + 0.10
    ax_c.annotate(
        "", xy=(x_arr, y_p90_end - 0.18), xytext=(x_arr, y_med_end + 0.18),
        arrowprops=dict(arrowstyle="<->", color=PALETTE["terracotta"], lw=0.95),
    )
    ax_c.text(
        x_arr + 0.25, 0.5 * (y_med_end + y_p90_end),
        f"+{y_p90_end - y_med_end:.1f} mo\ntail gap",
        va="center", ha="left", fontsize=6.0, fontweight="bold", color=PALETTE["terracotta"],
    )

    ax_c.set_xlabel(r"Root-zone soil moisture memory, $\tau_{\mathrm{root}}$ (months)")
    ax_c.set_ylabel("Adjusted recovery (GS months)")
    ax_c.set_xlim(1.2, 14.3)
    ax_c.set_ylim(0.4, 11.2)
    style_axes(ax_c)
    ax_c.set_title("Long-tail recovery trap", pad=5)
    add_panel_label(ax_c, "c", x=-0.16, y=1.06)

    align_zonal_to_map(fig, ax_a, ax_az, pad=0.012, width=0.095)
    save_nc_figure(fig, "Fig1_global_double_edged_tradeoff")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
