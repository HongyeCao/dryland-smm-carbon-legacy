#!/usr/bin/env python3
"""
Figure 7 (2x1 layout, 0 bar charts, diversified NC visual grammar):
  a (Top full-width): SSP5-8.5 late obs-constrained 30-yr carbon loss panoramic map (#D6D6D6 land,
                      top-layer coastlines) with crisp dashed bounding boxes & codes for the 6
                      canonical dryland regions (WNA, SAM, SAH, SAF, CEA, AUS) + right Zonal profile.
  b (Bottom full-width): 6-Region Vertical Half-Violin / Boxplot + Individual 10-ESM Jitter
                         showing full SSP5-8.5 OC carbon-loss distributions, overlaid with historical
                         1.0 deg OBS diamond markers and crisp top stats (median Pg C, mult, agree %).
"""

from __future__ import annotations

from pathlib import Path

import cartopy.crs as ccrs
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import matplotlib.pyplot as plt
import netCDF4 as nc4
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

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

CACHE_3B3 = Path("/tmp/smm_nc_cache/cmip6_3b3_spatial")
EARTH_RADIUS_M = 6371000.0

# 100% IDENTICAL 6-region definitions to Step 3B-2 & Step 3B-3
REGIONS = [
    ("Australia", "AUS", -40.0, -10.0, 112.0, 155.0),
    ("Western North America", "WNA", 20.0, 55.0, -128.0, -95.0),
    ("South America Drylands", "SAM", -55.0, -5.0, -82.0, -34.0),
    ("Southern Africa", "SAF", -35.0, -10.0, 10.0, 42.0),
    ("Sahel & North Africa", "SAH", 5.0, 37.0, -18.0, 52.0),
    ("Central & East Asia / Loess Plateau", "CEA", 28.0, 55.0, 45.0, 128.0),
]


def compute_area_2d(lats: np.ndarray, n_lon: int) -> np.ndarray:
    lat_s = np.deg2rad(lats - 0.5)
    lat_n = np.deg2rad(lats + 0.5)
    a1d = (EARTH_RADIUS_M ** 2) * np.deg2rad(1.0) * np.abs(np.sin(lat_n) - np.sin(lat_s))
    return np.broadcast_to(a1d[:, None], (len(lats), n_lon))


def load_individual_regional_oc(lats: np.ndarray, lons: np.ndarray) -> dict[str, np.ndarray]:
    """Load exact per-model SSP5-8.5 2071-2100 OC carbon loss (Pg C) for each of the 6 regions."""
    lat2d, lon2d = np.meshgrid(lats, lons, indexing="ij")
    area_2d = compute_area_2d(lats, len(lons))
    out: dict[str, list[float]] = {r[0]: [] for r in REGIONS}

    for npz_p in sorted(CACHE_3B3.glob("spatial_*.npz")):
        d = np.load(npz_p)
        if "ssp585_2071_2100_c_tot_gm2" not in d:
            continue
        ctot = d["ssp585_2071_2100_c_tot_gm2"].astype(np.float64)
        hmask = d["hist_dry_mask"] == 1
        sf = float(d["sf_ctot"][0])
        for rname, _, lat0, lat1, lon0, lon1 in REGIONS:
            mm = hmask & (lat2d >= lat0) & (lat2d <= lat1) & (lon2d >= lon0) & (lon2d <= lon1)
            val_pg = float(np.nansum(ctot[mm] * area_2d[mm]) / 1e15) * sf
            out[rname].append(val_pg)
    return {k: np.asarray(v, dtype=np.float64) for k, v in out.items()}


def main() -> int:
    apply_nc_style()
    cmaps = get_cmaps()

    with nc4.Dataset(DATA_DIR / "phase3b3_cmip6_spatial_mme_1p0.nc", "r") as ds:
        lat = np.asarray(ds.variables["lat"][:], dtype=np.float64)
        lon = np.asarray(ds.variables["lon"][:], dtype=np.float64)
        oc_ctot = np.ma.filled(ds.variables["ssp585_2071_2100_oc_c_tot_gm2_med"][:, :], np.nan).astype(np.float32)

    reg_df = pd.read_csv(TABLE_DIR / "phase3b3_regional_cmip6_summary.csv")
    obs_r = reg_df[reg_df["scenario"] == "obs"].set_index("region")
    fut_r = reg_df[(reg_df["scenario"] == "ssp585") & (reg_df["period"] == "2071-2100")].set_index("region")
    indiv_reg = load_individual_regional_oc(lat, lon)

    fig = plt.figure(figsize=figsize_mm(154.0))
    outer = gridspec.GridSpec(2, 1, height_ratios=[1.20, 1.05], hspace=0.35)

    # Top row: Panoramic map a with 6 dashed region boxes + Zonal profile
    top = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], width_ratios=[1.0, 0.16], wspace=0.03)
    ax_a = fig.add_subplot(top[0, 0], projection=ccrs.Robinson())
    ax_az = fig.add_subplot(top[0, 1])

    setup_robinson_map(ax_a, clip_antarctica=True)
    im_a = ax_a.pcolormesh(
        lon, lat, oc_ctot, transform=ccrs.PlateCarree(),
        cmap=cmaps["seq_lag"], vmin=0.0, vmax=2400.0, shading="auto", rasterized=True, zorder=3
    )

    # Overlay crisp dashed boxes & codes for the 6 canonical dryland regions
    for rname, code, lat0, lat1, lon0, lon1 in REGIONS:
        rect = Rectangle(
            (lon0, lat0), lon1 - lon0, lat1 - lat0,
            facecolor="none", edgecolor="#3A3E44", lw=0.65, ls="--",
            transform=ccrs.PlateCarree(), zorder=11,
        )
        ax_a.add_patch(rect)
        # Place concise region code cleanly at top-left / top-right corner of each box
        tx = lon0 + 2.5 if code not in ("WNA", "AUS") else lon0 + 2.0
        ty = lat1 - 2.0 if code not in ("SAM",) else lat1 - 2.5
        ax_a.text(
            tx, ty, code, transform=ccrs.PlateCarree(),
            fontsize=5.6, fontweight="bold", color="#1C1E22", ha="left", va="top",
            bbox=dict(facecolor="white", alpha=0.72, edgecolor="none", pad=0.6), zorder=12,
        )

    ax_a.set_title("Obs-constrained 30-yr drought carbon loss (SSP5-8.5, 2071–2100)", pad=6)
    add_panel_label(ax_a, "a", x=-0.06, y=1.06)
    cb_a = fig.colorbar(im_a, ax=ax_a, orientation="horizontal", pad=0.04, fraction=0.046, shrink=0.68, aspect=34, extend="max")
    cb_a.set_label(r"30-yr cumulative carbon loss, $C_{\mathrm{tot}}$ ($\mathrm{g\ C\ m^{-2}}$)", fontsize=6.9)
    cb_a.outline.set_linewidth(0.5)
    cb_a.ax.tick_params(labelsize=6.3, width=0.55)
    plot_zonal_profile(ax_az, lat, oc_ctot, PALETTE["burgundy"], r"$C_{\mathrm{tot}}$" + "\n" + r"($\mathrm{g\ C\ m^{-2}}$)", xlim=(0, 3400), bin_deg=3.0)

    # Bottom row: 6-Region Vertical Half-Violin / Boxplot + Individual 10-ESM Jitter + OBS Diamonds
    ax_b = fig.add_subplot(outer[1, 0])
    x6 = np.arange(6, dtype=float)
    rng = np.random.default_rng(2026)

    for i, (rname, code, *_b) in enumerate(REGIONS):
        vals = indiv_reg[rname]
        v_obs = float(obs_r.loc[rname, "oc_c_tot_PgC_med"])
        v_med = float(fut_r.loc[rname, "oc_c_tot_PgC_med"])
        mult = float(fut_r.loc[rname, "c_tot_mult_vs_hist_med"])
        agr = float(fut_r.loc[rname, "agree_c_tot_gt_hist_pct"])
        is_aus = (code == "AUS")
        col = PALETTE["terracotta"] if is_aus else PALETTE["slate_blue"]

        # Left half-violin (smooth KDE of 10 ESMs)
        lo, hi = float(np.min(vals)), float(np.max(vals))
        pad = 0.12 * max(hi - lo, 0.5)
        yg = np.linspace(max(0.0, lo - pad), hi + pad, 120)
        kde = gaussian_kde(vals, bw_method=0.55)
        d = kde(yg)
        d = 0.30 * d / max(float(np.max(d)), 1e-6)
        ax_b.fill_betweenx(yg, x6[i] - 0.04, x6[i] - 0.04 - d, color=col, alpha=0.32, edgecolor=col, lw=0.7, zorder=2)

        # Compact IQR box & median tick on center-left
        q25, q75 = np.percentile(vals, [25, 75])
        ax_b.plot([x6[i] - 0.04, x6[i] - 0.04], [q25, q75], color=col, lw=3.0, solid_capstyle="round", zorder=3)
        ax_b.plot([x6[i] - 0.22, x6[i] + 0.06], [v_med, v_med], color=PALETTE["burgundy"] if is_aus else "#1D1F23", lw=1.8, zorder=5)

        # Individual 10-ESM jitter points on the right side
        jit = rng.uniform(0.08, 0.26, size=len(vals))
        ax_b.scatter(np.full(len(vals), x6[i]) + jit, vals, s=22, color=col, alpha=0.82, edgecolor="white", lw=0.55, zorder=4)

        # Historical 1.0 deg OBS diamond benchmark
        ax_b.scatter([x6[i] + 0.16], [v_obs], s=54, marker="D", facecolor="white", edgecolor=PALETTE["charcoal"], lw=1.2, zorder=6)

        # Clean top annotation cleanly above the KDE violin peak!
        y_top = float(hi + pad) + 0.95
        ax_b.text(
            x6[i], y_top,
            f"{v_med:.1f} Pg C\n({mult:.1f}×, {agr:.0f}%)",
            ha="center", va="bottom", fontsize=5.8,
            fontweight="bold" if (is_aus or code == "CEA") else "normal",
            color=PALETTE["burgundy"] if is_aus else PALETTE["charcoal"],
        )

    ax_b.set_xticks(x6)
    ax_b.set_xticklabels([
        "Australia\n(AUS) ★", "W. N. America\n(WNA)", "S. America\n(SAM)",
        "S. Africa\n(SAF)", "Sahel & N. Afr.\n(SAH)", "C. & E. Asia\n(CEA)",
    ], fontsize=6.4)
    ax_b.get_xticklabels()[0].set_fontweight("bold")
    ax_b.set_xlim(-0.55, 5.55)
    ax_b.set_ylim(0, 39.5)
    ax_b.set_ylabel("Regional 30-yr carbon loss (Pg C)")

    handles = [
        Patch(facecolor=PALETTE["slate_blue"], alpha=0.35, edgecolor=PALETTE["slate_blue"], lw=0.7, label="SSP5-8.5 OC distribution (10 ESMs)"),
        Line2D([0], [0], color="#1D1F23", lw=1.8, label="MME median & IQR"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="white", markeredgecolor=PALETTE["charcoal"], markeredgewidth=1.2, markersize=5.4, label="Historical OBS 1.0° (2000–2024)"),
    ]
    ax_b.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.44, 0.98), ncol=1, frameon=False, fontsize=6.0)
    style_axes(ax_b, grid_axis="y")
    ax_b.set_title("Regional 10-ESM carbon-loss distributions vs. historical observations", pad=5)
    add_panel_label(ax_b, "b", x=-0.08, y=1.06)

    align_zonal_to_map(fig, ax_a, ax_az, pad=0.012, width=0.095)
    save_nc_figure(fig, "Fig7_future_spatial_hotspots_regions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
