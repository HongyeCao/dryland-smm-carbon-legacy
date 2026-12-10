#!/usr/bin/env python3
"""
Flagship Figure 3 (Stage 16 Visual Elevation, 7.6 x 7.2 in, 600 DPI):
  Top row (a + b):
    a: 4x4 Aridity x PFT Balloon Matrix — circles sized by sqrt(n_pixels) and colored
       by b_P90 (clean diverging), so small-sample Semi-arid Forest (n=83) naturally
       shrinks while Arid Shrub & Semi-arid Savanna/Shrub/Grass shine as visual anchors;
       compact sample-size legend below.
    b: Six-region 2D risk-space bubble chart with soft warm upper-right risk tinting,
       non-overlapping labels with fine leader lines, and crisp 1/2/3 Pg C nested size legend.
  Bottom row (c-f):
    4 TRUE geographic aspect-ratio (aspect='equal') equal-height regional zoom-ins
    with dynamic width_ratios = (lon1-lon0)*cos(lat_mid)/(lat1-lat0):
      c Australia, d Sahel, e W. North America (0.25 deg P90, shared warm colorbar),
      f Loess Plateau (true 0.1 deg high-res mean recovery, dedicated mini colorbar).
    Unified Feng ice-blue ocean (#D6EEFF) + pure white non-dryland land, external
    left-aligned panel letters c-f, and white-capsule 100 km scalebars.
"""

from __future__ import annotations

from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib as mpl
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap, TwoSlopeNorm
import netCDF4 as nc4
import numpy as np
import pandas as pd

PROJECT_ROOT = Path("/mnt/e/smm_drought_nc")
DATA_DIR = PROJECT_ROOT / "data/processed"
TABLE_DIR = PROJECT_ROOT / "outputs/tables"
OUT_DIR = PROJECT_ROOT / "outputs/figures/nature_flagship"

WARM_HEX = ["#FFF59D", "#FED976", "#FEB24C", "#FD8D3C", "#FC4E2A", "#E31A1C"]


def _apply_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 6.4,
        "axes.labelsize": 7.0,
        "xtick.labelsize": 6.0,
        "ytick.labelsize": 6.0,
        "axes.linewidth": 0.75,
        "axes.edgecolor": "#111111",
        "xtick.major.size": 2.3,
        "ytick.major.size": 2.3,
        "xtick.major.width": 0.58,
        "ytick.major.width": 0.58,
    })


def _add_scalebar_capsule(ax: plt.Axes, lat_mid: float, lon0: float, lon1: float, loc: str = "br") -> None:
    deg_100 = 100.0 / (111.32 * max(np.cos(np.deg2rad(lat_mid)), 0.25))
    frac_len = np.clip(deg_100 / max(lon1 - lon0, 1.0), 0.12, 0.30)
    if loc == "br":
        x_r, y_b = 0.85, 0.055
        x_l = x_r - frac_len
    else:
        x_l, y_b = 0.08, 0.055
        x_r = x_l + frac_len
    ax.add_patch(FancyBboxPatch(
        (x_l - 0.035, y_b - 0.02), frac_len + 0.07, 0.15,
        boxstyle="round,pad=0.015,rounding_size=0.03",
        transform=ax.transAxes, facecolor="white", edgecolor="#BBBBBB", lw=0.45, alpha=0.88, zorder=8,
    ))
    ax.plot([x_l, x_r], [y_b + 0.025, y_b + 0.025], transform=ax.transAxes, color="#111111", lw=1.5, zorder=9)
    ax.text(0.5 * (x_l + x_r), y_b + 0.05, "100 km", transform=ax.transAxes,
            ha="center", va="bottom", fontsize=5.1, fontweight="bold", color="#111111", zorder=10)


def main() -> int:
    _apply_style()

    ap = pd.read_csv(TABLE_DIR / "phase2b1_gleam_aridity_pft_stratification.csv")
    reg = pd.read_csv(TABLE_DIR / "phase3b2_regional_obs_summary.csv")

    with nc4.Dataset(DATA_DIR / "global_phase2_metrics_0p25.nc", "r") as ds:
        lat = np.asarray(ds.variables["lat"][:], dtype=np.float64)
        lon = np.asarray(ds.variables["lon"][:], dtype=np.float64)
        ai = np.ma.filled(ds.variables["aridity_index_oudin"][:, :], np.nan).astype(np.float32)
        gpp = np.ma.filled(ds.variables["mean_annual_gpp"][:, :], np.nan).astype(np.float32)
        crop = np.ma.filled(ds.variables["crop_pct"][:, :], np.nan).astype(np.float32)
        p90 = np.ma.filled(ds.variables["sev_rec_p90"][:, :], np.nan).astype(np.float32)

    nat_dry = np.isfinite(ai) & (ai < 0.65) & np.isfinite(gpp) & (gpp >= 150.0) & np.isfinite(crop) & (crop <= 20.0)
    p90_map = np.where(nat_dry & np.isfinite(p90), p90, np.nan)

    with nc4.Dataset(DATA_DIR / "loess_mvp_smm_metrics_real.nc", "r") as ds:
        l_lat = np.asarray(ds.variables["lat"][:], dtype=np.float64)
        l_lon = np.asarray(ds.variables["lon"][:], dtype=np.float64)
        l_rec = np.ma.filled(ds.variables["gpp_recovery_mean"][:, :], np.nan).astype(np.float32)

    fig = plt.figure(figsize=(7.6, 6.45), facecolor="white")
    outer = gridspec.GridSpec(2, 1, height_ratios=[1.16, 0.90], hspace=0.20)
    top_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], width_ratios=[1.15, 1.00], wspace=0.40)

    # --- Panel a: 4x4 Aridity x PFT Balloon Matrix (area ~ sqrt(n_pixels), color = b_P90) ---
    ax_a = fig.add_subplot(top_gs[0, 0])
    clim_order = ["Arid", "Semi-arid", "Dry sub-humid", "Humid"]
    clim_lbls = ["Arid", "Semi-arid", "Dry sub-h.", "Humid"]
    pft_order = ["Shrubland", "Savanna", "Grassland", "Forest"]
    sub_ap = ap[ap["stratum_type"] == "Aridity_x_PFT"].copy()

    bm_cmap = plt.get_cmap("RdBu_r")
    bm_norm = TwoSlopeNorm(vmin=-0.30, vcenter=0.0, vmax=0.32)

    ax_a.set_xlim(-0.55, 3.55)
    ax_a.set_ylim(3.55, -0.55)
    for g in range(4):
        ax_a.axhline(g, color="#EBEBEB", lw=0.6, zorder=0)
        ax_a.axvline(g, color="#EBEBEB", lw=0.6, zorder=0)

    for ri, cz in enumerate(clim_order):
        for ci, pf in enumerate(pft_order):
            m = sub_ap[(sub_ap["climate_zone"] == cz) & (sub_ap["pft"] == pf)]
            if len(m) == 0:
                ax_a.text(ci, ri, "—", ha="center", va="center", fontsize=6.5, color="#CCCCCC")
                continue
            r = m.iloc[0]
            npix = int(r["n_pixels"])
            bv, pv = float(r["beta_p90"]), float(r["p_p90_cl2"])
            # Uniformly place ALL numeric + star labels cleanly BELOW every circle (zero circle-edge collision)
            sz = 26.0 + 2.6 * np.sqrt(min(npix, 25000))
            col = bm_cmap(bm_norm(np.clip(bv, -0.30, 0.32)))
            st = "***" if pv < 1e-3 else ("**" if pv < 1e-2 else ("*" if pv < 0.05 else ""))
            ax_a.scatter([ci], [ri - 0.10], s=sz, color=col, edgecolor="#222222", lw=0.75 if st else 0.45, zorder=3)
            ax_a.text(ci, ri + 0.31, f"{bv:+.2f}{st}", ha="center", va="top",
                      fontsize=5.3, fontweight="bold" if st else "normal", color="#111111", zorder=4)

    ax_a.set_xticks(range(4))
    ax_a.set_xticklabels(pft_order, fontsize=6.2)
    ax_a.set_yticks(range(4))
    ax_a.set_yticklabels(clim_lbls, fontsize=6.2)
    ax_a.set_xlabel("Natural plant functional type (PFT)")
    ax_a.set_ylabel("Aridity zone")
    cb_a = fig.colorbar(mpl.cm.ScalarMappable(norm=bm_norm, cmap=bm_cmap), ax=ax_a, orientation="vertical", fraction=0.042, pad=0.03)
    cb_a.set_label(r"$b_{\mathrm{P90}}$ (GS mo mo$^{-1}$)", fontsize=6.2)
    cb_a.ax.tick_params(labelsize=5.5, length=2.0)
    # Compact size legend tucked tightly below Panel a
    ax_a.text(0.02, -0.155, "Bubble area ∝ √n_pixels (n = 83 to 39,963)", transform=ax_a.transAxes,
              ha="left", va="top", fontsize=5.3, color="#555555", style="italic")
    ax_a.text(-0.22, 1.04, "a", transform=ax_a.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="left")

    # --- Panel b: Six-Region 2D Risk Space with Soft Upper-Right Hazard Tint & Nested Size Legend ---
    ax_b = fig.add_subplot(top_gs[0, 1])
    ax_b.axvspan(0.0, 0.58, ymin=(26.9 - 16.5) / (38.5 - 16.5), ymax=1.0, color="#FFF3E6", alpha=0.85, zorder=0)
    ax_b.axvline(0.0, color="#666666", lw=0.75, ls="--", zorder=1)
    ax_b.axhline(26.9, color="#888888", lw=0.65, ls=":", zorder=1)
    ax_b.text(0.56, 27.3, "Global mean (26.9%)", ha="right", va="bottom", fontsize=5.3, color="#666666", style="italic")

    # Non-overlapping label positions with fine grey leader lines
    reg_cfg = {
        "Australia": ("Australia\n(2.91 Pg C)", "#C0392B", (0.31, 35.8), "right"),
        "Sahel & North Africa": ("Sahel\n(2.04 Pg C)", "#D96B27", (0.28, 30.8), "left"),
        "Southern Africa": ("S. Africa\n(1.77 Pg C)", "#7D3C98", (-0.18, 30.2), "left"),
        "Central & East Asia / Loess Plateau": ("C. & E. Asia\n(1.35 Pg C)", "#1E847F", (0.28, 24.4), "left"),
        "Western North America": ("W. N. America\n(1.49 Pg C)", "#2B5C8F", (0.28, 22.0), "left"),
        "South America Drylands": ("S. America\n(3.53 Pg C)", "#626E7B", (-0.19, 23.6), "left"),
    }
    for _, r in reg.iterrows():
        nm = r["region"]
        if nm not in reg_cfg:
            continue
        lbl, col, (lx, ly), ha = reg_cfg[nm]
        bx, by, ct = float(r["b_p90_cl2"]), float(r["legacy_carbon_pct"]), float(r["c_tot_PgC"])
        ax_b.scatter([bx], [by], s=ct * 92.0, color=col, alpha=0.78, edgecolor="#111111", lw=0.75, zorder=4)
        ax_b.annotate(
            lbl, xy=(bx, by), xytext=(lx, ly),
            ha=ha, va="center", fontsize=5.4, fontweight="bold", color=col, zorder=6,
            arrowprops=dict(arrowstyle="-", color="#999999", lw=0.55, shrinkA=2, shrinkB=6),
        )

    # Nested 1 / 2 / 3 Pg C bubble size legend in bottom-right open corner
    for ct_ref, y_off in [(3.0, 0.0), (2.0, -0.4), (1.0, -0.8)]:
        ax_b.scatter([0.46], [18.1 + y_off * 0.4], s=ct_ref * 92.0, facecolors="none", edgecolors="#666666", lw=0.65, zorder=5)
    ax_b.text(0.46, 19.7, "1 / 2 / 3 Pg C", ha="center", va="bottom", fontsize=5.0, color="#555555")

    ax_b.set_xlim(-0.22, 0.58)
    ax_b.set_ylim(16.5, 38.5)
    ax_b.set_xlabel(r"Spatial P90 sensitivity, $b_{\mathrm{P90}}$ (GS mo mo$^{-1}$)")
    ax_b.set_ylabel("Post-drought GPP deficit share (%)")
    ax_b.grid(True, color="#EBEBEB", lw=0.45)
    ax_b.text(-0.18, 1.04, "b", transform=ax_b.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="left")

    # --- Bottom Row (c-f): 4 TRUE-GEOGRAPHIC-ASPECT Equal-Height Regional Zoom-Ins ---
    cmap = ListedColormap(WARM_HEX, name="feng_warm")
    cmap.set_over("#99000D")
    cmap.set_bad("none")
    bounds_p90 = [0, 3, 6, 9, 12, 15, 18]
    norm_p90 = BoundaryNorm(bounds_p90, cmap.N, extend="neither")
    bounds_lp = [0, 0.6, 1.2, 1.8, 2.4, 3.0, 3.6]
    norm_lp = BoundaryNorm(bounds_lp, cmap.N, extend="neither")

    zooms = [
        ("c", "Australia", (113, 154, -38, -14), False, [120, 140], ["120°E", "140°E"], [-35, -20], ["35°S", "20°S"]),
        ("d", "Sahel", (-16, 20, 8, 22), False, [-10, 0, 15], ["10°W", "0°", "15°E"], [10, 20], ["10°N", "20°N"]),
        ("e", "W. N. America", (-122, -98, 26, 46), False, [-116, -104], ["116°W", "104°W"], [30, 42], ["30°N", "42°N"]),
        ("f", "Loess Plateau (0.1°)", (100.5, 114.5, 33.5, 41.5), True, [102, 108, 114], ["102°E", "108°E", "114°E"], [35, 40], ["35°N", "40°N"]),
    ]
    # True geographic width_ratios = (lon1-lon0) * cos(lat_mid) / (lat1-lat0)
    w_ratios = []
    for _, _, (lo0, lo1, la0, la1), _, _, _, _, _ in zooms:
        lat_mid = 0.5 * (la0 + la1)
        w_ratios.append((lo1 - lo0) * np.cos(np.deg2rad(lat_mid)) / (la1 - la0))

    bot_gs = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[1], width_ratios=w_ratios, wspace=0.22)
    z_axes = []
    for zi, (plbl, title, (lo0, lo1, la0, la1), is_loess, xtk, xtl, ytk, ytl) in enumerate(zooms):
        ax = fig.add_subplot(bot_gs[0, zi], projection=ccrs.PlateCarree())
        ax.set_extent([lo0, lo1, la0, la1], crs=ccrs.PlateCarree())
        ax.set_facecolor("#D6EEFF")
        ax.add_feature(cfeature.LAND, facecolor="#FFFFFF", edgecolor="none", zorder=1)
        if is_loess:
            ax.pcolormesh(l_lon, l_lat, l_rec, transform=ccrs.PlateCarree(),
                          cmap=cmap, norm=norm_lp, shading="auto", rasterized=True, zorder=2)
        else:
            ax.pcolormesh(lon, lat, p90_map, transform=ccrs.PlateCarree(),
                          cmap=cmap, norm=norm_p90, shading="auto", rasterized=True, zorder=2)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.35, edgecolor="#444444", zorder=4)
        ax.add_feature(cfeature.BORDERS, linewidth=0.25, edgecolor="#888888", zorder=3)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks(xtk, crs=ccrs.PlateCarree())
        ax.set_xticklabels(xtl, fontsize=4.9)
        ax.set_yticks(ytk, crs=ccrs.PlateCarree())
        ax.set_yticklabels(ytl, fontsize=4.9)
        ax.tick_params(axis="both", direction="out", length=1.8, width=0.50, pad=1.2)
        # External panel letter left-aligned strictly clear of title
        ax.text(-0.08 if plbl == "e" else 0.0, 1.05, plbl, transform=ax.transAxes, fontsize=9.2, fontweight="bold",
                va="bottom", ha="left", color="#111111")
        ax.set_title(title, fontsize=5.7 if plbl == "e" else 6.1, fontweight="bold", pad=3.8, loc="right" if plbl in ("e", "f") else "center", color="#111111")
        _add_scalebar_capsule(ax, 0.5 * (la0 + la1), lo0, lo1, loc="bl" if is_loess else "br")
        for sp in ax.spines.values():
            sp.set_linewidth(0.80)
            sp.set_color("#111111")
        z_axes.append(ax)

    # Lock all 4 zoom-ins to exact same height after draw, then place shared c-e cbar + dedicated f cbar
    fig.canvas.draw()
    min_h = min(ax.get_position().height for ax in z_axes)
    y0_ref = min(ax.get_position().y0 for ax in z_axes)
    for ax in z_axes:
        p = ax.get_position()
        ax.set_position([p.x0, y0_ref, p.width, min_h])

    fig.canvas.draw()
    p_c, p_e, p_f = z_axes[0].get_position(), z_axes[2].get_position(), z_axes[3].get_position()
    cax1 = fig.add_axes([p_c.x0 + 0.04, y0_ref - 0.072, (p_e.x1 - p_c.x0) - 0.08, 0.017])
    cb1 = fig.colorbar(mpl.cm.ScalarMappable(norm=norm_p90, cmap=cmap), cax=cax1, orientation="horizontal", extend="max", ticks=bounds_p90)
    cb1.set_label("c–e: Severe-drought P90 recovery lag (GS months, 0.25°)", fontsize=6.2, labelpad=2.0)
    cb1.ax.tick_params(labelsize=5.6, length=1.8, width=0.5)
    cb1.outline.set_linewidth(0.5)

    cax2 = fig.add_axes([p_f.x0, y0_ref - 0.072, p_f.width, 0.017])
    cb2 = fig.colorbar(mpl.cm.ScalarMappable(norm=norm_lp, cmap=cmap), cax=cax2, orientation="horizontal", extend="max", ticks=[0, 1.2, 2.4, 3.6])
    cb2.set_label("f: Mean rec. (mo, 0.1°)", fontsize=5.8, labelpad=2.0)
    cb2.ax.tick_params(labelsize=5.4, length=1.8, width=0.5)
    cb2.outline.set_linewidth(0.5)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png_p, pdf_p = OUT_DIR / "Flagship_Fig3.png", OUT_DIR / "Flagship_Fig3.pdf"
    fig.savefig(png_p, format="png", dpi=600, bbox_inches="tight", pad_inches=0.10)
    fig.savefig(pdf_p, format="pdf", dpi=600, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    print(f"Saved: {png_p} & {pdf_p} (600 dpi)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
