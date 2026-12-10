#!/usr/bin/env python3
"""
Figure 4 Pilot (Nature Portfolio Print-Scale Rebuild, 180 mm = 7.09 in):
  figsize = (7.09, 5.60) in, asymmetric two-row layout (height_ratios=[1.15, 1.0]).
  Top row:
    a (68%): Robinson 45-yr continuous tau_root trend with clean vik blue-white-red
             diverging palette (0 = pure white), BH-FDR q < 0.05 black stippling,
             and pixel-locked right-side zonal profile.
    b (32%): Four-layer ridgeline KDE across GLEAM Et trend quartiles (Q1 deep blue
             -> Q4 brick red) with expanded x-axis (-5.5 to 8.2) placing all four
             mean labels cleanly in a right-aligned white margin column (x=5.6-8.0).
  Bottom row:
    c (100%): Nature-grade 100% ZERO-CROSSING 3-column vector SEM:
              Left: Greening (GPP trend)
              Middle: Transpiration (top), Soil memory (bottom)
              Right: P90 recovery lag (top), Drought resistance (bottom)
              Direct Greening -> P90 arcs cleanly over the top outer perimeter;
              every pair of arrows has ZERO geometric intersection.
"""

from __future__ import annotations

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
from style_nature import (
    AUDIT_V6_DIR,
    DATA_DIR,
    NC_WIDTH,
    PILOT_DIR,
    add_panel_tag,
    align_cbar_to_map,
    align_zonal_to_map,
    apply_nature_style,
    get_nature_cmaps,
    save_nature_fig,
    setup_robinson_map,
    style_clean_axes,
)


def main() -> int:
    apply_nature_style()
    cmaps = get_nature_cmaps()

    tr_npz = np.load(AUDIT_V6_DIR / "gleam_45yr_trend_fdr_maps.npz")
    lat = np.asarray(tr_npz["lat"], dtype=np.float64)
    lon = np.asarray(tr_npz["lon"], dtype=np.float64)
    slope_dec = tr_npz["slope_dec"]
    q_fdr = tr_npz["q_fdr"]

    with nc4.Dataset(DATA_DIR / "global_phase2b_gleam_45yr_evolution_0p25.nc", "r") as ds:
        dtau = np.ma.filled(ds.variables["delta_tau"][:, :], np.nan).astype(np.float32)

    with nc4.Dataset(DATA_DIR / "global_phase2_metrics_0p25.nc", "r") as ds:
        ai = np.ma.filled(ds.variables["aridity_index_oudin"][:, :], np.nan).astype(np.float32)
        gpp = np.ma.filled(ds.variables["mean_annual_gpp"][:, :], np.nan).astype(np.float32)
        crop = np.ma.filled(ds.variables["crop_pct"][:, :], np.nan).astype(np.float32)
        et_tr = np.ma.filled(ds.variables["gleam_et_trend"][:, :], np.nan).astype(np.float32)

    nat_dry = np.isfinite(ai) & (ai < 0.65) & np.isfinite(gpp) & (gpp >= 150.0) & np.isfinite(crop) & (crop <= 20.0)
    slope_map = np.where(nat_dry & np.isfinite(slope_dec), slope_dec, np.nan)
    fdr_sig = nat_dry & np.isfinite(q_fdr) & (q_fdr < 0.05)

    fig = plt.figure(figsize=(NC_WIDTH, 5.60), facecolor="white")
    outer = gridspec.GridSpec(2, 1, height_ratios=[1.15, 1.00], hspace=0.34)
    top_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], width_ratios=[0.66, 0.34], wspace=0.32)

    # --- Panel a (68%): Robinson 45-yr vik trend + BH-FDR dots + flush zonal ---
    sub_a = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=top_gs[0, 0], width_ratios=[1.0, 0.20], wspace=0.03)
    ax_m = fig.add_subplot(sub_a[0, 0], projection=ccrs.Robinson())
    ax_z = fig.add_subplot(sub_a[0, 1])
    cax = fig.add_axes([0.1, 0.5, 0.35, 0.015])

    setup_robinson_map(ax_m)
    bounds = [-1.5, -0.75, -0.25, -0.05, 0.05, 0.25, 0.75, 1.5]
    norm = BoundaryNorm(bounds, cmaps["trend"].N, extend="neither")
    qm = ax_m.pcolormesh(
        lon, lat, slope_map, transform=ccrs.PlateCarree(),
        cmap=cmaps["trend"], norm=norm, shading="auto", rasterized=True, zorder=2,
    )
    sr, sc = np.where(fdr_sig)
    if len(sr) > 0:
        ax_m.scatter(
            lon[sc], lat[sr], s=0.32, c="#111111", marker=".", linewidths=0, alpha=0.85,
            transform=ccrs.PlateCarree(), rasterized=True, zorder=5,
        )
    ax_m.text(
        0.02, 0.04, r"Dots: BH-FDR $q < 0.05$",
        transform=ax_m.transAxes, ha="left", va="bottom",
        fontsize=6.2, fontweight="bold", color="#222222",
        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.86), zorder=10,
    )
    add_panel_tag(ax_m, "a", x=-0.03, y=1.05)

    # Zonal profile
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
    ax_z.axvline(0.0, color="#666666", lw=0.60, ls="--", zorder=1)
    ax_z.fill_betweenx(centers, np.clip(means - sds, -1.6, 1.6), np.clip(means + sds, -1.6, 1.6),
                       color="#9E1F24", alpha=0.18, lw=0, zorder=2)
    ax_z.plot(means, centers, color="#9E1F24", lw=1.15, zorder=3)
    ax_z.set_ylim(-90.0, 90.0)
    ax_z.set_xlim(-1.6, 1.6)
    ax_z.set_xticks([-1, 0, 1])
    ax_z.set_yticks([-60, -30, 0, 30, 60])
    ax_z.set_yticklabels([])
    ax_z.yaxis.tick_right()
    ax_z.xaxis.tick_top()
    ax_z.xaxis.set_label_position("top")
    ax_z.set_xlabel(r"mo dec$^{-1}$", fontsize=6.4, labelpad=2.0)
    ax_z.tick_params(axis="x", labelsize=6.0, length=2.0, width=0.55, pad=1.5)
    ax_z.tick_params(axis="y", length=2.0, width=0.55)
    ax_z.spines["left"].set_visible(False)
    ax_z.spines["bottom"].set_visible(False)
    ax_z.spines["top"].set_linewidth(0.55)
    ax_z.spines["right"].set_linewidth(0.55)
    ax_z.spines["top"].set_color("#444444")
    ax_z.spines["right"].set_color("#444444")
    ax_z.grid(axis="y", color="#EBEBEB", lw=0.45, zorder=0)
    ax_z.set_axisbelow(True)

    # --- Panel b (32%): Ridgeline KDE with clean right-aligned numeric margin (x=5.6..8.2) ---
    ax_b = fig.add_subplot(top_gs[0, 1])
    m_q = nat_dry & np.isfinite(dtau) & np.isfinite(et_tr)
    et_v, dt_v = et_tr[m_q], dtau[m_q]
    q_edges = np.quantile(et_v, [0.0, 0.25, 0.50, 0.75, 1.0])
    x_grid = np.linspace(-5.5, 4.5, 220)
    q_cols = ["#1B4F8A", "#5B94C4", "#E68A45", "#9E1F24"]
    q_lbls = ["Q1 (Drying)", "Q2", "Q3", "Q4 (Wetting)"]

    ax_b.axvline(0.0, color="#666666", lw=0.65, ls="--", zorder=1)
    for qi in range(4):
        mq = (et_v >= q_edges[qi]) & (et_v <= q_edges[qi + 1] if qi == 3 else et_v < q_edges[qi + 1])
        vals = dt_v[mq]
        vc = vals[(vals >= -7.5) & (vals <= 7.5)]
        dens = gaussian_kde(vc, bw_method=0.34)(x_grid)
        ridge = 0.80 * dens / max(np.max(dens), 1e-6)
        base = qi * 1.0
        ax_b.fill_between(x_grid, base, base + ridge, color=q_cols[qi], alpha=0.52, lw=0, zorder=2 + qi)
        ax_b.plot(x_grid, base + ridge, color=q_cols[qi], lw=1.05, zorder=3 + qi)
        mu = float(np.mean(vals))
        ax_b.plot([mu, mu], [base, base + 0.52], color="#111111", lw=1.20, zorder=6 + qi)
        # Strictly inside pure white right column (x = 5.6..8.5)
        ax_b.text(8.55, base + 0.14, f"{mu:+.2f} mo", ha="right", va="bottom",
                  fontsize=6.5, fontweight="bold", color=q_cols[qi], zorder=8)

    ax_b.set_yticks([0.22, 1.22, 2.22, 3.22])
    ax_b.set_yticklabels(q_lbls, fontsize=6.5)
    ax_b.set_xlim(-5.5, 8.7)
    ax_b.set_xticks([-4, 0, 4])
    ax_b.set_ylim(-0.08, 4.18)
    ax_b.set_xlabel(r"45-yr $\Delta\tau_{\mathrm{root}}$ (months)")
    ax_b.text(0.03, 0.98, r"$\rho = +0.222$***", transform=ax_b.transAxes,
              ha="left", va="top", fontsize=6.5, fontweight="bold", color="#222222")
    style_clean_axes(ax_b, grid_axis="x", box=False)
    add_panel_tag(ax_b, "b", x=-0.26, y=1.05)

    # --- Panel c (100%): Nature-grade 100% ZERO-CROSSING 3-column vector SEM ---
    ax_c = fig.add_subplot(outer[1])
    ax_c.set_xlim(0.0, 16.0)
    ax_c.set_ylim(-0.35, 7.95)
    ax_c.axis("off")

    # Zero-crossing topology:
    #   Left center:   Greening (GPP trend)
    #   Middle top:    Transpiration (Et trend)
    #   Middle bottom: Soil memory (tau_root)
    #   Right top:     P90 recovery lag
    #   Right bottom:  Drought resistance
    nodes = {
        "gpp": (2.00, 3.60, 3.20, 1.35, "#2A9D8F", "#EAF6F4", "Greening\n(GPP trend)"),
        "et":  (8.00, 5.20, 3.30, 1.35, "#2B5C8F", "#EAF0F7", "Transpiration\n($E_{\\mathrm{t}}$ trend)"),
        "tau": (8.00, 1.85, 3.30, 1.35, "#D65A31", "#FBF0EC", "Soil memory\n($\\tau_{\\mathrm{root}}$)"),
        "p90": (14.00, 5.20, 3.30, 1.35, "#BE311E", "#FAECEB", "P90 recovery\nlag"),
        "res": (14.00, 1.85, 3.30, 1.35, "#1E847F", "#EAF5F4", "Drought\nresistance"),
    }
    for k, (cx, cy, w, h, ec, fc, txt) in nodes.items():
        ax_c.add_patch(FancyBboxPatch(
            (cx - w / 2, cy - h / 2), w, h,
            boxstyle="round,pad=0.05,rounding_size=0.30",
            facecolor=fc, edgecolor=ec, linewidth=1.35, zorder=3,
        ))
        ax_c.text(cx, cy, txt, ha="center", va="center", fontsize=7.4, fontweight="bold", color="#1A1A1A", zorder=4)

    def _draw_path(p0, p1, beta, lbl, col, rad=0.0, ls="-", lpos=None):
        lw = max(1.05, 0.85 + 5.2 * abs(beta))
        ax_c.add_patch(FancyArrowPatch(
            p0, p1, connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=5.6,head_width=2.9",
            color=col, lw=lw, linestyle=ls, zorder=5,
        ))
        lx, ly = lpos if lpos is not None else (0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1]))
        ax_c.text(
            lx, ly, lbl, ha="center", va="center",
            fontsize=7.0, fontweight="bold", color=col, zorder=7,
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.98),
        )

    # 1. Greening -> Transpiration (+0.440***)
    _draw_path((3.66, 3.92), (6.28, 5.02), +0.440, "+0.440***", "#D65A31", rad=-0.08, lpos=(4.75, 4.78))
    # 2. Transpiration -> Soil memory (+0.110***)
    _draw_path((8.00, 4.46), (8.00, 2.60), +0.110, "+0.110***", "#D65A31", rad=0.0, lpos=(6.85, 3.55))
    # 3. Transpiration -> P90 (+0.049**)
    _draw_path((9.72, 5.20), (12.28, 5.20), +0.049, "+0.049**", "#D65A31", rad=0.0, lpos=(11.00, 5.56))
    # 4. Soil memory -> P90 (+0.157***) — straight diagonal, ZERO intersection with any other path!
    _draw_path((9.52, 2.55), (12.48, 4.52), +0.157, "+0.157***", "#D65A31", rad=0.0, lpos=(10.95, 3.68))
    # 5. Soil memory -> Drought resistance (+0.114***)
    _draw_path((9.72, 1.85), (12.28, 1.85), +0.114, "+0.114***", "#D65A31", rad=0.0, lpos=(11.00, 2.24))
    # 6. Greening -> P90 (Direct -0.072***) — wide smooth outer arc over the TOP, ZERO crossings!
    _draw_path((2.20, 4.35), (13.65, 5.95), -0.072, "Direct −0.072***", "#2B5C8F", rad=-0.24, ls="--", lpos=(7.95, 7.02))

    # Minimalist frameless fit summary in open bottom-left / bottom-right corner
    ax_c.text(
        15.85, -0.25,
        r"SEM ($n = 36,113$; $2^\circ$ cluster SE; VPD, $\mathrm{AI}_{\mathrm{oudin}}$)" "\n"
        r"Indirect penalty: $+0.026$ (36%) | GBDT $R^2$: 0.315 / 0.234",
        ha="right", va="bottom", fontsize=6.5, color="#333333",
    )
    add_panel_tag(ax_c, "c", x=-0.02, y=1.02)

    # Pixel-exact alignment of zonal profile & sleek horizontal colorbar to Robinson map
    align_zonal_to_map(fig, ax_m, ax_z, pad=0.008, width=0.068)
    align_cbar_to_map(fig, ax_m, cax, pad=0.018, height=0.015, inset_frac=0.04)

    cb = fig.colorbar(qm, cax=cax, orientation="horizontal", extend="both", ticks=[-1.5, -0.75, -0.25, 0.25, 0.75, 1.5])
    cb.ax.set_xticklabels(["−1.5", "−0.75", "−0.25", "0.25", "0.75", "1.5"])
    cb.set_label(r"45-yr continuous $\tau_{\mathrm{root}}$ trend (months decade$^{-1}$; 1980–2024)", fontsize=6.8, labelpad=2.0)
    cb.ax.tick_params(labelsize=6.1, length=2.0, width=0.55, pad=1.5)
    cb.outline.set_linewidth(0.50)
    cb.outline.set_edgecolor("#444444")

    save_nature_fig(fig, PILOT_DIR / "Fig4_pilot")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
