#!/usr/bin/env python3
"""
Flagship Figure 4 (Stage 16 Visual Elevation, 7.6 x 6.8 in, 600 DPI):
  Top row (a full width):
    Feng ice-blue rectangular 60S-72N map of 45-yr continuous tau_root trend
    + BH-FDR q < 0.05 black dots + sleek South Pacific colorbar with clean ticks
    (-1.5, -0.5, 0, 0.5, 1.5; zero tick collision or coast touch) + flush zonal profile.
  Bottom row (3-part golden split: b 30% + c SEM 44% + d effect bars 26%):
    b: Smooth 4-layer ridgeline KDE across GLEAM Et trend quartiles (Q1-Q4).
    c: Publication-grade zero-crossing SEM using auto-sizing text bbox capsules
       (zero text overflow!), spacious FancyArrowPatch arrows with shrinkA/shrinkB,
       and path coefficients strictly outside arrows.
    d: Direct / Indirect / Total standardized effect bars on P90 recovery lag with
       crisp numeric value labels at bar tips and soft blue '36% offset' badge.
"""

from __future__ import annotations

from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib as mpl
import matplotlib.gridspec as gridspec
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import FancyArrowPatch
import matplotlib.pyplot as plt
import netCDF4 as nc4
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

PROJECT_ROOT = Path("/mnt/e/smm_drought_nc")
DATA_DIR = PROJECT_ROOT / "data/processed"
AUDIT_V6 = PROJECT_ROOT / "outputs/audit_v6"
TABLE_DIR = PROJECT_ROOT / "outputs/tables"
OUT_DIR = PROJECT_ROOT / "outputs/figures/nature_flagship"

VIK_HEX = ["#1B4F8A", "#5B94C4", "#BBD6EA", "#FFFFFF", "#F7C9B6", "#DF7555", "#9E1F24"]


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


def main() -> int:
    _apply_style()

    tr_npz = np.load(AUDIT_V6 / "gleam_45yr_trend_fdr_maps.npz")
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

    cmap = ListedColormap(VIK_HEX, name="nature_vik")
    cmap.set_under("#10325A")
    cmap.set_over("#6D1114")
    cmap.set_bad("none")
    bounds = [-1.5, -0.75, -0.25, -0.05, 0.05, 0.25, 0.75, 1.5]
    norm = BoundaryNorm(bounds, cmap.N, extend="neither")

    fig = plt.figure(figsize=(7.6, 6.8), facecolor="white")
    outer = gridspec.GridSpec(2, 1, height_ratios=[1.12, 0.96], hspace=0.18)
    top_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], width_ratios=[0.82, 0.18], wspace=0.04)
    bot_gs = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[1], width_ratios=[0.27, 0.49, 0.24], wspace=0.18)

    # --- Panel a: Feng Ice-Blue 45-yr Trend Map + Flush Zonal Profile ---
    ax_m = fig.add_subplot(top_gs[0, 0], projection=ccrs.PlateCarree())
    ax_m.set_extent([-180, 180, -60, 72], crs=ccrs.PlateCarree())
    ax_m.set_facecolor("#D6EEFF")
    ax_m.add_feature(cfeature.LAND, facecolor="#FFFFFF", edgecolor="none", zorder=1)
    ax_m.pcolormesh(lon, lat, slope_map, transform=ccrs.PlateCarree(),
                    cmap=cmap, norm=norm, shading="auto", rasterized=True, zorder=2)
    sr, sc = np.where(fdr_sig)
    if len(sr) > 0:
        ax_m.scatter(lon[sc], lat[sr], s=0.35, c="#111111", marker=".", linewidths=0, alpha=0.82,
                     transform=ccrs.PlateCarree(), rasterized=True, zorder=5)
    ax_m.add_feature(cfeature.COASTLINE, linewidth=0.32, edgecolor="#444444", zorder=4)
    ax_m.add_feature(cfeature.BORDERS, linewidth=0.18, edgecolor="#B0B0B0", zorder=3)

    ax_m.set_xticks([-180, -120, -60, 0, 60, 120, 180], crs=ccrs.PlateCarree())
    ax_m.set_xticklabels(["180°", "120°W", "60°W", "0°", "60°E", "120°E", "180°"], fontsize=6.2)
    ax_m.xaxis.tick_top()
    ax_m.set_yticks([-60, -30, 0, 30, 60], crs=ccrs.PlateCarree())
    ax_m.set_yticklabels(["60°S", "30°S", "0°", "30°N", "60°N"], fontsize=6.2)
    ax_m.tick_params(axis="both", direction="in", length=2.6, width=0.60, pad=2.5)
    for sp in ax_m.spines.values():
        sp.set_linewidth(0.80)
    ax_m.text(0.014, 0.962, "a", transform=ax_m.transAxes, fontsize=9.5, fontweight="bold",
              va="top", ha="left", color="#111111",
              bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88), zorder=10)

    # Clean, narrower South Pacific colorbar with 5 crisp non-overlapping ticks
    cax = ax_m.inset_axes([0.048, 0.14, 0.225, 0.052])
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal",
                      extend="both", ticks=[-1.5, -0.5, 0.0, 0.5, 1.5])
    cb.ax.set_xticklabels(["−1.5", "−0.5", "0", "0.5", "1.5"])
    cb.ax.set_title(r"45-yr $\tau_{\mathrm{root}}$ trend (mo dec$^{-1}$)", fontsize=5.8, fontweight="bold", pad=2.5)
    cb.ax.tick_params(labelsize=5.4, length=1.8, width=0.50, direction="out", pad=1.2)
    cb.outline.set_linewidth(0.55)
    ax_m.text(0.985, 0.04, r"Dots: BH-FDR $q < 0.05$", transform=ax_m.transAxes,
              ha="right", va="bottom", fontsize=5.8, fontweight="bold", color="#111111",
              bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.86), zorder=10)

    # Flush-height right-side zonal profile
    ax_z = fig.add_subplot(top_gs[0, 1])
    edges = np.arange(-58.0, 65.5, 2.5)
    cs, ms, sds = [], [], []
    for k in range(len(edges) - 1):
        mk = (lat >= edges[k]) & (lat < edges[k + 1])
        v = slope_map[mk, :]
        v = v[np.isfinite(v)]
        if v.size >= 15:
            cs.append(0.5 * (edges[k] + edges[k + 1])); ms.append(float(np.mean(v))); sds.append(float(np.std(v)))
    cs, ms, sds = np.asarray(cs), np.asarray(ms), np.asarray(sds)
    ax_z.axvline(0.0, color="#666666", lw=0.60, ls="--", zorder=1)
    ax_z.fill_betweenx(cs, np.clip(ms - sds, -1.6, 1.6), np.clip(ms + sds, -1.6, 1.6), color="#9E1F24", alpha=0.18, lw=0)
    ax_z.plot(ms, cs, color="#9E1F24", lw=1.20)
    ax_z.set_ylim(-60, 72)
    ax_z.set_xlim(-1.6, 1.6)
    ax_z.set_xticks([-1, 0, 1])
    ax_z.set_yticks([-60, -30, 0, 30, 60])
    ax_z.set_yticklabels([])
    ax_z.xaxis.tick_top()
    ax_z.xaxis.set_label_position("top")
    ax_z.set_xlabel(r"mo dec$^{-1}$", fontsize=6.4, labelpad=2.2)
    ax_z.tick_params(axis="both", direction="in", length=2.4, width=0.58)
    for sp in ax_z.spines.values():
        sp.set_linewidth(0.80)

    # --- Panel b (30%): Clean 4-layer Ridgeline KDE ---
    ax_b = fig.add_subplot(bot_gs[0, 0])
    m_q = nat_dry & np.isfinite(dtau) & np.isfinite(et_tr)
    et_v, dt_v = et_tr[m_q], dtau[m_q]
    q_edges = np.quantile(et_v, [0.0, 0.25, 0.50, 0.75, 1.0])
    x_grid = np.linspace(-5.5, 4.4, 220)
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
        ax_b.plot([mu, mu], [base, base + 0.50], color="#111111", lw=1.20, zorder=6 + qi)
        ax_b.text(8.75, base + 0.14, f"{mu:+.2f} mo", ha="right", va="bottom",
                  fontsize=5.8, fontweight="bold", color=q_cols[qi], zorder=8)

    ax_b.set_yticks([0.22, 1.22, 2.22, 3.22])
    ax_b.set_yticklabels(q_lbls, fontsize=5.8)
    ax_b.set_xlim(-5.5, 9.0)
    ax_b.set_xticks([-4, 0, 4])
    ax_b.set_ylim(-0.10, 4.20)
    ax_b.set_xlabel(r"45-yr $\Delta\tau_{\mathrm{root}}$ (months)")
    ax_b.text(0.04, 0.97, r"$\rho = +0.222$***", transform=ax_b.transAxes,
              ha="left", va="top", fontsize=6.0, fontweight="bold", color="#222222")
    ax_b.grid(axis="x", color="#EBEBEB", lw=0.45)
    ax_b.text(-0.32, 1.05, "b", transform=ax_b.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="left")

    # --- Panel c (49%): Auto-Sized BBox Capsule Zero-Crossing SEM (ZERO Overflow, Clean Long Arrows!) ---
    ax_c = fig.add_subplot(bot_gs[0, 1])
    ax_c.set_xlim(-0.8, 12.8)
    ax_c.set_ylim(-0.6, 8.8)
    ax_c.axis("off")

    pts = {
        "gpp": (1.15, 3.60),
        "et":  (6.00, 5.40),
        "tau": (6.00, 1.80),
        "p90": (10.85, 5.40),
        "res": (10.85, 1.80),
    }

    def _arrow_xy(p0, p1, beta, lbl, col, rad=0.0, ls="-", lpos=(0, 0)):
        lw = max(1.0, 0.85 + 3.6 * abs(beta))
        ax_c.add_patch(FancyArrowPatch(
            p0, p1, connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=4.8,head_width=2.5",
            color=col, lw=lw, linestyle=ls, zorder=2,
        ))
        ax_c.text(lpos[0], lpos[1], lbl, ha="center", va="center",
                  fontsize=5.4, fontweight="bold", color=col, zorder=6)

    # Exact border-to-border arrow endpoints outside auto-sized capsules (labels strictly in open whitespace)
    _arrow_xy((2.45, 4.00), (4.45, 5.15), +0.440, "+0.440***", "#D65A31", rad=-0.06, lpos=(3.85, 4.08))
    _arrow_xy((6.00, 4.55), (6.00, 2.65), +0.110, "+0.110***", "#D65A31", rad=0.0,   lpos=(4.55, 3.60))
    _arrow_xy((7.55, 5.40), (9.35, 5.40), +0.049, "+0.049**",  "#D65A31", rad=0.0,   lpos=(8.45, 6.10))
    _arrow_xy((7.35, 2.55), (9.50, 4.65), +0.157, "+0.157***", "#D65A31", rad=0.0,   lpos=(9.25, 3.22))
    _arrow_xy((7.55, 1.80), (9.35, 1.80), +0.114, "+0.114***", "#D65A31", rad=0.0,   lpos=(8.45, 1.05))
    _arrow_xy((1.20, 4.45), (10.75, 6.25), -0.072, "Direct −0.072***", "#2B5C8F", rad=-0.34, ls="--", lpos=(6.00, 8.28))

    # Auto-sized rounded bbox capsules — guaranteed 100% padding around text, ZERO overflow!
    node_meta = [
        ("gpp", "Greening\n(GPP trend)",      "#2A9D8F", "#EAF6F4"),
        ("et",  "Transpiration\n($E_{\\mathrm{t}}$ trend)", "#2B5C8F", "#EAF0F7"),
        ("tau", "Soil memory\n($\\tau_{\\mathrm{root}}$)",  "#D65A31", "#FBF0EC"),
        ("p90", "P90 recovery\nlag",          "#BE311E", "#FAECEB"),
        ("res", "Drought\nresistance",        "#1E847F", "#EAF5F4"),
    ]
    for k, txt, ec, fc in node_meta:
        cx, cy = pts[k]
        ax_c.text(
            cx, cy, txt, ha="center", va="center", fontsize=5.3, fontweight="bold", color="#1A1A1A", zorder=5,
            bbox=dict(boxstyle="round,pad=0.35,rounding_size=0.22", facecolor=fc, edgecolor=ec, linewidth=1.00),
        )

    ax_c.text(6.0, -0.45, r"SEM ($n=36,113$; $2^\circ$ cluster; VPD, AI) | GBDT $R^2$: 0.315 / 0.234",
              ha="center", va="bottom", fontsize=5.2, color="#444444")
    ax_c.text(-0.04, 1.05, "c", transform=ax_c.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="left")

    # --- Panel d (26%): Standardized Direct / Indirect / Total Effect Bars with Value Labels ---
    ax_d = fig.add_subplot(bot_gs[0, 2])
    sem_df = pd.read_csv(TABLE_DIR / "phase2b3_sem_path_effects.csv")
    p90_s = sem_df[sem_df["outcome"] == "sev_rec_p90"].set_index("predictor")
    preds = [("gleam_root_tau", r"$\tau_{\mathrm{root}}$"), ("gleam_et_trend", r"$E_{\mathrm{t}}$ trend"), ("gpp_trend", "Greening")]
    yp = np.arange(len(preds))
    h = 0.24
    ax_d.axvline(0.0, color="#444444", lw=0.70, ls="--", zorder=1)
    for off, col_nm, lbl, col in [
        (+h, "direct_beta", "Direct", "#D65A31"),
        (0.0, "indirect_beta", "Indirect", "#2B5C8F"),
        (-h, "total_beta", "Total", "#333333"),
    ]:
        vals = [float(p90_s.loc[p[0], col_nm]) for p in preds]
        ax_d.barh(yp + off, vals, height=h * 0.88, color=col, alpha=0.86, edgecolor="white", lw=0.35, label=lbl, zorder=3)
        for yi, v in zip(yp + off, vals):
            if abs(v) >= 0.005:
                ha = "left" if v > 0 else "right"
                dx = 0.006 if v > 0 else -0.006
                ax_d.text(v + dx, yi, f"{v:+.3f}", ha=ha, va="center", fontsize=4.8, fontweight="bold", color=col)

    ax_d.set_yticks(yp)
    ax_d.set_yticklabels([p[1] for p in preds], fontsize=5.8)
    ax_d.set_xlim(-0.20, 0.29)
    ax_d.set_xticks([-0.15, 0.0, 0.15])
    ax_d.set_xlabel(r"Std. effect on P90 ($\beta$)", fontsize=6.2)
    ax_d.legend(loc="lower center", bbox_to_anchor=(0.48, 1.01), frameon=False, fontsize=5.2, ncol=3, columnspacing=0.45, handlelength=0.9)
    ax_d.grid(axis="x", color="#EBEBEB", lw=0.45)
    ax_d.text(0.95, 0.94, "36% offset", transform=ax_d.transAxes, ha="right", va="top",
              fontsize=5.3, fontweight="bold", color="#2B5C8F",
              bbox=dict(boxstyle="round,pad=0.22", fc="#EAF0F7", ec="#2B5C8F", lw=0.55))
    ax_d.text(-0.26, 1.05, "d", transform=ax_d.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="left")

    # Pixel-exact flush vertical lock of Panel a zonal profile to map
    fig.canvas.draw()
    pm = ax_m.get_position()
    pz = ax_z.get_position()
    ax_z.set_position([pm.x1 + 0.010, pm.y0, pz.width, pm.height])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png_p, pdf_p = OUT_DIR / "Flagship_Fig4.png", OUT_DIR / "Flagship_Fig4.pdf"
    fig.savefig(png_p, format="png", dpi=600, bbox_inches="tight", pad_inches=0.10)
    fig.savefig(pdf_p, format="pdf", dpi=600, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    print(f"Saved: {png_p} & {pdf_p} (600 dpi)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
