#!/usr/bin/env python3
"""
Flagship Figure 1 — Strict Feng et al. (2021) Commun. Earth Environ. Fig. 1 Style
  figsize = (7.2, 5.2) in, 600 DPI PNG + vector PDF -> outputs/figures/nature_flagship/Flagship_Fig1.*
  a (top-left, 76%): Rectangular lat/lon (60S-72N, 180W-180E), 0.8 pt black box,
     top lon ticks + left lat ticks, ice-blue ocean (#D6EEFF), pure white land (#FFFFFF),
     0.35 pt #444444 coastlines, 0.25 deg P90 recovery lag in warm stepped palette,
     with stepped colorbar embedded directly in South Pacific ocean blank area.
  b (top-right, 24%, pixel-locked flush height with a): 2D Latitude x tau_root (0-16 mo)
     median P90 heatmap using the identical warm stepped palette.
  c (bottom full-width, 0.8 pt black box): Multi-color violins + darker same-hue inner
     boxplots + global natural dryland median dashed line + Kruskal-Wallis/Mann-Whitney
     compact significance letters across 9 real biome/aridity strata.
"""

from __future__ import annotations

from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib as mpl
import matplotlib.gridspec as gridspec
from matplotlib.patches import Rectangle
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
import netCDF4 as nc4
import numpy as np
from scipy import stats

PROJECT_ROOT = Path("/mnt/e/smm_drought_nc")
DATA_DIR = PROJECT_ROOT / "data/processed"
OUT_DIR = PROJECT_ROOT / "outputs/figures/nature_flagship"

WARM_HEX = ["#FFF59D", "#FED976", "#FEB24C", "#FD8D3C", "#FC4E2A", "#E31A1C"]


def _apply_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 6.8,
        "axes.labelsize": 7.5,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "axes.linewidth": 0.80,
        "axes.edgecolor": "#111111",
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.direction": "in",
        "ytick.direction": "in",
    })


def _compact_letters(groups: list[np.ndarray], alpha: float = 0.05) -> list[str]:
    """Compute compact significance letters via pairwise Mann-Whitney U (Bonferroni-corrected)."""
    k = len(groups)
    medians = [float(np.median(g)) for g in groups]
    order = np.argsort(medians)[::-1]  # descending: 'a' = highest median
    n_pairs = k * (k - 1) // 2
    sig = np.zeros((k, k), dtype=bool)
    for i in range(k):
        for j in range(i + 1, k):
            _, p = stats.mannwhitneyu(groups[i], groups[j], alternative="two-sided")
            if p * n_pairs < alpha:
                sig[i, j] = sig[j, i] = True

    # Greedy clique assignment in descending median order
    cliques: list[set[int]] = []
    for idx in order:
        placed = False
        for cl in cliques:
            if all(not sig[idx, m] for m in cl):
                cl.add(idx)
                placed = True
        if not placed:
            cliques.append({idx})

    # Prune redundant subset cliques
    maximal = []
    for cl in cliques:
        if not any(cl < other for other in cliques):
            maximal.append(cl)

    alphabet = "abcdefghijklm"
    letters = ["" for _ in range(k)]
    for li, cl in enumerate(maximal):
        ch = alphabet[li] if li < len(alphabet) else f"z{li}"
        for idx in cl:
            letters[idx] += ch
    return letters


def main() -> int:
    _apply_style()

    with nc4.Dataset(DATA_DIR / "global_phase2_metrics_0p25.nc", "r") as ds:
        lat = np.asarray(ds.variables["lat"][:], dtype=np.float64)
        lon = np.asarray(ds.variables["lon"][:], dtype=np.float64)
        ai = np.ma.filled(ds.variables["aridity_index_oudin"][:, :], np.nan).astype(np.float32)
        gpp = np.ma.filled(ds.variables["mean_annual_gpp"][:, :], np.nan).astype(np.float32)
        crop = np.ma.filled(ds.variables["crop_pct"][:, :], np.nan).astype(np.float32)
        tau = np.ma.filled(ds.variables["gleam_root_tau"][:, :], np.nan).astype(np.float32)
        p90 = np.ma.filled(ds.variables["sev_rec_p90"][:, :], np.nan).astype(np.float32)
        pft = np.ma.filled(ds.variables["pft_group"][:, :], 0).astype(np.int32)

    nat_base = np.isfinite(ai) & np.isfinite(gpp) & (gpp >= 150.0) & np.isfinite(crop) & (crop <= 20.0) & np.isfinite(p90)
    nat_dry = nat_base & (ai < 0.65)
    p90_map = np.where(nat_dry, p90, np.nan)

    cmap = ListedColormap(WARM_HEX, name="feng_warm")
    cmap.set_over("#99000D")
    cmap.set_bad("none")
    bounds = [0, 3, 6, 9, 12, 15, 18]
    norm = BoundaryNorm(bounds, cmap.N, extend="neither")

    fig = plt.figure(figsize=(7.2, 5.2), facecolor="white")
    outer = gridspec.GridSpec(2, 1, height_ratios=[1.15, 0.92], hspace=0.22)
    top_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], width_ratios=[0.76, 0.24], wspace=0.04)

    # --- Panel a: Rectangular Feng et al. (2021) Global Map ---
    ax_a = fig.add_subplot(top_gs[0, 0], projection=ccrs.PlateCarree())
    ax_a.set_extent([-180, 180, -60, 72], crs=ccrs.PlateCarree())
    ax_a.set_facecolor("#D6EEFF")  # Ice-blue ocean
    ax_a.add_feature(cfeature.LAND, facecolor="#FFFFFF", edgecolor="none", zorder=1)
    ax_a.pcolormesh(
        lon, lat, p90_map, transform=ccrs.PlateCarree(),
        cmap=cmap, norm=norm, shading="auto", rasterized=True, zorder=2,
    )
    ax_a.add_feature(cfeature.COASTLINE, linewidth=0.35, edgecolor="#444444", zorder=4)
    ax_a.add_feature(cfeature.BORDERS, linewidth=0.18, edgecolor="#B0B0B0", zorder=3)

    # Linked regional zoom-in bounding boxes matching Fig. 3c-f
    halo_w = [pe.withStroke(linewidth=2.0, foreground="white")]
    zoom_boxes = [
        ("3c", (113, 154, -38, -14), (154.0, -12.0), "right", "bottom"),
        ("3d", (-16, 20, 8, 22),     (-17.8, 22.0),  "right", "top"),
        ("3e", (-122, -98, 26, 46),  (-123.8, 26.0), "right", "bottom"),
        ("3f", (100.5, 114.5, 33.5, 41.5), (116.5, 42.0), "left", "top"),
    ]
    for ztag, (lo0, lo1, la0, la1), (tx, ty), ha, va in zoom_boxes:
        ax_a.add_patch(Rectangle(
            (lo0, la0), lo1 - lo0, la1 - la0,
            fill=False, edgecolor="#1A1A1A", linewidth=0.85,
            transform=ccrs.PlateCarree(), zorder=8,
        ))
        ax_a.text(
            tx, ty, ztag, transform=ccrs.PlateCarree(),
            fontsize=6.5, fontweight="bold", color="#1A1A1A",
            ha=ha, va=va, path_effects=halo_w, zorder=9,
        )

    # Top longitude ticks & left latitude ticks (Feng et al. Fig. 1a)
    ax_a.set_xticks([-180, -120, -60, 0, 60, 120, 180], crs=ccrs.PlateCarree())
    ax_a.set_xticklabels(["180°", "120°W", "60°W", "0°", "60°E", "120°E", "180°"], fontsize=6.4)
    ax_a.xaxis.tick_top()
    ax_a.set_yticks([-60, -30, 0, 30, 60], crs=ccrs.PlateCarree())
    ax_a.set_yticklabels(["60°S", "30°S", "0°", "30°N", "60°N"], fontsize=6.4)
    ax_a.tick_params(axis="both", direction="in", length=2.8, width=0.65, pad=2.5)
    for sp in ax_a.spines.values():
        sp.set_linewidth(0.80)
        sp.set_color("#111111")

    ax_a.text(0.014, 0.962, "a", transform=ax_a.transAxes, fontsize=9.8, fontweight="bold",
              va="top", ha="left", color="#111111",
              bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88), zorder=10)

    # Embedded stepped colorbar strictly in open South Pacific ocean (clear of 30S & Chile)
    cax = ax_a.inset_axes([0.056, 0.145, 0.205, 0.052])
    cb = fig.colorbar(
        mpl.cm.ScalarMappable(norm=norm, cmap=cmap),
        cax=cax, orientation="horizontal", extend="max", ticks=bounds,
    )
    cb.ax.set_title("P90 lag (GS mo)", fontsize=6.4, fontweight="bold", pad=2.8, color="#111111")
    cb.ax.tick_params(labelsize=5.8, length=1.8, width=0.55, direction="out", pad=1.5)
    cb.outline.set_linewidth(0.55)
    cb.outline.set_edgecolor("#222222")

    # --- Panel b: 2D Latitude x tau_root Median P90 Heatmap (flush height with a) ---
    ax_b = fig.add_subplot(top_gs[0, 1])
    lat2d = np.broadcast_to(lat[:, None], p90.shape)
    valid_hm = nat_dry & np.isfinite(tau) & (tau > 0) & (tau <= 16.0)
    lv = lat2d[valid_hm]
    tv = tau[valid_hm]
    pv = p90[valid_hm]

    lat_edges = np.arange(-60.0, 74.0, 2.0)
    tau_edges = np.arange(0.0, 16.5, 0.5)
    hm = np.full((len(lat_edges) - 1, len(tau_edges) - 1), np.nan, dtype=np.float32)
    li = np.digitize(lv, lat_edges) - 1
    ti = np.digitize(tv, tau_edges) - 1
    ok = (li >= 0) & (li < hm.shape[0]) & (ti >= 0) & (ti < hm.shape[1])
    li, ti, pv_ok = li[ok], ti[ok], pv[ok]

    # Fast grouped median via lexsort
    flat_idx = li * hm.shape[1] + ti
    ord_f = np.argsort(flat_idx)
    f_s = flat_idx[ord_f]
    p_s = pv_ok[ord_f]
    uniq, start_idx, cnts = np.unique(f_s, return_index=True, return_counts=True)
    for u, s0, c in zip(uniq, start_idx, cnts):
        if c >= 3:
            hm[u // hm.shape[1], u % hm.shape[1]] = float(np.median(p_s[s0:s0 + c]))

    ax_b.pcolormesh(tau_edges, lat_edges, hm, cmap=cmap, norm=norm, shading="flat", rasterized=True, zorder=2)
    ax_b.set_xlim(0.0, 16.0)
    ax_b.set_ylim(-60.0, 72.0)
    ax_b.set_xticks([0, 4, 8, 12, 16])
    ax_b.set_yticks([-60, -30, 0, 30, 60])
    ax_b.set_yticklabels([])
    ax_b.set_xlabel(r"$\tau_{\mathrm{root}}$ (months)", fontsize=7.2, labelpad=2.5)
    ax_b.tick_params(axis="both", direction="in", length=2.6, width=0.65, pad=2.5)
    for sp in ax_b.spines.values():
        sp.set_linewidth(0.80)
        sp.set_color("#111111")
    ax_b.text(0.95, 0.965, "b", transform=ax_b.transAxes, fontsize=9.8, fontweight="bold",
              va="top", ha="right", color="#111111", zorder=10)

    # --- Panel c: Full-width Feng et al. (2021) Fig. 1c Multi-color Violins + Inner Boxplots ---
    ax_c = fig.add_subplot(outer[1])
    strata = [
        ("Arid\nShrub", nat_base & (ai < 0.20) & (pft == 2), "#E88B5A", "#A84A1E"),
        ("Arid\nGrass", nat_base & (ai < 0.20) & (pft == 4), "#F5D76E", "#A6891B"),
        ("Semi-arid\nSav.", nat_base & (ai >= 0.20) & (ai < 0.50) & (pft == 3), "#E07A5F", "#9E3B22"),
        ("Semi-arid\nShrub", nat_base & (ai >= 0.20) & (ai < 0.50) & (pft == 2), "#F2B880", "#A66326"),
        ("Semi-arid\nGrass", nat_base & (ai >= 0.20) & (ai < 0.50) & (pft == 4), "#7EC4CF", "#327A85"),
        ("Sub-h.\nSav.", nat_base & (ai >= 0.50) & (ai < 0.65) & (pft == 3), "#48A9A6", "#1C6E6B"),
        ("Sub-h.\nGrass", nat_base & (ai >= 0.50) & (ai < 0.65) & (pft == 4), "#8FAADC", "#3E5D94"),
        ("Humid\nNatural", nat_base & (ai >= 0.65), "#4E9A51", "#1F5E22"),
        ("Global\nDrylands", nat_dry, "#B8BEC6", "#585E66"),
    ]
    g_data = [p90[m] for _, m, _, _ in strata]
    letters = _compact_letters(g_data, alpha=0.05)
    dry_med = float(np.median(p90[nat_dry]))

    pos = np.arange(1, len(strata) + 1, dtype=float)
    ax_c.axhline(dry_med, color="#222222", lw=0.80, ls="--", zorder=1)

    vp = ax_c.violinplot(g_data, positions=pos, widths=0.68, showmeans=False, showmedians=False, showextrema=False)
    for body, (_, _, fc, _) in zip(vp["bodies"], strata):
        body.set_facecolor(fc)
        body.set_edgecolor("#111111")
        body.set_linewidth(0.60)
        body.set_alpha(0.78)
        body.set_zorder(2)

    for xi, (arr, (_, _, _, dc), ltr) in enumerate(zip(g_data, strata, letters), start=1):
        q25, med, q75 = np.percentile(arr, [25, 50, 75])
        iqr = q75 - q25
        w_lo = max(float(np.min(arr)), q25 - 1.5 * iqr)
        w_hi = min(float(np.max(arr)), q75 + 1.5 * iqr)
        ax_c.plot([xi, xi], [w_lo, w_hi], color="#111111", lw=0.75, zorder=3)
        ax_c.bar(xi, iqr, bottom=q25, width=0.18, color=dc, edgecolor="#111111", lw=0.65, alpha=0.90, zorder=4)
        ax_c.plot([xi - 0.09, xi + 0.09], [med, med], color="#FFFFFF", lw=1.15, zorder=5)
        ax_c.text(xi, 24.6, ltr, ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#111111")

    ax_c.set_xticks(pos)
    ax_c.set_xticklabels([s[0] for s in strata], fontsize=6.3)
    ax_c.set_xlim(0.35, len(strata) + 0.65)
    ax_c.set_ylim(-0.8, 27.5)
    ax_c.set_yticks([0, 6, 12, 18, 24])
    ax_c.set_ylabel("P90 recovery lag (GS months)", fontsize=7.4)
    ax_c.tick_params(axis="both", direction="in", length=2.6, width=0.65, pad=2.5)
    for sp in ax_c.spines.values():
        sp.set_linewidth(0.80)
        sp.set_color("#111111")
    ax_c.text(0.012, 0.96, "c", transform=ax_c.transAxes, fontsize=9.8, fontweight="bold",
              va="top", ha="left", color="#111111")

    # Pixel-exact flush vertical lock of Panel b to Panel a, and align Panel c width to a+b
    fig.canvas.draw()
    pa = ax_a.get_position()
    pb = ax_b.get_position()
    pc = ax_c.get_position()
    ax_b.set_position([pa.x1 + 0.014, pa.y0, pb.width, pa.height])
    pb_new = ax_b.get_position()
    ax_c.set_position([pa.x0, pc.y0, pb_new.x1 - pa.x0, pc.height])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png_p = OUT_DIR / "Flagship_Fig1.png"
    pdf_p = OUT_DIR / "Flagship_Fig1.pdf"
    fig.savefig(png_p, format="png", dpi=600, bbox_inches="tight", pad_inches=0.10)
    fig.savefig(pdf_p, format="pdf", dpi=600, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    print(f"Saved: {png_p} & {pdf_p} (600 dpi)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
