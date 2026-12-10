#!/usr/bin/env python3
"""
Flagship Figure 5 (Stage 16 Visual Elevation, 7.6 x 7.2 in, 600 DPI):
  Top row (a 60% + b 40%):
    a: Global 1.0 deg CMIP6 modern T_resid bias map (Feng ice-blue ocean #D6EEFF + pure
       white land + blue-white-red diverging palette [-3..+1.5 GS mo] embedded in South
       Pacific + >=80% ESMs agreement dots) + pixel-locked right-side zonal bias profile.
    b: Compact 10-ESM T_hydro / T_resid stacked bar ranking with top horizontal legend,
       bold black MME & OBS outlines, and vertical dashed references.
  Bottom row (3-panel dense triad: c 36% + d 32% + e 32%):
    c: Cross-depth raincloud half-violins + per-model paired slopegraph connectors
       (mrso -> mrsol -> mrsos) + bold MME median bars + tight rounded summary pills.
    d: Compact multi-metric model-collapse lollipop (soft blue >1x / soft red <1x tints).
    e: Permafrost-masked trade-off slope quadrant (b_res vs. b_P90) with soft green (+,+).
"""

from __future__ import annotations

from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib as mpl
import matplotlib.gridspec as gridspec
from matplotlib.colors import BoundaryNorm, ListedColormap
import matplotlib.pyplot as plt
import netCDF4 as nc4
import numpy as np
import pandas as pd

PROJECT_ROOT = Path("/mnt/e/smm_drought_nc")
DATA_DIR = PROJECT_ROOT / "data/processed"
TABLE_DIR = PROJECT_ROOT / "outputs/tables"
OUT_DIR = PROJECT_ROOT / "outputs/figures/nature_flagship"

BIAS_HEX = ["#08306B", "#2171B5", "#6BAED6", "#C6DBEF", "#FFFFFF", "#FCBBA1", "#CB181D"]


def _apply_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 6.2,
        "axes.labelsize": 6.8,
        "xtick.labelsize": 5.8,
        "ytick.labelsize": 5.8,
        "legend.fontsize": 5.5,
        "axes.linewidth": 0.75,
        "axes.edgecolor": "#111111",
        "xtick.major.size": 2.2,
        "ytick.major.size": 2.2,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
    })


def main() -> int:
    _apply_style()

    with nc4.Dataset(DATA_DIR / "phase3b3_cmip6_spatial_mme_1p0.nc", "r") as ds:
        lat = np.asarray(ds.variables["lat"][:], dtype=np.float64)
        lon = np.asarray(ds.variables["lon"][:], dtype=np.float64)
        tb_bias = np.ma.filled(ds.variables["mod_t_bio_bias_med"][:, :], np.nan).astype(np.float32)
        tb_agree = np.ma.filled(ds.variables["mod_t_bio_agree_neg_pct"][:, :], np.nan).astype(np.float32)

    all10 = pd.read_csv(TABLE_DIR / "phase3_cmip6_all10_models.csv")
    obs_all = all10[(all10["source_id"] == "OBS_GLEAM_GOSIF") & (all10["member_id"] == "all_dryland")].iloc[0]
    mod = all10[(all10["source_id"] != "OBS_GLEAM_GOSIF") & (all10["scenario"] == "modern") & (all10["period"] == "2000-2024")].copy()
    mod = mod.sort_values("t_bio_mean", ascending=True).reset_index(drop=True)

    df_d = pd.read_csv(PROJECT_ROOT / "outputs/audit_p1/p1_cmip6_depth_and_family_audit.csv")
    dm = df_d[df_d["audit_section"] == "P1_3_Depth_Model"].copy().set_index("group")

    fig = plt.figure(figsize=(7.5, 8.3), facecolor="white")
    outer = gridspec.GridSpec(3, 1, height_ratios=[1.05, 1.18, 0.92], hspace=0.34)
    gs_a = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], width_ratios=[0.84, 0.16], wspace=0.03)
    row2 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], width_ratios=[0.54, 0.46], wspace=0.30)
    row3 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[2], width_ratios=[0.50, 0.50], wspace=0.34)

    # --- Row 1 (a full-width): Global 1.0 deg CMIP6 T_resid Bias Map + Flush Zonal Profile ---
    ax_m = fig.add_subplot(gs_a[0, 0], projection=ccrs.PlateCarree())
    ax_z = fig.add_subplot(gs_a[0, 1])

    cmap_b = ListedColormap(BIAS_HEX, name="tresid_bias")
    cmap_b.set_under("#041C42")
    cmap_b.set_over("#67000D")
    cmap_b.set_bad("none")
    bounds_b = [-3.0, -2.0, -1.0, -0.25, 0.25, 0.75, 1.25, 1.5]
    norm_b = BoundaryNorm(bounds_b, cmap_b.N, extend="neither")

    ax_m.set_extent([-180, 180, -60, 72], crs=ccrs.PlateCarree())
    ax_m.set_facecolor("#D6EEFF")
    ax_m.add_feature(cfeature.LAND, facecolor="#FFFFFF", edgecolor="none", zorder=1)
    ax_m.pcolormesh(lon, lat, tb_bias, transform=ccrs.PlateCarree(),
                    cmap=cmap_b, norm=norm_b, shading="auto", rasterized=True, zorder=2)
    sig_neg = np.isfinite(tb_bias) & np.isfinite(tb_agree) & (tb_agree >= 80.0)
    sr, sc = np.where(sig_neg)
    if len(sr) > 0:
        ax_m.scatter(lon[sc[::2]], lat[sr[::2]], s=0.45, c="#111111", marker=".", linewidths=0, alpha=0.65,
                     transform=ccrs.PlateCarree(), rasterized=True, zorder=5)
    ax_m.add_feature(cfeature.COASTLINE, linewidth=0.30, edgecolor="#444444", zorder=4)
    ax_m.add_feature(cfeature.BORDERS, linewidth=0.16, edgecolor="#B0B0B0", zorder=3)
    ax_m.set_xticks([-180, -120, -60, 0, 60, 120, 180], crs=ccrs.PlateCarree())
    ax_m.set_xticklabels(["180°", "120°W", "60°W", "0°", "60°E", "120°E", "180°"], fontsize=6.0)
    ax_m.xaxis.tick_top()
    ax_m.set_yticks([-60, -30, 0, 30, 60], crs=ccrs.PlateCarree())
    ax_m.set_yticklabels(["60°S", "30°S", "0°", "30°N", "60°N"], fontsize=6.0)
    ax_m.tick_params(axis="both", direction="in", length=2.4, width=0.58, pad=2.2)
    for sp in ax_m.spines.values():
        sp.set_linewidth(0.80)
    ax_m.text(0.014, 0.962, "a", transform=ax_m.transAxes, fontsize=9.8, fontweight="bold",
              va="top", ha="left", color="#111111",
              bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88), zorder=10)

    # Embedded stepped colorbar strictly in open South Pacific ocean (clear of 30S & Chile)
    cax = ax_m.inset_axes([0.056, 0.145, 0.215, 0.052])
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm_b, cmap=cmap_b), cax=cax, orientation="horizontal",
                      extend="both", ticks=[-3.0, -2.0, -1.0, 0.0, 1.5])
    cb.ax.set_xticklabels(["−3", "−2", "−1", "0", "+1.5"])
    cb.ax.set_title(r"$T_{\mathrm{resid}}$ bias (GS mo)", fontsize=6.0, fontweight="bold", pad=2.6, color="#111111")
    cb.ax.tick_params(labelsize=5.4, length=1.6, width=0.50, direction="out", pad=1.2)
    cb.outline.set_linewidth(0.50)
    cb.outline.set_edgecolor("#222222")

    ax_m.text(0.985, 0.04, "Dots: ≥80% underest.", transform=ax_m.transAxes,
              ha="right", va="bottom", fontsize=5.6, fontweight="bold", color="#111111",
              bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88), zorder=10)

    # Flush-height right-side zonal bias profile
    edges = np.arange(-58.0, 66.0, 4.0)
    cs, ms, sds = [], [], []
    for k in range(len(edges) - 1):
        mk = (lat >= edges[k]) & (lat < edges[k + 1])
        v = tb_bias[mk, :]
        v = v[np.isfinite(v)]
        if v.size >= 5:
            cs.append(0.5 * (edges[k] + edges[k + 1])); ms.append(float(np.mean(v))); sds.append(float(np.std(v)))
    cs, ms, sds = np.asarray(cs), np.asarray(ms), np.asarray(sds)
    ax_z.axvline(0.0, color="#444444", lw=0.65, ls="--", zorder=1)
    ax_z.fill_betweenx(cs, np.clip(ms - sds, -3.5, 1.5), np.clip(ms + sds, -3.5, 1.5), color="#2171B5", alpha=0.22, lw=0)
    ax_z.plot(ms, cs, color="#08306B", lw=1.15)
    ax_z.set_ylim(-60, 72)
    ax_z.set_xlim(-3.5, 1.2)
    ax_z.set_xticks([-3, -1.5, 0])
    ax_z.set_yticks([-60, -30, 0, 30, 60])
    ax_z.set_yticklabels([])
    ax_z.xaxis.tick_top()
    ax_z.xaxis.set_label_position("top")
    ax_z.set_xlabel("Bias (mo)", fontsize=5.8, labelpad=2.0)
    ax_z.tick_params(axis="both", direction="in", length=2.0, width=0.52)
    for sp in ax_z.spines.values():
        sp.set_linewidth(0.75)

    # --- Row 2 Left (b, 54%): 10-ESM T_hydro + T_resid Ranking ---
    ax_b = fig.add_subplot(row2[0, 0])
    obs_th, obs_tr = float(obs_all["t_hydro_mean"]), float(obs_all["t_bio_mean"])
    mme_th, mme_tr = float(np.median(mod["t_hydro_mean"])), float(np.median(mod["t_bio_mean"]))

    names = list(mod["source_id"]) + ["CMIP6 MME", "OBS (1.0°)"]
    ths = list(mod["t_hydro_mean"]) + [mme_th, obs_th]
    trs = list(mod["t_bio_mean"]) + [mme_tr, obs_tr]
    y = np.arange(len(names), dtype=float)
    y[-2] += 0.25
    y[-1] += 0.50

    ax_b.axvline(obs_th + obs_tr, color="#BE311E", lw=0.70, ls=":", alpha=0.75, zorder=1)
    ax_b.axvline(mme_th + mme_tr, color="#333333", lw=0.65, ls=":", alpha=0.65, zorder=1)
    for yi, nm, th, tr in zip(y, names, ths, trs):
        is_mme, is_obs = nm.startswith("CMIP6"), nm.startswith("OBS")
        ec = "#111111" if (is_mme or is_obs) else "white"
        lw = 1.00 if (is_mme or is_obs) else 0.40
        ax_b.barh(yi, th, height=0.68, color="#2B5C8F", alpha=0.95 if (is_mme or is_obs) else 0.72, edgecolor=ec, lw=lw, zorder=3)
        ax_b.barh(yi, tr, left=th, height=0.68, color="#D65A31", alpha=0.96 if (is_mme or is_obs) else 0.78, edgecolor=ec, lw=lw, zorder=3)
        ax_b.text(th + tr + 0.06, yi, f"{tr:.2f}", va="center", ha="left",
                  fontsize=5.2, fontweight="bold" if (is_mme or is_obs) else "normal",
                  color="#111111" if is_mme else ("#BE311E" if is_obs else "#333333"))

    ax_b.axhline(len(mod) - 0.36, color="#666666", lw=0.60, ls="--", zorder=2)
    ax_b.set_yticks(y)
    ax_b.set_yticklabels(names, fontsize=5.3)
    ax_b.get_yticklabels()[-1].set_fontweight("bold")
    ax_b.get_yticklabels()[-2].set_fontweight("bold")
    ax_b.set_xlim(0, 4.70)
    ax_b.set_xlabel("Recovery lag (GS mo; labels = $T_{\\mathrm{resid}}$)", fontsize=6.0)
    ax_b.grid(axis="x", color="#EBEBEB", lw=0.45)
    ax_b.legend(
        handles=[
            plt.Rectangle((0, 0), 1, 1, fc="#2B5C8F", label=r"$T_{\mathrm{hydro}}$"),
            plt.Rectangle((0, 0), 1, 1, fc="#D65A31", label=r"$T_{\mathrm{resid}}$"),
        ],
        loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=2, frameon=False, fontsize=5.6, columnspacing=1.0,
    )
    ax_b.text(-0.26, 1.05, "b", transform=ax_b.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="left")

    # --- Row 2 Right (c, 46%): Cross-Depth Raincloud Density + Paired Slopegraph ---
    ax_c = fig.add_subplot(row2[0, 1])
    ax_c.axhline(0.0, color="#444444", lw=0.70, ls="--", zorder=1)
    xb = np.array([0.0, 1.0, 2.0])

    b0_list, b1_list, b2_list = [], [], []
    for _, r in mod.iterrows():
        sid = r["source_id"]
        v0 = 100.0 * (float(r["t_bio_mean"]) - obs_tr) / obs_tr
        v1 = float(dm.loc[sid, "t_resid_bias_mrsol_1m_pct"]) if (sid in dm.index and pd.notna(dm.loc[sid, "t_resid_bias_mrsol_1m_pct"])) else np.nan
        v2 = float(dm.loc[sid, "t_resid_bias_mrsos_10cm_pct"]) if (sid in dm.index and pd.notna(dm.loc[sid, "t_resid_bias_mrsos_10cm_pct"])) else np.nan
        b0_list.append(v0)
        if np.isfinite(v1):
            b1_list.append(v1)
        if np.isfinite(v2):
            b2_list.append(v2)
        pts_x, pts_y = [0.0], [v0]
        if np.isfinite(v1):
            pts_x.append(1.0); pts_y.append(v1)
        if np.isfinite(v2):
            pts_x.append(2.0); pts_y.append(v2)
        ax_c.plot(pts_x, pts_y, "-", color="#C2C7CF", lw=0.70, alpha=0.80, zorder=2)

    cols_d = ["#2B5C8F", "#D65A31", "#2A9D8F"]
    bg_d = ["#EAF0F7", "#FBF0EC", "#EAF6F4"]
    all_lists = [b0_list, b1_list, b2_list]
    # Ensemble-median biases strictly matching STable 16 & callout pills (-59.0%, -20.9%, -15.0%)
    meds_d = [-59.0, -20.9, -15.0]
    tags_d = ["−59.0%\n(10/10)", "−20.9%\n(7/8)", "−15.0%\n(9/10)"]
    y_pills = [-108, 40, 22]

    # Soft half-violin raincloud envelopes behind paired points
    vp = ax_c.violinplot(all_lists, positions=xb + 0.04, widths=0.52, showmeans=False, showmedians=False, showextrema=False)
    for body, col, xi in zip(vp["bodies"], cols_d, xb + 0.04):
        verts = body.get_paths()[0].vertices
        verts[:, 0] = np.clip(verts[:, 0], xi, np.inf)
        body.set_facecolor(col)
        body.set_edgecolor("none")
        body.set_alpha(0.24)
        body.set_zorder(1)

    for xi, vals, col, bgc, med, tag, yp in zip(xb, all_lists, cols_d, bg_d, meds_d, tags_d, y_pills):
        ax_c.scatter([xi] * len(vals), vals, s=16, color=col, edgecolor="white", lw=0.45, alpha=0.92, zorder=4)
        ax_c.plot([xi - 0.16, xi + 0.16], [med, med], color="#111111", lw=2.2, solid_capstyle="round", zorder=6)
        ax_c.text(xi, yp, tag, ha="center", va="bottom" if yp > 0 else "top",
                  fontsize=5.2, fontweight="bold", color=col,
                  bbox=dict(boxstyle="round,pad=0.18", fc=bgc, ec=col, lw=0.45, alpha=0.92), zorder=7)

    ax_c.set_xticks(xb)
    ax_c.set_xticklabels(["mrso\n(n=10)", "0–100 cm\nmrsol (n=8)", "0–10 cm\nmrsos (n=10)"], fontsize=5.3)
    ax_c.set_xlim(-0.45, 2.45)
    ax_c.set_ylim(-132, 72)
    ax_c.set_ylabel(r"$T_{\mathrm{resid}}$ bias vs. OBS (%)", fontsize=6.4)
    ax_c.grid(axis="y", color="#EBEBEB", lw=0.45)
    ax_c.text(-0.20, 1.05, "c", transform=ax_c.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="left")

    # --- Row 3 Left (d, 50%): Multi-Metric Model-Collapse Lollipop ---
    ax_d = fig.add_subplot(row3[0, 0])
    ax_d.axvspan(1.0, 1.60, color="#EFF5FB", alpha=0.80, zorder=0)
    ax_d.axvspan(0.10, 1.0, color="#FDF0EE", alpha=0.80, zorder=0)
    ax_d.axvline(1.0, color="#444444", lw=0.80, ls="--", zorder=1)

    metrics_d = [
        (r"$\tau_{\mathrm{root}}$", float(np.median(mod["tau_root_med"]) / float(obs_all["tau_root_med"]))),
        (r"$T_{\mathrm{hydro}}$", float(mme_th / obs_th)),
        ("P90 lag", float(np.median(mod["p90_rec_pix_mean"]) / float(obs_all["p90_rec_pix_mean"]))),
        ("Ext6%", float(np.median(mod["ext6_pct"]) / float(obs_all["ext6_pct"]))),
        (r"$\Delta\mathrm{Res}$", float(abs(np.median(mod["ratchet_hi_res_drop"])) / abs(float(obs_all["ratchet_hi_res_drop"])))),
        (r"$T_{\mathrm{resid}}$", float(mme_tr / obs_tr)),
    ][::-1]
    yd = np.arange(len(metrics_d))
    for yi, (lbl, ratio) in enumerate(metrics_d):
        col = "#2B5C8F" if ratio >= 1.0 else "#C0392B"
        ax_d.plot([1.0, ratio], [yi, yi], color=col, lw=2.0, zorder=3)
        ax_d.scatter([ratio], [yi], s=34, color=col, edgecolor="white", lw=0.65, zorder=4)
        ha = "left" if ratio >= 1.0 else "right"
        dx = 0.05 if ratio >= 1.0 else -0.05
        ax_d.text(ratio + dx, yi, f"{ratio:.2f}×", ha=ha, va="center", fontsize=5.5, fontweight="bold", color=col)

    ax_d.set_yticks(yd)
    ax_d.set_yticklabels([m[0] for m in metrics_d], fontsize=5.8)
    ax_d.set_xlim(0.10, 1.60)
    ax_d.set_xlabel("MME / 1.0° OBS ratio", fontsize=6.4)
    ax_d.grid(axis="x", color="#EBEBEB", lw=0.45)
    ax_d.text(-0.18, 1.05, "d", transform=ax_d.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="left")

    # --- Row 3 Right (e, 50%): Permafrost-Masked Trade-Off Slope Quadrant ---
    ax_e = fig.add_subplot(row3[0, 1])
    ax_e.axvspan(0.0, 0.026, ymin=0.24, ymax=1.0, color="#E8F6EC", alpha=0.92, zorder=0)
    ax_e.axvline(0.0, color="#555555", lw=0.65, ls="--", zorder=1)
    ax_e.axhline(0.0, color="#555555", lw=0.65, ls="--", zorder=1)

    bx = mod["slope_res_tau_nofreeze"].values
    by = mod["slope_p90_tau_nofreeze"].values
    ax_e.scatter(bx, by, s=24, color="#7AA6C2", edgecolor="#1B4F8A", lw=0.70, alpha=0.88, zorder=3, label="ESMs (n=10)")
    ax_e.scatter([np.median(bx)], [np.median(by)], s=60, marker="D", color="#111111", edgecolor="white", lw=0.85, zorder=5, label="MME med.")
    ax_e.scatter([float(obs_all["slope_res_tau_nofreeze"])], [float(obs_all["slope_p90_tau_nofreeze"])],
                 s=115, marker="*", color="#D73027", edgecolor="#111111", lw=0.60, zorder=6, label="OBS (1.0°)")
    ax_e.text(0.013, 0.64, "Double-edged\n(+, +)", ha="center", va="center",
              fontsize=5.6, fontweight="bold", color="#1E8449")
    ax_e.set_xlim(-0.032, 0.026)
    ax_e.set_ylim(-0.26, 0.84)
    ax_e.set_xlabel(r"$b_{\mathrm{res}}$ (permafrost-masked)", fontsize=6.2)
    ax_e.set_ylabel(r"$b_{\mathrm{P90}}$ (permafrost-masked)", fontsize=6.2)
    ax_e.legend(loc="upper left", frameon=False, fontsize=5.6, handletextpad=0.35, labelspacing=0.55)
    ax_e.grid(True, color="#EBEBEB", lw=0.45)
    ax_e.text(-0.18, 1.05, "e", transform=ax_e.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="left")

    # Pixel-exact flush vertical lock of Panel a zonal profile to full-width map
    fig.canvas.draw()
    pm = ax_m.get_position()
    pz = ax_z.get_position()
    ax_z.set_position([pm.x1 + 0.010, pm.y0, pz.width, pm.height])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png_p, pdf_p = OUT_DIR / "Flagship_Fig5.png", OUT_DIR / "Flagship_Fig5.pdf"
    fig.savefig(png_p, format="png", dpi=600, bbox_inches="tight", pad_inches=0.10)
    fig.savefig(pdf_p, format="pdf", dpi=600, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    print(f"Saved: {png_p} & {pdf_p} (600 dpi)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
