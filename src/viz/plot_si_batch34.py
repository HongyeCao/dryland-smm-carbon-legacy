#!/usr/bin/env python3
"""
Generate Supplementary Figures SFig11..SFig18 (Sub-batch 4B-3 & 4B-4)
under outputs/figures/si/ (.pdf + 300 dpi .png), reusing updated frameless
Nature Communications style_nc.py.
"""

from __future__ import annotations

from pathlib import Path
import sys

import cartopy.crs as ccrs
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import netCDF4 as nc4
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style_nc import (  # noqa: E402
    DATA_DIR,
    PALETTE,
    PROJECT_ROOT,
    TABLE_DIR,
    add_panel_label,
    align_zonal_to_map,
    apply_nc_style,
    figsize_mm,
    get_cmaps,
    plot_zonal_profile,
    setup_robinson_map,
    style_axes,
)

SI_FIG_DIR = PROJECT_ROOT / "outputs" / "figures" / "si"


def save_si_fig(fig: plt.Figure, stem: str) -> None:
    SI_FIG_DIR.mkdir(parents=True, exist_ok=True)
    pdf_p = SI_FIG_DIR / f"{stem}.pdf"
    png_p = SI_FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_p, format="pdf", dpi=600, bbox_inches="tight", pad_inches=0.22)
    fig.savefig(png_p, format="png", dpi=600, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    print(f"Saved: {pdf_p.name} & {png_p.name} (300 dpi)")


def main() -> int:
    apply_nc_style()
    cmaps = get_cmaps()

    with nc4.Dataset(DATA_DIR / "phase3b3_cmip6_spatial_mme_1p0.nc", "r") as ds:
        lat = np.asarray(ds.variables["lat"][:], dtype=np.float64)
        lon = np.asarray(ds.variables["lon"][:], dtype=np.float64)
        tb_bias = np.ma.filled(ds.variables["mod_t_bio_bias_med"][:, :], np.nan).astype(np.float32)
        tb_neg = np.ma.filled(ds.variables["mod_t_bio_agree_neg_pct"][:, :], np.nan).astype(np.float32)
        dcomp = np.ma.filled(ds.variables["ssp585_2071_2100_delta_comp_med"][:, :], np.nan).astype(np.float32)
        agree_c = np.ma.filled(ds.variables["ssp585_2071_2100_c_tot_ratio_agree_gt1_pct"][:, :], np.nan).astype(np.float32)
        oc_sd = np.ma.filled(ds.variables["ssp585_2071_2100_oc_c_tot_gm2_sd"][:, :], np.nan).astype(np.float32)
        dtau_f = np.ma.filled(ds.variables["ssp585_2071_2100_delta_tau_med"][:, :], np.nan).astype(np.float32)

    all10 = pd.read_csv(TABLE_DIR / "phase3_cmip6_all10_models.csv")
    cmip = all10[all10["source_id"] != "OBS_GLEAM_GOSIF"].copy()

    # -------------------------------------------------------------------------
    # SFig 11: Spatial Map of Modern T_bio Bias & % ESMs Underestimating T_bio
    # -------------------------------------------------------------------------
    fig = plt.figure(figsize=figsize_mm(162.0))
    outer = gridspec.GridSpec(2, 1, hspace=0.48, top=0.92, bottom=0.08)
    for row_i, (arr, cmap, vmin, vmax, ext, ttl, cblbl, zcol, zlbl, zlim, vln) in enumerate([
        (tb_bias, cmaps["div_shift"], -3.0, 1.5, "both", r"Modern $T_{\mathrm{resid}}$ bias (CMIP6 MME minus OBS, 2000–2024)", r"$\Delta T_{\mathrm{resid}}$ (GS months)", PALETTE["slate_blue"], r"$\Delta T_{\mathrm{resid}}$", (-3.0, 1.5), 0.0),
        (tb_neg, cmaps["seq_agree"], 50.0, 100.0, "min", r"Model agreement on $T_{\mathrm{resid}}$ underestimation (10 ESMs)", "Models with $T_{\\mathrm{resid,ESM}} < T_{\\mathrm{resid,OBS}}$ (%)", PALETTE["teal"], "Agree\n(%)", (40, 102), 80.0),
    ]):
        sp = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[row_i], width_ratios=[1.0, 0.16], wspace=0.03)
        ax_m = fig.add_subplot(sp[0, 0], projection=ccrs.PlateCarree())
        ax_z = fig.add_subplot(sp[0, 1])
        setup_robinson_map(ax_m, clip_antarctica=True)
        im = ax_m.pcolormesh(lon, lat, arr, transform=ccrs.PlateCarree(), cmap=cmap, vmin=vmin, vmax=vmax, shading="auto", rasterized=True, zorder=3)
        ax_m.set_title(ttl, pad=5)
        add_panel_label(ax_m, chr(97 + row_i), x=-0.06, y=1.05)
        cb = fig.colorbar(im, ax=ax_m, orientation="horizontal", pad=0.14, fraction=0.046, shrink=0.68, aspect=34, extend=ext)
        cb.set_label(cblbl, fontsize=6.6)
        plot_zonal_profile(ax_z, lat, arr, zcol, zlbl, xlim=zlim, vline=vln, bin_deg=3.0)
        align_zonal_to_map(fig, ax_m, ax_z, pad=0.012, width=0.095)
    save_si_fig(fig, "SFig11_cmip6_tbio_spatial_bias_and_agreement")

    # -------------------------------------------------------------------------
    # SFig 12: CMIP6 Permafrost/Cold-Dry Sensitivity (All vs. No-Freeze) — enlarged +18%
    # -------------------------------------------------------------------------
    mod10 = cmip[cmip["scenario"] == "modern"].sort_values("source_id").reset_index(drop=True)
    y10 = np.arange(len(mod10))
    plt.rcParams.update({"font.size": 8.4, "axes.labelsize": 8.8, "axes.titlesize": 9.2, "xtick.labelsize": 7.8, "ytick.labelsize": 7.8, "legend.fontsize": 7.8})
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=figsize_mm(102.0), sharey=True, gridspec_kw={"wspace": 0.24})
    for ax, c_all, c_nf, xl, ttl, lbl in (
        (ax_a, "slope_res_tau", "slope_res_tau_nofreeze", r"$b_{\mathrm{res}}$", "Resistance slope", "a"),
        (ax_b, "slope_p90_tau", "slope_p90_tau_nofreeze", r"$b_{\mathrm{P90}}$", "P90 lag slope", "b"),
    ):
        ax.axvline(0.0, color="#6E7278", lw=0.7, ls="--")
        for i, r in mod10.iterrows():
            ax.plot([r[c_all], r[c_nf]], [i, i], color="#B0ACA4", lw=1.4)
            ax.scatter([r[c_all]], [i], s=34, facecolor="white", edgecolor=PALETTE["slate_blue"], lw=1.1, label="All drylands" if i == 0 else "")
            ax.scatter([r[c_nf]], [i], s=38, color=PALETTE["terracotta"], edgecolor="white", lw=0.6, label=r"$T > 0^\circ\mathrm{C}$ & $\tau \leq 24$" if i == 0 else "")
        ax.set_xlabel(xl)
        if lbl == "a":
            ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=6.2, columnspacing=0.9, handletextpad=0.3)
        style_axes(ax, grid_axis="x")
        ax.set_title(ttl, pad=18)
        add_panel_label(ax, lbl, x=-0.16 if lbl == "a" else -0.06, y=1.14)
    ax_a.set_yticks(y10)
    ax_a.set_yticklabels(list(mod10["source_id"]), fontsize=6.0)
    save_si_fig(fig, "SFig12_cmip6_permafrost_sensitivity")

    # -------------------------------------------------------------------------
    # SFig 13: SSP5-8.5 Compound Surge Map & 10-ESM Directional Agreement Map (stripped Fig 7a, 7c!)
    # -------------------------------------------------------------------------
    fig = plt.figure(figsize=figsize_mm(162.0))
    outer = gridspec.GridSpec(2, 1, hspace=0.48, top=0.92, bottom=0.08)
    for row_i, (arr, cmap, vmin, vmax, ext, ttl, cblbl, zcol, zlbl, zlim, vln) in enumerate([
        (dcomp, cmaps["div_shift"], -20.0, 40.0, "both", "SSP5-8.5 late-century compound-drought surge (2071–2100 vs. Hist)", r"$\Delta$ Compound share (pp)", PALETTE["terracotta"], r"$\Delta$Comp", (-10, 45), 0.0),
        (agree_c, cmaps["seq_agree"], 50.0, 100.0, "min", r"10-ESM directional agreement ($C_{\mathrm{tot,2071-2100}} > C_{\mathrm{tot,Hist}}$)", "Model agreement (% of 10 ESMs)", PALETTE["slate_blue"], "Agree\n(%)", (45, 102), 80.0),
    ]):
        sp = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[row_i], width_ratios=[1.0, 0.16], wspace=0.03)
        ax_m = fig.add_subplot(sp[0, 0], projection=ccrs.PlateCarree())
        ax_z = fig.add_subplot(sp[0, 1])
        setup_robinson_map(ax_m, clip_antarctica=True)
        im = ax_m.pcolormesh(lon, lat, arr, transform=ccrs.PlateCarree(), cmap=cmap, vmin=vmin, vmax=vmax, shading="auto", rasterized=True, zorder=3)
        ax_m.set_title(ttl, pad=5)
        add_panel_label(ax_m, chr(97 + row_i), x=-0.06, y=1.05)
        cb = fig.colorbar(im, ax=ax_m, orientation="horizontal", pad=0.14, fraction=0.046, shrink=0.68, aspect=34, extend=ext)
        cb.set_label(cblbl, fontsize=6.6)
        plot_zonal_profile(ax_z, lat, arr, zcol, zlbl, xlim=zlim, vline=vln, bin_deg=3.0)
        align_zonal_to_map(fig, ax_m, ax_z, pad=0.012, width=0.095)
    save_si_fig(fig, "SFig13_ssp585_compound_surge_and_agreement")

    # -------------------------------------------------------------------------
    # SFig 14: Inter-Model Spread (sigma) of OC Carbon Loss & Future delta_tau
    # -------------------------------------------------------------------------
    fig = plt.figure(figsize=figsize_mm(162.0))
    outer = gridspec.GridSpec(2, 1, hspace=0.48, top=0.92, bottom=0.08)
    for row_i, (arr, cmap, vmin, vmax, ext, ttl, cblbl, zcol, zlbl, zlim, vln) in enumerate([
        (oc_sd, cmaps["seq_lag"], 0.0, 1800.0, "max", r"Inter-model spread ($\sigma$) of OC 30-yr GPP deficit (SSP5-8.5, 2071–2100)", r"Inter-model $\sigma$ ($\mathrm{g\ C\ m^{-2}}$)", PALETTE["ochre"], r"$\sigma$", (0, 2200), None),
        (dtau_f, cmaps["div_shift"], -3.0, 3.0, "both", r"Projected root-zone memory shift, $\Delta\tau_{\mathrm{root}}$ (SSP5-8.5, 2071–2100)", r"$\Delta\tau_{\mathrm{root}}$ (months)", PALETTE["teal"], r"$\Delta\tau$", (-3.0, 3.0), 0.0),
    ]):
        sp = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[row_i], width_ratios=[1.0, 0.16], wspace=0.03)
        ax_m = fig.add_subplot(sp[0, 0], projection=ccrs.PlateCarree())
        ax_z = fig.add_subplot(sp[0, 1])
        setup_robinson_map(ax_m, clip_antarctica=True)
        im = ax_m.pcolormesh(lon, lat, arr, transform=ccrs.PlateCarree(), cmap=cmap, vmin=vmin, vmax=vmax, shading="auto", rasterized=True, zorder=3)
        ax_m.set_title(ttl, pad=5)
        add_panel_label(ax_m, chr(97 + row_i), x=-0.06, y=1.05)
        cb = fig.colorbar(im, ax=ax_m, orientation="horizontal", pad=0.14, fraction=0.046, shrink=0.68, aspect=34, extend=ext)
        cb.set_label(cblbl, fontsize=6.6)
        plot_zonal_profile(ax_z, lat, arr, zcol, zlbl, xlim=zlim, vline=vln, bin_deg=3.0)
        align_zonal_to_map(fig, ax_m, ax_z, pad=0.012, width=0.095)
    save_si_fig(fig, "SFig14_intermodel_sigma_and_future_delta_tau")

    # -------------------------------------------------------------------------
    # SFig 15: Paired Carbon-Loss Multiplier Beeswarm (stripped Fig 6d!) + LOMO Stability
    # -------------------------------------------------------------------------
    lomo = pd.read_csv(TABLE_DIR / "phase3b3_cmip6_lomo.csv")
    hist_by = cmip[cmip["scenario"] == "historical"].set_index("source_id")
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=figsize_mm(92.0), gridspec_kw={"wspace": 0.36, "bottom": 0.22, "top": 0.88})

    sp_order = [
        ("ssp245", "2041-2070", "SSP245\nMid"), ("ssp245", "2071-2100", "SSP245\nLate"),
        ("ssp585", "2041-2070", "SSP585\nMid"), ("ssp585", "2071-2100", "SSP585\nLate"),
    ]
    rng = np.random.default_rng(42)
    ax_a.axhline(1.0, color="#7C8086", lw=0.75, ls="--")
    for i, (sc, per, _) in enumerate(sp_order):
        sub = cmip[(cmip["scenario"] == sc) & (cmip["period"] == per)]
        mults = [float(r["c_tot_PgC"]) / max(float(hist_by.loc[r["source_id"], "c_tot_PgC"]), 1e-6) for _, r in sub.iterrows()]
        q25, med, q75 = np.percentile(mults, [25, 50, 75])
        col = PALETTE["teal"] if sc == "ssp245" else PALETTE["terracotta"]
        ax_a.scatter(np.full(len(mults), i) + rng.uniform(-0.14, 0.14, len(mults)), mults, s=28, color=col, alpha=0.68, edgecolor="white", lw=0.5, zorder=3)
        ax_a.plot([i, i], [q25, q75], color=PALETTE["charcoal"], lw=1.6, zorder=4)
        ax_a.plot([i - 0.22, i + 0.22], [med, med], color=PALETTE["charcoal"], lw=2.2, zorder=5)
        ax_a.text(i, q75 + 0.35, f"{med:.2f}×", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color=col)
    ax_a.set_xticks(np.arange(4))
    ax_a.set_xticklabels([x[2] for x in sp_order], fontsize=6.0)
    ax_a.set_ylim(0.5, 9.2)
    ax_a.set_ylabel(r"Paired $C_{\mathrm{tot}}$ multiplier (Fut / Hist)")
    style_axes(ax_a, grid_axis="y")
    ax_a.set_title("Paired GPP deficit amplification", pad=5)
    add_panel_label(ax_a, "a", x=-0.18, y=1.06)

    # Panel b: LOMO stability range for SSP5-8.5 & SSP2-4.5 OC C_tot
    l_oc = lomo[lomo["metric"] == "oc_c_tot_PgC"].reset_index(drop=True)
    yl = np.arange(len(l_oc))
    for i, r in l_oc.iterrows():
        col = PALETTE["teal"] if r["scenario"] == "ssp245" else PALETTE["terracotta"]
        ax_b.plot([r["lomo_min"], r["lomo_max"]], [i, i], color=col, lw=3.2, alpha=0.55, solid_capstyle="round")
        ax_b.scatter([r["full_mme_median"]], [i], s=50, color=col, edgecolor="white", lw=0.8, zorder=4)
        ax_b.text(r["lomo_max"] + 0.9, i, f"{r['full_mme_median']:.1f} [{r['lomo_min']:.1f}–{r['lomo_max']:.1f}]", va="center", fontsize=5.8, color=col)
    ax_b.set_yticks(yl)
    ax_b.set_yticklabels([f"{r['scenario'].upper()}\n{r['period']}" for _, r in l_oc.iterrows()], fontsize=5.9)
    lo_x = max(12.0, float(l_oc["lomo_min"].min()) - 4.0)
    hi_x = float(l_oc["lomo_max"].max()) + 16.0
    ax_b.set_xlim(lo_x, hi_x)
    ax_b.set_xlabel(r"LOMO range of OC GPP deficit, $C_{\mathrm{tot}}$ (Pg C)")
    style_axes(ax_b, grid_axis="x")
    ax_b.set_title("Leave-one-model-out stability", pad=5)
    add_panel_label(ax_b, "b", x=-0.22, y=1.06)
    save_si_fig(fig, "SFig15_paired_multipliers_and_lomo_stability")

    # -------------------------------------------------------------------------
    # SFig 16: Fixed Historical vs Dynamic Expanding Dryland Mask Comparison
    # -------------------------------------------------------------------------
    dyn = pd.read_csv(TABLE_DIR / "phase3b3_cmip6_dynamic_mask.csv")
    x_d = np.arange(len(dyn))
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=figsize_mm(78.0), gridspec_kw={"wspace": 0.34})
    ax_a.plot(x_d, dyn["fixed_pix_med"], "-o", color=PALETTE["slate_blue"], lw=1.6, ms=4.8, label="Fixed hist. mask")
    ax_a.plot(x_d, dyn["dynamic_pix_med"], "-^", color=PALETTE["terracotta"], lw=1.6, ms=5.0, label="Dynamic future mask")
    for i, r in dyn.iterrows():
        ax_a.text(i, r["dynamic_pix_med"] + 85, f"+{r['pix_change_pct']:.1f}%", ha="center", fontsize=5.8, fontweight="bold", color=PALETTE["terracotta"])
    ax_a.set_xticks(x_d)
    ax_a.set_xticklabels([f"{r['scenario'].upper()}\n{r['period']}" for _, r in dyn.iterrows()], fontsize=5.8)
    ax_a.set_ylim(2400, 4550)
    ax_a.set_ylabel("Dryland vegetated 1° pixels")
    ax_a.legend(loc="upper left", frameon=False, fontsize=5.9)
    style_axes(ax_a, grid_axis="y")
    ax_a.set_title("Dryland areal expansion", pad=5)
    add_panel_label(ax_a, "a", x=-0.20, y=1.06)

    for i, r in dyn.iterrows():
        ax_b.plot([i, i], [r["fixed_oc_c_tot_PgC_med"], r["dynamic_oc_c_tot_PgC_med"]], color=PALETTE["terracotta"], lw=2.0, alpha=0.8)
    ax_b.scatter(x_d, dyn["fixed_oc_c_tot_PgC_med"], s=44, facecolor="white", edgecolor=PALETTE["slate_blue"], lw=1.2, zorder=4, label="Fixed historical mask")
    ax_b.scatter(x_d, dyn["dynamic_oc_c_tot_PgC_med"], s=52, color=PALETTE["terracotta"], edgecolor="white", lw=0.7, zorder=5, label="Dynamic expanding mask")
    for i, r in dyn.iterrows():
        ax_b.text(i, r["dynamic_oc_c_tot_PgC_med"] + 2.8, f"{r['dynamic_oc_c_tot_PgC_med']:.1f}\n(+{r['delta_oc_c_tot_pct']:.0f}%)", ha="center", fontsize=5.7, fontweight="bold", color=PALETTE["burgundy"])
    ax_b.set_xticks(x_d)
    ax_b.set_xticklabels([f"{r['scenario'].upper()}\n{r['period']}" for _, r in dyn.iterrows()], fontsize=5.8)
    ax_b.set_ylim(15, max(82, float(dyn["dynamic_oc_c_tot_PgC_med"].max()) + 14.0))
    ax_b.set_ylabel(r"OC 30-yr GPP deficit, $C_{\mathrm{tot}}$ (Pg C)")
    ax_b.legend(loc="upper left", frameon=False, fontsize=5.9)
    style_axes(ax_b, grid_axis="y")
    ax_b.set_title("Additional GPP deficit from expansion", pad=5)
    add_panel_label(ax_b, "b", x=-0.20, y=1.06)
    save_si_fig(fig, "SFig16_fixed_vs_dynamic_dryland_mask")

    # -------------------------------------------------------------------------
    # SFig 17: Expanded 15-ESM CMIP6 NPP Independent Validation (Paired SSP245 & SSP585)
    # -------------------------------------------------------------------------
    npp_m = pd.read_csv(TABLE_DIR / "phase3b4_cmip6_npp16_models.csv")
    npp_h = npp_m[npp_m["scenario"] == "historical"].set_index("source_id")
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=figsize_mm(80.0), gridspec_kw={"wspace": 0.34})

    xp = np.array([0, 1, 2])
    for sc, col, lbl in (("ssp245", PALETTE["teal"], "SSP2-4.5 (n=15)"), ("ssp585", PALETTE["terracotta"], "SSP5-8.5 (n=15)")):
        meds, q25s, q75s = [], [], []
        for s_p, per in (("historical", "1985-2014"), (sc, "2041-2070"), (sc, "2071-2100")):
            vals = npp_m[(npp_m["scenario"] == s_p) & (npp_m["period"] == per)]["compound_frac_pct"].values
            q25, med, q75 = np.percentile(vals, [25, 50, 75])
            meds.append(med); q25s.append(q25); q75s.append(q75)
        ax_a.fill_between(xp, q25s, q75s, color=col, alpha=0.17, edgecolor="none")
        ax_a.plot(xp, meds, "-o", color=col, lw=1.7, ms=4.8, label=lbl)
        ax_a.text(2.06, meds[-1], f"{meds[-1]:.1f}%", va="center", fontsize=6.0, fontweight="bold", color=col)
    ax_a.set_xticks(xp)
    ax_a.set_xticklabels(["1985–2014", "2041–2070", "2071–2100"], fontsize=6.0)
    ax_a.set_xlim(-0.18, 2.45)
    ax_a.set_ylabel("Compound drought share (%)")
    ax_a.legend(loc="upper left", frameon=False, fontsize=5.9)
    ax_a.text(0.97, 0.05, "15/15 ESMs (100%) agree", transform=ax_a.transAxes, ha="right", fontsize=5.8, color=PALETTE["mid_gray"])
    style_axes(ax_a)
    ax_a.set_title("15-ESM NPP compound surge", pad=5)
    add_panel_label(ax_a, "a", x=-0.18, y=1.06)

    ax_b.axhline(1.0, color="#7C8086", lw=0.75, ls="--")
    for i, (sc, per, _) in enumerate(sp_order):
        sub = npp_m[(npp_m["scenario"] == sc) & (npp_m["period"] == per)]
        mults = [float(r["c_tot_PgC"]) / max(float(npp_h.loc[r["source_id"], "c_tot_PgC"]), 1e-6) for _, r in sub.iterrows()]
        q25, med, q75 = np.percentile(mults, [25, 50, 75])
        col = PALETTE["teal"] if sc == "ssp245" else PALETTE["terracotta"]
        ax_b.scatter(np.full(len(mults), i) + rng.uniform(-0.15, 0.15, len(mults)), mults, s=24, color=col, alpha=0.65, edgecolor="white", lw=0.5, zorder=3)
        ax_b.plot([i, i], [q25, q75], color=PALETTE["charcoal"], lw=1.6, zorder=4)
        ax_b.plot([i - 0.22, i + 0.22], [med, med], color=PALETTE["charcoal"], lw=2.2, zorder=5)
        ax_b.text(i, q75 + 0.28, f"{med:.2f}×\n(100%)", ha="center", va="bottom", fontsize=5.7, fontweight="bold", color=col)
    ax_b.set_xticks(np.arange(4))
    ax_b.set_xticklabels([x[2] for x in sp_order], fontsize=6.0)
    ax_b.set_ylim(0.5, 6.2)
    ax_b.set_ylabel(r"Paired NPP $C_{\mathrm{tot}}$ multiplier")
    style_axes(ax_b, grid_axis="y")
    ax_b.set_title("15-ESM NPP deficit amplification", pad=5)
    add_panel_label(ax_b, "b", x=-0.18, y=1.06)
    save_si_fig(fig, "SFig17_cmip6_npp15_independent_validation")

    # -------------------------------------------------------------------------
    # SFig 18: Six Canonical Dryland Regions Full Scenario Trajectories (2x3)
    # -------------------------------------------------------------------------
    reg_c = pd.read_csv(TABLE_DIR / "phase3b3_regional_cmip6_summary.csv")
    reg_list = [
        ("Australia", "Australia (AUS) ★"), ("Western North America", "W. North America (WNA)"),
        ("South America Drylands", "S. America (SAM)"), ("Southern Africa", "Southern Africa (SAF)"),
        ("Sahel & North Africa", "Sahel & N. Africa (SAH)"), ("Central & East Asia / Loess Plateau", "C. & E. Asia (CEA)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=figsize_mm(106.0), gridspec_kw={"wspace": 0.32, "hspace": 0.44})
    for idx_r, (ax, (rname, rttl)) in enumerate(zip(axes.ravel(), reg_list)):
        sub = reg_c[reg_c["region"] == rname]
        v_obs = float(sub[sub["scenario"] == "obs"]["oc_c_tot_PgC_med"].iloc[0])
        v_hist = float(sub[sub["scenario"] == "historical"]["oc_c_tot_PgC_med"].iloc[0])
        for sc, col, lbl in (("ssp245", PALETTE["teal"], "SSP2-4.5"), ("ssp585", PALETTE["terracotta"], "SSP5-8.5")):
            v_mid = float(sub[(sub["scenario"] == sc) & (sub["period"] == "2041-2070")]["oc_c_tot_PgC_med"].iloc[0])
            v_late = float(sub[(sub["scenario"] == sc) & (sub["period"] == "2071-2100")]["oc_c_tot_PgC_med"].iloc[0])
            ax.plot([0, 1, 2], [v_hist, v_mid, v_late], "-o", color=col, lw=1.5, ms=4.0, label=lbl if idx_r == 0 else "")
        ax.axhline(v_obs, color=PALETTE["charcoal"], lw=0.75, ls="--", label="OBS 1.0°" if idx_r == 0 else "")
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(["Hist", "Mid", "Late"], fontsize=6.0)
        if idx_r % 3 == 0:
            ax.set_ylabel(r"OC GPP deficit, $C_{\mathrm{tot}}$ (Pg C)", fontsize=6.2)
        if idx_r == 0:
            ax.legend(loc="upper left", frameon=False, fontsize=5.6)
        style_axes(ax, grid_axis="y")
        ax.set_title(rttl, fontsize=6.8, pad=4)
        add_panel_label(ax, chr(97 + idx_r), x=-0.18, y=1.06)
    save_si_fig(fig, "SFig18_regional_scenario_trajectories")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
