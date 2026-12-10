#!/usr/bin/env python3
"""
Generate Supplementary Figures SFig1..SFig10 (Sub-batch 4B-1 & 4B-2)
under outputs/figures/si/ (.pdf + 300 dpi .png), strictly following the updated
frameless Nature Communications style_nc.py aesthetic (#D6D6D6 land, top-layer
coastlines, frameless legends, standard LaTeX subscripts).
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
SOIL_CACHE = Path("/tmp/smm_nc_cache/soilgrids_aligned_0p25.npz")


def save_si_fig(fig: plt.Figure, stem: str) -> None:
    SI_FIG_DIR.mkdir(parents=True, exist_ok=True)
    pdf_p = SI_FIG_DIR / f"{stem}.pdf"
    png_p = SI_FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_p, format="pdf", dpi=600, bbox_inches="tight", pad_inches=0.18)
    fig.savefig(png_p, format="png", dpi=600, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"Saved: {pdf_p.name} & {png_p.name} (300 dpi)")


def plot_sfig7_contrast() -> None:
    """SFig 7: Mild/Short vs Severe/Prolonged Drought Contrast (Resistance, P90 Lag, Deduplicated vs Untruncated Ext6)."""
    bins_df = pd.read_csv(TABLE_DIR / "global_phase2_gleam_tau_bins_dryland_natural.csv")
    d5b_p = PROJECT_ROOT / "outputs" / "audit_v71" / "stage25_d5b_sfig7_mild_vs_severe_bins.csv"
    d5b = pd.read_csv(d5b_p)

    # Also compute exact untruncated mild_rec_p90 bin means from global_phase2_metrics_0p25.nc
    with nc4.Dataset(DATA_DIR / "global_phase2_metrics_0p25.nc", "r") as ds:
        ai = np.ma.filled(ds.variables["aridity_index_oudin"][:, :], np.nan).astype(np.float64)
        gpp = np.ma.filled(ds.variables["mean_annual_gpp"][:, :], np.nan).astype(np.float64)
        crop = np.ma.filled(ds.variables["crop_pct"][:, :], np.nan).astype(np.float64)
        tau = np.ma.filled(ds.variables["gleam_root_tau"][:, :], np.nan).astype(np.float64)
        s_res = np.ma.filled(ds.variables["sev_res_mean"][:, :], np.nan).astype(np.float64)
        s_rec = np.ma.filled(ds.variables["sev_rec_mean"][:, :], np.nan).astype(np.float64)
        s_p90 = np.ma.filled(ds.variables["sev_rec_p90"][:, :], np.nan).astype(np.float64)
        s_ext = np.ma.filled(ds.variables["sev_ext6_frac"][:, :], np.nan).astype(np.float64)
        m_p90 = np.ma.filled(ds.variables["mild_rec_p90"][:, :], np.nan).astype(np.float64)

    valid = (
        np.isfinite(ai) & (ai < 0.65) & np.isfinite(gpp) & (gpp >= 150.0)
        & np.isfinite(crop) & (crop <= 20.0) & np.isfinite(tau) & (tau > 0)
        & np.isfinite(s_res) & np.isfinite(s_rec) & np.isfinite(s_p90) & np.isfinite(s_ext)
    )
    b_idx = pd.qcut(tau[valid], q=6, labels=False, duplicates="drop")
    mild_p90_untrunc = np.array([float(np.nanmean(m_p90[valid][b_idx == b])) for b in range(6)])

    apply_nc_style()
    plt.rcParams.update({
        "font.size": 7.6, "axes.labelsize": 8.0, "axes.titlesize": 8.4,
        "xtick.labelsize": 7.2, "ytick.labelsize": 7.2, "legend.fontsize": 6.2,
    })
    xt = bins_df["tau_mean"].values
    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=figsize_mm(80.0), gridspec_kw={"wspace": 0.38})

    # Panel a: Drought resistance
    ax_a.plot(xt, bins_df["sev_res_mean"], "-o", color=PALETTE["terracotta"], lw=1.6, ms=4.3, label="Severe/prolonged")
    ax_a.plot(xt, bins_df["mild_res_mean"], "--s", color=PALETTE["teal"], lw=1.4, ms=3.9, label="Mild/short (GPP < −0.5)")
    ax_a.plot(xt, d5b["mild_res_puremet"], ":^", color=PALETTE["slate_blue"], lw=1.25, ms=3.7, label="Mild/short (all met.)")
    ax_a.set_xlabel(r"$\tau_{\mathrm{root}}$ (months)")
    ax_a.set_ylabel("Drought resistance (z-score)")
    ax_a.set_ylim(-1.44, -0.46)
    ax_a.legend(loc="center right", frameon=False, fontsize=5.8)
    style_axes(ax_a)
    ax_a.set_title("Resistance: severe vs. mild", pad=5)
    add_panel_label(ax_a, "a", x=-0.22, y=1.06)

    # Panel b: P90 upper-tail recovery lag (untruncated & calendar-month deduplicated/truncated)
    ax_b.plot(xt, bins_df["sev_rec_p90_mean"], "-o", color=PALETTE["terracotta"], lw=1.6, ms=4.3, label="Severe P90 (full)")
    ax_b.plot(xt, mild_p90_untrunc, "--s", color=PALETTE["teal"], lw=1.4, ms=3.9, label="Mild P90 (full)")
    ax_b.plot(xt, d5b["sev_p90_trunc_gs_mo"], "-^", color=PALETTE["burgundy"], lw=1.35, ms=3.8, alpha=0.88, label="Severe P90 (trunc.)")
    ax_b.plot(xt, d5b["mild_p90_trunc_gs_mo"], ":d", color=PALETTE["slate_blue"], lw=1.25, ms=3.6, alpha=0.90, label="Mild P90 (trunc.)")
    ax_b.set_xlabel(r"$\tau_{\mathrm{root}}$ (months)")
    ax_b.set_ylabel("P90 recovery lag (GS months)")
    ax_b.set_ylim(1.4, 10.8)
    ax_b.legend(loc="upper left", frameon=False, fontsize=5.6, ncol=1)
    style_axes(ax_b)
    ax_b.set_title("Upper-tail P90 recovery lag", pad=5)
    add_panel_label(ax_b, "b", x=-0.20, y=1.06)

    # Panel c: Ext6 (%) — deduplicated/truncated vs raw untruncated diagnostic
    ax_c.plot(xt, d5b["sev_ext6_trunc_dedup_pct"], "-o", color=PALETTE["terracotta"], lw=1.6, ms=4.3, label="Severe (trunc. dedup.)")
    ax_c.plot(xt, d5b["mild_ext6_puremet_trunc_pct"], "-^", color=PALETTE["slate_blue"], lw=1.45, ms=3.9, label="Mild all met. (trunc.)")
    ax_c.plot(xt, d5b["mild_ext6_trunc_dedup_pct"], "--s", color=PALETTE["teal"], lw=1.3, ms=3.7, label="Mild GPP<−0.5 (trunc.)")
    ax_c.plot(xt, bins_df["sev_ext6_pct"], ":", color=PALETTE["terracotta"], lw=1.05, alpha=0.62, label="Severe (untrunc.)")
    ax_c.plot(xt, bins_df["mild_ext6_pct"], ":", color=PALETTE["teal"], lw=1.05, alpha=0.62, label="Mild GPP<−0.5 (untrunc.)")
    ax_c.set_xlabel(r"$\tau_{\mathrm{root}}$ (months)")
    ax_c.set_ylabel("Extreme lag fraction (Ext6, %)")
    ax_c.set_ylim(2.5, 34.5)
    ax_c.legend(loc="upper left", frameon=False, fontsize=5.4)
    style_axes(ax_c)
    ax_c.set_title("Ext6: truncated vs. untruncated", pad=5)
    add_panel_label(ax_c, "c", x=-0.20, y=1.06)
    save_si_fig(fig, "SFig7_mild_vs_severe_drought_contrast")


def main() -> int:
    if "--only-sfig7" in sys.argv:
        plot_sfig7_contrast()
        return 0
    apply_nc_style()
    cmaps = get_cmaps()

    with nc4.Dataset(DATA_DIR / "global_phase2_metrics_0p25.nc", "r") as ds:
        lat = np.asarray(ds.variables["lat"][:], dtype=np.float64)
        lon = np.asarray(ds.variables["lon"][:], dtype=np.float64)
        ai = np.ma.filled(ds.variables["aridity_index_oudin"][:, :], np.nan).astype(np.float32)
        gpp = np.ma.filled(ds.variables["mean_annual_gpp"][:, :], np.nan).astype(np.float32)
        crop = np.ma.filled(ds.variables["crop_pct"][:, :], np.nan).astype(np.float32)
        g_tau = np.ma.filled(ds.variables["gleam_root_tau"][:, :], np.nan).astype(np.float32)
        e_tau = np.ma.filled(ds.variables["root_tau"][:, :], np.nan).astype(np.float32)
        e_exp6 = np.ma.filled(ds.variables["root_tau_exp6"][:, :], np.nan).astype(np.float32)

    with nc4.Dataset(DATA_DIR / "global_phase2_aligned_0p25.nc", "r") as ds_a:
        t2m_sub = np.ma.filled(ds_a.variables["t2m"][::6, :, :], np.nan).astype(np.float32)
        with np.errstate(invalid="ignore"):
            t2m = np.nanmean(t2m_sub, axis=0)
        del t2m_sub

    nat_dry = np.isfinite(ai) & (ai < 0.65) & np.isfinite(gpp) & (gpp >= 150.0) & np.isfinite(crop) & (crop <= 20.0)

    # -------------------------------------------------------------------------
    # SFig 1: Global UNEP Dryland Domain & GLEAM root-zone tau map (stripped Fig 1a)
    # -------------------------------------------------------------------------
    fig = plt.figure(figsize=figsize_mm(156.0))
    outer = gridspec.GridSpec(2, 1, hspace=0.44)
    t1 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], width_ratios=[1.0, 0.16], wspace=0.03)
    ax1 = fig.add_subplot(t1[0, 0], projection=ccrs.PlateCarree())
    ax1z = fig.add_subplot(t1[0, 1])
    tau_m = np.where(nat_dry & (g_tau > 0) & (g_tau <= 24), g_tau, np.nan)
    setup_robinson_map(ax1, clip_antarctica=True)
    im1 = ax1.pcolormesh(lon, lat, tau_m, transform=ccrs.PlateCarree(), cmap=cmaps["seq_tau"], vmin=1, vmax=14, shading="auto", rasterized=True, zorder=3)
    ax1.set_title(r"Global root-zone soil moisture memory, $\tau_{\mathrm{root}}$ (GLEAM v4.3a)", pad=5)
    add_panel_label(ax1, "a", x=-0.06, y=1.05)
    cb1 = fig.colorbar(im1, ax=ax1, orientation="horizontal", pad=0.14, fraction=0.046, shrink=0.68, aspect=34, extend="max")
    cb1.set_label(r"$\tau_{\mathrm{root}}$ (months)", fontsize=6.8)
    plot_zonal_profile(ax1z, lat, tau_m, PALETTE["slate_blue"], r"$\tau_{\mathrm{root}}$", xlim=(0, 13))

    t2 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], width_ratios=[1.0, 0.16], wspace=0.03)
    ax2 = fig.add_subplot(t2[0, 0], projection=ccrs.PlateCarree())
    ax2z = fig.add_subplot(t2[0, 1])
    ai_m = np.where(np.isfinite(ai) & (ai < 0.65) & (gpp >= 150.0), ai, np.nan)
    setup_robinson_map(ax2, clip_antarctica=True)
    im2 = ax2.pcolormesh(lon, lat, ai_m, transform=ccrs.PlateCarree(), cmap=cmaps["seq_tau"], vmin=0.0, vmax=0.65, shading="auto", rasterized=True, zorder=3)
    ax2.set_title("UNEP-compatible vegetated drylands (Oudin AI < 0.65, GPP ≥ 150)", pad=5)
    add_panel_label(ax2, "b", x=-0.06, y=1.05)
    cb2 = fig.colorbar(im2, ax=ax2, orientation="horizontal", pad=0.14, fraction=0.046, shrink=0.68, aspect=34)
    cb2.set_label("Oudin Aridity Index (P / PET)", fontsize=6.8)
    plot_zonal_profile(ax2z, lat, ai_m, PALETTE["teal"], "AI", xlim=(0, 0.65))
    align_zonal_to_map(fig, ax1, ax1z, pad=0.012, width=0.095)
    align_zonal_to_map(fig, ax2, ax2z, pad=0.012, width=0.095)
    save_si_fig(fig, "SFig1_global_tau_and_dryland_domain")

    # -------------------------------------------------------------------------
    # SFig 2: Lag-1 vs Lag 1-6 Decay & ERA5-Land vs GLEAM Permafrost Convergence
    # -------------------------------------------------------------------------
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=figsize_mm(76.0), gridspec_kw={"wspace": 0.34})
    rng = np.random.default_rng(1)
    m_dec = np.isfinite(e_tau) & np.isfinite(e_exp6) & (e_tau > 0) & (e_tau <= 24) & (e_exp6 > 0) & (e_exp6 <= 24)
    idx_d = rng.choice(np.where(m_dec.ravel())[0], size=min(15000, int(m_dec.sum())), replace=False)
    ax_a.hexbin(e_tau.ravel()[idx_d], e_exp6.ravel()[idx_d], gridsize=45, cmap=cmaps["seq_tau"], mincnt=1, bins="log")
    ax_a.plot([0, 24], [0, 24], "--", color=PALETTE["terracotta"], lw=0.9)
    ax_a.set_xlabel(r"Lag-1 $\tau_{\mathrm{root}}$ (months)")
    ax_a.set_ylabel(r"Lag 1–6 exponential $\tau_{\mathrm{exp6}}$ (months)")
    ax_a.text(0.05, 0.94, "r = 0.966, ρ = 0.909\n(n = 198,139)", transform=ax_a.transAxes, va="top", fontsize=6.0, color=PALETTE["charcoal"])
    style_axes(ax_a)
    ax_a.set_title("Lag-1 vs. Lag 1–6 decay", pad=5)
    add_panel_label(ax_a, "a", x=-0.20, y=1.06)

    m_pf = np.isfinite(e_tau) & np.isfinite(g_tau) & (t2m > 273.15) & (e_tau > 0) & (e_tau <= 24) & (g_tau > 0) & (g_tau <= 24) & (crop <= 20)
    idx_p = rng.choice(np.where(m_pf.ravel())[0], size=min(15000, int(m_pf.sum())), replace=False)
    ax_b.hexbin(np.log10(e_tau.ravel()[idx_p]), np.log10(g_tau.ravel()[idx_p]), gridsize=45, cmap=cmaps["seq_lag"], mincnt=1, bins="log")
    ax_b.plot([-0.3, 1.4], [-0.3, 1.4], "--", color=PALETTE["slate_blue"], lw=0.9)
    ax_b.set_xlabel(r"$\log_{10}(\tau_{\mathrm{ERA5}})$ (permafrost-masked)")
    ax_b.set_ylabel(r"$\log_{10}(\tau_{\mathrm{GLEAM}})$")
    ax_b.text(0.05, 0.94, "Spearman ρ = +0.542\n(n = 108,030)", transform=ax_b.transAxes, va="top", fontsize=6.0, color=PALETTE["charcoal"])
    style_axes(ax_b)
    ax_b.set_title("ERA5-Land vs. GLEAM convergence", pad=5)
    add_panel_label(ax_b, "b", x=-0.20, y=1.06)
    save_si_fig(fig, "SFig2_lag_decay_and_permafrost_convergence")

    # -------------------------------------------------------------------------
    # SFig 3: Pure-Optical MODIS NIRv Independent Cross-Validation (1x3) — enlarged +18%
    # -------------------------------------------------------------------------
    nirv = pd.read_csv(TABLE_DIR / "phase3b1_nirv_6bins.csv")
    xn = nirv["gleam_tau_mean"].values
    plt.rcParams.update({"font.size": 8.4, "axes.labelsize": 8.8, "axes.titlesize": 9.2, "xtick.labelsize": 7.8, "ytick.labelsize": 7.8, "legend.fontsize": 7.6})
    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=figsize_mm(88.0), gridspec_kw={"wspace": 0.62})
    ax_a.plot(xn, nirv["nirv_res_mean"], "-o", color=PALETTE["slate_blue"], lw=1.6, ms=4.5)
    ax_a.set_xlabel(r"$\tau_{\mathrm{root}}$ (months)")
    ax_a.set_ylabel("MODIS NIRv resistance (z-score)")
    style_axes(ax_a)
    ax_a.set_title("NIRv resistance", pad=5)
    add_panel_label(ax_a, "a", x=-0.24, y=1.06)

    ax_b.plot(xn, nirv["nirv_p90_mean"], "-^", color=PALETTE["terracotta"], lw=1.6, ms=4.8, label="P90 lag")
    ax_b.set_xlabel(r"$\tau_{\mathrm{root}}$ (months)")
    ax_b.set_ylabel("P90 lag (GS mo)", color=PALETTE["terracotta"])
    ax_b.tick_params(axis="y", labelcolor=PALETTE["terracotta"])
    ax_b2 = ax_b.twinx()
    ax_b2.plot(xn, nirv["nirv_ext6_pct"], "--s", color=PALETTE["ochre"], lw=1.3, ms=4.0, label="Ext6 %")
    ax_b2.set_ylabel("Ext6 (%)", color=PALETTE["ochre"])
    ax_b2.tick_params(axis="y", labelcolor=PALETTE["ochre"])
    ax_b2.spines["top"].set_visible(False)
    style_axes(ax_b, grid_axis="x")
    ax_b.set_title("NIRv tail lag & Ext6", pad=5)
    add_panel_label(ax_b, "b", x=-0.24, y=1.06)

    ax_c.fill_between(xn, 0, nirv["nirv_t_hydro"], color=PALETTE["teal"], alpha=0.72, label=r"$T_{\mathrm{hydro}}$")
    ax_c.fill_between(xn, nirv["nirv_t_hydro"], nirv["nirv_t_hydro"] + nirv["nirv_t_bio"], color=PALETTE["muted_rose"], alpha=0.72, label=r"$T_{\mathrm{resid}}$")
    ax_c.set_xlabel(r"$\tau_{\mathrm{root}}$ (months)")
    ax_c.set_ylabel("Mean NIRv recovery (GS mo)")
    ax_c.legend(loc="upper left", frameon=False, fontsize=5.8)
    style_axes(ax_c)
    ax_c.set_title(r"NIRv $T_{\mathrm{hydro}}$ (42→56%)", pad=5)
    add_panel_label(ax_c, "c", x=-0.24, y=1.06)
    save_si_fig(fig, "SFig3_modis_nirv_validation")

    # -------------------------------------------------------------------------
    # SFig 4: SoilGrids Texture Control (Maps + Before/After Forest Comparison)
    # -------------------------------------------------------------------------
    soil = np.load(SOIL_CACHE)
    clay = np.where(nat_dry, soil["clay_pct"], np.nan)
    sand = np.where(nat_dry, soil["sand_pct"], np.nan)
    chk = pd.read_csv(TABLE_DIR / "phase3b1_soil_and_nirv_checks.csv")
    fig = plt.figure(figsize=figsize_mm(144.0))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.10, 1.0], wspace=0.28, hspace=0.46)
    ax1 = fig.add_subplot(gs[0, 0], projection=ccrs.PlateCarree())
    ax2 = fig.add_subplot(gs[0, 1], projection=ccrs.PlateCarree())
    ax3 = fig.add_subplot(gs[1, :])

    setup_robinson_map(ax1, clip_antarctica=True)
    im1 = ax1.pcolormesh(lon, lat, clay, transform=ccrs.PlateCarree(), cmap=cmaps["seq_lag"], vmin=5, vmax=55, shading="auto", rasterized=True, zorder=3)
    cb1 = fig.colorbar(im1, ax=ax1, orientation="horizontal", pad=0.14, fraction=0.052, shrink=0.82, aspect=26)
    cb1.set_label("SoilGrids clay content (%)", fontsize=6.4)
    ax1.set_title("Dryland soil clay (%)", pad=4)
    add_panel_label(ax1, "a", x=-0.06, y=1.06)

    setup_robinson_map(ax2, clip_antarctica=True)
    im2 = ax2.pcolormesh(lon, lat, sand, transform=ccrs.PlateCarree(), cmap=cmaps["seq_tau"], vmin=10, vmax=85, shading="auto", rasterized=True, zorder=3)
    cb2 = fig.colorbar(im2, ax=ax2, orientation="horizontal", pad=0.14, fraction=0.052, shrink=0.82, aspect=26)
    cb2.set_label("SoilGrids sand content (%)", fontsize=6.4)
    ax2.set_title("Dryland soil sand (%)", pad=4)
    add_panel_label(ax2, "b", x=-0.06, y=1.06)

    sub_p90 = chk[
        (chk["target"] == "sev_rec_p90")
        & (chk["test"].isin(["SoilTexture_ClusterReg", "NIRv_ClusterReg"]))
    ].copy().reset_index(drop=True)
    spec_labels = {
        "GOSIF_Base_5Cov": "GOSIF GPP (5 climate cov.)",
        "GOSIF_Plus_SoilGrids_7Cov": "GOSIF GPP + SoilGrids (7 cov.)",
        "MODIS_NIRv_5Cov": "MODIS NIRv (5 climate cov.)",
        "MODIS_NIRv_Plus_SoilGrids_7Cov": "MODIS NIRv + SoilGrids (7 cov.)",
    }
    y_p = np.arange(len(sub_p90))
    ax3.axvline(0.0, color="#7C8086", lw=0.75, ls="--")
    for i, (_, r) in enumerate(sub_p90.iterrows()):
        b, se = float(r["coef"]), float(r["se_cl5"])
        col = PALETTE["terracotta"] if "GOSIF" in str(r["spec"]) else PALETTE["teal"]
        ax3.plot([b - 1.96 * se, b + 1.96 * se], [i, i], color=col, lw=2.0)
        ax3.scatter([b], [i], s=48, color=col, edgecolor="white", lw=0.7, zorder=4)
        ax3.text(b + 1.96 * se + 0.010, i, f"b = {b:+.3f} (p = {r['p_cl5']:.1e})", va="center", fontsize=6.0, color=col)
    ax3.set_yticks(y_p)
    ax3.set_yticklabels([spec_labels.get(str(s), str(s)) for s in sub_p90["spec"]], fontsize=6.2)
    ax3.set_xlim(-0.02, 0.56)
    ax3.set_ylim(-0.6, len(sub_p90) - 0.4)
    ax3.set_xlabel(r"$b_{\mathrm{P90}}$ with 95% CI ($5^\circ\times 5^\circ$ spatial-cluster SEs)")
    style_axes(ax3, grid_axis="x")
    ax3.set_title("Robustness of P90 recovery slope to SoilGrids texture control", pad=5)
    add_panel_label(ax3, "c", x=-0.16, y=1.06)
    save_si_fig(fig, "SFig4_soilgrids_texture_control")

    # -------------------------------------------------------------------------
    # SFig 5: Multi-Dimensional Sensitivity Matrix (7 Specs, 5x5 deg Cluster SEs)
    # -------------------------------------------------------------------------
    sens = pd.read_csv(TABLE_DIR / "phase3b2_sensitivity_matrix.csv")
    fig, axes = plt.subplots(1, 3, figsize=figsize_mm(84.0), sharey=True, gridspec_kw={"wspace": 0.16})
    ys = np.arange(len(sens))
    for ax, (bcol, pcol, ttl, col) in zip(axes, [
        ("b_res_cl5", "p_res_cl5", r"$b_{\mathrm{res}}$ (Resistance)", PALETTE["slate_blue"]),
        ("b_p90_cl5", "p_p90_cl5", r"$b_{\mathrm{P90}}$ (P90 lag)", PALETTE["terracotta"]),
        ("b_ext6_cl5", "p_ext6_cl5", r"$b_{\mathrm{Ext6}}$ (Ext6 frac)", PALETTE["ochre"]),
    ]):
        ax.axvline(0.0, color="#6E7278", lw=0.7, ls="--")
        vals = sens[bcol].values
        pvs = sens[pcol].values
        ax.hlines(ys, 0.0, vals, color=col, lw=1.6, alpha=0.8)
        ax.scatter(vals, ys, s=42, color=col, edgecolor="white", lw=0.7, zorder=4)
        for yi, v, pv in zip(ys, vals, pvs):
            st = "***" if pv < 1e-3 else ("**" if pv < 1e-2 else ("*" if pv < 0.05 else "ns"))
            off = 0.04 * max(abs(vals.max()), abs(vals.min()))
            ax.text(v + (off if v >= 0 else -off), yi, st, va="center", ha="left" if v >= 0 else "right", fontsize=5.8, color=col, fontweight="bold")
        style_axes(ax, grid_axis="x")
        ax.set_title(ttl, pad=5)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([s.replace("Baseline (Oudin AI, crop<=20%, SPEI<-1.0, Rec>=0)", "Baseline (Oudin, SPEI<-1.0)") for s in sens["sensitivity_case"]], fontsize=5.8)
    add_panel_label(axes[0], "a", x=-0.55, y=1.06)
    add_panel_label(axes[1], "b", x=-0.08, y=1.06)
    add_panel_label(axes[2], "c", x=-0.08, y=1.06)
    save_si_fig(fig, "SFig5_multidimensional_sensitivity_matrix")

    # -------------------------------------------------------------------------
    # SFig 6: P90 & P95 Long-Tail Event Decomposition (enlarged +18%)
    # -------------------------------------------------------------------------
    hb = pd.read_csv(TABLE_DIR / "phase2b2_hydro_bio_decomp_bins.csv")
    plt.rcParams.update({"font.size": 8.4, "axes.labelsize": 8.8, "axes.titlesize": 9.2, "xtick.labelsize": 7.8, "ytick.labelsize": 7.8, "legend.fontsize": 7.8})
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=figsize_mm(90.0), gridspec_kw={"wspace": 0.34})
    for ax, subset, ttl, lbl in (
        (ax_a, "LongTail_P90_Events", r"P90 long-tail events ($\geq 9$ GS mo)", "a"),
        (ax_b, "LongTail_P95_Events", r"P95 extreme-tail events ($\geq 14$ GS mo)", "b"),
    ):
        sub = hb[hb["event_subset"] == subset].sort_values("bin")
        xb = sub["gleam_tau_mean"].values
        th, tt, nev = sub["t_hydro_mean"].values, sub["t_total_mean"].values, sub["n_events"].values
        sz = 30.0 + 130.0 * (nev - nev.min()) / max(nev.max() - nev.min(), 1.0)
        for x0, yh, yt in zip(xb, th, tt):
            ax.plot([x0, x0], [0, yh], color=PALETTE["teal"], lw=2.3, alpha=0.85)
            ax.plot([x0, x0], [yh, yt], color=PALETTE["terracotta"], lw=2.3, alpha=0.85)
        ax.scatter(xb, th, s=sz * 0.5, color=PALETTE["teal"], edgecolor="white", lw=0.7, zorder=4, label=r"$T_{\mathrm{hydro}}$")
        ax.scatter(xb, tt, s=sz, color=PALETTE["terracotta"], edgecolor="white", lw=0.7, zorder=5, label=r"$T_{\mathrm{total}}$ ($\propto n_{\mathrm{events}}$)")
        ax.text(xb[0] + 0.3, tt[0] + 0.8, f"n={int(nev[0]):,}", fontsize=5.8, color=PALETTE["charcoal"])
        ax.text(xb[-1] - 0.5, tt[-1] + 1.0, f"n={int(nev[-1]):,}", ha="right", fontsize=6.0, fontweight="bold", color=PALETTE["burgundy"])
        ax.set_xlabel(r"$\tau_{\mathrm{root}}$ (months)")
        ax.set_ylabel("Tail recovery lag (GS months)")
        ax.set_ylim(0, tt.max() + 3.2)
        ax.legend(loc="lower right", frameon=False, fontsize=5.8)
        style_axes(ax)
        ax.set_title(ttl, pad=5)
        add_panel_label(ax, lbl, x=-0.18, y=1.06)
    save_si_fig(fig, "SFig6_p90_p95_longtail_event_decomposition")

    # -------------------------------------------------------------------------
    # SFig 7: Mild/Short vs Severe/Prolonged Drought Contrast
    # -------------------------------------------------------------------------
    plot_sfig7_contrast()

    # -------------------------------------------------------------------------
    # SFig 8: Cross-Scale Verification: Loess Plateau 0.1 deg MVP (stripped Fig 3c!)
    # -------------------------------------------------------------------------
    mvp = pd.read_csv(TABLE_DIR / "mvp_mechanism_tail_bins.csv")
    xm = mvp["root_tau_mean"].values
    fig, ax = plt.subplots(figsize=figsize_mm(78.0))
    l1, = ax.plot(xm, mvp["res_mean"], "-o", color=PALETTE["slate_blue"], lw=1.7, ms=5.0, label="Resistance (z-score)")
    ax.set_xlabel(r"Loess Plateau 0.1° root-zone soil moisture memory, $\tau_{\mathrm{root}}$ (months)")
    ax.set_ylabel("Drought resistance (z-score)", color=PALETTE["slate_blue"])
    ax.tick_params(axis="y", labelcolor=PALETTE["slate_blue"])
    ax.set_ylim(-1.52, -1.22)
    style_axes(ax, grid_axis="x")
    ax2 = ax.twinx()
    l2, = ax2.plot(xm, mvp["rec_p95_pix"], "-s", color=PALETTE["burgundy"], lw=1.6, ms=4.6, label="P95 tail lag")
    l3, = ax2.plot(xm, mvp["rec_p90_pix"], "-^", color=PALETTE["terracotta"], lw=1.5, ms=4.8, label="P90 tail lag")
    l4, = ax2.plot(xm, mvp["rec_med_pix"], "--o", color=PALETTE["sage"], lw=1.35, ms=4.0, label="Median recovery")
    ax2.set_ylabel("Recovery lag (GS months)", color=PALETTE["terracotta"])
    ax2.tick_params(axis="y", labelcolor=PALETTE["terracotta"])
    ax2.spines["top"].set_visible(False)
    ax2.set_ylim(0.0, 6.4)
    ax.legend([l1, l2, l3, l4], [h.get_label() for h in (l1, l2, l3, l4)], loc="upper center", ncol=4, frameon=False, fontsize=6.2)
    ax.text(0.98, 0.25, r"Loess Plateau 0.1° ($n = 8,571$ pixels, $68,676$ events)", transform=ax.transAxes, ha="right", fontsize=6.0, color=PALETTE["mid_gray"])
    ax.set_title("Cross-scale verification: Loess Plateau 0.1° high-resolution transect", pad=6)
    save_si_fig(fig, "SFig8_loess_plateau_0p1_verification")

    # -------------------------------------------------------------------------
    # SFig 9: 9-Feature GBDT + SoilGrids Cleveland Dot Plot & SHAP Beeswarm
    # -------------------------------------------------------------------------
    shap_d = np.load(DATA_DIR / "phase3b2_gbdt_shap_samples.npz", allow_pickle=True)
    feat_names = [str(f) for f in shap_d["feature_names"]]
    X_sh = shap_d["X_sample"]
    S_p90 = shap_d["shap_p90"]

    plt.rcParams.update({"font.size": 8.4, "axes.labelsize": 8.8, "axes.titlesize": 9.2, "xtick.labelsize": 7.8, "ytick.labelsize": 7.8, "legend.fontsize": 7.8})
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=figsize_mm(108.0), gridspec_kw={"wspace": 0.46})
    gbdt_9 = [
        ("Aridity index", 35.1, 35.5), ("Mean VPD", 28.7, 31.7), ("Soil sand (%)", 5.9, 9.3),
        ("GPP trend", 3.5, 5.2), (r"$\tau_{\mathrm{root}}$ (GLEAM)", 5.1, 5.1), ("Drought dur.", 8.9, 5.1),
        ("Peak SPEI-3", 2.4, 3.2), ("Soil clay (%)", 6.8, 2.6), (r"$E_{\mathrm{t}}$ trend", 3.5, 2.2),
    ][::-1]
    yc = np.arange(len(gbdt_9))
    for i, (lbl, r_imp, p_imp) in enumerate(gbdt_9):
        ax_a.plot([r_imp, p_imp], [i, i], color="#B0ACA4", lw=1.4)
        ax_a.scatter([r_imp], [i], s=34, color=PALETTE["slate_blue"], edgecolor="white", lw=0.6, label="Resistance ($R^2=0.315$)" if i == 0 else "")
        ax_a.scatter([p_imp], [i], s=38, color=PALETTE["terracotta"], marker="D", edgecolor="white", lw=0.6, label="P90 lag ($R^2=0.234$)" if i == 0 else "")
        if "tau" in lbl:
            ax_a.axhspan(i - 0.4, i + 0.4, color="#F9EAE6", alpha=0.8, zorder=0)
    ax_a.set_yticks(yc)
    ax_a.set_yticklabels([x[0] for x in gbdt_9], fontsize=6.6)
    ax_a.set_xlabel("Relative permutation importance (%)")
    ax_a.legend(loc="lower right", frameon=False, fontsize=6.4)
    style_axes(ax_a, grid_axis="x")
    ax_a.set_title("GBDT + SoilGrids importance", pad=5)
    add_panel_label(ax_a, "a", x=-0.32, y=1.05)

    # Panel b: SHAP beeswarm (2,500 subsampled points per feature for crisp rendering)
    mean_abs = np.mean(np.abs(S_p90), axis=0)
    order_sh = np.argsort(mean_abs)
    pretty = {
        "aridity_index_oudin": "Aridity index", "mean_vpd": "Mean VPD", "sand_pct": "Soil sand (%)",
        "gleam_root_tau": r"$\tau_{\mathrm{root}}$ (GLEAM)", "clay_pct": "Soil clay (%)",
        "sev_peak_spei_mean": "Peak SPEI-3", "sev_dur_mean": "Drought dur.",
        "gpp_trend": "GPP trend", "gleam_et_trend": r"$E_{\mathrm{t}}$ trend",
    }
    sub_idx = rng.choice(X_sh.shape[0], size=2000, replace=False)
    ax_b.axvline(0.0, color="#6E7278", lw=0.7, ls="--")
    for row_i, fi in enumerate(order_sh):
        sv = S_p90[sub_idx, fi]
        xv = X_sh[sub_idx, fi]
        q5, q95 = np.nanpercentile(xv, [5, 95])
        xn_c = np.clip((xv - q5) / max(q95 - q5, 1e-6), 0, 1)
        jit = rng.uniform(-0.24, 0.24, size=len(sv))
        sc = ax_b.scatter(sv, np.full(len(sv), row_i) + jit, c=xn_c, cmap=cmaps["div_shift"], s=4.5, alpha=0.55, edgecolors="none", rasterized=True)
    ax_b.set_yticks(np.arange(len(order_sh)))
    ax_b.set_yticklabels([pretty.get(feat_names[i], feat_names[i]) for i in order_sh], fontsize=6.6)
    ax_b.set_xlim(-4.5, 5.5)
    ax_b.set_xlabel("SHAP value on P90 lag (GS months)")
    cb = fig.colorbar(sc, ax=ax_b, fraction=0.045, pad=0.03)
    cb.set_ticks([0, 1])
    cb.set_ticklabels(["Low", "High"])
    cb.set_label("Feature value", fontsize=6.4)
    style_axes(ax_b, grid_axis="x")
    ax_b.set_title("Monte Carlo SHAP beeswarm (P90)", pad=5)
    add_panel_label(ax_b, "b", x=-0.30, y=1.05)
    save_si_fig(fig, "SFig9_gbdt_soilgrids_and_shap_beeswarm")

    # -------------------------------------------------------------------------
    # SFig 10: SHAP Single-Variable Dependence Curves (2x3)
    # -------------------------------------------------------------------------
    dep_feats = ["gleam_root_tau", "aridity_index_oudin", "mean_vpd", "sand_pct", "clay_pct", "gleam_et_trend"]
    fig, axes = plt.subplots(2, 3, figsize=figsize_mm(106.0), gridspec_kw={"wspace": 0.34, "hspace": 0.42})
    for idx_f, (ax, fn) in enumerate(zip(axes.ravel(), dep_feats)):
        fi = feat_names.index(fn)
        xv, sv = X_sh[:, fi], S_p90[:, fi]
        q2, q98 = np.nanpercentile(xv, [2, 98])
        m = np.isfinite(xv) & np.isfinite(sv) & (xv >= q2) & (xv <= q98)
        xv_m, sv_m = xv[m], sv[m]
        si = rng.choice(len(xv_m), size=min(2500, len(xv_m)), replace=False)
        ax.axhline(0.0, color="#7C8086", lw=0.65, ls="--")
        ax.scatter(xv_m[si], sv_m[si], s=3.5, color=PALETTE["light_blue"], alpha=0.30, edgecolors="none", rasterized=True)
        # Binned median curve
        edges = np.quantile(xv_m, np.linspace(0, 1, 13))
        bx, by = [], []
        for k in range(12):
            mk = (xv_m >= edges[k]) & (xv_m <= edges[k + 1] if k == 11 else xv_m < edges[k + 1])
            if mk.sum() > 20:
                bx.append(float(np.median(xv_m[mk])))
                by.append(float(np.median(sv_m[mk])))
        ax.plot(bx, by, "-o", color=PALETTE["terracotta"] if fn == "gleam_root_tau" else PALETTE["slate_blue"], lw=1.5, ms=3.5)
        ax.set_xlabel(pretty.get(fn, fn), fontsize=6.4)
        if idx_f % 3 == 0:
            ax.set_ylabel("SHAP (GS mo)", fontsize=6.4)
        style_axes(ax)
        add_panel_label(ax, chr(97 + idx_f), x=-0.18, y=1.06)
    save_si_fig(fig, "SFig10_shap_dependence_curves")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
