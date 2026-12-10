#!/usr/bin/env python3
"""
Flagship Figure 6 — Strict Liu et al. (2025) Commun. Earth Environ. Fig. 6 Style
  figsize = (7.4, 8.6) in, 600 DPI PNG + vector PDF -> outputs/figures/nature_flagship/Flagship_Fig6.*
  11-panel (a-k) full-page flagship matrix:
    Rows 1-3 (3x3):
      Row 1: OBS / Hist baseline (2000-2024)
      Row 2: SSP2-4.5 (2071-2100; n=5, 4 families)
      Row 3: SSP5-8.5 (2071-2100; n=10, 8 families)
      Col 1 (a, d, g): Robinson 1.0 deg OC 30-yr GPP deficit C_tot (g C m-2) + tight right vertical cbar
      Col 2 (b, e, h): Robinson 1.0 deg Compound share (%) [Hist] / Delta Comp (pp) [SSPs] + vertical cbar
      Col 3 (c, f, i): Pixel-locked dual-x-axis zonal profile (bottom green C_tot, top crimson Comp/DeltaComp)
                       with soft #FDE8E8 / #E8F6EC horizontal latitude bands.
    Row 4 (j, k, 50%/50% width, 0.75 pt 4-sided boxes):
      j: Dual-y trajectory across 1985-2014, 2041-2070, 2071-2100: Left = OC C_tot (Pg C, fixed + dynamic),
         Right = expanded 15-ESM NPP deficit multiplier (x).
      k: Dual-y trajectory: Left = Compound share (%), Right = OC P90 lag (GS mo, noting late truncation),
         PLUS crisp mini inset bar chart of 6 canonical dryland regions (late SSP5-8.5 OC C_tot, Pg C).
"""

from __future__ import annotations

from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
import netCDF4 as nc4
import numpy as np
import pandas as pd

PROJECT_ROOT = Path("/mnt/e/smm_drought_nc")
DATA_DIR = PROJECT_ROOT / "data/processed"
TABLE_DIR = PROJECT_ROOT / "outputs/tables"
OUT_DIR = PROJECT_ROOT / "outputs/figures/nature_flagship"

CTOT_HEX = ["#FFF7EC", "#FEE391", "#FEC44F", "#FE9929", "#D95F0E", "#993404"]
COMP_SEQ_HEX = ["#FFF5EB", "#FDD0A2", "#FDAE6B", "#FD8D3C", "#E6550D", "#A63603"]
DCOMP_DIV_HEX = ["#2166AC", "#67A9CF", "#D1E5F0", "#FFFFFF", "#FDDBC7", "#EF8A62", "#B2182B"]


def _apply_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 6.4,
        "axes.labelsize": 6.8,
        "xtick.labelsize": 5.9,
        "ytick.labelsize": 5.9,
        "legend.fontsize": 5.8,
        "axes.linewidth": 0.72,
        "axes.edgecolor": "#111111",
        "xtick.major.size": 2.2,
        "ytick.major.size": 2.2,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
    })


def _setup_rob(ax: plt.Axes) -> None:
    ax.set_global()
    ax.set_facecolor("white")
    ax.add_feature(cfeature.LAND, facecolor="#F2F2F2", edgecolor="none", zorder=1)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.25, edgecolor="#555555", zorder=4)
    ax.gridlines(draw_labels=False, linewidth=0.25, color="#CCCCCC", alpha=0.65,
                 xlocs=[-120, -60, 0, 60, 120], ylocs=[-60, -30, 0, 30, 60], zorder=2)
    if "geo" in ax.spines:
        ax.spines["geo"].set_linewidth(0.45)
        ax.spines["geo"].set_edgecolor("#444444")


def _zonal_4deg(lat: np.ndarray, arr2d: np.ndarray):
    edges = np.arange(-58.0, 66.0, 4.0)
    cs, ms, sds = [], [], []
    for k in range(len(edges) - 1):
        m = (lat >= edges[k]) & (lat < edges[k + 1])
        v = arr2d[m, :]
        v = v[np.isfinite(v)]
        if v.size >= 5:
            cs.append(0.5 * (edges[k] + edges[k + 1]))
            ms.append(float(np.mean(v)))
            sds.append(float(np.std(v)))
    return np.asarray(cs), np.asarray(ms), np.asarray(sds)


def main() -> int:
    _apply_style()

    with nc4.Dataset(DATA_DIR / "phase3b3_cmip6_spatial_mme_1p0.nc", "r") as ds:
        lat = np.asarray(ds.variables["lat"][:], dtype=np.float64)
        lon = np.asarray(ds.variables["lon"][:], dtype=np.float64)
        obs_c = np.ma.filled(ds.variables["obs_c_tot_gm2"][:, :], np.nan).astype(np.float32)
        obs_cmp = np.ma.filled(ds.variables["obs_comp_frac"][:, :], np.nan).astype(np.float32)
        c_245 = np.ma.filled(ds.variables["ssp245_2071_2100_oc_c_tot_gm2_med"][:, :], np.nan).astype(np.float32)
        dc_245 = np.ma.filled(ds.variables["ssp245_2071_2100_delta_comp_med"][:, :], np.nan).astype(np.float32)
        ag_245 = np.ma.filled(ds.variables["ssp245_2071_2100_delta_comp_agree_pos_pct"][:, :], np.nan).astype(np.float32)
        c_585 = np.ma.filled(ds.variables["ssp585_2071_2100_oc_c_tot_gm2_med"][:, :], np.nan).astype(np.float32)
        dc_585 = np.ma.filled(ds.variables["ssp585_2071_2100_delta_comp_med"][:, :], np.nan).astype(np.float32)
        ag_585 = np.ma.filled(ds.variables["ssp585_2071_2100_delta_comp_agree_pos_pct"][:, :], np.nan).astype(np.float32)

    all10 = pd.read_csv(TABLE_DIR / "phase3_cmip6_all10_models.csv")
    dyn = pd.read_csv(TABLE_DIR / "phase3b3_cmip6_dynamic_mask.csv")
    npp_sum = pd.read_csv(TABLE_DIR / "phase3b4_cmip6_npp16_summary.csv")
    reg_df = pd.read_csv(TABLE_DIR / "phase3b3_regional_cmip6_summary.csv")

    cm_ctot = ListedColormap(CTOT_HEX, name="liu_ctot_warm")
    cm_ctot.set_over("#662506")
    cm_ctot.set_bad("none")

    cm_cseq = ListedColormap(COMP_SEQ_HEX, name="liu_cseq")
    cm_cseq.set_over("#661E00")
    cm_cseq.set_bad("none")

    cm_ddiv = ListedColormap(DCOMP_DIV_HEX, name="liu_ddiv")
    cm_ddiv.set_under("#0D3B6E")
    cm_ddiv.set_over("#67001F")
    cm_ddiv.set_bad("none")

    fig = plt.figure(figsize=(7.4, 8.6), facecolor="white")
    outer = gridspec.GridSpec(2, 1, height_ratios=[3.15, 1.38], hspace=0.20)
    mat_gs = gridspec.GridSpecFromSubplotSpec(
        3, 3, subplot_spec=outer[0],
        width_ratios=[1.20, 1.20, 0.56],
        hspace=0.18, wspace=0.30,
    )
    bot_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], wspace=0.30)

    rows_cfg = [
        (0, "OBS 1.0°\n(2000–2024, 25 yr)", obs_c, [0, 200, 400, 600, 800, 1000, 1200],
         obs_cmp, [0, 8, 16, 24, 32, 40, 48], None, cm_cseq, "max", "Comp (%)", (0, 45), (0, 1200), ("a", "b", "c")),
        (1, "SSP2-4.5\n(2071–2100)", c_245, [0, 400, 800, 1200, 1600, 2000, 2400],
         dc_245, [-20, -10, -2, 2, 10, 20, 30, 40], ag_245, cm_ddiv, "both", r"$\Delta$Comp (pp)", (-15, 42), (0, 2400), ("d", "e", "f")),
        (2, "SSP5-8.5\n(2071–2100)", c_585, [0, 400, 800, 1200, 1600, 2000, 2400],
         dc_585, [-20, -10, -2, 2, 10, 20, 30, 40], ag_585, cm_ddiv, "both", r"$\Delta$Comp (pp)", (-15, 42), (0, 2400), ("g", "h", "i")),
    ]

    align_jobs = []
    for ri, tag, arr_c, b_c, arr_m, b_m, arr_ag, cm_m, ext_m, lbl_m, xlim_m, xlim_c, plbls in rows_cfg:
        ax1 = fig.add_subplot(mat_gs[ri, 0], projection=ccrs.Robinson())
        ax2 = fig.add_subplot(mat_gs[ri, 1], projection=ccrs.Robinson())
        ax3 = fig.add_subplot(mat_gs[ri, 2])

        # Col 1: C_tot
        _setup_rob(ax1)
        norm_c = BoundaryNorm(b_c, cm_ctot.N, extend="neither")
        q1 = ax1.pcolormesh(lon, lat, arr_c, transform=ccrs.PlateCarree(),
                            cmap=cm_ctot, norm=norm_c, shading="auto", rasterized=True, zorder=3)
        ax1.text(0.02, 0.06, tag, transform=ax1.transAxes, ha="left", va="bottom",
                 fontsize=5.8, fontweight="bold", color="#111111", zorder=10)
        ax1.text(-0.04, 1.01, plbls[0], transform=ax1.transAxes, fontsize=9.2, fontweight="bold",
                 va="bottom", ha="left", color="#111111")

        # Col 2: Compound / Delta Comp
        _setup_rob(ax2)
        norm_m = BoundaryNorm(b_m, cm_m.N, extend="neither")
        q2 = ax2.pcolormesh(lon, lat, arr_m, transform=ccrs.PlateCarree(),
                            cmap=cm_m, norm=norm_m, shading="auto", rasterized=True, zorder=3)
        if arr_ag is not None:
            sig = np.isfinite(arr_m) & np.isfinite(arr_ag) & (arr_ag >= 80.0)
            sr, sc = np.where(sig)
            if len(sr) > 0:
                ax2.scatter(lon[sc[::3]], lat[sr[::3]], s=0.35, c="#111111", marker=".", linewidths=0,
                            alpha=0.55, transform=ccrs.PlateCarree(), rasterized=True, zorder=5)
        ax2.text(0.02, 0.06, tag, transform=ax2.transAxes, ha="left", va="bottom",
                 fontsize=5.8, fontweight="bold", color="#111111", zorder=10)
        ax2.text(-0.04, 1.01, plbls[1], transform=ax2.transAxes, fontsize=9.2, fontweight="bold",
                 va="bottom", ha="left", color="#111111")

        # Col 3: Dual-x-axis zonal profile with soft red/green horizontal bands (Liu et al. Fig. 6c,f,i)
        c_lat, c_mu, c_sd = _zonal_4deg(lat, arr_c)
        m_lat, m_mu, m_sd = _zonal_4deg(lat, arr_m)

        # Horizontal soft bands highlighting high-risk (positive surge / high comp) vs low-risk latitude zones
        thresh_m = 20.0 if ri == 0 else 0.0
        for lk, mv in zip(m_lat, m_mu):
            band_col = "#FDE8E8" if mv > thresh_m else "#E8F6EC"
            ax3.axhspan(lk - 2.0, lk + 2.0, color=band_col, alpha=0.65, lw=0, zorder=0)

        ax3.fill_betweenx(c_lat, np.clip(c_mu - 0.5 * c_sd, *xlim_c), np.clip(c_mu + 0.5 * c_sd, *xlim_c),
                          color="#993404", alpha=0.22, lw=0, zorder=2)
        ax3.plot(c_mu, c_lat, color="#993404", lw=1.15, zorder=3)
        ax3.set_xlim(*xlim_c)
        ax3.set_ylim(-60, 68)
        ax3.set_yticks([-60, -30, 0, 30, 60])
        ax3.set_yticklabels(["60°S", "30°S", "0°", "30°N", "60°N"], fontsize=5.6)
        ax3.yaxis.tick_right()
        ax3.tick_params(axis="x", colors="#993404", labelsize=5.5, length=2.0, pad=1.5)
        ax3.tick_params(axis="y", length=2.0, pad=1.8)
        if ri == 2:
            ax3.set_xlabel(r"OC $C_{\mathrm{tot}}$ (g C m$^{-2}$)", fontsize=6.0, color="#993404", labelpad=1.8)

        ax3_top = ax3.twiny()
        if ri > 0:
            ax3_top.axvline(0.0, color="#555555", lw=0.55, ls="--", zorder=1)
        ax3_top.fill_betweenx(m_lat, np.clip(m_mu - 0.5 * m_sd, *xlim_m), np.clip(m_mu + 0.5 * m_sd, *xlim_m),
                              color="#2166AC" if ri > 0 else "#C0392B", alpha=0.18, lw=0, zorder=2)
        ax3_top.plot(m_mu, m_lat, color="#2166AC" if ri > 0 else "#C0392B", lw=1.15, zorder=4)
        ax3_top.set_xlim(*xlim_m)
        ax3_top.tick_params(axis="x", colors="#2166AC" if ri > 0 else "#C0392B", labelsize=5.5, length=2.0, pad=1.5)
        if ri == 0:
            ax3_top.set_xlabel(lbl_m, fontsize=6.0, color="#C0392B", labelpad=2.0)

        for sp in list(ax3.spines.values()) + list(ax3_top.spines.values()):
            sp.set_linewidth(0.65)
            sp.set_color("#222222")
        ax3.text(-0.22, 1.01, plbls[2], transform=ax3.transAxes, fontsize=9.2, fontweight="bold",
                 va="bottom", ha="left", color="#111111")

        # Placeholder vertical colorbars positioned strictly after draw
        cax1 = fig.add_axes([0.3, 0.5, 0.01, 0.15])
        cax2 = fig.add_axes([0.6, 0.5, 0.01, 0.15])
        align_jobs.append((ax1, cax1, q1, b_c, "max", r"$C_{\mathrm{tot}}$", ax2, cax2, q2, b_m, ext_m, lbl_m, ax3))

    # --- Bottom Row: Panel j (Left 50%) & Panel k (Right 50% + Regional Inset) ---
    obs_row = all10[(all10["source_id"] == "OBS_GLEAM_GOSIF") & (all10["member_id"] == "all_dryland")].iloc[0]
    cmip = all10[all10["source_id"] != "OBS_GLEAM_GOSIF"].copy()
    mod_src = cmip[(cmip["scenario"] == "modern") & (cmip["period"] == "2000-2024")].set_index("source_id")
    obs_c_pg, obs_p90 = float(obs_row["c_tot_PgC"]), float(obs_row["p90_rec_pix_mean"])

    def _agg_scen(scen: str):
        mlist = sorted(cmip[cmip["scenario"] == scen]["source_id"].unique())
        c_mat, comp_mat, p90_mat = np.full((len(mlist), 3), np.nan), np.full((len(mlist), 3), np.nan), np.full((len(mlist), 3), np.nan)
        for mi, m in enumerate(mlist):
            sf_c = obs_c_pg / max(float(mod_src.loc[m]["c_tot_PgC"]), 1e-6)
            sf_p = obs_p90 / max(float(mod_src.loc[m]["p90_rec_pix_mean"]), 1e-6)
            for ti, (sc, per) in enumerate([("historical", "1985-2014"), (scen, "2041-2070"), (scen, "2071-2100")]):
                sub = cmip[(cmip["source_id"] == m) & (cmip["scenario"] == sc) & (cmip["period"] == per)]
                if len(sub):
                    r = sub.iloc[0]
                    c_mat[mi, ti] = float(r["c_tot_PgC"]) * sf_c
                    comp_mat[mi, ti] = float(r["compound_frac_pct"])
                    p90_mat[mi, ti] = float(r["p90_rec_pix_mean"]) * sf_p
        return c_mat, comp_mat, p90_mat

    c2, cmp2, p2 = _agg_scen("ssp245")
    c5, cmp5, p5 = _agg_scen("ssp585")
    x3 = np.array([0.0, 1.0, 2.0])
    xlbls = ["1985–2014", "2041–2070", "2071–2100"]

    # Panel j: OC C_tot (fixed + dynamic) + right axis 15-ESM NPP multiplier
    ax_j = fig.add_subplot(bot_gs[0, 0])
    ax_j2 = ax_j.twinx()

    for mat, scen, col, lbl in [(c2, "ssp245", "#4575B4", "SSP2-4.5 (fixed)"), (c5, "ssp585", "#D73027", "SSP5-8.5 (fixed)")]:
        q25, med, q75 = np.nanpercentile(mat, [25, 50, 75], axis=0)
        ax_j.fill_between(x3, q25, q75, color=col, alpha=0.16, lw=0, zorder=1)
        ax_j.plot(x3, med, "-o", color=col, lw=1.6, ms=3.8, mfc=col, mec="white", mew=0.5, label=lbl, zorder=4)
        # Dynamic mask late-century & mid-century dashed curve
        d_mid = float(dyn[(dyn["scenario"] == scen) & (dyn["period"] == "2041-2070")]["dynamic_oc_c_tot_PgC_med"].iloc[0])
        d_late = float(dyn[(dyn["scenario"] == scen) & (dyn["period"] == "2071-2100")]["dynamic_oc_c_tot_PgC_med"].iloc[0])
        ax_j.plot(x3, [med[0], d_mid, d_late], "--s", color=col, lw=1.15, ms=3.2, mfc="white", mec=col,
                  label=f"{scen.upper()[:3]}2-4.5 (dyn.)" if scen == "ssp245" else "SSP5-8.5 (dyn.)", zorder=3)

    # Right axis: 15-ESM NPP multipliers (1.0 -> mid -> late)
    npp_245_m = [1.0,
                 float(npp_sum[(npp_sum["scenario"] == "ssp245") & (npp_sum["period"] == "2041-2070")]["c_tot_mult_vs_hist_med"].iloc[0]),
                 float(npp_sum[(npp_sum["scenario"] == "ssp245") & (npp_sum["period"] == "2071-2100")]["c_tot_mult_vs_hist_med"].iloc[0])]
    npp_585_m = [1.0,
                 float(npp_sum[(npp_sum["scenario"] == "ssp585") & (npp_sum["period"] == "2041-2070")]["c_tot_mult_vs_hist_med"].iloc[0]),
                 float(npp_sum[(npp_sum["scenario"] == "ssp585") & (npp_sum["period"] == "2071-2100")]["c_tot_mult_vs_hist_med"].iloc[0])]
    ax_j2.plot(x3, npp_245_m, ":^", color="#1B7837", lw=1.1, ms=3.4, label="15-ESM NPP × (SSP2-4.5)", zorder=5)
    ax_j2.plot(x3, npp_585_m, "-.^", color="#00441B", lw=1.1, ms=3.4, label="15-ESM NPP × (SSP5-8.5)", zorder=5)

    ax_j.set_xticks(x3)
    ax_j.set_xticklabels(xlbls, fontsize=6.2)
    ax_j.set_xlim(-0.15, 2.18)
    ax_j.set_ylim(0, 78)
    ax_j2.set_ylim(0.5, 3.45)
    ax_j.set_ylabel("OC 30-yr GPP deficit (Pg C)", fontsize=6.8)
    ax_j2.set_ylabel("15-ESM NPP multiplier (×)", fontsize=6.6, color="#1B7837")
    ax_j2.tick_params(axis="y", colors="#1B7837")
    ax_j.grid(axis="y", color="#EBEBEB", lw=0.45)
    h1, l1 = ax_j.get_legend_handles_labels()
    h2, l2 = ax_j2.get_legend_handles_labels()
    ax_j.legend(h1 + h2, l1 + l2, loc="upper left", bbox_to_anchor=(0.01, 0.90), frameon=False, fontsize=4.9, ncol=2, columnspacing=0.6, labelspacing=0.22, handlelength=1.2)
    ax_j.text(0.02, 0.97, "j", transform=ax_j.transAxes, fontsize=9.2, fontweight="bold", va="top", ha="left")
    for sp in list(ax_j.spines.values()) + list(ax_j2.spines.values()):
        sp.set_linewidth(0.75)

    # Panel k: Compound share (%) + right axis OC P90 lag + upper-left Regional Inset
    ax_k = fig.add_subplot(bot_gs[0, 1])
    ax_k2 = ax_k.twinx()

    for mat_cmp, mat_p90, col, lbl in [
        (cmp2, p2, "#4575B4", "SSP2-4.5 Comp %"),
        (cmp5, p5, "#D73027", "SSP5-8.5 Comp %"),
    ]:
        q25, med, q75 = np.nanpercentile(mat_cmp, [25, 50, 75], axis=0)
        ax_k.fill_between(x3, q25, q75, color=col, alpha=0.16, lw=0, zorder=1)
        ax_k.plot(x3, med, "-o", color=col, lw=1.6, ms=3.8, mfc=col, mec="white", mew=0.5, label=lbl, zorder=4)
        p_med = np.nanmedian(mat_p90, axis=0)
        ax_k2.plot(x3, p_med, "--d", color=col, lw=1.1, ms=3.2, mfc="white", mec=col,
                   label=lbl.replace("Comp %", "OC P90"), zorder=3)

    ax_k.set_xticks(x3)
    ax_k.set_xticklabels(xlbls, fontsize=6.2)
    ax_k.set_xlim(-0.15, 2.18)
    ax_k.set_ylim(8, 56)
    ax_k2.set_ylim(4.6, 10.6)
    ax_k.set_ylabel("Compound drought share (%)", fontsize=6.8)
    ax_k2.set_ylabel("OC P90 lag (GS months)", fontsize=6.6, color="#555555")
    ax_k.grid(axis="y", color="#EBEBEB", lw=0.45)
    hk1, lk1 = ax_k.get_legend_handles_labels()
    hk2, lk2 = ax_k2.get_legend_handles_labels()
    ax_k.legend(hk1 + hk2, lk1 + lk2, loc="lower right", frameon=False, fontsize=5.2, ncol=2,
                columnspacing=0.6, handlelength=1.4, labelspacing=0.25)
    ax_k.text(0.98, 0.97, "k", transform=ax_k.transAxes, fontsize=9.2, fontweight="bold", va="top", ha="right")
    for sp in list(ax_k.spines.values()) + list(ax_k2.spines.values()):
        sp.set_linewidth(0.75)

    # Mini regional inset in upper-left of Panel k (strictly above curves, zero overlap)
    ax_in = ax_k.inset_axes([0.08, 0.63, 0.46, 0.30])
    r_sub = reg_df[(reg_df["scenario"] == "ssp585") & (reg_df["period"] == "2071-2100")].copy()
    code_map = {
        "Australia": "AUS", "South America Drylands": "SAM", "Western North America": "WNA",
        "Southern Africa": "SAF", "Sahel & North Africa": "SAH", "Central & East Asia / Loess Plateau": "CEA",
    }
    r_sub["code"] = r_sub["region"].map(code_map)
    r_sub = r_sub.dropna(subset=["code"]).sort_values("oc_c_tot_PgC_med", ascending=False)
    xi = np.arange(len(r_sub))
    ax_in.bar(xi, r_sub["oc_c_tot_PgC_med"].values, width=0.65, color="#D73027", alpha=0.80, edgecolor="#222222", lw=0.45)
    ax_in.set_xticks(xi)
    ax_in.set_xticklabels(r_sub["code"].values, fontsize=4.8, rotation=30, ha="right")
    ax_in.set_ylim(0, 12.2)
    ax_in.set_yticks([0, 5, 10])
    ax_in.tick_params(axis="y", labelsize=4.8, length=1.6, pad=1.2)
    ax_in.tick_params(axis="x", length=1.6, pad=1.0)
    ax_in.set_title("Late SSP5-8.5 OC (Pg C)", fontsize=5.2, fontweight="bold", pad=1.5)
    ax_in.spines["top"].set_visible(False)
    ax_in.spines["right"].set_visible(False)
    ax_in.spines["left"].set_linewidth(0.5)
    ax_in.spines["bottom"].set_linewidth(0.5)
    ax_in.set_facecolor("white")

    # Pixel-exact alignment of all vertical colorbars & dual-x zonal profiles to Robinson maps
    fig.canvas.draw()
    for ax1, cax1, q1, b_c, ext_c, lbl_c, ax2, cax2, q2, b_m, ext_m, lbl_m, ax3 in align_jobs:
        p1 = ax1.get_position()
        p2 = ax2.get_position()
        p3 = ax3.get_position()

        cax1.set_position([p1.x1 + 0.005, p1.y0 + 0.004, 0.010, p1.height - 0.010])
        cb1 = fig.colorbar(q1, cax=cax1, orientation="vertical", extend=ext_c, ticks=b_c[::2])
        cb1.ax.tick_params(labelsize=5.1, length=1.6, width=0.45, pad=1.2)
        cb1.ax.set_title(lbl_c, fontsize=5.4, pad=2.5)
        cb1.outline.set_linewidth(0.45)

        cax2.set_position([p2.x1 + 0.005, p2.y0 + 0.004, 0.010, p2.height - 0.010])
        tks_m = [0, 16, 32, 48] if ext_m == "max" else [-20, -10, 0, 10, 20, 30, 40]
        cb2 = fig.colorbar(q2, cax=cax2, orientation="vertical", extend=ext_m, ticks=tks_m)
        cb2.ax.tick_params(labelsize=5.0, length=1.6, width=0.45, pad=1.2)
        cb2.ax.set_title(lbl_m, fontsize=5.2, pad=2.5)
        cb2.outline.set_linewidth(0.45)

        # Lock Col 3 zonal profile to exact vertical [y0, height] of the row's Robinson maps
        ax3.set_position([p3.x0 + 0.014, p1.y0, p3.width, p1.height])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png_p = OUT_DIR / "Flagship_Fig6.png"
    pdf_p = OUT_DIR / "Flagship_Fig6.pdf"
    fig.savefig(png_p, format="png", dpi=600, bbox_inches="tight", pad_inches=0.10)
    fig.savefig(pdf_p, format="pdf", dpi=600, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    print(f"Saved: {png_p} & {pdf_p} (600 dpi)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
