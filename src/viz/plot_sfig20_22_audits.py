#!/usr/bin/env python3
"""
Generate Supplementary Figures SFig20..SFig22 (P0 & P1 Methodological Audits)
under outputs/figures/si/ (.pdf + 300 dpi .png) with Nature Communications styling.

  - SFig20: Sample-size thresholds (N>=5,6,8,10), Kaplan-Meier survival analysis & sustained recovery (K=1,2,3)
  - SFig21: MODIS MCD64A1 wildfire disturbance controls & multi-product soil moisture validation
  - SFig22: CMIP6 0-100 cm mrsol physical depth matching & 8-family non-independence weighting
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style_nc import (  # noqa: E402
    PALETTE,
    PROJECT_ROOT,
    add_panel_label,
    apply_nc_style,
    figsize_mm,
    style_axes,
)

AUDIT_P0 = PROJECT_ROOT / "outputs" / "audit_p0"
AUDIT_P1 = PROJECT_ROOT / "outputs" / "audit_p1"
SI_FIG_DIR = PROJECT_ROOT / "outputs" / "figures" / "si"


def save_si_fig(fig: plt.Figure, stem: str) -> None:
    SI_FIG_DIR.mkdir(parents=True, exist_ok=True)
    pdf_p = SI_FIG_DIR / f"{stem}.pdf"
    png_p = SI_FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_p, format="pdf", dpi=600, bbox_inches="tight", pad_inches=0.16)
    fig.savefig(png_p, format="png", dpi=600, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)
    print(f"Saved: {pdf_p.name} & {png_p.name} (300 dpi)")


def plot_sfig20() -> None:
    s2 = pd.read_csv(AUDIT_P0 / "stage2_p90_sample_censoring_audit.csv")
    sust = pd.read_csv(AUDIT_P1 / "p1_sustained_recovery_sensitivity.csv")

    plt.rcParams.update({"font.size": 8.4, "axes.labelsize": 8.8, "axes.titlesize": 9.2, "xtick.labelsize": 7.8, "ytick.labelsize": 7.8, "legend.fontsize": 7.8})
    fig = plt.figure(figsize=figsize_mm(104.0, 180.0))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.25, 1.0], wspace=0.34)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    # Panel a: Forest plot of b_P90 across sample-size thresholds, KM survival, and sustained recovery
    rows_a = []
    def _pick_s2(grp: str, spec: str, cov: str, tgt: str, lbl: str, col: str) -> None:
        r = s2[(s2["audit_group"] == grp) & (s2["spec"] == spec) & (s2["covariates"] == cov) & (s2["target"] == tgt)].iloc[0]
        rows_a.append((lbl, float(r["coef"]), float(r["se_cl5"]), float(r["p_cl5"]), col))

    _pick_s2("SampleSize_Threshold", "All_N>=1 (Baseline)", "5Cov_ClimDrought", "sev_rec_p90", "Baseline (N≥1, K=1)", PALETTE["charcoal"])
    _pick_s2("SampleSize_Threshold", "N_events>=5", "5Cov_ClimDrought", "sev_rec_p90", "Threshold N≥5", PALETTE["slate_blue"])
    _pick_s2("SampleSize_Threshold", "N_events>=6", "5Cov_ClimDrought", "sev_rec_p90", "Threshold N≥6", PALETTE["slate_blue"])
    _pick_s2("SampleSize_Threshold", "N_events>=8", "5Cov_ClimDrought", "sev_rec_p90", "Threshold N≥8", PALETTE["slate_blue"])
    _pick_s2("SampleSize_Threshold", "N_events>=10", "5Cov_ClimDrought", "sev_rec_p90", "Threshold N≥10", PALETTE["slate_blue"])
    _pick_s2("RightCensoring_Survival", "KM_Survival_P90_Cap24", "5Cov_ClimDrought", "km_p90_cap", "Kaplan–Meier P90 (cap 24)", PALETTE["teal"])
    _pick_s2("RightCensoring_Survival", "KM_Survival_P90_Strict", "5Cov_ClimDrought", "km_p90_strict", "Kaplan–Meier P90 (strict)", PALETTE["teal"])
    _pick_s2("RightCensoring_Survival", "Uncensored_Only_P90", "5Cov_ClimDrought", "unc_rec_p90", "Uncensored events only", PALETTE["teal"])

    for k_val, lbl in ((2, "Sustained K=2 GS mo"), (3, "Sustained K=3 GS mo")):
        r = sust[(sust["k_consec_gs_months"] == k_val) & (sust["covariates"] == "5Cov_ClimDrought")].iloc[0]
        rows_a.append((lbl, float(r["b_p90"]), float(r["se_p90_cl5"]), float(r["p_p90_cl5"]), PALETTE["terracotta"]))

    y_pos = np.arange(len(rows_a))[::-1]
    ax_a.axvline(0.0, color="#7C8086", lw=0.75, ls="--", zorder=1)
    for yi, (lbl, coef, se, pv, col) in zip(y_pos, rows_a):
        ci = 1.96 * se
        ax_a.plot([coef - ci, coef + ci], [yi, yi], color=col, lw=1.6, zorder=3)
        ax_a.scatter([coef], [yi], s=36, color=col, edgecolor="white", lw=0.6, zorder=4)
        stars = "***" if pv < 1e-3 else ("**" if pv < 1e-2 else ("*" if pv < 0.05 else ""))
        ax_a.text(coef + ci + 0.012, yi, f"{coef:+.3f}{stars}", va="center", ha="left", fontsize=6.3, color=col, fontweight="bold")

    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([x[0] for x in rows_a], fontsize=6.0)
    ax_a.set_xlim(-0.04, 0.58)
    ax_a.set_xlabel(r"$b_{\mathrm{P90}}$ (GS mo / mo, 95% CI, $5^\circ\times 5^\circ$ cluster SE)")
    style_axes(ax_a, grid_axis="x")
    ax_a.set_title("Tail sensitivity across thresholds & survival models", pad=5)
    add_panel_label(ax_a, "a", x=-0.34, y=1.06)

    # Panel b: Sustained recovery K=1,2,3 deduplicated C_dur + C_rec & post-drought share
    s5 = sust[sust["covariates"] == "5Cov_ClimDrought"].sort_values("k_consec_gs_months")
    xk = np.arange(len(s5))
    cd = s5["c_dur_dedup_PgC"].values
    cr = s5["c_rec_dedup_PgC"].values
    sh = s5["legacy_share_dedup_pct"].values

    b1 = ax_b.bar(xk, cd, width=0.52, color=PALETTE["sage"], alpha=0.90, edgecolor="white", lw=0.5, label=r"$C_{\mathrm{dur}}$")
    b2 = ax_b.bar(xk, cr, bottom=cd, width=0.52, color=PALETTE["sand"], alpha=0.92, edgecolor="white", lw=0.5, label=r"$C_{\mathrm{rec}}$")
    ax_b.set_xticks(xk)
    ax_b.set_xticklabels([f"K = {int(k)}\nGS mo" for k in s5["k_consec_gs_months"]], fontsize=6.2)
    ax_b.set_ylim(0, 22.0)
    ax_b.set_ylabel("Deduplicated GPP deficit (Pg C)")
    style_axes(ax_b, grid_axis="y")

    ax_b2 = ax_b.twinx()
    l_sh, = ax_b2.plot(xk, sh, "-o", color=PALETTE["burgundy"], lw=1.6, ms=4.8, label="Post-dr. %")
    ax_b2.set_ylabel("Post-drought share (%)", color=PALETTE["burgundy"])
    ax_b2.tick_params(axis="y", labelcolor=PALETTE["burgundy"])
    ax_b2.spines["top"].set_visible(False)
    ax_b2.set_ylim(18.0, 48.0)

    for xi, tot_v, sh_v in zip(xk, cd + cr, sh):
        ax_b2.text(xi, sh_v + 1.4, f"{sh_v:.1f}%\n({tot_v:.2f} Pg C)", ha="center", va="bottom", fontsize=6.3, color=PALETTE["burgundy"], fontweight="bold")

    ax_b.legend([b1, b2, l_sh], [r"$C_{\mathrm{dur}}$", r"$C_{\mathrm{rec}}$", "Post-dr. %"],
                loc="upper left", frameon=False, fontsize=6.3)
    ax_b.set_title("Sustained recovery GPP deficit ledger", pad=5)
    add_panel_label(ax_b, "b", x=-0.20, y=1.06)

    save_si_fig(fig, "SFig20_sample_survival_sustained_audit")


def plot_sfig21() -> None:
    fire = pd.read_csv(AUDIT_P1 / "p1_fire_disturbance_control.csv")
    corr = pd.read_csv(AUDIT_P1 / "p1_gldas_smap_vs_gleam_corr.csv")
    era5 = pd.read_csv(AUDIT_P0 / "stage3_gleam_vs_era5_dryland_corr.csv")
    era5 = era5[era5["pair"] == "GLEAM_SMrz_vs_ERA5_root"].copy()
    era5["stratum"] = era5["stratum"].replace({"All_Natural_Drylands_NoFreeze": "All_NatDry_n36113"})

    plt.rcParams.update({"font.size": 8.4, "axes.labelsize": 8.8, "axes.titlesize": 9.2, "xtick.labelsize": 7.8, "ytick.labelsize": 7.8, "legend.fontsize": 7.8})
    fig = plt.figure(figsize=figsize_mm(104.0, 180.0))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.15, 1.05], wspace=0.34)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    # Panel a: MODIS MCD64A1 wildfire disturbance controls (Global, Australia, Savanna)
    specs_f = [
        ("Baseline_Unfiltered", "Global_NatDry", "5Cov", "Global: Baseline", PALETTE["charcoal"]),
        ("Control1_EventFireExcl", "Global_NatDry", "5Cov", "Global: Event fire excl.", PALETTE["slate_blue"]),
        ("Control2_FireFreePix_le5pct", "Global_NatDry", "5Cov", "Global: Fire-free (≤5%)", PALETTE["teal"]),
        ("Control3_8Cov_PlusBurnFrac", "Global_NatDry", "8Cov_Fire", "Global: 8-Cov (+Fire)", PALETTE["sage"]),
        ("Baseline_Unfiltered", "Australia", "5Cov", "Australia: Baseline", PALETTE["charcoal"]),
        ("Control1_EventFireExcl", "Australia", "5Cov", "Australia: Event fire excl.", PALETTE["terracotta"]),
        ("Control2_FireFreePix_le5pct", "Australia", "5Cov", "Australia: Fire-free (≤5%)", PALETTE["burgundy"]),
        ("Control3_8Cov_PlusBurnFrac", "Australia", "8Cov_Fire", "Australia: 8-Cov (+Fire)", PALETTE["ochre"]),
        ("Control2_FireFreePix_le5pct", "Savanna", "5Cov", "Savanna: Fire-free (≤5%)", PALETTE["teal"]),
    ]
    yf = np.arange(len(specs_f))[::-1]
    ax_a.axvline(0.0, color="#7C8086", lw=0.75, ls="--", zorder=1)
    for yi, (ctrl, dom, cov, lbl, col) in zip(yf, specs_f):
        r = fire[(fire["control"] == ctrl) & (fire["domain"] == dom) & (fire["covariates"] == cov)].iloc[0]
        coef, se, pv = float(r["b_p90"]), float(r["se_p90"]), float(r["p_p90"])
        ci = 1.96 * se
        ax_a.plot([coef - ci, coef + ci], [yi, yi], color=col, lw=1.6, zorder=3)
        ax_a.scatter([coef], [yi], s=36, color=col, edgecolor="white", lw=0.6, zorder=4)
        stars = "***" if pv < 1e-3 else ("**" if pv < 1e-2 else ("*" if pv < 0.05 else ""))
        ax_a.text(coef + ci + 0.015, yi, f"{coef:+.3f}{stars}", va="center", ha="left", fontsize=5.6, color=col, fontweight="bold")

    ax_a.axhline(4.5, color="#C5C8CE", lw=0.6, ls=":")
    ax_a.set_yticks(yf)
    ax_a.set_yticklabels([x[3] for x in specs_f], fontsize=5.9)
    ax_a.set_xlim(-0.04, 0.88)
    ax_a.set_xlabel(r"$b_{\mathrm{P90}}$ (GS mo / mo, 95% CI)")
    style_axes(ax_a, grid_axis="x")
    ax_a.set_title("MODIS MCD64A1 wildfire controls", pad=5)
    add_panel_label(ax_a, "a", x=-0.34, y=1.06)

    # Panel b: Multi-product soil moisture Spearman rho vs GLEAM v4.3a across key strata
    strata = [
        ("Domain", "All_NatDry_n36113", "All Drylands"),
        ("Aridity_Zone", "Arid", "Arid"),
        ("PFT", "Savanna", "Savanna"),
        ("PFT", "Shrubland", "Shrubland"),
        ("Continent", "Sahel & North Africa", "Sahel & N. Afr."),
        ("Continent", "Australia", "Australia"),
    ]
    xb = np.arange(len(strata))
    w = 0.20

    def _get_rho(df_src: pd.DataFrame, stype: str, sval: str, pair: str | None) -> float:
        m = (df_src["stratum_type"] == stype) & (df_src["stratum"] == sval)
        if pair is not None:
            m &= (df_src["pair"] == pair)
        sub = df_src[m]
        return float(sub.iloc[0]["spearman_rho"]) if len(sub) > 0 else np.nan

    v_gld_rm = [_get_rho(corr, st, sv, "GLDAS21_RootMoist_vs_GLEAM") for st, sv, _ in strata]
    v_gld_1m = [_get_rho(corr, st, sv, "GLDAS21_SM0_100cm_vs_GLEAM") for st, sv, _ in strata]
    v_smap = [_get_rho(corr, st, sv, "SMAP_L4_1524_vs_GLEAM_1524") for st, sv, _ in strata]
    v_era5 = [_get_rho(era5, st, sv, None) for st, sv, _ in strata]

    ax_b.axhline(0.0, color="#7C8086", lw=0.75, ls="--", zorder=1)
    ax_b.bar(xb - 1.5 * w, v_gld_rm, width=w, color=PALETTE["teal"], edgecolor="white", lw=0.4, label="GLDAS RootMoist")
    ax_b.bar(xb - 0.5 * w, v_gld_1m, width=w, color=PALETTE["slate_blue"], edgecolor="white", lw=0.4, label="GLDAS 0–100 cm")
    ax_b.bar(xb + 0.5 * w, v_smap, width=w, color=PALETTE["ochre"], edgecolor="white", lw=0.4, label="SMAP L4 (15–24)")
    ax_b.bar(xb + 1.5 * w, v_era5, width=w, color=PALETTE["terracotta"], edgecolor="white", lw=0.4, label="ERA5-Land 0–100 cm")

    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([x[2] for x in strata], fontsize=5.8, rotation=22, ha="right")
    ax_b.set_ylim(-0.22, 0.74)
    ax_b.set_ylabel(r"Spatial Spearman $\rho$ vs. GLEAM $\tau_{\mathrm{root}}$")
    ax_b.legend(loc="upper right", frameon=False, fontsize=5.5, ncol=2, columnspacing=0.6)
    style_axes(ax_b, grid_axis="y")
    ax_b.set_title("Multi-product root-zone SM comparison", pad=5)
    add_panel_label(ax_b, "b", x=-0.18, y=1.06)

    save_si_fig(fig, "SFig21_fire_control_and_multiproduct_sm")


def plot_sfig22() -> None:
    df = pd.read_csv(AUDIT_P1 / "p1_cmip6_depth_and_family_audit.csv")

    plt.rcParams.update({"font.size": 8.4, "axes.labelsize": 8.8, "axes.titlesize": 9.2, "xtick.labelsize": 7.8, "ytick.labelsize": 7.8, "legend.fontsize": 7.8})
    fig = plt.figure(figsize=figsize_mm(104.0, 180.0))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.15, 1.0], wspace=0.34)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    # Panel a: 8-model CMIP6 mrsol (0-100 cm) vs mrso (total-column) vs mrsos (0-10 cm) T_resid bias
    dm = df[(df["audit_section"] == "P1_3_Depth_Model") & (df["has_mrsol"] == True)].copy()
    dm = dm.sort_values("t_resid_bias_mrsol_1m_pct", ascending=True).reset_index(drop=True)
    mme_d = df[(df["audit_section"] == "P1_3_Depth_MME") & (df["group"] == "MME_mrsol_8Models_Unweighted")].iloc[0]

    labels = list(dm["group"]) + ["MME Median (n=8)"]
    y_a = np.arange(len(labels), dtype=float)
    y_a[-1] += 0.35

    b_mrso = list(dm["t_resid_bias_mrso_pct"]) + [float(mme_d["t_resid_bias_mrso_pct"])]
    b_mrsol = list(dm["t_resid_bias_mrsol_1m_pct"]) + [float(mme_d["t_resid_bias_mrsol_1m_pct"])]
    b_mrsos = list(dm["t_resid_bias_mrsos_10cm_pct"]) + [float(mme_d["t_resid_bias_mrsos_10cm_pct"])]

    h = 0.26
    ax_a.axvline(0.0, color="#7C8086", lw=0.75, ls="--", zorder=1)
    ax_a.axhline(len(dm) - 0.32, color="#9EA3AA", lw=0.7, ls=":", zorder=2)
    ax_a.barh(y_a - h, b_mrso, height=h, color=PALETTE["slate_blue"], alpha=0.88, edgecolor="white", lw=0.4, label=r"$\mathit{mrso}$ ($-63.4\%$)")
    ax_a.barh(y_a, b_mrsol, height=h, color=PALETTE["terracotta"], alpha=0.92, edgecolor="white", lw=0.4, label=r"0–1 m $\mathit{mrsol}$ ($-20.9\%$)")
    ax_a.barh(y_a + h, b_mrsos, height=h, color=PALETTE["ochre"], alpha=0.88, edgecolor="white", lw=0.4, label=r"0–10 cm $\mathit{mrsos}$ ($-16.6\%$)")

    ax_a.set_yticks(y_a)
    ax_a.set_yticklabels(labels, fontsize=6.0)
    ax_a.get_yticklabels()[-1].set_fontweight("bold")
    ax_a.set_xlim(-104, 54)
    ax_a.set_xlabel(r"$T_{\mathrm{resid}}$ bias vs. OBS (%)")
    ax_a.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="none", framealpha=0.92, fontsize=6.2)
    style_axes(ax_a, grid_axis="x")
    ax_a.set_title(r"Physical 0–100 cm $\mathit{mrsol}$ depth control", pad=5)
    add_panel_label(ax_a, "a", x=-0.30, y=1.06)

    # Panel b: 8-family non-independence weighting on dedup OC 30-yr GPP deficit
    fam = df[df["audit_section"] == "P1_4_Family_Weighting"].copy()
    scens = [
        ("ssp245", "2041-2070", "SSP2-4.5\nMid"),
        ("ssp245", "2071-2100", "SSP2-4.5\nLate"),
        ("ssp585", "2041-2070", "SSP5-8.5\nMid"),
        ("ssp585", "2071-2100", "SSP5-8.5\nLate"),
    ]
    xb = np.arange(len(scens))
    w = 0.25

    for idx_g, (grp, lbl, col) in enumerate([
        ("All_Unweighted", "Unweighted (5 / 10 ESMs)", PALETTE["slate_blue"]),
        ("Family_Equal_Weighted", "Family-weighted (4 / 8 fam.)", PALETTE["teal"]),
        ("Single_Rep_Independent", "Single-rep (4 / 8 fam.)", PALETTE["terracotta"]),
    ]):
        vals = [
            float(fam[(fam["group"] == grp) & (fam["scenario"] == sc) & (fam["period"] == per)]["c_tot_dedup_obs_constrained_PgC_wmed"].iloc[0])
            for sc, per, _ in scens
        ]
        offs = (idx_g - 1) * w
        bars = ax_b.bar(xb + offs, vals, width=w, color=col, alpha=0.90, edgecolor="white", lw=0.45, label=lbl)
        y_pad = 1.9 if idx_g == 1 else 0.5
        for bx, bv in zip(xb + offs, vals):
            ax_b.text(bx, bv + y_pad, f"{bv:.1f}", ha="center", va="bottom", fontsize=6.2, color=col, fontweight="bold")

    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([x[2] for x in scens], fontsize=6.0)
    ax_b.set_ylim(0, 46.5)
    ax_b.set_ylabel(r"OC deduplicated 30-yr GPP deficit (Pg C)")
    ax_b.legend(loc="upper left", frameon=False, fontsize=5.7)
    style_axes(ax_b, grid_axis="y")
    ax_b.set_title("Model-family non-independence", pad=5)
    add_panel_label(ax_b, "b", x=-0.18, y=1.06)

    save_si_fig(fig, "SFig22_cmip6_mrsol_depth_and_family_audit")


def main() -> int:
    apply_nc_style()
    plot_sfig20()
    plot_sfig21()
    plot_sfig22()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
