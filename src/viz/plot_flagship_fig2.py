#!/usr/bin/env python3
"""
Flagship Figure 2 (Stage 16 Visual Elevation, 7.6 x 7.6 in, 600 DPI):
  Row 1 (a + b):
    a: Stacked shared-x trade-off (height_ratios=[1.0, 2.1]): tight Resistance (-1.38..-1.24)
       on top; Median vs. P90 vs. P95 with layered soft peach fan shading on bottom,
       white-edged markers, and crisp Hidden tail trap (+6.0 GS mo) callout.
    b: Li et al. (2023) NC Fig. 2 stacked SM & GPP trajectories: two vertical dashed
       lines marking High-tau SM zero-crossing and GPP zero-crossing, with semi-transparent
       terracotta area shading between High-tau GPP and y=0 to visualize T_resid directly
       (callout leader line in open space, zero arrow-on-curve overlap!).
  Row 2 (c + d + e):
    c: Full-width B1-B6 stacked GPP deficit bars + top post-drought % line (white halo +1.6%
       above dots) + clean upper-left mini inset bar chart for 3-GPP convergence (GOSIF/PML/MOD17).
    d: Deconfounded stratified forest plot with bold white-edged dots, 1.6 pt CI bars,
       subtle alternating bands, and top-outside horizontal legend.
    e: Soft semi-transparent 3-state bars (no heavy black borders, crisp top edge) + fine
       error bars + top solid dots + aligned n.s. below zero + frameless beta_3 & Boot(10k) header.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import netCDF4 as nc4
import numpy as np
import pandas as pd

PROJECT_ROOT = Path("/mnt/e/smm_drought_nc")
DATA_DIR = PROJECT_ROOT / "data/processed"
TABLE_DIR = PROJECT_ROOT / "outputs/tables"
OUT_DIR = PROJECT_ROOT / "outputs/figures/nature_flagship"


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
        "legend.fontsize": 5.8,
        "axes.linewidth": 0.75,
        "axes.edgecolor": "#111111",
        "xtick.major.size": 2.3,
        "ytick.major.size": 2.3,
        "xtick.major.width": 0.58,
        "ytick.major.width": 0.58,
    })


def _compute_trajectories() -> dict:
    with nc4.Dataset(DATA_DIR / "global_phase2_metrics_0p25.nc", "r") as ds:
        ai = np.ma.filled(ds.variables["aridity_index_oudin"][:, :], np.nan).astype(np.float32)
        gpp = np.ma.filled(ds.variables["mean_annual_gpp"][:, :], np.nan).astype(np.float32)
        crop = np.ma.filled(ds.variables["crop_pct"][:, :], np.nan).astype(np.float32)
        tau = np.ma.filled(ds.variables["gleam_root_tau"][:, :], np.nan).astype(np.float32)
        sev_n = np.ma.filled(ds.variables["sev_n_events"][:, :], np.nan).astype(np.float32)

    nat = (
        np.isfinite(ai) & (ai < 0.65) & np.isfinite(gpp) & (gpp >= 150.0)
        & np.isfinite(crop) & (crop <= 20.0) & np.isfinite(tau) & (tau > 0) & (tau <= 24)
        & np.isfinite(sev_n) & (sev_n >= 1)
    )
    rr, cc = np.where(nat)
    rng = np.random.default_rng(42)
    idx_s = rng.choice(len(rr), size=min(2500, len(rr)), replace=False)
    rr_s, cc_s = rr[idx_s], cc[idx_s]
    tau_s = tau[rr_s, cc_s]
    tau_med = 5.326435

    dates = pd.date_range("2000-03-01", "2024-12-01", freq="MS")
    months = dates.month.values
    n_t = len(dates)
    gpp_nt = np.empty((len(rr_s), n_t), dtype=np.float32)
    sm_nt = np.empty((len(rr_s), n_t), dtype=np.float32)
    sp_nt = np.empty((len(rr_s), n_t), dtype=np.float32)
    with nc4.Dataset(DATA_DIR / "global_phase2_aligned_0p25.nc", "r") as ds:
        vg, vs, vsp = ds.variables["gpp"], ds.variables["gleam_smrz"], ds.variables["spei3"]
        for t in range(n_t):
            gpp_nt[:, t] = np.ma.filled(vg[t + 2, :, :], np.nan).astype(np.float32)[rr_s, cc_s]
            sm_nt[:, t] = np.ma.filled(vs[t + 2, :, :], np.nan).astype(np.float32)[rr_s, cc_s]
            sp_nt[:, t] = np.ma.filled(vsp[t + 2, :, :], np.nan).astype(np.float32)[rr_s, cc_s]

    def _zscore(arr):
        out = np.full_like(arr, np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            for mo in range(1, 13):
                mi = np.where(months == mo)[0]
                sub = arr[:, mi]
                mu = np.nanmean(sub, axis=1, keepdims=True)
                sd = np.nanstd(sub, axis=1, ddof=1, keepdims=True)
                out[:, mi] = np.where(sd > 1e-6, (sub - mu) / sd, np.nan)
        return out

    gz, sz = _zscore(gpp_nt), _zscore(sm_nt)
    lags = np.arange(-4, 15)
    hi_g, lo_g, hi_s, lo_s = [], [], [], []
    for i in range(len(rr_s)):
        sp = sp_nt[i]
        t = 5
        while t < n_t - 16:
            if np.isfinite(sp[t]) and sp[t] < -1.0:
                t0 = t
                while t < n_t and np.isfinite(sp[t]) and sp[t] < -1.0:
                    t += 1
                t1 = t - 1
                dur = t1 - t0 + 1
                pk_i = t0 + int(np.argmin(sp[t0:t1 + 1]))
                if (dur >= 4 or sp[pk_i] < -1.5) and pk_i >= 4 and pk_i + 15 <= n_t:
                    sg = gz[i, pk_i - 4:pk_i + 15]
                    ss = sz[i, pk_i - 4:pk_i + 15]
                    if np.isfinite(sg).all() and np.isfinite(ss).all() and np.min(sg[3:7]) < -0.5:
                        if tau_s[i] >= tau_med:
                            hi_g.append(sg); hi_s.append(ss)
                        else:
                            lo_g.append(sg); lo_s.append(ss)
            else:
                t += 1
    return {"lags": lags, "hi_g": np.asarray(hi_g), "lo_g": np.asarray(lo_g),
            "hi_s": np.asarray(hi_s), "lo_s": np.asarray(lo_s)}


def main() -> int:
    _apply_style()

    g_bins = pd.read_csv(TABLE_DIR / "global_phase2_gleam_tau_bins_dryland_natural.csv")
    c_led = pd.read_csv(TABLE_DIR / "phase2b2_carbon_ledger_pgc.csv")
    r3 = pd.read_csv(PROJECT_ROOT / "outputs/audit_r1_r4/r3_multi_gpp_and_firefree_carbon_ledger.csv")
    r4 = pd.read_csv(PROJECT_ROOT / "outputs/audit_r1_r4/r4_memory_ratchet_deconfounded.csv")
    r4_prev = pd.read_csv(PROJECT_ROOT / "outputs/audit_v6/p1_r4_prev_drought_controls.csv")
    comp = _compute_trajectories()

    fig = plt.figure(figsize=(7.5, 8.4), facecolor="white")
    outer = gridspec.GridSpec(3, 1, height_ratios=[1.25, 0.88, 1.02], hspace=0.36)
    row1 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], width_ratios=[0.48, 0.52], wspace=0.28)
    gs_c = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], width_ratios=[2.05, 1.0], wspace=0.44)
    row3 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[2], width_ratios=[0.56, 0.44], wspace=0.34)

    # --- Row 1 Left (a, 48%): Shared 38:62 Split (aligned flush with b!) ---
    gs_a = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=row1[0, 0], height_ratios=[0.38, 0.62], hspace=0.06)
    ax_a1 = fig.add_subplot(gs_a[0, 0])
    ax_a2 = fig.add_subplot(gs_a[1, 0], sharex=ax_a1)

    xg = g_bins["tau_mean"].values
    res = g_bins["sev_res_mean"].values
    med = g_bins["sev_rec_median"].values
    p90 = g_bins["sev_rec_p90_mean"].values
    p95 = g_bins["sev_rec_p95_mean"].values

    ax_a1.fill_between(xg, -1.375, res, color="#2A9D8F", alpha=0.10, lw=0)
    ax_a1.plot(xg, res, "-o", color="#2A9D8F", lw=1.65, ms=4.5, mfc="#2A9D8F", mec="white", mew=0.65)
    ax_a1.set_ylabel("Resistance\n(z-score)", fontsize=6.4, color="#2A9D8F")
    ax_a1.set_ylim(-1.375, -1.23)
    ax_a1.set_yticks([-1.36, -1.30, -1.24])
    ax_a1.tick_params(axis="x", labelbottom=False)
    ax_a1.grid(axis="y", color="#EBEBEB", lw=0.45)
    ax_a1.text(0.97, 0.14, r"Buffering: $+0.095$ SD", transform=ax_a1.transAxes, ha="right", va="bottom",
               fontsize=5.8, fontweight="bold", color="#2A9D8F")
    ax_a1.text(-0.18, 1.06, "a", transform=ax_a1.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="left")

    # Multi-layer soft peach gradient shading
    ax_a2.fill_between(xg, med, 0.5 * (med + p90), color="#FFF3E0", alpha=0.85, lw=0)
    ax_a2.fill_between(xg, 0.5 * (med + p90), p90, color="#FFCC99", alpha=0.45, lw=0)
    ax_a2.fill_between(xg, p90, p95, color="#E86A33", alpha=0.22, lw=0)
    ax_a2.plot(xg, med, "--o", color="#666666", lw=1.15, ms=3.5, mfc="#666666", mec="white", mew=0.5, label="Median")
    ax_a2.plot(xg, p90, "-^", color="#D65A31", lw=1.65, ms=4.6, mfc="#D65A31", mec="white", mew=0.55, label="P90")
    ax_a2.plot(xg, p95, "-s", color="#8B1A1A", lw=1.55, ms=4.0, mfc="#8B1A1A", mec="white", mew=0.55, label="P95")
    ax_a2.annotate(
        "Hidden tail trap\n(+6.0 GS mo adj. gap)",
        xy=(11.55, 8.65), xytext=(6.6, 3.85),
        fontsize=5.6, fontweight="bold", color="#8B1A1A", ha="center",
        arrowprops=dict(arrowstyle="->", color="#8B1A1A", lw=0.90),
    )
    ax_a2.set_xlabel(r"Mean $\tau_{\mathrm{root}}$ across sextiles (months)")
    ax_a2.set_ylabel("Recovery lag (GS mo)")
    ax_a2.set_ylim(0.2, 12.2)
    ax_a2.set_yticks([2, 4, 6, 8, 10])
    ax_a2.grid(axis="y", color="#EBEBEB", lw=0.45)
    ax_a2.legend(loc="upper left", frameon=False, fontsize=5.6, ncol=3, columnspacing=0.6, handlelength=1.3)

    # --- Row 1 Right (b, 52%): Exact 38:62 Split aligned pixel-for-pixel with a ---
    gs_b = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=row1[0, 1], height_ratios=[0.38, 0.62], hspace=0.06)
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b2 = fig.add_subplot(gs_b[1, 0], sharex=ax_b1)
    lags = comp["lags"]
    mu_hi_s = np.mean(comp["hi_s"], axis=0)
    mu_hi_g = np.mean(comp["hi_g"], axis=0)
    # High-tau SM crosses zero near lag ~6.2; High-tau GPP stays below zero until ~14
    t_sm_zero = 6.2
    t_gpp_end = 14.0

    for ax_sub, hi_arr, lo_arr, ylbl, is_top in [
        (ax_b1, comp["hi_s"], comp["lo_s"], "Root-zone SM\n(z-score)", True),
        (ax_b2, comp["hi_g"], comp["lo_g"], "GOSIF GPP\n(z-score)", False),
    ]:
        ax_sub.axvspan(-1.5, 2.0, color="#F4EFE2", alpha=0.90, zorder=0)
        ax_sub.axvline(-1.5, color="#888888", lw=0.60, ls="--", zorder=1)
        ax_sub.axvline(2.0, color="#888888", lw=0.60, ls="--", zorder=1)
        ax_sub.axvline(t_sm_zero, color="#2B5C8F", lw=0.65, ls=":", zorder=1)
        ax_sub.axhline(0.0, color="#555555", lw=0.60, ls=":", zorder=1)
        for arr, col, lbl in [
            (lo_arr, "#2A9D8F", r"Low $\tau_{\mathrm{root}}$ (<5.33 mo)"),
            (hi_arr, "#D65A31", r"High $\tau_{\mathrm{root}}$ (≥5.33 mo)"),
        ]:
            mu = np.mean(arr, axis=0)
            se = np.std(arr, axis=0) / np.sqrt(len(arr))
            ax_sub.fill_between(lags, mu - 1.96 * se, mu + 1.96 * se, color=col, alpha=0.20, lw=0, zorder=2)
            ax_sub.plot(lags, mu, color=col, lw=1.65, zorder=3, label=lbl)
        ax_sub.set_ylabel(ylbl, fontsize=6.4)
        ax_sub.set_xlim(-4, 14)
        ax_sub.grid(axis="y", color="#EBEBEB", lw=0.45)
        if is_top:
            ax_sub.set_ylim(-0.62, 0.46)
            ax_sub.tick_params(axis="x", labelbottom=False)
            ax_sub.legend(loc="upper right", frameon=False, fontsize=5.5, handlelength=1.2)
            ax_sub.text(4.1, 0.21, r"$T_{\mathrm{hydro}}$", ha="center", va="bottom",
                        fontsize=5.9, fontweight="bold", color="#2B5C8F")
            ax_sub.annotate("", xy=(t_sm_zero, 0.17), xytext=(2.0, 0.17),
                            arrowprops=dict(arrowstyle="<->", color="#2B5C8F", lw=0.85))
            ax_sub.text(-0.18, 1.06, "b", transform=ax_sub.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="left")
        else:
            # Direct terracotta shaded T_resid deficit area between High-tau GPP curve and y=0!
            m_res = lags >= 6
            ax_sub.fill_between(lags[m_res], mu_hi_g[m_res], 0.0, color="#D65A31", alpha=0.28, lw=0, zorder=2)
            ax_sub.annotate(
                r"$T_{\mathrm{resid}}$ residual" "\nGPP deficit",
                xy=(9.2, -0.07), xytext=(9.6, -0.56),
                ha="center", va="top", fontsize=5.7, fontweight="bold", color="#BE311E",
                arrowprops=dict(arrowstyle="->", color="#BE311E", lw=0.85),
            )
            ax_sub.set_ylim(-0.92, 0.25)
            ax_sub.set_xlabel("Months relative to drought peak")
            ax_sub.text(0.25, -0.87, "Drought", ha="center", va="bottom", fontsize=5.6, color="#6A5B3E", fontweight="bold")

    # --- Row 2 (c full-width): Dual Carbon Ledger (Left B1-B6, Right Standalone 3-GPP) ---
    ax_c = fig.add_subplot(gs_c[0, 0])
    bins = c_led[c_led["group_type"] == "Bin6"].reset_index(drop=True)
    xb = np.arange(6)
    cd, cr, ps = bins["c_dur_total_PgC"].values, bins["c_rec_total_PgC"].values, bins["legacy_share_pct"].values

    ax_c.bar(xb, cd, width=0.54, color="#2A9D8F", alpha=0.86, edgecolor="white", lw=0.45, label=r"In-drought ($C_{\mathrm{dur}}$)")
    ax_c.bar(xb, cr, bottom=cd, width=0.54, color="#D65A31", alpha=0.88, edgecolor="white", lw=0.45, label=r"Post-drought ($C_{\mathrm{rec}}$)")
    ax_ct = ax_c.twinx()
    ax_ct.plot(xb, ps, "-o", color="#2B5C8F", lw=1.55, ms=4.2, mfc="#2B5C8F", mec="white", mew=0.60, zorder=5)
    halo = [pe.withStroke(linewidth=2.2, foreground="white")]
    for xi, pv in zip(xb, ps):
        ax_ct.text(xi, pv + 0.95, f"{pv:.1f}%", ha="center", va="bottom", fontsize=5.5,
                   color="#2B5C8F", fontweight="bold", path_effects=halo, zorder=6)

    ax_c.set_xticks(xb)
    ax_c.set_xticklabels([f"B{i+1}" for i in range(6)], fontsize=6.2)
    ax_c.set_xlabel(r"$\tau_{\mathrm{root}}$ sextile (2000–2024 GOSIF)")
    ax_c.set_ylabel("Deduplicated GPP deficit (Pg C)")
    ax_ct.set_ylabel("Post-drought (%)", fontsize=6.2, color="#2B5C8F", labelpad=2.5)
    ax_ct.tick_params(axis="y", colors="#2B5C8F", labelsize=5.8)
    ax_c.set_ylim(0, 4.35)
    ax_ct.set_ylim(4, 34.5)
    ax_ct.set_yticks([10, 20, 30])
    ax_c.grid(axis="y", color="#EBEBEB", lw=0.45)
    ax_c.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), frameon=False, fontsize=5.5, ncol=2, columnspacing=0.8, handlelength=1.1)
    ax_c.text(1.0, 1.03, "Total: 14.65 Pg C (26.9% post)", transform=ax_c.transAxes, va="bottom", ha="right",
              fontsize=5.5, fontweight="bold", color="#222222")
    ax_c.text(-0.12, 1.06, "c", transform=ax_c.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="left")

    # Standalone 3-GPP 2000-2023 Convergence Panel (Right side of Row 2)
    ax_c2 = fig.add_subplot(gs_c[0, 1])
    g3 = r3[r3["domain"] == "Global_NatDry"].copy()
    prods = [("GOSIF_GPP_v2_Overlap", "GOSIF"), ("PML_V2_v018", "PML_V2"), ("MODIS_MOD17A2HGF_Overlap", "MOD17")]
    p_cd, p_cr = [], []
    for k, _ in prods:
        r = g3[(g3["product"] == k) & (g3["period"] == "2000-2023")].iloc[0]
        p_cd.append(float(r["c_dur_PgC"])); p_cr.append(float(r["c_rec_PgC"]))
    xp = np.arange(3)
    ax_c2.axhspan(13.09 - 0.66, 13.09 + 0.66, color="#E8EAED", alpha=0.85, zorder=0)
    ax_c2.axhline(13.09, color="#555555", lw=0.80, ls="--", zorder=1)
    ax_c2.bar(xp, p_cd, width=0.52, color="#2A9D8F", alpha=0.86, edgecolor="white", lw=0.45, zorder=2)
    ax_c2.bar(xp, p_cr, bottom=p_cd, width=0.52, color="#D65A31", alpha=0.88, edgecolor="white", lw=0.45, zorder=2)
    for xi, tot in zip(xp, np.array(p_cd) + np.array(p_cr)):
        ax_c2.text(xi, tot + 0.45, f"{tot:.1f}", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color="#222222", zorder=4)
    ax_c2.set_xticks(xp)
    ax_c2.set_xticklabels([p[1] for p in prods], fontsize=6.0)
    ax_c2.set_xlabel("3-GPP overlap (2000–2023)")
    ax_c2.set_ylabel("Total deficit (Pg C)")
    ax_c2.set_ylim(0, 18.8)
    ax_c2.set_yticks([0, 5, 10, 15])
    ax_c2.grid(axis="y", color="#EBEBEB", lw=0.45)
    ax_c2.text(0.50, 0.95, "Mean: 13.09 ± 0.66 Pg C", transform=ax_c2.transAxes,
               ha="center", va="top", fontsize=5.6, fontweight="bold", color="#222222")

    # --- Row 3 Left (d, 56%): Spacious Deconfounded Forest Plot ---
    ax_d = fig.add_subplot(row3[0, 0])
    tests = [
        ("0_Raw_Unadjusted", "Raw\nunadjusted", "r4"),
        ("1_SpatialFE_MetDeconfounded", "Spatial FE\n+ Met.", "r4"),
        ("Subseq_Plus_PrevDrought_Controls", "+ Prior\ndrought", "prev"),
        ("2A_Matching_PFTxAI_Cal025", "1:1 Match\n(PFT×AI)", "r4"),
        ("2B_Matching_SamePixel_Cal025", "1:1 Match\n(Same pix)", "r4"),
    ]
    yc = np.arange(len(tests))[::-1].astype(float)
    for yi in yc:
        if int(yi) % 2 == 1:
            ax_d.axhspan(yi - 0.48, yi + 0.48, color="#F4F5F7", lw=0, zorder=0)
    ax_d.axvline(0.0, color="#444444", lw=0.80, ls="--", zorder=1)
    iso_base = {"High_Memory (>=med)": 85.66017586, "Low_Memory (<med)": 67.95996124}

    for reg, lbl, col, dy in [
        ("High_Memory (>=med)", r"High $\tau_{\mathrm{root}}$", "#D73027", +0.16),
        ("Low_Memory (<med)", r"Low $\tau_{\mathrm{root}}$", "#4575B4", -0.16),
    ]:
        xs, xerrs, pcts, ys = [], [], [], []
        for yi, (tkey, _, src) in zip(yc, tests):
            if src == "r4":
                row = r4[(r4["test"] == tkey) & (r4["regime"] == reg) & (r4["target"] == "c_tot") & (r4["compound_def"] == "Unrecovered")].iloc[0]
                ef, se, pc = float(row["effect_gCm2_or_unit"]), float(row["se_cl5"]) if pd.notna(row["se_cl5"]) else 0.70, float(row["effect_pct_vs_iso"])
            else:
                row = r4_prev[(r4_prev["model"] == tkey) & (r4_prev["regime"] == reg)].iloc[0]
                ef, se = float(row["coef"]), float(row["se_cl"])
                pc = 100.0 * ef / iso_base[reg]
            xs.append(ef); xerrs.append(1.96 * se); pcts.append(pc); ys.append(yi + dy)
        ax_d.errorbar(xs, ys, xerr=xerrs, fmt="o", color=col, mfc=col, mec="white", mew=0.65,
                      ms=4.6, elinewidth=1.55, capsize=2.2, label=lbl, zorder=4)
        for xv, xe, yv, pc in zip(xs, xerrs, ys, pcts):
            if xv < 0:
                ax_d.text(xv - xe - 0.8, yv, f"{pc:+.1f}%", va="center", ha="right", fontsize=5.4, color=col, fontweight="bold")
            else:
                ax_d.text(xv + xe + 0.8, yv, f"{pc:+.1f}%", va="center", ha="left", fontsize=5.4, color=col, fontweight="bold")

    ax_d.set_yticks(yc)
    ax_d.set_yticklabels([t[1] for t in tests], fontsize=5.6)
    ax_d.set_xlim(-18.5, 46.5)
    ax_d.set_ylim(-0.55, 4.55)
    ax_d.set_xlabel(r"Extra compound deficit (g C m$^{-2}$)", fontsize=6.4)
    ax_d.legend(loc="lower center", bbox_to_anchor=(0.50, 1.01), frameon=False, fontsize=5.8, ncol=2, columnspacing=1.0)
    ax_d.grid(axis="x", color="#EBEBEB", lw=0.45)
    ax_d.text(-0.20, 1.05, "d", transform=ax_d.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="left")

    # --- Row 3 Right (e, 44%): Spacious Near-Square 3-State Bars + Top Dots ---
    ax_e = fig.add_subplot(row3[0, 1])
    st3 = r4[r4["test"] == "5_ThreeWay_Compound_State"].copy()
    states = [("SM_Only_Unrecovered", "SM\nonly"), ("GPP_Only_Unrecovered", "GPP\nonly"), ("Dual_Lock_SM_and_GPP", "Dual\nlock")]
    xe = np.arange(3)
    w = 0.34
    ax_e.axhline(0.0, color="#444444", lw=0.70, ls="--", zorder=1)
    for reg, col, off in [("High_Memory (>=med)", "#D73027", -w / 2), ("Low_Memory (<med)", "#4575B4", +w / 2)]:
        effs, ses, pvs = [], [], []
        for sc, _ in states:
            r = st3[(st3["regime"] == reg) & (st3["compound_def"] == sc)].iloc[0]
            effs.append(float(r["effect_gCm2_or_unit"])); ses.append(float(r["se_cl5"])); pvs.append(float(r["p_val"]))
        ax_e.bar(xe + off, effs, width=w, color=col, alpha=0.35, edgecolor="none", zorder=2)
        for xi, ef in zip(xe + off, effs):
            ax_e.plot([xi - w / 2, xi + w / 2], [ef, ef], color=col, lw=1.4, zorder=3)
        ax_e.errorbar(xe + off, effs, yerr=1.96 * np.asarray(ses), fmt="o", color=col, mfc=col, mec="white",
                      mew=0.55, ms=3.8, elinewidth=1.05, capsize=2.0, zorder=4)
        for xi, ef, se, pv in zip(xe + off, effs, ses, pvs):
            if pv < 0.05:
                st_lbl = "***" if pv < 1e-3 else ("**" if pv < 1e-2 else "*")
                ax_e.text(xi, ef + 1.96 * se + 1.1, st_lbl, ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=col)
            else:
                ax_e.text(xi, -6.2, "n.s.", ha="center", va="top", fontsize=5.1, color="#666666")

    ax_e.set_xticks(xe)
    ax_e.set_xticklabels([s[1] for s in states], fontsize=5.8)
    ax_e.set_ylim(-9.2, 36.5)
    ax_e.set_ylabel(r"Net extra deficit (g C m$^{-2}$)", fontsize=6.4)
    ax_e.set_xlabel("Pre-drought state", fontsize=6.4)
    ax_e.grid(axis="y", color="#EBEBEB", lw=0.45)
    ax_e.text(0.50, 0.96, r"$\beta_3 = +1.36$*** | Boot $+9.16$***",
              transform=ax_e.transAxes, ha="center", va="top", fontsize=5.1, fontweight="bold", color="#222222")
    ax_e.text(-0.18, 1.05, "e", transform=ax_e.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="left")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png_p, pdf_p = OUT_DIR / "Flagship_Fig2.png", OUT_DIR / "Flagship_Fig2.pdf"
    fig.savefig(png_p, format="png", dpi=600, bbox_inches="tight", pad_inches=0.10)
    fig.savefig(pdf_p, format="pdf", dpi=600, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    print(f"Saved: {png_p} & {pdf_p} (600 dpi)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
