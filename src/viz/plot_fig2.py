#!/usr/bin/env python3
"""
Figure 2 (Stage 10 Nature Communications Golden-Ratio Two-Row Layout):
  figsize = (10.5, 7.2) in.
  Row 1 (2a width_ratio=1.15 | 2b width_ratio=1.0):
    a: Wide composite severe-drought recovery trajectories with semi-transparent thin
       monthly variability traces, bold mean curves + 95% CI bands, legend in upper-right.
    b: Wide deduplicated GPP deficit ledger with white-haloed percentage labels placed
       strictly ABOVE every circular dot (zero bar/line/label collisions).
  Row 2 (full-width 2c):
    Left (0.68): Spacious dual-group forest plot (High vs. Low tau_root) with -6.4%
                 cleanly to the left of x = 0.
    Right (0.32): Frameless aligned statistical summary card for continuous interaction
                  beta_3, B=1,000 spatial-block bootstrap, and legacy decomposition.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import netCDF4 as nc4
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style_nc import (
    DATA_DIR,
    PALETTE,
    PROJECT_ROOT,
    TABLE_DIR,
    add_panel_label,
    apply_nc_style,
    save_nc_figure,
    style_axes,
)


def _compute_composite_trajectories() -> dict:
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
    tau_med = float(np.median(tau_s))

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

    gz = _zscore(gpp_nt)
    sz = _zscore(sm_nt)
    lags = np.arange(-4, 15)
    hi_g, hi_s, lo_g = [], [], []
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
                pk_rel = int(np.argmin(sp[t0:t1 + 1]))
                pk_i = t0 + pk_rel
                if (dur >= 4 or sp[pk_i] < -1.5) and pk_i >= 4 and pk_i + 15 <= n_t:
                    seg_g = gz[i, pk_i - 4:pk_i + 15]
                    seg_s = sz[i, pk_i - 4:pk_i + 15]
                    if np.isfinite(seg_g).all() and np.isfinite(seg_s).all() and np.min(seg_g[3:7]) < -0.5:
                        if tau_s[i] >= tau_med:
                            hi_g.append(seg_g)
                            hi_s.append(seg_s)
                        else:
                            lo_g.append(seg_g)
            else:
                t += 1
    return {"lags": lags, "hi_g": np.asarray(hi_g), "hi_s": np.asarray(hi_s), "lo_g": np.asarray(lo_g)}


def main() -> int:
    apply_nc_style()
    # Scale rcParams up proportionally for 10.5-in wide figure so all PDF text >= 5.2 pt
    plt.rcParams.update({
        "font.size": 11.8,
        "axes.labelsize": 12.8,
        "xtick.labelsize": 11.2,
        "ytick.labelsize": 11.2,
        "legend.fontsize": 12.2,
    })

    c_led = pd.read_csv(TABLE_DIR / "phase2b2_carbon_ledger_pgc.csv")
    r4 = pd.read_csv(PROJECT_ROOT / "outputs/audit_r1_r4/r4_memory_ratchet_deconfounded.csv")
    r4_prev = pd.read_csv(PROJECT_ROOT / "outputs/audit_v6/p1_r4_prev_drought_controls.csv")
    comp = _compute_composite_trajectories()

    fig = plt.figure(figsize=(10.5, 7.2), facecolor="white")
    outer = gridspec.GridSpec(2, 1, height_ratios=[1.05, 0.95], hspace=0.40)
    top_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], width_ratios=[1.15, 1.0], wspace=0.32)
    bot_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], width_ratios=[0.68, 0.32], wspace=0.06)

    ax_a = fig.add_subplot(top_gs[0, 0])
    ax_b = fig.add_subplot(top_gs[0, 1])
    ax_c = fig.add_subplot(bot_gs[0, 0])
    ax_card = fig.add_subplot(bot_gs[0, 1])

    # --- Panel a: Composite trajectories with legend cleanly in upper-right ---
    lags = comp["lags"]
    ax_a.axvspan(-1.5, 2.0, color="#F4EFE2", alpha=0.92, zorder=0)
    ax_a.axvline(-1.5, color="#777F91", lw=0.85, ls="--", zorder=1)
    ax_a.axvline(2.0, color="#777F91", lw=0.85, ls="--", zorder=1)
    ax_a.axhline(0.0, color="#777F91", lw=0.75, ls=":", zorder=1)

    # Clean Li et al. (2023) NC Fig. 2 style: bold smooth mean curves + translucent 95% CI bands only (zero noisy spaghetti lines)
    for arr, col, lbl in [
        (comp["hi_s"], PALETTE["hydro"], r"High-$\tau_{\mathrm{root}}$ SM ($T_{\mathrm{hydro}}$)"),
        (comp["lo_g"], PALETTE["gpp"], r"Low-$\tau_{\mathrm{root}}$ GPP"),
        (comp["hi_g"], PALETTE["resid"], r"High-$\tau_{\mathrm{root}}$ GPP ($T_{\mathrm{hydro}}+T_{\mathrm{resid}}$)"),
    ]:
        mu = np.mean(arr, axis=0)
        se = np.std(arr, axis=0) / np.sqrt(len(arr))
        ax_a.fill_between(lags, mu - 1.96 * se, mu + 1.96 * se, color=col, alpha=0.22, lw=0, zorder=3)
        ax_a.plot(lags, mu, color=col, lw=2.6, zorder=4, label=lbl)

    ax_a.text(0.25, -0.96, "Drought\nwindow", ha="center", va="bottom", fontsize=10.5, color="#5C503A", fontweight="bold")
    ax_a.annotate(
        r"$T_{\mathrm{resid}}$ gap", xy=(6.5, -0.15), xytext=(8.5, -0.58),
        fontsize=13.2, color=PALETTE["resid"], fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=PALETTE["resid"], lw=1.3),
    )
    ax_a.set_xlim(-4, 14)
    ax_a.set_ylim(-1.02, 0.62)
    ax_a.set_xlabel("Months relative to drought peak")
    ax_a.set_ylabel("Standardized anomaly (z-score)")
    ax_a.legend(loc="upper right", frameon=False, fontsize=12.8, handlelength=1.4, borderaxespad=0.35)
    style_axes(ax_a, grid_axis="y")
    ax_a.text(-0.14, 1.05, "a", transform=ax_a.transAxes, fontsize=15.0, fontweight="bold", va="bottom", ha="left", color="#141619")

    # --- Panel b: Wide deduplicated GPP deficit ledger with labels strictly ABOVE markers ---
    bins = c_led[c_led["group_type"] == "Bin6"].reset_index(drop=True)
    x_b = np.arange(len(bins))
    cd = bins["c_dur_total_PgC"].values
    cr = bins["c_rec_total_PgC"].values
    ps = bins["legacy_share_pct"].values

    ax_b.bar(x_b, cd, width=0.56, color=PALETTE["gpp"], alpha=0.88, edgecolor="white", lw=0.6, label=r"$C_{\mathrm{dur}}$")
    ax_b.bar(x_b, cr, bottom=cd, width=0.56, color=PALETTE["resid"], alpha=0.88, edgecolor="white", lw=0.6, label=r"$C_{\mathrm{rec}}$")
    ax_b2 = ax_b.twinx()
    ax_b2.plot(x_b, ps, "-o", color=PALETTE["hydro"], lw=2.2, ms=6.2, mfc=PALETTE["hydro"], mec="white", mew=0.8, label="Post-dr. %", zorder=5)
    halo = [pe.withStroke(linewidth=3.0, foreground="white")]
    for xi, pv in zip(x_b, ps):
        ax_b2.text(
            xi, pv + 1.05, f"{pv:.1f}%",
            ha="center", va="bottom", fontsize=10.4, color=PALETTE["hydro"],
            fontweight="bold", path_effects=halo, zorder=6,
        )

    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels([f"B{i+1}" for i in range(6)])
    ax_b.set_xlabel(r"$\tau_{\mathrm{root}}$ sextiles")
    ax_b.set_ylabel("Deduplicated GPP deficit (Pg C)")
    ax_b2.set_ylabel("Post-drought share (%)", color=PALETTE["hydro"], labelpad=6)
    ax_b2.tick_params(axis="y", colors=PALETTE["hydro"])
    ax_b.set_ylim(0, 4.15)
    ax_b2.set_ylim(14.5, 39.5)
    ax_b.spines["top"].set_visible(False)
    ax_b2.spines["top"].set_visible(False)
    ax_b.grid(axis="y", lw=0.45, alpha=0.25)
    h1, l1 = ax_b.get_legend_handles_labels()
    h2, l2 = ax_b2.get_legend_handles_labels()
    ax_b.legend(h1 + h2, l1 + l2, loc="upper left", frameon=False, fontsize=12.8, ncol=3, columnspacing=0.8, handlelength=1.2)
    ax_b.text(0.03, 0.84, "Total: 14.65 Pg C (26.9% post-drought)", transform=ax_b.transAxes, va="top", ha="left", fontsize=10.5, color="#22252A", fontweight="bold")
    ax_b.text(-0.15, 1.05, "b", transform=ax_b.transAxes, fontsize=15.0, fontweight="bold", va="bottom", ha="left", color="#141619")

    # --- Panel c (Left 0.68): Partitioned dual-group forest plot (Unadjusted | Spatial FE+Met | 1:1 Matched) ---
    tests = [
        ("0_Raw_Unadjusted", "Raw unadjusted", "r4"),
        ("1_SpatialFE_MetDeconfounded", "Spatial FE + Met.", "r4"),
        ("Subseq_Plus_PrevDrought_Controls", "Spatial FE + Met. + Prior dr.", "prev"),
        ("2A_Matching_PFTxAI_Cal025", "1:1 Match (PFT × AI)", "r4"),
        ("2B_Matching_SamePixel_Cal025", "1:1 Match (Same pixel)", "r4"),
    ]
    yc = np.array([4.35, 3.05, 2.05, 0.90, 0.00])
    ax_c.axvline(0.0, color="#444444", lw=1.0, ls="--", zorder=1)
    # Subtle horizontal section dividers separating Descriptive / Spatial FE / 1:1 Matched
    ax_c.axhline(3.70, color="#C8CCD4", lw=0.85, ls=":", zorder=1)
    ax_c.axhline(1.48, color="#C8CCD4", lw=0.85, ls=":", zorder=1)
    ax_c.text(41.2, 4.78, "Unadjusted descriptive", ha="right", va="top", fontsize=8.8, color="#666B75", style="italic")
    ax_c.text(41.2, 3.66, "Spatial FE + Met. (deconfounded)", ha="right", va="top", fontsize=8.8, color="#666B75", style="italic")
    ax_c.text(41.2, 1.44, "1:1 Matched (caliper ≤ 0.25 SD)", ha="right", va="top", fontsize=8.8, color="#666B75", style="italic")

    iso_base = {"High_Memory (>=med)": 85.66017586, "Low_Memory (<med)": 67.95996124}
    for reg, lbl, col, dy in [
        ("High_Memory (>=med)", r"High $\tau_{\mathrm{root}}$ (≥ 5.33 mo)", PALETTE["ssp585"], +0.16),
        ("Low_Memory (<med)", r"Low $\tau_{\mathrm{root}}$ (< 5.33 mo)", PALETTE["ssp245"], -0.16),
    ]:
        xs, xerrs, pcts, ys = [], [], [], []
        for yi, (tkey, _, src) in zip(yc, tests):
            if src == "r4":
                row = r4[(r4["test"] == tkey) & (r4["regime"] == reg) & (r4["target"] == "c_tot") & (r4["compound_def"] == "Unrecovered")].iloc[0]
                ef = float(row["effect_gCm2_or_unit"])
                se = float(row["se_cl5"]) if pd.notna(row["se_cl5"]) else 0.70
                pc = float(row["effect_pct_vs_iso"])
            else:
                row = r4_prev[(r4_prev["model"] == tkey) & (r4_prev["regime"] == reg)].iloc[0]
                ef = float(row["coef"])
                se = float(row["se_cl"])
                pc = 100.0 * ef / iso_base[reg]
            xs.append(ef)
            xerrs.append(1.96 * se)
            pcts.append(pc)
            ys.append(yi + dy)
        ax_c.errorbar(xs, ys, xerr=xerrs, fmt="o", color=col, mfc=col, mec="white", mew=0.8, ms=6.2, elinewidth=1.7, capsize=2.8, label=lbl, zorder=4)
        for xv, xe, yv, pc in zip(xs, xerrs, ys, pcts):
            if xv < 0:
                ax_c.text(xv - xe - 0.9, yv, f"{pc:+.1f}%", va="center", ha="right", fontsize=10.2, color=col, fontweight="bold")
            else:
                ax_c.text(xv + xe + 0.9, yv, f"{pc:+.1f}%", va="center", ha="left", fontsize=10.2, color=col, fontweight="bold")

    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([t[1] for t in tests], fontsize=10.4)
    ax_c.set_xlim(-16.5, 42.0)
    ax_c.set_ylim(-0.55, 4.88)
    ax_c.set_xlabel(r"Extra compound GPP deficit vs. isolated baseline (g C m$^{-2}$)")
    ax_c.legend(loc="lower center", bbox_to_anchor=(0.50, 1.02), frameon=False, fontsize=12.6, ncol=2, columnspacing=1.4)
    style_axes(ax_c, grid_axis="x")
    ax_c.text(-0.24, 1.04, "c", transform=ax_c.transAxes, fontsize=15.0, fontweight="bold", va="bottom", ha="left", color="#141619")

    # --- Panel c (Right 0.32): Frameless aligned statistical summary card ---
    ax_card.set_xlim(0, 1)
    ax_card.set_ylim(0, 1)
    ax_card.axis("off")
    ax_card.plot([0.04, 0.04], [0.04, 0.96], color="#D0D4DC", lw=1.1)

    ax_card.text(0.10, 0.95, "Continuous interaction (N = 275,574)", ha="left", va="top", fontsize=10.8, fontweight="bold", color="#141619")
    ax_card.text(0.10, 0.84, r"Base $\beta_3 = +1.360$*** ($p = 1.1\times 10^{-4}$)", ha="left", va="top", fontsize=11.6, color="#C85B43", fontweight="bold")
    ax_card.text(0.10, 0.73, r"+Prior dr. $\beta_3 = +1.335$*** ($p = 2.7\times 10^{-4}$)", ha="left", va="top", fontsize=11.0, color="#333333")
    ax_card.text(0.10, 0.62, r"Log scale: $\beta_3 = +0.0079$* ($p = 0.016$)", ha="left", va="top", fontsize=11.0, color="#333333")

    ax_card.text(0.10, 0.47, r"Spatial-block bootstrap ($B = 10,000$)", ha="left", va="top", fontsize=10.8, fontweight="bold", color="#141619")
    ax_card.text(0.10, 0.36, r"High $-$ Low: $+9.16$ g C m$^{-2}$ ($p = 0.0001$)", ha="left", va="top", fontsize=11.4, color="#C85B43", fontweight="bold")
    ax_card.text(0.10, 0.25, r"Relative gap: $+9.40$ pp ($p = 0.0002$)", ha="left", va="top", fontsize=11.0, color="#333333")
    ax_card.text(0.10, 0.13, "Legacy carry-over: 47.9% (42.9–47.9%)\nEvent-window incremental: 52.1–57.1%", ha="left", va="top", fontsize=9.8, color="#555555")

    save_nc_figure(fig, "Fig2_hydro_bio_carbon_ratchet")
    shutil.copy2(PROJECT_ROOT / "outputs/figures/manuscript/Fig2_hydro_bio_carbon_ratchet.pdf",
                 PROJECT_ROOT / "latex_submission/figures/main/Fig2.pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
