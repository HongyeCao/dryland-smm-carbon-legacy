#!/usr/bin/env python3
"""
Figure 2 (1x3 horizontal triptych, Bar Chart #1 in Panel b ONLY, frameless NC editorial polish):
  a: Hydrological vs. physiological stacked area chart with direct in-area labels (no legend box).
  b: Physical carbon ledger (sage green C_dur + warm sand C_rec + burgundy legacy % line, no grey box).
  c: Compound-drought memory ratchet paired slopegraph with direct along-slope annotation (no red box).
"""

from __future__ import annotations

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from style_nc import (
    PALETTE,
    TABLE_DIR,
    add_panel_label,
    apply_nc_style,
    figsize_mm,
    save_nc_figure,
    style_axes,
)


def main() -> int:
    apply_nc_style()

    hb = pd.read_csv(TABLE_DIR / "phase2b2_hydro_bio_decomp_bins.csv")
    hb_all = hb[hb["event_subset"] == "All_Severe_Events"].sort_values("bin")
    c_df = pd.read_csv(TABLE_DIR / "phase2b2_carbon_ledger_pgc.csv")
    c_bins = c_df[c_df["group"].str.startswith("Bin_")].copy()
    c_bins["bin_num"] = c_bins["group"].str.replace("Bin_", "", regex=False).astype(int)
    c_bins = c_bins.sort_values("bin_num")
    rat = pd.read_csv(TABLE_DIR / "phase2b2_compound_ratchet.csv")

    fig = plt.figure(figsize=figsize_mm(74.0))
    gs = gridspec.GridSpec(1, 4, width_ratios=[1.0, 1.05, 0.24, 0.96], wspace=0.38)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 3])

    # Panel a: Compact stacked area with direct in-area labels (no legend, no boxes)
    xa = hb_all["gleam_tau_mean"].values
    th_a = hb_all["t_hydro_mean"].values
    tb_a = hb_all["t_bio_mean"].values
    ax_a.fill_between(xa, 0, th_a, color=PALETTE["teal"], alpha=0.74, edgecolor="none")
    ax_a.fill_between(xa, th_a, th_a + tb_a, color=PALETTE["muted_rose"], alpha=0.72, edgecolor="none")
    ax_a.plot(xa, th_a, color=PALETTE["slate_blue"], lw=1.1)
    ax_a.plot(xa, th_a + tb_a, "-o", color=PALETTE["burgundy"], lw=1.4, ms=3.8)

    ax_a.text(7.6, 0.85, "Hydrological\nlock-in (55%)", ha="center", va="center", fontsize=6.0, fontweight="bold", color="white")
    ax_a.text(7.8, 2.75, "Physiological\nlegacy (45%)", ha="center", va="center", fontsize=6.0, fontweight="bold", color="#521C16")
    ax_a.text(0.03, 0.96, r"$n = 275,997$ events", transform=ax_a.transAxes, ha="left", va="top", fontsize=5.8, color=PALETTE["mid_gray"])

    ax_a.set_xlabel(r"$\tau_{\mathrm{root}}$ (months)")
    ax_a.set_ylabel("Mean recovery lag (GS mo)")
    ax_a.set_xlim(xa[0] - 0.3, xa[-1] + 0.3)
    ax_a.set_ylim(0, 4.7)
    style_axes(ax_a)
    ax_a.set_title("Lag decomposition", pad=5)
    add_panel_label(ax_a, "a", x=-0.22, y=1.06)

    # Panel b (Bar Chart #1): Sage green C_dur + warm sand C_rec + burgundy legacy % line (frameless)
    xb = np.arange(1, 7)
    cd = c_bins["c_dur_total_PgC"].values
    cr = c_bins["c_rec_total_PgC"].values
    leg = c_bins["legacy_share_pct"].values

    b1 = ax_b.bar(xb, cd, width=0.58, color=PALETTE["sage"], alpha=0.90, edgecolor="white", lw=0.5, label=r"$C_{\mathrm{dur}}$")
    b2 = ax_b.bar(xb, cr, bottom=cd, width=0.58, color=PALETTE["sand"], alpha=0.92, edgecolor="white", lw=0.5, label=r"$C_{\mathrm{rec}}$")
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([f"B{i}" for i in xb])
    ax_b.set_xlabel(r"$\tau_{\mathrm{root}}$ sextiles")
    ax_b.set_ylabel("Carbon loss (Pg C)")
    ax_b.set_ylim(0, 4.65)
    style_axes(ax_b, grid_axis="y")

    ax_b2 = ax_b.twinx()
    l_leg, = ax_b2.plot(xb, leg, "-o", color=PALETTE["burgundy"], lw=1.4, ms=4.2, label="Legacy %")
    ax_b2.set_ylabel("Legacy share (%)", color=PALETTE["burgundy"])
    ax_b2.tick_params(axis="y", labelcolor=PALETTE["burgundy"])
    ax_b2.spines["top"].set_visible(False)
    ax_b2.spines["right"].set_linewidth(0.7)
    ax_b2.set_ylim(27.0, 43.0)

    for xi, yi in zip(xb, leg):
        if xi == 3:
            ax_b2.text(xi - 0.08, yi + 0.85, f"{yi:.1f}%", ha="center", va="bottom", fontsize=5.3, color=PALETTE["burgundy"], fontweight="bold")
        elif xi == 4:
            ax_b2.text(xi + 0.08, yi - 1.15, f"{yi:.1f}%", ha="center", va="top", fontsize=5.3, color=PALETTE["burgundy"], fontweight="bold")
        else:
            ax_b2.text(xi, yi + 0.9, f"{yi:.1f}%", ha="center", va="bottom", fontsize=5.3, color=PALETTE["burgundy"], fontweight="bold")

    ax_b.legend([b1, b2, l_leg], [r"$C_{\mathrm{dur}}$", r"$C_{\mathrm{rec}}$", "Legacy %"],
                loc="upper center", ncol=3, columnspacing=0.7, handlelength=1.2, frameon=False, fontsize=5.6)
    ax_b.text(0.03, 0.85, "17.37 Pg C\n(34.3% legacy)", transform=ax_b.transAxes, ha="left", va="top", fontsize=5.6, color=PALETTE["mid_gray"])
    ax_b.set_title("Physical carbon ledger", pad=5)
    add_panel_label(ax_b, "b", x=-0.22, y=1.06)

    # Panel c: Paired Slopegraph (narrow spacing, frameless, direct along-slope annotation)
    def _get(reg: str, etype: str) -> pd.Series:
        return rat[(rat["regime"] == reg) & (rat["event_type"] == etype)].iloc[0]

    lo_iso, lo_cmp = _get("Low_Memory (<med)", "Isolated"), _get("Low_Memory (<med)", "Compound_Unrecovered")
    hi_iso, hi_cmp = _get("High_Memory (>=med)", "Isolated"), _get("High_Memory (>=med)", "Compound_Unrecovered")

    xs = [0.0, 1.0]
    y_lo = [float(lo_iso["c_tot_gCm2"]), float(lo_cmp["c_tot_gCm2"])]
    y_hi = [float(hi_iso["c_tot_gCm2"]), float(hi_cmp["c_tot_gCm2"])]
    e_lo = [float(lo_iso["ext6_pct"]), float(lo_cmp["ext6_pct"])]
    e_hi = [float(hi_iso["ext6_pct"]), float(hi_cmp["ext6_pct"])]

    ax_c.plot(xs, y_lo, "-", color=PALETTE["slate_blue"], lw=1.8, zorder=2)
    ax_c.plot(xs, y_hi, "-", color=PALETTE["terracotta"], lw=2.2, zorder=3)
    ax_c.scatter(xs, y_lo, s=[v * 3.8 for v in e_lo], color=PALETTE["slate_blue"], edgecolor="white", lw=0.7, zorder=4)
    ax_c.scatter(xs, y_hi, s=[v * 3.8 for v in e_hi], color=PALETTE["terracotta"], edgecolor="white", lw=0.7, zorder=5)

    ax_c.text(-0.08, y_lo[0], f"{y_lo[0]:.1f}", ha="right", va="center", fontsize=6.0, color=PALETTE["slate_blue"])
    ax_c.text(1.08, y_lo[1], f"{y_lo[1]:.1f}", ha="left", va="center", fontsize=6.0, color=PALETTE["slate_blue"])
    ax_c.text(-0.08, y_hi[0], f"{y_hi[0]:.1f}", ha="right", va="center", fontsize=6.0, color=PALETTE["terracotta"])
    ax_c.text(1.08, y_hi[1], f"{y_hi[1]:.1f}", ha="left", va="center", fontsize=6.2, fontweight="bold", color=PALETTE["burgundy"])

    # Direct along-slope annotations
    ax_c.text(0.50, 108.5, r"+8.8% C ($\Delta\mathrm{Res}=-0.14$)", ha="center", va="bottom", fontsize=5.8,
              fontweight="bold", color=PALETTE["burgundy"], rotation=11)
    ax_c.text(0.50, 79.0, r"Low $\tau_{\mathrm{root}}$ ($-6.6\%$)", ha="center", va="bottom", fontsize=5.6,
              color=PALETTE["slate_blue"], rotation=-7)
    ax_c.text(0.50, 96.5, r"High $\tau_{\mathrm{root}}$ (Ext6 +6.3 pp)", ha="center", va="top", fontsize=5.5, color=PALETTE["terracotta"])

    ax_c.set_xticks(xs)
    ax_c.set_xticklabels(["Isolated", "Compound"])
    ax_c.set_xlim(-0.46, 1.44)
    ax_c.set_ylim(66, 120)
    ax_c.set_ylabel(r"Per-event loss ($\mathrm{g\ C\ m^{-2}}$)")
    style_axes(ax_c, grid_axis="y")
    ax_c.set_title("Compound memory ratchet", pad=5)
    add_panel_label(ax_c, "c", x=-0.26, y=1.06)

    save_nc_figure(fig, "Fig2_hydro_bio_carbon_ratchet")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
