#!/usr/bin/env python3
"""
Figure 5 (Stage 10 Nature Communications Aspect-Ratio Polish):
  figsize = (10.5, 7.4) in, height_ratios = [1.15, 1.05].
  a: Stacked horizontal bars (10 ESMs + MME + OBS) with top horizontal legend.
  b: Three-depth T_resid bias comparison (ylim top raised to 74 for generous headroom
     above violins) with black-edged violins, white narrow boxplots, and bold MME bars.
  c: High-contrast OBS star & MME diamond in trade-off slope space.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style_nc import (
    PROJECT_ROOT,
    TABLE_DIR,
    apply_nc_style,
    save_nc_figure,
    style_axes,
)


def main() -> int:
    apply_nc_style()
    plt.rcParams.update({
        "font.size": 11.2,
        "axes.labelsize": 11.8,
        "xtick.labelsize": 10.6,
        "ytick.labelsize": 10.6,
        "legend.fontsize": 11.4,
    })

    all10 = pd.read_csv(TABLE_DIR / "phase3_cmip6_all10_models.csv")
    obs_all = all10[(all10["source_id"] == "OBS_GLEAM_GOSIF") & (all10["member_id"] == "all_dryland")].iloc[0]
    mod = all10[(all10["source_id"] != "OBS_GLEAM_GOSIF") & (all10["scenario"] == "modern") & (all10["period"] == "2000-2024")].copy()
    mod = mod.sort_values("t_bio_mean", ascending=True).reset_index(drop=True)

    df_d = pd.read_csv(PROJECT_ROOT / "outputs/audit_p1/p1_cmip6_depth_and_family_audit.csv")
    dm = df_d[df_d["audit_section"] == "P1_3_Depth_Model"].copy()

    fig = plt.figure(figsize=(10.5, 7.4), facecolor="white")
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.15, 1.05], width_ratios=[1.08, 1.0], hspace=0.40, wspace=0.28)
    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])

    # --- Panel a: Stacked horizontal bars with TOP horizontal legend ---
    obs_th, obs_tr = float(obs_all["t_hydro_mean"]), float(obs_all["t_bio_mean"])
    mme_th, mme_tr = float(np.median(mod["t_hydro_mean"])), float(np.median(mod["t_bio_mean"]))

    names = list(mod["source_id"]) + ["CMIP6 MME (n=10, 8 fam.)", "OBS (1.0° GLEAM+GOSIF)"]
    ths = list(mod["t_hydro_mean"]) + [mme_th, obs_th]
    trs = list(mod["t_bio_mean"]) + [mme_tr, obs_tr]
    y = np.arange(len(names), dtype=float)
    y[-2] += 0.28
    y[-1] += 0.56

    for yi, nm, th, tr in zip(y, names, ths, trs):
        is_mme = nm.startswith("CMIP6 MME")
        is_obs = nm.startswith("OBS")
        ec = "#000000" if is_mme else "white"
        lw = 1.6 if is_mme else 0.6
        ax_a.barh(yi, th, height=0.66, color="#316B83", alpha=0.95 if (is_mme or is_obs) else 0.72, edgecolor=ec, lw=lw)
        ax_a.barh(yi, tr, left=th, height=0.66, color="#E05A2B", alpha=0.96 if (is_mme or is_obs) else 0.78, edgecolor=ec, lw=lw)
        ax_a.text(th + tr + 0.08, yi, f"T_resid = {tr:.2f}", va="center", ha="left",
                  fontsize=10.2, fontweight="bold" if (is_mme or is_obs) else "normal",
                  color="#000000" if is_mme else ("#A51C24" if is_obs else "#333333"))

    ax_a.axhline(len(mod) - 0.36, color="#666666", lw=0.85, ls="--")
    ax_a.set_yticks(y)
    ax_a.set_yticklabels(names, fontsize=10.6)
    ax_a.get_yticklabels()[-1].set_fontweight("bold")
    ax_a.get_yticklabels()[-2].set_fontweight("bold")
    ax_a.set_xlim(0, 5.55)
    ax_a.set_xlabel("Mean severe-drought recovery lag (GS months, 2000–2024)")
    ax_a.legend(
        handles=[
            plt.Rectangle((0, 0), 1, 1, fc="#316B83", label=r"$T_{\mathrm{hydro}}$ (soil moisture deficit)"),
            plt.Rectangle((0, 0), 1, 1, fc="#E05A2B", label=r"$T_{\mathrm{resid}}$ (post-rewetting residual lag)"),
        ],
        loc="lower center", bbox_to_anchor=(0.50, 1.02), ncol=2, frameon=False, fontsize=12.0, columnspacing=1.8,
    )
    style_axes(ax_a, grid_axis="x")
    ax_a.text(-0.14, 1.04, "a", transform=ax_a.transAxes, fontsize=15.0, fontweight="bold", va="bottom", ha="left", color="#141619")

    # --- Panel b: Three-depth violin + white narrow boxplot + generous headroom (ylim top=74) ---
    b_mrso = (100.0 * (mod["t_bio_mean"].values - obs_tr) / obs_tr)
    b_mrsol = dm.loc[dm["has_mrsol"] == True, "t_resid_bias_mrsol_1m_pct"].dropna().values
    b_mrsos = dm["t_resid_bias_mrsos_10cm_pct"].dropna().values

    groups = [
        ("Total-col.\nmrso (n=10)", b_mrso, "#316B83", "-59.0%\n(10/10 ESMs)"),
        ("0–100 cm\nmrsol (n=8)", b_mrsol, "#E05A2B", "-20.9%\n(7/8 ESMs)"),
        ("0–10 cm\nmrsos (n=10)", b_mrsos, "#1E8449", "-15.0%\n(9/10 ESMs)"),
    ]
    xb = np.arange(len(groups))
    ax_b.axhline(0.0, color="#444444", lw=0.95, ls="--", zorder=1)
    rng = np.random.default_rng(11)
    for xi, (lbl, vals, col, tag) in enumerate(groups):
        vp = ax_b.violinplot([vals], positions=[xi], widths=0.58, showmeans=False, showmedians=False, showextrema=False)
        for body in vp["bodies"]:
            body.set_facecolor(col)
            body.set_edgecolor("#222222")
            body.set_linewidth(0.85)
            body.set_alpha(0.38)
        q25, med, q75 = np.percentile(vals, [25, 50, 75])
        ax_b.bar(xi, q75 - q25, bottom=q25, width=0.16, color="white", edgecolor="#111111", lw=0.9, zorder=3)
        jit = rng.uniform(-0.14, 0.14, size=len(vals))
        ax_b.scatter(xi + jit, vals, s=26, color=col, alpha=0.80, edgecolor="white", lw=0.55, zorder=4)
        ax_b.plot([xi - 0.24, xi + 0.24], [med, med], color="#000000", lw=3.2, solid_capstyle="round", zorder=6)
        # Generous vertical clearance above violin tops
        y_top = max(vals) + (11.5 if xi > 0 else 10.5)
        ax_b.text(xi, y_top, tag, ha="center", va="bottom", fontsize=10.2, fontweight="bold", color="#000000")

    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([g[0] for g in groups], fontsize=10.5)
    ax_b.set_ylim(-106, 76)
    ax_b.set_ylabel(r"$T_{\mathrm{resid}}$ bias vs. OBS (%)")
    style_axes(ax_b, grid_axis="y")
    ax_b.text(-0.18, 1.04, "b", transform=ax_b.transAxes, fontsize=15.0, fontweight="bold", va="bottom", ha="left", color="#141619")

    # --- Panel c: High-contrast OBS star & MME diamond ---
    ax_c.axvspan(0, 0.025, ymin=0.25, ymax=1.0, color="#E8F6F0", alpha=0.90, zorder=0)
    ax_c.axvline(0.0, color="#666666", lw=0.85, ls="--", zorder=1)
    ax_c.axhline(0.0, color="#666666", lw=0.85, ls="--", zorder=1)
    bx = mod["slope_res_tau_nofreeze"].values
    by = mod["slope_p90_tau_nofreeze"].values
    ax_c.scatter(bx, by, s=44, color="#7F8C9A", alpha=0.78, edgecolor="#22252A", lw=0.75, zorder=3, label="Individual ESMs (n=10)")
    ax_c.scatter([np.median(bx)], [np.median(by)], s=135, marker="D", color="#000000", edgecolor="white", lw=1.3, zorder=5, label="MME median")
    ax_c.scatter([float(obs_all["slope_res_tau_nofreeze"])], [float(obs_all["slope_p90_tau_nofreeze"])],
                 s=240, marker="*", color="#D73027", edgecolor="#111111", lw=1.0, zorder=6, label="OBS (1.0°)")
    ax_c.text(0.013, 0.58, "Double-edged\nquadrant (+, +)", ha="center", va="center", fontsize=10.4, color="#1E8449", fontweight="bold")
    ax_c.set_xlim(-0.032, 0.025)
    ax_c.set_ylim(-0.26, 0.86)
    ax_c.set_xlabel(r"$b_{\mathrm{res}}$ (permafrost-masked)")
    ax_c.set_ylabel(r"$b_{\mathrm{P90}}$ (permafrost-masked)")
    ax_c.legend(loc="upper left", frameon=False, fontsize=10.2)
    style_axes(ax_c, grid_axis="both")
    ax_c.text(-0.18, 1.04, "c", transform=ax_c.transAxes, fontsize=15.0, fontweight="bold", va="bottom", ha="left", color="#141619")

    save_nc_figure(fig, "Fig5_cmip6_historical_bias")
    shutil.copy2(PROJECT_ROOT / "outputs/figures/manuscript/Fig5_cmip6_historical_bias.pdf",
                 PROJECT_ROOT / "latex_submission/figures/main/Fig5.pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
