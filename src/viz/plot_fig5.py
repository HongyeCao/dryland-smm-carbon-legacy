#!/usr/bin/env python3
"""
Figure 5 (1+2 layout, Bar Chart #2 in Panel a ONLY, diversified NC visual grammar):
  a: 10 independent CMIP6 ESMs vs. 1.0 deg OBS T_hydro / T_bio horizontal stacked bars (unchanged).
  b: Polar Radar Bias Profile (7 metrics around circle, Ratio = 1.0 dashed ring, MME median polygon
     + IQR shaded band highlighting inward collapse at T_bio 0.41x & Ratchet dRes 0.48x).
  c: Permafrost-masked trade-off slope 4-quadrant scatter (unchanged).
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

    all10 = pd.read_csv(TABLE_DIR / "phase3_cmip6_all10_models.csv")
    obs_all = all10[(all10["source_id"] == "OBS_GLEAM_GOSIF") & (all10["member_id"] == "all_dryland")].iloc[0]
    mod = all10[(all10["source_id"] != "OBS_GLEAM_GOSIF") & (all10["scenario"] == "modern")].copy()
    mod = mod.sort_values("t_bio_mean", ascending=True).reset_index(drop=True)

    fig = plt.figure(figsize=figsize_mm(148.0))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.05, 1.08], wspace=0.34, hspace=0.58)
    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0], projection="polar")
    ax_c = fig.add_subplot(gs[1, 1])

    # Panel a (Bar Chart #2, unchanged)
    labels = list(mod["source_id"]) + ["OBS (1.0° GLEAM+GOSIF)"]
    th = np.append(mod["t_hydro_mean"].values, float(obs_all["t_hydro_mean"]))
    tb = np.append(mod["t_bio_mean"].values, float(obs_all["t_bio_mean"]))
    ya = np.arange(len(labels))

    ax_a.barh(ya, th, height=0.60, color=PALETTE["teal"], alpha=0.88, edgecolor="white", lw=0.5, label=r"$T_{\mathrm{hydro}}$ (soil water deficit)")
    ax_a.barh(ya, tb, left=th, height=0.60, color=PALETTE["terracotta"], alpha=0.88, edgecolor="white", lw=0.5, label=r"$T_{\mathrm{bio}}$ (physiological legacy)")
    ax_a.axhline(len(labels) - 1.5, color=PALETTE["charcoal"], lw=0.7, ls="--")

    for i, (vh, vb) in enumerate(zip(th, tb)):
        is_obs = (i == len(labels) - 1)
        ax_a.text(
            vh + vb + 0.08, i, f"$T_{{\\mathrm{{bio}}}}$ = {vb:.2f}",
            va="center", ha="left", fontsize=6.0,
            fontweight="bold" if is_obs else "normal",
            color=PALETTE["burgundy"] if is_obs else PALETTE["terracotta"],
        )

    ax_a.set_yticks(ya)
    ax_a.set_yticklabels(labels, fontsize=6.4)
    ax_a.get_yticklabels()[-1].set_fontweight("bold")
    ax_a.set_xlim(0, 6.25)
    ax_a.set_xlabel("Mean severe-drought recovery lag (GS months, 2000–2024)")
    ax_a.legend(loc="lower right", frameon=False, fontsize=6.3)
    ax_a.text(
        0.99, 0.80,
        r"10/10 ESMs underestimate $T_{\mathrm{bio}}$" + "\n"
        + r"MME = 0.69 vs. OBS = 1.68 GS mo" + "\n"
        + r"$-59.0\%$ (LOMO $-59.6\%$ to $-58.3\%$)",
        transform=ax_a.transAxes, ha="right", va="top", fontsize=6.2, color=PALETTE["burgundy"],
    )
    style_axes(ax_a, grid_axis="x")
    ax_a.set_title(r"ESM underestimation of physiological legacy ($T_{\mathrm{bio}}$)", pad=5)
    add_panel_label(ax_a, "a", x=-0.09, y=1.05)

    # Panel b: Polar Radar Bias Profile (7 metrics, Ratio = 1.0 dashed reference ring)
    m_specs = [
        ("t_bio_mean", r"$T_{\mathrm{bio}}$" + "\n(0.41×)"),
        ("ratchet_hi_res_drop", r"Ratchet $\Delta\mathrm{Res}$" + "\n(0.48×)"),
        ("ext6_pct", "Ext6 %\n(0.78×)"),
        ("p90_rec_pix_mean", "P90 lag\n(0.79×)"),
        ("legacy_carbon_pct", "Legacy C\n(0.91×)"),
        ("t_hydro_mean", r"$T_{\mathrm{hydro}}$" + "\n(1.12×)"),
        ("tau_root_med", r"$\tau_{\mathrm{root}}$" + "\n(1.27×)"),
    ]
    n_m = len(m_specs)
    angles = np.linspace(0, 2.0 * np.pi, n_m, endpoint=False)
    meds, q25s, q75s = [], [], []
    for col, _ in m_specs:
        ov = abs(float(obs_all[col]))
        ratios = np.abs(mod[col].values) / max(ov, 1e-6)
        q25, med, q75 = np.percentile(ratios, [25, 50, 75])
        meds.append(med)
        q25s.append(q25)
        q75s.append(q75)

    ang_c = np.append(angles, angles[0])
    med_c = np.append(meds, meds[0])
    q25_c = np.append(q25s, q25s[0])
    q75_c = np.append(q75s, q75s[0])

    ax_b.set_theta_offset(np.pi / 2.0)
    ax_b.set_theta_direction(-1)
    # Reference circle at Ratio = 1.0 (OBS)
    th_ring = np.linspace(0, 2.0 * np.pi, 180)
    ax_b.plot(th_ring, np.ones_like(th_ring), color=PALETTE["charcoal"], lw=0.95, ls="--", zorder=2, label="OBS (1.0×)")
    # IQR ring band + MME median polygon
    ax_b.fill_between(ang_c, q25_c, q75_c, color=PALETTE["terracotta"], alpha=0.22, edgecolor="none", zorder=3, label="CMIP6 IQR")
    ax_b.plot(ang_c, med_c, "-o", color=PALETTE["terracotta"], lw=1.65, ms=4.5, zorder=4, label="MME median")

    ax_b.set_ylim(0.0, 1.62)
    ax_b.set_yticks([0.5, 1.0, 1.5])
    ax_b.set_yticklabels(["0.5×", "1.0×", "1.5×"], fontsize=5.5, color=PALETTE["mid_gray"])
    ax_b.set_rlabel_position(148)
    ax_b.set_xticks(angles)
    ax_b.set_xticklabels([x[1] for x in m_specs], fontsize=5.8)
    ax_b.tick_params(axis="x", pad=5.5)
    ax_b.grid(True, linestyle="-", linewidth=0.4, color="#9EA3AA", alpha=0.30)
    ax_b.spines["polar"].set_linewidth(0.55)
    ax_b.spines["polar"].set_color("#8C9096")
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.50, -0.24), ncol=3, columnspacing=0.8, handlelength=1.4, frameon=False, fontsize=5.6)
    ax_b.set_title("Multi-metric bias radar (MME / OBS)", pad=14, loc="center", y=1.08)
    add_panel_label(ax_b, "b", x=-0.22, y=1.14)

    # Panel c: Permafrost-masked trade-off slope 4-quadrant scatter (unchanged)
    ax_c.axvline(0.0, color="#7C8086", lw=0.7, ls="--", zorder=1)
    ax_c.axhline(0.0, color="#7C8086", lw=0.7, ls="--", zorder=1)
    ax_c.axvspan(0.0, 0.026, ymin=0.24, ymax=1.0, color="#EBF3EE", alpha=0.50, zorder=0)

    sx = mod["slope_res_tau_nofreeze"].values
    sy = mod["slope_p90_tau_nofreeze"].values
    ax_c.scatter(sx, sy, s=44, color=PALETTE["slate_blue"], alpha=0.88, edgecolor="white", lw=0.7, zorder=3, label="CMIP6 ESMs (n=10)")
    ax_c.scatter([np.median(sx)], [np.median(sy)], s=70, marker="D", color=PALETTE["ochre"], edgecolor="white", lw=0.75, zorder=4, label="MME median")
    ax_c.scatter(
        [float(obs_all["slope_res_tau_nofreeze"])], [float(obs_all["slope_p90_tau_nofreeze"])],
        s=105, marker="*", color=PALETTE["terracotta"], edgecolor="white", lw=0.6, zorder=5, label="OBS (1.0°)"
    )

    ann_cfg = {
        "CNRM-ESM2-1": (-0.002, 0.035, "right", False),
        "CNRM-CM6-1": (0.002, 0.03, "left", False),
        "UKESM1-0-LL": (0.002, 0.03, "left", False),
        "BCC-CSM2-MR": (0.004, 0.075, "left", True),
        "IPSL-CM6A-LR": (0.005, -0.075, "left", True),
    }
    for _, r in mod.iterrows():
        s_id = str(r["source_id"])
        if s_id not in ann_cfg:
            continue
        xv, yv = float(r["slope_res_tau_nofreeze"]), float(r["slope_p90_tau_nofreeze"])
        dx, dy, ha, use_line = ann_cfg[s_id]
        lbl_s = s_id.replace("-LR", "").replace("-MR", "")
        if use_line:
            ax_c.annotate(
                lbl_s, xy=(xv, yv), xytext=(xv + dx, yv + dy),
                fontsize=5.3, color=PALETTE["mid_gray"], ha=ha, va="center",
                arrowprops=dict(arrowstyle="-", lw=0.45, color="#8C9096"),
            )
        else:
            ax_c.text(xv + dx, yv + dy, lbl_s, fontsize=5.3, color=PALETTE["mid_gray"], ha=ha)

    ax_c.text(0.024, 0.56, "Double-edged\nquadrant (+, +)", ha="right", va="top", fontsize=5.8, color=PALETTE["sage"], fontweight="bold")
    ax_c.set_xlim(-0.032, 0.026)
    ax_c.set_ylim(-0.26, 0.84)
    ax_c.set_xlabel(r"$b_{\mathrm{res}}$ (permafrost-masked)")
    ax_c.set_ylabel(r"$b_{\mathrm{P90}}$ (permafrost-masked)")
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.50, 1.02), ncol=2, frameon=False, fontsize=5.7)
    style_axes(ax_c)
    ax_c.set_title("Trade-off slope diagnosis", pad=5)
    add_panel_label(ax_c, "c", x=-0.18, y=1.06)

    save_nc_figure(fig, "Fig5_cmip6_historical_bias")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
