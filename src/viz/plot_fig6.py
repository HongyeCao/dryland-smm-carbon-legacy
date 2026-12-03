#!/usr/bin/env python3
"""
Figure 6 (1x3 horizontal triptych, 0 bar charts, diversified NC visual grammar):
  a (Left 1/3): Strictly paired compound-drought surge trajectory (unchanged).
  b (Middle 1/3): Split-Violin + Individual ESM Jitter for 30-yr Carbon Loss
                  (Left half light grey = Raw CMIP6, Right half colored = Obs-constrained,
                   horizontal median bars + OBS 14.3 Pg C dashed reference).
  c (Right 1/3): Split-Violin + Individual ESM Jitter for P90 Recovery Lag
                 (Left half light grey = Raw CMIP6, Right half colored = Obs-constrained,
                  horizontal median bars + OBS 6.95 GS mo dashed reference).
"""

from __future__ import annotations

import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from style_nc import (
    PALETTE,
    TABLE_DIR,
    add_panel_label,
    apply_nc_style,
    figsize_mm,
    save_nc_figure,
    style_axes,
)


def draw_split_violin(
    ax: plt.Axes,
    x_pos: float,
    raw_vals: np.ndarray,
    oc_vals: np.ndarray,
    oc_color: str,
    width: float = 0.36,
    rng: np.random.Generator = None,
) -> Tuple[float, float]:
    """Draw a left-half (Raw, grey) vs. right-half (OC, colored) split-violin + jitter + medians."""
    if rng is None:
        rng = np.random.default_rng(7)

    for side, vals, col, alpha in ((-1.0, raw_vals, "#A7ADB5", 0.45), (+1.0, oc_vals, oc_color, 0.55)):
        v = np.asarray(vals, dtype=np.float64)
        v = v[np.isfinite(v)]
        if v.size >= 3 and np.std(v) > 1e-6:
            lo, hi = float(np.min(v)), float(np.max(v))
            pad = 0.14 * (hi - lo)
            yg = np.linspace(max(0.0, lo - pad), hi + pad, 120)
            kde = gaussian_kde(v, bw_method=0.55)
            d = kde(yg)
            d = width * d / max(float(np.max(d)), 1e-6)
            ax.fill_betweenx(yg, x_pos, x_pos + side * d, color=col, alpha=alpha, edgecolor=col, lw=0.7, zorder=2)
        # Individual ESM jitter points
        jit = rng.uniform(0.05, 0.22, size=v.size) * side
        ax.scatter(np.full(v.size, x_pos) + jit, v, s=16, color=col, edgecolor="white", lw=0.45, alpha=0.92, zorder=4)
        # Bold median tick on each half
        med = float(np.median(v))
        ax.plot([x_pos, x_pos + side * (width * 0.85)], [med, med], color="#1D1F23" if side < 0 else oc_color, lw=1.8, zorder=5)

    return float(np.median(raw_vals)), float(np.median(oc_vals))


def main() -> int:
    apply_nc_style()

    all10 = pd.read_csv(TABLE_DIR / "phase3_cmip6_all10_models.csv")
    obs_all = all10[(all10["source_id"] == "OBS_GLEAM_GOSIF") & (all10["member_id"] == "all_dryland")].iloc[0]
    cmip = all10[all10["source_id"] != "OBS_GLEAM_GOSIF"].copy()
    mod_by_src = cmip[(cmip["scenario"] == "modern") & (cmip["period"] == "2000-2024")].set_index("source_id")

    ssp245_models = sorted(cmip[cmip["scenario"] == "ssp245"]["source_id"].unique())
    ssp585_models = sorted(cmip[cmip["scenario"] == "ssp585"]["source_id"].unique())

    fig = plt.figure(figsize=figsize_mm(86.0))
    gs = gridspec.GridSpec(1, 3, width_ratios=[0.96, 1.08, 1.04], wspace=0.36, top=0.83)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    # Panel a (Left 1/3): Paired compound-drought surge trajectory (unchanged)
    xp = np.array([0, 1, 2])
    for scen, mlist, col, lbl in (
        ("ssp245", ssp245_models, PALETTE["teal"], "SSP2-4.5 (n=5)"),
        ("ssp585", ssp585_models, PALETTE["terracotta"], "SSP5-8.5 (n=10)"),
    ):
        meds, q25s, q75s = [], [], []
        for sc_p, per in (("historical", "1985-2014"), (scen, "2041-2070"), (scen, "2071-2100")):
            vals = cmip[(cmip["source_id"].isin(mlist)) & (cmip["scenario"] == sc_p) & (cmip["period"] == per)]["compound_frac_pct"].values
            q25, med, q75 = np.percentile(vals, [25, 50, 75])
            meds.append(med)
            q25s.append(q25)
            q75s.append(q75)
        ax_a.fill_between(xp, q25s, q75s, color=col, alpha=0.17, edgecolor="none")
        ax_a.plot(xp, meds, "-o", color=col, lw=1.7, ms=4.8, label=lbl)
        ax_a.text(2.07, meds[-1], f"{meds[-1]:.1f}%", va="center", ha="left", fontsize=6.0, fontweight="bold", color=col)

    ax_a.set_xticks(xp)
    ax_a.set_xticklabels(["1985–\n2014", "2041–\n2070", "2071–\n2100"], fontsize=6.1)
    ax_a.set_xlim(-0.18, 2.55)
    ax_a.set_ylim(8, 42)
    ax_a.set_ylabel("Compound drought share (%)")
    ax_a.legend(loc="upper left", frameon=False, fontsize=5.8)
    ax_a.text(0.98, 0.04, "15-ESM NPP:\n100% agree", transform=ax_a.transAxes, ha="right", va="bottom", fontsize=5.5, color=PALETTE["mid_gray"])
    style_axes(ax_a)
    ax_a.set_title("Compound drought surge", pad=6)
    add_panel_label(ax_a, "a", x=-0.24, y=1.06)

    sp_order = [
        ("ssp245", "2041-2070", "SSP245\nMid"),
        ("ssp245", "2071-2100", "SSP245\nLate"),
        ("ssp585", "2041-2070", "SSP585\nMid"),
        ("ssp585", "2071-2100", "SSP585\nLate"),
    ]
    x4 = np.arange(4, dtype=float)
    rng = np.random.default_rng(123)

    # Panel b: Split-Violin + Jitter for 30-yr Carbon Loss (Raw left grey vs. OC right colored)
    ax_b.axhline(float(obs_all["c_tot_PgC"]), color=PALETTE["charcoal"], lw=0.75, ls="--", zorder=1)
    ax_b.text(-0.50, float(obs_all["c_tot_PgC"]) + 3.0, "OBS 14.3", ha="left", va="bottom", fontsize=5.3, color=PALETTE["mid_gray"])

    for i, (sc, per, _) in enumerate(sp_order):
        sub = cmip[(cmip["scenario"] == sc) & (cmip["period"] == per)]
        raw_c, oc_c = [], []
        for _, r in sub.iterrows():
            m0 = mod_by_src.loc[r["source_id"]]
            rc = float(r["c_tot_PgC"])
            sf = float(obs_all["c_tot_PgC"]) / max(float(m0["c_tot_PgC"]), 1e-6)
            raw_c.append(rc)
            oc_c.append(rc * sf)
        col = PALETTE["teal"] if sc == "ssp245" else PALETTE["terracotta"]
        _, med_oc = draw_split_violin(ax_b, x4[i], np.array(raw_c), np.array(oc_c), col, width=0.35, rng=rng)
        top_v = max(float(np.max(raw_c)), float(np.max(oc_c))) + 0.14 * max(float(np.ptp(raw_c)), float(np.ptp(oc_c)))
        ax_b.text(x4[i], top_v + 3.5, f"{med_oc:.1f}", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=col)

    ax_b.set_xticks(x4)
    ax_b.set_xticklabels([x[2] for x in sp_order], fontsize=5.8)
    ax_b.set_xlim(-0.55, 3.55)
    ax_b.set_ylim(0, 212)
    ax_b.set_ylabel("30-yr carbon loss (Pg C)")
    ax_b.text(0.03, 0.96, "Dynamic mask:\n52.3 / 82.6 Pg C", transform=ax_b.transAxes, ha="left", va="top", fontsize=5.3, color=PALETTE["mid_gray"])
    style_axes(ax_b, grid_axis="y")
    ax_b.set_title("Obs-constrained carbon", pad=6)
    add_panel_label(ax_b, "b", x=-0.24, y=1.06)

    # Panel c: Split-Violin + Jitter for P90 Recovery Lag (Raw left grey vs. OC right colored)
    ax_c.axhline(float(obs_all["p90_rec_pix_mean"]), color=PALETTE["charcoal"], lw=0.75, ls="--", zorder=1)
    ax_c.text(-0.50, float(obs_all["p90_rec_pix_mean"]) + 0.18, "OBS 6.95", ha="left", va="bottom", fontsize=5.3, color=PALETTE["mid_gray"])

    for i, (sc, per, _) in enumerate(sp_order):
        sub = cmip[(cmip["scenario"] == sc) & (cmip["period"] == per)]
        raw_p, oc_p = [], []
        for _, r in sub.iterrows():
            m0 = mod_by_src.loc[r["source_id"]]
            rp = float(r["p90_rec_pix_mean"])
            sf = float(obs_all["p90_rec_pix_mean"]) / max(float(m0["p90_rec_pix_mean"]), 1e-6)
            raw_p.append(rp)
            oc_p.append(rp * sf)
        col = PALETTE["teal"] if sc == "ssp245" else PALETTE["terracotta"]
        _, med_oc = draw_split_violin(ax_c, x4[i], np.array(raw_p), np.array(oc_p), col, width=0.35, rng=rng)
        top_p = max(float(np.max(raw_p)), float(np.max(oc_p))) + 0.14 * max(float(np.ptp(raw_p)), float(np.ptp(oc_p)))
        ax_c.text(x4[i], top_p + 0.22, f"{med_oc:.2f}", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=col)

    ax_c.set_xticks(x4)
    ax_c.set_xticklabels([x[2] for x in sp_order], fontsize=5.8)
    ax_c.set_xlim(-0.55, 3.55)
    ax_c.set_ylim(2.0, 12.2)
    ax_c.set_ylabel("P90 lag (GS months)")
    style_axes(ax_c, grid_axis="y")
    ax_c.set_title("Obs-constrained P90", pad=6)
    add_panel_label(ax_c, "c", x=-0.22, y=1.06)

    # Shared frameless top legend across Panels b & c
    handles = [
        Patch(facecolor="#A7ADB5", alpha=0.55, edgecolor="#7C8086", lw=0.6, label="Left half: Raw CMIP6"),
        Patch(facecolor=PALETTE["teal"], alpha=0.60, edgecolor=PALETTE["teal"], lw=0.6, label="Right half: Obs-constrained (SSP2-4.5 / SSP5-8.5)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.62, 0.99), ncol=2, frameon=False, fontsize=5.9)

    save_nc_figure(fig, "Fig6_future_compound_carbon_projections")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
