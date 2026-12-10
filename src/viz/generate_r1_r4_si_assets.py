#!/usr/bin/env python3
"""
Stage 6 Step 1: Generate R1-R4 Supplementary Figures (SFig 23-25) and
Supplementary Tables (STable 17-20, CSV + MD + LaTeX), and sync to latex_submission/.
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
from style_nc import PALETTE, add_panel_label, apply_nc_style, figsize_mm, style_axes

ROOT = Path(__file__).resolve().parents[2]
R14_DIR = ROOT / "outputs" / "audit_r1_r4"
SI_FIG_DIR = ROOT / "outputs" / "figures" / "si"
SI_TAB_DIR = ROOT / "outputs" / "tables" / "si"
LATEX_SI_FIG = ROOT / "latex_submission" / "figures" / "si"
LATEX_SI_TAB = ROOT / "latex_submission" / "tables" / "si"


def save_si_fig(fig: plt.Figure, stem: str, sfig_num: int) -> None:
    SI_FIG_DIR.mkdir(parents=True, exist_ok=True)
    LATEX_SI_FIG.mkdir(parents=True, exist_ok=True)
    pdf_p = SI_FIG_DIR / f"{stem}.pdf"
    png_p = SI_FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_p, dpi=600, bbox_inches="tight", pad_inches=0.20, facecolor="white")
    fig.savefig(png_p, dpi=600, bbox_inches="tight", pad_inches=0.20, facecolor="white")
    plt.close(fig)
    shutil.copy2(pdf_p, LATEX_SI_FIG / f"SFig{sfig_num}.pdf")
    print(f"Saved {stem}.pdf/.png -> latex_submission/figures/si/SFig{sfig_num}.pdf")


def esc(val) -> str:
    if pd.isna(val):
        return "--"
    s = str(val)
    s = s.replace("\\", r"\textbackslash{}")
    s = s.replace("&", r"\&").replace("%", r"\%").replace("#", r"\#").replace("_", r"\_")
    s = s.replace(">=", r"$\ge$").replace("<=", r"$\le$").replace("<", "$<$").replace(">", "$>$")
    return s


def fmt(v, dec=3, sci=False) -> str:
    if pd.isna(v):
        return "--"
    try:
        x = float(v)
    except Exception:
        return esc(v)
    if sci:
        if x == 0:
            return "$<10^{-300}$"
        return f"{x:.2e}" if abs(x) < 1e-3 else f"{x:.4f}"
    return f"{int(round(x)):,}" if dec == 0 else f"{x:.{dec}f}"


def write_si_table_all(df: pd.DataFrame, csv_stem: str, tex_name: str, label: str, caption: str, col_spec: str, headers: list[str], rows: list[list[str]], landscape: bool = True, font_size: str = r"\scriptsize", tabcolsep: str = "2.4pt") -> None:
    SI_TAB_DIR.mkdir(parents=True, exist_ok=True)
    LATEX_SI_TAB.mkdir(parents=True, exist_ok=True)
    df.to_csv(SI_TAB_DIR / f"{csv_stem}.csv", index=False)
    cols = list(df.columns)
    md_lines = [f"# {csv_stem}", "", "| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for row in df.itertuples(index=False, name=None):
        md_lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |")
    (SI_TAB_DIR / f"{csv_stem}.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    ncols = len(headers)
    hdr_line = " & ".join(f"\\textbf{{{h}}}" for h in headers) + r" \\"
    lines = []
    if landscape:
        lines.append(r"\begin{landscape}")
    lines.extend([
        r"\begingroup", font_size, f"\\setlength{{\\tabcolsep}}{{{tabcolsep}}}",
        f"\\begin{{longtable}}{{{col_spec}}}",
        f"\\caption{{{caption}}} \\label{{{label}}} \\\\",
        r"\toprule", hdr_line, r"\midrule", r"\endfirsthead",
        r"\toprule", hdr_line, r"\midrule", r"\endhead",
        r"\midrule", f"\\multicolumn{{{ncols}}}{{r}}{{\\textit{{Continued on next page}}}} \\\\", r"\endfoot",
        r"\bottomrule", r"\endlastfoot",
    ])
    for r in rows:
        lines.append(" & ".join(r) + r" \\")
    lines.extend([r"\end{longtable}", r"\endgroup"])
    if landscape:
        lines.append(r"\end{landscape}")
    (LATEX_SI_TAB / tex_name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {csv_stem}.csv/.md & {tex_name} ({len(rows)} rows)")


def plot_sfig23(r1: pd.DataFrame) -> None:
    fig = plt.figure(figsize=figsize_mm(98.0, 186.0))
    gs = gridspec.GridSpec(1, 2, width_ratios=[0.88, 1.28], wspace=0.62, top=0.82, bottom=0.16, right=0.95)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    # Panel a: Part 1 Extensive margin (Odds Ratio for P(Y_impact = 1))
    p1 = r1[(r1["part"] == "Part1_Extensive") & (r1["model_type"] == "Logit_Cl5")].copy()
    specs_a = [
        ("PureMet_Severe", "5Cov_ClimDrought", "Severe (5-Cov)\nn = 361,741", PALETTE["slate_blue"]),
        ("PureMet_Severe", "7Cov_PlusSoil", "Severe (7-Cov)\nn = 361,741", PALETTE["teal"]),
        ("PureMet_All", "5Cov_ClimDrought", "All met. (5-Cov)\nn = 472,203", PALETTE["ochre"]),
        ("PureMet_All", "7Cov_PlusSoil", "All met. (7-Cov)\nn = 472,203", PALETTE["terracotta"]),
    ]
    ya = np.arange(len(specs_a))[::-1]
    ax_a.axvline(1.0, color="#666666", lw=0.85, ls="--", zorder=1)
    for yi, (smp, cov, lbl, col) in zip(ya, specs_a):
        row = p1[(p1["sample"] == smp) & (p1["covariates"] == cov)].iloc[0]
        or_v = float(row["or_per_mo"])
        lo_v = float(np.exp(row["ci95_lo"]))
        hi_v = float(np.exp(row["ci95_hi"]))
        pv = float(row["p_cl5"])
        ax_a.plot([lo_v, hi_v], [yi, yi], color=col, lw=2.0, zorder=3)
        ax_a.scatter([or_v], [yi], s=42, color=col, edgecolor="white", lw=0.7, zorder=4)
        ax_a.text(hi_v + 0.004, yi, f"OR={or_v:.3f}\n(p={pv:.2f})", va="center", ha="left", fontsize=5.4, color=col)
    ax_a.set_yticks(ya)
    ax_a.set_yticklabels([x[2] for x in specs_a], fontsize=5.8)
    ax_a.set_xlim(0.96, 1.075)
    ax_a.set_xlabel(r"Odds ratio per month of $\tau_{\mathrm{root}}$ (95% CI)")
    ax_a.set_title(r"Part 1: $P(Y_{\mathrm{impact}}=1)$ selection test", pad=5)
    style_axes(ax_a, grid_axis="x")
    add_panel_label(ax_a, "a", x=-0.34, y=1.03)

    # Panel b: Part 2 Unconditional vs Impacted P90 & Mean recovery slopes (5-Cov)
    p2 = r1[(r1["part"] == "Part2_Intensive") & (r1["level"] == "Pixel") & (r1["covariates"] == "5Cov_ClimDrought")].copy()
    specs_b = [
        ("Baseline_Impacted_Orig", "b_P90", "Baseline (Impacted) P90", PALETTE["charcoal"]),
        ("PureMet_Severe_Uncond", "b_P90", "PureMet Severe (Uncond.) P90", PALETTE["terracotta"]),
        ("PureMet_Severe_NegAnom", "b_P90", "PureMet Severe (Neg. Anom.) P90", PALETTE["ochre"]),
        ("PureMet_All_Uncond", "b_P90", "PureMet All (Uncond.) P90", PALETTE["burgundy"]),
        ("Baseline_Impacted_Orig", "b_rec_mean", "Baseline (Impacted) Mean rec.", PALETTE["slate_blue"]),
        ("PureMet_Severe_Uncond", "b_rec_mean", "PureMet Severe (Uncond.) Mean rec.", PALETTE["teal"]),
        ("PureMet_All_Uncond", "b_rec_mean", "PureMet All (Uncond.) Mean rec.", "#4E9A8E"),
    ]
    yb = np.arange(len(specs_b))[::-1]
    ax_b.axvline(0.0, color="#666666", lw=0.85, ls="--", zorder=1)
    ax_b.axhline(2.5, color="#CCCCCC", lw=0.65, ls=":")
    for yi, (smp, tgt, lbl, col) in zip(yb, specs_b):
        row = p2[(p2["sample"] == smp) & (p2["target"] == tgt)].iloc[0]
        b, lo, hi, pv = float(row["coef"]), float(row["ci95_lo"]), float(row["ci95_hi"]), float(row["p_cl5"])
        stars = "***" if pv < 1e-3 else ("**" if pv < 1e-2 else ("*" if pv < 0.05 else ""))
        ax_b.plot([lo, hi], [yi, yi], color=col, lw=1.9, zorder=3)
        ax_b.scatter([b], [yi], s=40, color=col, edgecolor="white", lw=0.7, zorder=4)
        ax_b.text(hi + 0.012, yi, f"{b:+.3f}{stars}", va="center", ha="left", fontsize=5.6, color=col, fontweight="bold")
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([x[2] for x in specs_b], fontsize=5.7)
    ax_b.set_xlim(-0.02, 0.48)
    ax_b.set_xlabel(r"Recovery lag slope (GS mo / mo $\tau_{\mathrm{root}}$, 95% CI)")
    ax_b.set_title("Part 2: Unconditional vs. baseline recovery lags", pad=5)
    style_axes(ax_b, grid_axis="x")
    add_panel_label(ax_b, "b", x=-0.42, y=1.03)

    save_si_fig(fig, "SFig23_r1_pure_met_drought_twopart", 23)


def plot_sfig24(r2: pd.DataFrame) -> None:
    sub = r2[(r2["sm_product"] == "GLDAS21_RootMoist") & (r2["veg_product"] == "GOSIF_GPP")].copy()
    order = [
        ("Agreement_Mask", "RelErr_GLDAS_GLEAM_lt30pct", "High-agreement (RelErr<30%)"),
        ("Agreement_Mask", "Arid_or_Savanna_Core", "Arid + Savanna core"),
        ("Region", "Australia", "Australia"),
        ("Region", "Western North America", "W. North America"),
        ("PFT", "Shrubland", "Shrubland"),
        ("Aridity", "Arid_All (AI<0.20)", "Arid (AI < 0.20)"),
        ("PFT", "Savanna", "Savanna"),
        ("Domain", "All_Natural_Drylands", "All natural drylands"),
        ("Region", "Sahel & North Africa", "Sahel & N. Africa"),
        ("Region", "Southern Africa", "Southern Africa"),
        ("Aridity", "Semi-arid (0.20<=AI<0.50)", "Semi-arid"),
        ("PFT", "Grassland", "Grassland (shallow root)"),
    ]
    rows_o = [sub[(sub["stratum_type"] == st) & (sub["stratum"] == sn)].iloc[0] for st, sn, _ in order]
    lbls = [x[2] for x in order]
    y = np.arange(len(order))[::-1]

    fig = plt.figure(figsize=figsize_mm(102.0, 180.0))
    gs = gridspec.GridSpec(1, 3, width_ratios=[0.75, 1.0, 1.15], wspace=0.14)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1], sharey=ax1)
    ax3 = fig.add_subplot(gs[0, 2], sharey=ax1)

    # Panel a: Spearman rho vs GLEAM
    rhos = [float(r["rho_vs_gleam"]) for r in rows_o]
    cols1 = [PALETTE["teal"] if r["double_edged_sig"] else ("#8FA3B0" if rv >= 0.25 else "#C89B7B") for r, rv in zip(rows_o, rhos)]
    ax1.barh(y, rhos, height=0.62, color=cols1, edgecolor="white", lw=0.4)
    for yi, rv in zip(y, rhos):
        ax1.text(rv + 0.02, yi, f"{rv:+.2f}", va="center", ha="left", fontsize=6.3, color="#222222")
    ax1.set_yticks(y)
    ax1.set_yticklabels(lbls, fontsize=6.4)
    ax1.set_xlim(0.0, 1.12)
    ax1.set_xlabel(r"Spearman $\rho$ vs. GLEAM")
    ax1.set_title("Cross-product agreement", pad=5)
    style_axes(ax1, grid_axis="x")
    add_panel_label(ax1, "a", x=-0.62, y=1.05)

    # Panel b: b_res (resistance)
    ax2.axvline(0.0, color="#666666", lw=0.8, ls="--", zorder=1)
    for yi, r in zip(y, rows_o):
        b, se, pv = float(r["b_res"]), float(r["se_res"]), float(r["p_res"])
        col = PALETTE["teal"] if r["double_edged_sig"] else (PALETTE["slate_blue"] if b > 0 else PALETTE["terracotta"])
        ax2.plot([b - 1.96 * se, b + 1.96 * se], [yi, yi], color=col, lw=1.6)
        ax2.scatter([b], [yi], s=34, color=col, edgecolor="white", lw=0.5, zorder=4)
        if pv < 0.05:
            st = "***" if pv < 1e-3 else ("**" if pv < 1e-2 else "*")
            ax2.text(b + 1.96 * se + 0.001, yi, st, va="center", fontsize=6.4, color=col, fontweight="bold")
    plt.setp(ax2.get_yticklabels(), visible=False)
    ax2.set_xlim(-0.016, 0.028)
    ax2.set_xlabel(r"$b_{\mathrm{res}}$ (SD / mo, 95% CI)")
    ax2.set_title("Drought resistance gain", pad=5)
    style_axes(ax2, grid_axis="x")
    add_panel_label(ax2, "b", x=-0.10, y=1.05)

    # Panel c: b_P90 (tail recovery)
    ax3.axvline(0.0, color="#666666", lw=0.8, ls="--", zorder=1)
    for yi, r in zip(y, rows_o):
        b, se, pv = float(r["b_p90"]), float(r["se_p90"]), float(r["p_p90"])
        col = PALETTE["terracotta"] if r["double_edged_sig"] else (PALETTE["ochre"] if b > 0 else PALETTE["slate_blue"])
        ax3.plot([b - 1.96 * se, b + 1.96 * se], [yi, yi], color=col, lw=1.6)
        ax3.scatter([b], [yi], s=34, color=col, edgecolor="white", lw=0.5, zorder=4)
        tag = f"{b:+.2f}" + ("***" if pv < 1e-3 else ("**" if pv < 1e-2 else ("*" if pv < 0.05 else "")))
        if r["double_edged_sig"]:
            tag += " (DE)"
        ax3.text(b + 1.96 * se + 0.015, yi, tag, va="center", fontsize=6.3, color=col, fontweight="bold" if r["double_edged_sig"] else "normal")
    plt.setp(ax3.get_yticklabels(), visible=False)
    ax3.set_xlim(-0.22, 0.72)
    ax3.set_xlabel(r"$b_{\mathrm{P90}}$ (GS mo / mo, 95% CI)")
    ax3.set_title("Upper-tail P90 lag", pad=5)
    style_axes(ax3, grid_axis="x")
    add_panel_label(ax3, "c", x=-0.10, y=1.05)

    save_si_fig(fig, "SFig24_r2_gldas_rootmoist_stratified", 24)


def plot_sfig25(r3: pd.DataFrame, r4: pd.DataFrame) -> None:
    plt.rcParams.update({"font.size": 8.4, "axes.labelsize": 8.8, "axes.titlesize": 9.2, "xtick.labelsize": 7.8, "ytick.labelsize": 7.8, "legend.fontsize": 7.8})
    fig = plt.figure(figsize=figsize_mm(108.0, 180.0))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.08, 1.0], wspace=0.32)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    # Panel a: Multi-GPP (2000-2023) & Fire-Free (2000-2024) stacked C_dur + C_rec
    g = r3[r3["domain"] == "Global_NatDry"].copy()
    items_a = [
        ("GOSIF_GPP_v2_Overlap", "2000-2023", "GOSIF v2\n(00–23)"),
        ("PML_V2_v018", "2000-2023", "PML_V2\n(00–23)"),
        ("MODIS_MOD17A2HGF_Overlap", "2000-2023", "MOD17\n(00–23)"),
        ("GOSIF_Baseline_All", "2000-2024", "GOSIF\n(00–24)"),
        ("GOSIF_CaliberA_EventFireExcl", "2000-2024", "No-Fire\nEvents"),
        ("GOSIF_CaliberB_FireFreePix_le5pct", "2000-2024", "Fire-Free\nPixels"),
    ]
    xa = np.arange(len(items_a))
    cdurs, crecs, posts = [], [], []
    for prod, per, _ in items_a:
        r = g[(g["product"] == prod) & (g["period"] == per)].iloc[0]
        cdurs.append(float(r["c_dur_PgC"]))
        crecs.append(float(r["c_rec_PgC"]))
        posts.append(float(r["post_drought_share_pct"]))
    ax_a.bar(xa, cdurs, width=0.58, color="#1b9e77", alpha=0.88, edgecolor="white", lw=0.5, label=r"In-drought ($C_{\mathrm{dur}}$)")
    ax_a.bar(xa, crecs, bottom=cdurs, width=0.58, color="#d95f02", alpha=0.88, edgecolor="white", lw=0.5, label=r"Post-drought ($C_{\mathrm{rec}}$)")
    ax_a.axvline(2.5, color="#999999", lw=0.75, ls="--")
    for xi, cd, cr, ps in zip(xa, cdurs, crecs, posts):
        ct = cd + cr
        ax_a.text(xi, ct + 0.35, f"{ct:.2f}\n({ps:.1f}%)", ha="center", va="bottom", fontsize=6.3, fontweight="bold", color="#222222")
    ax_a.text(-0.38, 17.4, "3-GPP Mean: 13.09 ± 0.66 Pg C", ha="left", fontsize=5.8, fontweight="bold", color="#1b9e77",
              bbox=dict(boxstyle="round,pad=0.22", fc="#F3FAF7", ec="#1b9e77", lw=0.6))
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels([x[2] for x in items_a], fontsize=6.3)
    ax_a.set_ylim(0, 21.5)
    ax_a.set_ylabel("Deduplicated cumulative GPP deficit (Pg C)")
    ax_a.legend(loc="upper right", frameon=False, fontsize=6.3)
    ax_a.set_title("Multi-GPP uncertainty & wildfire-free ledgers", pad=5)
    style_axes(ax_a, grid_axis="y")
    add_panel_label(ax_a, "a", x=-0.16, y=1.06)

    # Panel b: R4 Three-Way Mutually Exclusive Compound State Split (High vs Low Memory) + Interaction b3
    st3 = r4[r4["test"] == "5_ThreeWay_Compound_State"].copy()
    states = [
        ("SM_Only_Unrecovered", "SM-only\nunrecovered"),
        ("GPP_Only_Unrecovered", "GPP-only\nunrecovered"),
        ("Dual_Lock_SM_and_GPP", "Dual lock\n(SM & GPP)"),
    ]
    xb = np.arange(len(states))
    w = 0.34
    ax_b.axhline(0.0, color="#555555", lw=0.75, ls="--", zorder=1)
    for gi, (reg, lbl, col, off) in enumerate([
        ("High_Memory (>=med)", r"High $\tau_{\mathrm{root}}$", "#C85B43", -w / 2),
        ("Low_Memory (<med)", r"Low $\tau_{\mathrm{root}}$", "#5578A8", +w / 2),
    ]):
        effs, ses, pvs, shs = [], [], [], []
        for sc, _ in states:
            r = st3[(st3["regime"] == reg) & (st3["compound_def"] == sc)].iloc[0]
            effs.append(float(r["effect_gCm2_or_unit"]))
            ses.append(float(r["se_cl5"]))
            pvs.append(float(r["p_val"]))
            shs.append(float(r["max_post_smd"]))
        ax_b.bar(xb + off, effs, width=w, color=col, alpha=0.88, edgecolor="white", lw=0.5, label=lbl, zorder=3)
        ax_b.errorbar(xb + off, effs, yerr=1.96 * np.asarray(ses), fmt="none", ecolor="#222222", elinewidth=0.9, capsize=2.0, zorder=4)
        for xi, ef, se, pv, sh in zip(xb + off, effs, ses, pvs, shs):
            stars = "***" if pv < 1e-3 else ("**" if pv < 1e-2 else ("*" if pv < 0.05 else "n.s."))
            y_txt = ef + 1.96 * se + 0.9 if ef >= 0 else ef - 1.96 * se - 0.9
            ax_b.text(xi, y_txt, f"{ef:+.1f}\n({stars})", ha="center", va="bottom" if ef >= 0 else "top",
                      fontsize=6.3, fontweight="bold" if pv < 0.05 else "normal", color=col)

    ax_b.text(
        0.03, 0.96,
        r"Continuous interaction: $\beta_3 = +1.360$ g C m$^{-2}$ mo$^{-1}$ ($p = 1.1\times 10^{-4}$)" "\n"
        r"Log-scale $\beta_3 = +0.0079$ ($p = 0.016$) | Boot ($B=10,000$) Hi$-$Lo: $+9.16$ g C m$^{-2}$ ($p = 0.0001$)",
        transform=ax_b.transAxes, va="top", ha="left", fontsize=6.2, color="#222222",
        bbox=dict(boxstyle="round,pad=0.25", fc="#F7F7F7", ec="#CCCCCC", lw=0.5),
    )
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([x[1] for x in states], fontsize=6.5)
    ax_b.set_ylim(-9.5, 42.5)
    ax_b.set_ylabel(r"Net extra GPP deficit vs. isolated (g C m$^{-2}$)")
    ax_b.legend(loc="upper left", bbox_to_anchor=(0.0, 0.78), frameon=False, fontsize=6.4)
    style_axes(ax_b, grid_axis="y")
    ax_b.set_title("Three-way compound state & interaction", pad=5)
    add_panel_label(ax_b, "b", x=-0.16, y=1.06)

    save_si_fig(fig, "SFig25_r3_multi_gpp_and_r4_ratchet", 25)


def main() -> int:
    apply_nc_style()
    r1 = pd.read_csv(R14_DIR / "r1_pure_met_drought_twopart.csv")
    r2 = pd.read_csv(R14_DIR / "r2_gldas_rootmoist_stratified_validation.csv")
    r3 = pd.read_csv(R14_DIR / "r3_multi_gpp_and_firefree_carbon_ledger.csv")
    r4 = pd.read_csv(R14_DIR / "r4_memory_ratchet_deconfounded.csv")

    plot_sfig23(r1)
    plot_sfig24(r2)
    plot_sfig25(r3, r4)

    # STable 17 (R1: key 5-Cov and 7-Cov rows)
    r1_t = r1[(r1["level"] == "Pixel") | ((r1["part"] == "Part1_Extensive") & (r1["level"] == "Event"))].copy()
    rows17 = [[
        esc(r["part"].replace("Part1_", "P1 ").replace("Part2_", "P2 ")), esc(r["level"]), esc(r["sample"]),
        esc(r["model_type"]), esc(r["covariates"].replace("_ClimDrought", "").replace("_PlusSoil", "")),
        esc(r["target"]), fmt(r["n"], 0), fmt(r["coef"], 4), fmt(r["se_cl5"], 4), fmt(r["p_cl5"], sci=True),
        fmt(r["or_per_mo"], 4) if pd.notna(r["or_per_mo"]) else fmt(r["mean_y"], 3),
    ] for _, r in r1_t.iterrows()]
    write_si_table_all(
        r1, "STable17_r1_pure_met_drought", "STable17.tex", "tab:stable17",
        r"\textbf{Pure meteorological drought two-part statistical model and selection-bias audit (R1).} Extensive margin $P(Y_{\mathrm{impact}}=1)$ and intensive/unconditional margins ($5^\circ \times 5^\circ$ cluster SEs).",
        r">{\raggedright\arraybackslash}p{1.8cm}>{\raggedright\arraybackslash}p{1.0cm}>{\raggedright\arraybackslash}p{3.0cm}>{\raggedright\arraybackslash}p{1.4cm}>{\raggedright\arraybackslash}p{1.0cm}>{\raggedright\arraybackslash}p{2.0cm}rrrrr",
        ["Part", "Lvl", "Sample", "Model", "Covs", "Target", "$n$", "Coef", "SE", "$p$", "OR / Mean"],
        rows17, font_size=r"\tiny", tabcolsep="2.0pt",
    )

    # STable 18 (R2: GLDAS21_RootMoist across all 19 strata x 2 veg products)
    r2_t = r2[r2["sm_product"] == "GLDAS21_RootMoist"].copy()
    rows18 = [[
        esc(r["stratum_type"]), esc(r["stratum"]), esc(r["veg_product"]), fmt(r["rho_vs_gleam"], 3),
        fmt(r["n_reg"], 0), fmt(r["b_res"], 4), fmt(r["p_res"], sci=True),
        fmt(r["b_mean"], 4), fmt(r["p_mean"], sci=True),
        fmt(r["b_p90"], 4), fmt(r["p_p90"], sci=True),
        "Yes" if r["double_edged_sig"] else "No",
    ] for _, r in r2_t.iterrows()]
    write_si_table_all(
        r2, "STable18_r2_gldas_rootmoist_stratified", "STable18.tex", "tab:stable18",
        r"\textbf{GLDAS-2.1 \texttt{RootMoist\_inst} stratified independent validation across aridity zones, PFTs, six dryland regions, and high-agreement masks (R2).}",
        r">{\raggedright\arraybackslash}p{1.9cm}>{\raggedright\arraybackslash}p{3.5cm}>{\raggedright\arraybackslash}p{1.6cm}rrrrrrrrr",
        ["Type", "Stratum", "Veg", r"$\rho$", "$n$", r"$b_{\mathrm{res}}$", r"$p_{\mathrm{res}}$", r"$b_{\mathrm{mean}}$", r"$p_{\mathrm{mean}}$", r"$b_{\mathrm{P90}}$", r"$p_{\mathrm{P90}}$", "DE?"],
        rows18, font_size=r"\tiny", tabcolsep="2.0pt",
    )

    # STable 19 (R3: Multi-GPP & fire-free ledger)
    rows19 = [[
        esc(r["section"].replace("Part1_", "P1 ").replace("Part2_", "P2 ")), esc(r["product"]), esc(r["period"]),
        esc(r["domain"]), fmt(r["n_pixels"], 0), fmt(r["mean_annual_gpp_gCm2yr"], 1),
        fmt(r["c_dur_PgC"], 2), fmt(r["c_rec_PgC"], 2), fmt(r["c_tot_PgC"], 2),
        fmt(r["post_drought_share_pct"], 1), fmt(r["high_mem_share_pct"], 1),
    ] for _, r in r3.iterrows()]
    write_si_table_all(
        r3, "STable19_r3_multi_gpp_and_firefree", "STable19.tex", "tab:stable19",
        r"\textbf{Multi-source independent GPP deduplicated deficit ledgers (GOSIF v2, PML\_V2 v018, MODIS MOD17A2HGF v061) and MODIS MCD64A1 wildfire-free ledgers (R3).}",
        r">{\raggedright\arraybackslash}p{2.2cm}>{\raggedright\arraybackslash}p{4.3cm}>{\raggedright\arraybackslash}p{1.6cm}>{\raggedright\arraybackslash}p{3.6cm}rrrrrrr",
        ["Section", "Product / Caliber", "Period", "Domain", "Pixels", "Ann GPP", r"$C_{\mathrm{dur}}$", r"$C_{\mathrm{rec}}$", r"$C_{\mathrm{tot}}$", r"Post (\%)", r"HiMem (\%)"],
        rows19, font_size=r"\tiny", tabcolsep="2.4pt",
    )

    # STable 20 (R4: Memory ratchet deconfounded + interaction + 3-way split)
    rows20 = [[
        esc(r["test"]), esc(r["regime"]), esc(r["compound_def"]), esc(r["target"]),
        fmt(r["n_compound"], 0), fmt(r["isolated_mean"], 2), fmt(r["compound_mean_raw"], 2),
        f"{r['effect_gCm2_or_unit']:+.3f}" if abs(float(r["effect_gCm2_or_unit"])) < 1.0 else f"{r['effect_gCm2_or_unit']:+.2f}",
        f"{r['effect_pct_vs_iso']:+.1f}",
        fmt(r["p_val"], sci=True), fmt(r["max_post_smd"], 2),
    ] for _, r in r4.iterrows()]
    write_si_table_all(
        r4, "STable20_r4_memory_ratchet_deconfounded", "STable20.tex", "tab:stable20",
        r"\textbf{Event-level meteorological severity deconfounding, 1:1 covariate matching, continuous $\mathrm{Compound} \times \tau_{\mathrm{root}}$ interaction, spatial-block bootstrap ($B=1,000$), and three-way mutually exclusive compound state split (R4).}",
        r">{\raggedright\arraybackslash}p{3.8cm}>{\raggedright\arraybackslash}p{2.6cm}>{\raggedright\arraybackslash}p{3.4cm}>{\raggedright\arraybackslash}p{2.0cm}rrrrrrr",
        ["Test", "Regime", "Def / Group", "Target", r"$n_{\mathrm{cmp}}$", "Iso / CI-", "Cmp / CI+", "Effect", r"Eff (\%)", "$p$", r"SMD / Sh(\%)"],
        rows20, font_size=r"\tiny", tabcolsep="2.2pt",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
