#!/usr/bin/env python3
"""
Phase 5 — Step 5C: Automated Overleaf LaTeX Submission Builder & Validator.

Tasks:
  1. Extract & deduplicate all [REF: ...] placeholders across manuscript/02..07.md
     -> manuscript/citations_needed.csv & latex_submission/references.bib
  2. Copy Fig1..Fig7 PDFs and SFig1..SFig18 PDFs into latex_submission/figures/{main,si}/
  3. Convert main_table1_datasets.csv & STable1..STable12.csv into booktabs/longtable .tex
  4. Build NC-compatible latex_submission/main.tex & latex_submission/si.tex
     (minimal XML-safe packages: geometry, amsmath, amssymb, graphicx, booktabs,
      longtable, lineno, setspace, natbib, hyperref, xcolor)
  5. Run strict LaTeX syntax, brace-balance, path, and citation validation
  6. Package latex_submission/ into outputs/latex_submission_overleaf.zip
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
import re
import shutil
import zipfile
from typing import Dict, List, Tuple

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MS_DIR = PROJECT_ROOT / "manuscript"
FIG_MAIN_SRC = PROJECT_ROOT / "outputs" / "figures" / "manuscript"
FIG_SI_SRC = PROJECT_ROOT / "outputs" / "figures" / "si"
TAB_SRC = PROJECT_ROOT / "outputs" / "tables"
TAB_SI_SRC = TAB_SRC / "si"

LATEX_DIR = PROJECT_ROOT / "latex_submission"
ZIP_OUT = PROJECT_ROOT / "outputs" / "latex_submission_overleaf.zip"

MAIN_FIGS = [
    ("Fig1", "Fig1_global_double_edged_tradeoff.pdf"),
    ("Fig2", "Fig2_hydro_bio_carbon_ratchet.pdf"),
    ("Fig3", "Fig3_ecological_hotspots_regional_verification.pdf"),
    ("Fig4", "Fig4_evolution_attribution_sem.pdf"),
    ("Fig5", "Fig5_cmip6_historical_bias.pdf"),
    ("Fig6", "Fig6_future_compound_carbon_projections.pdf"),
    ("Fig7", "Fig7_future_spatial_hotspots_regions.pdf"),
]

SI_FIGS = [
    ("SFig1", "SFig1_global_tau_and_dryland_domain.pdf"),
    ("SFig2", "SFig2_lag_decay_and_permafrost_convergence.pdf"),
    ("SFig3", "SFig3_modis_nirv_validation.pdf"),
    ("SFig4", "SFig4_soilgrids_texture_control.pdf"),
    ("SFig5", "SFig5_multidimensional_sensitivity_matrix.pdf"),
    ("SFig6", "SFig6_p90_p95_longtail_event_decomposition.pdf"),
    ("SFig7", "SFig7_mild_vs_severe_drought_contrast.pdf"),
    ("SFig8", "SFig8_loess_plateau_0p1_verification.pdf"),
    ("SFig9", "SFig9_gbdt_soilgrids_and_shap_beeswarm.pdf"),
    ("SFig10", "SFig10_shap_dependence_curves.pdf"),
    ("SFig11", "SFig11_cmip6_tbio_spatial_bias_and_agreement.pdf"),
    ("SFig12", "SFig12_cmip6_permafrost_sensitivity.pdf"),
    ("SFig13", "SFig13_ssp585_compound_surge_and_agreement.pdf"),
    ("SFig14", "SFig14_intermodel_sigma_and_future_delta_tau.pdf"),
    ("SFig15", "SFig15_paired_multipliers_and_lomo_stability.pdf"),
    ("SFig16", "SFig16_fixed_vs_dynamic_dryland_mask.pdf"),
    ("SFig17", "SFig17_cmip6_npp15_independent_validation.pdf"),
    ("SFig18", "SFig18_regional_scenario_trajectories.pdf"),
    ("SFig19", "SFig19.pdf"),
]

SI_TABLES = [
    ("STable1", "STable1_global_domain_summary.csv"),
    ("STable2", "STable2_permafrost_convergence.csv"),
    ("STable3", "STable3_soilgrids_nirv_cluster_regressions.csv"),
    ("STable4", "STable4_sensitivity_matrix.csv"),
    ("STable5", "STable5_gleam_aridity_pft_stratification.csv"),
    ("STable6", "STable6_physical_carbon_ledger.csv"),
    ("STable7", "STable7_regional_obs_summary.csv"),
    ("STable8", "STable8_sem_path_effects.csv"),
    ("STable9", "STable9_cmip6_bias_diagnosis.csv"),
    ("STable10", "STable10_cmip6_lomo_validation.csv"),
    ("STable11", "STable11_regional_cmip6_projections.csv"),
    ("STable12", "STable12_cmip6_npp15_validation.csv"),
    ("STable13", "STable13_cmip6_mrsos_depth_control.csv"),
]


def norm_topic(topic: str) -> str:
    return re.sub(r"\s+", " ", topic.strip().lower())


def make_cite_key(idx: int, topic: str) -> str:
    words = re.findall(r"[a-z0-9]+", topic.lower())
    slug = "_".join(words[:3]) if words else "ref"
    return f"ref{idx:02d}_{slug}"


def extract_citations(files: List[Path]) -> Tuple[Dict[str, str], pd.DataFrame]:
    """Scan markdown files for [REF: ...], deduplicate, return norm_topic->key map and DataFrame."""
    topic_meta: OrderedDict[str, dict] = OrderedDict()
    bracket_pat = re.compile(r"\[REF:[^\]]+\]")

    for fp in files:
        text = fp.read_text(encoding="utf-8")
        for m in bracket_pat.finditer(text):
            inner = m.group(0)[1:-1]  # strip [ ]
            parts = [p.strip() for p in inner.split(";")]
            for part in parts:
                part = re.sub(r"^REF:\s*", "", part, flags=re.IGNORECASE).strip()
                if not part:
                    continue
                nt = norm_topic(part)
                if nt not in topic_meta:
                    topic_meta[nt] = {
                        "topic_hint": part,
                        "files": set(),
                        "count": 0,
                    }
                topic_meta[nt]["files"].add(fp.name)
                topic_meta[nt]["count"] += 1

    topic_to_key: Dict[str, str] = {}
    rows = []
    for idx, (nt, meta) in enumerate(topic_meta.items(), start=1):
        key = make_cite_key(idx, meta["topic_hint"])
        topic_to_key[nt] = key
        rows.append(
            {
                "cite_key": key,
                "topic_hint": meta["topic_hint"],
                "appears_in_files": "; ".join(sorted(meta["files"])),
                "occurrence_count": meta["count"],
                "status": "NEEDED",
            }
        )
    df = pd.DataFrame(rows)
    return topic_to_key, df


def write_placeholder_bib(cit_df: pd.DataFrame, out_path: Path) -> None:
    lines = ["% Placeholder BibTeX database — replace with verified DOI references before final submission", ""]
    for _, r in cit_df.iterrows():
        key = r["cite_key"]
        topic = r["topic_hint"].replace("{", "").replace("}", "").replace("&", r"\&")
        lines.extend([
            f"@article{{{key},",
            f"  author  = {{Author, Placeholder}},",
            f"  title   = {{{topic} [REPLACE WITH VERIFIED REFERENCE]}},",
            f"  journal = {{Nature Communications (Placeholder)}},",
            f"  year    = {{2024}},",
            f"  note    = {{Citation placeholder for topic: {topic}}}",
            "}",
            "",
        ])
    out_path.write_text("\n".join(lines), encoding="utf-8")


def escape_plain_text(s: str) -> str:
    """Escape LaTeX specials and Unicode math/punctuation in non-math plain text."""
    # Replace common Unicode characters with safe LaTeX equivalents
    repls = [
        ("—", "---"),
        ("–", "--"),
        ("−", "$-$"),
        ("×", "$\\times$"),
        ("°", "$^\\circ$"),
        ("±", "$\\pm$"),
        ("≥", "$\\geq$"),
        ("≤", "$\\leq$"),
        ("→", "$\\rightarrow$"),
        ("ρ", "$\\rho$"),
        ("Δ", "$\\Delta$"),
        ("τ", "$\\tau$"),
        ("β", "$\\beta$"),
        ("σ", "$\\sigma$"),
        ("“", "``"),
        ("”", "''"),
        ("‘", "`"),
        ("’", "'"),
        ("ñ", r"\~{n}"),
    ]
    # Escape LaTeX special characters first
    s = s.replace("\\", r"\textbackslash{}")
    s = s.replace("&", r"\&")
    s = s.replace("%", r"\%")
    s = s.replace("#", r"\#")
    s = s.replace("_", r"\_")
    for k, v in repls:
        s = s.replace(k, v)
    s = re.sub(r'"([^"]+)"', r"``\1''", s)
    return s


def md_inline_to_latex(text: str, topic_to_key: Dict[str, str]) -> str:
    """Convert inline Markdown (bold, italic, code, [REF:...], $...$, $$...$$) to clean LaTeX."""
    # 1. Replace [REF: ...] with sentinel tokens holding \cite{...}
    sentinels: Dict[str, str] = {}
    counter = [0]

    def _stash(latex_str: str) -> str:
        tok = f"@@LATEXSTASH{counter[0]}@@"
        counter[0] += 1
        sentinels[tok] = latex_str
        return tok

    # Preserve display math $$...$$ first
    def _rep_dmath(m):
        inner = m.group(1).replace("–", "--").replace("—", "---")
        return _stash(f"\\[\n{inner.strip()}\n\\]")
    text = re.sub(r"\$\$(.*?)\$\$", _rep_dmath, text, flags=re.DOTALL)

    # Preserve inline math $...$
    def _rep_imath(m):
        inner = m.group(1).replace("–", "--").replace("—", "---")
        return _stash(f"${inner}$")
    text = re.sub(r"\$([^$\n]+?)\$", _rep_imath, text)

    # Convert [REF: ...] -> \cite{key1,key2}
    def _rep_ref(m):
        inner = m.group(0)[1:-1]
        keys = []
        for part in inner.split(";"):
            p = re.sub(r"^REF:\s*", "", part.strip(), flags=re.IGNORECASE).strip()
            if p:
                k = topic_to_key.get(norm_topic(p))
                if k and k not in keys:
                    keys.append(k)
        return _stash(f"\\cite{{{','.join(keys)}}}") if keys else ""
    text = re.sub(r"\[REF:[^\]]+\]", _rep_ref, text)

    # Convert inline code `...`
    def _rep_code(m):
        return _stash(f"\\texttt{{{escape_plain_text(m.group(1))}}}")
    text = re.sub(r"`([^`]+)`", _rep_code, text)

    # Convert **bold** and *italic*
    def _rep_bold(m):
        return _stash(f"\\textbf{{{escape_plain_text(m.group(1))}}}")
    text = re.sub(r"\*\*([^*]+)\*\*", _rep_bold, text)

    def _rep_italic(m):
        return _stash(f"\\textit{{{escape_plain_text(m.group(1))}}}")
    text = re.sub(r"\*([^*\n]+)\*", _rep_italic, text)

    # Escape remaining plain text
    text = escape_plain_text(text)

    # Restore stashed tokens (iteratively in case of nesting)
    for _ in range(3):
        for tok, val in sentinels.items():
            if tok in text:
                text = text.replace(tok, val)
    return text


def md_section_to_latex(md_text: str, topic_to_key: Dict[str, str], strip_top_h1: bool = True) -> str:
    """Convert a Markdown section (paragraphs, ## headings, numbered/bulleted lists) to LaTeX."""
    lines = md_text.splitlines()
    out: List[str] = []
    in_enum = False
    in_item = False
    para_buf: List[str] = []

    def _flush_para():
        if para_buf:
            out.append(md_inline_to_latex(" ".join(para_buf), topic_to_key))
            out.append("")
            para_buf.clear()

    def _close_lists():
        nonlocal in_enum, in_item
        if in_enum:
            out.append(r"\end{enumerate}")
            out.append("")
            in_enum = False
        if in_item:
            out.append(r"\end{itemize}")
            out.append("")
            in_item = False

    i = 0
    while i < len(lines):
        ln = lines[i].rstrip()
        if ln.strip() == "$$":
            _flush_para()
            _close_lists()
            eq_lines = []
            i += 1
            while i < len(lines) and lines[i].strip() != "$$":
                eq_lines.append(lines[i].replace("–", "--").replace("—", "---"))
                i += 1
            out.append(r"\[")
            out.extend(eq_lines)
            out.append(r"\]")
            out.append("")
            i += 1
            continue

        if ln.strip() in ("---", "***", "___"):
            _flush_para()
            _close_lists()
            i += 1
            continue

        if not ln.strip():
            _flush_para()
            _close_lists()
            i += 1
            continue

        if ln.startswith("# ") and strip_top_h1:
            _flush_para()
            _close_lists()
            i += 1
            continue
        if ln.startswith("## "):
            _flush_para()
            _close_lists()
            title = md_inline_to_latex(ln[3:].strip(), topic_to_key)
            out.append(f"\\subsection*{{{title}}}")
            out.append("")
            i += 1
            continue
        if ln.startswith("### "):
            _flush_para()
            _close_lists()
            title = md_inline_to_latex(ln[4:].strip(), topic_to_key)
            out.append(f"\\subsubsection*{{{title}}}")
            out.append("")
            i += 1
            continue

        m_enum = re.match(r"^\d+\.\s+(.*)$", ln)
        if m_enum:
            _flush_para()
            if in_item:
                out.append(r"\end{itemize}")
                in_item = False
            if not in_enum:
                out.append(r"\begin{enumerate}")
                in_enum = True
            out.append(f"  \\item {md_inline_to_latex(m_enum.group(1), topic_to_key)}")
            i += 1
            continue

        m_bul = re.match(r"^-\s+(.*)$", ln)
        if m_bul:
            _flush_para()
            if in_enum:
                out.append(r"\end{enumerate}")
                in_enum = False
            if not in_item:
                out.append(r"\begin{itemize}")
                in_item = True
            out.append(f"  \\item {md_inline_to_latex(m_bul.group(1), topic_to_key)}")
            i += 1
            continue

        para_buf.append(ln.strip())
        i += 1

    _flush_para()
    _close_lists()
    return "\n".join(out)


# Curated publication column selection for wide SI CSVs (>11 raw columns)
STABLE_CURATED_COLS: Dict[str, List[str]] = {
    "STable5": [
        "stratum_type", "climate_zone", "pft", "n_pixels", "gleam_tau_med",
        "sev_res_mean", "sev_rec_p90_mean", "sev_ext6_pct", "beta_p90", "p_p90_cl2", "p_p90_cl5",
    ],
    "STable7": [
        "region", "n_pixels", "gleam_tau_med", "p90_rec_mean", "ext6_pct",
        "b_p90_cl2", "p_p90_cl2", "c_dur_PgC", "c_rec_PgC", "c_tot_PgC", "legacy_carbon_pct",
    ],
    "STable11": [
        "region", "scenario", "period", "n_models", "tau_med", "p90_med",
        "comp_frac_med", "raw_c_tot_PgC_med", "oc_c_tot_PgC_med", "c_tot_mult_vs_hist_med", "agree_c_tot_gt_hist_pct",
    ],
    "STable12": [
        "scenario", "period", "n_models", "tau_root_med_med", "t_hydro_mean_med", "t_bio_mean_med",
        "p90_rec_pix_mean_med", "c_tot_PgC_med", "compound_frac_pct_med", "c_tot_mult_vs_hist_med", "agree_c_tot_gt_hist_pct",
    ],
    "STable13": [
        "Model", "tau_surf_mrsos_mo", "T_hydro_mrsos_mo", "Hydro_Share_mrsos_pct",
        "T_bio_mrsos_mo", "T_bio_Bias_mrsos_pct", "tau_root_mrso_mo", "T_hydro_mrso_mo",
        "T_bio_mrso_mo", "T_bio_Bias_mrso_pct", "Underestimates_T_bio_mrsos",
    ],
}

# Tables with >6 columns placed in landscape orientation in si.tex
LANDSCAPE_TABLES = {
    "STable2", "STable3", "STable4", "STable5", "STable6",
    "STable7", "STable9", "STable10", "STable11", "STable12", "STable13",
}

# Publication-grade LaTeX column headers (replacing raw Python snake_case)
PUBLICATION_COL_MAP: Dict[str, str] = {
    "Domain / Filter": "Domain / Filter",
    "Resolution": "Resolution",
    "N_Pixels": r"Pixels ($n$)",
    "Area_Share_or_Notes": "Area Share / Notes",
    "domain": "Domain",
    "mask": "Permafrost Mask",
    "n": r"$n$",
    "n_pixels": r"Pixels ($n$)",
    "n_cl5": r"Clusters ($5^\circ$)",
    "n_events": r"Events ($n$)",
    "n_models": r"ESMs ($n$)",
    "n_models_full": r"ESMs ($n$)",
    "era5_tau_med": r"ERA5 $\tau_{\mathrm{root}}$ (mo)",
    "gleam_tau_med": r"Med. $\tau_{\mathrm{root}}$ (mo)",
    "gleam_tau_mean": r"Mean $\tau_{\mathrm{root}}$ (mo)",
    "tau_med": r"Med. $\tau_{\mathrm{root}}$ (mo)",
    "tau_root_med_med": r"Med. $\tau_{\mathrm{root}}$ (mo)",
    "spearman_rho": r"Spearman $\rho$",
    "spearman_p": r"Spearman $p$",
    "pearson_r": r"Pearson $r$",
    "pearson_log_r": r"Log Pearson $r$",
    "test": "Test Suite",
    "spec": "Specification",
    "target": "Target",
    "coef": r"Slope ($b$)",
    "se_cl5": r"SE ($5^\circ$)",
    "p_hc3": r"$p_{\mathrm{HC3}}$",
    "p_cl2": r"$p_{\mathrm{cl2}}$",
    "p_cl5": r"$p_{\mathrm{cl5}}$",
    "r2": r"$R^2$",
    "sensitivity_case": "Sensitivity Specification",
    "p90_mean": "P90 (GS mo)",
    "p90_rec_mean": "P90 (GS mo)",
    "p90_med": "P90 (GS mo)",
    "p90_rec_pix_mean_med": "P90 (GS mo)",
    "ext6_pct": r"Ext6 (\%)",
    "sev_ext6_pct": r"Ext6 (\%)",
    "b_res_cl5": r"$b_{\mathrm{res}}$",
    "p_res_cl5": r"$p_{\mathrm{res}}$",
    "b_p90_cl5": r"$b_{\mathrm{P90}}$",
    "p_p90_cl5": r"$p_{\mathrm{P90}}$",
    "b_ext6_cl5": r"$b_{\mathrm{Ext6}}$",
    "p_ext6_cl5": r"$p_{\mathrm{Ext6}}$",
    "b_p90_cl2": r"$b_{\mathrm{P90}}$",
    "p_p90_cl2": r"$p_{\mathrm{cl2}}$",
    "stratum_type": "Stratum",
    "climate_zone": "Climate Zone",
    "pft": "Biome (PFT)",
    "sev_res_mean": "Mean Res.",
    "sev_rec_p90_mean": "P90 (GS mo)",
    "beta_p90": r"$b_{\mathrm{P90}}$",
    "group_type": "Group Type",
    "group": "Memory Bin / Regime",
    "c_dur_per_event_gCm2": r"$C_{\mathrm{dur}}$ ($\mathrm{g\,m^{-2}}$)",
    "c_rec_per_event_gCm2": r"$C_{\mathrm{rec}}$ ($\mathrm{g\,m^{-2}}$)",
    "c_tot_per_event_gCm2": r"$C_{\mathrm{tot}}$ ($\mathrm{g\,m^{-2}}$)",
    "c_dur_total_PgC": r"$C_{\mathrm{dur}}$ (Pg C)",
    "c_rec_total_PgC": r"$C_{\mathrm{rec}}$ (Pg C)",
    "c_tot_total_PgC": r"$C_{\mathrm{tot}}$ (Pg C)",
    "c_dur_PgC": r"$C_{\mathrm{dur}}$ (Pg C)",
    "c_rec_PgC": r"$C_{\mathrm{rec}}$ (Pg C)",
    "c_tot_PgC": r"$C_{\mathrm{tot}}$ (Pg C)",
    "c_tot_PgC_med": r"$C_{\mathrm{tot}}$ (Pg C)",
    "legacy_share_pct": r"Legacy (\%)",
    "legacy_carbon_pct": r"Legacy (\%)",
    "region": "Dryland Region",
    "outcome": "Outcome",
    "predictor": "Predictor",
    "direct_beta": r"Direct $\beta$",
    "direct_p_cl2": r"$p_{\mathrm{cl2}}$",
    "indirect_beta": r"Indirect $\beta$",
    "total_beta": r"Total $\beta$",
    "metric": "Metric",
    "obs_all_dryland": "OBS (All)",
    "obs_nat_dryland": "OBS (Nat.)",
    "mme_2000_2024_med": "MME Med.",
    "mme_2000_2024_iqr": "MME IQR",
    "bias_mme_minus_obs": "Bias (MME$-$OBS)",
    "pct_bias_vs_obs": r"Bias (\%)",
    "obs_over_mme_ratio": "OBS / MME",
    "scenario": "Scenario",
    "period": "Period",
    "full_mme_median": "Full MME Med.",
    "lomo_min": "LOMO Min",
    "lomo_max": "LOMO Max",
    "lomo_std": "LOMO SD",
    "max_abs_shift_pct": r"Max Shift (\%)",
    "comp_frac_med": r"Comp. (\%)",
    "compound_frac_pct_med": r"Comp. (\%)",
    "raw_c_tot_PgC_med": r"Raw $C_{\mathrm{tot}}$ (Pg C)",
    "oc_c_tot_PgC_med": r"OC $C_{\mathrm{tot}}$ (Pg C)",
    "c_tot_mult_vs_hist_med": r"$C_{\mathrm{tot}}$ Mult.",
    "agree_c_tot_gt_hist_pct": r"Agree (\%)",
    "t_hydro_mean_med": r"$T_{\mathrm{hydro}}$ (GS mo)",
    "t_bio_mean_med": r"$T_{\mathrm{bio}}$ (GS mo)",
    "Model": "ESM / Benchmark",
    "tau_surf_mrsos_mo": r"$\tau_{\mathrm{surf}}$ (\textit{mrsos}, mo)",
    "T_hydro_mrsos_mo": r"$T_{\mathrm{hydro}}$ (\textit{mrsos})",
    "Hydro_Share_mrsos_pct": r"Hyd. Share (\%)",
    "T_bio_mrsos_mo": r"$T_{\mathrm{bio}}$ (\textit{mrsos})",
    "T_bio_Bias_mrsos_pct": r"Bias \textit{mrsos} (\%)",
    "tau_root_mrso_mo": r"$\tau_{\mathrm{root}}$ (\textit{mrso}, mo)",
    "T_hydro_mrso_mo": r"$T_{\mathrm{hydro}}$ (\textit{mrso})",
    "T_bio_mrso_mo": r"$T_{\mathrm{bio}}$ (\textit{mrso})",
    "T_bio_Bias_mrso_pct": r"Bias \textit{mrso} (\%)",
    "Underestimates_T_bio_mrsos": r"Underest.?",
}


def format_table_text(raw: str) -> str:
    """Escape plain table cell text and convert <=, >=, ->, <, > to math mode (zero OT1/T1 artifacts)."""
    s = escape_plain_text(raw)
    s = s.replace("<=", r"$\le$").replace(">=", r"$\ge$").replace("->", r"$\rightarrow$")
    # Convert standalone < and > (not already inside $\le$ / $\ge$ / $\rightarrow$)
    s = re.sub(r"(?<!\$)<(?!\$)", r"$<$", s)
    s = re.sub(r"(?<!\$)>(?!\$)", r"$>$", s)
    return s


def fmt_cell(val) -> str:
    if pd.isna(val):
        return "--"
    if isinstance(val, (float, int)) and not isinstance(val, bool):
        if isinstance(val, int):
            return f"{val:,}"
        fv = float(val)
        if fv != 0.0 and (abs(fv) < 1e-3 or abs(fv) >= 1e5):
            return f"{fv:.2e}"
        return f"{fv:.3f}".rstrip("0").rstrip(".")
    return format_table_text(str(val))


def csv_to_booktabs_tex(
    csv_path: Path,
    out_tex: Path,
    caption: str,
    label: str,
    short_name: str = "",
    landscape: bool = False,
) -> None:
    df = pd.read_csv(csv_path)
    if short_name in STABLE_CURATED_COLS:
        keep = [c for c in STABLE_CURATED_COLS[short_name] if c in df.columns]
        df = df[keep]
    n_cols = len(df.columns)

    if csv_path.name == "main_table1_datasets.csv":
        col_spec = (
            r">{\raggedright\arraybackslash}p{2.1cm}"
            r">{\raggedright\arraybackslash}p{2.7cm}"
            r">{\raggedright\arraybackslash}p{2.8cm}"
            r">{\raggedright\arraybackslash}p{2.4cm}"
            r">{\raggedright\arraybackslash}p{1.6cm}"
            r">{\raggedright\arraybackslash}p{3.4cm}"
        )
        tabcolsep = "5pt"
    elif short_name == "STable1":
        col_spec = (
            r">{\raggedright\arraybackslash}p{4.6cm}"
            r">{\raggedright\arraybackslash}p{2.2cm}"
            r"r"
            r">{\raggedright\arraybackslash}p{6.6cm}"
        )
        tabcolsep = "4pt"
    elif short_name == "STable8":
        col_spec = (
            r">{\raggedright\arraybackslash}p{3.0cm}"
            r">{\raggedright\arraybackslash}p{3.0cm}"
            + "r" * (n_cols - 2)
        )
        tabcolsep = "4pt"
    else:
        # Landscape wide table (25.7 cm usable width on A4 with 2.0 cm margins)
        first_w = "4.2cm" if short_name in ("STable4", "STable7", "STable9") else "2.8cm"
        # Detect leading string columns for clean left-aligned wrapping
        text_cols = []
        for idx, c in enumerate(df.columns):
            if idx < 3 and df[c].dtype == object:
                text_cols.append(idx)
        specs = []
        for idx in range(n_cols):
            if idx == 0:
                specs.append(rf">{{\raggedright\arraybackslash}}p{{{first_w}}}")
            elif idx in text_cols:
                w = "2.6cm" if short_name in ("STable3", "STable5", "STable10") else "2.0cm"
                specs.append(rf">{{\raggedright\arraybackslash}}p{{{w}}}")
            else:
                specs.append("r")
        col_spec = "".join(specs)
        tabcolsep = "2.8pt"

    headers = []
    for c in df.columns:
        h = PUBLICATION_COL_MAP.get(str(c), format_table_text(str(c).replace("_", " ")))
        headers.append(f"\\textbf{{{h}}}")
    header = " & ".join(headers) + r" \\"

    lines = []
    if landscape:
        lines.append(r"\begin{landscape}")
    lines.extend([
        r"\begingroup",
        r"\scriptsize",
        f"\\setlength{{\\tabcolsep}}{{{tabcolsep}}}",
        f"\\begin{{longtable}}{{{col_spec}}}",
        f"\\caption{{{caption}}} \\label{{{label}}} \\\\",
        r"\toprule",
        header,
        r"\midrule",
        r"\endfirsthead",
        r"\toprule",
        header,
        r"\midrule",
        r"\endhead",
        r"\midrule",
        f"\\multicolumn{{{n_cols}}}{{r}}{{\\textit{{Continued on next page}}}} \\\\",
        r"\endfoot",
        r"\bottomrule",
        r"\endlastfoot",
    ])
    for _, row in df.iterrows():
        lines.append(" & ".join(fmt_cell(v) for v in row) + r" \\")
    lines.extend([r"\end{longtable}", r"\endgroup"])
    if landscape:
        lines.append(r"\end{landscape}")
    lines.append("")
    out_tex.parent.mkdir(parents=True, exist_ok=True)
    out_tex.write_text("\n".join(lines), encoding="utf-8")


def parse_figure_legends(md_path: Path, topic_to_key: Dict[str, str]) -> Dict[str, str]:
    text = md_path.read_text(encoding="utf-8")
    blocks = re.split(r"\n(?=\*\*Fig\.\s+\d+)", text)
    out: Dict[str, str] = {}
    for b in blocks:
        m = re.match(r"^\*\*Fig\.\s+(\d+)\s*\|", b.strip())
        if m:
            num = m.group(1)
            body = b.split("\n---")[0].strip()
            # Strip leading "**Fig. N | " because LaTeX \caption adds "Figure N:"
            body = re.sub(r"^\*\*Fig\.\s+\d+\s*\|\s*", "**", body)
            out[f"Fig{num}"] = md_inline_to_latex(" ".join(line.strip() for line in body.splitlines() if line.strip()), topic_to_key)
    return out


def parse_si_captions(si_md_path: Path, topic_to_key: Dict[str, str]) -> Tuple[List[Tuple[str, str]], Dict[str, str], Dict[str, str]]:
    text = si_md_path.read_text(encoding="utf-8")
    # Notes 1-5
    notes_sec = text.split("## Supplementary Notes")[1].split("## Supplementary Figures")[0]
    notes: List[Tuple[str, str]] = []
    for blk in re.split(r"\n(?=### Supplementary Note )", notes_sec.strip()):
        lines = blk.strip().splitlines()
        if not lines or not lines[0].startswith("### "):
            continue
        title = md_inline_to_latex(lines[0][4:].strip(), topic_to_key)
        body = md_section_to_latex("\n".join(lines[1:]), topic_to_key, strip_top_h1=False)
        notes.append((title, body))

    # SFigs 1-18
    sfig_sec = text.split("## Supplementary Figures")[1].split("## Supplementary Tables")[0]
    sfig_caps: Dict[str, str] = {}
    for ln in sfig_sec.splitlines():
        m = re.match(r"^-\s+\*\*Supplementary Fig\.\s+(\d+)\s*\|\s*(.*)$", ln.strip())
        if m:
            sfig_caps[f"SFig{m.group(1)}"] = md_inline_to_latex("**" + m.group(2), topic_to_key)

    # STables 1-13 (strip ALL trailing internal CSV filenames like "(STable2_...csv)" or "(outputs/tables/...csv)")
    stab_sec = text.split("## Supplementary Tables")[1]
    stab_caps: Dict[str, str] = {}
    for ln in stab_sec.splitlines():
        m = re.match(r"^-\s+\*\*Supplementary Table\s+(\d+)\s*\|\s*(.*)$", ln.strip())
        if m:
            raw_cap = m.group(2)
            # Strip "; `STable...csv`)" or " (`...csv`)" at end of caption
            raw_cap = re.sub(r"\s*;\s*`?[^);]*\.csv`?\)\s*\.?$", ").", raw_cap).strip()
            raw_cap = re.sub(r"\s*\(`?[^)]*\.csv`?\)\s*\.?$", ".", raw_cap).strip()
            stab_caps[f"STable{m.group(1)}"] = md_inline_to_latex("**" + raw_cap, topic_to_key)

    return notes, sfig_caps, stab_caps


def validate_latex(tex_path: Path, valid_bib_keys: set) -> List[str]:
    issues: List[str] = []
    txt = tex_path.read_text(encoding="utf-8")
    # 1. Brace balance
    depth = 0
    for ch in txt:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                issues.append(f"{tex_path.name}: Negative brace depth!")
                break
    if depth != 0:
        issues.append(f"{tex_path.name}: Unbalanced braces (final depth={depth})!")

    # 2. Verify all \includegraphics and \input paths exist
    for m in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", txt):
        p = tex_path.parent / m.group(1)
        if not p.exists():
            issues.append(f"{tex_path.name}: Missing figure {m.group(1)}")
    for m in re.finditer(r"\\input\{([^}]+)\}", txt):
        p = tex_path.parent / m.group(1)
        if not p.exists():
            issues.append(f"{tex_path.name}: Missing input {m.group(1)}")

    # 3. Verify all \cite keys exist in references.bib
    for m in re.finditer(r"\\cite\{([^}]+)\}", txt):
        for k in m.group(1).split(","):
            k = k.strip()
            if k and k not in valid_bib_keys:
                issues.append(f"{tex_path.name}: Unknown cite key {k}")

    return issues


def main() -> int:
    # Preserve verified Crossref references.bib if already populated
    verified_bib_backup = None
    existing_bib = LATEX_DIR / "references.bib"
    if existing_bib.exists():
        btxt = existing_bib.read_text(encoding="utf-8")
        if "Placeholder" not in btxt and "REPLACE WITH VERIFIED" not in btxt:
            verified_bib_backup = btxt

    # Clean & create latex_submission structure
    if LATEX_DIR.exists():
        shutil.rmtree(LATEX_DIR)
    (LATEX_DIR / "figures" / "main").mkdir(parents=True, exist_ok=True)
    (LATEX_DIR / "figures" / "si").mkdir(parents=True, exist_ok=True)
    (LATEX_DIR / "tables" / "si").mkdir(parents=True, exist_ok=True)

    # 1. Extract citations & preserve/build references.bib
    scan_files = [
        MS_DIR / "02_Introduction.md",
        MS_DIR / "03_Results.md",
        MS_DIR / "04_Discussion.md",
        MS_DIR / "05_Methods.md",
        MS_DIR / "07_Supplementary_Information.md",
    ]
    topic_to_key, cit_df = extract_citations(scan_files)
    cit_csv = MS_DIR / "citations_needed.csv"
    cit_df.to_csv(cit_csv, index=False)
    if verified_bib_backup is not None:
        (LATEX_DIR / "references.bib").write_text(verified_bib_backup, encoding="utf-8")
        print(f"Preserved verified Crossref references.bib ({len(cit_df)} entries)")
    else:
        write_placeholder_bib(cit_df, LATEX_DIR / "references.bib")
        print(f"Extracted {len(cit_df)} unique citation placeholders -> {cit_csv.name} & references.bib")

    # 2. Copy Main & SI Figure PDFs
    for short, fname in MAIN_FIGS:
        shutil.copy2(FIG_MAIN_SRC / fname, LATEX_DIR / "figures" / "main" / f"{short}.pdf")
    for short, fname in SI_FIGS:
        shutil.copy2(FIG_SI_SRC / fname, LATEX_DIR / "figures" / "si" / f"{short}.pdf")

    # 3. Parse captions & convert Table 1 + STables 1-12 to booktabs/longtable .tex
    fig_caps = parse_figure_legends(MS_DIR / "06_Figure_Legends.md", topic_to_key)
    si_notes, sfig_caps, stab_caps = parse_si_captions(MS_DIR / "07_Supplementary_Information.md", topic_to_key)

    csv_to_booktabs_tex(
        TAB_SRC / "main_table1_datasets.csv",
        LATEX_DIR / "tables" / "Table1.tex",
        r"\textbf{Summary of multi-source observational, reanalysis, satellite, and CMIP6 Earth System Model datasets used in this study.}",
        "tab:datasets",
        short_name="Table1",
        landscape=False,
    )
    for short, fname in SI_TABLES:
        cap = stab_caps.get(short, f"\\textbf{{{short}}}")
        csv_to_booktabs_tex(
            TAB_SI_SRC / fname,
            LATEX_DIR / "tables" / "si" / f"{short}.tex",
            cap,
            f"tab:{short.lower()}",
            short_name=short,
            landscape=(short in LANDSCAPE_TABLES),
        )

    def _nature_cite_punct(s: str) -> str:
        # Move trailing punctuation immediately after \cite{...} to before \cite{...} (Nature style; prevents ", ," with natbib super)
        return re.sub(r"\s*(\\cite\{[^}]+\})([.,;:])", r"\2\1", s)

    # 4. Assemble main.tex (placing Fig1..Fig7 right after their respective Results subsections!)
    ta_txt = (MS_DIR / "01_Title_Abstract.md").read_text(encoding="utf-8")
    title_str = ta_txt.split("# Title")[1].split("# Abstract")[0].strip()
    abs_str = _nature_cite_punct(md_section_to_latex(ta_txt.split("# Abstract")[1].strip(), topic_to_key, strip_top_h1=False))
    intro_tex = _nature_cite_punct(md_section_to_latex((MS_DIR / "02_Introduction.md").read_text(encoding="utf-8"), topic_to_key))
    disc_tex = _nature_cite_punct(md_section_to_latex((MS_DIR / "04_Discussion.md").read_text(encoding="utf-8"), topic_to_key))
    meth_tex = _nature_cite_punct(md_section_to_latex((MS_DIR / "05_Methods.md").read_text(encoding="utf-8"), topic_to_key))

    # Interleave Fig1..Fig7 inside Results after each of the 7 subsections
    res_raw = (MS_DIR / "03_Results.md").read_text(encoding="utf-8")
    res_chunks = re.split(r"\n(?=## )", res_raw.split("# Results", 1)[1].strip())
    res_parts = []
    for idx, chunk in enumerate(res_chunks, start=1):
        res_parts.append(_nature_cite_punct(md_section_to_latex(chunk, topic_to_key, strip_top_h1=False)))
        if idx <= 7:
            fkey = f"Fig{idx}"
            res_parts.append(
                f"\\begin{{figure}}[htbp]\n"
                f"  \\centering\n"
                f"  \\includegraphics[width=\\textwidth]{{figures/main/{fkey}.pdf}}\n"
                f"  \\caption{{{fig_caps[fkey]}}}\n"
                f"  \\label{{fig:{fkey.lower()}}}\n"
                f"\\end{{figure}}\n"
            )
    results_tex = "\n".join(res_parts)

    main_tex = rf"""\documentclass[11pt,a4paper]{{article}}
\usepackage[T1]{{fontenc}}
\usepackage[margin=2.2cm]{{geometry}}
\usepackage{{amsmath,amssymb}}
\usepackage{{graphicx}}
\usepackage{{array,booktabs,longtable}}
\usepackage{{lineno}}
\usepackage{{setspace}}
\usepackage[super,sort&compress,comma]{{natbib}}
\usepackage{{xcolor}}
\usepackage[colorlinks=true,linkcolor=blue!50!black,citecolor=blue!50!black,urlcolor=blue!50!black]{{hyperref}}

\onehalfspacing
\linenumbers

\title{{\textbf{{{escape_plain_text(title_str)}}}}}
\author{{
  First Author$^{{1,*}}$, Second Author$^{{1,2}}$, and Senior Author$^{{1,*}}$ \\[4pt]
  \small $^{{1}}$Department / Institution Placeholder, City, Country \\
  \small $^{{2}}$Collaborating Institution Placeholder, City, Country \\
  \small $^*$Corresponding author(s): \texttt{{corresponding.author@institution.edu}}
}}
\date{{}}

\begin{{document}}
\maketitle

\begin{{abstract}}
\noindent {abs_str.strip()}
\end{{abstract}}

\section*{{Introduction}}
{intro_tex}

\section*{{Results}}
{results_tex}

\section*{{Discussion}}
{disc_tex}

\section*{{Methods}}
{meth_tex}

\input{{tables/Table1.tex}}

\section*{{Acknowledgements}}
We acknowledge the Copernicus Climate Change Service (ERA5-Land), the GLEAM team (v4.3a), the Global Ecology Group (GOSIF GPP v2), NASA LP DAAC (MODIS), ISRIC (SoilGrids v2.0), and the Pangeo CMIP6 cloud archive for open access to datasets. Funding acknowledgements to be added prior to submission.

\section*{{Author contributions}}
Author contributions to be finalized prior to submission.

\section*{{Competing interests}}
The authors declare no competing interests.

\bibliographystyle{{unsrtnat}}
\bibliography{{references}}

\end{{document}}
"""
    (LATEX_DIR / "main.tex").write_text(main_tex, encoding="utf-8")

    # 5. Assemble standalone si.tex
    si_note_blocks = []
    for n_title, n_body in si_notes:
        si_note_blocks.append(f"\\subsection*{{{n_title}}}\n\\addcontentsline{{toc}}{{subsection}}{{{n_title}}}\n{n_body}")

    si_fig_blocks = []
    for short, _ in SI_FIGS:
        si_fig_blocks.append(
            f"\\begin{{figure}}[htbp]\n"
            f"  \\centering\n"
            f"  \\includegraphics[width=0.96\\textwidth]{{figures/si/{short}.pdf}}\n"
            f"  \\caption{{{sfig_caps[short]}}}\n"
            f"  \\label{{fig:{short.lower()}}}\n"
            f"\\end{{figure}}\n\\clearpage\n"
        )

    si_tab_blocks = []
    for short, _ in SI_TABLES:
        if short in LANDSCAPE_TABLES:
            si_tab_blocks.append(f"\\input{{tables/si/{short}.tex}}\n")
        else:
            si_tab_blocks.append(f"\\input{{tables/si/{short}.tex}}\n\\clearpage\n")

    si_tex = rf"""\documentclass[11pt,a4paper]{{article}}
\usepackage[T1]{{fontenc}}
\usepackage[margin=2.0cm]{{geometry}}
\usepackage{{amsmath,amssymb}}
\usepackage{{graphicx}}
\usepackage{{array,booktabs,longtable}}
\usepackage{{pdflscape}}
\usepackage{{lineno}}
\usepackage{{setspace}}
\usepackage[super,sort&compress,comma]{{natbib}}
\usepackage{{xcolor}}
\usepackage[colorlinks=true,linkcolor=blue!50!black,citecolor=blue!50!black,urlcolor=blue!50!black]{{hyperref}}

\onehalfspacing
\renewcommand{{\figurename}}{{Supplementary Fig.}}
\renewcommand{{\tablename}}{{Supplementary Table}}

\title{{\textbf{{Supplementary Information for:}}\\[6pt]
{escape_plain_text(title_str)}}}
\author{{First Author$^{{1,*}}$, Second Author$^{{1,2}}$, and Senior Author$^{{1,*}}$}}
\date{{}}

\begin{{document}}
\maketitle
\tableofcontents
\clearpage

\section*{{Supplementary Notes}}
\addcontentsline{{toc}}{{section}}{{Supplementary Notes}}
{"".join(si_note_blocks)}
\clearpage

\section*{{Supplementary Figures}}
\addcontentsline{{toc}}{{section}}{{Supplementary Figures}}
{"".join(si_fig_blocks)}

\section*{{Supplementary Tables}}
\addcontentsline{{toc}}{{section}}{{Supplementary Tables}}
{"".join(si_tab_blocks)}

\end{{document}}
"""
    (LATEX_DIR / "si.tex").write_text(si_tex, encoding="utf-8")

    # 6. Validate main.tex and si.tex
    valid_keys = set(cit_df["cite_key"])
    issues = validate_latex(LATEX_DIR / "main.tex", valid_keys) + validate_latex(LATEX_DIR / "si.tex", valid_keys)
    if issues:
        print("VALIDATION ISSUES FOUND:")
        for iss in issues:
            print("  -", iss)
        return 1
    print("LaTeX static validation PASSED cleanly (0 brace/path/cite issues)!")

    # 7. Package into outputs/latex_submission_overleaf.zip
    ZIP_OUT.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP_OUT, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(LATEX_DIR.rglob("*")):
            if p.is_file():
                zf.write(p, arcname=p.relative_to(LATEX_DIR))
    print(f"Packaged Overleaf ZIP: {ZIP_OUT} ({ZIP_OUT.stat().st_size / (1024 * 1024):.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
