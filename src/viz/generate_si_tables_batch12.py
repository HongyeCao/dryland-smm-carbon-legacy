#!/usr/bin/env python3
"""
Generate Supplementary Tables STable1..STable6 (Sub-batch 4B-1 & 4B-2)
in both .csv and .md formats under outputs/tables/si/.
"""

from __future__ import annotations

from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
SI_TABLE_DIR = TABLE_DIR / "si"


def df_to_markdown(df: pd.DataFrame, title: str) -> str:
    cols = list(df.columns)
    lines = [f"# {title}", "", "| " + " | ".join(str(c) for c in cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        vals = []
        for v in row:
            if pd.isna(v):
                vals.append("—")
            elif isinstance(v, float):
                if abs(v) != 0 and (abs(v) < 1e-3 or abs(v) >= 1e5):
                    vals.append(f"{v:.2e}")
                else:
                    vals.append(f"{v:.4f}".rstrip("0").rstrip("."))
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    lines.append("")
    return "\n".join(lines)


def save_si_table(df: pd.DataFrame, stem: str, title: str) -> None:
    SI_TABLE_DIR.mkdir(parents=True, exist_ok=True)
    csv_p = SI_TABLE_DIR / f"{stem}.csv"
    md_p = SI_TABLE_DIR / f"{stem}.md"
    df.to_csv(csv_p, index=False)
    md_p.write_text(df_to_markdown(df, title), encoding="utf-8")
    print(f"Saved: {csv_p.name} & {md_p.name} ({len(df)} rows)")


def main() -> int:
    # STable 1: Global Domain, Pixel Counts & Alignment Summary
    st1 = pd.DataFrame([
        {"Domain / Filter": "Global 0.25° Grid (60°S–75°N)", "Resolution": "540 × 1440", "N_Pixels": 777600, "Area_Share_or_Notes": "Common window: 2000-03 to 2024-12 (298 mo)"},
        {"Domain / Filter": "Valid Terrestrial Land (AI_oudin finite)", "Resolution": "0.25°", "N_Pixels": 248573, "Area_Share_or_Notes": "100% of valid land domain"},
        {"Domain / Filter": "UNEP-Compatible Drylands (AI_oudin < 0.65)", "Resolution": "0.25°", "N_Pixels": 76837, "Area_Share_or_Notes": "30.91% pixel count; 36.89% cosine-lat area-weighted"},
        {"Domain / Filter": "Global Vegetated Land (GPP >= 150 g C m-2 yr-1)", "Resolution": "0.25°", "N_Pixels": 203535, "Area_Share_or_Notes": "Excludes bare desert & permanent ice"},
        {"Domain / Filter": "UNEP Dryland Vegetated (AI < 0.65 & GPP >= 150)", "Resolution": "0.25°", "N_Pixels": 46858, "Area_Share_or_Notes": "Arid: 11,547 | Semi-arid: 22,812 | Dry sub-humid: 12,499"},
        {"Domain / Filter": "UNEP Pure Natural Drylands (crop_pct <= 20%)", "Resolution": "0.25°", "N_Pixels": 39927, "Area_Share_or_Notes": "36,113 pixels with valid GLEAM tau & severe droughts"},
        {"Domain / Filter": "Strict Pristine Drylands (crop_pct == 0%)", "Resolution": "0.25°", "N_Pixels": 23868, "Area_Share_or_Notes": "Zero-cropland sensitivity benchmark"},
        {"Domain / Filter": "Pure-Optical MODIS NIRv Valid Drylands", "Resolution": "0.25°", "N_Pixels": 36036, "Area_Share_or_Notes": "298 monthly bands (2000-03 to 2024-12)"},
    ])
    save_si_table(st1, "STable1_global_domain_summary", "Supplementary Table 1 | Global domain, alignment, and pixel-count summary (0.25°)")

    # STable 2: Permafrost Convergence & Multi-Lag Decay Consistency
    st2 = pd.read_csv(TABLE_DIR / "phase2b1_permafrost_convergence.csv")
    save_si_table(st2, "STable2_permafrost_convergence", "Supplementary Table 2 | ERA5-Land vs. GLEAM v4.3a permafrost-masking convergence")

    # STable 3: SoilGrids Texture Control & MODIS NIRv Spatial-Cluster Regressions
    st3 = pd.read_csv(TABLE_DIR / "phase3b1_soil_and_nirv_checks.csv")
    save_si_table(st3, "STable3_soilgrids_nirv_cluster_regressions", "Supplementary Table 3 | SoilGrids texture control and MODIS NIRv 5°×5° spatial-cluster regressions")

    # STable 4: Multi-Dimensional Sensitivity Matrix (7 Specs, 5x5 deg Cluster SEs)
    st4 = pd.read_csv(TABLE_DIR / "phase3b2_sensitivity_matrix.csv")
    save_si_table(st4, "STable4_sensitivity_matrix", "Supplementary Table 4 | Multi-dimensional sensitivity matrix (drought/recovery thresholds, cropland masks, aridity definitions)")

    # STable 5: Full GLEAM Aridity x PFT Stratification
    st5 = pd.read_csv(TABLE_DIR / "phase2b1_gleam_aridity_pft_stratification.csv")
    save_si_table(st5, "STable5_gleam_aridity_pft_stratification", "Supplementary Table 5 | GLEAM Aridity × Natural PFT stratification with 2°×2° and 5°×5° cluster SEs")

    # STable 6: Deduplicated Cumulative GPP Deficit Ledger across SMM Regimes
    c_led = pd.read_csv(TABLE_DIR / "phase2b2_carbon_ledger_pgc.csv")
    save_si_table(c_led, "STable6_physical_carbon_ledger", "Supplementary Table 6 | Deduplicated cumulative GPP deficit ledger across soil moisture memory regimes (2000–2024)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
