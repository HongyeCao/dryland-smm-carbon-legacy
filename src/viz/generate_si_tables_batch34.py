#!/usr/bin/env python3
"""
Generate Supplementary Tables STable7..STable12 (Sub-batch 4B-3 & 4B-4)
in both .csv and .md formats under outputs/tables/si/.
"""

from __future__ import annotations

from pathlib import Path
import sys
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_si_tables_batch12 import save_si_table  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"


def main() -> int:
    # STable 7: 6 Canonical Global Dryland Regions Complete Observational Summary (0.25 deg)
    st7 = pd.read_csv(TABLE_DIR / "phase3b2_regional_obs_summary.csv")
    save_si_table(st7, "STable7_regional_obs_summary", "Supplementary Table 7 | Six canonical global dryland regions observational summary (0.25°, 2000–2024 & 1980–2024)")

    # STable 8: 45-yr Evolution + SEM Direct/Indirect/Total Path Table
    st8 = pd.read_csv(TABLE_DIR / "phase2b3_sem_path_effects.csv")
    save_si_table(st8, "STable8_sem_path_effects", "Supplementary Table 8 | Standardized SEM direct, indirect, and total path effects (2°×2° spatial-cluster SEs)")

    # STable 9: CMIP6 10-ESM Historical Bias Diagnosis (OBS 1.0 deg vs. MME 2000-2024)
    st9 = pd.read_csv(TABLE_DIR / "phase3_cmip6_bias_diagnosis.csv")
    save_si_table(st9, "STable9_cmip6_bias_diagnosis", "Supplementary Table 9 | CMIP6 10-ESM historical bias diagnosis against 1.0° observational benchmark (2000–2024)")

    # STable 10: Leave-One-Model-Out (LOMO) Cross-Validation & Dynamic Dryland Mask Comparison
    lomo = pd.read_csv(TABLE_DIR / "phase3b3_cmip6_lomo.csv")
    save_si_table(lomo, "STable10_cmip6_lomo_validation", "Supplementary Table 10 | Leave-one-model-out (LOMO) cross-validation stability of CMIP6 MME projections")

    # STable 11: Six Canonical Dryland Regions Full CMIP6 Projections (42 rows)
    st11 = pd.read_csv(TABLE_DIR / "phase3b3_regional_cmip6_summary.csv")
    save_si_table(st11, "STable11_regional_cmip6_projections", "Supplementary Table 11 | Six canonical global dryland regions CMIP6 historical & 21st-century projections")

    # STable 12: Expanded 15-ESM CMIP6 NPP Independent Validation Summary + Fixed vs Dynamic Mask
    st12 = pd.read_csv(TABLE_DIR / "phase3b4_cmip6_npp16_summary.csv")
    save_si_table(st12, "STable12_cmip6_npp15_validation", "Supplementary Table 12 | Expanded 15-ESM CMIP6 NPP paired validation across historical, SSP2-4.5, and SSP5-8.5")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
