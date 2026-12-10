#!/usr/bin/env python3
"""
Generate Supplementary Tables STable14..STable16 (P0 & P1 Methodological Audits)
and refresh STable13 markdown with unified T_resid terminology under outputs/tables/si/.

Outputs:
  - outputs/tables/si/STable13_cmip6_mrsos_depth_control.md (refreshed)
  - outputs/tables/si/STable14_sample_survival_sustained_audit.csv & .md
  - outputs/tables/si/STable15_fire_and_multiproduct_audit.csv & .md
  - outputs/tables/si/STable16_cmip6_depth_family_audit.csv & .md
"""

from __future__ import annotations

from pathlib import Path
import sys
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_si_tables_batch12 import save_si_table  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
AUDIT_P0 = PROJECT_ROOT / "outputs" / "audit_p0"
AUDIT_P1 = PROJECT_ROOT / "outputs" / "audit_p1"
SI_TABLE_DIR = PROJECT_ROOT / "outputs" / "tables" / "si"


def main() -> int:
    # Refresh STable 13 markdown from updated T_resid CSV
    st13 = pd.read_csv(SI_TABLE_DIR / "STable13_cmip6_mrsos_depth_control.csv")
    save_si_table(
        st13,
        "STable13_cmip6_mrsos_depth_control",
        "Supplementary Table 13 | CMIP6 unified 0–10 cm surface soil moisture (mrsos) vs. total-column (mrso) post-rewetting residual lag (T_resid) control (2000–2024)",
    )

    # STable 14: Sample-size thresholds (N>=5,6,8,10), Kaplan-Meier survival analysis & sustained recovery (K=1,2,3)
    s2 = pd.read_csv(AUDIT_P0 / "stage2_p90_sample_censoring_audit.csv")
    s2_sel = s2[
        ((s2["audit_group"] == "SampleSize_Threshold") & (s2["target"] == "sev_rec_p90"))
        | ((s2["audit_group"] == "RightCensoring_Survival") & (s2["spec"].isin([
            "Orig_Cap24_P90", "KM_Survival_P90_Cap24", "KM_Survival_P90_Strict", "Uncensored_Only_P90",
            "Orig_Cap24_P75", "KM_Survival_P75", "KM_Survival_RMST24",
        ])))
        | (s2["audit_group"] == "EventLevel_NonParametric")
    ].copy()
    s2_out = pd.DataFrame({
        "Section": s2_sel["audit_group"],
        "Specification": s2_sel["spec"],
        "Covariates": s2_sel["covariates"],
        "Target": s2_sel["target"],
        "N": s2_sel["n"],
        "N_Clusters_5deg": s2_sel["n_cl5"],
        "Slope_or_OR": s2_sel["coef"],
        "SE_cl5": s2_sel["se_cl5"],
        "P_cl5": s2_sel["p_cl5"],
        "CI95_lo": s2_sel["boot_ci95_lo"],
        "CI95_hi": s2_sel["boot_ci95_hi"],
        "Dedup_C_tot_PgC": pd.NA,
        "PostDrought_Share_pct": pd.NA,
    })

    sust = pd.read_csv(AUDIT_P1 / "p1_sustained_recovery_sensitivity.csv")
    sust_out = pd.DataFrame({
        "Section": "Sustained_Recovery_P1_1",
        "Specification": sust["standard"] + " (K=" + sust["k_consec_gs_months"].astype(str) + " GS mo)",
        "Covariates": sust["covariates"],
        "Target": "sev_rec_p90",
        "N": sust["n_pix"],
        "N_Clusters_5deg": sust["n_cl5"],
        "Slope_or_OR": sust["b_p90"],
        "SE_cl5": sust["se_p90_cl5"],
        "P_cl5": sust["p_p90_cl5"],
        "CI95_lo": sust["b_p90"] - 1.96 * sust["se_p90_cl5"],
        "CI95_hi": sust["b_p90"] + 1.96 * sust["se_p90_cl5"],
        "Dedup_C_tot_PgC": sust["c_tot_dedup_PgC"],
        "PostDrought_Share_pct": sust["legacy_share_dedup_pct"],
    })
    st14 = pd.concat([s2_out, sust_out], ignore_index=True)
    save_si_table(
        st14,
        "STable14_sample_survival_sustained_audit",
        "Supplementary Table 14 | Sample-size threshold, Kaplan–Meier right-censoring survival analysis, event-level quantile/logit models, and sustained-recovery sensitivity (K = 1–3 GS mo)",
    )

    # STable 15: MODIS MCD64A1 wildfire disturbance controls & multi-product soil moisture validation (GLDAS-2.1, SMAP L4, ERA5-Land)
    fire = pd.read_csv(AUDIT_P1 / "p1_fire_disturbance_control.csv")
    fire_out = pd.DataFrame({
        "Section": "MODIS_Fire_Control",
        "Category": fire["control"],
        "Domain_or_Stratum": fire["domain"],
        "Spec_or_Pair": fire["covariates"],
        "N": fire["n_pix"],
        "Metric_1_Label": "b_P90",
        "Metric_1_Val": fire["b_p90"],
        "Metric_1_SE_or_r": fire["se_p90"],
        "Metric_1_P": fire["p_p90"],
        "Metric_2_Label": "b_res",
        "Metric_2_Val": fire["b_res"],
        "Metric_2_P": fire["p_res"],
    })

    corr = pd.read_csv(AUDIT_P1 / "p1_gldas_smap_vs_gleam_corr.csv")
    corr_sel = corr[
        (corr["stratum_type"].isin(["Domain", "Aridity_Zone", "PFT"]))
        & (corr["pair"].isin(["GLDAS21_RootMoist_vs_GLEAM", "GLDAS21_SM0_100cm_vs_GLEAM", "SMAP_L4_1524_vs_GLEAM_1524"]))
    ].copy()
    corr_out = pd.DataFrame({
        "Section": "MultiProduct_SM_Corr",
        "Category": corr_sel["stratum_type"],
        "Domain_or_Stratum": corr_sel["stratum"],
        "Spec_or_Pair": corr_sel["pair"],
        "N": corr_sel["n"],
        "Metric_1_Label": "Spearman_rho",
        "Metric_1_Val": corr_sel["spearman_rho"],
        "Metric_1_SE_or_r": corr_sel["log10_r"],
        "Metric_1_P": corr_sel["spearman_p"],
        "Metric_2_Label": "Bias_med_mo",
        "Metric_2_Val": corr_sel["bias_med"],
        "Metric_2_P": pd.NA,
    })

    era5_corr = pd.read_csv(AUDIT_P0 / "stage3_gleam_vs_era5_dryland_corr.csv")
    era5_sel = era5_corr[
        (era5_corr["pair"] == "GLEAM_SMrz_vs_ERA5_root")
        & (era5_corr["stratum_type"].isin(["Domain", "Aridity_Zone", "PFT"]))
    ].copy()
    era5_out = pd.DataFrame({
        "Section": "MultiProduct_SM_Corr",
        "Category": era5_sel["stratum_type"],
        "Domain_or_Stratum": era5_sel["stratum"],
        "Spec_or_Pair": "ERA5Land_0_100cm_vs_GLEAM",
        "N": era5_sel["n"],
        "Metric_1_Label": "Spearman_rho",
        "Metric_1_Val": era5_sel["spearman_rho"],
        "Metric_1_SE_or_r": era5_sel["log10_r"],
        "Metric_1_P": era5_sel["spearman_p"],
        "Metric_2_Label": "Bias_med_mo",
        "Metric_2_Val": era5_sel["bias_b_minus_a_med"],
        "Metric_2_P": pd.NA,
    })

    st15 = pd.concat([fire_out, corr_out, era5_out], ignore_index=True)
    save_si_table(
        st15,
        "STable15_fire_and_multiproduct_audit",
        "Supplementary Table 15 | MODIS MCD64A1 wildfire disturbance controls and multi-product root-zone soil moisture cross-validation (GLDAS-2.1, SMAP L4, ERA5-Land vs. GLEAM v4.3a)",
    )

    # STable 16: CMIP6 0-100 cm mrsol physical depth matching & 8-family non-independence weighting
    st16 = pd.read_csv(AUDIT_P1 / "p1_cmip6_depth_and_family_audit.csv")
    save_si_table(
        st16,
        "STable16_cmip6_depth_family_audit",
        "Supplementary Table 16 | CMIP6 0–100 cm layered soil moisture (mrsol) physical depth control and 8-family non-independence weighting audit (deduplicated GPP deficit & T_resid)",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
