# Supplementary Table 14 | Sample-size threshold, Kaplan–Meier right-censoring survival analysis, event-level quantile/logit models, and sustained-recovery sensitivity (K = 1–3 GS mo)

| Section | Specification | Covariates | Target | N | N_Clusters_5deg | Slope_or_OR | SE_cl5 | P_cl5 | CI95_lo | CI95_hi | Dedup_C_tot_PgC | PostDrought_Share_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SampleSize_Threshold | All_N>=1 (Baseline) | 5Cov_ClimDrought | sev_rec_p90 | 36113 | 346 | 0.2696 | 0.0556 | 1.22e-06 | 0.1567 | 0.3744 | — | — |
| SampleSize_Threshold | All_N>=1 (Baseline) | 7Cov_PlusSoilGrids | sev_rec_p90 | 36112 | 346 | 0.233 | 0.0515 | 6.11e-06 | 0.1296 | 0.3276 | — | — |
| SampleSize_Threshold | N_events>=5 | 5Cov_ClimDrought | sev_rec_p90 | 27758 | 334 | 0.3308 | 0.056 | 3.42e-09 | 0.2209 | 0.4449 | — | — |
| SampleSize_Threshold | N_events>=5 | 7Cov_PlusSoilGrids | sev_rec_p90 | 27758 | 334 | 0.2988 | 0.051 | 4.72e-09 | 0.192 | 0.4041 | — | — |
| SampleSize_Threshold | N_events>=6 | 5Cov_ClimDrought | sev_rec_p90 | 24431 | 329 | 0.3341 | 0.0597 | 2.15e-08 | 0.2197 | 0.4592 | — | — |
| SampleSize_Threshold | N_events>=6 | 7Cov_PlusSoilGrids | sev_rec_p90 | 24431 | 329 | 0.3049 | 0.0543 | 2.02e-08 | 0.2032 | 0.4104 | — | — |
| SampleSize_Threshold | N_events>=8 | 5Cov_ClimDrought | sev_rec_p90 | 17370 | 306 | 0.3421 | 0.0663 | 2.49e-07 | 0.2084 | 0.4682 | — | — |
| SampleSize_Threshold | N_events>=8 | 7Cov_PlusSoilGrids | sev_rec_p90 | 17370 | 306 | 0.3184 | 0.0612 | 1.95e-07 | 0.1949 | 0.4286 | — | — |
| SampleSize_Threshold | N_events>=10 | 5Cov_ClimDrought | sev_rec_p90 | 10842 | 257 | 0.305 | 0.0765 | 6.67e-05 | 0.1428 | 0.4543 | — | — |
| SampleSize_Threshold | N_events>=10 | 7Cov_PlusSoilGrids | sev_rec_p90 | 10842 | 257 | 0.2861 | 0.0735 | 9.86e-05 | 0.1348 | 0.4339 | — | — |
| RightCensoring_Survival | Orig_Cap24_P75 | 5Cov_ClimDrought | sev_rec_p75 | 36113 | 346 | 0.2169 | 0.0475 | 5.04e-06 | 0.1285 | 0.3124 | — | — |
| RightCensoring_Survival | Orig_Cap24_P75 | 7Cov_PlusSoilGrids | sev_rec_p75 | 36112 | 346 | 0.1869 | 0.042 | 8.80e-06 | 0.1091 | 0.2704 | — | — |
| RightCensoring_Survival | KM_Survival_P75 | 5Cov_ClimDrought | km_p75 | 36113 | 346 | 0.2514 | 0.0467 | 7.47e-08 | 0.1648 | 0.3418 | — | — |
| RightCensoring_Survival | KM_Survival_P75 | 7Cov_PlusSoilGrids | km_p75 | 36112 | 346 | 0.2235 | 0.0416 | 7.66e-08 | 0.1458 | 0.303 | — | — |
| RightCensoring_Survival | Orig_Cap24_P90 | 5Cov_ClimDrought | sev_rec_p90 | 36113 | 346 | 0.2696 | 0.0556 | 1.22e-06 | 0.1567 | 0.3744 | — | — |
| RightCensoring_Survival | Orig_Cap24_P90 | 7Cov_PlusSoilGrids | sev_rec_p90 | 36112 | 346 | 0.233 | 0.0515 | 6.11e-06 | 0.1296 | 0.3276 | — | — |
| RightCensoring_Survival | KM_Survival_P90_Cap24 | 5Cov_ClimDrought | km_p90_cap | 36113 | 346 | 0.3279 | 0.0585 | 2.03e-08 | 0.2035 | 0.4297 | — | — |
| RightCensoring_Survival | KM_Survival_P90_Cap24 | 7Cov_PlusSoilGrids | km_p90_cap | 36112 | 346 | 0.2903 | 0.0571 | 3.65e-07 | 0.1682 | 0.3959 | — | — |
| RightCensoring_Survival | KM_Survival_P90_Strict | 5Cov_ClimDrought | km_p90_strict | 32460 | 343 | 0.1848 | 0.0439 | 2.54e-05 | 0.0906 | 0.2717 | — | — |
| RightCensoring_Survival | KM_Survival_P90_Strict | 7Cov_PlusSoilGrids | km_p90_strict | 32459 | 343 | 0.1512 | 0.0434 | 4.87e-04 | 0.0615 | 0.2339 | — | — |
| RightCensoring_Survival | Uncensored_Only_P90 | 5Cov_ClimDrought | unc_rec_p90 | 36072 | 346 | 0.1869 | 0.0414 | 6.26e-06 | 0.1017 | 0.2713 | — | — |
| RightCensoring_Survival | Uncensored_Only_P90 | 7Cov_PlusSoilGrids | unc_rec_p90 | 36071 | 346 | 0.152 | 0.0375 | 4.96e-05 | 0.0721 | 0.225 | — | — |
| RightCensoring_Survival | KM_Survival_RMST24 | 5Cov_ClimDrought | km_rmst | 36113 | 346 | 0.1529 | 0.0282 | 6.12e-08 | 0.1016 | 0.2088 | — | — |
| RightCensoring_Survival | KM_Survival_RMST24 | 7Cov_PlusSoilGrids | km_rmst | 36112 | 346 | 0.1354 | 0.025 | 6.33e-08 | 0.089 | 0.1846 | — | — |
| Sustained_Recovery_P1_1 | Baseline_K1_1mo (K=1 GS mo) | 5Cov_ClimDrought | sev_rec_p90 | 36113 | 346 | 0.2696 | 0.0556 | 1.22e-06 | 0.1607 | 0.3784 | 14.6467 | 26.8791 |
| Sustained_Recovery_P1_1 | Baseline_K1_1mo (K=1 GS mo) | 7Cov_PlusSoilGrids | sev_rec_p90 | 36112 | 346 | 0.233 | 0.0515 | 6.11e-06 | 0.132 | 0.334 | 14.6467 | 26.8791 |
| Sustained_Recovery_P1_1 | StandardA_K2_2mo (K=2 GS mo) | 5Cov_ClimDrought | sev_rec_p90 | 36113 | 346 | 0.2313 | 0.0587 | 8.10e-05 | 0.1163 | 0.3463 | 16.1129 | 33.5327 |
| Sustained_Recovery_P1_1 | StandardA_K2_2mo (K=2 GS mo) | 7Cov_PlusSoilGrids | sev_rec_p90 | 36112 | 346 | 0.1804 | 0.057 | 0.0016 | 0.0686 | 0.2921 | 16.1129 | 33.5327 |
| Sustained_Recovery_P1_1 | StandardB_K3_3mo (K=3 GS mo) | 5Cov_ClimDrought | sev_rec_p90 | 36113 | 346 | 0.1432 | 0.0539 | 0.0079 | 0.0375 | 0.2488 | 17.5336 | 38.9184 |
| Sustained_Recovery_P1_1 | StandardB_K3_3mo (K=3 GS mo) | 7Cov_PlusSoilGrids | sev_rec_p90 | 36112 | 346 | 0.1016 | 0.0543 | 0.0612 | -0.0048 | 0.2079 | 17.5336 | 38.9184 |
