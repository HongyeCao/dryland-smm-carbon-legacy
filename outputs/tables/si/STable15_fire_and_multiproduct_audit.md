# Supplementary Table 15 | MODIS MCD64A1 wildfire disturbance controls and multi-product root-zone soil moisture cross-validation (GLDAS-2.1, SMAP L4, ERA5-Land vs. GLEAM v4.3a)

| Section | Category | Domain_or_Stratum | Spec_or_Pair | N | Metric_1_Label | Metric_1_Val | Metric_1_SE_or_r | Metric_1_P | Metric_2_Label | Metric_2_Val | Metric_2_P |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MODIS_Fire_Control | Baseline_Unfiltered | Global_NatDry | 5Cov | 36113 | b_P90 | 0.2696 | 0.0556 | 1.22e-06 | b_res | 0.0089 | 2.66e-06 |
| MODIS_Fire_Control | Baseline_Unfiltered | Global_NatDry | 7Cov_Soil | 36112 | b_P90 | 0.233 | 0.0515 | 6.11e-06 | b_res | 0.0086 | 6.81e-06 |
| MODIS_Fire_Control | Baseline_Unfiltered | Australia | 5Cov | 7784 | b_P90 | 0.4744 | 0.0772 | 7.80e-10 | b_res | 0.0084 | 0.0134 |
| MODIS_Fire_Control | Baseline_Unfiltered | Savanna | 5Cov | 3816 | b_P90 | 0.2271 | 0.0533 | 2.03e-05 | b_res | 0.0084 | 2.50e-04 |
| MODIS_Fire_Control | Control1_EventFireExcl | Global_NatDry | 5Cov | 31074 | b_P90 | 0.2649 | 0.0527 | 4.93e-07 | b_res | 0.0084 | 2.41e-05 |
| MODIS_Fire_Control | Control1_EventFireExcl | Global_NatDry | 7Cov_Soil | 31073 | b_P90 | 0.25 | 0.0492 | 3.66e-07 | b_res | 0.0084 | 4.62e-05 |
| MODIS_Fire_Control | Control1_EventFireExcl | Australia | 5Cov | 6640 | b_P90 | 0.507 | 0.0765 | 3.36e-11 | b_res | 0.0083 | 0.0134 |
| MODIS_Fire_Control | Control1_EventFireExcl | Savanna | 5Cov | 2539 | b_P90 | 0.2284 | 0.0582 | 8.68e-05 | b_res | 0.0103 | 0.005 |
| MODIS_Fire_Control | Control2_FireFreePix_le5pct | Global_NatDry | 5Cov | 15403 | b_P90 | 0.3199 | 0.0607 | 1.39e-07 | b_res | 0.0106 | 3.11e-05 |
| MODIS_Fire_Control | Control2_FireFreePix_le5pct | Global_NatDry | 7Cov_Soil | 15402 | b_P90 | 0.279 | 0.0539 | 2.21e-07 | b_res | 0.0097 | 4.27e-05 |
| MODIS_Fire_Control | Control2_FireFreePix_le5pct | Australia | 5Cov | 2152 | b_P90 | 0.5668 | 0.0882 | 1.32e-10 | b_res | 0.0081 | 0.0265 |
| MODIS_Fire_Control | Control2_FireFreePix_le5pct | Savanna | 5Cov | 730 | b_P90 | 0.3762 | 0.0964 | 9.57e-05 | b_res | 0.0118 | 1.97e-04 |
| MODIS_Fire_Control | Control3_8Cov_PlusBurnFrac | Global_NatDry | 8Cov_Fire | 36112 | b_P90 | 0.2225 | 0.0518 | 1.74e-05 | b_res | 0.0084 | 7.86e-06 |
| MODIS_Fire_Control | Control3_8Cov_PlusBurnFrac | Australia | 8Cov_Fire | 7784 | b_P90 | 0.4754 | 0.0736 | 1.03e-10 | b_res | 0.0053 | 0.0617 |
| MODIS_Fire_Control | Control3_8Cov_PlusBurnFrac | Savanna | 8Cov_Fire | 3816 | b_P90 | 0.2336 | 0.0545 | 1.85e-05 | b_res | 0.0073 | 5.27e-04 |
| MultiProduct_SM_Corr | Domain | All_NatDry_n36113 | GLDAS21_SM0_100cm_vs_GLEAM | 34587 | Spearman_rho | 0.0553 | -0.0154 | 7.95e-25 | Bias_med_mo | 2.5455 | — |
| MultiProduct_SM_Corr | Domain | All_NatDry_n36113 | GLDAS21_RootMoist_vs_GLEAM | 34643 | Spearman_rho | 0.2834 | 0.4172 | 0 | Bias_med_mo | 2.1876 | — |
| MultiProduct_SM_Corr | Domain | All_NatDry_n36113 | SMAP_L4_1524_vs_GLEAM_1524 | 35604 | Spearman_rho | -0.0883 | -0.0827 | 1.66e-62 | Bias_med_mo | -0.7199 | — |
| MultiProduct_SM_Corr | Domain | NoFreeze_T273K | GLDAS21_SM0_100cm_vs_GLEAM | 34568 | Spearman_rho | 0.0561 | -0.0149 | 1.53e-25 | Bias_med_mo | 2.543 | — |
| MultiProduct_SM_Corr | Domain | NoFreeze_T273K | GLDAS21_RootMoist_vs_GLEAM | 34624 | Spearman_rho | 0.2844 | 0.418 | 0 | Bias_med_mo | 2.1838 | — |
| MultiProduct_SM_Corr | Domain | NoFreeze_T273K | SMAP_L4_1524_vs_GLEAM_1524 | 35576 | Spearman_rho | -0.087 | -0.0809 | 1.13e-60 | Bias_med_mo | -0.7226 | — |
| MultiProduct_SM_Corr | Aridity_Zone | Arid | GLDAS21_SM0_100cm_vs_GLEAM | 8760 | Spearman_rho | 0.1174 | 0.0159 | 2.82e-28 | Bias_med_mo | 4.9599 | — |
| MultiProduct_SM_Corr | Aridity_Zone | Arid | GLDAS21_RootMoist_vs_GLEAM | 8944 | Spearman_rho | 0.6154 | 0.6748 | 0 | Bias_med_mo | 2.3712 | — |
| MultiProduct_SM_Corr | Aridity_Zone | Arid | SMAP_L4_1524_vs_GLEAM_1524 | 9048 | Spearman_rho | -0.0689 | -0.0672 | 5.38e-11 | Bias_med_mo | -0.948 | — |
| MultiProduct_SM_Corr | Aridity_Zone | Semi-arid | GLDAS21_SM0_100cm_vs_GLEAM | 17094 | Spearman_rho | 0.0715 | 0.0637 | 8.49e-21 | Bias_med_mo | 1.9682 | — |
| MultiProduct_SM_Corr | Aridity_Zone | Semi-arid | GLDAS21_RootMoist_vs_GLEAM | 17004 | Spearman_rho | 0.0939 | 0.0885 | 1.21e-34 | Bias_med_mo | 2.1391 | — |
| MultiProduct_SM_Corr | Aridity_Zone | Semi-arid | SMAP_L4_1524_vs_GLEAM_1524 | 17738 | Spearman_rho | -0.0348 | -0.0412 | 3.52e-06 | Bias_med_mo | -1.0614 | — |
| MultiProduct_SM_Corr | Aridity_Zone | Dry sub-humid | GLDAS21_SM0_100cm_vs_GLEAM | 8714 | Spearman_rho | -0.0651 | -0.0921 | 1.19e-09 | Bias_med_mo | 1.6892 | — |
| MultiProduct_SM_Corr | Aridity_Zone | Dry sub-humid | GLDAS21_RootMoist_vs_GLEAM | 8676 | Spearman_rho | 0.0518 | 0.0157 | 1.40e-06 | Bias_med_mo | 2.124 | — |
| MultiProduct_SM_Corr | Aridity_Zone | Dry sub-humid | SMAP_L4_1524_vs_GLEAM_1524 | 8790 | Spearman_rho | -0.1447 | -0.1387 | 2.48e-42 | Bias_med_mo | 0.1594 | — |
| MultiProduct_SM_Corr | PFT | Forest | GLDAS21_SM0_100cm_vs_GLEAM | 410 | Spearman_rho | 0.1812 | 0.1774 | 2.27e-04 | Bias_med_mo | -0.7107 | — |
| MultiProduct_SM_Corr | PFT | Forest | GLDAS21_RootMoist_vs_GLEAM | 407 | Spearman_rho | 0.4181 | 0.4107 | 1.19e-18 | Bias_med_mo | 0.5336 | — |
| MultiProduct_SM_Corr | PFT | Forest | SMAP_L4_1524_vs_GLEAM_1524 | 411 | Spearman_rho | 0.0405 | 0.0134 | 0.4126 | Bias_med_mo | -2.7442 | — |
| MultiProduct_SM_Corr | PFT | Shrubland | GLDAS21_SM0_100cm_vs_GLEAM | 9006 | Spearman_rho | 0.2603 | 0.2463 | 1.98e-139 | Bias_med_mo | 1.7252 | — |
| MultiProduct_SM_Corr | PFT | Shrubland | GLDAS21_RootMoist_vs_GLEAM | 8999 | Spearman_rho | 0.28 | 0.2727 | 1.07e-161 | Bias_med_mo | 1.7729 | — |
| MultiProduct_SM_Corr | PFT | Shrubland | SMAP_L4_1524_vs_GLEAM_1524 | 9077 | Spearman_rho | 0.0578 | 0.0555 | 3.51e-08 | Bias_med_mo | -2.5935 | — |
| MultiProduct_SM_Corr | PFT | Savanna | GLDAS21_SM0_100cm_vs_GLEAM | 3788 | Spearman_rho | 0.3062 | 0.2782 | 4.76e-83 | Bias_med_mo | -0.2714 | — |
| MultiProduct_SM_Corr | PFT | Savanna | GLDAS21_RootMoist_vs_GLEAM | 3765 | Spearman_rho | 0.4572 | 0.4186 | 7.30e-194 | Bias_med_mo | 0.2343 | — |
| MultiProduct_SM_Corr | PFT | Savanna | SMAP_L4_1524_vs_GLEAM_1524 | 3799 | Spearman_rho | 0.0829 | 0.1041 | 3.12e-07 | Bias_med_mo | -1.2542 | — |
| MultiProduct_SM_Corr | PFT | Grassland | GLDAS21_SM0_100cm_vs_GLEAM | 17458 | Spearman_rho | 0.0867 | 0.0733 | 1.87e-30 | Bias_med_mo | 3.2402 | — |
| MultiProduct_SM_Corr | PFT | Grassland | GLDAS21_RootMoist_vs_GLEAM | 17346 | Spearman_rho | 0.0956 | 0.085 | 1.74e-36 | Bias_med_mo | 3.333 | — |
| MultiProduct_SM_Corr | PFT | Grassland | SMAP_L4_1524_vs_GLEAM_1524 | 18479 | Spearman_rho | -0.0539 | -0.0677 | 2.22e-13 | Bias_med_mo | -0.153 | — |
| MultiProduct_SM_Corr | Domain | All_Natural_Drylands_Unfiltered | ERA5Land_0_100cm_vs_GLEAM | 37293 | Spearman_rho | -0.075 | -0.3459 | 1.14e-47 | Bias_med_mo | 0.5501 | — |
| MultiProduct_SM_Corr | Domain | Target_Drylands_n36113_tau<=36 | ERA5Land_0_100cm_vs_GLEAM | 35708 | Spearman_rho | -0.05 | -0.2896 | 3.11e-21 | Bias_med_mo | 0.5242 | — |
| MultiProduct_SM_Corr | Domain | NoFreeze_T273K_tau<=24 | ERA5Land_0_100cm_vs_GLEAM | 34515 | Spearman_rho | 0.0267 | -0.1249 | 6.73e-07 | Bias_med_mo | 0.3815 | — |
| MultiProduct_SM_Corr | Domain | Warm_T283K_tau<=24 | ERA5Land_0_100cm_vs_GLEAM | 30234 | Spearman_rho | 0.1164 | -0.1006 | 1.13e-91 | Bias_med_mo | -0.0498 | — |
| MultiProduct_SM_Corr | Domain | Tau_Both<=12mo_T273K | ERA5Land_0_100cm_vs_GLEAM | 29470 | Spearman_rho | 0.0797 | 0.0227 | 9.50e-43 | Bias_med_mo | 0.2455 | — |
| MultiProduct_SM_Corr | Aridity_Zone | Arid | ERA5Land_0_100cm_vs_GLEAM | 7926 | Spearman_rho | -0.2239 | -0.3263 | 1.38e-90 | Bias_med_mo | 2.4088 | — |
| MultiProduct_SM_Corr | Aridity_Zone | Semi-arid | ERA5Land_0_100cm_vs_GLEAM | 17765 | Spearman_rho | 0.054 | 0.0191 | 6.02e-13 | Bias_med_mo | -0.1081 | — |
| MultiProduct_SM_Corr | Aridity_Zone | Dry sub-humid | ERA5Land_0_100cm_vs_GLEAM | 8824 | Spearman_rho | 0.0915 | 0.0437 | 7.37e-18 | Bias_med_mo | 0.3794 | — |
| MultiProduct_SM_Corr | PFT | Forest | ERA5Land_0_100cm_vs_GLEAM | 412 | Spearman_rho | 0.5329 | 0.5475 | 1.34e-31 | Bias_med_mo | -1.6304 | — |
| MultiProduct_SM_Corr | PFT | Shrubland | ERA5Land_0_100cm_vs_GLEAM | 9093 | Spearman_rho | 0.1339 | 0.1117 | 1.16e-37 | Bias_med_mo | 0.36 | — |
| MultiProduct_SM_Corr | PFT | Savanna | ERA5Land_0_100cm_vs_GLEAM | 3816 | Spearman_rho | 0.5238 | 0.5127 | 5.77e-268 | Bias_med_mo | -1.0274 | — |
| MultiProduct_SM_Corr | PFT | Grassland | ERA5Land_0_100cm_vs_GLEAM | 18441 | Spearman_rho | 0.0375 | 0.0119 | 3.52e-07 | Bias_med_mo | 0.4721 | — |
