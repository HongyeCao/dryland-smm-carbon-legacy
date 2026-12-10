# Supplementary Table 3 | SoilGrids texture control and MODIS NIRv 5°×5° spatial-cluster regressions

| test | spec | target | n | n_cl5 | coef | se_cl5 | p_hc3 | p_cl2 | p_cl5 | r2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SoilTexture_ClusterReg | GOSIF_Base_5Cov | sev_res_mean | 36113 | 346 | 0.0089 | 0.0019 | 9.68e-131 | 1.15e-12 | 2.66e-06 | 0.1252 |
| SoilTexture_ClusterReg | GOSIF_Base_5Cov | sev_rec_mean | 36113 | 346 | 0.145 | 0.029 | 5.26e-221 | 3.82e-16 | 5.75e-07 | 0.1171 |
| SoilTexture_ClusterReg | GOSIF_Base_5Cov | sev_rec_p90 | 36113 | 346 | 0.2696 | 0.0556 | 2.00e-183 | 7.12e-14 | 1.22e-06 | 0.1328 |
| SoilTexture_ClusterReg | GOSIF_Base_5Cov | sev_ext6_frac | 36113 | 346 | 0.0084 | 0.0019 | 2.62e-166 | 9.30e-14 | 7.02e-06 | 0.0872 |
| SoilTexture_ClusterReg | GOSIF_Plus_SoilGrids_7Cov | sev_res_mean | 36112 | 346 | 0.0086 | 0.0019 | 7.43e-119 | 1.44e-11 | 6.81e-06 | 0.1368 |
| SoilTexture_ClusterReg | GOSIF_Plus_SoilGrids_7Cov | sev_rec_mean | 36112 | 346 | 0.1265 | 0.0259 | 1.38e-178 | 6.68e-15 | 9.93e-07 | 0.1366 |
| SoilTexture_ClusterReg | GOSIF_Plus_SoilGrids_7Cov | sev_rec_p90 | 36112 | 346 | 0.233 | 0.0515 | 4.31e-143 | 3.44e-12 | 6.11e-06 | 0.1476 |
| SoilTexture_ClusterReg | GOSIF_Plus_SoilGrids_7Cov | sev_ext6_frac | 36112 | 346 | 0.0071 | 0.0017 | 2.46e-121 | 1.11e-11 | 2.99e-05 | 0.1032 |
| GBDT_Plus_SoilGrids | rank_4_clay_pct | sev_res_mean | 36112 | 0 | 0.0808 | 6.8192 | — | — | — | 0.3148 |
| GBDT_Plus_SoilGrids | rank_5_sand_pct | sev_res_mean | 36112 | 0 | 0.07 | 5.908 | — | — | — | 0.3148 |
| GBDT_Plus_SoilGrids | rank_6_gleam_root_tau | sev_res_mean | 36112 | 0 | 0.0605 | 5.104 | — | — | — | 0.3148 |
| GBDT_Plus_SoilGrids | rank_3_sand_pct | sev_rec_p90 | 36112 | 0 | 0.0786 | 9.3447 | — | — | — | 0.2338 |
| GBDT_Plus_SoilGrids | rank_5_gleam_root_tau | sev_rec_p90 | 36112 | 0 | 0.0433 | 5.142 | — | — | — | 0.2338 |
| GBDT_Plus_SoilGrids | rank_8_clay_pct | sev_rec_p90 | 36112 | 0 | 0.0218 | 2.5932 | — | — | — | 0.2338 |
| NIRv_ClusterReg | MODIS_NIRv_5Cov | sev_res_mean | 36036 | 347 | 0.0097 | 0.0017 | 9.22e-164 | 4.21e-18 | 1.98e-08 | 0.1427 |
| NIRv_ClusterReg | MODIS_NIRv_5Cov | sev_rec_mean | 36036 | 347 | 0.1073 | 0.0241 | 1.07e-125 | 1.74e-11 | 8.40e-06 | 0.1482 |
| NIRv_ClusterReg | MODIS_NIRv_5Cov | sev_rec_p90 | 36036 | 347 | 0.1857 | 0.0473 | 2.08e-91 | 1.11e-08 | 8.75e-05 | 0.1772 |
| NIRv_ClusterReg | MODIS_NIRv_5Cov | sev_ext6_frac | 36036 | 347 | 0.0066 | 0.0016 | 2.64e-99 | 3.04e-10 | 4.25e-05 | 0.1122 |
| NIRv_ClusterReg | MODIS_NIRv_Plus_SoilGrids_7Cov | sev_res_mean | 36035 | 347 | 0.0093 | 0.0016 | 2.07e-145 | 2.84e-17 | 1.45e-08 | 0.1535 |
| NIRv_ClusterReg | MODIS_NIRv_Plus_SoilGrids_7Cov | sev_rec_mean | 36035 | 347 | 0.085 | 0.022 | 6.12e-82 | 1.03e-08 | 1.11e-04 | 0.1697 |
| NIRv_ClusterReg | MODIS_NIRv_Plus_SoilGrids_7Cov | sev_rec_p90 | 36035 | 347 | 0.1484 | 0.0458 | 1.23e-59 | 1.99e-06 | 0.0012 | 0.1908 |
| NIRv_ClusterReg | MODIS_NIRv_Plus_SoilGrids_7Cov | sev_ext6_frac | 36035 | 347 | 0.005 | 0.0015 | 6.35e-57 | 4.75e-07 | 8.89e-04 | 0.1306 |
