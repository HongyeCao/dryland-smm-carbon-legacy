# Stage 25 — Final Pre-Submission Referee Defense & Consistency Closure Report

All statistical quantities below are computed directly from raw/processed NetCDF, GeoTIFF, GEE ERA5-Land, and Pangeo CMIP6 Zarr archives via `src/audit_v71/run_stage25_referee_defense.py`.

---

## 1. Experiment D1 & D2: Breaking GLEAM VOD Circularity, PFT Fixed Effects & Phenology ($N_{\mathrm{GS}}$) Controls
| experiment                           | product    | tau_predictor                      | covariate_spec                 | target         |   n_pixels |         coef |     se_cl5 |       p_cl5 |
|:-------------------------------------|:-----------|:-----------------------------------|:-------------------------------|:---------------|-----------:|-------------:|-----------:|------------:|
| D1a_OutOfSample_1980_1999            | GOSIF_GPP  | tau_1980_1999_le36                 | 5Cov                           | sev_res_mean   |      35664 |  0.00786112  | 0.00169549 | 3.544e-06   |
| D1a_OutOfSample_1980_1999            | GOSIF_GPP  | tau_1980_1999_le36                 | 5Cov                           | sev_rec_mean   |      35664 |  0.0488223   | 0.0198355  | 0.0138412   |
| D1a_OutOfSample_1980_1999            | GOSIF_GPP  | tau_1980_1999_le36                 | 5Cov                           | sev_rec_p90    |      35664 |  0.108274    | 0.0440898  | 0.0140583   |
| D1a_OutOfSample_1980_1999            | GOSIF_GPP  | tau_1980_1999_le36                 | 5Cov                           | sev_ext6_frac  |      35664 |  0.00358589  | 0.00136887 | 0.00880362  |
| D1a_OutOfSample_1980_1999            | GOSIF_GPP  | tau_1980_1999_le36                 | 7Cov_SoilGrids                 | sev_res_mean   |      35663 |  0.00836689  | 0.00174517 | 1.63238e-06 |
| D1a_OutOfSample_1980_1999            | GOSIF_GPP  | tau_1980_1999_le36                 | 7Cov_SoilGrids                 | sev_rec_mean   |      35663 |  0.0353855   | 0.0179305  | 0.0484404   |
| D1a_OutOfSample_1980_1999            | GOSIF_GPP  | tau_1980_1999_le36                 | 7Cov_SoilGrids                 | sev_rec_p90    |      35663 |  0.0829394   | 0.042107   | 0.0488692   |
| D1a_OutOfSample_1980_1999            | GOSIF_GPP  | tau_1980_1999_le36                 | 7Cov_SoilGrids                 | sev_ext6_frac  |      35663 |  0.00291243  | 0.0012748  | 0.0223347   |
| D1a_OutOfSample_1980_1999            | GOSIF_GPP  | tau_1980_1999_le24                 | 5Cov                           | sev_res_mean   |      35554 |  0.00880154  | 0.00176453 | 6.09933e-07 |
| D1a_OutOfSample_1980_1999            | GOSIF_GPP  | tau_1980_1999_le24                 | 5Cov                           | sev_rec_mean   |      35554 |  0.0562696   | 0.0213775  | 0.00848376  |
| D1a_OutOfSample_1980_1999            | GOSIF_GPP  | tau_1980_1999_le24                 | 5Cov                           | sev_rec_p90    |      35554 |  0.12203     | 0.0473532  | 0.00996552  |
| D1a_OutOfSample_1980_1999            | GOSIF_GPP  | tau_1980_1999_le24                 | 5Cov                           | sev_ext6_frac  |      35554 |  0.0040147   | 0.00148049 | 0.00669323  |
| D1a_OutOfSample_1980_1999            | GOSIF_GPP  | tau_1980_1999_le24                 | 7Cov_SoilGrids                 | sev_res_mean   |      35553 |  0.0093321   | 0.00182078 | 2.97028e-07 |
| D1a_OutOfSample_1980_1999            | GOSIF_GPP  | tau_1980_1999_le24                 | 7Cov_SoilGrids                 | sev_rec_mean   |      35553 |  0.0409016   | 0.01938    | 0.0348145   |
| D1a_OutOfSample_1980_1999            | GOSIF_GPP  | tau_1980_1999_le24                 | 7Cov_SoilGrids                 | sev_rec_p90    |      35553 |  0.0929038   | 0.0452388  | 0.0400114   |
| D1a_OutOfSample_1980_1999            | GOSIF_GPP  | tau_1980_1999_le24                 | 7Cov_SoilGrids                 | sev_ext6_frac  |      35553 |  0.00322115  | 0.00137916 | 0.0195127   |
| D1b_NonDrought_Baseline_Tau          | GOSIF_GPP  | tau_nondrought_SevExcl_le36        | 7Cov_SoilGrids                 | sev_res_mean   |      35535 |  0.00846598  | 0.00211874 | 6.44881e-05 |
| D1b_NonDrought_Baseline_Tau          | GOSIF_GPP  | tau_nondrought_SevExcl_le36        | 7Cov_SoilGrids                 | sev_rec_mean   |      35535 |  0.126612    | 0.0322615  | 8.68908e-05 |
| D1b_NonDrought_Baseline_Tau          | GOSIF_GPP  | tau_nondrought_SevExcl_le36        | 7Cov_SoilGrids                 | sev_rec_p90    |      35535 |  0.224151    | 0.0574363  | 9.51656e-05 |
| D1b_NonDrought_Baseline_Tau          | GOSIF_GPP  | tau_nondrought_SevExcl_le36        | 7Cov_SoilGrids                 | sev_ext6_frac  |      35535 |  0.00690634  | 0.00209956 | 0.00100391  |
| D1b_NonDrought_Baseline_Tau          | GOSIF_GPP  | tau_nondrought_SevExcl_le24        | 7Cov_SoilGrids                 | sev_res_mean   |      35476 |  0.00921831  | 0.00211408 | 1.29799e-05 |
| D1b_NonDrought_Baseline_Tau          | GOSIF_GPP  | tau_nondrought_SevExcl_le24        | 7Cov_SoilGrids                 | sev_rec_mean   |      35476 |  0.122035    | 0.0297185  | 4.01916e-05 |
| D1b_NonDrought_Baseline_Tau          | GOSIF_GPP  | tau_nondrought_SevExcl_le24        | 7Cov_SoilGrids                 | sev_rec_p90    |      35476 |  0.217973    | 0.0573413  | 0.000143925 |
| D1b_NonDrought_Baseline_Tau          | GOSIF_GPP  | tau_nondrought_SevExcl_le24        | 7Cov_SoilGrids                 | sev_ext6_frac  |      35476 |  0.00657868  | 0.00196947 | 0.000836769 |
| D1b_NonDrought_Baseline_Tau          | GOSIF_GPP  | tau_nondrought_AllDroughtExcl_le36 | 7Cov_SoilGrids                 | sev_res_mean   |      35046 |  0.0102501   | 0.00220721 | 3.41851e-06 |
| D1b_NonDrought_Baseline_Tau          | GOSIF_GPP  | tau_nondrought_AllDroughtExcl_le36 | 7Cov_SoilGrids                 | sev_rec_mean   |      35046 |  0.132592    | 0.0335148  | 7.61493e-05 |
| D1b_NonDrought_Baseline_Tau          | GOSIF_GPP  | tau_nondrought_AllDroughtExcl_le36 | 7Cov_SoilGrids                 | sev_rec_p90    |      35046 |  0.244085    | 0.0587368  | 3.24472e-05 |
| D1b_NonDrought_Baseline_Tau          | GOSIF_GPP  | tau_nondrought_AllDroughtExcl_le36 | 7Cov_SoilGrids                 | sev_ext6_frac  |      35046 |  0.00700693  | 0.00218063 | 0.00131235  |
| D1b_NonDrought_Baseline_Tau          | GOSIF_GPP  | tau_nondrought_AllDroughtExcl_le24 | 7Cov_SoilGrids                 | sev_res_mean   |      35023 |  0.0107964   | 0.0021531  | 5.32201e-07 |
| D1b_NonDrought_Baseline_Tau          | GOSIF_GPP  | tau_nondrought_AllDroughtExcl_le24 | 7Cov_SoilGrids                 | sev_rec_mean   |      35023 |  0.129416    | 0.0315473  | 4.09091e-05 |
| D1b_NonDrought_Baseline_Tau          | GOSIF_GPP  | tau_nondrought_AllDroughtExcl_le24 | 7Cov_SoilGrids                 | sev_rec_p90    |      35023 |  0.24048     | 0.0587651  | 4.27241e-05 |
| D1b_NonDrought_Baseline_Tau          | GOSIF_GPP  | tau_nondrought_AllDroughtExcl_le24 | 7Cov_SoilGrids                 | sev_ext6_frac  |      35023 |  0.00684821  | 0.00209754 | 0.00109513  |
| D1c_D2_PFT_FE_and_NGS_Control        | GOSIF_GPP  | tau_2000_2024_le36                 | Baseline_7Cov_SoilGrids        | sev_res_mean   |      36112 |  0.00858342  | 0.00190766 | 6.81317e-06 |
| D1c_D2_PFT_FE_and_NGS_Control        | GOSIF_GPP  | tau_2000_2024_le36                 | Baseline_7Cov_SoilGrids        | sev_rec_mean   |      36112 |  0.12649     | 0.025851   | 9.92867e-07 |
| D1c_D2_PFT_FE_and_NGS_Control        | GOSIF_GPP  | tau_2000_2024_le36                 | Baseline_7Cov_SoilGrids        | sev_rec_p90    |      36112 |  0.232995    | 0.0515168  | 6.10559e-06 |
| D1c_D2_PFT_FE_and_NGS_Control        | GOSIF_GPP  | tau_2000_2024_le36                 | Baseline_7Cov_SoilGrids        | sev_ext6_frac  |      36112 |  0.00706671  | 0.00169295 | 2.99038e-05 |
| D1c_D2_PFT_FE_and_NGS_Control        | GOSIF_GPP  | tau_2000_2024_le36                 | 7Cov_Plus_IGBP_PFT_FE          | sev_res_mean   |      36112 |  0.00696591  | 0.00177563 | 8.74284e-05 |
| D1c_D2_PFT_FE_and_NGS_Control        | GOSIF_GPP  | tau_2000_2024_le36                 | 7Cov_Plus_IGBP_PFT_FE          | sev_rec_mean   |      36112 |  0.107138    | 0.0263255  | 4.70629e-05 |
| D1c_D2_PFT_FE_and_NGS_Control        | GOSIF_GPP  | tau_2000_2024_le36                 | 7Cov_Plus_IGBP_PFT_FE          | sev_rec_p90    |      36112 |  0.197743    | 0.050035   | 7.7474e-05  |
| D1c_D2_PFT_FE_and_NGS_Control        | GOSIF_GPP  | tau_2000_2024_le36                 | 7Cov_Plus_IGBP_PFT_FE          | sev_ext6_frac  |      36112 |  0.00507541  | 0.00170097 | 0.00284667  |
| D1c_D2_PFT_FE_and_NGS_Control        | GOSIF_GPP  | tau_2000_2024_le36                 | 7Cov_Plus_4Group_PFT_FE        | sev_res_mean   |      36112 |  0.00700745  | 0.00177513 | 7.8949e-05  |
| D1c_D2_PFT_FE_and_NGS_Control        | GOSIF_GPP  | tau_2000_2024_le36                 | 7Cov_Plus_4Group_PFT_FE        | sev_rec_mean   |      36112 |  0.107792    | 0.0262502  | 4.02003e-05 |
| D1c_D2_PFT_FE_and_NGS_Control        | GOSIF_GPP  | tau_2000_2024_le36                 | 7Cov_Plus_4Group_PFT_FE        | sev_rec_p90    |      36112 |  0.198185    | 0.0499007  | 7.13936e-05 |
| D1c_D2_PFT_FE_and_NGS_Control        | GOSIF_GPP  | tau_2000_2024_le36                 | 7Cov_Plus_4Group_PFT_FE        | sev_ext6_frac  |      36112 |  0.00516041  | 0.00170088 | 0.00241361  |
| D1c_D2_PFT_FE_and_NGS_Control        | GOSIF_GPP  | tau_2000_2024_le36                 | 7Cov_Plus_NGS                  | sev_res_mean   |      36112 |  0.00833134  | 0.00194029 | 1.75593e-05 |
| D1c_D2_PFT_FE_and_NGS_Control        | GOSIF_GPP  | tau_2000_2024_le36                 | 7Cov_Plus_NGS                  | sev_rec_mean   |      36112 |  0.122595    | 0.0256438  | 1.74691e-06 |
| D1c_D2_PFT_FE_and_NGS_Control        | GOSIF_GPP  | tau_2000_2024_le36                 | 7Cov_Plus_NGS                  | sev_rec_p90    |      36112 |  0.222132    | 0.04995    | 8.70438e-06 |
| D1c_D2_PFT_FE_and_NGS_Control        | GOSIF_GPP  | tau_2000_2024_le36                 | 7Cov_Plus_NGS                  | sev_ext6_frac  |      36112 |  0.00678797  | 0.00166579 | 4.60307e-05 |
| D1c_D2_PFT_FE_and_NGS_Control        | GOSIF_GPP  | tau_2000_2024_le36                 | 7Cov_Plus_IGBP_PFT_FE_Plus_NGS | sev_res_mean   |      36112 |  0.00647053  | 0.00185185 | 0.000475679 |
| D1c_D2_PFT_FE_and_NGS_Control        | GOSIF_GPP  | tau_2000_2024_le36                 | 7Cov_Plus_IGBP_PFT_FE_Plus_NGS | sev_rec_mean   |      36112 |  0.100868    | 0.0262327  | 0.000120492 |
| D1c_D2_PFT_FE_and_NGS_Control        | GOSIF_GPP  | tau_2000_2024_le36                 | 7Cov_Plus_IGBP_PFT_FE_Plus_NGS | sev_rec_p90    |      36112 |  0.18019     | 0.0492939  | 0.000256759 |
| D1c_D2_PFT_FE_and_NGS_Control        | GOSIF_GPP  | tau_2000_2024_le36                 | 7Cov_Plus_IGBP_PFT_FE_Plus_NGS | sev_ext6_frac  |      36112 |  0.00460354  | 0.0016679  | 0.00577879  |
| D2d_Equivalent_GS_Years_P90_over_NGS | GOSIF_GPP  | tau_2000_2024_le36                 | 7Cov_SoilGrids                 | p90_div_NGS_yr |      36112 |  0.0197619   | 0.00480252 | 3.87349e-05 |
| D2d_Equivalent_GS_Years_P90_over_NGS | GOSIF_GPP  | tau_2000_2024_le36                 | 7Cov_Plus_IGBP_PFT_FE          | p90_div_NGS_yr |      36112 |  0.0148083   | 0.00471173 | 0.00167302  |
| D1a_OutOfSample_1980_1999            | MODIS_NIRv | tau_1980_1999_le36                 | 5Cov                           | sev_res_mean   |      35529 |  0.00457086  | 0.00156748 | 0.00354493  |
| D1a_OutOfSample_1980_1999            | MODIS_NIRv | tau_1980_1999_le36                 | 5Cov                           | sev_rec_mean   |      35529 |  0.00746291  | 0.0191002  | 0.696002    |
| D1a_OutOfSample_1980_1999            | MODIS_NIRv | tau_1980_1999_le36                 | 5Cov                           | sev_rec_p90    |      35529 |  0.0198672   | 0.0416966  | 0.63374     |
| D1a_OutOfSample_1980_1999            | MODIS_NIRv | tau_1980_1999_le36                 | 5Cov                           | sev_ext6_frac  |      35529 |  0.00117077  | 0.00135765 | 0.388495    |
| D1a_OutOfSample_1980_1999            | MODIS_NIRv | tau_1980_1999_le36                 | 7Cov_SoilGrids                 | sev_res_mean   |      35528 |  0.00493244  | 0.00157737 | 0.00176593  |
| D1a_OutOfSample_1980_1999            | MODIS_NIRv | tau_1980_1999_le36                 | 7Cov_SoilGrids                 | sev_rec_mean   |      35528 | -0.00797643  | 0.0187622  | 0.670739    |
| D1a_OutOfSample_1980_1999            | MODIS_NIRv | tau_1980_1999_le36                 | 7Cov_SoilGrids                 | sev_rec_p90    |      35528 | -0.00668656  | 0.0420462  | 0.873646    |
| D1a_OutOfSample_1980_1999            | MODIS_NIRv | tau_1980_1999_le36                 | 7Cov_SoilGrids                 | sev_ext6_frac  |      35528 |  0.000324503 | 0.00132614 | 0.806691    |
| D1a_OutOfSample_1980_1999            | MODIS_NIRv | tau_1980_1999_le24                 | 5Cov                           | sev_res_mean   |      35419 |  0.00534421  | 0.00161795 | 0.000956291 |
| D1a_OutOfSample_1980_1999            | MODIS_NIRv | tau_1980_1999_le24                 | 5Cov                           | sev_rec_mean   |      35419 |  0.0119142   | 0.0206814  | 0.564557    |
| D1a_OutOfSample_1980_1999            | MODIS_NIRv | tau_1980_1999_le24                 | 5Cov                           | sev_rec_p90    |      35419 |  0.0280546   | 0.0449693  | 0.53272     |
| D1a_OutOfSample_1980_1999            | MODIS_NIRv | tau_1980_1999_le24                 | 5Cov                           | sev_ext6_frac  |      35419 |  0.0014959   | 0.00146711 | 0.307908    |
| D1a_OutOfSample_1980_1999            | MODIS_NIRv | tau_1980_1999_le24                 | 7Cov_SoilGrids                 | sev_res_mean   |      35418 |  0.00570443  | 0.0016295  | 0.000464007 |
| D1a_OutOfSample_1980_1999            | MODIS_NIRv | tau_1980_1999_le24                 | 7Cov_SoilGrids                 | sev_rec_mean   |      35418 | -0.00589957  | 0.0203353  | 0.771729    |
| D1a_OutOfSample_1980_1999            | MODIS_NIRv | tau_1980_1999_le24                 | 7Cov_SoilGrids                 | sev_rec_p90    |      35418 | -0.00253212  | 0.0454222  | 0.955544    |
| D1a_OutOfSample_1980_1999            | MODIS_NIRv | tau_1980_1999_le24                 | 7Cov_SoilGrids                 | sev_ext6_frac  |      35418 |  0.000495474 | 0.00143062 | 0.729091    |
| D1b_NonDrought_Baseline_Tau          | MODIS_NIRv | tau_nondrought_SevExcl_le36        | 7Cov_SoilGrids                 | sev_res_mean   |      35400 |  0.0080754   | 0.00167285 | 1.38374e-06 |
| D1b_NonDrought_Baseline_Tau          | MODIS_NIRv | tau_nondrought_SevExcl_le36        | 7Cov_SoilGrids                 | sev_rec_mean   |      35400 |  0.0677264   | 0.0253368  | 0.00751674  |
| D1b_NonDrought_Baseline_Tau          | MODIS_NIRv | tau_nondrought_SevExcl_le36        | 7Cov_SoilGrids                 | sev_rec_p90    |      35400 |  0.118376    | 0.0489682  | 0.0156315   |
| D1b_NonDrought_Baseline_Tau          | MODIS_NIRv | tau_nondrought_SevExcl_le36        | 7Cov_SoilGrids                 | sev_ext6_frac  |      35400 |  0.00369286  | 0.00175318 | 0.0351721   |
| D1b_NonDrought_Baseline_Tau          | MODIS_NIRv | tau_nondrought_SevExcl_le24        | 7Cov_SoilGrids                 | sev_res_mean   |      35341 |  0.00873099  | 0.00171081 | 3.33553e-07 |
| D1b_NonDrought_Baseline_Tau          | MODIS_NIRv | tau_nondrought_SevExcl_le24        | 7Cov_SoilGrids                 | sev_rec_mean   |      35341 |  0.0629571   | 0.0242132  | 0.00931933  |
| D1b_NonDrought_Baseline_Tau          | MODIS_NIRv | tau_nondrought_SevExcl_le24        | 7Cov_SoilGrids                 | sev_rec_p90    |      35341 |  0.109266    | 0.0493874  | 0.0269369   |
| D1b_NonDrought_Baseline_Tau          | MODIS_NIRv | tau_nondrought_SevExcl_le24        | 7Cov_SoilGrids                 | sev_ext6_frac  |      35341 |  0.00347116  | 0.00174123 | 0.0462052   |
| D1b_NonDrought_Baseline_Tau          | MODIS_NIRv | tau_nondrought_AllDroughtExcl_le36 | 7Cov_SoilGrids                 | sev_res_mean   |      34911 |  0.00829301  | 0.00177567 | 3.0067e-06  |
| D1b_NonDrought_Baseline_Tau          | MODIS_NIRv | tau_nondrought_AllDroughtExcl_le36 | 7Cov_SoilGrids                 | sev_rec_mean   |      34911 |  0.0730392   | 0.0269075  | 0.00663848  |
| D1b_NonDrought_Baseline_Tau          | MODIS_NIRv | tau_nondrought_AllDroughtExcl_le36 | 7Cov_SoilGrids                 | sev_rec_p90    |      34911 |  0.134943    | 0.0510372  | 0.00819303  |
| D1b_NonDrought_Baseline_Tau          | MODIS_NIRv | tau_nondrought_AllDroughtExcl_le36 | 7Cov_SoilGrids                 | sev_ext6_frac  |      34911 |  0.00356931  | 0.00189304 | 0.0593643   |
| D1b_NonDrought_Baseline_Tau          | MODIS_NIRv | tau_nondrought_AllDroughtExcl_le24 | 7Cov_SoilGrids                 | sev_res_mean   |      34888 |  0.00868012  | 0.0017854  | 1.16363e-06 |
| D1b_NonDrought_Baseline_Tau          | MODIS_NIRv | tau_nondrought_AllDroughtExcl_le24 | 7Cov_SoilGrids                 | sev_rec_mean   |      34888 |  0.0703883   | 0.0264123  | 0.00769933  |
| D1b_NonDrought_Baseline_Tau          | MODIS_NIRv | tau_nondrought_AllDroughtExcl_le24 | 7Cov_SoilGrids                 | sev_rec_p90    |      34888 |  0.12884     | 0.0512039  | 0.0118621   |
| D1b_NonDrought_Baseline_Tau          | MODIS_NIRv | tau_nondrought_AllDroughtExcl_le24 | 7Cov_SoilGrids                 | sev_ext6_frac  |      34888 |  0.00344844  | 0.00189269 | 0.0684576   |
| D1c_D2_PFT_FE_and_NGS_Control        | MODIS_NIRv | tau_2000_2024_le36                 | Baseline_7Cov_SoilGrids        | sev_res_mean   |      36035 |  0.00931087  | 0.00164294 | 1.45152e-08 |
| D1c_D2_PFT_FE_and_NGS_Control        | MODIS_NIRv | tau_2000_2024_le36                 | Baseline_7Cov_SoilGrids        | sev_rec_mean   |      36035 |  0.0850081   | 0.0219892  | 0.00011068  |
| D1c_D2_PFT_FE_and_NGS_Control        | MODIS_NIRv | tau_2000_2024_le36                 | Baseline_7Cov_SoilGrids        | sev_rec_p90    |      36035 |  0.148359    | 0.0457797  | 0.00119229  |
| D1c_D2_PFT_FE_and_NGS_Control        | MODIS_NIRv | tau_2000_2024_le36                 | Baseline_7Cov_SoilGrids        | sev_ext6_frac  |      36035 |  0.00498102  | 0.00149879 | 0.000889384 |
| D1c_D2_PFT_FE_and_NGS_Control        | MODIS_NIRv | tau_2000_2024_le36                 | 7Cov_Plus_IGBP_PFT_FE          | sev_res_mean   |      36035 |  0.00714055  | 0.001476   | 1.31313e-06 |
| D1c_D2_PFT_FE_and_NGS_Control        | MODIS_NIRv | tau_2000_2024_le36                 | 7Cov_Plus_IGBP_PFT_FE          | sev_rec_mean   |      36035 |  0.0578783   | 0.0210936  | 0.00607168  |
| D1c_D2_PFT_FE_and_NGS_Control        | MODIS_NIRv | tau_2000_2024_le36                 | 7Cov_Plus_IGBP_PFT_FE          | sev_rec_p90    |      36035 |  0.107082    | 0.0426714  | 0.0120918   |
| D1c_D2_PFT_FE_and_NGS_Control        | MODIS_NIRv | tau_2000_2024_le36                 | 7Cov_Plus_IGBP_PFT_FE          | sev_ext6_frac  |      36035 |  0.0024112   | 0.00143679 | 0.0933109   |
| D1c_D2_PFT_FE_and_NGS_Control        | MODIS_NIRv | tau_2000_2024_le36                 | 7Cov_Plus_4Group_PFT_FE        | sev_res_mean   |      36035 |  0.00724037  | 0.00147995 | 9.96629e-07 |
| D1c_D2_PFT_FE_and_NGS_Control        | MODIS_NIRv | tau_2000_2024_le36                 | 7Cov_Plus_4Group_PFT_FE        | sev_rec_mean   |      36035 |  0.0577533   | 0.0210485  | 0.00607289  |
| D1c_D2_PFT_FE_and_NGS_Control        | MODIS_NIRv | tau_2000_2024_le36                 | 7Cov_Plus_4Group_PFT_FE        | sev_rec_p90    |      36035 |  0.104993    | 0.0425516  | 0.0136092   |
| D1c_D2_PFT_FE_and_NGS_Control        | MODIS_NIRv | tau_2000_2024_le36                 | 7Cov_Plus_4Group_PFT_FE        | sev_ext6_frac  |      36035 |  0.00247279  | 0.00143753 | 0.0854031   |
| D1c_D2_PFT_FE_and_NGS_Control        | MODIS_NIRv | tau_2000_2024_le36                 | 7Cov_Plus_NGS                  | sev_res_mean   |      36035 |  0.0091126   | 0.00166771 | 4.65201e-08 |
| D1c_D2_PFT_FE_and_NGS_Control        | MODIS_NIRv | tau_2000_2024_le36                 | 7Cov_Plus_NGS                  | sev_rec_mean   |      36035 |  0.0788838   | 0.0210616  | 0.000180118 |
| D1c_D2_PFT_FE_and_NGS_Control        | MODIS_NIRv | tau_2000_2024_le36                 | 7Cov_Plus_NGS                  | sev_rec_p90    |      36035 |  0.133366    | 0.0427861  | 0.00182673  |
| D1c_D2_PFT_FE_and_NGS_Control        | MODIS_NIRv | tau_2000_2024_le36                 | 7Cov_Plus_NGS                  | sev_ext6_frac  |      36035 |  0.00456015  | 0.00142839 | 0.00141039  |
| D1c_D2_PFT_FE_and_NGS_Control        | MODIS_NIRv | tau_2000_2024_le36                 | 7Cov_Plus_IGBP_PFT_FE_Plus_NGS | sev_res_mean   |      36035 |  0.00681665  | 0.0015228  | 7.5919e-06  |
| D1c_D2_PFT_FE_and_NGS_Control        | MODIS_NIRv | tau_2000_2024_le36                 | 7Cov_Plus_IGBP_PFT_FE_Plus_NGS | sev_rec_mean   |      36035 |  0.0496123   | 0.0207129  | 0.0166096   |
| D1c_D2_PFT_FE_and_NGS_Control        | MODIS_NIRv | tau_2000_2024_le36                 | 7Cov_Plus_IGBP_PFT_FE_Plus_NGS | sev_rec_p90    |      36035 |  0.0861566   | 0.0414006  | 0.0374298   |
| D1c_D2_PFT_FE_and_NGS_Control        | MODIS_NIRv | tau_2000_2024_le36                 | 7Cov_Plus_IGBP_PFT_FE_Plus_NGS | sev_ext6_frac  |      36035 |  0.00181486  | 0.00138348 | 0.189587    |
| D2d_Equivalent_GS_Years_P90_over_NGS | MODIS_NIRv | tau_2000_2024_le36                 | 7Cov_SoilGrids                 | p90_div_NGS_yr |      36035 |  0.012361    | 0.004353   | 0.00451633  |
| D2d_Equivalent_GS_Years_P90_over_NGS | MODIS_NIRv | tau_2000_2024_le36                 | 7Cov_Plus_IGBP_PFT_FE          | p90_div_NGS_yr |      36035 |  0.00736828  | 0.00412154 | 0.0738165   |

---

## 2. Experiment D3: Compound Memory Ratchet — $C_{\mathrm{new}}$ vs. $C_{\mathrm{legacy}}$ Interaction & Matching Diagnosis
### 2.1 Spatial-FE Continuous Interaction ($\beta_3$) & High/Low Regime Split
| panel                         | estimator                    | regime                  | target            |   n_events |        coef |     se_cl5 |       p_cl5 |
|:------------------------------|:-----------------------------|:------------------------|:------------------|-----------:|------------:|-----------:|------------:|
| FullPanel_N275574             | Continuous_Interaction_beta3 | All_NatDry              | C_tot_gCm2        |     275574 |  1.36038    | 0.35163    | 0.000109387 |
| FullPanel_N275574             | Regime_SpatialFE             | High_Memory (>=5.33 mo) | C_tot_gCm2        |     128665 | 15.3383     | 2.20643    | 3.61087e-12 |
| FullPanel_N275574             | Regime_SpatialFE             | Low_Memory (<5.33 mo)   | C_tot_gCm2        |     146909 |  6.56269    | 2.35881    | 0.00539913  |
| FullPanel_N275574             | Continuous_Interaction_beta3 | All_NatDry              | C_legacy_1mo_gCm2 |     275574 |  1.19055    | 0.252701   | 2.4616e-06  |
| FullPanel_N275574             | Regime_SpatialFE             | High_Memory (>=5.33 mo) | C_legacy_1mo_gCm2 |     128665 | 18.8216     | 1.90812    | 5.9671e-23  |
| FullPanel_N275574             | Regime_SpatialFE             | Low_Memory (<5.33 mo)   | C_legacy_1mo_gCm2 |     146909 | 12.153      | 2.24155    | 5.9042e-08  |
| FullPanel_N275574             | Continuous_Interaction_beta3 | All_NatDry              | C_new_1mo_gCm2    |     275574 |  0.169827   | 0.23926    | 0.477826    |
| FullPanel_N275574             | Regime_SpatialFE             | High_Memory (>=5.33 mo) | C_new_1mo_gCm2    |     128665 | -3.48327    | 1.41335    | 0.013719    |
| FullPanel_N275574             | Regime_SpatialFE             | Low_Memory (<5.33 mo)   | C_new_1mo_gCm2    |     146909 | -5.59029    | 1.22585    | 5.10669e-06 |
| FullPanel_N275574             | Continuous_Interaction_beta3 | All_NatDry              | C_legacy_3mo_gCm2 |     275574 |  1.08903    | 0.285862   | 0.00013917  |
| FullPanel_N275574             | Regime_SpatialFE             | High_Memory (>=5.33 mo) | C_legacy_3mo_gCm2 |     128665 | 21.412      | 2.00635    | 1.37422e-26 |
| FullPanel_N275574             | Regime_SpatialFE             | Low_Memory (<5.33 mo)   | C_legacy_3mo_gCm2 |     146909 | 15.4577     | 2.98071    | 2.14953e-07 |
| FullPanel_N275574             | Continuous_Interaction_beta3 | All_NatDry              | C_new_3mo_gCm2    |     275574 |  0.271344   | 0.284088   | 0.339505    |
| FullPanel_N275574             | Regime_SpatialFE             | High_Memory (>=5.33 mo) | C_new_3mo_gCm2    |     128665 | -6.07373    | 1.72149    | 0.00041844  |
| FullPanel_N275574             | Regime_SpatialFE             | Low_Memory (<5.33 mo)   | C_new_3mo_gCm2    |     146909 | -8.89504    | 1.62827    | 4.68513e-08 |
| FullPanel_N275574             | Continuous_Interaction_beta3 | All_NatDry              | Res_peak_z        |     275574 | -0.00502159 | 0.00179642 | 0.00518474  |
| FullPanel_N275574             | Regime_SpatialFE             | High_Memory (>=5.33 mo) | Res_peak_z        |     128665 | -0.157232   | 0.0115781  | 5.25381e-42 |
| FullPanel_N275574             | Regime_SpatialFE             | Low_Memory (<5.33 mo)   | Res_peak_z        |     146909 | -0.115305   | 0.0127767  | 1.80322e-19 |
| SubseqPanel_PriorCtrl_N239507 | Continuous_Interaction_beta3 | All_NatDry              | C_tot_gCm2        |     239507 |  1.335      | 0.366476   | 0.000269686 |
| SubseqPanel_PriorCtrl_N239507 | Regime_SpatialFE             | High_Memory (>=5.33 mo) | C_tot_gCm2        |     110631 | 19.369      | 2.50801    | 1.13761e-14 |
| SubseqPanel_PriorCtrl_N239507 | Regime_SpatialFE             | Low_Memory (<5.33 mo)   | C_tot_gCm2        |     128876 | 10.6977     | 2.37951    | 6.93164e-06 |
| SubseqPanel_PriorCtrl_N239507 | Continuous_Interaction_beta3 | All_NatDry              | C_legacy_1mo_gCm2 |     239507 |  1.1783     | 0.244937   | 1.50449e-06 |
| SubseqPanel_PriorCtrl_N239507 | Regime_SpatialFE             | High_Memory (>=5.33 mo) | C_legacy_1mo_gCm2 |     110631 | 20.6119     | 1.86871    | 2.73864e-28 |
| SubseqPanel_PriorCtrl_N239507 | Regime_SpatialFE             | Low_Memory (<5.33 mo)   | C_legacy_1mo_gCm2 |     128876 | 13.4173     | 1.96099    | 7.80201e-12 |
| SubseqPanel_PriorCtrl_N239507 | Continuous_Interaction_beta3 | All_NatDry              | C_new_1mo_gCm2    |     239507 |  0.156695   | 0.247967   | 0.52744     |
| SubseqPanel_PriorCtrl_N239507 | Regime_SpatialFE             | High_Memory (>=5.33 mo) | C_new_1mo_gCm2    |     110631 | -1.24296    | 1.75697    | 0.47929     |
| SubseqPanel_PriorCtrl_N239507 | Regime_SpatialFE             | Low_Memory (<5.33 mo)   | C_new_1mo_gCm2    |     128876 | -2.7196     | 1.46686    | 0.0637346   |
| SubseqPanel_PriorCtrl_N239507 | Continuous_Interaction_beta3 | All_NatDry              | C_legacy_3mo_gCm2 |     239507 |  1.13488    | 0.271095   | 2.8356e-05  |
| SubseqPanel_PriorCtrl_N239507 | Regime_SpatialFE             | High_Memory (>=5.33 mo) | C_legacy_3mo_gCm2 |     110631 | 23.709      | 2.0162     | 6.32961e-32 |
| SubseqPanel_PriorCtrl_N239507 | Regime_SpatialFE             | Low_Memory (<5.33 mo)   | C_legacy_3mo_gCm2 |     128876 | 16.3662     | 2.52008    | 8.34124e-11 |
| SubseqPanel_PriorCtrl_N239507 | Continuous_Interaction_beta3 | All_NatDry              | C_new_3mo_gCm2    |     239507 |  0.200117   | 0.291389   | 0.492228    |
| SubseqPanel_PriorCtrl_N239507 | Regime_SpatialFE             | High_Memory (>=5.33 mo) | C_new_3mo_gCm2    |     110631 | -4.34007    | 1.9546     | 0.0263889   |
| SubseqPanel_PriorCtrl_N239507 | Regime_SpatialFE             | Low_Memory (<5.33 mo)   | C_new_3mo_gCm2    |     128876 | -5.66844    | 1.65444    | 0.000612103 |
| SubseqPanel_PriorCtrl_N239507 | Continuous_Interaction_beta3 | All_NatDry              | Res_peak_z        |     239507 | -0.00515014 | 0.00176012 | 0.00343325  |
| SubseqPanel_PriorCtrl_N239507 | Regime_SpatialFE             | High_Memory (>=5.33 mo) | Res_peak_z        |     110631 | -0.160048   | 0.0128356  | 1.10004e-35 |
| SubseqPanel_PriorCtrl_N239507 | Regime_SpatialFE             | Low_Memory (<5.33 mo)   | Res_peak_z        |     128876 | -0.144807   | 0.0134191  | 3.79142e-27 |

### 2.2 Matching vs. Spatial-FE Difference Diagnosis
| estimator                                               | regime                  |   n_events |      coef |   se_cl5 |       p_cl5 | diag_note                                                                                                                                                                                                           |
|:--------------------------------------------------------|:------------------------|-----------:|----------:|---------:|------------:|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Match1_Original_PFTxAI_3Met                             | High_Memory (>=5.33 mo) |      25366 |  7.48476  | 3.83782  | 0.0511451   | pairs=25366; maxSMD=0.0004; tau_med=7.80mo; mean_sev_n=9.9; Dual=48.5%/SM=29.8%/GPP=21.7%; iso_first_event=16.3%; med_gap_cmp=3.0 vs iso=22.0mo; prev_Ctot_cmp=90.4 vs iso=87.3; dMeanGPP(cmp-iso)=-43.5 gCm-2yr-1  |
| Match1_Original_PFTxAI_3Met                             | Low_Memory (<5.33 mo)   |      29157 |  6.76959  | 4.35758  | 0.120299    | pairs=29157; maxSMD=0.0005; tau_med=3.51mo; mean_sev_n=11.7; Dual=57.6%/SM=21.3%/GPP=21.1%; iso_first_event=15.3%; med_gap_cmp=3.0 vs iso=19.0mo; prev_Ctot_cmp=66.3 vs iso=58.7; dMeanGPP(cmp-iso)=-26.3 gCm-2yr-1 |
| Match2_Original_SamePixel_3Met                          | High_Memory (>=5.33 mo) |        747 | 20.0233   | 6.52213  | 0.00214025  | pairs=747; maxSMD=0.0226; tau_med=7.82mo; mean_sev_n=10.6; Dual=48.7%/SM=33.9%/GPP=17.4%; iso_first_event=15.3%; med_gap_cmp=4.0 vs iso=19.0mo; prev_Ctot_cmp=99.0 vs iso=79.9; dMeanGPP(cmp-iso)=+0.0 gCm-2yr-1    |
| Match2_Original_SamePixel_3Met                          | Low_Memory (<5.33 mo)   |        814 | 17.9745   | 7.77601  | 0.0208034   | pairs=814; maxSMD=0.0079; tau_med=3.54mo; mean_sev_n=12.8; Dual=60.8%/SM=19.4%/GPP=19.8%; iso_first_event=13.8%; med_gap_cmp=2.0 vs iso=19.0mo; prev_Ctot_cmp=71.6 vs iso=63.2; dMeanGPP(cmp-iso)=+0.0 gCm-2yr-1    |
| Match3_Subseq_PFTxAI_PlusPrevCtot_PlusGap               | High_Memory (>=5.33 mo) |       8328 |  2.56635  | 2.27277  | 0.258825    | pairs=8328; maxSMD=0.2077; tau_med=8.03mo; mean_sev_n=9.8; Dual=23.6%/SM=50.3%/GPP=26.1%; iso_first_event=0.0%; med_gap_cmp=6.0 vs iso=7.0mo; prev_Ctot_cmp=64.6 vs iso=63.8; dMeanGPP(cmp-iso)=-80.2 gCm-2yr-1     |
| Match3_Subseq_PFTxAI_PlusPrevCtot_PlusGap               | Low_Memory (<5.33 mo)   |       9673 |  0.942049 | 1.37925  | 0.494597    | pairs=9673; maxSMD=0.3126; tau_med=3.19mo; mean_sev_n=11.7; Dual=30.4%/SM=41.3%/GPP=28.3%; iso_first_event=0.0%; med_gap_cmp=5.0 vs iso=6.0mo; prev_Ctot_cmp=42.1 vs iso=41.0; dMeanGPP(cmp-iso)=-103.7 gCm-2yr-1   |
| Match4_Subseq_PFTxAI_PlusPrevSeverity_NoGap             | High_Memory (>=5.33 mo) |       4961 |  6.63902  | 2.05731  | 0.00125079  | pairs=4961; maxSMD=0.0166; tau_med=8.17mo; mean_sev_n=10.0; Dual=32.9%/SM=43.5%/GPP=23.6%; iso_first_event=0.0%; med_gap_cmp=5.0 vs iso=14.0mo; prev_Ctot_cmp=52.6 vs iso=51.8; dMeanGPP(cmp-iso)=-17.5 gCm-2yr-1   |
| Match4_Subseq_PFTxAI_PlusPrevSeverity_NoGap             | Low_Memory (<5.33 mo)   |       5387 |  3.6201   | 1.46512  | 0.0134787   | pairs=5387; maxSMD=0.0118; tau_med=3.01mo; mean_sev_n=12.2; Dual=45.8%/SM=32.4%/GPP=21.8%; iso_first_event=0.0%; med_gap_cmp=3.0 vs iso=12.0mo; prev_Ctot_cmp=32.7 vs iso=32.2; dMeanGPP(cmp-iso)=-32.6 gCm-2yr-1   |
| Match5_Subseq_Cluster5xPFT_PlusPrevCtot_MeanGPP         | High_Memory (>=5.33 mo) |       5821 |  4.6166   | 0.930676 | 7.03192e-07 | pairs=5821; maxSMD=0.0176; tau_med=8.14mo; mean_sev_n=9.9; Dual=31.9%/SM=44.0%/GPP=24.1%; iso_first_event=0.0%; med_gap_cmp=5.0 vs iso=14.0mo; prev_Ctot_cmp=52.6 vs iso=51.7; dMeanGPP(cmp-iso)=-1.7 gCm-2yr-1     |
| Match5_Subseq_Cluster5xPFT_PlusPrevCtot_MeanGPP         | Low_Memory (<5.33 mo)   |       7742 |  4.05471  | 0.933188 | 1.39271e-05 | pairs=7742; maxSMD=0.0133; tau_med=2.50mo; mean_sev_n=12.5; Dual=46.3%/SM=32.2%/GPP=21.5%; iso_first_event=0.0%; med_gap_cmp=3.0 vs iso=13.0mo; prev_Ctot_cmp=32.1 vs iso=31.5; dMeanGPP(cmp-iso)=-1.4 gCm-2yr-1    |
| Match6_Subseq_Cluster5xPFT_PlusPrevCtot_PlusGap_MeanGPP | High_Memory (>=5.33 mo) |       3000 |  4.47907  | 1.00748  | 8.75638e-06 | pairs=3000; maxSMD=0.0418; tau_med=8.44mo; mean_sev_n=9.8; Dual=10.3%/SM=60.9%/GPP=28.8%; iso_first_event=0.0%; med_gap_cmp=7.0 vs iso=7.0mo; prev_Ctot_cmp=58.0 vs iso=56.2; dMeanGPP(cmp-iso)=-1.3 gCm-2yr-1      |
| Match6_Subseq_Cluster5xPFT_PlusPrevCtot_PlusGap_MeanGPP | Low_Memory (<5.33 mo)   |       3293 |  3.03494  | 0.671168 | 6.12942e-06 | pairs=3293; maxSMD=0.1404; tau_med=2.82mo; mean_sev_n=12.3; Dual=16.5%/SM=51.9%/GPP=31.6%; iso_first_event=0.0%; med_gap_cmp=5.0 vs iso=6.0mo; prev_Ctot_cmp=36.1 vs iso=34.6; dMeanGPP(cmp-iso)=-2.7 gCm-2yr-1     |

---

## 3. Experiment D4: CMIP6 Annual GPP Normalized Deficits & Regional vs. Global Scalar OC
### 3.1 Modern (2000–2024) Raw vs. Annual-GPP-Normalized Deficits ($1.0^\circ$)
| model_or_group         |   n_dry_veg_pix |   gpp_ann_PgCyr |   c_tot_PgC |   c_tot_norm_eq_yr |   c_tot_pct_of_25yr_gpp |   c_rec_norm_eq_yr |   bias_gpp_ann_pct |   bias_c_tot_raw_pct |   bias_c_tot_norm_pct |   bias_c_rec_norm_pct |
|:-----------------------|----------------:|----------------:|------------:|-------------------:|------------------------:|-------------------:|-------------------:|---------------------:|----------------------:|----------------------:|
| OBS_1p0_GLEAM_GOSIF    |            3275 |        26.322   |     12.6765 |           0.481595 |                 1.94039 |          0.137843  |           0        |              0       |                0      |                0      |
| BCC-CSM2-MR            |            2751 |        17.7509  |     10.8769 |           0.61275  |                 2.46745 |          0.168344  |         -32.5623   |            -14.1966  |               27.2336 |               22.1267 |
| CESM2-WACCM            |            3011 |        18.0549  |     17.7732 |           0.984398 |                 3.96402 |          0.252638  |         -31.4075   |             40.2058  |              104.404  |               83.2789 |
| CNRM-CM6-1             |            2870 |        26.4571  |     31.1035 |           1.17562  |                 4.73404 |          0.20809   |           0.513282 |            145.363   |              144.11   |               50.9609 |
| CNRM-ESM2-1            |            3072 |        23.2152  |     31.6509 |           1.36337  |                 5.49008 |          0.318118  |         -11.8031   |            149.681   |              183.095  |              130.782  |
| CanESM5                |            4270 |        45.2962  |     16.3556 |           0.361081 |                 1.45402 |          0.0996575 |          72.085    |             29.0225  |              -25.024  |              -27.7024 |
| CanESM5-CanOE          |            4163 |        43.9302  |     17.1985 |           0.391496 |                 1.57649 |          0.110821  |          66.8953   |             35.6718  |              -18.7084 |              -19.6034 |
| INM-CM4-8              |            3182 |        22.1671  |     13.9372 |           0.628731 |                 2.5318  |          0.101609  |         -15.7848   |              9.94452 |               30.5519 |              -26.2868 |
| IPSL-CM6A-LR           |            1510 |         9.9107  |     11.1537 |           1.12542  |                 4.53191 |          0.302364  |         -62.3482   |            -12.0126  |              133.687  |              119.353  |
| MPI-ESM1-2-HR          |            2664 |        20.3078  |     26.7665 |           1.31804  |                 5.30754 |          0.327459  |         -22.8485   |            111.15    |              173.682  |              137.559  |
| UKESM1-0-LL            |            1564 |         8.86542 |     14.4522 |           1.63018  |                 6.56448 |          0.509328  |         -66.3193   |             14.0078  |              238.496  |              269.498  |
| CMIP6_10ESM_MME_Median |            2940 |        21.2375  |     16.777  |           1.05491  |                 4.24797 |          0.230364  |         -19.3167   |             32.3472  |              119.045  |               67.1199 |

### 3.2 Regional vs. Global Scalar Observational Constraint Consistency
| period                     | model_or_group                                 |   c_tot_PgC |   c_tot_pct_of_25yr_gpp | notes                                                                                                                                                                                |
|:---------------------------|:-----------------------------------------------|------------:|------------------------:|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| SSP2-4.5 (2071-2100, n=5)  | Global_Scalar_OC (Primary Main Text)           |     29.8427 |                 0       | MME median=29.84 [IQR 14.24; Q25=28.84, Q75=43.08] Pg C | Headline global scalar OC: C_fut * (OBS_global / Mod_global)                                                               |
| SSP2-4.5 (2071-2100, n=5)  | Exhaustive_7Region_Specific_OC_ModelSum        |     28.0397 |                -6.04191 | MME median=28.04 [IQR 6.52; Q25=26.89, Q75=33.41] Pg C | 6 canonical regions + RoW each scaled by (OBS_reg / Mod_reg), summed per model; sum of 7 regional MME medians = 29.22 Pg C  |
| SSP2-4.5 (2071-2100, n=5)  | SixCanonicalRegions_RegionSpecific_OC_ModelSum |     22.9473 |               -23.1059  | MME median=22.95 [IQR 5.26; Q25=22.22, Q75=27.49] Pg C | 6 canonical bounding boxes (covering 80.8% of global OBS C_tot); sum of 6 regional MME medians = 23.40 Pg C                 |
| SSP2-4.5 (2071-2100, n=5)  | SixCanonicalRegions_GlobalScalar_OC_ModelSum   |     24.0156 |               -19.526   | MME median=24.02 [IQR 14.32; Q25=20.19, Q75=34.51] Pg C | Same 6 canonical boxes under global scalar OC (STable 11); sum of 6 regional MME medians = 26.53 Pg C                      |
| SSP5-8.5 (2071-2100, n=10) | Global_Scalar_OC (Primary Main Text)           |     40.7694 |                 0       | MME median=40.77 [IQR 25.29; Q25=31.82, Q75=57.11] Pg C | Headline global scalar OC: C_fut * (OBS_global / Mod_global)                                                               |
| SSP5-8.5 (2071-2100, n=10) | Exhaustive_7Region_Specific_OC_ModelSum        |     35.0291 |               -14.08    | MME median=35.03 [IQR 16.82; Q25=27.87, Q75=44.69] Pg C | 6 canonical regions + RoW each scaled by (OBS_reg / Mod_reg), summed per model; sum of 7 regional MME medians = 33.89 Pg C |
| SSP5-8.5 (2071-2100, n=10) | SixCanonicalRegions_RegionSpecific_OC_ModelSum |     28.2423 |               -30.7267  | MME median=28.24 [IQR 13.85; Q25=23.62, Q75=37.47] Pg C | 6 canonical bounding boxes (covering 80.8% of global OBS C_tot); sum of 6 regional MME medians = 27.17 Pg C                |
| SSP5-8.5 (2071-2100, n=10) | SixCanonicalRegions_GlobalScalar_OC_ModelSum   |     33.0969 |               -18.8193  | MME median=33.10 [IQR 20.93; Q25=26.16, Q75=47.09] Pg C | Same 6 canonical boxes under global scalar OC (STable 11); sum of 6 regional MME medians = 32.43 Pg C                      |

---

## 4. Experiment D5: Cross-Period First-Difference Coupling, `SFig. 7b` Audit & `SFig. 6` Bin 1 Diagnosis
### 4.1 Cross-Period First-Difference Regressions ($\Delta E_t \rightarrow \Delta\tau_{\mathrm{root}}$)
| section                              | model                                        | dependent_var   | predictor        | scale             |   n_pixels |         coef |       se_cl5 |       p_cl5 |         r2 |
|:-------------------------------------|:---------------------------------------------|:----------------|:-----------------|:------------------|-----------:|-------------:|-------------:|------------:|-----------:|
| D5a_EpochDiff_1980_2001_vs_2003_2024 | Bivariate_dEt_to_dTau_Cap36mo                | delta_tau_mo    | delta_Et_mmyr    | Physical_Slope    |      37046 |   0.0050693  |   0.00272941 | 0.06327     | 0.00307319 |
| D5a_EpochDiff_1980_2001_vs_2003_2024 | Bivariate_dEt_to_dTau_Cap36mo                | delta_tau_mo    | delta_Et_mmyr    | Standardized_Beta |      37046 |   0.0554364  |   0.029848   | 0.06327     | 0.00307319 |
| D5a_EpochDiff_1980_2001_vs_2003_2024 | Multivariate_dEt_dP_dVPD_dAI_to_dTau_Cap36mo | delta_tau_mo    | delta_Et_mmyr    | Physical_Slope    |      37045 |   0.00147112 |   0.00241852 | 0.543006    | 0.164805   |
| D5a_EpochDiff_1980_2001_vs_2003_2024 | Multivariate_dEt_dP_dVPD_dAI_to_dTau_Cap36mo | delta_tau_mo    | delta_P_mmyr     | Physical_Slope    |      37045 |  -0.0285763  |   0.00722322 | 7.61585e-05 | 0.164805   |
| D5a_EpochDiff_1980_2001_vs_2003_2024 | Multivariate_dEt_dP_dVPD_dAI_to_dTau_Cap36mo | delta_tau_mo    | delta_VPD_kPa    | Physical_Slope    |      37045 |  10.572      |   2.21013    | 1.72319e-06 | 0.164805   |
| D5a_EpochDiff_1980_2001_vs_2003_2024 | Multivariate_dEt_dP_dVPD_dAI_to_dTau_Cap36mo | delta_tau_mo    | delta_AI_oudin   | Physical_Slope    |      37045 |  50.9707     |   9.7724     | 1.83043e-07 | 0.164805   |
| D5a_EpochDiff_1980_2001_vs_2003_2024 | Multivariate_dEt_dP_dVPD_dAI_to_dTau_Cap36mo | delta_tau_mo    | delta_Et_mmyr    | Standardized_Beta |      37045 |   0.0160875  |   0.0264478  | 0.543006    | 0.164805   |
| D5a_EpochDiff_1980_2001_vs_2003_2024 | Multivariate_dEt_dP_dVPD_dAI_to_dTau_Cap36mo | delta_tau_mo    | delta_P_mmyr     | Standardized_Beta |      37045 |  -0.548285   |   0.13859    | 7.61585e-05 | 0.164805   |
| D5a_EpochDiff_1980_2001_vs_2003_2024 | Multivariate_dEt_dP_dVPD_dAI_to_dTau_Cap36mo | delta_tau_mo    | delta_VPD_kPa    | Standardized_Beta |      37045 |   0.217464   |   0.0454619  | 1.72319e-06 | 0.164805   |
| D5a_EpochDiff_1980_2001_vs_2003_2024 | Multivariate_dEt_dP_dVPD_dAI_to_dTau_Cap36mo | delta_tau_mo    | delta_AI_oudin   | Standardized_Beta |      37045 |   0.7944     |   0.152307   | 1.83043e-07 | 0.164805   |
| D5a_EpochDiff_1980_2001_vs_2003_2024 | Bivariate_dEt_to_dTau_Cap24mo                | delta_tau_mo    | delta_Et_mmyr    | Physical_Slope    |      36870 |   0.00533355 |   0.00266934 | 0.0457082   | 0.00397909 |
| D5a_EpochDiff_1980_2001_vs_2003_2024 | Bivariate_dEt_to_dTau_Cap24mo                | delta_tau_mo    | delta_Et_mmyr    | Standardized_Beta |      36870 |   0.06308    |   0.0315703  | 0.0457082   | 0.00397909 |
| D5a_EpochDiff_1980_2001_vs_2003_2024 | Multivariate_dEt_dP_dVPD_dAI_to_dTau_Cap24mo | delta_tau_mo    | delta_Et_mmyr    | Physical_Slope    |      36869 |   0.0021952  |   0.00236215 | 0.352721    | 0.152655   |
| D5a_EpochDiff_1980_2001_vs_2003_2024 | Multivariate_dEt_dP_dVPD_dAI_to_dTau_Cap24mo | delta_tau_mo    | delta_P_mmyr     | Physical_Slope    |      36869 |  -0.0242475  |   0.00658255 | 0.000229961 | 0.152655   |
| D5a_EpochDiff_1980_2001_vs_2003_2024 | Multivariate_dEt_dP_dVPD_dAI_to_dTau_Cap24mo | delta_tau_mo    | delta_VPD_kPa    | Physical_Slope    |      36869 |  10.258      |   2.17578    | 2.42137e-06 | 0.152655   |
| D5a_EpochDiff_1980_2001_vs_2003_2024 | Multivariate_dEt_dP_dVPD_dAI_to_dTau_Cap24mo | delta_tau_mo    | delta_AI_oudin   | Physical_Slope    |      36869 |  44.7264     |   8.82549    | 4.02302e-07 | 0.152655   |
| D5a_EpochDiff_1980_2001_vs_2003_2024 | Multivariate_dEt_dP_dVPD_dAI_to_dTau_Cap24mo | delta_tau_mo    | delta_Et_mmyr    | Standardized_Beta |      36869 |   0.0259623  |   0.0279368  | 0.352721    | 0.152655   |
| D5a_EpochDiff_1980_2001_vs_2003_2024 | Multivariate_dEt_dP_dVPD_dAI_to_dTau_Cap24mo | delta_tau_mo    | delta_P_mmyr     | Standardized_Beta |      36869 |  -0.502958   |   0.13654    | 0.000229961 | 0.152655   |
| D5a_EpochDiff_1980_2001_vs_2003_2024 | Multivariate_dEt_dP_dVPD_dAI_to_dTau_Cap24mo | delta_tau_mo    | delta_VPD_kPa    | Standardized_Beta |      36869 |   0.227776   |   0.0483124  | 2.42137e-06 | 0.152655   |
| D5a_EpochDiff_1980_2001_vs_2003_2024 | Multivariate_dEt_dP_dVPD_dAI_to_dTau_Cap24mo | delta_tau_mo    | delta_AI_oudin   | Standardized_Beta |      36869 |   0.751925   |   0.148371   | 4.02302e-07 | 0.152655   |
| D5a_EpochDiff_2001_2012_vs_2013_2024 | Path1_dGPP_to_dEt_MetControlled              | delta_Et_mmyr   | delta_GPP_gCm2yr | Physical_Slope    |      37902 |   0.255555   |   0.0203404  | 3.33386e-36 | 0.207827   |
| D5a_EpochDiff_2001_2012_vs_2013_2024 | Path1_dGPP_to_dEt_MetControlled              | delta_Et_mmyr   | delta_P_mmyr     | Physical_Slope    |      37902 |   0.105109   |   0.101802   | 0.301842    | 0.207827   |
| D5a_EpochDiff_2001_2012_vs_2013_2024 | Path1_dGPP_to_dEt_MetControlled              | delta_Et_mmyr   | delta_VPD_kPa    | Physical_Slope    |      37902 |  45.6182     |  18.8755     | 0.015658    | 0.207827   |
| D5a_EpochDiff_2001_2012_vs_2013_2024 | Path1_dGPP_to_dEt_MetControlled              | delta_Et_mmyr   | delta_AI_oudin   | Physical_Slope    |      37902 | -39.4113     | 137.518      | 0.774426    | 0.207827   |
| D5a_EpochDiff_2001_2012_vs_2013_2024 | Path1_dGPP_to_dEt_MetControlled              | delta_Et_mmyr   | delta_GPP_gCm2yr | Standardized_Beta |      37902 |   0.440111   |   0.0350297  | 3.33386e-36 | 0.207827   |
| D5a_EpochDiff_2001_2012_vs_2013_2024 | Path1_dGPP_to_dEt_MetControlled              | delta_Et_mmyr   | delta_P_mmyr     | Standardized_Beta |      37902 |   0.167272   |   0.162008   | 0.301842    | 0.207827   |
| D5a_EpochDiff_2001_2012_vs_2013_2024 | Path1_dGPP_to_dEt_MetControlled              | delta_Et_mmyr   | delta_VPD_kPa    | Standardized_Beta |      37902 |   0.0975063  |   0.0403453  | 0.015658    | 0.207827   |
| D5a_EpochDiff_2001_2012_vs_2013_2024 | Path1_dGPP_to_dEt_MetControlled              | delta_Et_mmyr   | delta_AI_oudin   | Standardized_Beta |      37902 |  -0.0470534  |   0.164183   | 0.774426    | 0.207827   |
| D5a_EpochDiff_2001_2012_vs_2013_2024 | Path2_dEt_to_dTau_Bivariate                  | delta_tau_mo    | delta_Et_mmyr    | Physical_Slope    |      36901 |  -0.0142575  |   0.00303361 | 2.60352e-06 | 0.0250239  |
| D5a_EpochDiff_2001_2012_vs_2013_2024 | Path2_dEt_to_dTau_Bivariate                  | delta_tau_mo    | delta_Et_mmyr    | Standardized_Beta |      36901 |  -0.158189   |   0.0336584  | 2.60352e-06 | 0.0250239  |
| D5a_EpochDiff_2001_2012_vs_2013_2024 | Path2_dEt_dGPP_MetControlled_to_dTau         | delta_tau_mo    | delta_Et_mmyr    | Physical_Slope    |      36901 |  -0.0133731  |   0.00286016 | 2.93005e-06 | 0.0286786  |
| D5a_EpochDiff_2001_2012_vs_2013_2024 | Path2_dEt_dGPP_MetControlled_to_dTau         | delta_tau_mo    | delta_GPP_gCm2yr | Physical_Slope    |      36901 |  -0.00042117 |   0.00128205 | 0.742523    | 0.0286786  |
| D5a_EpochDiff_2001_2012_vs_2013_2024 | Path2_dEt_dGPP_MetControlled_to_dTau         | delta_tau_mo    | delta_P_mmyr     | Physical_Slope    |      36901 |   0.00881296 |   0.00552336 | 0.110582    | 0.0286786  |
| D5a_EpochDiff_2001_2012_vs_2013_2024 | Path2_dEt_dGPP_MetControlled_to_dTau         | delta_tau_mo    | delta_VPD_kPa    | Physical_Slope    |      36901 |  -1.09502    |   2.28317    | 0.631507    | 0.0286786  |
| D5a_EpochDiff_2001_2012_vs_2013_2024 | Path2_dEt_dGPP_MetControlled_to_dTau         | delta_tau_mo    | delta_AI_oudin   | Physical_Slope    |      36901 | -15.2027     |   7.70109    | 0.0483708   | 0.0286786  |
| D5a_EpochDiff_2001_2012_vs_2013_2024 | Path2_dEt_dGPP_MetControlled_to_dTau         | delta_tau_mo    | delta_Et_mmyr    | Standardized_Beta |      36901 |  -0.148377   |   0.0317339  | 2.93005e-06 | 0.0286786  |
| D5a_EpochDiff_2001_2012_vs_2013_2024 | Path2_dEt_dGPP_MetControlled_to_dTau         | delta_tau_mo    | delta_GPP_gCm2yr | Standardized_Beta |      36901 |  -0.00803113 |   0.0244468  | 0.742523    | 0.0286786  |
| D5a_EpochDiff_2001_2012_vs_2013_2024 | Path2_dEt_dGPP_MetControlled_to_dTau         | delta_tau_mo    | delta_P_mmyr     | Standardized_Beta |      36901 |   0.155271   |   0.097313   | 0.110582    | 0.0286786  |
| D5a_EpochDiff_2001_2012_vs_2013_2024 | Path2_dEt_dGPP_MetControlled_to_dTau         | delta_tau_mo    | delta_VPD_kPa    | Standardized_Beta |      36901 |  -0.0257982  |   0.0537903  | 0.631507    | 0.0286786  |
| D5a_EpochDiff_2001_2012_vs_2013_2024 | Path2_dEt_dGPP_MetControlled_to_dTau         | delta_tau_mo    | delta_AI_oudin   | Standardized_Beta |      36901 |  -0.200773   |   0.101704   | 0.0483708   | 0.0286786  |

### 4.2 `SFig. 7b` Mild/Short vs. Severe/Prolonged `Ext6 (%)` Audit
| notes                                                                                                                                                                                                                                               |
|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 56.2% of untruncated Mild Ext6 events overlapped/swallowed a subsequent drought; 61.8% initiated in pre-existing unrecovered GPP (< -0.5 SD or active prior recovery); GPP<-0.5 stress pass rate = 60.7% for mild vs 76.0% for severe met droughts. |

|   bin |   n_pixels |   tau_mean |   sev_res_eco |   mild_res_eco |   sev_res_puremet |   mild_res_puremet |   sev_ext6_untrunc_pct |   mild_ext6_untrunc_pct |   sev_ext6_trunc_dedup_pct |   mild_ext6_trunc_dedup_pct |   sev_ext6_puremet_trunc_pct |   mild_ext6_puremet_trunc_pct |   sev_rec_mean_trunc_gs_mo |   mild_rec_mean_trunc_gs_mo |   sev_p90_trunc_gs_mo |   mild_p90_trunc_gs_mo |
|------:|-----------:|-----------:|--------------:|---------------:|------------------:|-------------------:|-----------------------:|------------------------:|---------------------------:|----------------------------:|-----------------------------:|------------------------------:|---------------------------:|----------------------------:|----------------------:|-----------------------:|
|     1 |       6020 |    1.8057  |      -1.35756 |       -1.16325 |         -1.04784  |          -0.587769 |                13.7088 |                 12.5819 |                    5.50706 |                     5.78837 |                      4.89889 |                       4.18788 |                    1.40057 |                     1.37274 |               3.24341 |                2.1083  |
|     2 |       6020 |    3.79388 |      -1.35198 |       -1.16309 |         -1.04096  |          -0.640589 |                16.0144 |                 18.5394 |                    7.23811 |                     9.16348 |                      6.19714 |                       6.63434 |                    1.70103 |                     1.90283 |               3.74734 |                2.81372 |
|     3 |       6019 |    4.82379 |      -1.32204 |       -1.14007 |         -1.00744  |          -0.602991 |                19.4316 |                 19.9049 |                    9.80621 |                    10.4707  |                      8.03317 |                       7.49172 |                    1.93977 |                     2.06248 |               4.22309 |                3.07135 |
|     4 |       6020 |    5.95153 |      -1.28876 |       -1.12155 |         -0.95732  |          -0.624341 |                18.9214 |                 23.9159 |                   10.5267  |                    13.5124  |                      8.61548 |                       9.62445 |                    2.07021 |                     2.44142 |               4.42008 |                3.59267 |
|     5 |       6019 |    7.64419 |      -1.27327 |       -1.11507 |         -0.962712 |          -0.668262 |                19.6262 |                 24.9134 |                   11.2492  |                    13.8116  |                      9.2649  |                      10.1428  |                    2.14045 |                     2.57127 |               4.57938 |                3.82455 |
|     6 |       6020 |   11.7495  |      -1.26269 |       -1.09903 |         -0.972728 |          -0.685362 |                22.7456 |                 25.0184 |                   12.5646  |                    14.263   |                     10.6589  |                      10.6454  |                    2.28003 |                     2.61999 |               4.91777 |                3.95344 |

### 4.3 `SFig. 6` Bin 1 Long-Tail ($\ge 9\ \mathrm{GS\ months}$) Composition Diagnosis
| model              |   n_pixels |    coef |   se_cl5 |   ci95_low |   ci95_high |     p_cl5 |    p_cl2 | notes                                                                                                                                                                        |
|:-------------------|-----------:|--------:|---------:|-----------:|------------:|----------:|---------:|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Event_Sextile_Bin1 |       3808 | 17.7823 |  43.6712 |   64.7847  |     82.0378 | 0         | 2.96744  | Bin 1: n_tail=3808 (8.28% of 46011 events), T_tot=17.78, T_tot==24mo_cens=43.7% (T_hyd_raw==24=40.3%), AI<0.10=64.8%, AI<0.20=82.0%, T2m<=0C=0.0% (<=5C=1.1%), NGS<=5mo=3.0% |
| Event_Sextile_Bin2 |       3762 | 14.1473 |  14.5136 |    3.29612 |     24.6677 | 0.106326  | 5.18341  | Bin 2: n_tail=3762 (8.18% of 45998 events), T_tot=14.15, T_tot==24mo_cens=14.5% (T_hyd_raw==24=11.0%), AI<0.10=3.3%, AI<0.20=24.7%, T2m<=0C=0.1% (<=5C=5.9%), NGS<=5mo=5.2%  |
| Event_Sextile_Bin3 |       4786 | 14.0878 |  14.4588 |    1.85959 |     23.4016 | 0.0208943 | 3.92812  | Bin 3: n_tail=4786 (10.41% of 45990 events), T_tot=14.09, T_tot==24mo_cens=14.5% (T_hyd_raw==24=11.1%), AI<0.10=1.9%, AI<0.20=23.4%, T2m<=0C=0.0% (<=5C=3.2%), NGS<=5mo=3.9% |
| Event_Sextile_Bin4 |       5228 | 14.552  |  16.2777 |    1.85539 |     24.7896 | 0         | 2.69702  | Bin 4: n_tail=5228 (11.36% of 46010 events), T_tot=14.55, T_tot==24mo_cens=16.3% (T_hyd_raw==24=12.3%), AI<0.10=1.9%, AI<0.20=24.8%, T2m<=0C=0.0% (<=5C=1.4%), NGS<=5mo=2.7% |
| Event_Sextile_Bin5 |       5791 | 15.3271 |  20.9636 |    1.93404 |     25.6432 | 0         | 1.12243  | Bin 5: n_tail=5791 (12.59% of 45993 events), T_tot=15.33, T_tot==24mo_cens=21.0% (T_hyd_raw==24=16.5%), AI<0.10=1.9%, AI<0.20=25.6%, T2m<=0C=0.0% (<=5C=0.4%), NGS<=5mo=1.1% |
| Event_Sextile_Bin6 |       7824 | 16.2543 |  26.0736 |    1.41871 |     20.0537 | 0         | 0.869121 | Bin 6: n_tail=7824 (17.01% of 45995 events), T_tot=16.25, T_tot==24mo_cens=26.1% (T_hyd_raw==24=20.2%), AI<0.10=1.4%, AI<0.20=20.1%, T2m<=0C=0.0% (<=5C=0.1%), NGS<=5mo=0.9% |

