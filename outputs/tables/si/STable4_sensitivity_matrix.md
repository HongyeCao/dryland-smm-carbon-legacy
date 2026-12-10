# Supplementary Table 4 | Multi-dimensional sensitivity matrix (drought/recovery thresholds, cropland masks, aridity definitions)

| sensitivity_case | n_pixels | p90_mean | ext6_pct | b_res_cl5 | p_res_cl5 | b_p90_cl5 | p_p90_cl5 | b_ext6_cl5 | p_ext6_cl5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline (Oudin AI, crop<=20%, SPEI<-1.0, Rec>=0) | 36113 | 7.1506 | 18.3717 | 0.0089 | 2.66e-06 | 0.2696 | 1.22e-06 | 0.0084 | 7.02e-06 |
| Drought Threshold: SPEI-3 < -1.5 | 34713 | 6.7102 | 19.1518 | 0.0078 | 0.0015 | 0.2258 | 1.03e-05 | 0.0093 | 2.51e-06 |
| Drought Threshold: SPEI-3 < -2.0 | 25987 | 5.3704 | 22.6631 | 0.0119 | 3.55e-04 | 0.243 | 1.20e-04 | 0.0151 | 1.99e-07 |
| Recovery Threshold: GPP >= -0.25 SD | 36113 | 5.3089 | 11.7208 | 0.0089 | 2.66e-06 | 0.1989 | 1.33e-04 | 0.0058 | 1.15e-04 |
| Cropland Mask: All Drylands (incl. crops) | 42760 | 6.8162 | 17.2059 | 0.0102 | 7.23e-08 | 0.283 | 3.19e-08 | 0.009 | 9.18e-08 |
| Cropland Mask: Strict Pristine (crop == 0%) | 23868 | 7.711 | 20.0883 | 0.0078 | 2.92e-04 | 0.2721 | 7.05e-05 | 0.0085 | 4.82e-04 |
| Aridity Boundary: ERA5-Land AI < 0.65 | 110009 | 5.3218 | 13.9637 | -0.0026 | 0.1393 | 0.2591 | 1.42e-09 | 0.0074 | 9.99e-08 |
