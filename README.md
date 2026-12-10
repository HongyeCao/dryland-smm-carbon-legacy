# Dryland Soil-Moisture Memory–Recovery Trade-off & Productivity Deficits

Code and lightweight statistical/audit outputs accompanying the manuscript:

> **A soil-moisture memory--recovery trade-off amplifies drought-related productivity deficits in global drylands**  
> Hongye Cao (College of Geography and Environment, Xianyang Normal University, Xianyang, Shaanxi, China)

## Overview
Integrating 25–45 years of satellite, reanalysis, and soil datasets (GLEAM v4.3a, GOSIF GPP v2, MODIS NIRv / MOD17A2HGF / MCD12Q1 / MCD64A1, PML_V2 v018, ERA5-Land, GLDAS-2.1, SMAP L4, SoilGrids v2.0, SPEIbase v2.11.0) with 10-ESM GPP and complementary 15-ESM NPP CMIP6 ensembles, this repository reproduces:
1. Global natural-dominated dryland (`AI_oudin < 0.65`, `GPP >= 150 g C m^-2 yr^-1`, `crop_pct <= 20%`) resistance–recovery trade-off and upper-tail (P90/P95) recovery lags.
2. Calendar-month deduplicated GPP-deficit accounting (`14.65 Pg C`, `26.9%` post-drought) and deconfounded compound-drought memory ratchet analyses (`N = 275,574` complete-case events, `B = 10,000` spatial-block bootstraps).
3. 45-year root-zone memory evolution (1980–2024, BH-FDR corrected), GBDT/SHAP attribution, and planar SEM pathway analysis.
4. CMIP6 `T_resid` bias diagnosis across three soil-depth controls (`mrso`, `0–100 cm mrsol`, `0–10 cm mrsos`) and observationally constrained 21st-century projections (`SSP2-4.5` & `SSP5-8.5`).

## Repository Structure
- `src/` — Complete Python pipeline (`audit_r1_r4/`, `audit_v6/`, `audit_v71/`, `cmip6/`, `viz/`, etc.).
- `outputs/tables/` & `outputs/audit_*/` — Lightweight statistical summary tables and consistency audit CSVs (all files < 20 MB).
- `Source_Data.xlsx` — 23-sheet Source Data workbook underlying Main Figs. 1–6, R1–R4 audits, and Stage 25 referee-defense audits (`Defense_RefereeAudits`).
- `environment.yml` — Exact Conda environment specification (`smm_nc`).
- `RUN_ORDER.md` — Step-by-step script execution order.
- `CHECKSUMS.sha256` — SHA-256 verification hashes for all tracked files.

## Environment Setup
```bash
conda env create -f environment.yml
conda activate smm_nc
```

## Processed NetCDF Grids (Zenodo Archive)
To keep this GitHub repository lightweight, the three processed `0.25°` summary NetCDF grids and full audit tables (`tables_and_audits_v1.0.0.zip`, `code_v2.0.0.zip`) are permanently archived on Zenodo (`release v2.0.2`, Concept DOI: https://doi.org/10.5281/zenodo.24769474):
- `global_phase2_metrics_0p25.nc` (~23 MB)
- `global_phase2b_mechanism_carbon_0p25.nc` (~5.3 MB)
- `global_phase2b_gleam_45yr_evolution_0p25.nc` (~2.7 MB)

Download these three NetCDF files from Zenodo and place them into `data/processed/` before running visualization or downstream audit scripts listed in `RUN_ORDER.md`.

## Reproducibility & Execution Order
See [`RUN_ORDER.md`](RUN_ORDER.md) for the exact execution order from preprocessing and Oudin PET / SPEI-3 calculation through R1–R4, v6, V7.1, and Stage 25 referee-defense audits, CMIP6 Pangeo streaming, and publication figure generation.

## Citation
If you use this code or processed summary data, please cite the accompanying manuscript and the Zenodo archive (`release v2.0.2`, https://doi.org/10.5281/zenodo.24769474).

## License
Released under the MIT License (see [`LICENSE`](LICENSE)).
