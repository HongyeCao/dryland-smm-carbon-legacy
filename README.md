# Soil Moisture Memory Creates a Hidden Long-Tail Carbon Trap in Global Drylands

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11.18-blue.svg)](requirements.txt)

Reproducible analysis, CMIP6 cloud-streaming, statistical attribution, and publication-figure pipeline accompanying the manuscript:

> **Soil moisture memory creates a hidden long-tail carbon trap in global drylands**

## Overview

This repository implements a wall-to-wall observational ($0.25^\circ$, 2000–2024; 45-year GLEAM evolution 1980–2024), regional ($0.10^\circ$ Loess Plateau), and multi-model Earth System Model ($1.0^\circ$ CMIP6: 10 primary GPP ESMs + 15 expanded paired NPP ESMs) framework demonstrating that:

1. **Double-edged trade-off:** Prolonged root-zone soil moisture memory ($\tau_{\mathrm{root}}$) buffers immediate photosynthetic resistance during severe dryland droughts but asymmetrically expands upper-tail (P90/P95) post-drought recovery lags and extreme lag incidence ($\mathrm{Ext6} \ge 6\ \mathrm{GS\ months}$), validated with $5^\circ \times 5^\circ$ spatial-cluster robust SEs, SoilGrids v2.0 texture controls, and purely optical MODIS NIRv.
2. **Hydrological lock-in, physiological legacy & carbon ratchet:** Post-drought recovery deficits account for $34.3\%$ ($5.95\ \mathrm{Pg\ C}$) of cumulative dryland drought GPP loss ($17.37\ \mathrm{Pg\ C}$), and compound unrecovered droughts collapse the buffering advantage of high memory ($\Delta\mathrm{Res} = -0.138\ \mathrm{SD}$, $+8.8\%$ per-event carbon loss).
3. **45-year evolution & greening masking:** Multi-decadal dryland greening directly accelerates recovery ($\beta = -0.072$) yet drives higher transpiration ($\beta = +0.44$) that strengthens $\tau_{\mathrm{root}}$ ($\beta = +0.11$), imposing a countervailing indirect recovery penalty ($+0.026$).
4. **CMIP6 structural bias & 21st-century escalation:** All 10 CMIP6 ESMs systematically underestimate physiological legacy ($T_{\mathrm{bio}}$, $-59.0\%$ under `mrso`; $9/10$ ESMs continue to underestimate under unified 0–10 cm `mrsos` vs. ERA5-Land 0–7 cm `swvl1`). Strictly paired projections show compound droughts surging from $13.5\%$ to $28.1\%\text{–}35.0\%$ and 30-year carbon losses amplifying $2.33\times\text{–}3.14\times$ ($36.9\text{–}51.4\ \mathrm{Pg\ C}$ under fixed dryland masks; $100\%$ directional agreement across 15 paired `npp` ESMs).

---

## Repository Structure

```text
.
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── outputs/
│   ├── Source_Data.xlsx                     # Underlying numerical data for Main Figs. 1–7
│   └── tables/                              # Summary CSVs & SI Tables 1–13
└── src/
    ├── download/                            # Multi-source data ingestion & alignment
    │   ├── fetch_loess_mvp.py               # 0.10° Loess Plateau MVP harmonization
    │   └── fetch_global_phase2.py           # 0.25° global alignment (ERA5-Land, GLEAM, GOSIF, MODIS)
    ├── metrics/                             # Memory, drought recovery & carbon ledger computation
    │   ├── calc_smm_mvp.py                  # Regional 0.10° memory & recovery metrics
    │   ├── calc_smm_global.py               # Global 0.25° Oudin PET, SPEI-3, tau & recovery metrics
    │   └── calc_mechanism_carbon_global.py  # T_hydro/T_bio decomposition, Pg C ledger & ratchet
    ├── stats/                               # Spatial-cluster inference, robustness & attribution
    │   ├── check_double_edged_mvp.py        # Regional 0.10° trade-off verification
    │   ├── verify_mechanism_mvp.py          # Regional covariate stripping
    │   ├── analyze_global_phase2.py         # Global 6-bin profiling & HC3 regressions
    │   ├── robustness_checks_phase2.py      # Permafrost masking, 2°/5° cluster SEs, AI×PFT
    │   ├── verify_soil_and_nirv.py          # SoilGrids v2.0 texture controls & MODIS NIRv validation
    │   ├── calc_regional_and_sensitivity.py # 6-region accounting, 7-spec sensitivity & 9-feature SHAP
    │   └── analyze_evolution_attribution.py # 45-yr GLEAM evolution, GBDT & standardized SEM
    ├── cmip6/                               # Pangeo GCS Zarr anonymous streaming pipeline (1.0°)
    │   ├── run_cmip6_phase3.py              # 10-ESM mrso benchmark, bias diagnosis & projections
    │   ├── export_cmip6_spatial_and_robustness.py # Spatial MME grids, LOMO, dynamic mask & regions
    │   └── run_cmip6_npp16.py               # Expanded 15-ESM paired NPP independent validation
    ├── analysis/                            # Targeted sensitivity control experiments
    │   └── cmip6_mrsos_depth_control.py     # Unified 0–10 cm mrsos vs. ERA5-Land 0–7 cm swvl1 control
    └── viz/                                 # Publication-grade figures, SI tables & Source Data
        ├── style_nc.py                      # Unified Nature Communications figure styling
        ├── plot_fig1.py ... plot_fig7.py    # Main Figs. 1–7
        ├── plot_si_batch12.py               # Supplementary Figs. 1–10
        ├── plot_si_batch34.py               # Supplementary Figs. 11–18
        ├── plot_sfig19_mrsos_depth.py       # Supplementary Fig. 19
        ├── generate_si_tables_batch12.py    # Supplementary Tables 1–6
        ├── generate_si_tables_batch34.py    # Supplementary Tables 7–12
        └── build_source_data.py             # Generates outputs/Source_Data.xlsx
```

---

## Environment Setup

Tested on Linux (Ubuntu/WSL2) with **Python 3.11.18**. We recommend using Conda/Mamba for geospatial dependencies (`cartopy`, `rasterio`, `netCDF4`):

```bash
conda create -n smm_nc python=3.11 -y
conda activate smm_nc
pip install -r requirements.txt
```

> **Note:** All scripts resolve project paths dynamically relative to `Path(__file__).resolve().parents[2]`. No hardcoded local paths or credentials are required. CMIP6 Zarr archives are streamed anonymously via `gcsfs` from the public Pangeo Google Cloud catalog (`gs://cmip6/pangeo-cmip6.csv`).

---

## Reproduction Workflow

### 1. Data Acquisition & Alignment (Public Archives)
Raw observational inputs are publicly available from:
- **ERA5-Land**, **MODIS MCD12Q1 v6.1**, **MODIS NIRv (`MOD13A3`)**, and **SoilGrids v2.0** via Google Earth Engine
- **GLEAM v4.3a** (`https://www.gleam.eu/`)
- **GOSIF GPP v2** (`https://globalecology.unh.edu/`)

Processed summary grids (`global_phase2_metrics_0p25.nc`, `global_phase2b_gleam_45yr_evolution_0p25.nc`, `phase3b3_cmip6_spatial_mme_1p0.nc`), all summary CSV tables, and `Source_Data.xlsx` are archived on Zenodo (`zenodo_processed_data.zip`), allowing direct reproduction of all publication figures without re-downloading raw satellite archives.

### 2. Step-by-Step Execution Order

```bash
# Stage 1: Observational Harmonization & Metrics (0.25° global & 0.10° Loess MVP)
python src/download/fetch_loess_mvp.py
python src/metrics/calc_smm_mvp.py
python src/download/fetch_global_phase2.py
python src/metrics/calc_smm_global.py
python src/metrics/calc_mechanism_carbon_global.py

# Stage 2: Statistical Inference, Robustness & Attribution
python src/stats/check_double_edged_mvp.py
python src/stats/verify_mechanism_mvp.py
python src/stats/analyze_global_phase2.py
python src/stats/robustness_checks_phase2.py
python src/stats/verify_soil_and_nirv.py
python src/stats/calc_regional_and_sensitivity.py
python src/stats/analyze_evolution_attribution.py

# Stage 3: CMIP6 Multi-Model Diagnosis, Projections & Unified-Depth Control (1.0°)
python src/cmip6/run_cmip6_phase3.py --all
python src/cmip6/export_cmip6_spatial_and_robustness.py
python src/cmip6/run_cmip6_npp16.py
python src/analysis/cmip6_mrsos_depth_control.py

# Stage 4: Publication Figures (Figs. 1–7, SFigs. 1–19), SI Tables & Source Data
python src/viz/generate_si_tables_batch12.py
python src/viz/generate_si_tables_batch34.py
python src/viz/plot_fig1.py
python src/viz/plot_fig2.py
python src/viz/plot_fig3.py
python src/viz/plot_fig4.py
python src/viz/plot_fig5.py
python src/viz/plot_fig6.py
python src/viz/plot_fig7.py
python src/viz/plot_si_batch12.py
python src/viz/plot_si_batch34.py
python src/viz/plot_sfig19_mrsos_depth.py
python src/viz/build_source_data.py
```

---

## License

This project is released under the [MIT License](LICENSE).
