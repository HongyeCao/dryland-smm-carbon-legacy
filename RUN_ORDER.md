# Exact Execution Order (`RUN_ORDER.md`)

Activate the Conda environment first:
```bash
conda env create -f environment.yml
conda activate smm_nc
```

## Stage 1: Observational Harmonization, Soil Moisture Memory & Recovery Metrics
1. `src/metrics/calc_smm_global.py` — Detrended, deseasonalized lag-1 $\tau_{\mathrm{root}}$ (GLEAM v4.3a, ERA5-Land) and lag 1--6 exponential decay check.
2. `src/metrics/calc_mechanism_carbon_global.py` — Active growing season, severe/mild drought detection, $T_{\mathrm{hydro}}$ / $T_{\mathrm{resid}}$ decomposition, and 45-year GLEAM evolution.
3. `src/audit/audit_stage1_carbon_dedup.py` — Calendar-month deduplicated cumulative negative GPP anomaly burden ledger ($C_{\mathrm{dur}}$, $C_{\mathrm{rec}}$, $C_{\mathrm{tot}}$).

## Stage 2: Attribution, CMIP6 Multi-Model Diagnostics & R1--R4 Evidence Closure
4. `src/cmip6/run_cmip6_phase3.py` — Pangeo CMIP6 10-ESM GPP (`mrso`, `mrsol`, `mrsos`) & 15-ESM NPP streaming, Oudin-PET SPEI-3, observational constraint, LOMO, and dynamic masks.
5. `src/audit_r1_r4/r1_pure_met_drought.py` through `r4_memory_ratchet_deconfounded.py` — Pure meteorological drought two-part model, GLDAS `RootMoist_inst` stratification, multi-GPP/fire-free ledgers, and deconfounded compound memory ratchet.

## Stage 3: v6 Pre-Submission Scientific Audit (Phase 0--4, `SEED = 2026`)
6. `src/audit_v6/phase1_p0_audit.py` — P0-1..P0-8 algebraic recovery identity, 45-yr continuous trend + BH-FDR, unified pixel-median reconciliation, CMIP6 manifest, dynamic mask ratio reconciliation, and unified natural dryland mask audit.
7. `src/audit_v6/phase2_4_p1_robustness.py` — P1-1..P1-17 compound occurrence Logit, prior-drought controls, 1/2/3/6-mo legacy windows, $B = 10,000$ spatial-block Bootstrap, $\tau_{\mathrm{root}}$ MBB, Common-5 fair comparison, pure-historical calibration, 3-way dynamic dryland partition (with AI-only check), and depth-matched P90.

## Stage 4: Publication Figures (600 DPI), Source Data & LaTeX Compilation
8. `src/viz/plot_fig1.py` .. `plot_fig7.py`, `plot_si_batch12.py`, `plot_si_batch34.py`, `plot_sfig20_22_audits.py`, `generate_r1_r4_si_assets.py`.
9. `src/viz/build_source_data.py` — Generates `outputs/Source_Data.xlsx`.
10. Compile `latex_submission/main.tex` (`pdflatex` + `bibtex` + `pdflatex` $\times 2$) and `latex_submission/si.tex` (`pdflatex` $\times 2$).
