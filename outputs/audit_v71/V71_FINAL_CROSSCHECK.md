# Stage 20 — V7.1 Final Three-Way Scientific Consistency Cross-Check

**Status**: **ALL PASS (`15 / 15` Automated QA + `10 / 10` V7.1 Scientific Consistency Checks)**  
**Compiled Deliverables**:
- `outputs/Manuscript_for_Review.pdf` (**36 pages**, 0 LaTeX errors, 0 undefined refs/cites, min embedded raster **563.4 DPI**)
- `outputs/Supplementary_Information.pdf` (**65 pages**, 0 LaTeX errors, 0 undefined refs/cites)
- `outputs/Source_Data.xlsx` (20 sheets, 140.1 KB)
- `outputs/NC_submission_package.zip` (80 files, 0.56 MB)
- `outputs/latex_submission_overleaf.zip` (10.94 MB)

---

## V7.1 Item-by-Item Traceability & PASS/FAIL Matrix

| ID | Audit Item | Status | Verified Result & Traceability Path |
| :--- | :--- | :---: | :--- |
| **B1** | CMIP6 `0–10 cm mrsos` (`-15.0%` vs `-16.6%`) & `0–100 cm mrsol` (`-20.9%` vs `-17.1%`) | **PASS** | Reconciled in `outputs/audit_v71/b1_mrsos_bias_reconciliation.csv`: `-15.0%` is the 10-ESM ensemble-median ratio (`(2.04-2.40)/2.40`, unweighted midpoint `-14.9%` on both 10-ESM and 8-ESM subsets); `-16.6%` (`mrsos`) and `-20.9%` (`mrsol`; midpoint `-17.1%`) in `STable 16` / `SFig. 22a` reflect the lower-quantile weighted median (`searchsorted(cdf, 0.5)`, 4th of 8). Explicitly documented in `main.tex` Methods, `si.tex` Note 8 & `SFig. 22a` caption, and `STable 16` caption. |
| **B2** | Complete pixel & event selection chain (`76,837 → 46,858 → 39,927 → 36,118 → 36,113 → 36,067`) | **PASS** | Reconciled to the exact single pixel and event in `outputs/audit_v71/b2_sample_selection_flow.csv`: `36,118` (`tau > 0`, `275,997` events) → `36,113` (`0 < tau <= 36 mo`, `275,966` events, excluding 5 extreme-tail pixels / 31 events; 7-Cov +SoilGrids = `36,112`) → `36,067` (`0 < tau <= 24 mo`, `275,574` events, excluding 51 pixels / 423 events vs `tau > 0`, matching exact R3 3-GPP overlap). Added to `STable 1` and `main.tex` Methods. |
| **A2** | Bootstrap iteration & seed consistency | **PASS** | Audited in `outputs/audit_v71/a2_bootstrap_audit.csv`: R4 spatial-block bootstrap = `B = 10,000` (seed `2026`), survival/sample-size audit = `B = 1,000` (seed `42`), $\tau_{\mathrm{root}}$ moving-block bootstrap = `B = 500` (seed `2026`). Explicitly distinguished in `main.tex` Methods. |
| **B3** | Removal of internal version labels (`v6`) | **PASS** | Removed `"v6"` from `Supplementary Note 8` title/TOC in `si.tex` and from narrative text in `main.tex` Data/Code Availability (kept only objective archive directory paths). |
| **B4** | 15-ESM NPP ensemble naming | **PASS** | Zero remnants of `"independent 15-ESM"` or `"expanded 15-ESM"` across `main.tex`, `si.tex`, and `Table 1`; unified as `"complementary 15-ESM NPP-based cross-variable validation (10 overlapping plus 5 additional ESMs)"`. |
| **C1** | SPEIbase version + `1.0°` same-baseline SPEI-3 alignment | **PASS** | Exact NetCDF header verified: **SPEIbase v2.11.0**, `CRU TS 4.09`, native `0.5°` (bilinearly resampled to `0.25°`), `1901–2024` climatology. Strict same-baseline alignment across `1.0°` OBS & all 10 CMIP6 ESMs (`outputs/audit_v71/c1_spei3_baseline_sensitivity.csv`): `-58.8%` (1985–2014 vs 2000–2024), **`-57.2%`** (matched `2000–2024`, 10/10 underest.), **`-53.7%`** (matched `2000–2014`, 10/10 underest.). Integrated in `main.tex` Methods/Discussion & `si.tex` Note 8. |
| **C2** | $T_{\mathrm{resid}}$ right-censoring sensitivity | **PASS** | Verified in `outputs/audit_v71/c2_tresid_censoring_sensitivity.csv`: on `0.25°` OBS (`275,574` events), completely uncensored (`both < 24`, `97.6%` retained) preserves High vs Low (`1.55` vs `1.34` GS mo) and Bin 1→6 (`1.16 → 1.78` GS mo); on `1.0°` CMIP6 vs OBS, MME bias remains `-55.1%` (completely uncensored, 10/10) and `-56.3%` (GPP-uncensored, 10/10). Integrated in `main.tex` Discussion & `si.tex` Note 8. |
| **C3** | Tightening observational/SEM causal wording | **PASS** | `driving 3.94 Pg C` → `accounting for 3.94 Pg C`; SEM verbs converged to `shows simultaneous positive direct associations`, `is positively associated with higher transpiration`, `co-varies with longer root-zone memory`, `identifying a statistically supported opposing indirect greening pathway`; confirmed zero `isolate the causal effect` remnants. |
| **C4** | Accurate domain naming (`crop_pct <= 20%`) | **PASS** | All `"UNEP pure natural drylands"` / `"pure natural drylands"` replaced with `"UNEP-compatible natural-dominated drylands (crop_pct <= 20%)"` / `"natural-dominated drylands"`, and `crop_pct = 0%` unified as `"strictly pristine drylands (crop_pct = 0%)"` across `main.tex`, `si.tex`, `Table 1`, and `STable 1`. |
| **QA** | LaTeX compile, DPI & flagship integrity | **PASS** | Stage 19 flagship `Fig. 1–6` layout 100% preserved; `Manuscript_for_Review.pdf` (36 pp) & `Supplementary_Information.pdf` (65 pp) compile with 0 errors / 0 undefined references; `FINAL_PASS_FAIL_CHECKLIST.md` = 15/15 PASS. |
