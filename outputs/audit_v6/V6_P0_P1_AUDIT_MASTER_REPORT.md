# Nature Communications v6 Pre-Submission Scientific Audit Master Report (Phase 0–4)

**Project Root**: `/mnt/e/smm_drought_nc`  
**Audit Pipeline**: `src/audit_v6/phase1_p0_audit.py` & `src/audit_v6/phase2_4_p1_robustness.py`  
**Fixed Random Seed**: `SEED = 2026`  
**Data Integrity Policy**: Zero raw data modification, zero manual number adjustments, full disclosure of both significant and non-significant/nuanced results, all values traced strictly to raw code, NetCDF, and CSV outputs.

---

## 1. Executive Summary Matrix (PASS / ACTION-REQUIRED / NUANCED)

| ID | Audit Item | Status | Primary Evidence CSV | Core Audit Verdict & Action for Next Stage |
| :--- | :--- | :---: | :--- | :--- |
| **P0-1** | Hydrological recovery time decomposition (`T_total == T_hydro + T_resid`) | **PASS** | `hydro_recovery_time_audit.csv` | Exact event-level algebraic identity verified (`max_err = 0.0` across all `275,997` events). Bin 6 `T_hydro,raw > T_total` (`4.63` vs `3.71` GS mo on `0<tau<=24`) is explained by **31.8%** of events where deep SM recovers *after* GPP plus 24-mo right-censoring (`5.30%` vs `2.16%`). Add explicit definition note in Methods & STable 4. |
| **P0-2 & P1-10** | 45-yr memory evolution window symmetry & BH-FDR correction | **ACTION-REQUIRED (Text)** | `historical_memory_trend_audit.csv` | Original 22-yr vs 23-yr (`1980–2001` vs `2002–2024`) yields `21.9%` sig+ / `24.4%` sig− ($p<0.05$) and **`17.7%` sig+ / `21.0%` sig− (BH-FDR $q<0.05$)**. Symmetric 22-yr vs 22-yr (`1980–2001` vs `2003–2024`) yields `17.0%` vs `22.3%` (FDR). Continuous 45-yr rolling 11-yr AR(1)-adjusted slope yields `4.4%` vs `6.7%` ($p<0.05$) and `0.87%` vs `1.76%` (FDR); 9×5-yr blocks yield `3.3%` vs `4.9%` ($p<0.05$) and `0.0%` (FDR, low power $df=7$). Update text/SI to report BH-FDR and continuous-series caveats transparently. |
| **P0-3 & P0-4** | High/Low memory split & R4 sample reconciliation (`8.8%` vs `8.6%`) | **ACTION-REQUIRED (Align)** | `event_sample_reconciliation.csv` | Root cause locked: `STable 6` used **event-level median** on `tau > 0` (`N=275,997`, `tau_med=5.110 mo` → `138,003 / 137,994`, raw `+8.85%`), whereas `STable 20` used **pixel-level median** on `0 < tau <= 24` (`N=275,574`, `tau_med=5.326 mo` → `128,665 / 146,909`, raw `+8.57%`). **Official Unified Baseline**: Pixel-level median on `0 < tau <= 24` (`N=275,574`, `+8.57%` / `+7.34 g C m⁻²`, `1.85 Pg C`); retain event-level median (`+8.85%`) as SI sensitivity row. |
| **P0-5** | CMIP6 model manifest & independent family counts | **ACTION-REQUIRED (Fix)** | `cmip6_model_manifest.csv` | **SSP2-4.5**: `5` models = **`4` families** (`CNRM-CM6-1` & `CNRM-ESM2-1` share `CNRM-CERFACS`). **SSP5-8.5**: `10` models = **`8` families** (`CNRM × 2`, `CanESM × 2`). **NPP-15**: `15` models = `11` institutional families (grouping `CESM2` + `CESM2-WACCM` under NCAR; `12` if separated). Fix `n_fam` in `main.tex`, `si.tex`, and `STable 10/16`. |
| **P0-6** | Dynamic mask ratio-of-medians vs median-of-modelwise deltas | **ACTION-REQUIRED (Clarify)** | `dynamic_mask_modelwise_ratios.csv` | Late-century SSP2-4.5: ratio of medians = **`+37.3%`** (`40.99 / 29.84 Pg C`), median of modelwise ratios = **`+26.3%`**. Late-century SSP5-8.5: ratio of medians = **`+50.4%`** (`61.32 / 40.77 Pg C`), median of modelwise ratios = **`+53.5%`**. Explicitly label both metrics to eliminate arithmetic ambiguity. |
| **P0-7** | Exact SPEI-3 & core variable definition dictionary | **PASS** | `variable_definition_dictionary.csv` | Complete code-verified dictionary locked: Obs `0.25°` uses SPEIbase v2.x log-logistic (`spei03.nc`); CMIP6 `1.0°` & paired `1.0°` OBS use Oudin-PET Gaussian calendar-month z-score (`compute_spei3_oudin`). |
| **P0-8** | Unified natural dryland mask (`crop_pct <= 20%`) for Obs vs CMIP6 | **PASS** | `dryland_mask_audit.csv` | Restricting `1.0°` domain from all vegetated drylands (`3,275` pix) to unified natural drylands (`2,763` pix, `crop_pct <= 20%`) leaves all CMIP6 conclusions invariant: `T_resid` bias `-81.90%` vs `-81.87%`, `P90` bias `-38.19%` vs `-38.44%`, SSP5-8.5 spatial ratio `4.54×` vs `4.59×`. |
| **P1-1, P1-2, P1-9** | $\tau_{\mathrm{root}}$ MBB uncertainty & near-24-mo censoring exclusion | **PASS** | `p1_tau_mbb_and_censoring_audit.csv` | Moving-Block Bootstrap (`block=12 mo, B=500, n=3,000` pix): median `SE(tau) = 0.627 mo` (IQR `0.411`), median CV `11.3%`, median High/Low regime stability **`98.40%`**. Excluding `tau > 22, 20, 18 mo` keeps $b_{\mathrm{P90}} = +0.274\text{ to }+0.279$ (all $p_{\mathrm{cl5}} \le 2.1 \times 10^{-6}$). |
| **P1-3** | Compound occurrence probability vs conditional carbon loss | **PASS** | `p1_r4_occurrence_prob_logit.csv` | Unconditional compound rates are similar (`22.39%` High vs `22.94%` Low), but after controlling for drought frequency, AI, and PFT in $5^\circ$-cluster Logit, high memory significantly **increases** compound occurrence odds: High vs Low **`OR = 1.175`** (`[1.092, 1.265]`, $p = 1.5 \times 10^{-5}$); continuous $\tau_{\mathrm{root}}$ **`OR = 1.040 / mo`** (`[1.029, 1.051]`, $p = 8.3 \times 10^{-13}$). |
| **P1-4** | Legacy vs New incremental deficit baseline window sensitivity | **PASS** | `p1_r4_legacy_window_sensitivity.csv` | Across `1, 2, 3, 6`-month pre-drought baseline windows, High-Mem legacy share is `47.9%`, `44.1%`, `42.9%`, `44.8%` (new incremental deficit `52.1%–57.1%`); Low-Mem legacy share is `44.9%`, `41.5%`, `41.1%`, `41.7%`. Core finding (new incremental deficit > 50% of compound loss) is fully robust. |
| **P1-5** | Controlling for previous drought severity & inter-drought gap | **PASS** | `p1_r4_prev_drought_controls.csv` | Adding `prev_peak_spei`, `prev_dur`, `prev_c_tot`, and `gap_mo` (`N = 239,507` subsequent events) **strengthens** High-Mem compound penalty (`+15.96 → +19.37 g C m⁻²`, $p = 1.1 \times 10^{-14}$) and preserves continuous interaction $\beta_3$ (`+1.313 → +1.335 g C m⁻² mo⁻¹`, `95% CI [+0.617, +2.053]`, $p = 2.7 \times 10^{-4}$). |
| **P1-7 & P1-8** | $B=10,000$ spatial-block Bootstrap & matching coverage/cluster SEs | **PASS (with nuance)** | `p1_r4_boot10k_and_matching_cluster.csv` | $B=10,000$ $5^\circ$-block Boot: High−Low Abs **`+9.16 g C m⁻²`** (`[+5.37, +13.06]`, $p=0.0001$), Rel **`+9.40 pp`** (`[+4.89, +14.00]`, $p=0.0002$); $2^\circ$-block Boot: Abs **`+7.12`** ($p=0.0001$), Rel **`+6.70 pp`** ($p=0.0001$). **Nuance to report**: under $5^\circ$-cluster SEs, PFT×AI matching (`88.1%` / `86.5%` coverage) is borderline (`p = 0.051` High, `p = 0.120` Low); Same-Pixel matching has `2.59%` / `2.42%` coverage (`p = 0.0021` High, `p = 0.0208` Low). |
| **P1-13 & P1-14** | CMIP6 Common-5 fair comparison & pure-historical calibration | **PASS (with nuance)** | `p1_cmip6_common5_and_stitching.csv` | On paired Common-5 models (`2071–2100`), SSP5-8.5 exceeds SSP2-4.5 in both compound rate (`31.8%` vs `28.1%`) and OC $C_{\mathrm{tot}}$ (`34.45` vs `29.84 Pg C`). Pure historical (`1985–2014`) calibration lowers projected OC $C_{\mathrm{tot}}$ by `8.9%–14.3%` (`26.27 Pg C` SSP2-4.5; `34.92 Pg C` SSP5-8.5 10-ESM), confirming `3.3×–4.1×` amplification without modern stitching. |
| **P1-16** | Dynamic dryland 3-way partition & AI-only (no GPP filter) check | **PASS (Major Insight)** | `p1_cmip6_dynamic_3way_and_depth_p90.csv` | Common-5 late-century vegetated dryland expansion (`+25.8%` SSP2-4.5; `+47.5%` SSP5-8.5) is dominated by newly added area (`7.97` / `14.68 Mkm²`) with tiny exits (`0.47` / `0.77 Mkm²`). Under **AI-only (`AI < 0.65`, no GPP filter)**, net expansion is **`+12.1%` (SSP2-4.5)** and **`+23.3%` (SSP5-8.5)**—showing roughly half of vegetated-dryland expansion reflects climatic aridification and half reflects CO₂ greening crossing the `200 g C m⁻² yr⁻¹` threshold. |
| **P1-17** | Depth-matched CMIP6 P90 total recovery time check | **PASS** | `p1_cmip6_dynamic_3way_and_depth_p90.csv` | GPP $T_{\mathrm{total,P90}}$ is physically invariant to soil moisture depth (`mrso`, `mrsol`, `mrsos`). Across the exact 8-ESM `0–100 cm mrsol` subset (`5.51` vs `6.95` GS mo, **`-20.6%`**) and 10-ESM `mrso`/`mrsos` (`5.47` vs `6.95` GS mo, **`-21.3%`**), CMIP6 consistently underestimates P90 vegetation recovery. |

---

## 2. Detailed Official Reference Tables (Module A: Phase 0–1)

### 2.1 Hydrological Recovery Time Decomposition Audit (P0-1)
*Source: [`hydro_recovery_time_audit.csv`](file:///mnt/e/smm_drought_nc/outputs/audit_v6/hydro_recovery_time_audit.csv)*  
- **Start anchor**: Meteorological drought termination `t_end_met` (first month `SPEI-3 >= -0.5`).  
- **Units**: Active growing-season (GS) months, right-censored at `24` GS months.  
- **Event-level assertions**: `max(|T_total - (T_hydro + T_resid)|) = 0.0` and `max(|T_hydro - min(T_hydro_raw, T_total)|) = 0.0` across all `275,997` events.

| Stratum | $N_{\mathrm{events}}$ | Mean $\tau_{\mathrm{root}}$ (mo) | $T_{\mathrm{total}}$ (GS mo) | $T_{\mathrm{hydro,raw}}$ (GS mo) | $T_{\mathrm{hydro}}$ (GS mo) | $T_{\mathrm{resid}}$ (GS mo) | Hydro Share (%) | Resid Share (%) | $T_{\mathrm{hydro,raw}} > T_{\mathrm{total}}$ (%) | Censored $T_{\mathrm{hydro,raw}}$ (%) | Censored $T_{\mathrm{total}}$ (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All (`tau > 0`) | 275,997 | 5.71 | 2.82 | 2.99 | 1.28 | 1.54 | 45.46% | 54.54% | 28.17% | 1.65% | 0.87% |
| **Primary (`0 < tau <= 24`)** | **275,574** | **5.68** | **2.81** | **2.99** | **1.28** | **1.53** | **45.48%** | **54.52%** | **28.16%** | **1.63%** | **0.86%** |
| Bin 1 | 56,396 | 1.60 | 1.98 | 2.08 | 0.78 | 1.21 | 39.11% | 60.89% | 29.48% | 0.40% | 0.31% |
| Bin 2 | 45,776 | 3.79 | 2.55 | 2.11 | 1.06 | 1.49 | 41.59% | 58.41% | 23.51% | 0.36% | 0.40% |
| Bin 3 | 44,739 | 4.82 | 2.86 | 2.66 | 1.32 | 1.54 | 46.08% | 53.92% | 26.42% | 0.66% | 0.56% |
| Bin 4 | 43,128 | 5.94 | 2.96 | 3.07 | 1.41 | 1.55 | 47.74% | 52.26% | 27.74% | 1.11% | 0.76% |
| Bin 5 | 42,850 | 7.62 | 3.11 | 3.73 | 1.58 | 1.52 | 50.92% | 49.08% | 30.05% | 2.50% | 1.21% |
| Bin 6 | 42,685 | 11.77 | 3.71 | 4.63 | 1.71 | 2.01 | 45.97% | 54.03% | 31.76% | 5.30% | 2.16% |

### 2.2 45-Year Memory Evolution & Benjamini–Hochberg FDR Audit (P0-2 & P1-10)
*Source: [`historical_memory_trend_audit.csv`](file:///mnt/e/smm_drought_nc/outputs/audit_v6/historical_memory_trend_audit.csv)*

| Method | $N_{\mathrm{pixels}}$ | Area-Wtd Mean | Median | Area Pos (%) | Sig+ ($p<0.05$) | Sig− ($p<0.05$) | Sig+ (**FDR $q<0.05$**) | Sig− (**FDR $q<0.05$**) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Epoch Original: 22-yr (`1980–2001`) vs 23-yr (`2002–2024`) | 37,036 | −0.407 mo | −0.009 mo | 51.24% | 21.93% | 24.43% | **17.71%** | **20.97%** |
| Epoch Symmetric: 22-yr (`1980–2001`) vs 22-yr (`2003–2024`) | 38,279 | −0.503 mo | −0.050 mo | 50.16% | 21.05% | 25.71% | **16.97%** | **22.25%** |
| Continuous 45-yr Rolling 11-yr AR(1)-Adj (mo/dec) | 38,176 | −0.070 | +0.001 | 51.04% | 4.42% | 6.68% | **0.87%** | **1.76%** |
| Continuous 45-yr 9×5-yr Non-Overlap Blocks (mo/dec) | 37,760 | −0.207 | −0.081 | 45.96% | 3.30% | 4.93% | **0.00%** | **0.00%** |

> **Scientific Interpretation**: Both epoch-contrast methods confirm widespread spatially divergent memory shifts (roughly 50–51% positive, 49–50% negative), with **17.0%–17.7%** significantly lengthening and **21.0%–22.3%** significantly shortening even after strict BH-FDR ($q<0.05$) across ~38,000 pixels. Continuous linear trend tests have far lower pixel-level statistical power under serial autocorrelation (rolling 11-yr) or short block degrees of freedom ($df=7$ for 9×5-yr blocks), reinforcing that the historical signal is predominantly **regional divergence rather than a uniform global monotonic trend**.

### 2.3 Unified High/Low Memory Sample & R4 Reconciliation (P0-3 & P0-4)
*Source: [`event_sample_reconciliation.csv`](file:///mnt/e/smm_drought_nc/outputs/audit_v6/event_sample_reconciliation.csv)*

| Grouping Scheme | $N_{\mathrm{events}}$ | $\tau_{\mathrm{med}}$ (mo) | Regime | $N_{\mathrm{regime}}$ | $N_{\mathrm{iso}}$ | $N_{\mathrm{cmp}}$ | Cmp Rate (%) | Iso $C_{\mathrm{tot}}$ ($\text{g C m}^{-2}$) | Cmp $C_{\mathrm{tot}}$ ($\text{g C m}^{-2}$) | Raw $\Delta$ ($\text{g C m}^{-2}$) | Raw Amp (%) | Cmp Total (Pg C) |
| :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **UNIFIED Pixel-Median (`0<tau<=24`, Official)** | **275,574** | **5.326** | **High** | **128,665** | **99,861** | **28,804** | **22.39%** | **85.66** | **93.00** | **+7.34** | **+8.57%** | **1.85** |
| **UNIFIED Pixel-Median (`0<tau<=24`, Official)** | **275,574** | **5.326** | **Low** | **146,909** | **113,208** | **33,701** | **22.94%** | **67.96** | **63.62** | **−4.34** | **−6.39%** | **1.47** |
| Sensitivity: Event-Median (`0<tau<=24`) | 275,574 | 5.104 | High | 137,788 | 107,110 | 30,678 | 22.26% | 85.54 | 93.20 | +7.67 | +8.96% | 1.98 |
| Sensitivity: Event-Median (`0<tau<=24`) | 275,574 | 5.104 | Low | 137,786 | 105,959 | 31,827 | 23.10% | 66.87 | 61.69 | −5.19 | −7.75% | 1.35 |
| Legacy `STable 6`: Event-Median (`tau>0`) | 275,997 | 5.110 | High | 138,003 | 107,230 | 30,773 | 22.30% | 85.50 | 93.07 | +7.57 | +8.85% | 1.98 |
| Legacy `STable 6`: Event-Median (`tau>0`) | 275,997 | 5.110 | Low | 137,994 | 106,132 | 31,862 | 23.09% | 66.92 | 61.75 | −5.16 | −7.71% | 1.35 |

### 2.4 CMIP6 Model Families, Dynamic Mask Ratios & Unified Natural Dryland Mask (P0-5, P0-6, P0-8)
*Sources: [`cmip6_model_manifest.csv`](file:///mnt/e/smm_drought_nc/outputs/audit_v6/cmip6_model_manifest.csv), [`dynamic_mask_modelwise_ratios.csv`](file:///mnt/e/smm_drought_nc/outputs/audit_v6/dynamic_mask_modelwise_ratios.csv), [`dryland_mask_audit.csv`](file:///mnt/e/smm_drought_nc/outputs/audit_v6/dryland_mask_audit.csv)*

- **Model Family Counts (P0-5)**:
  - `CMIP6_GPP_SSP245`: **5 models / 4 independent families** (`BCC`, `CNRM-CERFACS` [2: `CNRM-CM6-1`, `CNRM-ESM2-1`], `CCCma`, `IPSL`).
  - `CMIP6_GPP_SSP585`: **10 models / 8 independent families** (`BCC`, `NCAR`, `CNRM-CERFACS` [2], `CCCma` [2: `CanESM5`, `CanESM5-CanOE`], `INM`, `IPSL`, `MPI-M`, `MOHC`).
  - `CMIP6_NPP_15ESM`: **15 models / 11 institutional families** (when grouping `CESM2` + `CESM2-WACCM` under NCAR; `12` if separated).
- **Dynamic vs Fixed Mask Reconciliation (P0-6)**:

| Scenario | Period | $n$ | Fixed OC $C_{\mathrm{tot}}$ Med (IQR, Pg C) | Dynamic OC $C_{\mathrm{tot}}$ Med (IQR, Pg C) | Ratio of Ensemble Medians (%) | Median of Modelwise Deltas (%) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| SSP2-4.5 | 2041–2070 | 5 | 26.95 (11.43) | 31.56 (14.81) | **+17.1%** | **+17.0%** |
| SSP2-4.5 | 2071–2100 | 5 | 29.84 (14.24) | 40.99 (18.63) | **+37.3%** | **+26.3%** |
| SSP5-8.5 | 2041–2070 | 10 | 33.45 (15.34) | 42.48 (17.84) | **+27.0%** | **+25.9%** |
| SSP5-8.5 | 2071–2100 | 10 | 40.77 (25.29) | 61.32 (28.26) | **+50.4%** | **+53.5%** |

- **Unified Natural Dryland Mask (`1.0°`, `crop_pct <= 20%`, P0-8)**:
  - All Vegetated Drylands (`3,275` pix): `T_resid` bias = **`−81.90%`** (`0.33` vs `1.81` GS mo), `P90` bias = **`−38.19%`** (`4.24` vs `6.86` GS mo), SSP5-8.5 spatial ratio = **`4.54×`** (`47.38 / 10.43 Pg C`).
  - Unified Natural Drylands (`2,763` pix, `crop_pct <= 20%`): `T_resid` bias = **`−81.87%`** (`0.35` vs `1.92` GS mo), `P90` bias = **`−38.44%`** (`4.50` vs `7.31` GS mo), SSP5-8.5 spatial ratio = **`4.59×`** (`38.53 / 8.40 Pg C`).

---

## 3. Detailed Official Reference Tables (Module B: Phase 2–4 P1 Robustness)

### 3.1 R4 Deep Robustness: Occurrence Logit, Previous-Drought Controls, Legacy Window & $B=10,000$ Bootstrap (P1-3 to P1-8)
*Sources: [`p1_r4_occurrence_prob_logit.csv`](file:///mnt/e/smm_drought_nc/outputs/audit_v6/p1_r4_occurrence_prob_logit.csv), [`p1_r4_prev_drought_controls.csv`](file:///mnt/e/smm_drought_nc/outputs/audit_v6/p1_r4_prev_drought_controls.csv), [`p1_r4_legacy_window_sensitivity.csv`](file:///mnt/e/smm_drought_nc/outputs/audit_v6/p1_r4_legacy_window_sensitivity.csv), [`p1_r4_boot10k_and_matching_cluster.csv`](file:///mnt/e/smm_drought_nc/outputs/audit_v6/p1_r4_boot10k_and_matching_cluster.csv)*

1. **Compound Occurrence Probability (P1-3)**:
   - Unconditional rates: High-Mem **`22.39%`** (`95% CI [20.97%, 23.80%]`), Low-Mem **`22.94%`** (`95% CI [21.30%, 24.59%]`).
   - Controlled $5^\circ$-cluster Logit (drought freq + AI + PFT, `N = 275,574`): High vs Low **`OR = 1.175`** (`[1.092, 1.265]`, $p = 1.51 \times 10^{-5}$); continuous $\tau_{\mathrm{root}}$ **`OR = 1.040 / mo`** (`[1.029, 1.051]`, $p = 8.33 \times 10^{-13}$).
2. **Controlling for Previous Drought Severity & Inter-Drought Gap (P1-5, `N = 239,507` subsequent events)**:
   - High-Mem compound effect: Base **`+15.96 g C m⁻²`** (`SE=2.24`, $p=9.4 \times 10^{-13}$) $\rightarrow$ +Prev-Drought Controls **`+19.37 g C m⁻²`** (`SE=2.51`, $p=1.1 \times 10^{-14}$).
   - Low-Mem compound effect: Base **`+7.97 g C m⁻²`** (`SE=2.36`, $p=7.3 \times 10^{-4}$) $\rightarrow$ +Prev-Drought Controls **`+10.70 g C m⁻²`** (`SE=2.38`, $p=6.9 \times 10^{-6}$).
   - Continuous interaction $\beta_3 (\mathrm{Compound} \times \tau_{\mathrm{root}})$: Base **`+1.313 g C m⁻² mo⁻¹`** (`[+0.590, +2.036]`, $p=3.7 \times 10^{-4}$) $\rightarrow$ +Prev-Drought Controls **`+1.335 g C m⁻² mo⁻¹`** (`[+0.617, +2.053]`, $p=2.7 \times 10^{-4}$).
3. **Legacy vs New Baseline Window Sensitivity (P1-4)**:
   - High-Mem (`N=28,804` cmp): Legacy share = `47.9%` (1-mo), `44.1%` (2-mo), `42.9%` (3-mo), `44.8%` (6-mo) → New incremental deficit = **`52.1%–57.1%`**.
   - Low-Mem (`N=33,701` cmp): Legacy share = `44.9%` (1-mo), `41.5%` (2-mo), `41.1%` (3-mo), `41.7%` (6-mo) → New incremental deficit = **`55.1%–58.9%`**.
4. **$B=10,000$ Spatial-Block Bootstrap & Matching Coverage / Cluster SEs (P1-7 & P1-8)**:

| Test | Regime | $N$ / Pairs | Coverage (%) | Clusters | Estimate | Naive/Boot SE | $5^\circ$ Cluster SE | 95% CI | $p_{\mathrm{cluster}}$ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| Boot $B=10,000$ ($5^\circ\times 5^\circ$) Abs Gap | High − Low | 275,574 | 100.0% | 346 | **+9.16 g C m⁻²** | 1.94 | 1.94 | [+5.37, +13.06] | **0.0001** |
| Boot $B=10,000$ ($5^\circ\times 5^\circ$) Rel Gap | High − Low | 275,574 | 100.0% | 346 | **+9.40 pp** | 2.32 | 2.32 | [+4.89, +14.00] | **0.0002** |
| Boot $B=10,000$ ($2^\circ\times 2^\circ$) Abs Gap | High − Low | 275,574 | 100.0% | 1,370 | **+7.12 g C m⁻²** | 1.30 | 1.30 | [+4.57, +9.70] | **0.0001** |
| Boot $B=10,000$ ($2^\circ\times 2^\circ$) Rel Gap | High − Low | 275,574 | 100.0% | 1,370 | **+6.70 pp** | 1.62 | 1.62 | [+3.56, +9.90] | **0.0001** |
| 1:1 PFT×AI Matching | High-Mem | 25,366 | 88.1% | 260 | +7.48 g C m⁻² | 0.72 | 3.84 | [−0.04, +15.01] | 0.0511 |
| 1:1 PFT×AI Matching | Low-Mem | 29,157 | 86.5% | 309 | +6.77 g C m⁻² | 0.52 | 4.36 | [−1.77, +15.31] | 0.1203 |
| 1:1 Same-Pixel Matching | High-Mem | 747 | 2.59% | 133 | +20.02 g C m⁻² | 3.77 | 6.52 | [+7.24, +32.81] | **0.0021** |
| 1:1 Same-Pixel Matching | Low-Mem | 814 | 2.42% | 169 | +17.97 g C m⁻² | 2.88 | 7.78 | [+2.73, +33.22] | **0.0208** |

### 3.2 $\tau_{\mathrm{root}}$ Moving-Block Bootstrap & Censoring Boundary Audit (P1-1, P1-2, P1-9)
*Source: [`p1_tau_mbb_and_censoring_audit.csv`](file:///mnt/e/smm_drought_nc/outputs/audit_v6/p1_tau_mbb_and_censoring_audit.csv)*

- **MBB (`block = 12 mo`, `B = 500`, `n = 3,000` stratified dryland pixels)**: Median `SE(tau) = 0.627 mo` (IQR `0.411 mo`), median CV = **`11.3%`**, median High/Low regime assignment stability = **`98.40%`** (mean `64.19%` reflects pixels lying directly near the `5.33 mo` median threshold).
- **Near-24-mo Boundary Exclusion (`5-cov` $5^\circ\times 5^\circ$ spatial-cluster OLS)**:
  - `0 < tau <= 24 mo` (`36,067` pix): $b_{\mathrm{res}} = +0.0093$ ($p = 2.0\times 10^{-6}$), $b_{\mathrm{P90}} = +0.274$ ($p = 2.1\times 10^{-6}$), $b_{\mathrm{ext6}} = +0.0086$ ($p = 6.6\times 10^{-6}$).
  - `0 < tau <= 22 mo` (`36,036` pix, −31): $b_{\mathrm{res}} = +0.0095$, $b_{\mathrm{P90}} = +0.277$, $b_{\mathrm{ext6}} = +0.0087$ (all $p \le 4.6\times 10^{-6}$).
  - `0 < tau <= 20 mo` (`35,979` pix, −88): $b_{\mathrm{res}} = +0.0098$, $b_{\mathrm{P90}} = +0.279$, $b_{\mathrm{ext6}} = +0.0088$ (all $p \le 2.7\times 10^{-6}$).
  - `0 < tau <= 18 mo` (`35,866` pix, −201): $b_{\mathrm{res}} = +0.0104$, $b_{\mathrm{P90}} = +0.274$, $b_{\mathrm{ext6}} = +0.0086$ (all $p \le 1.7\times 10^{-6}$).

### 3.3 CMIP6 Common-5, Modern Stitching, Dynamic 3-Way Partition & Depth-Matched P90 (P1-13 to P1-17)
*Sources: [`p1_cmip6_common5_and_stitching.csv`](file:///mnt/e/smm_drought_nc/outputs/audit_v6/p1_cmip6_common5_and_stitching.csv), [`p1_cmip6_dynamic_3way_and_depth_p90.csv`](file:///mnt/e/smm_drought_nc/outputs/audit_v6/p1_cmip6_dynamic_3way_and_depth_p90.csv)*

1. **Common-5 Fair Scenario Comparison & Pure-Historical (`1985–2014`) Calibration (P1-13 & P1-14)**:

| Ensemble | Scenario | Period | $n$ | Cmp Rate Med (%) | OC $C_{\mathrm{tot}}$ Modern-Stitch Med (IQR, Pg C) | OC $C_{\mathrm{tot}}$ Pure-Hist Med (IQR, Pg C) | Pure-Hist vs Stitch (%) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Common-5 | SSP2-4.5 | 2041–2070 | 5 | 26.0% | 26.95 (11.43) | 22.87 (12.54) | −15.1% |
| Common-5 | SSP2-4.5 | 2071–2100 | 5 | **28.1%** | **29.84 (14.24)** | **26.27 (14.32)** | −12.0% |
| Common-5 | SSP5-8.5 | 2041–2070 | 5 | 26.7% | 27.53 (17.66) | 25.07 (18.22) | −8.9% |
| Common-5 | SSP5-8.5 | 2071–2100 | 5 | **31.8%** | **34.45 (29.73)** | **31.38 (29.58)** | −8.9% |
| All-10 | SSP5-8.5 | 2041–2070 | 10 | 33.3% | 33.45 (15.34) | 29.00 (14.66) | −13.3% |
| All-10 | SSP5-8.5 | 2071–2100 | 10 | **35.0%** | **40.77 (25.29)** | **34.92 (23.48)** | −14.3% |

2. **Dynamic Dryland 3-Way Partition & AI-Only (No GPP Filter) Sensitivity (P1-16, Common-5 `2071–2100` vs `1985–2014`, Baseline Median `30.35 Mkm²`)**:

| Scenario | Persistent Dryland ($\text{Mkm}^2$, IQR) | Newly Added Dryland ($\text{Mkm}^2$, IQR) | Exited Dryland ($\text{Mkm}^2$, IQR) | Net Veg-Dryland Change (%, IQR) | **AI-Only (`AI<0.65`, No GPP Filter) Change (%, IQR)** |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **SSP2-4.5** | 30.00 (3.84) | 7.97 (1.02) | 0.47 (0.22) | **+25.8% (2.0%)** | **+12.1% (5.0%)** |
| **SSP5-8.5** | 30.10 (3.81) | 14.68 (3.01) | 0.77 (0.96) | **+47.5% (2.5%)** | **+23.3% (2.0%)** |

3. **Depth-Matched P90 Total Recovery Time Check (P1-17)**:
   - `mrso` (10 ESMs, total column): OBS `6.95` vs MME `5.47` GS mo (IQR `1.13`), bias = **`−21.3%`**.
   - `mrsol` (exact 8-ESM `0–100 cm` subset): OBS `6.95` vs MME `5.51` GS mo (IQR `1.25`), bias = **`−20.6%`**.
   - `mrsos` (10 ESMs, `0–10 cm`): OBS `6.95` vs MME `5.47` GS mo (IQR `1.13`), bias = **`−21.3%`**.

---

## 4. Checklist of Required Manuscript & SI Updates for Next Stage

1. **`main.tex` & `si.tex` (P0-1)**: Add a concise note in Methods & `STable 4` explaining that `T_hydro = min(T_hydro,raw, T_total)` and `T_resid = max(0, T_total - T_hydro,raw)` satisfy `T_total == T_hydro + T_resid` identically per event, and why `T_hydro,raw` exceeds `T_total` in Bin 6 (`31.8%` deep SM lag + `5.3%` 24-mo right-censoring).
2. **`main.tex` & `si.tex` (P0-2 & P1-10)**: Report BH-FDR ($q<0.05$) significant area fractions (`17.7%` lengthening vs `21.0%` shortening; symmetric 22-yr `17.0%` vs `22.3%`) alongside continuous 45-yr trend caveats.
3. **`main.tex`, `si.tex`, `STable 6`, `STable 20` (P0-3 & P0-4)**: Standardize all main-text and table references to the **unified pixel-level median baseline** (`0 < tau <= 24 mo`, `N = 275,574`, `tau_med = 5.33 mo`, High `128,665` / Low `146,909`, raw `+8.6%` / `+7.34 g C m⁻²`, `1.85 Pg C`), retaining the event-level median (`+8.9%`) as an SI sensitivity row.
4. **`main.tex`, `si.tex`, `STable 10`, `STable 16` (P0-5 & P0-6)**: Correct `SSP2-4.5` family count to **`n_fam = 4`** (`5` models) and `SSP5-8.5` to **`n_fam = 8`** (`10` models); explicitly distinguish **ratio of ensemble medians** (`+37.3%` / `+50.4%`) from **median of modelwise ratios** (`+26.3%` / `+53.5%`).
5. **SI Supplementary Tables / Notes (P0-7, P0-8, P1-1 to P1-17)**: Incorporate the new audit tables (`variable_definition_dictionary.csv`, `dryland_mask_audit.csv`, `p1_r4_occurrence_prob_logit.csv`, `p1_r4_prev_drought_controls.csv`, `p1_r4_legacy_window_sensitivity.csv`, `p1_r4_boot10k_and_matching_cluster.csv`, `p1_tau_mbb_and_censoring_audit.csv`, `p1_cmip6_common5_and_stitching.csv`, `p1_cmip6_dynamic_3way_and_depth_p90.csv`) into the Supplementary Information, transparently reporting cluster-SE nuances on 1:1 matching and the AI-only vs vegetated-dryland decomposition.
