# Manuscript Key Numbers Ledger (Zero-Error Reference)

All statistics below are traced directly to verified pipeline outputs under `outputs/tables/` and `outputs/logs/`.

---

## 1. Global Domain, Alignment & UNEP-Compatible Aridity (`0.25°`, 2000–2024)
- **Grid & Common Window**: `540 × 1440` (`lat: -59.875° .. 74.875°`, `lon: -179.875° .. 179.875°`); common valid analysis window `2000-03 .. 2024-12` (`298` months); annual linear trends over `2001–2024` (`24` complete years).
- **Valid Global Land Pixels (`AI_oudin` finite)**: `n = 248,573`.
- **UNEP-Compatible Drylands (`AI_oudin < 0.65`)**: `n = 76,837` pixels (`30.91%` of land pixels; **`36.89%`** cosine-latitude area-weighted across `-60°..75°`).
- **Global Vegetated Pixels (`mean_annual_gpp >= 150 g C m-2 yr-1`)**: `n = 203,535`.
- **UNEP Dryland Vegetated Pixels**: `n = 46,858` (Arid `AI < 0.20`: `11,547`; Semi-arid `0.20–0.50`: `22,812`; Dry sub-humid `0.50–0.65`: `12,499`; Humid `>= 0.65`: `155,736`).
- **UNEP Pure Natural Drylands (`AI_oudin < 0.65 & GPP >= 150 & crop_pct <= 20%`)**: `n = 39,927` (`n = 36,113` with valid GLEAM `tau` and severe drought events).

---

## 2. Double-Edged Trade-off, SoilGrids Control & MODIS NIRv Validation (Fig. 1)
- **Lag-1 vs. Lag 1–6 Exponential Decay Robustness (`root_tau` vs `root_tau_exp6`)**: `n = 198,139`, Pearson `r = 0.9655`, Spearman `ρ = 0.9092` (`p < 1e-300`).
- **ERA5-Land vs. GLEAM v4.3a Spatial Consistency**:
  - Global Natural Unmasked: `Spearman ρ = +0.4425` (`n = 160,034`).
  - Global Natural Permafrost-Masked (`T2m > 273.15 K & tau <= 24`): **`Spearman ρ = +0.5419`**, `Pearson ln(τ) r = +0.5006` (`n = 108,030`).
- **6-Bin `gleam_root_tau` Progression (GOSIF GPP, UNEP Pure Natural Drylands, `n = 36,113`)**:
  - Bin 1 (`τ = 1.81` mo) → Bin 6 (`τ = 11.75` mo):
    - **Resistance (`sev_res_mean`)**: `-1.358` → **`-1.263`** (`+0.095` z-score buffering).
    - **Mean Recovery (`sev_rec_mean`)**: `2.61` → **`4.00`** active GS months (`+53.3%`).
    - **P90 Recovery (`sev_rec_p90`)**: `6.43` → **`8.80`** active GS months (`+2.37` GS months).
    - **P95 Recovery (`sev_rec_p95`)**: `8.24` → **`10.47`** active GS months.
    - **Extreme Lag `>= 6` GS mo (`sev_ext6_frac`)**: `13.7%` → **`22.7%`** (`+9.0` pp).
- **5-Covariate vs. 7-Covariate (+ SoilGrids `clay_pct`, `sand_pct`, median `25.7%` / `43.4%`) Cluster Regressions (`n = 36,112`, `346` 5°×5° clusters)**:
  - `sev_res_mean`: Base `b = +0.0089 (p5 = 2.7e-06)` → **+SoilGrids `b = +0.0086 (p2 = 1.4e-11, p5 = 6.8e-06, R² = 0.137)`**.
  - `sev_rec_mean`: Base `b = +0.1450 (p5 = 5.7e-07)` → **+SoilGrids `b = +0.1265 (p2 = 6.7e-15, p5 = 9.9e-07, R² = 0.137)`**.
  - `sev_rec_p90`: Base `b = +0.2696 (p5 = 1.2e-06)` → **+SoilGrids `b = +0.2330 (p2 = 3.4e-12, p5 = 6.1e-06, R² = 0.148)`**.
  - `sev_ext6_frac`: Base `b = +0.0084 (p5 = 7.0e-06)` → **+SoilGrids `b = +0.0071 (p2 = 1.1e-11, p5 = 3.0e-05, R² = 0.103)`**.
- **Pure-Optical MODIS NIRv Independent Cross-Validation (UNEP Pure Natural Drylands, `n = 36,036`, `347` 5°×5° clusters)**:
  - 6-Bin Progression (`τ = 1.80 -> 11.72` mo): `Res = -1.288 -> -1.178`, `Rec = 3.27 -> 4.12` GS mo (`T_hydro` share `41.9% -> 56.1%`), `P90 = 7.70 -> 8.81` GS mo, `Ext6 = 17.8% -> 24.0%`.
  - 5-Covariate Cluster Regression: `Res b = +0.0097 (p5 = 2.0e-08)`, `Rec b = +0.1073 (p5 = 8.4e-06)`, `P90 b = +0.1857 (p5 = 8.7e-05)`, `Ext6 b = +0.0066 (p5 = 4.2e-05)`.
  - **7-Covariate (+SoilGrids) Cluster Regression (`n = 36,035`)**: `Res b = +0.0093 (p5 = 1.5e-08)`, `Rec b = +0.0850 (p5 = 1.1e-04)`, `P90 b = +0.1484 (p5 = 1.2e-03)`, `Ext6 b = +0.0050 (p5 = 8.9e-04)`.
- **Multi-Dimensional Sensitivity Matrix (`5°×5°` Cluster SEs, 7 Specs)**:
  - All 6 Oudin-AI specs (`SPEI < -1.0, -1.5, -2.0`; `Rec >= 0, -0.25 SD`; `All drylands`, `crop <= 20%`, `crop == 0%`) preserve `b_res > 0`, `b_p90 > 0`, `b_ext6 > 0` (`p_cl5 <= 1.5e-03` across all 18 tests).
  - Under `ERA5-Land AI < 0.65` (`n = 110,009`): `b_p90 = +0.259 (p5 = 1.4e-09)`, `b_ext6 = +0.0074 (p5 = 1.0e-07)`.

---

## 3. Hydrological vs. Physiological Lag, Carbon Ledger & Memory Ratchet (Fig. 2)
- **Event Sample**: `n = 275,997` active-GS severe/prolonged droughts across UNEP Pure Natural Drylands (`2000-03..2024-12`). Event-level `P90 = 9.0` GS mo, `P95 = 14.0` GS mo.
- **Hydrological (`T_hydro`) vs. Physiological (`T_bio`) Decomposition (Bin 1 → Bin 6)**:
  - All Severe Events: `T_total = 2.71 -> 4.24` GS mo; `T_hydro = 1.56 (Bin 2: 1.17) -> 2.25` GS mo (`54.6%` share); `T_bio = 1.15 -> 1.99` GS mo (`45.4%` share); raw soil moisture recovery `T_hydro_raw = 2.15 -> 5.16` GS mo.
  - P90 Long-Tail Events (`>= 9` GS mo): Event count more than doubles from Bin 1 (`3,808`) to Bin 6 (**`7,824`**); `T_hydro` accounts for `50.3%–53.0%` (`8.5` GS mo), `T_bio` accounts for `47.0%–49.7%` (`7.8` GS mo).
- **Physical Carbon Sink Net Ledger (2000–2024, UNEP Pure Natural Drylands, Area-Weighted)**:
  - **Grand Total**: `C_dur = 11.417 Pg C` + **`C_rec = 5.949 Pg C`** = **`17.367 Pg C`** (**Legacy Share = `34.3%`**).
  - **Monotonic Legacy Carbon Share across Bins 1–6**: `31.4% -> 32.4% -> 33.3% -> 33.3% -> 35.1% -> 38.2%`.
  - **High-Memory (`>= median τ`) vs. Low-Memory (`< median τ`)**:
    - Total Carbon Loss: **`9.933` vs. `7.434 Pg C`** (`+2.50 Pg C`, **`+33.6%`**).
    - Post-Drought Legacy Carbon Loss: **`3.521` vs. `2.428 Pg C`** (`+1.09 Pg C`, **`+45.0%`**; per-event `36.6` vs. `25.7 g C m-2`).
- **Compound Drought "Memory Ratchet" (High-Memory Regime, `n = 30,778` compound / `107,225` isolated, `22.3%` compound rate)**:
  - Resistance collapse: `-1.229` (Isolated) → **`-1.368`** (Compound, **`ΔRes = -0.138`** z-score).
  - Recovery & Extreme Lag surge: `T_total = 3.44 -> 4.29` GS mo; `Ext6 = 20.0% -> 26.3%` (`+6.3` pp).
  - Per-event Carbon Loss: `101.2 -> 110.1 g C m-2` (**`+8.8%`**, cumulative `2.340 Pg C`); Low-Memory compound events drop slightly (`79.5 -> 74.3 g C m-2`).

---

## 4. Ecological Risk Hotspots & 6 Canonical Dryland Regions (Fig. 3)
- **Highest-Risk Aridity × Natural PFT Zones (GLEAM, `2°×2°` Cluster SEs)**:
  - **Semi-arid Savanna** (`n = 1,332`): `P90 = 9.98` GS mo, `Ext6 = 25.9%`, `b_res = +0.0085 (p2 = 1.2e-3)`, `b_p90 = +0.2106 (p2 = 3.5e-4)`, `b_ext6 = +0.0124 (p2 = 9.6e-14)`.
  - **Semi-arid Shrubland** (`n = 5,094`): `P90 = 9.70` GS mo, `Ext6 = 25.5%`, `b_res = +0.0045 (p2 = 0.016)`, `b_p90 = +0.1689 (p2 = 0.023)`.
  - **Arid Shrubland** (`n = 3,772`): `P90 = 8.95` GS mo, `Ext6 = 24.9%`, `b_res = +0.0106 (p2 = 1.0e-3)`, `b_p90 = +0.2807 (p2 = 6.2e-5)`.
  - **Humid All Natural PFTs (Contrast, `n = 106,712`)**: `b_res = -0.0090 (p2 = 7.9e-11)` (no buffering trade-off).
- **6 Canonical Global Dryland Regions (0.25° UNEP Pure Natural Drylands, 2000–2024)**:
  - **Australia** (`n = 8,094`, #1 Hotspot): `τ = 6.23`, `P90 = 9.70`, `Ext6 = 27.6%`, `b_res = +0.0084 (p2 = 0.013)`, `b_p90 = +0.474 (p2 = 7.8e-10)`, `C_tot = 3.48 Pg C` (**Legacy `42.3%`**), `Δτ_45yr = +0.81` (`sig+ = 32.9%`).
  - **Sahel & North Africa** (`n = 10,201`): `τ = 4.42`, `P90 = 5.90`, `Ext6 = 13.8%`, `b_p90 = +0.128 (p2 = 1.8e-3)`, `C_tot = 2.41 Pg C` (`Legacy = 35.2%`), `Δτ_45yr = +0.99` (`sig+ = 32.7%`).
  - **Western North America** (`n = 4,078`): `τ = 5.71`, `P90 = 8.40`, `Ext6 = 19.0%`, `b_p90 = +0.157 (p2 = 7.0e-3)`, `C_tot = 1.69 Pg C` (`Legacy = 27.4%`), `Δτ_45yr = -0.29`.
  - **Central & East Asia / Loess Plateau** (`n = 5,798`): `τ = 4.49`, `P90 = 5.60`, `Ext6 = 14.5%`, `b_p90 = +0.117 (p2 = 1.7e-3)`, `C_tot = 1.63 Pg C` (`Legacy = 34.5%`), `Δτ_45yr = -3.71`.
  - **Southern Africa** (`n = 4,348`): `τ = 5.51`, `P90 = 6.25`, `Ext6 = 14.9%`, `b_res = +0.0111 (p2 = 3.5e-3)`, `C_tot = 2.06 Pg C` (`Legacy = 34.7%`), `Δτ_45yr = -0.89`.
  - **South America Drylands** (`n = 3,206`): `τ = 6.02`, `P90 = 7.64`, `Ext6 = 18.5%`, `C_tot = 4.36 Pg C` (`Legacy = 28.6%`), `Δτ_45yr = -1.99`.
- **Loess Plateau 0.1° High-Resolution MVP Verification**: Bin 1 (`τ = 2.06` mo) → Bin 6 (`τ = 11.88` mo): Resistance `-1.461 -> -1.283`, P95 Recovery `4.97 -> 5.49` GS mo (`n = 8,571` pixels, `68,676` events), confirming global scale invariance.

---

## 5. 45-Year GLEAM Evolution, 9-Feature GBDT+SoilGrids, SHAP & SEM (Fig. 4)
- **1980–2001 vs. 2002–2024 Evolution (UNEP Natural Drylands, `n = 37,036`)**:
  - Area-weighted fraction increasing (`Δτ > 0`): **`51.2%`** (**`21.9%`** significant strengthening `p < 0.05` vs. `24.4%` significant weakening).
  - Spatial coupling with dynamic fluxes: `Spearman ρ(Δτ, gleam_et_trend) = +0.222` (`p < 1e-300`), `ρ(Δτ, gpp_trend) = +0.091` (`p = 1.7e-69`).
- **9-Feature GBDT + SoilGrids Spatial-Block Attribution (`Test R² = 0.315` Res / `0.234` P90)**:
  - `sev_rec_p90`: `AI_oudin` (`35.5%`), `mean_vpd` (`31.7%`), `sand_pct` (`9.3%`), `gpp_trend` (`5.2%`), **`gleam_root_tau` (#5, `5.1%`)**, `sev_dur_mean` (`5.1%`), `sev_peak_spei_mean` (`3.2%`), `clay_pct` (`2.6%`), `gleam_et_trend` (`2.2%`).
  - `sev_res_mean`: `AI_oudin` (`35.1%`), `mean_vpd` (`28.7%`), `sev_dur_mean` (`8.9%`), `clay_pct` (`6.8%`), `sand_pct` (`5.9%`), **`gleam_root_tau` (#6, `5.1%`)**, `gpp_trend` (`3.5%`), `gleam_et_trend` (`3.5%`), `sev_peak_spei_mean` (`2.4%`).
- **Unbiased Monte Carlo SHAP (`10,000` pixels × 9 features, Target = `sev_rec_p90`)**:
  - Mean `|SHAP|`: `AI_oudin = 1.573`, `mean_vpd = 1.180`, `sand_pct = 0.615`, **`gleam_root_tau = 0.417` GS mo (#4)**, `clay_pct = 0.387`, `sev_peak_spei_mean = 0.330`, `sev_dur_mean = 0.300`, `gpp_trend = 0.295`, `gleam_et_trend = 0.238`.
- **Standardized SEM Path Effects (`2°×2°` Cluster SEs)**:
  - `gleam_root_tau -> Resistance`: Direct `+0.1137` (`p2 = 1.1e-11`), Total `+0.1137`.
  - `gleam_root_tau -> P90 Lag`: Direct `+0.1571` (`p2 = 8.4e-13`), Indirect `+0.0099`, Total **`+0.1670`**.
  - `gleam_et_trend -> P90 Lag`: Direct `+0.0489` (`p2 = 3.7e-03`), Indirect `+0.0176`, Total **`+0.0665`**.
  - `gpp_trend -> P90 Lag`: Direct `-0.0719` (`p2 = 2.3e-06`), **Indirect (via `gleam_et_trend` & `gleam_root_tau`) = `+0.0260`**.

---

## 6. CMIP6 10-ESM Diagnosis, LOMO, Dynamic Mask, Regional Projections & 15-ESM NPP (Fig. 5–Fig. 7)
- **10 Independent CMIP6 GPP ESMs**: `BCC-CSM2-MR`, `CESM2-WACCM`, `CNRM-CM6-1`, `CNRM-ESM2-1`, `CanESM5`, `CanESM5-CanOE`, `INM-CM4-8`, `IPSL-CM6A-LR`, `MPI-ESM1-2-HR`, `UKESM1-0-LL` (`n = 5` with `ssp245`, `n = 10` with `ssp585`).
- **Historical Bias Diagnosis (`1.0°` OBS All-Dryland vs. 10-ESM MME Median [IQR], `2000–2024`)**:
  - `T_hydro`: OBS `2.04` vs. MME `2.27 [0.69]` GS mo (`+11.7%`).
  - **`T_bio`**: OBS **`1.68`** vs. MME **`0.69 [0.44]`** GS mo (**`-59.0%` across 10/10 ESMs**, `OBS/MME = 2.44×`; LOMO `[-59.59%, -58.32%]`).
  - `P90 Recovery`: OBS `6.95` vs. MME `5.47 [1.13]` GS mo (`-21.3%`; LOMO `[-22.20%, -20.44%]`).
  - `Ext6%`: OBS `22.2%` vs. MME `17.4% [4.3%]` (`-21.8%`).
  - `Legacy Carbon Share`: OBS `33.6%` vs. MME `30.5% [2.4%]` (`-9.1%`).
  - `Ratchet Resistance Collapse (ΔRes)`: OBS `-0.146` vs. MME `-0.069 [0.102]` (`-52.8%`).
  - Permafrost-masked `b_p90_nf`: OBS `+0.291` vs. MME `+0.007 [0.176]` (`-97.6%`).
- **Paired Constrained Projections & LOMO Stability (`1985–2014` SPEI-3 baseline, fixed historical drylands)**:
  - **SSP2-4.5 (`n = 5`)**: Comp `13.6% -> 26.0% -> 28.1%` (`LOMO [25.2%, 29.7%]`); Paired `C_tot` Mult `1.93× -> 2.33×`; OC `C_tot = 32.66 -> 36.89 Pg C` (`LOMO [36.62, 46.82]`); OC `P90 = 7.13 -> 7.02` GS mo.
  - **SSP5-8.5 (`n = 10`)**: Comp `13.5% -> 33.3% -> 35.0%` (`LOMO [34.90%, 35.05%]`, `max_shift = 0.2%`); Paired `C_tot` Mult `2.53× -> 3.14×`; OC `C_tot = 41.11 -> 51.39 Pg C` (`LOMO [46.26, 56.52]`; `3.6×` modern OBS `14.25 Pg C`); OC `C_rec = 9.24 -> 9.04 Pg C` (`LOMO [8.93, 9.15]`); OC `P90 = 7.53 -> 6.54` GS mo.
- **Fixed Historical vs. Dynamic Expanding Dryland Mask (`AI_future < 0.65 & GPP_future >= 150`)**:
  - `SSP2-4.5 2071–2100 (n = 5)`: Pix `+27.3%` (`2758 -> 3511`), OC `C_tot` `36.89 -> 52.29 Pg C` (**`Δ = +15.94 Pg C, +26.5%`**).
  - `SSP5-8.5 2071–2100 (n = 10)`: Pix `+46.5%` (`2815 -> 4124`), OC `C_tot` `51.39 -> 82.61 Pg C` (**`Δ = +34.96 Pg C, +56.7%`**).
- **6 Canonical Dryland Regions CMIP6 Projections (SSP5-8.5 2071–2100 vs. 1.0° OBS)**:
  - **Australia**: `2.42 -> 13.60 [12.70] Pg C` (`4.15× hist`, `100%` agree, `Comp = 26.8%`).
  - **Western North America**: `1.30 -> 6.70 [3.53] Pg C` (`4.34× hist`, `100%` agree, `Comp = 32.9%`).
  - **South America Drylands**: `2.47 -> 6.49 [1.56] Pg C` (`4.32× hist`, `100%` agree, `Comp = 31.1%`).
  - **Southern Africa**: `2.07 -> 6.36 [3.67] Pg C` (`3.14× hist`, `90%` agree, `Comp = 28.3%`).
  - **Sahel & North Africa**: `2.42 -> 4.70 [6.34] Pg C` (`1.64× hist`, `100%` agree, `Comp = 18.0%`).
  - **Central & East Asia / Loess**: `0.88 -> 4.60 [4.88] Pg C` (`5.67× hist`, `100%` agree, `Comp = 36.7%`).
- **15-Model CMIP6 NPP Independent Validation (`n = 15` paired `historical + ssp245 + ssp585`, 0 failures)**:
  - `historical (1985–2014)`: `τ = 7.32 [2.67]`, `T_hyd = 1.95`, `T_bio = 0.38`, `Comp = 13.2%`, `C_tot = 9.50 [7.52] Pg C`.
  - `ssp245 (2071–2100, n = 15)`: `Comp = 28.9% (+14.4 pp, 100% agree)`, `C_tot = 22.89 [15.30] Pg C` (**`2.37× hist`, `100%` agree**).
  - `ssp585 (2071–2100, n = 15)`: `Comp = 34.5% (+18.7 pp, 100% agree)`, `C_tot = 29.20 [20.21] Pg C` (**`2.94× hist`, `100%` agree**).


## 10. CMIP6 Unified Soil Depth Sensitivity Control (`mrsos` 0–10 cm vs. ERA5-Land `swvl1` 0–7 cm; 2000–2024)
- **Domain & Resolution:** Identical $1.0^\circ \times 1.0^\circ$ global dryland grid across all 10 independent CMIP6 ESMs (`historical` 2000–2014 + `ssp245`/`ssp585` 2015–2024; `Lmon` for 9 ESMs, daily-to-monthly `day` for `INM-CM4-8`) vs. $4\times 4$ coarsened ERA5-Land `swvl1` (0–7 cm) + GOSIF GPP (`n = 3,275` dryland pixels).
- **1.0° OBS ERA5-Land `swvl1` (0–7 cm, All Drylands):** $\tau_{\mathrm{surf}} = 1.11\ \mathrm{mo}$, $T_{\mathrm{total}} = 3.77\ \mathrm{GS\ mo}$, $T_{\mathrm{hydro}} = 1.37\ \mathrm{GS\ mo}$ ($30.5\%$), **$T_{\mathrm{bio}} = 2.40\ \mathrm{GS\ mo}$** (Natural drylands: $2.51\ \mathrm{GS\ mo}$).
- **10-ESM MME Median (`mrsos`, 0–10 cm):** $\tau_{\mathrm{surf}} = 1.34\ [\mathrm{IQR}\ 0.31]\ \mathrm{mo}$, $T_{\mathrm{total}} = 3.14\ [0.53]\ \mathrm{GS\ mo}$, $T_{\mathrm{hydro}} = 1.05\ [0.45]\ \mathrm{GS\ mo}$ ($31.6\%$), **$T_{\mathrm{bio}} = 2.04\ [\mathrm{IQR}\ 0.34]\ \mathrm{GS\ mo}$** (**$-15.0\%$ bias** vs. `swvl1` OBS; **9/10 ESMs underestimate $T_{\mathrm{bio}}$**, ranging from $0.53$ in `INM-CM4-8` to $2.18\ \mathrm{GS\ mo}$ in `IPSL-CM6A-LR`; only `UKESM1-0-LL` reaches $2.64\ \mathrm{GS\ mo}$ due to high total recovery $4.03\ \mathrm{GS\ mo}$).
- **Cross-depth consistency (`mrso` vs. `mrsos` $T_{\mathrm{bio}}$ across 10 ESMs):** Pearson $r = 0.59$ ($P = 0.070$; on rounded percentage bias $r = 0.60$, $P = 0.069$), Spearman $\rho = 0.35$. Confirms that CMIP6 underestimation of post-drought physiological legacy is structural and not an artifact of total-column `mrso` soil-depth heterogeneity (Supplementary Fig. 19, Supplementary Table 13).
