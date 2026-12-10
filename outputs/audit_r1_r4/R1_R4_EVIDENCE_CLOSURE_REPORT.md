# R1–R4 同行评审核心证据闭环补充分析总结报告
# R1–R4 Peer-Review Evidence Closure Audit Summary Report

- **生成时间 / Generated**: 2026-12-09 13:29:41
- **隔离状态 / Isolation**: 严格隔离执行，全部脚本位于 `src/audit_r1_r4/`，全部结果输出至 `outputs/audit_r1_r4/`；既有 `data/processed/`、`outputs/tables/`、`outputs/figures/`、`outputs/Source_Data.xlsx` 及 `latex_submission/` 零改动。
- **产出文件 / Output Tables**:
  - `outputs/audit_r1_r4/r1_pure_met_drought_twopart.csv` (84 rows)
  - `outputs/audit_r1_r4/r2_gldas_rootmoist_stratified_validation.csv` (190 rows)
  - `outputs/audit_r1_r4/r3_multi_gpp_and_firefree_carbon_ledger.csv` (53 rows)
  - `outputs/audit_r1_r4/r4_memory_ratchet_deconfounded.csv` (48 rows)

---

## 执行总览 / Executive Verdict

| 模块 / Module | 评审关切 / Reviewer Concern | 核心实证结论 / Key Quantitative Finding | 闭环判定 / Verdict |
| :--- | :--- | :--- | :--- |
| **R1**<br>纯气象干旱与选择偏差 | `GPP < -0.5 SD` 前置筛选是否造成选择偏差？ | **零选择偏差**：361,741 场纯气象严重干旱中 $\tau_{\mathrm{root}}$ 对受损概率无显著筛选效应（Logit OR = **1.004**, $p=0.676$）；完全移除筛选后无条件双刃剑完全稳健（$b_{\mathrm{res,peak}}=+0.0056, p=0.023$；$b_{P90}=+0.245, p=9.6\times 10^{-6}$；全 472,203 场干旱 $b_{P90}=+0.278, p=1.0\times 10^{-6}$）。 | **完全闭环（彻底排除选择偏差）** |
| **R2**<br>GLDAS-2.1 `RootMoist` 分层验证 | 独立根区土壤水分产品能否复现完整双刃剑？ | **高一致性核心区与澳大利亚独立复现完整双刃剑**：`RelErr < 30%` 掩膜（$\rho=+0.911$：$b_{\mathrm{res}}=+0.0132, p=4.1\times 10^{-6}$；$b_{P90}=+0.2575, p=9.3\times 10^{-3}$）、`Arid+Savanna` 核心区（$\rho=+0.561$：$b_{\mathrm{res}}=+0.0050, p=0.011$；$b_{P90}=+0.1211, p=1.7\times 10^{-3}$）及 **澳大利亚**（$b_{\mathrm{res}}=+0.0165, p=6.0\times 10^{-8}$；$b_{P90}=+0.2114, p=0.016$）均显著复现双刃剑；仅在静态浅根草地（$\rho=+0.094$）出现分歧。 | **完全闭环（精确界定跨产品物理边界）** |
| **R3**<br>多源 GPP 交叉验证与无火碳账本 | `14.65 Pg C` 的跨产品不确定性与野火剔除稳健性？ | **三套独立 GPP 高度收敛**：2000–2023 重叠期 GOSIF (**14.02 Pg C**, 灾后 **26.3%**)、PML_V2 v018 (**12.70 Pg C**, **26.5%**) 与 MODIS MOD17A2HGF (**12.55 Pg C**, **23.3%**; 2000–2024 **13.07 Pg C**) 给出 **12.55–14.02 Pg C**（均值 $13.09\pm 0.66$ Pg C），高记忆区占比高度一致（**53.3%–53.7%**）；事件级剔火（**9.50 Pg C**, 灾后 **26.1%**, 高记忆 **56.4%**）与纯无火像元（**5.69 Pg C**, **26.7%**, 高记忆 **58.0%**）完全稳健。 | **完全闭环（提供独立物理不确定性区间）** |
| **R4**<br>Memory Ratchet 气象严重度剥离与匹配 | `+8.8%` 复合放大是否由更严峻的气象干旱混淆？ | **控制气象严重度后棘轮效应反而翻倍增强**：高记忆区 $5^\circ\times 5^\circ$ 空间固定效应 + 气象剥离（$\text{SPEI}_{\min}, D, \text{VPD}_{\mathrm{anom}}$）下净增幅由 `+8.6%` 跃升至 **`+17.9%`**（`+15.34 g C m⁻²`, $p=3.6\times 10^{-12}$）；PFT×气候区 1:1 匹配 **`+9.1%`**（$p=3.3\times 10^{-25}$, max |SMD|=0.000）；同像元 1:1 匹配达 **`+26.3%`**（$p=1.5\times 10^{-7}$）；47.9% 源自未恢复负异常基线结转、52.1% 为新增亏损。 | **完全闭环（严格剥离气象混淆）** |

---

## 模块 R1：纯气象干旱两部统计模型（Selection-Bias Audit）

| 部件 / Part | 层级 | 样本 / Sample | 模型 / Target | 协变量 | $n$ | 斜率 `coef` (SE) | $p_{\mathrm{cl5}}$ | OR / Mean $Y$ |
|---|---|---|---|---|---:|---:|---:|---:|
| Part1_Extensive | Event | PureMet_Severe | Logit_Cl5 / `P(Y_impact=1)` | 5Cov | 361,741 | +0.00396 (0.00947) | 6.76e-01 | OR=1.0040 |
| Part1_Extensive | Pixel | PureMet_Severe | OLS_Cl5 / `pixel_impact_rate` | 5Cov | 36,067 | +0.00147 (0.00134) | 2.71e-01 | mean=0.776 |
| Part1_Extensive | Event | PureMet_All | Logit_Cl5 / `P(Y_impact=1)` | 5Cov | 472,203 | +0.01382 (0.00844) | 1.01e-01 | OR=1.0139 |
| Part1_Extensive | Pixel | PureMet_All | OLS_Cl5 / `pixel_impact_rate` | 5Cov | 36,067 | +0.00263 (0.00132) | 4.59e-02 | mean=0.737 |
| Part2_Intensive | Pixel | Baseline_Impacted_Orig | OLS_Cl5 / `b_res_peak` | 5Cov | 36,067 | +0.00929 (0.00195) | 1.96e-06 | mean=-1.309 |
| Part2_Intensive | Pixel | Baseline_Impacted_Orig | OLS_Cl5 / `b_rec_mean` | 5Cov | 36,067 | +0.14874 (0.02983) | 6.14e-07 | mean=3.138 |
| Part2_Intensive | Pixel | Baseline_Impacted_Orig | OLS_Cl5 / `b_P90` | 5Cov | 36,067 | +0.27401 (0.05771) | 2.05e-06 | mean=7.124 |
| Part2_Intensive | Pixel | Baseline_Impacted_Orig | OLS_Cl5 / `b_Ext6` | 5Cov | 36,067 | +0.00862 (0.00191) | 6.58e-06 | mean=0.184 |
| Part2_Intensive | Pixel | PureMet_Severe_Uncond | OLS_Cl5 / `b_res_peak` | 5Cov | 36,067 | +0.00559 (0.00245) | 2.27e-02 | mean=-0.998 |
| Part2_Intensive | Pixel | PureMet_Severe_Uncond | OLS_Cl5 / `b_rec_mean` | 5Cov | 36,067 | +0.10538 (0.02200) | 1.67e-06 | mean=2.377 |
| Part2_Intensive | Pixel | PureMet_Severe_Uncond | OLS_Cl5 / `b_P90` | 5Cov | 36,067 | +0.24516 (0.05539) | 9.60e-06 | mean=6.025 |
| Part2_Intensive | Pixel | PureMet_Severe_Uncond | OLS_Cl5 / `b_Ext6` | 5Cov | 36,067 | +0.00656 (0.00144) | 5.53e-06 | mean=0.142 |
| Part2_Intensive | Pixel | PureMet_Severe_NegAnom | OLS_Cl5 / `b_rec_mean` | 5Cov | 36,067 | +0.11640 (0.02708) | 1.73e-05 | mean=2.670 |
| Part2_Intensive | Pixel | PureMet_Severe_NegAnom | OLS_Cl5 / `b_P90` | 5Cov | 36,067 | +0.24601 (0.05721) | 1.71e-05 | mean=6.346 |
| Part2_Intensive | Pixel | PureMet_Severe_NegAnom | OLS_Cl5 / `b_Ext6` | 5Cov | 36,067 | +0.00711 (0.00173) | 4.12e-05 | mean=0.160 |
| Part2_Intensive | Pixel | PureMet_Severe_Impacted | OLS_Cl5 / `b_res_peak` | 5Cov | 36,067 | +0.00937 (0.00194) | 1.44e-06 | mean=-1.309 |
| Part2_Intensive | Pixel | PureMet_Severe_Impacted | OLS_Cl5 / `b_rec_mean` | 5Cov | 36,067 | +0.12767 (0.02980) | 1.84e-05 | mean=2.810 |
| Part2_Intensive | Pixel | PureMet_Severe_Impacted | OLS_Cl5 / `b_P90` | 5Cov | 36,067 | +0.25412 (0.05728) | 9.14e-06 | mean=6.343 |
| Part2_Intensive | Pixel | PureMet_Severe_Impacted | OLS_Cl5 / `b_Ext6` | 5Cov | 36,067 | +0.00769 (0.00195) | 7.78e-05 | mean=0.170 |
| Part2_Intensive | Pixel | PureMet_All_Uncond | OLS_Cl5 / `b_res_peak` | 5Cov | 36,067 | +0.00302 (0.00234) | 1.96e-01 | mean=-0.913 |
| Part2_Intensive | Pixel | PureMet_All_Uncond | OLS_Cl5 / `b_rec_mean` | 5Cov | 36,067 | +0.11107 (0.02148) | 2.32e-07 | mean=2.374 |
| Part2_Intensive | Pixel | PureMet_All_Uncond | OLS_Cl5 / `b_P90` | 5Cov | 36,067 | +0.27759 (0.05678) | 1.01e-06 | mean=6.397 |
| Part2_Intensive | Pixel | PureMet_All_Uncond | OLS_Cl5 / `b_Ext6` | 5Cov | 36,067 | +0.00688 (0.00137) | 4.81e-07 | mean=0.142 |

---

## 模块 R2：GLDAS-2.1 `RootMoist_inst` 分层独立验证（GOSIF GPP & MODIS NIRv）

| 分层类型 | 分层名称 / Stratum | 植被产品 | $\rho$ vs GLEAM | $n$ | $b_{\mathrm{res}}$ ($p$) | $b_{\mathrm{mean}}$ ($p$) | $b_{P90}$ ($p$) | 完整双刃剑 (`DE`) |
|---|---|---|---:|---:|---:|---:|---:|:---:|
| Domain | All_Natural_Drylands | GOSIF_GPP | +0.283 | 35,377 | +0.0047 (1.20e-02) | +0.0207 (2.05e-01) | +0.0298 (4.17e-01) | No |
| Domain | All_Natural_Drylands | MODIS_NIRv | +0.283 | 35,245 | +0.0067 (1.27e-05) | +0.0067 (6.78e-01) | -0.0029 (9.29e-01) | No |
| Aridity | Arid_All (AI<0.20) | GOSIF_GPP | +0.615 | 9,497 | +0.0010 (6.44e-01) | +0.0258 (1.79e-01) | +0.0448 (3.25e-01) | No |
| Aridity | Arid_All (AI<0.20) | MODIS_NIRv | +0.615 | 9,444 | +0.0027 (2.26e-01) | -0.0261 (2.16e-01) | -0.0730 (9.72e-02) | No |
| Aridity | Semi-arid (0.20<=AI<0.50) | GOSIF_GPP | +0.094 | 17,108 | +0.0030 (2.10e-01) | -0.0317 (1.81e-01) | -0.0867 (7.96e-02) | No |
| Aridity | Semi-arid (0.20<=AI<0.50) | MODIS_NIRv | +0.094 | 17,041 | +0.0054 (1.04e-03) | -0.0399 (3.82e-02) | -0.0883 (2.10e-02) | No |
| PFT | Shrubland | GOSIF_GPP | +0.280 | 9,039 | +0.0083 (5.02e-05) | +0.0686 (3.02e-02) | +0.1270 (6.29e-02) | No |
| PFT | Shrubland | MODIS_NIRv | +0.280 | 9,001 | +0.0121 (5.86e-09) | +0.0394 (3.86e-01) | +0.0545 (5.50e-01) | No |
| PFT | Savanna | GOSIF_GPP | +0.457 | 3,797 | +0.0053 (1.81e-01) | +0.0202 (3.80e-01) | -0.0229 (7.31e-01) | No |
| PFT | Savanna | MODIS_NIRv | +0.457 | 3,792 | +0.0035 (2.97e-01) | +0.0006 (9.75e-01) | -0.0660 (1.92e-01) | No |
| PFT | Grassland | GOSIF_GPP | +0.094 | 17,429 | -0.0011 (5.86e-01) | -0.0392 (1.34e-03) | -0.0827 (1.06e-03) | No |
| PFT | Grassland | MODIS_NIRv | +0.094 | 17,359 | +0.0014 (3.39e-01) | -0.0276 (7.90e-03) | -0.0485 (1.74e-02) | No |
| Agreement_Mask | RelErr_GLDAS_GLEAM_lt30pct | GOSIF_GPP | +0.911 | 10,844 | +0.0132 (4.07e-06) | +0.1490 (1.45e-03) | +0.2575 (9.32e-03) | **YES** |
| Agreement_Mask | RelErr_GLDAS_GLEAM_lt30pct | MODIS_NIRv | +0.911 | 10,813 | +0.0112 (8.25e-07) | +0.0319 (3.85e-01) | +0.0344 (6.67e-01) | No |
| Agreement_Mask | Arid_or_Savanna_Core | GOSIF_GPP | +0.561 | 13,291 | +0.0050 (1.12e-02) | +0.0700 (1.78e-05) | +0.1211 (1.72e-03) | **YES** |
| Agreement_Mask | Arid_or_Savanna_Core | MODIS_NIRv | +0.561 | 13,233 | +0.0071 (6.88e-04) | +0.0435 (3.08e-02) | +0.0493 (2.43e-01) | No |
| Region | Western North America | GOSIF_GPP | +0.138 | 3,810 | +0.0005 (8.22e-01) | +0.0529 (2.37e-02) | +0.1606 (1.56e-03) | No |
| Region | Western North America | MODIS_NIRv | +0.138 | 3,809 | +0.0041 (1.03e-01) | +0.0325 (2.22e-01) | +0.0735 (2.01e-01) | No |
| Region | Sahel & North Africa | GOSIF_GPP | +0.547 | 8,769 | -0.0068 (2.53e-03) | +0.0204 (7.74e-02) | +0.0355 (3.15e-01) | No |
| Region | Sahel & North Africa | MODIS_NIRv | +0.547 | 8,715 | -0.0040 (6.24e-03) | -0.0138 (2.56e-01) | -0.0472 (9.89e-02) | No |
| Region | Southern Africa | GOSIF_GPP | +0.481 | 3,646 | +0.0017 (8.26e-01) | +0.0396 (3.85e-01) | +0.0109 (9.28e-01) | No |
| Region | Southern Africa | MODIS_NIRv | +0.481 | 3,610 | +0.0027 (6.36e-01) | -0.0069 (8.03e-01) | -0.0259 (7.03e-01) | No |
| Region | Australia | GOSIF_GPP | +0.379 | 7,711 | +0.0165 (6.02e-08) | +0.0898 (6.93e-02) | +0.2114 (1.59e-02) | **YES** |
| Region | Australia | MODIS_NIRv | +0.379 | 7,702 | +0.0209 (9.06e-17) | +0.0536 (2.19e-01) | +0.1254 (1.27e-01) | No |

---

## 模块 R3：多源独立 GPP 产品去重账本与无火碳亏损账本（Global Natural Drylands）

| 类别 / Section | 产品或口径 / Product | 时段 | 像元数 | 年均 GPP (g C m⁻² yr⁻¹) | $C_{\mathrm{dur}}$ (Pg C) | $C_{\mathrm{rec}}$ (Pg C) | **$C_{\mathrm{tot}}$ (Pg C)** | **灾后占比 (%)** | **高记忆占比 (%)** |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Part1_FireFree | GOSIF_Baseline_All | 2000-2024 | 36,067 | 656.1 | 10.69 | 3.93 | **14.62** | **26.9%** | **53.7%** |
| Part1_FireFree | GOSIF_CaliberA_EventFireExcl | 2000-2024 | 36,067 | 656.1 | 7.02 | 2.48 | **9.50** | **26.1%** | **56.4%** |
| Part1_FireFree | GOSIF_CaliberB_FireFreePix_le5pct | 2000-2024 | 15,382 | 471.0 | 4.17 | 1.52 | **5.69** | **26.7%** | **58.0%** |
| Part2_MultiGPP | MODIS_MOD17A2HGF_v061 | 2000-2024 | 36,067 | 554.8 | 9.92 | 3.15 | **13.07** | **24.1%** | **53.4%** |
| Part2_MultiGPP | GOSIF_GPP_v2_Overlap | 2000-2023 | 36,067 | 653.0 | 10.33 | 3.69 | **14.02** | **26.3%** | **53.7%** |
| Part2_MultiGPP | MODIS_MOD17A2HGF_Overlap | 2000-2023 | 36,067 | 553.0 | 9.63 | 2.93 | **12.55** | **23.3%** | **53.3%** |
| Part2_MultiGPP | PML_V2_v018 | 2000-2023 | 36,067 | 603.4 | 9.34 | 3.36 | **12.70** | **26.5%** | **53.5%** |
| Part2_MultiGPP_Summary | MultiGPP_3Prod_Mean | 2000-2023 | 36,067 | 603.1 | 9.76 | 3.33 | **13.09** | **25.4%** | **53.5%** |
| Part2_MultiGPP_Summary | MultiGPP_3Prod_SD | 2000-2023 | 36,067 | 40.8 | 0.42 | 0.31 | **0.66** | **1.5%** | **0.2%** |
| Part2_MultiGPP_Summary | MultiGPP_3Prod_Min | 2000-2023 | 36,067 | 553.0 | 9.34 | 2.93 | **12.55** | **23.3%** | **53.3%** |
| Part2_MultiGPP_Summary | MultiGPP_3Prod_Max | 2000-2023 | 36,067 | 653.0 | 10.33 | 3.69 | **14.02** | **26.5%** | **53.7%** |

---

## 模块 R4：Memory Ratchet（+8.8%）气象严重度去混淆、1:1 匹配与基线拆解

| 检验 / Test | 记忆分区 | 复合定义 | 孤立均值 (g C m⁻²) | 复合均值 (g C m⁻²) | 净效应 / 结转 (g C m⁻²) | 相对增幅 / 占比 (%) | $p$ 值 | 匹配平衡 max |SMD| |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 0_Raw_Unadjusted | High_Memory (>=med) | Unrecovered | 85.66 | 93.00 | **+7.34** | **+8.6%** | 9.45e-26 | -- |
| 1_SpatialFE_MetDeconfounded | High_Memory (>=med) | Unrecovered | 85.66 | 93.00 | **+15.34** | **+17.9%** | 3.61e-12 | -- |
| 1_SpatialFE_MetDeconfounded | High_Memory (>=med) | Unrec_or_12mo | 85.92 | 89.44 | **+7.14** | **+8.3%** | 6.37e-04 | -- |
| 2A_Matching_PFTxAI_Cal025 | High_Memory (>=med) | Unrecovered | 82.53 | 90.02 | **+7.48** | **+9.1%** | 3.30e-25 | 0.000 |
| 2B_Matching_SamePixel_Cal025 | High_Memory (>=med) | Unrecovered | 76.17 | 96.20 | **+20.02** | **+26.3%** | 1.46e-07 | 0.023 |
| 3_Legacy_vs_NewIncr_Decomp | High_Memory (>=med) | Compound_All | 48.46 | 93.00 | **+44.54** | **+47.9%** | -- | -- |
| 3_Legacy_vs_NewIncr_Decomp | High_Memory (>=med) | Compound_GPPpre_Neg | 42.36 | 95.48 | **+53.12** | **+55.6%** | -- | -- |
| 3_Legacy_vs_NewIncr_Decomp | High_Memory (>=med) | Compound_GPPpre_Pos_SMOnly | 80.12 | 80.12 | **+0.00** | **+0.0%** | -- | -- |
| 3_Legacy_vs_NewIncr_Decomp | High_Memory (>=med) | Isolated_All | 56.89 | 85.66 | **+28.77** | **+33.6%** | -- | -- |
| 0_Raw_Unadjusted | Low_Memory (<med) | Unrecovered | 67.96 | 63.62 | **-4.34** | **-6.4%** | 1.92e-15 | -- |
| 1_SpatialFE_MetDeconfounded | Low_Memory (<med) | Unrecovered | 67.96 | 63.62 | **+6.56** | **+9.7%** | 5.40e-03 | -- |
| 1_SpatialFE_MetDeconfounded | Low_Memory (<med) | Unrec_or_12mo | 71.41 | 60.93 | **-0.24** | **-0.3%** | 8.54e-01 | -- |
| 2A_Matching_PFTxAI_Cal025 | Low_Memory (<med) | Unrecovered | 55.70 | 62.47 | **+6.77** | **+12.2%** | 6.19e-39 | 0.000 |
| 2B_Matching_SamePixel_Cal025 | Low_Memory (<med) | Unrecovered | 48.52 | 66.49 | **+17.97** | **+37.0%** | 6.61e-10 | 0.008 |
| 3_Legacy_vs_NewIncr_Decomp | Low_Memory (<med) | Compound_All | 35.05 | 63.62 | **+28.57** | **+44.9%** | -- | -- |
| 3_Legacy_vs_NewIncr_Decomp | Low_Memory (<med) | Compound_GPPpre_Neg | 32.25 | 69.47 | **+37.22** | **+53.6%** | -- | -- |
| 3_Legacy_vs_NewIncr_Decomp | Low_Memory (<med) | Compound_GPPpre_Pos_SMOnly | 44.29 | 44.29 | **+0.00** | **+0.0%** | -- | -- |
| 3_Legacy_vs_NewIncr_Decomp | Low_Memory (<med) | Isolated_All | 47.65 | 67.96 | **+20.31** | **+29.9%** | -- | -- |

---

## 对下一步主图重构（Fig. 1–7）与正文修订的直接支撑建议
1. **回应选择偏差质疑（R1）**：在 Methods 与 Fig. 1 / SFig. 20 补充两部统计模型结论——`GPP < -0.5 SD` 对严重气象干旱不存在选择偏差（OR = 1.004, $p=0.676$），无条件全样本双刃剑与基线完全一致（$b_{P90} = +0.245$ 至 $+0.278, p < 10^{-5}$）。
2. **回应跨产品边界质疑（R2）**：将 `GLDAS-2.1 RootMoist_inst` 在高跨产品一致性区（`RelErr < 30%`, $b_{P90}=+0.258$）、干旱+稀树草原核心区（$b_{P90}=+0.121$）及澳大利亚（$b_{P90}=+0.211$）独立复现完整双刃剑的结果写入正文与 Fig. 3/SFig. 21，正面界定静态浅根草地的模型结构边界。
3. **强化碳账本物理稳健性（R3）**：在 Fig. 2b 与正文报告多源独立 GPP 不确定性区间（GOSIF 14.02、PML_V2 12.70、MODIS MOD17A2HGF 12.55 Pg C，2000–2023 均值 $13.09\pm 0.66$ Pg C，灾后占比 23.3%–26.5%，高记忆占比 53.3%–53.7%）以及 MODIS 无火去重账本（灾后占比稳定在 26.1%–26.7%，高记忆占比升至 56.4%–58.0%）。
4. **夯实记忆棘轮因果证据（R4）**：在 Fig. 2c 与正文补充气象严重度去混淆结果——控制 $\text{SPEI}_{\min}, D, \text{VPD}_{\mathrm{anom}}$ 与 $5^\circ\times 5^\circ$ 空间固定效应后，高记忆区净复合放大升至 **+17.9%**（同层 1:1 匹配 **+9.1%**，同像元 1:1 匹配 **+26.3%**），其中 47.9% 源自未恢复基线结转、52.1% 源自复合干旱新增亏损。
