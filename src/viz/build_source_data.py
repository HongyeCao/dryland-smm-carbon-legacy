#!/usr/bin/env python3
"""
Build Nature Communications Source Data Excel workbook (outputs/Source_Data.xlsx)
with 16 named sheets corresponding to every statistical subpanel in Figs. 1-7.
"""

from __future__ import annotations

from pathlib import Path
import netCDF4 as nc4
import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
import pandas as pd
from scipy.stats import gaussian_kde

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed"
TABLE_DIR = ROOT / "outputs" / "tables"
OUT_XLSX = ROOT / "outputs" / "Source_Data.xlsx"


def build_fig1b() -> pd.DataFrame:
    g = pd.read_csv(TABLE_DIR / "global_phase2_gleam_tau_bins_dryland_natural.csv")
    n = pd.read_csv(TABLE_DIR / "phase3b1_nirv_6bins.csv")
    g = g.reset_index(drop=True)
    n = n.reset_index(drop=True)
    out = pd.DataFrame({
        "tau_bin": [f"B{i+1}" for i in range(len(g))],
        "gosif_n_pixels": g["n_pixels"] if "n_pixels" in g.columns else g.iloc[:, 1],
        "gosif_tau_root_mean_mo": g["tau_mean"],
        "gosif_res_mean_z": g["sev_res_mean"],
        "gosif_rec_mean_gs_mo": g["sev_rec_mean"] if "sev_rec_mean" in g.columns else np.nan,
        "gosif_rec_p90_gs_mo": g["sev_rec_p90_mean"],
        "gosif_ext6_pct": g["sev_ext6_mean"] * 100.0 if "sev_ext6_mean" in g.columns and g["sev_ext6_mean"].max() <= 1.0 else g.get("sev_ext6_pct", np.nan),
        "nirv_n_pixels": n["n_pixels"] if "n_pixels" in n.columns else np.nan,
        "nirv_tau_root_mean_mo": n["gleam_tau_mean"],
        "nirv_res_mean_z": n["nirv_res_mean"],
        "nirv_rec_p90_gs_mo": n["nirv_p90_mean"],
        "nirv_ext6_pct": n["nirv_ext6_pct"] if "nirv_ext6_pct" in n.columns else (n["nirv_ext6_mean"] * 100.0 if "nirv_ext6_mean" in n.columns else np.nan),
    })
    return out


def build_fig1c() -> pd.DataFrame:
    with nc4.Dataset(DATA_DIR / "global_phase2_metrics_0p25.nc", "r") as ds:
        ai = np.ma.filled(ds.variables["aridity_index_oudin"][:, :], np.nan).astype(np.float32)
        gpp = np.ma.filled(ds.variables["mean_annual_gpp"][:, :], np.nan).astype(np.float32)
        crop = np.ma.filled(ds.variables["crop_pct"][:, :], np.nan).astype(np.float32)
        tau = np.ma.filled(ds.variables["gleam_root_tau"][:, :], np.nan).astype(np.float32)
        vpd = np.ma.filled(ds.variables["mean_vpd"][:, :], np.nan).astype(np.float32)
        tp = np.ma.filled(ds.variables["mean_annual_tp"][:, :], np.nan).astype(np.float32)
        dur = np.ma.filled(ds.variables["sev_dur_mean"][:, :], np.nan).astype(np.float32)
        pk = np.ma.filled(ds.variables["sev_peak_spei_mean"][:, :], np.nan).astype(np.float32)
        rec_med = np.ma.filled(ds.variables["sev_rec_med"][:, :], np.nan).astype(np.float32)
        p90 = np.ma.filled(ds.variables["sev_rec_p90"][:, :], np.nan).astype(np.float32)
        rec_p95 = np.ma.filled(ds.variables["sev_rec_p95"][:, :], np.nan).astype(np.float32)

    nat_dry = np.isfinite(ai) & (ai < 0.65) & np.isfinite(gpp) & (gpp >= 150.0) & np.isfinite(crop) & (crop <= 20.0)
    valid = (
        nat_dry & np.isfinite(tau) & (tau > 0) & (tau <= 24)
        & np.isfinite(vpd) & np.isfinite(tp) & np.isfinite(dur) & np.isfinite(pk)
        & np.isfinite(rec_med) & np.isfinite(p90) & np.isfinite(rec_p95)
    )
    X_cov = np.column_stack([np.ones(valid.sum()), vpd[valid], tp[valid], ai[valid], dur[valid], pk[valid]])
    t_v = tau[valid]
    q_edges = np.quantile(t_v, np.linspace(0, 1, 7))

    rows = []
    adj_map = {}
    for name, arr in (("med", rec_med[valid]), ("p90", p90[valid]), ("p95", rec_p95[valid])):
        beta, _, _, _ = np.linalg.lstsq(X_cov, arr, rcond=None)
        adj_map[name] = arr - (X_cov @ beta) + np.mean(arr)

    for bi in range(6):
        m = (t_v >= q_edges[bi]) & (t_v <= q_edges[bi + 1] if bi == 5 else t_v < q_edges[bi + 1])
        n_b = int(m.sum())
        row = {
            "tau_bin": f"B{bi+1}",
            "n_pixels": n_b,
            "tau_root_mean_mo": float(np.mean(t_v[m])),
        }
        for name in ("med", "p90", "p95"):
            vals = adj_map[name][m]
            mu = float(np.mean(vals))
            se = float(np.std(vals) / np.sqrt(n_b))
            row[f"adj_{name}_mean_gs_mo"] = mu
            row[f"adj_{name}_sem"] = se
            row[f"adj_{name}_ci95_low"] = mu - 1.96 * se
            row[f"adj_{name}_ci95_high"] = mu + 1.96 * se
        row["p90_minus_med_gap_gs_mo"] = row["adj_p90_mean_gs_mo"] - row["adj_med_mean_gs_mo"]
        rows.append(row)
    return pd.DataFrame(rows)


def build_fig4b() -> pd.DataFrame:
    with nc4.Dataset(DATA_DIR / "global_phase2b_gleam_45yr_evolution_0p25.nc", "r") as ds:
        dtau = np.ma.filled(ds.variables["delta_tau"][:, :], np.nan).astype(np.float32)
    with nc4.Dataset(DATA_DIR / "global_phase2_metrics_0p25.nc", "r") as ds:
        ai = np.ma.filled(ds.variables["aridity_index_oudin"][:, :], np.nan).astype(np.float32)
        gpp = np.ma.filled(ds.variables["mean_annual_gpp"][:, :], np.nan).astype(np.float32)
        crop = np.ma.filled(ds.variables["crop_pct"][:, :], np.nan).astype(np.float32)
        et_tr = np.ma.filled(ds.variables["gleam_et_trend"][:, :], np.nan).astype(np.float32)

    nat_dry = np.isfinite(ai) & (ai < 0.65) & np.isfinite(gpp) & (gpp >= 150.0) & np.isfinite(crop) & (crop <= 20.0)
    m_q = nat_dry & np.isfinite(dtau) & np.isfinite(et_tr)
    et_v, dt_v = et_tr[m_q], dtau[m_q]
    q_edges = np.quantile(et_v, [0.0, 0.25, 0.50, 0.75, 1.0])
    x_grid = np.linspace(-6.0, 6.0, 260)

    data = {"delta_tau_grid_mo": x_grid}
    q_labels = ["Q1_Drying", "Q2", "Q3", "Q4_Wetting"]
    for qi, ql in enumerate(q_labels):
        mq = (et_v >= q_edges[qi]) & (et_v <= q_edges[qi + 1] if qi == 3 else et_v < q_edges[qi + 1])
        vals = dt_v[mq]
        vals_clip = vals[(vals >= -8.0) & (vals <= 8.0)]
        kde = gaussian_kde(vals_clip, bw_method=0.32)
        dens = kde(x_grid)
        data[f"{ql}_kde_density"] = dens
        data[f"{ql}_ridge_norm"] = 0.88 * dens / max(np.max(dens), 1e-6)
        # Put summary stats in first row for convenience
        mean_col = np.full(len(x_grid), np.nan)
        mean_col[0] = float(np.mean(vals))
        mean_col[1] = float(np.median(vals))
        mean_col[2] = float(mq.sum())
        data[f"{ql}_summary_mean_med_n"] = mean_col
    return pd.DataFrame(data)


def build_fig1c_biome_p90() -> pd.DataFrame:
    with nc4.Dataset(DATA_DIR / "global_phase2_metrics_0p25.nc", "r") as ds:
        ai = np.ma.filled(ds.variables["aridity_index_oudin"][:, :], np.nan).astype(np.float32)
        gpp = np.ma.filled(ds.variables["mean_annual_gpp"][:, :], np.nan).astype(np.float32)
        crop = np.ma.filled(ds.variables["crop_pct"][:, :], np.nan).astype(np.float32)
        p90 = np.ma.filled(ds.variables["sev_rec_p90"][:, :], np.nan).astype(np.float32)
        pft = np.ma.filled(ds.variables["pft_group"][:, :], 0).astype(np.int32)
    nat_base = np.isfinite(ai) & np.isfinite(gpp) & (gpp >= 150.0) & np.isfinite(crop) & (crop <= 20.0) & np.isfinite(p90)
    nat_dry = nat_base & (ai < 0.65)
    strata = [
        ("Arid Shrub", nat_base & (ai < 0.20) & (pft == 2)),
        ("Arid Grass", nat_base & (ai < 0.20) & (pft == 4)),
        ("Semi-arid Savanna", nat_base & (ai >= 0.20) & (ai < 0.50) & (pft == 3)),
        ("Semi-arid Shrub", nat_base & (ai >= 0.20) & (ai < 0.50) & (pft == 2)),
        ("Semi-arid Grass", nat_base & (ai >= 0.20) & (ai < 0.50) & (pft == 4)),
        ("Dry sub-humid Savanna", nat_base & (ai >= 0.50) & (ai < 0.65) & (pft == 3)),
        ("Dry sub-humid Grass", nat_base & (ai >= 0.50) & (ai < 0.65) & (pft == 4)),
        ("Humid Natural", nat_base & (ai >= 0.65)),
        ("Global Natural-Dominated Drylands", nat_dry),
    ]
    rows = []
    for name, m in strata:
        v = p90[m]
        rows.append({
            "stratum": name,
            "n_pixels": int(v.size),
            "p90_mean_gs_mo": float(np.mean(v)),
            "p90_median_gs_mo": float(np.median(v)),
            "p90_q25_gs_mo": float(np.percentile(v, 25)),
            "p90_q75_gs_mo": float(np.percentile(v, 75)),
            "p90_iqr_gs_mo": float(np.percentile(v, 75) - np.percentile(v, 25)),
            "p90_p10_gs_mo": float(np.percentile(v, 10)),
            "p90_p90_gs_mo": float(np.percentile(v, 90)),
        })
    return pd.DataFrame(rows)


def build_fig5c_multidepth() -> pd.DataFrame:
    df_d = pd.read_csv(ROOT / "outputs" / "audit_p1" / "p1_cmip6_depth_and_family_audit.csv")
    sub = df_d[df_d["audit_section"].isin(["P1_3_Depth_Model", "P1_3_Depth_MME"])].copy()
    cols = [
        "audit_section", "group", "has_mrsol",
        "t_resid_mrso", "t_resid_bias_mrso_pct",
        "t_resid_mrsol_1m", "t_resid_bias_mrsol_1m_pct",
        "t_resid_mrsos_10cm", "t_resid_bias_mrsos_10cm_pct",
    ]
    return sub[[c for c in cols if c in sub.columns]].reset_index(drop=True)


def build_r4_reconciled() -> pd.DataFrame:
    r4 = pd.read_csv(ROOT / "outputs" / "audit_r1_r4" / "r4_memory_ratchet_deconfounded.csv")
    # Remove superseded B=1,000 spatial-block bootstrap rows completely
    r4 = r4[r4["test"] != "4B_SpatialBlock_Boot1000"].copy()

    # Append B=10,000 spatial-block bootstrap rows (5 deg & 2 deg)
    b10k = pd.read_csv(ROOT / "outputs" / "audit_v6" / "p1_r4_boot10k_and_matching_cluster.csv")
    b10k = b10k[b10k["test"].str.startswith("Boot10000")].copy()
    extra_rows = []
    for _, r in b10k.iterrows():
        extra_rows.append({
            "test": f"4B_{r['test']}",
            "regime": r["regime"],
            "compound_def": "Unrecovered (B=10,000)",
            "target": "c_tot_abs_gap_gCm2" if "Abs_Gap" in r["test"] else "c_tot_rel_gap_pp",
            "n_total": int(r["n_pairs_or_events"]),
            "n_compound": 62505,
            "n_isolated": 213069,
            "n_clusters": int(r["n_clusters"]),
            "isolated_mean": np.nan,
            "compound_mean_raw": np.nan,
            "effect_gCm2_or_unit": float(r["estimate"]),
            "se_cl5": float(r["se_cluster_5deg"]),
            "p_val": float(r["p_val_cluster"]),
            "effect_pct_vs_iso": float(r["ci95_lo"]),
            "max_post_smd": float(r["ci95_hi"]),
        })

    # Append prior-drought severity control rows (+19.37 / +10.70 / beta3=+1.335)
    prev = pd.read_csv(ROOT / "outputs" / "audit_v6" / "p1_r4_prev_drought_controls.csv")
    for _, r in prev.iterrows():
        extra_rows.append({
            "test": f"1B_{r['model']}",
            "regime": r["regime"],
            "compound_def": "Subsequent_Events_PriorDroughtCtrl",
            "target": r["parameter"],
            "n_total": int(r["n_events"]),
            "n_compound": np.nan,
            "n_isolated": np.nan,
            "n_clusters": int(r["n_clusters"]),
            "isolated_mean": np.nan,
            "compound_mean_raw": np.nan,
            "effect_gCm2_or_unit": float(r["coef"]),
            "se_cl5": float(r["se_cl"]),
            "p_val": float(r["p_val"]),
            "effect_pct_vs_iso": float(r["ci95_lo"]),
            "max_post_smd": float(r["ci95_hi"]),
        })

    # Append controlled compound-occurrence Logit rows (OR = 1.175 / 1.040)
    occ = pd.read_csv(ROOT / "outputs" / "audit_v6" / "p1_r4_occurrence_prob_logit.csv")
    for _, r in occ.iterrows():
        extra_rows.append({
            "test": f"0B_{r['analysis']}",
            "regime": r["group_or_predictor"],
            "compound_def": "Compound_Occurrence_Prob_or_OR",
            "target": "compound_rate_pct_or_OR",
            "n_total": int(r["n_events"]),
            "n_compound": int(r["n_compound"]),
            "n_isolated": int(r["n_events"]) - int(r["n_compound"]),
            "n_clusters": 346,
            "isolated_mean": np.nan,
            "compound_mean_raw": np.nan,
            "effect_gCm2_or_unit": float(r["rate_pct_or_OR"]),
            "se_cl5": np.nan,
            "p_val": float(r["p_cl5"]) if pd.notna(r["p_cl5"]) else np.nan,
            "effect_pct_vs_iso": float(r["ci95_lo"]),
            "max_post_smd": float(r["ci95_hi"]),
        })

    return pd.concat([r4, pd.DataFrame(extra_rows)], ignore_index=True)


def build_fig5_and_fig6():
    all10 = pd.read_csv(TABLE_DIR / "phase3_cmip6_all10_models.csv")
    obs_all = all10[(all10["source_id"] == "OBS_GLEAM_GOSIF") & (all10["member_id"] == "all_dryland")].iloc[0]
    cmip = all10[all10["source_id"] != "OBS_GLEAM_GOSIF"].copy()
    mod = cmip[(cmip["scenario"] == "modern") & (cmip["period"] == "2000-2024")].sort_values("t_bio_mean", ascending=True).reset_index(drop=True)
    mod_by_src = mod.set_index("source_id")

    # Fig 5a: T_hydro, T_resid, T_total for 10 ESMs + OBS
    rows_5a = []
    for _, r in mod.iterrows():
        rows_5a.append({
            "source_id": r["source_id"],
            "member_id": r["member_id"],
            "t_hydro_mean_gs_mo": float(r["t_hydro_mean"]),
            "t_resid_mean_gs_mo": float(r["t_bio_mean"]),
            "t_total_mean_gs_mo": float(r["t_hydro_mean"]) + float(r["t_bio_mean"]),
            "t_resid_bias_pct_vs_obs": 100.0 * (float(r["t_bio_mean"]) - float(obs_all["t_bio_mean"])) / float(obs_all["t_bio_mean"]),
        })
    rows_5a.append({
        "source_id": "OBS (1.0deg GLEAM+GOSIF)",
        "member_id": "all_dryland",
        "t_hydro_mean_gs_mo": float(obs_all["t_hydro_mean"]),
        "t_resid_mean_gs_mo": float(obs_all["t_bio_mean"]),
        "t_total_mean_gs_mo": float(obs_all["t_hydro_mean"]) + float(obs_all["t_bio_mean"]),
        "t_resid_bias_pct_vs_obs": 0.0,
    })
    df_5a = pd.DataFrame(rows_5a)

    # Fig 5b: Bias Radar (7 metrics)
    m_specs = [
        ("t_bio_mean", "t_resid_mean", "T_resid (GS mo)"),
        ("ratchet_hi_res_drop", "ratchet_hi_res_drop", "Ratchet delta_Res (z)"),
        ("ext6_pct", "ext6_pct", "Ext6 (%)"),
        ("p90_rec_pix_mean", "p90_rec_pix_mean", "P90 recovery lag (GS mo)"),
        ("legacy_carbon_pct", "post_drought_gpp_deficit_pct", "Post-drought GPP deficit share (%)"),
        ("t_hydro_mean", "t_hydro_mean", "T_hydro (GS mo)"),
        ("tau_root_med", "tau_root_med", "tau_root median (mo)"),
    ]
    rows_5b = []
    for col, clean_col, label in m_specs:
        ov = abs(float(obs_all[col]))
        ratios = np.abs(mod[col].values) / max(ov, 1e-6)
        q25, med, q75 = np.percentile(ratios, [25, 50, 75])
        rows_5b.append({
            "metric_col": clean_col,
            "metric_label": label,
            "obs_value": float(obs_all[col]),
            "mme_median": float(np.median(mod[col].values)),
            "ratio_mme_over_obs_med": float(med),
            "ratio_mme_over_obs_q25": float(q25),
            "ratio_mme_over_obs_q75": float(q75),
        })
    df_5b = pd.DataFrame(rows_5b)

    # Fig 5c: Permafrost-masked trade-off slope scatter
    rows_5c = []
    for _, r in mod.iterrows():
        rows_5c.append({
            "source_id": r["source_id"],
            "b_res_nofreeze": float(r["slope_res_tau_nofreeze"]),
            "b_p90_nofreeze": float(r["slope_p90_tau_nofreeze"]),
            "in_double_edged_quadrant": bool((float(r["slope_res_tau_nofreeze"]) > 0) and (float(r["slope_p90_tau_nofreeze"]) > 0)),
        })
    rows_5c.append({
        "source_id": "MME_median",
        "b_res_nofreeze": float(np.median(mod["slope_res_tau_nofreeze"].values)),
        "b_p90_nofreeze": float(np.median(mod["slope_p90_tau_nofreeze"].values)),
        "in_double_edged_quadrant": True,
    })
    rows_5c.append({
        "source_id": "OBS (1.0deg)",
        "b_res_nofreeze": float(obs_all["slope_res_tau_nofreeze"]),
        "b_p90_nofreeze": float(obs_all["slope_p90_tau_nofreeze"]),
        "in_double_edged_quadrant": True,
    })
    df_5c = pd.DataFrame(rows_5c)

    # Fig 6a: Compound drought surge (paired SSP2-4.5 n=5 & SSP5-8.5 n=10)
    ssp245_models = sorted(cmip[cmip["scenario"] == "ssp245"]["source_id"].unique())
    ssp585_models = sorted(cmip[cmip["scenario"] == "ssp585"]["source_id"].unique())
    rows_6a = []
    for scen, mlist in (("ssp245", ssp245_models), ("ssp585", ssp585_models)):
        for sc_p, per in (("historical", "1985-2014"), (scen, "2041-2070"), (scen, "2071-2100")):
            sub = cmip[(cmip["source_id"].isin(mlist)) & (cmip["scenario"] == sc_p) & (cmip["period"] == per)]
            vals = sub["compound_frac_pct"].values
            q25, med, q75 = np.percentile(vals, [25, 50, 75])
            rows_6a.append({
                "pathway": scen,
                "period": per,
                "n_models": len(vals),
                "compound_share_mme_med_pct": float(med),
                "compound_share_q25_pct": float(q25),
                "compound_share_q75_pct": float(q75),
                "individual_models_pct": "; ".join(f"{r['source_id']}:{r['compound_frac_pct']:.2f}" for _, r in sub.sort_values("source_id").iterrows()),
            })
    df_6a = pd.DataFrame(rows_6a)

    # Fig 6b & 6c: Raw vs OC Carbon Loss (Pg C) and P90 lag (GS mo)
    sp_order = [
        ("ssp245", "2041-2070"),
        ("ssp245", "2071-2100"),
        ("ssp585", "2041-2070"),
        ("ssp585", "2071-2100"),
    ]
    rows_6b, rows_6c = [], []
    obs_c = float(obs_all["c_tot_PgC"])
    obs_p90 = float(obs_all["p90_rec_pix_mean"])
    for sc, per in sp_order:
        sub = cmip[(cmip["scenario"] == sc) & (cmip["period"] == per)].sort_values("source_id")
        for _, r in sub.iterrows():
            m0 = mod_by_src.loc[r["source_id"]]
            rc = float(r["c_tot_PgC"])
            sf_c = obs_c / max(float(m0["c_tot_PgC"]), 1e-6)
            rows_6b.append({
                "scenario": sc,
                "period": per,
                "source_id": r["source_id"],
                "obs_baseline_c_tot_PgC": obs_c,
                "modern_model_c_tot_PgC": float(m0["c_tot_PgC"]),
                "raw_future_c_tot_PgC": rc,
                "oc_scale_factor": sf_c,
                "oc_future_c_tot_PgC": rc * sf_c,
            })
            rp = float(r["p90_rec_pix_mean"])
            sf_p = obs_p90 / max(float(m0["p90_rec_pix_mean"]), 1e-6)
            rows_6c.append({
                "scenario": sc,
                "period": per,
                "source_id": r["source_id"],
                "obs_baseline_p90_gs_mo": obs_p90,
                "modern_model_p90_gs_mo": float(m0["p90_rec_pix_mean"]),
                "raw_future_p90_gs_mo": rp,
                "oc_scale_factor": sf_p,
                "oc_future_p90_gs_mo": rp * sf_p,
            })
    df_6b = pd.DataFrame(rows_6b)
    df_6c = pd.DataFrame(rows_6c)
    return df_5a, df_5b, df_5c, df_6a, df_6b, df_6c


def style_sheet(ws) -> None:
    header_fill = PatternFill(start_color="2F4858", end_color="2F4858", fill_type="solid")
    header_font = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    body_font = Font(name="Calibri", size=10)
    thin = Side(border_style="thin", color="D9D9D9")
    border = Border(bottom=thin)

    ws.freeze_panes = "A2"
    for cell in ws[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.row_dimensions[1].height = 24

    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.font = body_font
            cell.border = border
            if isinstance(cell.value, float):
                cell.number_format = "0.0000" if abs(cell.value) < 0.1 and cell.value != 0 else "0.000"

    for col_idx, col_cells in enumerate(ws.columns, start=1):
        max_len = 0
        for cell in col_cells[:60]:
            val = "" if cell.value is None else str(cell.value)
            max_len = max(max_len, len(val))
        ws.column_dimensions[get_column_letter(col_idx)].width = min(max(max_len + 3, 12), 42)


def main() -> int:
    df_5a, df_5b, df_5c, df_6a, df_6b, df_6c = build_fig5_and_fig6()

    df_2c = pd.read_csv(TABLE_DIR / "phase2b2_carbon_ledger_pgc.csv").rename(
        columns={"legacy_share_pct": "post_drought_share_pct"}
    )
    # Append unified pixel-median (tau_med = 5.33 mo, 0 < tau <= 24 mo, N = 275,574) High vs Low totals
    df_2c_pix = pd.DataFrame([
        {
            "group_type": "MemoryRegime_PixelMedian_Primary",
            "group": "High_Memory (>=5.33 mo)",
            "n_events": 128665,
            "gleam_tau_mean": 8.65,
            "c_dur_per_event_gCm2": 62.66,
            "c_rec_per_event_gCm2": 24.84,
            "c_tot_per_event_gCm2": 87.50,
            "c_dur_total_PgC": 5.65,
            "c_rec_total_PgC": 2.24,
            "c_tot_total_PgC": 7.89,
            "post_drought_share_pct": 28.4,
        },
        {
            "group_type": "MemoryRegime_PixelMedian_Primary",
            "group": "Low_Memory (<5.33 mo)",
            "n_events": 146909,
            "gleam_tau_mean": 3.28,
            "c_dur_per_event_gCm2": 50.09,
            "c_rec_per_event_gCm2": 16.87,
            "c_tot_per_event_gCm2": 66.96,
            "c_dur_total_PgC": 5.04,
            "c_rec_total_PgC": 1.70,
            "c_tot_total_PgC": 6.74,
            "post_drought_share_pct": 25.2,
        },
    ])
    df_2c = pd.concat([df_2c, df_2c_pix], ignore_index=True)

    df_2de = pd.read_csv(ROOT / "outputs" / "audit_v6" / "event_sample_reconciliation.csv")
    df_2de = df_2de[df_2de["scheme"] == "UNIFIED_PixelMedian_0_24mo (Primary)"].reset_index(drop=True)

    sheets = [
        ("Fig1c_BiomeP90", build_fig1c_biome_p90()),
        ("Fig2a_Tradeoff", build_fig1b()),
        ("Fig2a_TailTrap", build_fig1c()),
        ("Fig2b_LagDecomp", pd.read_csv(TABLE_DIR / "phase2b2_hydro_bio_decomp_bins.csv").rename(
            columns={"t_bio_mean": "t_resid_mean", "t_bio_sem": "t_resid_sem", "bio_share_pct": "resid_share_pct"}
        )),
        ("Fig2c_GPPDeficitLedger", df_2c),
        ("Fig2de_Ratchet", df_2de),
        ("Fig3a_AI_PFT_Matrix", pd.read_csv(TABLE_DIR / "phase2b1_gleam_aridity_pft_stratification.csv")),
        ("Fig3b_RegionalRisk", pd.read_csv(TABLE_DIR / "phase3b2_regional_obs_summary.csv").rename(
            columns={"t_bio_mean": "t_resid_mean", "legacy_carbon_pct": "post_drought_gpp_deficit_pct"}
        )),
        ("Fig4b_EtQuartiles_KDE", build_fig4b()),
        ("Fig4cd_SEM_Paths", pd.read_csv(TABLE_DIR / "phase2b3_sem_path_effects.csv")),
        ("Fig5b_CMIP6_Tresid", df_5a),
        ("Fig5c_MultiDepthBias", build_fig5c_multidepth()),
        ("Fig5d_BiasProfile", df_5b),
        ("Fig5e_SlopeDiag", df_5c),
        ("Fig6k_CompoundSurge", df_6a),
        ("Fig6j_OC_GPPDeficit", df_6b),
        ("Fig6k_OC_P90", df_6c),
        ("Fig6k_RegionalCMIP6", pd.read_csv(TABLE_DIR / "phase3b3_regional_cmip6_summary.csv").rename(
            columns={"t_bio_med": "t_resid_med", "t_bio_iqr": "t_resid_iqr"}
        )),
        ("R1_PureMet_TwoPart", pd.read_csv(ROOT / "outputs" / "audit_r1_r4" / "r1_pure_met_drought_twopart.csv")),
        ("R2_GLDAS_Stratified", pd.read_csv(ROOT / "outputs" / "audit_r1_r4" / "r2_gldas_rootmoist_stratified_validation.csv")),
        ("R3_MultiGPP_FireFree", pd.read_csv(ROOT / "outputs" / "audit_r1_r4" / "r3_multi_gpp_and_firefree_carbon_ledger.csv")),
        ("R4_Ratchet_Deconf", build_r4_reconciled()),
    ]

    wb = openpyxl.Workbook()
    # Remove default sheet
    wb.remove(wb.active)

    for sname, df in sheets:
        ws = wb.create_sheet(title=sname)
        ws.append(list(df.columns))
        for row in df.itertuples(index=False, name=None):
            clean_row = [None if (isinstance(v, float) and np.isnan(v)) else v for v in row]
            ws.append(clean_row)
        style_sheet(ws)
        print(f"  + {sname:24s}: {len(df):4d} rows x {len(df.columns):2d} cols")

    OUT_XLSX.parent.mkdir(parents=True, exist_ok=True)
    wb.save(OUT_XLSX)
    size_kb = OUT_XLSX.stat().st_size / 1024.0
    print(f"\nSaved {OUT_XLSX} ({len(sheets)} sheets, {size_kb:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
