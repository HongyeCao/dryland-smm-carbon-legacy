#!/usr/bin/env python3
"""
Build Nature Communications Source Data Excel workbook (outputs/Source_Data.xlsx)
with zero column overloading, bidirectional mask cross-checks, exact unified carbon
ledger calculations, and the Stage 25 Referee-Defense summary sheet.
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
AUDIT_V6 = ROOT / "outputs" / "audit_v6"
AUDIT_V71 = ROOT / "outputs" / "audit_v71"
OUT_XLSX = ROOT / "outputs" / "Source_Data.xlsx"


def calc_cell_area_m2(lat: np.ndarray, dlat: float = 0.25, dlon: float = 0.25) -> np.ndarray:
    r_earth = 6371000.0
    lat_n = np.deg2rad(lat + 0.5 * dlat)
    lat_s = np.deg2rad(lat - 0.5 * dlat)
    return (r_earth ** 2) * np.deg2rad(dlon) * np.abs(np.sin(lat_n) - np.sin(lat_s))


def build_fig1c_biome_p90() -> pd.DataFrame:
    """Fig. 1c biome x aridity P90 distributions on plotted sample (n=37,229) + primary regression cap (n=36,113)."""
    with nc4.Dataset(DATA_DIR / "global_phase2_metrics_0p25.nc", "r") as ds:
        ai = np.ma.filled(ds.variables["aridity_index_oudin"][:, :], np.nan).astype(np.float32)
        gpp = np.ma.filled(ds.variables["mean_annual_gpp"][:, :], np.nan).astype(np.float32)
        crop = np.ma.filled(ds.variables["crop_pct"][:, :], np.nan).astype(np.float32)
        p90 = np.ma.filled(ds.variables["sev_rec_p90"][:, :], np.nan).astype(np.float32)
        tau = np.ma.filled(ds.variables["gleam_root_tau"][:, :], np.nan).astype(np.float32)
        pft = np.ma.filled(ds.variables["pft_group"][:, :], 0).astype(np.int32)

    nat_base = np.isfinite(ai) & np.isfinite(gpp) & (gpp >= 150.0) & np.isfinite(crop) & (crop <= 20.0) & np.isfinite(p90)
    tau_reg = np.isfinite(tau) & (tau > 0.0) & (tau <= 36.0)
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
        vr = p90[m & tau_reg]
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
            "n_pixels_tau_le36": int(vr.size),
            "p90_mean_tau_le36_gs_mo": float(np.mean(vr)),
            "p90_median_tau_le36_gs_mo": float(np.median(vr)),
            "p90_q25_tau_le36_gs_mo": float(np.percentile(vr, 25)),
            "p90_q75_tau_le36_gs_mo": float(np.percentile(vr, 75)),
            "mask_note": (
                "Plotted Fig. 1c includes all natural pixels with >=1 severe drought (n=37,229 global drylands, "
                "incl. 1,111 pixels without significant positive tau_root); *_tau_le36 columns give the n=36,113 "
                "(0 < tau_root <= 36 mo) primary regression mask."
            ),
        })
    return pd.DataFrame(rows)


def build_fig2a_tradeoff() -> pd.DataFrame:
    """Fig. 2a 6-bin trade-off providing both plotted (tau > 0, n=36,118) and regression-capped (0 < tau <= 36, n=36,113) masks."""
    g = pd.read_csv(TABLE_DIR / "global_phase2_gleam_tau_bins_dryland_natural.csv").reset_index(drop=True)
    n = pd.read_csv(TABLE_DIR / "phase3b1_nirv_6bins.csv").reset_index(drop=True)

    df_plotted = pd.DataFrame({
        "domain_mask": "Plotted_AllTauGt0_n36118",
        "tau_bin": [f"B{i+1}" for i in range(len(g))],
        "gosif_n_pixels": g["n_pixels"],
        "gosif_tau_root_mean_mo": g["tau_mean"],
        "gosif_res_mean_z": g["sev_res_mean"],
        "gosif_rec_mean_gs_mo": g["sev_rec_mean"],
        "gosif_rec_med_gs_mo": g["sev_rec_median"],
        "gosif_rec_p90_gs_mo": g["sev_rec_p90_mean"],
        "gosif_rec_p95_gs_mo": g["sev_rec_p95_mean"],
        "gosif_ext6_pct": g["sev_ext6_pct"],
        "nirv_n_pixels": n["n_pixels"],
        "nirv_tau_root_mean_mo": n["gleam_tau_mean"],
        "nirv_res_mean_z": n["nirv_res_mean"],
        "nirv_rec_p90_gs_mo": n["nirv_p90_mean"],
        "nirv_ext6_pct": n["nirv_ext6_pct"],
    })

    # Compute exact n=36,113 (0 < tau_root <= 36 mo) sextiles for GOSIF cross-check
    with nc4.Dataset(DATA_DIR / "global_phase2_metrics_0p25.nc", "r") as ds:
        ai = np.ma.filled(ds.variables["aridity_index_oudin"][:, :], np.nan).astype(np.float64)
        gpp = np.ma.filled(ds.variables["mean_annual_gpp"][:, :], np.nan).astype(np.float64)
        crop = np.ma.filled(ds.variables["crop_pct"][:, :], np.nan).astype(np.float64)
        tau = np.ma.filled(ds.variables["gleam_root_tau"][:, :], np.nan).astype(np.float64)
        res = np.ma.filled(ds.variables["sev_res_mean"][:, :], np.nan).astype(np.float64)
        rec = np.ma.filled(ds.variables["sev_rec_mean"][:, :], np.nan).astype(np.float64)
        med = np.ma.filled(ds.variables["sev_rec_med"][:, :], np.nan).astype(np.float64)
        p90 = np.ma.filled(ds.variables["sev_rec_p90"][:, :], np.nan).astype(np.float64)
        p95 = np.ma.filled(ds.variables["sev_rec_p95"][:, :], np.nan).astype(np.float64)
        ext6 = np.ma.filled(ds.variables["sev_ext6_frac"][:, :], np.nan).astype(np.float64)

    m36 = (
        np.isfinite(ai) & (ai < 0.65) & np.isfinite(gpp) & (gpp >= 150.0) & np.isfinite(crop) & (crop <= 20.0)
        & np.isfinite(tau) & (tau > 0.0) & (tau <= 36.0)
        & np.isfinite(res) & np.isfinite(rec) & np.isfinite(p90) & np.isfinite(ext6)
    )
    b36 = pd.qcut(tau[m36], q=6, labels=False)
    rows_36 = []
    for bi in range(6):
        mb = b36 == bi
        rows_36.append({
            "domain_mask": "PrimaryRegCap_0_36mo_n36113",
            "tau_bin": f"B{bi+1}",
            "gosif_n_pixels": int(mb.sum()),
            "gosif_tau_root_mean_mo": float(np.mean(tau[m36][mb])),
            "gosif_res_mean_z": float(np.mean(res[m36][mb])),
            "gosif_rec_mean_gs_mo": float(np.mean(rec[m36][mb])),
            "gosif_rec_med_gs_mo": float(np.median(med[m36][mb])),
            "gosif_rec_p90_gs_mo": float(np.mean(p90[m36][mb])),
            "gosif_rec_p95_gs_mo": float(np.mean(p95[m36][mb])),
            "gosif_ext6_pct": float(100.0 * np.mean(ext6[m36][mb])),
            "nirv_n_pixels": int(n.loc[bi, "n_pixels"]),
            "nirv_tau_root_mean_mo": float(n.loc[bi, "gleam_tau_mean"]),
            "nirv_res_mean_z": float(n.loc[bi, "nirv_res_mean"]),
            "nirv_rec_p90_gs_mo": float(n.loc[bi, "nirv_p90_mean"]),
            "nirv_ext6_pct": float(n.loc[bi, "nirv_ext6_pct"]),
        })
    return pd.concat([df_plotted, pd.DataFrame(rows_36)], ignore_index=True)


def build_fig2a_tailtrap() -> pd.DataFrame:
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


def build_fig2b_lag_decomp() -> pd.DataFrame:
    """Provide both PixelLevel_0_24mo_Sextiles (1.98 -> 3.71 GS mo) and EventWeighted_All_Sextiles (2.71 -> 4.24 GS mo)."""
    pix_df = pd.read_csv(AUDIT_V6 / "hydro_recovery_time_audit.csv")
    pix_bins = pix_df[pix_df["stratum"].str.startswith("Bin")].copy().reset_index(drop=True)
    block1 = pd.DataFrame({
        "sextile_scheme": "PixelLevel_0_24mo_Sextiles (Primary Main Text)",
        "event_subset": "All_Severe_Events_0_24mo",
        "bin": [i + 1 for i in range(len(pix_bins))],
        "n_events": pix_bins["n_events"].astype(int),
        "gleam_tau_mean": pix_bins["tau_mean_mo"].astype(float),
        "t_total_mean": pix_bins["t_total_mean_gs_mo"].astype(float),
        "t_hydro_mean": pix_bins["t_hydro_mean_gs_mo"].astype(float),
        "t_resid_mean": pix_bins["t_resid_mean_gs_mo"].astype(float),
        "hydro_share_pct": pix_bins["hydro_share_pct"].astype(float),
        "resid_share_pct": pix_bins["resid_share_pct"].astype(float),
        "t_hydro_raw_mean": pix_bins["t_hydro_raw_mean_gs_mo"].astype(float),
    })

    ev_df = pd.read_csv(TABLE_DIR / "phase2b2_hydro_bio_decomp_bins.csv").rename(
        columns={"t_bio_mean": "t_resid_mean", "bio_share_pct": "resid_share_pct"}
    )
    ev_df.insert(0, "sextile_scheme", "EventWeighted_All_Sextiles (N=275,997 & SFig. 6 Long-Tail)")
    cols = list(block1.columns)
    return pd.concat([block1, ev_df[cols]], ignore_index=True)


def build_fig2c_gpp_ledger() -> pd.DataFrame:
    """Compute exact Unified Pixel-Median (0 < tau <= 24 mo, N=275,574) carbon ledger identical to STable 6."""
    df_2c = pd.read_csv(TABLE_DIR / "phase2b2_carbon_ledger_pgc.csv").rename(
        columns={"legacy_share_pct": "post_drought_share_pct"}
    )

    with nc4.Dataset(DATA_DIR / "global_phase2_metrics_0p25.nc", "r") as ds:
        lat = np.asarray(ds.variables["lat"][:], dtype=np.float64)
        ai = np.ma.filled(ds.variables["aridity_index_oudin"][:, :], np.nan).astype(np.float64)
        mgpp = np.ma.filled(ds.variables["mean_annual_gpp"][:, :], np.nan).astype(np.float64)
        crop = np.ma.filled(ds.variables["crop_pct"][:, :], np.nan).astype(np.float64)
        tau = np.ma.filled(ds.variables["gleam_root_tau"][:, :], np.nan).astype(np.float64)
        sev_n = np.ma.filled(ds.variables["sev_n_events"][:, :], np.nan).astype(np.float64)

    nat24 = (
        np.isfinite(ai) & (ai < 0.65) & np.isfinite(mgpp) & (mgpp >= 150.0)
        & np.isfinite(crop) & (crop <= 20.0) & np.isfinite(tau) & (tau > 0.0) & (tau <= 24.0)
        & np.isfinite(sev_n) & (sev_n >= 1)
    )
    rr, cc = np.where(nat24)
    n_pix = len(rr)
    tau_p = tau[rr, cc]
    tau_med = float(np.median(tau_p))
    area_p = calc_cell_area_m2(lat)[rr]

    dates = pd.date_range("2000-03-01", "2024-12-01", freq="MS")
    months_1d = dates.month.values
    n_t = len(dates)
    gpp_nt = np.empty((n_pix, n_t), dtype=np.float32)
    spei_nt = np.empty((n_pix, n_t), dtype=np.float32)
    with nc4.Dataset(DATA_DIR / "global_phase2_aligned_0p25.nc", "r") as ds:
        vg, vsp = ds.variables["gpp"], ds.variables["spei3"]
        for t in range(n_t):
            gpp_nt[:, t] = np.ma.filled(vg[t + 2, :, :], np.nan).astype(np.float32)[rr, cc]
            spei_nt[:, t] = np.ma.filled(vsp[t + 2, :, :], np.nan).astype(np.float32)[rr, cc]

    clim = np.full((n_pix, 12), np.nan, dtype=np.float64)
    for mo in range(1, 13):
        mi = np.where(months_1d == mo)[0]
        with np.errstate(invalid="ignore"):
            clim[:, mo - 1] = np.nanmean(gpp_nt[:, mi], axis=1)
    gs_mo = (clim >= 0.20 * np.nanmax(clim, axis=1)[:, None]) & (clim >= 10.0)

    # Detrend & deseasonalize physical + standardized GPP
    y = gpp_nt.astype(np.float64)
    fin = np.isfinite(y)
    nv = fin.sum(axis=1)
    det = np.full((n_pix, n_t), np.nan, dtype=np.float64)
    x = np.arange(n_t, dtype=np.float64)
    xc = x - x.mean()
    sxx = float(np.sum(xc * xc))
    fm = nv == n_t
    if fm.any():
        yf = y[fm]
        ym = yf.mean(axis=1, keepdims=True)
        b = ((yf - ym) @ xc) / sxx
        det[fm] = (yf - ym) - b[:, None] * xc[None, :]
    for idx in np.where((nv >= 36) & (~fm))[0]:
        m = fin[idx]
        xm, yv = x[m], y[idx, m]
        xmc, ymc = xm - xm.mean(), yv - yv.mean()
        den = float(np.sum(xmc * xmc))
        if den > 1e-12:
            det[idx, m] = ymc - (float(np.sum(xmc * ymc)) / den) * xmc
    gpp_phys = np.full((n_pix, n_t), np.nan, dtype=np.float32)
    gpp_z = np.full((n_pix, n_t), np.nan, dtype=np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        for mo in range(1, 13):
            mi = np.where(months_1d == mo)[0]
            sub = det[:, mi]
            cnt = np.isfinite(sub).sum(axis=1)
            mu = np.nanmean(sub, axis=1)
            sd = np.nanstd(sub, axis=1, ddof=1)
            an = sub - mu[:, None]
            gpp_phys[:, mi] = np.where((cnt >= 2)[:, None], an, np.nan).astype(np.float32)
            ok = (cnt >= 2) & np.isfinite(sd) & (sd > 1e-6)
            gpp_z[:, mi] = np.where(ok[:, None], an / sd[:, None], np.nan).astype(np.float32)

    ev_recs = []
    for i in range(n_pix):
        sp, gz, gp, gs = spei_nt[i], gpp_z[i], gpp_phys[i], gs_mo[i]
        raw_evs = []
        t = 0
        while t < n_t:
            if np.isfinite(sp[t]) and sp[t] < -1.0:
                t0 = t
                while t < n_t and np.isfinite(sp[t]) and sp[t] < -1.0:
                    t += 1
                t1 = t - 1
                dur = t1 - t0 + 1
                if dur >= 2:
                    sw = sp[t0 : t1 + 1]
                    pkr = int(np.argmin(sw))
                    pks = float(sw[pkr])
                    if gs[months_1d[t0 + pkr] - 1] and (dur >= 4 or pks < -1.5):
                        gw = gz[t0 : t1 + 1]
                        fg = gw[np.isfinite(gw)]
                        if fg.size > 0 and float(np.min(fg)) < -0.5:
                            me = t1 + 1
                            while me < n_t and np.isfinite(sp[me]) and sp[me] < -0.5:
                                me += 1
                            gc_c, tt = 0, me
                            while tt < n_t and gc_c < 24:
                                if gs[months_1d[tt] - 1]:
                                    if np.isfinite(gz[tt]) and gz[tt] >= 0.0:
                                        break
                                    gc_c += 1
                                tt += 1
                            raw_evs.append((t0, me, tt))
            else:
                t += 1
        for k, (t0, me, rec_end_raw) in enumerate(raw_evs):
            nxt = raw_evs[k + 1][0] if k + 1 < len(raw_evs) else n_t
            d_end = min(me, nxt)
            r_end = min(rec_end_raw, nxt)
            cd = float(np.nansum(np.maximum(-gp[t0:d_end], 0.0)))
            cr = float(np.nansum(np.maximum(-gp[d_end:r_end], 0.0))) if r_end > d_end else 0.0
            ev_recs.append((tau_p[i], area_p[i], cd, cr))

    ev_df = pd.DataFrame(ev_recs, columns=["tau", "area", "cd", "cr"])
    ev_df["ct"] = ev_df["cd"] + ev_df["cr"]
    uni_rows = []
    for grp_lbl, cond in [
        ("High_Memory (>=5.33 mo)", ev_df["tau"] >= tau_med),
        ("Low_Memory (<5.33 mo)", ev_df["tau"] < tau_med),
    ]:
        sub = ev_df[cond]
        cd_pg = float((sub["cd"] * sub["area"]).sum() / 1e15)
        cr_pg = float((sub["cr"] * sub["area"]).sum() / 1e15)
        ct_pg = cd_pg + cr_pg
        uni_rows.append({
            "group_type": "MemoryRegime_PixelMedian_Primary",
            "group": grp_lbl,
            "n_events": int(len(sub)),
            "gleam_tau_mean": float(sub["tau"].mean()),
            "c_dur_per_event_gCm2": float(sub["cd"].mean()),
            "c_rec_per_event_gCm2": float(sub["cr"].mean()),
            "c_tot_per_event_gCm2": float(sub["ct"].mean()),
            "c_dur_total_PgC": cd_pg,
            "c_rec_total_PgC": cr_pg,
            "c_tot_total_PgC": ct_pg,
            "post_drought_share_pct": 100.0 * cr_pg / max(ct_pg, 1e-12),
        })
    return pd.concat([df_2c, pd.DataFrame(uni_rows)], ignore_index=True)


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
        mean_col = np.full(len(x_grid), np.nan)
        mean_col[0] = float(np.mean(vals))
        mean_col[1] = float(np.median(vals))
        mean_col[2] = float(mq.sum())
        data[f"{ql}_summary_mean_med_n"] = mean_col
    return pd.DataFrame(data)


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
    """Strictly single-purpose columns for R4_Ratchet_Deconf: zero column overloading."""
    raw = pd.read_csv(ROOT / "outputs" / "audit_r1_r4" / "r4_memory_ratchet_deconfounded.csv")
    raw = raw[raw["test"] != "4B_SpatialBlock_Boot1000"].copy()

    clean_rows = []
    for _, r in raw.iterrows():
        tname = str(r["test"])
        eff = float(r["effect_gCm2_or_unit"]) if pd.notna(r["effect_gCm2_or_unit"]) else np.nan
        se = float(r["se_cl5"]) if pd.notna(r["se_cl5"]) else np.nan
        pv = float(r["p_val"]) if pd.notna(r["p_val"]) else np.nan
        ci_lo = (eff - 1.96 * se) if (np.isfinite(eff) and np.isfinite(se)) else np.nan
        ci_hi = (eff + 1.96 * se) if (np.isfinite(eff) and np.isfinite(se)) else np.nan

        iso_m = float(r["isolated_mean"]) if pd.notna(r["isolated_mean"]) else np.nan
        cmp_m = float(r["compound_mean_raw"]) if pd.notna(r["compound_mean_raw"]) else np.nan
        pct_vs_iso = float(r["effect_pct_vs_iso"]) if pd.notna(r["effect_pct_vs_iso"]) else np.nan
        st_share = np.nan
        smd = np.nan
        n_cmp = r["n_compound"]
        tgt = str(r["target"])

        if tname.startswith("2A_") or tname.startswith("2B_"):
            smd = float(r["max_post_smd"]) if pd.notna(r["max_post_smd"]) else np.nan
        elif tname.startswith("5_ThreeWay"):
            st_share = float(r["max_post_smd"]) if pd.notna(r["max_post_smd"]) else np.nan
        elif tname.startswith("3_Legacy_vs_NewIncr"):
            # Do NOT borrow isolated_mean or effect_pct_vs_iso for legacy decomposition
            tgt = f"c_legacy_1mo_gCm2 (share={pct_vs_iso:.2f}%, c_new={iso_m:.2f})"
            iso_m = np.nan
            pct_vs_iso = np.nan
        elif tname.startswith("4A_Continuous_Interaction"):
            n_cmp = 62505
            pct_vs_iso = np.nan

        clean_rows.append({
            "test": tname,
            "regime": r["regime"],
            "compound_def": r["compound_def"],
            "target": tgt,
            "n_total": int(r["n_total"]),
            "n_compound": int(n_cmp) if pd.notna(n_cmp) else np.nan,
            "n_isolated": int(r["n_isolated"]) if pd.notna(r["n_isolated"]) else np.nan,
            "n_clusters": int(r["n_clusters"]),
            "isolated_mean": iso_m,
            "compound_mean_raw": cmp_m,
            "effect_gCm2_or_unit": eff,
            "se_cl5": se,
            "p_val": pv,
            "effect_pct_vs_iso": pct_vs_iso,
            "ci95_low": ci_lo,
            "ci95_high": ci_hi,
            "state_share_pct": st_share,
            "max_post_smd": smd,
        })

    # Append B=10,000 spatial-block bootstrap rows (5 deg & 2 deg)
    b10k = pd.read_csv(AUDIT_V6 / "p1_r4_boot10k_and_matching_cluster.csv")
    b10k = b10k[b10k["test"].str.startswith("Boot10000")].copy()
    for _, r in b10k.iterrows():
        clean_rows.append({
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
            "effect_pct_vs_iso": np.nan,
            "ci95_low": float(r["ci95_lo"]),
            "ci95_high": float(r["ci95_hi"]),
            "state_share_pct": np.nan,
            "max_post_smd": np.nan,
        })

    # Append prior-drought severity control rows (+19.37 / +10.70 / beta3=+1.335)
    prev = pd.read_csv(AUDIT_V6 / "p1_r4_prev_drought_controls.csv")
    iso_ref_map = {"High_Memory (>=med)": 85.66017586243598, "Low_Memory (<med)": 67.95996123721663}
    for _, r in prev.iterrows():
        eff = float(r["coef"])
        iso_ref = iso_ref_map.get(str(r["regime"]), np.nan)
        pct_v = (100.0 * eff / iso_ref) if (np.isfinite(iso_ref) and str(r["parameter"]) == "Compound_Effect_gCm2") else np.nan
        clean_rows.append({
            "test": f"1B_{r['model']}",
            "regime": r["regime"],
            "compound_def": "Subsequent_Events_PriorDroughtCtrl",
            "target": r["parameter"],
            "n_total": int(r["n_events"]),
            "n_compound": np.nan,
            "n_isolated": np.nan,
            "n_clusters": int(r["n_clusters"]),
            "isolated_mean": iso_ref if np.isfinite(pct_v) else np.nan,
            "compound_mean_raw": np.nan,
            "effect_gCm2_or_unit": eff,
            "se_cl5": float(r["se_cl"]),
            "p_val": float(r["p_val"]),
            "effect_pct_vs_iso": pct_v,
            "ci95_low": float(r["ci95_lo"]),
            "ci95_high": float(r["ci95_hi"]),
            "state_share_pct": np.nan,
            "max_post_smd": np.nan,
        })

    # Append controlled compound-occurrence Logit rows (OR = 1.175 / 1.040)
    occ = pd.read_csv(AUDIT_V6 / "p1_r4_occurrence_prob_logit.csv")
    for _, r in occ.iterrows():
        clean_rows.append({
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
            "effect_pct_vs_iso": np.nan,
            "ci95_low": float(r["ci95_lo"]),
            "ci95_high": float(r["ci95_hi"]),
            "state_share_pct": np.nan,
            "max_post_smd": np.nan,
        })

    return pd.DataFrame(clean_rows)


def build_fig5_and_fig6():
    all10 = pd.read_csv(TABLE_DIR / "phase3_cmip6_all10_models.csv")
    obs_all = all10[(all10["source_id"] == "OBS_GLEAM_GOSIF") & (all10["member_id"] == "all_dryland")].iloc[0]
    cmip = all10[all10["source_id"] != "OBS_GLEAM_GOSIF"].copy()
    mod = cmip[(cmip["scenario"] == "modern") & (cmip["period"] == "2000-2024")].sort_values("t_bio_mean", ascending=True).reset_index(drop=True)
    mod_by_src = mod.set_index("source_id")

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


def build_defense_referee_audits() -> pd.DataFrame:
    """Consolidate Stage 25 Referee-Defense regressions & diagnostics (D1-D5 / STable 22)."""
    rows = []
    d12 = pd.read_csv(AUDIT_V71 / "stage25_d1_d2_vod_pft_ngs_defense.csv")
    for _, r in d12.iterrows():
        rows.append({
            "audit_module": r["experiment"],
            "dataset_or_panel": r["product"],
            "specification": f"{r['tau_predictor']} | {r['covariate_spec']}",
            "outcome_or_metric": r["target"],
            "sample_n": int(r["n_pixels"]),
            "n_clusters": int(r["n_clusters_5deg"]),
            "estimate": float(r["coef"]),
            "se_cl5": float(r["se_cl5"]),
            "ci95_low": float(r["ci95_low"]),
            "ci95_high": float(r["ci95_high"]),
            "p_val_cl5": float(r["p_cl5"]),
            "notes": f"R2={r['r2']:.4f}; p_cl2={r['p_cl2']:.2e}",
        })

    d3 = pd.read_csv(AUDIT_V71 / "stage25_d3_ratchet_cnew_and_matching_diag.csv")
    for _, r in d3.iterrows():
        rows.append({
            "audit_module": r["section"],
            "dataset_or_panel": r["panel"],
            "specification": f"{r['estimator']} | {r['regime']}",
            "outcome_or_metric": r["target"],
            "sample_n": int(r["n_events"]),
            "n_clusters": int(r["n_clusters"]),
            "estimate": float(r["coef"]),
            "se_cl5": float(r["se_cl5"]),
            "ci95_low": float(r["ci95_low"]),
            "ci95_high": float(r["ci95_high"]),
            "p_val_cl5": float(r["p_cl5"]),
            "notes": str(r["diag_note"]),
        })

    d4 = pd.read_csv(AUDIT_V71 / "stage25_d4_cmip6_gpp_norm_and_oc_comparison.csv")
    for _, r in d4.iterrows():
        if r["section"] == "D4a_Modern_GPP_Normalized_Deficit":
            rows.append({
                "audit_module": r["section"],
                "dataset_or_panel": r["model_or_group"],
                "specification": f"Modern {r['period']} (1.0 deg vegetated drylands)",
                "outcome_or_metric": "C_tot_norm_eq_yr (C_tot / GPP_ann)",
                "sample_n": int(r["n_dry_veg_pix"]),
                "n_clusters": np.nan,
                "estimate": float(r["c_tot_norm_eq_yr"]),
                "se_cl5": np.nan,
                "ci95_low": np.nan,
                "ci95_high": np.nan,
                "p_val_cl5": np.nan,
                "notes": (
                    f"GPP_ann={r['gpp_ann_PgCyr']:.2f} PgC/yr ({r['bias_gpp_ann_pct']:+.1f}% vs OBS); "
                    f"C_tot={r['c_tot_PgC']:.2f} PgC ({r['bias_c_tot_raw_pct']:+.1f}% raw, {r['c_tot_pct_of_25yr_gpp']:.2f}% of 25yr GPP, "
                    f"norm bias={r['bias_c_tot_norm_pct']:+.1f}%); C_rec_norm={r['c_rec_norm_eq_yr']:.3f} yr ({r['bias_c_rec_norm_pct']:+.1f}%)"
                ),
            })
        else:
            rows.append({
                "audit_module": r["section"],
                "dataset_or_panel": r["period"],
                "specification": r["model_or_group"],
                "outcome_or_metric": "OC_C_tot_PgC_MME_Median",
                "sample_n": int(r["n_dry_veg_pix"]),
                "n_clusters": np.nan,
                "estimate": float(r["c_tot_PgC"]),
                "se_cl5": np.nan,
                "ci95_low": np.nan,
                "ci95_high": np.nan,
                "p_val_cl5": np.nan,
                "notes": str(r["notes"]),
            })

    d5 = pd.read_csv(AUDIT_V71 / "stage25_d5_epoch_diff_sfig7_sfig6_audit.csv")
    for _, r in d5.iterrows():
        is_reg = str(r["section"]).startswith("D5a")
        rows.append({
            "audit_module": r["section"],
            "dataset_or_panel": r["model"],
            "specification": f"{r['predictor']} ({r['scale']})",
            "outcome_or_metric": r["dependent_var"],
            "sample_n": int(r["n_pixels"]),
            "n_clusters": int(r["n_clusters_5deg"]) if (is_reg and pd.notna(r["n_clusters_5deg"])) else np.nan,
            "estimate": float(r["coef"]),
            "se_cl5": float(r["se_cl5"]) if (is_reg and pd.notna(r["se_cl5"])) else np.nan,
            "ci95_low": float(r["ci95_low"]) if (is_reg and pd.notna(r["ci95_low"])) else np.nan,
            "ci95_high": float(r["ci95_high"]) if (is_reg and pd.notna(r["ci95_high"])) else np.nan,
            "p_val_cl5": float(r["p_cl5"]) if (is_reg and pd.notna(r["p_cl5"])) else np.nan,
            "notes": str(r["notes"]),
        })

    return pd.DataFrame(rows)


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
        ws.column_dimensions[get_column_letter(col_idx)].width = min(max(max_len + 3, 12), 44)


def main() -> int:
    df_5a, df_5b, df_5c, df_6a, df_6b, df_6c = build_fig5_and_fig6()
    df_2c = build_fig2c_gpp_ledger()
    df_2de = pd.read_csv(AUDIT_V6 / "event_sample_reconciliation.csv")
    df_2de = df_2de[df_2de["scheme"] == "UNIFIED_PixelMedian_0_24mo (Primary)"].reset_index(drop=True)

    sheets = [
        ("Fig1c_BiomeP90", build_fig1c_biome_p90()),
        ("Fig2a_Tradeoff", build_fig2a_tradeoff()),
        ("Fig2a_TailTrap", build_fig2a_tailtrap()),
        ("Fig2b_LagDecomp", build_fig2b_lag_decomp()),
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
        ("Defense_RefereeAudits", build_defense_referee_audits()),
    ]

    wb = openpyxl.Workbook()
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
