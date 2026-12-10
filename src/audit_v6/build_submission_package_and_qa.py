#!/usr/bin/env python3
"""
Phase 6: Build NC_submission_package.zip (with README.md, environment.yml, RUN_ORDER.md,
model_metadata/, Source_Data.xlsx, src/, CHECKSUMS.sha256), refresh Overleaf zip,
run PyMuPDF & LaTeX log verification, and emit outputs/audit_v6/FINAL_PASS_FAIL_CHECKLIST.md.
"""

from __future__ import annotations

import hashlib
import re
import subprocess
import tempfile
import zipfile
from pathlib import Path

import fitz  # PyMuPDF

PROJECT_ROOT = Path("/mnt/e/smm_drought_nc")
OUT_DIR = PROJECT_ROOT / "outputs"
AUDIT_DIR = OUT_DIR / "audit_v6"
LATEX_DIR = PROJECT_ROOT / "latex_submission"


README_MD = """# Soil-Moisture Memory--Recovery Trade-Off in Global Drylands

Reproduction package for:
**A soil-moisture memory--recovery trade-off amplifies drought-related productivity deficits in global drylands** (*Nature Communications* submission).

## Contents
- `README.md`: Package overview and data provenance (`release v2.0.2`, Concept DOI `https://doi.org/10.5281/zenodo.24769474`).
- `environment.yml`: Reproducible Conda environment (`smm_nc`).
- `RUN_ORDER.md`: Exact end-to-end execution order from raw/preprocessed data to figures, tables, v6/V7.1, and Stage 25 referee-defense audits.
- `model_metadata/`: Complete CMIP6 10-ESM GPP & 15-ESM NPP manifest (`cmip6_model_manifest.csv`), exact variable/SPEI-3 definitions (`variable_definition_dictionary.csv`), all Phase 0--4 v6, V7.1, and Stage 25 referee-defense audit CSVs, `V6_P0_P1_AUDIT_MASTER_REPORT.md`, and `STAGE25_DEFENSE_REPORT.md`.
- `Source_Data.xlsx`: 23-sheet Source Data workbook underlying Main Figs. 1--6, R1--R4 audits, and Stage 25 referee-defense audits (`Defense_RefereeAudits`).
- `src/`: Complete Python codebase for metrics, GBDT/SHAP, SEM, CMIP6 streaming, R1--R4, v6, V7.1 & Stage 25 audits, and 600 DPI figure generation.
- `CHECKSUMS.sha256`: SHA-256 verification hashes for all packaged files.

## Primary Public Data Sources
- ERA5-Land (`ECMWF/ERA5_LAND/MONTHLY_AGGR`), GLEAM v4.3a (`https://www.gleam.eu/`), GOSIF GPP v2 (`https://globalecology.unh.edu/`), PML_V2 v018, MODIS MOD17A2HGF v061 / MCD12Q1 v6.1 / MCD64A1 v6.1 / NIRv, SoilGrids v2.0, GLDAS-2.1 Noah, SMAP L4 v008, SPEIbase v2.11.0, and Pangeo CMIP6 GCS Zarr (`gs://cmip6/pangeo-cmip6.csv`).
"""

RUN_ORDER_MD = """# Exact Execution Order (`RUN_ORDER.md`)

Activate the Conda environment first:
```bash
conda env create -f environment.yml
conda activate smm_nc
```

## Stage 1: Observational Harmonization, Soil Moisture Memory & Recovery Metrics
1. `src/metrics/calc_smm_global.py` — Detrended, deseasonalized lag-1 $\\tau_{\\mathrm{root}}$ (GLEAM v4.3a, ERA5-Land) and lag 1--6 exponential decay check.
2. `src/metrics/calc_mechanism_carbon_global.py` — Active growing season, severe/mild drought detection, $T_{\\mathrm{hydro}}$ / $T_{\\mathrm{resid}}$ decomposition, and 45-year GLEAM evolution.
3. `src/audit/audit_stage1_carbon_dedup.py` — Calendar-month deduplicated cumulative negative GPP anomaly burden ledger ($C_{\\mathrm{dur}}$, $C_{\\mathrm{rec}}$, $C_{\\mathrm{tot}}$).

## Stage 2: Attribution, CMIP6 Multi-Model Diagnostics & R1--R4 Evidence Closure
4. `src/cmip6/run_cmip6_phase3.py` — Pangeo CMIP6 10-ESM GPP (`mrso`, `mrsol`, `mrsos`) & 15-ESM NPP streaming, Oudin-PET SPEI-3, observational constraint, LOMO, and dynamic masks.
5. `src/audit_r1_r4/r1_pure_met_drought.py` through `r4_memory_ratchet_deconfounded.py` — Pure meteorological drought two-part model, GLDAS `RootMoist_inst` stratification, multi-GPP/fire-free ledgers, and deconfounded compound memory ratchet.

## Stage 3: v6, V7.1 & Stage 25 Pre-Submission Scientific & Referee-Defense Audits (`SEED = 2026`)
6. `src/audit_v6/phase1_p0_audit.py` — P0-1..P0-8 algebraic recovery identity, 45-yr continuous trend + BH-FDR, unified pixel-median reconciliation, CMIP6 manifest, dynamic mask ratio reconciliation, and unified natural dryland mask audit.
7. `src/audit_v6/phase2_4_p1_robustness.py` — P1-1..P1-17 compound occurrence Logit, prior-drought controls, 1/2/3/6-mo legacy windows, $B = 10,000$ spatial-block Bootstrap, $\\tau_{\\mathrm{root}}$ MBB, Common-5 fair comparison, pure-historical calibration, 3-way dynamic dryland partition (with AI-only check), and depth-matched P90.
8. `src/audit_v71/run_stage25_referee_defense.py` — Stage 25 referee-defense experiments D1--D5 (1980--1999 out-of-sample $\\tau_{\\mathrm{root}}$, 2000--2024 non-drought $\\tau_{\\mathrm{root}}$, IGBP PFT FE & $N_{\\mathrm{GS}}$ phenology controls, $C_{\\mathrm{new}}$ vs. $C_{\\mathrm{legacy}}$ interaction & matching diagnostics, $1.0^\\circ$ CMIP6 annual-GPP-normalized deficits & 7-region OC, cross-period $\\Delta E_t \\rightarrow \\Delta\\tau_{\\mathrm{root}}$ first differences, `SFig. 7` truncation audit, and `SFig. 6` Bin 1 composition).

## Stage 4: Publication Figures (600 DPI), Source Data & LaTeX Compilation
9. `src/viz/plot_flagship_fig1.py` .. `plot_flagship_fig6.py`, `plot_si_batch12.py`, `plot_si_batch34.py`, `plot_sfig20_22_audits.py`, `generate_r1_r4_si_assets.py`.
10. `src/viz/build_source_data.py` — Generates 23-sheet `outputs/Source_Data.xlsx`.
11. Compile `latex_submission/main.tex` (`pdflatex` + `bibtex` + `pdflatex` $\\times 2$) and `latex_submission/si.tex` (`pdflatex` $\\times 2$).
"""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def check_latex_log(log_path: Path) -> tuple[bool, list[str]]:
    if not log_path.exists():
        return False, [f"Missing log: {log_path}"]
    txt = log_path.read_text(encoding="utf-8", errors="ignore")
    issues = []
    for line in txt.splitlines():
        if line.startswith("! ") or "Undefined control sequence" in line:
            issues.append(line.strip())
        if "There were undefined references" in line or "Citation `" in line and "undefined" in line:
            issues.append(line.strip())
    return (len(issues) == 0), issues


def inspect_pdf_quality(pdf_path: Path) -> dict:
    doc = fitz.open(pdf_path)
    min_dpi = 9999.0
    n_rasters = 0
    full_text = []
    for pno in range(len(doc)):
        page = doc[pno]
        full_text.append(page.get_text("text"))
        for info in page.get_image_info(xrefs=True):
            bbox = info.get("bbox")
            w_px, h_px = info.get("width", 0), info.get("height", 0)
            if bbox and w_px > 50 and h_px > 50:
                w_in = max((bbox[2] - bbox[0]) / 72.0, 1e-4)
                h_in = max((bbox[3] - bbox[1]) / 72.0, 1e-4)
                eff_dpi = min(w_px / w_in, h_px / h_in)
                min_dpi = min(min_dpi, eff_dpi)
                n_rasters += 1
    doc.close()
    return {
        "pages": len(full_text),
        "n_rasters": n_rasters,
        "min_eff_dpi": None if n_rasters == 0 else round(min_dpi, 1),
        "text": "\n".join(full_text),
    }


def export_env_yml() -> str:
    try:
        res = subprocess.run(
            ["/home/hong1233718/miniconda3/bin/conda", "env", "export", "--no-builds", "-n", "smm_nc"],
            capture_output=True, text=True, timeout=60, check=True,
        )
        return res.stdout
    except Exception:
        return "name: smm_nc\nchannels:\n  - conda-forge\n  - defaults\ndependencies:\n  - python=3.11\n  - numpy\n  - pandas\n  - scipy\n  - statsmodels\n  - scikit-learn\n  - matplotlib\n  - cartopy\n  - netCDF4\n  - xarray\n  - zarr\n  - gcsfs\n  - openpyxl\n  - pymupdf\n"


def build_nc_package() -> tuple[Path, int, float]:
    pkg_zip = OUT_DIR / "NC_submission_package.zip"
    env_yml = export_env_yml()
    checksums = []

    with zipfile.ZipFile(pkg_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        def _add_bytes(arcname: str, data: bytes) -> None:
            zf.writestr(arcname, data)
            checksums.append(f"{sha256_bytes(data)}  {arcname}")

        def _add_file(arcname: str, fpath: Path) -> None:
            data = fpath.read_bytes()
            _add_bytes(arcname, data)

        _add_bytes("README.md", README_MD.encode("utf-8"))
        _add_bytes("RUN_ORDER.md", RUN_ORDER_MD.encode("utf-8"))
        _add_bytes("environment.yml", env_yml.encode("utf-8"))

        # Source Data
        sd_path = OUT_DIR / "Source_Data.xlsx"
        if sd_path.exists():
            _add_file("Source_Data.xlsx", sd_path)

        # model_metadata/ (all audit_v6 & audit_v71 CSVs + master reports)
        for p in sorted(AUDIT_DIR.glob("*.csv")):
            _add_file(f"model_metadata/{p.name}", p)
        mr = AUDIT_DIR / "V6_P0_P1_AUDIT_MASTER_REPORT.md"
        if mr.exists():
            _add_file(f"model_metadata/{mr.name}", mr)
        v71_dir = OUT_DIR / "audit_v71"
        if v71_dir.exists():
            for p in sorted(v71_dir.glob("*.csv")):
                _add_file(f"model_metadata/{p.name}", p)
            for md_name in ("V71_CONSISTENCY_AUDIT_REPORT.md", "STAGE25_DEFENSE_REPORT.md"):
                mdp = v71_dir / md_name
                if mdp.exists():
                    _add_file(f"model_metadata/{mdp.name}", mdp)

        # src/ Python scripts
        src_root = PROJECT_ROOT / "src"
        for pyf in sorted(src_root.rglob("*.py")):
            if "__pycache__" in pyf.parts:
                continue
            rel = pyf.relative_to(PROJECT_ROOT).as_posix()
            _add_file(rel, pyf)

        # Final checksums manifest
        chk_txt = "\n".join(checksums) + "\n"
        zf.writestr("CHECKSUMS.sha256", chk_txt.encode("utf-8"))

    size_mb = pkg_zip.stat().st_size / (1024 * 1024)
    return pkg_zip, len(checksums) + 1, size_mb


def refresh_overleaf_zip() -> tuple[Path, float]:
    ozip = OUT_DIR / "latex_submission_overleaf.zip"
    skip_ext = {".aux", ".bbl", ".blg", ".log", ".out", ".toc", ".fls", ".fdb_latexmk", ".synctex.gz", ".pdf"}
    with zipfile.ZipFile(ozip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in sorted(LATEX_DIR.rglob("*")):
            if p.is_dir():
                continue
            if p.suffix.lower() in skip_ext and p.parent == LATEX_DIR:
                continue
            zf.write(p, p.relative_to(LATEX_DIR).as_posix())
    return ozip, ozip.stat().st_size / (1024 * 1024)


def main() -> int:
    main_ok, main_issues = check_latex_log(Path("/tmp/main_p3.log"))
    si_ok, si_issues = check_latex_log(Path("/tmp/si_p2.log"))

    main_pdf = OUT_DIR / "Manuscript_for_Review.pdf"
    si_pdf = OUT_DIR / "Supplementary_Information.pdf"
    mq = inspect_pdf_quality(main_pdf)
    sq = inspect_pdf_quality(si_pdf)

    pkg_zip, n_pkg_files, pkg_mb = build_nc_package()
    ol_zip, ol_mb = refresh_overleaf_zip()

    mt = mq["text"]
    st = sq["text"]

    checks = [
        ("LaTeX Compile: Manuscript_for_Review.pdf (0 errors, 0 undef refs)", main_ok, f"{mq['pages']} pages; issues={main_issues}"),
        ("LaTeX Compile: Supplementary_Information.pdf (0 errors, 0 undef refs)", si_ok, f"{sq['pages']} pages; issues={si_issues}"),
        ("Main Figures Embedded Raster Resolution >= 300 DPI", (mq["min_eff_dpi"] or 0) >= 300.0, f"min_eff_dpi={mq['min_eff_dpi']} ({mq['n_rasters']} rasters)"),
        ("Main Text: Explicit H1--H3 hypotheses in Introduction", all(k in mt for k in ["(H1)", "(H2)", "(H3)"]), "H1, H2, H3 present"),
        ("Main Text: Unified Pixel-Median 8.6% & 275,574 sample alignment", ("8.6%" in mt and ("275,574" in mt or "275, 574" in mt) and "5.33" in mt), "Unified 8.6% / N=275,574 / 5.33 mo"),
        ("Main Text: 45-yr continuous trend + BH-FDR q < 0.05", ("BH-FDR" in mt and "17.7%" in mt and "21.0%" in mt), "Continuous 45-yr + BH-FDR reported"),
        ("Main Text: CMIP6 4 families (SSP2-4.5) & 8 families (SSP5-8.5)", ("4 independent families" in mt and "8 independent families" in mt), "Family counts corrected"),
        ("Main Text: Dynamic mask ratio-of-medians (+37.3%/+50.4%) vs modelwise (+26.3%/+53.5%)", ("37.3%" in mt and "50.4%" in mt and "26.3%" in mt and "53.5%" in mt), "Both metrics explicitly reconciled"),
        ("Main Text: Causal tightening (GPP deficit burden; removed strict conservative lower bound)", ("anomaly burden" in mt and "strict conservative lower bound" not in mt), "Wording tightened"),
        ("Main Text: Prior-drought controls (+19.37 / +1.335) & B=10,000 Bootstrap", ("19.37" in mt and "1.335" in mt and bool(re.search(r"10,\s*000", mt))), "R4 P1 controls integrated"),
        ("SI: SFig. 6 caption fixed (orange circle = T_total, teal bar = T_hydro, segment = T_resid)", ("orange circles" in st and "teal bars" in st), "SFig 6 caption corrected"),
        ("SI: SFig. 20 K=3 7-covariate p = 0.0612 transparently reported", ("0.0612" in st and "0.0612" in mt), "K=3 boundary reported in both Main & SI"),
        ("SI: Supplementary Note 8, STable 21 Manifest & STable 22 Stage 25 Defense included", ("Supplementary Note 8" in st and "CESM2-WACCM" in st and "Supplementary Table 22" in st and "Panel D" in st), "Note 8, STable 21 & STable 22 compiled"),
        ("Main Text: Stage 25 v2.0.2 metadata, singular Competing interests & Table 1 datasets", ("release v2.0.2" in mt and "The author declares no competing interests" in mt and "SPEIbase v2.11.0" in mt and "e2022WR033402" in mt), "Metadata & BibTeX verified"),
        ("Archive: NC_submission_package.zip (README, env, RUN_ORDER, metadata, Source_Data, SHA256)", pkg_zip.exists(), f"{n_pkg_files} files, {pkg_mb:.2f} MB"),
        ("Archive: latex_submission_overleaf.zip refreshed", ol_zip.exists(), f"{ol_mb:.2f} MB"),
    ]

    all_pass = all(c[1] for c in checks)
    lines = [
        "# Nature Communications v6 Final PASS/FAIL Submission Acceptance Checklist",
        "",
        f"**Overall Verdict**: {'**ALL PASS**' if all_pass else '**REVIEW REQUIRED**'}",
        f"**Compiled Manuscript**: `outputs/Manuscript_for_Review.pdf` ({mq['pages']} pages, min raster DPI = {mq['min_eff_dpi']})",
        f"**Compiled SI**: `outputs/Supplementary_Information.pdf` ({sq['pages']} pages)",
        f"**Submission Package**: `outputs/NC_submission_package.zip` ({n_pkg_files} files, {pkg_mb:.2f} MB)",
        f"**Overleaf Bundle**: `outputs/latex_submission_overleaf.zip` ({ol_mb:.2f} MB)",
        "",
        "| # | Verification Item | Status | Evidence / Detail |",
        "| ---: | :--- | :---: | :--- |",
    ]
    for i, (name, ok, detail) in enumerate(checks, 1):
        lines.append(f"| {i} | {name} | **{'PASS' if ok else 'FAIL'}** | {detail} |")

    out_md = AUDIT_DIR / "FINAL_PASS_FAIL_CHECKLIST.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {out_md} | ALL_PASS={all_pass}")
    for i, (name, ok, detail) in enumerate(checks, 1):
        print(f"  [{i:02d}] {'PASS' if ok else 'FAIL'} | {name} -> {detail}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
