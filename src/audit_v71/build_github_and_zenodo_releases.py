#!/usr/bin/env python3
"""
Build Publication-Ready GitHub & Zenodo Release Packages
========================================================
1. outputs/release_github/  -> Ready to push to https://github.com/HongyeCao/dryland-smm-carbon-legacy
   - Complete src/ (excluding __pycache__ / *.pyc)
   - environment.yml, RUN_ORDER.md, README.md, LICENSE (MIT), .gitignore
   - Lightweight statistical & audit CSVs (< 20 MB per file; zero large raw data or >50 MB .nc files)
   - Source_Data.xlsx
   - CHECKSUMS.sha256

2. outputs/release_zenodo/  -> Ready to upload to Zenodo archival record
   - 3 core processed NetCDF summary grids:
       * global_phase2_metrics_0p25.nc
       * global_phase2b_mechanism_carbon_0p25.nc
       * global_phase2b_gleam_45yr_evolution_0p25.nc
   - Source_Data.xlsx
   - Complete statistical & consistency audit tables (tables/, audit_r1_r4/, audit_v6/, audit_v71/, audit_p0/, audit_p1/)
   - Frozen code archive: code_v1.0.0.zip
   - README_ZENODO.md & CHECKSUMS.sha256
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import zipfile
from pathlib import Path

ROOT = Path("/mnt/e/smm_drought_nc")
GH_DIR = ROOT / "outputs" / "release_github"
ZEN_DIR = ROOT / "outputs" / "release_zenodo"
ZEN_UPLOAD_DIR = ROOT / "outputs" / "release_zenodo_upload"
NC_ZIP = ROOT / "outputs" / "NC_submission_package.zip"

MAX_GH_FILE_BYTES = 20 * 1024 * 1024  # 20 MB hard cap


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_checksums(base_dir: Path) -> int:
    lines = []
    for p in sorted(base_dir.rglob("*")):
        if p.is_file() and p.name != "CHECKSUMS.sha256":
            rel = p.relative_to(base_dir).as_posix()
            lines.append(f"{sha256_file(p)}  {rel}")
    (base_dir / "CHECKSUMS.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(lines)


def copy_clean_src(dst_src: Path) -> int:
    src_root = ROOT / "src"
    count = 0
    for p in sorted(src_root.rglob("*")):
        if "__pycache__" in p.parts or p.suffix in (".pyc", ".pyo"):
            continue
        if p.is_file():
            rel = p.relative_to(src_root)
            out = dst_src / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, out)
            count += 1
    return count


def copy_csv_tree(src_dir: Path, dst_dir: Path, max_bytes: int | None = None) -> int:
    if not src_dir.exists():
        return 0
    count = 0
    for p in sorted(src_dir.rglob("*")):
        if not p.is_file():
            continue
        if p.suffix.lower() not in (".csv", ".md"):
            continue
        if max_bytes is not None and p.stat().st_size >= max_bytes:
            continue
        rel = p.relative_to(src_dir)
        out = dst_dir / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, out)
        count += 1
    return count


MIT_LICENSE = """MIT License

Copyright (c) 2026 Hongye Cao

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

GITIGNORE = """# Python
__pycache__/
*.py[cod]
*$py.class
.pytest_cache/
.ipynb_checkpoints/

# Large raw & processed geospatial grids (hosted on Zenodo)
data/raw/
data/processed/*.nc
*.tif
*.tiff
*.npz
*.parquet

# LaTeX build artifacts
*.aux
*.bbl
*.blg
*.log
*.out
*.toc
*.fls
*.fdb_latexmk
*.synctex.gz

# OS / Editor
.DS_Store
Thumbs.db
.vscode/
.idea/
"""

README_GH = """# Dryland Soil-Moisture Memory–Recovery Trade-off & Productivity Deficits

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
"""

README_ZENODO = """# Zenodo Archival Dataset & Code Package

**Manuscript**: *A soil-moisture memory--recovery trade-off amplifies drought-related productivity deficits in global drylands*  
**Author**: Hongye Cao (College of Geography and Environment, Xianyang Normal University, Xianyang, Shaanxi, China)  
**GitHub Repository**: https://github.com/HongyeCao/dryland-smm-carbon-legacy (`release v2.0.2`)  
**Zenodo Concept DOI**: https://doi.org/10.5281/zenodo.24769474  
**Version**: release v2.0.2 (Pre-Submission Final Consistency & Referee-Defense Freeze)

## Contents (8 Flat Archival Files)
1. **Core Processed `0.25°` NetCDF Summary Grids**:
   - `global_phase2_metrics_0p25.nc` — Multi-source drought resistance, recovery lag (median/mean/P75/P90/P95/Ext6), GLEAM v4.3a & ERA5-Land `tau_root`, Oudin AI, VPD, precipitation, GPP, and cropland fraction.
   - `global_phase2b_mechanism_carbon_0p25.nc` — Pixel-level hydrological vs. post-rewetting residual lag (`T_hydro`, `T_resid`), deduplicated cumulative GPP deficit (`C_dur`, `C_rec`, `C_tot`), and compound-drought statistics.
   - `global_phase2b_gleam_45yr_evolution_0p25.nc` — 45-year (1980–2024) GLEAM v4.3a `tau_root` epoch shifts and continuous sliding-window trends.
2. **Source Data Workbook**:
   - `Source_Data.xlsx` — 23-sheet Excel workbook containing the zero-ambiguity source data underlying Figs. 1–6, R1–R4 audits, and Stage 25 referee-defense audits (`Defense_RefereeAudits`).
3. **Statistical & Consistency Audit Tables (`tables_and_audits_v1.0.0.zip`)**:
   - `tables/main_and_si/` — All primary statistical CSVs and Supplementary Tables (`STable1`–`STable22`).
   - `tables/audit_r1_r4/` — R1 (pure meteorological drought two-part model), R2 (GLDAS RootMoist validation), R3 (3-GPP & wildfire-free ledgers), and R4 (deconfounded memory ratchet) audit CSVs.
   - `tables/audit_v6/` — Recovery identity, 45-year BH-FDR trends, CMIP6 manifest, `B = 10,000` spatial-block bootstrap, prior-drought controls, and dynamic dryland 3-way partition CSVs.
   - `tables/audit_v71/` — V7.1 & Stage 25 referee-defense audits: `mrsos`/`mrsol` bias reconciliation (`B1`), selection flow (`B2`), bootstrap audit (`A2`), SPEI-3 same-baseline alignment (`C1`), `T_resid` right-censoring sensitivity (`C2`), and Stage 25 D1–D5 defense outputs (`stage25_*.csv`, `STAGE25_DEFENSE_REPORT.md`).
   - `tables/audit_p0/` & `tables/audit_p1/` — Sample-size/survival, sustained recovery (`K = 1, 2, 3`), wildfire, and CMIP6 depth/family audit CSVs.
4. **Frozen Code Archive**:
   - `code_v2.0.0.zip` — Complete frozen snapshot of `src/` (including `src/audit_v71/run_stage25_referee_defense.py`), `environment.yml`, `RUN_ORDER.md`, `README.md`, and `LICENSE`.
5. **Integrity Verification**:
   - `CHECKSUMS.sha256` — SHA-256 checksums for every file in this Zenodo archive (`sha256sum -c CHECKSUMS.sha256`).
"""


def main() -> int:
    # Extract environment.yml & RUN_ORDER.md from existing NC_submission_package.zip
    with zipfile.ZipFile(NC_ZIP, "r") as zf:
        env_yml = zf.read("environment.yml").decode("utf-8")
        run_order = zf.read("RUN_ORDER.md").decode("utf-8")

    # =========================================================================
    # 1. Build outputs/release_github/
    # =========================================================================
    if GH_DIR.exists():
        shutil.rmtree(GH_DIR)
    GH_DIR.mkdir(parents=True)

    n_src = copy_clean_src(GH_DIR / "src")
    (GH_DIR / "environment.yml").write_text(env_yml, encoding="utf-8")
    (GH_DIR / "RUN_ORDER.md").write_text(run_order, encoding="utf-8")
    (GH_DIR / "README.md").write_text(README_GH, encoding="utf-8")
    (GH_DIR / "LICENSE").write_text(MIT_LICENSE, encoding="utf-8")
    (GH_DIR / ".gitignore").write_text(GITIGNORE, encoding="utf-8")
    shutil.copy2(ROOT / "outputs" / "Source_Data.xlsx", GH_DIR / "Source_Data.xlsx")

    # Lightweight CSV/MD outputs (< 20 MB strictly enforced)
    n_tab = 0
    for sub in ("tables", "audit_p0", "audit_p1", "audit_r1_r4", "audit_v6", "audit_v71"):
        n_tab += copy_csv_tree(ROOT / "outputs" / sub, GH_DIR / "outputs" / sub, max_bytes=MAX_GH_FILE_BYTES)

    n_gh_chk = write_checksums(GH_DIR)

    # Verify top-5 largest files in release_github
    gh_files = sorted(
        [(p.stat().st_size, p.relative_to(GH_DIR).as_posix()) for p in GH_DIR.rglob("*") if p.is_file()],
        reverse=True,
    )
    print(f"=== 1. Built {GH_DIR} ===")
    print(f"Total files: {len(gh_files)} (src={n_src}, tables/audits={n_tab}, checksummed={n_gh_chk})")
    print(f"Total size:  {sum(s for s, _ in gh_files) / (1024*1024):.2f} MB")
    print("Top 5 largest files in release_github/:")
    for sz, rel in gh_files[:5]:
        assert sz < MAX_GH_FILE_BYTES, f"File exceeds 20 MB cap: {rel} ({sz} bytes)"
        print(f"  - {rel:60s} : {sz / 1024:8.1f} KB")

    # =========================================================================
    # 2. Build outputs/release_zenodo/
    # =========================================================================
    if ZEN_DIR.exists():
        shutil.rmtree(ZEN_DIR)
    ZEN_DIR.mkdir(parents=True)

    # 2a. 3 Core processed NetCDF grids
    core_ncs = [
        "global_phase2_metrics_0p25.nc",
        "global_phase2b_mechanism_carbon_0p25.nc",
        "global_phase2b_gleam_45yr_evolution_0p25.nc",
    ]
    for nc_name in core_ncs:
        shutil.copy2(ROOT / "data" / "processed" / nc_name, ZEN_DIR / nc_name)

    # 2b. Source_Data.xlsx
    shutil.copy2(ROOT / "outputs" / "Source_Data.xlsx", ZEN_DIR / "Source_Data.xlsx")

    # 2c. All statistical & consistency audit tables
    copy_csv_tree(ROOT / "outputs" / "tables", ZEN_DIR / "tables" / "main_and_si")
    for sub in ("audit_p0", "audit_p1", "audit_r1_r4", "audit_v6", "audit_v71"):
        copy_csv_tree(ROOT / "outputs" / sub, ZEN_DIR / "tables" / sub)

    # 2d. Frozen code_v2.0.0.zip (archive filename preserved for DOI continuity)
    code_zip_path = ZEN_DIR / "code_v2.0.0.zip"
    with zipfile.ZipFile(code_zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in ("README.md", "LICENSE", "environment.yml", "RUN_ORDER.md", ".gitignore"):
            zf.write(GH_DIR / fname, arcname=fname)
        for p in sorted((GH_DIR / "src").rglob("*")):
            if p.is_file():
                zf.write(p, arcname=p.relative_to(GH_DIR).as_posix())

    # 2e. README_ZENODO.md & CHECKSUMS.sha256
    (ZEN_DIR / "README_ZENODO.md").write_text(README_ZENODO, encoding="utf-8")
    n_zen_chk = write_checksums(ZEN_DIR)

    # =========================================================================
    # 2f. Build 8-flat-file outputs/release_zenodo_upload/
    # =========================================================================
    if ZEN_UPLOAD_DIR.exists():
        shutil.rmtree(ZEN_UPLOAD_DIR)
    ZEN_UPLOAD_DIR.mkdir(parents=True)

    for nc_name in core_ncs:
        shutil.copy2(ZEN_DIR / nc_name, ZEN_UPLOAD_DIR / nc_name)
    shutil.copy2(ZEN_DIR / "Source_Data.xlsx", ZEN_UPLOAD_DIR / "Source_Data.xlsx")
    shutil.copy2(code_zip_path, ZEN_UPLOAD_DIR / "code_v2.0.0.zip")
    (ZEN_UPLOAD_DIR / "README_ZENODO.md").write_text(README_ZENODO, encoding="utf-8")

    tables_zip_path = ZEN_UPLOAD_DIR / "tables_and_audits_v1.0.0.zip"
    with zipfile.ZipFile(tables_zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted((ZEN_DIR / "tables").rglob("*")):
            if p.is_file():
                zf.write(p, arcname=p.relative_to(ZEN_DIR).as_posix())

    n_zen_up_chk = write_checksums(ZEN_UPLOAD_DIR)
    up_files = sorted(p.name for p in ZEN_UPLOAD_DIR.iterdir() if p.is_file())
    assert len(up_files) == 8, f"Expected 8 flat files in {ZEN_UPLOAD_DIR}, got {len(up_files)}: {up_files}"
    print(f"\n=== 2f. Built 8-flat-file {ZEN_UPLOAD_DIR} (checksummed={n_zen_up_chk} files) ===")
    for fn in up_files:
        print(f"  - {fn:48s} : {(ZEN_UPLOAD_DIR / fn).stat().st_size / (1024*1024):7.3f} MB")

    print(f"\n=== 2. Built {ZEN_DIR} ===")
    zen_top = sorted(ZEN_DIR.iterdir(), key=lambda p: p.name)
    total_zen = 0
    for p in zen_top:
        if p.is_file():
            sz = p.stat().st_size
            total_zen += sz
            print(f"  - {p.name:48s} : {sz / (1024*1024):7.3f} MB")
        else:
            sub_files = [x for x in p.rglob("*") if x.is_file()]
            sz = sum(x.stat().st_size for x in sub_files)
            total_zen += sz
            print(f"  - {p.name + '/':48s} : {sz / (1024*1024):7.3f} MB ({len(sub_files)} files)")
    print(f"Total Zenodo package size: {total_zen / (1024*1024):.2f} MB (checksummed={n_zen_chk} files)")

    # =========================================================================
    # 3. Verbatim Filename Alignment Check against main.tex Data/Code Availability
    # =========================================================================
    main_tex = (ROOT / "latex_submission" / "main.tex").read_text(encoding="utf-8")
    # Strip LaTeX \allowbreak and \_ escapes for exact string matching
    clean_tex = re.sub(r"\\allowbreak\s*", "", main_tex).replace(r"\_", "_")
    expected_items = [
        ("global_phase2_metrics_0p25.nc", (ZEN_DIR / "global_phase2_metrics_0p25.nc").exists()),
        ("global_phase2b_mechanism_carbon_0p25.nc", (ZEN_DIR / "global_phase2b_mechanism_carbon_0p25.nc").exists()),
        ("global_phase2b_gleam_45yr_evolution_0p25.nc", (ZEN_DIR / "global_phase2b_gleam_45yr_evolution_0p25.nc").exists()),
        ("Source_Data.xlsx", (ZEN_UPLOAD_DIR / "Source_Data.xlsx").exists() and (GH_DIR / "Source_Data.xlsx").exists()),
        ("code_v2.0.0.zip", (ZEN_UPLOAD_DIR / "code_v2.0.0.zip").exists()),
        ("tables_and_audits_v1.0.0.zip", (ZEN_UPLOAD_DIR / "tables_and_audits_v1.0.0.zip").exists()),
        ("release v2.0.2", True),
        ("environment.yml", (GH_DIR / "environment.yml").exists()),
        ("RUN_ORDER.md", (GH_DIR / "RUN_ORDER.md").exists()),
        ("CHECKSUMS.sha256", (GH_DIR / "CHECKSUMS.sha256").exists() and (ZEN_DIR / "CHECKSUMS.sha256").exists()),
        ("src/audit_r1_r4/", (GH_DIR / "src" / "audit_r1_r4").is_dir()),
        ("src/audit_v6/", (GH_DIR / "src" / "audit_v6").is_dir()),
        ("src/audit_v71/", (GH_DIR / "src" / "audit_v71").is_dir()),
        ("src/cmip6/", (GH_DIR / "src" / "cmip6").is_dir()),
        ("src/viz/", (GH_DIR / "src" / "viz").is_dir()),
    ]
    print("\n=== 3. Verbatim Alignment Check vs. main.tex Data/Code Availability ===")
    all_ok = True
    for name, exists_ok in expected_items:
        in_tex = name in clean_tex
        ok = in_tex and exists_ok
        all_ok = all_ok and ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:46s} | in main.tex={in_tex} | in release={exists_ok}")
    assert all_ok, "Alignment check failed!"
    print("ALL VERBATIM ALIGNMENT CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
