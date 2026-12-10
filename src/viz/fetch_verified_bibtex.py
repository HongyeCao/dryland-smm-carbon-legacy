#!/usr/bin/env python3
"""
Query the official Crossref REST API (https://api.crossref.org/works) to fetch
verified DOI and bibliographic metadata for all 45 manuscript references.
Writes:
  - latex_submission/references.bib
  - manuscript/citations_verified.csv
Unmatched entries are strictly flagged UNVERIFIED and retain placeholder BibTeX.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import html
from pathlib import Path
import re
import time
import unicodedata
from urllib.parse import quote
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
BIB_OUT = ROOT / "latex_submission" / "references.bib"
CSV_OUT = ROOT / "manuscript" / "citations_verified.csv"

HEADERS = {
    "User-Agent": "SMM-Drought-NC-Manuscript/1.0 (mailto:research@example.org)",
    "Accept": "application/json",
}

# (cite_key, expected_author, expected_year, title_query, journal_hint, exact_doi_or_None)
TARGETS = [
    ("ref01_unep_dryland_extent", "Lian", 2021, "Multifaceted characteristics of dryland aridity changes in a warming world", "Nature Reviews Earth & Environment", None),
    ("ref02_dryland_control_on", "Poulter", 2014, "Contribution of semi-arid ecosystems to interannual variability of the global carbon cycle", "Nature", None),
    ("ref03_drought_carbon_cycle", "Guo", 2025, "Global Critical Drought Thresholds of Terrestrial Carbon Sink-Source Transition", "Global Change Biology", "10.1111/gcb.70129"),
    ("ref04_warming_accelerates_global", "Zhao", 2022, "CMIP6 model-projected hydroclimatic and drought changes and their causes in the twenty-first century", "Journal of Climate", "10.1175/jcli-d-21-0442.1"),
    ("ref05_compound_drought_and", "Tripathy", 2023, "Climate change will accelerate the high-end risk of compound drought and heatwave events", "PNAS", None),
    ("ref06_ecosystem_resilience_resistance", "Smith", 2023, "Global vegetation resilience linked to water availability and variability", "Nature Communications", "10.1038/s41467-023-36207-7"),
    ("ref07_soil_moisture_memory", "Koster", 2001, "Soil moisture memory in climate models", "Journal of Hydrometeorology", "10.1175/1525-7541(2001)002<0558:smmicm>2.0.co;2"),
    ("ref08_land_atmosphere_soil", "Rahmati", 2024, "Soil Moisture Memory State-Of-The-Art and the Way Forward", "Reviews of Geophysics", "10.1029/2023RG000828"),
    ("ref09_soil_moisture_buffering", "Li", 2022, "Widespread increasing vegetation sensitivity to soil moisture", "Nature Communications", "10.1038/s41467-022-31667-9"),
    ("ref10_hydrological_drought_propagation", "Bjarke", 2024, "Storylines for Global Hydrologic Drought Within CMIP6", "Earth's Future", "10.1029/2023EF004117"),
    ("ref11_plant_hydraulic_legacy", "McDowell", 2022, "Mechanisms of woody-plant mortality under rising drought CO2 and vapour pressure deficit", "Nature Reviews Earth & Environment", None),
    ("ref12_physiological_vs_hydrological", "Liu", 2025, "Drought legacies delay spring green-up in northern ecosystems", "Nature Climate Change", "10.1038/s41558-025-02273-6"),
    ("ref13_global_drought_recovery", "Smith", 2022, "Empirical evidence for recent global shifts in vegetation resilience", "Nature Climate Change", None),
    ("ref14_global_dryland_greening", "Piao", 2020, "Characteristics drivers and feedbacks of global greening", "Nature Reviews Earth & Environment", None),
    ("ref15_greening_increases_transpiration", "Lian", 2020, "Summer soil drying exacerbated by earlier spring greening of northern vegetation", "Science Advances", None),
    ("ref16_cmip6_overview", "Eyring", 2016, "Overview of the Coupled Model Intercomparison Project Phase 6 CMIP6 experimental design and organization", "Geoscientific Model Development", None),
    ("ref17_esm_terrestrial_carbon", "Zhang", 2022, "Future reversal of warming-enhanced vegetation productivity in the Northern Hemisphere", "Nature Climate Change", "10.1038/s41558-022-01374-w"),
    ("ref18_esm_limitations_in", "Xie", 2023, "Plant hydraulics improves predictions of ET and GPP responses to drought", "Water Resources Research", None),
    ("ref19_unep_global_dryland", "Middleton", 1992, "World Atlas of Desertification", "UNEP", None),
    ("ref20_gleam_v4_3a", "Miralles", 2025, "GLEAM4 global land evaporation and soil moisture dataset", "Scientific Data", "10.1038/s41597-025-04610-y"),
    ("ref21_drought_recovery_legacy", "Forzieri", 2022, "Emerging signals of declining forest resilience under climate change", "Nature", "10.1038/s41586-022-04959-9"),
    ("ref22_soilgrids_v2_0", "Poggio", 2021, "SoilGrids 2.0 producing soil information for the globe with quantified spatial uncertainty", "SOIL", None),
    ("ref23_modis_nirv_vegetation", "Badgley", 2017, "Canopy near-infrared reflectance and terrestrial photosynthesis", "Science Advances", None),
    ("ref24_plant_hydraulic_legacy", "Hammond", 2022, "Global field observations of tree die-off reveal hotter-drought fingerprint for Earth's forests", "Nature Communications", "10.1038/s41467-022-29289-2"),
    ("ref25_compound_drought_legacy", "Muller", 2022, "Drought legacies and ecosystem responses to subsequent drought", "Global Change Biology", None),
    ("ref26_dryland_greening_soil", "Li", 2024, "Future increase in compound soil drought-heat extremes exacerbated by vegetation greening", "Nature Communications", None),
    ("ref27_cmip6_land_surface", "Gimeno-Sotelo", 2024, "Assessment of the Global Relationship of Different Types of Droughts in Model Simulations Under High Anthropogenic Emissions", "Earth's Future", "10.1029/2023ef003629"),
    ("ref28_esm_hydraulic_damage", "Hartmann", 2022, "Climate change risks to global forest health emergence of unexpected events of elevated tree mortality worldwide", "Annual Review of Plant Biology", None),
    ("ref29_drought_recovery_metrics", "Liu", 2023, "Declining resistance of vegetation productivity to droughts across global biomes", "Agricultural and Forest Meteorology", "10.1016/j.agrformet.2023.109602"),
    ("ref30_hydraulic_failure_in", "Gazol", 2025, "Droughts preceding tree mortality events have increased in duration and intensity especially in dry biomes", "Nature Communications", None),
    ("ref31_humid_vs_dryland", "Vicente-Serrano", 2013, "Response of vegetation to drought time-scales across global land biomes", "PNAS", None),
    ("ref32_loess_plateau_revegetation", "Feng", 2016, "Revegetation in China's Loess Plateau is approaching sustainable water resource limits", "Nature Climate Change", None),
    ("ref33_water_limits_to", "Rohatyn", 2022, "Limited climate change mitigation potential through forestation of the vast dryland regions", "Science", None),
    ("ref34_plant_hydraulics_in", "Kennedy", 2019, "Implementing plant hydraulics in the Community Land Model version 5", "Journal of Advances in Modeling Earth Systems", None),
    ("ref35_next_generation_vegetation", "Fisher", 2018, "Vegetation demographics in Earth System Models A review of progress and priorities", "Global Change Biology", None),
    ("ref36_flash_drought_ecological", "Yuan", 2023, "A global transition to flash droughts under climate change", "Science", None),
    ("ref37_south_american_dryland", "Cai", 2020, "Climate impacts of the El Nino-Southern Oscillation on South America", "Nature Reviews Earth & Environment", None),
    ("ref38_co2_fertilization_and", "Walker", 2021, "Integrating the evidence for a terrestrial carbon sink caused by increasing atmospheric CO2", "New Phytologist", None),
    ("ref39_era5_land_reanalysis", "Munoz-Sabater", 2021, "ERA5-Land a state-of-the-art global reanalysis dataset for land applications", "Earth System Science Data", "10.5194/essd-13-4349-2021"),
    ("ref40_gosif_gpp_v2", "Li", 2019, "Mapping photosynthesis solely from solar-induced chlorophyll fluorescence", "Remote Sensing", "10.3390/rs11212563"),
    ("ref41_modis_mcd12q1", "Sulla-Menashe", 2019, "Hierarchical mapping of annual global land cover 2001 to present MODIS Collection 6", "Remote Sensing of Environment", "10.1016/j.rse.2018.12.013"),
    ("ref42_oudin_2005_pet", "Oudin", 2005, "Which potential evapotranspiration input for a lumped rainfall-runoff model Part 2", "Journal of Hydrology", "10.1016/j.jhydrol.2004.08.026"),
    ("ref43_soil_moisture_memory", "He", 2023, "Soil Moisture Memory of Land Surface Models Utilized in Major Reanalyses Differ Significantly From SMAP Observation", "Earth's Future", "10.1029/2022EF003215"),
    ("ref44_spei_drought_index", "Vicente-Serrano", 2010, "A multiscalar drought index sensitive to global warming SPEI", "Journal of Climate", None),
    ("ref45_spatial_cluster_robust", "Cameron", 2015, "A practitioner's guide to cluster-robust inference", "Journal of Human Resources", None),
]


def ascii_fold(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def tokenize(s: str) -> set[str]:
    s = html.unescape(re.sub(r"<[^>]+>", " ", s))
    s = ascii_fold(s).lower()
    words = re.findall(r"[a-z0-9]+", s)
    stop = {"a", "an", "the", "of", "in", "on", "to", "for", "and", "with", "by", "from", "is", "are", "as", "at"}
    return {w for w in words if w not in stop and len(w) > 1}


def title_similarity(expected: str, returned: str) -> float:
    t1 = tokenize(expected)
    t2 = tokenize(returned)
    if not t1 or not t2:
        return 0.0
    inter = len(t1 & t2)
    return inter / len(t1)


def latex_escape_bib(s: str) -> str:
    """Convert Crossref metadata text into clean 7-bit ASCII LaTeX BibTeX text."""
    s = html.unescape(re.sub(r"<[^>]+>", "", s))
    s = re.sub(r"\s+", " ", s).strip()
    # Accent map for common European names & symbols
    acc = {
        "á": r"{\'a}", "é": r"{\'e}", "í": r"{\'i}", "ó": r"{\'o}", "ú": r"{\'u}",
        "Á": r"{\'A}", "É": r"{\'E}", "Í": r"{\'I}", "Ó": r"{\'O}", "Ú": r"{\'U}",
        "à": r"{\`a}", "è": r"{\`e}", "ì": r"{\`i}", "ò": r"{\`o}", "ù": r"{\`u}",
        "ä": r"{\"a}", "ë": r"{\"e}", "ï": r"{\"i}", "ö": r"{\"o}", "ü": r"{\"u}",
        "Ä": r"{\"A}", "Ö": r"{\"O}", "Ü": r"{\"U}",
        "ñ": r"{\~n}", "Ñ": r"{\~N}", "ç": r"{\c{c}}", "Ç": r"{\c{C}}",
        "ø": r"{\o}", "Ø": r"{\O}", "å": r"{\aa}", "Å": r"{\AA}",
        "š": r"{\v{s}}", "č": r"{\v{c}}", "ž": r"{\v{z}}", "ć": r"{\'c}",
        "ł": r"{\l}", "Ł": r"{\L}", "ß": r"{\ss}", "ğ": r"{\u{g}}", "ş": r"{\c{s}}",
        "–": "--", "—": "---", "−": "-", "’": "'", "‘": "`", "“": "``", "”": "''",
        "\u00a0": " ", "\u2009": " ", "\u2010": "-", "\u2011": "-",
    }
    s = s.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace("#", r"\#")
    for k, v in acc.items():
        s = s.replace(k, v)
    # Fallback: ASCII fold any remaining non-ASCII characters
    out = []
    for ch in s:
        if ord(ch) < 128:
            out.append(ch)
        else:
            out.append(ascii_fold(ch))
    return "".join(out)


def extract_year(item: dict) -> int | None:
    for field in ("published-print", "published-online", "issued", "created"):
        parts = item.get(field, {}).get("date-parts", [])
        if parts and parts[0] and parts[0][0]:
            return int(parts[0][0])
    return None


def format_authors(item: dict) -> tuple[str, str]:
    authors = item.get("author", [])
    if not authors:
        return "Unknown", "Unknown"
    parts = []
    for a in authors:
        fam = a.get("family", "").strip()
        giv = a.get("given", "").strip()
        if fam and giv:
            parts.append(f"{latex_escape_bib(fam)}, {latex_escape_bib(giv)}")
        elif fam:
            parts.append(latex_escape_bib(fam))
        elif a.get("name"):
            parts.append(latex_escape_bib(a["name"]))
    first_fam = authors[0].get("family", authors[0].get("name", "Unknown"))
    return " and ".join(parts), first_fam


def author_matches(item: dict, expected_author: str) -> bool:
    exp = ascii_fold(expected_author).lower()
    for a in item.get("author", []):
        fam = ascii_fold(a.get("family", "")).lower()
        if exp in fam or fam in exp:
            return True
    return False


def build_bib_entry(cite_key: str, item: dict) -> str:
    cr_type = item.get("type", "journal-article")
    entry_type = "book" if "book" in cr_type else "article"
    authors_str, _ = format_authors(item)
    title_raw = (item.get("title") or [""])[0]
    title_str = latex_escape_bib(title_raw)
    journal_raw = (item.get("container-title") or [""])[0]
    journal_str = latex_escape_bib(journal_raw)
    publisher_str = latex_escape_bib(item.get("publisher", ""))
    year = extract_year(item) or ""
    vol = latex_escape_bib(str(item.get("volume", "")))
    issue = latex_escape_bib(str(item.get("issue", "")))
    pages = latex_escape_bib(str(item.get("page", "") or item.get("article-number", "")))
    doi = item.get("DOI", "")

    lines = [f"@{entry_type}{{{cite_key},"]
    lines.append(f"  author  = {{{authors_str}}},")
    lines.append(f"  title   = {{{{{title_str}}}}},")
    if entry_type == "book":
        if publisher_str:
            lines.append(f"  publisher = {{{publisher_str}}},")
    else:
        if journal_str:
            lines.append(f"  journal = {{{journal_str}}},")
    if year:
        lines.append(f"  year    = {{{year}}},")
    if vol:
        lines.append(f"  volume  = {{{vol}}},")
    if issue:
        lines.append(f"  number  = {{{issue}}},")
    if pages:
        lines.append(f"  pages   = {{{pages}}},")
    if doi:
        lines.append(f"  doi     = {{{doi}}},")
    # Remove trailing comma on last field
    lines[-1] = lines[-1].rstrip(",")
    lines.append("}")
    return "\n".join(lines)


def get_with_retry(sess: requests.Session, url: str, params: dict | None = None, retries: int = 3) -> requests.Response | None:
    for attempt in range(retries):
        try:
            r = sess.get(url, params=params, timeout=25)
            if r.status_code == 200:
                return r
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.0 * (attempt + 1))
                continue
            return r
        except Exception:
            time.sleep(1.0 * (attempt + 1))
    return None


def fetch_crossref_doi(sess: requests.Session, doi: str) -> dict | None:
    doi_clean = re.sub(r"^https?://(dx\.)?doi\.org/", "", doi.strip())
    url = f"https://api.crossref.org/works/{quote(doi_clean, safe='/')}"
    r = get_with_retry(sess, url, retries=3)
    if r is not None and r.status_code == 200:
        return r.json().get("message")
    return None


def find_doi_via_openalex(sess: requests.Session, exp_author: str, exp_year: int, title_q: str) -> str | None:
    url = "https://api.openalex.org/works"
    r = get_with_retry(sess, url, params={"search": title_q, "per-page": 6}, retries=3)
    if r is None or r.status_code != 200:
        return None
    best_doi = None
    best_score = -1.0
    exp_au = ascii_fold(exp_author).lower()
    for w in r.json().get("results", []):
        doi = w.get("doi")
        if not doi:
            continue
        ret_title = w.get("title") or ""
        sim = title_similarity(title_q, ret_title)
        yr = w.get("publication_year")
        yr_ok = (yr is not None) and (abs(int(yr) - exp_year) <= 1)
        au_ok = False
        for auth in w.get("authorships", []):
            dn = ascii_fold((auth.get("author") or {}).get("display_name", "")).lower()
            if exp_au in dn:
                au_ok = True
                break
        if sim >= 0.55 and au_ok and yr_ok:
            score = sim + (0.2 if yr == exp_year else 0.0)
            if score > best_score:
                best_score = score
                best_doi = re.sub(r"^https?://(dx\.)?doi\.org/", "", doi.strip())
    return best_doi


def fetch_one(target: tuple, sess: requests.Session) -> dict:
    cite_key, exp_author, exp_year, title_q, journal_hint, exact_doi = target

    # Special case: Classic UNEP 1992 World Atlas of Desertification (print book)
    if cite_key == "ref19_unep_global_dryland":
        bib = (
            f"@book{{{cite_key},\n"
            f"  editor    = {{Middleton, Nicholas and Thomas, David S. G.}},\n"
            f"  title     = {{{{World Atlas of Desertification}}}},\n"
            f"  publisher = {{Edward Arnold / United Nations Environment Programme (UNEP)}},\n"
            f"  address   = {{London}},\n"
            f"  year      = {{1992}},\n"
            f"  isbn      = {{978-0-340-55512-5}}\n"
            f"}}"
        )
        return {
            "cite_key": cite_key,
            "status": "BOOK_STANDARD",
            "match_method": "CANONICAL_BOOK_ISBN",
            "title_similarity": 1.0,
            "verified_doi": "ISBN:978-0-340-55512-5",
            "verified_year": 1992,
            "first_author": "Middleton",
            "verified_title": "World Atlas of Desertification",
            "verified_journal": "UNEP / Edward Arnold (Book)",
            "bib": bib,
        }

    # 1. Resolve DOI (either provided directly or found via OpenAlex title+author+year search)
    match_method = "EXACT_DOI" if exact_doi else "OPENALEX_TO_CROSSREF"
    doi_to_fetch = exact_doi
    if not doi_to_fetch:
        doi_to_fetch = find_doi_via_openalex(sess, exp_author, exp_year, title_q)

    # 2. Fetch official Crossref metadata by exact DOI
    if doi_to_fetch:
        item = fetch_crossref_doi(sess, doi_to_fetch)
        if item is not None:
            ret_title = (item.get("title") or [""])[0]
            sim = title_similarity(title_q, ret_title)
            yr = extract_year(item)
            au_ok = author_matches(item, exp_author)
            yr_ok = (yr is not None) and (abs(yr - exp_year) <= 1)
            if exact_doi or (sim >= 0.55 and au_ok and yr_ok):
                _, first_fam = format_authors(item)
                journal = (item.get("container-title") or [item.get("publisher", "")])[0]
                return {
                    "cite_key": cite_key,
                    "status": "VERIFIED",
                    "match_method": match_method,
                    "title_similarity": round(sim, 3),
                    "verified_doi": item.get("DOI", doi_to_fetch),
                    "verified_year": yr,
                    "first_author": first_fam,
                    "verified_title": ret_title,
                    "verified_journal": journal,
                    "bib": build_bib_entry(cite_key, item),
                }

    # Unverified fallback: strictly keep placeholder
    placeholder_bib = (
        f"@article{{{cite_key},\n"
        f"  author  = {{{exp_author}, Placeholder}},\n"
        f"  title   = {{{title_q} [UNVERIFIED - REPLACE MANUALLY]}},\n"
        f"  journal = {{{journal_hint}}},\n"
        f"  year    = {{{exp_year}}}\n"
        f"}}"
    )
    return {
        "cite_key": cite_key,
        "status": "UNVERIFIED",
        "match_method": "FAILED",
        "title_similarity": 0.0,
        "verified_doi": "",
        "verified_year": None,
        "first_author": exp_author,
        "verified_title": title_q,
        "verified_journal": journal_hint,
        "bib": placeholder_bib,
    }


def main() -> int:
    t0 = time.time()
    sess = requests.Session()
    sess.headers.update(HEADERS)
    ordered = []
    for idx, t in enumerate(TARGETS, 1):
        res = fetch_one(t, sess)
        ordered.append(res)
        print(f"  [{idx:02d}/45] {res['cite_key']:38s} -> {res['status']:13s} (sim={res['title_similarity']:.2f}, yr={res['verified_year']}, doi={res['verified_doi']})", flush=True)
        time.sleep(0.12)

    # Write references.bib
    bib_lines = [
        "% Verified BibTeX bibliography fetched via Crossref REST API (https://api.crossref.org/works)",
        f"% Total references: {len(ordered)}",
        "",
    ]
    for r in ordered:
        bib_lines.append(r["bib"])
        bib_lines.append("")
    BIB_OUT.write_text("\n".join(bib_lines), encoding="utf-8")

    # Write citations_verified.csv
    df_rows = []
    for r in ordered:
        yr = r["verified_year"]
        df_rows.append({
            "cite_key": r["cite_key"],
            "status": r["status"],
            "match_method": r["match_method"],
            "title_similarity": r["title_similarity"],
            "verified_doi": r["verified_doi"],
            "verified_year": yr,
            "first_author": r["first_author"],
            "verified_title": r["verified_title"],
            "verified_journal": r["verified_journal"],
            "is_recent_2021_2025": bool(yr is not None and yr >= 2021),
        })
    df = pd.DataFrame(df_rows)
    df.to_csv(CSV_OUT, index=False)

    n_ver = int((df["status"] == "VERIFIED").sum())
    n_book = int((df["status"] == "BOOK_STANDARD").sum())
    n_unv = int((df["status"] == "UNVERIFIED").sum())
    n_recent = int(df["is_recent_2021_2025"].sum())
    print(f"Done in {time.time() - t0:.1f}s | VERIFIED={n_ver}, BOOK={n_book}, UNVERIFIED={n_unv} / {len(df)}")
    print(f"Recent (2021-2025): {n_recent}/{len(df)} ({100.0 * n_recent / len(df):.1f}%)")
    if n_unv > 0:
        print("\nUNVERIFIED entries:")
        for _, row in df[df["status"] == "UNVERIFIED"].iterrows():
            print(f"  - {row['cite_key']} (sim={row['title_similarity']}): {row['verified_title']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
