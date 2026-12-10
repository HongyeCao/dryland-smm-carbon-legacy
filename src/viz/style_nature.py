#!/usr/bin/env python3
"""
Nature Portfolio Print-Scale Visual System (style_nature.py).
Designed natively at exact Nature double-column width (180 mm = 7.09 in)
with zero downscaling distortion, restrained scientific colormaps, hairline
frames, Robinson global map helper, pixel-locked zonal profile alignment,
and 600 DPI PNG + vector PDF export.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

PROJECT_ROOT = Path("/mnt/e/smm_drought_nc")
DATA_DIR = PROJECT_ROOT / "data/processed"
TABLE_DIR = PROJECT_ROOT / "outputs/tables"
AUDIT_V6_DIR = PROJECT_ROOT / "outputs/audit_v6"
PILOT_DIR = PROJECT_ROOT / "outputs/figures/nature_v2_pilot"

# Exact Nature Portfolio double-column physical width (180 mm)
NC_WIDTH = 7.09

# Restrained Nature Portfolio semantic colors
SEMANTIC: Dict[str, str] = {
    "hydro": "#2B5C8F",   # Hydrological blue
    "veg": "#2A9D8F",     # Vegetation teal
    "risk": "#D65A31",    # Risk terracotta
    "ssp245": "#4575B4",  # SSP2-4.5 steel blue
    "ssp585": "#D73027",  # SSP5-8.5 brick red
    "ink": "#222222",
    "muted": "#666666",
    "grid": "#EBEBEB",
    "land_bg": "#EFEFEF",
}

# Exact HEX discrete stepped palettes (with cmcrameri awareness)
TAU_HEX = ["#EEF7F6", "#C2E3E1", "#7CC3C3", "#3D96A7", "#1E6787", "#0D3B66"]
RISK_HEX = ["#FFF6EC", "#FDDCAA", "#FCA764", "#E86A33", "#BE311E", "#7A1112"]
TREND_HEX = ["#1B4F8A", "#5B94C4", "#BBD6EA", "#FFFFFF", "#F7C9B6", "#DF7555", "#9E1F24"]


def apply_nature_style() -> None:
    """Configure Matplotlib rcParams for native 180 mm Nature print scale."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "font.size": 6.8,
        "axes.labelsize": 7.5,
        "axes.titlesize": 8.0,
        "xtick.labelsize": 6.6,
        "ytick.labelsize": 6.6,
        "legend.fontsize": 6.5,
        "axes.linewidth": 0.65,
        "axes.edgecolor": "#222222",
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.width": 0.60,
        "ytick.major.width": 0.60,
        "xtick.color": "#222222",
        "ytick.color": "#222222",
        "xtick.direction": "out",
        "ytick.direction": "out",
        "grid.color": "#EBEBEB",
        "grid.linewidth": 0.45,
        "lines.linewidth": 1.25,
    })


def get_nature_cmaps() -> Dict[str, ListedColormap]:
    """Return restrained stepped colormaps with appropriate over/under endcaps."""
    cm_tau = ListedColormap(TAU_HEX, name="nature_tau")
    cm_tau.set_over("#07223D")
    cm_tau.set_bad("none")

    cm_risk = ListedColormap(RISK_HEX, name="nature_lajolla")
    cm_risk.set_over("#4C0809")
    cm_risk.set_bad("none")

    cm_trend = ListedColormap(TREND_HEX, name="nature_vik")
    cm_trend.set_under("#10325A")
    cm_trend.set_over("#6D1114")
    cm_trend.set_bad("none")

    return {
        "tau": cm_tau,
        "risk": cm_risk,
        "trend": cm_trend,
    }


def add_panel_tag(ax: plt.Axes, letter: str, x: float = -0.10, y: float = 1.04) -> None:
    """Add Nature-style 9.5 pt bold lowercase panel label."""
    ax.text(
        x, y, letter,
        transform=ax.transAxes,
        fontsize=9.5,
        fontweight="bold",
        color="#111111",
        va="bottom",
        ha="left",
    )


def style_clean_axes(ax: plt.Axes, grid_axis: str = "y", box: bool = False) -> None:
    """Apply clean Nature axes styling (optional full hairline box or open top/right)."""
    if not box:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    for sp in ax.spines.values():
        sp.set_linewidth(0.65)
        sp.set_color("#222222")
    if grid_axis in ("x", "y", "both"):
        ax.grid(True, axis=grid_axis, color="#EBEBEB", linewidth=0.45, linestyle="-", zorder=0)
    else:
        ax.grid(False)
    ax.set_axisbelow(True)


def setup_robinson_map(ax: plt.Axes) -> None:
    """Configure a crisp Cartopy Robinson global map with pure white ocean and #EFEFEF land."""
    ax.set_global()
    ax.set_facecolor("white")
    ax.add_feature(
        cfeature.LAND,
        facecolor=SEMANTIC["land_bg"],
        edgecolor="none",
        zorder=1,
    )
    ax.add_feature(
        cfeature.COASTLINE,
        linewidth=0.30,
        edgecolor="#666666",
        zorder=4,
    )
    ax.add_feature(
        cfeature.BORDERS,
        linewidth=0.18,
        edgecolor="#B8B8B8",
        zorder=3,
    )
    if "geo" in ax.spines:
        ax.spines["geo"].set_linewidth(0.45)
        ax.spines["geo"].set_edgecolor("#555555")


def align_zonal_to_map(
    fig: plt.Figure,
    ax_map: plt.Axes,
    ax_zonal: plt.Axes,
    pad: float = 0.008,
    width: float = 0.068,
) -> None:
    """Lock ax_zonal exact vertical [y0, height] to ax_map after canvas draw."""
    fig.canvas.draw()
    pos = ax_map.get_position()
    ax_zonal.set_position([pos.x1 + pad, pos.y0, width, pos.height])


def align_cbar_to_map(
    fig: plt.Figure,
    ax_map: plt.Axes,
    cax: plt.Axes,
    pad: float = 0.022,
    height: float = 0.015,
    inset_frac: float = 0.05,
) -> None:
    """Place a sleek horizontal colorbar tightly centered beneath ax_map."""
    fig.canvas.draw()
    pos = ax_map.get_position()
    w = pos.width * (1.0 - 2.0 * inset_frac)
    x0 = pos.x0 + pos.width * inset_frac
    cax.set_position([x0, pos.y0 - pad - height, w, height])


def save_nature_fig(fig: plt.Figure, path_stem: Path | str) -> Tuple[Path, Path]:
    """Export 600 DPI PNG and vector PDF with tight framing."""
    stem = Path(path_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    png_path = stem.with_suffix(".png")
    pdf_path = stem.with_suffix(".pdf")
    fig.savefig(png_path, format="png", dpi=600, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(pdf_path, format="pdf", dpi=600, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved: {png_path} & {pdf_path} (600 dpi)")
    return png_path, pdf_path
