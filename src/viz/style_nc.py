#!/usr/bin/env python3
"""
Unified Nature Communications Art-Director Publication Figure Style Module.

Aesthetic Specifications:
  - Double-column width: 180 mm (7.0866 in).
  - Typography: Arial / Helvetica / Liberation Sans / Nimbus Sans (pdf.fonttype=42).
  - Frameless aesthetics: legend.frameon=False, zero boxed callouts, ultra-light grid (alpha=0.25, lw=0.4).
  - Crisp thin spines (0.7 pt), short outward ticks (length=3), white-edged markers (mew=0.6).
  - Robinson maps (60S-75N) with medium-light grey non-dryland land (#D6D6D6) and dark-grey
    top-layer coastlines (#4A4A4A, lw=0.35, zorder=10) + pixel-aligned right-side Zonal profile.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
MANUSCRIPT_FIG_DIR = PROJECT_ROOT / "outputs" / "figures" / "manuscript"

MM_TO_IN = 1.0 / 25.4
NC_DOUBLE_COL_MM = 180.0
NC_DOUBLE_COL_IN = NC_DOUBLE_COL_MM * MM_TO_IN

PALETTE = {
    "slate_blue": "#355C7D",
    "teal": "#4A7C89",
    "light_blue": "#85A9BD",
    "terracotta": "#B84A39",
    "burgundy": "#7A231B",
    "muted_rose": "#C98578",
    "sage": "#6B8E78",
    "light_sage": "#9BB8A5",
    "ochre": "#C89D54",
    "sand": "#DFBE86",
    "charcoal": "#22252A",
    "mid_gray": "#686E76",
    "light_gray": "#D6D6D6",
    "land_bg": "#D6D6D6",
    "ocean_bg": "#F9FAFB",
}


def figsize_mm(height_mm: float, width_mm: float = NC_DOUBLE_COL_MM) -> Tuple[float, float]:
    return (width_mm * MM_TO_IN, height_mm * MM_TO_IN)


def apply_nc_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "Nimbus Sans", "DejaVu Sans"],
            "font.size": 7.4,
            "axes.titlesize": 8.0,
            "axes.labelsize": 7.5,
            "xtick.labelsize": 6.7,
            "ytick.labelsize": 6.7,
            "legend.fontsize": 6.5,
            "legend.frameon": False,
            "axes.edgecolor": "#3A3E44",
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.color": "#22252A",
            "ytick.color": "#22252A",
            "text.color": "#22252A",
            "axes.labelcolor": "#22252A",
            "lines.markeredgecolor": "white",
            "lines.markeredgewidth": 0.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "axes.unicode_minus": False,
        }
    )


def get_cmaps() -> dict:
    return {
        "seq_tau": LinearSegmentedColormap.from_list(
            "nc_seq_tau",
            ["#F0ECE4", "#D2C9B2", "#8FAEA2", "#517E8B", "#2C4D63"],
        ),
        "seq_lag": LinearSegmentedColormap.from_list(
            "nc_seq_lag",
            ["#F7F0E2", "#E4C18D", "#CE8461", "#B24B3B", "#6E1F18"],
        ),
        "seq_agree": LinearSegmentedColormap.from_list(
            "nc_seq_agree",
            ["#ECE9E3", "#C5D4D0", "#82A4A6", "#487482", "#224357"],
        ),
        "div_shift": LinearSegmentedColormap.from_list(
            "nc_div_shift",
            ["#2C5573", "#7EA3B8", "#F4F1EC", "#D58972", "#9F3A2C"],
        ),
    }


def add_panel_label(ax: plt.Axes, label: str, x: float = -0.10, y: float = 1.05) -> None:
    ax.text(
        x, y, label,
        transform=ax.transAxes,
        fontsize=9.8,
        fontweight="bold",
        va="bottom",
        ha="left",
        color="#141619",
    )


def style_axes(ax: plt.Axes, grid_axis: str = "both") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.7)
    ax.spines["bottom"].set_linewidth(0.7)
    ax.tick_params(direction="out", length=3.0, width=0.65)
    if grid_axis in ("both", "x", "y"):
        ax.grid(True, axis=grid_axis, linestyle="-", linewidth=0.4, color="#9EA3AA", alpha=0.25)
        ax.set_axisbelow(True)


def setup_robinson_map(ax: plt.Axes, clip_antarctica: bool = True) -> None:
    if clip_antarctica:
        ax.set_extent([-180.0, 180.0, -60.0, 75.0], crs=ccrs.PlateCarree())
    else:
        ax.set_global()
    ax.set_facecolor(PALETTE["ocean_bg"])
    ax.add_feature(cfeature.LAND, facecolor=PALETTE["land_bg"], edgecolor="none", zorder=1)
    ax.add_feature(cfeature.BORDERS, linewidth=0.22, edgecolor="#7E8288", alpha=0.55, zorder=9)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.35, edgecolor="#4A4A4A", zorder=10)
    if "geo" in ax.spines:
        ax.spines["geo"].set_linewidth(0.55)
        ax.spines["geo"].set_edgecolor("#6E7278")


def plot_zonal_profile(
    ax_z: plt.Axes,
    lats: np.ndarray,
    data_2d: np.ndarray,
    color: str,
    xlabel: str,
    xlim: Optional[Tuple[float, float]] = None,
    vline: Optional[float] = None,
    bin_deg: float = 2.0,
) -> None:
    edges = np.arange(-60.0, 75.0 + bin_deg, bin_deg)
    centers, means, stds = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (lats >= lo) & (lats < hi)
        if not np.any(m):
            continue
        vals = data_2d[m, :]
        vals = vals[np.isfinite(vals)]
        centers.append(0.5 * (lo + hi))
        if vals.size >= 5:
            means.append(float(np.mean(vals)))
            stds.append(float(np.std(vals)))
        else:
            means.append(np.nan)
            stds.append(np.nan)

    c_arr, m_arr, s_arr = np.asarray(centers), np.asarray(means), np.asarray(stds)
    if vline is not None:
        ax_z.axvline(vline, color="#6E7278", linestyle="--", linewidth=0.6, zorder=1)
    ax_z.fill_betweenx(c_arr, m_arr - s_arr, m_arr + s_arr, color=color, alpha=0.18, edgecolor="none", zorder=2)
    ax_z.plot(m_arr, c_arr, color=color, linewidth=1.15, zorder=3)
    ax_z.set_ylim(-60, 75)
    ax_z.set_yticks([-45, -15, 15, 45])
    ax_z.set_yticklabels(["45°S", "15°S", "15°N", "45°N"], fontsize=5.8)
    ax_z.yaxis.tick_right()
    ax_z.tick_params(axis="y", length=2.5, pad=1.8, width=0.6)
    ax_z.tick_params(axis="x", labelsize=5.8, length=2.5, pad=1.8, width=0.6)
    ax_z.set_xlabel(xlabel, fontsize=6.2, labelpad=2.0)
    if xlim is not None:
        ax_z.set_xlim(*xlim)
    ax_z.spines["top"].set_visible(False)
    ax_z.spines["left"].set_visible(False)
    ax_z.spines["right"].set_linewidth(0.6)
    ax_z.spines["bottom"].set_linewidth(0.6)
    ax_z.grid(True, axis="y", linestyle="-", linewidth=0.4, color="#9EA3AA", alpha=0.25)


def align_zonal_to_map(fig: plt.Figure, ax_map: plt.Axes, ax_z: plt.Axes, pad: float = 0.010, width: float = 0.092) -> None:
    fig.canvas.draw()
    pos = ax_map.get_position()
    ax_z.set_position([pos.x1 + pad, pos.y0, width, pos.height])


def save_nc_figure(fig: plt.Figure, stem: str) -> Tuple[Path, Path]:
    MANUSCRIPT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = MANUSCRIPT_FIG_DIR / f"{stem}.pdf"
    png_path = MANUSCRIPT_FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(png_path, format="png", dpi=600, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Saved: {pdf_path} & {png_path} (600 dpi)")
    return pdf_path, png_path
