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
    "hydro": "#316B83",       # Hydrological lock-in / negative SEM
    "gpp": "#329A85",         # GPP response / resistance
    "resid": "#D87949",       # Post-rewetting residual lag / deficit
    "ctrl": "#777F91",        # Control / background / single-ESM lines
    "ssp245": "#5578A8",      # SSP2-4.5 scenario
    "ssp585": "#C85B43",      # SSP5-8.5 scenario
    "slate_blue": "#316B83",
    "teal": "#329A85",
    "light_blue": "#85A9BD",
    "terracotta": "#C85B43",
    "burgundy": "#7A231B",
    "muted_rose": "#D87949",
    "sage": "#329A85",
    "light_sage": "#9BB8A5",
    "ochre": "#D87949",
    "sand": "#DFBE86",
    "charcoal": "#22252A",
    "mid_gray": "#777F91",
    "light_gray": "#D9D9D9",
    "land_bg": "#E5E5E5",
    "ocean_bg": "#FFFFFF",
}


def figsize_mm(height_mm: float, width_mm: float = NC_DOUBLE_COL_MM) -> Tuple[float, float]:
    return (width_mm * MM_TO_IN, height_mm * MM_TO_IN)


def apply_nc_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "Nimbus Sans", "DejaVu Sans"],
            "font.size": 8.0,
            "axes.titlesize": 8.5,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.0,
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
            "savefig.dpi": 600,
            "axes.unicode_minus": False,
        }
    )


def get_cmaps() -> dict:
    return {
        "seq_tau": LinearSegmentedColormap.from_list(
            "nc_seq_tau",
            ["#1B7F6B", "#66C2A4", "#F4E898", "#F49D4E", "#D63B2F", "#7F0D18"],
        ),
        "seq_lag": LinearSegmentedColormap.from_list(
            "nc_seq_lag",
            ["#1F8A70", "#7ECBA1", "#F7EA99", "#F59842", "#D73027", "#7A0C16"],
        ),
        "seq_agree": LinearSegmentedColormap.from_list(
            "nc_seq_agree",
            ["#EBF4F6", "#9ECAE1", "#4292C6", "#2171B5", "#08306B"],
        ),
        "div_shift": LinearSegmentedColormap.from_list(
            "nc_div_shift",
            ["#1B4F8A", "#6BAED6", "#FFFFFF", "#F08060", "#B2182B"],
        ),
    }


def add_panel_label(ax: plt.Axes, label: str, x: float = -0.10, y: float = 1.05) -> None:
    ax.text(
        x, y, label,
        transform=ax.transAxes,
        fontsize=11.0,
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


def setup_rect_map(
    ax: plt.Axes,
    show_lon_ticks: bool = True,
    show_lat_ticks: bool = True,
    tick_fs: float = 6.2,
    lon_ticks: Tuple[float, ...] = (-120, -60, 0, 60, 120),
    lat_ticks: Tuple[float, ...] = (-40, 0, 40),
) -> None:
    """Compact rectangular PlateCarree map (-58S to 65N) with crisp coastlines and lat/lon ticks."""
    ax.set_extent([-180.0, 180.0, -58.0, 65.0], crs=ccrs.PlateCarree())
    ax.set_aspect("auto")
    ax.set_facecolor(PALETTE["ocean_bg"])
    ax.add_feature(cfeature.LAND, facecolor=PALETTE["land_bg"], edgecolor="none", zorder=1)
    ax.add_feature(cfeature.BORDERS, linewidth=0.22, edgecolor="#888C92", alpha=0.55, zorder=9)
    ax.coastlines(resolution="110m", linewidth=0.38, color="#333333", zorder=10)
    if "geo" in ax.spines:
        ax.spines["geo"].set_linewidth(0.60)
        ax.spines["geo"].set_edgecolor("#333333")
    if show_lon_ticks:
        ax.set_xticks(list(lon_ticks), crs=ccrs.PlateCarree())
        ax.set_xticklabels(
            [f"{abs(int(x))}°W" if x < 0 else (f"{int(x)}°E" if x > 0 else "0°") for x in lon_ticks],
            fontsize=tick_fs,
        )
    else:
        ax.set_xticks([])
    if show_lat_ticks:
        ax.set_yticks(list(lat_ticks), crs=ccrs.PlateCarree())
        ax.set_yticklabels(
            [f"{abs(int(y))}°S" if y < 0 else (f"{int(y)}°N" if y > 0 else "0°") for y in lat_ticks],
            fontsize=tick_fs,
        )
    else:
        ax.set_yticks([])
    ax.tick_params(direction="out", length=2.4, width=0.55, pad=1.8, colors="#22252A")


def setup_robinson_map(ax: plt.Axes, clip_antarctica: bool = True) -> None:
    """Redirected to compact rectangular map for Stage 9 uniformity."""
    setup_rect_map(ax, show_lon_ticks=True, show_lat_ticks=True, tick_fs=6.4)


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
    edges = np.arange(-58.0, 65.0 + bin_deg, bin_deg)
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
    ax_z.fill_betweenx(c_arr, m_arr - s_arr, m_arr + s_arr, color=color, alpha=0.20, edgecolor="none", zorder=2)
    ax_z.plot(m_arr, c_arr, color=color, linewidth=1.25, zorder=3)
    ax_z.set_ylim(-58, 65)
    ax_z.set_yticks([-40, 0, 40])
    ax_z.set_yticklabels(["40°S", "0°", "40°N"], fontsize=6.2)
    ax_z.yaxis.tick_right()
    ax_z.xaxis.tick_top()
    ax_z.xaxis.set_label_position("top")
    ax_z.tick_params(axis="y", length=2.4, pad=1.8, width=0.55)
    ax_z.tick_params(axis="x", labelsize=6.2, length=2.4, pad=1.8, width=0.55)
    ax_z.set_xlabel(xlabel, fontsize=6.6, labelpad=2.0)
    if xlim is not None:
        ax_z.set_xlim(*xlim)
    ax_z.spines["top"].set_linewidth(0.6)
    ax_z.spines["right"].set_linewidth(0.6)
    ax_z.spines["left"].set_visible(False)
    ax_z.spines["bottom"].set_visible(False)
    ax_z.grid(True, axis="y", linestyle="-", linewidth=0.4, color="#9EA3AA", alpha=0.25)


def align_zonal_to_map(fig: plt.Figure, ax_map: plt.Axes, ax_z: plt.Axes, pad: float = 0.006, width: float = 0.092) -> None:
    fig.canvas.draw()
    pos = ax_map.get_position()
    ax_z.set_position([pos.x1 + pad, pos.y0, width, pos.height])


def lock_height_to_ref(fig: plt.Figure, ax_ref: plt.Axes, ax_target: plt.Axes) -> None:
    """Lock target axes vertical extent [y0, height] strictly to ax_ref after draw()."""
    fig.canvas.draw()
    pr = ax_ref.get_position()
    pt = ax_target.get_position()
    ax_target.set_position([pt.x0, pr.y0, pt.width, pr.height])


def save_nc_figure(fig: plt.Figure, stem: str) -> Tuple[Path, Path]:
    MANUSCRIPT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = MANUSCRIPT_FIG_DIR / f"{stem}.pdf"
    png_path = MANUSCRIPT_FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf", dpi=600, bbox_inches="tight", pad_inches=0.10)
    fig.savefig(png_path, format="png", dpi=600, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    print(f"Saved: {pdf_path} & {png_path} (600 dpi)")
    return pdf_path, png_path
