"""Publication-figure style for OUD notebooks (nature-figure v2.5).

Minimal, first-principles helpers shared across notebooks 01 and 02:
    - apply_publication_style()   Nature rcParams (editable SVG, Arial, thin spines).
    - PALETTE                     Curated Nature-style colors.
    - save_pub(fig, path)         Write .svg + .pdf + .png at 600 dpi.

Everything else (curves, panels, tables) is composed inline in the notebooks
using matplotlib primitives.
"""
from __future__ import annotations

from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt

# ── Palette (Nature-family, low-saturation) ──────────────────────────────────
PALETTE = {
    "blue":    "#0F4D92",   # hero / primary signal
    "orange":  "#E28E2C",   # secondary signal
    "red":     "#B64342",   # tertiary / warning
    "green":   "#5B8FD6",   # cool baseline (reused for tree models)
    "teal":    "#42949E",
    "violet":  "#9A4D8E",
    "grey":    "#767676",   # neutral mid
    "grey_lt": "#CFCECE",   # neutral light (chance line, bands)
    "black":   "#272727",
}

MODEL_COLORS = {
    "LR":      PALETTE["blue"],
    "XGBoost": PALETTE["orange"],
    "RF":      PALETTE["red"],
}


def apply_publication_style(font_size: int = 7, axes_linewidth: float = 0.8) -> None:
    """Set Nature-style rcParams. Call once per notebook before plotting."""
    mpl.rcParams.update({
        "font.family":       "sans-serif",
        "font.sans-serif":   ["Arial", "Helvetica", "DejaVu Sans"],
        "svg.fonttype":      "none",   # keep text editable in SVG
        "pdf.fonttype":      42,       # TrueType in PDF
        "font.size":         font_size,
        "axes.titlesize":    font_size + 1,
        "axes.labelsize":    font_size,
        "xtick.labelsize":   font_size - 1,
        "ytick.labelsize":   font_size - 1,
        "legend.fontsize":   font_size - 1,
        "axes.spines.right": False,
        "axes.spines.top":   False,
        "axes.linewidth":    axes_linewidth,
        "xtick.major.width": axes_linewidth,
        "ytick.major.width": axes_linewidth,
        "xtick.direction":   "out",
        "ytick.direction":   "out",
        "legend.frameon":    False,
        "figure.dpi":        150,
    })


def save_pub(fig, path: str | Path, dpi: int = 600) -> None:
    """Save the figure as SVG + PDF + PNG (all editable-text where applicable)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(p.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(p.with_suffix(".png"), bbox_inches="tight", dpi=dpi)


def add_panel_label(ax, label: str, x: float = -0.14, y: float = 1.03) -> None:
    """Bold panel letter (a, b, c...) in Nature style."""
    ax.text(x, y, label, transform=ax.transAxes,
            fontsize=plt.rcParams["font.size"] + 2, fontweight="bold",
            ha="left", va="bottom")
