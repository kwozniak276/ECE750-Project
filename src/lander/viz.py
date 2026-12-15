"""Shared chart styling.

Palette and mark specs follow the project's data-visualization conventions:
categorical hues assigned in fixed order (never cycled), one axis per chart,
recessive grid and spines, thin marks, legend plus selective direct labels.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

#: Categorical slots, light mode, in fixed assignment order.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17",
          "#6a4ce2", "#ec4647"]
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
SURFACE = "#ffffff"


def apply_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT_SECONDARY,
        "axes.titlecolor": TEXT_PRIMARY,
        "axes.titlesize": 12,
        "axes.titleweight": "semibold",
        "axes.labelsize": 10,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": TEXT_SECONDARY,
        "ytick.color": TEXT_SECONDARY,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "legend.labelcolor": TEXT_PRIMARY,
        "lines.linewidth": 2.0,
        "font.size": 10,
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
    })


def tidy(ax) -> None:
    """Recessive frame: drop the top and right spines, soften the rest."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.grid(axis="x", visible=False)
