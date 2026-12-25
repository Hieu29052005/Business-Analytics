"""One visual style for the figures, the PDF report, the slides and the app."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from .config import FIGURES_DIR

INK = "#17302D"
MUTED = "#5F726F"
GRID = "#DDE5E3"
PANEL = "#EEF4F2"
DEEP = "#0B3B36"
PRIMARY = "#008A7C"
ACCENT = "#D9622B"
# Fixed order: a category keeps its colour in every chart.
CATEGORICAL = [PRIMARY, ACCENT, "#5B5FC7", "#B8860B", "#C2417C"]
STATUS = {"ok": "#2E7D32", "warning": "#B26A00", "alert": "#B3261E"}
STATUS_LABELS = {"ok": "OK", "warning": "Watch", "alert": "Alert"}


def new_figure(width: float = 7.2, height: float = 4.0, ncols: int = 1):
    """Create a figure with the project style (no frame, light grid)."""
    fig, axes = plt.subplots(1, ncols, figsize=(width, height), layout="constrained")
    for ax in axes if ncols > 1 else [axes]:
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=MUTED, length=0, labelsize=9)
        ax.xaxis.label.set_color(MUTED)
        ax.yaxis.label.set_color(MUTED)
        ax.title.set_color(INK)
        ax.grid(color=GRID, linewidth=0.7)
        ax.set_axisbelow(True)
    return fig, axes


def save_figure(fig, name: str) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / name
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
