"""THE STANDARD for every panel in the manuscript, in one place.
"""

from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

from cmsi.utils.paths import RESULTS
from cmsi.viz.style import SIZE, exact_frame, label_panels

CELL_SQUARE = SIZE["third"]                                 # (2.5, 2.5) in
CELL_WIDE = (SIZE["third"][0] * 1.5, SIZE["third"][1])      # (3.75, 2.5) in
CELL_FULL = (SIZE["third"][0] * 3, SIZE["third"][1])        # (7.5, 2.5) in
PANEL_MARGIN = {"left": 0.5625, "bottom": 0.4375, "right": 0.1, "top": 0.3125}
PANEL_FONT = {"tick": 8, "label": 9, "title": 9, "legend": 8}
PANEL_LW, PANEL_MS = 1.2, 3.0
LETTER_OFFSET = {"dx": -34, "dy": 2}                        # points, from axes top-left


def panel_rect(cell=CELL_SQUARE):
    """(left, bottom, width, height) in figure fractions of a cell, from the
    absolute margins. For the square cell this is (0.225, 0.175, 0.735, 0.70)."""
    w, h = cell
    m = PANEL_MARGIN
    return (m["left"] / w, m["bottom"] / h,
            (w - m["left"] - m["right"]) / w, (h - m["bottom"] - m["top"]) / h)


PANEL_RECT = panel_rect(CELL_SQUARE)                        # the square case, by name


def cell_axes(fig, cell, origin=(0.0, 0.0), reserve_right=0.0):
    """Add an axes for a `cell`-sized panel whose bottom-left corner is at
    `origin` (inches) in `fig`. `reserve_right` (inches) narrows the axes to
    leave room inside the cell for a colourbar."""
    W, H = fig.get_size_inches()
    m = PANEL_MARGIN
    x0, y0 = origin
    left = x0 + m["left"]
    bottom = y0 + m["bottom"]
    width = cell[0] - m["left"] - m["right"] - reserve_right
    height = cell[1] - m["bottom"] - m["top"]
    ax = fig.add_axes([left / W, bottom / H, width / W, height / H])
    ax.tick_params(labelsize=PANEL_FONT["tick"])
    return ax


def panel_axes(ax=None, cell=CELL_SQUARE):
    """A fixed-frame single-cell figure with its axes at panel_rect(cell), or
    the axes handed in (a composed figure supplies its own)."""
    if ax is None:
        fig = plt.figure(figsize=cell)
        ax = fig.add_axes(panel_rect(cell))
        exact_frame(fig, check=False)       # a component, not a submission file
    ax.tick_params(labelsize=PANEL_FONT["tick"])
    return ax


def finish_panel(ax, xlabel, ylabel, title, legend_loc=None):
    ax.set_xlabel(xlabel, fontsize=PANEL_FONT["label"])
    ax.set_ylabel(ylabel, fontsize=PANEL_FONT["label"])
    ax.set_title(title, fontsize=PANEL_FONT["title"])
    if legend_loc:
        ax.legend(fontsize=PANEL_FONT["legend"], loc=legend_loc,
                  handlelength=1.6, borderaxespad=0.4)
    return ax.figure


def letter(axes, letters="ABCDEFGH"):
    """Standard panel letters on the given axes, in order."""
    label_panels(axes, letters=letters, **LETTER_OFFSET)


def manuscript_grid(draw, ncols, letters="ABCDEFGH", cell=CELL_SQUARE):
    """Standard panels tiled into an ncols-wide grid, lettered in reading order.

    """
    ncols = int(ncols)
    nrows = int(np.ceil(len(draw) / ncols))
    cw, ch = cell
    fig = plt.figure(figsize=(cw * ncols, ch * nrows))
    axes = []
    for i, fn in enumerate(draw):
        r, c = divmod(i, ncols)
        ax = cell_axes(fig, cell, origin=(c * cw, (nrows - 1 - r) * ch))
        fn(ax)
        axes.append(ax)
    letter(axes, letters)
    exact_frame(fig)
    return fig


def manuscript_dir(run="flagship"):
    return RESULTS / ("manuscript" if run == "flagship" else f"manuscript_{run}")


FIG_TASK = "fig1_task_model_network"
FIG_SCATTER = "fig2_output_scatter"
FIG_WEIGHT = "fig3_fusion_weight"
FIG_BIAS_DISPARITY = "fig4_bias_disparity"
FIG_HUMP = "fig5_variance_analysis"
FIG_SWEEP = "fig6_prior_sweep"
FIG_DECODING = "fig7_decoding_rf_shift"
FIG_UNITS = "fig8_units_seeds"
FIG_LESION = "fig9_lesion_seeds"
FIG_TRANSFORMATION = "fig10_transformation_decision"
FIGURES = (FIG_TASK, FIG_SCATTER, FIG_WEIGHT, FIG_BIAS_DISPARITY, FIG_HUMP,
           FIG_SWEEP, FIG_DECODING, FIG_UNITS, FIG_LESION, FIG_TRANSFORMATION)

FIG_S_LESION_NETWORKS = "figS_lesion_networks"
FIG_S_UNITS_NETWORK = "figS_units_network"
FIG_S_PATTERNS = "figS_mixed_patterns"
FIG_S_EYE_SD = "figS_eye_sweep"
FIG_S_EYE_MU = "figS_eye_mu_sweep"
FIG_S_DECISION_FRAME = "figS_decision_frame"
SI_FIGURES = (FIG_S_LESION_NETWORKS, FIG_S_UNITS_NETWORK, FIG_S_PATTERNS,
              FIG_S_EYE_SD, FIG_S_EYE_MU, FIG_S_DECISION_FRAME)


def figure_number(name):
    """The paper's number of a figure folder name ('fig7_decoding_rf_shift' -> 7)."""
    return int(name.split("_", 1)[0][3:])


def folder_of(path):
    """The manuscript figure folder a saved file belongs to (its parent)."""
    return Path(path).parent.name
