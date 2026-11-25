"""The cross-prior figure (design SS9.3).

One publication figure, two panels:

    A  implied fusion weight vs disparity, one curve per prior
    B  network transition midpoint against the analytical midpoint

`hump_panel` below is the separate variance-hump diagnostic.

Colour encodes the prior, which is an ordered magnitude, so it uses a single
sequential hue ramp (light = low prior, dark = high) rather than categorical
hues. The analytical prediction is always the dashed/open series in the same
ramp position, so a reader compares like with like within each prior.
"""

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from scipy import stats

from cmsi.viz.manuscript import (
    CELL_WIDE,
    FIG_SWEEP,
    PANEL_FONT,
    PANEL_LW,
    PANEL_MARGIN,
    PANEL_MS,
    cell_axes,
    finish_panel,
    letter,
)
from cmsi.viz.style import SIZE, exact_frame

RAMP = "viridis"
NET = "#2F6FD0"
OPT = "#111418"


def _ramp(priors):
    norm = Normalize(vmin=min(priors) - 0.05, vmax=max(priors) + 0.05)
    cmap = plt.get_cmap(RAMP)
    return norm, cmap, {p: cmap(norm(p)) for p in priors}


def figure(rows, curves, figsize=SIZE["pair"]):
    """rows: list of per-prior stat dicts. curves: the npz mapping."""
    rows = sorted(rows, key=lambda r: r["p_common"])
    priors = [r["p_common"] for r in rows]
    norm, cmap, col = _ramp(priors)

    # constrained layout keeps the colourbar and every label INSIDE figsize, so
    # the saved file is never wider than the 7.5 in PLOS allows
    fig = plt.figure(figsize=figsize, layout="constrained")
    gs = fig.add_gridspec(1, 2, wspace=0.08, width_ratios=(1.6, 1.0))
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])

    # ---- A: implied weight vs disparity, one curve per prior ---------------
    for r in rows:
        p = r["p_common"]
        cn = curves.get(f"p{p:.2f}_centres_net")
        wn = curves.get(f"p{p:.2f}_w_net")
        sn = curves.get(f"p{p:.2f}_se_net")
        co = curves.get(f"p{p:.2f}_centres_opt")
        wo = curves.get(f"p{p:.2f}_w_opt")
        if co is not None:
            keep = np.abs(co) <= 30
            axA.plot(co[keep], wo[keep], "--", lw=1.1, color=col[p],
                     alpha=0.5, zorder=2)
        if cn is not None and len(cn):
            if sn is not None and len(sn) == len(cn):
                axA.errorbar(cn, wn, yerr=1.96 * sn, fmt="none",
                             ecolor=col[p], elinewidth=0.9, alpha=0.55, zorder=3)
            axA.plot(cn, wn, "o-", ms=3.2, lw=1.7, color=col[p], zorder=4)
    axA.set(xlabel="body-frame disparity (deg)",
            ylabel="implied weight on the fused estimate",
            ylim=(-0.06, 1.06), xlim=(-31, 31))
    axA.axhline(0.5, lw=0.6, ls=":", color="grey", zorder=1)
    axA.set_title("A   The fusion-to-segregation transition shifts with the prior",
                  loc="left", fontsize=11, fontweight="600")
    handles = [plt.Line2D([], [], color="grey", lw=1.7, marker="o", ms=3.4,
                          label="network (implied)"),
               plt.Line2D([], [], color="grey", lw=1.1, ls="--",
                          label="Bayes-optimal p(C=1|x)")]
    axA.legend(handles=handles, fontsize=8.5, loc="upper left", frameon=False,
               ncol=1, bbox_to_anchor=(0.005, 0.99))
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cb = fig.colorbar(sm, ax=axA, pad=0.012, fraction=0.028)
    cb.set_label("prior  $p_{\\mathrm{common}}$", fontsize=9)

    # ---- B: network midpoint vs analytical midpoint ------------------------
    mn = np.array([r["midpoint_net"] for r in rows])
    mo = np.array([r["midpoint_opt"] for r in rows])
    ok = np.isfinite(mn) & np.isfinite(mo)
    if not ok.any():
        # Every logistic fit was rejected (undertrained networks, or priors so
        # extreme there is no transition to find). Say so on the panel rather
        # than crashing -- the rest of the figure is still informative.
        axB.text(0.5, 0.5, "no usable transition fit\n(see sweep.json)",
                 ha="center", va="center", transform=axB.transAxes,
                 fontsize=10, color="#8B96A8")
        axB.set(xlabel="analytical transition midpoint (deg)",
                ylabel="network transition midpoint (deg)")
        axB.set_title("B   Quantitative match, no free parameters",
                      loc="left", fontsize=11, fontweight="600")
        axB.spines[["top", "right"]].set_visible(False)
        axA.spines[["top", "right"]].set_visible(False)
        return fig
    lo = float(min(mn[ok].min(), mo[ok].min())) - 1.2
    hi = float(max(mn[ok].max(), mo[ok].max())) + 1.2
    axB.plot([lo, hi], [lo, hi], "--", lw=1, color=OPT, zorder=1,
             label="identity")
    sem = np.array([r.get("midpoint_net_sem", 0.0) or 0.0 for r in rows])
    if np.any(sem > 0):
        axB.errorbar(mo, mn, yerr=sem, fmt="none", ecolor="#8B96A8",
                     elinewidth=1.1, capsize=2.5, zorder=2)
    for r, a, b in zip(rows, mo, mn, strict=True):
        axB.scatter(a, b, s=52, color=col[r["p_common"]], zorder=3,
                    edgecolor="white", linewidth=0.7)
    if ok.sum() >= 2:
        s, i = np.polyfit(mo[ok], mn[ok], 1)
        rr = np.corrcoef(mo[ok], mn[ok])[0, 1] ** 2
        axB.plot([lo, hi], [s * lo + i, s * hi + i], lw=1.5, color=NET,
                 zorder=2, label=f"fit: slope {s:.2f}, $R^2$ = {rr:.3f}")
    axB.set(xlabel="analytical transition midpoint (deg)",
            ylabel="network transition midpoint (deg)",
            xlim=(lo, hi), ylim=(lo, hi))
    axB.set_title("B   Quantitative match,\n      no free parameters",
                  loc="left", fontsize=11, fontweight="600")
    axB.legend(fontsize=8.5, frameon=False, loc="upper left")

    for ax in (axA, axB):
        ax.spines[["top", "right"]].set_visible(False)
    return fig


def hump_panel(rows, ax=None):
    """Optional extra: the variance hump, network vs analytical, per prior."""
    rows = sorted(rows, key=lambda r: r["p_common"])
    priors = [r["p_common"] for r in rows]
    _, _, col = _ramp(priors)
    if ax is None:
        _, ax = plt.subplots(figsize=SIZE["single"])
    hn = [r["hump_net"] for r in rows]
    ho = [r["hump_opt"] for r in rows]
    ax.plot(priors, ho, "--o", ms=4, lw=1.2, color=OPT, mfc="white",
            label="analytical mixture variance")
    ax.plot(priors, hn, "-", lw=1.5, color=NET, zorder=2, label="network output")
    hsem = np.array([r.get("hump_net_sem", 0.0) or 0.0 for r in rows])
    if np.any(hsem > 0):
        ax.errorbar(priors, hn, yerr=hsem, fmt="none", ecolor="#8B96A8",
                    elinewidth=1.1, capsize=2.5, zorder=2)
    for p, y in zip(priors, hn, strict=True):
        ax.scatter(p, y, s=48, color=col[p], zorder=3, edgecolor="white",
                   linewidth=0.7)
    ax.set(xlabel="prior  $p_{\\mathrm{common}}$",
           ylabel="mid-ambiguity variance elevation (deg$^2$)")
    ax.set_title("Variance hump vs prior", loc="left", fontsize=11,
                 fontweight="600")
    ax.legend(fontsize=8.5, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    return ax


# --------------------------------------------------------------------------- #
# The manuscript version, on the standard cells (viz/manuscript.py)
# --------------------------------------------------------------------------- #
FOLDER = FIG_SWEEP                  # results/manuscript/fig6_prior_sweep/fig6_prior_sweep.*
COLORBAR_RESERVE = 0.62                      # in, carved from A's axes width
# B is square: its axes are as wide as the standard axes are tall, so the
# identity line runs at 45 degrees. The rest of B's wide cell, right of the
# axes, holds B's legend, which inside a square axes would cover the identity
# line or the top point.
B_SIDE = CELL_WIDE[1] - PANEL_MARGIN["bottom"] - PANEL_MARGIN["top"]              # 1.75 in
B_RESERVE = CELL_WIDE[0] - PANEL_MARGIN["left"] - PANEL_MARGIN["right"] - B_SIDE  # in, right of B


def _ci95(row):
    """Half-width of the 95 % confidence interval of a mean midpoint over
    networks, t(0.975, n - 1) x SEM, from an aggregated row of the sweep
    (midpoint_net_sem, n_seeds); 0 for a single network."""
    sem = row.get("midpoint_net_sem", 0.0) or 0.0
    n = int(row.get("n_seeds", 1) or 1)
    if n < 2 or not np.isfinite(sem) or sem <= 0:
        return 0.0
    return float(stats.t.ppf(0.975, n - 1) * sem)


def manuscript_figure(rows, curves):
    """A + B: two CELL_WIDE cells in one row -> 7.5 x 2.5 in; B's axes are
    square (B_SIDE), with B's legend beside them inside B's cell. B's error
    bars are the 95 % confidence interval of each mean over networks
    (`_ci95`).

    Same content as `figure`, restyled to the standard: 8/9-pt text, 12-pt
    panel letters, absolute margins shared with every other manuscript figure.
    The colourbar lives inside A's cell, carved from the axes width, so the
    cell's outer margins are untouched. Labels avoid subscripts (a mathtext
    subscript would be set at 6.3 pt): the prior is "common-cause prior".
    """
    rows = sorted(rows, key=lambda r: r["p_common"])
    priors = [r["p_common"] for r in rows]
    norm, cmap, col = _ramp(priors)
    W, H = CELL_WIDE[0] * 2, CELL_WIDE[1]
    fig = plt.figure(figsize=(W, H))
    axA = cell_axes(fig, CELL_WIDE, origin=(0, 0),
                    reserve_right=COLORBAR_RESERVE)
    axB = cell_axes(fig, CELL_WIDE, origin=(CELL_WIDE[0], 0), reserve_right=B_RESERVE)

    # ---- A -------------------------------------------------------------------
    for r in rows:
        p = r["p_common"]
        cn, wn, sn = (curves.get(f"p{p:.2f}_{k}") for k in ("centres_net", "w_net", "se_net"))
        co, wo = curves.get(f"p{p:.2f}_centres_opt"), curves.get(f"p{p:.2f}_w_opt")
        if co is not None:
            keep = np.abs(co) <= 30
            axA.plot(co[keep], wo[keep], "--", lw=0.9, color=col[p], alpha=0.5, zorder=2)
        if cn is not None and len(cn):
            if sn is not None and len(sn) == len(cn):
                axA.errorbar(cn, wn, yerr=1.96 * sn, fmt="none", ecolor=col[p],
                             elinewidth=0.8, alpha=0.55, zorder=3)
            axA.plot(cn, wn, "o-", ms=PANEL_MS - 0.5, lw=PANEL_LW, color=col[p], zorder=4)
    axA.axhline(0.5, lw=0.6, ls=":", color="grey", zorder=1)
    # headroom above the curves for the legend: the rising flanks
    # of the high-prior curves reach the upper-left corner, so the legend
    # sits above 1 and the ticks stop at 1
    axA.set(ylim=(-0.06, 1.32), xlim=(-31, 31), yticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0])
    # short labels: in a wide cell with the colourbar reserve the axes are
    # 2.5 in across, and a longer legend would sit on the 0.9 curve
    handles = [plt.Line2D([], [], color="grey", lw=PANEL_LW, marker="o", ms=PANEL_MS,
                          label="network"),
               plt.Line2D([], [], color="grey", lw=0.9, ls="--",
                          label="Bayes-optimal")]
    finish_panel(axA, "body-frame disparity (deg)", "implied fusion weight",
                 "Transition shifts with the prior")
    axA.legend(handles=handles, fontsize=PANEL_FONT["legend"], loc="upper left",
               handlelength=1.6, borderaxespad=0.4)
    # colourbar: inside A's cell, to the right of the axes
    ax_pos = axA.get_position()
    cax = fig.add_axes([ax_pos.x1 + 0.06 / W, ax_pos.y0, 0.1 / W, ax_pos.height])
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax)
    cb.ax.tick_params(labelsize=PANEL_FONT["tick"])
    cb.set_label("common-cause prior", fontsize=PANEL_FONT["label"])
    cb.outline.set_linewidth(0.6)

    # ---- B -------------------------------------------------------------------
    mn = np.array([r["midpoint_net"] for r in rows])
    mo = np.array([r["midpoint_opt"] for r in rows])
    ok = np.isfinite(mn) & np.isfinite(mo)
    if ok.any():
        lo = float(min(mn[ok].min(), mo[ok].min())) - 1.2
        hi = float(max(mn[ok].max(), mo[ok].max())) + 1.2
        axB.plot([lo, hi], [lo, hi], "--", lw=1, color=OPT, zorder=1, label="identity")
        # 95 % confidence interval of each mean over networks, in front of the
        # dots: most intervals are shorter than a dot's radius
        ci = np.array([_ci95(r) for r in rows])
        if np.any(ci > 0):
            axB.errorbar(mo, mn, yerr=ci, fmt="none", ecolor="#222222",
                         elinewidth=0.8, capsize=1.6, capthick=0.8, zorder=4)
        for r, a, b in zip(rows, mo, mn, strict=True):
            axB.scatter(a, b, s=26, color=col[r["p_common"]], zorder=3,
                        edgecolor="white", linewidth=0.6)
        if ok.sum() >= 2:
            sl, ic = np.polyfit(mo[ok], mn[ok], 1)
            rr = np.corrcoef(mo[ok], mn[ok])[0, 1] ** 2
            axB.plot([lo, hi], [sl * lo + ic, sl * hi + ic], lw=PANEL_LW, color=NET,
                     zorder=2, label=f"fit: slope {sl:.2f},\nR\u00b2 = {rr:.3f}")
        axB.set(xlim=(lo, hi), ylim=(lo, hi))
        finish_panel(axB, "analytical midpoint (deg)", "network midpoint (deg)",
                     "Quantitative match, no free parameters")
        axB.legend(fontsize=PANEL_FONT["legend"], loc="upper left",
                   bbox_to_anchor=(1.04, 1.0), borderaxespad=0.0, handlelength=1.6)
    else:
        axB.text(0.5, 0.5, "no usable transition fit\n(see sweep.json)", ha="center",
                 va="center", transform=axB.transAxes, fontsize=PANEL_FONT["label"],
                 color="#8B96A8")
        finish_panel(axB, "analytical midpoint (deg)", "network midpoint (deg)",
                     "Quantitative match, no free parameters")

    letter([axA, axB])
    exact_frame(fig)
    return fig
