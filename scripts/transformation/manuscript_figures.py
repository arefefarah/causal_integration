"""The manuscript figures drawn from the transformation investigation,
composed on the manuscript's standard panel (cmsi.viz.manuscript) and saved
under results/manuscript/, where the paper's figures live:

    fig10_transformation_decision   2 x 2   the transformation's uncertainty (A-C) and error (D)
                                            enter the causal decision as Bayes prescribes
    figS_decision_frame             2 x 2   the decision is made after the transformation (A, B),
                                            with the Bayesian eye gain (C), by units in the
                                            observer's frame (D)

    python scripts/transformation/manuscript_figures.py

Reads results/transformation_investigation/{stored,levels}  Panel code follows figures.py; only the
selection, the labels and the destination differ. The names come from
cmsi.viz.manuscript (FIG_TRANSFORMATION, FIG_S_DECISION_FRAME), the one place
a figure is numbered.
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from figures import (  # noqa: E402
    C_NET,
    C_R0,
    C_TWIN,
    C_VIS,
    CLS,
    _bins_mean,
    _levels,
    _load,
    _series,
    _xcat,
)
from inv_common import OUT, RUNS  # noqa: E402  (stubs cmsi so the viz modules load without torch)

from cmsi.viz.manuscript import (  # noqa: E402
    FIG_S_DECISION_FRAME,
    FIG_TRANSFORMATION,
    PANEL_FONT,
    PANEL_LW,
    PANEL_MS,
    finish_panel,
    manuscript_dir,
    manuscript_grid,
    panel_axes,
)
from cmsi.viz.style import COLORS, apply_style, save_figures  # noqa: E402

FIG_TRANSFORM = FIG_TRANSFORMATION
FIG_FRAME = FIG_S_DECISION_FRAME
L_R0, L_NET = "observer, noisy eye signal", "network"
XL_NOISE = "eye-signal noise variance (deg²)"


def _variance_centers(lv):
    """The center of each eye-noise level's per-trial eye-variance range (deg²),
    from the ranges saved with its trained networks (the x labels of A and B)."""
    man = json.loads((RUNS / "manifest.json").read_text())
    out = []
    for a in lv:
        rs = {tuple(r["sigma2_eye_range"]) for r in man
              if r["param"] == "eye_noise" and r["level"] == a["level"] and not r["twin"]}
        if len(rs) != 1:
            raise ValueError(f"eye_noise {a['level']:g}: expected one saved range, found {sorted(rs)}")
        (lo, hi), = rs
        out.append(0.5 * (lo + hi))
    return out


# --------------------------------------------------------------------------- #
def fig_transformation_decision(D):
    lv = _levels(D["agg"], "eye_noise")
    xnoise = [f"{c:.2g}" for c in _variance_centers(lv)]
    F = D["flag"]

    def _xnoise(ax):  # the levels, evenly spaced, labelled by the center of their variance range
        _xcat(ax, lv, XL_NOISE)
        ax.set_xticklabels(xnoise)

    def pA(ax):  # fusion window along the eye-noise lever
        panel_axes(ax)
        _series(ax, lv, "R0.crossing_R0", C_R0, L_R0, marker="s", ls="--")
        _series(ax, lv, "R0.crossing_net", C_NET, L_NET)
        _xnoise(ax)
        # headroom for the legend, centred and as wide as the axes, above the
        # widest window (about 9.4° at the largest eye noise, 64 deg²)
        ax.set_ylim(3, 13)
        ax.set_yticks([4, 6, 8, 10])
        finish_panel(ax, XL_NOISE, "fusion window (deg)", "fusion window", "upper center")

    def pB(ax):  # causal accuracy along the eye-noise lever
        panel_axes(ax)
        _series(ax, lv, "R0.accuracy_R0", C_R0, L_R0, marker="s", ls="--")
        _series(ax, lv, "R0.accuracy_net", C_NET, L_NET)
        _xnoise(ax)
        ax.set_ylim(0.5, 0.95)
        # centred: the legend is as wide as the axes
        finish_panel(ax, XL_NOISE, "causal decision correct", "causal accuracy", "lower center")

    def pC(ax):  # window by eye-noise tercile in the wide-range configuration
        panel_axes(ax)
        wide = [r for r in D["rows"] if r["param"] == "eye_wide"]
        cn = np.array([[t["crossing_net"] for t in json.loads((OUT / "levels" / "numbers" / f"{r['name']}.json").read_text())["eyerel"]["by_sig2_eye_tercile"]] for r in wide])
        co = np.array([[t["crossing_R0"] for t in json.loads((OUT / "levels" / "numbers" / f"{r['name']}.json").read_text())["eyerel"]["by_sig2_eye_tercile"]] for r in wide])
        q = json.loads((OUT / "levels" / "numbers" / f"{wide[0]['name']}.json").read_text())["eyerel"]["by_sig2_eye_tercile"]
        x = np.arange(3)
        ax.errorbar(x, co.mean(0), yerr=co.std(0), fmt="s", ls="--", ms=PANEL_MS, lw=PANEL_LW, color=C_R0, capsize=2, label=L_R0)
        ax.errorbar(x, cn.mean(0), yerr=cn.std(0), fmt="o", ls="-", ms=PANEL_MS, lw=PANEL_LW, color=C_NET, capsize=2, label=L_NET)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{t['sig2_eye_lo']:.1f}–{t['sig2_eye_hi']:.1f}" for t in q])
        ax.set_xlim(-0.5, 2.5); ax.set_ylim(4.5, 7.5)
        # lower right: both series rise to the upper right, where the legend's last row would be;
        # the axis label is A's and B's: a longer per-trial label would run past the panel's cell
        finish_panel(ax, XL_NOISE, "fusion window (deg)", "trial-by-trial eye reliability", "lower right")

    def pD(ax):  # injected error: the weight curve translates by -k*eps
        panel_axes(ax)
        cols = {-10.0: "#d95f02", 0.0: C_NET, 10.0: "#7570b3"}
        for r in F["eps"]["levels"]:
            if r["eps"] not in cols:
                continue
            cn = np.array([[0.5 * (q["lo"] + q["hi"]), q["mean"]] for q in r["curve_net"]], float)
            co = np.array([[0.5 * (q["lo"] + q["hi"]), q["mean"]] for q in r["curve_R0eps"]], float)
            ax.plot(co[:, 0], co[:, 1], "--", lw=0.9, color=cols[r["eps"]], alpha=0.7)
            ax.plot(cn[:, 0], cn[:, 1], "o-", ms=PANEL_MS - 1, lw=PANEL_LW, color=cols[r["eps"]], label=("ε = 0°" if r["eps"] == 0 else f"ε = {r['eps']:+g}°"))
        ax.axhline(0.5, lw=0.6, ls=":", color="grey")
        ax.set_xlim(-31, 31); ax.set_ylim(-0.05, 1.2)
        finish_panel(ax, "true disparity s_v − s_p (deg)", "implied fusion weight", "injected eye-signal error", None)
        ax.legend(fontsize=7, loc="upper right", handlelength=1.4)
        # the note sits under the legend, right-aligned like Fig. S decision-frame A;
        # at the top left it would run into the legend's first row
        ax.text(0.98, 0.66, "dashed: observer, same signal", transform=ax.transAxes, ha="right", fontsize=6.5,
                color="grey")

    return manuscript_grid([pA, pB, pC, pD], ncols=2)


# --------------------------------------------------------------------------- #
def fig_decision_frame(D):
    F, fc = D["flag"], D["fcurves"]
    lv = _levels(D["agg"], "eye_sd")
    rows = [r for r in D["rows"] if r["param"] in ("eye_sd", "eye_noise", "eye_wide", "eye_ecc")]

    def pA(ax):  # which disparity the decision is sharp against (flagship)
        panel_axes(ax)
        edges = np.arange(-33, 34, 3.0)
        w, post = fc["w"], fc["post"]
        for x, col, lab in ((fc["disparity"], C_NET, "vs body-frame disparity"), (fc["retinal_disparity"], C_VIS, "vs retinal disparity")):
            c, m, s = _bins_mean(x, w, edges)
            co, mo, _ = _bins_mean(x, post, edges)
            ax.plot(co, mo, "--", lw=0.9, color=col, alpha=0.6)
            ax.errorbar(c, m, yerr=1.96 * s, fmt="o-", ms=PANEL_MS - 0.8, lw=PANEL_LW, color=col, capsize=1.5, label=lab)
        ax.axhline(0.5, lw=0.6, ls=":", color="grey")
        ax.set_xlim(-33, 33); ax.set_ylim(-0.05, 1.2)
        finish_panel(ax, "disparity (deg)", "implied fusion weight", "which disparity decides", None)
        ax.legend(fontsize=7, loc="upper right", handlelength=1.4)
        ax.text(0.98, 0.74, "dashed: observer", transform=ax.transAxes, ha="right", fontsize=7, color="grey")

    def pB(ax):  # R2 of the weight from each disparity, across eye spreads
        panel_axes(ax)
        _series(ax, lv, "frame.lookup_r2_body_net", C_NET, "from |body-frame disparity|")
        _series(ax, lv, "frame.lookup_r2_retinal_net", C_VIS, "from |retinal disparity|", marker="^")
        _series(ax, lv, "frame.lookup_r2_body_R0", C_R0, "observer, each disparity", marker="s", ls="--")
        _series(ax, lv, "frame.lookup_r2_retinal_R0", "#8c8c8c", None, marker="s", ls="--")
        _xcat(ax, lv, "eye-position sd (deg)")
        ax.set_ylim(0, 1.55)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        finish_panel(ax, "eye-position sd (deg)", "R² of the implied weight", "R² from each disparity", None)
        ax.legend(fontsize=6.5, loc="upper left", handlelength=1.4, borderaxespad=0.3)

    def pC(ax):  # effective eye gain against the observer's k
        panel_axes(ax)
        ax.plot([0, 1.05], [0, 1.05], ls=":", lw=0.8, color="grey", label="gain = k (Bayes)")
        ax.axhline(1.0, lw=0.8, ls="--", color="#8c8c8c", label="gain = 1 (raw sum)")
        for params, col, mk, lab in ((("eye_sd",), C_NET, "o", "eye-spread levels"), (("eye_noise",), COLORS["eye"], "^", "eye-noise levels"),
                                     (("eye_wide", "eye_ecc"), "#8c8c8c", "s", "wide-range and eccentricity")):
            rr = [r for r in rows if r["param"] in params]
            x = [r["partials.eye_gain_k_observer"] for r in rr]; y = [r["partials.eye_gain_net_median"] for r in rr]
            ax.plot(x, y, mk, ms=PANEL_MS + 0.5, color=col, alpha=0.8, label=lab)
        # the points run the whole diagonal, corner to corner, and the dashed
        # line crosses the top: a five-row legend sits on data wherever it
        # goes. Two legends: the markers in headroom above
        # gain = 1, the two reference lines in the empty lower-right triangle.
        ax.set_xlim(-0.03, 1.08); ax.set_ylim(-0.03, 1.52)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        finish_panel(ax, "observer's eye gain k", "network's effective eye gain", "effective eye gain", None)
        handles, labels = ax.get_legend_handles_labels()
        ax.add_artist(ax.legend(handles[:2], labels[:2], fontsize=PANEL_FONT["legend"], loc="lower right",
                                handlelength=1.6, borderaxespad=0.4))
        ax.legend(handles[2:], labels[2:], fontsize=PANEL_FONT["legend"], loc="upper left", handlelength=1.6,
                  borderaxespad=0.4)

    def pD(ax):  # the opposite units' displacement index against 1 - k, causal vs twin
        panel_axes(ax)
        fr = json.loads((OUT / "levels" / "frames_by_k.json").read_text())
        groups = {}
        for r in fr:
            groups.setdefault((r["param"], r["level"]), []).append(r)

        def mean(key, recs):
            v = [r.get(key) for r in recs if r.get(key) is not None]
            return float(np.nanmean(v)) if v else np.nan

        def sd(key, recs):
            v = [r.get(key) for r in recs if r.get(key) is not None]
            return float(np.nanstd(v)) if len(v) > 1 else 0.0

        pts = {"eye_noise": [], "eye_sd": []}
        for (param, level), recs in sorted(groups.items()):
            if param in pts:
                pts[param].append((mean("expected_di", recs), mean("di_median_opposite", recs), sd("di_median_opposite", recs),
                                   mean("twin_di_median", recs), sd("twin_di_median", recs)))
        ax.plot([-0.05, 1.05], [-0.05, 1.05], ls=":", lw=0.8, color="grey", label="observer's frame, 1 − k")
        ax.axhline(1.0, lw=0.8, ls="--", color="#8c8c8c", label="retinal, 1")
        for i, (param, mk) in enumerate((("eye_sd", "o"), ("eye_noise", "^"))):
            P = np.array(pts[param])
            ax.errorbar(P[:, 0], P[:, 1], yerr=P[:, 2], fmt=mk, ms=PANEL_MS + 0.5, color=CLS["opposite"], capsize=1.5,
                        label="causal network" if i == 0 else None)
            ax.errorbar(P[:, 0], P[:, 3], yerr=P[:, 4], fmt=mk, ms=PANEL_MS + 0.5, color=C_TWIN, capsize=1.5, mfc="none",
                        label="always-fuse twin" if i == 0 else None)
        ax.set_xlim(-0.05, 1.08); ax.set_ylim(-0.1, 1.2)
        finish_panel(ax, "expected shift 1 − k", "displacement index (median)", "opposite units' frame", None)
        ax.legend(fontsize=6.5, loc="lower right", handlelength=1.4, borderaxespad=0.3)

    return manuscript_grid([pA, pB, pC, pD], ncols=2)


def main():
    apply_style()
    D = _load()
    out = manuscript_dir()
    figs = {f"{FIG_TRANSFORM}/{FIG_TRANSFORM}": fig_transformation_decision(D),
            f"{FIG_FRAME}/{FIG_FRAME}": fig_decision_frame(D)}
    paths = save_figures(figs, out, formats=("png", "tif", "svg"))
    for p in paths:
        print(" ", p)


if __name__ == "__main__":
    main()
