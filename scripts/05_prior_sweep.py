"""Stage 5 -- the cross-prior experiment (design SS9.3, satellites).

    python scripts/05_prior_sweep.py --priors 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9
    python scripts/05_prior_sweep.py --control pcommon1        # sigma_out source
    python scripts/05_prior_sweep.py --replot                  # redraw, reported priors only

The reported priors are 0.2 to 0.9 (PRIORS below). The stored sweep also has
p_common = 0.1; its rows are in sweep.json, but it is not reported: at that prior the posterior exceeds one half on 2 % of trials,
so the transition midpoint is an extrapolation rather than a disparity any
trial has. `--replot` therefore draws the reported priors only, unless
`--priors` names others.

Trains one network per value of p_common, changing ONLY the Bernoulli constant
-- same seed, same encoders, same sigma ranges, same architecture -- and asks
whether the causal weighting each network implements shifts with its prior in
the way Bayes says it must.

This is a parametric test of the Bayesian interpretation, not a demonstration
that the prior is discovered from nothing: the prior is of course present in
each network's training targets. What is non-trivial is that a network trained
only on four model-averaged numbers, with no explicit causal read-out, ends up
implementing a fusion-vs-segregation trade-off whose *quantitative* dependence
on the prior matches the analytical posterior. A disparity heuristic or any
fixed-weight scheme would not produce that dependence.

Writes:
    results/prior_sweep/sweep.json    per-prior statistics
    results/prior_sweep/curves.npz    per-prior weight-vs-disparity curves
    results/prior_sweep/figures/      the manuscript figure
"""

import argparse

import numpy as np

import _bootstrap  # noqa: F401

# The priors the paper reports (Fig. 6, Table 1). See the module docstring.
PRIORS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
from cmsi import analysis
from cmsi.data import make_dataset, subset
from cmsi.models import hidden_activations, predict, train
from cmsi.utils import load_config, load_json, run_dir, save_json, tweak
from cmsi.utils.paths import RESULTS

# Bin centres for the weight-vs-disparity curve. Deliberately COARSE near
# zero: there the two hypotheses nearly coincide, Delta collapses, and a narrow
# bin cannot identify a weight -- a fine grid there produces a spike that is an
# artefact of the estimator rather than anything the network does.
GRID = np.array([-30, -24, -19, -15, -12, -9, -6, -3.5, -1.5,
                 1.5, 3.5, 6, 9, 12, 15, 19, 24, 30], float)

# Guards on the per-bin weight (analysis.binned_weight: the mean of the
# per-trial implied weight in the bin, with its standard error).
#
# MIN_COUNT is a floor on how few trials a bin mean may rest on. It is
# deliberately low: at a high prior the far-disparity bins hold few trials,
# and dropping them on count alone punched holes in curves that were
# perfectly well measured. MAX_SE drops a bin whose mean is too uncertain to
# draw; the implied weight is read on every trial (the hybrid read has no
# blind spot at zero disparity), so on this grid it rarely fires.
MIN_COUNT = 25
MAX_SE = 0.05


def _on_grid(grid, centres, values):
    """Map per-bin values onto the full grid, NaN where the bin was dropped.

    Plotting on the full grid is what makes a dropped bin read as a GAP rather
    than as a straight line joining the two bins either side of it -- at high
    priors most far-disparity bins are too sparse to keep, and connecting
    across them invents a transition that was never measured.
    """
    import numpy as _np
    out = _np.full(len(grid), _np.nan)
    for c, v in zip(centres, values, strict=True):
        j = int(_np.argmin(_np.abs(_np.asarray(grid) - c)))
        out[j] = v
    return out


def one_prior(cfg, p, sig_out, n_trials, epochs, seed):
    """Train one network at prior p and return its cross-prior statistics."""
    c = tweak(cfg, p_common=float(p), n_trials=int(n_trials), epochs=int(epochs),
              seed=int(seed))
    d_full = make_dataset(c)
    model, history, splits = train(d_full, c, verbose=False)
    d = subset(d_full, splits["test"])
    names = d_full["target_names"]
    iv, ip = names.index("mu_vis"), names.index("mu_prop")
    pred = predict(model, d["X"])
    target = np.stack([d[k] for k in names], axis=1)

    dv = d["fused_mu"] - d["seg_vis_mu"]
    so = np.asarray(sig_out) if sig_out is not None \
        else analysis.sigma_out(pred, target)

    # the implied weight on every trial: the hybrid read of the visual
    # channel (analysis.hybrid_weight), nothing filtered
    ivv = names.index("var_vis")
    w_vis, _, _ = analysis.hybrid_weight(pred[:, ivv], d["fused_var"], d["seg_vis_var"], dv,
                                         pred[:, iv], d["seg_vis_mu"], so[iv], so[ivv])

    net_mid, net_k = analysis.transition_fit(np.abs(d["disparity"]), w_vis)
    opt_mid, opt_k = analysis.transition_fit(np.abs(d["disparity"]), d["post_c1"])

    reg_v = analysis.position_regression(pred[:, iv], d["seg_vis_mu"],
                                         d["fused_mu"], d["post_c1"])
    reg_p = analysis.position_regression(pred[:, ip], d["seg_prop_mu"],
                                         d["fused_mu"], d["post_c1"])
    vs = analysis.variance_signature(
        pred[:, names.index("var_vis")], d["post_c1"], d["fused_mu"],
        d["fused_var"], d["seg_vis_mu"], d["seg_vis_var"])
    rel = analysis.reliability_within_disparity(w_vis, d["post_c1"],
                                                np.abs(d["disparity"]))
    mc = analysis.model_comparison(pred[:, iv], d["post_c1"], d["fused_mu"],
                                   d["seg_vis_mu"])
    acts = hidden_activations(model, d["X"])
    dec = analysis.summarise(analysis.decode_by_layer(acts, d["post_c1"]))

    # curves for the figure: the per-bin mean of the implied weight, with
    # its standard error
    c_net, m_net, n_net, se_net = analysis.binned_weight(
        d["disparity"], w_vis, GRID, min_count=MIN_COUNT, max_se=MAX_SE)
    c_opt, m_opt, _ = analysis.mean_by_bin(d["disparity"], d["post_c1"], GRID)
    keep = np.ones(len(c_net), bool)
    stats = {
        "p_common": float(p),
        "n_test": int(len(pred)),
        "best_val": float(history["best_val"]),
        "realized_c1": float((d_full["C"] == 1).mean()),
        "midpoint_net": float(net_mid), "midpoint_opt": float(opt_mid),
        "sharpness_net": float(net_k), "sharpness_opt": float(opt_k),
        "posreg_slope_vis": reg_v["slope"], "posreg_ci_vis": reg_v["slope_ci95"],
        "posreg_slope_prop": reg_p["slope"], "posreg_ci_prop": reg_p["slope_ci95"],
        "hump_net": float(vs.get("hump_net", np.nan)),
        "hump_opt": float(vs.get("hump_analytical", np.nan)),
        "reliability_slope": float(rel["combined_slope"]),
        "reliability_se": float(rel["combined_se"]),
        "best_strategy": mc["best"],
        "rmse_averaging": mc["overall"]["averaging"],
        "rmse_selection": mc["overall"]["selection"],
        "rmse_fixed": mc["overall"]["fixed"],
        "decode_sil": dec.get("layer0"), "decode_msl": dec.get("layer1"),
        "accuracy_r2": [r["r2"] for r in analysis.accuracy(pred, target, names)],
    }
    curves = {"centres_net": GRID,
              "w_net": _on_grid(GRID, c_net[keep], m_net[keep]),
              "se_net": _on_grid(GRID, c_net[keep], se_net[keep]),
              "centres_opt": c_opt, "w_opt": m_opt,
              # per-trial arrays, so the figure can be redrawn without retraining
              "t_disparity": d["disparity"], "t_post": d["post_c1"],
              "t_w_vis": w_vis}
    return stats, curves


SUMMARY_KEYS = ("midpoint_net", "midpoint_opt", "posreg_slope_vis",
                "posreg_slope_prop", "hump_net", "hump_opt",
                "reliability_slope", "decode_msl", "decode_sil",
                "rmse_averaging", "sharpness_net", "sharpness_opt")


def aggregate(rows):
    """Collapse per-(prior, seed) rows to one row per prior, mean +- SEM.

    With several seeds the across-seed SEM is the uncertainty that matters for
    the figure: the within-run confidence interval on a regression slope says
    how well that ONE network's behaviour is pinned down, not how much the
    result would move if the network were retrained. Only the second answers
    "is the deviation from Bayes-optimal a property of the model or of the
    run?", which is the question the error bars on the figure are there for.
    """
    by_prior = {}
    for r in rows:
        by_prior.setdefault(r["p_common"], []).append(r)

    out = []
    for p in sorted(by_prior):
        group = by_prior[p]
        agg = {"p_common": p, "n_seeds": len(group),
               "seeds": sorted(r.get("seed", 0) for r in group)}
        for k in SUMMARY_KEYS:
            vals = np.array([r[k] for r in group if r.get(k) is not None], float)
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                agg[k], agg[k + "_sem"] = np.nan, np.nan
                continue
            agg[k] = float(vals.mean())
            agg[k + "_sem"] = (float(vals.std(ddof=1) / np.sqrt(vals.size))
                               if vals.size > 1 else 0.0)
        # keep the single-run CI when there is only one seed, so the figure can
        # still show an honest error bar in that case
        if len(group) == 1:
            agg["posreg_ci_vis"] = group[0]["posreg_ci_vis"]
            agg["posreg_ci_prop"] = group[0]["posreg_ci_prop"]
        else:
            s = agg["posreg_slope_vis"], agg["posreg_slope_vis_sem"]
            agg["posreg_ci_vis"] = [s[0] - 1.96 * s[1], s[0] + 1.96 * s[1]]
            s = agg["posreg_slope_prop"], agg["posreg_slope_prop_sem"]
            agg["posreg_ci_prop"] = [s[0] - 1.96 * s[1], s[0] + 1.96 * s[1]]
        strategies = {r["best_strategy"] for r in group}
        agg["best_strategy"] = (strategies.pop() if len(strategies) == 1
                                else "mixed:" + "/".join(sorted(strategies)))
        agg["accuracy_r2"] = np.mean([r["accuracy_r2"] for r in group],
                                     axis=0).tolist()
        out.append(agg)
    return out


def _write(out, args, rows, curves, agg):
    save_json({"config": args.config, "seeds": args.seeds, "n_trials": args.n,
               "epochs": args.epochs, "sigma_out_source": args.control,
               "rows": rows, "aggregated": agg}, out / "sweep.json")
    np.savez_compressed(out / "curves.npz", **curves)


def rebin(curves, min_count=MIN_COUNT, max_se=MAX_SE):
    """Recompute every stored weight-vs-disparity curve at new guard settings.

    `one_prior` saves the per-trial implied weight (t_w_vis) and disparity
    (t_disparity) next to the binned curve precisely so the binning can be
    redone later. This walks the stored curves, recomputes w_net and se_net
    from those arrays, and writes them back on the full grid -- which is
    what lets `--replot --min-count N` change how sparse a bin may be
    without touching the trained networks.

    Curves without per-trial weights (a sweep written before the hybrid
    read) are left exactly as they were, and said so.
    """
    keys = sorted({k.rsplit("_t_disparity", 1)[0]
                   for k in curves if k.endswith("_t_disparity")})
    for pre in keys:
        if f"{pre}_t_w_vis" not in curves:
            print(f"  {pre}: no per-trial implied weight stored; curve left as saved")
            continue
        c_net, m_net, _, se_net = analysis.binned_weight(
            curves[f"{pre}_t_disparity"], curves[f"{pre}_t_w_vis"], GRID,
            min_count=min_count, max_se=max_se)
        curves[f"{pre}_w_net"] = _on_grid(GRID, c_net, m_net)
        curves[f"{pre}_se_net"] = _on_grid(GRID, c_net, se_net)
    return curves


def draw(out, agg, curves):
    """The two figures, from aggregated rows + curve arrays. Separate from
    main() so `--replot` can restyle without retraining 27 networks."""
    from cmsi.viz import apply_style, save_figures
    from cmsi.viz.manuscript import manuscript_dir
    from cmsi.viz.prior_sweep import FOLDER, figure, hump_panel, manuscript_figure
    apply_style()
    figs = {"prior_sweep": figure(agg, curves),
            "variance_hump_vs_prior": hump_panel(agg).figure}
    # png to look at, tif for submission (PLOS: flattened RGB, LZW, 300 dpi),
    # svg to edit, pdf as a vector copy for the LaTeX draft
    save_figures(figs, out / "figures", formats=("png", "tif", "svg"))
    print(f"wrote {out/'figures'}/prior_sweep and variance_hump_vs_prior "
          f"(.png, .tif, .svg)")
    # and the manuscript version, on the standard panel, in its own folder
    mdir = manuscript_dir()
    save_figures({f"{FOLDER}/{FOLDER}": manuscript_figure(agg, curves)},
                 mdir, formats=("png", "tif", "svg"))
    print(f"wrote {mdir / FOLDER}/{FOLDER} (.png, .tif, .svg) and {mdir}/{FOLDER}.png")


def replot(min_count=None, max_se=None, priors=None):
    """Redraw from results/prior_sweep/sweep.json + curves.npz. Accepts both
    the current file layout (`aggregated`) and the single-seed one (`rows`).
    Only the priors in `priors` (default PRIORS, the reported set) are drawn;
    the stored file may hold more."""
    out = RESULTS / "prior_sweep"
    sweep = load_json(out / "sweep.json")
    agg = sweep.get("aggregated") or aggregate(sweep["rows"])
    wanted = {round(float(x), 2) for x in (PRIORS if priors is None else priors)}
    stored = sorted(round(float(r["p_common"]), 2) for r in agg)
    agg = [r for r in agg if round(float(r["p_common"]), 2) in wanted]
    skipped = sorted(set(stored) - wanted)
    curves = dict(np.load(out / "curves.npz"))
    n_seeds = max((r.get("n_seeds", 1) for r in agg), default=1)
    print(f"replotting {len(agg)} priors x {n_seeds} seed(s) from {out}"
          + (f" (stored but not drawn: {skipped})" if skipped else ""))
    if min_count is not None or max_se is not None:
        mc = MIN_COUNT if min_count is None else min_count
        ms = MAX_SE if max_se is None else max_se
        curves = rebin(curves, min_count=mc, max_se=ms)
        print(f"re-binned from the stored per-trial weights: min_count={mc}, max_se={ms}")
    draw(out, agg, curves)


def main(args):
    global MIN_COUNT, MAX_SE
    if getattr(args, "min_count", None) is not None:
        MIN_COUNT = args.min_count
    if getattr(args, "max_se", None) is not None:
        MAX_SE = args.max_se
    cfg = load_config(args.config)
    out = RESULTS / "prior_sweep"
    (out / "figures").mkdir(parents=True, exist_ok=True)

    sig_out = None
    if args.control:
        cm = load_json(run_dir(args.control, create=False) / "metrics.json")
        if "residual_std" in cm:
            sig_out = np.asarray(cm["residual_std"])
            print(f"sigma_out from '{args.control}': "
                  + ", ".join(f"{s:.3f}" for s in sig_out))
        else:
            print(f"warning: control '{args.control}' has no residual_std; "
                  f"each run will use its own residuals.")

    n_nets = len(args.priors) * len(args.seeds)
    print(f"{len(args.priors)} priors x {len(args.seeds)} seed(s) = "
          f"{n_nets} networks\n")

    rows, curves = [], {}
    for seed in args.seeds:
        print(f"--- seed {seed} ---", flush=True)
        for p in args.priors:
            s, c = one_prior(cfg, p, sig_out, args.n, args.epochs, seed)
            s["seed"] = int(seed)
            rows.append(s)
            # per-trial arrays only for the first seed -- they are the bulk of
            # the file and the curves panel needs one representative run
            keep_arrays = seed == args.seeds[0]
            for k, v in c.items():
                if k.startswith("t_") and not keep_arrays:
                    continue
                curves[f"s{seed}_p{p:.2f}_{k}"] = v
                if keep_arrays:
                    curves[f"p{p:.2f}_{k}"] = v          # back-compat alias
            print(f"  p_common {p:.2f}:  midpoint net {s['midpoint_net']:6.2f} "
                  f"vs opt {s['midpoint_opt']:6.2f} | posreg slope "
                  f"{s['posreg_slope_vis']:.3f} | hump {s['hump_net']:5.2f}",
                  flush=True)
        # write after every seed, so a long multi-seed run is never lost
        _write(out, args, rows, curves, aggregate(rows))
        print(f"  (saved {len(rows)} of {n_nets} networks)\n", flush=True)

    agg = aggregate(rows)
    _write(out, args, rows, curves, agg)
    print(f"wrote {out/'sweep.json'} and {out/'curves.npz'}")

    draw(out, agg, curves)
    if len(args.seeds) > 1:
        print(f"midpoint error bars over {len(args.seeds)} seeds: SEM in the model figure, "
              "the 95% confidence interval in the manuscript figure")
    else:
        print("single seed: error bars are the within-run 95% CI. Run with "
              "--seeds 0 1 2 to get across-seed error bars.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=None, help="base config (default flagship)")
    p.add_argument("--priors", type=float, nargs="+", default=None,
                   help=f"priors to train, or with --replot to draw "
                        f"(default {PRIORS})")
    p.add_argument("--n", type=int, default=50000)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--seeds", type=int, nargs="+", default=[0],
                   help="one network per (prior, seed); >1 seed gives "
                        "across-seed error bars on the figure")
    p.add_argument("--seed", type=int, default=None,
                   help="deprecated alias for --seeds with a single value")
    p.add_argument("--control", default="pcommon1",
                   help="run whose residual_std supplies sigma_out")
    p.add_argument("--replot", action="store_true",
                   help="only redraw the figures from the saved sweep.json "
                        "and curves.npz (no training)")
    p.add_argument("--min-count", type=int, default=None,
                   help=f"minimum trials for a disparity bin to be drawn "
                        f"(default {MIN_COUNT}); with --replot the curves are "
                        f"re-binned from the stored per-trial arrays")
    p.add_argument("--max-se", type=float, default=None,
                   help=f"drop a bin whose slope SE exceeds this "
                        f"(default {MAX_SE})")
    a = p.parse_args()
    if a.replot:
        replot(min_count=a.min_count, max_se=a.max_se, priors=a.priors)
        raise SystemExit(0)
    if a.priors is None:
        a.priors = list(PRIORS)
    if a.seed is not None:
        a.seeds = [a.seed]
    if a.config is None:
        from cmsi.utils.paths import CONFIGS
        a.config = str(CONFIGS / "flagship.yaml")
    main(a)
