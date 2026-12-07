"""
Generative model + the analytical Bayesian observer (Kording et al. 2007).

"""

import numpy as np
from scipy.special import expit


# --------------------------------------------------------------------------- #
# Sampling
# --------------------------------------------------------------------------- #
def _draw_trials(n, gen, rng):

    # creates an array named C containing 500 random elements consisting of either 1 or 2, based on a 50 / 50 probability.\
    C = np.where(rng.random(n) < gen["p_common"], 1, 2)

    sigma0 = np.sqrt(gen["sigma0_sq"])
    shared = rng.normal(gen["mu0"], sigma0, n)
    s_vis = np.where(C == 1, shared, rng.normal(gen["mu0"], sigma0, n))
    s_prop = np.where(C == 1, shared, rng.normal(gen["mu0"], sigma0, n))

    eye = rng.normal(gen["eye_mu"], np.sqrt(gen["eye_sigma_sq"]), n)
    sig2_vis = rng.uniform(*gen["sigma2_vis_range"], n)
    sig2_prop = rng.uniform(*gen["sigma2_prop_range"], n)
    sig2_eye = rng.uniform(*gen["sigma2_eye_range"], n)

    retinal = s_vis - eye
    return {
        "C": C, "s_vis": s_vis, "s_prop": s_prop, "eye": eye, "retinal": retinal,
        "sig2_vis": sig2_vis, "sig2_prop": sig2_prop, "sig2_eye": sig2_eye,
        "x_vis": rng.normal(retinal, np.sqrt(sig2_vis)),
        "x_eye": rng.normal(eye, np.sqrt(sig2_eye)),
        "x_prop": rng.normal(s_prop, np.sqrt(sig2_prop)),
    }


def sample_trials(n, gen, rng, contain=None):
    """Sample latents and render noisy measurements. `gen` is cfg["generative"].
    """
    d = _draw_trials(n, gen, rng)
    if contain is None:
        d["rejection_rate"] = np.array([0.0])
        return d

    lo, hi = contain
    n_rejected, n_drawn = 0, n
    for _ in range(100):                       # safety cap; never reached in practice
        bad = (d["x_vis"] < lo) | (d["x_vis"] > hi)
        if not bad.any():
            break
        n_rejected += int(bad.sum())
        n_drawn += int(bad.sum())
        redraw = _draw_trials(int(bad.sum()), gen, rng)
        for key, value in redraw.items():
            d[key][bad] = value
    else:
        raise RuntimeError("containment resampling did not converge -- "
                           "the bounds exclude too much of the x_vis distribution")
    d["rejection_rate"] = np.array([n_rejected / n_drawn])
    return d


def containment_bounds(enc, n_widths=2.0):
    """(lo, hi) for x_vis: the encoded visual field pulled in by n_widths*rf_width.

    """
    lo, hi = enc["visual_field"]
    margin = n_widths * enc["rf_width"]
    if hi - margin <= lo + margin:
        raise ValueError("visual_field too narrow for the containment margin")
    return lo + margin, hi - margin


# --------------------------------------------------------------------------- #
# The observer, one step per function
# --------------------------------------------------------------------------- #
def to_body_frame(x_vis, x_eye, sig2_vis, sig2_eye, eye_mu, eye_sigma_sq):
    """Retinal visual measurement -> body frame (
    """
    prior_precision = 0.0 if np.isinf(eye_sigma_sq) else 1.0 / eye_sigma_sq
    var_eye = 1.0 / (1.0 / sig2_eye + prior_precision)
    k = var_eye / sig2_eye
    eye_hat = k * x_eye + (1.0 - k) * eye_mu
    return x_vis + eye_hat, sig2_vis + var_eye


def single_cue_posterior(x, var, mu0, sigma0_sq):
    """One cue + prior: the C=2 'segregated' estimate (Eq. 11)."""
    precision = 1 / var + 1 / sigma0_sq
    mu = (x / var + mu0 / sigma0_sq) / precision
    return mu, 1 / precision


def fused_posterior(x_vis_body, var_vis_body, x_prop, var_prop, mu0, sigma0_sq):
    """Both cues + prior, assuming one shared source: the C=1 estimate (Eq. 12)."""
    precision = 1 / var_vis_body + 1 / var_prop + 1 / sigma0_sq
    mu = (x_vis_body / var_vis_body + x_prop / var_prop + mu0 / sigma0_sq) / precision
    return mu, 1 / precision


def log_bayes_factor(x_vis_body, var_vis_body, x_prop, var_prop, mu0, sigma0_sq):
    """log p(x|C=1) - log p(x|C=2),
    """
    sv, sp, s0 = var_vis_body, var_prop, sigma0_sq

    # C=1: marginalise the single shared source over the prior.
    sigma_c = sv * sp + sv * s0 + sp * s0
    e1 = ((x_vis_body - x_prop) ** 2 * s0
          + (x_vis_body - mu0) ** 2 * sp
          + (x_prop - mu0) ** 2 * sv) / sigma_c
    log_c1 = -0.5 * np.log(sigma_c) - 0.5 * e1

    # C=2: two independent cues, each marginalised over its own prior.
    v_vis, v_prop = sv + s0, sp + s0
    e2 = (x_vis_body - mu0) ** 2 / v_vis + (x_prop - mu0) ** 2 / v_prop
    log_c2 = -0.5 * np.log(v_vis * v_prop) - 0.5 * e2

    return log_c1 - log_c2   # the shared -log(2*pi) cancels


def common_cause_posterior(log_bf, p_common):
    """p(C=1|x) = logistic(log_bf + logit(prior)). Monotone in log_bf."""
    pc = np.clip(p_common, 1e-12, 1 - 1e-12)
    return expit(log_bf + np.log(pc) - np.log1p(-pc))


def model_average(p, fused_mu, fused_var, seg_mu, seg_var):
    """Mix the C=1 and C=2 estimates by p(C=1) (Eqs. 9/10).

    Mean = mixture mean; variance = mixture variance (law of total variance),
    which is why it stays large when the two components disagree.
    """
    mu = p * fused_mu + (1 - p) * seg_mu
    second = p * (fused_var + fused_mu ** 2) + (1 - p) * (seg_var + seg_mu ** 2)
    return mu, second - mu ** 2


def observer(d, gen):
    """Run the whole observer on a trial dict; returns the keys it computes.

    """
    x_vis_body, var_vis_body = to_body_frame(
        d["x_vis"], d["x_eye"], d["sig2_vis"], d["sig2_eye"],
        gen["eye_mu"], gen["eye_sigma_sq"],
    )
    mu0, s0 = gen["mu0"], gen["sigma0_sq"]

    seg_vis_mu, seg_vis_var = single_cue_posterior(x_vis_body, var_vis_body, mu0, s0)
    seg_prop_mu, seg_prop_var = single_cue_posterior(d["x_prop"], d["sig2_prop"], mu0, s0)
    fused_mu, fused_var = fused_posterior(
        x_vis_body, var_vis_body, d["x_prop"], d["sig2_prop"], mu0, s0
    )

    log_bf = log_bayes_factor(
        x_vis_body, var_vis_body, d["x_prop"], d["sig2_prop"], mu0, s0
    )
    p = common_cause_posterior(log_bf, gen["p_common"])

    mu_vis, var_vis = model_average(p, fused_mu, fused_var, seg_vis_mu, seg_vis_var)
    mu_prop, var_prop = model_average(p, fused_mu, fused_var, seg_prop_mu, seg_prop_var)

    return {
        # the four supervised targets
        "mu_vis": mu_vis, "var_vis": var_vis, "mu_prop": mu_prop, "var_prop": var_prop,
        "x_vis_body": x_vis_body, "var_vis_body": var_vis_body,
        "disparity": x_vis_body - d["x_prop"],
        "seg_vis_mu": seg_vis_mu, "seg_vis_var": seg_vis_var,
        "seg_prop_mu": seg_prop_mu, "seg_prop_var": seg_prop_var,
        "fused_mu": fused_mu, "fused_var": fused_var,
        "log_bf": log_bf, "post_c1": p,
    }
