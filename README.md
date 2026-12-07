# causal_integration

Code and figures for

> Farahmandi A, Blohm G. *Causal inference in scalable feedforward networks
> for multisensory integration across reference frames.*

A feedforward network is trained to report the position and the uncertainty
of a seen object and of the hand from three population-coded signals: vision
in retinal coordinates, proprioception of the hand in body coordinates, and
proprioception of eye orientation. On each trial the seen object either is
the hand or two differen objects. The question the
code answers is whether a network trained only to estimate the posiiton and uncertainityt of hand, based on
model-averaged estimates of a Bayesian observer, comes to weight fusion
against segregation by the posterior probability of a common cause, how that
weighting depends on the prior, and where in the network the causal decision is made.

## Setup

Python 3.10–3.13 and [Poetry](https://python-poetry.org/docs/#installation).

```bash
poetry install         
poetry run pytest     
```

`poetry install` creates `.venv/` inside the project and installs the exact
versions recorded in `poetry.lock`, which is committed for that reason.
Every command below runs as `poetry run python …`, or directly after
`poetry shell`; the `Makefile` wraps the common ones (`make` lists them).


## The pipeline

One configuration is one run. The stages write files, so any stage can be
rerun on its own, and `scripts/run_all.sh` chains them for a configuration
together with its forced-fused control network (called always-fuse twin in the code):

```bash
bash scripts/run_all.sh --config configs/main.yaml       # = make all
bash scripts/run_all.sh --config configs/main.yaml --quick
```

| stage | script | what it does | writes |
|---|---|---|---|
| 1 | `01_generate_data.py --config C --name D` | samples trials from the generative model, runs the analytical observer, encodes the measurements as Poisson population codes | `data/<D>.npz` (carries its config) |
| 2 | `02_train.py --data D --run R` | trains the network (`--seed k` changes the initialisation and the split, nothing else) | `results/<R>/model.pt`, `config.yaml` |
| 3 | `03_analyze.py --run R [--twin T] [--control pcommon1]` | compares the network with the observer on the stored test split: read-out accuracy, the implied fusion weight on every trial, transition fit, regressions, variance signature, model comparison, decoding, unit classes, lesions, RF shifts | `results/<R>/metrics.json`, `analysis.npz` |
| 4 | `04_figures.py --run R [--only model\|manuscript]` | every figure of the run, and the manuscript figures built from it | `results/<R>/figures/`, `results/manuscript/` |
| 5 | `05_prior_sweep.py --priors … --seeds …` | one network per prior per seed, the Bernoulli constant being the only difference; the midpoint of each network's transition against the analytical one | `results/prior_sweep/`, Fig. 6 |
| 7 | `07_eye_sweep.py --param eye_sd\|eye_mu` | one network per eye-position spread (or mean), the reference-frame transformation being the only difference | `results/eye_sweep/` |
| 8 | `08_behavioral.py [analysis] --run R` | the behavioral analyses of a trained run, read from its outputs alone: the relative bias against true disparity at two priors, the hand bias by inferred cause, the bias, one-cause share and spread on probe trials of fixed true disparities; no PyTorch needed | `results/<R>/figures/model/behavioral_analysis/`, Fig. 4 |

`06_implied_weight.py` draws the implied-weight figures of a
run at several reliability levels.

### Main analysis 

```bash

bash scripts/run_all.sh --config configs/main.yaml        # the main network, p = 0.5 

# produce the networks with different priors for control and assess the effect of priors:
bash scripts/run_all.sh --config configs/pcommon1.yaml
bash scripts/run_all.sh --config configs/pcommon0.yaml   
bash scripts/run_all.sh --config configs/pcommon03.yaml  
bash scripts/run_all.sh --config configs/pcommon07.yaml

# try larger variance for inputs to fair comparison with behavioral reports in figure 4 
bash scripts/run_all.sh --config configs/large_bias.yaml      # p = 0.9, (Fig. 4B, C)
bash scripts/run_all.sh --config configs/large_bias_p03.yaml  # the same at p = 0.3 and 0.5 (Fig. 4A)
bash scripts/run_all.sh --config configs/large_bias_p05.yaml
make sweep SEEDS="0 1 2"                         # nine priors x three seeds (Fig. 6, Table 1)
make neuronal RUN=flagship                       # the unit-level analyses of one network (the unit counts of Fig. 8I)
make seeds RUN=flagship N=100                    # the same over 100 seeds (trains 99 networks; Figs. 8, 9)

# the transformation analysis 
python scripts/transformation/train_levels.py --param eye_noise --levels 0.3 1 2 4 8 --seeds 0 1 2 --twin
make transformation            # run_stored (the main network and its 99 seeds), run_levels, manuscript_figures
```

## The figures

Every manuscript figure is a folder under `results/manuscript/` named as the
paper numbers it, holding the composed figure under the same name as `.png`
(300 dpi), `.tif` (flattened RGB, LZW) and `.svg` (text kept as text), its
panels as `A_…`, `B_…`, and a flat copy of the png beside the folder, so
`results/manuscript/*.png` is the set the code draws for the paper (Fig. 4 is
drawn into `results/manuscript_large_bias/`, see below). All of them are drawn
on one standard (`src/cmsi/viz/manuscript.py`: fixed cells of 2.5 × 2.5,
3.75 × 2.5 and 7.5 × 2.5 in with absolute margins, 8/9-pt text, 12-pt panel
letters, the PLOS ONE specification of `viz/style.py`), and that file is the
one place a figure is numbered (`FIG_*`). The versions finished by hand for
the paper are in `results/final figures/`.

| figure | folder | made by |
|---|---|---|
| 1 | `fig1_task_model_network` | drawn by hand (task, generative model, encoding, network); stored here only |
| 2 | `fig2_output_scatter` | `04_figures.py --run flagship --only manuscript` |
| 3 | `fig3_fusion_weight` | `04_figures.py` (panels A and B) |
| 4 | `fig4_bias_disparity` | `scripts/08_behavioral.py fig4 --run large_bias` (three panels: A the relative bias against true disparity, as in Körding et al. 2007, Fig. 2e, on probe trials of fixed true positions, at two priors (p_common 0.3, 0.5) of the run's configuration (`bias-disparity`; for the paper `large_bias_p03` and `large_bias_p05`); B the hand bias against the signed true disparity on probe trials, as in Dokka et al. 2019, Fig. 1F (panel B of `dokka-probe`); C the hand bias by the cause the network inferred, as in Dokka et al. 2019, Fig. 4C, and Rideaux et al. 2021, Fig. 2D-E (`decision-bias`)); written to `results/manuscript_large_bias/` |
| 5 | `fig5_variance_analysis` | `04_figures.py` |
| 6 | `fig6_prior_sweep` | `05_prior_sweep.py` (`--replot` redraws from the stored sweep) |
| 7 | `fig7_decoding_rf_shift` | `04_figures.py` (three panels: A the causal posterior decoded from each hidden layer, beside the always-fuse twin; B and C the RF shift gains of the MSL and of the SIL units, on the same axes, from the arrays `03_analyze.py` stores; the paper arranges them as A the SIL, B the MSL, C the decoding) |
| 8 | `fig8_units_seeds` | `scripts/neuronal/seeds.py units` |
| 9 | `fig9_lesion_seeds` | `scripts/neuronal/seeds.py lesion` |
| 10 | `fig10_transformation_decision` | `scripts/transformation/manuscript_figures.py` |


### Manuscript figures

The figures are made per run (a trained config,
`results/<run>/`), by different scripts. For the paper, `<run>` is `main`, except Fig. 4, which is drawn with `--run large_bias`.

If the config is not trained yet, run the pipeline first (it trains, analyses
and already draws Figs. 2, 3, 5 and 7):

```bash
bash scripts/run_all.sh --config configs/<run>.yaml
```

Figures that depend on one run:

```bash
python scripts/04_figures.py --run <run> --only manuscript            # Figs. 2, 3, 5, 7
python scripts/08_behavioral.py fig4 --run <run>                      # Fig. 4 (runs bias-disparity, decision-bias, dokka-probe)
python scripts/neuronal/run.py units r5 --run <run>                   # figS_units_network, figS_lesion_networks, the unit counts of Fig. 8I (a few minutes)
python scripts/neuronal/seeds.py units  --run <run>                   # Fig. 8
python scripts/neuronal/seeds.py lesion --run <run>                   # Fig. 9
python scripts/neuronal/seeds.py patterns --run <run>                 # figS_mixed_patterns
```

- `python scripts/08_behavioral.py --run <run>` without an analysis name runs
  all of its analyses (decision-bias, dokka-probe, bias-disparity, fig4)
- The `seeds.py` figures need the 100 seeds of the run. They are drawn from
  the stored numbers. For a run that has no seeds yet,
  `make seeds RUN=<run> N=100` trains and analyses them first (hours).

Figures that do not belong to one run (no `--run`):

```bash
python scripts/05_prior_sweep.py --replot                  # Fig. 6, from the stored sweep
python scripts/transformation/manuscript_figures.py        # Fig. 10, 
```

One model figure that is not a manuscript figure compares the network with
Dokka et al. (2019, Fig. 1E-G) on probe trials of fixed true disparities:

```bash
python scripts/08_behavioral.py dokka-probe --run <run>   # results/<run>/figures/model/behavioral_analysis/dokka_probe/
```

## Configurations

`configs/main.yaml` is the main network (p_common = 0.5; a hand prior of
sd 10 deg, an eye-position prior of sd 9 deg, narrow per-trial noise ranges,
three populations of 76 Poisson units, two sigmoid layers of 64, a linear
read-out of four units). Its run is called `flagship` (`run_all.sh` names it
so), the name every analysis script uses for the main network.
`pcommon0.yaml`, `pcommon03.yaml`, `pcommon07.yaml` and `pcommon1.yaml` are
the same file with only the Bernoulli constant changed relted to prior probability of common source.  `main_rprop.yaml` is the main
network trained with Rprop instead of Adam. The results were consistant. 

## Tests

```bash
make test        # 107 property tests
```

They state what must hold for any correct implementation rather than pin
numbers: the Bayes factor falls with disparity, the posterior is monotone in
it, model averaging reaches the fused estimate at p = 1 and the segregated one
at p = 0, the closed-form observer matches a numerical integration of the
full posterior, the observer never sees the true sources, a reloaded
checkpoint predicts identically, and every manuscript figure is on the
standard (cell size, margins, font set) with its name taken from the registry.

## From a notebook

```python
import sys;

sys.path.insert(0, "src")
from cmsi.utils import load_config
from cmsi.data import make_dataset, subset
from cmsi.models import train, predict
from cmsi import analysis

cfg = load_config("configs/main.yaml")
d = make_dataset(cfg, n=20000)
model, history, splits = train(d, cfg)
test = subset(d, splits["test"])
pred = predict(model, test["X"])
analysis.print_accuracy(analysis.accuracy(pred, test["Y"], d["target_names"]))
```

`d["post_c1"]` is the trial-wise posterior p(C = 1 | x); `cfg["generative"]["p_common"]`
is the prior. `tweak(cfg, p_common=0.8, epochs=100)` copies a configuration
with values replaced, wherever the key lives.

## Citation

If you use this code, please cite the paper above.
