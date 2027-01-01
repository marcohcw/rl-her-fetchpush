# How much physical error can goal-relabelling augmentation tolerate? (BIOE70077 coursework)

## Coursework task

Copying a real transition and giving it a new goal (TranslateGoal) makes DDPG learn a pushing task faster, as long as
the copies are physically exact. **How much physical error can this augmentation tolerate before it stops helping,
through which part of the learning update does the error act, and can a simple contact rule remove the harm?**

## Source paper and code

- Paper: N. E. Corrado and J. P. Hanna, "Understanding when Dynamics-Invariant Data Augmentations Benefit Model-free
  Reinforcement Learning Updates", ICLR 2024, [arXiv:2310.17786](https://arxiv.org/abs/2310.17786).
- Code: [Badger-RL/UnderstandingDataAugmentationForRL](https://github.com/Badger-RL/UnderstandingDataAugmentationForRL),
  commit `7997192`; their [panda-gym fork](https://github.com/NicholasCorrado/panda-gym), branch `sb3`, commit `3fed800`;
  Stable-Baselines3, commit `5ef10c8`.

## What is inherited and what is new

| Inherited, unchanged apart from compatibility fixes (`repro.patch`) | Added in this project (`noisy_aug.patch`) |
|---|---|
| DDPG, replay buffers, training and evaluation loop | `NoisyTranslateGoal`: a known Gaussian error in the block's next position in every copy |
| `TranslateGoal` augmentation | Ablations: error in the reward only, in the next state only, on push outcomes only |
| PandaPush-v3 environment | Locality correction: resets resting blocks that the gripper could not have reached |
| | Controls: error on resting blocks only, on a matched share of random copies, and exact duplicates |
| | Location tests: error only on resting blocks out of the gripper's reach, or only on resting blocks near it |
| | Variants of the error: four copies per transition, velocity changed to match the shift, one constant shift per run, next state shifted only where the success label would flip |
| | Experiment design, runs, statistics and figures |
| | Two small additions that change no result of the paper: read-only diagnostics (`actor_stats.patch`) and the success tolerance as an option (`panda_gym.patch`) |

## Where things are

| Path | What it holds |
|---|---|
| `external/corrado2024/` | Patches, the configuration of every condition (`runs.txt`), `setup.sh`, `launch.py`, the figure and test script, offline checks, `HYPOTHESES.md` (what was fixed when) and the pre-registrations of rounds 8-15. Its own [README](external/corrado2024/README.md) has the details. |
| `results/corrado2024/` | Raw evaluation logs of every run (`evaluations.npz`, `monitor.csv`), by task, condition and seed, and the training logs of each session. |
| `figures/paper/` | Figures and tables made from those logs, and `paper_numbers.txt` with the tests and intervals quoted in the paper. |
| `kaggle_corrado2024.ipynb`, `automation/` | The Kaggle notebook that ran the sessions, and the scheduler that launched them. |
| `archive/` | An earlier, abandoned study (SAC/TQC with HER on FetchPush). Not used by the paper. |

## Regenerate every figure and test from the raw logs

Two to three minutes on a laptop:

```bash
git clone https://github.com/marcohcw/rl-her-fetchpush.git && cd rl-her-fetchpush
pip install -r requirements.txt
python external/corrado2024/make_paper_figures.py results/corrado2024 figures/paper
python external/corrado2024/controls.py results/corrado2024 figures/paper
```

| In the paper | File in `figures/paper/` |
|---|---|
| Fig. 1, 2, 3, 4 | `fig1_reproduction`, `fig2_dose_response`, `fig3_mechanism`, `fig4_controls` (`.svg`, `.png`) |
| Table II | `table1_results.csv`; `controls.csv` for the controls, the variants of the error and the column "New seeds" |
| Table III, and every other test | `table6_tests.csv`, `paper_numbers.txt`; the pre-registered controls and everything on new seeds: `controls_tests.csv`, `controls.txt` |

The other files there are supplementary. 56 of the 433 runs were small pilots with other goal tolerances, another update ratio or
PandaSlide (`table5_pilots.csv`); the paper does not use them. `results/` also holds runs of registered rounds that were not finished when the paper was written. The scripts leave them out:

| Round (`PREREGISTRATION_round<N>.md`) | What it tests |
|---|---|
| 8 (rest of it) | PandaSlide with 10 seeds; three more seeds with twice the real data |
| 9, 13 | copies whose error comes from a learned dynamics model |
| 12 | dropping the copies that the correction would reset |

The simulator checks quoted in the paper (how often labels flip, how often the correction is wrong, chance level) and the
errors of the learned models are in `external/corrado2024/offline/`. To repeat them after `setup.sh` (below), which also
installs what they need except scikit-learn:

```bash
uv pip install -p work/venv/bin/python "scikit-learn<1.6" "numpy<1.24" "scipy<1.12"     # keeps the versions of setup.sh
PY=$PWD/work/venv/bin/python
cd external/corrado2024/offline
$PY physics_checks.py ../../../work/panda-gym physics_checks_result.txt          # about 3 minutes
$PY train_dynamics_models.py ../../../work/panda-gym out                         # model_error_fork.csv, about 7 minutes
$PY train_prob_dynamics_models.py ../../../work/panda-gym out                    # model_error_prob_fork.csv
```

## Install the training environment

Linux with Python 3.11 (the script installs it with `uv`). It clones the source code at the commits above, applies the
patches and installs the packages. `exact` installs the versions listed in `external/corrado2024/requirements-train.txt`:

```bash
bash external/corrado2024/setup.sh work exact
```

The Kaggle sessions ran the script without `exact`: Stable-Baselines3, gym, gymnasium, panda-gym and the source code were
fixed as above, numpy, scipy, pandas and matplotlib had upper limits, and torch and pybullet were the newest versions in
December 2026.

There is no dataset to download: all data come from the PyBullet simulator.

## Train

Every condition uses the same settings and differs only in its line in `external/corrado2024/runs.txt`. Seeds 0-9
(0-6 for twice the real data; also 10-19 for `no_da`, `translate_goal`, `r10_a1`, `s10_a1`, `m10_a1`, `m25_a1`, `l10_a1`, `l25_a1`), 400,000 environment steps, tested every 10,000 steps on 80 episodes. Give
`--steps 400000`, because the launcher's default is the source paper's 600,000, and `--max-hours`, because it otherwise stops
all runs after 11 hours (the limit of a Kaggle session). Twenty runs, four at a time, take about 21 hours on 4 cores.

```bash
# the two baselines: no augmentation, and exact TranslateGoal
python external/corrado2024/launch.py --work work --names no_da translate_goal --seeds 0 1 2 3 4 5 6 7 8 9 --steps 400000 --parallel 4 --max-hours 48

# a 1 cm error on every copy, and the same error followed by the locality correction
python external/corrado2024/launch.py --work work --names n10_a1 l10_a1 --seeds 0 1 2 3 4 5 6 7 8 9 --steps 400000 --parallel 4 --max-hours 48

# a quick check that everything runs (a few minutes)
python external/corrado2024/launch.py --work work --names l10_a1 --seeds 0 --steps 12000 --parallel 1
```

Results go to `work/results/PandaPush-v3/<name>/ddpg/run_<seed>/`. To plot a few conditions of your own:

```bash
python external/corrado2024/plot.py work/results --out my_plot
```

Once every condition below has runs, `make_paper_figures.py work/results <folder>` makes Fig. 1-3 with their tables and tests, and
`controls.py work/results <folder>` makes Fig. 4 and the control tests.

| Condition in the paper | Name in `runs.txt` |
|---|---|
| no augmentation (x1), x2 policy data, exact TranslateGoal | `no_da`, `x2_policy`, `translate_goal` (`x2_policy` doubles the environment steps by itself; our runs of it used `--steps 600000` and were longer than the comparison point) |
| error on every copy, σ = 0.2, 0.3, 0.5, 1, 2.5 cm | `n02_a1`, `n03_a1`, `n05_a1`, `n10_a1`, `n25_a1` |
| 1 cm error in the reward only, next state only | `r10_a1`, `s10_a1` |
| pushes only, 1 and 2.5 cm | `m10_a1`, `m25_a1` |
| corrected, 1 and 2.5 cm | `l10_a1`, `l25_a1` |
| resting only, 1 and 2.5 cm | `rs10_a1`, `rs25_a1` |
| random copies, share as pushes only / as corrected | `qp10_a1`, `qp25_a1` / `ql10_a1`, `ql25_a1` |
| exact duplicates | `cp_a1` |
| error out of reach only, near the gripper only | `f10_a1`, `f25_a1`, `nr10_a1` |
| four copies per transition, exact and 1 cm | `tg_n4`, `n10_n4` |
| velocity-matched error, constant shift of 0.25 and 0.38 cm, label-flip error | `v10_a1`, `b02_a1`, `b03_a1`, `fs10_a1` |

**Hyperparameters:** 3 layers of 256 units for actor and critic, Adam with learning rate 1e-3, γ = 0.95, target update
rate 0.05, 256 real and 256 augmented transitions per update, one update per 2 steps after the first 1,000, buffer of 1e6,
action noise 0.2, random action probability 0.3.

**Runtime:** 4.3 hours per run on average on a Kaggle CPU machine (4 virtual cores, two runs at a time, no GPU); about
1,770 run-hours for the 416 runs with timing logs, pilots included.

## Known limitations

- One task, one algorithm, simulation only. The error is random and ignores the state, unlike that of a real model.
- Training is a third shorter than in the source paper, so results are about how fast agents learn.
- A seed fixes the network, the exploration noise and the replay sampling, but not the environment, which the source code
  reseeds at every reset. Re-running a seed gives a different run from the same distribution, not the same curve.
- With 10 seeds per condition, intervals are wide. The controls that separate *which* copies are wrong from *how many*
  (`external/corrado2024/PREREGISTRATION_round10.md`) settle this for the correction, but not for pushes-only error. A repeat
  of the comparison conditions on seeds 10-19 gave the same result; the control runs themselves were not repeated.
- Whether the error acts mainly through the stored next state or the reward (H1) is not settled. A registered repeat gave the
  same counts, but its test misses significance after correction (`external/corrado2024/PREREGISTRATION_round14.md`).

## Generative AI and collaboration

Claude (Opus 5.5 and 5.6, Anthropic, https://claude.ai) was used to search the literature, fix and run the code, design the
experiments, analyse the results, make the figures, and draft and review the text. Through Claude, the Claude Science
plugin (Anthropic) was used for analysis and figures, and the Lacuna Research connector (Tiptree Systems) for literature
search. A GitHub Actions workflow, written with Claude, launched the Kaggle runs. Every reported result comes from logged
runs in this repository.

*To complete before submission: what the author did, and any collaboration with other students.*

## Licences

The code written for this project is under the MIT licence (`LICENSE`). Stable-Baselines3 and panda-gym are also MIT. The
source paper's repository carries no licence file, so its code is not copied here: `setup.sh` downloads it from the
authors, and this repository holds only patches to it. If you use this work, please cite Corrado and Hanna (2024).
