# Reproducing Corrado & Hanna (ICLR 2024) on PandaPush-v3

Paper: N. E. Corrado and J. P. Hanna, "Understanding when Dynamics-Invariant Data Augmentations Benefit
Model-Free Reinforcement Learning Updates", ICLR 2024. arXiv:2310.17786.
Code: https://github.com/Badger-RL/UnderstandingDataAugmentationForRL (commit 7997192, 14 Apr 2024).

## What we reproduce

Figure 3 (benchmark), Push panel: DDPG with
- `no_da`: no extra data,
- `translate_goal`: one augmented transition per real one (TranslateGoal, update ratio α = 1),
- `x2_policy`: twice as much real data between updates (`--data-factor 2`),

600k environment steps (we stop at 400k to afford 10 seeds per condition: `launch.py --steps 400000`), evaluation every 10k steps over 80 episodes, IQM over seeds with a 95 % bootstrap band.
Paper's result: TranslateGoal roughly doubles data efficiency over no extra data; extra real data matches or beats it.

## Their code does not run as published; what we changed

| Problem | Fix |
|---|---|
| No dependency versions; the `stable-baselines3` submodule points at 1.6.1a0 (Jul 2022), but the code imports `BaseAlgorithmSelf`, which existed only Sep-Nov 2022 | SB3 at upstream commit `5ef10c8` (17 Oct 2022) |
| `np.bool` (removed in numpy 1.24) | `numpy<1.24`, hence Python 3.11 in its own venv |
| `my_gym` imports `dm_control` (only for MuJoCo tasks we don't use) | patch drops that block |
| panda-gym fork uses the gymnasium API; SB3 1.x + gym 0.25 call `env.seed()` and expect `reset() -> obs` | `gym_compat.py` shim (`OldGymAPI` wrapper) in `train.py` |
| install script is for their cluster | `setup.sh` |

All fixes are in `repro.patch`; `setup.sh` fixes the versions that matter (with `exact`, all of them). Tested on Linux with Python 3.11 and torch 2.15 (CPU, December 2026) and, for the `exact` list, torch 2.5.1:
about 85 env steps/s per run on one core.

## Files

- `setup.sh` - installs everything into `<work>/venv`, clones their code + panda-gym fork at fixed commits, applies the patch
- `runs.txt` - the experiments (their arguments)
- `launch.py` - runs experiments x seeds in parallel, with a time limit
- `plot.py` - IQM + bootstrap figure, like the paper
- `controls.py` - the pre-registered tests of rounds 8 (Push part), 10, 11, 14 and 15, everything on new seeds, and Fig. 4
- `make_paper_figures.py` - regenerates Fig. 1-3 and the other tables of the paper, and `paper_numbers.txt` with every test,
  interval and count quoted in it, from `results/corrado2024/`:
  `python external/corrado2024/make_paper_figures.py results/corrado2024 figures/paper` (about 15 s on a laptop CPU)
- `../../kaggle_corrado2024.ipynb` - the Kaggle notebook (sessions R1-R154; `../../automation/` launches them)
- `PREREGISTRATION_round8.md` ... `PREREGISTRATION_round15.md` - scoring, tests and predictions fixed before rounds 8-15 ran
- `HYPOTHESES.md` - when each hypothesis, criterion and test of the paper was fixed, with commits and run times
- `actor_stats.patch` - read-only diagnostics printed every 20,000 steps (actor saturation, dependence of Q on the action)
- `offline/` - simulator checks (`physics_checks.py`), learned dynamics ensembles (`train_dynamics_models.py`, deterministic;
  `train_prob_dynamics_models.py`, Gaussian and sampled), tests of every augmentation class (`test_augmentations.py`),
  and the models' error on transitions unlike their training data (`shifted_error.py`, `model_error_shifted.csv`)
- `models/` - the learned dynamics models used by `model_translate_goal` (round 9); `setup.sh` copies them into their code
- `offline/train_dynamics_models.py` - collects transitions in the panda-gym fork, trains those models, writes
  `offline/model_error_fork.csv` (where each model's errors fall); `offline/test_augmentations.py` - unit test of every
  augmentation class on real transitions (no torch needed); `offline/physics_checks.py` - recomputes the simulator-check,
  label-flip and chance numbers quoted in the paper (`offline/physics_checks_result.txt`)

## Known differences from the paper

- 10 seeds (0-9) per condition, as in the paper, except x2 policy data (seeds 0-6). Eight conditions were repeated on seeds 10-19.
- `commands.txt` in their repo has no line for Figure 3; our arguments follow the paper's text (α = 1, m = 1).
- Their replay-ratio commands do not set random action probability 0, which the paper's Table 2 note says the
  β experiments use: check before reproducing Figure 6.

## Contribution: noisy augmentation (`noisy_aug.patch`)

`NoisyTranslateGoal` is TranslateGoal whose augmented copies carry a known physical error: the block's next x and y
position in each copy is shifted by Gaussian noise with std `sigma` (metres), and the reward is recomputed from that
wrong position. `sigma = 0` is exactly TranslateGoal. Arms in `runs.txt`: `n10/n25/n50` = sigma 1 / 2.5 / 5 cm,
`_a1` / `_a05` = update ratio alpha 1 / 0.5 (`tg_a05` = sigma 0 at alpha 0.5). Kaggle sessions C and D run them.
Tested here: with sigma 2.5 cm the block's next x/y moves by 1.8 cm on average per axis, z is untouched, and the
recomputed reward matches the shifted position.

## What a seed fixes

`--seed` fixes the network initialisation, the exploration noise and the replay sampling. It does not fix the environment:
the panda-gym fork draws a new entropy seed at every unseeded reset (`envs/core.py`, `reset`), and random exploration
actions come from an unseeded action space. Re-running a seed therefore gives a different run from the same distribution,
not the same curve. The raw logs of every run are in `results/corrado2024/`, and the figures are regenerated from them.
