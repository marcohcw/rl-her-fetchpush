# Approximately valid goal-relabelling augmentation on PandaPush (BIOE70077 coursework)

This repository holds the code, runs and analysis for a study of what happens to dynamics-invariant data
augmentation when its synthetic transitions are only approximately valid. It reproduces the PandaPush-v3 result of
Corrado & Hanna (ICLR 2024, arXiv:2310.17786) and then adds controlled physical error to the augmented copies
(NoisyTranslateGoal), channel ablations (reward only, next state only, push outcomes only) and a
locality-consistency correction.

## Where things are

| Path | What it holds |
|---|---|
| `external/corrado2024/` | The reproduction kit and everything the paper reports: patches to the authors' code, the new augmentations (`noisy_aug.patch`), every condition (`runs.txt`), the launcher, the figure and table script, offline checks and the pre-registrations of rounds 8-14. Start with `external/corrado2024/README.md`. |
| `results/corrado2024/` | Raw evaluation logs (`evaluations.npz`, `monitor.csv`) of every run, by task, condition and seed. |
| `figures/paper/` | Figures and tables regenerated from those logs, and `paper_numbers.txt` with every test, interval and count quoted in the paper. |
| `kaggle_corrado2024.ipynb` | The Kaggle notebook that ran the sessions (R1 onwards). |
| `automation/` | The GitHub Actions scheduler that launches Kaggle sessions from `queue.txt` and records them in `state.json`. |

## Reproduce the figures and tables

```bash
pip install numpy scipy matplotlib
python external/corrado2024/make_paper_figures.py results/corrado2024 figures/paper
```

The main analysis uses seeds 0-9 (0-6 for twice the real data). Runs of the pre-registered round-8 replication are
kept out of the paper's tables until that round is complete; set `INCLUDE_ROUND8=1` to include them.

## Re-run the experiments

`external/corrado2024/setup.sh` installs the pinned environment, clones the authors' code and panda-gym fork at fixed
commits and applies the patches; `external/corrado2024/launch.py` runs conditions from `runs.txt` (see the kit's README).

## Earlier exploratory work

`configs/`, `scripts/`, `src/`, `kaggle_contribution.ipynb` and `kaggle_tqc_baseline.ipynb` are from an earlier,
abandoned SAC/TQC + HER robustness study on FetchPush (domain randomisation of block mass and friction). They are not
used by the paper.
