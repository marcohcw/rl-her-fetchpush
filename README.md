# SAC + HER on FetchPush: robustness study (BIOE70077 coursework)

Work in progress. Full README (task, contribution, results, how to reproduce every figure) to follow.

## Setup
```bash
conda create -n her python=3.11 -y
conda activate her
pip install -r requirements.txt
```

## Run the baseline (3 seeds with HER, 1 without)
```bash
python scripts/launch.py configs/baseline_her.yaml:0,1,2 configs/baseline_noher.yaml:0
```

## Plot learning curves
```bash
python scripts/plot_curves.py baseline_her baseline_noher
```

## Source
- Andrychowicz et al., "Hindsight Experience Replay", NeurIPS 2017.
- Stable-Baselines3 (MIT) and Gymnasium-Robotics (MIT). Hyperparameters adapted from rl-baselines3-zoo.

## Contribution runs (domain randomisation, then + observation history)
```bash
python scripts/launch.py configs/dr_her.yaml:0,1,2 configs/dr_hist_her.yaml:0,1,2
```

## Robustness test on unseen block mass and friction (same checkpoint step for every run)
```bash
python scripts/eval_grid.py --runs baseline_her dr_her dr_hist_her --step 1000000 --episodes 30
python scripts/plot_grid.py --runs baseline_her dr_her dr_hist_her --step 1000000
```

## GPU runs (TQC, exact rl-baselines3-zoo FetchPush settings)
The SAC configs above use a scaled-down network for CPU. The `configs/tqc_*` files use the zoo's tuned
FetchPush settings (TQC, [512,512,512], batch 2048) and are meant for a GPU, e.g. Kaggle:
open `kaggle_tqc_baseline.ipynb` on Kaggle with a GPU accelerator and run the cells in order.

## Reproduction with the original paper's algorithm (DDPG, CPU)
`configs/ddpg_her.yaml` and `configs/ddpg_noher.yaml` follow the HER paper's DDPG hyperparameters
(single worker instead of 19; random-action epsilon and action L2 penalty are not available in SB3).
```bash
python scripts/launch.py configs/ddpg_her.yaml:0,1,2 configs/ddpg_noher.yaml:0,1,2
python scripts/plot_curves.py ddpg_her ddpg_noher
```
