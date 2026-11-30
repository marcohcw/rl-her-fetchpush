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
