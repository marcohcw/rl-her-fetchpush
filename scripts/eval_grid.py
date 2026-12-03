"""Evaluate saved policies on a grid of block masses and frictions they were not trained on.

Usage:  python scripts/eval_grid.py --runs baseline_her dr_her dr_hist_her --step 1000000 --episodes 30
Writes results/raw/<run>_s<seed>/grid_step<step>.csv (one row per mass x friction cell).
"""
import argparse, csv, glob, json, os, sys

import numpy as np
from sb3_contrib import TQC
from stable_baselines3 import SAC

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from wrappers import make_env  # noqa: E402

MASS = [0.25, 0.5, 1.0, 2.0, 4.0]       # training range for DR runs is 0.5-2.0
FRICTION = [0.25, 0.5, 1.0, 2.0, 4.0]

p = argparse.ArgumentParser()
p.add_argument("--runs", nargs="+", required=True)
p.add_argument("--step", type=int, required=True, help="checkpoint step, the same for every run")
p.add_argument("--episodes", type=int, default=30)
a = p.parse_args()

for name in a.runs:
    for d in sorted(glob.glob(f"results/raw/{name}_s*")):
        ckpt = f"{d}/checkpoints/model_{a.step}_steps.zip"
        if not os.path.exists(ckpt):
            print(f"missing {ckpt}, skipped")
            continue
        cfg = json.load(open(f"{d}/run_info.json"))["config"]
        cfg = {k: v for k, v in cfg.items() if k != "domain_randomisation"}  # pin dynamics at test time
        # HER needs an env to load; a tiny buffer keeps memory low (the buffer is not used for evaluation)
        Algo = TQC if cfg.get("algo", "sac").lower() == "tqc" else SAC
        model = Algo.load(ckpt, env=make_env(cfg), device="cpu", custom_objects={"buffer_size": 10_000})
        rows = []
        for ms in MASS:
            for fs in FRICTION:
                env = make_env(cfg, mass_scale=ms, friction_scale=fs)
                succ = []
                for ep in range(a.episodes):
                    obs, _ = env.reset(seed=10_000 + ep)  # same start states for every policy and cell
                    done = False
                    while not done:
                        act, _ = model.predict(obs, deterministic=True)
                        obs, r, term, trunc, info = env.step(act)
                        done = term or trunc
                    succ.append(float(info["is_success"]))
                rows.append(dict(mass_scale=ms, friction_scale=fs, success=np.mean(succ), episodes=a.episodes))
                env.close()
        out = f"{d}/grid_step{a.step}.csv"
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
        print(f"{out}: mean success {np.mean([r['success'] for r in rows]):.2f}")
