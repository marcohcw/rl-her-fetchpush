"""Heatmaps of success rate over block mass x friction, averaged over seeds, one panel per condition.

Usage:  python scripts/plot_grid.py --runs baseline_her dr_her dr_hist_her --step 1000000
Also writes results/grid_summary_step<step>.csv with mean and std across seeds for every cell.
"""
import argparse, csv, glob

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--runs", nargs="+", required=True)
p.add_argument("--step", type=int, required=True)
a = p.parse_args()

summary, panels = [], []
for name in a.runs:
    files = sorted(glob.glob(f"results/raw/{name}_s*/grid_step{a.step}.csv"))
    if not files:
        print(f"no grid results for {name}")
        continue
    per_seed = []
    for f in files:
        rows = list(csv.DictReader(open(f)))
        masses = sorted({float(r["mass_scale"]) for r in rows})
        frics = sorted({float(r["friction_scale"]) for r in rows})
        g = np.zeros((len(masses), len(frics)))
        for r in rows:
            g[masses.index(float(r["mass_scale"])), frics.index(float(r["friction_scale"]))] = float(r["success"])
        per_seed.append(g)
    S = np.stack(per_seed)
    mean, std = S.mean(0), S.std(0)
    panels.append((name, len(files), mean, masses, frics))
    for i, m in enumerate(masses):
        for j, fr in enumerate(frics):
            summary.append(dict(run=name, seeds=len(files), mass_scale=m, friction_scale=fr,
                                success_mean=round(mean[i, j], 3), success_std=round(std[i, j], 3)))
    default = mean[masses.index(1.0), frics.index(1.0)] if 1.0 in masses and 1.0 in frics else float("nan")
    print(f"{name} ({len(files)} seeds): mean success over grid {mean.mean():.2f}, default cell {default:.2f}")

with open(f"results/grid_summary_step{a.step}.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=summary[0].keys())
    w.writeheader()
    w.writerows(summary)

fig, axes = plt.subplots(1, len(panels), figsize=(2.4 * len(panels), 2.4), squeeze=False)
for ax, (name, n, mean, masses, frics) in zip(axes[0], panels):
    im = ax.imshow(mean, vmin=0, vmax=1, cmap="viridis", origin="lower")
    ax.set_xticks(range(len(frics)), [f"{x:g}" for x in frics], fontsize=6)
    ax.set_yticks(range(len(masses)), [f"{x:g}" for x in masses], fontsize=6)
    ax.set_xlabel("Friction (x default)", fontsize=7)
    ax.set_ylabel("Mass (x default)", fontsize=7)
    ax.set_title(f"{name} (n={n})", fontsize=7)
    for i in range(len(masses)):
        for j in range(len(frics)):
            ax.text(j, i, f"{mean[i, j]:.2f}", ha="center", va="center", fontsize=5,
                    color="white" if mean[i, j] < 0.5 else "black")
fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, label="Success rate")
fig.savefig(f"figures/robustness_grid_step{a.step}.pdf", bbox_inches="tight")
fig.savefig(f"figures/robustness_grid_step{a.step}.png", dpi=200, bbox_inches="tight")
print(f"saved figures/robustness_grid_step{a.step}.pdf")
