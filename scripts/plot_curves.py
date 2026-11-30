"""Plot success rate vs training steps, mean and std across seeds, cut at the step count all runs reached.

Usage:  python scripts/plot_curves.py baseline_her baseline_noher
"""
import glob, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

curves = {}
for name in sys.argv[1:]:
    runs = []
    for f in sorted(glob.glob(f"results/raw/{name}_s*/evaluations.npz")):
        ev = np.load(f)
        runs.append((ev["timesteps"], ev["successes"].mean(axis=1)))
    if runs:
        curves[name] = runs
common = min(len(t) for runs in curves.values() for t, _ in runs)
print(f"common budget: {curves[next(iter(curves))][0][0][common-1]} steps")

fig, ax = plt.subplots(figsize=(3.5, 2.6))
for name, runs in curves.items():
    t = runs[0][0][:common]
    s = np.stack([r[1][:common] for r in runs])
    m, sd = s.mean(0), s.std(0)
    ax.plot(t, m, label=f"{name} (n={len(runs)})")
    ax.fill_between(t, m - sd, m + sd, alpha=0.25)
    print(f"{name}: final success {m[-1]:.2f} ± {sd[-1]:.2f} over {len(runs)} seeds")
ax.set_xlabel("Environment steps")
ax.set_ylabel("Success rate")
ax.set_ylim(-0.02, 1.02)
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig("figures/learning_curves.pdf")
fig.savefig("figures/learning_curves.png", dpi=200)
print("saved figures/learning_curves.pdf")
