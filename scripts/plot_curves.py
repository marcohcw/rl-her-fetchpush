"""Plot success rate vs training steps (mean and std across seeds), cut at the step count all runs reached.

Usage:  python scripts/plot_curves.py ddpg_her ddpg_noher ddpg_her_dense ddpg_noher_dense --out ddpg_reproduction
        python scripts/plot_curves.py tqc_baseline_her tqc_baseline_noher --out tqc_her_vs_noher

"Final success" = mean of the last --last evaluations (default 5, i.e. 100 episodes per run), then mean +/- std
across seeds. Per-seed values are printed too, so a failed seed is visible rather than hidden in the average.
Saves figures/<out>.pdf and .png, and results/<out>_summary.csv.
"""
import argparse, csv, glob

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("runs", nargs="+", help="run names, e.g. ddpg_her ddpg_noher")
p.add_argument("--out", default="learning_curves", help="output file name (no extension)")
p.add_argument("--last", type=int, default=5, help="evaluations averaged for 'final success'")
a = p.parse_args()

curves = {}
for name in a.runs:
    runs = []
    for f in sorted(glob.glob(f"results/raw/{name}_s*/evaluations.npz")):
        ev = np.load(f)
        seed = f.split("_s")[-1].split("/")[0].split("\\")[0]
        runs.append((seed, ev["timesteps"], ev["successes"].mean(axis=1)))
    if runs:
        curves[name] = runs
    else:
        print(f"no results found for {name}")
common = min(len(t) for runs in curves.values() for _, t, _ in runs)
budget = next(iter(curves.values()))[0][1][common - 1]
print(f"common budget: {budget} steps ({common} evaluations per run)")

rows = []
fig, ax = plt.subplots(figsize=(3.5, 2.6))
for name, runs in curves.items():
    t = runs[0][1][:common] / 1e6  # plot in millions of steps so tick labels stay readable
    s = np.stack([r[2][:common] for r in runs])
    m, sd = s.mean(0), s.std(0)
    ax.plot(t, m, label=f"{name} (n={len(runs)})")
    ax.fill_between(t, np.clip(m - sd, 0, 1), np.clip(m + sd, 0, 1), alpha=0.2)
    finals = s[:, -a.last:].mean(axis=1)
    per_seed = ", ".join(f"s{r[0]}={f:.2f}" for r, f in zip(runs, finals))
    print(f"{name}: final success {finals.mean():.2f} +/- {finals.std():.2f} over {len(runs)} seeds  [{per_seed}]")
    rows.append(dict(run=name, seeds=len(runs), budget_steps=int(budget), final_mean=round(finals.mean(), 3),
                     final_std=round(finals.std(), 3), per_seed=per_seed))
ax.set_xlabel("Environment steps (millions)")
ax.set_ylabel("Success rate")
ax.set_ylim(-0.02, 1.02)
ax.legend(fontsize=6)
fig.tight_layout()
fig.savefig(f"figures/{a.out}.pdf")
fig.savefig(f"figures/{a.out}.png", dpi=200)
with open(f"results/{a.out}_summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
print(f"saved figures/{a.out}.pdf/.png and results/{a.out}_summary.csv")
