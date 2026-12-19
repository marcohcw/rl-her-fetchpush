"""Plot our reproduction of Corrado & Hanna (ICLR 2024), Figure 3 (PandaPush-v3).

Usage: python external/corrado2024/plot.py <results folder(s)> --out figures/corrado2024_push_fig3
  e.g. results folders unzipped from Kaggle: corrado_A/results corrado_B/results

Like the paper: interquartile mean (IQM) success rate across seeds, with a 95 % bootstrap confidence band.
x-axis = gradient updates, so "x2 policy data" (which collects twice the env steps per update) is compared at equal
updates, as in the paper. Prints each run's final success (mean of the last 5 evaluations).
"""
import argparse, glob, os
import numpy as np
import matplotlib.pyplot as plt

LABELS = {"no_da": "no extra data", "translate_goal": "x2 via TranslateGoal (augmented)", "x2_policy": "x2 policy data (real)",
          "n10_a1": "error 1 cm, alpha 1", "n25_a1": "error 2.5 cm, alpha 1", "n50_a1": "error 5 cm, alpha 1",
          "tg_a05": "error 0, alpha 0.5", "n10_a05": "error 1 cm, alpha 0.5", "n25_a05": "error 2.5 cm, alpha 0.5", "n50_a05": "error 5 cm, alpha 0.5",
          "n02_a1": "error 0.2 cm, alpha 1", "n05_a1": "error 0.5 cm, alpha 1", "m10_a1": "error 1 cm on pushes only, alpha 1"}
COLORS = {"no_da": "#8c8c8c", "translate_goal": "#1f5fa8", "x2_policy": "#d08c00"}

def iqm(a, axis=0):
    a = np.sort(a, axis=axis); n = a.shape[axis]; lo, hi = int(np.floor(n * 0.25)), int(np.ceil(n * 0.75))
    return np.take(a, range(lo, max(hi, lo + 1)), axis=axis).mean(axis=axis)

def boot_ci(curves, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed); n = curves.shape[0]
    stats = np.array([iqm(curves[rng.integers(0, n, n)]) for _ in range(n_boot)])
    return np.percentile(stats, 2.5, axis=0), np.percentile(stats, 97.5, axis=0)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--out", default="figures/corrado2024_push_fig3")
    a = ap.parse_args()
    runs = {}
    for folder in a.folders:
        for f in glob.glob(os.path.join(folder, "Panda*-v3", "*", "ddpg", "run_*", "evaluations.npz")):
            name = f.split(os.sep)[-4]; envn = f.split(os.sep)[-5]
            name = name if envn == "PandaPush-v3" else f"{envn[5:-3]}:{name}"
            d = np.load(f)
            runs.setdefault(name, []).append((d["updates"], d["successes"].mean(axis=1), f))
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for name in [n for n in LABELS if n in runs] + [n for n in runs if n not in LABELS]:
        L = min(len(u) for u, _, _ in runs[name])          # cut to the shortest run (common budget)
        x = runs[name][0][0][:L]
        Y = np.stack([s[:L] for _, s, _ in runs[name]])
        for (_, s, f) in runs[name]:
            print(f"{name:15s} {os.path.basename(os.path.dirname(f))}: final success {s[-5:].mean():.2f}")
        lo, hi = boot_ci(Y)
        c = COLORS.get(name)
        ax.plot(x, iqm(Y), color=c, lw=1.8, label=f"{LABELS.get(name, name)} (n={len(Y)})")
        ax.fill_between(x, lo, hi, color=c, alpha=0.2, lw=0)
    ax.set_xlabel("gradient updates"); ax.set_ylabel("success rate (IQM)")
    ax.set_ylim(-0.02, 1.02); ax.set_title("panda-gym, DDPG (Corrado & Hanna 2024 code)", loc="left", fontsize=9)
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    for side in ("top", "right"): ax.spines[side].set_visible(False)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig.tight_layout(); fig.savefig(a.out + ".png", dpi=300); fig.savefig(a.out + ".pdf")
    print("saved", a.out + ".png")

if __name__ == "__main__":
    main()
