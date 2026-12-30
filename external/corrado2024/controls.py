"""Pre-registered control rounds 10 and 15: which copies are wrong, how many, and the cost of the larger batch.

Usage (from the repository root): python external/corrado2024/controls.py [results/corrado2024] [figures/paper]
Writes <out>/fig4_controls.{svg,png}, <out>/controls.csv (scores), <out>/controls_tests.csv and <out>/controls.txt (everything quoted in the paper).

Tests as fixed in PREREGISTRATION_round10.md and PREREGISTRATION_round15.md:
  C1-C3  Fisher exact on runs learned, pooled over 1 and 2.5 cm, comparison arms = seeds 0-9, Holm over the three
  F1-F2  Mann-Whitney U on scores, Holm over the two
  C1n-C3n  the same as C1-C3 against seeds 10-19 of the comparison arms (reported only once all 40 runs exist), also without
           the four runs that had finished before the amendment (1 cm, seeds 10 and 11), and pooled over seeds 0-19
and the Push part of PREREGISTRATION_round8.md: P1, P2 (Mann-Whitney U, seeds 10-19) and the two baselines on seeds 10-19 and 0-19
"""
import glob, os, re, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import fisher_exact, mannwhitneyu, trim_mean

RES = sys.argv[1] if len(sys.argv) > 1 else "results/corrado2024"
OUT = sys.argv[2] if len(sys.argv) > 2 else "figures/paper"
AT = 1.8e5
rng = np.random.default_rng(0)
iqm = lambda v: trim_mean(v, 0.25)


def load(arm, seeds=range(10), at=AT):
    v = {}
    for f in glob.glob(f"{RES}/PandaPush-v3/{arm}/ddpg/run_*/evaluations.npz"):
        s = int(f.split("run_")[-1].split(os.sep)[0])
        if s in seeds:
            d = np.load(f); u, y = d["timesteps"] / 2, d["successes"].mean(axis=1)
            v[s] = y[np.argsort(np.abs(u - at), kind="stable")[:5]].mean()
    return np.array([v[s] for s in sorted(v)])


L = lambda v: int((v >= .5).sum())
fish = lambda a, b: fisher_exact([[L(a), len(a) - L(a)], [L(b), len(b) - L(b)]])[1]
mwu = lambda a, b: mannwhitneyu(a, b).pvalue


def holm(p):
    o = np.argsort(p); adj = np.empty(len(p)); run = 0
    for k, i in enumerate(o):
        run = max(run, min(1, (len(p) - k) * p[i])); adj[i] = run
    return adj


def newcombe(a, b):
    """95% interval of the difference in learned proportion (Newcombe, Wilson score)."""
    def w(k, n, z=1.959964):
        p = k / n; c = p + z * z / (2 * n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)); d = 1 + z * z / n
        return p, (c - h) / d, (c + h) / d
    p1, l1, u1 = w(L(a), len(a)); p2, l2, u2 = w(L(b), len(b)); d = p1 - p2
    return d, d - np.hypot(p1 - l1, u2 - p2), d + np.hypot(u1 - p1, p2 - l2)


out, rows = [], []
say = lambda s: (print(s), out.append(s))
pool = lambda stem, seeds=range(10), at=AT: np.r_[load(f"{stem}10_a1", seeds, at), load(f"{stem}25_a1", seeds, at)]
NAMES = [("no_da", "no augmentation"), ("cp_a1", "exact duplicates"), ("translate_goal", "exact TranslateGoal"),
         ("n10_a1", "1 cm, every copy"), ("n25_a1", "2.5 cm, every copy"), ("rs10_a1", "1 cm, resting blocks only"),
         ("rs25_a1", "2.5 cm, resting blocks only"), ("m10_a1", "1 cm, pushes only"), ("m25_a1", "2.5 cm, pushes only"),
         ("qp10_a1", "1 cm, random copies (share as pushes only)"), ("qp25_a1", "2.5 cm, random copies (share as pushes only)"),
         ("l10_a1", "1 cm, corrected"), ("l25_a1", "2.5 cm, corrected"), ("ql10_a1", "1 cm, random copies (share as corrected)"),
         ("ql25_a1", "2.5 cm, random copies (share as corrected)")]
say("SCORES at 1.8e5 updates, seeds 0-9: IQM [95% bootstrap], mean, learned")
with open(f"{OUT}/controls.csv", "w") as fh:
    fh.write("condition,label,n,iqm,ci_lo,ci_hi,mean,learned\n")
    for a, lab in NAMES:
        v = load(a); lo, hi = np.percentile([iqm(rng.choice(v, len(v))) for _ in range(5000)], [2.5, 97.5])
        fh.write(f'{a},"{lab}",{len(v)},{iqm(v):.3f},{lo:.3f},{hi:.3f},{v.mean():.3f},{L(v)}\n')
        say(f"  {a:15s} {iqm(v):.2f} [{lo:.2f}, {hi:.2f}]  mean {v.mean():.2f}  {L(v)}/{len(v)}   {' '.join(f'{x:.2f}' for x in np.sort(v))}")

C = [("C1 resting only vs pushes only", "rs", "m"), ("C2 random copies vs pushes only", "qp", "m"),
     ("C3 random copies vs corrected", "ql", "l")]


def ctests(title, seeds):
    A = [(pool(x), pool(y, seeds)) for _, x, y in C]; p = [fish(a, b) for a, b in A]; adj = holm(p)
    say(title)
    for (n, _, _), (a, b), q, h in zip(C, A, p, adj):
        d, lo, hi = newcombe(a, b)
        say(f"  {n}: {L(a)}/{len(a)} vs {L(b)}/{len(b)}, Fisher p = {q:.2g}, Holm {h:.2g}; MWU p = {mwu(a, b):.2g}; "
            f"difference in share learned {d:+.2f} [{lo:+.2f}, {hi:+.2f}]")
        rows.append((title.split(":")[0], n, L(a), len(a), L(b), len(b), q, h, mwu(a, b)))


ctests("PRIMARY C1-C3: comparison seeds 0-9", range(10))
new = {a: load(a, range(10, 20)) for a in ("m10_a1", "m25_a1", "l10_a1", "l25_a1")}
if all(len(v) == 10 for v in new.values()):
    ctests("C1n-C3n: comparison seeds 10-19", range(10, 20))
    ctests("POOLED: comparison seeds 0-19", range(20))
    keep = lambda stem: np.r_[load(f"{stem}10_a1", range(12, 20)), load(f"{stem}25_a1", range(10, 20))]
    say("C1n-C3n WITHOUT THE FOUR EARLY RUNS (1 cm seeds 12-19)")
    for n, x, y in C:
        a, b = pool(x), keep(y); say(f"  {n}: {L(a)}/{len(a)} vs {L(b)}/{len(b)}, Fisher p = {fish(a, b):.2g}")
else:
    say("C1n-C3n: not computed, " + ", ".join(f"{a} has {len(v)}/10 new seeds" for a, v in new.items() if len(v) < 10))

say("SECONDARY (uncorrected): per error size; each control against every copy, exact and no augmentation (Fisher / MWU)")
for n, x, y in C:
    for s in ("10", "25"):
        a, b = load(f"{x}{s}_a1"), load(f"{y}{s}_a1"); say(f"  {n}, sigma {float(s) / 10:g} cm: {L(a)}/{len(a)} vs {L(b)}/{len(b)}, {fish(a, b):.2g} / {mwu(a, b):.2g}")
for x, lab in (("rs", "resting only"), ("qp", "random copies, pushes share"), ("ql", "random copies, corrected share")):
    a = pool(x)
    for nm, b in (("every copy", pool("n")), ("exact", load("translate_goal")), ("no augmentation", load("no_da"))):
        say(f"  {lab} vs {nm}: {L(a)}/{len(a)} vs {L(b)}/{len(b)}, {fish(a, b):.2g} / {mwu(a, b):.2g}")
say("C1-C3 AT OTHER MEASUREMENT POINTS (learned; Fisher / MWU, uncorrected)")
for at in (1.2e5, 1.5e5, 1.8e5, 2.0e5):
    say(f"  {at:.0f}: " + "; ".join(f"{n[:2]} {L(a)}/{len(a)} vs {L(b)}/{len(b)}, {fish(a, b):.2g} / {mwu(a, b):.2g}"
                                   for n, x, y in C for a, b in [(pool(x, at=at), pool(y, at=at))]))

cp, no, n10, n25 = load("cp_a1"), load("no_da"), load("n10_a1"), load("n25_a1")
F = [("F1 duplicates vs 1 cm on every copy", cp, n10), ("F2 duplicates vs no augmentation", cp, no)]
p = [mwu(a, b) for _, a, b in F]; adj = holm(p)
say("PRIMARY F1-F2 (Mann-Whitney U on scores)")
for (n, a, b), q, h in zip(F, p, adj):
    bs = [iqm(rng.choice(a, len(a))) - iqm(rng.choice(b, len(b))) for _ in range(5000)]
    say(f"  {n}: IQM {iqm(a):.2f} vs {iqm(b):.2f}, p = {q:.2g}, Holm {h:.2g}; IQM difference {iqm(a) - iqm(b):+.2f} [{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}]")
    rows.append(("PRIMARY F1-F2", n, L(a), len(a), L(b), len(b), fish(a, b), h, q))
say(f"  exploratory: duplicates vs 2.5 cm on every copy, p = {mwu(cp, n25):.2g}")
SIG, EV = [0, .2, .3, .5, 1, 2.5], ["translate_goal", "n02_a1", "n03_a1", "n05_a1", "n10_a1", "n25_a1"]
def cross(v, b):
    for i in range(1, len(SIG)):
        if v[i] <= b < v[i - 1]:
            return SIG[i - 1] + (v[i - 1] - b) / (v[i - 1] - v[i]) * (SIG[i] - SIG[i - 1])
    return np.nan
for nm, f in (("IQM", iqm), ("mean", np.mean)):
    say(f"  break-even error ({nm}) against no augmentation {cross([f(load(a)) for a in EV], f(no)):.2f} cm, against duplicates {cross([f(load(a)) for a in EV], f(cp)):.2f} cm")

say("SHARE OF COPIES WITH ERROR in the whole run (mean over seeds, from the run logs)")
def last(arm, pat):
    v = []
    for s in range(10):
        for g in glob.glob(f"{RES}/logs_R*/{arm}_s{s}.log") + glob.glob(f"{RES}/../logs/{arm}_s{s}.log"):
            m = re.findall(pat, open(g, errors="ignore").read())
            if m: v.append(m[-1])
    return np.array([[float(x) for x in np.atleast_1d(q)] for q in v])
for a in ("qp10_a1", "qp25_a1", "ql10_a1", "ql25_a1"):
    v = last(a, r"matching share ([\d.]+)%, noised share ([\d.]+)%"); 
    if len(v): say(f"  {a}: matching {v[:, 0].mean():.1f}%, noised {v[:, 1].mean():.1f}% (range {v[:, 1].min():.0f}-{v[:, 1].max():.0f}, n = {len(v)})")
for a in ("rs10_a1", "rs25_a1"):
    v = last(a, r"\[rest-share\].*?\(([\d.]+)%\)")
    if len(v): say(f"  {a}: noised {v.mean():.1f}% (range {v.min():.0f}-{v.max():.0f}, n = {len(v)})")
for a in ("l10_a1", "l25_a1"):
    v = last(a, r"\[locality-correction\] (\d+)/(\d+)")
    if len(v): q = 100 * (1 - v[:, 0] / v[:, 1]); say(f"  {a}: noised {q.mean():.1f}% (range {q.min():.0f}-{q.max():.0f}, n = {len(v)})")
def early(arm, pat, share):
    """Mean share of noisy copies among the first 1e5."""
    v = []
    for s in range(10):
        for g in glob.glob(f"{RES}/logs_R*/{arm}_s{s}.log") + glob.glob(f"{RES}/../logs/{arm}_s{s}.log"):
            m = re.findall(pat, open(g, errors="ignore").read())
            if m: v.append(share(min(m, key=lambda q: abs(float(q[-1]) - 1e5))))
    return np.mean(v)
say("SHARE OF NOISY COPIES IN THE FIRST 1e5 (%): " + ", ".join(
    [f"{a} {early(a, r'after (?=[0-9]+ copies: matching share [0-9.]+%, noised share ([0-9.]+)%)([0-9]+)', lambda q: float(q[0])):.0f}" for a in ("qp10_a1", "qp25_a1", "ql10_a1", "ql25_a1")]
    + [f"{a} {early(a, r'locality-correction. ([0-9]+)/([0-9]+)', lambda q: 100 * (1 - int(q[0]) / int(q[1]))):.0f}" for a in ("l10_a1", "l25_a1")]))
# ---------------- Push part of round 8 (PREREGISTRATION_round8.md): P1 and P2 on seeds 10-19, and 20-seed references ----------------
# The round has four confirmatory tests with one Holm correction; S1 and S2 (PandaSlide) are not finished. Holm-adjusted values of
# P1 and P2 can be at most 4 times the raw ones, whatever S1 and S2 give, so 4p is quoted.
NEW, ALL = range(10, 20), range(20)
def idiff(a, b, f=iqm):
    bs = [f(rng.choice(a, len(a))) - f(rng.choice(b, len(b))) for _ in range(5000)]
    return f"{f(a) - f(b):+.2f} [{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}]"
if all(len(load(a, NEW)) == 10 for a in ("l10_a1", "m10_a1", "translate_goal", "no_da")):
    say("ROUND 8, PUSH, new seeds 10-19 (P1, P2: Mann-Whitney U; Fisher beside it)")
    for n, x, y in (("P1 1 cm corrected vs exact TranslateGoal", "l10_a1", "translate_goal"), ("P2 1 cm corrected vs 1 cm pushes only", "l10_a1", "m10_a1")):
        a, b = load(x, NEW), load(y, NEW)
        say(f"  {n}: IQM {iqm(a):.2f} vs {iqm(b):.2f}, MWU p = {mwu(a, b):.3g} (4p = {min(1, 4 * mwu(a, b)):.2g}); learned {L(a)}/10 vs {L(b)}/10, Fisher p = {fish(a, b):.2g}; IQM difference {idiff(a, b)}")
        rows.append(("ROUND 8 PUSH, seeds 10-19 (holm = 4p bound)", n, L(a), 10, L(b), 10, fish(a, b), min(1, 4 * mwu(a, b)), mwu(a, b)))
        a, b = load(x, NEW, 1.2e5), load(y, NEW, 1.2e5); say(f"    at 1.2e5 updates (exploratory): learned {L(a)}/10 vs {L(b)}/10, Fisher p = {fish(a, b):.2g}, MWU p = {mwu(a, b):.2g}")
        a, b = load(x, ALL), load(y, ALL); say(f"    pooled seeds 0-19: IQM {iqm(a):.2f} vs {iqm(b):.2f}, learned {L(a)}/20 vs {L(b)}/20, Fisher p = {fish(a, b):.2g}, MWU p = {mwu(a, b):.2g}")
    say("REFERENCES WITH 20 SEEDS (descriptive)")
    for a in ("no_da", "translate_goal", "m10_a1", "m25_a1", "l10_a1", "l25_a1"):
        for sd, nm in ((NEW, "10-19"), (ALL, "0-19")):
            v = load(a, sd); lo, hi = np.percentile([iqm(rng.choice(v, len(v))) for _ in range(5000)], [2.5, 97.5])
            say(f"  {a:15s} seeds {nm}: IQM {iqm(v):.2f} [{lo:.2f}, {hi:.2f}], mean {v.mean():.2f}, learned {L(v)}/{len(v)}, below 0.15: {int((v < .15).sum())}")
    for sd, nm in ((NEW, "10-19"), (ALL, "0-19")):
        a, b = load("translate_goal", sd), load("no_da", sd)
        say(f"  exact vs no augmentation, seeds {nm}: {L(a)}/{len(a)} vs {L(b)}/{len(b)}, Fisher p = {fish(a, b):.2g}, MWU p = {mwu(a, b):.2g}, IQM difference {idiff(a, b)}")
    a, b, c = load("translate_goal", ALL), load("no_da", ALL), [load(x) for x in EV[1:]]
    say(f"  break-even error with 20-seed references: IQM {cross([iqm(a)] + [iqm(x) for x in c], iqm(b)):.2f} cm, mean {cross([a.mean()] + [x.mean() for x in c], b.mean()):.2f} cm")
    bs = np.array([[cross([f(rng.choice(v, len(v))) for v in [a] + c], f(rng.choice(b, len(b)))) for f in (iqm, np.mean)] for _ in range(5000)], float)
    say("    95% bootstrap: IQM [{:.2f}, {:.2f}], mean [{:.2f}, {:.2f}]; no crossing in the tested range: {:.1%} / {:.1%} of resamples".format(
        *np.nanpercentile(bs[:, 0], [2.5, 97.5]), *np.nanpercentile(bs[:, 1], [2.5, 97.5]), *np.isnan(bs).mean(axis=0)))
    ev = pool("n")
    for stem, nm in (("m", "H2 pushes only"), ("l", "H3 corrected")):
        a = pool(stem, NEW); say(f"  {nm}, new seeds, vs every copy: {L(a)}/20 vs {L(ev)}/20, Fisher p = {fish(a, ev):.2g}, MWU p = {mwu(a, ev):.2g}")
hours = []
for a in ("rs10_a1", "rs25_a1", "qp10_a1", "qp25_a1", "ql10_a1", "ql25_a1", "cp_a1"):
    for g in glob.glob(f"{RES}/PandaPush-v3/{a}/ddpg/run_*/monitor.csv"):
        hours.append(float(open(g).read().strip().splitlines()[-1].split(",")[2]) / 3600)
say(f"COMPUTE of the {len(hours)} control runs: {sum(hours):.0f} run-hours")
hours = [float(open(g).read().strip().splitlines()[-1].split(",")[2]) / 3600 for a in ("no_da", "translate_goal", "m10_a1", "m25_a1", "l10_a1", "l25_a1")
         for s in NEW for g in glob.glob(f"{RES}/PandaPush-v3/{a}/ddpg/run_{s}/monitor.csv")]
say(f"COMPUTE of the {len(hours)} runs on seeds 10-19: {sum(hours):.0f} run-hours")

# ---------------- Fig. 4: which copies are wrong, 1 and 2.5 cm ----------------
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight", "font.family": "DejaVu Sans", "svg.fonttype": "path"})
G = [("n", "every\ncopy", "#c0392b"), ("rs", "resting\nonly", "#c0392b"), ("m", "pushes\nonly", "#d97706"), ("qp", "random\ncopies", "#8c8c8c"),
     ("l", "corrected", "#2f855a"), ("ql", "random\ncopies", "#8c8c8c")]
X = [0, 1, 2.3, 3.35, 4.7, 5.95]
fig, ax = plt.subplots(figsize=(3.5, 2.6))
lo, hi = np.percentile([iqm(rng.choice(no, 10)) for _ in range(5000)], [2.5, 97.5])
ax.axhspan(lo, hi, color="#8c8c8c", alpha=0.18, lw=0); ax.axhline(iqm(no), color="#8c8c8c", lw=0.9)
for (stem, lab, c), x in zip(G, X):
    for s_, dx, mk in (("10", -0.2, "o"), ("25", 0.2, "^")):
        v = load(f"{stem}{s_}_a1")
        ax.scatter(x + dx + rng.uniform(-0.09, 0.09, len(v)), v, s=11, marker=mk, color=c, alpha=0.6, lw=0, zorder=3)
        ax.plot([x + dx - 0.16, x + dx + 0.16], [iqm(v)] * 2, color="black", lw=1.6, zorder=4)
    v = pool(stem); ax.text(x, 1.03, f"{L(v)}/{len(v)}", ha="center", va="bottom", fontsize=7)
for x in (1.67, 4.02): ax.axvline(x, color="#dddddd", lw=0.7, zorder=0)
for a, b in ((2, 3), (4, 5)):                                   # each control has the same share of noisy copies as the arm to its left
    y = -0.235; ax.plot([X[a] - .4, X[b] + .4], [y, y], color="#666666", lw=0.7, clip_on=False)
    ax.text((X[a] + X[b]) / 2, y - 0.015, "same rule", ha="center", va="top", fontsize=7, color="#444444")
ax.scatter([], [], s=14, marker="o", color="#555555", label="1 cm"); ax.scatter([], [], s=14, marker="^", color="#555555", label="2.5 cm")
ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.86), handletextpad=0.2, borderpad=0.1)
ax.set_xticks(X); ax.set_xticklabels([g[1] for g in G]); ax.set_xlim(-0.55, 6.5); ax.set_ylim(-0.02, 1.12); ax.set_yticks([0, .25, .5, .75, 1.0])
ax.set_xlabel("copies that carry the error", labelpad=17); ax.set_ylabel("success at 1.8\u00d710\u2075 updates")
fig.savefig(f"{OUT}/fig4_controls.svg"); fig.savefig(f"{OUT}/fig4_controls.png"); plt.close(fig)

with open(f"{OUT}/controls_tests.csv", "w") as fh:
    fh.write("set,comparison,learned_a,n_a,learned_b,n_b,fisher_p,holm_p,mwu_p\n")
    for r in rows: fh.write(f'"{r[0]}","{r[1]}",{r[2]},{r[3]},{r[4]},{r[5]},{r[6]:.3g},{r[7]:.3g},{r[8]:.3g}\n')
open(f"{OUT}/controls.txt", "w").write("\n".join(out) + "\n")
