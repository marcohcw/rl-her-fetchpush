"""Pre-registered control rounds 10 and 15: which copies are wrong, how many, and the cost of the larger batch.

Usage (from the repository root): python external/corrado2024/controls.py [results/corrado2024] [figures/paper]
Writes <out>/fig4_controls.{svg,png}, <out>/controls.csv (scores), <out>/controls_tests.csv and <out>/controls.txt (everything quoted in the paper).

Tests as fixed in PREREGISTRATION_round10.md and PREREGISTRATION_round15.md:
  C1-C3  Fisher exact on runs learned, pooled over 1 and 2.5 cm, comparison arms = seeds 0-9, Holm over the three
  F1-F2  Mann-Whitney U on scores, Holm over the two
  C1n-C3n  the same as C1-C3 against seeds 10-19 of the comparison arms (reported only once all 40 runs exist), also without
           the four runs that had finished before the amendment (1 cm, seeds 10 and 11), and pooled over seeds 0-19
and the Push part of PREREGISTRATION_round8.md: P1, P2 (Mann-Whitney U, seeds 10-19) and the two baselines on seeds 10-19 and 0-19
  F1-F2 of round 11  PREREGISTRATION_round11.md: error only on resting blocks out of reach; four copies per transition
  E1-E4  PREREGISTRATION_round14.md: H1 on new seeds, velocity-matched error, constant shift, state error only in label-flipping copies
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
mv = {}      # share of the first 1e5 copies whose block moved by more than 1 mm, from every run that logs pushes or resting blocks
for f in glob.glob(f"{RES}/logs_R*/*_s*.log") + glob.glob(f"{RES}/../logs/*_s*.log"):
    a, sd = os.path.basename(f)[:-4].rsplit("_s", 1)
    if a not in ("rs10_a1", "rs25_a1", "m10_a1", "m25_a1", "qp10_a1", "qp25_a1"): continue
    m = re.search(r"\[(push|rest)-share\] (\d+)/100000 |\[matched-random:push\] after 100000 copies: matching share ([\d.]+)%", open(f, errors="ignore").read())
    if m: mv.setdefault(a, {})[int(sd)] = float(m.group(3)) if m.group(3) else int(m.group(2)) / 1e3 if m.group(1) == "push" else 100 - int(m.group(2)) / 1e3
say("BLOCK MOVED BY MORE THAN 1 mm, % of the first 1e5 copies, by condition: " + ", ".join(f"{a} {np.mean(list(v.values())):.1f} ({min(v.values()):.1f}-{max(v.values()):.1f}, n = {len(v)})" for a, v in sorted(mv.items())))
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
# ---------------- Round 14 (PREREGISTRATION_round14.md): E1-E4, Holm over the four; run once all 60 runs exist ----------------
R14 = {"r10_a1": NEW, "s10_a1": NEW, "v10_a1": range(10), "b02_a1": range(10), "b03_a1": range(10), "fs10_a1": range(10)}
if all(len(load(a, sd)) == 10 for a, sd in R14.items()):
    r14 = np.random.default_rng(14)
    ci = lambda a, b: "{:+.2f} [{:+.2f}, {:+.2f}]".format(iqm(a) - iqm(b), *np.percentile([iqm(r14.choice(a, len(a))) - iqm(r14.choice(b, len(b))) for _ in range(5000)], [2.5, 97.5]))
    say("ROUND 14, SCORES at 1.8e5 updates: IQM [95% bootstrap], mean, learned")
    for a, sd in [("r10_a1", range(10)), ("r10_a1", NEW), ("r10_a1", ALL), ("s10_a1", range(10)), ("s10_a1", NEW), ("s10_a1", ALL)] + [(a, range(10)) for a in ("v10_a1", "b02_a1", "b03_a1", "fs10_a1")]:
        v = load(a, sd); lo, hi = np.percentile([iqm(r14.choice(v, len(v))) for _ in range(5000)], [2.5, 97.5])
        say(f"  {a:8s} seeds {min(sd)}-{max(sd):<2d} {iqm(v):.2f} [{lo:.2f}, {hi:.2f}]  mean {v.mean():.2f}  {L(v)}/{len(v)}   {' '.join(f'{x:.2f}' for x in np.sort(v))}")
    two = lambda x, y, at=AT: np.r_[load(x, at=at), load(y, at=at)]
    E = [("E1 reward only vs next state only, seeds 10-19", load("r10_a1", NEW), load("s10_a1", NEW), mwu),
         ("E2 position and velocity shifted vs exact", load("v10_a1"), load("translate_goal"), fish),
         ("E3 constant shift vs random error of the same mean size (0.2 + 0.3 cm)", two("b02_a1", "b03_a1"), two("n02_a1", "n03_a1"), fish),
         ("E4 next state shifted only in label-flipping copies vs reward only (seeds 0-19)", load("fs10_a1"), load("r10_a1", ALL), mwu)]
    adj = holm(np.array([t(a, b) for _, a, b, t in E]))
    say("ROUND 14, REGISTERED TESTS (E1, E4 Mann-Whitney U; E2, E3 Fisher; Holm over the four)")
    for (n, a, b, t), h in zip(E, adj):
        say(f"  {n}: {L(a)}/{len(a)} vs {L(b)}/{len(b)}, test p = {t(a, b):.3g}, Holm {h:.3g}  (Fisher {fish(a, b):.2g}, MWU {mwu(a, b):.2g}); IQM {iqm(a):.2f} vs {iqm(b):.2f}, difference {ci(a, b)}")
        rows.append(("ROUND 14 (holm over E1-E4)", n, L(a), len(a), L(b), len(b), fish(a, b), h, mwu(a, b)))
    say("ROUND 14, EXPLORATORY (Fisher / MWU, uncorrected)")
    X = [("position and velocity shifted vs position only (n10)", "v10_a1", "n10_a1"), ("position and velocity shifted vs no augmentation", "v10_a1", "no_da"),
         ("label-flipping state error vs exact", "fs10_a1", "translate_goal"), ("constant shift 0.25 cm vs 0.2 cm error", "b02_a1", "n02_a1"), ("constant shift 0.38 cm vs 0.3 cm error", "b03_a1", "n03_a1"),
         ("constant shift 0.25 cm vs exact", "b02_a1", "translate_goal"), ("constant shift 0.38 cm vs exact", "b03_a1", "translate_goal")]
    for n, x, y in X:
        a, b = load(x), load(y); say(f"  {n}: {L(a)}/10 vs {L(b)}/10, {fish(a, b):.2g} / {mwu(a, b):.2g}, IQM difference {ci(a, b)}")
    a, b = two("b02_a1", "b03_a1"), load("no_da"); say(f"  constant shifts (both sizes) vs no augmentation: {L(a)}/20 vs {L(b)}/10, {fish(a, b):.2g} / {mwu(a, b):.2g}")
    for at in (1.2e5, 1.5e5, 1.8e5, 2.0e5):
        r = []
        for sd in (NEW, ALL):
            a, b = load("r10_a1", sd, at), load("s10_a1", sd, at); r.append(f"seeds {min(sd)}-{max(sd)}: {L(a)}/{len(a)} vs {L(b)}/{len(b)}, {fish(a, b):.2g} / {mwu(a, b):.2g}")
        a, b = load("v10_a1", at=at), load("translate_goal", at=at)
        say(f"  at {at:.1e} updates, reward only vs next state only, " + "; ".join(r) + f"; velocity-matched vs exact: {L(a)}/10 vs {L(b)}/10, {fish(a, b):.2g}")
    for x, nm in (("r10_a1", "reward only"), ("s10_a1", "next state only")):
        a = load(x, ALL)
        for y, ny in (("translate_goal", "exact"), ("no_da", "no augmentation")):
            b = load(y, ALL); say(f"  {nm} vs {ny}, seeds 0-19: {L(a)}/20 vs {L(b)}/20, {fish(a, b):.2g} / {mwu(a, b):.2g}, IQM difference {ci(a, b)}")
    # planned description of the actor statistics: last print before 1.8e5 updates (3.6e5 steps), every later session with such a log, unfinished rounds left out
    sat, dq = {"stuck": [], "learned": []}, {"stuck": [], "learned": []}
    for f in glob.glob(f"{RES}/PandaPush-v3/*/ddpg/run_*/evaluations.npz"):
        arm, sd = f.split(os.sep)[-4], int(f.split("run_")[-1].split(os.sep)[0])
        g = glob.glob(f"{RES}/logs_R*/{arm}_s{sd}.log") + glob.glob(f"{RES}/../logs/{arm}_s{sd}.log")
        if not (arm in {a for a, _ in NAMES} | set(R14) | {"f10_a1", "f25_a1", "nr10_a1", "tg_n4", "n10_n4"} and g): continue
        q = [(int(a), float(b), float(c)) for a, b, c in re.findall(r"\[actor-stats\] step (\d+): components saturated ([\d.]+),.*?\|Q\(pi\) - Q\(random\)\| ([\d.]+)", open(g[0], errors="ignore").read())]
        q = [z for z in q if z[0] <= 3.6e5]; v = load(arm, [sd])[0]
        if q and (v < .2 or v >= .5): k = "stuck" if v < .2 else "learned"; sat[k].append(q[-1][1]); dq[k].append(q[-1][2])
    say("ACTOR STATISTICS (planned in round 14, descriptive) before 1.8e5 updates, median [range]: " + "; ".join(
        f"{k} (n = {len(sat[k])}): saturated components {np.median(sat[k]):.2f} [{min(sat[k]):.2f}, {max(sat[k]):.2f}], |Q(pi) - Q(random)| {np.median(dq[k]):.2f} [{min(dq[k]):.2f}, {max(dq[k]):.2f}]" for k in sat if sat[k]))
# ---------------- secondary analysis named in PREREGISTRATION_round10.md: the control comparisons at each error size ----------------
say("CONTROLS BY ERROR SIZE (secondary, uncorrected: Fisher / MWU)")
for nm, x, y in (("random copies vs pushes only", "qp", "m"), ("random copies vs corrected", "ql", "l")):
    for sz, cm in (("10", "1 cm"), ("25", "2.5 cm")):
        for sd in (range(10), NEW):
            a, b = load(f"{x}{sz}_a1"), load(f"{y}{sz}_a1", sd)
            if len(a) and len(b): say(f"  {nm}, {cm}, {y}{sz} seeds {min(sd)}-{max(sd)}: {L(a)}/{len(a)} vs {L(b)}/{len(b)}, {fish(a, b):.2g} / {mwu(a, b):.2g}")
# ---------------- Round 11 (PREREGISTRATION_round11.md): F1-F2, Holm over the two; run once all 50 runs exist ----------------
R11 = ("f10_a1", "f25_a1", "nr10_a1", "tg_n4", "n10_n4")
if all(len(load(a)) == 10 for a in R11):
    r11 = np.random.default_rng(11)
    def ci11(a, b):
        d = [iqm(r11.choice(a, len(a))) - iqm(r11.choice(b, len(b))) for _ in range(5000)]
        return "{:+.2f} [{:+.2f}, {:+.2f}]".format(iqm(a) - iqm(b), *np.percentile(d, [2.5, 97.5]))
    say("ROUND 11, SCORES at 1.8e5 updates: IQM [95% bootstrap], mean, learned")
    for a in R11:
        v = load(a); lo, hi = np.percentile([iqm(r11.choice(v, len(v))) for _ in range(5000)], [2.5, 97.5])
        say(f"  {a:8s} {iqm(v):.2f} [{lo:.2f}, {hi:.2f}]  mean {v.mean():.2f}  {L(v)}/{len(v)}   {' '.join(f'{x:.2f}' for x in np.sort(v))}")
    two11 = lambda x, y, at=AT, sd=range(10): np.r_[load(x, sd, at), load(y, sd, at)]
    T = [("error only on resting blocks out of reach vs corrected (1 + 2.5 cm)", two11("f10_a1", "f25_a1"), two11("l10_a1", "l25_a1")),
         ("4 noisy copies vs 1 noisy copy (1 cm)", load("n10_n4"), load("n10_a1"))]
    adj = holm(np.array([fish(a, b) for _, a, b in T]))
    say("ROUND 11, REGISTERED TESTS (Fisher; Holm over the two)")
    for (n, a, b), h in zip(T, adj):
        say(f"  {n}: {L(a)}/{len(a)} vs {L(b)}/{len(b)}, Fisher p = {fish(a, b):.3g}, Holm {h:.3g}, MWU {mwu(a, b):.2g}; IQM {iqm(a):.2f} vs {iqm(b):.2f}, difference {ci11(a, b)}")
        rows.append(("ROUND 11 (holm over the two)", n, L(a), len(a), L(b), len(b), fish(a, b), h, mwu(a, b)))
    for a in ("f10_a1", "f25_a1", "nr10_a1"):
        q = {n: [] for n in (100000, 400000)}
        for g in glob.glob(f"{RES}/logs_R*/{a}_s*.log") + glob.glob(f"{RES}/../logs/{a}_s*.log"):
            for k, n in re.findall(r"\[region-\d\] (\d+)/(\d+) augmented", open(g, errors="ignore").read()):
                if int(n) in q: q[int(n)].append(100 * int(k) / int(n))
        say(f"  {a}: % of copies with error, " + "; ".join(f"first {n} copies {np.mean(v):.1f} ({min(v):.1f}-{max(v):.1f}, n = {len(v)})" for n, v in q.items() if v))
    say("ROUND 11, EXPLORATORY (Fisher / MWU, uncorrected)")
    X = [("out of reach vs every copy (1 + 2.5 cm)", two11("f10_a1", "f25_a1"), two11("n10_a1", "n25_a1")), ("out of reach vs resting only (1 + 2.5 cm)", two11("f10_a1", "f25_a1"), two11("rs10_a1", "rs25_a1")),
         ("out of reach vs corrected, seeds 10-19", two11("f10_a1", "f25_a1"), two11("l10_a1", "l25_a1", sd=NEW)), ("out of reach vs random copies (share as corrected)", two11("f10_a1", "f25_a1"), two11("ql10_a1", "ql25_a1")),
         ("out of reach vs no augmentation", two11("f10_a1", "f25_a1"), load("no_da")), ("near gripper, resting, vs exact", load("nr10_a1"), load("translate_goal")), ("near gripper, resting, vs exact (seeds 0-19)", load("nr10_a1"), load("translate_goal", ALL)),
         ("near gripper, resting, vs corrected 1 cm", load("nr10_a1"), load("l10_a1")), ("out of reach 1 cm vs near gripper 1 cm", load("f10_a1"), load("nr10_a1")), ("4 exact copies vs 1 exact copy", load("tg_n4"), load("translate_goal")), ("4 exact copies vs 1 exact copy (seeds 0-19)", load("tg_n4"), load("translate_goal", ALL)),
         ("4 noisy copies vs 4 exact copies", load("n10_n4"), load("tg_n4")), ("4 noisy copies vs no augmentation", load("n10_n4"), load("no_da"))]
    for n, a, b in X: say(f"  {n}: {L(a)}/{len(a)} vs {L(b)}/{len(b)}, {fish(a, b):.2g} / {mwu(a, b):.2g}, IQM difference {ci11(a, b)}")
    for at in (1.2e5, 1.5e5, 1.8e5, 2.0e5):
        f, l, n, e, c, q = two11("f10_a1", "f25_a1", at), two11("l10_a1", "l25_a1", at), load("nr10_a1", at=at), load("translate_goal", at=at), load("l10_a1", at=at), load("n10_n4", at=at)
        say(f"  at {at:.1e} updates: out of reach vs corrected {L(f)}/20 vs {L(l)}/20, {fish(f, l):.2g}; near gripper vs exact {L(n)}/10 vs {L(e)}/10, {fish(n, e):.2g} / {mwu(n, e):.2g}; near gripper vs corrected 1 cm {L(n)}/10 vs {L(c)}/10; 4 noisy copies {L(q)}/10")
# every other row and column of Table II, added to controls.csv
rc = np.random.default_rng(2)
with open(f"{OUT}/controls.csv", "a") as fh:
    for a, lab, sd in [(a, n, NEW) for a, n in (("no_da", "no augmentation"), ("translate_goal", "exact TranslateGoal"), ("r10_a1", "1 cm, reward only"), ("s10_a1", "1 cm, next state only"),
                       ("m10_a1", "1 cm, pushes only"), ("m25_a1", "2.5 cm, pushes only"), ("l10_a1", "1 cm, corrected"), ("l25_a1", "2.5 cm, corrected"))] + \
                      [(a, n, range(10)) for a, n in (("f10_a1", "1 cm, out of reach only"), ("f25_a1", "2.5 cm, out of reach only"), ("nr10_a1", "1 cm, resting near gripper only"), ("tg_n4", "exact, 4 copies per transition"), ("n10_n4", "1 cm on every copy, 4 copies per transition"), ("fs10_a1", "1 cm, label-flip"), ("v10_a1", "1 cm, velocity-matched"), ("b02_a1", "constant shift, 0.25 cm"), ("b03_a1", "constant shift, 0.38 cm"))]:
        v = load(a, sd)
        if len(v):
            lo, hi = np.percentile([iqm(rc.choice(v, len(v))) for _ in range(5000)], [2.5, 97.5])
            fh.write(f'{a},"{lab} (seeds {min(sd)}-{max(sd)})",{len(v)},{iqm(v):.3f},{lo:.3f},{hi:.3f},{v.mean():.3f},{L(v)}\n')
hours = []
for a in ("rs10_a1", "rs25_a1", "qp10_a1", "qp25_a1", "ql10_a1", "ql25_a1", "cp_a1"):
    for g in glob.glob(f"{RES}/PandaPush-v3/{a}/ddpg/run_*/monitor.csv"):
        hours.append(float(open(g).read().strip().splitlines()[-1].split(",")[2]) / 3600)
say(f"COMPUTE of the {len(hours)} control runs: {sum(hours):.0f} run-hours")
hours = [float(open(g).read().strip().splitlines()[-1].split(",")[2]) / 3600 for a in ("no_da", "translate_goal", "m10_a1", "m25_a1", "l10_a1", "l25_a1")
         for s in NEW for g in glob.glob(f"{RES}/PandaPush-v3/{a}/ddpg/run_{s}/monitor.csv")]
say(f"COMPUTE of the {len(hours)} runs on seeds 10-19: {sum(hours):.0f} run-hours")
hours = [float(open(g).read().strip().splitlines()[-1].split(",")[2]) / 3600 for a, sd in (R14.items() if "ROUND 14" in " ".join(out) else [])
         for s in sd for g in glob.glob(f"{RES}/PandaPush-v3/{a}/ddpg/run_{s}/monitor.csv")]
say(f"COMPUTE of the {len(hours)} runs of round 14: {sum(hours):.0f} run-hours")
hours = [float(open(g).read().strip().splitlines()[-1].split(",")[2]) / 3600 for a in ("f10_a1", "f25_a1", "nr10_a1", "tg_n4", "n10_n4") for g in glob.glob(f"{RES}/PandaPush-v3/{a}/ddpg/run_*/monitor.csv")]
say(f"COMPUTE of the {len(hours)} runs of round 11: {sum(hours):.0f} run-hours")

# ---------------- Fig. 4: which copies are wrong, 1 and 2.5 cm ----------------
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight", "font.family": "DejaVu Sans", "svg.fonttype": "path"})
G = [("n", "every\ncopy", "#c0392b"), ("f", "out of\nreach", "#c0392b") if len(load("f25_a1")) else ("rs", "resting\nonly", "#c0392b"), ("m", "pushes\nonly", "#d97706"), ("qp", "random\ncopies", "#8c8c8c"),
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
