"""Regenerate every figure and the main results table of the paper from the raw evaluation logs.

Usage (from the repository root):
    python external/corrado2024/make_paper_figures.py [results/corrado2024] [figures/paper]

Reads   <results>/PandaPush-v3/<condition>/ddpg/run_<seed>/evaluations.npz
Writes  <out>/fig1_reproduction.{svg,png}, fig2_dose_response.{svg,png}, fig3_mechanism.{svg,png},
        supp_seeds.{svg,png}, table1_results.csv (success at 1.8e5 updates), table3_budget.csv (four measurement
        points), table6_tests.csv (both tests), table5_pilots.csv (pilots) and paper_numbers.txt
        (every test, interval and count quoted in the text)

Conventions (stated in the paper):
- gradient updates = environment steps / 2 (train_freq 2), and / 4 for "x2 policy data" (twice the steps per update);
- the score of a run is the mean success of its 5 evaluations nearest 1.8e5 updates (80 test episodes each);
- a run "learned" if that score is >= 0.5;
- summaries are the interquartile mean (IQM) with 95% stratified-bootstrap intervals over seeds, as in Corrado & Hanna.
"""
import glob, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import trim_mean

RES = sys.argv[1] if len(sys.argv) > 1 else "results/corrado2024"
OUT = sys.argv[2] if len(sys.argv) > 2 else "figures/paper"
os.makedirs(OUT, exist_ok=True)
ENV = "PandaPush-v3"
AT = 1.8e5
RNG = np.random.default_rng(0)
B = 2000

plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight", "font.family": "DejaVu Sans",
                     "axes.titlelocation": "left", "svg.fonttype": "path"})
GREY, BLUE, ORANGE, GREEN, RED, PURPLE = "#8c8c8c", "#2b6cb0", "#d97706", "#2f855a", "#c0392b", "#6b46c1"


# Round-8 runs (pre-registered replication, PREREGISTRATION_round8.md) are analysed on their own once complete and are
# kept out of the paper's tables and figures: Push seeds 10-19 of four arms (also of the two H1 arms, round 14, and of the 2.5 cm push-only and corrected arms, round 10 amendment), and the Slide seeds that extend the pilot.
ROUND8 = {**{a: set(range(10, 20)) for a in ("no_da", "translate_goal", "m10_a1", "l10_a1", "m25_a1", "l25_a1", "r10_a1", "s10_a1")},
          **{a: set(range(3, 10)) for a in ("s_x1", "s_tg")}, **{a: set(range(2, 10)) for a in ("s_n10", "s_l10")}}
# arms of rounds 9-15, analysed separately
LATER_ARMS = {"mw_a1", "ms_a1", "mwl_a1", "rs10_a1", "rs25_a1", "qp10_a1", "qp25_a1", "ql10_a1", "ql25_a1", "f10_a1", "f25_a1", "nr10_a1",
              "tg_n4", "n10_n4", "d10_a1", "d25_a1", "mpw_a1", "mps_a1", "mpwl_a1", "v10_a1", "b02_a1", "b03_a1", "fs10_a1", "cp_a1"}
def load(arm, env=ENV, every_seed=False):
    runs = []
    for f in glob.glob(f"{RES}/{env}/{arm}/ddpg/run_*/evaluations.npz"):
        seed = int(f.split("run_")[-1].split(os.sep)[0])
        if seed in ROUND8.get(arm, ()) and not every_seed and not os.environ.get("INCLUDE_ROUND8"):
            continue
        d = np.load(f)
        per = 4 if arm == "x2_policy" else 2
        runs.append((seed, d["timesteps"] / per, d["successes"].mean(axis=1)))
    return sorted(runs)


def score(runs, at=AT):
    return np.array([s[np.argsort(np.abs(u - at))[:5]].mean() for _, u, s in runs])


iqm = lambda v, axis=None: trim_mean(v, 0.25, axis=axis)


def boot(v, f=iqm):
    v = np.asarray(v)
    idx = RNG.integers(0, len(v), (B, len(v)))
    return np.percentile([f(v[i]) for i in idx], [2.5, 97.5])


def curve(runs, xmax=2.0e5, step=5e3, rng=RNG):
    """IQM and 95% bootstrap band of the learning curves on a common grid of updates."""
    grid = np.arange(step, xmax + 1, step)
    Y = np.stack([np.interp(grid, u, s) for _, u, s in runs if u.max() >= xmax - step])
    Ys = np.stack([np.convolve(np.pad(y, 1, mode="edge"), np.ones(3) / 3, mode="valid") for y in Y])  # 3-evaluation smoothing
    m = iqm(Ys, axis=0)
    idx = rng.integers(0, len(Ys), (B, len(Ys)))
    bs = np.stack([iqm(Ys[i], axis=0) for i in idx])
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    return grid, m, lo, hi, len(Ys)


CONDS = [("no_da", "No augmentation (x1)"), ("x2_policy", "x2 policy data"), ("translate_goal", "TranslateGoal (exact)"),
         ("n02_a1", "Error 0.2 cm"), ("n03_a1", "Error 0.3 cm"), ("n05_a1", "Error 0.5 cm"), ("n10_a1", "Error 1 cm"),
         ("n25_a1", "Error 2.5 cm"), ("r10_a1", "1 cm, reward only"), ("s10_a1", "1 cm, state only"),
         ("m10_a1", "1 cm, pushes only"), ("m25_a1", "2.5 cm, pushes only"), ("l10_a1", "1 cm + correction"),
         ("l25_a1", "2.5 cm + correction")]
RUNS = {a: load(a) for a, _ in CONDS}
missing = [a for a, _ in CONDS if not RUNS[a]]
if missing:
    sys.exit(f"No runs found in {RES}/PandaPush-v3 for: {' '.join(missing)}.\nThis script needs every condition of the paper. "
             "To plot a few conditions of your own, use external/corrado2024/plot.py.")
S = {a: score(RUNS[a]) for a, _ in CONDS}

# ---------------- score at 1.8e5 updates (table1_results.csv) ----------------
with open(f"{OUT}/table1_results.csv", "w") as fh:
    fh.write("condition,label,n,seeds,iqm,ci_lo,ci_hi,mean,sd,learned\n")
    for a, lab in CONDS:
        v = S[a]; lo, hi = boot(v)
        fh.write(f'{a},"{lab}",'f"{len(v)},{' '.join(str(s) for s, _, _ in RUNS[a])},{iqm(v):.3f},{lo:.3f},{hi:.3f},"
                 f"{v.mean():.3f},{v.std(ddof=1):.3f},{int((v >= .5).sum())}\n")
# ---------------- robustness to the measurement point (table3_budget.csv) ----------------
with open(f"{OUT}/table3_budget.csv", "w") as fh:
    pts = [1.2e5, 1.5e5, 1.8e5, 2.0e5]
    fh.write("condition," + ",".join(f"learned_at_{int(p)}" for p in pts) + "\n")
    for a, lab in CONDS:
        fh.write(a + "," + ",".join(f"{int((score(RUNS[a], p) >= .5).sum())}/{len(RUNS[a])}" for p in pts) + "\n")

# ---------------- Fig. 1: reproduction, with every seed of the three conditions (0-19 for x1 and exact TranslateGoal) ----------------
fig, ax = plt.subplots(figsize=(3.5, 2.5))
for a, lab, c in [("x2_policy", "x2 policy data", ORANGE), ("translate_goal", "exact TranslateGoal", BLUE), ("no_da", "no augmentation (x1)", GREY)]:
    curve(RUNS[a], xmax=1.85e5)     # keeps the random stream, and so every interval below, as it was with 10 seeds
    g, m, lo, hi, n = curve(load(a, every_seed=True), xmax=1.85e5, rng=np.random.default_rng(1))
    ax.fill_between(g / 1e5, lo, hi, color=c, alpha=0.18, lw=0)
    ax.plot(g / 1e5, m, color=c, lw=1.6, label=f"{lab} (n={n})")
ax.axvline(AT / 1e5, color="#444444", lw=0.7, ls=":")
ax.text(AT / 1e5 - 0.03, 0.03, "measured\nhere", fontsize=7, ha="right", va="bottom", color="#444444")
ax.set_xlim(0, 1.9); ax.set_ylim(0, 1.0)
ax.set_xlabel("gradient updates (\u00d710\u2075)"); ax.set_ylabel("test success rate (IQM)")
ax.legend(loc="upper left")
fig.savefig(f"{OUT}/fig1_reproduction.svg"); fig.savefig(f"{OUT}/fig1_reproduction.png"); plt.close(fig)

# ---------------- Fig. 2: dose-response ----------------
SIG = [0, .2, .3, .5, 1, 2.5]
EV = ["translate_goal", "n02_a1", "n03_a1", "n05_a1", "n10_a1", "n25_a1"]
pos = np.arange(len(SIG)).astype(float)                     # categorical x: error sizes are not evenly spaced
fig, ax = plt.subplots(figsize=(3.5, 2.7))
b_lo, b_hi = boot(S["no_da"])
ax.axhspan(b_lo, b_hi, color=GREY, alpha=0.18, lw=0, label="no augmentation (IQM, 95% CI)"); ax.axhline(iqm(S["no_da"]), color=GREY, lw=0.9)
def series(arms, x, color, marker, label, dx):
    for a, xi in zip(arms, x):
        v = S[a]; jit = RNG.uniform(-0.07, 0.07, len(v))
        ax.scatter(xi + dx + jit, v, s=9, color=color, alpha=0.45, lw=0, zorder=3)
    m = [iqm(S[a]) for a in arms]; ci = np.array([boot(S[a]) for a in arms])
    ax.errorbar(np.asarray(x) + dx, m, yerr=[np.array(m) - ci[:, 0], ci[:, 1] - np.array(m)], color=color, marker=marker, ms=4.5,
                lw=1.3, capsize=2, zorder=4, label=label)
series(EV, pos, BLUE, "o", "error on every copy", 0.0)
series(["m10_a1", "m25_a1"], pos[[4, 5]], ORANGE, "s", "error on pushes only", -0.22)
series(["l10_a1", "l25_a1"], pos[[4, 5]], GREEN, "D", "every copy + correction", 0.22)
ax.set_xticks(pos)
ax.set_xticklabels([f"{t}\n{int((S[a] >= .5).sum())}/{len(S[a])}" for t, a in zip(["0", "0.2", "0.3", "0.5", "1", "2.5"], EV)])
ax.set_xlim(-0.5, len(SIG) - 0.5); ax.set_ylim(-0.02, 1.0); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
ax.set_xlabel("error \u03c3 in the augmented block position (cm)\n(second row: runs that learned, every copy)")
ax.set_ylabel("success at 1.8\u00d710\u2075 updates")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, columnspacing=1.0, handlelength=1.6)
fig.savefig(f"{OUT}/fig2_dose_response.svg"); fig.savefig(f"{OUT}/fig2_dose_response.png"); plt.close(fig)

# ---------------- Fig. 3: next state or reward, 1 cm (Fig. 4 of the paper is drawn by controls.py) ----------------
M = [("translate_goal", "exact\n(\u03c3 = 0)", BLUE), ("n10_a1", "every\ncopy", RED), ("s10_a1", "next state\nonly", RED),
     ("r10_a1", "reward\nonly", PURPLE)]
fig, ax = plt.subplots(figsize=(3.5, 2.2))
ax.axhspan(b_lo, b_hi, color=GREY, alpha=0.18, lw=0); ax.axhline(iqm(S["no_da"]), color=GREY, lw=0.9)
ax.text(3.45, iqm(S["no_da"]) + 0.09, "no augmentation", color="#666666", fontsize=7, ha="right", va="bottom")
for i, (a, lab, c) in enumerate(M):
    v = S[a]
    ax.scatter(i + RNG.uniform(-0.13, 0.13, len(v)), v, s=11, color=c, alpha=0.6, lw=0, zorder=3)
    ax.plot([i - 0.26, i + 0.26], [iqm(v)] * 2, color="black", lw=1.6, zorder=4)
    ax.text(i, 1.03, f"{int((v >= .5).sum())}/{len(v)}", ha="center", va="bottom", fontsize=7)
ax.set_xticks(range(len(M))); ax.set_xticklabels([m[1] for m in M])
ax.set_ylim(-0.02, 1.12); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_xlim(-0.5, len(M) - 0.5)
ax.set_ylabel("success at 1.8\u00d710\u2075 updates")
fig.savefig(f"{OUT}/fig3_mechanism.svg"); fig.savefig(f"{OUT}/fig3_mechanism.png"); plt.close(fig)

# ---------------- supplementary: every seed's learning curve ----------------
P4 = [("translate_goal", "exact (\u03c3 = 0)", BLUE), ("n10_a1", "1 cm, every copy", RED),
      ("l10_a1", "1 cm + correction", GREEN), ("l25_a1", "2.5 cm + correction", GREEN)]
fig, axs = plt.subplots(2, 2, figsize=(3.5, 3.0), sharex=True, sharey=True)
for ax, (a, lab, c) in zip(axs.flat, P4):
    for _, u, s in RUNS["no_da"]:
        k = u <= 2.0e5; ax.plot(u[k] / 1e5, np.convolve(np.pad(s[k], 1, mode="edge"), np.ones(3) / 3, mode="valid"), color="#c8c8c8", lw=0.6)
    for _, u, s in RUNS[a]:
        k = u <= 2.0e5; ax.plot(u[k] / 1e5, np.convolve(np.pad(s[k], 1, mode="edge"), np.ones(3) / 3, mode="valid"), color=c, lw=0.9, alpha=0.85)
    ax.set_title(f"{lab} (n={len(RUNS[a])})", fontsize=7)
    ax.set_ylim(-0.02, 1.02); ax.set_xlim(0, 2.0); ax.set_xticks([0, 1, 2])
for ax in axs[1]: ax.set_xlabel("updates (\u00d710\u2075)")
for ax in axs[:, 0]: ax.set_ylabel("success")
fig.tight_layout(h_pad=0.8, w_pad=0.6)
fig.savefig(f"{OUT}/supp_seeds.svg"); fig.savefig(f"{OUT}/supp_seeds.png"); plt.close(fig)

# ---------------- pilots (table5_pilots.csv) ----------------
from scipy.stats import fisher_exact, mannwhitneyu
PILOTS = [("PandaPush-v3", "d100_x1", "Push, delta 10 cm", "no augmentation"), ("PandaPush-v3", "d100_tg", "Push, delta 10 cm", "exact TranslateGoal"),
          ("PandaPush-v3", "d100_n03", "Push, delta 10 cm", "sigma 0.3 cm"), ("PandaPush-v3", "d100_n06", "Push, delta 10 cm", "sigma 0.6 cm"),
          ("PandaPush-v3", "d25_x1", "Push, delta 2.5 cm", "no augmentation"), ("PandaPush-v3", "d25_tg", "Push, delta 2.5 cm", "exact TranslateGoal"),
          ("PandaPush-v3", "d25_n015", "Push, delta 2.5 cm", "sigma 0.15 cm"), ("PandaPush-v3", "d25_n03", "Push, delta 2.5 cm", "sigma 0.3 cm"),
          ("PandaSlide-v3", "s_x1", "Slide, delta 5 cm", "no augmentation"), ("PandaSlide-v3", "s_tg", "Slide, delta 5 cm", "exact TranslateGoal"),
          ("PandaSlide-v3", "s_n10", "Slide, delta 5 cm", "sigma 1 cm"), ("PandaSlide-v3", "s_l10", "Slide, delta 5 cm", "sigma 1 cm, corrected")]
PR = {a: load(a, env) for env, a, _, _ in PILOTS}
HAVE_PILOTS = all(PR.values())     # the pilots are not used in the paper; without them, their table and lines are skipped
slide_end = min((u.max() for a in ("s_x1", "s_tg", "s_n10", "s_l10") for _, u, _ in PR[a]), default=0)
if not HAVE_PILOTS:
    print("pilot runs missing: table5_pilots.csv and the pilot lines are skipped")
else:
  with open(f"{OUT}/table5_pilots.csv", "w") as fh:
    fh.write("condition,setting,label,n,iqm_at_1.8e5,learned_at_1.8e5,iqm_at_common_end,common_end_updates\n")
    for env, a, setting, lab in PILOTS:
        v = score(PR[a]); end = slide_end if env == "PandaSlide-v3" else 2.0e5
        fh.write(f"{a},{setting},{lab},{len(v)},{iqm(v):.3f},{int((v >= .5).sum())},{iqm(score(PR[a], end)):.3f},{end:.0f}\n")

# ---------------- every other number quoted in the text ----------------
L = lambda v: int((np.asarray(v) >= .5).sum())
def fisher(a, b):
    a, b = np.concatenate([S[x] for x in a]), np.concatenate([S[x] for x in b])
    return L(a), len(a), L(b), len(b), fisher_exact([[L(a), len(a) - L(a)], [L(b), len(b) - L(b)]])[1]
out = []
# Push-only runs launched after H2 was written down (19 Dec): m10 seeds 4-9, m25 seeds 3-9. Since the v9 draft these
# 13 runs, not all 20, form the primary H2 test, because the first seven runs suggested H2.
S["m_late"] = np.r_[S["m10_a1"][[s for s, _, _ in RUNS["m10_a1"]].index(4):], S["m25_a1"][[s for s, _, _ in RUNS["m25_a1"]].index(3):]]
S["m_all"] = np.r_[S["m10_a1"], S["m25_a1"]]; S["n_pool"] = np.r_[S["n10_a1"], S["n25_a1"]]; S["l_pool"] = np.r_[S["l10_a1"], S["l25_a1"]]
prim = [("H1 reward-only vs state-only, 1 cm", ["r10_a1"], ["s10_a1"]),
        ("H2 later pushes-only runs vs every copy, 1+2.5 cm", ["m_late"], ["n_pool"]),
        ("H3 corrected vs every copy, 1+2.5 cm", ["l_pool"], ["n_pool"])]
res = [(name, *fisher(a, b)) for name, a, b in prim]
order = np.argsort([r[-1] for r in res]); adj = {}; running = 0.0
for k, i in enumerate(order):                                      # Holm step-down
    running = max(running, min(1.0, (len(res) - k) * res[i][-1])); adj[i] = running
out.append("PRIMARY TESTS (Fisher exact, two-sided; Holm over the three)")
for i, (name, la, na, lb, nb, p) in enumerate(res):
    out.append(f"  {name}: {la}/{na} vs {lb}/{nb}, p = {p:.2g}, Holm-adjusted {adj[i]:.2g}")
# ---------------- both tests for the comparisons quoted (table6_tests.csv) ----------------
BOTH = [("TranslateGoal vs x1", "translate_goal", "no_da"), ("x2 policy data vs TranslateGoal", "x2_policy", "translate_goal"),
        ("0.5 cm every copy vs TranslateGoal", "n05_a1", "translate_goal"), ("1 cm every copy vs x1", "n10_a1", "no_da"),
        ("2.5 cm every copy vs x1", "n25_a1", "no_da"), ("H1 reward only vs state only", "r10_a1", "s10_a1"),
        ("reward only vs TranslateGoal", "r10_a1", "translate_goal"), ("reward only vs x1", "r10_a1", "no_da"),
        ("0.2 cm every copy vs x1", "n02_a1", "no_da"), ("0.3 cm every copy vs x1", "n03_a1", "no_da"), ("state only vs x1", "s10_a1", "no_da"),
        ("corrected 1 cm vs corrected 2.5 cm", "l10_a1", "l25_a1"), ("state only vs every copy 1 cm", "s10_a1", "n10_a1"),
        ("H2 later pushes-only runs vs every copy", "m_late", "n_pool"), ("all pushes-only runs vs every copy", "m_all", "n_pool"),
        ("pushes only 1 cm vs every copy 1 cm", "m10_a1", "n10_a1"), ("pushes only 2.5 cm vs every copy 2.5 cm", "m25_a1", "n25_a1"),
        ("pushes only vs x1", "m_all", "no_da"), ("pushes only vs TranslateGoal", "m_all", "translate_goal"),
        ("H3 corrected vs every copy", "l_pool", "n_pool"), ("corrected 1 cm vs every copy 1 cm", "l10_a1", "n10_a1"),
        ("corrected 2.5 cm vs every copy 2.5 cm", "l25_a1", "n25_a1"), ("corrected vs x1", "l_pool", "no_da"),
        ("corrected vs TranslateGoal", "l_pool", "translate_goal"), ("corrected 1 cm vs TranslateGoal", "l10_a1", "translate_goal"),
        ("corrected 1 cm vs pushes only 1 cm", "l10_a1", "m10_a1"), ("corrected 2.5 cm vs pushes only 2.5 cm", "l25_a1", "m25_a1"),
        ("corrected 1 cm vs 0.3 cm every copy", "l10_a1", "n03_a1"), ("state only vs exact", "s10_a1", "translate_goal")]
with open(f"{OUT}/table6_tests.csv", "w") as fh:
    fh.write("comparison,learned_a,n_a,learned_b,n_b,fisher_p,mwu_p\n")
    out.append("BOTH TESTS (Fisher on runs learned, MWU on scores; uncorrected)")
    for name, a, b in BOTH:
        la, na, lb, nb, p = fisher([a], [b]); pm = mannwhitneyu(S[a], S[b]).pvalue
        fh.write(f"{name},{la},{na},{lb},{nb},{p:.3g},{pm:.3g}\n")
        out.append(f"  {name}: {la}/{na} vs {lb}/{nb}, Fisher p = {p:.2g}; MWU p = {pm:.2g}")
out.append("EXPLORATORY (uncorrected)")
for name, a, b in [("exact vs none", "translate_goal", "no_da"), ("x2 policy vs exact", "x2_policy", "translate_goal"),
                   ("0.5 cm vs exact", "n05_a1", "translate_goal"), ("reward-only vs exact", "r10_a1", "translate_goal"),
                   ("pushes-only 1 cm vs exact", "m10_a1", "translate_goal"), ("corrected 1 cm vs exact", "l10_a1", "translate_goal"),
                   ("corrected 1 cm vs pushes-only 1 cm", "l10_a1", "m10_a1"), ("1 cm every copy vs none", "n10_a1", "no_da"),
                   ("2.5 cm every copy vs none", "n25_a1", "no_da")]:
    la, na, lb, nb, p = fisher([a], [b])
    out.append(f"  {name}: {la}/{na} vs {lb}/{nb}, Fisher p = {p:.2g}; MWU p = {mannwhitneyu(S[a], S[b]).pvalue:.2g}")
tg_seeds = [s for s, _, _ in RUNS["translate_goal"]]
early, later = S["translate_goal"][:3], S["translate_goal"][3:]
out.append(f"  exact TranslateGoal, seeds 0-2 vs 3-9: {L(early)}/3 vs {L(later)}/7, Fisher p = {fisher_exact([[L(early), 3 - L(early)], [L(later), 7 - L(later)]])[1]:.2g}")
for s_, u, s in RUNS["translate_goal"]:
    if score([(s_, u, s)])[0] < .5:
        k = u <= AT + 1; out.append(f"  failed exact seed {s_}: success over its last 10 evaluations to 1.8e5 in [{s[k][-10:].min():.2f}, {s[k][-10:].max():.2f}]")
for d1, d2 in [("d100_n03", "d100_tg"), ("d100_n06", "d100_tg")] if HAVE_PILOTS else []:
    out.append(f"  pilot {d1} vs {d2}: MWU p = {mannwhitneyu(score(PR[d1]), score(PR[d2])).pvalue:.2g}")
out.append("THRESHOLD CHECK (runs learned at 1.8e5 with threshold 0.3 / 0.5 / 0.7)")
for a in ("translate_goal", "l10_a1"):
    out.append(f"  {a}: " + " / ".join(str(int((S[a] >= th).sum())) for th in (0.3, 0.5, 0.7)))
out.append("BREAK-EVEN ERROR sigma* (first crossing of the no-augmentation level, linear interpolation; 5,000 seed bootstraps)")
def crossing(vals, base):
    for i in range(1, len(SIG)):
        if vals[i] <= base:
            return SIG[i - 1] + (vals[i - 1] - base) / (vals[i - 1] - vals[i]) * (SIG[i] - SIG[i - 1]) if vals[i - 1] > base else np.nan
    return np.nan
for nm, f in [("mean", np.mean), ("IQM", iqm)]:
    point = crossing([f(S[a]) for a in EV], f(S["no_da"]))
    bs = []
    for _ in range(5000):
        r = lambda v: v[RNG.integers(0, len(v), len(v))]
        bs.append(crossing([f(r(S[a])) for a in EV], f(r(S["no_da"]))))
    bs = np.array(bs); ok = ~np.isnan(bs); lo, hi = np.percentile(bs[ok], [2.5, 97.5])
    out.append(f"  {nm}: {point:.2f} cm [{lo:.2f}, {hi:.2f}] = {100 * point / 5:.0f}% [{100 * lo / 5:.0f}, {100 * hi / 5:.0f}] of delta; "
               f"{(~ok).sum()} of 5000 resamples had no crossing")
# ---------------- further checks quoted in the text (asked for by reviewers) ----------------
def fp(a, b, th=.5):
    a, b = np.asarray(a), np.asarray(b)
    return fisher_exact([[int((a >= th).sum()), int((a < th).sum())], [int((b >= th).sum()), int((b < th).sum())]])[1]
sub = lambda arm, lo, at=AT: np.array([v for (s_, _, _), v in zip(RUNS[arm], score(RUNS[arm], at)) if s_ >= lo])
out.append("PRIMARY TESTS AT OTHER MEASUREMENT POINTS (Fisher p / MWU p, uncorrected)")
for at in (1.2e5, 1.5e5, 1.8e5, 2.0e5):
    T = {a: score(RUNS[a], at) for a in S if a in RUNS}
    nn, ll, mm = np.r_[T["n10_a1"], T["n25_a1"]], np.r_[T["l10_a1"], T["l25_a1"]], np.r_[sub("m10_a1", 4, at), sub("m25_a1", 3, at)]
    out.append(f"  {int(at)}: H1 {fp(T['r10_a1'], T['s10_a1']):.2g} / {mannwhitneyu(T['r10_a1'], T['s10_a1']).pvalue:.2g}; "
               f"H2 {fp(mm, nn):.2g} / {mannwhitneyu(mm, nn).pvalue:.2g}; H3 {fp(ll, nn):.2g} / {mannwhitneyu(ll, nn).pvalue:.2g}; "
               f"exact vs x1 MWU {mannwhitneyu(T['translate_goal'], T['no_da']).pvalue:.2g}")
out.append("H1 AT OTHER THRESHOLDS: " + ", ".join(f"{th}: {fp(S['r10_a1'], S['s10_a1'], th):.2g}" for th in (.3, .45, .5, .53, .7)))
ml, nl = np.r_[sub("m10_a1", 4), sub("m25_a1", 3)], np.r_[sub("n10_a1", 3), sub("n25_a1", 3)]
out.append(f"H2 WITH BOTH ARMS RESTRICTED TO RUNS LAUNCHED AFTER 19 DEC: {int((ml >= .5).sum())}/{len(ml)} vs {int((nl >= .5).sum())}/{len(nl)}, p = {fp(ml, nl):.2g}")
c_, e_ = [np.r_[[v for (s_, _, _), v in zip(RUNS[a], S[a]) if s_ in r]] for a, r in (("l10_a1", range(5, 10)), ("n10_a1", range(3, 8)))], None
cc = np.r_[c_[0], [v for (s_, _, _), v in zip(RUNS["l25_a1"], S["l25_a1"]) if s_ in range(5, 10)]]
ee = np.r_[c_[1], [v for (s_, _, _), v in zip(RUNS["n25_a1"], S["n25_a1"]) if s_ in range(3, 8)]]
out.append(f"SAME SESSIONS (R16-R20): corrected {int((cc >= .5).sum())}/{len(cc)} vs every copy {int((ee >= .5).sum())}/{len(ee)}, p = {fp(cc, ee):.2g}")
rb = np.random.default_rng(1)
def iqm_diff(a, b, B=10000):
    d = [iqm(rb.choice(a, len(a))) - iqm(rb.choice(b, len(b))) for _ in range(B)]
    return f"{iqm(a) - iqm(b):.2f} [{np.percentile(d, 2.5):.2f}, {np.percentile(d, 97.5):.2f}]"
out.append("IQM DIFFERENCES [95% bootstrap]: " + "; ".join(f"{n} {iqm_diff(S[a], S[b])}" for n, a, b in (
    ("exact - x1", "translate_goal", "no_da"), ("corrected 2.5 cm - exact", "l25_a1", "translate_goal"),
    ("pushes only 2.5 cm - exact", "m25_a1", "translate_goal"), ("corrected 2.5 cm - corrected 1 cm", "l25_a1", "l10_a1"))))
out.append("MEDIAN SCORE OF RUNS THAT LEARNED: " + ", ".join(f"{a} {np.median(S[a][S[a] >= .5]):.2f}" for a in ("translate_goal", "m25_a1", "l10_a1", "l25_a1")))
mean_ = [S[a].mean() for a in EV]; half = (mean_[0] + S["no_da"].mean()) / 2
out.append(f"HALF-BENEFIT ERROR (mean score halfway between exact and x1): {crossing(mean_, half):.2f} cm")
out.append("RUNS LONGER THAN 2e5 UPDATES (first update at which the 5-evaluation mean reaches 0.5; mean of the last 5 evaluations)")
for a in ("no_da", "n10_a1", "n25_a1"):
    for s_, u, v in RUNS[a]:
        if u.max() > 2.05e5:
            m5 = np.convolve(v, np.ones(5) / 5, "valid"); hit = u[2:-2][m5 >= .5]
            out.append(f"  {a} seed {s_}: to {int(u.max())}, reaches 0.5 at {int(hit[0]) if len(hit) else 'never'}, last 5: {v[-5:].mean():.2f}")
STUCK = lambda a: sum(np.convolve(v, np.ones(5) / 5, "valid")[u[2:-2] <= AT].max() <= .2 for _, u, v in RUNS[a])
LONG = [(a, s_, r) for a in ("no_da", "n10_a1", "n25_a1") for r in RUNS[a] for s_ in [r[0]] if r[1].max() > 2.6e5]
out.append("LONGER RUNS AT THE SAME POINT, 2.7e5 updates (mean of the 5 nearest evaluations): " + ", ".join(f"{a} seed {s_} {score([r], 2.7e5)[0]:.2f}" for a, s_, r in LONG))
out.append("RUNS WHOSE 5-EVALUATION MEAN NEVER EXCEEDED 0.2 BY 1.8e5: " + ", ".join(f"{a} {STUCK(a)}/{len(RUNS[a])}" for a, _ in CONDS if a != "x2_policy"))
out.append("H2 (later runs) AND H3 AT OTHER THRESHOLDS (Fisher p): " + ", ".join(
    f"{th}: {fp(S['m_late'], S['n_pool'], th):.2g} / {fp(S['l_pool'], S['n_pool'], th):.2g}" for th in (.3, .5, .7)))
out.append("SPEED OF THE CORRECTED RUNS (learned; Fisher p / MWU p)")
for at in (1.2e5, 1.5e5, 1.8e5):
    T = {a: score(RUNS[a], at) for a in ("l10_a1", "n03_a1", "translate_goal", "l25_a1", "m25_a1")}
    out.append(f"  {int(at)}: " + "; ".join(f"{n} {L(T[a])}/{len(T[a])} vs {L(T[b])}/{len(T[b])}, {fp(T[a], T[b]):.2g} / {mannwhitneyu(T[a], T[b]).pvalue:.2g}" for n, a, b in (
        ("corrected 1 cm vs exact", "l10_a1", "translate_goal"), ("corrected 1 cm vs 0.3 cm every copy", "l10_a1", "n03_a1"),
        ("corrected 2.5 cm vs pushes only 2.5 cm", "l25_a1", "m25_a1"))))
hb = []
for _ in range(5000):
    m = [rb.choice(S[a], len(S[a])).mean() for a in EV]; b0 = rb.choice(S["no_da"], len(S["no_da"])).mean()
    hb.append(crossing(m, (m[0] + b0) / 2) if m[0] > b0 else np.nan)
out.append(f"HALF-BENEFIT ERROR, 95% seed bootstrap: [{np.nanpercentile(hb, 2.5):.2f}, {np.nanpercentile(hb, 97.5):.2f}] cm")
m0 = [S[a].mean() for a in EV]; b0 = S["no_da"].mean(); i5 = EV.index("n05_a1"); w = np.sort(S["n05_a1"])
m1 = list(m0); m1[i5] = w[:-1].mean(); m2 = list(m0); m2[0] = 0.82
out.append(f"SENSITIVITY: sigma* without the one 0.5 cm run that learned ({w[-1]:.2f}): {crossing(m1, b0):.2f} cm; half-benefit error with an exact mean of 0.82 "
           f"(read from Corrado & Hanna): {crossing(m2, (0.82 + b0) / 2):.2f} cm, sigma* then {crossing(m2, b0):.2f} cm")
t_, x_ = S["translate_goal"], S["no_da"]; z_ = np.r_[t_, x_]; d_ = abs(t_.mean() - x_.mean())
pm_ = np.mean([abs((q := rb.permutation(z_))[:len(t_)].mean() - q[len(t_):].mean()) >= d_ - 1e-12 for _ in range(50000)])
out.append(f"MEAN SCORE exact {t_.mean():.2f} vs x1 {x_.mean():.2f}, permutation test of the means p = {pm_:.2g}")
c25, m25 = S["l25_a1"][S["l25_a1"] >= .5], S["m25_a1"][S["m25_a1"] >= .5]
out.append(f"2.5 cm, RUNS THAT LEARNED: corrected median {np.median(c25):.2f} vs pushes only {np.median(m25):.2f}, MWU p = {mannwhitneyu(c25, m25).pvalue:.2g} (post hoc)")
# locality correction: share of copies repaired, and the mean shift left in the augmented buffer (from the counters in the run logs)
import re as re_
def corr_counts(arm, seed):
    best = None
    for f in glob.glob(os.path.join(RES, "logs_R*", f"{arm}_s{seed}.log")) + glob.glob(os.path.join(RES, "..", "logs", f"{arm}_s{seed}.log")):   # Kaggle sessions, or <work>/logs of launch.py
        c = [(int(n), int(k)) for k, n in re_.findall(r"\[locality-correction\] (\d+)/(\d+)", open(f, errors="ignore").read())]
        if c and (best is None or len(c) > len(best)): best = c
    return best
out.append("LOCALITY CORRECTION (share of copies repaired in the first and last 1e5 steps; mean shift of all copies in the buffer when the 3-evaluation mean of success first reaches 0.2 and 0.5)")
for a, sg in (("l10_a1", 1.0), ("l25_a1", 2.5)):
    fst, lst, sh = {}, {}, {.2: [], .5: []}
    for s_, u, v in RUNS[a]:
        c = corr_counts(a, s_)
        if not c: continue
        n, k = np.r_[0, [x[0] for x in c]], np.r_[0, [x[1] for x in c]]
        fst[s_], lst[s_] = k[1] / n[1], (k[-1] - k[-2]) / (n[-1] - n[-2])
        m3 = np.convolve(v, np.ones(3) / 3, "same"); m3[0] = v[0]; m3[-1] = v[-1]
        for th in sh:
            hit = np.where(m3 >= th)[0]
            if len(hit):
                st = 2 * u[hit[0]]; sh[th].append((1 - np.interp(st, n, k) / st) * sg * np.sqrt(np.pi / 2))
    out.append(f"  {a}: first " + " ".join(f"{s_}:{x:.2f}" for s_, x in fst.items()) + "; last " + " ".join(f"{s_}:{x:.2f}" for s_, x in lst.items()))
    ok = [s_ for s_ in fst if lst[s_] < .95]
    if not ok or not all(sh.values()): out.append("    (training logs missing)"); continue
    out.append(f"    mean without runs that never approached the block: first {np.mean([fst[q] for q in ok]):.2f}, last {np.mean([lst[q] for q in ok]):.2f} (n = {len(ok)}); "
               + "; ".join(f"mean shift at success {th}: {min(x):.2f}-{max(x):.2f} cm (n = {len(x)})" for th, x in sh.items()) + f"; every copy at this sigma: {sg * np.sqrt(np.pi / 2):.2f} cm")
rb2 = np.random.default_rng(1)
dr = [iqm(rb2.choice(S["r10_a1"], 10)) - iqm(rb2.choice(S["translate_goal"], 10)) for _ in range(5000)]
out.append(f"IQM DIFFERENCE reward only - exact: {iqm(S['r10_a1']) - iqm(S['translate_goal']):.2f} [{np.percentile(dr, 2.5):.2f}, {np.percentile(dr, 97.5):.2f}]")
out.append("BREAK-EVEN ERROR AT OTHER MEASUREMENT POINTS (mean / IQM, cm): " + ", ".join(
    f"{at:.0f}: {crossing([score(RUNS[a], at).mean() for a in EV], score(RUNS['no_da'], at).mean()):.2f} / {crossing([iqm(score(RUNS[a], at)) for a in EV], iqm(score(RUNS['no_da'], at))):.2f}"
    for at in (1.2e5, 1.5e5, 1.8e5, 2.0e5)))
out.append("NO-AUGMENTATION MEAN SCORE at 1.2 / 1.5 / 1.8 / 2.0e5: " + " / ".join(f"{score(RUNS['no_da'], at).mean():.2f}" for at in (1.2e5, 1.5e5, 1.8e5, 2.0e5)))
if HAVE_PILOTS:
  D = {k: score(PR[k]) for k in ("d100_x1", "d100_tg", "d100_n03", "d100_n06")}; dn = np.r_[D["d100_n03"], D["d100_n06"]]
  out.append(f"PILOT delta = 10 cm: IQM x1 {iqm(D['d100_x1']):.2f}, exact {iqm(D['d100_tg']):.2f}, 0.3 cm {iqm(D['d100_n03']):.2f}, 0.6 cm {iqm(D['d100_n06']):.2f}; "
           f"both errors pooled vs x1 MWU p = {mannwhitneyu(dn, D['d100_x1']).pvalue:.2g}, vs exact p = {mannwhitneyu(dn, D['d100_tg']).pvalue:.2g}")
if load("tg_a05"):
  out.append("EARLY EXACT RUNS WITH alpha = 0.5 (seeds 0-2): " + ", ".join(f"{v:.2f}" for v in score(load("tg_a05"))))
out.append("COMPUTE (from monitor.csv: elapsed seconds of the last finished episode)")
hours = []
later = lambda f: int(f.split("run_")[-1].split(os.sep)[0]) in ROUND8.get(f.split(os.sep)[-4], ()) or f.split(os.sep)[-4] in LATER_ARMS
for f in glob.glob(f"{RES}/*/*/ddpg/run_*/monitor.csv"):
    if later(f) and not os.environ.get("INCLUDE_ROUND8"):
        continue
    try:
        last = open(f).read().strip().splitlines()[-1].split(",")
        hours.append(float(last[2]) / 3600)
    except (IndexError, ValueError):
        pass
n_all = sum(not later(f) or bool(os.environ.get("INCLUDE_ROUND8")) for f in glob.glob(f"{RES}/*/*/ddpg/run_*/evaluations.npz"))
out.append(f"  runs with evaluations: {n_all}; with timing logs: {len(hours)}; run-hours {sum(hours):.0f}; mean {np.mean(hours):.1f} h")
open(f"{OUT}/paper_numbers.txt", "w").write("\n".join(out) + "\n")
print("\n".join(out))
print("wrote figures and tables to", OUT)
