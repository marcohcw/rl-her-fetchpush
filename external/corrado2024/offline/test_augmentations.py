"""Unit test of our augmentation classes on real transitions from the authors' panda-gym fork, without torch or SB3.

Usage: python test_augmentations.py PATCHED_UDA_DIR PANDA_GYM_FORK_DIR [DUMP.npz]
PATCHED_UDA_DIR is their repository with repro.patch and noisy_aug.patch applied and the model files copied into
augment/rl/augmentation_functions/panda/models/ (as setup.sh does). Feeds each class one real transition at a time,
as the training loop does, and checks what each class must do to the copy. Exits non-zero on any failure.
With DUMP.npz, also saves the seeded outputs of the classes that existed before round 10, so that two versions of
the patch can be compared (round 10 added only logging to them; their outputs must be identical).
"""
import sys, types
import numpy as np

uda, fork = sys.argv[1], sys.argv[2]
if not hasattr(np, "bool8"):
    np.bool8 = np.bool_
sys.modules.setdefault("torch", types.ModuleType("torch"))          # common.py imports torch but these classes don't use it
try:
    import gym  # noqa: F401
except ImportError:
    import gymnasium
    sys.modules["gym"] = types.ModuleType("gym"); sys.modules["gym"].spaces = gymnasium.spaces
    sys.modules["gym"].Env = gymnasium.Env; sys.modules["gym.spaces"] = gymnasium.spaces
sys.path[:0] = [fork, uda]
import os                                                            # noqa: E402
for pkg in ("augment", "augment.rl", "augment.rl.augmentation_functions", "augment.rl.augmentation_functions.panda"):
    m = types.ModuleType(pkg); m.__path__ = [os.path.join(uda, *pkg.split("."))]   # skip their __init__ files, which
    sys.modules[pkg] = m                                                          # import every MuJoCo task
from panda_gym.envs.panda_tasks import PandaPushEnv                 # noqa: E402
from augment.rl.augmentation_functions.panda.common import PANDA_AUG_FUNCTIONS as F   # noqa: E402

env = PandaPushEnv()
rng = np.random.default_rng(0)
XY, EE, BLK, VEL, G = [6, 7], slice(0, 3), slice(6, 9), [12, 13], slice(18, 21)

# real transitions: random actions half the time, otherwise drive the gripper into the block
T = []
for ep in range(40):
    o, _ = env.reset(seed=ep)
    for t in range(50):
        a = rng.uniform(-1, 1, 3) if ep % 2 else np.clip((o[BLK] - o[EE]) / 0.05 + 0.3 * rng.normal(size=3), -1, 1)
        o2, r, term, trunc, _ = env.step(a)
        T.append((o.copy(), o2.copy(), a.astype(np.float32), np.float32(r), bool(term)))
        o = o2
        if term:
            break
print(f"{len(T)} real transitions; block moved > 1 mm in {np.mean([np.linalg.norm(b[XY] - a[XY]) > 1e-3 for a, b, *_ in T]):.0%}")


def run(name, reps=1, seed=None, **kw):
    if seed is not None:
        np.random.seed(seed)
    aug = F[name](env=env, rbf_n=None, **kw)
    out = []
    for o, o2, a, r, d in T * reps:
        res = aug.augment(1, o[None].copy(), o2[None].copy(), a[None].copy(), np.array([r]), np.array([d]), [{}])
        ao, an, aa, ar, ad, ai = res
        out.append((o, o2, ao[0, 0], an[0, 0], ar[0, 0], ad[0, 0]))
    return out


fails = []
def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        fails.append(msg)


def common(name, out):
    # the copy keeps the real current state (except the goal), gets a new goal, and its reward matches its own next state
    check(all(np.allclose(ao[:18], o[:18]) for o, o2, ao, an, ar, ad in out), f"{name}: current state unchanged")
    check(np.mean([not np.allclose(ao[G], o[G]) for o, o2, ao, an, ar, ad in out]) > 0.99, f"{name}: goal relabelled")
    ok = [ar == (0.0 if np.linalg.norm(an[BLK] - an[G]) < 0.05 else -1.0) for o, o2, ao, an, ar, ad in out]
    check(all(ok), f"{name}: reward computed from the copy's own next block position")


mv = lambda o, o2: np.linalg.norm(o2[XY] - o[XY]) > 1e-3
cov = lambda o: np.linalg.norm(o[EE] - o[BLK]) > 0.10 and np.linalg.norm(o[VEL]) < 0.01

out = run("translate_goal"); common("translate_goal", out)
check(all(np.allclose(an[:18], o2[:18]) for o, o2, ao, an, ar, ad in out), "translate_goal: next state exact")

out = run("noisy_translate_goal", sigma=0.01); common("noisy(1 cm)", out)
e = np.array([an[XY] - o2[XY] for o, o2, ao, an, ar, ad in out])
check(abs(e.std() - 0.01) < 0.002, f"noisy(1 cm): x,y error sd {100 * e.std():.2f} cm (expected 1)")

out = run("moving_noisy_translate_goal", sigma=0.01); common("pushes only", out)
check(all(np.allclose(an[XY], o2[XY]) for o, o2, ao, an, ar, ad in out if not mv(o, o2)), "pushes only: resting copies exact")

out = run("lcc_noisy_translate_goal", sigma=0.01); common("noisy + correction", out)
check(all(np.allclose(an[XY], o[XY]) for o, o2, ao, an, ar, ad in out if cov(o)), "noisy + correction: covered copies set to current x,y")

out = run("reward_noisy_translate_goal", sigma=0.01)
check(all(np.allclose(an[:18], o2[:18]) for o, o2, ao, an, ar, ad in out), "reward only: stored next state exact")

out = run("state_noisy_translate_goal", sigma=0.01)
check(np.mean([not np.allclose(an[XY], o2[XY]) for o, o2, ao, an, ar, ad in out]) > 0.99, "state only: stored next x,y noisy")

for n, corr in ((2000, 0), (40000, 0), (2000, 1)):
    name = f"model(n={n}{', corrected' if corr else ''})"
    out = run("model_translate_goal", model_n=n, correct=corr); common(name, out)
    err = {c: [] for c in ("rest far", "rest near", "push")}
    for o, o2, ao, an, ar, ad in out:
        c = "push" if mv(o, o2) else ("rest far" if cov(o) else "rest near")
        err[c].append(np.sum((an[XY] - o2[XY]) ** 2))
    sig = {c: 100 * np.sqrt(np.mean(v) / 2) for c, v in err.items() if v}
    print("    equivalent sigma (cm): " + ", ".join(f"{c} {s:.3f}" for c, s in sig.items()))
    check(all(np.isfinite(an).all() for o, o2, ao, an, ar, ad in out), f"{name}: finite predictions")
    check(sig["push"] < 2.0, f"{name}: push error below 2 cm")
    if corr:
        check(all(np.allclose(an[XY], o[XY]) for o, o2, ao, an, ar, ad in out if cov(o)), f"{name}: covered copies set to current x,y")

# ---- round 10 (skipped when testing an older patch that lacks these classes) ----
for _ in range(1 if "resting_noisy_translate_goal" in F else 0):
  out = run("resting_noisy_translate_goal", sigma=0.01); common("rest only", out)
  check(all(np.allclose(an[XY], o2[XY]) for o, o2, ao, an, ar, ad in out if mv(o, o2)), "rest only: push copies exact")
  check(np.mean([not np.allclose(an[XY], o2[XY]) for o, o2, ao, an, ar, ad in out if not mv(o, o2)]) > 0.99,
        "rest only: resting copies noisy")

  for match, rule in ((0, lambda o, o2: mv(o, o2)), (1, lambda o, o2: not cov(o))):   # 0 = push, 1 = lcc, as in runs.txt
      name = f"matched random ({match})"
      out = run("matched_random_noisy_translate_goal", reps=20, sigma=0.01, match=match); common(name, out)
      m = np.array([rule(o, o2) for o, o2, ao, an, ar, ad in out])
      z = np.array([not np.allclose(an[XY], o2[XY]) for o, o2, ao, an, ar, ad in out])
      print(f"    matching share {m.mean():.1%}, noised share {z.mean():.1%}, "
            f"P(noised | match) {z[m].mean():.1%}, P(noised | no match) {z[~m].mean():.1%}")
      check(abs(z.mean() - m.mean()) < 0.02, f"{name}: noised share matches the rule's share within 2 points")
      check(abs(z[m].mean() - z[~m].mean()) < 0.03, f"{name}: noise does not target the matching copies")

# ---- round 11 ----
for _ in range(1 if "region_noisy_translate_goal" in F else 0):
  for region, rule in ((0, lambda o, o2: cov(o)), (1, lambda o, o2: (not cov(o)) and np.linalg.norm(o[VEL]) < 0.01 and not mv(o, o2))):
      name = f"region {region}"
      out = run("region_noisy_translate_goal", sigma=0.01, region=region); common(name, out)
      sel = np.array([rule(o, o2) for o, o2, ao, an, ar, ad in out])
      z = np.array([not np.allclose(an[XY], o2[XY]) for o, o2, ao, an, ar, ad in out])
      print(f"    selected share {sel.mean():.1%}; noisy among selected {z[sel].mean():.1%}, among others {z[~sel].mean():.1%}")
      check(z[sel].mean() > 0.99 and z[~sel].mean() == 0, f"{name}: error exactly on the selected copies")
  # four copies per real transition (--aug-n 4): each copy must get its own goal and its own noise
  aug = F["noisy_translate_goal"](env=env, rbf_n=None, sigma=0.01)
  diffs, goals = [], []
  for o, o2, a, r, d in T[:300]:
      ao, an, aa, ar, ad, ai = aug.augment(4, o[None].copy(), o2[None].copy(), a[None].copy(), np.array([r]), np.array([d]), [{}])
      e = an[:, 0, XY] - o2[XY]
      diffs.append(np.linalg.norm(e[0] - e[1:], axis=-1).min()); goals.append(len({tuple(np.round(g, 6)) for g in ao[:, 0, G]}))
  check(min(diffs) > 0 and np.mean(goals) > 3.9, f"aug-n 4: copies get independent noise (min pairwise gap {100 * min(diffs):.3f} cm) and goals (mean {np.mean(goals):.2f} distinct of 4)")

# ---- round 12 ----
for _ in range(1 if "discard_noisy_translate_goal" in F else 0):
  aug = F["discard_noisy_translate_goal"](env=env, rbf_n=None, sigma=0.01)
  kept, dropped_ok, n_cov = [], True, 0
  for o, o2, a, r, d in T:
      res = aug.augment(1, o[None].copy(), o2[None].copy(), a[None].copy(), np.array([r]), np.array([d]), [{}])
      if cov(o):
          n_cov += 1; dropped_ok &= res[0] is None
      else:
          kept.append((o, o2, res[0][0, 0], res[1][0, 0], res[3][0, 0], res[4][0, 0]))
  check(dropped_ok, f"discard: all {n_cov} covered transitions get no copy")
  check(len(kept) == len(T) - n_cov, "discard: every other transition gets one copy")
  common("discard (kept copies)", kept)
  check(np.mean([not np.allclose(an[XY], o2[XY]) for o, o2, ao, an, ar, ad in kept]) > 0.99, "discard: kept copies carry the error")

# ---- round 13 ----
import os as _os
for _ in range(1 if _os.path.exists(_os.path.join(uda, "augment/rl/augmentation_functions/panda/models/push_prob_n2000.npz")) else 0):
  for n, corr in ((2000, 0), (40000, 0), (2000, 1)):
      name = f"prob model(n={n}{', corrected' if corr else ''})"
      np.random.seed(0)
      out = run("model_translate_goal", model_n=n, correct=corr, prob=1); common(name, out)
      out2 = run("model_translate_goal", model_n=n, correct=corr, prob=1)
      err = {c: [] for c in ("rest far", "rest near", "push")}
      for o, o2, ao, an, ar, ad in out:
          c = "push" if mv(o, o2) else ("rest far" if cov(o) else "rest near")
          err[c].append(np.sum((an[XY] - o2[XY]) ** 2))
      sig = {c: 100 * np.sqrt(np.mean(v) / 2) for c, v in err.items() if v}
      print("    equivalent sigma with sampling (cm): " + ", ".join(f"{c} {s_:.3f}" for c, s_ in sig.items()))
      check(all(np.isfinite(an).all() for o, o2, ao, an, ar, ad in out), f"{name}: finite predictions")
      differ = np.mean([not np.allclose(a[3][XY], b[3][XY]) for a, b in zip(out, out2) if not (corr and cov(a[0]))])
      check(differ > 0.99, f"{name}: two passes give different samples ({differ:.0%} of uncorrected copies)")
      if corr:
          check(all(np.allclose(an[XY], o[XY]) for o, o2, ao, an, ar, ad in out if cov(o)), f"{name}: covered copies set to current x,y")

# ---- round 14 ----
for _ in range(1 if "drift_translate_goal" in F else 0):
  out = run("velocity_noisy_translate_goal", sigma=0.01, seed=5); common("velocity-consistent", out)
  e = np.array([an[XY] - o2[XY] for o, o2, ao, an, ar, ad in out]); dv = np.array([an[VEL] - o2[VEL] for o, o2, ao, an, ar, ad in out])
  check(np.allclose(dv, e / 0.04, atol=1e-4), "velocity-consistent: velocity changes by shift / 0.04 s")
  check(abs(e.std() - 0.01) < 5e-4, f"velocity-consistent: shift s.d. {100 * e.std():.3f} cm")
  rest_ = [i for i in range(18) if i not in XY + VEL]
  check(all(np.allclose(an[rest_], o2[rest_]) for o, o2, ao, an, ar, ad in out), "velocity-consistent: every other entry exact")
  out = run("drift_translate_goal", sigma=0.003, seed=6); common("drift", out)
  e = np.array([an[XY] - o2[XY] for o, o2, ao, an, ar, ad in out])
  check(np.ptp(e, axis=0).max() < 1e-6 and abs(np.linalg.norm(e[0]) - 0.003 * np.sqrt(np.pi / 2)) < 1e-6,
        f"drift: one constant shift of {100 * np.linalg.norm(e[0]):.3f} cm on every copy")
  out = run("flip_matched_state_noisy_translate_goal", sigma=0.01, seed=7, reps=20)
  sel = np.array([not np.allclose(an[XY], o2[XY]) for o, o2, ao, an, ar, ad in out])
  succ = lambda q, g: np.linalg.norm(q - g) < 0.05
  check(all(ar == (0.0 if succ(o2[BLK], an[G]) else -1.0) for o, o2, ao, an, ar, ad in out), "flip-matched: reward from the true position")
  check(all(succ(o2[BLK], an[G]) != succ(an[BLK], an[G]) for (o, o2, ao, an, ar, ad), z in zip(out, sel) if z), "flip-matched: shifted copies are exactly label flips")
  rw = run("reward_noisy_translate_goal", sigma=0.01, seed=7, reps=20)
  fl = np.mean([ar != (0.0 if succ(o2[BLK], an[G]) else -1.0) for o, o2, ao, an, ar, ad in rw])
  print(f"    share of copies disturbed: flip-matched state {sel.mean():.2%}, reward only {fl:.2%}")
  check(abs(sel.mean() - fl) < 0.004, "flip-matched: same share of copies disturbed as reward-only")

# ---- round 15 ----
if "duplicate_transition" in F:
  out = run("duplicate_transition", seed=8)
  check(all(np.array_equal(ao, o) and np.array_equal(an, o2) for o, o2, ao, an, ar, ad in out), "duplicate: state, next state and goal identical to the real transition")
  check(all(ar == r and ad == d for (o, o2, a, r, d), (_, _, ao, an, ar, ad) in zip(T, out)), "duplicate: reward and terminal flag identical")

if len(sys.argv) > 3:
    dump = {}
    for name, kw in (("noisy_translate_goal", {}), ("moving_noisy_translate_goal", {}), ("lcc_noisy_translate_goal", {}),
                     ("reward_noisy_translate_goal", {}), ("state_noisy_translate_goal", {})):
        out = run(name, seed=123, sigma=0.01, **kw)
        dump[name] = np.array([np.concatenate([an, [ar, ad]]) for o, o2, ao, an, ar, ad in out])
        dump[name + "_goal"] = np.array([ao[G] for o, o2, ao, an, ar, ad in out])
    for n, corr in ((2000, 0), (2000, 1)):
        out = run("model_translate_goal", seed=123, model_n=n, correct=corr)
        dump[f"model{n}_{corr}"] = np.array([np.concatenate([an, [ar, ad]]) for o, o2, ao, an, ar, ad in out])
    np.savez(sys.argv[3], **dump)
    print(f"saved seeded outputs to {sys.argv[3]}")

print("ALL PASSED" if not fails else f"{len(fails)} FAILED")
sys.exit(1 if fails else 0)
