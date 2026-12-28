"""Error of the saved dynamics models on transitions unlike their training data (supplementary, not quoted in the paper).

Usage: python shifted_error.py PATCHED_UDA_DIR PANDA_GYM_FORK_DIR OUT.csv [EPISODES]
The models were trained on random and scripted pushing (train_dynamics_models.py, train_prob_dynamics_models.py). Here
half the episodes take random actions and half drive the gripper straight into the block with action noise, as in
test_augmentations.py. Reports, by kind of transition, the sigma of an isotropic Gaussian with the same mean squared
planar error, using the training-time class (one random member per prediction; Gaussian members are sampled).
"""
import os, sys, types
import numpy as np

uda, fork, out = sys.argv[1:4]
episodes = int(sys.argv[4]) if len(sys.argv) > 4 else 400
if not hasattr(np, "bool8"):
    np.bool8 = np.bool_
sys.modules.setdefault("torch", types.ModuleType("torch"))
try:
    import gym  # noqa: F401
except ImportError:
    import gymnasium
    sys.modules["gym"] = types.ModuleType("gym"); sys.modules["gym"].spaces = gymnasium.spaces
    sys.modules["gym"].Env = gymnasium.Env; sys.modules["gym.spaces"] = gymnasium.spaces
sys.path[:0] = [fork, uda]
for pkg in ("augment", "augment.rl", "augment.rl.augmentation_functions", "augment.rl.augmentation_functions.panda"):
    m = types.ModuleType(pkg); m.__path__ = [os.path.join(uda, *pkg.split("."))]
    sys.modules[pkg] = m
from panda_gym.envs.panda_tasks import PandaPushEnv                 # noqa: E402
from augment.rl.augmentation_functions.panda.common import PANDA_AUG_FUNCTIONS as F   # noqa: E402

env, rng = PandaPushEnv(), np.random.default_rng(1)
XY, EE, BLK, VEL = [6, 7], slice(0, 3), slice(6, 9), [12, 13]
T = []
for ep in range(episodes):
    o, _ = env.reset(seed=1000 + ep)
    for t in range(50):
        a = rng.uniform(-1, 1, 3) if ep % 2 else np.clip((o[BLK] - o[EE]) / 0.05 + 0.3 * rng.normal(size=3), -1, 1)
        o2, r, term, trunc, _ = env.step(a)
        T.append((o.copy(), o2.copy(), a.astype(np.float32), np.float32(r), bool(term)))
        o = o2
        if term:
            break
S, N = np.array([t[0] for t in T]), np.array([t[1] for t in T])
moved = np.linalg.norm(N[:, XY] - S[:, XY], axis=1) > 1e-3
far = (np.linalg.norm(S[:, EE] - S[:, BLK], axis=1) > .10) & (np.linalg.norm(S[:, VEL], axis=1) < .01)
kinds = {"resting out of reach": ~moved & far, "resting near gripper": ~moved & ~far, "pushed": moved}
lines = ["train_n,members,category,count,equivalent_sigma_cm"]
np.random.seed(0)
for prob in (0, 1):
    for n in (2000, 40000):
        aug = F["model_translate_goal"](env=env, rbf_n=None, model_n=n, **({"prob": 1} if prob else {}))
        P = np.array([aug.augment(1, o[None].copy(), o2[None].copy(), a[None].copy(), np.array([r]), np.array([d]), [{}])[1][0, 0]
                      for o, o2, a, r, d in T])
        e2 = ((P[:, XY] - N[:, XY]) ** 2).sum(1)
        for k, i in kinds.items():
            lines.append(f"{n},{'gaussian sampled' if prob else 'deterministic'},{k},{i.sum()},{100 * np.sqrt(e2[i].mean() / 2):.3f}")
open(out, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
