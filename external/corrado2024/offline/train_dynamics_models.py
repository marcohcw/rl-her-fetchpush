"""Learned dynamics models for the round-9 experiment, trained on the authors' panda-gym fork (the env the RL runs use).

1. Collects PandaPush-v3 transitions from the fork (branch sb3, commit 3fed800) with three behaviour policies:
   random actions, scripted pushing, and scripted pushing with heavy action noise (1/3 of episodes each).
2. Trains MBPO-style ensembles (5 MLPs, 3 x 200 ReLU units, each on a bootstrap sample) that predict the block's
   x,y displacement in one step from the 18-D observation and the 3-D action, with 2k, 10k and 40k training transitions.
3. Reports the test error separately for resting blocks out of the gripper's reach (what the locality-consistency
   correction covers), other resting blocks, and pushed blocks.
4. Saves the 2k ("weak") and 40k ("strong") ensembles as plain numpy weights, so the RL code needs no scikit-learn:
   <out>/push_dyn_n2000.npz, <out>/push_dyn_n40000.npz, and the table as <out>/model_error_fork.csv.

Usage: python train_dynamics_models.py PATH_TO_PANDA_GYM_FORK OUT_DIR     (about 7 minutes on 2 CPU cores)
Needs numpy, scikit-learn, gymnasium, pybullet. The fork is imported from PATH_TO_PANDA_GYM_FORK, not installed.
"""
import os, sys, time
import numpy as np

fork, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
if not hasattr(np, "bool8"):                       # the fork predates numpy 2
    np.bool8 = np.bool_
sys.path.insert(0, fork)
try:                                                # the fork imports `spaces` from old gym; gymnasium's are compatible
    import gym  # noqa: F401
except ImportError:
    import types, gymnasium
    sys.modules["gym"] = types.ModuleType("gym"); sys.modules["gym"].spaces = gymnasium.spaces
    sys.modules["gym"].Env = gymnasium.Env; sys.modules["gym.spaces"] = gymnasium.spaces
import panda_gym                                    # noqa: E402
assert os.path.abspath(panda_gym.__file__).startswith(os.path.abspath(fork)), "imported the wrong panda_gym"
from panda_gym.envs.panda_tasks import PandaPushEnv  # noqa: E402
from sklearn.neural_network import MLPRegressor     # noqa: E402
from sklearn.preprocessing import StandardScaler    # noqa: E402

EE, BLK, VEL, GOAL = slice(0, 3), slice(6, 9), slice(12, 14), slice(18, 21)   # flat observation layout of the fork
env = PandaPushEnv()
rng = np.random.default_rng(0)


def scripted(o, phase, noise):
    ee, blk, g = o[EE], o[BLK], o[GOAL]
    d = g[:2] - blk[:2]; d = d / (np.linalg.norm(d) + 1e-9)
    behind = np.r_[blk[:2] - 0.05 * d, blk[2]]
    if phase == 0:
        tgt = behind + np.r_[0, 0, 0.04] if np.linalg.norm(ee[:2] - behind[:2]) > 0.015 else behind
        if np.linalg.norm(ee - behind) < 0.015:
            phase = 1
    else:
        tgt = np.r_[blk[:2] + 0.03 * d, blk[2]]
    return np.clip(np.clip((tgt - ee) / 0.05, -1, 1) + noise * rng.normal(size=3), -1, 1), phase


t0 = time.time()
S, A, S2 = [], [], []
for ep in range(1400):
    o, _ = env.reset(seed=ep)
    kind, phase = ep % 3, 0
    for t in range(50):
        if kind == 0:
            a = rng.uniform(-1, 1, 3)
        else:
            a, phase = scripted(o, phase, 0.2 if kind == 1 else 0.6)
        o2, r, term, trunc, _ = env.step(a)
        S.append(o[:18].copy()); A.append(a.copy()); S2.append(o2[:18].copy())
        o = o2
        if term:
            break
S, A, S2 = (np.array(x, dtype=np.float64) for x in (S, A, S2))
X = np.c_[S, A]
Y = 100 * (S2[:, 6:8] - S[:, 6:8])                  # block x,y displacement, cm
disp = np.linalg.norm(Y, axis=1)
dist = np.linalg.norm(S[:, EE] - S[:, BLK], axis=1)
speed = np.linalg.norm(S[:, VEL], axis=1)
cover = (dist > 0.10) & (speed < 0.01)
cat = np.where(cover & (disp <= 0.1), 0, np.where(disp > 0.1, 2, 1))
print(f"fork: {len(X)} transitions in {time.time() - t0:.0f} s; moved > 1 mm {np.mean(disp > 0.1):.1%}; "
      f"rule covers {cover.mean():.1%} with {(cover & (disp > 0.1)).sum()} violations; "
      f"median push step {np.median(disp[disp > 0.1]):.2f} cm", flush=True)

cut = int(0.8 * len(X)); tr, te = np.arange(cut), np.arange(cut, len(X))
sx = StandardScaler().fit(X[tr])
rng_m = np.random.default_rng(1)
lines = ["train_n,prediction,category,count,mean_abs_error_cm,equivalent_sigma_cm"]
for n in (2000, 10000, 40000):
    nets = []
    for m in range(5):
        idx = rng_m.choice(tr[:n], n, replace=True)
        nets.append(MLPRegressor(hidden_layer_sizes=(200, 200, 200), learning_rate_init=1e-3, batch_size=256,
                                 max_iter=150, early_stopping=True, n_iter_no_change=10,
                                 random_state=m).fit(sx.transform(X[idx]), Y[idx]))
    P = np.stack([net.predict(sx.transform(X[te])) for net in nets])
    member = P[rng_m.integers(0, 5, len(te)), np.arange(len(te))]
    for name, pr in (("ensemble mean", P.mean(0)), ("random member", member)):
        err = pr - Y[te]
        for c, lab in ((0, "resting out of reach"), (1, "resting near gripper"), (2, "pushed")):
            e = np.linalg.norm(err[cat[te] == c], axis=1)
            lines.append(f"{n},{name},{lab},{len(e)},{e.mean():.3f},{np.sqrt(np.mean(e ** 2) / 2):.3f}")
    if n in (2000, 40000):
        W = {"x_mean": sx.mean_.astype(np.float32), "x_scale": sx.scale_.astype(np.float32),
             "n_members": np.array(5), "n_layers": np.array(len(nets[0].coefs_))}
        for m, net in enumerate(nets):
            assert net.activation == "relu" and net.out_activation_ == "identity"
            for k, (w, b) in enumerate(zip(net.coefs_, net.intercepts_)):
                W[f"m{m}_w{k}"] = w.astype(np.float32); W[f"m{m}_b{k}"] = b.astype(np.float32)
        np.savez_compressed(os.path.join(out, f"push_dyn_n{n}.npz"), **W)
        # check: the plain numpy forward pass reproduces scikit-learn's predictions
        xs = ((X[te[:500]] - W["x_mean"]) / W["x_scale"]).astype(np.float32)
        for m, net in enumerate(nets):
            h = xs
            for k in range(int(W["n_layers"])):
                h = h @ W[f"m{m}_w{k}"] + W[f"m{m}_b{k}"]
                if k < int(W["n_layers"]) - 1:
                    h = np.maximum(h, 0)
            assert np.abs(h - net.predict(sx.transform(X[te[:500]]))).max() < 1e-3, "numpy forward pass mismatch"
    print(f"n={n} done ({time.time() - t0:.0f} s)", flush=True)
open(os.path.join(out, "model_error_fork.csv"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
