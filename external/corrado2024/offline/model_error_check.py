"""Offline check: where would a learned dynamics model put its errors on PandaPush-v3?

Collects transitions with random and scripted pushing policies, trains MBPO-style ensembles of 5 MLPs (sklearn) to
predict the block's x,y displacement from (observation, action) with 2k, 10k and 40k training transitions, and reports
the test error separately for resting blocks out of the gripper's reach (the cases the locality-consistency correction
covers), other resting blocks, and pushed blocks. Needs: panda-gym 3.0.7, gymnasium, pybullet, scikit-learn, numpy.
Usage: python model_error_check.py [out_dir]     (about 6 minutes on 2 CPU cores)
"""
import sys, os, time
import numpy as np, gymnasium as gym, panda_gym  # noqa: F401
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

out = sys.argv[1] if len(sys.argv) > 1 else "."
os.makedirs(out, exist_ok=True)
env = gym.make("PandaPush-v3"); rng = np.random.default_rng(0)

def scripted(o, g, phase, noise):
    ee, blk = o["observation"][0:3], o["observation"][6:9]
    d = g[:2] - blk[:2]; d = d / (np.linalg.norm(d) + 1e-9)
    behind = np.r_[blk[:2] - 0.05 * d, blk[2]]
    if phase == 0:
        tgt = behind + np.r_[0, 0, 0.04] if np.linalg.norm(ee[:2] - behind[:2]) > 0.015 else behind
        if np.linalg.norm(ee - behind) < 0.015: phase = 1
    else:
        tgt = np.r_[blk[:2] + 0.03 * d, blk[2]]
    return np.clip(np.clip((tgt - ee) / 0.05, -1, 1) + noise * rng.normal(size=3), -1, 1), phase

S, A, S2 = [], [], []
for ep in range(1400):                       # 1/3 random, 1/3 scripted pushing, 1/3 scripted with heavy noise
    o, _ = env.reset(seed=ep); kind, phase = ep % 3, 0
    for t in range(50):
        a = rng.uniform(-1, 1, 3) if kind == 0 else scripted(o, o["desired_goal"], phase, 0.2 if kind == 1 else 0.6)
        if kind: a, phase = a
        o2, r, term, trunc, _ = env.step(a)
        S.append(o["observation"].copy()); A.append(a.copy()); S2.append(o2["observation"].copy()); o = o2
        if term or trunc: break
S, A, S2 = map(np.array, (S, A, S2))
X = np.c_[S, A]; Y = 100 * (S2[:, 6:8] - S[:, 6:8]); disp = np.linalg.norm(Y, axis=1)
dist = np.linalg.norm(S[:, 0:3] - S[:, 6:9], axis=1); speed = np.linalg.norm(S[:, 12:14], axis=1)
cat = np.where((dist > 0.10) & (speed < 0.01) & (disp <= 0.1), 0, np.where(disp > 0.1, 2, 1))
cut = int(0.8 * len(X)); tr, te = np.arange(cut), np.arange(cut, len(X))
sx = StandardScaler().fit(X[tr]); rng = np.random.default_rng(1)
lines = [f"{len(X)} transitions; test {len(te)}; median push step {np.median(disp[disp > 0.1]):.2f} cm",
         "train_n,prediction,category,count,mean_abs_error_cm,equivalent_sigma_cm"]
for n in (2000, 10000, 40000):
    P = []
    for m in range(5):
        idx = rng.choice(tr[:n], n, replace=True)
        net = MLPRegressor(hidden_layer_sizes=(200, 200, 200), learning_rate_init=1e-3, batch_size=256, max_iter=150,
                           early_stopping=True, n_iter_no_change=10, random_state=m).fit(sx.transform(X[idx]), Y[idx])
        P.append(net.predict(sx.transform(X[te])))
    P = np.stack(P); member = P[rng.integers(0, 5, len(te)), np.arange(len(te))]
    for name, pr in (("ensemble mean", P.mean(0)), ("random member", member)):
        err = pr - Y[te]
        for c, lab in ((0, "resting out of reach"), (1, "resting near gripper"), (2, "pushed")):
            e = np.linalg.norm(err[cat[te] == c], axis=1)
            lines.append(f"{n},{name},{lab},{len(e)},{e.mean():.3f},{np.sqrt(np.mean(e ** 2) / 2):.3f}")
open(os.path.join(out, "model_error_check.csv"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
