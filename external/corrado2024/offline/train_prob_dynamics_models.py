"""Round 13: PROBABILISTIC dynamics ensembles in the style of PETS/MBPO, trained on the same fork transitions as round 9.

Same data collection as train_dynamics_models.py (copied below, same seeds, so the same 49,732 transitions). Each of the
5 members is a 3 x 200 ReLU MLP with a Gaussian head (mean and log-variance of the block's x,y displacement in cm),
trained by Gaussian negative log-likelihood on a bootstrap sample, with PETS's learned soft bounds on the log-variance.
At augmentation time one member is chosen at random per copy and the displacement is SAMPLED from its Gaussian, as in
MBPO. Reports the held-out error as an equivalent sigma, with and without sampling, by kind of transition, and saves
push_prob_n2000.npz and push_prob_n40000.npz (plain numpy weights) and model_error_prob_fork.csv.

Usage: python train_prob_dynamics_models.py PATH_TO_PANDA_GYM_FORK OUT_DIR      Needs torch, numpy, scikit-learn.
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


import torch                                           # noqa: E402
torch.manual_seed(0); torch.set_num_threads(2)
cut = int(0.8 * len(X)); tr, te = np.arange(cut), np.arange(cut, len(X))
sx = StandardScaler().fit(X[tr])
Xs = sx.transform(X).astype(np.float32); Yf = Y.astype(np.float32)
rng_m = np.random.default_rng(1)


class Member(torch.nn.Module):
    def __init__(self, d_in=21, h=200, d_out=2):
        super().__init__()
        self.layers = torch.nn.ModuleList([torch.nn.Linear(d_in, h), torch.nn.Linear(h, h), torch.nn.Linear(h, h),
                                           torch.nn.Linear(h, 2 * d_out)])
        self.max_lv = torch.nn.Parameter(torch.full((d_out,), 0.5))
        self.min_lv = torch.nn.Parameter(torch.full((d_out,), -10.0))

    def forward(self, x):
        for k, l in enumerate(self.layers):
            x = l(x)
            if k < len(self.layers) - 1:
                x = torch.relu(x)
        mu, raw = x.chunk(2, dim=-1)
        lv = self.max_lv - torch.nn.functional.softplus(self.max_lv - raw)
        lv = self.min_lv + torch.nn.functional.softplus(lv - self.min_lv)
        return mu, lv


def fit(idx_train, idx_val, seed):
    torch.manual_seed(seed)
    net = Member(); opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
    xt, yt = torch.tensor(Xs[idx_train]), torch.tensor(Yf[idx_train])
    xv, yv = torch.tensor(Xs[idx_val]), torch.tensor(Yf[idx_val])
    best, best_state, bad = np.inf, None, 0
    for ep in range(400):
        perm = torch.randperm(len(xt))
        for i in range(0, len(xt), 256):
            b = perm[i:i + 256]
            mu, lv = net(xt[b])
            loss = (((mu - yt[b]) ** 2) * torch.exp(-lv) + lv).mean() + 0.01 * (net.max_lv.sum() - net.min_lv.sum())
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            mu, lv = net(xv); v = (((mu - yv) ** 2) * torch.exp(-lv) + lv).mean().item()
        if v < best - 1e-4:
            best, bad = v, 0; best_state = {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 15:
                break
    net.load_state_dict(best_state)
    return net


lines = ["train_n,prediction,category,count,mean_abs_error_cm,equivalent_sigma_cm,mean_predicted_std_cm"]
for n in (2000, 10000, 40000):
    pool = tr[:n]; nv = max(200, len(pool) // 10)
    val, fit_pool = pool[-nv:], pool[:-nv]
    nets = [fit(rng_m.choice(fit_pool, len(fit_pool), replace=True), val, seed=m) for m in range(5)]
    with torch.no_grad():
        preds = [net(torch.tensor(Xs[te])) for net in nets]
    MU = np.stack([o[0].numpy() for o in preds]); LV = np.stack([o[1].numpy() for o in preds])
    who = rng_m.integers(0, 5, len(te)); ar = np.arange(len(te))
    mu_m, sd_m = MU[who, ar], np.exp(0.5 * LV[who, ar])
    sampled = mu_m + sd_m * rng_m.normal(size=mu_m.shape)
    for name, pr in (("random member mean", mu_m), ("random member sampled", sampled)):
        err = pr - Y[te]
        for c, lab in ((0, "resting out of reach"), (1, "resting near gripper"), (2, "pushed")):
            s = cat[te] == c; e = np.linalg.norm(err[s], axis=1)
            lines.append(f"{n},{name},{lab},{s.sum()},{e.mean():.3f},{np.sqrt(np.mean(e ** 2) / 2):.3f},{np.sqrt(np.mean(sd_m[s] ** 2)):.3f}")
    if n in (2000, 40000):
        W = {"x_mean": sx.mean_.astype(np.float32), "x_scale": sx.scale_.astype(np.float32),
             "n_members": np.array(5), "n_layers": np.array(4), "prob": np.array(1)}
        for m, net in enumerate(nets):
            for k, l in enumerate(net.layers):
                W[f"m{m}_w{k}"] = l.weight.detach().numpy().T.astype(np.float32)
                W[f"m{m}_b{k}"] = l.bias.detach().numpy().astype(np.float32)
            W[f"m{m}_maxlv"] = net.max_lv.detach().numpy().astype(np.float32)
            W[f"m{m}_minlv"] = net.min_lv.detach().numpy().astype(np.float32)
        np.savez_compressed(os.path.join(out, f"push_prob_n{n}.npz"), **W)
        # check: the plain numpy forward pass reproduces torch's mean and log-variance
        xs = Xs[te[:500]]
        sp = lambda z: np.log1p(np.exp(-np.abs(z))) + np.maximum(z, 0)
        for m, net in enumerate(nets):
            h = xs
            for k in range(4):
                h = h @ W[f"m{m}_w{k}"] + W[f"m{m}_b{k}"]
                if k < 3:
                    h = np.maximum(h, 0)
            mu, raw = h[:, :2], h[:, 2:]
            lv = W[f"m{m}_maxlv"] - sp(W[f"m{m}_maxlv"] - raw); lv = W[f"m{m}_minlv"] + sp(lv - W[f"m{m}_minlv"])
            with torch.no_grad():
                tmu, tlv = net(torch.tensor(xs))
            assert np.abs(mu - tmu.numpy()).max() < 1e-3 and np.abs(lv - tlv.numpy()).max() < 1e-3, "forward mismatch"
    print(f"n={n} done ({time.time() - t0:.0f} s)", flush=True)
open(os.path.join(out, "model_error_prob_fork.csv"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
