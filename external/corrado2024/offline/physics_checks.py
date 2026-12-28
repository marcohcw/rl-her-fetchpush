"""Physics numbers quoted in the paper, recomputed in the authors' panda-gym fork (the env the RL runs use).

1. The locality-consistency rule (block at rest, planar speed < 1 cm/s, and end effector > 10 cm from it): on
   transitions from random and scripted pushing, how often it applies, how often the block nevertheless moved
   (> 1 mm), how often that happens without the speed condition, the median one-step displacement of a moving block,
   and the longest one-step end-effector move. Run for PandaPush-v3 and PandaSlide-v3.
2. How often relabelling with a uniform goal flips the success label when the block's next x,y gets Gaussian error
   sigma, and how often a copy is a success at all (block and goal uniform over the task's sampling ranges).
3. Chance level: how often the block starts within 5 cm of the goal at reset (an episode that succeeds by doing nothing).

Usage: python physics_checks.py PATH_TO_PANDA_GYM_FORK OUT_FILE      (about 4 minutes on 2 CPU cores)
"""
import os, sys, types
import numpy as np

fork, out_file = sys.argv[1], sys.argv[2]
if not hasattr(np, "bool8"):
    np.bool8 = np.bool_
try:
    import gym  # noqa: F401
except ImportError:
    import gymnasium
    sys.modules["gym"] = types.ModuleType("gym"); sys.modules["gym"].spaces = gymnasium.spaces
    sys.modules["gym"].Env = gymnasium.Env; sys.modules["gym.spaces"] = gymnasium.spaces
sys.path.insert(0, fork)
import panda_gym  # noqa: E402
assert os.path.abspath(panda_gym.__file__).startswith(os.path.abspath(fork))
from panda_gym.envs.panda_tasks import PandaPushEnv, PandaSlideEnv  # noqa: E402

EE, BLK, VEL, GOAL = slice(0, 3), slice(6, 9), slice(12, 14), slice(18, 21)
lines = []
say = lambda s: (print(s, flush=True), lines.append(s))


def collect(env, n_ep, rng):
    S, S2 = [], []
    for ep in range(n_ep):
        o, _ = env.reset(seed=ep)
        kind, phase = ep % 3, 0
        for t in range(50):
            if kind == 0:
                a = rng.uniform(-1, 1, 3)
            else:                                   # scripted: get behind the object, then push it towards the goal
                ee, blk, g = o[EE], o[BLK], o[GOAL]
                d = g[:2] - blk[:2]; d = d / (np.linalg.norm(d) + 1e-9)
                behind = np.r_[blk[:2] - 0.05 * d, blk[2]]
                if phase == 0:
                    tgt = behind + np.r_[0, 0, 0.04] if np.linalg.norm(ee[:2] - behind[:2]) > 0.015 else behind
                    if np.linalg.norm(ee - behind) < 0.015:
                        phase = 1
                else:
                    tgt = np.r_[blk[:2] + 0.03 * d, blk[2]]
                a = np.clip(np.clip((tgt - ee) / 0.05, -1, 1) + (0.2 if kind == 1 else 0.6) * rng.normal(size=3), -1, 1)
            o2, r, term, trunc, _ = env.step(a)
            S.append(o.copy()); S2.append(o2.copy()); o = o2
            if term:
                break
    return np.array(S), np.array(S2)


for name, Env in (("PandaPush-v3", PandaPushEnv), ("PandaSlide-v3", PandaSlideEnv)):
    S, S2 = collect(Env(), 1400, np.random.default_rng(0))
    disp = 100 * np.linalg.norm(S2[:, 6:8] - S[:, 6:8], axis=1)          # cm
    far = np.linalg.norm(S[:, EE] - S[:, BLK], axis=1) > 0.10
    rest = np.linalg.norm(S[:, VEL], axis=1) < 0.01
    moved = disp > 0.1
    rule, rule_nospeed = far & rest, far
    ee_step = 100 * np.linalg.norm(S2[:, EE] - S[:, EE], axis=1)
    viol = rule & moved
    say(f"{name}: {len(S)} transitions (1400 episodes: random, scripted, noisy scripted)")
    say(f"  object moved > 1 mm in {moved.mean():.1%}; median one-step displacement when moving {np.median(disp[moved]):.2f} cm")
    say(f"  mean one-step displacement over all steps {disp.mean():.2f} cm, over steps in which the object moved {disp[moved].mean():.2f} cm")
    say(f"  rule applies to {rule.mean():.1%}; object moved anyway in {viol.sum()} of {rule.sum()} ({viol.sum() / rule.sum():.3%}), "
        f"largest such move {disp[viol].max() if viol.any() else 0:.2f} cm")
    say(f"  without the speed condition: applies to {rule_nospeed.mean():.1%}; object moved in {(rule_nospeed & moved).sum() / rule_nospeed.sum():.1%} of those")
    say(f"  end-effector one-step move: median {np.median(ee_step):.2f} cm, 99.9th percentile {np.percentile(ee_step, 99.9):.2f} cm, max {ee_step.max():.2f} cm")

# 2. label flips under Gaussian error, block and goal uniform over the task's sampling ranges
env = PandaPushEnv()
task = env.task
rng = np.random.default_rng(1)
n = 2_000_000
lo, hi = task.obj_range_low, task.obj_range_high
blk = rng.uniform(lo[:2], hi[:2], size=(n, 2))
goal = rng.uniform(task.goal_range_low[:2], task.goal_range_high[:2], size=(n, 2))
succ = np.linalg.norm(blk - goal, axis=1) < task.distance_threshold
say(f"Push object range x,y {lo[:2]}..{hi[:2]} m, goal range {task.goal_range_low[:2]}..{task.goal_range_high[:2]} m, "
    f"threshold {task.distance_threshold} m")
say(f"label flips over {n} copies: success in {succ.mean():.2%} of copies")
for sig in (0.2, 0.3, 0.5, 0.58, 1.0, 2.5):
    noisy = np.linalg.norm(blk + rng.normal(0, sig / 100, size=(n, 2)) - goal, axis=1) < task.distance_threshold
    say(f"  sigma {sig} cm: label flipped in {np.mean(noisy != succ):.2%} of copies (false successes {np.mean(noisy & ~succ):.2%}, "
        f"missed successes {np.mean(succ & ~noisy):.2%}); {np.mean(~succ[noisy]):.1%} of copies labelled success are false")

# 3. chance level at reset
starts = []
for i in range(20000):
    o, _ = env.reset(seed=100000 + i)
    starts.append(np.linalg.norm(o[BLK] - o[GOAL]) < task.distance_threshold)
say(f"block starts within the threshold of the goal in {np.mean(starts):.2%} of 20000 resets")
open(out_file, "w").write("\n".join(lines) + "\n")
