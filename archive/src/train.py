"""Train DDPG, SAC or TQC (with or without HER) on a Gymnasium-Robotics Fetch task.

Usage:  python src/train.py --config configs/baseline_her.yaml --seed 0

Each run writes to results/raw/<run_name>_s<seed>/:
  run_info.json      config, seed, package versions, hardware
  evaluations.npz    timesteps, returns and per-episode successes at every evaluation
  checkpoints/       model snapshots, so every condition can be compared at the same step count
  timing.json        wall-clock time and steps/s
"""
import argparse, json, os, platform, sys, time

import gymnasium as gym
import gymnasium_robotics
import numpy as np
import stable_baselines3
import torch
import yaml
from sb3_contrib import TQC
from stable_baselines3 import DDPG, SAC, HerReplayBuffer
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor

sys.path.insert(0, os.path.dirname(__file__))
from wrappers import make_env  # noqa: E402
from her_ddpg import HerDDPG  # noqa: E402

gym.register_envs(gymnasium_robotics)

p = argparse.ArgumentParser()
p.add_argument("--config", required=True)
p.add_argument("--seed", type=int, required=True)
p.add_argument("--steps", type=int, default=None, help="override total_steps (for quick tests only)")
a = p.parse_args()

cfg = yaml.safe_load(open(a.config))
if a.steps:
    cfg["total_steps"] = a.steps
out = os.path.join("results", "raw", f"{cfg['run_name']}_s{a.seed}")
os.makedirs(out, exist_ok=True)

torch.set_num_threads(cfg.get("torch_threads", 1))  # 1 thread per run lets several seeds run in parallel

info = dict(
    config=cfg, config_file=a.config, seed=a.seed, started=time.strftime("%Y-%m-%d %H:%M:%S"),
    versions=dict(python=sys.version.split()[0], stable_baselines3=stable_baselines3.__version__,
                  gymnasium=gym.__version__, gymnasium_robotics=gymnasium_robotics.__version__,
                  torch=torch.__version__, numpy=np.__version__),
    hardware=dict(platform=platform.platform(), processor=platform.processor(), cpu_count=os.cpu_count(),
                  cuda=torch.cuda.is_available()),
)
json.dump(info, open(f"{out}/run_info.json", "w"), indent=2)

# training env may randomise dynamics; the learning-curve eval env always uses default dynamics
env = Monitor(make_env(cfg, seed=a.seed), info_keywords=("is_success",))
eval_cfg = {k: v for k, v in cfg.items() if k != "domain_randomisation"}
eval_env = Monitor(make_env(eval_cfg), info_keywords=("is_success",))
if cfg.get("normalize"):  # running mean/std normalisation of observations and goals, as in the HER paper (clip 5)
    # epsilon floors the std: the HER code uses std >= 0.01 (eps=1e-4 here). With SB3's default 1e-8, inputs that
    # barely vary (e.g. the block's height or rotation before it is touched) get blown up into noise.
    eps = cfg.get("normalize_epsilon", 1e-8)
    env = VecNormalize(DummyVecEnv([lambda: env]), norm_obs=True, norm_reward=False, clip_obs=5.0, epsilon=eps)
    eval_env = VecNormalize(DummyVecEnv([lambda: eval_env]), norm_obs=True, norm_reward=False, clip_obs=5.0,
                            training=False, epsilon=eps)

kwargs = dict(
    buffer_size=cfg["buffer_size"], batch_size=cfg["batch_size"], gamma=cfg["gamma"],
    learning_rate=cfg["learning_rate"], tau=cfg["tau"], learning_starts=cfg["learning_starts"],
    policy_kwargs=dict(net_arch=cfg["net_arch"]), device=cfg.get("device", "auto"),
)
if "train_freq" in cfg:  # e.g. [2, "episode"]: collect 2 episodes, then do gradient_steps updates
    kwargs["train_freq"] = tuple(cfg["train_freq"])
if "gradient_steps" in cfg:
    kwargs["gradient_steps"] = cfg["gradient_steps"]
if cfg["use_her"]:
    kwargs.update(replay_buffer_class=HerReplayBuffer,
                  replay_buffer_kwargs=dict(goal_selection_strategy=cfg["her_strategy"],
                                            n_sampled_goal=cfg["her_n_sampled_goal"]))
algo = cfg.get("algo", "sac").lower()
if algo == "ddpg":  # the algorithm used in the original HER paper
    n_act = env.action_space.shape[0]
    noise = NormalActionNoise(mean=np.zeros(n_act), sigma=cfg.get("action_noise", 0.2) * np.ones(n_act))
    if cfg.get("baselines_tricks"):  # random_eps, action_l2, clip_return as in the original HER code
        model = HerDDPG("MultiInputPolicy", env, seed=a.seed, verbose=0, action_noise=noise,
                        random_eps=cfg.get("random_eps", 0.3), action_l2=cfg.get("action_l2", 1.0),
                        target_every_train=cfg.get("target_every_train", False), **kwargs)
    else:
        model = DDPG("MultiInputPolicy", env, seed=a.seed, verbose=0, action_noise=noise, **kwargs)
elif algo == "tqc":  # Truncated Quantile Critics (Kuznetsov et al., 2020): the zoo's tuned choice for Fetch tasks
    kwargs["policy_kwargs"]["n_critics"] = cfg.get("n_critics", 2)
    model = TQC("MultiInputPolicy", env, seed=a.seed, verbose=0, **kwargs)
else:
    if "ent_coef" in cfg:  # e.g. 0.2 (fixed temperature, as in the panda-gym paper) instead of SB3's automatic tuning
        kwargs["ent_coef"] = cfg["ent_coef"]
    model = SAC("MultiInputPolicy", env, seed=a.seed, verbose=0, **kwargs)

callbacks = CallbackList([
    EvalCallback(eval_env, eval_freq=cfg["eval_freq"], n_eval_episodes=cfg["eval_episodes"],
                 log_path=out, deterministic=True, verbose=1),
    CheckpointCallback(save_freq=cfg["checkpoint_freq"], save_path=f"{out}/checkpoints", name_prefix="model",
                       save_vecnormalize=bool(cfg.get("normalize"))),
])

t0 = time.time()
try:
    model.learn(total_timesteps=cfg["total_steps"], callback=callbacks)
finally:  # also runs if you stop it with Ctrl+C, so timing is always recorded
    dt = time.time() - t0
    steps = model.num_timesteps
    json.dump(dict(steps_done=steps, wall_clock_hours=dt / 3600, steps_per_s=steps / max(dt, 1)),
              open(f"{out}/timing.json", "w"), indent=2)
    print(f"{out}: {steps} steps in {dt/3600:.2f} h ({steps/max(dt,1):.1f} steps/s)")
