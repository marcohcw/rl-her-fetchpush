"""Environment wrappers for the contribution. Training code and hyperparameters stay unchanged.

DynamicsWrapper  sets the block's mass and the block-table friction, either fixed (for evaluation)
                 or sampled anew at every reset (domain randomisation during training).
HistoryWrapper   appends the previous k-1 'observation' vectors to the current one, so a
                 feed-forward policy can infer how the block is responding (a cheap stand-in for an LSTM).
"""
from collections import deque

import gymnasium as gym
import gymnasium_robotics
import mujoco
import numpy as np

gym.register_envs(gymnasium_robotics)


class DynamicsWrapper(gym.Wrapper):
    def __init__(self, env, mass_scale=1.0, friction_scale=1.0, mass_range=None, friction_range=None, seed=None):
        super().__init__(env)
        m = env.unwrapped.model
        self._obj_body = m.body("object0").id
        self._obj_geom = m.geom("object0").id
        # MuJoCo uses the larger friction of the two touching geoms, so the table is scaled too
        self._table_geoms = [i for i in range(m.ngeom)
                             if mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[i]) == "table0"]
        self._base_mass = m.body_mass[self._obj_body].copy()
        self._base_fric = m.geom_friction.copy()
        self.mass_scale, self.friction_scale = mass_scale, friction_scale
        self.mass_range, self.friction_range = mass_range, friction_range
        self._rng = np.random.default_rng(seed)

    def reset(self, **kwargs):
        if self.mass_range is not None:
            self.mass_scale = float(np.exp(self._rng.uniform(*np.log(self.mass_range))))  # log-uniform
        if self.friction_range is not None:
            self.friction_scale = float(np.exp(self._rng.uniform(*np.log(self.friction_range))))
        m = self.env.unwrapped.model
        m.body_mass[self._obj_body] = self._base_mass * self.mass_scale
        for g in [self._obj_geom] + self._table_geoms:
            m.geom_friction[g, 0] = self._base_fric[g, 0] * self.friction_scale  # sliding friction
        obs, info = self.env.reset(**kwargs)
        info.update(mass_scale=self.mass_scale, friction_scale=self.friction_scale)
        return obs, info


class HistoryWrapper(gym.ObservationWrapper):
    def __init__(self, env, k=3):
        super().__init__(env)
        self.k = k
        box = env.observation_space["observation"]
        spaces = dict(env.observation_space.spaces)
        spaces["observation"] = gym.spaces.Box(np.tile(box.low, k), np.tile(box.high, k), dtype=box.dtype)
        self.observation_space = gym.spaces.Dict(spaces)
        self._hist = deque(maxlen=k)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._hist.clear()
        for _ in range(self.k):
            self._hist.append(obs["observation"])
        return self.observation(obs, fresh=True), info

    def observation(self, obs, fresh=False):
        if not fresh:
            self._hist.append(obs["observation"])
        out = dict(obs)
        out["observation"] = np.concatenate(list(self._hist))
        return out


def make_env(cfg, seed=None, mass_scale=1.0, friction_scale=1.0):
    """Build the environment described by a config. Evaluation can pin mass_scale/friction_scale."""
    env = gym.make(cfg["env"])
    dr = cfg.get("domain_randomisation")
    if dr:
        env = DynamicsWrapper(env, mass_range=dr["mass_range"], friction_range=dr["friction_range"], seed=seed)
    elif mass_scale != 1.0 or friction_scale != 1.0:  # default dynamics need no wrapper (and Reach has no block)
        env = DynamicsWrapper(env, mass_scale=mass_scale, friction_scale=friction_scale)
    if cfg.get("history", 1) > 1:
        env = HistoryWrapper(env, k=cfg["history"])
    return env
