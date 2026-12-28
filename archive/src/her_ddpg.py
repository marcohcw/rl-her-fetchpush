"""DDPG with the three exploration/stability ingredients of the original HER code (OpenAI Baselines)
that plain Stable-Baselines3 DDPG lacks. Everything else is SB3's DDPG unchanged.

1. random_eps  : with probability 0.3 an action is replaced by a uniformly random one (on top of Gaussian noise).
                 For Push this makes the arm actually hit the block sometimes, which HER needs to relabel anything useful.
2. action_l2   : penalty 1.0 * mean(action^2) in the actor loss, which keeps actions away from saturating at +/-1.
3. clip_return : critic targets clipped to [-1/(1-gamma), 0], the possible range of returns for a -1/0 reward.

4. target_every_train : (optional) move the target networks once per train() call (= once per 'cycle' of 40
                 gradient steps), as baselines/her/her.py does with policy.update_target_net() after n_batches.
                 SB3 instead moves them by tau after EVERY gradient step, i.e. ~40x faster with the same tau=0.05.

Source: Plappert et al. (2018) Appendix / baselines/her/experiment/config.py (random_eps, action_l2, clip_return).
"""
import numpy as np
import torch as th
import torch.nn.functional as F
from stable_baselines3 import DDPG
from stable_baselines3.common.utils import polyak_update


class HerDDPG(DDPG):
    def __init__(self, *args, random_eps=0.3, action_l2=1.0, clip_return=True, target_every_train=False, **kwargs):
        self.random_eps, self.action_l2, self.clip_return = random_eps, action_l2, clip_return
        self.target_every_train = target_every_train
        super().__init__(*args, **kwargs)

    def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
        action, buffer_action = super()._sample_action(learning_starts, action_noise, n_envs)
        if self.num_timesteps >= learning_starts and self.random_eps > 0:
            random_mask = np.random.random(n_envs) < self.random_eps
            if random_mask.any():
                uniform = np.random.uniform(-1, 1, size=buffer_action.shape)
                buffer_action = np.where(random_mask[:, None], uniform, buffer_action)
                action = self.policy.unscale_action(buffer_action)
        return action, buffer_action

    def train(self, gradient_steps, batch_size=100):
        self.policy.set_training_mode(True)
        self._update_learning_rate([self.actor.optimizer, self.critic.optimizer])
        clip_low = -1.0 / (1.0 - self.gamma)
        actor_losses, critic_losses = [], []
        for _ in range(gradient_steps):
            self._n_updates += 1
            data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
            with th.no_grad():
                next_actions = self.actor_target(data.next_observations)
                next_q = self.critic_target(data.next_observations, next_actions)[0]
                target_q = data.rewards + (1 - data.dones) * self.gamma * next_q
                if self.clip_return:
                    target_q = target_q.clamp(clip_low, 0.0)
            current_q = self.critic(data.observations, data.actions)[0]
            critic_loss = F.mse_loss(current_q, target_q)
            critic_losses.append(critic_loss.item())
            self.critic.optimizer.zero_grad()
            critic_loss.backward()
            self.critic.optimizer.step()

            pi = self.actor(data.observations)
            actor_loss = -self.critic.q1_forward(data.observations, pi).mean() + self.action_l2 * (pi ** 2).mean()
            actor_losses.append(actor_loss.item())
            self.actor.optimizer.zero_grad()
            actor_loss.backward()
            self.actor.optimizer.step()

            if not self.target_every_train:
                polyak_update(self.critic.parameters(), self.critic_target.parameters(), self.tau)
                polyak_update(self.actor.parameters(), self.actor_target.parameters(), self.tau)
        if self.target_every_train:  # baselines: one polyak step per cycle
            polyak_update(self.critic.parameters(), self.critic_target.parameters(), self.tau)
            polyak_update(self.actor.parameters(), self.actor_target.parameters(), self.tau)
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/actor_loss", np.mean(actor_losses))
        self.logger.record("train/critic_loss", np.mean(critic_losses))
