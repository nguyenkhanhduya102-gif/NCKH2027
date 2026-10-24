"""PCRL v2 — sua DUNG hai co che hoc cua."""
from typing import NamedTuple, Optional

import numpy as np
import torch as th
from torch.nn import functional as F
from stable_baselines3 import SAC
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.utils import polyak_update

PCRL_VERSIONS = ('v1', 'v2')


class PCRLReplaySamples(NamedTuple):
    observations: th.Tensor
    actions: th.Tensor
    next_observations: th.Tensor
    dones: th.Tensor
    rewards: th.Tensor
    discounts: Optional[th.Tensor] = None
    a_lo: Optional[th.Tensor] = None
    a_hi: Optional[th.Tensor] = None
    a_lo_next: Optional[th.Tensor] = None
    a_hi_next: Optional[th.Tensor] = None


def project_straight_through(a_raw, a_lo, a_hi):
    """Phep chieu cho actor loss: forward = clamp(a_raw, a_lo, a_hi) CHINH XAC, gradient = 1."""
    a_proj = th.clamp(a_raw, a_lo, a_hi)
    return a_proj.detach() + (a_raw - a_raw.detach())


def project_target(a_next, a_lo_next, a_hi_next):
    """Phep chieu cho TD target (trong no_grad): clamp thuong theo khoang chieu cua s'."""
    return th.clamp(a_next, a_lo_next, a_hi_next)


class PCRLReplayBuffer(ReplayBuffer):
    """Replay buffer v2: luu r_base, penalty_raw (float64) va [a_lo, a_hi]; tinh lai thuong khi lay mau."""

    def __init__(self, *args, relabel_actions=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.relabel_actions = bool(relabel_actions)
        self.lam_source = None
        shape = (self.buffer_size, self.n_envs)
        self.r_base = np.zeros(shape, dtype=np.float64)
        self.penalty_raw = np.zeros(shape, dtype=np.float64)
        self.a_lo = np.full(shape, -1.0, dtype=np.float32)
        self.a_hi = np.full(shape, 1.0, dtype=np.float32)
        self.a_lo_next = np.full(shape, -1.0, dtype=np.float32)
        self.a_hi_next = np.full(shape, 1.0, dtype=np.float32)

    def current_lambda(self):
        if self.lam_source is None:
            return 0.0
        return float(self.lam_source.lam_applied)

    def add(self, obs, next_obs, action, reward, done, infos):
        pos = self.pos
        for e, info in enumerate(infos):
            pen = float(info['penalty_raw'])
            if not np.isfinite(pen):
                raise RuntimeError(
                    'PCRL v2: penalty_raw = NaN — o co phat mem nhung env huan luyen khong bat '
                    "'record_penalty_raw'. Buffer v2 khong duoc coi phat = 0 mot cach lang le.")
            self.r_base[pos, e] = float(info['r_base'])
            self.penalty_raw[pos, e] = pen
            self.a_lo[pos, e] = info['a_lo']
            self.a_hi[pos, e] = info['a_hi']
            self.a_lo_next[pos, e] = info['a_lo_next']
            self.a_hi_next[pos, e] = info['a_hi_next']
        if self.relabel_actions:
            action = np.array([[info['a_soc']] for info in infos],
                              dtype=self.actions.dtype).reshape(action.shape)
        super().add(obs, next_obs, action, reward, done, infos)

    def recompute_rewards(self, batch_inds, env_indices, lam=None):
        """Phan thuong float64 tai lambda `lam` (mac dinh lambda hien tai) — dung cho unit test 1."""
        lam = self.current_lambda() if lam is None else float(lam)
        pen = self.penalty_raw[batch_inds, env_indices]
        if lam == 0.0:
            return self.r_base[batch_inds, env_indices].copy()
        if self.lam_source is None and np.any(pen != 0.0):
            raise RuntimeError('PCRL v2: co phat trong buffer nhung chua gan lam_source.')
        return self.r_base[batch_inds, env_indices] - lam * pen

    def _get_samples(self, batch_inds, env=None):
        env_indices = np.random.randint(0, high=self.n_envs, size=(len(batch_inds),))

        if self.optimize_memory_usage:
            next_obs = self._normalize_obs(
                self.observations[(batch_inds + 1) % self.buffer_size, env_indices, :], env)
        else:
            next_obs = self._normalize_obs(self.next_observations[batch_inds, env_indices, :], env)

        rewards = self.recompute_rewards(batch_inds, env_indices).astype(np.float32)
        data = (
            self._normalize_obs(self.observations[batch_inds, env_indices, :], env),
            self.actions[batch_inds, env_indices, :],
            next_obs,
            (self.dones[batch_inds, env_indices]
             * (1 - self.timeouts[batch_inds, env_indices])).reshape(-1, 1),
            self._normalize_reward(rewards.reshape(-1, 1), env),
        )
        bounds = tuple(arr[batch_inds, env_indices].reshape(-1, 1)
                       for arr in (self.a_lo, self.a_hi, self.a_lo_next, self.a_hi_next))
        return PCRLReplaySamples(*tuple(map(self.to_torch, data)), None,
                                 *tuple(map(self.to_torch, bounds)))


class PCRLSAC(SAC):
    """SAC voi phep chieu trong actor loss (3.2b) VA TD target (3.2c) khi `project_actor_loss`."""

    def __init__(self, *args, project_actor_loss=False, **kwargs):
        self.project_actor_loss = bool(project_actor_loss)
        super().__init__(*args, **kwargs)

    def train(self, gradient_steps: int, batch_size: int = 64) -> None:
        self.policy.set_training_mode(True)
        optimizers = [self.actor.optimizer, self.critic.optimizer]
        if self.ent_coef_optimizer is not None:
            optimizers += [self.ent_coef_optimizer]
        self._update_learning_rate(optimizers)

        ent_coef_losses, ent_coefs = [], []
        actor_losses, critic_losses = [], []

        for gradient_step in range(gradient_steps):
            replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
            discounts = replay_data.discounts if replay_data.discounts is not None else self.gamma

            if self.use_sde:
                self.actor.reset_noise()

            actions_pi, log_prob = self.actor.action_log_prob(replay_data.observations)
            log_prob = log_prob.reshape(-1, 1)

            ent_coef_loss = None
            if self.ent_coef_optimizer is not None and self.log_ent_coef is not None:
                ent_coef = th.exp(self.log_ent_coef.detach())
                assert isinstance(self.target_entropy, float)
                ent_coef_loss = -(self.log_ent_coef * (log_prob + self.target_entropy).detach()).mean()
                ent_coef_losses.append(ent_coef_loss.item())
            else:
                ent_coef = self.ent_coef_tensor

            ent_coefs.append(ent_coef.item())

            if ent_coef_loss is not None and self.ent_coef_optimizer is not None:
                self.ent_coef_optimizer.zero_grad()
                ent_coef_loss.backward()
                self.ent_coef_optimizer.step()

            with th.no_grad():
                next_actions, next_log_prob = self.actor.action_log_prob(replay_data.next_observations)
                if self.project_actor_loss:
                    next_actions = project_target(next_actions, replay_data.a_lo_next,
                                                  replay_data.a_hi_next)
                next_q_values = th.cat(self.critic_target(replay_data.next_observations, next_actions), dim=1)
                next_q_values, _ = th.min(next_q_values, dim=1, keepdim=True)
                next_q_values = next_q_values - ent_coef * next_log_prob.reshape(-1, 1)
                target_q_values = replay_data.rewards + (1 - replay_data.dones) * discounts * next_q_values

            current_q_values = self.critic(replay_data.observations, replay_data.actions)

            critic_loss = 0.5 * sum(F.mse_loss(current_q, target_q_values) for current_q in current_q_values)
            assert isinstance(critic_loss, th.Tensor)
            critic_losses.append(critic_loss.item())

            self.critic.optimizer.zero_grad()
            critic_loss.backward()
            self.critic.optimizer.step()

            actions_q = actions_pi
            if self.project_actor_loss:
                actions_q = project_straight_through(actions_pi, replay_data.a_lo, replay_data.a_hi)
            q_values_pi = th.cat(self.critic(replay_data.observations, actions_q), dim=1)
            min_qf_pi, _ = th.min(q_values_pi, dim=1, keepdim=True)
            actor_loss = (ent_coef * log_prob - min_qf_pi).mean()
            actor_losses.append(actor_loss.item())

            self.actor.optimizer.zero_grad()
            actor_loss.backward()
            self.actor.optimizer.step()

            if gradient_step % self.target_update_interval == 0:
                polyak_update(self.critic.parameters(), self.critic_target.parameters(), self.tau)
                polyak_update(self.batch_norm_stats, self.batch_norm_stats_target, 1.0)

        self._n_updates += gradient_steps

        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/ent_coef", np.mean(ent_coefs))
        self.logger.record("train/actor_loss", np.mean(actor_losses))
        self.logger.record("train/critic_loss", np.mean(critic_losses))
        if len(ent_coef_losses) > 0:
            self.logger.record("train/ent_coef_loss", np.mean(ent_coef_losses))
