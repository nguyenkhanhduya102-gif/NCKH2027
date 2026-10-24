import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


class LagrangianCallback(BaseCallback):

    def __init__(self, eps_comfort=0.05, eps_physics=0.05,
                 lr_comfort=2.0, lr_physics=1.0,
                 lam_comfort_init=8.0, lam_physics_init=0.1,
                 lam_max=100.0, update_every=4096, verbose=0):
        super().__init__(verbose)
        self.eps_comfort = eps_comfort
        self.eps_physics = eps_physics
        self.lr_comfort = lr_comfort
        self.lr_physics = lr_physics
        self.lam_comfort = lam_comfort_init
        self.lam_physics = lam_physics_init
        self.lam_max = lam_max
        self.update_every = update_every
        self._last_update = 0
        self.history = []

    def _collect(self, name):
        try:
            vals = self.training_env.env_method('episode_metrics')
        except AttributeError:
            return []
        return [v.get(name, np.nan) for v in vals]

    def _on_step(self):
        if self.num_timesteps - self._last_update < self.update_every:
            return True
        self._last_update = self.num_timesteps

        comfort = np.nanmean(self._collect('comfort_degree_hours') or [np.nan])
        phys = np.nanmean(self._collect('physics_violations') or [np.nan])
        steps = max(self.training_env.get_attr('max_steps')[0], 1)
        phys_per_step = phys / steps if np.isfinite(phys) else np.nan

        if np.isfinite(comfort):
            self.lam_comfort = float(np.clip(
                self.lam_comfort + self.lr_comfort * (comfort - self.eps_comfort),
                0.0, self.lam_max))
            self.training_env.env_method('set_comfort_weight', self.lam_comfort)
        if np.isfinite(phys_per_step):
            self.lam_physics = float(np.clip(
                self.lam_physics + self.lr_physics * (phys_per_step - self.eps_physics),
                0.0, self.lam_max))
            self.training_env.env_method('set_physics_weight', self.lam_physics)

        self.history.append({'t': int(self.num_timesteps),
                             'comfort_Kh': float(comfort),
                             'phys_per_step': float(phys_per_step),
                             'lam_comfort': self.lam_comfort,
                             'lam_physics': self.lam_physics})
        if self.verbose:
            print(f"  [Lagrangian] t={self.num_timesteps} comfort={comfort:.3f} "
                  f"phys/step={phys_per_step:.4f} -> w_c={self.lam_comfort:.2f} "
                  f"lambda={self.lam_physics:.3f}")
        return True
