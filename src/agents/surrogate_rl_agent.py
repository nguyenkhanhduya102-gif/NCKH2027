import os

from ..environment.pcm_env import PCMStorageEnv
from ..surrogates.data_driven import DataDrivenSurrogate, collect_transitions
from .env_config import make_train_env_config
from .pcrl_agent import PCRLAgent


class SurrogateRLAgent(PCRLAgent):

    def __init__(self, algorithm='SAC', physics_weight=1.0, kind='lstm',
                 n_collect_episodes=20, n_fit_samples=None, fit_iters=2000,
                 safety_projection=True, seed=0, env_overrides=None, **algo_kwargs):
        super().__init__(algorithm=algorithm, physics_weight=physics_weight,
                         safety_projection=safety_projection, w_ls=0.0,
                         env_overrides=env_overrides, **algo_kwargs)
        self.kind = kind
        self.n_collect_episodes = n_collect_episodes
        self.n_fit_samples = n_fit_samples
        self.fit_iters = fit_iters
        self.seed = seed
        self.surrogate = None
        self.fit_info = None

    def build_surrogate(self, verbose=True):
        base_cfg = make_train_env_config(physics_weight=0.0,
                                         domain_randomization=False,
                                         **self.env_overrides)

        def factory():
            return PCMStorageEnv(config=dict(base_cfg, residual_source='none'))

        if verbose:
            print(f"  Thu thap du lieu chuyen tiep ({self.n_collect_episodes} episode)...")
        data = collect_transitions(factory, n_episodes=self.n_collect_episodes,
                                   seed=self.seed)
        twin = factory().pcm
        self.surrogate = DataDrivenSurrogate(twin, kind=self.kind, seed=self.seed)
        if verbose:
            print(f"  Fit surrogate {self.kind} tren {len(data['H_in'])} mau...")
        self.fit_info = self.surrogate.fit(data, n_iters=self.fit_iters,
                                           n_samples=self.n_fit_samples,
                                           verbose=verbose)
        return self.surrogate

    def train_config(self, total_timesteps=None, seed=None):
        cfg = super().train_config(total_timesteps, seed)
        cfg.update({'surrogate_kind': self.kind, 'n_collect_episodes': self.n_collect_episodes,
                    'fit_info': _jsonable_fit(self.fit_info)})
        return cfg

    def env_config(self, training=True):
        cfg = make_train_env_config(
            physics_weight=self.physics_weight,
            safety_projection=self.safety_projection,
            domain_randomization=training,
            w_ls=self.w_ls, **self.env_overrides)
        cfg['residual_source'] = 'surrogate'
        cfg['residual_model'] = self.surrogate
        return cfg

    def train(self, total_timesteps=300000, n_envs=4, eval_freq=10000, seed=0,
              log_dir='./results/surrogate_rl_logs',
              model_save_path='./results/surrogate_rl_model', **kwargs):
        if self.surrogate is None:
            self.build_surrogate()
        os.makedirs(log_dir, exist_ok=True)
        return super().train(total_timesteps=total_timesteps, n_envs=n_envs,
                             eval_freq=eval_freq, seed=seed, log_dir=log_dir,
                             model_save_path=model_save_path, **kwargs)


def _jsonable_fit(info):
    if info is None:
        return None
    from .pcrl_agent import _jsonable
    return _jsonable(info)
