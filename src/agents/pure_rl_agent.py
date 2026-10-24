from .pcrl_agent import PCRLAgent


class PureRLAgent(PCRLAgent):

    def __init__(self, algorithm='SAC', env_overrides=None, **algo_kwargs):
        super().__init__(algorithm=algorithm,
                         physics_weight=0.0,
                         safety_projection=False,
                         w_ls=0.0,
                         lagrangian=False,
                         env_overrides=env_overrides,
                         **algo_kwargs)

    def train(self, total_timesteps=300000, n_envs=4, eval_freq=10000, seed=0,
              log_dir='./results/rl_logs', model_save_path='./results/rl_model',
              progress_bar=True, **kwargs):
        return super().train(total_timesteps=total_timesteps, n_envs=n_envs,
                             eval_freq=eval_freq, warmup=1.0, seed=seed,
                             log_dir=log_dir, model_save_path=model_save_path,
                             progress_bar=progress_bar)
