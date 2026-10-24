import os
import json
import subprocess
import datetime

import numpy as np
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from ..environment.pcm_env import PCMStorageEnv
from .env_config import make_train_env_config, ALGO_DEFAULTS
from .lagrangian import LagrangianCallback
from .pcrl_v2 import PCRL_VERSIONS, PCRLReplayBuffer, PCRLSAC


class PhysicsCurriculumCallback(BaseCallback):

    def __init__(self, target, total_timesteps, warmup=0.3, ramp=0.4, verbose=0):
        super().__init__(verbose)
        self.target = target
        self.total = max(1, total_timesteps)
        self.warmup = warmup
        self.ramp = ramp
        self.history = []
        self.lam_applied = 0.0

    def _current_lambda(self):
        p = self.num_timesteps / self.total
        if p < self.warmup:
            return 0.0
        if p < self.warmup + self.ramp:
            return self.target * (p - self.warmup) / self.ramp
        return self.target

    def _apply(self):
        w = self._current_lambda()
        self.training_env.env_method('set_physics_weight', w)
        self.lam_applied = float(w)
        self.history.append((int(self.num_timesteps), float(w)))

    def _on_rollout_start(self):
        self._apply()

    def _on_step(self):
        if self.num_timesteps % 2048 == 0:
            self._apply()
        return True


class PCRLAgent:

    def __init__(self, algorithm='SAC', physics_weight=0.1, safety_projection=True,
                 w_ls=0.0, lagrangian=False, env_overrides=None,
                 policy_kwargs=None, version='v1', **algo_kwargs):
        if version not in PCRL_VERSIONS:
            raise ValueError(f'version phai thuoc {PCRL_VERSIONS}, nhan {version!r}')
        if version == 'v2' and (algorithm != 'SAC' or lagrangian):
            raise ValueError('PCRL v2 chi dinh nghia cho SAC + curriculum (khong Lagrangian).')
        self.version = version
        self.algorithm = algorithm
        self.physics_weight = physics_weight
        self.safety_projection = safety_projection
        self.w_ls = w_ls
        self.lagrangian = lagrangian
        self.env_overrides = dict(env_overrides or {})
        self.policy_kwargs = policy_kwargs or {}
        self.algo_kwargs = algo_kwargs
        self.model = None
        self.vec_env = None
        self.callbacks = {}

    def train_config(self, total_timesteps=None, seed=None):
        """Moi thu can de danh gia DUNG dieu kien da huan luyen. Ghi ra <model>.config.json."""
        cfg = self.env_config(training=False)
        env_cfg = {k: v for k, v in cfg.items() if k != 'residual_model'}
        try:
            git = subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'],
                                          cwd=os.path.dirname(os.path.abspath(__file__)),
                                          stderr=subprocess.DEVNULL).decode().strip()
        except Exception:
            git = None
        return {
            'agent': type(self).__name__,
            'pcrl_version': self.version,
            'algorithm': self.algorithm,
            'physics_weight': self.physics_weight,
            'safety_projection': bool(self.safety_projection),
            'w_ls': self.w_ls,
            'lagrangian': self.lagrangian,
            'env_overrides': self.env_overrides,
            'env_config_eval': _jsonable(env_cfg),
            'total_timesteps': total_timesteps,
            'seed': seed,
            'git': git,
            'saved_at': datetime.datetime.now().isoformat(timespec='seconds'),
        }

    @staticmethod
    def config_path(model_path):
        base = model_path[:-4] if model_path.endswith('.zip') else model_path
        return base + '.config.json'

    @classmethod
    def load_train_config(cls, model_path):
        """Doc config da luu canh checkpoint; None neu khong co (model cu -> nen train lai)."""
        p = cls.config_path(model_path)
        if not os.path.exists(p):
            return None
        with open(p, 'r', encoding='utf-8') as fp:
            return json.load(fp)

    def env_config(self, training=True):
        return make_train_env_config(
            physics_weight=self.physics_weight,
            safety_projection=self.safety_projection,
            domain_randomization=training,
            w_ls=self.w_ls, **self.env_overrides)

    def make_env(self, rank=0, seed=0, training=True):
        def _init():
            cfg = self.env_config(training=training)
            if training and self.version == 'v2' and self.physics_weight > 0:
                cfg['record_penalty_raw'] = True
            env = PCMStorageEnv(config=cfg)
            if self.version == 'v2' and env.uncertainty_gate:
                raise ValueError('PCRL v2: uncertainty_gate lam phep chieu khong con la phep kep.')
            env.reset(seed=seed + rank)
            return env
        return _init

    def train(self, total_timesteps=300000, n_envs=4, eval_freq=10000, warmup=0.3,
              seed=0, log_dir='./results/pcrl_logs',
              model_save_path='./results/pcrl_model', progress_bar=True):
        os.makedirs(log_dir, exist_ok=True)
        os.makedirs(os.path.dirname(model_save_path) or '.', exist_ok=True)

        self.vec_env = VecNormalize(
            DummyVecEnv([self.make_env(i, seed=seed) for i in range(n_envs)]),
            norm_obs=True, norm_reward=True)
        eval_env = VecNormalize(
            DummyVecEnv([self.make_env(999, seed=seed, training=False)]),
            norm_obs=True, norm_reward=False)

        callbacks = []
        if self.lagrangian:
            lag = LagrangianCallback(verbose=1)
            callbacks.append(lag)
            self.callbacks['lagrangian'] = lag
        else:
            cur = PhysicsCurriculumCallback(
                target=self.physics_weight, total_timesteps=total_timesteps,
                warmup=warmup, ramp=0.4)
            callbacks.append(cur)
            self.callbacks['curriculum'] = cur

        if eval_freq > 0:
            callbacks.append(EvalCallback(
                eval_env, best_model_save_path=os.path.join(log_dir, 'best_model'),
                log_path=log_dir, eval_freq=eval_freq, deterministic=True,
                render=False))

        cls = SAC if self.algorithm == 'SAC' else PPO
        kwargs = {**ALGO_DEFAULTS[self.algorithm], **self.algo_kwargs}
        if self.version == 'v2':
            cls = PCRLSAC
            kwargs.update(replay_buffer_class=PCRLReplayBuffer,
                          replay_buffer_kwargs={'relabel_actions': bool(self.safety_projection)},
                          project_actor_loss=bool(self.safety_projection))
        self.model = cls('MlpPolicy', self.vec_env, seed=seed,
                         policy_kwargs=self.policy_kwargs, **kwargs)
        if self.version == 'v2':
            self.model.replay_buffer.lam_source = self.callbacks['curriculum']
        self.model.learn(total_timesteps=total_timesteps, callback=callbacks,
                         progress_bar=progress_bar)

        self.model.save(model_save_path)
        self.vec_env.save(os.path.join(log_dir, 'vec_normalize.pkl'))
        with open(self.config_path(model_save_path), 'w', encoding='utf-8') as fp:
            json.dump(self.train_config(total_timesteps, seed), fp, indent=2, ensure_ascii=False)
        return self.model

    def load(self, model_path, vecnorm_path=None):
        cls = SAC if self.algorithm == 'SAC' else PPO
        self.model = cls.load(model_path)
        if vecnorm_path and os.path.exists(vecnorm_path):
            self.vec_env = VecNormalize.load(
                vecnorm_path, DummyVecEnv([self.make_env(0, training=False)]))
            self.vec_env.training = False
            self.vec_env.norm_reward = False
        return self.model

    def predict(self, obs, deterministic=True):
        if self.model is None:
            raise RuntimeError("Model chua duoc huan luyen hoac tai.")
        if self.vec_env is not None:
            obs = self.vec_env.normalize_obs(obs)
        a, _ = self.model.predict(obs, deterministic=deterministic)
        return a

    def safety_project(self, action, SoC):
        a = np.clip(action, -1.0, 1.0)
        if SoC <= 0.05:
            a = np.minimum(a, 0.0)
        if SoC >= 0.95:
            a = np.maximum(a, 0.0)
        return a


def _jsonable(obj):
    """Chuyen dict cau hinh ve dang json.dump duoc (tuple -> list, numpy -> python, khac -> str)."""
    import numpy as _np
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (_np.integer, _np.floating, _np.bool_)):
        return obj.item()
    if isinstance(obj, (int, float, str, bool)) or obj is None:
        return obj
    return str(obj)


def release_agent(agent):
    """Giai phong replay buffer + model cua mot agent da dung xong (them 24/09)."""
    import gc
    if agent is None:
        return
    model = getattr(agent, 'model', None)
    if model is not None:
        if getattr(model, 'replay_buffer', None) is not None:
            model.replay_buffer = None
        agent.model = None
    agent.vec_env = None
    gc.collect()
