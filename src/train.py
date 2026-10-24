import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.agents.pcrl_agent import PCRLAgent
from src.agents.pure_rl_agent import PureRLAgent
from src.agents.surrogate_rl_agent import SurrogateRLAgent
from src.environment.pcm_env import PCMStorageEnv
from src.agents.env_config import make_train_env_config


def train_pcrl(timesteps=300000, lam=0.1, algorithm='SAC', safety=True,
               warmup=0.3, w_ls=0.0, lagrangian=False, seed=0,
               log_dir='./results/pcrl_logs', model_path='./results/pcrl_model'):
    print('=' * 68)
    print(f'PCRL | {algorithm} | lambda_0={lam} | safety={safety} | '
          f'lagrangian={lagrangian} | w_ls={w_ls} | seed={seed}')
    print('=' * 68)
    agent = PCRLAgent(algorithm=algorithm, physics_weight=lam,
                      safety_projection=safety, w_ls=w_ls, lagrangian=lagrangian)
    agent.train(total_timesteps=timesteps, n_envs=4, eval_freq=10000,
                warmup=warmup, seed=seed, log_dir=log_dir,
                model_save_path=model_path)
    return agent


def train_pure_rl(timesteps=300000, algorithm='SAC', seed=0):
    print('=' * 68)
    print(f'RL THUAN (khong rang buoc vat ly) | {algorithm} | seed={seed}')
    print('=' * 68)
    agent = PureRLAgent(algorithm=algorithm)
    agent.train(total_timesteps=timesteps, n_envs=4, eval_freq=10000, seed=seed,
                log_dir='./results/rl_logs', model_save_path='./results/rl_model')
    return agent


def train_surrogate_rl(timesteps=300000, algorithm='SAC', lam=0.1, seed=0):
    print('=' * 68)
    print(f'RL + SURROGATE LSTM (baseline muc 6.4) | {algorithm} | seed={seed}')
    print('=' * 68)
    agent = SurrogateRLAgent(algorithm=algorithm, physics_weight=lam, kind='lstm',
                             n_collect_episodes=20, safety_projection=True, seed=seed)
    agent.build_surrogate(verbose=True)
    agent.train(total_timesteps=timesteps, n_envs=4, eval_freq=10000, seed=seed,
                log_dir='./results/surrogate_rl_logs',
                model_save_path='./results/surrogate_rl_model')
    return agent


def quick_test():
    import numpy as np
    print('=' * 68)
    print('QUICK TEST: chay 1 episode qua toan bo duong ong')
    print('=' * 68)
    cfg = make_train_env_config(physics_weight=0.1, safety_projection=True,
                                domain_randomization=False, episode_hours=24)
    env = PCMStorageEnv(config=cfg)
    obs, info = env.reset(seed=0, options={'day': 135, 'T_init': -5.0})
    print(f'  obs dim = {obs.shape} | nguon residual = {env.residual_source}')
    done = False
    while not done:
        h = env.hour_idx
        a = -1.0 if (h >= 22 or h < 6) else (1.0 if 9 <= h < 20 else 0.0)
        obs, r, term, trunc, info = env.step(np.array([a]))
        done = term or trunc
    m = env.episode_metrics()
    for k in ('total_cost', 'peak_grid', 'eta_TES', 'comfort_degree_hours',
              'physics_violations', 'energy_balance_rel'):
        print(f'  {k:24s} = {m[k]:.4f}')
    print('QUICK TEST PASSED')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Huan luyen cac bo dieu khien PCM-TES')
    ap.add_argument('--mode', default='quick',
                    choices=['quick', 'train_pcrl', 'train_rl', 'train_lstm',
                             'train_all', 'evaluate'])
    ap.add_argument('--timesteps', type=int, default=300000)
    ap.add_argument('--lam', type=float, default=0.1, help='lambda_0 (bang muc 6.3: 0.01-5)')
    ap.add_argument('--algorithm', default='SAC', choices=['SAC', 'PPO'],
                    help='SAC la thuat toan CHINH, PPO la doi chung phu')
    ap.add_argument('--no-safety', action='store_true', help='Tat safety projection')
    ap.add_argument('--warmup', type=float, default=0.3)
    ap.add_argument('--w-ls', dest='w_ls', type=float, default=0.0,
                    help='Bonus dich tai - KHONG co trong de cuong, chi de ablation')
    ap.add_argument('--lagrangian', action='store_true',
                    help='Constrained RL kieu Lagrangian (de cuong muc 6.3)')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    if args.mode == 'quick':
        quick_test()
    elif args.mode == 'train_pcrl':
        train_pcrl(args.timesteps, args.lam, args.algorithm, not args.no_safety,
                   args.warmup, args.w_ls, args.lagrangian, args.seed)
    elif args.mode == 'train_rl':
        train_pure_rl(args.timesteps, args.algorithm, args.seed)
    elif args.mode == 'train_lstm':
        train_surrogate_rl(args.timesteps, args.algorithm, args.lam, args.seed)
    elif args.mode == 'train_all':
        train_pcrl(args.timesteps, args.lam, args.algorithm, not args.no_safety,
                   args.warmup, args.w_ls, args.lagrangian, args.seed)
        train_pure_rl(args.timesteps, args.algorithm, args.seed)
        train_surrogate_rl(args.timesteps, args.algorithm, args.lam, args.seed)
    elif args.mode == 'evaluate':
        from src.evaluate import main as eval_main
        eval_main()
