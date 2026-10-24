import os
import sys
import json
import argparse

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.agents.pcrl_agent import PCRLAgent
from src.evaluate import (EVAL_DAYS, evaluate_method, make_model_policy,
                          evaluate_no_tes, RESULTS_DIR)
from src.stats import summarize, improvement_pct

OUT_DIR = os.path.join(RESULTS_DIR, 'lambda_sweep')


def main():
    ap = argparse.ArgumentParser(description='Khao sat lambda (de cuong muc 6.3)')
    ap.add_argument('--lambdas', type=float, nargs='+',
                    default=[0.0, 0.01, 0.1, 0.5, 1.0, 5.0])
    ap.add_argument('--seeds', type=int, default=10)
    ap.add_argument('--timesteps', type=int, default=200000)
    ap.add_argument('--algorithm', default='SAC', choices=['SAC', 'PPO'])
    ap.add_argument('--days', type=int, default=0)
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    days = EVAL_DAYS[:args.days] if args.days else EVAL_DAYS

    print('=' * 76)
    print('KHAO SAT LAMBDA (de cuong muc 6.3)')
    print('=' * 76)
    print(f'lambda: {args.lambdas} | {args.seeds} seed | {args.timesteps} buoc\n')

    _pd, base_agg, _ = evaluate_no_tes(days=days)
    base_cost = base_agg['total_cost']['mean']

    out = {'config': vars(args), 'baseline_cost': base_cost, 'rows': {}}
    hdr = (f"{'lambda':>8s} | {'tiet kiem %':>16s} | {'phys':>16s} | "
           f"{'tien nghi K.h':>14s} | {'eta_TES':>8s}")
    print(hdr)
    print('-' * len(hdr))

    for lam in args.lambdas:
        aggs = []
        for seed in range(args.seeds):
            agent = PCRLAgent(algorithm=args.algorithm, physics_weight=lam,
                              safety_projection=True, w_ls=0.0)
            log_dir = os.path.join(OUT_DIR, f'lam_{lam}_seed{seed}')
            agent.train(total_timesteps=args.timesteps, n_envs=4, eval_freq=0,
                        seed=seed, log_dir=log_dir,
                        model_save_path=os.path.join(log_dir, 'model'),
                        progress_bar=False)
            policy = make_model_policy(agent.model, agent.vec_env)
            _pd2, agg, _r = evaluate_method(policy, safety=True, days=days)
            aggs.append(agg)

        row = {
            'saving_pct': summarize([improvement_pct(a['total_cost']['mean'], base_cost)
                                     for a in aggs]),
            'physics_violations': summarize([a['physics_violations']['mean'] for a in aggs]),
            'comfort_Kh': summarize([a['comfort_degree_hours']['mean'] for a in aggs]),
            'eta_TES': summarize([a['eta_TES']['mean'] for a in aggs]),
            'peak_grid': summarize([a['peak_grid']['mean'] for a in aggs]),
            'action_std': summarize([a['action_std']['mean'] for a in aggs]),
        }
        out['rows'][str(lam)] = row
        print(f"{lam:8.3f} | {row['saving_pct']['mean']:7.2f} +-{row['saving_pct']['std']:6.2f} | "
              f"{row['physics_violations']['mean']:8.3f} +-{row['physics_violations']['std']:5.3f} | "
              f"{row['comfort_Kh']['mean']:14.3f} | {row['eta_TES']['mean']:8.3f}")

    lams = sorted(float(k) for k in out['rows'])
    phys = [out['rows'][str(l)]['physics_violations']['mean'] for l in lams]
    cost = [out['rows'][str(l)]['saving_pct']['mean'] for l in lams]
    out['claim_check'] = {
        'physics_decreases_with_lambda': bool(phys[-1] < phys[0]),
        'saving_range_pp': float(max(cost) - min(cost)),
        'note': ('De cuong khang dinh: lambda tang -> vi pham vat ly giam, chi phi '
                 'gan nhu khong doi. Khang dinh nay chi duoc coi la xac nhan khi '
                 'physics_decreases_with_lambda = true VA saving_range_pp nho so '
                 'voi do lech chuan giua cac seed.'),
    }

    path = os.path.join(RESULTS_DIR, 'lambda_sweep_summary.json')
    with open(path, 'w') as f:
        json.dump(out, f, indent=2, default=float)
    print(f"\nDa luu -> {path}")


if __name__ == '__main__':
    main()
