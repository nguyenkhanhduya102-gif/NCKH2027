import os
import sys
import json
import argparse

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.agents.pcrl_agent import PCRLAgent, release_agent
from src.agents.pure_rl_agent import PureRLAgent
from src.agents.surrogate_rl_agent import SurrogateRLAgent
from src.evaluate import (EVAL_DAYS, evaluate_method, make_model_policy,
                          make_baseline_policy, make_rulebased_policy,
                          make_rulebased_spreading_policy, NO_TES_OVERRIDES,
                          make_mpc_policy, RESULTS_DIR)
from src.environment.price_load import EVAL_SCENARIOS, describe_scenarios
from src.stats import summarize, wilcoxon_paired, improvement_pct

OUT_DIR = os.path.join(RESULTS_DIR, 'stage1')

RL_BRANCHES = [
    ('PureRL',  'RL thuan (khong rang buoc vat ly)'),
    ('RL+LSTM', 'RL + surrogate du lieu-thuan'),
    ('PCRL',    'PCRL day du (hai co che vat ly)'),
]


def build_agent(branch, lam, algorithm, seed):
    if branch == 'PureRL':
        return PureRLAgent(algorithm=algorithm)
    if branch == 'RL+LSTM':
        a = SurrogateRLAgent(algorithm=algorithm, physics_weight=lam, kind='lstm',
                             n_collect_episodes=20, safety_projection=True, seed=seed)
        a.build_surrogate(verbose=False)
        return a
    return PCRLAgent(algorithm=algorithm, physics_weight=lam,
                     safety_projection=True, w_ls=0.0)


def train_eval_all(args, scenarios, days):
    """Huan luyen TUNG (nhanh, seed) -> danh gia NGAY tren moi kich ban -> GIAI PHONG agent."""
    store = {}
    for branch, desc in RL_BRANCHES:
        for seed in range(args.seeds):
            print(f"  [{branch}] seed {seed} / {args.seeds} ...", flush=True)
            agent = build_agent(branch, args.lam, args.algorithm, seed)
            log_dir = os.path.join(OUT_DIR, f'{branch}_seed{seed}')
            agent.train(total_timesteps=args.timesteps, n_envs=4, eval_freq=0,
                        seed=seed, log_dir=log_dir,
                        model_save_path=os.path.join(log_dir, 'model'),
                        progress_bar=False)
            policy = make_model_policy(agent.model, agent.vec_env)
            for sc_name, price_sc, load_sc in scenarios:
                pd_, agg, _ = evaluate_method(
                    policy, safety=agent.safety_projection, days=days,
                    price_scenario=price_sc, load_scenario=load_sc)
                store.setdefault((sc_name, branch), []).append(
                    (agg, [m['total_cost_adj'] for m in pd_]))
            del policy
            release_agent(agent)
            del agent
    return store


def main():
    ap = argparse.ArgumentParser(description='Giai doan 1: 5 cau hinh x kich ban x seed')
    ap.add_argument('--timesteps', type=int, default=300000)
    ap.add_argument('--seeds', type=int, default=10,
                    help='De cuong ghi >= 5, nhung phan tich luc kiem dinh 23/09 loai muc do: '
                         'n = 5 khong the dat p < 0,05. Toi thieu 8, ngan sach du kien 10.')
    ap.add_argument('--lam', type=float, default=0.1)
    ap.add_argument('--algorithm', default='SAC', choices=['SAC', 'PPO'])
    ap.add_argument('--scenarios', nargs='+', default=[s[0] for s in EVAL_SCENARIOS])
    ap.add_argument('--days', type=int, default=0)
    ap.add_argument('--skip-train', action='store_true')
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    days = EVAL_DAYS[:args.days] if args.days else EVAL_DAYS
    scenarios = [s for s in EVAL_SCENARIOS if s[0] in args.scenarios]

    print('=' * 76)
    print('GIAI DOAN 1 - MO PHONG (de cuong muc 7)')
    print('=' * 76)
    print(f'{args.algorithm} | {args.timesteps} buoc | {args.seeds} seed | '
          f'{len(scenarios)} kich ban | {len(days)} ngay\n')

    print('Huan luyen cac nhanh RL (danh gia ngay sau moi seed roi giai phong)...')
    store = {} if args.skip_train else train_eval_all(args, scenarios, days)

    out = {'config': vars(args), 'scenario_table': describe_scenarios(),
           'scenarios': {}}

    for sc_name, price_sc, load_sc in scenarios:
        print(f"\n--- Kich ban {sc_name} (gia={price_sc}, tai={load_sc}) ---")
        sc = {'price_scenario': price_sc, 'load_scenario': load_sc,
              'in_distribution': sc_name == 'train', 'methods': {}}
        per_day_cost = {}

        det_mean = {}
        for name, act, safety, ov in [
                ('No-TES', make_baseline_policy(), False, NO_TES_OVERRIDES),
                ('RuleBased', make_rulebased_policy(), False, None),
                ('RuleBased-Spr', make_rulebased_spreading_policy(), False, None),
                ('MPC', make_mpc_policy(), False, None)]:
            pd_, agg, _ = evaluate_method(act, safety=safety, days=days,
                                          price_scenario=price_sc,
                                          load_scenario=load_sc, overrides=ov)
            sc['methods'][name] = {'n_seeds': 0, 'agg': agg}
            per_day_cost[name] = [m['total_cost_adj'] for m in pd_]
            det_mean[name] = agg['total_cost_adj']['mean']

        base_cost = det_mean['No-TES']

        seed_mean = {}
        for branch, desc in RL_BRANCHES:
            rows = store.get((sc_name, branch), [])
            seed_aggs = [r[0] for r in rows]
            seed_cost_by_day = [r[1] for r in rows]
            if not seed_aggs:
                print(f"  [!] {branch}: khong co model -> bo qua")
                continue
            entry = {'desc': desc, 'n_seeds': len(seed_aggs), 'per_seed': {}}
            for key in ('total_cost', 'peak_grid', 'eta_TES',
                        'comfort_degree_hours', 'physics_violations', 'co2_kg'):
                entry['per_seed'][key] = summarize([a[key]['mean'] for a in seed_aggs])
            entry['saving_pct'] = summarize(
                [improvement_pct(a['total_cost_adj']['mean'], base_cost) for a in seed_aggs])
            sc['methods'][branch] = entry
            seed_mean[branch] = [float(np.mean(c)) for c in seed_cost_by_day]
            per_day_cost[branch] = list(np.mean(np.array(seed_cost_by_day), axis=0))

        sc['wilcoxon_seed'] = {'don_vi': 'seed',
                              'giai_thich': 'Moi gia tri la trung binh cua mot seed tren cung '
                                            f'{len(days)} ngay. RL vs RL: ghep seed i voi seed i. '
                                            'RL vs tat dinh: hieu giua trung binh cua seed i va '
                                            'gia tri tat dinh (hang so) tren cung tap ngay.'}
        if 'PCRL' in seed_mean:
            n = len(seed_mean['PCRL'])
            for other, vals in seed_mean.items():
                if other != 'PCRL':
                    sc['wilcoxon_seed'][f'PCRL_vs_{other}'] = wilcoxon_paired(
                        seed_mean['PCRL'], vals, alternative='less')
            for other, m in det_mean.items():
                sc['wilcoxon_seed'][f'PCRL_vs_{other}'] = wilcoxon_paired(
                    seed_mean['PCRL'], [m] * n, alternative='less')

        sc['wilcoxon_day_deterministic'] = {
            'don_vi': 'ngay',
            'canh_bao': 'Day la kiem dinh BIEN THIEN THEO NGAY giua hai phuong phap tat dinh, '
                        'KHONG phai kiem dinh theo seed. Khong dung de ket luan ve thuat toan.'}
        for a, b in (('RuleBased', 'MPC'), ('RuleBased', 'RuleBased-Spr'),
                     ('No-TES', 'RuleBased')):
            if a in per_day_cost and b in per_day_cost:
                sc['wilcoxon_day_deterministic'][f'{a}_vs_{b}'] = wilcoxon_paired(
                    per_day_cost[a], per_day_cost[b])

        out['scenarios'][sc_name] = sc
        print_scenario(sc, base_cost)

    path = os.path.join(OUT_DIR, 'stage1_summary.json')
    with open(path, 'w') as f:
        json.dump(out, f, indent=2, default=float)
    print(f"\nDa luu -> {path}")


def print_scenario(sc, base_cost):
    hdr = (f"{'phuong phap':14s} | {'seed':>4s} | {'tiet kiem %':>16s} | "
           f"{'eta_TES':>8s} | {'tien nghi K.h':>13s}")
    print(hdr)
    print('-' * len(hdr))
    for name, e in sc['methods'].items():
        if e['n_seeds'] == 0:
            agg = e['agg']
            sav = improvement_pct(agg['total_cost_adj']['mean'], base_cost)
            print(f"{name:14s} | {'-':>4s} | {sav:15.2f}  | "
                  f"{agg['eta_TES']['mean']:8.3f} | "
                  f"{agg['comfort_degree_hours']['mean']:13.3f}")
        else:
            s = e['saving_pct']
            print(f"{name:14s} | {e['n_seeds']:4d} | "
                  f"{s['mean']:7.2f} +-{s['std']:6.2f} | "
                  f"{e['per_seed']['eta_TES']['mean']:8.3f} | "
                  f"{e['per_seed']['comfort_degree_hours']['mean']:13.3f}")


if __name__ == '__main__':
    main()
