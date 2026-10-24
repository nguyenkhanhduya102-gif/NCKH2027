import os
import sys
import json
import argparse

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.evaluate import (EVAL_DAYS, EVAL_T_INIT, REP_DAY, BASE_CONFIG,
                          make_env, make_model_policy, make_baseline_policy,
                          make_rulebased_policy, make_rulebased_spreading_policy,
                          make_mpc_policy,
                          load_sb3, load_principal_model, run_episode, RESULTS_DIR,
                          NO_TES_OVERRIDES, safety_from_checkpoint)
from src.environment.pcm_env_3d import PCMStorageEnv3D
from src.stats import summarize, wilcoxon_paired

ACTION_STD_MIN = 0.05


def make_env_3d(safety=False, price_scenario='tou_evn', load_scenario='hanoi',
                overrides=None):
    cfg = dict(BASE_CONFIG)
    cfg.update({'safety_projection': safety, 'price_scenario': price_scenario,
                'load_scenario': load_scenario})
    if overrides:
        cfg.update(overrides)
    return PCMStorageEnv3D(config=cfg)


def evaluate_env(env_factory, act_fn, safety, days, overrides=None):
    per_day = []
    for day in days:
        env = env_factory(safety=safety, overrides=overrides)
        _traj, m = run_episode(env, day, act_fn)
        per_day.append(m)
    keys = ['total_cost', 'peak_grid', 'eta_TES', 'comfort_degree_hours',
            'physics_violations', 'energy_balance_rel', 'avg_SoC', 'action_std']
    return ({k: summarize([m[k] for m in per_day]) for k in keys},
            [m['total_cost'] for m in per_day])


def collect_policies():
    pol = [('No-TES', make_baseline_policy(), False, NO_TES_OVERRIDES),
           ('RuleBased', make_rulebased_policy(), False, None),
           ('RuleBased-Spr', make_rulebased_spreading_policy(), False, None),
           ('MPC', make_mpc_policy(), False, None)]
    rl_path = os.path.join(RESULTS_DIR, 'rl_model.zip')
    rl, rl_vn = load_sb3('SAC', rl_path,
                         os.path.join(RESULTS_DIR, 'rl_logs', 'vec_normalize.pkl'))
    if rl is not None:
        sf, _ = safety_from_checkpoint('PureRL', rl_path)
        pol.append(('PureRL', make_model_policy(rl, rl_vn), sf, None))
    pcrl, pcrl_vn, algo, pcrl_path = load_principal_model()
    if pcrl is not None:
        sf, _ = safety_from_checkpoint('PCRL', pcrl_path)
        pol.append(('PCRL', make_model_policy(pcrl, pcrl_vn), sf, None))
    else:
        print('  [!] Chua co pcrl_model.zip -> chi chay cac baseline')
    return pol


def main():
    ap = argparse.ArgumentParser(description='GD3: chuyen giao 1D -> 3D')
    ap.add_argument('--days', type=int, default=0,
                    help='Chi lay N ngay dau cua EVAL_DAYS (0 = du 28). Dung cho A6.')
    args = ap.parse_args()
    days = EVAL_DAYS[:args.days] if args.days else EVAL_DAYS
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print('=' * 76)
    print('GIAI DOAN 3 - CHUYEN GIAO SIM-TO-SIM 1D -> 3D')
    print('=' * 76)
    print(f'{len(days)} ngay co dinh | canh bao: gap chi co y nghia khi '
          f'action_std > {ACTION_STD_MIN}\n')

    out = {'days': days, 'action_std_min': ACTION_STD_MIN, 'cells': {}}
    hdr = (f"{'chinh sach':10s} | {'env':3s} | {'chi phi':>10s} | {'eta':>6s} | "
           f"{'tien nghi':>9s} | {'a_std':>6s}")
    print(hdr)
    print('-' * len(hdr))

    for name, act, safety, ov in collect_policies():
        cells, costs = {}, {}
        for label, factory in [('1D', make_env), ('3D', make_env_3d)]:
            agg, per_day = evaluate_env(factory, act, safety, days, overrides=ov)
            cells[label] = agg
            costs[label] = per_day
            print(f"{name:10s} | {label:3s} | {agg['total_cost']['mean']:10.0f} | "
                  f"{agg['eta_TES']['mean']:6.3f} | "
                  f"{agg['comfort_degree_hours']['mean']:9.3f} | "
                  f"{agg['action_std']['mean']:6.3f}")

        a_std = cells['1D']['action_std']['mean']
        gap = {
            'cost_gap_pct': (cells['3D']['total_cost']['mean']
                             - cells['1D']['total_cost']['mean'])
                            / max(cells['1D']['total_cost']['mean'], 1e-9) * 100,
            'eta_gap': cells['3D']['eta_TES']['mean'] - cells['1D']['eta_TES']['mean'],
            'comfort_gap_Kh': (cells['3D']['comfort_degree_hours']['mean']
                               - cells['1D']['comfort_degree_hours']['mean']),
            'action_std_1D': a_std,
            'meaningful': bool(a_std > ACTION_STD_MIN),
        }
        if not gap['meaningful']:
            gap['warning'] = ('action_std qua nho: chinh sach gan nhu khong hanh '
                              'dong, nen transfer gap ~ 0 la artifact chu khong '
                              'phai bang chung chuyen giao tot.')
        gap['wilcoxon_1D_vs_3D'] = wilcoxon_paired(costs['1D'], costs['3D'])
        out['cells'][name] = {'1D': cells['1D'], '3D': cells['3D'], 'transfer_gap': gap}
        print(f"{'':10s} | gap: chi phi {gap['cost_gap_pct']:+.2f}% | "
              f"eta {gap['eta_gap']:+.3f} | "
              f"{'CO Y NGHIA' if gap['meaningful'] else 'ARTIFACT (idle)'}\n")

    path = os.path.join(RESULTS_DIR, 'transfer_summary.json')
    with open(path, 'w') as f:
        json.dump(out, f, indent=2, default=float)
    print(f'Da luu -> {path}')


if __name__ == '__main__':
    main()
