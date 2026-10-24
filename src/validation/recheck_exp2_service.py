"""KIEM LAI MUC DICH VU cua 48 checkpoint pilot Exp2 — khong huan luyen lai."""
import argparse
import glob
import json
import os

import numpy as np

from src.agents.pcrl_agent import PCRLAgent, release_agent
from src.evaluate import (EVAL_DAYS, RESULTS_DIR, UNMET_TOL_KWH, BASE_CONFIG,
                          make_env, run_episode, make_model_policy)

REC_DIR = os.path.join(RESULTS_DIR, 'exp2_ablation')
OUT = os.path.join(RESULTS_DIR, 'exp2_ablation', 'service_recheck.json')

CELL_ORDER = [('00', 'rl_thuan', False), ('10', 'reward_only', False),
              ('01', 'projection_only', True), ('11', 'pcrl_full', True)]


def eval_checkpoint(model_path, vecnorm_path, safety, days):
    """Danh gia mot checkpoint qua dung duong ong cua evaluate.py (nguon so lieu duy nhat)."""
    agent = PCRLAgent(algorithm='SAC', safety_projection=safety)
    agent.load(model_path, vecnorm_path)
    pol = make_model_policy(agent.model, agent.vec_env)
    rows = []
    for d in days:
        traj, m = run_episode(make_env(safety=safety), d, pol)
        rows.append({
            'day': d,
            'unmet_kWh': m['unmet_kWh'],
            'unmet_peak_kW': m['unmet_peak_kW'],
            'unmet_hours': m['unmet_hours'],
            'soc_out_of_bounds': m['soc_out_of_bounds'],
            'tes_violations': m['tes_violations'],
            'total_cost_adj': m['total_cost_adj'],
            'soc_min': float(np.min(traj['SoC'])),
            'soc_max': float(np.max(traj['SoC'])),
        })
    release_agent(agent)
    return rows


def main():
    ap = argparse.ArgumentParser(description='Kiem lai muc dich vu cua checkpoint pilot Exp2')
    ap.add_argument('--cells', nargs='+', default=None, help='Ma o: 00 10 01 11')
    ap.add_argument('--seeds', nargs='+', type=int, default=None)
    ap.add_argument('--days', type=int, default=0, help='Chi N ngay dau (0 = du 28)')
    args = ap.parse_args()
    days = EVAL_DAYS[:args.days] if args.days else EVAL_DAYS

    cells = [c for c in CELL_ORDER if not args.cells or c[0] in args.cells]
    print('=' * 100)
    print(f'KIEM LAI MUC DICH VU — {len(days)} ngay, nguong {UNMET_TOL_KWH} kWh/ngay, '
          f'P_chiller_max = {BASE_CONFIG["P_chiller_max"]:.0f} kW')
    print('=' * 100)

    out = {'days': days, 'unmet_tol_kWh': UNMET_TOL_KWH, 'cells': {}}
    hdr = (f"{'o':18s} {'seed':>4s} {'unmet tb':>9s} {'ngay>0,5':>9s} {'P thieu max':>12s} "
           f"{'gio thieu':>10s} {'soc_oob':>8s} {'SoC min':>8s}")
    for code, name, safety in cells:
        print(f"\n--- {code} {name} (safety={safety}) ---")
        print(hdr)
        per_seed = []
        pats = sorted(glob.glob(os.path.join(REC_DIR, f'{name}_seed*', 'model.zip')))
        for mp in pats:
            seed = int(os.path.basename(os.path.dirname(mp)).split('seed')[-1])
            if args.seeds is not None and seed not in args.seeds:
                continue
            vn = os.path.join(os.path.dirname(mp), 'vec_normalize.pkl')
            rows = eval_checkpoint(mp, vn if os.path.exists(vn) else None, safety, days)
            u = np.array([r['unmet_kWh'] for r in rows])
            e = {
                'seed': seed, 'per_day': rows,
                'unmet_mean': float(u.mean()), 'unmet_max': float(u.max()),
                'days_over_tol': int((u > UNMET_TOL_KWH).sum()),
                'unmet_peak_kW': float(max(r['unmet_peak_kW'] for r in rows)),
                'unmet_hours_mean': float(np.mean([r['unmet_hours'] for r in rows])),
                'soc_out_of_bounds': int(sum(r['soc_out_of_bounds'] for r in rows)),
                'soc_min': float(min(r['soc_min'] for r in rows)),
                'soc_max': float(max(r['soc_max'] for r in rows)),
            }
            per_seed.append(e)
            print(f"{name:18s} {seed:4d} {e['unmet_mean']:9.3f} "
                  f"{e['days_over_tol']:>4d}/{len(days):<4d} {e['unmet_peak_kW']:12.1f} "
                  f"{e['unmet_hours_mean']:10.2f} {e['soc_out_of_bounds']:8d} {e['soc_min']:8.3f}",
                  flush=True)
        if per_seed:
            out['cells'][name] = {'code': code, 'safety': safety, 'per_seed': per_seed}
            um = np.array([e['unmet_mean'] for e in per_seed])
            oob = sum(e['soc_out_of_bounds'] for e in per_seed)
            print(f"  => {len(per_seed)} seed | unmet tb {um.mean():.3f} kWh/ngay | "
                  f"seed vuot nguong {int((um > UNMET_TOL_KWH).sum())}/{len(per_seed)} | "
                  f"soc_out_of_bounds tong {oob}")
    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2, default=float)
    print(f"\nDa luu -> {OUT}")


if __name__ == '__main__':
    main()
