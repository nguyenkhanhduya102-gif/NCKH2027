"""Doi chung cho pilot v2: checkpoint v1 cua Exp2 tren DUNG 12 ngay tuning."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.evaluate import (SERVICE_TUNING_DAYS, UNMET_TOL_KWH, RESULTS_DIR, evaluate_method,
                          make_model_policy, load_sb3, safety_from_checkpoint)
from src.experiments.exp2_ablation import CELLS, CELL_CODE, _git_state

V1_DIR = os.path.join(RESULTS_DIR, 'exp2_ablation')
OUT = os.path.join(RESULTS_DIR, 'pcrl_v2', 'pilot', 'v1_on_tuning_days.json')
SEEDS = range(20)
KEYS = ('unmet_kWh', 'tes_violations', 'proj_frac', 'total_cost_adj', 'action_std')


def main():
    git, dirty = _git_state()
    days = list(SERVICE_TUNING_DAYS)
    out = {'git': git, 'src_dirty': dirty, 'days': days, 'unmet_tol_kWh': UNMET_TOL_KWH,
           'cells': {}}
    for name, _r, projection_on, _d in CELLS:
        rows = []
        for s in SEEDS:
            d = os.path.join(V1_DIR, f'{name}_seed{s}')
            mz = os.path.join(d, 'model.zip')
            model, vn = load_sb3('SAC', mz, os.path.join(d, 'vec_normalize.pkl'))
            if model is None:
                raise SystemExit(f'Khong nap duoc {mz}')
            safety, _ = safety_from_checkpoint('PCRL', mz)
            if bool(safety) != projection_on:
                raise SystemExit(f'{mz}: safety trong config ({safety}) lech o {name}')
            pd_, _agg, _ = evaluate_method(make_model_policy(model, vn), safety=safety, days=days)
            per_day = [{'day': int(m['day']), **{k: float(m[k]) for k in KEYS if k in m}}
                       for m in pd_]
            n_bad = sum(p['unmet_kWh'] > UNMET_TOL_KWH for p in per_day)
            rows.append({'seed': s, 'n_days_over': n_bad, 'per_day': per_day})
            print(f"  [{CELL_CODE[name]} {name}] seed {s:2d}: ngay vuot = {n_bad:2d} | "
                  f"unmet max = {max(p['unmet_kWh'] for p in per_day):7.2f}", flush=True)
        out['cells'][name] = {
            'code': CELL_CODE[name],
            'n_seeds_with_violation': sum(r['n_days_over'] > 0 for r in rows),
            'n_day_seed_over': sum(r['n_days_over'] for r in rows),
            'per_seed': rows}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2, default=float)
    print('\nTONG HOP v1 tren 12 ngay tuning (seed hong / 20; ngay-seed vuot / 240):')
    for name, c in out['cells'].items():
        print(f"  {c['code']} {name:16s} {c['n_seeds_with_violation']:2d}/20   "
              f"{c['n_day_seed_over']:3d}/240")


if __name__ == '__main__':
    main()
