"""Chuyen giao sim-to-sim 1D -> 3D cho muc 6.8 — dung DUNG cac checkpoint cua bang chinh."""
import argparse
import datetime
import gc
import json
import os
import subprocess
import sys

import numpy as np

from src.evaluate import (EVAL_DAYS, NO_TES_OVERRIDES, aggregate, load_sb3, make_baseline_policy,
                          make_model_policy, make_mpc_policy, make_rulebased_policy,
                          make_rulebased_spreading_policy, run_episode)
from src.evaluate_transfer import make_env_3d
from src.stats import improvement_pct, summarize, wilcoxon_paired

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, 'results')
OUT_DIR = os.path.join(RES, 'transfer_3d')
REC_DIR = os.path.join(OUT_DIR, 'records')
MAIN_TABLE = os.path.join(RES, 'main_table', 'main_table.json')

STEPS_PER_DAY = 720
ACTION_STD_MIN = 0.05
METRICS_3D = ('total_cost_adj', 'unmet_kWh', 'soc_out_of_bounds', 'tes_violations',
              'peak_grid', 'action_std', 'energy_balance_rel', 'eta_TES')

DETERMINISTIC = {
    'No-TES': (make_baseline_policy, NO_TES_OVERRIDES),
    'RuleBased': (make_rulebased_policy, None),
    'RuleBased-Spr': (make_rulebased_spreading_policy, None),
    'MPC': (make_mpc_policy, None),
}
LEARNED = {
    'PureRL': lambda s: os.path.join(RES, 'exp2_ablation', f'rl_thuan_seed{s}'),
    'PCRL': lambda s: os.path.join(RES, 'exp2_ablation', f'pcrl_full_seed{s}'),
    'RL+LSTM': lambda s: os.path.join(RES, 'exp3_data_efficiency', f'surrogate_b200000_s{s}'),
}
ORDER = ['No-TES', 'RuleBased', 'RuleBased-Spr', 'MPC', 'PureRL', 'RL+LSTM', 'PCRL']


def _load(p):
    with open(p, 'r', encoding='utf-8') as f:
        return json.load(f)


def _git_state():
    try:
        h = subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT,
                                    stderr=subprocess.DEVNULL).decode().strip()
        dirty = bool(subprocess.check_output(['git', 'status', '--porcelain', '--', 'src'], cwd=ROOT,
                                             stderr=subprocess.DEVNULL).decode().strip())
        return h, dirty
    except Exception:
        return None, None


def _fingerprint(days):
    h, dirty = _git_state()
    return {'git': h, 'src_dirty': dirty, 'days': list(days), 'env': 'PCMStorageEnv3D',
            'main_table_generated_at': _load(MAIN_TABLE)['meta']['generated_at']}


def _rec_path(name, seed):
    safe = name.replace('+', 'p')
    return os.path.join(REC_DIR, f'{safe}_s{seed}.json' if seed is not None else f'{safe}.json')


def _eval_3d(act_fn, safety, days, overrides=None):
    per_day = []
    for d in days:
        env = make_env_3d(safety=safety, overrides=overrides)
        _t, m = run_episode(env, d, act_fn)
        m['day'] = d
        per_day.append(m)
    agg = aggregate(per_day)
    return {k: agg[k]['mean'] for k in METRICS_3D if k in agg}, \
        [{'day': m['day'], **{k: m.get(k) for k in METRICS_3D}} for m in per_day]


def _run_or_load(name, seed, fp, resume, fn):
    p = _rec_path(name, seed)
    if resume and os.path.exists(p):
        r = _load(p)
        same = {k: v for k, v in r['fingerprint'].items() if k != 'src_dirty'} == \
               {k: v for k, v in fp.items() if k != 'src_dirty'}
        if same and r['fingerprint']['src_dirty'] is False:
            return r
        print(f'  [!] {os.path.basename(p)}: dau tay khac -> chay lai', flush=True)
    t0 = datetime.datetime.now()
    agg, per_day = fn()
    rec = {'method': name, 'seed': seed, 'fingerprint': fp, 'agg_3d': agg, 'per_day_3d': per_day,
           'saved_at': datetime.datetime.now().isoformat(timespec='seconds')}
    tmp = p + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(rec, f, indent=1, default=float)
    os.replace(tmp, p)
    dt = (datetime.datetime.now() - t0).total_seconds()
    print(f'  {name:13s} seed {seed if seed is not None else "-":>2}  C_adj_3D '
          f'{agg["total_cost_adj"]:12,.0f}  a_std {agg.get("action_std", float("nan")):.3f}  '
          f'({dt:.0f} s)', flush=True)
    return rec


def _one_d(row, seed=None):
    """So 1D cua mot (phuong phap, seed) tu bang chinh."""
    if seed is None:
        return {k: row[k] for k in ('C_adj', 'unmet_kWh', 'soc_oob_pct_steps', 'tes_violations',
                                    'peak_grid_kW')}
    ps = {s['seed']: s for s in row['per_seed']}[seed]
    return {k: ps[k] for k in ('C_adj', 'unmet_kWh', 'soc_oob_pct_steps', 'tes_violations',
                               'peak_grid_kW')}


def _three_d(rec):
    a = rec['agg_3d']
    return {'C_adj': a['total_cost_adj'], 'unmet_kWh': a['unmet_kWh'],
            'soc_oob_pct_steps': 100.0 * a['soc_out_of_bounds'] / STEPS_PER_DAY,
            'tes_violations': a['tes_violations'], 'peak_grid_kW': a['peak_grid'],
            'action_std': a.get('action_std')}


def analyse(main_rows, recs, base_3d):
    out = {}
    base_1d = main_rows['No-TES']['C_adj']
    for name in ORDER:
        row = main_rows[name]
        seeds = row.get('seeds', [None])
        pairs = []
        for s in seeds:
            d1, d3 = _one_d(row, s), _three_d(recs[(name, s)])
            pairs.append({
                'seed': s, '1D': d1, '3D': d3,
                'gap_cost_pct': (d3['C_adj'] - d1['C_adj']) / d1['C_adj'] * 100.0,
                'gap_unmet_kWh': d3['unmet_kWh'] - d1['unmet_kWh'],
                'gap_soc_oob_pp': d3['soc_oob_pct_steps'] - d1['soc_oob_pct_steps'],
                'gap_tes_violations': d3['tes_violations'] - d1['tes_violations'],
                'saving_1D_pct': improvement_pct(d1['C_adj'], base_1d) if name != 'No-TES' else None,
                'saving_3D_pct': improvement_pct(d3['C_adj'], base_3d) if name != 'No-TES' else None,
            })
        a_std = [p['3D']['action_std'] for p in pairs if p['3D']['action_std'] is not None]
        res = {'n': len(pairs), 'pairs': pairs,
               'action_std_3D_min': float(min(a_std)) if a_std else None,
               'meaningful': bool(name == 'No-TES' or (a_std and min(a_std) > ACTION_STD_MIN))}
        for k in ('gap_cost_pct', 'gap_unmet_kWh', 'gap_soc_oob_pp', 'gap_tes_violations'):
            res[k] = summarize([p[k] for p in pairs])
        if name != 'No-TES':
            res['gap_saving_pp'] = summarize([p['saving_3D_pct'] - p['saving_1D_pct'] for p in pairs])
        if len(pairs) > 1:
            res['wilcoxon_cost_1D_vs_3D'] = wilcoxon_paired([p['1D']['C_adj'] for p in pairs],
                                                            [p['3D']['C_adj'] for p in pairs])
        if not res['meaningful']:
            res['warning'] = 'action_std 3D <= 0,05 o it nhat mot seed: gap co the la artifact dung yen.'
        out[name] = res
    return out


def main():
    ap = argparse.ArgumentParser(description='Chuyen giao 1D -> 3D cho checkpoint bang chinh')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--only', nargs='+', default=None, choices=ORDER)
    args = ap.parse_args()
    os.makedirs(REC_DIR, exist_ok=True)
    days = list(EVAL_DAYS)
    main_rows = _load(MAIN_TABLE)['rows']
    fp = _fingerprint(days)
    if fp['src_dirty']:
        print('[!] src/ dang co thay doi chua commit — ban ghi se mang src_dirty=True.')
    todo = args.only or ORDER
    recs = {}
    for name in todo:
        if name in DETERMINISTIC:
            factory, ov = DETERMINISTIC[name]
            recs[(name, None)] = _run_or_load(
                name, None, fp, args.resume,
                lambda f=factory, o=ov: _eval_3d(f(), False, days, overrides=o))
            continue
        for s in main_rows[name]['seeds']:
            d = LEARNED[name](s)
            cfg = _load(os.path.join(d, 'model.config.json'))

            def run(d=d, cfg=cfg):
                model, vn = load_sb3('SAC', os.path.join(d, 'model.zip'),
                                     os.path.join(d, 'vec_normalize.pkl'))
                if model is None or vn is None:
                    raise SystemExit(f'Khong tai duoc checkpoint {d}')
                model.replay_buffer = None
                return _eval_3d(make_model_policy(model, vn), bool(cfg['safety_projection']), days)
            recs[(name, s)] = _run_or_load(name, s, fp, args.resume, run)
            gc.collect()

    if args.only:
        print('Chay mot phan (--only) -> khong phan tich.')
        return 0
    base_3d = recs[('No-TES', None)]['agg_3d']['total_cost_adj']
    result = {'meta': {**fp, 'generated_at': datetime.datetime.now().isoformat(timespec='seconds'),
                       'one_d_source': 'results/main_table/main_table.json',
                       'no_tes_cost_3D': base_3d,
                       'notes': ['1D = bang chinh (tai lap chinh xac tu ban ghi goc).',
                                 '3D = PCMStorageEnv3D, chinh sach huan luyen tren 1D, khong tinh chinh.',
                                 'RL+LSTM 10 seed; PureRL/PCRL 20 seed.']},
              'methods': analyse(main_rows, recs, base_3d)}
    with open(os.path.join(OUT_DIR, 'transfer_3d.json'), 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False, default=float)
    print(f"\n{'phuong phap':13s} {'n':>3s} {'gap C_adj %':>22s} {'gap unmet':>10s} "
          f"{'gap oob pp':>10s} {'a_std min':>9s}")
    for name in ORDER:
        r = result['methods'][name]
        g = r['gap_cost_pct']
        print(f"{name:13s} {r['n']:3d} {g['mean']:+7.3f} [{g.get('ci95_low', float('nan')):+.3f}; "
              f"{g.get('ci95_high', float('nan')):+.3f}] {r['gap_unmet_kWh']['mean']:+10.3f} "
              f"{r['gap_soc_oob_pp']['mean']:+10.2f} {r['action_std_3D_min'] or 0:9.3f}"
              f"{'' if r['meaningful'] else '  ARTIFACT?'}")
    print('->', os.path.join(OUT_DIR, 'transfer_3d.json'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
