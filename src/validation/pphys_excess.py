"""Phuong an B: lenh dieu khien vuot TRAN TRUYEN NHIET P_phys."""
import argparse
import datetime
import gc
import json
import os
import subprocess
import sys

import numpy as np

from src.evaluate import (EVAL_DAYS, load_sb3, make_env, make_model_policy, make_mpc_policy,
                          make_rulebased_policy, make_rulebased_spreading_policy, run_episode)
from src.stats import summarize

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, 'results')
OUT_DIR = os.path.join(RES, 'pphys_excess')
REC_DIR = os.path.join(OUT_DIR, 'records')
MAIN_TABLE = os.path.join(RES, 'main_table', 'main_table.json')
EXP2_REC = os.path.join(RES, 'exp2_ablation', 'records')
TOL = 1e-9

KEYS = [f'p_phys_excess_{q}_{tag}_{d}' for tag in ('raw', 'proj') for d in ('dis', 'chg')
        for q in ('steps', 'kWh', 'max')] + \
       [f'p_phys_excess_{q}_{tag}' for tag in ('raw', 'proj') for q in ('steps', 'kWh')]

DETERMINISTIC = {'MPC': make_mpc_policy, 'RuleBased': make_rulebased_policy,
                 'RuleBased-Spr': make_rulebased_spreading_policy}
EXP2_CELLS = {'00 RL co so': ('rl_thuan', '00'), '10 Chi phat mem': ('reward_only', '10'),
              '01 Chi chieu cung': ('projection_only', '01'), '11 PCRL day du': ('pcrl_full', '11')}
ORDER = list(DETERMINISTIC) + list(EXP2_CELLS) + ['RL+LSTM']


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


def units():
    """(ten, seed, ham tao act_fn, safety, chuan tai lap)."""
    rows = _load(MAIN_TABLE)['rows']
    out = []
    for name, factory in DETERMINISTIC.items():
        out.append((name, None, factory, False, ('mean', rows[name]['C_adj'])))
    for name, (cell_dir, code) in EXP2_CELLS.items():
        for s in range(20):
            d = os.path.join(RES, 'exp2_ablation', f'{cell_dir}_seed{s}')
            ref = _load(os.path.join(EXP2_REC, f'{code}_{cell_dir}_seed{s}.json'))['per_day_cost']
            out.append((name, s, d, None, ('per_day', ref)))
    for ps in rows['RL+LSTM']['per_seed']:
        s = ps['seed']
        d = os.path.join(RES, 'exp3_data_efficiency', f'surrogate_b200000_s{s}')
        out.append(('RL+LSTM', s, d, None, ('mean', ps['C_adj'])))
    return out


def _act_and_safety(spec, safety):
    if callable(spec):
        return spec(), safety, None
    cfg = _load(os.path.join(spec, 'model.config.json'))
    model, vn = load_sb3('SAC', os.path.join(spec, 'model.zip'), os.path.join(spec, 'vec_normalize.pkl'))
    if model is None or vn is None:
        raise SystemExit(f'Khong tai duoc checkpoint {spec}')
    model.replay_buffer = None
    return make_model_policy(model, vn), bool(cfg['safety_projection']), model


def evaluate_unit(spec, safety, ref):
    act, safety, model = _act_and_safety(spec, safety)
    per_day = []
    for day in EVAL_DAYS:
        env = make_env(safety=safety)
        _t, m = run_episode(env, day, act)
        per_day.append({'day': day, 'total_cost_adj': m['total_cost_adj'],
                        **{k: m[k] for k in KEYS}})
    del model
    gc.collect()
    costs = np.array([p['total_cost_adj'] for p in per_day])
    kind, val = ref
    if kind == 'per_day':
        rel = float(np.max(np.abs(costs - np.asarray(val)) / np.abs(np.asarray(val))))
    else:
        rel = float(abs(costs.mean() - val) / abs(val))
    return per_day, safety, rel


def _rec_path(name, seed):
    safe = name.replace(' ', '_').replace('+', 'p')
    return os.path.join(REC_DIR, f'{safe}.json' if seed is None else f'{safe}_s{seed}.json')


def summarise(recs):
    out = {}
    for name in ORDER:
        rs = [r for r in recs if r['method'] == name]
        if not rs:
            continue
        per_seed = []
        for r in rs:
            pd_ = r['per_day']
            row = {'seed': r['seed']}
            for k in KEYS:
                v = [p[k] for p in pd_]
                row[k] = float(max(v)) if '_max_' in k else float(np.mean(v))
            row['days_with_raw_excess'] = int(sum(1 for p in pd_ if p['p_phys_excess_steps_raw'] > 0))
            per_seed.append(row)
        res = {'n': len(per_seed), 'safety_projection': rs[0]['safety'], 'per_seed': per_seed}
        for k in KEYS + ['days_with_raw_excess']:
            res[k] = summarize([p[k] for p in per_seed])
        out[name] = res
    return out


def main():
    ap = argparse.ArgumentParser(description='Phuong an B: lenh vuot tran truyen nhiet P_phys')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--verify', type=int, default=0, help='chi chay N don vi dau de kiem tai lap')
    a = ap.parse_args()
    os.makedirs(REC_DIR, exist_ok=True)
    git, dirty = _git_state()
    if dirty:
        print('[!] src/ co thay doi chua commit -> ban ghi mang src_dirty=True.')
    todo = units()[:a.verify] if a.verify else units()
    recs = []
    for name, seed, spec, safety, ref in todo:
        p = _rec_path(name, seed)
        if a.resume and os.path.exists(p):
            r = _load(p)
            if r['git_src_dirty'] is False and r['reproduce_rel_err'] <= TOL:
                recs.append(r)
                continue
        t0 = datetime.datetime.now()
        per_day, safety_used, rel = evaluate_unit(spec, safety, ref)
        dt = (datetime.datetime.now() - t0).total_seconds()
        tag = 'OK' if rel <= TOL else 'LECH'
        print(f'  {name:18s} seed {seed if seed is not None else "-":>2}  tai lap {rel:.2e} {tag}  '
              f'raw {np.mean([d["p_phys_excess_steps_raw"] for d in per_day]):7.1f} buoc/ngay  '
              f'proj {np.mean([d["p_phys_excess_steps_proj"] for d in per_day]):7.1f}  ({dt:.0f} s)',
              flush=True)
        if rel > TOL:
            raise SystemExit(f'DUNG: {name} seed {seed} khong tai lap chi phi goc (lech {rel:.2e}).')
        r = {'method': name, 'seed': seed, 'safety': safety_used, 'git': git, 'git_src_dirty': dirty,
             'reproduce_rel_err': rel, 'saved_at': datetime.datetime.now().isoformat(timespec='seconds'),
             'per_day': per_day}
        tmp = p + '.tmp'
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(r, f, indent=1, default=float)
        os.replace(tmp, p)
        recs.append(r)
    if a.verify:
        print(f'Kiem tai lap {len(recs)}/{len(todo)} don vi: dat.')
        return 0
    result = {'meta': {'git': git, 'src_dirty': dirty, 'days': list(EVAL_DAYS),
                       'generated_at': datetime.datetime.now().isoformat(timespec='seconds'),
                       'n_records': len(recs), 'tol_reproduce': TOL,
                       'definition': ('xa: max(0, min(a*P_dis,max, Q_load) - P_phys,dis); '
                                      'nap: max(0, |a|*P_chg,max - P_phys,chg); P_phys tu T_hx cua '
                                      'trang thai truoc buoc; raw = a_raw, proj = a_soc; bo qua vung chet.'),
                       'notes': ['Chi danh gia lai checkpoint v1, khong huan luyen.',
                                 'steps, kWh: trung binh ngay trong seed; max: lon nhat qua 28 ngay.',
                                 'Voi o co chieu, proj = 0 la he qua thiet ke, khong phai bang chung doc lap.']},
              'methods': summarise(recs)}
    with open(os.path.join(OUT_DIR, 'pphys_excess.json'), 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False, default=float)
    print(f"\n{'phuong phap':18s} {'n':>3s} {'raw buoc/ngay':>14s} {'raw kWh/ngay':>13s} "
          f"{'raw max kW':>10s} {'proj buoc':>10s} {'ngay co vuot':>12s}")
    for name, r in result['methods'].items():
        print(f"{name:18s} {r['n']:3d} {r['p_phys_excess_steps_raw']['mean']:14.1f} "
              f"{r['p_phys_excess_kWh_raw']['mean']:13.2f} "
              f"{max(r['p_phys_excess_max_raw_dis']['max'], r['p_phys_excess_max_raw_chg']['max']):10.1f} "
              f"{r['p_phys_excess_steps_proj']['mean']:10.1f} {r['days_with_raw_excess']['mean']:12.1f}")
    print('->', os.path.join(OUT_DIR, 'pphys_excess.json'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
