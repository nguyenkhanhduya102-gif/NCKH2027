"""Chuan v1 + RuleBased cho Exp2 v2 — do TRUOC khi co bat ky so v2 nao."""
import argparse
import datetime
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.evaluate import (RESULTS_DIR, evaluate_method, make_model_policy, load_sb3,
                          safety_from_checkpoint, make_rulebased_policy)
from src.experiments.exp2_ablation import _git_state, CELL_CODE
from src.experiments.versioning import checkpoint_version
from src.validation import exp2_v2_protocol as P2

ROOT = os.path.dirname(RESULTS_DIR)
V1_DIR = os.path.join(RESULTS_DIR, 'exp2_ablation')
OUT = os.path.join(ROOT, P2.V1_REFERENCE)
TOL = 1e-9


MAIN_TABLE = os.path.join(RESULTS_DIR, 'main_table', 'main_table.json')


def rec_path(cell, seed):
    if cell == 'RuleBased':
        return os.path.join(OUT, 'records', 'RuleBased.json')
    return os.path.join(OUT, 'records', f'{CELL_CODE[cell]}_{cell}_seed{seed}.json')


def save(path, rec):
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(rec, f, indent=1, default=float)
    os.replace(tmp, path)


def rulebased(fp, resume):
    path = rec_path('RuleBased', None)
    if resume and os.path.exists(path):
        if json.load(open(path, encoding='utf-8')).get('fingerprint') != fp:
            raise SystemExit(f'[resume] TU CHOI TRON: {path} khac dau tay.')
        print('  RuleBased: DA CO')
        return
    pd_, agg, _ = evaluate_method(make_rulebased_policy(), safety=False, days=list(P2.DAYS))
    P2.require_day_metrics(pd_, where='RuleBased')
    ref = json.load(open(MAIN_TABLE, encoding='utf-8'))['rows']['RuleBased']['C_adj']
    got = agg['total_cost_adj']['mean']
    err = abs(got - ref) / max(abs(ref), 1.0)
    if err > TOL:
        raise SystemExit(f'RuleBased: KHONG tai lap C_adj bang chinh (sai {err:.2e}).')
    save(path, {'cell': 'RuleBased', 'seed': None, 'fingerprint': fp, 'safety': False,
                'reproduce_rel_err': err,
                'saved_at': datetime.datetime.now().isoformat(timespec='seconds'),
                'per_day': P2.day_record(pd_)})
    print(f'  RuleBased: tai lap {err:.1e}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--resume', action='store_true')
    args = ap.parse_args()
    git, dirty = _git_state()
    if dirty:
        raise SystemExit('TU CHOI: src/ co thay doi chua commit.')
    fp = {'git': git, 'src_dirty': dirty, 'days': list(P2.DAYS), 'tol': TOL,
          'protocol': P2.protocol_fingerprint()}
    os.makedirs(os.path.join(OUT, 'records'), exist_ok=True)

    rulebased(fp, args.resume)
    for cell in P2.V1_REFERENCE_CELLS:
        for seed in P2.SEEDS:
            path = rec_path(cell, seed)
            if args.resume and os.path.exists(path):
                old = json.load(open(path, encoding='utf-8'))
                if old.get('fingerprint') != fp:
                    raise SystemExit(f'[resume] TU CHOI TRON: {path} khac dau tay.')
                print(f'  {cell} seed {seed}: DA CO')
                continue
            d = os.path.join(V1_DIR, f'{cell}_seed{seed}')
            mz = os.path.join(d, 'model.zip')
            if checkpoint_version(mz) != 'v1':
                raise SystemExit(f'{mz} khong phai checkpoint v1.')
            model, vn = load_sb3('SAC', mz, os.path.join(d, 'vec_normalize.pkl'))
            safety, _ = safety_from_checkpoint('PCRL', mz)
            pd_, _agg, _ = evaluate_method(make_model_policy(model, vn), safety=safety,
                                           days=list(P2.DAYS))
            P2.require_day_metrics(pd_, where=f'v1 {cell} seed {seed}')
            ref = json.load(open(os.path.join(V1_DIR, 'records',
                                              f'{CELL_CODE[cell]}_{cell}_seed{seed}.json'),
                                 encoding='utf-8'))['per_day_cost']
            err = max(abs(m['total_cost_adj'] - r) / max(abs(r), 1.0) for m, r in zip(pd_, ref))
            if len(ref) != len(pd_) or err > TOL:
                raise SystemExit(f'{cell} seed {seed}: KHONG tai lap chi phi v1 (sai {err:.2e}).')
            rec = {'cell': cell, 'seed': seed, 'fingerprint': fp, 'reproduce_rel_err': err,
                   'saved_at': datetime.datetime.now().isoformat(timespec='seconds'),
                   'per_day': P2.day_record(pd_)}
            save(path, rec)
            pf = sum(m['proj_frac'] for m in pd_) / len(pd_)
            print(f'  {cell} seed {seed:2d}: tai lap {err:.1e} | proj_frac {pf:.3f}', flush=True)
    print(f'Xong -> {OUT}')


if __name__ == '__main__':
    main()
