"""Tai lap phia v1 cua Exp3 v2 (B2."""
import argparse
import datetime
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.evaluate import (RESULTS_DIR, evaluate_method, make_model_policy, load_sb3,
                          safety_from_checkpoint)
from src.experiments.exp2_ablation import _git_state
from src.experiments.versioning import checkpoint_version
from src.validation import exp2_v2_protocol as P2
from src.validation import exp3_v2_protocol as P3V2

V1_CKPT = os.path.join(RESULTS_DIR, 'exp3_data_efficiency')


def rec_path(branch, budget, seed):
    return os.path.join(P3V2.EXP3_V1_REPRO, f'{branch}_b{budget}_s{seed}.json')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--resume', action='store_true')
    args = ap.parse_args()
    git, dirty = _git_state()
    if dirty:
        raise SystemExit('TU CHOI: src/ co thay doi chua commit.')
    fp = {'git': git, 'src_dirty': dirty, 'days': list(P3V2.DAYS), 'tol': P3V2.REPRO_TOL,
          'protocol_v2': P3V2.protocol_fingerprint()}
    os.makedirs(P3V2.EXP3_V1_REPRO, exist_ok=True)

    for branch in P3V2.BRANCHES_TRAIN:
        for budget in P3V2.BUDGETS_TRAIN:
            for seed in P3V2.SEEDS:
                path = rec_path(branch, budget, seed)
                if args.resume and os.path.exists(path):
                    if json.load(open(path, encoding='utf-8')).get('fingerprint') != fp:
                        raise SystemExit(f'[resume] TU CHOI TRON: {path} khac dau tay.')
                    print(f'  {branch} b{budget} s{seed}: DA CO')
                    continue
                d = os.path.join(V1_CKPT, f'{branch}_b{budget}_s{seed}')
                mz = os.path.join(d, 'model.zip')
                if checkpoint_version(mz) != 'v1':
                    raise SystemExit(f'{mz} khong phai checkpoint v1.')
                model, vn = load_sb3('SAC', mz, os.path.join(d, 'vec_normalize.pkl'))
                if model is None:
                    raise SystemExit(f'Khong nap duoc {mz}')
                safety, _ = safety_from_checkpoint('PCRL', mz)
                pd_, _agg, _ = evaluate_method(make_model_policy(model, vn), safety=safety,
                                               days=list(P3V2.DAYS))
                P2.require_day_metrics(pd_, where=f'v1 {branch} b{budget} s{seed}')
                old = json.load(open(os.path.join(P3V2.EXP3_V1_REC, f'{branch}_b{budget}_s{seed}.json'),
                                     encoding='utf-8'))
                ref = [x['total_cost_adj'] for x in old['per_day']]
                err = max(abs(m['total_cost_adj'] - r) / max(abs(r), 1.0) for m, r in zip(pd_, ref))
                if len(ref) != len(pd_) or err > P3V2.REPRO_TOL:
                    raise SystemExit(f'{branch} b{budget} s{seed}: KHONG tai lap Exp3 v1 (sai {err:.2e}).')
                rec = {'branch': branch, 'budget': budget, 'seed': seed, 'fingerprint': fp,
                       'reproduce_rel_err': err, 'saving_pct_v1_record': old['saving_pct'],
                       'baseline_cost': old['baseline_cost'],
                       'saved_at': datetime.datetime.now().isoformat(timespec='seconds'),
                       'per_day': P2.day_record(pd_)}
                tmp = path + '.tmp'
                with open(tmp, 'w', encoding='utf-8') as f:
                    json.dump(rec, f, indent=1, default=float)
                os.replace(tmp, path)
                print(f'  {branch} b{budget:6d} s{seed}: tai lap {err:.1e}', flush=True)
    print(f'Xong -> {P3V2.EXP3_V1_REPRO}')


if __name__ == '__main__':
    main()
