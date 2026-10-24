"""Kiem kha thi lop an toan SoP co hieu chuan (Duy duyet 17/10,. CHI DOC ket qua P3, khong chay UKF, khong sua src/."""
import json
import os

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')

import numpy as np

from phys.p3_sensors import analyze as A
from phys.p3_sensors import config as C
from phys.p3_sensors import run_p3 as R

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, 'results', 'phys', 'SOP', 'feasibility.json')
ALPHAS = (0.10, 0.05, 0.01)
SETS = {'E1': [tuple(C.DEFAULT), (0, 5, 15)], 'E2': [tuple(C.DEFAULT), (2, 5)]}
SAC = ('ckpt_O0B0_s0', 'ckpt_O1B0_s0')


def _seeds(split, nodes, est):
    d = R._runs_dir(split)
    pre = C.set_key(nodes, C.CLASS_MAIN, None, None, est) + '_s'
    return sorted(int(f[len(pre):-4]) for f in os.listdir(d) if f.startswith(pre) and f.endswith('.npz'))


def errors(split, nodes, est, truth_rows, maps, d):
    rows = []
    for sd in _seeds(split, nodes, est):
        r = R.load_run(split, nodes, C.CLASS_MAIN, None, sd, est)
        rows += A.run_rows(r, est, truth_rows, r['snap_state'])
    sc = A.score(rows, est, maps, d)
    if sc is None:
        return None
    ok = np.isfinite(sc['e_hat'])
    sop = np.array([x['SoP'] for x in sc['rows']])[ok]
    return {'e_hat': sc['e_hat'][ok], 'e_lc': sc['e_lc'][ok], 'sop': sop, 'eps': sc['eps'],
            'policy': np.array([x['policy'] for x in sc['rows']])[ok]}


def evaluate(dev, test, alpha):
    q = float(np.quantile(dev['e_hat'], 1 - alpha))
    e_new = test['e_hat'] - q
    e_ua = test['e_lc']
    eps = test['eps']
    chan = lambda e: float(np.mean(np.maximum(0.0, -e)))
    out = {'q_alpha_kW': q, 'vuot_eps_moi': float(np.mean(e_new > eps)), 'vuot_eps_UA': float(np.mean(e_ua > eps)),
           'chan_thua_TB_moi_kW': chan(e_new), 'chan_thua_TB_UA_kW': chan(e_ua),
           'chan_thua_trung_vi_moi_kW': float(np.median(np.maximum(0.0, -e_new))),
           'chan_thua_trung_vi_UA_kW': float(np.median(np.maximum(0.0, -e_ua))),
           'n_test': int(len(e_new))}
    grp = {}
    for name, mask in (('theo_luat', ~np.isin(test['policy'], SAC)), ('SAC', np.isin(test['policy'], SAC))):
        if mask.sum():
            grp[name] = {'n': int(mask.sum()), 'vuot_eps_moi': float(np.mean(e_new[mask] > eps)),
                         'vuot_q_moi': float(np.mean(test['e_hat'][mask] > q))}
    out['vong_kin_theo_nhom'] = grp
    return out


def main():
    truth_dev, _ = A.truth('dev')
    maps = A.fit_maps(truth_dev)
    truth_test, _ = A.truth('test')
    res = {'mo_ta': __doc__.strip().splitlines()[0], 'h_f': C.H_F_MAIN, 'alphas': ALPHAS, 'ket_qua': {},
           'p3_data_fingerprint': C.data_fingerprint()}
    for est, sets in SETS.items():
        for nodes in sets:
            for d in ('dis', 'chg'):
                dv = errors('dev', nodes, est, truth_dev, maps, d)
                ts = errors('test', nodes, est, truth_test, maps, d)
                if dv is None or ts is None:
                    continue
                key = f'{est}|{C.set_key(nodes)}|{d}'
                res['ket_qua'][key] = {'n_dev': int(len(dv['e_hat'])), **{f'alpha_{a}': evaluate(dv, ts, a) for a in ALPHAS}}
                r = res['ket_qua'][key]['alpha_0.05']
                print(f"{key:28s} q={r['q_alpha_kW']:6.1f} kW | vuot>eps moi {r['vuot_eps_moi']:.3f} UA {r['vuot_eps_UA']:.3f} | "
                      f"chan thua TB moi {r['chan_thua_TB_moi_kW']:6.1f} UA {r['chan_thua_TB_UA_kW']:6.1f} kW | "
                      f"{ {k: round(v['vuot_eps_moi'], 3) for k, v in r['vong_kin_theo_nhom'].items()} }", flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('->', OUT)


if __name__ == '__main__':
    main()
