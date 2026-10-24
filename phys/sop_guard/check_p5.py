"""Hai kiem re truoc khi khoa P5 (Duy cho chay 17/10). CHI DOC du lieu P2/P3, khong chay UKF, khong sua src/."""
import json
import os

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import numpy as np

from phys.p2_map import data as D2
from phys.p3_sensors import analyze as A
from phys.p3_sensors import config as C
from phys.sop_guard import feasibility as F

ROOT = F.ROOT
OUT = os.path.join(ROOT, 'results', 'phys', 'SOP', 'check_p5.json')
A_TOTAL = 507.6
UA_DIR = {'dis': 180.2 * A_TOTAL / 1000.0, 'chg': 260.1 * A_TOTAL / 1000.0}
P_MAX = {'dis': 230.0, 'chg': 195.0}
T_RET, T_CH = 7.0, -5.0


def binding_freq():
    rows, _ = D2.table('test', 1000.0)
    rows = [r for r in rows if r['policy'] != C.FORCED_POLICY]
    out = {}
    for s in (1.0, 0.5, 0.35):
        for d in ('dis', 'chg'):
            rr = [r for r in rows if r['direction'] == d]
            dT = np.array([(T_RET - r['T_hx']) if d == 'dis' else (r['T_hx'] - T_CH) for r in rr])
            cap = s * UA_DIR[d] * np.maximum(0.0, dT)
            b = cap < P_MAX[d]
            soc = np.array([r['soc'] for r in rr])
            out[f's{s}|{d}'] = {'n': int(len(rr)), 'ty_le_chan': float(b.mean()),
                                'SoC_khi_chan_p10_p90': [float(np.quantile(soc[b], 0.1)), float(np.quantile(soc[b], 0.9))] if b.any() else None}
            print(f"s={s:<4} {d}: tran chan {b.mean():.3f} (n={len(rr)})", flush=True)
    return out


def k1_proxy(alpha=0.05):
    truth_dev, _ = A.truth('dev')
    maps = A.fit_maps(truth_dev)
    truth_test, _ = A.truth('test')
    out = {}
    for est, nodes in (('E1', tuple(C.DEFAULT)), ('E2', tuple(C.DEFAULT))):
        for d in ('dis', 'chg'):
            dv = F.errors('dev', nodes, est, truth_dev, maps, d)
            ts = F.errors('test', nodes, est, truth_test, maps, d)
            sac_dv, sac_ts = np.isin(dv['policy'], F.SAC), np.isin(ts['policy'], F.SAC)
            q0 = float(np.quantile(dv['e_hat'][~sac_dv], 1 - alpha))
            row = {'n_dev_SAC': int(sac_dv.sum()), 'n_test_SAC': int(sac_ts.sum()), 'q_K0': q0,
                   'vuot_q_SAC_K0': float(np.mean(ts['e_hat'][sac_ts] > q0)),
                   'vuot_eps_SAC_K0': float(np.mean(ts['e_hat'][sac_ts] - q0 > ts['eps']))}
            if sac_dv.sum() >= 20:
                q1 = float(np.quantile(dv['e_hat'][sac_dv], 1 - alpha))
                row.update({'q_K1': q1, 'vuot_q_SAC_K1': float(np.mean(ts['e_hat'][sac_ts] > q1)),
                            'vuot_eps_SAC_K1': float(np.mean(ts['e_hat'][sac_ts] - q1 > ts['eps'])),
                            'chan_thua_SAC_K1_kW': float(np.mean(np.maximum(0.0, q1 - ts['e_hat'][sac_ts]))),
                            'chan_thua_SAC_UA_kW': float(np.mean(np.maximum(0.0, -ts['e_lc'][sac_ts])))})
            out[f'{est}|{d}'] = row
            print(f"{est} {d}: " + ', '.join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
    return out


def main():
    res = {'mo_ta': __doc__.strip().splitlines()[0], 'tan_suat_tran_chan': binding_freq(), 'K1_ban_re': k1_proxy()}
    json.dump(res, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('->', OUT)


if __name__ == '__main__':
    main()
