
import json
import math
import os
import tempfile

import numpy as np

from . import analyze as A

FAIL = []


def check(name, ok, info=''):
    print(f"  [{'OK ' if ok else 'LOI'}] {name} {info}")
    if not ok:
        FAIL.append(name)


def main():
    print('S1 tong hop')
    rng = np.random.default_rng(0)
    base = {'v2_projection_only': 4.3, 'O0_cb_Gthat': 3.0, 'O0B0': 2.0, 'O1a_oracle': 0.74, 'O1b_twin_Gthat': 0.8,
            'O1b_cb_Gthat': 1.6, 'O1B0': 1.5, 'O2B0': 0.56}
    ser = {c: {m: v + 0.05 * rng.standard_normal(20) for m in A.METRICS} for c, v in base.items()}
    r = A.analyse(ser)
    for ch in ('O1', 'O0'):
        s = sum(v['v_raw'][0] for v in r['buoc'][ch].values())
        check(f'S1 {ch}: tong cac buoc = tong a->d', abs(s - r['ty_phan'][ch]['tong']['v_raw']) < 1e-12)
        tp = sum(v for k, v in r['ty_phan'][ch]['v_raw'].items())
        check(f'S1 {ch}: ty phan cong lai = 1', abs(tp - 1.0) < 1e-12, f'{tp:.6f}')
    g = r['G']['moc_O0B0']['O1B0']['v_raw']['G']
    m = {c: ser[c]['v_raw'].mean() for c in ser}
    check('S1 G dung cong thuc', abs(g - (m['O0B0'] - m['O1B0']) / (m['O0B0'] - m['O2B0'])) < 1e-12, f'{g:.4f}')

    print('S2 tai lap G da cong bo tu ban ghi that')
    from src.validation.v3_main_final import _series
    from src.experiments import v3_main as M, v3_oracle as S1, v3_o1_oracle as S2
    seeds = list(range(20))
    real = {'v2_projection_only': _series([S1.rec_path('ref_projection_only_v2', k) for k in seeds], S1.protocol_fp()),
            'O2B0': _series([S1.rec_path('O2B0', k) for k in seeds], S1.protocol_fp()),
            'O1a_oracle': _series([S2.rec_path('main', 'O1a', k) for k in seeds], S2.protocol_fp()),
            'O0B0': _series([M.rec_path('exp2', f'O0B0_seed{k}') for k in seeds], M.protocol_fp()),
            'O1B0': _series([M.rec_path('exp2', f'O1B0_seed{k}') for k in seeds], M.protocol_fp())}
    rr = A.analyse(real)
    pub_o1 = json.load(open(os.path.join(A.ROOT, 'results/v3/o1_oracle/v3_o1_final.json'), encoding='utf-8'))['gap_ratio']['v_raw']['G']
    pub_e2 = json.load(open(os.path.join(A.ROOT, 'results/v3/exp2/v3_exp2_final.json'), encoding='utf-8'))['gap_ratio']['v_raw']['G']
    g1 = rr['G']['moc_projection_only_v2']['O1a_oracle']['v_raw']
    g2 = rr['G']['moc_O0B0']['O1B0']['v_raw']
    check('S2 G(O1a, moc v2) = so cong bo', abs(g1['G'] - pub_o1) < 1e-12, f"{g1['G']:.4f} vs {pub_o1:.4f}")
    check('S2 G(O1B0, moc O0B0) = so cong bo', abs(g2['G'] - pub_e2) < 1e-12, f"{g2['G']:.4f} vs {pub_e2:.4f}")
    for ref in ('moc_projection_only_v2', 'moc_O0B0'):
        for c in ('O1a_oracle', 'O1B0'):
            x = rr['G'][ref][c]['v_raw']
            print(f"     {ref:24s} {c:12s} G[v_raw] = {x['G']:.2f}  CI95 [{x['ci95'][0]:.2f}; {x['ci95'][1]:.2f}]  bao={x['bao']}")
    for c in ('O1a_oracle', 'O1B0'):
        x = rr['G']['moc_projection_only_v2'][c]['unmet_kWh']
        print(f"     moc_projection_only_v2   {c:12s} G[u]     = {x['G']:.2f}  CI95 [{x['ci95'][0]:.2f}; {x['ci95'][1]:.2f}]  bao={x['bao']}")

    print('S3 chan doan')
    rows = [{'dis_max_lan_can': 0.1, 'dis_max_that': 0.5, 'soc_hat': 0.06, 'unmet_kW': 30.0},
            {'dis_max_lan_can': 0.5, 'dis_max_that': 0.5, 'soc_hat': 0.40, 'unmet_kW': 10.0}]
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, 'x.jsonl')
        with open(p, 'w', encoding='utf-8') as fp:
            fp.write('\n'.join(json.dumps(r) for r in rows))
        sm = A.diag_summary([p])
    check('S3 ty le lan can chat hon that = 0,5', abs(sm['ty_le_lan_can_chat_hon_that'] - 0.5) < 1e-12)
    check('S3 ty le ca hai = 0,5', abs(sm['ty_le_ca_hai'] - 0.5) < 1e-12)
    check('S3 unmet khi lan can chat hon = 1 kWh', abs(sm['unmet_khi_lan_can_chat_hon_kWh'] - 1.0) < 1e-12)

    print(f"\n{'TAT CA DAT' if not FAIL else 'LOI: ' + ', '.join(FAIL)}")
    raise SystemExit(1 if FAIL else 0)


if __name__ == '__main__':
    main()
