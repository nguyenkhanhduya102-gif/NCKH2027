"""Phan tich chinh thuc buoc 2 — VIET TRUOC KHI CO DU LIEU."""
import json
import os

import numpy as np

from src.experiments import v3_oracle as S1
from src.experiments.v3_o1_oracle import OUT, PROTOCOL, SELECTION, protocol_fp, rec_path
from src.validation import exp2_v2_protocol as P2
from src.validation.v3_oracle_final import holm

N_BOOT, BOOT_SEED = 10000, 20261011


def load(p, check):
    if not os.path.exists(p):
        raise SystemExit(f'TU CHOI: thieu {p}')
    r = json.load(open(p, encoding='utf-8'))
    check(r, p)
    if r.get('src_dirty'):
        raise SystemExit(f'TU CHOI: src_dirty o {p}')
    if [d['day'] for d in r['per_day']] != PROTOCOL['main_days']:
        raise SystemExit(f'TU CHOI: ngay khac giao thuc o {p}')
    return r


def fp2(r, p):
    if r['protocol_fp'] != protocol_fp():
        raise SystemExit(f'TU CHOI: dau tay buoc 2 khac o {p}')


def fp1(r, p):
    if r['protocol_fp'] != S1.protocol_fp():
        raise SystemExit(f'TU CHOI: dau tay buoc 1 khac o {p}')


def gap_ratio(o0, o1, o2):
    num, den = o0.mean() - o1.mean(), o0.mean() - o2.mean()
    rng = np.random.default_rng(BOOT_SEED)
    n = len(o0)
    bs = []
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        d = o0[i].mean() - o2[i].mean()
        if abs(d) > 1e-12:
            bs.append((o0[i].mean() - o1[i].mean()) / d)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(num / den), [float(lo), float(hi)]


def analyse(v1, v0, v2):
    """V1, v0, v2: dict metric -> mang theo seed (O1 da chon, O0 = projection_only v2, O2B0)."""
    fam = {}
    for name, m in (('delta_u', 'unmet_kWh'), ('delta_v_raw', 'v_raw')):
        fam[name] = P2.paired_test(v1[m] - v0[m], 'two-sided')
    adj = holm([fam['delta_u']['p_raw'], fam['delta_v_raw']['p_raw']])
    fam['delta_u']['p_holm'], fam['delta_v_raw']['p_holm'] = adj
    noninf = bool(fam['delta_u']['ci95'][1] <= PROTOCOL['noninferiority_u_kwh'])
    gap = {}
    for m in ('v_raw', 'unmet_kWh'):
        lo, hi = P2.paired_test(v2[m] - v0[m], 'two-sided')['ci95']
        if hi < 0:
            g, ci = gap_ratio(v0[m], v1[m], v2[m])
            gap[m] = {'G': g, 'ci95': ci, 'bao': True}
        else:
            gap[m] = {'bao': False, 'ly_do': 'CI95 cua O2 - O0 khong loai 0 theo huong giam -> khong on dinh, khong bao'}
    st = bool(fam['delta_v_raw']['p_holm'] < 0.05 and fam['delta_v_raw']['mean'] < 0 and noninf)
    st_u = bool(fam['delta_u']['p_holm'] < 0.05 and fam['delta_u']['mean'] < 0)
    return fam, noninf, gap, st, st_u


def main():
    sel = json.load(open(SELECTION, encoding='utf-8'))
    if sel['protocol_fp'] != protocol_fp():
        raise SystemExit('TU CHOI: selection_o1.json khac dau tay giao thuc')
    cell = sel['chosen']
    if cell is None:
        raise SystemExit('Khong co ung vien duoc chon -> khong co phan tich chinh thuc buoc 2')
    seeds = PROTOCOL['main_seeds']
    metrics = ('unmet_kWh', 'v_raw', 'proj_frac', 'total_cost_adj')

    def series(paths, check):
        rs = [load(p, check) for p in paths]
        return {m: np.array([np.mean([d[m] for d in r['per_day']]) for r in rs]) for m in metrics}

    v1 = series([rec_path('main', cell, s) for s in seeds], fp2)
    v0 = series([S1.rec_path('ref_projection_only_v2', s) for s in seeds], fp1)
    v2 = series([S1.rec_path('O2B0', s) for s in seeds], fp1)
    fam, noninf, gap, st, st_u = analyse(v1, v0, v2)
    concl = (f'dac trung vat ly do duoc ({cell}, ban khong nhieu) giup policy chu dong'
             + (' va cai thien dich vu' if st_u else '') if st
             else f'chua co bang chung {cell} giup policy chu dong (ban khong nhieu)')
    out = {'protocol_fp': protocol_fp(), 'chosen': cell, 'family': fam, 'noninferiority_u': noninf, 'gap_ratio': gap,
           'levels_mean': {k: {m: float(v[m].mean()) for m in metrics} for k, v in (('O1', v1), ('O0', v0), ('O2', v2))},
           'statement': st, 'statement_u': st_u, 'conclusion': concl}
    p = os.path.join(OUT, 'v3_o1_final.json')
    json.dump(out, open(p, 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=float)
    for n, f in fam.items():
        print(f"  {n}: tb {f['mean']:+.3f} CI95 [{f['ci95'][0]:+.3f}; {f['ci95'][1]:+.3f}] p_holm {f['p_holm']:.4f}")
    for m, g in gap.items():
        print(f"  G[{m}]:", f"{g['G']:.2f} CI95 [{g['ci95'][0]:.2f}; {g['ci95'][1]:.2f}]" if g['bao'] else g['ly_do'])
    print('  khong kem dich vu:', noninf, ' =>', concl)


if __name__ == '__main__':
    main()
