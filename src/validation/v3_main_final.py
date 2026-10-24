"""Phan tich CHINH THUC Exp2 / Exp3 / Exp4 v3 (thiet ke thu gon) — VIET VA KIEM TREN DU LIEU TONG HOP TRUOC KHI CO DU LIEU."""
import json
import os
import sys

import numpy as np

from src.experiments import v3_main as M
from src.experiments import v3_oracle as S1
from src.validation import exp2_v2_protocol as P2
from src.validation.exp3_protocol import aulc
from src.validation.v3_oracle_final import holm

MET = ('unmet_kWh', 'p_phys_excess_kWh_tol', 'soc_oob_integral', 'v_raw', 'proj_frac', 'total_cost_adj')
FAMILY2 = ('unmet_kWh', 'p_phys_excess_kWh_tol', 'soc_oob_integral', 'v_raw')
NONINF = 0.25
SVC_TOL, FEAS_TOL, MCID = 0.5, 0.5, 0.5


def _load(path, fp=None):
    if not os.path.exists(path):
        raise SystemExit(f'TU CHOI: thieu {path}')
    r = json.load(open(path, encoding='utf-8'))
    if fp is not None and r.get('protocol_fp') != fp:
        raise SystemExit(f'TU CHOI: dau tay giao thuc khac o {path}')
    if r.get('src_dirty'):
        raise SystemExit(f'TU CHOI: src_dirty o {path}')
    if [d['day'] for d in r['per_day']] != M.PROTOCOL['days']:
        raise SystemExit(f'TU CHOI: ngay khac giao thuc o {path}')
    return r


def _mean(r, k):
    return float(np.mean([d[k] for d in r['per_day']]))


def _series(paths, fp, metrics=MET):
    rs = [_load(p, fp) for p in paths]
    return {m: np.array([_mean(r, m) for r in rs]) for m in metrics if m in rs[0]['per_day'][0]}


def family(v1, v0, metrics):
    fam = {m: P2.paired_test(v1[m] - v0[m], 'two-sided') for m in metrics}
    for m, p in zip(metrics, holm([fam[m]['p_raw'] for m in metrics])):
        fam[m]['p_holm'] = p
    return fam


def gap(v0, v1, v2, m):
    v0, v1, v2 = v0[m], v1[m], v2[m]
    lo, hi = P2.paired_test(v2 - v0, 'two-sided')['ci95']
    if hi >= 0:
        return {'bao': False, 'ly_do': 'CI95 cua O2 - O0 khong loai 0 theo huong giam'}
    rng = np.random.default_rng(20261013)
    n = len(v0)
    bs = []
    for _ in range(10000):
        i = rng.integers(0, n, n)
        den = v0[i].mean() - v2[i].mean()
        if abs(den) > 1e-12:
            bs.append((v0[i].mean() - v1[i].mean()) / den)
    return {'bao': True, 'G': float((v0.mean() - v1.mean()) / (v0.mean() - v2.mean())),
            'ci95': [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}


def analyse_exp2(v1, v0, v2):
    fam = family(v1, v0, FAMILY2)
    noninf = bool(fam['unmet_kWh']['ci95'][1] <= NONINF)
    st = bool(fam['v_raw']['p_holm'] < 0.05 and fam['v_raw']['mean'] < 0 and noninf)
    return fam, noninf, st, {m: gap(v0, v1, v2, m) for m in ('v_raw', 'unmet_kWh')}


def exp2():
    sel, _h = M.selection()
    S = M.PROTOCOL['exp2_seeds']
    fp = M.protocol_fp()
    v1 = _series([M.rec_path('exp2', f'O1B0_seed{s}') for s in S], fp)
    v0 = _series([M.rec_path('exp2', f'O0B0_seed{s}') for s in S], fp)
    v2 = _series([S1.rec_path('O2B0', s) for s in S], S1.protocol_fp())
    ref = _series([S1.rec_path('ref_projection_only_v2', s) for s in S], S1.protocol_fp())
    from src.experiments import v3_o1_oracle as S2
    o1o = _series([S2.rec_path('main', 'O1a', s) for s in S], S2.protocol_fp())
    fam, noninf, st, gp = analyse_exp2(v1, v0, v2)
    desc = {'proj_frac': P2.paired_test(v1['proj_frac'] - v0['proj_frac'], 'two-sided'),
            'chi_phi': P2.paired_test(v1['total_cost_adj'] - v0['total_cost_adj'], 'two-sided'),
            'gia_tang_cam_bien_O0B0_tru_v2': {m: P2.paired_test(v0[m] - ref[m], 'two-sided') for m in ('unmet_kWh', 'v_raw', 'total_cost_adj')},
            'O1_cam_bien_tru_O1a_oracle': {m: P2.paired_test(v1[m] - o1o[m], 'two-sided') for m in ('unmet_kWh', 'v_raw', 'total_cost_adj')}}
    for d in [desc['proj_frac'], desc['chi_phi']] + list(desc['gia_tang_cam_bien_O0B0_tru_v2'].values()) + \
            list(desc['O1_cam_bien_tru_O1a_oracle'].values()):
        d.pop('p_raw', None)
    concl = (f'dac trung vat ly do qua cam bien ({sel["O1"]}) giup policy chu dong' if st else
             'chua du bang chung ve khac biet (E_O v_raw)')
    out = {'O1': sel['O1'], 'family_E_O': fam, 'noninferiority_u': noninf, 'statement': st, 'gap_ratio': gp,
           'descriptive': desc, 'levels': {k: {m: float(v[m].mean()) for m in v} for k, v in
                                           (('O0B0', v0), ('O1B0', v1), ('O2B0_oracle', v2), ('v2_projection_only', ref),
                                            ('O1a_oracle', o1o))},
           'conclusion': concl}
    _write('exp2', 'v3_exp2_final.json', out)
    for m, f in fam.items():
        print(f"  E_O[{m}]: tb {f['mean']:+.4g} CI95 [{f['ci95'][0]:+.4g}; {f['ci95'][1]:+.4g}] p_holm {f['p_holm']:.4f}")
    print('  khong kem dich vu:', noninf, '| G:', {m: (round(g['G'], 3) if g['bao'] else None) for m, g in gp.items()})
    print('  =>', concl)


def first_ok(budgets, svc, feas):
    for b, s, f in zip(budgets, svc, feas):
        if s <= SVC_TOL and f <= FEAS_TOL:
            return b
    return None


def analyse_exp3(budgets, data):
    """Data[cell][metric] = mang (seed x ngan sach)."""
    A = {c: {m: np.array([aulc(budgets, row) for row in data[c][m]]) for m in ('unmet_kWh', 'v_raw')} for c in ('O0B0', 'O1B0')}
    fam = {k: P2.paired_test(A['O1B0'][m] - A['O0B0'][m], 'two-sided') for k, m in (('A_u', 'unmet_kWh'), ('A_vraw', 'v_raw'))}
    for k, p in zip(('A_u', 'A_vraw'), holm([fam['A_u']['p_raw'], fam['A_vraw']['p_raw']])):
        fam[k]['p_holm'] = p
    reach = {c: first_ok(budgets, data[c]['unmet_kWh'].mean(0), data[c]['p_phys_excess_kWh_tol'].mean(0)) for c in ('O0B0', 'O1B0')}
    earlier = (reach['O1B0'] is not None) and (reach['O0B0'] is None or reach['O1B0'] <= reach['O0B0'])
    noninf = bool(fam['A_u']['ci95'][1] <= NONINF)
    improve = any(fam[k]['p_holm'] < 0.05 and fam[k]['mean'] < 0 for k in fam)
    return fam, reach, bool(earlier), noninf, bool(improve and earlier and noninf)


def exp3():
    fp = M.protocol_fp()
    budgets = M.PROTOCOL['exp3_budgets'] + [M.PROTOCOL['timesteps']]
    S = M.PROTOCOL['exp3_seeds']
    for c in ('O0B0', 'O1B0'):
        r = _load(M.rec_path('exp3', f'{c}_reuse200k_seed0'), fp)
        if not r.get('trung_exp2'):
            raise SystemExit('TU CHOI: phep kiem dung lai khong dat')
    data = {}
    for c in ('O0B0', 'O1B0'):
        data[c] = {}
        for m in MET:
            rows = []
            for s in S:
                row = [_mean(_load(M.rec_path('exp3', f'{c}_b{b}_seed{s}'), fp), m) for b in M.PROTOCOL['exp3_budgets']]
                row.append(_mean(_load(M.rec_path('exp2', f'{c}_seed{s}'), fp), m))
                rows.append(row)
            data[c][m] = np.array(rows)
    fam, reach, earlier, noninf, st = analyse_exp3(budgets, data)
    curves = {c: {m: data[c][m].mean(0).tolist() for m in MET} for c in data}
    out = {'budgets': budgets, 'family': fam, 'dat_som_nhat': reach, 'O1_som_hon_hoac_bang': earlier, 'noninferiority_A_u': noninf,
           'statement_hoc_nhanh_hon': st, 'duong_cong_trung_binh': curves,
           'conclusion': 'O1 hoc hanh vi kha thi/dat dich vu nhanh hon' if st else
           'chua du bang chung thong tin pha do duoc lam tang toc do hoc hanh vi kha thi/dat dich vu'}
    _write('exp3', 'v3_exp3_final.json', out)
    for k, f in fam.items():
        print(f"  {k}: tb {f['mean']:+.4g} CI95 [{f['ci95'][0]:+.4g}; {f['ci95'][1]:+.4g}] p_holm {f['p_holm']:.4f}")
    print('  dat som nhat:', reach, '| =>', out['conclusion'])


def exp4():
    fp = M.protocol_fp()
    S = M.PROTOCOL['exp2_seeds']
    t1 = True
    for c in ('O0B0', 'O1B0'):
        for s in S:
            a = _load(M.rec_path('exp4', f'nominal__{c}_seed{s}'), fp)
            b = _load(M.rec_path('exp2', f'{c}_seed{s}'), fp)
            if any(abs(x['total_cost_adj'] - y['total_cost_adj']) > 1e-9 for x, y in zip(a['per_day'], b['per_day'])):
                t1 = False
    if not t1:
        raise SystemExit('TU CHOI: T1 — danh dinh khong tai lap Exp2 v3')
    nom = {c: _series([M.rec_path('exp4', f'nominal__{c}_seed{s}') for s in S], fp) for c in ('O0B0', 'O1B0')}
    res = {'T1': True, 'chi_mo_ta': 'H3b dung o cong 3b -> khong co ho xac nhan (GIAO_THUC_EXP4_V3 muc 5)', 'dieu_kien': {}}
    for cond in M.PROTOCOL['exp4_conditions']:
        if cond == 'nominal':
            continue
        cur = {c: _series([M.rec_path('exp4', f'{cond}__{c}_seed{s}') for s in S], fp) for c in ('O0B0', 'O1B0')}
        imp = {c: {'du': float((cur[c]['unmet_kWh'] - nom[c]['unmet_kWh']).mean()),
                   'dv': float((cur[c]['p_phys_excess_kWh_tol'] - nom[c]['p_phys_excess_kWh_tol']).mean())} for c in cur}
        passed = sum(1 for c in imp if imp[c]['du'] >= MCID or imp[c]['dv'] >= MCID) >= len(imp) / 2
        eo = {m: P2.paired_test(cur['O1B0'][m] - cur['O0B0'][m], 'two-sided') for m in FAMILY2}
        for d in eo.values():
            d.pop('p_raw', None)
        res['dieu_kien'][cond] = {'tac_dong': imp, 'qua_cong_tac_dong': bool(passed), 'E_O_mo_ta': eo,
                                  'muc': {c: {m: float(cur[c][m].mean()) for m in cur[c]} for c in cur}}
        print(f"  {cond}: tac dong {'qua' if passed else 'truot'} | E_O u {eo['unmet_kWh']['mean']:+.3f} "
              f"v_raw {eo['v_raw']['mean']:+.3f} p_tol {eo['p_phys_excess_kWh_tol']['mean']:+.3f}")
    _write('exp4', 'v3_exp4_final.json', res)


def _write(exp, fname, obj):
    p = os.path.join(M.OUT, exp, fname)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(obj, open(p, 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=float)


if __name__ == '__main__':
    {'exp2': exp2, 'exp3': exp3, 'exp4': exp4}[sys.argv[1]]()
