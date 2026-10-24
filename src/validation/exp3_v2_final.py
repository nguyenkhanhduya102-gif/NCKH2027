"""PHAN TICH CUOI EXP3 v2 — H2b, theo `exp3_v2_protocol.py`."""
import argparse
import glob
import json
import os
import subprocess

import numpy as np

from src.evaluate import RESULTS_DIR
from src.stats import improvement_pct
from src.validation import exp2_v2_protocol as P2
from src.validation import exp3_v2_protocol as P

CODE = {'pcrl_full': '11', 'reward_only': '10', 'rl_thuan': '00'}
OUT = os.path.join(RESULTS_DIR, 'v2', 'exp3_data_efficiency', 'exp3_v2_final.json')


def stop(msg):
    raise SystemExit(f'\n[TOAN VEN] {msg}\nDUNG truoc khi phan tich (giao thuc Exp3 v2).')


def load(p):
    with open(p, encoding='utf-8') as f:
        return json.load(f)


def u_mean(per_day):
    return float(np.mean([d['unmet_kWh'] for d in per_day]))


def day_mean(per_day, k):
    return float(np.mean([d[k] for d in per_day]))


def src_identical(gits):
    gits = sorted(g for g in gits if g)
    diff = []
    for g in gits[1:]:
        diff += subprocess.check_output(['git', 'diff', '--name-only', gits[0], g, '--', 'src'],
                                        cwd=os.path.dirname(RESULTS_DIR), text=True).split()
    return not diff, sorted(set(diff))


def collect():
    """Tra ve data[(version, branch, budget, seed)] = {'saving', 'per_day'} sau khi kiem TUNG NGUON."""
    data, prov = {}, {}

    recs = []
    for b in P.BRANCHES_TRAIN:
        for g in P.BUDGETS_TRAIN:
            for s in P.SEEDS:
                p = os.path.join(P.EXP3_V2_REC, f'{b}_b{g}_s{s}.json')
                if not os.path.exists(p):
                    stop(f'Exp3 v2 thieu {os.path.basename(p)}')
                recs.append(load(p))
    fps = [r['fingerprint'] for r in recs]
    ok_src, diff = src_identical({f['git'] for f in fps})
    checks = {'du_80': len(recs) == 80, 'complete': all(r.get('complete') for r in recs),
              'src_sach': all(f['src_dirty'] is False for f in fps),
              'pcrl_version_v2': all(f.get('pcrl_version') == 'v2' for f in fps),
              'giao_thuc_hien_hanh': all(f.get('protocol_v2') == P.protocol_fingerprint() for f in fps),
              'git_cung_ma_nguon': ok_src}
    if not all(checks.values()):
        stop(f'Exp3 v2: {[k for k, v in checks.items() if not v]} | src khac {diff}')
    for r in recs:
        P2.require_day_metrics(r['per_day'], where=f"Exp3 v2 {r['branch']} b{r['budget']} s{r['seed']}")
        data[('v2', r['branch'], r['budget'], r['seed'])] = {'saving': r['saving_pct'], 'per_day': r['per_day']}
    prov['exp3_v2'] = {**checks, 'git': sorted({f['git'] for f in fps})}

    fin = os.path.join(os.path.dirname(P.EXP2_V2_REC), 'exp2_v2_final.json')
    if not os.path.exists(fin) or load(fin).get('D1', {}).get('pass') is not True:
        stop('Exp2 v2 chua qua exp2_v2_final / cong D1.')
    for b in P.BRANCHES_TRAIN:
        cell = P.EXP2_CELL[b]
        for s in P.SEEDS:
            r = load(os.path.join(P.EXP2_V2_REC, f'{CODE[cell]}_{cell}_seed{s}.json'))
            if r['fingerprint'].get('pcrl_version') != 'v2':
                stop(f'Exp2 v2 {cell} s{s} khong phai v2')
            data[('v2', b, P.BUDGET_REUSE, s)] = {'saving': r['saving_pct'], 'per_day': r['per_day']}
    prov['exp2_v2_200k'] = {'exp2_v2_final_D1': True}

    for b in P.BRANCHES_TRAIN:
        for g in P.BUDGETS_TRAIN:
            for s in P.SEEDS:
                p = os.path.join(P.EXP3_V1_REPRO, f'{b}_b{g}_s{s}.json')
                if not os.path.exists(p):
                    stop(f'tai lap v1 thieu {os.path.basename(p)} — chay exp3_v2_v1ref truoc')
                r = load(p)
                if r['reproduce_rel_err'] > P.REPRO_TOL or r['fingerprint'].get('protocol_v2') != P.protocol_fingerprint():
                    stop(f'tai lap v1 {os.path.basename(p)} khong dat / khac dau tay')
                sav = improvement_pct(day_mean(r['per_day'], 'total_cost_adj'), r['baseline_cost'])
                if abs(sav - r['saving_pct_v1_record']) > 1e-9 * max(1.0, abs(sav)):
                    stop(f'tiet kiem tai lap lech ban ghi v1 o {os.path.basename(p)}')
                data[('v1', b, g, s)] = {'saving': sav, 'per_day': r['per_day']}
    prov['exp3_v1_repro'] = {'n': 80, 'tol': P.REPRO_TOL}

    for b in P.BRANCHES_TRAIN:
        cell = P.EXP2_CELL[b]
        for s in P.SEEDS:
            ref = load(os.path.join(P.EXP2_V1_REPRO, f'{CODE[cell]}_{cell}_seed{s}.json'))
            if ref['reproduce_rel_err'] > P.REPRO_TOL:
                stop(f'Exp2 v1 {cell} s{s} chua tai lap')
            r = load(os.path.join(P.EXP2_V1_REC, f'{CODE[cell]}_{cell}_seed{s}.json'))
            data[('v1', b, P.BUDGET_REUSE, s)] = {'saving': r['saving_pct'], 'per_day': ref['per_day']}
    prov['exp2_v1_200k'] = {'nguon_tai_lap': 'exp2_v2_v1ref'}

    rc = {}
    for b, g, s in P.REUSE_CHECKS:
        p = os.path.join(P.EXP3_V2_CHECKS, f'{b}_b{g}_s{s}.json')
        if not os.path.exists(p):
            stop(f'thieu phep kiem dung lai {os.path.basename(p)} — chay --reuse-check')
        mine = [d['total_cost_adj'] for d in load(p)['per_day']]
        cell = P.EXP2_CELL[b]
        theirs = load(os.path.join(P.EXP2_V2_REC, f'{CODE[cell]}_{cell}_seed{s}.json'))['per_day_cost']
        rc[f'{b}_200k_s{s}'] = mine == theirs
    b, g, s = P.PURE_RL_CHECK
    p = os.path.join(P.EXP3_V2_CHECKS, f'{b}_b{g}_s{s}.json')
    if not os.path.exists(p):
        stop('thieu phep kiem pure_rl — chay --reuse-check')
    mine = [d['total_cost_adj'] for d in load(p)['per_day']]
    theirs = [d['total_cost_adj'] for d in load(os.path.join(P.EXP3_V1_REC, f'{b}_b{g}_s{s}.json'))['per_day']]
    rc['pure_rl_12500_s0'] = mine == theirs
    if not all(rc.values()):
        stop(f'phep kiem dung lai truot: {rc}. Theo giao thuc: KHONG dung lai, huan luyen du 200k.')
    prov['reuse_checks'] = rc

    for g in P.BUDGETS_ALL:
        for s in P.SEEDS:
            r = load(os.path.join(P.EXP3_V1_REC, f'pure_rl_b{g}_s{s}.json'))
            data[('ref', 'pure_rl', g, s)] = {'saving': r['saving_pct'], 'per_day': r['per_day']}
    return data, prov


def by_seed(data, ver, branch, f):
    """{budget: [f(cell) theo seed]}."""
    return {g: [f(data[(ver, branch, g, s)]) for s in P.SEEDS] for g in P.BUDGETS_ALL}


def aulc_seeds(data, ver, branch, f):
    return np.array([P.aulc(list(P.BUDGETS_ALL), [f(data[(ver, branch, g, s)]) for g in P.BUDGETS_ALL])
                     for s in P.SEEDS])


def summ(v):
    v = np.asarray(v, dtype=float)
    lo, hi = P2.bootstrap_ci(v)
    return {'mean': float(v.mean()), 'median': float(np.median(v)), 'ci95': [lo, hi]}


def main():
    argparse.ArgumentParser(description='Phan tich cuoi Exp3 v2 (H2b)').parse_args()
    data, prov = collect()
    sav = lambda c: c['saving']
    unm = lambda c: u_mean(c['per_day'])
    res = {'giao_thuc': P.protocol_fingerprint(), 'nguon_goc': prov}

    svc, worse = {}, {}
    for b in P.BRANCHES_TRAIN:
        u2, u1 = by_seed(data, 'v2', b, unm), by_seed(data, 'v1', b, unm)
        svc[b] = {}
        for g in P.BUDGETS_ALL:
            du = np.array(u2[g]) - np.array(u1[g])
            s_ = summ(du)
            svc[b][g] = {'v2_dat': int(sum(x <= P.SERVICE_TOL for x in u2[g])),
                         'v1_dat': int(sum(x <= P.SERVICE_TOL for x in u1[g])),
                         'u_v2_mean': float(np.mean(u2[g])), 'u_v1_mean': float(np.mean(u1[g])),
                         'du_v2_minus_v1': s_}
            worse[(b, g)] = s_['ci95'][0] > 1e-9
        a = aulc_seeds(data, 'v2', b, unm) - aulc_seeds(data, 'v1', b, unm)
        svc[b]['aulc_unmet_v2_minus_v1'] = summ(a)
    res['1_dich_vu'] = svc

    res['2_kha_thi'] = {b: {g: {k: {'v2': float(np.mean([day_mean(data[('v2', b, g, s)]['per_day'], k) for s in P.SEEDS])),
                                    'v1': float(np.mean([day_mean(data[('v1', b, g, s)]['per_day'], k) for s in P.SEEDS]))}
                                for k in ('tes_violations', 'soc_oob_integral')}
                            for g in P.BUDGETS_ALL} for b in P.BRANCHES_TRAIN}

    pf = {}
    for ver in ('v2', 'v1'):
        d = by_seed(data, ver, 'pcrl', lambda c: day_mean(c['per_day'], 'proj_frac'))
        pf[ver] = {'theo_ngan_sach': {g: float(np.mean(v)) for g, v in d.items()},
                   'hieu_200k_tru_12500': summ(np.array(d[P.BUDGET_REUSE]) - np.array(d[P.BUDGETS_TRAIN[0]]))}
    res['3_proj_frac_mo_ta'] = pf

    G = {'G_pcrl': aulc_seeds(data, 'v2', 'pcrl', sav) - aulc_seeds(data, 'v1', 'pcrl', sav),
         'G_reward': aulc_seeds(data, 'v2', 'reward_only', sav) - aulc_seeds(data, 'v1', 'reward_only', sav)}
    fam = {k: P2.paired_test(G[k], P.ALTERNATIVE) for k in P.FAMILY}
    adj, rej = P2.holm([fam[k]['p_raw'] for k in P.FAMILY])
    for k, a_, r_ in zip(P.FAMILY, adj, rej):
        fam[k].update({'p_holm': a_, 'bac_bo': r_})
    res['4_ho_H2b'] = fam

    A = {(v, b): aulc_seeds(data, v, b, sav) for v in ('v2', 'v1') for b in P.BRANCHES_TRAIN}
    ref = np.array([P.aulc(list(P.BUDGETS_ALL), [data[('ref', 'pure_rl', g, s)]['saving'] for g in P.BUDGETS_ALL])
                    for s in P.SEEDS])
    res['5_mo_ta'] = {
        'D_projection': {v: summ(A[(v, 'pcrl')] - A[(v, 'reward_only')]) for v in ('v2', 'v1')},
        'vs_pure_rl': {v: summ(A[(v, 'pcrl')] - ref) for v in ('v2', 'v1')},
        'G_pcrl_tru_G_reward': {**summ(G['G_pcrl'] - G['G_reward']),
                                'luu_y': 'chi goi y dong gop co che (b); lan tuong tac (a) x phep chieu'}}

    def svc_ok(b):
        return not any(worse[(b, g)] for g in P.BUDGETS_ALL)
    gp, gr = fam['G_pcrl'], fam['G_reward']
    if gr['bac_bo'] and gr['mean'] > 0 and svc_ok('reward_only'):
        doc = 'ung ho co che (a): phan thuong khong dung trong replay lam cham viec hoc kinh te'
    elif gp['bac_bo'] and gp['mean'] > 0 and svc_ok('pcrl'):
        doc = 'toan bo ban sua co tac dung o nhanh pcrl; CHUA tach duoc nguyen nhan'
    elif any(f['bac_bo'] and f['mean'] < 0 for f in fam.values()):
        doc = 'v2 KEM hon v1 ve toc do hoc kinh te o it nhat mot nhanh — bao cao dung nhu vay'
    elif any(f['bac_bo'] for f in fam.values()):
        doc = 'co khac biet nhung dich vu v2 kem hon v1 o mot ngan sach -> KHONG viet "v2 hoc nhanh hon"'
    else:
        doc = 'chua co bang chung loi tich hop giai thich ket qua am cua Exp3 v1'
    res['6_cach_doc'] = {'ket_luan': doc, 'dich_vu_khong_kem': {b: svc_ok(b) for b in P.BRANCHES_TRAIN},
                         'pham_vi': 'khong ap dung cho nhanh LSTM (surrogate)'}

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=2, default=float, ensure_ascii=False)

    print('=' * 96)
    print('EXP3 v2 — H2b (toc do hoc kinh te), hai phia, Holm')
    print('=' * 96)
    for k, f in fam.items():
        print(f"  {k}: tb {f['mean']:+.3f} CI95 [{f['ci95'][0]:+.3f}; {f['ci95'][1]:+.3f}] "
              f"p_holm {f['p_holm']:.4f}")
    for b in P.BRANCHES_TRAIN:
        print(f"  dich vu {b}: " + ' | '.join(f"{g}: v2 {svc[b][g]['v2_dat']}/10 v1 {svc[b][g]['v1_dat']}/10"
                                          for g in P.BUDGETS_ALL))
    print(f"  => {doc}")
    print(f'Da luu -> {OUT}')


if __name__ == '__main__':
    main()
