"""PHAN TICH CUOI EXP4 v2 — H2c, theo `exp4_v2_protocol.py`."""
import argparse
import glob
import json
import os
import subprocess

import numpy as np

from src.evaluate import RESULTS_DIR
from src.validation import exp2_v2_protocol as P2
from src.validation import exp4_v2_protocol as P

OUT = os.path.join(RESULTS_DIR, 'v2', 'exp4_robustness', 'exp4_v2_final.json')
CODE = {v: k for k, v in P.CELLS.items()}


def stop(msg):
    raise SystemExit(f'\n[TOAN VEN] {msg}\nDUNG truoc khi phan tich (giao thuc Exp4 v2).')


def load(p):
    with open(p, encoding='utf-8') as f:
        return json.load(f)


def u_rec(r):
    return float(r['agg']['unmet_kWh']['mean'])


def load_records(rec_dir, conds):
    rec = {}
    for f in glob.glob(os.path.join(rec_dir, '*.json')):
        r = load(f)
        if r.get('complete') and r['condition'] in conds:
            rec[(r['condition'], r['cell'], r['seed'])] = r
    return rec


def load_nominal(rec_dir):
    nom = {}
    for f in glob.glob(os.path.join(rec_dir, '*.json')):
        r = load(f)
        if r.get('complete'):
            nom[(r['cell'], r['seed'])] = r
    return nom


def collect():
    rec = load_records(P.EXP4_V2_REC, P.REQUIRED_CONDITIONS)
    need = [(c, b, s) for c in P.REQUIRED_CONDITIONS for b in P.NAMES for s in P.SEEDS]
    miss = [k for k in need if k not in rec]
    if miss:
        stop(f'Exp4 v2 thieu {len(miss)} ban ghi, vd {miss[:3]}')
    fps = [rec[k]['fingerprint'] for k in need]
    gits = sorted({f['git'] for f in fps})
    diff = []
    for g in gits[1:]:
        diff += subprocess.check_output(['git', 'diff', '--name-only', gits[0], g, '--', 'src'],
                                        cwd=os.path.dirname(RESULTS_DIR), text=True).split()
    checks = {'du_800': len(need) == 800,
              'pcrl_version_v2_tung_ban_ghi': all(f.get('pcrl_version') == 'v2' for f in fps),
              'src_sach': all(f['src_dirty'] is False for f in fps),
              'giao_thuc_hien_hanh': all(f.get('protocol_v2') == P.protocol_fingerprint() for f in fps),
              'git_cung_ma_nguon': not diff}
    if not all(checks.values()):
        stop(f'{[k for k, v in checks.items() if not v]} | src khac {sorted(set(diff))}')
    for k in need:
        P2.require_day_metrics(rec[k]['per_day'], where=f'Exp4 v2 {k}')
    if not os.path.exists(P.EXP2_V2_FINAL) or load(P.EXP2_V2_FINAL).get('D1', {}).get('pass') is not True:
        stop('Exp2 v2 chua qua exp2_v2_final / cong D1.')
    nom2 = load_nominal(P.EXP2_V2_REC)
    if not all((b, s) in nom2 for b in P.NAMES for s in P.SEEDS):
        stop('nguon nominal Exp2 v2 thieu ban ghi')

    t1_bad = []
    for b in P.NAMES:
        for s in P.SEEDS:
            a = rec[(P.NOMINAL_COND, b, s)]['per_day']
            n = nom2[(b, s)]['per_day']
            for da, dn in zip(a, n):
                if not (P.close(da['total_cost_adj'], dn['total_cost_adj']) and P.close(da['unmet_kWh'], dn['unmet_kWh'])):
                    t1_bad.append((b, s, da['day']))
                    break
    if t1_bad:
        stop(f'cong T1 truot o {t1_bad[:5]}')

    rec1 = load_records(P.EXP4_V1_REC, P.REQUIRED_CONDITIONS)
    t2_bad, n_pair = [], 0
    for c in P.REQUIRED_CONDITIONS:
        for s in P.SEEDS:
            k = (c, P.NAMES[0], s)
            if k not in rec1:
                stop(f'T2: thieu ban ghi Exp4 v1 {k}')
            n_pair += 1
            for da, d1 in zip(rec[k]['per_day'], rec1[k]['per_day']):
                if not (P.close(da['total_cost_adj'], d1['total_cost_adj']) and P.close(da['unmet_kWh'], d1['unmet_kWh'])):
                    t2_bad.append((c, s))
                    break
    if t2_bad:
        stop(f'cong T2 truot o {t2_bad[:5]} (/{n_pair})')
    nom1 = load_nominal(P.EXP2_V1_REC)
    return rec, nom2, rec1, nom1, {**checks, 'git': gits, 'T1_pass': True, 'T2_pass': True,
                                   'T2_n_pair': n_pair}


def r_soft(rec, nom, C):
    """R_soft,c = E_soft,c(kich ban) - E_soft,c(nominal), E = [(u10-u00) + (u11-u01)]/2 — y het Exp4 v1."""
    c00, c10, c01, c11 = P.NAMES
    u = lambda b, s: u_rec(rec[(C, b, s)])
    un = lambda b, s: float(nom[(b, s)]['agg']['unmet_kWh']['mean'])
    Eo = np.array([((u(c10, s) - u(c00, s)) + (u(c11, s) - u(c01, s))) / 2 for s in P.SEEDS])
    En = np.array([((un(c10, s) - un(c00, s)) + (un(c11, s) - un(c01, s))) / 2 for s in P.SEEDS])
    return Eo - En


def summ(v):
    v = np.asarray(v, dtype=float)
    lo, hi = P2.bootstrap_ci(v)
    return {'mean': float(v.mean()), 'median': float(np.median(v)), 'ci95': [lo, hi],
            'values': [float(x) for x in v]}


def main():
    argparse.ArgumentParser(description='Phan tich cuoi Exp4 v2 (H2c)').parse_args()
    rec, nom2, rec1, nom1, integ = collect()
    res = {'giao_thuc': P.protocol_fingerprint(), 'toan_ven': integ}

    impact = {}
    for C in P.FAMILY:
        du = {b: float(np.mean([u_rec(rec[(C, b, s)]) - float(nom2[(b, s)]['agg']['unmet_kWh']['mean'])
                                for s in P.SEEDS])) for b in P.NAMES}
        impact[C] = {'du_theo_o': du,
                     'qua': sum(v >= P.IMPACT_DU_MIN for v in du.values()) >= P.IMPACT_MIN_CELLS}
    peak = {b: float(np.median([max(d['unmet_peak_kW'] for d in rec[(P.OVERLOAD, b, s)]['per_day'])
                                for s in P.SEEDS])) for b in P.NAMES}
    impact[P.OVERLOAD] = {'trung_vi_dinh_kW_theo_o': peak,
                          'qua': sum(v >= P.OVERLOAD_PEAK_MIN for v in peak.values()) >= P.IMPACT_MIN_CELLS}
    res['1_tac_dong'] = impact

    fam = {}
    for C in P.FAMILY:
        R = r_soft(rec, nom2, C)
        fam[C] = {**summ(R), 'dz': P2.cohen_dz(R), 'p_raw': P.sign_flip_p_rel(R, P.ALTERNATIVE)}
    adj, rej = P2.holm([fam[C]['p_raw'] for C in P.FAMILY])
    for C, a_, r_ in zip(P.FAMILY, adj, rej):
        fam[C].update({'p_holm': a_, 'bac_bo': r_})
    res['2_ho_R_soft_v2'] = fam

    res['3_delta_R'] = {C: summ(r_soft(rec, nom2, C) - r_soft(rec1, nom1, C)) for C in P.FAMILY}

    res['4_mo_ta'] = {
        'overload_130_R_soft': summ(r_soft(rec, nom2, P.OVERLOAD)),
        'nhom_N_self_theo_o': {C: {b: float(np.mean([np.mean([d['n_nucleation_self'] for d in rec[(C, b, s)]['per_day']])
                                                     for s in P.SEEDS])) for b in P.NAMES} for C in P.T_NUC_CONDS},
        'chieu_va_P_phys': {C: {b: {k: float(np.mean([np.mean([d[k] for d in rec[(C, b, s)]['per_day']]) for s in P.SEEDS]))
                                    for k in ('proj_frac', 'p_phys_excess_kWh_raw', 'p_phys_excess_kWh_proj')}
                                for b in P.NAMES} for C in P.FAMILY + (P.OVERLOAD,)},
        'su_kien_qua_tai': {C: {b: {'n_seed_ngay': int(sum(d['ovl_day'] == 1.0 for s in P.SEEDS for d in rec[(C, b, s)]['per_day'])),
                                    'R1_du_phong_du': float(np.mean([d['ovl_reserve_ratio'] >= 1 for s in P.SEEDS
                                                                    for d in rec[(C, b, s)]['per_day'] if d['ovl_day'] == 1.0] or [np.nan])),
                                    'E_int_actual_kWh': float(np.mean([np.mean([d['E_int_actual_kWh'] for d in rec[(C, b, s)]['per_day']])
                                                                       for s in P.SEEDS]))}
                                for b in P.NAMES} for C in ('load_110', P.OVERLOAD)},
    }

    ket = {}
    for C in P.FAMILY:
        f, dR = fam[C], res['3_delta_R'][C]
        if not impact[C]['qua']:
            ket[C] = 'khong mang thong tin ve do ben OOD (khong qua cong tac dong)'
        elif f['bac_bo'] and dR['ci95'][1] < 0:
            ket[C] = 'loi tich hop da che loi ich OOD cua phat mem o kich ban nay'
        elif f['bac_bo']:
            ket[C] = 'phat mem giam suy giam OOD o v2, nhung CHUA chung minh khac v1 (CI Delta R khong duoi 0)'
        else:
            ket[C] = 'khong co bang chung ung ho H2c o kich ban nay'
    res['5_ket_luan'] = {'theo_kich_ban': ket,
                         'tong': ('khong co bang chung ung ho H2c trong ba kich ban da khoa'
                                  if not any(fam[C]['bac_bo'] for C in P.FAMILY) else 'xem theo kich ban'),
                         'luu_y': 'khong dung cum "vang mat hieu ung"/"tuong duong" (khong co TOST); nhom P do do ben cua '
                                  'CHINH SACH, khong cua lan can'}

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w', encoding='utf-8') as fo:
        json.dump(res, fo, indent=2, default=float, ensure_ascii=False)
    print('=' * 96)
    print(f"EXP4 v2 — H2c | T1 {integ['T1_pass']} | T2 {integ['T2_pass']} ({integ['T2_n_pair']} cap) | git {integ['git']}")
    print('=' * 96)
    for C in P.FAMILY:
        f, dR = fam[C], res['3_delta_R'][C]
        print(f"  {C:12s} tac dong {'QUA' if impact[C]['qua'] else 'KHONG'} | R_soft {f['mean']:+.3f} "
              f"[{f['ci95'][0]:+.3f}; {f['ci95'][1]:+.3f}] p_holm {f['p_holm']:.4f} | dR {dR['mean']:+.3f} "
              f"[{dR['ci95'][0]:+.3f}; {dR['ci95'][1]:+.3f}] -> {ket[C]}")
    print(f"  overload_130 tac dong {'QUA' if impact[P.OVERLOAD]['qua'] else 'KHONG'}")
    print(f"  => {res['5_ket_luan']['tong']}")
    print(f'Da luu -> {OUT}')


if __name__ == '__main__':
    main()
