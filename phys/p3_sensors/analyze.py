"""Chi so va tieu chi P3 (de xuat muc 5-6."""
import math

import numpy as np

from phys.p2_map import analyze as A2
from phys.p2_map import data as D2

from . import config as C

MAP_COLS = {'E1': ('soc', 'T_hx'), 'E2': ('T_hx', 'T_wall')}


def truth(split, h_f=C.H_F_MAIN):
    rows, info = D2.table(split, h_f)
    return [r for r in rows if r['policy'] != C.FORCED_POLICY and r['bind']], info


def fit_maps(dev_rows):
    """{(est, chieu): mo hinh} — HistGB tren dac trung THAT, vung tran chan phat trien, chon sieu tham so bang GroupKFold."""
    maps = {}
    for est, cols in MAP_COLS.items():
        for d in ('dis', 'chg'):
            rr = [r for r in dev_rows if r['direction'] == d]
            p = A2.select_params(rr, list(cols))
            m = A2._model(p).fit(A2.X_of(rr, list(cols)), np.array([r['SoP'] for r in rr]))
            maps[(est, d)] = {'model': m, 'params': p, 'cols': cols}
    return maps


def _predict(mp, X):
    return mp['model'].predict(np.asarray(X, dtype=float))


def run_rows(run, est, truth_rows, snap_state):
    """Gan uoc luong cua mot lan chay vao tung dong su that (theo state_id)."""
    j_of = {int(s): j for j, s in enumerate(snap_state)}
    out = []
    for r in truth_rows:
        j = j_of.get(r['state_id'])
        if j is None:
            continue
        x = dict(r)
        if est == 'E1':
            x['soc_hat'], x['T_hx_hat'] = float(run['soc_hat'][j]), float(run['thx_hat'][j])
        else:
            x['T_hx_hat'], x['T_wall_hat'] = float(run['thx_hat'][j]), float(run['twall_hat'][j])
        x['hour'] = float(run['snap_hour'][j]) if 'snap_hour' in run else math.nan
        out.append(x)
    return out


def score(rows, est, maps, d):
    """Mang sai so cho mot chieu: e_m (do do), e_hat (so R1), e_or (oracle so R1), e_lc (lan can thuc te so R1)."""
    rr = [r for r in rows if r['direction'] == d]
    if not rr:
        return None
    mp = maps[(est, d)]
    cols = mp['cols']
    X_true = [[r[c] for c in cols] for r in rr]
    X_hat = [[r['soc_hat'] if c == 'soc' else (r['T_hx_hat'] if c == 'T_hx' else r['T_wall_hat']) for c in cols] for r in rr]
    ok = np.array([np.all(np.isfinite(x)) for x in X_hat])
    S_or = _predict(mp, X_true)
    S_hat = np.where(ok, _predict(mp, np.where(np.isfinite(X_hat), X_hat, 0.0)), np.nan)
    sop = np.array([r['SoP'] for r in rr])
    thx_hat = np.array([r['T_hx_hat'] for r in rr])
    dT = (P_T_RETURN - thx_hat) if d == 'dis' else (thx_hat - P_T_CHILLER)
    P_lc = C.UA_HX * np.maximum(0.0, dT) / 1000.0
    return {'rows': rr, 'e_m': S_hat - S_or, 'e_hat': S_hat - sop, 'e_or': S_or - sop, 'e_lc': P_lc - sop, 'ok': ok,
            'eps': C.EPS_P[d]}


P_T_RETURN, P_T_CHILLER = C.P1.T_RETURN, C.P1.T_CHILLER


def metrics(sc, idx=None):
    if sc is None:
        return {'n': 0}
    i = np.arange(len(sc['e_m'])) if idx is None else np.asarray(idx, dtype=int)
    em, eh, eo, el, eps = sc['e_m'][i], sc['e_hat'][i], sc['e_or'][i], sc['e_lc'][i], sc['eps']
    v = np.isfinite(em)
    if not v.any():
        return {'n': int(len(i)), 'n_hop_le': 0}
    em, eh, eo2, el = em[v], eh[v], eo[v], el[v]
    rm = lambda x: float(np.sqrt(np.mean(x ** 2)))
    return {'n': int(len(i)), 'n_hop_le': int(v.sum()),
            'rmse_do_kW': rm(em), 'p90_do_kW': float(np.quantile(np.abs(em), 0.9)), 'qua_cao_do': float(np.mean(em > eps)),
            'rmse_bo_R1_kW': rm(eh), 'rmse_oracle_R1_kW': rm(eo2), 'dRMSE_bao_kem_kW': rm(eh) - rm(eo2),
            'qua_cao_R1': float(np.mean(eh > eps)), 'qua_cao_oracle_R1': float(np.mean(eo2 > eps)),
            'p95_vuot_tran_kW': float(np.quantile(np.maximum(0.0, eh), 0.95)),
            'lan_can_vuot_eps': float(np.mean(el > eps))}


def ci(sc, key, n_boot=C.N_BOOT):
    if sc is None:
        return [math.nan, math.nan]
    rows = sc['rows']
    return A2.boot(rows, lambda i: metrics(sc, i).get(key), n_boot=n_boot, seed=C.BOOT_SEED)


def pooled(runs_rows, est, maps, d, with_ci=False, converged_only=False):
    """Gop cac hat giong cua mot cau hinh (noi dong), tinh chi so (+ CI95 khoi ngay)."""
    rows = [r for rr in runs_rows for r in rr]
    if converged_only:
        rows = [r for r in rows if r['hour'] >= C.CONVERGED_H]
    sc = score(rows, est, maps, d)
    m = metrics(sc)
    if with_ci and sc is not None:
        m['ci_rmse_do_kW'] = ci(sc, 'rmse_do_kW')
        m['ci_qua_cao_do'] = ci(sc, 'qua_cao_do')
        m['ci_lan_can_vuot_eps'] = ci(sc, 'lan_can_vuot_eps')
    return m


def in_hx(nodes):
    return all(x in C.HX_NODES for x in nodes)


def select(dev_table):
    """Dev_table[est][set_key] = chi so xa (cap A, khong loi) -> bo P3-A, bo P3-B(i), bo P3-A them 1 cam bien HX."""
    out = {}
    for est, tab in dev_table.items():
        cand_a = {k: v for k, v in tab.items() if len(v['nodes']) <= C.P3A_MAX_N}
        cand_b = {k: v for k, v in tab.items() if len(v['nodes']) <= 2 and in_hx(v['nodes'])}
        ka = min(cand_a, key=lambda k: cand_a[k]['rmse_do_kW'])
        kb = min(cand_b, key=lambda k: cand_b[k]['rmse_do_kW'])
        na = tuple(cand_a[ka]['nodes'])
        plus = [s for s in C.SETS if set(na) < set(s) and len(s) == len(na) + 1
                and len(set(s) & set(C.HX_NODES)) == len(set(na) & set(C.HX_NODES)) + 1]
        out[est] = {'P3A': na, 'P3B_i': tuple(tab[kb]['nodes']),
                    'P3A_them_1_HX': tuple(sorted(plus, key=lambda s: s)[0]) if plus else None,
                    'rmse_dev': {k: v['rmse_do_kW'] for k, v in tab.items()}}
    return out


def fault_sets(sel_est):
    s = [sel_est['P3A'], sel_est['P3A_them_1_HX'], (0, 3, 5), C.DEFAULT]
    out = []
    for x in s:
        if x is not None and tuple(x) not in out:
            out.append(tuple(x))
    return out


def verdicts(test_tab, sel_est, faults_tab, eps):
    """Test_tab[(nodes, cls)] = chi so xa (gop hat giong, co CI); faults_tab[(nodes, fault)] = chi so xa."""
    a = test_tab[(tuple(sel_est['P3A']), 'A')]
    p3a = (a['rmse_do_kW'] <= eps and a['ci_rmse_do_kW'][1] <= C.P3A_CI_UP * eps and a['qua_cao_do'] <= C.P3A_FRAC)
    b = test_tab[(tuple(sel_est['P3B_i']), 'A')]
    dflt = test_tab[(C.DEFAULT, 'A')]
    out_hx, in_pair = test_tab[((15, 29), 'A')], test_tab[((0, 5), 'A')]
    p3b_i = b['rmse_do_kW'] <= dflt['rmse_do_kW']
    p3b_ii = out_hx['rmse_do_kW'] >= C.P3B_RATIO * in_pair['rmse_do_kW']
    fa = [faults_tab.get((tuple(sel_est['P3A']), f)) for f in C.FAULTS]
    p3c = any(x is not None and (not np.isfinite(x.get('rmse_do_kW', np.nan)) or x['rmse_do_kW'] > eps) for x in fa)
    plus = sel_est.get('P3A_them_1_HX')
    fp = [faults_tab.get((tuple(plus), f)) for f in C.FAULTS] if plus else []
    plus_ok = bool(fp) and all(x is not None and np.isfinite(x.get('rmse_do_kW', np.nan)) and x['rmse_do_kW'] <= eps for x in fp)
    d_rows = {}
    p3d = True
    for nodes in (C.DEFAULT, tuple(sel_est['P3A'])):
        conds = {'khong_loi': test_tab[(nodes, 'A')], **{f: faults_tab.get((nodes, f)) for f in C.FAULTS}}
        d_rows['n' + '-'.join(map(str, nodes))] = {k: (None if v is None else v.get('lan_can_vuot_eps')) for k, v in conds.items()}
        for v in conds.values():
            if v is None or not np.isfinite(v.get('lan_can_vuot_eps', np.nan)) or v['lan_can_vuot_eps'] > C.P3D_FRAC:
                p3d = False
    return {'P3A': 'dat' if p3a else 'khong_dat', 'P3B': 'dat' if (p3b_i and p3b_ii) else 'khong_dat',
            'P3B_chi_tiet': {'i': p3b_i, 'ii': p3b_ii, 'rmse_P3B_i': b['rmse_do_kW'], 'rmse_mac_dinh': dflt['rmse_do_kW'],
                             'rmse_15_29': out_hx['rmse_do_kW'], 'rmse_0_5': in_pair['rmse_do_kW']},
            'P3C': 'can_du_phong' if p3c else 'khong_can_du_phong', 'P3C_bo_them_1_HX_giu_duoc': plus_ok,
            'P3D': 'dat' if p3d else 'khong_dat', 'P3D_chi_tiet': d_rows}
