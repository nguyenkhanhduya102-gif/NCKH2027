"""Dieu phoi P1. Moi buoc la mot lan chay RIENG; lan chay chinh thuc nao cung phai hoi Duy truoc (may dung chung)."""
import argparse
import json
import math
import os
import time

import numpy as np

from . import analyze as A
from . import config as C
from . import fluent_io as F
from .reference import delta_T, r1_power, r2_eligible, r2_power

G2_N_STATES = 60
G3_N_STATES = 60
SUBSET_SEED = 20261015


def _out(split):
    d = os.path.join(C.OUT_DIR, split)
    os.makedirs(d, exist_ok=True)
    return d


def load_states(split):
    d = os.path.join(C.OUT_DIR, split)
    meta = json.load(open(os.path.join(d, 'states.json'), encoding='utf-8'))
    z = np.load(os.path.join(d, 'states.npz'))
    meta['_data_check'] = C.check_data_fp(meta, f'states {split}')
    return meta, z['H'], z['T'], z['melting']


def _json(path, obj):
    json.dump(obj, open(path, 'w', encoding='utf-8'), ensure_ascii=False, indent=1,
              default=lambda v: (None if isinstance(v, float) and math.isnan(v) else str(v)))


def stage_reference(split):
    g = C.require_frozen_src()
    if split == 'test':
        gates_ok()
    meta, H, T, M = load_states(split)
    rows, t0 = [], time.time()
    for i, rec in enumerate(meta['records']):
        for direction in ('dis', 'chg'):
            dT = delta_T(T[i], direction)
            pp = rec['P_pred_dis'] if direction == 'dis' else rec['P_pred_chg']
            for h in C.H_F_GRID:
                r = r1_power(H[i], M[i], direction, h)
                rows.append({k: rec[k] for k in ('state_id', 'load', 'policy', 'day', 'step', 'phase', 'branch',
                                                 'since_rev', 'front_outside_hx', 'front_mm', 'front_class', 'soc', 'f_hx')}
                            | {'direction': direction, 'h_f': h, 'dT': dT, 'P_pred': pp, 'P_true': r['P_true'],
                               'g4': r['g4_imbalance'], 'flags': r['flags']})
        if (i + 1) % 100 == 0:
            print(f'  {i + 1}/{len(meta["records"])} trang thai ({time.time() - t0:.0f} s)', flush=True)
    _json(os.path.join(_out(split), 'reference.json'),
          {'split': split, 'fingerprint': C.fingerprint(), 'data_fingerprint': C.data_fingerprint(),
           'states_data_check': meta['_data_check'], **g, 'rows': rows})
    print(f'Ghi {len(rows)} dong -> results/phys/P1/{split}/reference.json')


def _sha(path):
    import hashlib
    return hashlib.sha256(open(path, 'rb').read().replace(b'\r\n', b'\n')).hexdigest()[:16]


def _g1():
    g1 = {}
    for name in F.RUNS:
        if F.available(name):
            g1[name] = F.gate_g1(name)
            g1[name]['energy_balance_fluent'] = F.fluent_energy_balance(name)
    return {'runs': g1, 'pass': bool(g1) and all(v['pass'] for v in g1.values()),
            'fluent_io_sha': _sha(F.__file__), 'reference_sha': _sha(os.path.join(os.path.dirname(F.__file__), 'reference.py'))}


def stage_gates(only=None):
    g = C.require_frozen_src()
    if only == 'G1':
        p = os.path.join(C.OUT_DIR, 'gates.json')
        out = json.load(open(p, encoding='utf-8'))
        out['G2_G4_data_check'] = C.check_data_fp(out, 'gates.json (G2-G4)')
        out['G1_truoc_khi_sua'] = {k: {'median_rel': v['median_rel'], 'max_rel': v['max_rel'], 'n': v['n']}
                                   for k, v in out['G1']['runs'].items()}
        out['G1'] = _g1()
        out.update({'fingerprint_G1': C.fingerprint(), 'data_fingerprint': C.data_fingerprint(), 'git_G1': g})
        out['all_pass'] = all(out[k]['pass'] for k in ('G1', 'G2', 'G3', 'G4'))
        _json(p, out)
        for k, v in out['G1']['runs'].items():
            print(f"  G1 {k}: n {v['n']}, trung vi {v['median_rel'] * 100:.2f} %, max {v['max_rel'] * 100:.2f} % "
                  f"(truoc: n {out['G1_truoc_khi_sua'][k]['n']}, max {out['G1_truoc_khi_sua'][k]['max_rel'] * 100:.2f} %)")
        print(f"  G1: {'DAT' if out['G1']['pass'] else 'KHONG DAT'} | tat ca: {out['all_pass']}")
        return
    meta, H, T, M = load_states('dev')
    rng = np.random.default_rng(SUBSET_SEED)
    out = {'fingerprint': C.fingerprint(), 'data_fingerprint': C.data_fingerprint(), **g}

    out['G1'] = _g1()

    idx = rng.choice(len(meta['records']), size=min(G2_N_STATES, len(meta['records'])), replace=False)
    half = tuple(x / 2 for x in C.DT_SCHEDULE for _ in range(2))
    worst_grid, worst_dt, rows2 = 0.0, 0.0, []
    for i in idx:
        for direction in ('dis', 'chg'):
            for h in (float('inf'), C.H_F_REF):
                p = {n: r1_power(H[i], M[i], direction, h, n_fine=n)['P_true'] for n in C.N_FINE_GRID}
                p_half = r1_power(H[i], M[i], direction, h, schedule=half)['P_true']
                if p[C.N_FINE] < C.EPS_P[direction]:
                    continue
                dg = abs(p[C.N_FINE] - p[max(C.N_FINE_GRID)]) / p[max(C.N_FINE_GRID)]
                dd = abs(p[C.N_FINE] - p_half) / p_half
                worst_grid, worst_dt = max(worst_grid, dg), max(worst_dt, dd)
                rows2.append({'state_id': int(i), 'direction': direction, 'h_f': h, **{f'P_N{n}': v for n, v in p.items()},
                              'P_dt_half': p_half, 'rel_grid': dg, 'rel_dt': dd})
    med_g = float(np.median([r['rel_grid'] for r in rows2])) if rows2 else math.nan
    med_d = float(np.median([r['rel_dt'] for r in rows2])) if rows2 else math.nan
    out['G2'] = {'n': len(rows2), 'median_rel_grid': med_g, 'max_rel_grid': worst_grid, 'median_rel_dt': med_d,
                 'max_rel_dt': worst_dt, 'pass': bool(rows2) and med_g <= C.G2_TOL and med_d <= C.G2_TOL, 'rows': rows2}

    elig = [i for i in range(len(meta['records'])) if r2_eligible(H[i], M[i])]
    pick = rng.choice(elig, size=min(G3_N_STATES, len(elig)), replace=False) if elig else []
    rows3 = []
    for i in pick:
        for direction in ('dis', 'chg'):
            p1 = r1_power(H[i], M[i], direction, float('inf'))['P_true']
            p2 = r2_power(T[i], direction)['P_true']
            if p1 >= C.EPS_P[direction]:
                rows3.append({'state_id': int(i), 'direction': direction, 'P_R1': p1, 'P_R2': p2,
                              'rel': abs(p2 - p1) / p1})
    med3 = float(np.median([r['rel'] for r in rows3])) if rows3 else math.nan
    out['G3'] = {'n_eligible': len(elig), 'n': len(rows3), 'median_rel': med3,
                 'pass': bool(rows3) and med3 <= C.G3_TOL, 'rows': rows3}

    g4 = [r1_power(H[i], M[i], d, h)['g4_imbalance'] for i in idx for d in ('dis', 'chg') for h in C.H_F_GRID]
    out['G4'] = {'n': len(g4), 'max': float(np.max(g4)), 'pass': float(np.max(g4)) <= C.G4_TOL}

    out['all_pass'] = all(out[k]['pass'] for k in ('G1', 'G2', 'G3', 'G4'))
    out['r3b_runs_present'] = [n for n in ('p1_melt', 'p1_rev', 'p1_conv') if F.available(n)]
    _json(os.path.join(C.OUT_DIR, 'gates.json'), out)
    for k in ('G1', 'G2', 'G3', 'G4'):
        print(f"  {k}: {'DAT' if out[k]['pass'] else 'KHONG DAT'}")
    print(f"  R3b co: {out['r3b_runs_present']}")


def gates_ok():
    p = os.path.join(C.OUT_DIR, 'gates.json')
    if not os.path.exists(p):
        raise SystemExit('TU CHOI: chua chay cong G1-G4')
    g = json.load(open(p, encoding='utf-8'))
    C.check_data_fp(g, 'gates.json')
    if g['G1'].get('fluent_io_sha') != _sha(F.__file__):
        raise SystemExit('TU CHOI: G1 chay voi fluent_io.py khac ban hien tai — chay lai `run_p1 gates --only G1`')
    if not g['all_pass']:
        raise SystemExit('TU CHOI: cong tham chieu chua qua — dung P1, bao Duy (de xuat muc 3)')
    if not C.H_F_SOURCE:
        raise SystemExit('TU CHOI: chua co nguon trich cho dai h_f (quyet dinh 9.1, dieu kien Duy 15/10) — khong mo tap kiem')
    missing = {'p1_melt', 'p1_rev', 'p1_conv'} - set(g['r3b_runs_present'])
    if missing:
        raise SystemExit(f'TU CHOI: chua du run Fluent R3b {sorted(missing)} — khong mo tap kiem (muc 9.3)')
    return g


def stage_analyze(split):
    dev = json.load(open(os.path.join(C.OUT_DIR, 'dev', 'reference.json'), encoding='utf-8'))
    if split == 'test':
        g = gates_ok()
        test = json.load(open(os.path.join(C.OUT_DIR, 'test', 'reference.json'), encoding='utf-8'))
        if os.path.exists(os.path.join(C.OUT_DIR, 'p1_test.json')):
            raise SystemExit('TU CHOI: p1_test.json da ton tai — tap kiem chi doc MOT lan')
    else:
        g, test = None, dev
    checks = {'dev': C.check_data_fp(dev, 'reference dev')}
    if split == 'test':
        checks['test'] = C.check_data_fp(test, 'reference test')
        if not C.UA_B_LOCK:
            raise SystemExit('TU CHOI: chua khoa hai hang UA cua Q1-b (config.UA_B_LOCK) — khoa truoc khi mo tap kiem')
    res = A.evaluate_with_without_forced(dev['rows'], test['rows'], ua_lock=C.UA_B_LOCK or None)
    res['data_checks'] = checks
    res.update({'split': split, 'fingerprint': C.fingerprint(), **C.git_info(),
                'note': ('DOC TREN PHAT TRIEN — chi kiem ma, KHONG phai ket luan P1' if split == 'dev'
                         else 'KET LUAN P1 tren tap kiem Ha Noi (chay mot lan)'),
                'gates': None if g is None else {k: g[k]['pass'] for k in ('G1', 'G2', 'G3', 'G4')}})
    path = os.path.join(C.OUT_DIR, f'p1_{split}.json')
    _json(path, res)
    m = res['chinh_khong_cuong_buc']
    print(f"Q1 (h_f={C.H_F_REF:g}) {m['Q1']['verdict_h_f_ref']} | Q1 (h_f=inf) {m['Q1']['verdict_h_f_inf']} | Q2 an toan "
          f"{m['Q2']['safe_verdict']} | Q2 kha tin {m['Q2']['credible_verdict']} | Q3 {m['Q3']['verdict']} -> {res['reading']}")


def stage_fit_ua():
    """In hai hang UA cua Q1-b khop tren vung tran chan PHAT TRIEN (co / khong cuong_buc) de CHEP TAY vao."""
    dev = json.load(open(os.path.join(C.OUT_DIR, 'dev', 'reference.json'), encoding='utf-8'))
    C.check_data_fp(dev, 'reference dev')
    rows = dev['rows']
    lock = {'khong_cuong_buc': A.fit_ua_by_dir([dict(r) for r in rows if r['policy'] != A.FORCED_POLICY]),
            'co_cuong_buc': A.fit_ua_by_dir([dict(r) for r in rows])}
    print(json.dumps(lock, indent=1, default=str))
    for ver, v in lock.items():
        print(ver, {h: {d: round(x * 1000 / C.A_TOTAL, 1) for d, x in dd.items()} for h, dd in v.items()}, 'W/m2K')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=('reference', 'gates', 'analyze', 'fit_ua'))
    ap.add_argument('--split', choices=('dev', 'test'), default='dev')
    ap.add_argument('--only', choices=('G1',), default=None)
    a = ap.parse_args()
    {'reference': lambda: stage_reference(a.split), 'gates': lambda: stage_gates(a.only),
     'analyze': lambda: stage_analyze(a.split), 'fit_ua': stage_fit_ua}[a.stage]()


if __name__ == '__main__':
    main()
