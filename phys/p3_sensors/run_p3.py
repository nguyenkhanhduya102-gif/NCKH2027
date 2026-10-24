"""Dieu phoi P3. Moi lan chay chinh thuc hoi Duy truc tiep."""
import argparse
import json
import math
import os
import time

import numpy as np

from . import analyze as A
from . import config as C
from . import estimate as E
from . import replay as R


def _json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(obj, open(path, 'w', encoding='utf-8'), ensure_ascii=False, indent=1,
              default=lambda v: (None if isinstance(v, float) and math.isnan(v) else (list(v) if isinstance(v, tuple) else str(v))))


def _runs_dir(split):
    return os.path.join(C.OUT_DIR, split, 'runs')


def stage_rrep():
    g = C.require_frozen_src()
    t0 = time.time()
    rrep, per_pol = E.rrep_all_nodes()
    ref_p = os.path.join(C.ROOT, 'results', 'v3', 'offline', 'r_rep_calibration.json')
    ref = json.load(open(ref_p, encoding='utf-8'))
    ref_v = np.asarray(ref['R_rep_degC2'], dtype=float)
    nodes = list(E.SensorSuite(0).nodes)
    diff = float(np.max(np.abs(rrep[nodes] - ref_v)))
    _json(os.path.join(C.OUT_DIR, 'r_rep_30.json'),
          {'R_rep_degC2': rrep.tolist(), 'theo_chinh_sach': per_pol, 'doi_chieu_cong1': {'nut': nodes, 'max_abs_lech': diff,
           'khop': diff <= 1e-9 * max(1.0, float(np.max(ref_v)))}, 'p3_data_fingerprint': C.data_fingerprint(), **g,
           'giay': time.time() - t0})
    print(f'R_rep 30 nut: lech so voi cong 1 tai {nodes}: {diff:.3e}')


def load_rrep():
    d = json.load(open(os.path.join(C.OUT_DIR, 'r_rep_30.json'), encoding='utf-8'))
    if d['p3_data_fingerprint'] != C.data_fingerprint():
        raise SystemExit('TU CHOI: r_rep_30.json khac dau tay du lieu P3')
    if not d['doi_chieu_cong1']['khop']:
        raise SystemExit('TU CHOI: R_rep 30 nut khong khop cong 1 o cac nut mac dinh — kiem lai')
    return np.asarray(d['R_rep_degC2'], dtype=float)


def do_run(split, rec, nodes, cls, seed, fault, nom, rrep, skip_eps=()):
    out = {}
    for est in ('E1', 'E2'):
        key = C.set_key(nodes, cls, fault, seed, est)
        path = os.path.join(_runs_dir(split), key + '.npz')
        if os.path.exists(path):
            continue
        r = (E.run_e1(rec, nodes, cls, seed, fault, nom, rrep, skip_eps) if est == 'E1'
             else E.run_e2(rec, nodes, cls, seed, fault))
        os.makedirs(_runs_dir(split), exist_ok=True)
        tmp = path[:-4] + '.tmp.npz'
        np.savez_compressed(tmp, snap_state=rec['snap_state'], snap_hour=rec['snap_hour'],
                            **{k: np.asarray(v) for k, v in r.items() if k != 'nut_con'},
                            nut_con=np.asarray(r['nut_con'], dtype=int), p3_data_fingerprint=np.asarray(C.data_fingerprint()))
        os.replace(tmp, path)
        out[est] = key
    return out


def plan_dev():
    return [(s, C.CLASS_MAIN, seed, None) for s in C.SETS for seed in C.SEEDS_OTHER]


def plan_test(sel):
    main4 = {tuple(sel['E1']['P3A'])} | set(C.FIXED_MAIN)
    seeds = lambda s: C.SEEDS_MAIN if tuple(s) in main4 else C.SEEDS_OTHER
    p = [(s, C.CLASS_MAIN, sd, None) for s in C.SETS for sd in seeds(s)]
    p += [(s, cls, sd, None) for cls, ss in C.CLASS_EXTRA.items() for s in ss for sd in seeds(s)]
    fs = []
    for est in ('E1', 'E2'):
        for s in A.fault_sets(sel[est]):
            if s not in fs:
                fs.append(s)
    p += [(s, C.CLASS_MAIN, sd, f) for s in fs for f in C.FAULTS for sd in seeds(s)]
    return p


_W = {}


def _worker_init(split):
    rec, meta = R.load(split)
    _W.update(split=split, rec=rec, nom=E.nominal(), rrep=load_rrep(),
              skip=[i for i, e in enumerate(meta['kiem_tai_lap']['episodes']) if e['policy'] == C.FORCED_POLICY])


def _worker(item):
    s, cls, sd, f = item
    t0 = time.time()
    do_run(_W['split'], _W['rec'], s, cls, sd, f, _W['nom'], _W['rrep'], _W['skip'])
    return C.set_key(s, cls, f, sd), time.time() - t0


def stage_run(split, workers=1):
    """Chay ke hoach; workers > 1 -> nhieu tien trinh song song (HOI Duy truoc: may dung chung). Lan chay da co file thi bo qua."""
    C.require_frozen_src()
    rec, meta = R.load(split)
    if not meta['kiem_tai_lap']['ok']:
        raise SystemExit('TU CHOI: quy dao chua tai lap tung bit')
    if split == 'test':
        sel = json.load(open(os.path.join(C.OUT_DIR, 'dev_selection.json'), encoding='utf-8'))['chon']
        plan = plan_test(sel)
    else:
        plan = plan_dev()
    del rec
    t0 = time.time()
    if workers <= 1:
        _worker_init(split)
        it = map(_worker, plan)
    else:
        import multiprocessing as mp
        pool = mp.get_context('spawn').Pool(workers, initializer=_worker_init, initargs=(split,))
        it = pool.imap_unordered(_worker, plan)
    for i, (k, dt) in enumerate(it):
        print(f'  {i + 1}/{len(plan)} {k} ({dt:.0f} s; tong {time.time() - t0:.0f} s)', flush=True)
    if workers > 1:
        pool.close(); pool.join()


def load_run(split, nodes, cls, fault, seed, est):
    key = C.set_key(nodes, cls, fault, seed, est)
    z = np.load(os.path.join(_runs_dir(split), key + '.npz'))
    if str(z['p3_data_fingerprint']) != C.data_fingerprint():
        raise SystemExit(f'TU CHOI: {key} sinh voi dau tay du lieu khac ({z["p3_data_fingerprint"]})')
    return {k: z[k] for k in z.files}


def table(split, plan_items, est, truth_rows, maps, d, with_ci=False):
    """{(nodes, cls, fault): chi so gop hat giong} cho mot bo uoc luong va mot chieu."""
    groups = {}
    for (s, cls, sd, f) in plan_items:
        groups.setdefault((tuple(s), cls, f), []).append(sd)
    out = {}
    for (s, cls, f), seeds in groups.items():
        rr = []
        for sd in seeds:
            r = load_run(split, s, cls, f, sd, est)
            rr.append(A.run_rows(r, est, truth_rows, r['snap_state']))
        m = A.pooled(rr, est, maps, d, with_ci=with_ci)
        m['hat_giong'] = list(seeds)
        m['sau_2h'] = A.pooled(rr, est, maps, d, converged_only=True)
        out[(s, cls, f)] = m
    return out


def stage_select():
    path = os.path.join(C.OUT_DIR, 'dev_selection.json')
    if os.path.exists(path):
        raise SystemExit('TU CHOI: dev_selection.json da khoa')
    truth, _ = A.truth('dev')
    maps = A.fit_maps(truth)
    dev_tab = {}
    for est in ('E1', 'E2'):
        t = table('dev', plan_dev(), est, truth, maps, 'dis')
        dev_tab[est] = {C.set_key(k[0]): dict(v, nodes=list(k[0])) for k, v in t.items()}
    sel = A.select({e: {k: dict(v, nodes=tuple(v['nodes'])) for k, v in tab.items()} for e, tab in dev_tab.items()})
    _json(path, {'chon': sel, 'bang_phat_trien_xa': dev_tab, 'fingerprint': C.fingerprint(),
                 'p3_data_fingerprint': C.data_fingerprint(), **C.git_info()})
    for e in ('E1', 'E2'):
        print(f"  {e}: P3-A {sel[e]['P3A']} | P3-B(i) {sel[e]['P3B_i']} | P3-A + 1 HX {sel[e]['P3A_them_1_HX']}")


def stage_analyze(split):
    path = os.path.join(C.OUT_DIR, f'p3_{split}.json')
    if split == 'test':
        C.require_frozen_src()
        if os.path.exists(path):
            raise SystemExit('TU CHOI: p3_test.json da ton tai — tap kiem chi doc MOT lan')
    sel = json.load(open(os.path.join(C.OUT_DIR, 'dev_selection.json'), encoding='utf-8'))['chon']
    truth_dev, _ = A.truth('dev')
    maps = A.fit_maps(truth_dev)
    truth_t, _ = A.truth(split)
    plan = plan_test(sel) if split == 'test' else plan_dev()
    res = {'split': split, 'fingerprint': C.fingerprint(), 'p3_data_fingerprint': C.data_fingerprint(), **C.git_info(),
           'chon_tren_phat_trien': sel, 'anh_xa': {f'{k[0]}|{k[1]}': v['params'] for k, v in maps.items()}, 'theo_uoc_luong': {}}
    for est in ('E1', 'E2'):
        per_d = {}
        for d in ('dis', 'chg'):
            t = table(split, plan, est, truth_t, maps, d, with_ci=(d == 'dis'))
            per_d[d] = {f"{C.set_key(k[0], k[1], k[2])}": dict(v, nodes=list(k[0]), cls=k[1], fault=k[2]) for k, v in t.items()}
        tdis = {(tuple(v['nodes']), v['cls']): v for v in per_d['dis'].values() if v['fault'] is None}
        fdis = {(tuple(v['nodes']), v['fault']): v for v in per_d['dis'].values() if v['fault'] is not None}
        ver = A.verdicts(tdis, sel[est], fdis, C.EPS_P['dis']) if split == 'test' else None
        res['theo_uoc_luong'][est] = {'xa': per_d['dis'], 'nap_mo_ta': per_d['chg'], 'ket_luan_xa': ver}
    _json(path, res)
    for est in ('E1', 'E2'):
        v = res['theo_uoc_luong'][est]['ket_luan_xa']
        if v:
            print(f"  {est}: P3-A {v['P3A']} | P3-B {v['P3B']} | P3-C {v['P3C']} | P3-D {v['P3D']}")
    print(f'  -> {os.path.relpath(path, C.ROOT)}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=('rrep', 'record', 'run', 'select', 'analyze'))
    ap.add_argument('--split', choices=('dev', 'test'), default='dev')
    ap.add_argument('--workers', type=int, default=1)
    a = ap.parse_args()
    {'rrep': stage_rrep, 'record': lambda: R.save(a.split), 'run': lambda: stage_run(a.split, a.workers), 'select': stage_select,
     'analyze': lambda: stage_analyze(a.split)}[a.stage]()


if __name__ == '__main__':
    main()
