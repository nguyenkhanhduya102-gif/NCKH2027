
import argparse
import json
import math
import os
import subprocess
import time

import numpy as np

from . import calib as K
from . import config as C
from . import rollout as R

CAL_DIR = os.path.join(C.OUT_DIR, 'cal')


def _git(*a):
    return subprocess.run(['git', *a], cwd=C.ROOT, capture_output=True, text=True).stdout.strip()


def require_src():
    if _git('status', '--porcelain', '--', 'src'):
        raise SystemExit('TU CHOI: src/ co thay doi chua commit')
    if not _git('tag', '-l', C.SRC_TAG) or _git('diff', C.SRC_TAG, 'HEAD', '--', 'src'):
        raise SystemExit(f'TU CHOI: src/ khong trung tag {C.SRC_TAG} (va muc 7 chua gan tag hoac da doi)')
    return {'git_hash': _git('rev-parse', '--short', 'HEAD'), 'src_tag': C.SRC_TAG, 'fingerprint': C.fingerprint()}


def _json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(obj, open(path, 'w', encoding='utf-8'), ensure_ascii=False, indent=1,
              default=lambda v: None if isinstance(v, float) and math.isnan(v) else (v.tolist() if hasattr(v, 'tolist') else str(v)))


def _q_json(q):
    return {d: (None if q[d] is None or (isinstance(q[d], float) and math.isnan(q[d])) else float(q[d])) for d in C.DIRS}


def run_cal(ctrl, scenario, guard, q=None, tag=''):
    """Chay tren 28 ngay hieu chuan; chieu xa thieu mau -> them khoi 14 ngay (toi da 2). Luu nhat ky .npz. Tra ve (log, so khoi them)."""
    logs, done = [], []
    for n_ext in range(C.N_CAL_EXT_MAX + 1):
        days = [d for d in C.days_cal(n_ext) if d not in done]
        t0 = time.time()
        _agg, _pd, lg, _ = R.run_days(ctrl, scenario, guard, days, q=q)
        logs.append(lg)
        done += days
        log = K.concat(logs)
        cal = K.calibrate(log)
        print(f'  {ctrl} {scenario} {guard}{tag}: {len(done)} ngay ({time.time() - t0:.0f} s) | xa n {cal["dis"]["n"]} / {cal["dis"]["n_ngay"]} ngay'
              f' | nap n {cal["chg"]["n"]}', flush=True)
        if cal['dis']['du_mau']:
            break
    path = os.path.join(CAL_DIR, scenario, f'{ctrl}_{guard}{tag}.npz')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, **log)
    return log, n_ext


def stage_k0(scenario):
    g = require_src()
    log, n_ext = run_cal('rulebased', scenario, 'UA')
    cal = K.calibrate(log)
    _json(os.path.join(CAL_DIR, scenario, 'K0.json'), {'kich_ban': scenario, 'q': _q_json({d: cal[d]['q'] for d in C.DIRS}),
                                                      'hieu_chuan': cal, 'khoi_them': n_ext, 'alpha': C.ALPHA, **g})
    print(f"  K0 {scenario}: q xa {cal['dis']['q']:.2f} kW, nap {cal['chg']['q']} (du mau {cal['dis']['du_mau']}/{cal['chg']['du_mau']})")


def load_k0(scenario):
    d = json.load(open(os.path.join(CAL_DIR, scenario, 'K0.json'), encoding='utf-8'))
    return {k: d['q'][k] if d['hieu_chuan'][k]['du_mau'] else None for k in C.DIRS}


def stage_k1(ctrl, scenario):
    g = require_src()
    q0 = load_k0(scenario)
    it = {'k': 0}

    def run_fn(q):
        it['k'] += 1
        log, _ = run_cal(ctrl, scenario, 'K1', q=q, tag=f'_vong{it["k"]}')
        return log
    q, info = K.k1_iterate(run_fn, q0)
    _json(os.path.join(CAL_DIR, scenario, f'K1_{ctrl}.json'), {'bo_dieu_khien': ctrl, 'kich_ban': scenario, 'q0_K0': q0, 'q': _q_json(q),
                                                               **info, 'alpha': C.ALPHA, **g})
    print(f"  K1 {ctrl} {scenario}: q {_q_json(q)} | hoi tu {info['hoi_tu']} sau {info['so_vong']} vong")


def stage_chot(scenario):
    """Bang q cuoi cho tap kiem: chieu nap thieu mau -> gop nhat ky vong cuoi cua moi bo dieu khien; van thieu -> None (L-UA). KHOA."""
    g = require_src()
    path = os.path.join(CAL_DIR, scenario, 'q_chot.json')
    if os.path.exists(path):
        raise SystemExit(f'TU CHOI: {path} da khoa')
    own, logs = {}, []
    for ctrl in C.DET_CONTROLLERS:
        info = json.load(open(os.path.join(CAL_DIR, scenario, f'K1_{ctrl}.json'), encoding='utf-8'))
        last = info['chuoi'][-1]['hieu_chuan']
        own[ctrl] = last
        logs.append(dict(np.load(os.path.join(CAL_DIR, scenario, f'{ctrl}_K1_vong{info["so_vong"]}.npz'))))
    pooled = K.calibrate(K.concat(logs))
    out = {}
    for ctrl in C.DET_CONTROLLERS:
        q, src = K.resolve_q(own[ctrl], pooled)
        out[ctrl] = {'q': _q_json(q), 'nguon': src}
    k0 = json.load(open(os.path.join(CAL_DIR, scenario, 'K0.json'), encoding='utf-8'))
    q_k0 = load_k0(scenario)
    k0_log = dict(np.load(os.path.join(CAL_DIR, scenario, 'rulebased_UA.npz')))
    pooled_log = K.concat(logs)
    aci_scores, aci_src = {}, {}
    for d in C.DIRS:
        if k0['hieu_chuan'][d]['du_mau']:
            aci_scores[d], aci_src[d] = K.scores(k0_log, d)[0], 'K0'
        elif pooled[d]['du_mau']:
            aci_scores[d], aci_src[d] = K.scores(pooled_log, d)[0], 'gop_K1_vong_cuoi'
        else:
            raise SystemExit(f'TU CHOI: K2 {scenario} chieu {d} khong du mau ca khi gop — bao Duy')
    np.savez_compressed(os.path.join(CAL_DIR, scenario, 'aci_scores.npz'), **aci_scores)
    _json(path, {'kich_ban': scenario, 'K0': q_k0, 'K0_hieu_chuan': k0['hieu_chuan'], 'K1': out, 'gop_nap': pooled,
                 'K2_diem': {d: {'nguon': aci_src[d], 'n': int(aci_scores[d].size)} for d in C.DIRS}, 'alpha': C.ALPHA, **g})
    print(json.dumps({'K0': q_k0, **{c: v['q'] for c, v in out.items()}, 'K2': {d: aci_src[d] for d in C.DIRS}}, ensure_ascii=False))


TEST_DIR = os.path.join(C.OUT_DIR, 'test')


def _q_for(scenario, ctrl, guard):
    if guard not in ('K0', 'K1', 'K2'):
        return None, None
    ch = json.load(open(os.path.join(CAL_DIR, scenario, 'q_chot.json'), encoding='utf-8'))
    if guard == 'K0':
        return ch['K0'], None
    if guard == 'K1':
        return ch['K1'][ctrl]['q'], None
    z = np.load(os.path.join(CAL_DIR, scenario, 'aci_scores.npz'))
    return None, {d: z[d] for d in C.DIRS}


def stage_kiem(scenario, ctrl):
    """Tap kiem P5 (28 ngay Ha Noi moi, MOT lan): 6 lan can cho mot bo dieu khien. O da co thi BO QUA (khong bao gio ghi de)."""
    g = require_src()
    if not os.path.exists(os.path.join(CAL_DIR, scenario, 'q_chot.json')):
        raise SystemExit(f'TU CHOI: chua chot q cho {scenario}')
    days = C.days_test()
    for guard in C.GUARDS:
        base = os.path.join(TEST_DIR, scenario, f'{ctrl}_{guard}')
        if os.path.exists(base + '.json'):
            print(f'  {ctrl} {scenario} {guard}: da co, bo qua', flush=True)
            continue
        q, aci = _q_for(scenario, ctrl, guard)
        t0 = time.time()
        agg, per_day, lg, aci_state = R.run_days(ctrl, scenario, guard, days, q=q, aci_scores=aci, snap_every=C.P1.SNAPSHOT_EVERY_STEPS)
        os.makedirs(os.path.dirname(base), exist_ok=True)
        np.savez_compressed(base + '.npz', **lg)
        _json(base + '.json', {'kich_ban': scenario, 'bo_dieu_khien': ctrl, 'lan_can': guard, 'ngay': days, 'q': q,
                               'aci_cuoi': aci_state, 'aggregate': agg, 'per_day': per_day, **g, 'giay': time.time() - t0})
        r, n = K.infeasible_rate(lg, 'dis')
        print(f'  {ctrl} {scenario} {guard}: {time.time() - t0:.0f} s | khong kha thi xa {r:.3f} (n {n}) | chan thua xa '
              f"{K.overblock(lg, 'dis')['kWh_ngay']:.1f} kWh/ngay | chi phi {agg['total_cost_adj']['mean']:.0f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=('k0', 'k1', 'chot', 'kiem'))
    ap.add_argument('--scenario', choices=tuple(C.SCENARIOS), required=True)
    ap.add_argument('--ctrl', choices=C.DET_CONTROLLERS)
    a = ap.parse_args()
    if a.stage in ('k1', 'kiem') and not a.ctrl:
        ap.error('k1 / kiem can --ctrl')
    {'k0': lambda: stage_k0(a.scenario), 'k1': lambda: stage_k1(a.ctrl, a.scenario), 'chot': lambda: stage_chot(a.scenario),
     'kiem': lambda: stage_kiem(a.scenario, a.ctrl)}[a.stage]()


if __name__ == '__main__':
    main()
