
import argparse
import json
import math
import os
import time

import numpy as np

from . import analyze as A
from . import calib as K
from . import config as C
from . import rollout as R
from . import run_p5 as P

ROOT_E2 = os.path.join(C.OUT_DIR, 'e2')
CAL = os.path.join(ROOT_E2, 'cal')
TEST = os.path.join(ROOT_E2, 'test')

_guard_overrides0 = R.guard_overrides


def _guard_overrides_e2(guard, q=None, aci=None):
    ov = _guard_overrides0(guard, q, aci)
    if ov.get('guard_mode') == 'sop':
        ov['guard_est'] = 'E2'
    return ov


class StepLoggerE2(R.StepLogger):
    def __call__(self, env, obs, info):
        a = super().__call__(env, obs, info)
        prof = np.interp(np.arange(env.pcm_nodes), np.asarray(env._sens_nodes, float), np.asarray(env._y_last, float))
        th = float(np.mean(prof[:env.n_hx]))
        s = float(env.hx_area_scale)
        self._open['T_hx_hat'] = th
        for d in C.DIRS:
            self._open[f'Shat_{d}'] = float(K.ceiling(th, d, s))
        return a


def _install():
    R.guard_overrides = _guard_overrides_e2
    R.StepLogger = StepLoggerE2


def _check_env():
    from src.environment.pcm_env import PCMStorageEnv
    import inspect
    if 'guard_est' not in inspect.getsource(PCMStorageEnv.__init__):
        raise SystemExit('TU CHOI: src/ chua co guard_est (patch E2 chua ap)')


def _cal_run(ctrl, sc, guard, q, tag):
    logs, done = [], []
    for n_ext in range(C.N_CAL_EXT_MAX + 1):
        days = [d for d in C.days_cal(n_ext) if d not in done]
        _a, _p, lg, _ = R.run_days(ctrl, sc, guard, days, q=q)
        logs.append(lg)
        done += days
        log = K.concat(logs)
        if K.calibrate(log)['dis']['du_mau']:
            break
    d = os.path.join(CAL, sc)
    os.makedirs(d, exist_ok=True)
    np.savez_compressed(os.path.join(d, f'{ctrl}_{tag}.npz'), **log)
    return log


def stage_cal():
    g = P.require_src()
    _check_env()
    _install()
    for sc in C.SCENARIOS:
        chot = os.path.join(CAL, sc, 'q_chot.json')
        if os.path.exists(chot):
            continue
        t0 = time.time()
        k0_log = _cal_run('rulebased', sc, 'UA', None, 'UA')
        k0c = K.calibrate(k0_log)
        q0 = {d: (k0c[d]['q'] if k0c[d]['du_mau'] else None) for d in C.DIRS}
        print(f'  E2 K0 {sc}: {P._q_json(q0)} ({time.time() - t0:.0f} s)', flush=True)
        infos, last = {}, []
        for c in C.DET_CONTROLLERS:
            it = {'k': 0}

            def run_fn(q, c=c, it=it):
                it['k'] += 1
                return _cal_run(c, sc, 'K1', q, f'K1_vong{it["k"]}')
            q, info = K.k1_iterate(run_fn, q0)
            infos[c] = info
            last.append(dict(np.load(os.path.join(CAL, sc, f'{c}_K1_vong{info["so_vong"]}.npz'))))
            print(f'  E2 K1 {sc} {c}: {P._q_json(q)} | hoi tu {info["hoi_tu"]} ({info["so_vong"]} vong)', flush=True)
        pooled = K.calibrate(K.concat(last))
        k1 = {}
        for c, info in infos.items():
            q, src = K.resolve_q(info['chuoi'][-1]['hieu_chuan'], pooled)
            k1[c] = {'q': P._q_json(q), 'nguon': src}
        P._json(chot, {'kich_ban': sc, 'uoc_luong': 'E2', 'K0': q0, 'K0_hieu_chuan': k0c, 'K1': k1, 'gop_nap': pooled, 'chuoi': infos, **g})


def stage_kiem():
    g = P.require_src()
    _check_env()
    _install()
    for sc in C.SCENARIOS:
        ch = json.load(open(os.path.join(CAL, sc, 'q_chot.json'), encoding='utf-8'))
        for c in C.DET_CONTROLLERS:
            for guard, q in (('K0', ch['K0']), ('K1', ch['K1'][c]['q'])):
                base = os.path.join(TEST, sc, f'{c}_{guard}')
                if os.path.exists(base + '.json'):
                    continue
                t0 = time.time()
                agg, per_day, lg, _ = R.run_days(c, sc, guard, C.days_test(), q=q)
                os.makedirs(os.path.dirname(base), exist_ok=True)
                np.savez_compressed(base + '.npz', **lg)
                P._json(base + '.json', {'kich_ban': sc, 'bo_dieu_khien': c, 'lan_can': guard, 'uoc_luong': 'E2', 'ngay': C.days_test(), 'q': q,
                                         'aggregate': agg, 'per_day': per_day, **g, 'giay': time.time() - t0})
                r, n = K.infeasible_rate(lg, 'dis')
                print(f'  E2 {sc} {c} {guard}: {time.time() - t0:.0f} s | khong kha thi xa {r:.3f} | chan thua xa {K.overblock(lg, "dis")["kWh_ngay"]:.1f} kWh/ngay',
                      flush=True)


def stage_phan_tich():
    out_p = os.path.join(C.OUT_DIR, 'p5_e2.json')
    if os.path.exists(out_p):
        raise SystemExit(f'TU CHOI: {out_p} da ton tai')
    res = {}
    for sc in C.SCENARIOS:
        for c in C.DET_CONTROLLERS:
            ua_log, ua_meta = A.load_cell(sc, c, 'UA')
            e1_log, e1_meta = A.load_cell(sc, c, 'K1')
            row = {'UA': A.cell_metrics(ua_log, ua_meta, 'UA'), 'K1_E1': A.cell_metrics(e1_log, e1_meta, 'K1')}
            for gd in ('K0', 'K1'):
                base = os.path.join(TEST, sc, f'{c}_{gd}')
                lg, meta = dict(np.load(base + '.npz')), json.load(open(base + '.json', encoding='utf-8'))
                row[f'{gd}_E2'] = A.cell_metrics(lg, meta, gd)
            ua_ob = row['UA']['dis']['chan_thua_kWh_ngay']
            row['giam_chan_thua_xa'] = {k: (1 - row[k]['dis']['chan_thua_kWh_ngay'] / ua_ob) if ua_ob > 0 else math.nan for k in ('K1_E1', 'K1_E2', 'K0_E2')}
            res.setdefault(sc, {})[c] = row
    json.dump(res, open(out_p, 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=lambda v: None if isinstance(v, float) and math.isnan(v) else str(v))
    for sc in res:
        for c, row in res[sc].items():
            print(f"{sc:4s} {c:9s} giam xa K1_E1 {row['giam_chan_thua_xa']['K1_E1'] * 100:5.1f}% K1_E2 {row['giam_chan_thua_xa']['K1_E2'] * 100:5.1f}% | "
                  f"khong kha thi K1_E1 {row['K1_E1']['dis']['khong_kha_thi']:.3f} K1_E2 {row['K1_E2']['dis']['khong_kha_thi']:.3f} K0_E2 {row['K0_E2']['dis']['khong_kha_thi']:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=('cal', 'kiem', 'phan_tich'))
    a = ap.parse_args()
    {'cal': stage_cal, 'kiem': stage_kiem, 'phan_tich': stage_phan_tich}[a.stage]()


if __name__ == '__main__':
    main()
