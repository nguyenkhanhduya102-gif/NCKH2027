
import argparse
import json
import os
import time

import numpy as np

from . import calib as K
from . import config as C
from . import rollout as R
from . import run_p5 as P

ROOT_BT = os.path.join(C.OUT_DIR, 'bien_the')


def _cal_run(out_dir, ctrl, sc, guard, q, tag, rl_seed=None, rl_cell='UA', alpha=C.ALPHA):
    """Nhu run_p5.run_cal (28 ngay + toi da 2 khoi them neu xa thieu mau), luu .npz."""
    logs, done = [], []
    for n_ext in range(C.N_CAL_EXT_MAX + 1):
        days = [d for d in C.days_cal(n_ext) if d not in done]
        _a, _p, lg, _ = R.run_days(ctrl, sc, guard, days, q=q, rl_seed=rl_seed, rl_cell=rl_cell)
        logs.append(lg)
        done += days
        log = K.concat(logs)
        if K.calibrate(log, alpha)['dis']['du_mau']:
            break
    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(os.path.join(out_dir, f'{ctrl}{"" if rl_seed is None else f"_seed{rl_seed}"}_{tag}.npz'), **log)
    return log


def _k1(out_dir, ctrl, sc, q0, alpha, rl_seed=None, rl_cell='UA'):
    it = {'k': 0}

    def run_fn(q):
        it['k'] += 1
        t0 = time.time()
        lg = _cal_run(out_dir, ctrl, sc, 'K1', q, f'K1_vong{it["k"]}', rl_seed, rl_cell, alpha)
        print(f'  {os.path.basename(os.path.dirname(out_dir))} {sc} {ctrl} {rl_seed} vong {it["k"]}: {time.time() - t0:.0f} s', flush=True)
        return lg
    q, info = K.k1_iterate(run_fn, q0, alpha=alpha)
    return q, info


def _resolve_all(per_ctrl_info, logs_last, alpha):
    pooled = K.calibrate(K.concat(logs_last), alpha)
    out = {}
    for name, info in per_ctrl_info.items():
        q, src = K.resolve_q(info['chuoi'][-1]['hieu_chuan'], pooled)
        out[name] = {'q': P._q_json(q), 'nguon': src}
    return out, pooled


def _test(out_dir, ctrl, sc, guard, q=None, aci=None, rl_seed=None, rl_cell='UA', tag=None):
    base = os.path.join(out_dir, f'{ctrl}{"" if rl_seed is None else f"_seed{rl_seed}"}_{tag or guard}')
    if os.path.exists(base + '.json'):
        return
    t0 = time.time()
    agg, per_day, lg, st = R.run_days(ctrl, sc, guard, C.days_test(), q=q, aci_scores=aci, rl_seed=rl_seed, rl_cell=rl_cell)
    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(base + '.npz', **lg)
    P._json(base + '.json', {'kich_ban': sc, 'bo_dieu_khien': ctrl, 'lan_can': tag or guard, 'seed': rl_seed, 'ngay': C.days_test(), 'q': q,
                             'aci_cuoi': st, 'aggregate': agg, 'per_day': per_day, 'alpha': C.ALPHA, 'plant_hf': C.PLANT_HF, 'giay': time.time() - t0})
    r, n = K.infeasible_rate(lg, 'dis')
    print(f'  [{tag or guard}] {sc} {ctrl} {rl_seed}: {time.time() - t0:.0f} s | khong kha thi xa {r:.3f} | chan thua xa {K.overblock(lg, "dis")["kWh_ngay"]:.1f} kWh/ngay', flush=True)


def stage_a01():
    g = P.require_src()
    alpha = 0.01
    C.ALPHA = alpha
    root = os.path.join(ROOT_BT, 'a01')
    for sc in C.SCENARIOS:
        cal = os.path.join(root, 'cal', sc)
        chot_p = os.path.join(cal, 'q_chot.json')
        if not os.path.exists(chot_p):
            k0_log = dict(np.load(os.path.join(P.CAL_DIR, sc, 'rulebased_UA.npz')))
            k0c = K.calibrate(k0_log, alpha)
            q0 = {d: (k0c[d]['q'] if k0c[d]['du_mau'] else None) for d in C.DIRS}
            infos, last = {}, []
            for c in C.DET_CONTROLLERS:
                q, info = _k1(cal, c, sc, q0, alpha)
                infos[c] = info
                last.append(dict(np.load(os.path.join(cal, f'{c}_K1_vong{info["so_vong"]}.npz'))))
            k1, pooled = _resolve_all(infos, last, alpha)
            aci = {}
            for d in C.DIRS:
                aci[d] = K.scores(k0_log, d)[0] if k0c[d]['du_mau'] else K.scores(K.concat(last), d)[0]
            np.savez_compressed(os.path.join(cal, 'aci_scores.npz'), **aci)
            P._json(chot_p, {'alpha': alpha, 'K0': q0, 'K0_hieu_chuan': k0c, 'K1': k1, 'gop': pooled, 'chuoi': infos, **g})
        ch = json.load(open(chot_p, encoding='utf-8'))
        aci = dict(np.load(os.path.join(cal, 'aci_scores.npz')))
        for c in C.DET_CONTROLLERS:
            _test(os.path.join(root, 'test', sc), c, sc, 'K0', q=ch['K0'])
            _test(os.path.join(root, 'test', sc), c, sc, 'K1', q=ch['K1'][c]['q'])
            _test(os.path.join(root, 'test', sc), c, sc, 'K2', aci=aci)
        chot_rl = os.path.join(cal, 'q_chot_rl.json')
        if not os.path.exists(chot_rl):
            q0 = ch['K0']
            infos, last = {}, []
            for s in C.RL_SEEDS:
                q, info = _k1(cal, 'rl', sc, q0, alpha, rl_seed=s, rl_cell='K1')
                infos[str(s)] = info
                last.append(dict(np.load(os.path.join(cal, f'rl_seed{s}_K1_vong{info["so_vong"]}.npz'))))
            k1, pooled = _resolve_all(infos, last, alpha)
            P._json(chot_rl, {'alpha': alpha, 'K1_theo_seed': k1, 'gop': pooled, 'chuoi': infos, **g})
        chr_ = json.load(open(chot_rl, encoding='utf-8'))
        for s in C.RL_SEEDS:
            _test(os.path.join(root, 'test', sc), 'rl', sc, 'K1', q=chr_['K1_theo_seed'][str(s)]['q'], rl_seed=s, rl_cell='K1')


def stage_hf500():
    g = P.require_src()
    C.PLANT_HF = 500.0
    root = os.path.join(ROOT_BT, 'hf500')
    for sc in C.SCENARIOS:
        cal = os.path.join(root, 'cal', sc)
        chot_p = os.path.join(cal, 'q_chot.json')
        if not os.path.exists(chot_p):
            k0_log = _cal_run(cal, 'rulebased', sc, 'UA', None, 'UA')
            k0c = K.calibrate(k0_log)
            q0 = {d: (k0c[d]['q'] if k0c[d]['du_mau'] else None) for d in C.DIRS}
            infos, last = {}, []
            for c in C.DET_CONTROLLERS:
                q, info = _k1(cal, c, sc, q0, C.ALPHA)
                infos[c] = info
                last.append(dict(np.load(os.path.join(cal, f'{c}_K1_vong{info["so_vong"]}.npz'))))
            k1, pooled = _resolve_all(infos, last, C.ALPHA)
            P._json(chot_p, {'plant_hf': 500.0, 'K0': q0, 'K0_hieu_chuan': k0c, 'K1': k1, 'gop': pooled, 'chuoi': infos, **g})
        ch = json.load(open(chot_p, encoding='utf-8'))
        main = json.load(open(os.path.join(P.CAL_DIR, sc, 'q_chot.json'), encoding='utf-8'))
        for c in C.DET_CONTROLLERS:
            t = os.path.join(root, 'test', sc)
            _test(t, c, sc, 'UA')
            _test(t, c, sc, 'oracle')
            _test(t, c, sc, 'K1', q=main['K1'][c]['q'], tag='K1_khoa_ban_chinh')
            _test(t, c, sc, 'K0', q=ch['K0'])
            _test(t, c, sc, 'K1', q=ch['K1'][c]['q'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=('a01', 'hf500'))
    a = ap.parse_args()
    {'a01': stage_a01, 'hf500': stage_hf500}[a.stage]()


if __name__ == '__main__':
    main()
