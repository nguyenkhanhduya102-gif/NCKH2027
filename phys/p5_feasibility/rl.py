
import argparse
import json
import os
import time

import numpy as np

from . import calib as K
from . import config as C
from . import rollout as R
from . import run_p5 as P

CAL_RL = os.path.join(C.OUT_DIR, 'cal_rl')
TEST_RL = os.path.join(C.OUT_DIR, 'test_rl')
TRAIN = {'algorithm': 'SAC', 'physics_weight': 0.0, 'w_ls': 0.0, 'version': 'v2', 'timesteps': 200000, 'n_envs': 4}
BASE_OV = {'obs_sensor': 'O1b', 'sensor_class': 'A', 'plant_ua': 'p1_dir', 'plant_hf': C.PLANT_HF}
RL_GUARDS_TEST = {'UA': 'UA', 'K1': 'K1', 'oracle': 'oracle', 'K0': 'K1', 'K2': 'K1'}


def q_train_path():
    return os.path.join(CAL_RL, 'q_huan_luyen.json')


def stage_q_train():
    g = P.require_src()
    if os.path.exists(q_train_path()):
        raise SystemExit('TU CHOI: q huan luyen da khoa')
    q0 = P.load_k0('S1')
    days = C.days_cal()
    it = {'k': 0}

    def run_fn(q):
        it['k'] += 1
        logs = []
        for s in C.RL_SEEDS:
            t0 = time.time()
            _a, _p, lg, _ = R.run_days('rl', 'S1', 'K1', days, q=q, rl_seed=s, rl_cell='UA')
            logs.append(lg)
            print(f'  q_train vong {it["k"]} O1bB0 seed {s}: {time.time() - t0:.0f} s', flush=True)
        log = K.concat(logs)
        os.makedirs(CAL_RL, exist_ok=True)
        np.savez_compressed(os.path.join(CAL_RL, f'q_train_vong{it["k"]}.npz'), **log)
        return log
    q, info = K.k1_iterate(run_fn, q0)
    P._json(q_train_path(), {'q': P._q_json(q), 'q0_K0_S1': q0, **info, 'checkpoint': 'O1bB0 seed 0-9 gop', 'kich_ban': 'S1', **g})
    print(f'  q huan luyen: {P._q_json(q)} | hoi tu {info["hoi_tu"]} sau {info["so_vong"]} vong')


def train_overrides(cell, dry=False):
    if cell == 'K1':
        q = P.load_k0('S1') if dry else json.load(open(q_train_path(), encoding='utf-8'))['q']
        return dict(BASE_OV, guard_mode='sop', guard_q=q)
    if cell == 'oracle':
        return dict(BASE_OV, guard_mode='oracle')
    raise ValueError(cell)


def stage_train(dry=False):
    from src.agents.pcrl_agent import PCRLAgent
    from src.experiments.v3_main import _release
    g = C.git_info() if dry else P.require_src()
    for s in (C.RL_SEEDS[:1] if dry else C.RL_SEEDS):
        for cell in ('K1', 'oracle'):
            d = R.rl_dir(cell, s) if not dry else os.path.join(C.RL_OUT_DIR, '_dry', f'O1b_{cell}_seed{s}')
            if not dry and os.path.exists(os.path.join(d, 'model.zip')):
                print(f'  {cell} seed {s}: DA CO', flush=True)
                continue
            ov = train_overrides(cell, dry)
            t0 = time.time()
            ag = PCRLAgent(algorithm=TRAIN['algorithm'], physics_weight=TRAIN['physics_weight'], safety_projection=True, w_ls=TRAIN['w_ls'],
                           version=TRAIN['version'], env_overrides=ov)
            ag.train(total_timesteps=2000 if dry else TRAIN['timesteps'], n_envs=TRAIN['n_envs'], eval_freq=0, seed=s, log_dir=d,
                     model_save_path=os.path.join(d, 'model'), progress_bar=False)
            P._json(os.path.join(d, 'p5_train.json'), {'cell': cell, 'seed': s, 'overrides': ov, 'train': TRAIN, **g, 'giay': time.time() - t0})
            print(f'  {cell} seed {s}: {time.time() - t0:.0f} s', flush=True)
            _release(ag)
            if dry:
                return


def stage_k1():
    g = P.require_src()
    days = C.days_cal()
    for sc in C.SCENARIOS:
        q0 = P.load_k0(sc)
        for s in C.RL_SEEDS:
            path = os.path.join(CAL_RL, sc, f'K1_rl_seed{s}.json')
            if os.path.exists(path):
                continue
            it = {'k': 0}

            def run_fn(q, s=s, sc=sc, it=it):
                it['k'] += 1
                t0 = time.time()
                _a, _p, lg, _ = R.run_days('rl', sc, 'K1', days, q=q, rl_seed=s, rl_cell='K1')
                os.makedirs(os.path.join(CAL_RL, sc), exist_ok=True)
                np.savez_compressed(os.path.join(CAL_RL, sc, f'rl_seed{s}_K1_vong{it["k"]}.npz'), **lg)
                c = K.calibrate(lg)
                print(f'  {sc} seed {s} vong {it["k"]}: {time.time() - t0:.0f} s | xa n {c["dis"]["n"]} / {c["dis"]["n_ngay"]} ngay | nap n {c["chg"]["n"]}', flush=True)
                return lg
            q, info = K.k1_iterate(run_fn, q0)
            P._json(path, {'kich_ban': sc, 'seed': s, 'q0_K0': q0, 'q': P._q_json(q), **info, **g})
            print(f'  K1 RL {sc} seed {s}: {P._q_json(q)} | hoi tu {info["hoi_tu"]} ({info["so_vong"]} vong)', flush=True)


def stage_chot():
    g = P.require_src()
    for sc in C.SCENARIOS:
        path = os.path.join(CAL_RL, sc, 'q_chot_rl.json')
        if os.path.exists(path):
            raise SystemExit(f'TU CHOI: {path} da khoa')
        own, logs = {}, []
        for s in C.RL_SEEDS:
            info = json.load(open(os.path.join(CAL_RL, sc, f'K1_rl_seed{s}.json'), encoding='utf-8'))
            own[s] = info['chuoi'][-1]['hieu_chuan']
            logs.append(dict(np.load(os.path.join(CAL_RL, sc, f'rl_seed{s}_K1_vong{info["so_vong"]}.npz'))))
        pooled = K.calibrate(K.concat(logs))
        out = {}
        for s in C.RL_SEEDS:
            q, src = K.resolve_q(own[s], pooled)
            if q['dis'] is None:
                q['dis'], src['dis'] = (pooled['dis']['q'], 'gop_seed') if pooled['dis']['du_mau'] else (None, 'khong_du_mau')
            out[str(s)] = {'q': P._q_json(q), 'nguon': src}
        P._json(path, {'kich_ban': sc, 'K1_theo_seed': out, 'gop_seed': pooled, **g})
        print(sc, json.dumps({k: v['q'] for k, v in out.items()}))


def stage_kiem():
    g = P.require_src()
    days = C.days_test()
    for sc in C.SCENARIOS:
        chot = json.load(open(os.path.join(CAL_RL, sc, 'q_chot_rl.json'), encoding='utf-8'))
        ch_det = json.load(open(os.path.join(P.CAL_DIR, sc, 'q_chot.json'), encoding='utf-8'))
        aci = dict(np.load(os.path.join(P.CAL_DIR, sc, 'aci_scores.npz')))
        for s in C.RL_SEEDS:
            for guard, cell in RL_GUARDS_TEST.items():
                base = os.path.join(TEST_RL, sc, f'rl_{guard}_seed{s}')
                if os.path.exists(base + '.json'):
                    continue
                q = chot['K1_theo_seed'][str(s)]['q'] if guard == 'K1' else (ch_det['K0'] if guard == 'K0' else None)
                t0 = time.time()
                agg, per_day, lg, st = R.run_days('rl', sc, guard, days, q=q, aci_scores=aci if guard == 'K2' else None, rl_seed=s,
                                                  rl_cell=cell, snap_every=C.P1.SNAPSHOT_EVERY_STEPS)
                os.makedirs(os.path.dirname(base), exist_ok=True)
                np.savez_compressed(base + '.npz', **lg)
                P._json(base + '.json', {'kich_ban': sc, 'bo_dieu_khien': 'rl', 'lan_can': guard, 'checkpoint': cell, 'seed': s, 'ngay': days,
                                         'q': q, 'aci_cuoi': st, 'aggregate': agg, 'per_day': per_day, **g, 'giay': time.time() - t0})
                r, n = K.infeasible_rate(lg, 'dis')
                print(f'  rl {sc} {guard} seed {s}: {time.time() - t0:.0f} s | khong kha thi xa {r:.3f} (n {n}) | chan thua xa '
                      f"{K.overblock(lg, 'dis')['kWh_ngay']:.1f} kWh/ngay | chi phi {agg['total_cost_adj']['mean']:.0f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=('q_train', 'train', 'k1', 'chot', 'kiem'))
    ap.add_argument('--dry', action='store_true')
    a = ap.parse_args()
    {'q_train': stage_q_train, 'train': lambda: stage_train(a.dry), 'k1': stage_k1, 'chot': stage_chot, 'kiem': stage_kiem}[a.stage]()


if __name__ == '__main__':
    main()
