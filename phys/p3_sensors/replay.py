"""Ghi lai quy dao de phat lai cho bo cam bien (de xuat P3 muc 4)."""
import json
import os
import time

import numpy as np

from phys.p1_sop import config as P1
from phys.p1_sop.states import days_for, make_env_and_policy
from phys.p2_map.data import days_test

from . import config as C


def plan(split):
    """[(load, policy, days)] dung thu tu sinh state_id cua P1 (dev: tai ngoai, chinh sach trong) / P2 (test: mot tai)."""
    if split == 'dev':
        return [(load, p, days_for('dev', load)) for load in P1.LOADS_DEV for p in P1.POLICIES]
    return [(C.P2.LOAD_TEST, p, days_test()) for p in P1.POLICIES]


def states_path(split):
    return os.path.join(P1.OUT_DIR, 'dev') if split == 'dev' else os.path.join(C.P2.OUT_DIR, 'test')


def record(split, max_episodes=None, check=True):
    """Tra ve dict mang: T (n_buoc, 30), P_kW (n_buoc), ep (n_buoc), T0 (n_ep, 30), snap_step (n_anh), snap_state (n_anh)."""
    H_ref = np.load(os.path.join(states_path(split), 'states.npz'))['H'] if check else None
    T_all, P_all, ep_all, T0, ep_meta = [], [], [], [], []
    snap_step, snap_state, snap_hour = [], [], []
    sid, n_ep, mism, max_abs, t0 = 0, 0, 0, 0.0, time.time()
    for load, pol, days in plan(split):
        env, act, keep = make_env_and_policy(pol, load)
        for day in days:
            if max_episodes is not None and n_ep >= max_episodes:
                break
            obs, info = env.reset(seed=day, options={'day': day})
            T0.append(env.pcm.T.copy())
            ep_meta.append({'load': load, 'policy': pol, 'day': int(day)})
            done = False
            while not done:
                a = float(np.clip(act(env, obs, info), -1.0, 1.0))
                qc, qd = env.Q_charge_J, env.Q_discharge_J
                obs, _r, term, trunc, info = env.step(np.array([a], dtype=np.float32))
                done = bool(term or trunc)
                T_all.append(env.pcm.T.copy())
                P_all.append(((env.Q_discharge_J - qd) - (env.Q_charge_J - qc)) / env.dt / 1000.0)
                ep_all.append(n_ep)
                if env.step_count % P1.SNAPSHOT_EVERY_STEPS == 0:
                    if check:
                        ok = np.array_equal(env.pcm.H, H_ref[sid])
                        mism += int(not ok)
                        max_abs = max(max_abs, float(np.max(np.abs(env.pcm.H - H_ref[sid]))))
                    snap_step.append(len(T_all) - 1)
                    snap_state.append(sid)
                    snap_hour.append(env.step_count * env.dt / 3600.0)
                    sid += 1
            n_ep += 1
        del env, act, keep
        print(f'  {load} {pol:14s} xong ({time.time() - t0:.0f} s, {sid} anh chup, lech {mism})', flush=True)
        if max_episodes is not None and n_ep >= max_episodes:
            break
    out = {'T': np.array(T_all), 'P_kW': np.array(P_all), 'ep': np.array(ep_all, dtype=int), 'T0': np.array(T0),
           'snap_step': np.array(snap_step, dtype=int), 'snap_state': np.array(snap_state, dtype=int),
           'snap_hour': np.array(snap_hour), 'dt': float(P1.DT_CTRL)}
    chk = {'n_anh_chup': sid, 'n_lech_tung_bit': mism, 'max_abs_lech_H': max_abs, 'ok': (mism == 0) if check else None,
           'episodes': ep_meta}
    return out, chk


def save(split):
    C.require_frozen_src()
    rec, chk = record(split)
    if not chk['ok']:
        raise SystemExit(f"TU CHOI: phat lai KHONG tai lap trang thai {split} tung bit ({chk['n_lech_tung_bit']} anh chup lech, "
                         f"max {chk['max_abs_lech_H']:.3e}) — dung P3, bao Duy")
    d = os.path.join(C.OUT_DIR, split)
    os.makedirs(d, exist_ok=True)
    np.savez_compressed(os.path.join(d, 'replay.npz'), **rec)
    json.dump({'split': split, 'p3_data_fingerprint': C.data_fingerprint(), **C.git_info(), 'kiem_tai_lap': chk},
              open(os.path.join(d, 'replay.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(f"Ghi {d}/replay.npz: {len(rec['T'])} buoc, {chk['n_anh_chup']} anh chup, tai lap tung bit: {chk['ok']}")


def load(split):
    d = os.path.join(C.OUT_DIR, split)
    meta = json.load(open(os.path.join(d, 'replay.json'), encoding='utf-8'))
    if meta['p3_data_fingerprint'] != C.data_fingerprint():
        raise SystemExit(f"TU CHOI: replay {split} sinh voi dau tay du lieu {meta['p3_data_fingerprint']} != {C.data_fingerprint()}")
    z = np.load(os.path.join(d, 'replay.npz'))
    return {k: z[k] for k in z.files}, meta
