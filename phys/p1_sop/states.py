"""Sinh trang thai cho P1 (de xuat muc 4): chay env v3 1D (cau hinh dong bang, chi import) voi nhieu chinh sach."""
import argparse
import gc
import json
import os
import time

import numpy as np

from src.agents.env_config import make_train_env_config
from src.environment.pcm_env import PCMStorageEnv
from src.evaluate import (EVAL_DAYS, SERVICE_TUNING_DAYS, make_model_policy, make_rulebased_policy,
                          make_rulebased_spreading_policy)
from src.experiments.exp1_residual import excitation_policy

from . import config as C
from .reference import p_pred


def days_for(split, load):
    if split == 'test':
        return list(EVAL_DAYS)
    excl = set(EVAL_DAYS) | set(SERVICE_TUNING_DAYS)
    pool = [d for d in range(365) if d not in excl]
    rng = np.random.default_rng(np.random.SeedSequence([C.DEV_DAY_SEED, C.LOADS_DEV.index(load)]))
    return sorted(int(d) for d in rng.choice(pool, size=C.N_DAYS_DEV_PER_LOAD, replace=False))


def forced_cycle_policy():
    """Nap toi da 8 gio roi xa toi da den het ngay: day vung HX vao pha THUAN (ran / long), thu ma quy dao van hanh."""
    def act(env, obs, info):
        return -1.0 if env.step_count / env.steps_per_hour < 8.0 else 1.0
    return act


def make_env_and_policy(name, load):
    """Tra ve (env, act, giai_phong). Env rule-based: cau hinh huan luyen v3, khong ngau nhien mien, CO phep chieu."""
    if name.startswith('ckpt_'):
        from stable_baselines3 import SAC
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
        d = C.CKPT_DIRS[name]
        cfg = json.load(open(os.path.join(d, 'model.config.json'), encoding='utf-8'))['env_config_eval']
        cfg = dict(cfg, load_scenario=load, domain_randomization=False)
        env = PCMStorageEnv(cfg)
        model = SAC.load(os.path.join(d, 'model.zip'))
        try:
            model.replay_buffer = None
        except Exception:
            pass
        vn = VecNormalize.load(os.path.join(d, 'vec_normalize.pkl'), DummyVecEnv([lambda: PCMStorageEnv(cfg)]))
        vn.training, vn.norm_reward = False, False
        return env, make_model_policy(model, vn), (model, vn)
    env = PCMStorageEnv(make_train_env_config(domain_randomization=False, safety_projection=True, load_scenario=load))
    if name == 'rulebased':
        return env, make_rulebased_policy(), None
    if name == 'spreading':
        return env, make_rulebased_spreading_policy(), None
    if name == 'excitation':
        return env, excitation_policy(np.random.default_rng(C.EXCITATION_SEED)), None
    if name == 'cuong_buc':
        return env, forced_cycle_policy(), None
    raise ValueError(name)


def front_mm(f30):
    """Vi tri mat pha (f = 0,5) GAN TAM NHAT, mm tinh tu mat tam (nut 0 sat tam, tam nut i o (i + 0,5) dx)."""
    f = np.asarray(f30, dtype=float)
    dx = C.CELL / C.N_COARSE * 1e3
    side = f[0] >= 0.5
    for j in range(1, f.size):
        if (f[j] >= 0.5) != side:
            return float((j - 1 + 0.5 + (0.5 - f[j - 1]) / (f[j] - f[j - 1])) * dx)
    return float('nan')


def front_class(x_mm):
    if not np.isfinite(x_mm):
        return 'nhao_lan_rong'
    return 'gan' if x_mm < C.FRONT_SPLIT_MM else 'xa'


def labels(H30, T30, mel30, f30, hours_since_rev):
    """Nhan nhom — chi tu trang thai, KHONG tu P_true (muc 4)."""
    f_hx = float(np.mean(f30[:C.N_HX]))
    phase = 'ran' if f_hx < C.F_SOLID else ('long' if f_hx > C.F_LIQUID else 'mat_pha')
    out = f30[C.N_HX:]
    front_outside = bool(np.any((out > 0.0) & (out < 1.0)))
    branch = 'tan' if np.mean(mel30[:C.N_HX]) >= 0.5 else 'dong'
    supercooled = bool(phase == 'long' and float(np.mean(T30[:C.N_HX])) < 0.0)
    if supercooled:
        branch = 'qua_lanh'
    lo, hi = C.REVERSAL_BINS_H
    rev = ('<1h' if hours_since_rev < lo else ('1-4h' if hours_since_rev < hi else '>4h'))
    xf = front_mm(f30)
    return {'phase': phase, 'branch': branch, 'front_outside_hx': front_outside, 'since_rev': rev,
            'front_mm': xf, 'front_class': front_class(xf), 'f_hx': f_hx, 'soc': float(1.0 - np.mean(f30))}


def rollout(name, load, days, smoke=False):
    env, act, keep = make_env_and_policy(name, load)
    recs, H, T, MEL = [], [], [], []
    for day in days:
        obs, info = env.reset(seed=day, options={'day': day})
        last_dir, last_change_step, done = 0, 0, False
        while not done:
            a = float(np.clip(act(env, obs, info), -1.0, 1.0))
            obs, _r, term, trunc, info = env.step(np.array([a], dtype=np.float32))
            done = bool(term or trunc)
            q_hx = float(np.sum(env.last_Q_source[:C.N_HX]))
            d = 1 if q_hx > 1e-9 else (-1 if q_hx < -1e-9 else 0)
            if d != 0 and d != last_dir:
                if last_dir != 0:
                    last_change_step = env.step_count
                last_dir = d
            if env.step_count % C.SNAPSHOT_EVERY_STEPS == 0:
                pcm = env.pcm
                H30, T30 = pcm.H.copy(), pcm.T.copy()
                mel = pcm.hysteresis.melting.copy()
                hrs = (env.step_count - last_change_step) * env.dt / 3600.0 if last_dir != 0 else 99.0
                lab = labels(H30, T30, mel, pcm.phase_fraction.copy(), hrs)
                env_dis, env_chg = env.P_phys_max('discharge'), env.P_phys_max('charge')
                pd, pc = p_pred(T30, 'dis'), p_pred(T30, 'chg')
                if abs(env_dis - pd) > 1e-6 * max(1.0, pd) or abs(env_chg - pc) > 1e-6 * max(1.0, pc):
                    raise RuntimeError(f'p_pred lech env: {pd} vs {env_dis}, {pc} vs {env_chg}')
                recs.append({'load': load, 'policy': name, 'day': int(day), 'step': int(env.step_count),
                             'last_dir': int(last_dir), 'hours_since_rev': float(hrs),
                             'P_pred_dis': pd, 'P_pred_chg': pc, **lab})
                H.append(H30); T.append(T30); MEL.append(mel)
            if smoke and env.step_count >= 2 * C.SNAPSHOT_EVERY_STEPS:
                break
    del env, act, keep
    gc.collect()
    return recs, np.array(H), np.array(T), np.array(MEL)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', choices=('dev', 'test'), required=True)
    ap.add_argument('--smoke', action='store_true', help='1 ngay, 1 chinh sach, 2 anh chup; ghi vao _smoke/')
    a = ap.parse_args()
    loads = C.LOADS_DEV if a.split == 'dev' else (C.LOAD_TEST,)
    pols = ('rulebased',) if a.smoke else C.POLICIES
    if not a.smoke:
        g = C.require_frozen_src()
    else:
        g = C.git_info()
    out_dir = os.path.join(C.OUT_DIR, '_smoke' if a.smoke else a.split)
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    allrec, Hs, Ts, Ms = [], [], [], []
    for load in loads:
        days = days_for(a.split, load)[:1] if a.smoke else days_for(a.split, load)
        for p in pols:
            recs, H, T, M = rollout(p, load, days, smoke=a.smoke)
            allrec += recs; Hs.append(H); Ts.append(T); Ms.append(M)
            print(f'  {load:7s} {p:14s} {len(recs):5d} anh chup  ({time.time() - t0:.0f} s)', flush=True)
    for i, r in enumerate(allrec):
        r['state_id'] = i
    np.savez_compressed(os.path.join(out_dir, 'states.npz'), H=np.concatenate(Hs), T=np.concatenate(Ts),
                        melting=np.concatenate(Ms))
    meta = {'split': a.split, 'loads': list(loads), 'policies': list(pols), 'n_states': len(allrec),
            'days': {l: days_for(a.split, l) for l in loads}, 'fingerprint': C.fingerprint(), **g,
            'records': allrec}
    json.dump(meta, open(os.path.join(out_dir, 'states.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(f'Ghi {len(allrec)} trang thai -> {out_dir}')


if __name__ == '__main__':
    main()
