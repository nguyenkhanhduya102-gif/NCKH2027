"""Cong 3b v3 — innovation UKF co KE THUA kha nang phat hien cua phan du oracle khong."""
import gc
import json
import os
import subprocess
import time

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from src.agents.env_config import make_train_env_config
from src.environment.pcm_env import PCMStorageEnv
from src.estimation.estimator import nominal_from_env
from src.estimation.sensors import SensorSuite
from src.evaluate import make_model_policy
from src.validation.v3_gate1_estimator import load_rrep, make_estimator
from src.validation.v3_gate3_offline import day_split, policies

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, 'results', 'v3', 'offline', 'innovation_gate.json')
SENSOR_CKPT = os.path.join(ROOT, 'results', 'v3', 'o1_sensor')
I1_AUC, I4_AUC, LEAD = 0.70, 0.60, 30
N_BOOT, BOOT_SEED = 2000, 20261013
H_NOM = 30000.0
MISMATCH = (0.5, 2.0)


def part_a(hold_days):
    """I1-I3: chinh sach giu ngoai cua cong 3, plant danh dinh."""
    rows = []
    for pidx, (name, act, safety) in enumerate(policies('hold')):
        env = PCMStorageEnv(make_train_env_config(domain_randomization=False, safety_projection=safety))
        env.b1_kappa = None
        for day in hold_days:
            rng = np.random.default_rng(np.random.SeedSequence([day, 0x50C]))
            obs, info = env.reset(seed=day, options={'day': day, 'SoC_init': float(rng.uniform(0.05, 0.95))})
            sens = SensorSuite(int(np.random.SeedSequence([pidx + 100, day]).generate_state(1)[0]))
            est = make_estimator(nominal_from_env(env), sens)
            est.reset(0.5)
            est.observe(sens.read_pcm(env.pcm.T[list(sens.nodes)]))
            env._est = est
            done = False
            while not done:
                d = float(np.sqrt(est.last_innov['d2'])) if est.last_innov is not None else np.nan
                f = est.features()
                lim_hat = PCMStorageEnv._projection_limits_est(env)
                lim = env._projection_limits()
                b_hat = (0.0 if lim_hat[2] else -min(1.0, lim_hat[1]), min(1.0, lim_hat[0]))
                b = (0.0 if lim[2] else -min(1.0, lim[1]), min(1.0, lim[0]))
                fr = env.pcm.phase_fraction[:env.n_hx]
                rows.append((day, d, float(np.any((fr > 0) & (fr < 1))),
                             abs(f['P_phys_dis'] - env.P_phys_max('discharge')) + abs(f['P_phys_chg'] - env.P_phys_max('charge')),
                             abs(b_hat[0] - b[0]) + abs(b_hat[1] - b[1])))
                a = float(np.clip(act(env, obs, info), -1, 1))
                qc, qd = env.Q_charge_J, env.Q_discharge_J
                obs, _, te, tr, info = env.step(np.array([a]))
                done = te or tr
                P = ((env.Q_discharge_J - qd) - (env.Q_charge_J - qc)) / env.dt / 1000.0
                est.step(sens.read_pcm(env.pcm.T[list(sens.nodes)]), sens.read_power(P), env.dt)
        print(f'  A {name} xong', flush=True)
    return np.array(rows)


def part_b(hold_days):
    """I4: checkpoint O0-cam bien, plant lech, lan can B0 tu trang thai uoc luong."""
    from src.agents.pcrl_agent import PCRLAgent
    rows = []
    for s in (101, 102, 103, 104, 105):
        d0 = os.path.join(SENSOR_CKPT, f'O0_seed{s}')
        ag = PCRLAgent(algorithm='SAC', physics_weight=0.0, safety_projection=True, version='v2',
                       env_overrides={'obs_sensor': 'O0'})
        ag.load(os.path.join(d0, 'model.zip'), os.path.join(d0, 'vec_normalize.pkl'))
        try:
            ag.model.replay_buffer = None
        except Exception:
            pass
        act = make_model_policy(ag.model, ag.vec_env)
        for k in MISMATCH:
            env = PCMStorageEnv(make_train_env_config(domain_randomization=False, safety_projection=True, obs_sensor='O0',
                                                      h_eff=H_NOM * k, sensor_nominal_h_eff=H_NOM))
            for day in hold_days:
                obs, info = env.reset(seed=day, options={'day': day})
                ep_d, ep_v = [], []
                done = False
                while not done:
                    inn = env._est.last_innov
                    ep_d.append(float(np.sqrt(inn['d2'])) if inn is not None else np.nan)
                    before = env._ptol['dis'][0] + env._ptol['chg'][0]
                    a = float(np.clip(act(env, obs, info), -1, 1))
                    obs, _, te, tr, info = env.step(np.array([a]))
                    done = te or tr
                    ep_v.append(float(env._ptol['dis'][0] + env._ptol['chg'][0] > before))
                v = np.array(ep_v)
                for t in range(len(v)):
                    fut = v[t + 1:t + 1 + LEAD]
                    rows.append((s * 10000 + int(k * 10) * 1000 + day, ep_d[t], float(fut.any()) if fut.size else np.nan))
        print(f'  B O0 seed {s} xong', flush=True)
        del ag
        gc.collect()
    return np.array(rows)


def _boot(groups, fn):
    rng = np.random.default_rng(BOOT_SEED)
    ug = np.unique(groups)
    idx = {g: np.nonzero(groups == g)[0] for g in ug}
    vals = []
    for _ in range(N_BOOT):
        pick = rng.choice(ug, size=ug.size, replace=True)
        sel = np.concatenate([idx[g] for g in pick])
        try:
            vals.append(fn(sel))
        except ValueError:
            continue
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def main():
    git = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(['git', 'status', '--porcelain', '--', 'src'], cwd=ROOT, capture_output=True,
                                text=True).stdout.strip())
    t0 = time.time()
    _fit, hold = day_split()
    A = part_a(hold)
    A = A[np.isfinite(A[:, 1])]
    gA, dA = A[:, 0], A[:, 1]
    auc1 = lambda i: roc_auc_score(A[i, 2], dA[i])
    rho2 = lambda i: spearmanr(dA[i], A[i, 3])[0]
    rho3 = lambda i: spearmanr(dA[i], A[i, 4])[0]
    B = part_b(hold)
    B = B[np.isfinite(B[:, 1]) & np.isfinite(B[:, 2])]
    gB = B[:, 0]
    auc4 = lambda i: roc_auc_score(B[i, 2], B[i, 1])
    allA, allB = np.arange(len(A)), np.arange(len(B))
    res = {'git_hash': git, 'src_dirty': dirty, 'nguong': {'I1_AUC': I1_AUC, 'I4_AUC': I4_AUC, 'lead_steps': LEAD},
           'so_buoc': {'A': int(len(A)), 'B': int(len(B))}, 'ty_le_mat_pha_A': float(A[:, 2].mean()),
           'ty_le_co_vi_pham_B': float(B[:, 2].mean())}
    res['I1'] = {'AUC': float(auc1(allA)), 'ci95': _boot(gA, auc1)}
    res['I2'] = {'rho': float(rho2(allA)), 'ci95': _boot(gA, rho2)}
    res['I3'] = {'rho': float(rho3(allA)), 'ci95': _boot(gA, rho3)}
    res['I4'] = {'AUC': float(auc4(allB)), 'ci95': _boot(gB, auc4)} if 0 < B[:, 2].mean() < 1 else \
        {'AUC': None, 'ly_do': 'khong co / toan bo buoc co vi pham — khong tinh duoc'}
    i1 = res['I1']['AUC'] >= I1_AUC and res['I1']['ci95'][0] > 0.5
    i2 = res['I2']['ci95'][0] > 0
    i3 = res['I3']['ci95'][0] > 0
    i4 = res['I4']['AUC'] is not None and res['I4']['AUC'] >= I4_AUC and res['I4']['ci95'][0] > 0.5
    res['dat'] = {'I1': bool(i1), 'I2': bool(i2), 'I3': bool(i3), 'I4': bool(i4)}
    res['H3b_pass'] = bool(i1 and (i2 or i3) and i4)
    res['phan_du_oracle_Exp1_AUC'] = 0.978
    res['thoi_gian_s'] = round(time.time() - t0)
    for k in ('I1', 'I2', 'I3', 'I4'):
        print(f'  {k}: {res[k]} -> {res["dat"][k]}')
    print('CONG 3b:', 'DAT' if res['H3b_pass'] else 'TRUOT -> dung H3b')
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=float)


if __name__ == '__main__':
    main()
