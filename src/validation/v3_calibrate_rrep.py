"""Hieu chuan sai so dai dien R_rep cua mo hinh do (cong 1 v3."""
import json
import os
import subprocess

import numpy as np

from src.agents.env_config import make_train_env_config
from src.environment.pcm_env import PCMStorageEnv
from src.evaluate import make_rulebased_policy
from src.experiments.exp1_residual import excitation_policy
import argparse

from src.estimation.estimator import block_weights, interp_weights, nominal_from_env
from src.estimation.reduced_be import ReducedModelBE
from src.estimation.sensors import DEFAULT_SENSORS

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, 'results', 'v3', 'offline', 'r_rep_calibration.json')
LOAD = 'hcm'
N_DAYS = 60
EXCITATION_SEED = 1000
SOC_PLANT0 = 0.5


def run(policy_name, load=LOAD, meas='interp'):
    env = PCMStorageEnv(make_train_env_config(domain_randomization=False, load_scenario=load))
    m = ReducedModelBE.from_config(nominal_from_env(env))
    nodes = np.array(DEFAULT_SENSORS['pcm_nodes'])
    W = interp_weights(nodes, m) if meas == 'interp' else block_weights(nodes, m)
    pol = make_rulebased_policy() if policy_name == 'rulebased' \
        else excitation_policy(np.random.default_rng(EXCITATION_SEED))
    E = []
    for day in range(N_DAYS):
        if day == 0:
            obs, info = env.reset(seed=day, options={'day': day, 'SoC_init': SOC_PLANT0})
        else:
            H, mt = env.pcm.H.copy(), env.pcm.hysteresis.melting.copy()
            obs, info = env.reset(seed=day, options={'day': day})
            pcm = env.pcm
            pcm.H = H
            pcm.hysteresis.melting[:] = mt
            Tc = pcm.hysteresis.center()
            pcm.phase_fraction = pcm._get_phase_fraction(H, Tc)
            pcm.T = pcm._H_to_T(H, Tc)
            obs = env._get_obs()
        done = False
        while not done:
            a = float(np.clip(pol(env, obs, info), -1, 1))
            obs, _, term, trunc, info = env.step(np.array([a]))
            done = term or trunc
            Hc = np.array([env.pcm.H[b].mean() for b in m._blocks])
            mtc = np.array([env.pcm.hysteresis.melting[b].any() for b in m._blocks])
            E.append(W @ m.H_to_T(Hc, mtc) - env.pcm.T[nodes])
    E = np.array(E)
    return {'mse': np.mean(E ** 2, axis=0).tolist(), 'rms': np.sqrt(np.mean(E ** 2, axis=0)).tolist(),
            'max_abs': np.max(np.abs(E), axis=0).tolist(), 'so_buoc': int(len(E))}


def calibrate(load=LOAD, meas='interp'):
    """R_rep (degC^2) moi cam bien = lon hon trong hai chinh sach cua trung binh binh phuong."""
    res = {k: run(k, load, meas) for k in ('rulebased', 'excitation')}
    return np.maximum(res['rulebased']['mse'], res['excitation']['mse']), res


def main():
    ap = argparse.ArgumentParser()
    ap.parse_args()
    r_rep, res = calibrate()
    git = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    out = {'load_scenario': LOAD, 'n_days': N_DAYS, 'nodes': list(DEFAULT_SENSORS['pcm_nodes']),
           'R_rep_degC2': r_rep.tolist(), 'R_rep_rms_degC': np.sqrt(r_rep).tolist(), 'theo_chinh_sach': res,
           'git_hash': git}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('R_rep rms (degC):', np.round(np.sqrt(r_rep), 3), '->', OUT)


if __name__ == '__main__':
    main()
