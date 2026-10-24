"""Nguong B1: d* = phan vi 95 % thuc nghiem cua innovation chuan hoa d_t; 02b B5)."""
import json
import os
import subprocess

import numpy as np

from src.agents.env_config import make_train_env_config
from src.environment.pcm_env import PCMStorageEnv
from src.estimation.estimator import nominal_from_env
from src.estimation.sensors import SensorSuite
from src.validation.v3_gate1_estimator import _policy, _step, make_estimator

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, 'results', 'v3', 'offline', 'b1_threshold.json')
LOAD, DAYS, Q = 'danang', list(range(150, 210)), 95.0


def run(policy):
    env = PCMStorageEnv(make_train_env_config(domain_randomization=False, load_scenario=LOAD))
    sens = SensorSuite(0)
    est = make_estimator(nominal_from_env(env), sens)
    pol = _policy(policy)
    d = []
    for day in DAYS:
        obs, info = env.reset(seed=day, options={'day': day})
        est.reset(0.5)
        done = False
        while not done:
            a = float(np.clip(pol(env, obs, info), -1, 1))
            P, obs, info, done = _step(env, a)
            inn = est.step(sens.read_pcm(env.pcm.T[sens.nodes]), sens.read_power(P), env.dt)
            d.append(float(np.sqrt(inn['d2'])))
    return np.array(d)


def main():
    ds = {p: run(p) for p in ('rulebased', 'excitation')}
    allv = np.concatenate(list(ds.values()))
    git = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    out = {'load': LOAD, 'days': DAYS, 'quantile': Q, 'd_star': float(np.percentile(allv, Q)),
           'theo_chinh_sach': {p: float(np.percentile(v, Q)) for p, v in ds.items()},
           'chi2_95_sqrt_tham_chieu': float(np.sqrt(11.0705)), 'so_buoc': int(allv.size), 'git_hash': git}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('d* =', round(out['d_star'], 3), out['theo_chinh_sach'], '| sqrt(chi2_5,0.95) =', round(out['chi2_95_sqrt_tham_chieu'], 3))


if __name__ == '__main__':
    main()
