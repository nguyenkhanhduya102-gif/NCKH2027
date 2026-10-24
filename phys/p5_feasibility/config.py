"""Hang so giao thuc P5;. Hinh hoc, P_max, eps_P lay NGUYEN tu P1."""
import glob
import hashlib
import json
import os

import numpy as np

from phys.p1_sop import config as P1

ROOT = P1.ROOT
PROTOCOL_DOC = os.path.join(ROOT, 'docs', 'phys', 'P5_lop_kha_thi.md')
OUT_DIR = os.path.join(ROOT, 'results', 'phys', 'P5')
RL_OUT_DIR = os.path.join(ROOT, 'results', 'v3', 'p5')
SRC_TAG = 'pcrl-v3-p5-e2'

A_TOTAL = P1.A_TOTAL
UA_DIR_W_M2K = {'dis': 180.2, 'chg': 260.1}
UA_DIR = {d: v * A_TOTAL / 1000.0 for d, v in UA_DIR_W_M2K.items()}
PLANT_HF = 1000.0
P_MAX = P1.P_MAX
EPS_P = P1.EPS_P
T_RETURN, T_CHILLER = P1.T_RETURN, P1.T_CHILLER
N_HX = P1.N_HX
BIND_FACTOR = P1.BIND_FACTOR
DIRS = ('dis', 'chg')

ALPHA = 0.05
ALPHAS = (0.05, 0.01)
K1_TOL_KW = 1.0
K1_MAX_ITER = 3
ACI_GAMMA = 0.005
N_MIN_BIND = 300
N_MIN_DAYS = 10
ACTION_DEADBAND = 0.01

SCENARIOS = {'S1': {}, 'S2a': {'hx_area_scale': 0.5}, 'S2b': {'hx_area_scale': 0.35},
             'S3': {'load_scenario': 'hanoi_overload_130'}}
CONTROLLERS = ('rulebased', 'spreading', 'mpc', 'rl')
DET_CONTROLLERS = ('rulebased', 'spreading', 'mpc')
GUARDS = ('UA', 'tang', 'K0', 'K1', 'K2', 'oracle')
DET_OBS_SENSOR = 'O0'
RL_CKPT = os.path.join(ROOT, 'results', 'v3', 'exp2', 'O1B0_seed{seed}')
RL_SEEDS = tuple(range(10))

LOAD = 'hanoi'
DAY_SEED = 20261018
N_DAYS_TEST = 28
N_DAYS_CAL = 28
N_DAYS_CAL_EXT = 14
N_CAL_EXT_MAX = 2


def excluded_days():
    from src.evaluate import EVAL_DAYS, SERVICE_TUNING_DAYS
    from phys.p1_sop.states import days_for
    from phys.p2_map.data import days_test as p2_test
    dev = set(days_for('dev', 'danang')) | set(days_for('dev', 'hcm'))
    return sorted(set(EVAL_DAYS) | set(SERVICE_TUNING_DAYS) | set(p2_test()) | dev)


def day_pool():
    ex = set(excluded_days())
    return [d for d in range(365) if d not in ex]


def days_test():
    rng = np.random.default_rng(np.random.SeedSequence([DAY_SEED, 2]))
    return sorted(int(d) for d in rng.choice(day_pool(), size=N_DAYS_TEST, replace=False))


def days_cal(n_ext=0):
    """28 ngay hieu chuan + n_ext khoi 14 ngay rut TIEP cung dong ngau nhien (muc 11), ngoai tap kiem P5."""
    if not 0 <= n_ext <= N_CAL_EXT_MAX:
        raise ValueError(n_ext)
    test = set(days_test())
    rest = [d for d in day_pool() if d not in test]
    perm = np.random.default_rng(np.random.SeedSequence([DAY_SEED, 1])).permutation(rest)
    return sorted(int(d) for d in perm[:N_DAYS_CAL + n_ext * N_DAYS_CAL_EXT])


def fingerprint():
    d = {k: v for k, v in globals().items() if k.isupper() and isinstance(v, (int, float, str, tuple, dict)) and k != 'ROOT'
         and not k.endswith('_DIR') and k not in ('PROTOCOL_DOC', 'RL_CKPT')}
    h = hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode())
    for f in [PROTOCOL_DOC] + sorted(glob.glob(os.path.join(os.path.dirname(__file__), '*.py'))):
        h.update(open(f, 'rb').read().replace(b'\r\n', b'\n'))
    return h.hexdigest()[:16]


git_info = P1.git_info
