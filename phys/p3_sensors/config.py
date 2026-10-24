"""Hang so giao thuc P3. Hinh hoc, R1, nhan, tap du lieu lay NGUYEN tu P1/P2."""
import glob
import hashlib
import json
import os

from phys.p1_sop import config as P1
from phys.p2_map import config as P2

ROOT = P1.ROOT
PROTOCOL_DOC = os.path.join(ROOT, 'docs', 'phys', 'P3_cam_bien.md')
OUT_DIR = os.path.join(ROOT, 'results', 'phys', 'P3')

DEFAULT = (0, 3, 5, 15, 29)
SETS = ((0,), (2,), (5,), (15,),
        (0, 5), (2, 5), (0, 15), (15, 29),
        (0, 3, 5), (0, 5, 15), (0, 2, 5), (10, 15, 20),
        (0, 3, 5, 15), (0, 5, 15, 29), (0, 1, 3, 5),
        DEFAULT, (0, 1, 2, 3, 5),
        (0, 1, 2, 3, 4, 5), (0, 3, 5, 10, 15, 29))
CLASS_MAIN = 'A'
CLASS_EXTRA = {'AA': ((0,), (0, 5), (0, 3, 5), DEFAULT), 'B': ((0,), (0, 5), (0, 3, 5), DEFAULT)}
PT100_TOL = {'AA': (0.10, 0.0017), 'A': (0.15, 0.002), 'B': (0.30, 0.005)}
HX_NODES = tuple(range(P1.N_HX))
SEEDS_MAIN = (0, 1, 2, 3, 4)
SEEDS_OTHER = (0, 1, 2)
FIXED_MAIN = ((0, 5), (0, 3, 5), DEFAULT)
FAULTS = ('bias_am', 'bias_duong', 'mat')
FAULT_K = 0.5

UKF_PRIOR_SOC = 0.5
CONVERGED_H = 2.0
RREP_LOAD, RREP_DAYS, RREP_EXC_SEED, RREP_SOC0 = 'hcm', 60, 1000, 0.5
H_F_MAIN = P2.H_F_MAIN
EPS_P = P1.EPS_P
P_MAX = P1.P_MAX
UA_HX = P1.UA_HX
FORCED_POLICY = 'cuong_buc'

P3A_MAX_N = 3
P3A_CI_UP = 1.5
P3A_FRAC = 0.05
P3B_RATIO = 2.0
P3D_FRAC = 0.05
N_BOOT = 2000
BOOT_SEED = 20261017

DATA_KEYS = ('SETS', 'CLASS_EXTRA', 'PT100_TOL', 'SEEDS_MAIN', 'SEEDS_OTHER', 'FAULTS', 'FAULT_K', 'UKF_PRIOR_SOC',
             'RREP_LOAD', 'RREP_DAYS', 'RREP_EXC_SEED', 'RREP_SOC0')


def data_fingerprint():
    """Du lieu P3 (quy dao phat lai + lan chay uoc luong) = du lieu P1/P2 + replay.py + estimate.py + hang so tren."""
    d = {k: globals()[k] for k in DATA_KEYS}
    d['P1'] = P1.data_fingerprint()
    d['P2'] = P2.data_fingerprint()
    h = hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode())
    for f in ('replay.py', 'estimate.py'):
        h.update(open(os.path.join(os.path.dirname(__file__), f), 'rb').read().replace(b'\r\n', b'\n'))
    return h.hexdigest()[:16]


def fingerprint():
    d = {k: v for k, v in globals().items() if k.isupper() and isinstance(v, (int, float, str, tuple, dict)) and k != 'ROOT'}
    h = hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode())
    for f in [PROTOCOL_DOC] + sorted(glob.glob(os.path.join(os.path.dirname(__file__), '*.py'))):
        h.update(open(f, 'rb').read().replace(b'\r\n', b'\n'))
    return h.hexdigest()[:16]


def set_key(nodes, cls=CLASS_MAIN, fault=None, seed=None, est=None):
    k = 'n' + '-'.join(str(x) for x in nodes) + f'_{cls}'
    if fault:
        k += f'_{fault}'
    if est:
        k += f'_{est}'
    if seed is not None:
        k += f'_s{seed}'
    return k


git_info = P1.git_info
require_frozen_src = P1.require_frozen_src
