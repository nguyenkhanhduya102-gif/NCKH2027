"""Hang so giao thuc P2. Hinh hoc, R1 va nhan lay NGUYEN tu P1 (phys/p1_sop)."""
import glob
import hashlib
import json
import os

from phys.p1_sop import config as P1

ROOT = P1.ROOT
PROTOCOL_DOC = os.path.join(ROOT, 'docs', 'phys', 'P2_ban_do_SoC_SoP.md')
OUT_DIR = os.path.join(ROOT, 'results', 'phys', 'P2')
P1_DEV_DIR = os.path.join(P1.OUT_DIR, 'dev')

LOAD_TEST = 'hanoi'
N_DAYS_TEST = 28
TEST_DAY_SEED = 20261016
H_F_P2 = (1000.0, 500.0, float('inf'))
H_F_MAIN = 1000.0

BIND_FACTOR = P1.BIND_FACTOR
SOC_EDGES = tuple(round(0.05 + 0.05 * i, 2) for i in range(19))
MIN_BIN_N = 30
EPS_P = P1.EPS_P
P_MAX = P1.P_MAX
FORCED_POLICY = 'cuong_buc'

GROUPS = {
    'G0': ('soc',),
    'G1': ('T_hx', 'T_wall'),
    'G2': ('f_wall', 'f_hx'),
    'G3': ('n_mushy', 'n_mushy_hx', 'front_mm_f', 'front_nan', 'front_gan'),
    'G4': ('melt_frac_hx',),
    'G5': ('hours_since_rev', 'last_dir'),
}
GROUP_ORDER = ('G0', 'G1', 'G2', 'G3', 'G4', 'G5')

HGB_GRID = ({'max_iter': 200, 'learning_rate': 0.1, 'max_depth': 3},
            {'max_iter': 300, 'learning_rate': 0.05, 'max_depth': 5},
            {'max_iter': 500, 'learning_rate': 0.05, 'max_depth': None})
CV_FOLDS = 5
MODEL_SEED = 20261016

P2A_RMSE_DROP = 0.50
P2B_REL_MED, P2B_REL_P90 = 0.10, 0.20
P2B_EXTRA_DROP = 0.10
P2C_AUC_MAX = 0.75
N_BOOT = 2000
BOOT_SEED = 20261016

DATA_KEYS = ('LOAD_TEST', 'N_DAYS_TEST', 'TEST_DAY_SEED', 'H_F_P2')


def data_fingerprint():
    """Du lieu tap kiem P2 = trang thai + R1 sinh bang ma P1 (dau tay du lieu P1) + chon ngay P2 (data.py)."""
    d = {k: globals()[k] for k in DATA_KEYS}
    d['P1_data_fingerprint'] = P1.data_fingerprint()
    h = hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode())
    h.update(open(os.path.join(os.path.dirname(__file__), 'data.py'), 'rb').read().replace(b'\r\n', b'\n'))
    return h.hexdigest()[:16]


def fingerprint():
    d = {k: v for k, v in globals().items() if k.isupper() and isinstance(v, (int, float, str, tuple, dict)) and k != 'ROOT'}
    h = hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode())
    for f in [PROTOCOL_DOC] + sorted(glob.glob(os.path.join(os.path.dirname(__file__), '*.py'))):
        h.update(open(f, 'rb').read().replace(b'\r\n', b'\n'))
    return h.hexdigest()[:16]


git_info = P1.git_info
require_frozen_src = P1.require_frozen_src
