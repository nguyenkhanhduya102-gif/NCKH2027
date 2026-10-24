"""Hang so giao thuc P1 va hinh hoc cua be — MOT noi duy nhat."""
import glob
import hashlib
import json
import os
import subprocess

from src.agents.env_config import BASE_ENV

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROTOCOL_DOC = os.path.join(ROOT, 'docs', 'phys', 'P1_kiem_chung_SoP.md')
OUT_DIR = os.path.join(ROOT, 'results', 'phys', 'P1')
FLUENT_DIR = os.path.join(ROOT, 'data', 'ansys')
FROZEN_TAG = 'pcrl-v3-frozen'

CELL = float(BASE_ENV['cell_thickness'])
N_COARSE = int(BASE_ENV['pcm_nodes'])
HX_FRACTION = 0.2
N_HX = max(1, int(round(HX_FRACTION * N_COARSE)))
V_PCM = float(BASE_ENV['n_modules']) * float(BASE_ENV['module_volume'])
A_TOTAL = V_PCM / CELL
V_HX = V_PCM * N_HX / N_COARSE
H_EFF = float(BASE_ENV['h_eff'])
HX_AREA_SCALE = 1.0
UA_HX = H_EFF * V_HX * HX_AREA_SCALE
UA_PER_AREA = UA_HX / A_TOTAL
T_CHILLER, T_RETURN = -5.0, 7.0
P_MAX = {'dis': float(BASE_ENV['P_discharge_max']), 'chg': float(BASE_ENV['P_charge_max'])}
EPS_P = {'dis': 0.01 * P_MAX['dis'], 'chg': 0.01 * P_MAX['chg']}
T_HTF = {'dis': T_RETURN, 'chg': T_CHILLER}
DT_CTRL = float(BASE_ENV['dt'])

H_F_GRID = (float('inf'), 3000.0, 1000.0, 500.0)
H_F_CREDIBLE_MIN = 500.0
H_F_SOURCE = ('Neo: Carbonell et al. 2016, EuroSun, DOI 10.18086/eurosun.2016.03.01 — U tong tam phang trong be da 40-250 W/m2K '
              '=> h_f > 250. Chay tang giua hai tam: Nu = 7,54 (Shah & London 1978); k ethylene glycol 25 % khoi luong, -5 C '
              '= 0,477 W/mK (MEGlobal Ethylene Glycol Product Guide, Figure 9, da thuc A+BT+CT2 don vi Btu/h.ft.F) '
              '=> h_f tang 360-900 voi khe 2-5 mm; roi 1000-3000 chi la dai (Gioi han). Dai {500, 1000, 3000, inf}; 350 (can duoi chay tang) de lam do nhay sau.')
H_F_REF = 1000.0
N_FINE = 240
N_FINE_GRID = (120, 240, 480)
DT_SCHEDULE = (0.05,) * 20 + (0.25,) * 36 + (1.0,) * 110
N_FINE_3D = 240

LOADS_DEV = ('danang', 'hcm')
LOAD_TEST = 'hanoi'
SNAPSHOT_EVERY_STEPS = 15
POLICIES = ('rulebased', 'spreading', 'excitation', 'cuong_buc', 'ckpt_O0B0_s0', 'ckpt_O1B0_s0')
CKPT_DIRS = {'ckpt_O0B0_s0': os.path.join(ROOT, 'results', 'v3', 'exp2', 'O0B0_seed0'),
             'ckpt_O1B0_s0': os.path.join(ROOT, 'results', 'v3', 'exp2', 'O1B0_seed0')}
EXCITATION_SEED = 0
N_DAYS_DEV_PER_LOAD = 7
DEV_DAY_SEED = 20261015

F_SOLID, F_LIQUID = 0.02, 0.98
BIND_FACTOR = 1.5
FRONT_SPLIT_MM = 15.0
REVERSAL_BINS_H = (1.0, 4.0)

Q1_MED, Q1_P90 = 0.10, 0.20
Q2_MED_SAFE = 0.10
Q3_FRAC = 0.05
MIN_GROUP_N = 30
N_BOOT = 2000
BOOT_SEED = 20261015

UA_B_LOCK = {
    'khong_cuong_buc': {
        'inf': {'dis': 105.4934, 'chg': 162.1897},
        '3000': {'dis': 100.4685, 'chg': 150.5457},
        '1000': {'dis': 91.4923, 'chg': 132.0098},
        '500': {'dis': 80.3273, 'chg': 110.5510},
    },
    'co_cuong_buc': {
        'inf': {'dis': 105.4989, 'chg': 163.4593},
        '3000': {'dis': 100.4730, 'chg': 153.1200},
        '1000': {'dis': 91.4953, 'chg': 134.5011},
        '500': {'dis': 80.3290, 'chg': 112.6870},
    },
}

G1_TOL, G2_TOL, G3_TOL, G4_TOL = 0.05, 0.02, 0.05, 0.005
G1_T_MIN = 25.0


def git_info():
    def run(*a):
        return subprocess.run(['git', *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return {'git_hash': run('rev-parse', '--short', 'HEAD'),
            'src_dirty': bool(run('status', '--porcelain', '--', 'src')),
            'src_vs_frozen_tag': run('diff', '--stat', FROZEN_TAG, 'HEAD', '--', 'src') or 'trung'}


DATA_KEYS = ('CELL', 'N_COARSE', 'HX_FRACTION', 'N_HX', 'V_PCM', 'A_TOTAL', 'V_HX', 'H_EFF', 'HX_AREA_SCALE', 'UA_HX',
             'T_CHILLER', 'T_RETURN', 'P_MAX', 'T_HTF', 'DT_CTRL',
             'H_F_GRID', 'N_FINE', 'N_FINE_GRID', 'DT_SCHEDULE', 'N_FINE_3D',
             'LOADS_DEV', 'LOAD_TEST', 'SNAPSHOT_EVERY_STEPS', 'POLICIES', 'CKPT_DIRS', 'EXCITATION_SEED',
             'N_DAYS_DEV_PER_LOAD', 'DEV_DAY_SEED', 'F_SOLID', 'F_LIQUID', 'FRONT_SPLIT_MM', 'REVERSAL_BINS_H')
DATA_FILES = ('states.py', 'reference.py')
LEGACY_FP, LEGACY_COMMIT = 'e7d7844e2af560fa', '517d201'


def _data_dict(ns):
    return {k: (str(ns[k]) if k == 'CKPT_DIRS' else ns[k]) for k in DATA_KEYS}


def data_fingerprint():
    h = hashlib.sha256(json.dumps(_data_dict(globals()), sort_keys=True, default=str).encode())
    for f in DATA_FILES:
        h.update(open(os.path.join(os.path.dirname(__file__), f), 'rb').read().replace(b'\r\n', b'\n'))
    return h.hexdigest()[:16]


def legacy_data_ok():
    """Kiem qua git: states.py, reference.py trung commit LEGACY_COMMIT (ca HEAD lan cay lam viec) va DATA_KEYS khong doi."""
    def run(*a):
        return subprocess.run(['git', *a], cwd=ROOT, capture_output=True, text=True)
    files = [f'phys/p1_sop/{f}' for f in DATA_FILES]
    same_files = run('diff', '--quiet', LEGACY_COMMIT, '--', *files).returncode == 0
    old_src = run('show', f'{LEGACY_COMMIT}:phys/p1_sop/config.py').stdout
    ns = {'__file__': os.path.join(os.path.dirname(__file__), 'config.py'), '__name__': '_p1_config_legacy'}
    exec(compile(old_src, 'config@' + LEGACY_COMMIT, 'exec'), ns)
    same_keys = json.dumps(_data_dict(ns), sort_keys=True, default=str) == json.dumps(_data_dict(globals()), sort_keys=True,
                                                                                         default=str)
    return {'legacy_fingerprint': LEGACY_FP, 'legacy_commit': LEGACY_COMMIT, 'files_unchanged': same_files,
            'data_keys_unchanged': same_keys, 'ok': bool(same_files and same_keys)}


def check_data_fp(meta, what):
    """Du lieu hop le <=> data_fingerprint trung, HOAC du lieu cu (LEGACY_FP) va legacy_data_ok(). Tra ve ban ghi kiem."""
    if meta.get('data_fingerprint') == data_fingerprint():
        return {'data_fingerprint': data_fingerprint(), 'via': 'truc_tiep'}
    if meta.get('fingerprint') == fingerprint():
        return {'data_fingerprint': data_fingerprint(), 'via': 'dau_tay_toan_bo'}
    if meta.get('fingerprint') == LEGACY_FP:
        lg = legacy_data_ok()
        if lg['ok']:
            return {'data_fingerprint': data_fingerprint(), 'via': 'git_' + LEGACY_COMMIT, **lg}
        raise SystemExit(f'TU CHOI: {what} sinh voi ma cu va git khong xac nhan du lieu con hop le: {lg}')
    raise SystemExit(f"TU CHOI: {what} co dau tay du lieu {meta.get('data_fingerprint')} != {data_fingerprint()}")


def fingerprint():
    """Dau tay giao thuc: hang so HOA cua module nay + van ban giao thuc + ma phys/p1_sop."""
    d = {k: v for k, v in globals().items()
         if k.isupper() and isinstance(v, (int, float, str, tuple, dict)) and k not in ('ROOT', 'H_F_SOURCE')}
    h = hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode())
    files = [PROTOCOL_DOC] + sorted(glob.glob(os.path.join(os.path.dirname(__file__), '*.py')))
    for f in files:
        h.update(open(f, 'rb').read().replace(b'\r\n', b'\n'))
    return h.hexdigest()[:16]


def require_frozen_src():
    """Chay chinh thuc chi khi src/ sach VA trung tag dong bang."""
    g = git_info()
    if g['src_dirty'] or g['src_vs_frozen_tag'] != 'trung':
        raise SystemExit(f"TU CHOI: src/ khong trung {FROZEN_TAG} ({g})")
    return g
