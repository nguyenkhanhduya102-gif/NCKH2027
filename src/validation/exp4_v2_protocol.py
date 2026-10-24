"""GIAO THUC EXP4 v2 — DONG BANG theo."""
import os

import numpy as np

from src.evaluate import RESULTS_DIR
from src.validation import exp4_protocol as P4
from src.validation.exp4_protocol import N_BOOTSTRAP, BOOTSTRAP_SEED, CI_INTERVAL

PROTOCOL_DATE = '2026-10-10'
CELLS = dict(P4.CELLS)
NAMES = [CELLS[c] for c in ('00', '10', '01', '11')]
SEEDS = tuple(range(P4.N_SEED))
FAMILY = ('h_eff_x0.5', 'h_eff_x2', 'load_110')
ALTERNATIVE = 'less'
ALPHA = 0.05
OVERLOAD = 'overload_130'
T_NUC_CONDS = tuple(f'T_nuc_{t:+.1f}'.replace('.', 'p') for t in P4.T_NUC_SWEEP)
NOMINAL_COND = 'T_nuc_+0p0'
REQUIRED_CONDITIONS = FAMILY + (OVERLOAD,) + T_NUC_CONDS

IMPACT_DU_MIN = 0.5
IMPACT_MIN_CELLS = 2
OVERLOAD_PEAK_MIN = 116.0

REPRO_TOL = 1e-9

V2_ROOT = os.path.join(RESULTS_DIR, 'v2')
EXP4_V2_REC = os.path.join(V2_ROOT, 'exp4_robustness', 'records')
EXP2_V2_REC = os.path.join(V2_ROOT, 'exp2_ablation', 'records')
EXP2_V2_FINAL = os.path.join(V2_ROOT, 'exp2_ablation', 'exp2_v2_final.json')
EXP4_V1_REC = os.path.join(RESULTS_DIR, 'exp4_robustness', 'records')
EXP2_V1_REC = os.path.join(RESULTS_DIR, 'exp2_ablation', 'records')


def sign_flip_p_rel(R, alternative):
    """P CHINH XAC doi dau (du 2^n phep), dung sai TUONG DOI theo do lon cua R (C3c)."""
    R = np.asarray(R, dtype=float)
    n = R.size
    obs = R.mean()
    tol = 1e-12 * max(1.0, float(np.max(np.abs(R))) if n else 1.0)
    bits = np.arange(n, dtype=np.uint32)
    cnt, CH = 0, 1 << 16
    for start in range(0, 1 << n, CH):
        idx = np.arange(start, min(start + CH, 1 << n), dtype=np.uint32)
        sgn = 1.0 - 2.0 * ((idx[:, None] >> bits[None, :]) & 1).astype(np.float64)
        m = sgn @ R / n
        if alternative == 'less':
            cnt += int(np.count_nonzero(m <= obs + tol))
        elif alternative == 'greater':
            cnt += int(np.count_nonzero(m >= obs - tol))
        else:
            cnt += int(np.count_nonzero(np.abs(m) >= abs(obs) - tol))
    return cnt / float(1 << n)


def close(a, b):
    return abs(a - b) <= REPRO_TOL * max(1.0, abs(b))


def protocol_fingerprint():
    return {
        'date': PROTOCOL_DATE, 'cells': CELLS, 'seeds': list(SEEDS), 'family': list(FAMILY),
        'alternative': ALTERNATIVE, 'alpha': ALPHA, 'overload': OVERLOAD,
        't_nuc_conds': list(T_NUC_CONDS), 'nominal_cond': NOMINAL_COND,
        'required_conditions': list(REQUIRED_CONDITIONS),
        'impact': {'du_min': IMPACT_DU_MIN, 'min_cells': IMPACT_MIN_CELLS, 'signed': True,
                   'overload_peak_min': OVERLOAD_PEAK_MIN},
        'repro_tol': REPRO_TOL, 'p_tolerance': 'relative_1e-12',
        'stats': {'n_bootstrap': N_BOOTSTRAP, 'bootstrap_seed': BOOTSTRAP_SEED, 'ci': CI_INTERVAL},
        'v1_protocol': {'primary_outcome': P4.PRIMARY_OUTCOME, 'eval_days': list(P4.EVAL_DAYS_EXP4),
                        'unmet_tol_kWh': P4.UNMET_TOL_KWH},
    }
