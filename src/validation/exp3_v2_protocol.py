"""GIAO THUC EXP3 v2 — DONG BANG theo."""
import os

from src.evaluate import EVAL_DAYS, RESULTS_DIR, UNMET_TOL_KWH
from src.validation import exp3_protocol as P3v1
from src.validation.exp4_protocol import N_BOOTSTRAP, BOOTSTRAP_SEED, CI_INTERVAL

PROTOCOL_DATE = '2026-10-10'
BRANCHES_TRAIN = ('pcrl', 'reward_only')
BRANCH_REFERENCE = 'pure_rl'
BUDGETS_TRAIN = (12500, 25000, 50000, 100000)
BUDGET_REUSE = 200000
BUDGETS_ALL = BUDGETS_TRAIN + (BUDGET_REUSE,)
SEEDS = tuple(range(10))
N_SEED = len(SEEDS)
LAM = 0.1
DAYS = tuple(EVAL_DAYS)
ALPHA = 0.05
SERVICE_TOL = UNMET_TOL_KWH

EXP2_CELL = {'pcrl': 'pcrl_full', 'reward_only': 'reward_only', 'pure_rl': 'rl_thuan'}

FAMILY = ('G_pcrl', 'G_reward')
ALTERNATIVE = 'two-sided'
MULTIPLICITY = 'holm'
P_VALUE_METHOD = 'exact_sign_flip_mean'
PRIMARY_OUTCOME = 'aulc_saving_pct'
AULC_AXIS = P3v1.AULC_AXIS
aulc = P3v1.aulc

REUSE_CHECKS = (('pcrl', BUDGET_REUSE, 0), ('reward_only', BUDGET_REUSE, 0))
PURE_RL_CHECK = ('pure_rl', 12500, 0)
REPRO_TOL = 1e-9

V2_ROOT = os.path.join(RESULTS_DIR, 'v2')
EXP3_V2_REC = os.path.join(V2_ROOT, 'exp3_data_efficiency', 'records')
EXP3_V2_CHECKS = os.path.join(V2_ROOT, 'exp3_data_efficiency', 'reuse_checks')
EXP2_V2_REC = os.path.join(V2_ROOT, 'exp2_ablation', 'records')
EXP3_V1_REC = os.path.join(RESULTS_DIR, 'exp3_data_efficiency', 'records')
EXP3_V1_REPRO = os.path.join(V2_ROOT, 'exp3_data_efficiency', 'v1_reference', 'records')
EXP2_V1_REC = os.path.join(RESULTS_DIR, 'exp2_ablation', 'records')
EXP2_V1_REPRO = os.path.join(RESULTS_DIR, 'pcrl_v2', 'exp2_v1_reference', 'records')


def protocol_fingerprint():
    return {
        'date': PROTOCOL_DATE, 'branches_train': list(BRANCHES_TRAIN),
        'branch_reference': BRANCH_REFERENCE, 'budgets_train': list(BUDGETS_TRAIN),
        'budget_reuse': BUDGET_REUSE, 'seeds': list(SEEDS), 'lam': LAM, 'days': list(DAYS),
        'exp2_cell': EXP2_CELL, 'family': list(FAMILY), 'alternative': ALTERNATIVE,
        'multiplicity': MULTIPLICITY, 'p': P_VALUE_METHOD, 'primary': PRIMARY_OUTCOME,
        'aulc_axis': AULC_AXIS, 'reuse_checks': [list(x) for x in REUSE_CHECKS],
        'pure_rl_check': list(PURE_RL_CHECK), 'repro_tol': REPRO_TOL,
        'stats': {'n_bootstrap': N_BOOTSTRAP, 'bootstrap_seed': BOOTSTRAP_SEED, 'ci': CI_INTERVAL,
                  'alpha': ALPHA},
        'service_tol': SERVICE_TOL,
    }
