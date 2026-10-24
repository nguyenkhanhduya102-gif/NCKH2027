"""GIAO THUC EXP2 v2 — DONG BANG 2026-10-07."""
import math

import numpy as np

from src.evaluate import EVAL_DAYS, UNMET_TOL_KWH
from src.validation.exp4_protocol import (bootstrap_ci, cohen_dz, holm, sign_flip_p,
                                          N_BOOTSTRAP, BOOTSTRAP_SEED, CI_INTERVAL)

PROTOCOL_DATE = '2026-10-07'
CELLS = {'00': 'rl_thuan', '10': 'reward_only', '01': 'projection_only', '11': 'pcrl_full'}
SEEDS = tuple(range(20))
N_SEED = len(SEEDS)
TIMESTEPS = 200000
LAM = 0.1
DAYS = tuple(EVAL_DAYS)
ALPHA = 0.05

SERVICE_TOL = UNMET_TOL_KWH
SERVICE_PRIMARY = 'mean_28_days_le_tol'
SERVICE_STRICT = 'no_day_gt_tol'
SERVICE_REPORT = ('reliability_with_clopper_pearson_ci95', 'median', 'mean_bootstrap_ci95',
                  'max_seed_mean', 'max_day', 'n_day_seed_over_tol', 'max_unmet_peak_kW')

SERVICE_FAMILY = ('S_proj', 'S_soft')
SERVICE_ALTERNATIVE = 'two-sided'
SERVICE_MULTIPLICITY = 'holm'
P_VALUE_METHOD = 'exact_sign_flip_mean'

D2_CELLS = ('projection_only', 'pcrl_full')
D2_METRIC = 'proj_frac'
D2_ALTERNATIVE = 'less'
D2_MULTIPLICITY = 'holm'
D2_SUPPORT = ('proj_mean_abs', 'p_phys_excess_kWh_raw')
V1_REFERENCE = 'results/pcrl_v2/exp2_v1_reference/'
V1_REFERENCE_CELLS = ('rl_thuan', 'reward_only', 'projection_only', 'pcrl_full')

COST_MARGIN_PP = 0.5
ECON_ELIGIBILITY = 'median_unmet_le_tol'

REQUIRED_DAY_METRICS = (
    'total_cost_adj', 'total_cost',
    'unmet_kWh', 'unmet_hours', 'unmet_peak_kW', 'comfort_degree_hours',
    'tes_violations', 'soc_out_of_bounds', 'soc_oob_hours', 'soc_oob_max_depth',
    'soc_oob_integral', 'soc_min_reached', 'physics_violations',
    'p_phys_excess_kWh_raw', 'p_phys_excess_kWh_proj',
    'p_phys_excess_steps_raw', 'p_phys_excess_steps_proj',
    'proj_frac', 'proj_mean_abs', 'a_raw_std', 'a_eff_std', 'action_std',
    'ovl_day', 'ovl_E_need_kWh', 'charge_cost_VND', 'reserve_end_kWh', 'soc_end',
    'E_gap_kWh', 'P_gap_max', 'E_int_actual_kWh',
)
REQUIRED_ON_OVERLOAD_DAYS = ('ovl_onset_hour', 'ovl_soc_onset', 'ovl_reserve_onset_kWh',
                             'ovl_reserve_ratio', 'ovl_E_charge_pre_kWh')

OVERLOAD_ANALYSIS = {
    'type': 'descriptive_preregistered',
    'groups': ('ovl_day == 1', 'ovl_day == 0'),
    'overload_metrics': ('ovl_soc_onset', 'ovl_reserve_onset_kWh', 'ovl_reserve_ratio',
                         'ovl_E_charge_pre_kWh', 'E_gap_kWh', 'P_gap_max', 'E_int_actual_kWh',
                         'unmet_kWh', 'unmet_peak_kW', 'proj_frac'),
    'normal_day_metrics': ('reserve_end_kWh', 'soc_end', 'charge_cost_VND', 'total_cost_adj'),
    'R1_threshold_reserve_ratio': 1.0,
    'pre_event_window_h': (13, 6),
    'anchors': ('RuleBased', 'v1_same_seed'),
}


class MissingMetric(SystemExit):
    pass


def require_day_metrics(per_day, where=''):
    """C2: dung NGAY neu bat ky ngay nao thieu hoac co NaN/Inf o chi so bat buoc."""
    def ok(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    for m in per_day:
        need = REQUIRED_DAY_METRICS + (REQUIRED_ON_OVERLOAD_DAYS if m.get('ovl_day') == 1.0
                                       else ())
        miss = [k for k in need if k not in m]
        bad = [k for k in need if k in m and not ok(m[k])]
        if miss or bad:
            raise MissingMetric(f"\n[C2] {where} ngay {m.get('day')}: THIEU {miss} | "
                                f"NaN/khong hop le {bad}. Khong ghi ban ghi.")


def day_record(per_day):
    """C1: TOAN BO chi so vo huong cua tung ngay (khong chi chi phi), dang JSON duoc."""
    out = []
    for m in per_day:
        row = {}
        for k, v in m.items():
            if isinstance(v, (bool, np.bool_)):
                row[k] = bool(v)
            elif isinstance(v, (int, float, np.integer, np.floating)):
                row[k] = float(v)
            elif isinstance(v, str):
                row[k] = v
        out.append(row)
    return out


def sign_flip_p_two_sided(R):
    """P CHINH XAC hai phia: P(|tb R*| >= |tb R quan sat|) tren du 2^n phep doi dau (D3)."""
    R = np.asarray(R, dtype=float)
    n = R.size
    obs = abs(R.mean())
    bits = np.arange(n, dtype=np.uint32)
    cnt, CH = 0, 1 << 16
    for start in range(0, 1 << n, CH):
        idx = np.arange(start, min(start + CH, 1 << n), dtype=np.uint32)
        sgn = 1.0 - 2.0 * ((idx[:, None] >> bits[None, :]) & 1).astype(np.float64)
        cnt += int(np.count_nonzero(np.abs(sgn @ R / n) >= obs - 1e-15))
    return cnt / float(1 << n)


def clopper_pearson(k, n, alpha=ALPHA):
    from scipy.stats import beta
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def paired_test(R, alternative):
    """Mot contrast ghep cap theo seed: trung binh, CI95 bootstrap, dz, p chinh xac."""
    R = np.asarray(R, dtype=float)
    p = (sign_flip_p_two_sided(R) if alternative == 'two-sided'
         else sign_flip_p(R, alternative=alternative))
    lo, hi = bootstrap_ci(R)
    return {'mean': float(R.mean()), 'median': float(np.median(R)), 'ci95': [lo, hi],
            'dz': cohen_dz(R), 'p_raw': p, 'alternative': alternative,
            'values': [float(x) for x in R]}


def protocol_fingerprint():
    """Moi hang so co hieu luc. Vao dau tay ban ghi v2 qua exp2_ablation.run_fingerprint."""
    return {
        'date': PROTOCOL_DATE, 'cells': CELLS, 'seeds': list(SEEDS), 'timesteps': TIMESTEPS,
        'lam': LAM, 'days': list(DAYS),
        'service': {'tol': SERVICE_TOL, 'primary': SERVICE_PRIMARY, 'strict': SERVICE_STRICT,
                    'family': list(SERVICE_FAMILY), 'alternative': SERVICE_ALTERNATIVE,
                    'multiplicity': SERVICE_MULTIPLICITY, 'p': P_VALUE_METHOD},
        'd2': {'cells': list(D2_CELLS), 'metric': D2_METRIC, 'alternative': D2_ALTERNATIVE,
               'multiplicity': D2_MULTIPLICITY, 'support': list(D2_SUPPORT)},
        'cost': {'tost_margin_pp': COST_MARGIN_PP, 'eligibility': ECON_ELIGIBILITY},
        'stats': {'n_bootstrap': N_BOOTSTRAP, 'bootstrap_seed': BOOTSTRAP_SEED,
                  'ci': CI_INTERVAL, 'alpha': ALPHA},
        'required_day_metrics': list(REQUIRED_DAY_METRICS),
        'required_on_overload_days': list(REQUIRED_ON_OVERLOAD_DAYS),
        'overload_analysis': {k: (list(v) if isinstance(v, tuple) else v)
                              for k, v in OVERLOAD_ANALYSIS.items()},
        'v1_reference_cells': list(V1_REFERENCE_CELLS),
    }
