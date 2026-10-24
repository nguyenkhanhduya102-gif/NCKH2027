"""GIAO THUC PHAN TICH EXP2 — DONG BANG 2026-10-01, TRUOC khi chay pilot kien truc moi."""
import argparse

import numpy as np
from scipy import stats as sps

MARGIN_PP = 0.5
ALPHA = 0.05
POWER = 0.80
SEED_BUDGET_MAX = 20


def n_for_tost(sd, margin=MARGIN_PP, alpha=ALPHA, power=POWER):
    """Xap xi chuan cho TOST hai bien doi xung tai hieu ung that bang 0."""
    z = (sps.norm.ppf(1 - alpha)
         + sps.norm.ppf((1 + power) / 2))
    return int(np.ceil((z * sd / margin) ** 2)), z


def tost_power_mc(n, sd, margin=MARGIN_PP, alpha=ALPHA, true_mean=0.0,
                  n_sim=2_000_000, seed=20261001):
    """Luc TOST ghep cap theo mo phong chuan, dung critical t va SD mau ngau nhien."""
    if n < 2 or sd <= 0:
        return float('nan')
    rng = np.random.default_rng(seed + int(n))
    z = rng.standard_normal(n_sim)
    chi2 = rng.chisquare(n - 1, n_sim)
    means = true_mean + sd * z / np.sqrt(n)
    sample_sd = sd * np.sqrt(chi2 / (n - 1))
    se = sample_sd / np.sqrt(n)
    tcrit = sps.t.ppf(1 - alpha, n - 1)
    reject_lower = (means + margin) / se > tcrit
    reject_upper = (means - margin) / se < -tcrit
    return float(np.mean(reject_lower & reject_upper))


def n_for_tost_mc(sd, margin=MARGIN_PP, alpha=ALPHA, power=POWER,
                  true_mean=0.0, n_min=None, n_max=200, n_sim=2_000_000):
    """N nho nhat dat luc TOST muc tieu theo mo phong t lap lai duoc."""
    if n_min is None:
        n_norm, _ = n_for_tost(sd, margin, alpha, power)
        n_min = max(2, n_norm - 5)
    for n in range(n_min, n_max + 1):
        p = tost_power_mc(n, sd, margin, alpha, true_mean, n_sim)
        if p >= power:
            return n, p
    return None, tost_power_mc(n_max, sd, margin, alpha, true_mean, n_sim)


def n_for_precision(sd, margin=MARGIN_PP, alpha=ALPHA):
    """So cap can de nua-rong CI95 <= margin."""
    z = sps.norm.ppf(1 - alpha / 2)
    return int(np.ceil((z * sd / margin) ** 2)), z


def tost_paired(diffs, margin=MARGIN_PP, alpha=ALPHA):
    """TOST ghep cap: tuong duong trong +-margin neu CA HAI phep kiem mot phia deu bac bo."""
    d = np.asarray(diffs, dtype=float)
    n = d.size
    if n < 2:
        return {'n': n, 'equivalent': None, 'note': 'can >= 2 cap'}
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(n)
    if se == 0:
        return {'n': n, 'mean': float(m), 'equivalent': bool(abs(m) < margin),
                'note': 'SD = 0'}
    t_lo = (m + margin) / se
    t_hi = (m - margin) / se
    p_lo = 1 - sps.t.cdf(t_lo, n - 1)
    p_hi = sps.t.cdf(t_hi, n - 1)
    ci = sps.t.interval(1 - 2 * alpha, n - 1, loc=m, scale=se)
    return {'n': n, 'mean': float(m), 'sd': float(d.std(ddof=1)),
            'p_lower': float(p_lo), 'p_upper': float(p_hi),
            'p_tost': float(max(p_lo, p_hi)),
            'ci90': [float(ci[0]), float(ci[1])],
            'equivalent': bool(max(p_lo, p_hi) < alpha),
            'margin': margin}


def paired_ci(diffs, alpha=ALPHA):
    """Hieu so ghep cap kem CI95 — dung cho cau hoi 1 va 4 (uoc luong, khong phat hien)."""
    d = np.asarray(diffs, dtype=float)
    n = d.size
    if n < 2:
        return {'n': n, 'mean': float(d.mean()) if n else None}
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(n)
    lo, hi = sps.t.interval(1 - alpha, n - 1, loc=m, scale=se)
    return {'n': n, 'mean': float(m), 'sd': float(d.std(ddof=1)),
            'ci95': [float(lo), float(hi)], 'half_width': float((hi - lo) / 2)}


def main():
    ap = argparse.ArgumentParser(description='Giao thuc phan tich Exp2 (dong bang 01/10)')
    ap.add_argument('--sd-soft', type=float, default=1.020, help='SD contrast phat mem')
    ap.add_argument('--sd-hard', type=float, default=1.347, help='SD contrast chieu cung')
    args = ap.parse_args()

    print('=' * 100)
    print('GIAO THUC PHAN TICH EXP2 — DONG BANG 2026-10-01')
    print('=' * 100)
    print(__doc__.split('Chay:')[0].strip())
    print('=' * 100)
    n_eq_norm, z_eq = n_for_tost(args.sd_soft)
    n_eq, power_eq = n_for_tost_mc(args.sd_soft)
    n_pr, z_pr = n_for_precision(args.sd_hard)
    print(f'NHU CAU SEED voi SD gia dinh (phat mem {args.sd_soft}, chieu cung {args.sd_hard}):')
    print(f'  cau hoi 2 — TOST tuong duong phat mem, bien +-{MARGIN_PP}, luc {POWER}:')
    print(f'      he so z = {z_eq:.3f}  ->  n xap xi chuan = {n_eq_norm}')
    print(f'      mo phong TOST voi critical t -> n = {n_eq} (luc mo phong {power_eq:.3f})')
    print(f'  cau hoi 1 — do chinh xac danh doi chieu cung, nua-rong CI95 <= {MARGIN_PP}:')
    print(f'      he so z = {z_pr:.3f}  ->  n = {n_pr}')
    print(f'  => N_final = max({n_eq}, {n_pr}) = {max(n_eq, n_pr)}')
    if max(n_eq, n_pr) > SEED_BUDGET_MAX:
        power_at_budget = tost_power_mc(SEED_BUDGET_MAX, args.sd_soft)
        print(f'  CANH BAO: vuot tran ngan sach {SEED_BUDGET_MAX}. Theo giao thuc: GIU tran, bao')
        print(f'  CI va gioi han luc kiem dinh. KHONG noi bien tuong duong {MARGIN_PP}.')
        print(f'  Luc TOST du kien tai tran {SEED_BUDGET_MAX}: {power_at_budget:.3f}. Neu TOST khong')
        print('  bac bo du hai bien, ket luan la CHUA DU BANG CHUNG TUONG DUONG, khong phai tuong duong.')
    print()
    print('LUU Y: cac con so tren dung SD cua kien truc CU (chua co supervisor, gamma = 0,99).')
    print('Pilot 12 seed tren kien truc MOI phai do lai SD roi moi chot N_final MOT LAN.')


if __name__ == '__main__':
    main()
