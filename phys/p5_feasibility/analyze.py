
import json
import math
import os

import numpy as np

from . import calib as K
from . import config as C

TEST_DIR = os.path.join(C.OUT_DIR, 'test')
OUT = os.path.join(C.OUT_DIR, 'p5_test_tat_dinh.json')
TOL = 0.02
P5A_DROP = 0.30
N_BOOT = 2000
BOOT_SEED = 20261019
WARMUP_DAYS = 7


def load_cell(scenario, ctrl, guard):
    base = os.path.join(TEST_DIR, scenario, f'{ctrl}_{guard}')
    return dict(np.load(base + '.npz')), json.load(open(base + '.json', encoding='utf-8'))


def per_day_overblock(log, d):
    """{ngay: kWh chan thua} (vung chan)."""
    m = K.bind_mask(log, d)
    S = np.minimum(np.asarray(log[f'S_{d}'], float), C.P_MAX[d])
    Pb = np.minimum(np.asarray(log[f'Pbar_{d}'], float), C.P_MAX[d])
    x = np.where(m, np.maximum(0.0, S - Pb), 0.0) * (120.0 / 3600.0)
    days = np.asarray(log['day'])
    return {int(dd): float(x[days == dd].sum()) for dd in np.unique(days)}


def paired_ci(a, b, n_boot=N_BOOT, seed=BOOT_SEED):
    """CI95 cua mean(a - b) va cua 1 - sum(b)/sum(a), bootstrap ghep theo ngay. a, b: mang theo cung thu tu ngay."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    n = a.size
    dif, red = [], []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        dif.append(np.mean(a[i] - b[i]))
        red.append(1.0 - b[i].sum() / a[i].sum() if a[i].sum() > 0 else math.nan)
    q = lambda v: [float(np.nanquantile(v, 0.025)), float(np.nanquantile(v, 0.975))]
    return q(dif), q(red)


def measured_rate_after(log, d, days_order, warm=WARMUP_DAYS):
    keep = np.isin(np.asarray(log['day']), days_order[warm:])
    v = K.measured_violation(log, d) & keep
    m = K.commanded(log, d) & keep
    return float(v.sum() / m.sum()) if m.any() else math.nan, int(m.sum())


def cell_metrics(log, meta, guard):
    out = {}
    for d in C.DIRS:
        r, n = K.infeasible_rate(log, d)
        ob = K.overblock(log, d)
        x = {'khong_kha_thi': r, 'n_lenh_vung_chan': n, 'chan_thua_kWh_ngay': ob['kWh_ngay'], 'chan_thua_TB_kW': ob['TB_kW_vung_chan']}
        if guard in ('K0', 'K1') and meta['q'] and meta['q'].get(d) is not None:
            x['phu_P_e_lon_hon_q'] = K.coverage_miss(log, meta['q'][d], d)
        if guard == 'K2':
            x['vi_pham_do_duoc_sau_7_ngay'], x['n_lenh_sau_7_ngay'] = measured_rate_after(log, d, meta['ngay'])
        out[d] = x
    pd = meta['per_day']
    out['chi_phi_TB_ngay'] = float(np.mean([m['total_cost_adj'] for m in pd]))
    out['thieu_lanh_kWh_TB_ngay'] = float(np.mean([m['unmet_kWh'] for m in pd]))
    return out


def analyze(controllers=C.DET_CONTROLLERS):
    if os.path.exists(OUT):
        raise SystemExit(f'TU CHOI: {OUT} da ton tai — tap kiem chi doc MOT lan')
    res = {'tieu_chi': {'alpha': C.ALPHA, 'tol': TOL, 'P5A_giam': P5A_DROP, 'n_boot': N_BOOT}, 'o': {}, 'so_sanh': {}, 'fingerprint': C.fingerprint()}
    alpha_hi = C.ALPHA + TOL
    for s in C.SCENARIOS:
        res['o'][s], res['so_sanh'][s] = {}, {}
        for c in controllers:
            res['o'][s][c] = {}
            cells = {}
            for g in C.GUARDS:
                log, meta = load_cell(s, c, g)
                cells[g] = (log, meta)
                res['o'][s][c][g] = cell_metrics(log, meta, g)
            days = cells['UA'][1]['ngay']
            cmp = {}
            for d in C.DIRS:
                a = per_day_overblock(cells['UA'][0], d)
                b = per_day_overblock(cells['K1'][0], d)
                A, B = np.array([a[x] for x in days]), np.array([b[x] for x in days])
                ci_dif, ci_red = paired_ci(A, B)
                cmp[d] = {'giam_chan_thua': 1.0 - B.sum() / A.sum() if A.sum() > 0 else math.nan, 'ci_giam': ci_red,
                          'ci_UA_tru_K1_kWh_ngay': ci_dif}
            cost_ua = np.array([m['total_cost_adj'] for m in cells['UA'][1]['per_day']])
            cost_k1 = np.array([m['total_cost_adj'] for m in cells['K1'][1]['per_day']])
            un_ua = np.array([m['unmet_kWh'] for m in cells['UA'][1]['per_day']])
            un_k1 = np.array([m['unmet_kWh'] for m in cells['K1'][1]['per_day']])
            cmp['chi_phi_K1_tru_UA'] = {'TB': float(np.mean(cost_k1 - cost_ua)), 'ci': paired_ci(cost_k1, cost_ua)[0]}
            cmp['thieu_lanh_K1_tru_UA'] = {'TB': float(np.mean(un_k1 - un_ua)), 'ci': paired_ci(un_k1, un_ua)[0]}
            res['so_sanh'][s][c] = cmp
    res['ket_luan'] = verdicts(res, controllers, alpha_hi)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=lambda v: None if isinstance(v, float) and math.isnan(v) else str(v))
    return res


def verdicts(res, controllers, alpha_hi):
    a_cell = {}
    for c in controllers:
        a_cell[c] = {}
        for s in ('S1', 'S2a', 'S2b'):
            cm = res['so_sanh'][s][c]['dis']
            k1 = res['o'][s][c]['K1']['dis']['khong_kha_thi']
            a_cell[c][s] = bool(cm['giam_chan_thua'] >= P5A_DROP and cm['ci_UA_tru_K1_kWh_ngay'][0] > 0 and k1 <= alpha_hi)
    a_ctrl = {c: all(v.values()) for c, v in a_cell.items()}
    k0_hi = [(s, c) for s in C.SCENARIOS for c in controllers if res['o'][s][c]['K0']['dis']['khong_kha_thi'] > alpha_hi]
    k1_hi = [(s, c) for s in C.SCENARIOS for c in controllers if res['o'][s][c]['K1']['dis']['khong_kha_thi'] > alpha_hi]
    lo, hi = C.ALPHA - TOL, C.ALPHA + TOL
    p5c = {s: {c: res['o'][s][c]['K2']['dis']['vi_pham_do_duoc_sau_7_ngay'] for c in controllers} for s in C.SCENARIOS}
    return {'P5A_theo_o': a_cell, 'P5A_theo_bo': a_ctrl, 'P5A_so_bo_dat': f'{sum(a_ctrl.values())}/{len(controllers)} bo tat dinh (can >= 3/4 khi co RL)',
            'P5A_theo_kich_ban': {s: sum(a_cell[c][s] for c in controllers) for s in ('S1', 'S2a', 'S2b')},
            'P5B_K0_vuot': k0_hi, 'P5B_K1_vuot': k1_hi,
            'P5B': 'dat' if (k0_hi and not k1_hi) else ('K0_khong_vo' if not k0_hi else 'K1_khong_khoi_phuc'),
            'P5C_vi_pham_do_duoc_xa': p5c,
            'P5C_trong_khoang': all(lo <= v <= hi for x in p5c.values() for v in x.values() if v == v)}


if __name__ == '__main__':
    r = analyze()
    print(json.dumps(r['ket_luan'], ensure_ascii=False, indent=1, default=str))
