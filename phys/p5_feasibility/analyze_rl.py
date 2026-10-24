
import json
import math
import os

import numpy as np

from src.stats import summarize, wilcoxon_paired

from . import analyze as A
from . import calib as K
from . import config as C

TEST_RL = os.path.join(C.OUT_DIR, 'test_rl')
OUT = os.path.join(C.OUT_DIR, 'p5_test_rl.json')
DET = os.path.join(C.OUT_DIR, 'p5_test_tat_dinh.json')
GUARDS_RL = ('UA', 'K1', 'oracle', 'K0', 'K2')


def load_rl(sc, guard, seed):
    base = os.path.join(TEST_RL, sc, f'rl_{guard}_seed{seed}')
    return dict(np.load(base + '.npz')), json.load(open(base + '.json', encoding='utf-8'))


def per_seed(sc):
    """{guard: {chi_so theo seed}}: chan thua kWh/ngay, khong kha thi, chi phi, thieu lanh, phu, vi pham do duoc K2."""
    out = {g: {'ob_dis': [], 'ob_chg': [], 'inf_dis': [], 'inf_chg': [], 'cost': [], 'unmet': [], 'mv_dis': [], 'phu_dis': []} for g in GUARDS_RL}
    for g in GUARDS_RL:
        for s in C.RL_SEEDS:
            log, meta = load_rl(sc, g, s)
            m = A.cell_metrics(log, meta, g)
            o = out[g]
            o['ob_dis'].append(m['dis']['chan_thua_kWh_ngay']); o['ob_chg'].append(m['chg']['chan_thua_kWh_ngay'])
            o['inf_dis'].append(m['dis']['khong_kha_thi']); o['inf_chg'].append(m['chg']['khong_kha_thi'])
            o['cost'].append(m['chi_phi_TB_ngay']); o['unmet'].append(m['thieu_lanh_kWh_TB_ngay'])
            o['mv_dis'].append(m['dis'].get('vi_pham_do_duoc_sau_7_ngay', math.nan))
            o['phu_dis'].append(m['dis'].get('phu_P_e_lon_hon_q', math.nan))
    return {g: {k: np.asarray(v, float) for k, v in d.items()} for g, d in out.items()}


def compare(ps, d='dis'):
    ua, k1 = ps['UA'][f'ob_{d}'], ps['K1'][f'ob_{d}']
    dif = summarize(ua - k1)
    return {'giam_chan_thua': float(1.0 - k1.mean() / ua.mean()) if ua.mean() > 0 else math.nan,
            'UA_tru_K1_kWh_ngay': dif, 'wilcoxon': wilcoxon_paired(ua, k1),
            'giam_theo_seed': (1.0 - k1 / np.where(ua > 0, ua, np.nan)).tolist()}


def analyze():
    if os.path.exists(OUT):
        raise SystemExit(f'TU CHOI: {OUT} da ton tai — tap kiem chi doc MOT lan')
    det = json.load(open(DET, encoding='utf-8'))
    hi = C.ALPHA + A.TOL
    res = {'tieu_chi': {'alpha': C.ALPHA, 'tol': A.TOL, 'P5A_giam': A.P5A_DROP, 'don_vi': 'seed', 'n_seed': len(C.RL_SEEDS)},
           'theo_kich_ban': {}, 'fingerprint': C.fingerprint()}
    for sc in C.SCENARIOS:
        ps = per_seed(sc)
        r = {'tom_tat': {g: {k: summarize(v) for k, v in d.items()} for g, d in ps.items()},
             'so_sanh_xa': compare(ps, 'dis'), 'so_sanh_nap': compare(ps, 'chg'),
             'chi_phi_K1_tru_UA': {**summarize(ps['K1']['cost'] - ps['UA']['cost']), 'wilcoxon': wilcoxon_paired(ps['K1']['cost'], ps['UA']['cost'])},
             'thieu_lanh_K1_tru_UA': {**summarize(ps['K1']['unmet'] - ps['UA']['unmet']),
                                      'wilcoxon': wilcoxon_paired(ps['K1']['unmet'], ps['UA']['unmet'])}}
        res['theo_kich_ban'][sc] = r
    tb = lambda sc, g, k: float(np.nanmean(res['theo_kich_ban'][sc]['tom_tat'][g][k]['mean']))
    a_rl = {}
    for sc in ('S1', 'S2a', 'S2b'):
        cm = res['theo_kich_ban'][sc]['so_sanh_xa']
        a_rl[sc] = bool(cm['giam_chan_thua'] >= A.P5A_DROP and cm['UA_tru_K1_kWh_ngay']['ci95_low'] > 0 and tb(sc, 'K1', 'inf_dis') <= hi)
    rl_pass = all(a_rl.values())
    det_pass = det['ket_luan']['P5A_theo_bo']
    n_pass = sum(det_pass.values()) + int(rl_pass)
    k0_hi = [list(x) for x in det['ket_luan']['P5B_K0_vuot']] + [[sc, 'rl'] for sc in C.SCENARIOS if tb(sc, 'K0', 'inf_dis') > hi]
    k1_hi = [list(x) for x in det['ket_luan']['P5B_K1_vuot']] + [[sc, 'rl'] for sc in C.SCENARIOS if tb(sc, 'K1', 'inf_dis') > hi]
    res['ket_luan'] = {
        'P5A_RL_theo_kich_ban': a_rl, 'P5A_RL': 'dat' if rl_pass else 'khong_dat',
        'P5A_RL_giam_xa': {sc: res['theo_kich_ban'][sc]['so_sanh_xa']['giam_chan_thua'] for sc in C.SCENARIOS},
        'P5A_gop': {'so_bo_dat': f'{n_pass}/4', 'ket_qua': 'dat' if n_pass >= 3 else 'khong_dat', 'tat_dinh': det_pass, 'rl': rl_pass},
        'P5B_K0_vuot': k0_hi, 'P5B_K1_vuot': k1_hi,
        'P5B': 'dat' if (k0_hi and not k1_hi) else ('K0_khong_vo' if not k0_hi else 'K1_khong_khoi_phuc'),
        'P5B_RL_K0_K1_xa': {sc: {'K0': tb(sc, 'K0', 'inf_dis'), 'K1': tb(sc, 'K1', 'inf_dis'), 'UA': tb(sc, 'UA', 'inf_dis')} for sc in C.SCENARIOS},
        'P5C_RL_vi_pham_do_duoc_xa': {sc: tb(sc, 'K2', 'mv_dis') for sc in C.SCENARIOS},
        'P5C_RL_khong_kha_thi_K2_xa': {sc: tb(sc, 'K2', 'inf_dis') for sc in C.SCENARIOS},
    }
    json.dump(res, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=1,
              default=lambda v: None if isinstance(v, float) and math.isnan(v) else (v.tolist() if hasattr(v, 'tolist') else str(v)))
    return res


if __name__ == '__main__':
    r = analyze()
    print(json.dumps(r['ket_luan'], ensure_ascii=False, indent=1, default=str))
