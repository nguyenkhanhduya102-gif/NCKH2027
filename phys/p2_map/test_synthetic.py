"""Kiem ma P2 tren du lieu TONG HOP co dap an biet truoc (de xuat muc 6). Khong ghi results/."""
import math

import numpy as np

from . import analyze as A
from . import config as C

FAIL = []


def check(name, ok, info=''):
    print(f"  [{'OK ' if ok else 'LOI'}] {name} {info}")
    if not ok:
        FAIL.append(name)


def synth(n_days=24, per_day=40, seed=0, mode='soc', noise_kW=0.5, forced_shift=False):
    rng = np.random.default_rng(seed)
    rows = []
    for day in range(n_days):
        for k in range(per_day):
            soc = float(rng.uniform(0.05, 0.95))
            T_hx = float(rng.uniform(-4.0, 6.0))
            n_mushy = int(rng.integers(0, 6))
            d = 'dis' if k % 2 else 'chg'
            if mode == 'soc':
                sop = 40.0 + 300.0 * soc
            else:
                sop = 180.0 * max(0.2, (7.0 - T_hx) if d == 'dis' else (T_hx + 5.0))
                if mode == 'g3':
                    sop *= (1.0 + 0.25 * (n_mushy - 2.5) / 2.5)
            pol = 'cuong_buc' if (k // 2) % 4 == 0 else 'rulebased'
            if forced_shift and pol == 'cuong_buc':
                sop *= 0.5
            sop += noise_kW * rng.standard_normal()
            rows.append({'soc': soc, 'T_hx': T_hx, 'T_wall': T_hx + float(rng.normal(0, 0.05)), 'f_wall': 1.0, 'f_hx': 1.0,
                         'n_mushy': n_mushy, 'n_mushy_hx': 0, 'front_mm_f': 15.0, 'front_nan': 0.0, 'front_gan': 0.0,
                         'melt_frac_hx': 0.0, 'hours_since_rev': float(rng.uniform(0, 10)), 'last_dir': 1.0,
                         'load': 'synth', 'day': day, 'policy': pol, 'direction': d, 'SoP': sop, 'P_pred': 0.8 * sop,
                         'bind': True, 'chan': bool(sop < C.P_MAX[d]), 'state_id': len(rows)})
    return rows


def main():
    C.HGB_GRID = (C.HGB_GRID[0],)
    print('S1 SoP = f(SoC)')
    dev, test = synth(seed=1), synth(seed=2)
    r = A.evaluate(dev, test)
    for d in ('dis', 'chg'):
        q = r[d]['Q2_2_vung_chan']
        check(f'S1 {d} G0 p90 <= 3 kW', q['metrics']['G0']['p90_abs_kW'] <= 3.0, f"{q['metrics']['G0']['p90_abs_kW']:.2f}")
        check(f'S1 {d} P2-A khong dat', q['P2A'] == 'khong_dat', f"giam {q['rmse_drop_G1']:.2f}")
        check(f'S1 {d} AUC(SoC) > 0,9 -> P2-C khong dat', r[d]['Q2_3']['P2C'] == 'khong_dat', f"{r[d]['Q2_3']['AUC_G0']:.3f}")
        check(f'S1 {d} trung vi theo khoang ~ G0', q['metrics']['G0_trung_vi_khoang']['p90_abs_kW'] < 12.0,
              f"{q['metrics']['G0_trung_vi_khoang']['p90_abs_kW']:.2f}")

    print('S2 SoP = f(T_hx), SoC doc lap')
    dev, test = synth(seed=3, mode='thx'), synth(seed=4, mode='thx')
    r = A.evaluate(dev, test)
    for d in ('dis', 'chg'):
        q = r[d]['Q2_2_vung_chan']
        check(f'S2 {d} P2-A dat', q['P2A'] == 'dat', f"G0 p90 {q['metrics']['G0']['p90_abs_kW']:.0f} kW, giam {q['rmse_drop_G1']:.2f}, CI {q['ci_rmse_drop_G1']}")
        check(f'S2 {d} P2-B dat', q['P2B'] == 'dat', f"med_rel {q['metrics']['G0+G1+G2']['med_rel']:.3f} extra {q['extra_G3_G5_kW']:.3f} kW")
        c = r[d]['Q2_3']
        check(f'S2 {d} AUC(SoC) ~ 0,5 -> P2-C dat', c['P2C'] == 'dat' and abs(c['AUC_G0'] - 0.5) < 0.12, f"{c['AUC_G0']:.3f}")
        check(f'S2 {d} AUC(SoC+G1) > 0,95', c['AUC_G0+G1'] > 0.95, f"{c['AUC_G0+G1']:.3f}")

    print('S3 them phan do G3')
    dev, test = synth(seed=5, mode='g3'), synth(seed=6, mode='g3')
    r = A.evaluate(dev, test)
    for d in ('dis', 'chg'):
        q = r[d]['Q2_2_vung_chan']
        check(f'S3 {d} P2-B khong dat (G3 them > eps_P)', q['P2B'] == 'khong_dat', f"extra {q['extra_G3_G5_kW']:.1f} kW")
        check(f'S3 {d} bo G3 lam RMSE tang', q['metrics']['bo_G3']['rmse_kW'] > 1.5 * q['metrics']['G0+G1+G2+G3+G4+G5']['rmse_kW'])

    print('S3b P2-C mot lop -> khong_xac_dinh; mo ta lan can chan')
    dev, test = synth(seed=10, mode='soc'), synth(seed=11, mode='soc')
    for rr in (dev, test):
        for r in rr:
            r['SoP'] += 1000.0; r['chan'] = False
    c = A.evaluate(dev, test)['chg']['Q2_3']
    check('S3b khong co su kien chan -> P2C khong_xac_dinh', c['P2C'] == 'khong_xac_dinh', c.get('ghi_chu', ''))
    check('S3b co chi so mo ta lan can chan', 'mo_ta_lan_can_chan' in c and 'frac' in c['mo_ta_lan_can_chan'])
    print('S4 bootstrap, khoang SoC, cuong_buc')
    rows = synth(seed=7, mode='thx', n_days=40)
    y = np.array([r['SoP'] for r in rows])
    ci = A.boot(rows, lambda i: float(np.mean(y[i])), n_boot=500)
    check('S4 CI95 chua trung binh', ci[0] <= y.mean() <= ci[1], str([round(x, 1) for x in ci]))
    few = [r for r in rows if r['soc'] < 0.10][:10] + [r for r in rows if r['soc'] >= 0.5]
    bins = A.by_soc_bin(few)
    check('S4 khoang it mau -> khong_du_mau', bins[0].get('verdict') == 'khong_du_mau' and 'verdict' not in bins[-1])
    check('S4 18 khoang SoC', len(bins) == 18)
    dev, test = synth(seed=8, mode='thx', forced_shift=True), synth(seed=9, mode='thx', forced_shift=True)
    w = A.evaluate_with_without_forced(dev, test)
    check('S4 tach cuong_buc chay ca hai ban', 'chinh_khong_cuong_buc' in w and 'phu_co_cuong_buc' in w, str(w['lech_ket_luan']))

    print('S5 dac trung tu trang thai that (R1 dev cua P1)')
    try:
        from . import data as D
        rows, info = D.table('dev', C.H_F_MAIN)
        X = A.X_of(rows, A.cols_of(C.GROUP_ORDER))
        check('S5 khong NaN', bool(np.isfinite(X).all()), f'{X.shape}')
        check('S5 SoC trong [0, 1]', bool(((X[:, 0] >= 0) & (X[:, 0] <= 1)).all()))
        check('S5 so dong = 4032 x 2 chieu', len(rows) == 8064, str(len(rows)))
        check('S5 dau tay du lieu P1 hop le', bool(info['states_check']), str(info['states_check'].get('via')))
        bind = [r for r in rows if r['bind']]
        check('S5 vung chan chi pha thuan (khop P1)', all(r['f_hx'] > 0.98 or r['f_hx'] < 0.02 for r in bind), f'{len(bind)} dong')
    except SystemExit as e:
        check('S5 doc duoc R1 dev P1', False, str(e))

    print(f"\n{'TAT CA DAT' if not FAIL else 'LOI: ' + ', '.join(FAIL)}")
    raise SystemExit(1 if FAIL else 0)


if __name__ == '__main__':
    main()
