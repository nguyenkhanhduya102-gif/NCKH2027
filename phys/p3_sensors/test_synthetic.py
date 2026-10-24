"""Kiem ma P3 truoc khi co du lieu (de xuat muc 7). Nhe; khong ghi results/."""
import time

import numpy as np

import src.estimation.sensors as S

from . import analyze as A
from . import config as C
from . import estimate as E

FAIL = []


def check(name, ok, info=''):
    print(f"  [{'OK ' if ok else 'LOI'}] {name} {info}")
    if not ok:
        FAIL.append(name)


def fake_rec(n_snap=50, seed=0):
    rng = np.random.default_rng(seed)
    T = rng.uniform(-3, 6, (n_snap, 30))
    return {'T': T, 'snap_step': np.arange(n_snap), 'snap_state': np.arange(n_snap), 'snap_hour': np.full(n_snap, 5.0)}


def main():
    print('T1 dung sai')
    s = E.SensorSuiteP3(0, (0, 5), 'AA')
    check('T1 AA tai 0 C = 0,10 K', abs(s._tol(0.0) - 0.10) < 1e-12)
    check('T1 B tai 10 C = 0,35 K', abs(E.SensorSuiteP3(0, (0,), 'B')._tol(10.0) - 0.35) < 1e-12)
    check('T1 A khop src', abs(E.SensorSuiteP3(0, (0,), 'A')._tol(4.0) - S.pt100_tolerance(4.0, 'A')) < 1e-12)

    print('T2-T4 E2')
    saved = dict(S.DEFAULT_SENSORS), dict(C.PT100_TOL)
    S.DEFAULT_SENSORS.update(sigma_T=0.0, resolution=0.0)
    C.PT100_TOL['A'] = (0.0, 0.0)
    try:
        rec = fake_rec()
        r = E.run_e2(rec, tuple(range(30)), 'A', 0, None)
        check('T2 T_hx tai tao dung', np.allclose(r['thx_hat'], rec['T'][:, :6].mean(axis=1), atol=1e-12))
        check('T2 T_wall tai tao dung', np.allclose(r['twall_hat'], rec['T'][:, 0], atol=1e-12))
        r0 = E.run_e2(rec, (0, 5), 'A', 0, None)
        r1 = E.run_e2(rec, (0, 5), 'A', 0, 'bias_duong')
        check('T3 bias +0,5 K o nut 0 -> T_hx lech 0,25 K', np.allclose(r1['thx_hat'] - r0['thx_hat'], 0.25, atol=1e-12),
              f"{float(np.mean(r1['thx_hat'] - r0['thx_hat'])):.4f}")
        rm = E.run_e2(rec, (0,), 'A', 0, 'mat')
        check('T4 mat cam bien duy nhat -> E2 NaN', bool(np.all(np.isnan(rm['thx_hat']))))
        check('T4 effective mat bo (0,5) -> con (5,)', E.effective((0, 5), 'mat')[0] == (5,))
        check('T4 cam bien loi = sat tam nhat trong HX', E.fault_node((3, 5, 15)) == 3 and E.fault_node((15, 29)) == 15)
    finally:
        S.DEFAULT_SENSORS.clear(); S.DEFAULT_SENSORS.update(saved[0])
        C.PT100_TOL.clear(); C.PT100_TOL.update(saved[1])

    print('T5 phat lai + UKF')
    from . import replay as R
    t0 = time.time()
    rec, chk = R.record('dev', max_episodes=1)
    check('T5 tai lap trang thai P1 tung bit (1 episode)', chk['ok'] is True and chk['n_lech_tung_bit'] == 0,
          f"{chk['n_anh_chup']} anh chup, max lech {chk['max_abs_lech_H']:.1e}, {time.time() - t0:.0f} s")
    nom = E.nominal()
    t1 = time.time()
    u = E.run_e1(rec, (0, 3, 5), 'A', 0, None, nom, np.zeros(30))
    dtu = time.time() - t1
    check('T5 UKF 1 ngay khong NaN', bool(np.all(np.isfinite(u['soc_hat'])) and np.all(np.isfinite(u['thx_hat']))),
          f"{len(rec['ep'])} buoc trong {dtu:.1f} s -> {dtu / len(rec['ep']) * 1e3:.2f} ms/buoc")
    ol = E.run_e1(rec, (0,), 'A', 0, 'mat', nom, np.zeros(30))
    check('T5 UKF mat cam bien duy nhat -> mo hinh ho chay duoc', bool(np.all(np.isfinite(ol['thx_hat']))))
    true_thx = rec['T'][rec['snap_step']][:, :6].mean(axis=1)
    check('T5 UKF bam T_hx (sau 2 h) < 1 K', float(np.median(np.abs(u['thx_hat'] - true_thx)[rec['snap_hour'] >= 2])) < 1.0,
          f"{float(np.median(np.abs(u['thx_hat'] - true_thx)[rec['snap_hour'] >= 2])):.3f} K")

    print('T6 chi so')

    class Lin:
        def __init__(self, k): self.k = k
        def predict(self, X): return self.k * np.asarray(X)[:, 0]
    maps = {('E2', 'dis'): {'model': Lin(100.0), 'params': {}, 'cols': ('T_hx', 'T_wall')},
            ('E1', 'dis'): {'model': Lin(1.0), 'params': {}, 'cols': ('soc', 'T_hx')}}
    rng = np.random.default_rng(3)
    rows = [{'state_id': i, 'direction': 'dis', 'T_hx': float(rng.uniform(4, 6)), 'T_wall': 5.0, 'soc': 0.2,
             'SoP': 0.0, 'load': 'x', 'day': i % 10} for i in range(200)]
    for r in rows:
        r['SoP'] = 100.0 * r['T_hx']
    run = {'thx_hat': np.array([r['T_hx'] for r in rows]), 'twall_hat': np.full(200, 5.0), 'snap_hour': np.full(200, 5.0)}
    sc = A.score(A.run_rows(run, 'E2', rows, np.arange(200)), 'E2', maps, 'dis')
    m = A.metrics(sc)
    check('T6 uoc luong = that -> rmse do do = 0', m['rmse_do_kW'] < 1e-9 and m['qua_cao_do'] == 0.0)
    run2 = dict(run, thx_hat=run['thx_hat'] + 0.05)
    m2 = A.metrics(A.score(A.run_rows(run2, 'E2', rows, np.arange(200)), 'E2', maps, 'dis'))
    check('T6 lech T_hx 0,05 K x do doc 100 kW/K -> e_m = 5 kW', abs(m2['rmse_do_kW'] - 5.0) < 1e-9 and m2['qua_cao_do'] == 1.0,
          f"{m2['rmse_do_kW']:.3f}")
    check('T6 lan can thuc te: UA*dT - SoP', np.isfinite(m2['lan_can_vuot_eps']))

    print('T7 tieu chi')
    eps = C.EPS_P['dis']
    sel = {'P3A': (0, 5), 'P3B_i': (0,), 'P3A_them_1_HX': (0, 3, 5)}

    def M(r, q=0.0, lc=0.0):
        return {'rmse_do_kW': r, 'ci_rmse_do_kW': [r * 0.8, r * 1.2], 'qua_cao_do': q, 'lan_can_vuot_eps': lc}
    tab = {((0, 5), 'A'): M(1.0), ((0,), 'A'): M(1.5), (C.DEFAULT, 'A'): M(1.8), ((15, 29), 'A'): M(9.0), ((0, 3, 5), 'A'): M(0.9)}
    flt = {((0, 5), f): M(4.0) for f in C.FAULTS} | {((0, 3, 5), f): M(1.5) for f in C.FAULTS} | {(C.DEFAULT, f): M(1.6) for f in C.FAULTS}
    v = A.verdicts(tab, sel, flt, eps)
    check('T7 P3-A dat', v['P3A'] == 'dat')
    check('T7 P3-B dat ({0} <= mac dinh, {15,29} >= 2x {0,5})', v['P3B'] == 'dat')
    check('T7 P3-C can du phong + bo them 1 HX giu duoc', v['P3C'] == 'can_du_phong' and v['P3C_bo_them_1_HX_giu_duoc'])
    check('T7 P3-D dat khi lan can vuot <= 5 %', v['P3D'] == 'dat')
    tab_bad = dict(tab); tab_bad[((0, 5), 'A')] = M(3.0)
    check('T7 P3-A khong dat khi rmse > eps', A.verdicts(tab_bad, sel, flt, eps)['P3A'] == 'khong_dat')
    flt_bad = dict(flt); flt_bad[(C.DEFAULT, 'bias_am')] = M(1.6, lc=0.12)
    check('T7 P3-D khong dat khi mot loi lam lan can vuot 12 %', A.verdicts(tab, sel, flt_bad, eps)['P3D'] == 'khong_dat')
    tab_b = dict(tab); tab_b[((15, 29), 'A')] = M(1.5)
    check('T7 P3-B khong dat khi ngoai HX khong te hon 2x', A.verdicts(tab_b, sel, flt, eps)['P3B'] == 'khong_dat')
    dev_tab = {'E1': {C.set_key(s): {'nodes': s, 'rmse_do_kW': float(len(s) + (0 if s[0] == 0 else 5))} for s in C.SETS}}
    sl = A.select(dev_tab)['E1']
    check('T7 chon P3-A = bo <= 3 cam bien rmse nho nhat', sl['P3A'] == (0,), str(sl['P3A']))
    check('T7 chon P3-B(i) trong HX', all(x <= 5 for x in sl['P3B_i']), str(sl['P3B_i']))

    print(f"\n{'TAT CA DAT' if not FAIL else 'LOI: ' + ', '.join(FAIL)}")
    raise SystemExit(1 if FAIL else 0)


if __name__ == '__main__':
    main()
