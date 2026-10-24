"""Kiem ma P1 TRUOC khi co du lieu (de xuat muc 8). Nhe: vai giay CPU, khong ghi results/."""
import math

import numpy as np

from . import analyze as A
from . import config as C
from . import fluent_io as F
from .reference import MeteredPCM, load_fine_state, p_pred, r1_power, r2_power

FAIL = []


def check(name, ok, info=''):
    print(f"  [{'OK ' if ok else 'LOI'}] {name} {info}")
    if not ok:
        FAIL.append(name)


BASE = {('ran', 'dong', 'gan'): 0.05, ('ran', 'tan', 'xa'): 0.04, ('mat_pha', 'tan', 'gan'): -0.08,
        ('mat_pha', 'dong', 'xa'): 0.03, ('long', 'dong', 'gan'): 0.02, ('long', 'tan', 'xa'): 0.01}


def synth_rows(deltas, n_per=80, n_days=12, seed=0, ua_true=None, noise=0.0):
    """P_true = P_pred / (1 + delta_g) => e = delta_g dung tuyet doi (noise = 0). P_true(h) giam theo 1/(1 + 500/h)."""
    rng = np.random.default_rng(seed)
    rows, sid = [], 0
    for (phase, branch, fc), d in deltas.items():
        for k in range(n_per):
            direction = 'dis' if k % 2 else 'chg'
            dT = float(rng.uniform(0.3, 2.5))
            P_pred = C.UA_HX * dT / 1000.0
            for h in C.H_F_GRID:
                u = 0.0 if math.isinf(h) else 1.0 / h
                base = (ua_true * dT) if ua_true else P_pred / (1.0 + d)
                P_true = base / (1.0 + 500.0 * u) * (1.0 + noise * rng.standard_normal())
                rows.append({'state_id': sid, 'load': 'synth', 'day': int(k % n_days), 'direction': direction,
                             'h_f': h, 'dT': dT, 'P_pred': P_pred, 'P_true': P_true, 'phase': phase,
                             'branch': branch, 'front_class': fc, 'since_rev': '>4h', 'front_outside_hx': True})
            sid += 1
    return rows


def drop(deltas, *keys):
    return {k: v for k, v in deltas.items() if k not in keys}


def lin(deltas, seed, **kw):
    return synth_rows(deltas, seed=seed, ua_true=40.0, **kw)


def _u(h):
    return 0.0 if math.isinf(h) else 1.0 / h


def test_analysis():
    print('A. phan tich')
    rows = A.add_bind(synth_rows(BASE))
    inf_rows = [r for r in rows if math.isinf(r['h_f'])]
    want = {f'{ph}|{br}': d for (ph, br, _fc), d in BASE.items()}
    for g, rr in A.by_group(inf_rows).items():
        m = A.metrics(rr)
        check(f'A1 thu lai delta {g}', abs(m['median_e'] - want[g]) < 1e-12, f"{m['median_e']:+.4f}")

    res = A.evaluate(synth_rows(BASE, seed=1), synth_rows(BASE, seed=2))
    check('A2 Q2 an toan dat (delta <= 0,10)', res['Q2']['safe_verdict'] == 'dat')
    bad = dict(BASE)
    bad[('mat_pha', 'tan', 'gan')] = 0.30
    res_bad = A.evaluate(synth_rows(bad, seed=1), synth_rows(bad, seed=2))
    check('A2 Q2 an toan KHONG dat (mot nhom +0,30)', res_bad['Q2']['safe_verdict'] == 'khong_dat')
    check('A2 Q3 khong dat khi du bao cao 50 %', res['Q3']['verdict'] == 'khong_dat', f"frac {res['Q3']['frac_over_eps']:.2f}")
    ok = A.evaluate(lin(BASE, 1), lin(BASE, 2))
    check('A2 Q1 dat khi P_true = UA*.dT (ca hai lop)', ok['Q1']['verdict'] == 'dat'
          and ok['Q1']['Q1a_moi_trang_thai']['verdict_h_f_ref'] == 'dat'
          and ok['Q1']['Q1b_vung_tran_chan']['verdict_h_f_ref'] == 'dat')
    rows_q1 = lin(BASE, 2)
    for r in rows_q1:
        if r['phase'] == 'mat_pha':
            r['P_true'] *= 0.6
    nl = A.evaluate(lin(BASE, 1), rows_q1)
    check('A2 Q1 khong dat khi mot nhom lech 40 %', nl['Q1']['verdict'] == 'khong_dat')

    ua = A.fit_ua_star(synth_rows(BASE, seed=3, ua_true=40.0, noise=0.02), float('inf'))
    check('A3 UA* ~ 40 kW/K', abs(ua - 40.0) / 40.0 < 0.01, f'{ua:.3f}')

    def one(d):
        return A.add_bind(synth_rows({('ran', 'dong', 'gan'): d}))
    hs, _ = A.h_f_star(one(0.0))
    check('A4 h_f* = inf khi khop Dirichlet', math.isinf(hs), str(hs))
    hs, _ = A.h_f_star(one(-0.5))
    check('A4 h_f* = 500', abs(hs - 500.0) < 1e-6, f'{hs:.3f}')
    hs, _ = A.h_f_star(one(-0.55))
    check('A4 h_f* = 409 < 500 -> bao ngoai dai', hs == -1.0, str(hs))
    hs, _ = A.h_f_star(one(-0.8))
    check('A4 h_f* < 500 -> bao ngoai dai', hs == -1.0, str(hs))
    t409 = [dict(x, P_true=x['P_pred'] / 0.45 / (1 + 500 * _u(x['h_f']))) for x in lin(BASE, 2)]
    r = A.evaluate(lin(BASE, 1), t409)
    check('A4 kha tin KHONG dat khi h_f* = 409 < 500', r['Q2']['credible_verdict'] == 'khong_dat', str(r['Q2']['h_f_star']))
    t600 = [dict(x, P_true=x['P_pred'] / (1 / 1.6) / (1 + 500 * _u(x['h_f']))) for x in lin(BASE, 2)]
    r = A.evaluate(lin(BASE, 1), t600)
    check('A4 kha tin dat khi h_f* = 833 >= 500', r['Q2']['credible_verdict'] == 'dat', str(r['Q2']['h_f_star']))

    rr = [r for r in A.add_bind(synth_rows({('ran', 'dong', 'gan'): 0.05}, n_per=200, n_days=40, seed=4, noise=0.05))
          if math.isinf(r['h_f'])]
    true_med = float(np.median(A.rel_errors(rr)))
    ci = A.bootstrap_ci(rr, A._stat('median_e'), n_boot=500)
    check('A5 CI95 chua trung vi mau', ci[0] <= true_med <= ci[1], f'{ci}')

    few = synth_rows(BASE | {('long', 'qua_lanh', 'xa'): 0.0})
    few = [r for r in few if not (r['branch'] == 'qua_lanh' and r['state_id'] % 80 >= 10)]
    res = A.evaluate(synth_rows(BASE, seed=5), few)
    g = res['Q2']['safe_groups'].get('long|qua_lanh', {})
    check('A6 nhom < MIN_GROUP_N -> khong_du_mau', g.get('verdict') == 'khong_du_mau', str(g.get('n_rel')))

    p = drop(BASE, ('mat_pha', 'dong', 'xa'))
    r7 = A.evaluate(lin(p, 1), lin(p, 2))
    cov = r7['Q1']['Q1a_moi_trang_thai']['by_h_f']['1000']['critical_coverage']['n_rel']
    check('A7 thieu mat_pha|dong -> Q1-a va Q1 khong_ket_luan',
          r7['Q1']['Q1a_moi_trang_thai']['verdict_h_f_ref'] == 'khong_ket_luan'
          and r7['Q1']['verdict'] == 'khong_ket_luan' and r7['Q1']['verdict_h_f_inf'] == 'khong_ket_luan', str(cov))
    p = drop(BASE, ('ran', 'tan', 'xa'))
    r7b = A.evaluate(lin(p, 1), lin(p, 2))
    check('A7b thieu chg|ran|xa -> Q1-b va Q1 khong_ket_luan',
          r7b['Q1']['Q1b_vung_tran_chan']['verdict_h_f_ref'] == 'khong_ket_luan'
          and r7b['Q1']['Q1a_moi_trang_thai']['verdict_h_f_ref'] == 'dat' and r7b['Q1']['verdict'] == 'khong_ket_luan')
    rows_c = lin(p, 2)
    for r in rows_c:
        if r['phase'] == 'mat_pha':
            r['P_true'] *= 0.6
    r7c = A.evaluate(lin(p, 1), rows_c)
    check('A7c a truot + b khong ket luan -> Q1 khong_dat', r7c['Q1']['verdict'] == 'khong_dat')
    r7d = A.evaluate(lin(BASE, 1), lin(BASE | {('long', 'dong', 'nhao_lan_rong'): 0.0}, 2))
    check('A7d nhao_lan_rong khong then chot', r7d['Q1']['verdict'] == 'dat')
    check('A7e then chot Q1-b dung 4 nhom',
          sorted(A.CRITICAL_B) == ['chg|ran|gan', 'chg|ran|xa', 'dis|long|gan', 'dis|long|xa'])

    def bend(rows):
        for r in rows:
            if math.isinf(r['h_f']) and r['phase'] == 'mat_pha':
                r['P_true'] *= 0.6
        return rows
    r8 = A.evaluate(bend(lin(BASE, 1)), bend(lin(BASE, 2)))
    check('A8 Q1 dat o 1000, khong dat o inf, co ghi chu', r8['Q1']['verdict_h_f_ref'] == 'dat'
          and r8['Q1']['verdict_h_f_inf'] == 'khong_dat' and 'KHONG dat o h_f = inf' in r8['reading'])

    def tag(rows):
        for r in rows:
            r['policy'] = 'cuong_buc' if (r['state_id'] // 2) % 2 == 0 else 'rulebased'
            if r['policy'] == 'cuong_buc' and r['phase'] == 'mat_pha':
                r['P_true'] *= 0.5
        return rows
    r9 = A.evaluate_with_without_forced(tag(lin(BASE, 1, n_per=160)), tag(lin(BASE, 2, n_per=160)))
    check('A9 ket luan chinh bo cuong_buc, bao lech', r9['chinh_khong_cuong_buc']['Q1']['verdict'] == 'dat'
          and r9['phu_co_cuong_buc']['Q1']['verdict'] == 'khong_dat' and 'Q1.verdict_h_f_ref' in r9['lech_ket_luan']
          and any(d.startswith('Q1.Q1a_moi_trang_thai') for d in r9['lech_ket_luan']), str(r9['lech_ket_luan']))


def test_front_labels():
    print('A10. nhan vi tri mat pha')
    from .states import front_class, front_mm
    dx = C.CELL / C.N_COARSE * 1e3
    f = np.concatenate([np.ones(12), np.zeros(18)])
    check('A10 front_mm mat pha sac', abs(front_mm(f) - 12 * dx) < 1e-9, f'{front_mm(f):.3f} mm')
    check('A10 phan lop gan/xa o 15 mm', front_class(14.9) == 'gan' and front_class(15.0) == 'xa')
    f = np.concatenate([np.ones(6), np.full(24, 0.7)])
    check('A10 nhao lan rong -> nan', front_class(front_mm(f)) == 'nhao_lan_rong')


def coarse_state(T_profile):
    """Trang thai 30 nut nhat quan (H tu T theo twin env) — dung lai chinh PCMModel 30 nut."""
    m = MeteredPCM(length=C.CELL, n_nodes=C.N_COARSE, T_init=0.0, T_amb=0.0, U_amb=0.0, material='water')
    m.T = np.asarray(T_profile, dtype=float)
    m.hysteresis.reset(C.N_COARSE)
    m.hysteresis.melting[:] = m.T > -0.5
    m.H = m._T_to_H(m.T, Tc=m.hysteresis.center())
    m.hysteresis.update_from_H(m.H, m._band_enthalpy)
    Tc = m.hysteresis.center()
    m.phase_fraction = m._get_phase_fraction(m.H, Tc)
    m.T = m._H_to_T(m.H, Tc)
    return m


def test_reference():
    print('B. tham chieu')
    from src.agents.env_config import make_train_env_config
    from src.environment.pcm_env import PCMStorageEnv
    env = PCMStorageEnv(make_train_env_config(domain_randomization=False))
    check('B1 UA_hx trung env', abs(env.UA_hx() - C.UA_HX) < 1e-6, f'{C.UA_HX / 1000:.2f} kW/K')
    check('B1 A_total, n_hx trung env', abs(env.A_total - C.A_TOTAL) < 1e-9 and env.n_hx == C.N_HX)
    check('B1 p_pred trung env.P_phys_max', abs(p_pred(env.pcm.T, 'dis') - env.P_phys_max('discharge')) < 1e-9
          and abs(p_pred(env.pcm.T, 'chg') - env.P_phys_max('charge')) < 1e-9)
    del env

    prof = np.concatenate([np.full(6, 3.0), [0.1], np.full(23, -3.0)])
    cs = coarse_state(prof)
    fine = load_fine_state(MeteredPCM(length=C.CELL, n_nodes=C.N_FINE, T_init=0.0, T_amb=0.0, U_amb=0.0,
                                      material='water'), cs.H, cs.hysteresis.melting)
    check('B2 anh xa bao toan nang luong', abs(fine.get_total_energy() - cs.get_total_energy())
          <= 1e-9 * abs(cs.get_total_energy()))
    check('B2 dao truc: nut cuoi min = nut 0 tho', abs(fine.T[-1] - cs.T[0]) < 1e-12 and abs(fine.T[0] - cs.T[-1]) < 1e-12)

    ps = {}
    for d in ('dis', 'chg'):
        ps[d] = [r1_power(cs.H, cs.hysteresis.melting, d, h)['P_true'] for h in C.H_F_GRID]
        check(f'B3 P_true > 0 ({d})', all(p > 0 for p in ps[d]), ' '.join(f'{p:.0f}' for p in ps[d]))
        check(f'B4 giam don dieu theo h_f ({d})', all(a > b for a, b in zip(ps[d], ps[d][1:])))
    g4 = r1_power(cs.H, cs.hysteresis.melting, 'chg', 1000.0)['g4_imbalance']
    check('B5 G4 bao toan', g4 <= C.G4_TOL, f'{g4:.2e}')

    liq = coarse_state(np.full(30, 2.0))
    p1 = r1_power(liq.H, liq.hysteresis.melting, 'chg', float('inf'))['P_true']
    p2 = r2_power(liq.T, 'chg')['P_true']
    check('B6 R1 ~ R2 (long dong nhat, nap, h_f=inf)', abs(p2 - p1) / p1 < 0.10, f'R1 {p1:.0f} R2 {p2:.0f} kW')

    cold = coarse_state(np.full(30, C.T_CHILLER))
    check('B7 tran nap = 0 khi T_hx = T_chiller', p_pred(cold.T, 'chg') == 0.0)


def test_fluent_io():
    print('C. doc Fluent (run main co san)')
    if not F.available('main'):
        check('C0 co data/ansys/main', False)
        return
    snaps = F.list_snapshots('main')
    check('C1 12 anh chup', len(snaps) == 12, str(sorted(snaps)))
    t, q = F.read_report(F.run_dir('main') + '/wall_hx_heat_rate.out')
    check('C2 .out: 7200 dong, t cuoi 1800 s, q < 0', len(t) == 7200 and abs(t[-1] - 1800) < 1e-6 and q.max() < 0)
    rows = F.fluent_windows('main')
    check('C3 cua so 120 s: bo moc 1800 s', len(rows) == 11 and all(r['direction'] == 'chg' for r in rows))
    eb = F.fluent_energy_balance('main')
    check('C4 can bang nang luong Fluent < 1 %', eb['imbalance'] < 0.01, f"{eb['imbalance'] * 100:.2f} %")


def main():
    test_analysis()
    test_front_labels()
    test_reference()
    test_fluent_io()
    print(f"\n{'TAT CA DAT' if not FAIL else 'LOI: ' + ', '.join(FAIL)}")
    raise SystemExit(1 if FAIL else 0)


if __name__ == '__main__':
    main()
