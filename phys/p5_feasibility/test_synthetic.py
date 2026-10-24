
import argparse
import math

import numpy as np

from . import calib as K
from . import config as C
from . import rollout as R

FAIL = []


def check(name, ok, info=''):
    print(f"  [{'OK ' if ok else 'LOI'}] {name} {info}")
    if not ok:
        FAIL.append(name)


def t_days():
    print('T1 ngay')
    test, cal = C.days_test(), C.days_cal()
    cal2 = C.days_cal(2)
    ex = set(C.excluded_days())
    check('T1 so ngay', len(test) == 28 and len(cal) == 28 and len(cal2) == 56, f'pool {len(C.day_pool())}')
    check('T1 roi nhau va ngoai tap da dung', not (set(test) & set(cal2)) and not ((set(test) | set(cal2)) & ex))
    check('T1 khoi them la phan mo rong', set(cal) <= set(C.days_cal(1)) <= set(cal2))
    check('T1 tat dinh', C.days_test() == test and C.days_cal() == cal)
    print(f'     tap kiem P5: {test}\n     hieu chuan : {cal}')


def t_conformal():
    print('T2 phan vi conformal')
    e = np.arange(1, 20, dtype=float)
    check('T2 n=19, alpha 0,05 -> k = 19 -> 19', K.conformal_q(e, 0.05) == 19.0)
    check('T2 n=19, alpha 0,10 -> k = 18 -> 18', K.conformal_q(e, 0.10) == 18.0)
    check('T2 k > n -> max', K.conformal_q(e[:5], 0.05) == 5.0)
    check('T2 alpha >= 1 -> min; rong -> nan', K.conformal_q(e, 1.0) == 1.0 and math.isnan(K.conformal_q([], 0.05)))
    rng = np.random.default_rng(0)
    miss = [np.mean(rng.normal(size=2000) > K.conformal_q(rng.normal(size=300), 0.05)) for _ in range(400)]
    check('T2 phu doc lap: P(e > q) <= alpha', float(np.mean(miss)) <= 0.05 + 0.003, f'{np.mean(miss):.4f}')


def fake_log(n_days=12, per_day=60, bias=0.0, seed=0, S_level=200.0, chg_bind=True):
    rng = np.random.default_rng(seed)
    n = n_days * per_day
    S_dis = np.full(n, S_level)
    S_chg = np.full(n, S_level if chg_bind else 1000.0)
    e_dis, e_chg = rng.normal(bias, 3.0, n), rng.normal(bias, 3.0, n)
    return {'day': np.repeat(np.arange(n_days), per_day), 'step': np.tile(np.arange(per_day), n_days),
            'S_dis': S_dis, 'S_chg': S_chg, 'Shat_dis': S_dis + e_dis, 'Shat_chg': S_chg + e_chg,
            'a_final': np.where(np.arange(n) % 2 == 0, 0.5, -0.5)}


def t_calibrate():
    print('T3 hieu chuan + quy tac thieu mau')
    lg = fake_log()
    cal = K.calibrate(lg)
    e, _ = K.scores(lg, 'dis')
    check('T3 q = phan vi conformal cua e vung chan co lenh xa', cal['dis']['q'] == K.conformal_q(e, C.ALPHA) and cal['dis']['n'] == 360)
    check('T3 chi lay buoc co lenh theo chieu', np.array_equal(e, (lg['Shat_dis'] - lg['S_dis'])[::2]))
    check('T3 du mau (360 buoc, 12 ngay)', cal['dis']['du_mau'] and cal['chg']['du_mau'])
    few = K.calibrate(fake_log(n_days=8, per_day=60))
    check('T3 < 10 ngay -> thieu mau', not few['dis']['du_mau'])
    own = K.calibrate(fake_log(chg_bind=False))
    check('T3 nap ngoai vung chan -> n = 0', own['chg']['n'] == 0 and not own['chg']['du_mau'])
    q, src = K.resolve_q(own, pooled=cal)
    check('T3 nap thieu mau -> gop bo dieu khien', src == {'dis': 'rieng', 'chg': 'gop_bo_dieu_khien'} and q['chg'] == cal['chg']['q'])
    q2, src2 = K.resolve_q(own, pooled=own)
    check('T3 gop van thieu -> None (L-UA)', q2['chg'] is None and src2['chg'] == 'khong_du_mau')


def t_k1():
    print('T4 K1')
    def run_fn(q):
        b = 2.0 + 0.1 * (6.0 - q['dis'])
        return fake_log(bias=b, seed=int(round(q['dis'] * 10)) % 97)
    q0 = {'dis': 0.0, 'chg': 0.0}
    q, info = K.k1_iterate(run_fn, q0)
    check('T4 hoi tu < 3 vong, |dq| < 1 kW', info['hoi_tu'] and info['chuoi'][-1]['delta']['dis'] < 1.0, f"{info['so_vong']} vong, q {q['dis']:.2f}")
    check('T4 q tra ve = q(k+1) vong cuoi', q == info['chuoi'][-1]['q'])
    osc = iter([3.0, 9.0, 3.0, 9.0])
    def run_osc(q):
        return fake_log(bias=next(osc))
    _q, inf2 = K.k1_iterate(run_osc, q0)
    check('T4 dao dong -> dung o 3 vong, hoi_tu False', not inf2['hoi_tu'] and inf2['so_vong'] == 3 and len(inf2['chuoi']) == 4)


def t_aci():
    print('T5 ACI')
    rng = np.random.default_rng(1)
    k0 = rng.normal(0.0, 3.0, 1000)
    aci = K.ACI({'dis': k0, 'chg': k0})
    q_static = K.conformal_q(k0, C.ALPHA)
    v_static, v_aci = [], []
    for _ in range(20000):
        e = rng.normal(2.0, 3.0)
        v_static.append(e > q_static)
        v = e > aci.q('dis')
        v_aci.append(v)
        aci.update('dis', v)
    check('T5 q tinh vo (> 2 alpha)', np.mean(v_static) > 2 * C.ALPHA, f'{np.mean(v_static):.3f}')
    check('T5 ACI dua ve alpha (+-1 diem %)', abs(np.mean(v_aci[5000:]) - C.ALPHA) < 0.01, f'{np.mean(v_aci[5000:]):.4f}')
    a2 = K.ACI({'dis': k0, 'chg': k0}, alpha_t={'dis': -0.1, 'chg': 1.2})
    check('T5 alpha_t <= 0 -> max, >= 1 -> min', a2.q('dis') == float(np.max(k0)) and a2.q('chg') == float(np.min(k0)))
    a3 = K.ACI({'dis': k0, 'chg': k0})
    a3.update('chg', True)
    check('T5 cap nhat tung chieu', a3.alpha_t['dis'] == C.ALPHA and abs(a3.alpha_t['chg'] - (C.ALPHA + C.ACI_GAMMA * (C.ALPHA - 1))) < 1e-15)


def t_metrics():
    print('T6 chi so')
    lg = {'day': np.array([0, 0, 0, 0, 1, 1]), 'step': np.arange(6),
          'S_dis': np.array([100.0, 100.0, 100.0, 500.0, 100.0, 100.0]), 'S_chg': np.full(6, 1000.0),
          'Shat_dis': np.array([110.0, 100.0, 90.0, 500.0, 100.0, 100.0]), 'Shat_chg': np.full(6, 1000.0),
          'a_final': np.array([0.6, 0.6, 0.3, 0.9, 0.005, -0.5]), 'load': np.array([1000.0, 101.0, 1000.0, 1000.0, 1000.0, 1000.0]),
          'P_del_dis': np.array([100.0, 100.0, 69.0, 207.0, 0.0, 0.0]), 'P_del_chg': np.array([0.0] * 5 + [97.5]),
          'Pbar_dis': np.array([90.0, 100.0, 120.0, 230.0, 100.0, 100.0]), 'Pbar_chg': np.full(6, 300.0)}
    r, n = K.infeasible_rate(lg, 'dis')
    check('T6 lenh khong kha thi: mau so 3 (vung chan, co lenh xa), tu so 1', n == 3 and abs(r - 1 / 3) < 1e-12, f'{r:.3f} / {n}')
    mv = K.measured_violation(lg, 'dis')
    check('T6 vi pham do duoc: buoc 0 (138 - 100 > 2,3), khong buoc 1 (101 - 100)', mv.tolist() == [True, False, False, False, False, False])
    ob = K.overblock(lg, 'dis')
    check('T6 chan thua: (10 + 0 + 0 + 0 + 0) / 5 buoc vung chan', abs(ob['TB_kW_vung_chan'] - 2.0) < 1e-12 and ob['n_vung_chan'] == 5)
    check('T6 phu tren buoc vung chan co lenh xa: e = [10, 0, -10] -> 1/3', abs(K.coverage_miss(lg, 5.0, 'dis') - 1 / 3) < 1e-12)


def t_ceiling():
    print('T7 tran p1_dir')
    check('T7 UA_dir trung check_p5 (kW/K)', abs(C.UA_DIR['dis'] - 180.2 * 507.6 / 1000) < 1e-9 and abs(C.UA_DIR['chg'] - 260.1 * 507.6 / 1000) < 1e-9)
    check('T7 A_TOTAL = 507,6', abs(C.A_TOTAL - 507.6) < 0.05, f'{C.A_TOTAL:.3f}')
    check('T7 tran xa tai T_hx = 0: 7 K x UA_dir', abs(float(K.ceiling(0.0, 'dis')) - 7.0 * C.UA_DIR['dis']) < 1e-9)
    check('T7 ty le voi s, cat o 0', abs(float(K.ceiling(0.0, 'chg', 0.35)) - 0.35 * 5.0 * C.UA_DIR['chg']) < 1e-9 and float(K.ceiling(8.0, 'dis')) == 0.0)


def t_consts():
    print('T8 hang so')
    from src.environment.pcm_env import ACTION_DEADBAND
    check('T8 vung chet = env', C.ACTION_DEADBAND == ACTION_DEADBAND)
    check('T8 lan can UA khong them khoa', R.guard_overrides('UA') == {})
    ov = R.overrides('S2b', 'K1', q={'dis': 7.0, 'chg': None})
    check('T8 overrides K1 S2b', ov['guard_mode'] == 'sop' and ov['guard_q'] == {'dis': 7.0, 'chg': None} and ov['hx_area_scale'] == 0.35
          and ov['plant_ua'] == 'p1_dir' and ov['obs_sensor'] == 'O0')
    check('T8 S3 doi tai, khong vao overrides', R.load_scenario('S3') == 'hanoi_overload_130' and 'load_scenario' not in R.overrides('S3', 'UA'))


def t_env():
    print('T9 lop boc tren env hien tai (1 ngay RuleBased, plant cu)')
    from src import evaluate as EV
    day = C.days_cal()[0]
    env = EV.make_env(safety=True, load_scenario='hanoi', overrides=R.overrides('S1', 'UA', plant=False))
    lg = R.StepLogger(EV.make_rulebased_policy(), day)
    EV.run_episode(env, day, lg)
    log = lg.finish(env)
    check('T9 720 buoc', len(log['step']) == 720)
    ua_nom = env.UA_hx() / 1000.0
    for d in C.DIRS:
        same_dT = np.allclose(log[f'S_{d}'] / C.UA_DIR[d], K.ceiling(log['T_hx'], d) / C.UA_DIR[d])
        check(f'T9 {d}: S/UA_dir = dT(T_hx that)', same_dT)
    env2 = EV.make_env(safety=True, load_scenario='hanoi', overrides=R.overrides('S1', 'UA', plant=False))
    obs, info = env2.reset(seed=day, options={'day': day, 'T_init': EV.EVAL_T_INIT, 'SoC_init': EV.EVAL_SOC_INIT})
    act = EV.make_rulebased_policy()
    ok_true, ok_hat = True, True
    for t in range(60):
        S = float(K.ceiling(np.mean(env2.pcm.T[:env2.n_hx]), 'dis')) * ua_nom / C.UA_DIR['dis']
        ok_true &= abs(S - env2.P_phys_max('discharge')) < 1e-9
        f = env2._est.features()
        Sh = float(K.ceiling(f['T_hx'], 'dis')) * ua_nom / C.UA_DIR['dis']
        ok_hat &= abs(Sh - f['P_phys_dis']) < 1e-6
        obs, _r, term, trunc, info = env2.step(np.array([act(env2, obs, info)]))
    check('T9 tran that (doi UA) = env.P_phys_max tung buoc', bool(ok_true))
    check('T9 tran uoc luong (doi UA) = P_phys_dis cua UKF trong env', bool(ok_hat))
    check('T9 cong suat thuc cap cong lai = bo dem env', abs(np.sum(log['P_del_dis']) * env.dt * 1000 - env.Q_discharge_J) < 1e-6 * max(1, env.Q_discharge_J)
          and abs(np.sum(log['P_del_chg']) * env.dt * 1000 - env.Q_charge_J) < 1e-6 * max(1, env.Q_charge_J))
    check('T9 khong step_log -> a_final, Pbar = NaN', bool(np.all(np.isnan(log['a_final'])) and np.all(np.isnan(log['Pbar_dis']))))
    if not hasattr(env, 'plant_ua'):
        try:
            R.run_days('rulebased', 'S1', 'UA', [day])
            check('T9 plant p1_dir tren env chua va -> TU CHOI', False)
        except SystemExit as e:
            check('T9 plant p1_dir tren env chua va -> TU CHOI', 'plant_ua' in str(e))
    else:
        _a, _p, lg2, _ = R.run_days('rulebased', 'S1', 'UA', [day])
        check('T9 env da va: plant p1_dir chay, a_final huu han, S tu env', bool(np.all(np.isfinite(lg2['a_final'])) and len(lg2['step']) == 720))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--env', action='store_true')
    a = ap.parse_args()
    t_days(); t_conformal(); t_calibrate(); t_k1(); t_aci(); t_metrics(); t_ceiling(); t_consts()
    if a.env:
        t_env()
    print(f"\n{'TAT CA DAT' if not FAIL else 'LOI: ' + ', '.join(FAIL)}")
    raise SystemExit(1 if FAIL else 0)


if __name__ == '__main__':
    main()
