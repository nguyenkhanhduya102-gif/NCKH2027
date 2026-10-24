"""Do TAC DONG cua viec Picard khong hoi tu len cac dai luong."""
import time
import numpy as np

from ..environment.pcm_env import PCMStorageEnv

DAY, P_MAX = 178, 10.0
N_SUB_REF = 400
N_SUB_CHECK = 1600


class ExplicitEnthalpy:
    """Enthalpy thuan, tuong minh. Dung ham cua twin de T(H), f(H), k(f)."""

    def __init__(self, twin):
        self.tw = twin
        self.n, self.dx = twin.n_nodes, twin.dx

    def advance(self, H0, Tc, Q, dt, n_sub):
        tw, n, dx = self.tw, self.n, self.dx
        H = np.asarray(H0, dtype=float).copy()
        h = dt / n_sub
        for _ in range(n_sub):
            T = tw._H_to_T(H, Tc)
            f = tw._get_phase_fraction(H, Tc)
            k = tw._thermal_conductivity(f)
            kface = 0.5 * (k[:-1] + k[1:])
            F = np.zeros(n + 1)
            F[1:n] = kface * (T[1:] - T[:-1]) / dx
            F[n] = tw.U_amb * (tw.T_amb - T[-1])
            H = H + h * ((F[1:] - F[:-1]) / dx + Q)
        return H


def _hx_quantities(env, T, H, Tc, a):
    idx, vol_hx = env._hx_geometry()
    T_hx = float(np.mean(T[idx]))
    if a < 0:
        P_phys = env.h_eff * max(0.0, T_hx - env.T_chiller) * vol_hx / 1000.0
    elif a > 0:
        P_phys = env.h_eff * max(0.0, env.T_return - T_hx) * vol_hx / 1000.0
    else:
        P_phys = float('nan')
    return T_hx, P_phys


def main():
    env = PCMStorageEnv({'safety_projection': True, 'P_max': P_MAX,
                         'physics_weight': 0.1})
    env.reset(seed=0, options={'day': DAY})
    tw = env.pcm
    ref = ExplicitEnthalpy(tw)

    H_traj = tw.H.copy()
    melt_traj = tw.hysteresis.melting.copy()
    H_traj_chk = tw.H.copy()
    melt_chk = tw.hysteresis.melting.copy()

    rows = []
    t0 = time.time()
    for t in range(env.max_steps):
        h = t / env.steps_per_hour
        a_cmd = -1.0 if h < 8 else (1.0 if 10 <= h < 18 else 0.0)

        H_b = tw.H.copy()
        f_b = tw.phase_fraction.copy()
        Tc_b = tw.hysteresis.center().copy()
        melt_b = tw.hysteresis.melting.copy()

        _, _, _, _, info = env.step(a_cmd)
        a = env.last_action
        Q = env.last_Q_source.copy()
        H_tw = tw.H.copy()
        T_tw = tw.T.copy()

        H_rf = ref.advance(H_b, Tc_b, Q, env.dt, N_SUB_REF)
        T_rf = tw._H_to_T(H_rf, Tc_b)
        T_tw_c = tw._H_to_T(H_tw, Tc_b)

        Thx_tw, Pp_tw = _hx_quantities(env, T_tw_c, H_tw, Tc_b, a)
        Thx_rf, Pp_rf = _hx_quantities(env, T_rf, H_rf, Tc_b, a)

        r_tw = env.residual.compute(H_b, H_tw, Q, env.dt, phase_fraction_before=f_b,
                                    lam_base=0.1)['r_hat']
        r_rf = env.residual.compute(H_b, H_rf, Q, env.dt, phase_fraction_before=f_b,
                                    lam_base=0.1)['r_hat']
        dH = float(np.sqrt(np.mean((H_tw - H_rf) ** 2)) * tw.dx * tw.n_nodes) / env.E_char

        Tc_traj = np.where(melt_traj, tw.hysteresis.T_melt, tw.hysteresis.T_freeze)
        H_new = ref.advance(H_traj, Tc_traj, Q, env.dt, N_SUB_REF)
        dHt = H_new - H_traj
        melt_traj = melt_traj.copy()
        melt_traj[dHt > 1e3] = True
        melt_traj[dHt < -1e3] = False
        H_traj = H_new
        SoC_traj = 1.0 - float(np.mean(tw._get_phase_fraction(H_traj, Tc_traj)))
        Thx_traj = float(np.mean(tw._H_to_T(H_traj, Tc_traj)[:env.n_hx]))

        if t % 10 == 0:
            Tc_c = np.where(melt_chk, tw.hysteresis.T_melt, tw.hysteresis.T_freeze)
            H_c1 = ref.advance(H_b, Tc_b, Q, env.dt, N_SUB_CHECK)
            self_err = float(np.sqrt(np.mean((H_c1 - H_rf) ** 2)) * tw.dx * tw.n_nodes) / env.E_char
        else:
            self_err = np.nan

        rows.append(dict(
            t=t, a=a, unres=int(tw.substep_unresolved), jump=float(tw.picard_jump),
            Thx_tw=Thx_tw, Thx_rf=Thx_rf, Pp_tw=Pp_tw, Pp_rf=Pp_rf,
            r_tw=r_tw, r_rf=r_rf, dH=dH, self_err=self_err,
            SoC_tw=info['SoC'], SoC_traj=SoC_traj,
            Thx_traj=Thx_traj, Thx_tw_state=float(np.mean(T_tw[:env.n_hx])),
        ))
    elapsed = time.time() - t0

    R = {k: np.array([r[k] for r in rows], dtype=float) for k in rows[0]}
    act = np.abs(R['a']) > 0.01
    unres = R['unres'] > 0

    print("=" * 78)
    print(f"TAC DONG PICARD KHONG HOI TU — env that, P_max={P_MAX} kW, ngay {DAY}, "
          f"{len(rows)} buoc ({elapsed:.0f}s)")
    print("=" * 78)
    print(f"Buoc khong hoi tu: {unres.sum()}/{len(rows)} ({100*unres.mean():.0f}%), "
          f"jump max {R['jump'].max():.2f} K; buoc co hanh dong: {act.sum()}")
    se = R['self_err'][~np.isnan(R['self_err'])]
    print(f"Tu kiem nghiem chuan (dt_sub 0,3 s vs 0,075 s): dH/E_char TB {se.mean():.2e}, max {se.max():.2e}")

    print("\n[1] SAI SO MOT BUOC (twin vs chuan, cung trang thai dau, cung Q)")
    dT = np.abs(R['Thx_tw'] - R['Thx_rf'])
    print(f"  T_hx   : TB {dT.mean():.3f} K, max {dT.max():.3f} K, "
          f"buoc >0,1 K: {(dT>0.1).sum()}, >0,5 K: {(dT>0.5).sum()}")
    m = act & ~np.isnan(R['Pp_rf']) & (R['Pp_rf'] > 1e-6)
    dP = np.abs(R['Pp_tw'][m] - R['Pp_rf'][m]) / R['Pp_rf'][m] * 100
    print(f"  P_phys : lech tuong doi TB {dP.mean():.2f} %, max {dP.max():.2f} % "
          f"(tren {m.sum()} buoc co hanh dong)")
    mr = R['r_rf'] > 1e-9
    dr = np.abs(R['r_tw'][mr] - R['r_rf'][mr]) / R['r_rf'][mr] * 100
    print(f"  r_hat  : chuan TB {R['r_rf'].mean():.4f}, twin TB {R['r_tw'].mean():.4f}; "
          f"lech tuong doi TB {dr.mean():.1f} %, median {np.median(dr):.1f} %, "
          f"buoc >10 %: {(dr>10).sum()}/{mr.sum()}")
    print(f"  H (L2) : dH/E_char TB {R['dH'].mean():.2e}, max {R['dH'].max():.2e}")
    print(f"  Tren cac buoc KHONG hoi tu: T_hx TB {dT[unres].mean():.3f} K; "
          f"hoi tu: {dT[~unres].mean():.3f} K")

    print("\n[2] SAI SO TICH LUY 24 h (open-loop, cung chuoi Q)")
    dS = R['SoC_tw'] - R['SoC_traj']
    dTt = R['Thx_tw_state'] - R['Thx_traj']
    print(f"  SoC    : RMS {np.sqrt(np.mean(dS**2)):.4f}, max |.| {np.abs(dS).max():.4f}, "
          f"cuoi ngay twin {R['SoC_tw'][-1]:.4f} vs chuan {R['SoC_traj'][-1]:.4f}")
    print(f"  T_hx   : RMS {np.sqrt(np.mean(dTt**2)):.3f} K, max |.| {np.abs(dTt).max():.3f} K")

    print("\n[TIEU CHI]")
    print("  Giu Picard neu: T_hx mot buoc TB < 0,1 K, P_phys < 2 %, r_hat median < 10 %, SoC 24 h RMS < 0,01.")
    print("  Nguoc lai -> chuyen enthalpy thuan (+NCZ).")


def _run_env_rows(hysteresis, fn_per_step):
    env = PCMStorageEnv({'safety_projection': True, 'P_max': P_MAX,
                         'physics_weight': 0.1})
    tw = env.pcm
    if not hysteresis:
        tw.T_freeze = tw.T_melt
        tw.hysteresis.T_freeze = tw.T_melt
    env.reset(seed=0, options={'day': DAY})
    ref = ExplicitEnthalpy(tw)
    rows = []
    for t in range(env.max_steps):
        h = t / env.steps_per_hour
        a = -1.0 if h < 8 else (1.0 if 10 <= h < 18 else 0.0)
        H_b, f_b = tw.H.copy(), tw.phase_fraction.copy()
        Tc_b, m_b = tw.hysteresis.center().copy(), tw.hysteresis.melting.copy()
        env.step(a)
        rows.append(fn_per_step(env, tw, ref, H_b, f_b, Tc_b, m_b, env.last_Q_source.copy()))
    return np.array(rows, dtype=float)


def _rhat(env, H_b, H_a, Q, f_b):
    return env.residual.compute(H_b, H_a, Q, env.dt, phase_fraction_before=f_b,
                                lam_base=0.1)['r_hat']


def _med_rel(a, b):
    m = b > 1e-9
    return float(np.median(np.abs(a[m] - b[m]) / b[m] * 100))


def isolate_hysteresis():
    """Tach nguyen nhan: Picard hay hysteresis?."""
    print("\n" + "=" * 78)
    print("TACH NGUYEN NHAN: PICARD hay HYSTERESIS?")
    print("=" * 78)

    def f_off(env, tw, ref, H_b, f_b, Tc_b, m_b, Q):
        H_rf = ref.advance(H_b, Tc_b, Q, env.dt, N_SUB_REF)
        dH = float(np.sqrt(np.mean((tw.H - H_rf) ** 2)) * tw.dx * tw.n_nodes) / env.E_char
        return (int(tw.substep_unresolved), dH, _rhat(env, H_b, tw.H, Q, f_b), _rhat(env, H_b, H_rf, Q, f_b))
    R = _run_env_rows(False, f_off)
    print(f"(a) Hysteresis TAT : khong HT {int(R[:,0].sum())}/{len(R)}, dH/E_char TB {R[:,1].mean():.3f}, "
          f"r_hat twin {R[:,2].mean():.3f} vs chuan {R[:,3].mean():.3f}, lech median {_med_rel(R[:,2], R[:,3]):.1f} %")

    def f_on(env, tw, ref, H_b, f_b, Tc_b, m_b, Q):
        from ..digital_twin.hysteresis import HysteresisModel
        out = []
        for n_upd in (1, 16, 400):
            hy = HysteresisModel(tw.hysteresis.T_melt, tw.hysteresis.T_freeze, mode=tw.hysteresis.mode)
            hy.melting = m_b.copy()
            H = H_b.copy()
            for _ in range(n_upd):
                Tc = hy.center()
                H_new = ref.advance(H, Tc, Q, env.dt / n_upd, N_SUB_REF // n_upd)
                hy.update_from_H(H_new, tw._band_enthalpy, dH=H_new - H)
                H = H_new
            out.append(_rhat(env, H_b, H, Q, f_b))
        flips = int(np.sum(np.diff(tw.hysteresis.melting.astype(int)) != 0))
        return (_rhat(env, H_b, tw.H, Q, f_b), *out, flips)
    R = _run_env_rows(True, f_on)
    print(f"(b) Hysteresis BAT, nghiem chuan doi tan suat cap nhat co: r_hat TB "
          f"1x={R[:,1].mean():.3f}  16x={R[:,2].mean():.3f}  400x={R[:,3].mean():.3f}  (twin={R[:,0].mean():.3f})")
    print(f"    lech median: 1x vs 400x = {_med_rel(R[:,1], R[:,3]):.0f} %, 16x vs 400x = {_med_rel(R[:,2], R[:,3]):.1f} %, "
          f"twin vs 16x = {_med_rel(R[:,0], R[:,2]):.1f} %")
    print(f"(c) Cap node ke nhau KHAC nhanh hysteresis (ban co): TB {R[:,4].mean():.1f} / 29 moi buoc")


if __name__ == '__main__':
    main()
    isolate_hysteresis()
