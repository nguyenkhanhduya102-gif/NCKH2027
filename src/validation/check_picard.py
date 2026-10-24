"""Kiem tra hoi tu cua vong lap Picard trong twin 1D (PCMModel.step)."""
import numpy as np
from scipy.linalg import solve_banded

from ..digital_twin.pcm_model import PCMModel

DT = 120.0
N_LIST = (1, 2, 3, 4, 6, 10)

N_SUB_REF = 16


def _make_twin():
    return PCMModel(length=0.025, n_nodes=30, T_init=-5.0, T_amb=25.0,
                    U_amb=0.5, material='water')


def picard_solve(twin, H_old, Q, dt, n_iter, T_old=None):
    """Ban sao chinh xac vong lap trong PCMModel.step, nhung so vong tuy y."""
    n, dx = twin.n_nodes, twin.dx
    beta = dt / (dx * dx)
    Tc = twin.hysteresis.center()
    if np.size(Tc) == 1:
        Tc = np.full(n, float(Tc))

    if T_old is None:
        T_old = twin._H_to_T(H_old, Tc)
    T_old = np.asarray(T_old, dtype=float)
    T_new, H_new = T_old.copy(), H_old.copy()

    for _ in range(n_iter):
        f = twin._get_phase_fraction(H_new, Tc)
        k = twin._thermal_conductivity(f)
        kface = 0.5 * (k[:-1] + k[1:])
        c_app = twin._apparent_heat_capacity(T_new, Tc)

        kL, kR = np.zeros(n), np.zeros(n)
        kL[1:] = kface
        kR[:-1] = kface

        diag = c_app + beta * (kL + kR)
        sup = -beta * kR
        sub = -beta * kL
        rhs = c_app * T_old + Q * dt
        diag[-1] += twin.U_amb * dt / dx
        rhs[-1] += twin.U_amb * twin.T_amb * dt / dx

        ab = np.zeros((3, n))
        ab[0, 1:] = sup[:-1]
        ab[1, :] = diag
        ab[2, :-1] = sub[1:]
        T_new = solve_banded((1, 1), ab, rhs)

        F = np.zeros(n + 1)
        F[1:n] = kface * (T_new[1:] - T_new[:-1]) / dx
        F[0] = 0.0
        F[n] = twin.U_amb * (twin.T_amb - T_new[-1])
        H_new = H_old + dt * ((F[1:] - F[:-1]) / dx + Q)

    return T_new, H_new


def reference_solution(twin, H_old, T_old, Q, dt, n_sub=N_SUB_REF):
    """Nghiem chuan bang cach chia dt thanh n_sub buoc con, dung chinh twin.step."""
    saved = (twin.H.copy(), twin.T.copy(),
             twin.hysteresis.get_hysteresis_state(), twin.phase_fraction.copy())
    twin.H, twin.T = H_old.copy(), T_old.copy()
    for _ in range(n_sub):
        twin.step(Q, dt / n_sub)
    T_ref, H_ref = twin.T.copy(), twin.H.copy()
    twin.H, twin.T, twin.hysteresis.melting, twin.phase_fraction = saved
    return T_ref, H_ref


def main():
    twin = _make_twin()
    H_s, H_l = twin._band_enthalpy(np.full(twin.n_nodes, twin.T_melt))

    ramp = np.linspace(H_s[0] * 1.5, H_l[0] * 1.2, twin.n_nodes)

    cases = {
        'ran thuan': (np.full(twin.n_nodes, H_s[0] * 0.85), 0.0),
        'giua mushy': (np.full(twin.n_nodes, 0.5 * (H_s[0] + H_l[0])), 0.0),
        'long thuan': (np.full(twin.n_nodes, H_l[0] * 1.15), 0.0),
        'mushy + xa 10kW': (np.full(twin.n_nodes, 0.5 * (H_s[0] + H_l[0])), -10e3 / 1.2),
        'ran + xa 10kW': (np.full(twin.n_nodes, H_s[0] * 0.85), -10e3 / 1.2),
        'FRONT giua luoi': (ramp, 0.0),
        'FRONT + xa 10kW': (ramp, -10e3 / 1.2),
        'FRONT + sac 10kW': (ramp, +10e3 / 1.2),
    }

    print(f"Twin 1D: so do AN (solve_banded) + Picard {3} vong CO DINH, dt={DT} s")
    print(f"Chuan doi chieu: chia dt thanh {N_SUB_REF} buoc con (dt_con={DT / N_SUB_REF:.1f} s).\n")
    print(f"{'truong hop':18} {'vong':>5}  {'sai so T (K)':>14}  {'sai so H tuong doi':>19}")
    print('-' * 64)

    for name, (H0, q) in cases.items():
        Q = np.full(twin.n_nodes, q)
        twin.hysteresis.reset(twin.n_nodes)
        Tc0 = twin.hysteresis.center()
        T0 = twin._H_to_T(H0, Tc0 if np.size(Tc0) > 1 else None)
        T_ref, H_ref = reference_solution(twin, H0, T0, Q, DT)

        for n_it in N_LIST:
            twin.hysteresis.reset(twin.n_nodes)
            T_k, H_k = picard_solve(twin, H0, Q, DT, n_it, T_old=T0)
            err_T = float(np.max(np.abs(T_k - T_ref)))
            scale = max(float(np.max(np.abs(H_ref))), 1e-9)
            err_H = float(np.max(np.abs(H_k - H_ref))) / scale
            flag = '   <== dang dung' if n_it == 3 else ''
            print(f"{name if n_it == N_LIST[0] else '':18} {n_it:5d}  "
                  f"{err_T:14.3e}  {err_H:19.3e}{flag}")
        print()


def trajectory_check(n_steps=120):
    """Do sai so Picard tren QUY DAO THAT: cho twin chay nhu trong env (sac/xa."""
    twin = _make_twin()
    twin.reset()
    P = 10e3 / 1.2

    err_T, err_H, socs = [], [], []
    for t in range(n_steps):
        hour = t % 24
        q = +P if hour < 8 else (-P if 10 <= hour < 20 else 0.0)
        Q = np.full(twin.n_nodes, q)

        H_before, T_before = twin.H.copy(), twin.T.copy()
        state = twin.hysteresis.get_hysteresis_state()

        T3, H3 = picard_solve(twin, H_before, Q, DT, 3, T_old=T_before)
        twin.hysteresis.melting = state.copy()
        Tr, Hr = reference_solution(twin, H_before, T_before, Q, DT)

        err_T.append(float(np.max(np.abs(T3 - Tr))))
        err_H.append(float(np.max(np.abs(H3 - Hr))) / max(float(np.max(np.abs(Hr))), 1e-9))
        socs.append(1.0 - float(np.mean(twin.phase_fraction)))

        twin.step(Q, DT)

    err_T, err_H = np.array(err_T), np.array(err_H)
    print(f"\n=== Tren QUY DAO THAT ({n_steps} buoc, sac dem / xa ngay) ===")
    print(f"  sai so T  : trung binh={err_T.mean():.3e} K   lon nhat={err_T.max():.3e} K")
    print(f"  sai so H  : trung binh={err_H.mean():.3e}     lon nhat={err_H.max():.3e}")
    print(f"  so buoc co sai so T > 0,01 K : {(err_T > 0.01).sum()}/{n_steps}")
    print(f"  so buoc co sai so T > 0,1  K : {(err_T > 0.1).sum()}/{n_steps}")
    worst = int(np.argmax(err_T))
    print(f"  buoc te nhat: #{worst} (gio {worst % 24}), SoC={socs[worst]:.3f}, "
          f"sai so={err_T[worst]:.3e} K")


def residual_impact(n_steps=120):
    """Cau hoi quyet dinh: sai so hoi tu Picard co lam nhieu RESIDUAL khong?."""
    from ..surrogates.reduced import ReducedTwin

    twin = _make_twin()
    twin.reset()
    rt = ReducedTwin(twin, coarsen=5)
    E_char = 10.0 * 1000.0 * DT / 1.2
    P = 10e3 / 1.2

    rows = []
    for t in range(n_steps):
        hour = t % 24
        q = +P if hour < 8 else (-P if 10 <= hour < 20 else 0.0)
        Q = np.full(twin.n_nodes, q)

        H_before, T_before = twin.H.copy(), twin.T.copy()
        state = twin.hysteresis.get_hysteresis_state()
        H_pred = rt.predict(H_before, Q, DT)

        _T3, H3 = picard_solve(twin, H_before, Q, DT, 3, T_old=T_before)
        twin.hysteresis.melting = state.copy()
        _Tr, Hr = reference_solution(twin, H_before, T_before, Q, DT)

        def rhat(H_tw):
            r = H_tw - H_pred
            return float(np.sqrt(np.mean(r ** 2)) * twin.dx * r.size) / E_char

        twin.step(Q, DT)
        rows.append((rhat(H3), rhat(Hr), rhat(twin.H)))

    a = np.array(rows)
    r3, rref, rstep = a[:, 0], a[:, 1], a[:, 2]
    rel3 = np.abs(r3 - rref) / np.maximum(rref, 1e-12)
    rels = np.abs(rstep - rref) / np.maximum(rref, 1e-12)
    print(f"\n=== Anh huong len RESIDUAL ({n_steps} buoc) ===")
    print(f"  r_hat voi nghiem chuan         : tb={rref.mean():.4e}  max={rref.max():.4e}")
    print(f"  r_hat Picard 3 vong THUAN (cu) : tb={r3.mean():.4e}  max={r3.max():.4e}"
          f"   lech tb={rel3.mean()*100:.1f}%  max={rel3.max()*100:.0f}%"
          f"   >10%: {(rel3 > 0.10).sum()}/{n_steps}")
    print(f"  r_hat twin.step() HIEN TAI     : tb={rstep.mean():.4e}  max={rstep.max():.4e}"
          f"   lech tb={rels.mean()*100:.1f}%  max={rels.max()*100:.0f}%"
          f"   >10%: {(rels > 0.10).sum()}/{n_steps}")


if __name__ == '__main__':
    main()
    trajectory_check()
    residual_impact()
