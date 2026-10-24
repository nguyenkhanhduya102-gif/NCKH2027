"""Chon T_range (nua be rong dai chuyen pha) cho twin 1D bang hoi tu so."""
import time
import numpy as np
from scipy.optimize import brentq
from scipy.special import erf

from ..digital_twin.pcm_model import PCMModel

LENGTH, N_NODES = 0.025, 30
T_RANGES = (2.0, 1.0, 0.5, 0.25, 0.125, 0.0625)

A_T_WALL = -5.0
A_DT, A_T_END, A_SAMPLE = 1.0, 3000.0, 300
A_U_WALL = 1e5

B_DT, B_STEPS = 120.0, 720
B_P_KW = 3.0
B_VOL, B_N_HX = 0.27, 6


def _twin(T_range, T_init, U_amb, hysteresis):
    m = PCMModel(length=LENGTH, n_nodes=N_NODES, T_init=T_init, T_amb=A_T_WALL,
                 U_amb=U_amb, material='water')
    m.T_range = float(T_range)
    if not hysteresis:
        m.T_freeze = m.T_melt
        m.hysteresis.T_freeze = m.T_melt
    m.reset()
    return m


def _stefan_lambda(St):
    f = lambda lam: lam * np.exp(lam ** 2) * erf(lam) - St / np.sqrt(np.pi)
    return brentq(f, 1e-6, 5.0)


def test_A(T_range):
    """Sai so front (%) so voi Neumann, lay trung binh va max tren cac mau."""
    m = _twin(T_range, T_init=T_range, U_amb=A_U_WALL, hysteresis=False)
    alpha_s = m.k_s / (m.rho_s * m.cp_s)
    St = m.cp_s * (m.T_melt - A_T_WALL) / m.L
    lam = _stefan_lambda(St)

    xs = m.x
    errs, n_sub, n_unres = [], 0, 0
    n_steps = int(A_T_END / A_DT)
    for k in range(1, n_steps + 1):
        m.step(np.zeros(N_NODES), A_DT)
        n_sub += int(m.substeps_used > 1)
        n_unres += int(m.substep_unresolved)
        if k % A_SAMPLE == 0:
            f = m.phase_fraction
            if f.max() < 0.5 or f.min() > 0.5:
                continue
            x_front = float(np.interp(0.5, f[::-1], xs[::-1]))
            s_num = LENGTH - x_front
            s_an = 2.0 * lam * np.sqrt(alpha_s * k * A_DT)
            if s_an < 3 * m.dx:
                continue
            errs.append(abs(s_num - s_an) / s_an * 100.0)
    s_end = 2.0 * lam * np.sqrt(alpha_s * A_T_END)
    G = (m.T_melt - A_T_WALL) / s_end
    n_band = 2 * T_range / (G * m.dx)
    return dict(err_mean=float(np.mean(errs)), err_max=float(np.max(errs)),
                n_sub=n_sub, n_unres=n_unres, n_band=n_band, lam=lam, St=St)


def _env_cycle(T_range):
    """Chu trinh env: nap 0-8 h, nghi, xa 10-18 h, nghi. Tra ve SoC(t), T_hx(t)."""
    m = _twin(T_range, T_init=2.0, U_amb=0.0, hysteresis=True)
    q = B_P_KW * 1000.0 / (B_VOL * B_N_HX / N_NODES)
    soc, thx, n_sub, n_unres, jmax, ebal = [], [], 0, 0, 0.0, 0.0
    for t in range(B_STEPS):
        hour = t * B_DT / 3600.0
        Q = np.zeros(N_NODES)
        if hour < 8:
            Q[:B_N_HX] = -q
        elif 10 <= hour < 18:
            Q[:B_N_HX] = +q
        H0 = m.H.copy()
        m.step(Q, B_DT)
        ebal += abs(float(np.sum(m.H - H0) * m.dx) - B_DT * float(np.sum(Q) * m.dx))
        n_sub += int(m.substeps_used > 1)
        n_unres += int(m.substep_unresolved)
        jmax = max(jmax, float(m.picard_jump))
        soc.append(1.0 - float(np.mean(m.phase_fraction)))
        thx.append(float(np.mean(m.T[:B_N_HX])))
    return dict(soc=np.array(soc), thx=np.array(thx), n_sub=n_sub,
                n_unres=n_unres, jmax=jmax, ebal=ebal)


def main():
    print("=" * 78)
    print("CHON T_range BANG HOI TU SO  (luoi env: L=25 mm, 30 nut, dx=%.3f mm)"
          % (LENGTH / N_NODES * 1e3))
    print("=" * 78)

    print("\n[A] Stefan dong dac, tuong %.0f C, hysteresis TAT, dt=%.0f s, t_end=%.0f s"
          % (A_T_WALL, A_DT, A_T_END))
    print("    Nghiem Neumann = front sac = gioi han T_range -> 0\n")
    print(f"{'T_range':>8} {'n_band(o)':>10} {'err TB %':>9} {'err max %':>10} "
          f"{'chia nho':>9} {'khong HT':>9}")
    resA = {}
    for tr in T_RANGES:
        t0 = time.time()
        r = test_A(tr)
        resA[tr] = r
        print(f"{tr:8.2f} {r['n_band']:10.2f} {r['err_mean']:9.2f} {r['err_max']:10.2f} "
              f"{r['n_sub']:9d} {r['n_unres']:9d}   ({time.time()-t0:.1f}s)")
    print(f"\n    St = {r['St']:.4f}, lambda = {r['lam']:.4f}")

    print("\n[B] Chu trinh env 24 h: nap %.0f kW 0-8 h, xa %.0f kW 10-18 h, dt=%.0f s, "
          "hysteresis BAT" % (B_P_KW, B_P_KW, B_DT))
    print("    Lech Richardson = RMS(SoC(T_range) - SoC(T_range/2)); tuong tu T_hx\n")
    print(f"{'T_range':>8} {'chia nho':>9} {'khong HT':>9} {'jump max K':>11} "
          f"{'E_bal J/m2':>11} {'SoC cuoi':>9} {'dSoC vs /2':>11} {'dT_hx vs /2':>12}")
    resB = {tr: _env_cycle(tr) for tr in T_RANGES}
    for i, tr in enumerate(T_RANGES):
        r = resB[tr]
        nxt = T_RANGES[i + 1] if i + 1 < len(T_RANGES) else None
        if nxt is not None and abs(nxt - tr / 2) < 1e-9:
            d_soc = float(np.sqrt(np.mean((r['soc'] - resB[nxt]['soc']) ** 2)))
            d_thx = float(np.sqrt(np.mean((r['thx'] - resB[nxt]['thx']) ** 2)))
            ds, dt_ = f"{d_soc:11.4f}", f"{d_thx:12.3f}"
        else:
            ds, dt_ = f"{'-':>11}", f"{'-':>12}"
        print(f"{tr:8.2f} {r['n_sub']:9d} {r['n_unres']:9d} {r['jmax']:11.3f} "
              f"{r['ebal']:11.2e} {r['soc'][-1]:9.4f} {ds} {dt_}")

    print("\n[KET LUAN]")
    ok = []
    for i, tr in enumerate(T_RANGES):
        a, b = resA[tr], resB[tr]
        nxt = T_RANGES[i + 1] if i + 1 < len(T_RANGES) else None
        conv = None
        if nxt is not None:
            conv = float(np.sqrt(np.mean((b['soc'] - resB[nxt]['soc']) ** 2)))
        crit = dict(neumann=a['err_mean'], unres=b['n_unres'], rich=conv, nband=a['n_band'])
        ok.append((tr, crit))
    for tr, c in ok:
        rich = '-' if c['rich'] is None else f"{c['rich']:.4f}"
        print(f"  T_range={tr:5.2f}: Neumann {c['neumann']:5.2f}%  n_band {c['nband']:.2f} o  "
              f"khong HT {c['unres']:3d}  Richardson {rich}")
    print("\n  Chon T_range NHO NHAT thoa: Neumann khong con giam, khong HT = 0, Richardson < 0.01.")


if __name__ == '__main__':
    main()
