"""Doi chieu digital twin 1D voi nghiem giai tich Neumann (bai toan Stefan hai pha)."""
import numpy as np
from scipy.optimize import brentq
from scipy.special import erf, erfc

from src.digital_twin.pcm_model import PCMModel

LENGTH = 0.025
N_NODES = 100
T_INIT = 1.0
T_WALL = -5.0
U_AMB = 1e5
DT = 0.25
T_END = 1800.0
T_NEUMANN_VALID = 240.0
MARKS = (25, 50, 75, 100, 150, 200, 300, 400, 600, 900, 1200, 1800)
MATERIAL = 'water'


LEGACY_CASE = dict(LENGTH=0.5, N_NODES=200, T_INIT=0.5, T_WALL=-10.0, U_AMB=1e5,
                   DT=1.0, T_END=2000.0)


def stefan_lambda(St, T_m=0.0, T_w=None, c_ps=2100.0, L=334000.0):
    """Neumann MOT pha (long tai T_m), St theo khoi luong (rho rut gon). Giu cho."""
    St = float(St)
    if St <= 0:
        return 0.0
    f = lambda lam: lam * np.exp(lam ** 2) * erf(lam) - St / np.sqrt(np.pi)
    if f(1e-6) > 0:
        return 1e-6
    try:
        return brentq(f, 1e-6, 5.0)
    except ValueError:
        return 0.0


def analytic_front(t, alpha_s, St):
    return 2.0 * stefan_lambda(St) * np.sqrt(alpha_s * t)


def stefan_lambda_two_phase(m, T_w=T_WALL, T_i=T_INIT):
    """Lambda cua Neumann hai pha; nhiet an rho_l*L (cung co so voi twin)."""
    a_s = m.k_s / (m.rho_s * m.cp_s)
    a_l = m.k_l / (m.rho_l * m.cp_l)
    nu = np.sqrt(a_s / a_l)
    T_m = m.T_melt

    def F(lam):
        solid = m.k_s * (T_m - T_w) / np.sqrt(np.pi * a_s) * np.exp(-lam ** 2) / erf(lam)
        liquid = m.k_l * (T_i - T_m) / np.sqrt(np.pi * a_l) * np.exp(-lam ** 2 * a_s / a_l) / erfc(lam * nu)
        return solid - liquid - lam * m.rho_l * m.L * np.sqrt(a_s)

    return brentq(F, 1e-4, 2.0)


def run_validation(n_nodes=N_NODES, dt=DT, t_end=T_END, marks=MARKS):
    model = PCMModel(length=LENGTH, n_nodes=n_nodes, T_init=T_INIT,
                     T_amb=T_WALL, U_amb=U_AMB, material=MATERIAL)
    a_s = model.k_s / (model.rho_s * model.cp_s)
    lam = stefan_lambda_two_phase(model)
    St = model.cp_s * (model.T_melt - T_WALL) / model.L

    rows = []
    t = 0.0
    n_steps = int(round(t_end / dt))
    for _ in range(n_steps):
        model.step(np.zeros(n_nodes), dt)
        t += dt
        for mk in marks:
            if abs(t - mk) < dt / 2:
                f = model.phase_fraction
                if f.min() < 0.5 < f.max():
                    x_front = float(np.interp(0.5, f[::-1], model.x[::-1]))
                    s_num = (LENGTH - model.dx / 2) - x_front
                    s_an = 2.0 * lam * np.sqrt(a_s * t)
                    rows.append(dict(t=float(mk), s_num=s_num, s_an=s_an,
                                     err_pct=(s_num - s_an) / s_an * 100.0,
                                     neumann_valid=mk <= T_NEUMANN_VALID))
    valid = [r for r in rows if r['neumann_valid']]
    return {
        'rows': rows,
        'err_mean_valid_pct': float(np.mean([abs(r['err_pct']) for r in valid])) if valid else float('nan'),
        'err_max_valid_pct': float(np.max([abs(r['err_pct']) for r in valid])) if valid else float('nan'),
        'params': {'lambda': lam, 'St': St, 'alpha_s': a_s, 'dx': model.dx, 'dt': dt,
                   'n_nodes': n_nodes, 'T_wall': T_WALL, 'T_init': T_INIT},
    }


def main():
    print("=" * 72)
    print("KIEM CHUNG STEFAN: twin 1D vs Neumann hai pha (ca Fluent: 25 mm, -5 C, +1 C)")
    print("=" * 72)
    res = run_validation()
    p = res['params']
    print(f"lambda = {p['lambda']:.5f} | St = {p['St']:.5f} | alpha_s = {p['alpha_s']:.4e} m2/s | "
          f"dx = {p['dx']*1e3:.2f} mm | dt = {p['dt']} s\n")
    print(f"{'t (s)':>6} | {'front twin (mm)':>15} | {'Neumann (mm)':>12} | {'lech %':>7} | Neumann hop le?")
    print("-" * 66)
    for r in res['rows']:
        print(f"{r['t']:6.0f} | {r['s_num']*1e3:15.3f} | {r['s_an']*1e3:12.3f} | {r['err_pct']:+7.2f} | "
              f"{'co' if r['neumann_valid'] else 'khong'}")
    print("-" * 66)
    print(f"Sai so front (t <= {T_NEUMANN_VALID:.0f} s): TB {res['err_mean_valid_pct']:.2f} %, "
          f"max {res['err_max_valid_pct']:.2f} %")
    if res['err_mean_valid_pct'] < 5.0:
        print("[PASS] TB < 5 % -> twin khop nghiem giai tich trong mien hop le (max o 25 s la hieu ung dai nhao)")
    else:
        print("[WARN] TB >= 5 % -> kiem tra luoi / buoc thoi gian")

    res2 = run_validation(n_nodes=2 * N_NODES)
    print("\nHoi tu luoi (100 vs 200 nut):")
    for r1, r2 in zip(res['rows'], res2['rows']):
        print(f"  t={r1['t']:5.0f}s  {r1['s_num']*1e3:7.3f} vs {r2['s_num']*1e3:7.3f} mm  "
              f"lech {(r1['s_num']-r2['s_num'])/r2['s_num']*100:+.2f} %")
    return res


if __name__ == '__main__':
    main()
