"""Kiem tra hoi tu cua ReducedTwin — nguon residual."""
import numpy as np

from ..digital_twin.pcm_model import PCMModel
from ..surrogates.reduced import ReducedTwin

DT_LIST = (120.0, 60.0, 30.0, 15.0, 7.5)


def _make_twin():
    """Twin khop hinh hoc o don vi 25 mm dang dung."""
    return PCMModel(length=0.025, n_nodes=30, T_init=-5.0, T_amb=25.0,
                    U_amb=0.5, material='water')


def _cases(twin, rt):
    """Ba trang thai dai dien: ran thuan, giua mushy, long thuan."""
    H_s, H_l = rt._band()
    return {
        'ran thuan': np.full(twin.n_nodes, H_s * 0.85),
        'giua mushy': np.full(twin.n_nodes, 0.5 * (H_s + H_l)),
        'long thuan': np.full(twin.n_nodes, H_l * 1.15),
    }


def _r_hat(twin, rt, H0, dt, Q, E_char):
    """Phan du chuan hoa giua twin va model2 sau MOT buoc dt."""
    twin.hysteresis.reset(twin.n_nodes)
    twin.H = H0.copy()
    twin.step(Q, dt)
    r = twin.H.copy() - rt.predict(H0, Q, dt)
    return float(np.sqrt(np.mean(r ** 2)) * twin.dx * r.size) / E_char


def fourier_table(rt):
    """Fo hieu dung theo pha. Euler tuong minh can Fo <= 0.5."""
    H_s, H_l = rt._band()
    cps = {
        'ran': rt.rho_s * rt.cp_s,
        'long': rt.rho_l * rt.cp_l,
        'mushy': (H_l - H_s) / (2 * rt.T_range),
    }
    rows = []
    for dt in DT_LIST:
        rows.append((dt, {k: rt.k_mean * dt / (rt.dx_coarse ** 2 * cp)
                          for k, cp in cps.items()}))
    return cps, rows


def main():
    twin = _make_twin()
    rt_e = ReducedTwin(twin, coarsen=5, explicit=True)
    rt_h = ReducedTwin(twin, coarsen=5, explicit=False)
    E_char = 10.0 * 1000.0 * 120.0 / 1.2

    print(f"twin: n={twin.n_nodes}, dx={twin.dx:.6f} m, L={twin.length} m")
    print(f"reduced: n_coarse={rt_e.n_coarse}, dx_coarse={rt_e.dx_coarse:.6f} m, "
          f"k_mean={rt_e.k_mean:.3f} (k_s={rt_e.k_s}, k_l={rt_e.k_l})")

    cps, rows = fourier_table(rt_e)
    print(f"\ncp hieu dung: ran={cps['ran']:.3e}  long={cps['long']:.3e}  "
          f"mushy={cps['mushy']:.3e} (gap {cps['mushy'] / cps['ran']:.0f}x pha ran)")
    print("\n=== 1. So Fourier hieu dung (can Fo <= 0.5) ===")
    for dt, fo in rows:
        print(f"  dt={dt:6.1f}s  Fo_ran={fo['ran']:7.3f}  "
              f"Fo_long={fo['long']:7.3f}  Fo_mushy={fo['mushy']:8.5f}")

    print("\n=== 2-3. Hoi tu residual, Q=0 (khuech tan thuan) ===")
    print("   Heun khong doi ket qua => khong phai bat on so.")
    for name, H0 in _cases(twin, rt_e).items():
        print(f"  -- {name} --")
        print(f"     {'dt':>7} {'explicit=True':>16} {'explicit=False':>16}")
        for dt in DT_LIST:
            Q = np.zeros(twin.n_nodes)
            a = _r_hat(twin, rt_e, H0, dt, Q, E_char)
            b = _r_hat(twin, rt_h, H0, dt, Q, E_char)
            print(f"     {dt:7.2f} {a:16.4e} {b:16.4e}")

    print("\n=== 4. Hoi tu residual khi CO nguon nhiet (xa lanh 10 kW) ===")
    print("   Day moi la van hanh that (Q != 0), gan dieu kien trong vong RL.")
    P = -10e3 / 1.2
    for name, H0 in _cases(twin, rt_e).items():
        Q = np.full(twin.n_nodes, P)
        vals = [_r_hat(twin, rt_e, H0, dt, Q, E_char) for dt in DT_LIST]
        cols = '  '.join(f'{v:.3e}' for v in vals)
        mono = all(vals[i] >= vals[i + 1] for i in range(len(vals) - 1))
        verdict = 'don dieu giam OK' if mono else 'CO DAO DONG - can xem'
        print(f"  {name:11s} {cols}   {verdict}")


if __name__ == '__main__':
    main()
