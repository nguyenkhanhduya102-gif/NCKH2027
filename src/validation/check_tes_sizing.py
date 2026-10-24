"""Va kha nang phuc hoi cua be."""
import numpy as np

from src.evaluate import make_env, BASE_CONFIG


def sweep_p_phys(env, mode, soc_levels=np.linspace(0.95, 0.05, 19)):
    """Tran trao doi nhiet khi be o trang thai DONG DEU tai tung muc SoC."""
    out = []
    for s in soc_levels:
        env.reset(seed=0, options={'day': 135, 'SoC_init': float(s)})
        idx, _ = env._hx_geometry()
        out.append((s, env.P_phys_max(mode), float(np.mean(env.pcm.T[idx]))))
    return np.array(out)


def drawdown(env, day=135, mode='discharge', soc0=0.95, hours=6.0):
    """Ep tran cong suat lien tuc va ghi lai quy dao thuc te."""
    env.reset(seed=day, options={'day': day, 'SoC_init': soc0})
    a = 1.0 if mode == 'discharge' else -1.0
    n = int(hours * 3600 / env.dt)
    rows = []
    for k in range(n):
        idx, _ = env._hx_geometry()
        p_lim = env.P_phys_max(mode)
        _, _, term, trunc, info = env.step(np.array([a]))
        p_act = float(env.last_P_thermal)
        rows.append((k * env.dt / 3600.0, info['SoC'], p_act, p_lim,
                     float(np.mean(env.pcm.T[idx]))))
        if term or trunc:
            break
    return np.array(rows)


def main():
    env = make_env(safety=True)
    P_dis, P_chg = env.P_discharge_max, env.P_charge_max
    E_lat = env._band_energy_J() / 3.6e6
    print("=" * 78)
    print(f"Be: {env.n_modules} module x {env.module_volume} m3 = {env.pcm_volume:.2f} m3 | "
          f"nhiet an {E_lat:.0f} kWh | huu dung (SoC 0,05-0,95) {0.9*E_lat:.0f} kWh")
    print(f"Vo: {tuple(round(d,2) for d in env.tank_dims)} m -> {env.tank_area_outer:.1f} m2 | "
          f"U = {env.U_tank:.3f} W/(m2K) (PU {env.insulation_thickness*1000:.0f} mm) | "
          f"ton that o dT=25 K: {env.U_tank*env.tank_area_outer*25/1000:.2f} kW "
          f"({env.U_tank*env.tank_area_outer*25*24/1000/E_lat*100:.2f} %/ngay)")
    print(f"UA_hx = {env.UA_hx()/1000:.1f} kW/K (h_eff {env.h_eff:.0f} x V_hx "
          f"{env.pcm_volume*env.n_hx/env.pcm_nodes:.2f} m3 x s_hx {env.hx_area_scale})")
    print(f"Tran thiet bi: xa {P_dis:.0f} kW, nap {P_chg:.0f} kW")
    dT_dis = P_dis * 1000 / env.UA_hx()
    dT_chg = P_chg * 1000 / env.UA_hx()
    print(f"Nguong: xa bi HX gioi han khi T_hx > {env.T_return - dT_dis:.2f} C "
          f"(dT < {dT_dis:.2f} K) | nap khi T_hx < {env.T_chiller + dT_chg:.2f} C (dT < {dT_chg:.2f} K)")

    for mode in ('discharge', 'charge'):
        arr = sweep_p_phys(env, mode)
        lim = P_dis if mode == 'discharge' else P_chg
        print(f"\n== P_phys(SoC) — {mode} (tran thiet bi {lim:.0f} kW) ==")
        print("  SoC  " + " ".join(f"{s:6.2f}" for s in arr[:, 0]))
        print("  kW   " + " ".join(f"{p:6.0f}" for p in arr[:, 1]))
        print("  T_hx " + " ".join(f"{t:6.2f}" for t in arr[:, 2]))
        below = arr[arr[:, 1] < lim]
        print(f"  -> tut duoi tran thiet bi tu SoC = {below[0,0]:.2f}" if len(below)
              else "  -> KHONG tut duoi tran thiet bi o moi muc SoC (tinh)")

    print("\n== Xa lien tuc tu SoC 0,95 (tran hanh dong) ==")
    d = drawdown(env, mode='discharge', soc0=0.95, hours=6.0)
    for h in (1, 2, 3, 4, 5):
        k = np.argmin(np.abs(d[:, 0] - h))
        print(f"  sau {h} h: SoC {d[k,1]:.3f} | xa thuc {d[k,2]:6.1f} kW | tran HX {d[k,3]:6.1f} kW | T_hx {d[k,4]:5.2f} C")
    e_out = d[:, 2].sum() * env.dt / 3600.0
    print(f"  tong nang luong xa trong 5 h cao diem: {d[d[:,0]<=5, 2].sum()*env.dt/3600.0:.0f} kWh "
          f"(huu dung cua be {0.9*E_lat:.0f} kWh)")

    print("\n== Nap lien tuc tu SoC 0,05 trong 6 h (0h-6h) ==")
    c = drawdown(env, mode='charge', soc0=0.05, hours=6.0)
    for h in (1, 2, 3, 4, 5, 6):
        k = min(np.argmin(np.abs(c[:, 0] - h)), len(c) - 1)
        print(f"  sau {h} h: SoC {c[k,1]:.3f} | nap thuc {c[k,2]:6.1f} kW | tran HX {c[k,3]:6.1f} kW | T_hx {c[k,4]:6.2f} C")
    print(f"  -> SoC cuoi 6 h = {c[-1,1]:.3f} " + ("(DAT >= 0,95)" if c[-1, 1] >= 0.95 else "(CHUA dat 0,95)"))
    print(f"  nang luong nap: {c[:,2].sum()*env.dt/3600.0:.0f} kWh")


if __name__ == '__main__':
    main()
