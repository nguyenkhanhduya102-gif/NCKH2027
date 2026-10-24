"""Xem README."""
import numpy as np

from src.evaluate import (make_env, make_baseline_policy, make_bangbang_policy,
                          run_episode, BASE_CONFIG)

CANDIDATES = (766.0, 700.0, 650.0, 600.0, 550.0, 500.0, 450.0)


def hot_days(env, n=6):
    """Ngay nong nhat + ngay p90 theo nang luong lam mat ca ngay."""
    daily = env.loads.sum(axis=1)
    order = np.argsort(daily)[::-1]
    p90 = int(np.argmin(np.abs(daily - np.percentile(daily, 90))))
    days = list(dict.fromkeys([int(d) for d in order[:n]] + [p90]))
    return days, daily


def main():
    env0 = make_env()
    days, daily = hot_days(env0)
    peak_year = float(env0.loads.max())
    print("=" * 96)
    print(f"Dinh nam {peak_year:.0f} kW | ngay dung de dinh co (nong nhat + p90): {days}")
    print(f"  nang luong ngay: " + ", ".join(f"{daily[d]:.0f}" for d in days) + " kWh")

    print("\n== Yeu cau chiller tuc thoi khi co TES (BangBang, chiller du tai de khong che tran) ==")
    req_max = 0.0
    for d in days:
        env = make_env(safety=True, overrides={'P_chiller_max': 2000.0})
        env.reset(seed=d, options={'day': d, 'SoC_init': 0.95})
        req = []
        for t in range(env.max_steps):
            h = min(env.hour_idx, 23)
            load = float(env.loads[env.day_idx, h])
            p_tes = min(env.P_discharge_max, env.P_phys_max('discharge'))
            a = make_bangbang_policy()(env, None, {'SoC': 0.0})
            req.append(max(0.0, load - (p_tes if a > 0 else 0.0)))
            _, _, term, trunc, _ = env.step(np.array([a]))
            if term or trunc:
                break
        req = np.asarray(req)
        req_max = max(req_max, req.max())
        print(f"  ngay {d:3d}: chiller can toi da {req.max():6.0f} kW | p99 {np.percentile(req,99):6.0f} | "
              f"tb {req.mean():6.0f}")
    print(f"  -> yeu cau lon nhat tren cac ngay thiet ke: {req_max:.0f} kW "
          f"({100*req_max/peak_year:.0f} % dinh nam)")

    print("\n== Quet P_chiller_max (BangBang, 7 ngay thiet ke) — thieu lanh phai = 0 ==")
    print(f"  {'P_chiller':>10} {'unmet BangBang':>16} {'unmet baseline':>16}")
    ok_size = None
    for p in CANDIDATES:
        u_bb = u_base = 0.0
        for d in days:
            e1 = make_env(safety=True, overrides={'P_chiller_max': p})
            u_bb += run_episode(e1, d, make_bangbang_policy())[1]['unmet_kWh']
            e2 = make_env(safety=True, overrides={'P_chiller_max': p})
            u_base += run_episode(e2, d, make_baseline_policy())[1]['unmet_kWh']
        flag = ' <- nho nhat du tai (co TES)' if (u_bb < 1e-6 and ok_size is None) else ''
        if u_bb < 1e-6:
            ok_size = p
        print(f"  {p:10.0f} {u_bb:16.1f} {u_base:16.1f}{flag}")

    print(f"\n  Chiller nen nho nhat khong gay thieu lanh khi CO TES: {ok_size:.0f} kW "
          f"({100*ok_size/peak_year:.0f} % dinh nam)")
    print(f"  Baseline KHONG TES phai dung chiller du tai: {peak_year:.0f} kW "
          f"(neu dung {ok_size:.0f} kW thi baseline thieu lanh -> so sanh khong cong bang)")


if __name__ == '__main__':
    main()
