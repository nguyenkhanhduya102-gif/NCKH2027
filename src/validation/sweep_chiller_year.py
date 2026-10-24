"""Xem README."""
import argparse
import numpy as np

from src.evaluate import (make_env, make_rulebased_policy, run_episode,
                          EVAL_SOC_INIT, UNMET_TOL_KWH, P_CHILLER_NO_TES)
from src.environment.tariff import tou_period


def run_year(chiller, n_days=365, soc0=EVAL_SOC_INIT):
    env = make_env(safety=True, overrides={'P_chiller_max': chiller})
    pol = make_rulebased_policy()
    soc = soc0
    unmet, cost, e_cap, e_tou, e_other, soc_end = [], [], 0.0, 0.0, 0.0, []
    for d in range(n_days):
        env.reset(seed=d, options={'day': d, 'SoC_init': soc})
        for t in range(env.max_steps):
            h = min(env.hour_idx, 23)
            load = float(env.loads[env.day_idx, h])
            required = max(0.0, load - env.P_chiller_max)
            in_peak = tou_period(t / env.steps_per_hour, weekday=env.weekday) == 'peak'
            a = pol(env, None, {'SoC': 0.0})
            _, _, term, trunc, info = env.step(np.array([a]))
            p_dis = float(env.last_P_thermal) if env.last_action > 0 else 0.0
            if p_dis > 0:
                cap = min(p_dis, required)
                e_cap += cap * env.dt / 3600.0
                rest = (p_dis - cap) * env.dt / 3600.0
                if in_peak:
                    e_tou += rest
                else:
                    e_other += rest
            if term or trunc:
                break
        m = env.episode_metrics()
        unmet.append(m['unmet_kWh'])
        cost.append(m['total_cost_adj'])
        soc = float(1.0 - np.mean(env.pcm.phase_fraction))
        soc_end.append(soc)
    return dict(unmet=np.array(unmet), cost=np.array(cost), soc_end=np.array(soc_end),
                e_cap=e_cap, e_tou=e_tou, e_other=e_other,
                load=float(env.loads[:n_days].sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sizes', type=float, nargs='+', default=[700, 650, 600, 550, 500])
    ap.add_argument('--days', type=int, default=365)
    args = ap.parse_args()

    print("=" * 104)
    print(f"Quet chiller tren {args.days} ngay, SoC NOI TIEP | nguong {UNMET_TOL_KWH} kWh/ngay | "
          f"he khong TES: {P_CHILLER_NO_TES:.0f} kW")
    print(f"  {'P_ch':>5} {'unmet tong':>11} {'max/ngay':>9} {'#ngay vuot':>11} {'% tai':>8} "
          f"{'E ho tro CS':>12} {'E dich gia':>11} {'E khac':>9} {'SoC cuoi tb':>12}")
    passing = []
    for p in args.sizes:
        r = run_year(p, args.days)
        n_bad = int((r['unmet'] > UNMET_TOL_KWH).sum())
        if n_bad == 0:
            passing.append(p)
        ok = min(passing) if passing else None
        print(f"  {p:5.0f} {r['unmet'].sum():11.1f} {r['unmet'].max():9.2f} {n_bad:11d} "
              f"{100*r['unmet'].sum()/r['load']:8.4f} {r['e_cap']:10.0f} kWh {r['e_tou']:9.0f} kWh "
              f"{r['e_other']:7.0f} kWh {r['soc_end'].mean():12.3f}")
    print(f"\n  Nho nhat dat nguong trong cac muc da quet: {ok:.0f} kW" if ok else "\n  Khong muc nao dat")


if __name__ == '__main__':
    main()
