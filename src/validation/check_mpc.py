"""Xem README."""
import argparse
import numpy as np

from src.evaluate import (make_env, make_baseline_policy, make_rulebased_policy,
                          make_rulebased_spreading_policy, make_mpc_policy,
                          _mpc_forecast, run_episode, EVAL_DAYS,
                          P_CHILLER_NO_TES, UNMET_TOL_KWH,
                          MPC_BLOCK_MIN, MPC_HORIZON_H)
from src.agents.mpc_agent import identify_tes_model, MPCController
from src.environment.tariff import tou_period

EPS_UNMET = 0.5


def internal_consistency(day):
    """Tieu chi 3: so nghiem DP voi ba lich khoi tao, danh gia bang CHINH mo hinh noi."""
    env = make_env(safety=True)
    env.reset(seed=day, options={'day': day, 'SoC_init': 0.10})
    model = identify_tes_model(env)
    model['soc_value_per_unit'] = float(env.soc_value_per_unit)
    mpc = MPCController(model, block_min=MPC_BLOCK_MIN, horizon_h=MPC_HORIZON_H)
    fp, fl = _mpc_forecast(env)
    soc0 = 0.10
    per_hour = int(round(60.0 / MPC_BLOCK_MIN))

    sched_idle = np.zeros(len(fp))
    sched_rule = []
    for k in range(len(fp)):
        h = (k / per_hour) % 24
        need = max(0.0, fl[k] - env.P_chiller_max)
        if need > 0:
            sched_rule.append(min(1.0, need / env.P_discharge_max))
        else:
            p = tou_period(h, weekday=env.weekday)
            sched_rule.append(1.0 if p == 'peak' else (-1.0 if p == 'offpeak' else 0.0))
    q_hi, q_lo = np.quantile(fp, 0.75), np.quantile(fp, 0.25)
    sched_price = np.where(fp >= q_hi, 1.0, np.where(fp <= q_lo, -1.0, 0.0))

    acts = mpc.plan_sequence(fp, fl, soc0)
    costs = {'DP': mpc.simulate_schedule(acts, fp, fl, soc0)}
    costs['dung yen'] = mpc.simulate_schedule(sched_idle, fp, fl, soc0)
    costs['RuleBased'] = mpc.simulate_schedule(sched_rule, fp, fl, soc0)
    costs['thu tu gia'] = mpc.simulate_schedule(sched_price, fp, fl, soc0)
    return costs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--days', type=int, nargs='+', default=EVAL_DAYS)
    args = ap.parse_args()

    print("=" * 96)
    print(f"NGHIEM THU MPC ORACLE — block {MPC_BLOCK_MIN:.0f} phut, chan troi {MPC_HORIZON_H:.0f} h, "
          f"du bao cuon sang ngay ke")

    e0 = make_env(safety=True)
    e0.reset(seed=0, options={'day': 0, 'SoC_init': 0.5})
    m = identify_tes_model(e0)
    print(f"\nMo hinh noi NHAN DANG TU ENV:")
    print(f"  E_lat {m['E_lat_kWh']:.0f} kWh | SoC [{m['soc_min']}, {m['soc_max']}] | "
          f"ton that {100*m['leak_per_h']:.3f} % SoC/h")
    print(f"  tran xa  P_phys(SoC): " + " ".join(
        f"{s:.2f}->{c:.0f}" for s, c in zip(m['soc_grid'][::10], m['cap_discharge'][::10])))
    print(f"  tran nap P_phys(SoC): " + " ".join(
        f"{s:.2f}->{c:.0f}" for s, c in zip(m['soc_grid'][::10], m['cap_charge'][::10])))

    methods = [('No-TES', make_baseline_policy(), {'P_chiller_max': P_CHILLER_NO_TES}),
               ('RuleBased', make_rulebased_policy(), None),
               ('RuleBased-Spr', make_rulebased_spreading_policy(), None),
               ('MPC oracle', make_mpc_policy(), None)]
    res = {}
    print(f"\n{'phuong phap':15s} {'chi phi quy doi':>16} {'tiet kiem':>10} {'unmet kWh':>10} "
          f"{'Q_charge':>10} {'dinh dien':>10}")
    base = None
    for name, pol, ov in methods:
        rows = [run_episode(make_env(safety=(name != 'No-TES'), overrides=ov), d, pol)[1]
                for d in args.days]
        c = float(np.mean([r['total_cost_adj'] for r in rows]))
        u = float(np.mean([r['unmet_kWh'] for r in rows]))
        q = float(np.mean([r['Q_charge_kWh'] for r in rows]))
        p = float(np.mean([r['peak_grid'] for r in rows]))
        base = c if base is None else base
        res[name] = dict(cost=c, unmet=u, qc=q, peak=p)
        print(f"  {name:13s} {c:16.0f} {100*(1-c/base):9.2f}% {u:10.3f} {q:10.0f} {p:10.1f}")

    print("\nTIEU CHI:")
    ok1 = res['MPC oracle']['unmet'] <= res['RuleBased']['unmet'] + EPS_UNMET
    ok2 = res['MPC oracle']['cost'] <= res['RuleBased']['cost']
    print(f"  1. dich vu: unmet MPC {res['MPC oracle']['unmet']:.3f} <= RuleBased "
          f"{res['RuleBased']['unmet']:.3f} + {EPS_UNMET}   -> {'DAT' if ok1 else 'KHONG DAT'}")
    print(f"  2. chi phi: MPC {res['MPC oracle']['cost']:.0f} <= RuleBased "
          f"{res['RuleBased']['cost']:.0f}   -> {'DAT' if ok2 else 'KHONG DAT'} "
          f"({100*(res['MPC oracle']['cost']/res['RuleBased']['cost']-1):+.2f} %)")

    day_ic = args.days[len(args.days) // 2]
    print(f"\n  3. Nhat quan noi (chi phi cua MO HINH NOI, ngay {day_ic}):")
    costs = internal_consistency(day_ic)
    best_other = min(v for k, v in costs.items() if k != 'DP')
    for k, v in costs.items():
        print(f"     {k:12s} {v:12.0f}")
    ok3 = costs['DP'] <= best_other + 1e-6
    print(f"     -> DP {'khong te hon' if ok3 else 'TE HON'} ba lich khoi tao   "
          f"{'DAT' if ok3 else 'KHONG DAT'}")

    print(f"\nKET LUAN: MPC {'DU DIEU KIEN lam baseline' if (ok1 and ok2 and ok3) else 'CHUA DU DIEU KIEN'}")


if __name__ == '__main__':
    main()
