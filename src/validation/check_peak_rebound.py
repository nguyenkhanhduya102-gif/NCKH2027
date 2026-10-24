"""Xem README."""
import argparse
import numpy as np

from src.evaluate import (make_env, make_baseline_policy, make_rulebased_policy,
                          make_rulebased_spreading_policy, run_episode,
                          P_CHILLER_NO_TES, EVAL_DAYS)


def run(policy_factory, days, overrides=None, safety=True, carry_soc=False):
    env = make_env(safety=safety, overrides=overrides)
    pol = policy_factory()
    out, soc = [], None
    for d in days:
        if carry_soc and soc is not None:
            env.reset(seed=d, options={'day': d, 'SoC_init': soc})
            done = False
            while not done:
                a = float(np.clip(pol(env, None, {'SoC': 0.0}), -1.0, 1.0))
                _, _, term, trunc, _ = env.step(np.array([a]))
                done = term or trunc
            m = env.episode_metrics()
            soc = float(1.0 - np.mean(env.pcm.phase_fraction))
        else:
            m = run_episode(env, d, pol)[1]
            soc = m['SoC_final'] if 'SoC_final' in m else None
        out.append(m)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--days', type=int, default=0, help='0 = dung EVAL_DAYS')
    args = ap.parse_args()
    days = list(range(args.days)) if args.days else EVAL_DAYS

    cfgs = [('No-TES', make_baseline_policy, {'P_chiller_max': P_CHILLER_NO_TES}, False),
            ('RuleBased', make_rulebased_policy, None, True),
            ('RuleBased-Spr', make_rulebased_spreading_policy, None, True)]
    res = {}
    for name, fac, ov, saf in cfgs:
        res[name] = run(fac, days, overrides=ov, safety=saf)

    base_peaks = np.array([m['peak_grid'] for m in res['No-TES']])
    print("=" * 108)
    print(f"DINH DIEN — {len(days)} ngay | bieu gia khong co phi cong suat: day la CHI SO KY THUAT, "
          f"khong quy doi ra tien")
    print(f"  {'phuong phap':14s} {'tb dinh ngay':>13} {'p95':>8} {'cuc dai':>9} {'gio dinh tb':>12} "
          f"{'dinh khi nap':>13} {'dien dem tb':>12} {'ngay tang':>10} {'R_rebound':>10}")
    for name, rows in res.items():
        pk = np.array([m['peak_grid'] for m in rows])
        hr = np.array([m['peak_grid_hour'] for m in rows])
        chg = np.array([m['peak_grid_while_charging'] for m in rows])
        ngt = np.array([m['night_grid_mean'] for m in rows])
        n_up = int((pk > base_peaks + 1e-6).sum())
        r_reb = float(np.mean((pk - base_peaks) / base_peaks))
        print(f"  {name:14s} {pk.mean():13.1f} {np.percentile(pk,95):8.1f} {pk.max():9.1f} "
              f"{np.nanmean(hr):12.2f} {chg.mean():13.1f} {ngt.mean():12.1f} "
              f"{n_up:7d}/{len(days):<3d} {100*r_reb:9.1f}%")

    print("\n  Chi phi quy doi va dich vu (de doi chieu — dinh dien KHONG duoc dung de sua chi phi):")
    base_cost = float(np.mean([m['total_cost_adj'] for m in res['No-TES']]))
    for name, rows in res.items():
        c = float(np.mean([m['total_cost_adj'] for m in rows]))
        u = float(np.mean([m['unmet_kWh'] for m in rows]))
        qc = float(np.mean([m['Q_charge_kWh'] for m in rows]))
        print(f"  {name:14s} chi phi {c:10.0f} ({100*(1-c/base_cost):+6.2f} %) | unmet {u:7.3f} kWh | "
              f"Q_charge {qc:7.0f} kWh")


if __name__ == '__main__':
    main()
