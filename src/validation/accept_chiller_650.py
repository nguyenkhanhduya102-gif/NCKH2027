"""Xem README."""
import argparse
import numpy as np

from src.evaluate import (make_env, make_rulebased_policy, make_touonly_policy,
                          run_episode, EVAL_SOC_INIT, UNMET_TOL_KWH)

MARK_HOURS = (9, 16, 17.5)


def run_chain(env, days, policy, soc0=EVAL_SOC_INIT):
    """Chay lien tiep, SoC cuoi ngay truoc = SoC dau ngay sau (khong tang be day mien phi)."""
    soc = soc0
    rows = []
    for d in days:
        env.reset(seed=d, options={'day': d, 'SoC_init': soc})
        marks, worst = {}, dict(short=0.0, p_phys=np.inf, soc=np.nan, hour=np.nan)
        for t in range(env.max_steps):
            h = t / env.steps_per_hour
            for mh in MARK_HOURS:
                if abs(h - mh) < 1e-9:
                    marks[mh] = float(1.0 - np.mean(env.pcm.phase_fraction))
            load = float(env.loads[env.day_idx, min(env.hour_idx, 23)])
            short = load - env.P_chiller_max
            if short > 0:
                p_av = min(env.P_discharge_max, env.P_phys_max('discharge'))
                if short - p_av > worst['short'] - worst['p_phys']:
                    worst = dict(short=short, p_phys=p_av,
                                 soc=float(1.0 - np.mean(env.pcm.phase_fraction)), hour=h)
            _, _, term, trunc, info = env.step(np.array([policy(env, None, info_stub(env))]))
            if term or trunc:
                break
        m = env.episode_metrics()
        soc = float(1.0 - np.mean(env.pcm.phase_fraction))
        rows.append(dict(day=d, unmet=m['unmet_kWh'], cost=m['total_cost_adj'],
                         soc_end=soc, load=float(env.loads[d].sum()),
                         marks=marks, worst=worst))
    return rows


def info_stub(env):
    return {'SoC': float(1.0 - np.mean(env.pcm.phase_fraction))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--chiller', type=float, default=650.0)
    ap.add_argument('--days', type=int, default=365)
    args = ap.parse_args()
    ov = {'P_chiller_max': args.chiller}

    env = make_env(safety=True, overrides=ov)
    daily = env.loads.sum(axis=1)
    print("=" * 92)
    print(f"NGHIEM THU chiller {args.chiller:.0f} kW | be {env.pcm_volume:.2f} m3, xa {env.P_discharge_max:.0f} kW, "
          f"nap {env.P_charge_max:.0f} kW | nguong unmet {UNMET_TOL_KWH} kWh/ngay")

    days = list(range(min(args.days, 365)))
    rows = run_chain(make_env(safety=True, overrides=ov), days, make_rulebased_policy())
    unmet = np.array([r['unmet'] for r in rows])
    bad = [r for r in rows if r['unmet'] > UNMET_TOL_KWH]
    print(f"\n1. RuleBased, {len(days)} ngay lien tiep (SoC noi tiep):")
    print(f"   unmet tong {unmet.sum():.1f} kWh | max/ngay {unmet.max():.2f} kWh | "
          f"so ngay vuot nguong: {len(bad)}")
    if bad:
        print("   ngay vuot: " + ", ".join(f"{r['day']}({r['unmet']:.1f})" for r in bad[:10]))
    tot_load = float(env.loads[:len(days)].sum())
    print(f"   ty le so voi tong tai: {100*unmet.sum()/tot_load:.4f} %")

    rows_t = run_chain(make_env(safety=True, overrides=ov), days, make_touonly_policy())
    ut = np.array([r['unmet'] for r in rows_t])
    print(f"\n2. TOU-only (chan doan) tren cung chuoi: unmet tong {ut.sum():.0f} kWh, "
          f"max/ngay {ut.max():.1f} kWh, so ngay vuot nguong {int((ut > UNMET_TOL_KWH).sum())}")

    wk = int(np.argmax([daily[i:i + 7].sum() for i in range(359)]))
    week = list(range(wk, wk + 7))
    rw = run_chain(make_env(safety=True, overrides=ov), week, make_rulebased_policy())
    print(f"\n3. Tuan nong nhat (ngay {wk}-{wk+6}, {daily[wk:wk+7].sum():.0f} kWh):")
    print(f"   {'ngay':>5} {'tai kWh':>8} {'SoC 9h':>7} {'SoC 16h':>8} {'SoC 17h30':>10} "
          f"{'SoC cuoi':>9} {'unmet':>7}")
    for r in rw:
        m = r['marks']
        print(f"   {r['day']:5d} {r['load']:8.0f} {m.get(9, float('nan')):7.3f} {m.get(16, float('nan')):8.3f} "
              f"{m.get(17.5, float('nan')):10.3f} {r['soc_end']:9.3f} {r['unmet']:7.2f}")

    over = [r for r in rows if np.isfinite(r['worst']['p_phys']) and r['worst']['short'] > 0]
    n_over_days = len(over)
    if not over:
        print(f"\n4. Khong ngay nao trong {len(days)} ngay co tai vuot {args.chiller:.0f} kW "
              f"-> chua kiem duoc bien cang nhat (can chay du 365 ngay, cac ngay he).")
    else:
        w = max(over, key=lambda r: r['worst']['short'] - r['worst']['p_phys'])
        ww = w['worst']
        print(f"\n4. {n_over_days} ngay co tai vuot tran. Cang nhat: ngay {w['day']}, {ww['hour']:.1f} h | "
              f"thieu {ww['short']:.0f} kW | be giao duoc {ww['p_phys']:.0f} kW | SoC {ww['soc']:.3f} "
              f"-> {'DU' if ww['p_phys'] >= ww['short'] else 'THIEU'} "
              f"(bien {ww['p_phys'] - ww['short']:+.0f} kW)")

    print(f"\nKET LUAN: chiller {args.chiller:.0f} kW "
          f"{'DAT' if unmet.max() <= UNMET_TOL_KWH else 'CHUA DAT'} tren {len(days)} ngay lien tiep.")


if __name__ == '__main__':
    main()
