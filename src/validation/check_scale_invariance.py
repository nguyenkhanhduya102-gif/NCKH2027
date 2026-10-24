"""Xem README."""
import numpy as np

from src.evaluate import make_env, BASE_CONFIG

DAYS = (46, 135, 227)


def episode_stats(env, day, duty_hours=3.0, seed=0):
    """Chu ky nap/xa vuong goc de kich thich vung mushy; tra ve thong ke r_hat va phu tro."""
    env.reset(seed=seed, options={'day': day, 'SoC_init': 0.5})
    half = int(duty_hours * 3600 / env.dt)
    reward_keys = ('e', 'soc', 'c', 'phys', 'sw', 'ls')
    rh, mbar, clipped, soc, shares = [], [], 0, [], []
    for t in range(env.max_steps):
        a_req = 1.0 if (t // half) % 2 else -1.0
        _, _, term, trunc, info = env.step(np.array([a_req]))
        if abs(env.last_action - a_req) > 1e-6:
            clipped += 1
        res = info.get('residual')
        if res:
            rh.append(res['r_hat'])
            mbar.append(res['m_bar'])
        tm = info['reward_terms']
        tot = sum(abs(float(tm.get(k, 0.0))) for k in reward_keys)
        shares.append(abs(float(tm.get('phys', 0.0))) / tot if tot > 1e-12 else np.nan)
        soc.append(info['SoC'])
        if term or trunc:
            break
    rh, mbar = np.asarray(rh), np.asarray(mbar)
    share = float(np.nanmean(shares))
    return dict(rh=rh, mbar=mbar, clip=clipped / max(env.max_steps, 1), share=share,
                soc=np.asarray(soc))


def summarise(tag, st, reward_cols=True):
    rh, mbar = st['rh'], st['mbar']
    lo, hi = np.percentile(mbar, 25), np.percentile(mbar, 75)
    mushy, pure = rh[mbar >= hi], rh[mbar <= lo]
    ratio = (np.median(mushy) / max(np.median(pure), 1e-12)) if len(mushy) and len(pure) else float('nan')
    corr = float(np.corrcoef(rh, mbar)[0, 1]) if len(rh) > 2 and mbar.std() > 0 else float('nan')
    line = (f"  {tag:30s} median {np.median(rh):6.3f} | p90 {np.percentile(rh,90):6.3f} | "
            f"max {rh.max():6.3f} | %>1 {100*np.mean(rh>1):4.1f} | mushy/thuan {ratio:5.2f} | "
            f"corr(r,m) {corr:+.2f}")
    if reward_cols:
        line += f" | phat vat ly {100*st['share']:4.1f} % | cat {100*st['clip']:4.1f} %"
    print(line)
    return dict(median=float(np.median(rh)), p90=float(np.percentile(rh, 90)))


def main():
    print("=" * 118)
    print("A. TUONG TU HINH HOC — nhan the tich va cong suat cung ty le (r_hat phai trung nhau)")
    print("   (chi so cua HAM THUONG khong in o day: tai KHONG duoc scale theo, nen so hang dien/tien")
    print("    nghi cua ba cau hinh khong the so sanh — dieu can kiem la r_hat tren don vi dien tich)")
    base = dict(n_modules=1, module_volume=0.27, P_max=10.0,
                P_discharge_max=10.0, P_charge_max=8.5, P_chiller_max=33.0)
    for k in (1, 8, 47):
        ov = dict(base, n_modules=k, P_max=10.0 * k, P_discharge_max=10.0 * k,
                  P_charge_max=8.5 * k, P_chiller_max=33.0 * k,
                  floor_area=11345.0 * k / 47, load_scenario='hanoi')
        env = make_env(safety=True, overrides=ov)
        st = episode_stats(env, 135)
        summarise(f"{k:2d} module ({env.pcm_volume:5.2f} m3)", st, reward_cols=False)

    print("\nB. CAU HINH THIET KE THAT (47 module, 230/195 kW) — do lai phan bo r_hat")
    for day in DAYS:
        env = make_env(safety=True)
        st = episode_stats(env, day)
        summarise(f"ngay {day}", st)
    print("\n  Doi chieu cau hinh CU (1 module, 10 kW — chi de so sanh, khong con dung):")
    env = make_env(safety=True, overrides=dict(base, floor_area=550.0, mass_per_area=10e3,
                                               ua_per_area=0.9))
    summarise("be cu 0,27 m3 / 10 kW", episode_stats(env, 135))


if __name__ == '__main__':
    main()
