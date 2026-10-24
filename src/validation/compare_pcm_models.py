"""SO SANH BON MO HINH PCM tren CUNG MOT QUY DAO DIEU KHIEN."""
import argparse
import json
import os

import numpy as np

from src.evaluate import (make_env, make_rulebased_policy, make_rulebased_spreading_policy,
                          make_mpc_policy, RESULTS_DIR, REP_DAY, EVAL_DAYS,
                          EVAL_T_INIT, EVAL_SOC_INIT)

POLICIES = {
    'RuleBased': make_rulebased_policy,
    'RuleBased-Spreading': make_rulebased_spreading_policy,
    'MPC': make_mpc_policy,
}

OUT = os.path.join(RESULTS_DIR, 'pcm_model_comparison')


def record_reference(day, policy='RuleBased'):
    """M1 — twin day du. Ghi chuoi hanh dong + quy dao that de phat lai cho ba mo hinh kia."""
    env = make_env(safety=False)
    obs, info = env.reset(seed=day, options={'day': day, 'T_init': EVAL_T_INIT,
                                             'SoC_init': EVAL_SOC_INIT})
    pol = POLICIES[policy]()
    acts, soc, p_phys, t_hx, done = [], [], [], [], False
    while not done:
        a = float(np.clip(pol(env, obs, info), -1.0, 1.0))
        idx, _ = env._hx_geometry()
        soc.append(1.0 - float(np.mean(env.pcm.phase_fraction)))
        p_phys.append(env.P_phys_max('discharge'))
        t_hx.append(float(np.mean(env.pcm.T[idx])))
        acts.append(a)
        obs, _r, te, tr, info = env.step(np.array([a]))
        done = te or tr
    return {'actions': acts, 'soc': soc, 'p_phys': p_phys, 't_hx': t_hx}


def replay(day, actions, variant):
    """Phat lai CUNG chuoi hanh dong qua mot bien the mo hinh. Tra ve quy dao cua no."""
    if variant == 'no_hysteresis':
        env = make_env(safety=False, overrides={'material_overrides': {'T_freeze': 0.0}})
    else:
        env = make_env(safety=False)
    env.reset(seed=day, options={'day': day, 'T_init': EVAL_T_INIT, 'SoC_init': EVAL_SOC_INIT})
    if variant == 'dH_sign':
        env.pcm.hysteresis.mode = 'branch'
    soc, p_phys, t_hx = [], [], []
    for a in actions:
        idx, _ = env._hx_geometry()
        soc.append(1.0 - float(np.mean(env.pcm.phase_fraction)))
        p_phys.append(env.P_phys_max('discharge'))
        t_hx.append(float(np.mean(env.pcm.T[idx])))
        env.step(np.array([a]))
    return {'soc': soc, 'p_phys': p_phys, 't_hx': t_hx}


def soc_only_model(day):
    """M4 — tran cong suat la ham cua RIENG SoC. Day DUNG LA mo hinh noi cua MPC."""
    from src.agents.mpc_agent import identify_tes_model
    env = make_env(safety=False)
    env.reset(seed=day, options={'day': day, 'T_init': EVAL_T_INIT, 'SoC_init': EVAL_SOC_INIT})
    m = identify_tes_model(env)
    return m


def t_hx_spread(soc, t_hx, width=0.02, min_n=2):
    """Dai `T_hx` trong tung o SoC rong `width`. Day la co che khien M4 sai."""
    soc_a, thx_a = np.asarray(soc, float), np.asarray(t_hx, float)
    order = np.argsort(soc_a)
    sc, th = soc_a[order], thx_a[order]
    out = []
    for lo in np.arange(sc.min(), sc.max(), width):
        sel = (sc >= lo) & (sc < lo + width)
        if sel.sum() >= min_n:
            out.append((float(lo), float(th[sel].max() - th[sel].min()), int(sel.sum())))
    return out


def one_combo(day, policy):
    """Mot to hop (ngay, bo dieu khien): phat lai 4 mo hinh tren CUNG mot chuoi hanh dong."""
    ref = record_reference(day, policy)
    rec = {'day': day, 'policy': policy, 'n_steps': len(ref['actions'])}
    for key in ('dH_sign', 'no_hysteresis'):
        r = replay(day, ref['actions'], key)
        rec[key] = err(r['p_phys'], ref['p_phys'])
    m = soc_only_model(day)
    p4 = np.interp(np.asarray(ref['soc']),
                   np.asarray(m['soc_grid']), np.asarray(m['cap_discharge']))
    rec['soc_only'] = err(p4, ref['p_phys'])
    sp = t_hx_spread(ref['soc'], ref['t_hx'])
    rec['t_hx_spread_median_K'] = float(np.median([x[1] for x in sp])) if sp else float('nan')
    rec['t_hx_spread_max_K'] = float(max(x[1] for x in sp)) if sp else float('nan')
    rec['n_bins'] = len(sp)
    return rec


def err(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    return {'rmse': float(np.sqrt(np.mean(d ** 2))), 'max_abs': float(np.max(np.abs(d))),
            'mean_signed': float(np.mean(d)),
            'rel_rmse_pct': float(100 * np.sqrt(np.mean(d ** 2)) / max(np.mean(np.abs(b)), 1e-12))}


def sweep(days, policies):
    """Quet NHIEU ngay x NHIEU bo dieu khien tat dinh."""
    recs = []
    print(f'\nQUET {len(days)} ngay x {len(policies)} bo dieu khien = '
          f'{len(days) * len(policies)} to hop')
    for pol in policies:
        for d in days:
            r = one_combo(d, pol)
            recs.append(r)
            print(f"  {pol:20s} ngay {d:3d}  M4 {r['soc_only']['rel_rmse_pct']:7.2f} %  "
                  f"M2 {r['dH_sign']['rel_rmse_pct']:6.2f} %  "
                  f"M3 {r['no_hysteresis']['rel_rmse_pct']:7.4f} %  "
                  f"dai T_hx trung vi {r['t_hx_spread_median_K']:.2f} K")
    return recs


def tom_tat(vals):
    v = np.asarray([x for x in vals if x == x], float)
    if v.size == 0:
        return None
    return {'n': int(v.size), 'median': float(np.median(v)),
            'q1': float(np.percentile(v, 25)), 'q3': float(np.percentile(v, 75)),
            'min': float(v.min()), 'max': float(v.max()), 'mean': float(v.mean())}


def main():
    ap = argparse.ArgumentParser(description='So sanh bon mo hinh PCM')
    ap.add_argument('--no-sweep', action='store_true',
                    help='chi chay to hop dai dien, bo qua quet nhieu ngay')
    ap.add_argument('--days', type=int, default=EVAL_DAYS)
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    day = REP_DAY
    print('=' * 86)
    print(f'SO SANH BON MO HINH PCM — cung mot chuoi hanh dong, ngay {day}')
    print('  Moi khac biet la do MO HINH, khong phai do dieu khien.')
    print('=' * 86)

    ref = record_reference(day)
    n = len(ref['actions'])
    print(f"\nM1 twin day du (chuan): {n} buoc | "
          f"P_phys trung binh {np.mean(ref['p_phys']):.1f} kW | "
          f"SoC {ref['soc'][0]:.3f} -> {ref['soc'][-1]:.3f}")

    out = {'day': day, 'n_steps': n, 'reference': {k: v for k, v in ref.items()}}
    rows = []

    for key, lab in (('dH_sign', 'M2 luat dau dH'), ('no_hysteresis', 'M3 khong tre nhiet')):
        r = replay(day, ref['actions'], key)
        e_p = err(r['p_phys'], ref['p_phys'])
        e_s = err(r['soc'], ref['soc'])
        e_t = err(r['t_hx'], ref['t_hx'])
        out[key] = {'traj': r, 'err_p_phys': e_p, 'err_soc': e_s, 'err_t_hx': e_t}
        rows.append((lab, e_p, e_s, e_t))

    m = soc_only_model(day)
    grid, cap_dis = np.asarray(m['soc_grid']), np.asarray(m['cap_discharge'])
    p4 = np.interp(np.asarray(ref['soc']), grid, cap_dis)
    e_p4 = err(p4, ref['p_phys'])
    out['soc_only'] = {'p_phys_pred': p4.tolist(), 'err_p_phys': e_p4,
                       'soc_grid': grid.tolist(), 'cap_discharge': cap_dis.tolist()}
    rows.append(('M4 SoC tuyen tinh (= mo hinh noi cua MPC)', e_p4, None, None))

    print(f"\n{'mo hinh':>40} {'RMSE P_phys':>12} {'max|sai so|':>12} {'RMSE tuong doi':>15}")
    for lab, e_p, _e_s, _e_t in rows:
        print(f"{lab:>40} {e_p['rmse']:>10.2f} kW {e_p['max_abs']:>10.2f} kW "
              f"{e_p['rel_rmse_pct']:>14.1f} %")

    print(f"\n{'mo hinh':>40} {'RMSE SoC':>10} {'max|dSoC|':>11} {'RMSE T_hx (K)':>14}")
    for lab, _e_p, e_s, e_t in rows:
        if e_s is None:
            print(f"{lab:>40} {'—':>10} {'—':>11} {'—':>14}  (khong mo phong, chi du bao tran)")
        else:
            print(f"{lab:>40} {e_s['rmse']:>10.5f} {e_s['max_abs']:>11.5f} {e_t['rmse']:>14.4f}")

    soc_a = np.asarray(ref['soc'])
    thx_a = np.asarray(ref['t_hx'])
    order = np.argsort(soc_a)
    sc, th = soc_a[order], thx_a[order]
    spread = []
    for lo in np.arange(sc.min(), sc.max(), 0.02):
        sel = (sc >= lo) & (sc < lo + 0.02)
        if sel.sum() >= 2:
            spread.append((float(lo), float(th[sel].max() - th[sel].min()), int(sel.sum())))
    out['t_hx_spread_per_soc_bin'] = spread
    if spread:
        worst = max(spread, key=lambda x: x[1])
        print(f"\nVI SAO M4 SAI — cung mot SoC ung voi nhieu T_hx khac nhau (phu thuoc LICH SU):")
        print(f"  Dai T_hx trong mot o SoC rong 0,02: trung vi "
              f"{np.median([x[1] for x in spread]):.3f} K, lon nhat {worst[1]:.3f} K "
              f"(o SoC {worst[0]:.2f}, {worst[2]} buoc)")
        print(f"  Mot ham cua RIENG SoC khong the bieu dien duoc dai do.")

    path = os.path.join(OUT, 'compare_pcm_models.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2, default=float)
    print(f"\nDa luu -> {path}")

    if args.no_sweep:
        return

    recs = sweep(list(range(args.days)), list(POLICIES))
    agg = {
        'n_to_hop': len(recs),
        'days': args.days,
        'policies': list(POLICIES),
        'M4_soc_only_rel_rmse_pct': tom_tat([r['soc_only']['rel_rmse_pct'] for r in recs]),
        'M2_dH_sign_rel_rmse_pct': tom_tat([r['dH_sign']['rel_rmse_pct'] for r in recs]),
        'M3_no_hyst_rel_rmse_pct': tom_tat([r['no_hysteresis']['rel_rmse_pct'] for r in recs]),
        'M4_soc_only_rmse_kW': tom_tat([r['soc_only']['rmse'] for r in recs]),
        'M4_soc_only_max_abs_kW': tom_tat([r['soc_only']['max_abs'] for r in recs]),
        'M2_dH_sign_rmse_kW': tom_tat([r['dH_sign']['rmse'] for r in recs]),
        'M3_no_hyst_rmse_kW': tom_tat([r['no_hysteresis']['rmse'] for r in recs]),
        't_hx_spread_median_K': tom_tat([r['t_hx_spread_median_K'] for r in recs]),
        't_hx_spread_max_K': tom_tat([r['t_hx_spread_max_K'] for r in recs]),
        'theo_bo_dieu_khien': {},
    }
    for pol in POLICIES:
        sub = [r for r in recs if r['policy'] == pol]
        agg['theo_bo_dieu_khien'][pol] = {
            'M4_rel_rmse_pct': tom_tat([r['soc_only']['rel_rmse_pct'] for r in sub]),
            'M2_rel_rmse_pct': tom_tat([r['dH_sign']['rel_rmse_pct'] for r in sub]),
            'M3_rel_rmse_pct': tom_tat([r['no_hysteresis']['rel_rmse_pct'] for r in sub]),
            't_hx_spread_median_K': tom_tat([r['t_hx_spread_median_K'] for r in sub]),
        }

    sp = os.path.join(OUT, 'compare_pcm_models_sweep.json')
    with open(sp, 'w', encoding='utf-8') as f:
        json.dump({'tom_tat': agg, 'to_hop': recs}, f, indent=2, default=float)

    print()
    print('=' * 86)
    print(f"TOM TAT QUET — {len(recs)} to hop ({args.days} ngay x {len(POLICIES)} bo dieu khien)")
    print('=' * 86)
    for lab, k in (('M4 ham cua RIENG SoC', 'M4_soc_only_rel_rmse_pct'),
                   ('M2 luat dau dH     ', 'M2_dH_sign_rel_rmse_pct'),
                   ('M3 bo dai tre nhiet', 'M3_no_hyst_rel_rmse_pct')):
        t = agg[k]
        print(f"  {lab}  RMSE tuong doi: trung vi {t['median']:7.3f} %  "
              f"IQR [{t['q1']:.3f}; {t['q3']:.3f}]  khoang [{t['min']:.3f}; {t['max']:.3f}]")
    t = agg['t_hx_spread_median_K']
    print(f"  Dai T_hx trong o SoC 0,02: trung vi {t['median']:.3f} K  "
          f"IQR [{t['q1']:.3f}; {t['q3']:.3f}]  khoang [{t['min']:.3f}; {t['max']:.3f}]")
    print()
    for pol, v in agg['theo_bo_dieu_khien'].items():
        print(f"  {pol:20s} M4 {v['M4_rel_rmse_pct']['median']:7.2f} %  "
              f"M2 {v['M2_rel_rmse_pct']['median']:6.2f} %  "
              f"M3 {v['M3_rel_rmse_pct']['median']:8.5f} %  "
              f"dai T_hx {v['t_hx_spread_median_K']['median']:.2f} K")
    print(f"\nDa luu -> {sp}")


if __name__ == '__main__':
    main()
