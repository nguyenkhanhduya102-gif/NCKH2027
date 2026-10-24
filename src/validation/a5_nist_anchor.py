"""A5 — NEO THUC NGHIEM cho luat tao mam, dua tren hai ca nap cua NIST IBAL."""
import json
import os

import numpy as np

from src.evaluate import RESULTS_DIR, make_env

OUT = os.path.join(RESULTS_DIR, 'a5_nist_anchor')

NIST = {
    'from_0pct': {'tag': 'Charge the ice tank from 0 %', 'day': '2017-10-20',
                  'T_out_min_C': -2.5934, 'recalescence_K': 2.09, 'recal_minutes': 14.5,
                  'plateau_C': -0.4785, 'co_da_ban_dau': False},
    'from_36pct': {'tag': 'Charge the ice tank from 36 %', 'day': '2017-10-25',
                   'T_out_min_C': -2.2063, 'recalescence_K': 0.0,
                   'co_da_ban_dau': True},
}

HOURS = 10.0
ACTION_CHARGE = -1.0
T_RANGE = 0.5

T_NUC_CASES = {
    'danh_dinh_0': 0.0,
    'NIST_-1.6': -1.6,
    'NIST_-2.3': -2.3,
    'NIST_-2.6': -2.6,
}


def ov_for(t_nuc):
    """Override vat lieu cho mot T_nuc mong muon (T_nuc = T_freeze + T_range)."""
    return {'material_overrides': {'T_freeze': t_nuc - T_RANGE, 'T_range': T_RANGE}}


def run(soc_init, mode=None, hours=HOURS, t_nuc=0.0):
    """Nap het cong suat tu mot SoC ban dau."""
    env = make_env(safety=False, overrides=ov_for(t_nuc))
    env.reset(seed=0, options={'day': 0, 'T_init': 0.5, 'SoC_init': soc_init})
    if mode:
        env.pcm.hysteresis.mode = mode
    idx, _ = env._hx_geometry()
    T_melt = env.pcm.hysteresis.T_melt
    n = int(hours * env.steps_per_hour)
    t, T_hx, T_min_node, soc, self_n, nb_n = [], [], [], [], [], []
    sc_frac, sc_depth, T_sc_mean = [], [], []
    for k in range(n):
        T = env.pcm.T
        liq = ~env.pcm.hysteresis.melting
        under = liq & (T < T_melt)
        t.append(k * env.dt / 60.0)
        T_hx.append(float(np.mean(T[idx])))
        T_min_node.append(float(np.min(T)))
        sc_frac.append(float(under.mean()))
        sc_depth.append(float(np.max(T_melt - T[under])) if under.any() else 0.0)
        T_sc_mean.append(float(np.mean(T[under])) if under.any() else float('nan'))
        soc.append(1.0 - float(np.mean(env.pcm.phase_fraction)))
        self_n.append(int(env.pcm.hysteresis.n_nucleation_self))
        nb_n.append(int(env.pcm.hysteresis.n_nucleation_neighbor))
        env.step(np.array([ACTION_CHARGE]))
    return {'t_min': t, 'T_hx': T_hx, 'T_min_node': T_min_node, 'soc': soc,
            'n_self': self_n, 'n_neighbor': nb_n,
            'supercooled_frac': sc_frac, 'supercool_depth_K': sc_depth,
            'T_supercooled_mean': T_sc_mean}


def analyse(tr, T_melt=0.0):
    """Do QUA LANH tren nhung nut CON LONG, va RECALESCENCE cuc bo quanh luc tu ket tinh."""
    t = np.asarray(tr['t_min'])
    depth = np.asarray(tr['supercool_depth_K'])
    frac = np.asarray(tr['supercooled_frac'])
    Tsc = np.asarray(tr['T_supercooled_mean'])
    self_cum = np.asarray(tr['n_self'])

    sc_max = float(np.max(depth)) if depth.size else 0.0
    i_sc = int(np.argmax(depth)) if depth.size else 0

    recal_K, recal_min = 0.0, 0.0
    fired = np.nonzero(np.diff(self_cum) > 0)[0]
    if fired.size:
        i0 = int(fired[0])
        w = min(len(Tsc) - 1, i0 + int(30 * 60 / 120))
        seg = Tsc[i0:w + 1]
        seg = seg[~np.isnan(seg)]
        if seg.size > 1:
            recal_K = float(np.max(seg) - seg[0])
            recal_min = float((np.argmax(seg)) * 2.0)
    return {'supercool_max_K': sc_max, 'supercool_max_at_min': float(t[i_sc]),
            'supercooled_frac_max': float(np.max(frac)) if frac.size else 0.0,
            'recalescence_K': recal_K, 'recal_minutes': recal_min,
            'n_self_total': int(tr['n_self'][-1]), 'n_neighbor_total': int(tr['n_neighbor'][-1]),
            'T_min_node_C': float(np.min(tr['T_min_node'])),
            'soc_cuoi': float(tr['soc'][-1])}


def main():
    os.makedirs(OUT, exist_ok=True)
    print('=' * 88)
    print('A5 — NEO THUC NGHIEM: twin co tai tao duoc SU KHAC BIET giua hai ca NIST khong?')
    print('=' * 88)
    print('QUAN SAT NIST:')
    for k, v in NIST.items():
        print(f"  {v['day']}  {v['tag']:36s} T_out min {v['T_out_min_C']:+.3f} C, "
              f"recalescence {v['recalescence_K']:.2f} K")
    print('\n  Ca "tu 0 %" (khong con da) -> QUA LANH roi TU KET TINH')
    print('  Ca "tu 36 %" (con da)      -> KHONG qua lanh, gieo mam ngay')

    cases = {}
    for name, tn in T_NUC_CASES.items():
        cases[f'twin_{name}_tu_0pct'] = {'soc': 0.00, 'mode': None, 't_nuc': tn,
                                         'lab': f'twin T_nuc={tn:+.1f}, tu SoC 0 (tan het)'}
        cases[f'twin_{name}_tu_36pct'] = {'soc': 0.36, 'mode': None, 't_nuc': tn,
                                          'lab': f'twin T_nuc={tn:+.1f}, tu SoC 0,36 (con da)'}
    cases['dH_tu_0pct'] = {'soc': 0.00, 'mode': 'branch', 't_nuc': -2.3,
                           'lab': 'luat dau dH, tu SoC 0'}
    cases['dH_tu_36pct'] = {'soc': 0.36, 'mode': 'branch', 't_nuc': -2.3,
                            'lab': 'luat dau dH, tu SoC 0,36'}
    out = {'nist_observation': NIST, 'hours': HOURS, 'action': ACTION_CHARGE, 'cases': {}}
    print(f"\n{'ca mo phong':>32} {'qua lanh sau (K)':>17} {'% nut qua lanh':>15} "
          f"{'recal (K)':>10} {'tu ket tinh':>12} {'gieo mam':>10} {'T min luoi':>11}")
    for key, c in cases.items():
        tr = run(c['soc'], c['mode'], t_nuc=c['t_nuc'])
        a = analyse(tr)
        out['cases'][key] = {'config': c, 'analysis': a, 'traj': tr}
        print(f"{c['lab']:>32} {a['supercool_max_K']:>17.3f} "
              f"{100*a['supercooled_frac_max']:>14.1f}% {a['recalescence_K']:>10.3f} "
              f"{a['n_self_total']:>12d} {a['n_neighbor_total']:>10d} "
              f"{a['T_min_node_C']:>11.3f}")

    print('\n' + '=' * 88)
    print('DOI CHIEU DINH TINH')
    print('=' * 88)
    A = out['cases']
    checks = []

    a0 = A['twin_danh_dinh_0_tu_0pct']['analysis']
    c0 = a0['supercooled_frac_max'] < 1e-9
    checks.append(('O CAU HINH DANH DINH (T_nuc = 0): khong the co qua lanh — dung cau tao', c0,
                   f"{100*a0['supercooled_frac_max']:.1f} % so nut qua lanh. T_nuc = T_freeze + "
                   f"T_range = 0,0 C nen nut tao mam ngay khi cham 0 C."))

    for nm in ('NIST_-1.6', 'NIST_-2.3', 'NIST_-2.6'):
        a_0 = A[f'twin_{nm}_tu_0pct']['analysis']
        a_36 = A[f'twin_{nm}_tu_36pct']['analysis']
        ok = (a_0['supercooled_frac_max'] > 0 and a_36['supercooled_frac_max'] < 1e-9)
        checks.append((f'{nm}: QUA LANH xuat hien o ca "tu 0 %" va KHONG o ca "tu 36 %"', ok,
                       f"qua lanh {100*a_0['supercooled_frac_max']:.1f} % so voi "
                       f"{100*a_36['supercooled_frac_max']:.1f} % so nut; do sau "
                       f"{a_0['supercool_max_K']:.3f} K; tu ket tinh "
                       f"{a_0['n_self_total']} so voi {a_36['n_self_total']}"))

    ar = A['twin_NIST_-2.3_tu_0pct']['analysis']
    c3 = ar['recalescence_K'] > 0
    checks.append(('T_nuc = -2,3: co RECALESCENCE sau khi tu ket tinh', c3,
                   f"{ar['recalescence_K']:.3f} K trong {ar['recal_minutes']:.0f} phut "
                   f"(NIST do duoc 2,09 K trong 14,5 phut — KHAC be, chi so sanh DINH TINH)"))

    d0 = A['dH_tu_0pct']['analysis']
    d36 = A['dH_tu_36pct']['analysis']
    c4 = d0['n_self_total'] == 0 and d36['n_self_total'] == 0
    checks.append(('luat dau dH: KHONG co khai niem tu ket tinh o ca hai ca', c4,
                   f"tu ket tinh {d0['n_self_total']} va {d36['n_self_total']}; "
                   f"T min luoi {d0['T_min_node_C']:.3f} va {d36['T_min_node_C']:.3f} C "
                   f"(chiller dat -5,0 C -> gia tri duoi do la PHI VAT LY)"))

    for lab, ok, ev in checks:
        print(f"  [{'DAT ' if ok else 'KHONG'}] {lab}")
        print(f"          {ev}")
    out['checks'] = [{'tieu_chi': l, 'dat': bool(o), 'bang_chung': e} for l, o, e in checks]

    out['gioi_han'] = (
        "Neo DINH TINH. Be NIST (3104 L ice-on-coil, glycol 30 %) khac han be cua du an "
        "(0,27 m3, 1D), nen KHONG so sanh con so tuyet doi. T_nuc ~ -2,3 C tu ca 20/10 la "
        "UOC LUONG GIAN TIEP qua hieu suat HX (khoang nhay [-2,6; -1,6] theo eps), khong phai "
        "do truc tiep PCM, va KHONG dung de hieu chinh. Hai bo NIST/Cardiff khong dung de "
        "huan luyen bat cu thu gi.")
    print(f"\nGIOI HAN: {out['gioi_han']}")

    path = os.path.join(OUT, 'a5_nist_anchor.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2, ensure_ascii=False, default=float)
    print(f"\nDa luu -> {path}")


if __name__ == '__main__':
    main()
