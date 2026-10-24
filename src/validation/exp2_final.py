"""PHAN TICH CUOI CUA EXP2 — N_final = 20 seed."""
import argparse
import collections
import glob
import json
import os

import numpy as np

from src.evaluate import (EVAL_DAYS, RESULTS_DIR, UNMET_TOL_KWH, make_env, run_episode,
                          make_model_policy)
from src.validation.exp2_protocol import (MARGIN_PP, paired_ci, tost_paired,
                                          n_for_tost, n_for_precision, SEED_BUDGET_MAX)

REC_DIR = os.path.join(RESULTS_DIR, 'exp2_ablation', 'records')
CKPT_DIR = os.path.join(RESULTS_DIR, 'exp2_ablation')
OUT = os.path.join(RESULTS_DIR, 'exp2_ablation', 'exp2_final.json')
CELLS = [('00', 'rl_thuan', False), ('10', 'reward_only', False),
         ('01', 'projection_only', True), ('11', 'pcrl_full', True)]


def load_records():
    by = collections.defaultdict(dict)
    for p in glob.glob(os.path.join(REC_DIR, '*.json')):
        r = json.load(open(p, encoding='utf-8'))
        by[r['seed']][r['cell']] = r
    return {s: v for s, v in by.items() if len(v) == 4}


def contrasts(by):
    """Ba contrast 2x2 tren TUNG seed. Bon o cung seed nen ghep cap duoc."""
    C = {'phat_mem': [], 'chieu_cung': [], 'tuong_tac': []}
    for s in sorted(by):
        r = by[s]
        a = r['pcrl_full']['saving_pct']; b = r['reward_only']['saving_pct']
        c = r['projection_only']['saving_pct']; e = r['rl_thuan']['saving_pct']
        C['phat_mem'].append((a + b) / 2 - (c + e) / 2)
        C['chieu_cung'].append((a + c) / 2 - (b + e) / 2)
        C['tuong_tac'].append(a - b - c + e)
    return C


def recheck(by, days):
    """Danh gia lai checkpoint de lay ba chi so co don vi. KHONG huan luyen lai."""
    from src.agents.pcrl_agent import PCRLAgent, release_agent
    out = collections.defaultdict(dict)
    for code, name, safety in CELLS:
        for s in sorted(by):
            mp = os.path.join(CKPT_DIR, f'{name}_seed{s}', 'model.zip')
            if not os.path.exists(mp):
                continue
            vn = os.path.join(CKPT_DIR, f'{name}_seed{s}', 'vec_normalize.pkl')
            ag = PCRLAgent(algorithm='SAC', safety_projection=safety)
            ag.load(mp, vn if os.path.exists(vn) else None)
            pol = make_model_policy(ag.model, ag.vec_env)
            ms = [run_episode(make_env(safety=safety), d, pol)[1] for d in days]
            out[name][s] = {
                k: float(np.mean([m[k] for m in ms]))
                for k in ('soc_out_of_bounds', 'soc_oob_hours', 'soc_oob_max_depth',
                          'soc_oob_integral', 'unmet_kWh', 'total_cost_adj')}
            out[name][s]['soc_min_reached'] = float(min(m['soc_min_reached'] for m in ms))
            out[name][s]['soc_oob_max_depth'] = float(max(m['soc_oob_max_depth'] for m in ms))
            release_agent(ag); del ag
            print(f"  {code} {name:16s} seed {s:2d}: oob {out[name][s]['soc_out_of_bounds']:7.1f} "
                  f"| sau max {out[name][s]['soc_oob_max_depth']:.2e} "
                  f"| SoC min {out[name][s]['soc_min_reached']:.5f}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description='Phan tich cuoi Exp2 (N_final = 20)')
    ap.add_argument('--recheck', action='store_true',
                    help='Danh gia lai 80 checkpoint de lay ba chi so co don vi (~2 gio)')
    ap.add_argument('--days', type=int, default=0)
    args = ap.parse_args()
    days = EVAL_DAYS[:args.days] if args.days else EVAL_DAYS

    by = load_records()
    n = len(by)
    print('=' * 100)
    print(f'EXP2 — PHAN TICH CUOI, N_final = {n} seed (KHONG phai pilot)')
    print(f'Tran ngan sach da cam ket = {SEED_BUDGET_MAX}; bien tuong duong +-{MARGIN_PP} d.p.t.')
    print('=' * 100)

    C = contrasts(by)
    res = {'n_seed': n, 'seeds': sorted(by), 'margin_pp': MARGIN_PP, 'contrasts': {}}
    print(f"\n{'contrast':14s} {'tb':>8} {'SD':>7} {'CI95':>17} {'nua-rong':>9}")
    for k, v in C.items():
        ci = paired_ci(v)
        res['contrasts'][k] = {**ci, 'values': [float(x) for x in v]}
        print(f"{k:14s} {ci['mean']:+8.3f} {ci['sd']:7.3f} "
              f"[{ci['ci95'][0]:+5.2f},{ci['ci95'][1]:+5.2f}] {ci['half_width']:9.2f}")

    t = tost_paired(C['phat_mem'])
    res['cau_hoi_2_tost_phat_mem'] = t
    n_req, _ = n_for_tost(np.std(C['phat_mem'], ddof=1))
    n_pr, _ = n_for_precision(np.std(C['chieu_cung'], ddof=1))
    res['n_required'] = {'tost_phat_mem': n_req, 'do_chinh_xac_chieu_cung': n_pr,
                         'budget_max': SEED_BUDGET_MAX}
    print(f"\nCAU HOI 2 — TOST phat mem (bien +-{MARGIN_PP}):")
    print(f"  p_tost = {t['p_tost']:.4f} | CI90 = [{t['ci90'][0]:+.3f}, {t['ci90'][1]:+.3f}]")
    verdict = ('TUONG DUONG theo phep kiem da dinh' if t['equivalent']
               else 'CHUA DU BANG CHUNG TUONG DUONG')
    res['cau_hoi_2_ket_luan'] = verdict
    print(f"  => {verdict}")
    if not t['equivalent']:
        print("     (KHONG duoc suy ra 'khac biet dang ke', KHONG viet 'tuong duong nhung luc thap')")
    print(f"  n can: TOST {n_req} | do chinh xac chieu cung {n_pr} | tran {SEED_BUDGET_MAX}")

    if args.recheck:
        print(f"\nDanh gia lai {4 * n} checkpoint tren {len(days)} ngay (khong huan luyen lai):")
        rc = recheck(by, days)
        res['recheck'] = rc
    else:
        rc = None

    print(f"\nCAU HOI 1 — chieu cung, hai truc (tu ban ghi):")
    print(f"  {'o':18s} {'tiet kiem':>16} {'soc_oob':>9} {'unmet':>7}")
    for code, name, _ in CELLS:
        order = sorted(by)
        v = [by[s][name]['saving_pct'] for s in order]
        o = [by[s][name]['agg']['soc_out_of_bounds']['mean'] for s in order]
        u = [by[s][name]['agg']['unmet_kWh']['mean'] for s in order]
        n_ok = int(sum(1 for x in u if x <= UNMET_TOL_KWH))
        res.setdefault('cells', {})[name] = {
            'saving_pct_mean': float(np.mean(v)), 'saving_pct_sd': float(np.std(v, ddof=1)),
            'soc_out_of_bounds_mean': float(np.mean(o)),
            'unmet_kWh_mean': float(np.mean(u)), 'unmet_kWh_median': float(np.median(u)),
            'unmet_kWh_max': float(np.max(u)),
            'n_seed_unmet_over_tol': int(len(u) - n_ok),
            'do_tin_cay_dich_vu': n_ok / max(len(u), 1),
            'seeds_vi_pham': [int(s_) for s_, x in zip(order, u) if x > UNMET_TOL_KWH]}
        print(f"  {code} {name:15s} {np.mean(v):+7.2f} +- {np.std(v, ddof=1):4.2f} "
              f"{np.mean(o):9.1f} {np.mean(u):7.3f}")
        print(f"       -> dich vu: median {np.median(u):.3f} | do tin cay "
              f"{n_ok}/{len(u)} = {100 * n_ok / len(u):.0f} % lan huan luyen dat nguong "
              f"{UNMET_TOL_KWH} kWh/ngay | max {np.max(u):.2f}")
        if rc and name in rc:
            md = max(rc[name][s]['soc_oob_max_depth'] for s in rc[name])
            ig = float(np.mean([rc[name][s]['soc_oob_integral'] for s in rc[name]]))
            hr = float(np.mean([rc[name][s]['soc_oob_hours'] for s in rc[name]]))
            sm = min(rc[name][s]['soc_min_reached'] for s in rc[name])
            res['cells'][name].update({'soc_oob_max_depth': md, 'soc_oob_integral': ig,
                                       'soc_oob_hours': hr, 'soc_min_reached': sm})
            print(f"       -> gio ngoai mien {hr:5.2f} h/ngay | do sau max {md:.2e} "
                  f"| tich phan {ig:.2e} SoC.h | SoC thap nhat {sm:.5f}")

    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=2, default=float)
    print(f"\nDa luu -> {OUT}")


if __name__ == '__main__':
    main()
