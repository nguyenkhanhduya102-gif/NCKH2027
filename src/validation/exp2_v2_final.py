"""PHAN TICH CUOI EXP2 v2 — theo giao thuc dong bang `exp2_v2_protocol.py`."""
import argparse
import collections
import subprocess
import glob
import json
import os

import numpy as np

from src.evaluate import RESULTS_DIR
from src.validation import exp2_v2_protocol as P2
from src.validation.exp2_protocol import paired_ci, tost_paired

V2_REC = os.path.join(RESULTS_DIR, 'v2', 'exp2_ablation', 'records')
V1_REC = os.path.join(RESULTS_DIR, 'exp2_ablation', 'records')
V1_REF = os.path.join(os.path.dirname(RESULTS_DIR), P2.V1_REFERENCE, 'records')
NAMES = list(P2.CELLS.values())
PROJ = {'rl_thuan': False, 'reward_only': False, 'projection_only': True, 'pcrl_full': True}


def stop(msg):
    raise SystemExit(f'\n[TOAN VEN] {msg}\nDUNG truoc khi phan tich (giao thuc Exp2 v2).')


def load(rec_dir):
    by = collections.defaultdict(dict)
    for p in glob.glob(os.path.join(rec_dir, '*.json')):
        r = json.load(open(p, encoding='utf-8'))
        by[r['seed']][r['cell']] = r
    return by


def integrity(by, smoke):
    """Muc 9 C4 cua giao thuc. Moi dieu kien truot -> DUNG."""
    recs = [r for s in by.values() for r in s.values()]
    need = 4 * P2.N_SEED
    if not smoke and (len(recs) != need or sorted(by) != list(P2.SEEDS)
                      or any(len(v) != 4 for v in by.values())):
        stop(f'can du {need} ban ghi (4 o x seed 0-19), co {len(recs)}.')
    fps = [r['fingerprint'] for r in recs]
    gits = sorted({f['git'] for f in fps})
    src_diff = []
    for g in gits[1:]:
        try:
            src_diff += subprocess.check_output(['git', 'diff', '--name-only', gits[0], g, '--',
                                                 'src'], cwd=os.path.dirname(RESULTS_DIR),
                                                text=True).split()
        except Exception as e:
            stop(f'khong so duoc src giua {gits[0]} va {g}: {e}')
    checks = {
        'complete': all(r.get('complete') for r in recs),
        'git_hash_cung_ma_nguon': not src_diff,
        'src_sach': all(f['src_dirty'] is False for f in fps),
        'pcrl_version_v2': all(f.get('pcrl_version') == 'v2' for f in fps),
        'dau_tay_giao_thuc_hien_hanh': all(f.get('protocol') == P2.protocol_fingerprint()
                                           for f in fps),
        'co_per_day_day_du': all(r.get('per_day') for r in recs),
    }
    bad = [k for k, v in checks.items() if not v]
    if bad:
        stop(f'truot: {bad} | git = {gits} | src khac: {sorted(set(src_diff))}')
    for r in recs:
        P2.require_day_metrics(r['per_day'], where=f"{r['cell']} seed {r['seed']}")
    by_git = collections.Counter(f['git'] for f in fps)
    return {**checks, 'git': gits[0], 'git_hashes': dict(by_git), 'n_records': len(recs)}


def check_d1(by, smoke):
    """D1: o 00 v2 phai TRUNG o 00 v1 tung ngay (T4: lambda = 0, khong chieu -> v2 == v1)."""
    if smoke:
        return {'pass': None, 'note': 'BO QUA o che do smoke (ngan sach/ngay khac v1)'}
    lech = []
    for s in P2.SEEDS:
        v1 = json.load(open(os.path.join(V1_REC, f'00_rl_thuan_seed{s}.json'),
                            encoding='utf-8'))['per_day_cost']
        v2 = by[s]['rl_thuan']['per_day_cost']
        if v1 != v2:
            lech.append(s)
    if lech:
        stop(f'D1: o 00 v2 KHONG trung v1 o seed {lech}. Khong phan tich cho toi khi giai thich.')
    return {'pass': True, 'n_seed': P2.N_SEED}


def u_seed(r):
    return float(np.mean([d['unmet_kWh'] for d in r['per_day']]))


def service(by, seeds):
    tol = P2.SERVICE_TOL
    out = {'cells': {}}
    for name in NAMES:
        rows = [by[s][name] for s in seeds]
        u = np.array([u_seed(r) for r in rows])
        days = [d['unmet_kWh'] for r in rows for d in r['per_day']]
        k = int((u <= tol).sum())
        k_strict = int(sum(all(d['unmet_kWh'] <= tol for d in r['per_day']) for r in rows))
        lo, hi = P2.clopper_pearson(k, len(u))
        blo, bhi = P2.bootstrap_ci(u)
        out['cells'][name] = {
            'do_tin_cay': k, 'n': len(u), 'do_tin_cay_ci95': [lo, hi],
            'do_tin_cay_nghiem_ngat': k_strict,
            'trung_vi': float(np.median(u)), 'trung_binh': float(u.mean()),
            'trung_binh_ci95': [blo, bhi], 'cuc_dai_seed': float(u.max()),
            'cuc_dai_ngay': float(max(days)),
            'ngay_seed_vi_pham': int(sum(x > tol for x in days)), 'ngay_seed_tong': len(days),
            'unmet_peak_kW_max': float(max(d['unmet_peak_kW'] for r in rows
                                           for d in r['per_day'])),
            'du_dieu_kien_kinh_te': bool(np.median(u) <= tol),
            'u_theo_seed': [float(x) for x in u]}
    U = {n: np.array(out['cells'][n]['u_theo_seed']) for n in NAMES}
    R = {'S_proj': ((U['pcrl_full'] - U['reward_only']) + (U['projection_only'] - U['rl_thuan'])) / 2,
         'S_soft': ((U['reward_only'] - U['rl_thuan']) + (U['pcrl_full'] - U['projection_only'])) / 2}
    fam = {k: P2.paired_test(R[k], P2.SERVICE_ALTERNATIVE) for k in P2.SERVICE_FAMILY}
    adj, rej = P2.holm([fam[k]['p_raw'] for k in P2.SERVICE_FAMILY])
    for k, a, rj in zip(P2.SERVICE_FAMILY, adj, rej):
        fam[k].update({'p_holm': a, 'bac_bo': rj,
                       'ket_luan': ('co bang chung khac biet dich vu' if rj
                                    else 'chua du bang chung ve khac biet dich vu')})
    out['ho_xac_nhan'] = fam
    return out


FEAS = ('soc_oob_integral', 'soc_oob_max_depth', 'soc_oob_hours', 'tes_violations',
        'p_phys_excess_kWh_proj')


def seed_mean(r, k):
    return float(np.mean([d[k] for d in r['per_day']]))


def feasibility(by, seeds):
    out = {}
    for k in FEAS:
        v = {n: np.array([seed_mean(by[s][n], k) for s in seeds]) for n in NAMES}
        R = ((v['pcrl_full'] - v['reward_only']) + (v['projection_only'] - v['rl_thuan'])) / 2
        lo, hi = P2.bootstrap_ci(R)
        out[k] = {'contrast_chieu_mean': float(R.mean()), 'ci95': [lo, hi],
                  'theo_o_mean': {n: float(v[n].mean()) for n in NAMES}}
    out['so_checkpoint_tes_bang_0'] = {
        n: int(sum(all(d['tes_violations'] == 0 for d in by[s][n]['per_day']) for s in seeds))
        for n in NAMES if PROJ[n]}
    return out


def d2(by, seeds, smoke):
    v1 = {}
    for p in glob.glob(os.path.join(V1_REF, '*.json')):
        r = json.load(open(p, encoding='utf-8'))
        v1[(r['cell'], r['seed'])] = r
    out = {}
    for cell in P2.D2_CELLS:
        have = [s for s in seeds if (cell, s) in v1]
        if len(have) != len(seeds):
            if smoke:
                out[cell] = {'note': 'BO QUA o che do smoke: thieu chuan v1'}
                continue
            stop(f'D2: thieu chuan v1 cho {cell} o seed {sorted(set(seeds) - set(have))}. '
                 f'Chay exp2_v2_v1ref truoc.')
        R = np.array([seed_mean(by[s][cell], P2.D2_METRIC) - seed_mean(v1[(cell, s)], P2.D2_METRIC)
                      for s in seeds])
        res = P2.paired_test(R, P2.D2_ALTERNATIVE)
        res['ho_tro'] = {k: {'v2_mean': float(np.mean([seed_mean(by[s][cell], k) for s in seeds])),
                             'v1_mean': float(np.mean([seed_mean(v1[(cell, s)], k) for s in seeds]))}
                         for k in P2.D2_SUPPORT}
        out[cell] = res
    tested = [c for c in P2.D2_CELLS if 'p_raw' in out.get(c, {})]
    if tested:
        adj, rej = P2.holm([out[c]['p_raw'] for c in tested])
        for c, a, rj in zip(tested, adj, rej):
            out[c].update({'p_holm': a, 'bac_bo': rj,
                           'ket_luan': ('co bang chung policy v2 bi chieu IT HON v1' if rj
                                        else 'chua du bang chung policy v2 bi chieu it hon v1')})
    return out


OVL = P2.OVERLOAD_ANALYSIS


def _days(r, overload):
    return [d for d in r['per_day'] if (d['ovl_day'] == 1.0) == overload]


def _summ(vals):
    v = np.array([x for x in vals if np.isfinite(x)], dtype=float)
    if v.size == 0:
        return {'n': 0}
    return {'n': int(v.size), 'trung_vi': float(np.median(v)), 'trung_binh': float(v.mean()),
            'min': float(v.min()), 'max': float(v.max())}


def _block(rows):
    """Rows: danh sach per_day cua cac (seed hoac phuong phap). Tach ngay qua tai / ngay thuong."""
    ov = [d for r in rows for d in r if d['ovl_day'] == 1.0]
    nm = [d for r in rows for d in r if d['ovl_day'] == 0.0]
    thr = OVL['R1_threshold_reserve_ratio']
    return {
        'n_seed_ngay_qua_tai': len(ov), 'n_seed_ngay_thuong': len(nm),
        'qua_tai': {k: _summ([d[k] for d in ov]) for k in OVL['overload_metrics']},
        'R1_ty_le_du_phong_du': (float(np.mean([d['ovl_reserve_ratio'] >= thr for d in ov]))
                                 if ov else None),
        'ngay_thuong': {k: _summ([d[k] for d in nm]) for k in OVL['normal_day_metrics']},
    }


def overload(by, seeds):
    """Phan tich phu MO TA. Khong co p-value: chi 3/28 ngay co tai vuot 650 kW."""
    ref = {}
    for p in glob.glob(os.path.join(V1_REF, '*.json')):
        r = json.load(open(p, encoding='utf-8'))
        ref[(r['cell'], r['seed'])] = r
    out = {'v2': {n: _block([by[s][n]['per_day'] for s in seeds]) for n in NAMES}}
    out['v1_cung_seed'] = {n: _block([ref[(n, s)]['per_day'] for s in seeds])
                           for n in NAMES if all((n, s) in ref for s in seeds)}
    if ('RuleBased', None) in ref:
        out['RuleBased'] = _block([ref[('RuleBased', None)]['per_day']])
    out['cach_phat_bieu'] = (
        "MO TA. 'unmet = 0' chua du: supervisor co the sua ho. Neu v2 dat dich vu ma ngay thuong "
        "giu du phong/nap ngang RuleBased thi goi la 'dieu khien an toan', KHONG goi la 'nhan biet "
        "hay du bao su kien hiem'.")
    return out


def economics(by, seeds, svc):
    s = {n: np.array([by[x][n]['saving_pct'] for x in seeds]) for n in NAMES}
    C = {'phat_mem': (s['pcrl_full'] + s['reward_only']) / 2 - (s['projection_only'] + s['rl_thuan']) / 2,
         'chieu_cung': (s['pcrl_full'] + s['projection_only']) / 2 - (s['reward_only'] + s['rl_thuan']) / 2,
         'tuong_tac': s['pcrl_full'] - s['reward_only'] - s['projection_only'] + s['rl_thuan']}
    out = {'contrasts': {k: paired_ci(v) for k, v in C.items()}}
    t = tost_paired(C['phat_mem'], margin=P2.COST_MARGIN_PP)
    out['tost_phat_mem'] = t
    out['tost_ket_luan'] = ('TUONG DUONG theo phep kiem da dinh' if t.get('equivalent')
                            else 'CHUA DU BANG CHUNG TUONG DUONG')
    out['tiet_kiem_theo_o'] = {
        n: {'mean': float(s[n].mean()),
            'du_dieu_kien_xep_hang': svc['cells'][n]['du_dieu_kien_kinh_te']} for n in NAMES}
    return out


def v1_side_by_side():
    out = {}
    for n in NAMES:
        rs = [json.load(open(p, encoding='utf-8'))
              for p in glob.glob(os.path.join(V1_REC, f'*_{n}_seed*.json'))]
        if not rs:
            continue
        u = np.array([r['agg']['unmet_kWh']['mean'] for r in rs])
        out[n] = {'n': len(rs), 'do_tin_cay': int((u <= P2.SERVICE_TOL).sum()),
                  'trung_vi_u': float(np.median(u)), 'cuc_dai_u': float(u.max()),
                  'tiet_kiem_mean': float(np.mean([r['saving_pct'] for r in rs])),
                  'note': 'v1, MO TA — khong kiem dinh v1-v2 ngoai D2'}
    return out


def main():
    ap = argparse.ArgumentParser(description='Phan tich cuoi Exp2 v2')
    ap.add_argument('--records', default=V2_REC)
    ap.add_argument('--smoke', action='store_true',
                    help='chi kiem duong ong tren ban ghi A6 (it seed, it ngay); khong ket luan')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    by = load(args.records)
    seeds = sorted(s for s, v in by.items() if len(v) == 4)
    res = {'giao_thuc': P2.protocol_fingerprint(), 'smoke': args.smoke, 'seeds': seeds}
    res['toan_ven'] = integrity(by, args.smoke)
    res['D1'] = check_d1(by, args.smoke)
    res['1_dich_vu'] = service(by, seeds)
    res['2_kha_thi'] = feasibility(by, seeds)
    res['3_D2_policy_hoc_rang_buoc'] = d2(by, seeds, args.smoke)
    res['3b_su_kien_qua_tai_mo_ta'] = overload(by, seeds)
    res['4_kinh_te'] = economics(by, seeds, res['1_dich_vu'])
    res['5_v1_song_song_mo_ta'] = v1_side_by_side()

    print('=' * 96)
    print(f"EXP2 v2 — {'SMOKE (khong ket luan)' if args.smoke else 'PHAN TICH CUOI'} | "
          f"{len(seeds)} seed | git {res['toan_ven']['git']} | D1 {res['D1']['pass']}")
    print('=' * 96)
    print('1. DICH VU')
    for n, c in res['1_dich_vu']['cells'].items():
        print(f"   {n:16s} dat {c['do_tin_cay']}/{c['n']} (nghiem ngat {c['do_tin_cay_nghiem_ngat']}) "
              f"| trung vi {c['trung_vi']:.3f} | max seed {c['cuc_dai_seed']:.2f} | max ngay "
              f"{c['cuc_dai_ngay']:.2f} | ngay-seed vi pham {c['ngay_seed_vi_pham']}/{c['ngay_seed_tong']}")
    for k, f in res['1_dich_vu']['ho_xac_nhan'].items():
        print(f"   {k}: tb {f['mean']:+.3f} CI95 [{f['ci95'][0]:+.3f}; {f['ci95'][1]:+.3f}] "
              f"p_holm {f['p_holm']:.4f} -> {f['ket_luan']}")
    print('3. D2 (policy tu hoc rang buoc)')
    for c, f in res['3_D2_policy_hoc_rang_buoc'].items():
        print(f"   {c}: {f.get('ket_luan', f.get('note'))}"
              + (f" | tb {f['mean']:+.4f} p_holm {f['p_holm']:.4f}" if 'p_holm' in f else ''))
    print('3b. SU KIEN QUA TAI (MO TA)')
    for src_name, blk in (('v2', res['3b_su_kien_qua_tai_mo_ta']['v2']),
                          ('RuleBased', {'_': res['3b_su_kien_qua_tai_mo_ta'].get('RuleBased')})):
        for n, b in blk.items():
            if not b:
                continue
            rr = b['qua_tai'].get('ovl_reserve_ratio', {})
            print(f"   {src_name:9s} {n:16s} seed-ngay qua tai {b['n_seed_ngay_qua_tai']:3d} | "
                  f"R1 du phong du {b['R1_ty_le_du_phong_du']} | ty le du phong trung vi "
                  f"{rr.get('trung_vi', float('nan')):.2f}")
    print(f"4. KINH TE: TOST phat mem -> {res['4_kinh_te']['tost_ket_luan']}")
    out = args.out or os.path.join(os.path.dirname(args.records), 'exp2_v2_final.json')
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=2, default=float, ensure_ascii=False)
    print(f'Da luu -> {out}')


if __name__ == '__main__':
    main()
