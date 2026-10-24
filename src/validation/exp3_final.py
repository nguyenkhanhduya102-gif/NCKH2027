"""PHAN TICH CHINH THUC EXP3 — chay SAU khi du 200 ban ghi. Giao thuc: `exp3_protocol.py`."""
import glob
import json
import os
import statistics as st

from src.evaluate import RESULTS_DIR
from src.validation.exp3_protocol import (aulc, samples_to_reach, BUDGETS, CONTRASTS,
                                          PRIMARY_FAMILY, PRIMARY_CONTRAST, BRANCHES,
                                          N_SEED, REFERENCE_BRANCH, TARGET_BRANCH,
                                          ANCHOR_FRACTION, ANCHOR_RULE, UNREACHED_IS_A_RESULT,
                                          PROJECTION_DIAGNOSTICS, IF_REFUTED, UNMET_TOL_KWH)
from src.validation.exp4_protocol import (sign_flip_p, bootstrap_ci, cohen_dz, holm,
                                          N_BOOTSTRAP, BOOTSTRAP_SEED, ALPHA)

OUT = os.path.join(RESULTS_DIR, 'exp3_data_efficiency')
RECORD_DIR = os.path.join(OUT, 'records')
BR = ['pcrl', 'surrogate', 'reward_only', 'pure_rl']
SEEDS = list(range(N_SEED))

REF_IDLE_PCT = 0.01
REF_RULEBASED_PCT = 7.17

RECHECKED_METRICS = {
    'unmet_peak_kW': 'cong suat thieu cuc dai (buoc 1 — DICH VU)',
    'tes_violations': 'vi pham tran truyen nhiet (buoc 2 — KHA THI VAT LY)',
}


RECHECK_DIR = os.path.join(OUT, 'recheck')
RECHECK_METRICS = ['unmet_peak_kW', 'tes_violations']


def load_records():
    """Doc 200 ban ghi goc, roi GHEP ban ghi recheck bang (branch, budget, seed)."""
    rec = {}
    for f in glob.glob(os.path.join(RECORD_DIR, '*.json')):
        r = json.load(open(f, encoding='utf-8'))
        if r.get('complete'):
            rec[(r['branch'], r['budget'], r['seed'])] = r
    n_merged, n_conflict, conflicts = 0, 0, []
    for f in glob.glob(os.path.join(RECHECK_DIR, '*.json')):
        r = json.load(open(f, encoding='utf-8'))
        if not r.get('complete'):
            continue
        k = (r['branch'], r['budget'], r['seed'])
        if k not in rec:
            continue
        for mk, mv in r['agg'].items():
            if mk in rec[k]['agg']:
                a, b = rec[k]['agg'][mk]['mean'], mv['mean']
                if abs(a - b) > 1e-12 * max(1.0, abs(a)):
                    n_conflict += 1
                    conflicts.append(f"{k} {mk}: {a:.10g} vs {b:.10g}")
            else:
                rec[k]['agg'][mk] = mv
        rec[k]['_recheck'] = True
        n_merged += 1
    rec['_merge'] = {'n_merged': n_merged, 'n_conflict': n_conflict,
                     'conflicts': conflicts[:10]}
    return rec


def integrity(rec):
    need = [(b, x, s) for b in BR for x in BUDGETS for s in SEEDS]
    missing = [k for k in need if k not in rec]
    fps = {json.dumps(rec[k]['fingerprint']['protocol'], sort_keys=True) for k in need if k in rec}
    gits = {rec[k]['fingerprint']['git'] for k in need if k in rec}
    dirty = {rec[k]['fingerprint']['src_dirty'] for k in need if k in rec}

    e2 = {}
    for f in glob.glob(os.path.join(RESULTS_DIR, 'exp2_ablation', 'records', '*.json')):
        r = json.load(open(f, encoding='utf-8'))
        e2[(r['cell'], r['seed'])] = r
    pairs = (('pcrl', 'pcrl_full'), ('reward_only', 'reward_only'), ('pure_rl', 'rl_thuan'))
    xcheck = [(b3, s, e2[(c2, s)]['saving_pct'], rec[(b3, 200000, s)]['saving_pct'])
              for b3, c2 in pairs for s in SEEDS
              if (b3, 200000, s) in rec and (c2, s) in e2]
    nok = sum(1 for _b, _s, a, b in xcheck if abs(a - b) < 1e-9)

    gl = sorted(g for g in gits if g)
    src_same, src_diff_files = None, []
    if len(gl) > 1:
        import subprocess
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        src_same = True
        for g in gl[1:]:
            try:
                out = subprocess.check_output(['git', 'diff', '--name-only', gl[0], g, '--', 'src'],
                                              cwd=root, stderr=subprocess.DEVNULL).decode().split()
            except Exception:
                src_same = None
                break
            if out:
                src_same = False
                src_diff_files += out
    by_git = {}
    for k in need:
        if k in rec:
            g = rec[k]['fingerprint']['git']
            by_git[g] = by_git.get(g, 0) + 1
    return {'n_record': len(need) - len(missing), 'n_need': len(need), 'missing': missing,
            'n_protocol_fingerprint': len(fps), 'git': gl, 'records_by_git': by_git,
            'src_identical_across_git': src_same, 'src_diff_files': sorted(set(src_diff_files)),
            'src_dirty': sorted(d for d in dirty if d is not None),
            'exp2_crosscheck': f'{nok}/{len(xcheck)}', 'exp2_crosscheck_ok': nok == len(xcheck)}


def bootstrap_ci_median(v, n_boot=N_BOOTSTRAP, seed=BOOTSTRAP_SEED):
    """CI95 percentile cua TRUNG VI. Ham `bootstrap_ci` cua exp4_protocol lay lai mau cho."""
    import numpy as np
    v = np.asarray(v, dtype=float)
    rng = np.random.default_rng(seed)
    bs = np.median(v[rng.integers(0, v.size, size=(n_boot, v.size))], axis=1)
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def cell(rec, b, x, key):
    """Gia tri cua mot chi so, mot (nhanh, ngan sach), theo 10 seed."""
    return [rec[(b, x, s)]['agg'][key]['mean'] for s in SEEDS]


def main():
    rec = load_records()
    merge = rec.pop('_merge')
    integ = integrity(rec)
    print('=' * 86)
    print('EXP3 — PHAN TICH CHINH THUC')
    print('QUY TAC LEXICOGRAPHIC: dich vu -> kha thi vat ly -> policy tu hoc -> kinh te')
    print('=' * 86)
    print(f"Ban ghi {integ['n_record']}/{integ['n_need']} | dau tay giao thuc DUY NHAT "
          f"{integ['n_protocol_fingerprint'] == 1} | src_dirty {integ['src_dirty']}")
    print(f"Doi chieu Exp2 tai 200k: {integ['exp2_crosscheck']} khop chinh xac")
    print(f"Ghep recheck: {merge['n_merged']}/200 ban ghi, {merge['n_conflict']} xung dot"
          + ("" if not merge['n_conflict'] else f" -> {merge['conflicts']}"))
    if merge['n_conflict']:
        raise SystemExit("Recheck LECH so voi ban ghi goc -> khong ghep duoc.")
    if merge['n_merged'] != 200:
        print(f"  [!] CHUA DU recheck ({merge['n_merged']}/200): hai chi so bo sung se thieu.")
    if integ['missing']:
        raise SystemExit(f"THIEU {len(integ['missing'])} ban ghi -> khong phan tich.")
    if integ['n_protocol_fingerprint'] != 1:
        raise SystemExit("Dau tay giao thuc KHONG dong nhat -> cac ban ghi khong tron duoc.")
    if len(integ['git']) > 1:
        if integ['src_identical_across_git'] is True:
            print(f"  [git] {len(integ['git'])} hash ({integ['records_by_git']}) nhung "
                  f"`git diff -- src` RONG -> MA NGUON GIONG HET, tron duoc.")
        else:
            raise SystemExit(f"TU CHOI: {len(integ['git'])} git hash va `src/` CO khac nhau: "
                             f"{integ['src_diff_files']} -> khong tron duoc.")
    if any(integ['src_dirty']):
        raise SystemExit("Co ban ghi sinh khi `src/` CHUA COMMIT -> khong tai lap duoc.")

    res = {'integrity': integ, 'lexicographic_order':
           ['dich_vu', 'kha_thi_vat_ly', 'policy_tu_hoc', 'kinh_te']}

    print('\n' + '=' * 86)
    print(f'BUOC 1 — MUC DICH VU (nguong {UNMET_TOL_KWH} kWh/ngay)')
    print('=' * 86)
    print(f"{'ngan sach':>10} {'nhanh':>12} {'unmet trung vi':>15} {'CI95 TRUNG VI':>22} "
          f"{'max':>8} {'dat nguong':>11} {'gio thieu':>10} {'Pdinh tv':>8} {'Pdinh max':>8}")
    svc = {}
    for x in BUDGETS:
        for b in BR:
            u = cell(rec, b, x, 'unmet_kWh')
            h = cell(rec, b, x, 'unmet_hours')
            ci = bootstrap_ci_median(u)
            ok = sum(1 for v in u if v <= UNMET_TOL_KWH)
            pk = cell(rec, b, x, 'unmet_peak_kW') if \
                'unmet_peak_kW' in rec[(b, x, 0)]['agg'] else None
            svc[(b, x)] = {'median': st.median(u), 'ci95_median': list(ci),
                           'mean': st.mean(u), 'max': max(u),
                           'n_ok': ok, 'reliability': ok / N_SEED,
                           'unmet_hours_mean': st.mean(h), 'values': u,
                           'unmet_peak_kW_median': st.median(pk) if pk else None,
                           'unmet_peak_kW_max': max(pk) if pk else None,
                           'unmet_peak_kW_values': pk}
            pkm = f"{st.median(pk):>8.2f}" if pk else f"{'—':>8}"
            pkx = f"{max(pk):>8.2f}" if pk else f"{'—':>8}"
            print(f"{x:>10,} {b:>12} {st.median(u):>15.3f} "
                  f"[{ci[0]:>+8.3f},{ci[1]:>+8.3f}] {max(u):>8.3f} "
                  f"{ok:>7d}/{N_SEED} {st.mean(h):>10.2f} {pkm} {pkx}")
        print()
    res['buoc1_dich_vu'] = {f'{b}|{x}': v for (b, x), v in svc.items()}

    ineligible = [(b, x) for (b, x), v in svc.items() if v['median'] > UNMET_TOL_KWH]
    inelig_seed = {f'{b}|{x}': [s for s, v in zip(SEEDS, svc[(b, x)]['values'])
                                if v > UNMET_TOL_KWH]
                   for b in BR for x in BUDGETS
                   if any(v > UNMET_TOL_KWH for v in svc[(b, x)]['values'])}
    res['khong_du_dieu_kien_xep_hang_kinh_te'] = {
        'theo_o_(trung_vi_vuot_nguong)': [f'{b}|{x}' for b, x in ineligible],
        'theo_seed': inelig_seed}
    print(f"O co TRUNG VI vuot nguong (khong du dieu kien xep hang kinh te): "
          f"{[f'{b}@{x:,}' for b, x in ineligible] or 'khong co'}")
    print(f"Tong so (nhanh, ngan sach) co IT NHAT mot seed vuot nguong: {len(inelig_seed)}/20")

    print("\nCONTRAST GHEP CAP CHO DICH VU (pcrl - reward_only, tuc hieu ung CHIEU khi giu "
          "phat mem)")
    print("  [MO TA — ngoai ho kiem da khoa; p THO, khong Holm]")
    svc_con = {}
    for x in BUDGETS:
        d = [rec[('pcrl', x, s)]['agg']['unmet_kWh']['mean']
             - rec[('reward_only', x, s)]['agg']['unmet_kWh']['mean'] for s in SEEDS]
        ci = bootstrap_ci(d)
        svc_con[x] = {'diff': d, 'mean': st.mean(d), 'median': st.median(d), 'ci95': list(ci),
                      'n_worse': sum(1 for v in d if v > 0),
                      'p_raw_worse': sign_flip_p(d, 'greater')}
        print(f"  {x:>7,}: chenh unmet {st.mean(d):+7.3f} kWh/ngay  "
              f"CI95 [{ci[0]:+.3f}, {ci[1]:+.3f}]  chieu te hon {sum(1 for v in d if v>0)}/{N_SEED}"
              f"  p tho (te hon) {sign_flip_p(d, 'greater'):.4f}")
    res['buoc1_contrast_dich_vu'] = {str(k): v for k, v in svc_con.items()}

    print('\n' + '=' * 86)
    print('BUOC 2 — TINH KHA THI VAT LY (SoC ngoai mien, ty le hanh dong can chieu)')
    print('=' * 86)
    print(f"{'ngan sach':>10} {'nhanh':>12} {'oob do sau':>11} {'oob tich phan':>14} "
          f"{'oob (dem)':>10} {'can chieu':>10} {'tes_viol tv':>10}")
    feas = {}
    for x in BUDGETS:
        for b in BR:
            d = {k: st.mean(cell(rec, b, x, k)) for k in
                 ('soc_oob_max_depth', 'soc_oob_integral', 'soc_out_of_bounds', 'proj_frac')}
            d['soc_oob_max_depth_max'] = max(cell(rec, b, x, 'soc_oob_max_depth'))
            has_tes = 'tes_violations' in rec[(b, x, 0)]['agg']
            tv = cell(rec, b, x, 'tes_violations') if has_tes else None
            d['tes_violations_median'] = st.median(tv) if tv else None
            d['tes_violations_max'] = max(tv) if tv else None
            d['tes_violations_values'] = tv
            feas[(b, x)] = d
            tvs = f"{st.median(tv):>10.2f}" if tv else f"{'—':>10}"
            print(f"{x:>10,} {b:>12} {d['soc_oob_max_depth']:>11.4f} "
                  f"{d['soc_oob_integral']:>14.4f} {d['soc_out_of_bounds']:>10.1f} "
                  f"{d['proj_frac']:>9.1%} {tvs}")
        print()
    if all('tes_violations' in rec[(b, x, 0)]['agg'] for b in BR for x in BUDGETS):
        print("\nCONTRAST GHEP CAP CHO TRAN TRUYEN NHIET (pcrl - reward_only)")
        print("  [MO TA — ngoai ho kiem da khoa; p THO, khong Holm]")
        tes_con = {}
        for x in BUDGETS:
            d = [rec[('pcrl', x, s)]['agg']['tes_violations']['mean']
                 - rec[('reward_only', x, s)]['agg']['tes_violations']['mean'] for s in SEEDS]
            ci = bootstrap_ci(d)
            tes_con[x] = {'diff': d, 'mean': st.mean(d), 'median': st.median(d),
                          'ci95': list(ci), 'n_better': sum(1 for v in d if v < 0),
                          'p_raw_better': sign_flip_p(d, 'less')}
            print(f"  {x:>7,}: chenh {st.mean(d):+9.2f} vi pham/ngay  "
                  f"CI95 [{ci[0]:+9.2f}, {ci[1]:+9.2f}]  chieu tot hon "
                  f"{sum(1 for v in d if v<0)}/{N_SEED}  p tho {sign_flip_p(d, 'less'):.4f}")
        res['buoc2_contrast_tes'] = {str(k): v for k, v in tes_con.items()}
    res['buoc2_kha_thi'] = {f'{b}|{x}': v for (b, x), v in feas.items()}

    print('=' * 86)
    print('BUOC 3 — POLICY CO TU HOC RANG BUOC KHONG')
    print('  (muc can thiep co GIAM khi tang buoc tuong tac khong? chi hai nhanh CO chieu)')
    print('=' * 86)
    print(f"{'ngan sach':>10} " + ''.join(f"{b:>36}" for b in ('pcrl', 'surrogate')))
    print(f"{'':>10} " + ''.join(f"{'a_raw':>9}{'a_eff':>9}{'|chenh|':>9}{'can chieu':>9}"
                                 for _ in ('pcrl', 'surrogate')))
    beh = {}
    for x in BUDGETS:
        line = f"{x:>10,} "
        for b in ('pcrl', 'surrogate'):
            d = {k: st.mean(cell(rec, b, x, k)) for k in PROJECTION_DIAGNOSTICS}
            beh[(b, x)] = d
            line += (f"{d['a_raw_std']:>9.3f}{d['a_eff_std']:>9.3f}"
                     f"{d['proj_mean_abs']:>9.4f}{d['proj_frac']:>8.1%} ")
        print(line)
    print("\nXU HUONG theo ngan sach, GHEP CAP theo seed (12.500 -> 200.000):")
    trend = {}
    for b in ('pcrl', 'surrogate'):
        for k in ('proj_frac', 'proj_mean_abs'):
            d = [rec[(b, BUDGETS[-1], s)]['agg'][k]['mean'] - rec[(b, BUDGETS[0], s)]['agg'][k]['mean']
                 for s in SEEDS]
            ci = bootstrap_ci(d)
            trend[f'{b}|{k}'] = {'diff': d, 'mean': st.mean(d), 'ci95': list(ci),
                                 'n_decrease': sum(1 for v in d if v < 0),
                                 'p_decrease_raw': sign_flip_p(d, 'less')}
            print(f"  {b:>10} {k:>14}: chenh {st.mean(d):+.4f}  "
                  f"CI95 [{ci[0]:+.4f}, {ci[1]:+.4f}]  giam {sum(1 for v in d if v<0)}/{N_SEED}  "
                  f"p tho (giam) {sign_flip_p(d, 'less'):.4f}")
    print("  [MO TA — khong thuoc ho kiem da khoa. Muc can thiep GIAM khi tang ngan sach thi")
    print("   policy dang HOC mien kha thi; KHONG giam thi chieu chi dang lam LAN CAN.]")
    res['buoc3_policy_tu_hoc'] = {'theo_ngan_sach': {f'{b}|{x}': v for (b, x), v in beh.items()},
                                  'xu_huong': trend}

    print('\n' + '=' * 86)
    print('BUOC 4 — KINH TE (chi phi va AULC). Dat SAU dich vu theo quy tac lexicographic.')
    print('=' * 86)
    AU = {s: {b: aulc(BUDGETS, [rec[(b, x, s)]['saving_pct'] for x in BUDGETS]) for b in BR}
          for s in SEEDS}
    print(f"{'ngan sach':>10} " + ''.join(f"{b:>16}" for b in BR))
    curve = {}
    for x in BUDGETS:
        row = {}
        line = f"{x:>10,} "
        for b in BR:
            v = [rec[(b, x, s)]['saving_pct'] for s in SEEDS]
            row[b] = {'mean': st.mean(v), 'sd': st.stdev(v), 'values': v,
                      'eligible': svc[(b, x)]['median'] <= UNMET_TOL_KWH}
            mark = ' ' if row[b]['eligible'] else '!'
            line += f"{st.mean(v):>+9.2f}+-{st.stdev(v):<5.2f}{mark}"
        curve[x] = row
        print(line)
    print("  ('!' = trung vi dich vu vuot nguong -> KHONG du dieu kien xep hang kinh te)")
    print('-' * 86)
    aulc_sum = {b: {'mean': st.mean([AU[s][b] for s in SEEDS]),
                    'sd': st.stdev([AU[s][b] for s in SEEDS]),
                    'values': [AU[s][b] for s in SEEDS]} for b in BR}
    print(f"{'AULC':>10} " + ''.join(
        f"{aulc_sum[b]['mean']:>+9.3f}+-{aulc_sum[b]['sd']:<6.3f}" for b in BR))
    print(f"\nMoc: DUNG YEN {REF_IDLE_PCT:+.2f} % | RuleBased {REF_RULEBASED_PCT:+.2f} %")
    under = [b for b in BR if aulc_sum[b]['mean'] < REF_IDLE_PCT]
    print(f"Nhanh co AULC DUOI chinh sach dung yen: {under}")
    print(f"KHONG nhanh nao tien gan RuleBased: cach {REF_RULEBASED_PCT - max(a['mean'] for a in aulc_sum.values()):.2f} "
          f"diem phan tram o nhanh tot nhat.")

    print(f"\nDOI LAP (n = {N_SEED}; doi dau chinh xac {2**N_SEED} phep mot phia; "
          f"CI95 bootstrap percentile {N_BOOTSTRAP} lan seed {BOOTSTRAP_SEED}; "
          f"Holm tren {PRIMARY_FAMILY})")
    con = {}
    for name, (t, r) in CONTRASTS.items():
        c = [AU[s][t] - AU[s][r] for s in SEEDS]
        con[name] = {'target': t, 'reference': r, 'values': c, 'mean': st.mean(c),
                     'median': st.median(c), 'dz': cohen_dz(c),
                     'n_negative': sum(1 for x in c if x < 0),
                     'p_raw': sign_flip_p(c, 'less'), 'ci95': list(bootstrap_ci(c))}
    adj, rej = holm([con[k]['p_raw'] for k in PRIMARY_FAMILY])
    for i, k in enumerate(PRIMARY_FAMILY):
        con[k]['p_holm'] = adj[i]
        con[k]['reject_H0'] = bool(rej[i])
    for name, d in con.items():
        print(f"\n  {name} = AULC[{d['target']}] - AULC[{d['reference']}]")
        print(f"    tb {d['mean']:+.4f} | trung vi {d['median']:+.4f} | dz {d['dz']:+.3f} | "
              f"am {d['n_negative']}/{N_SEED}")
        print(f"    CI95 [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}] | p tho {d['p_raw']:.4f}", end='')
        if name in PRIMARY_FAMILY:
            print(f" | Holm {d['p_holm']:.4f} -> "
                  f"{'BAC BO H0' if d['reject_H0'] else 'KHONG bac bo H0'}")
        else:
            print("\n    [KET QUA PHU THAM DO — ngoai ho kiem da khoa; bao CI va p THO, "
                  "khong phai ket luan xac nhan chinh thuc]")
        print(f"    10 gia tri seed: " + ' '.join(f"{x:+.3f}" for x in d['values']))

    anchor = []
    for s in SEEDS:
        lvl = rec[(REFERENCE_BRANCH, BUDGETS[-1], s)]['saving_pct'] * ANCHOR_FRACTION
        n = samples_to_reach(BUDGETS,
                             [rec[(TARGET_BRANCH, x, s)]['saving_pct'] for x in BUDGETS], lvl)
        anchor.append({'seed': s, 'level_pct': lvl, 'n_samples': n})
    reached = [a for a in anchor if a['n_samples'] is not None]
    print(f"\n  Dai luong PHU (so mau dat moc diem cuoi cua {REFERENCE_BRANCH}): "
          f"dat {len(reached)}/{N_SEED} seed"
          + (f", trung vi {st.median([a['n_samples'] for a in reached]):,.0f} mau" if reached else ""))

    res['buoc4_kinh_te'] = {'curve': {str(k): v for k, v in curve.items()}, 'aulc': aulc_sum,
                            'aulc_per_seed': {str(s): AU[s] for s in SEEDS},
                            'contrasts': con, 'anchor': anchor,
                            'reference_marks': {'idle_pct': REF_IDLE_PCT,
                                                'rulebased_pct': REF_RULEBASED_PCT}}

    res['rechecked_metrics'] = RECHECKED_METRICS
    res['merge'] = merge

    res['wording_rule'] = (
        "Quy tac quyet dinh cua Exp3 la LEXICOGRAPHIC: muc dich vu -> tinh kha thi vat ly -> "
        "muc policy tu hoc rang buoc -> kinh te. AULC van bao cao theo giao thuc da khoa nhung "
        "KHONG duoc dat cao hon dich vu khach san. "
        "'KHONG bac bo H0' khong co nghia hai co che tuong duong hay khong anh huong; chi ket "
        "luan CHUA CO BANG CHUNG ve loi the AULC trong 10 seed. `vs_pure_rl` nam ngoai ho kiem "
        "da khoa nen la KET QUA PHU THAM DO.")
    res['if_refuted'] = IF_REFUTED
    path = os.path.join(OUT, 'exp3_final.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=2, ensure_ascii=False, default=float)
    print(f"\nDa luu -> {path}")


if __name__ == '__main__':
    main()
