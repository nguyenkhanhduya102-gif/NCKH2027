"""PHAN TICH CHINH THUC EXP4 — chay SAU khi du 800 ban ghi. Giao thuc: `exp4_protocol.py`."""
import glob
import json
import os
import statistics as st

from src.evaluate import RESULTS_DIR
from src.validation.exp4_protocol import (sign_flip_p, bootstrap_ci, cohen_dz, holm,
                                          CELLS, N_SEED, NOMINAL_SOURCE, NOMINAL_KEY,
                                          PRIMARY_FAMILY, PRIMARY_OUTCOME, UNMET_TOL_KWH,
                                          ALPHA, N_BOOTSTRAP, BOOTSTRAP_SEED, ALTERNATIVE,
                                          T_NUC_SWEEP, NUCLEATION_CRITERION)

OUT = os.path.join(RESULTS_DIR, 'exp4_robustness')
RECORD_DIR = os.path.join(OUT, 'records')
SEEDS = list(range(N_SEED))
CODE2NAME = dict(CELLS)
NAMES = [CODE2NAME[c] for c in ('00', '10', '01', '11')]

OOD_MAIN = ['h_eff_x0.5', 'h_eff_x2', 'load_110']
OOD_EXTRA = ['overload_130']
T_NUC_CONDS = [f'T_nuc_{t:+.1f}'.replace('.', 'p') for t in T_NUC_SWEEP]


def load():
    rec, nom = {}, {}
    for f in glob.glob(os.path.join(RECORD_DIR, '*.json')):
        r = json.load(open(f, encoding='utf-8'))
        if r.get('complete'):
            rec[(r['condition'], r['cell'], r['seed'])] = r
    for f in glob.glob(os.path.join(NOMINAL_SOURCE, '*.json')):
        r = json.load(open(f, encoding='utf-8'))
        if r.get('complete'):
            nom[(r['cell'], r['seed'])] = r['agg']
    return rec, nom


def integrity(rec, nom):
    conds = sorted({c for (c, _b, _s) in rec})
    need = [(c, b, s) for c in conds for b in NAMES for s in SEEDS]
    missing = [k for k in need if k not in rec]
    fps = {json.dumps(rec[k]['fingerprint']['protocol'], sort_keys=True) for k in rec}
    gits = sorted({rec[k]['fingerprint']['git'] for k in rec})
    dirty = sorted({rec[k]['fingerprint']['src_dirty'] for k in rec})

    src_same, src_diff = None, []
    if len(gits) > 1:
        import subprocess
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        src_same = True
        for g in gits[1:]:
            try:
                o = subprocess.check_output(['git', 'diff', '--name-only', gits[0], g, '--', 'src'],
                                            cwd=root, stderr=subprocess.DEVNULL).decode().split()
            except Exception:
                src_same = None
                break
            if o:
                src_same = False
                src_diff += o
    nom_ok = all((b, s) in nom for b in NAMES for s in SEEDS)
    return {'n_record': len(rec), 'n_need': len(need), 'missing': missing,
            'conditions': conds, 'n_protocol_fingerprint': len(fps), 'git': gits,
            'src_identical_across_git': src_same, 'src_diff_files': sorted(set(src_diff)),
            'src_dirty': dirty, 'nominal_complete': nom_ok, 'n_nominal': len(nom)}


def u(rec, C, cell, s):
    return rec[(C, cell, s)]['agg'][PRIMARY_OUTCOME]['mean']


def u_nom(nom, cell, s):
    d = nom[(cell, s)]
    for k in NOMINAL_KEY[1:]:
        d = d[k]
    return d


def R_soft(rec, nom, C):
    """R_soft,c = E_soft,c(kich ban) - E_soft,c(nominal)."""
    c00, c10, c01, c11 = NAMES
    Eo = [((u(rec, C, c10, s) - u(rec, C, c00, s))
           + (u(rec, C, c11, s) - u(rec, C, c01, s))) / 2 for s in SEEDS]
    En = [((u_nom(nom, c10, s) - u_nom(nom, c00, s))
           + (u_nom(nom, c11, s) - u_nom(nom, c01, s))) / 2 for s in SEEDS]
    return [a - b for a, b in zip(Eo, En)], Eo, En


def nucl(rec, C, cell, key):
    """Bo dem ket tinh — doc tu per_day. Cac ban ghi cu khong co chung trong `agg` vi thieu."""
    return [st.mean([d[key] for d in rec[(C, cell, s)]['per_day']]) for s in SEEDS]


def main():
    rec, nom = load()
    integ = integrity(rec, nom)
    print('=' * 88)
    print('EXP4 — PHAN TICH CHINH THUC')
    print('QUY TAC LEXICOGRAPHIC: dich vu -> kha thi vat ly -> policy tu hoc -> kinh te')
    print('=' * 88)
    print(f"Ban ghi {integ['n_record']}/{integ['n_need']} | dieu kien {len(integ['conditions'])} "
          f"| dau tay giao thuc DUY NHAT {integ['n_protocol_fingerprint'] == 1} "
          f"| src_dirty {integ['src_dirty']}")
    print(f"Nguon nominal: {integ['n_nominal']} ban ghi, du = {integ['nominal_complete']}")
    if integ['missing']:
        raise SystemExit(f"THIEU {len(integ['missing'])} ban ghi -> khong phan tich.")
    if integ['n_protocol_fingerprint'] != 1:
        raise SystemExit("Dau tay giao thuc KHONG dong nhat -> khong tron duoc.")
    if any(integ['src_dirty']):
        raise SystemExit("Co ban ghi sinh khi `src/` CHUA COMMIT -> khong tai lap duoc.")
    if not integ['nominal_complete']:
        raise SystemExit("Nguon nominal thieu -> khong tinh duoc R_soft.")
    if len(integ['git']) > 1:
        if integ['src_identical_across_git'] is True:
            print(f"  [git] {len(integ['git'])} hash nhung `git diff -- src` RONG -> MA NGUON "
                  f"GIONG HET, tron duoc.")
        else:
            raise SystemExit(f"TU CHOI: {len(integ['git'])} git hash va `src/` CO khac: "
                             f"{integ['src_diff_files']}")

    res = {'integrity': integ,
           'lexicographic_order': ['dich_vu', 'kha_thi_vat_ly', 'policy_tu_hoc', 'kinh_te']}
    OOD = [c for c in OOD_MAIN + OOD_EXTRA if c in integ['conditions']]
    TN = [c for c in T_NUC_CONDS if c in integ['conditions']]

    print('\n' + '=' * 88)
    print(f'BUOC 1 — MUC DICH VU (nguong {UNMET_TOL_KWH} kWh/ngay)')
    print('=' * 88)
    print(f"{'kich ban':>14} " + ''.join(f"{n[:12]:>15}" for n in NAMES))
    svc = {}
    for C in OOD:
        line = f"{C:>14} "
        for b in NAMES:
            v = [u(rec, C, b, s) for s in SEEDS]
            pk = [max(d['unmet_peak_kW'] for d in rec[(C, b, s)]['per_day']) for s in SEEDS]
            svc[(C, b)] = {'mean': st.mean(v), 'median': st.median(v), 'max': max(v),
                           'n_ok': sum(1 for x in v if x <= UNMET_TOL_KWH),
                           'peak_max': max(pk), 'peak_median': st.median(pk), 'values': v}
            line += f"{st.mean(v):>9.2f}({svc[(C, b)]['n_ok']:>2d})"
        print(line)
    print("  (ngoac = so seed DAT nguong tren 20)")
    print(f"\n{'kich ban':>14} {'dinh thieu MAX (kW)':>22} {'dinh thieu trung vi':>21}")
    for C in OOD:
        pk = [svc[(C, b)]['peak_max'] for b in NAMES]
        pm = [svc[(C, b)]['peak_median'] for b in NAMES]
        print(f"{C:>14} {max(pk):>22.1f} {st.median(pm):>21.1f}")
    res['buoc1_dich_vu'] = {f'{C}|{b}': v for (C, b), v in svc.items()}

    print("\nCONTRAST GHEP CAP CHO DICH VU (11 - 10, tuc hieu ung CHIEU khi giu phat mem)")
    print("  [MO TA — ngoai ho kiem da khoa; p THO, khong Holm]")
    c10, c11 = NAMES[1], NAMES[3]
    svc_con = {}
    for C in OOD:
        d = [u(rec, C, c11, s) - u(rec, C, c10, s) for s in SEEDS]
        ci = bootstrap_ci(d)
        svc_con[C] = {'mean': st.mean(d), 'ci95': list(ci),
                      'n_worse': sum(1 for x in d if x > 0),
                      'p_raw_worse': sign_flip_p(d, 'greater'), 'values': d}
        print(f"  {C:>14}: {st.mean(d):+9.3f} kWh/ngay  CI95 [{ci[0]:+9.3f}, {ci[1]:+9.3f}]  "
              f"chieu te hon {svc_con[C]['n_worse']:>2d}/20  p tho {svc_con[C]['p_raw_worse']:.4f}")
    res['buoc1_contrast_chieu'] = svc_con

    print('\n' + '=' * 88)
    print('BUOC 2 — TINH KHA THI VAT LY')
    print('=' * 88)
    print(f"{'kich ban':>14} {'chi so':>18} " + ''.join(f"{n[:12]:>13}" for n in NAMES))
    feas = {}
    for C in OOD:
        for k in ('soc_oob_integral', 'soc_oob_max_depth'):
            line = f"{C:>14} {k:>18} "
            for b in NAMES:
                v = [rec[(C, b, s)]['agg'][k]['mean'] for s in SEEDS]
                feas[(C, b, k)] = st.mean(v)
                line += f"{st.mean(v):>13.4f}"
            print(line)
    res['buoc2_kha_thi'] = {f'{C}|{b}|{k}': v for (C, b, k), v in feas.items()}

    print('\n' + '=' * 88)
    print('BUOC 3 — POLICY CO TU HOC RANG BUOC KHONG')
    print('=' * 88)
    PROJ = [NAMES[2], NAMES[3]]
    print("  Cau hoi nay thuoc truc NGAN SACH TUONG TAC -> da tra loi o Exp3, khong phai o day.")
    print("  Exp3 buoc 3: ty le can thiep KHONG giam (CI chua 0); DO LON can thiep TANG")
    print("    pcrl  +0,215  CI95 [+0,088; +0,386]  giam 0/10 seed")
    print("    surr  +0,161  CI95 [+0,042; +0,320]  giam 2/10 seed")
    print("  Ket luan: KHONG co bang chung policy tu giam phu thuoc vao chieu.")
    print("  Luu y: ban ghi Exp4 khong chua chi so chan doan chieu (METRICS khong liet ke).")
    res['buoc3_policy'] = {'tra_loi_o': 'Exp3 buoc 3 (truc ngan sach tuong tac)',
                           'exp4_khong_co_chi_so': True}

    print('\n' + '=' * 88)
    print(f'BUOC 4 — KET CUC CHINH R_soft  (R_soft < 0 = phat mem CAI THIEN do ben OOD)')
    print(f'  kiem doi dau chinh xac {2**N_SEED:,} phep, mot phia "{ALTERNATIVE}"; '
          f'CI95 bootstrap percentile {N_BOOTSTRAP} lan seed {BOOTSTRAP_SEED};')
    print(f'  Holm tren DUNG {PRIMARY_FAMILY}')
    print('=' * 88)
    con, pv = {}, {}
    for C in OOD:
        R, Eo, En = R_soft(rec, nom, C)
        con[C] = {'values': R, 'mean': st.mean(R), 'median': st.median(R), 'dz': cohen_dz(R),
                  'ci95': list(bootstrap_ci(R)), 'n_negative': sum(1 for x in R if x < 0),
                  'E_soft_ood': st.mean(Eo), 'E_soft_nominal': st.mean(En)}
        pv[C] = sign_flip_p(R, ALTERNATIVE)
        con[C]['p_raw'] = pv[C]
    fam = [c for c in PRIMARY_FAMILY if c in con]
    adj, rej = holm([pv[c] for c in fam], alpha=ALPHA)
    for i, c in enumerate(fam):
        con[c]['p_holm'] = adj[i]
        con[c]['reject_H0'] = bool(rej[i])
    print(f"{'kich ban':>14} {'R_soft':>9} {'trung vi':>9} {'CI95':>24} {'dz':>7} "
          f"{'am':>6} {'p tho':>8} {'Holm':>9}")
    for C in OOD:
        d = con[C]
        h = f"{d['p_holm']:.4f}" if C in fam else 'ngoai ho'
        print(f"{C:>14} {d['mean']:>+9.3f} {d['median']:>+9.3f} "
              f"[{d['ci95'][0]:>+9.3f},{d['ci95'][1]:>+9.3f}] {d['dz']:>+7.3f} "
              f"{d['n_negative']:>3d}/20 {d['p_raw']:>8.4f} {h:>9}")
    print(f"\nHolm: bac bo H0 = {dict(zip(fam, [con[c]['reject_H0'] for c in fam]))}")
    if not any(con[c]['reject_H0'] for c in fam):
        print("  -> KHONG kich ban nao bac bo H0. Dien dat dung: CHUA CO BANG CHUNG rang phat")
        print("     mem lam giam muc suy giam ngoai phan bo, trong dai nhieu loan da khai bao.")
    res['buoc4_R_soft'] = con

    print('\n' + '=' * 88)
    print('NHOM N — QUET T_nuc (MO TA, khong kiem gia thuyet, khong tinh p)')
    print('=' * 88)
    if TN:
        tn = {}
        for lab, key, fmt in (('TU KET TINH (lan/ngay)', 'n_nucleation_self', '{:>13.3f}'),
                              ('GIEO MAM tu nut ke', 'n_nucleation_neighbor', '{:>13.1f}'),
                              (f'{PRIMARY_OUTCOME} (kWh/ngay)', None, '{:>13.3f}')):
            print(f"\n{lab}")
            print(f"{'T_nuc':>7} " + ''.join(f"{n[:12]:>13}" for n in NAMES))
            for C, t in zip(TN, T_NUC_SWEEP):
                row = []
                for b in NAMES:
                    v = (nucl(rec, C, b, key) if key else [u(rec, C, b, s) for s in SEEDS])
                    row.append(st.mean(v))
                    tn[(C, b, key or PRIMARY_OUTCOME)] = st.mean(v)
                print(f"{t:>+7.1f} " + ''.join(fmt.format(x) for x in row))
        print("\nDON DIEU cua TU KET TINH theo T_nuc, va TIEU CHI DINH TRUOC (self = 0 o o CO chieu):")
        for b in NAMES:
            v = [tn[(C, b, 'n_nucleation_self')] for C in TN]
            mono = all(v[i] >= v[i + 1] for i in range(len(v) - 1))
            mx = max(max(d['n_nucleation_self'] for d in rec[(C, b, s)]['per_day'])
                     for C in TN for s in SEEDS)
            proj = b in PROJ
            tag = ('DAT' if mx == 0 else '** BAC **') if proj else '(khong chieu)'
            print(f"  {b:>18}: {'don dieu' if mono else 'KHONG don dieu'}  "
                  f"{v[0]:.3f} -> {v[-1]:.3f} (giam {v[0]/max(v[-1],1e-9):.1f} lan)  "
                  f"max 1 ngay {mx:.0f}  {tag}")
        print(f"\n  Tieu chi: {NUCLEATION_CRITERION}")
        res['nhom_N'] = {f'{C}|{b}|{k}': v for (C, b, k), v in tn.items()}

    res['wording_rule'] = (
        "Quy tac quyet dinh LEXICOGRAPHIC: dich vu -> kha thi vat ly -> policy tu hoc -> kinh "
        "te. 'KHONG bac bo H0' khong co nghia tuong duong hay khong anh huong; chi ket luan "
        "CHUA CO BANG CHUNG trong 20 seed. `overload_130` ngoai ho kiem -> ket qua PHU THAM DO. "
        "Nhom N la MO TA, khong tinh p.")
    path = os.path.join(OUT, 'exp4_final.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=2, ensure_ascii=False, default=float)
    print(f"\nDa luu -> {path}")


if __name__ == '__main__':
    main()
