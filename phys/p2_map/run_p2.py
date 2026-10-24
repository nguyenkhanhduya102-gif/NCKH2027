"""Dieu phoi P2. Moi lan chay chinh thuc phai hoi Duy truc tiep."""
import argparse
import json
import math
import os

from . import analyze as A
from . import config as C
from . import data as D


def _json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(obj, open(path, 'w', encoding='utf-8'), ensure_ascii=False, indent=1,
              default=lambda v: (None if isinstance(v, float) and math.isnan(v) else str(v)))


def _p1_gates_ok():
    """R1 chi la 'SoP that' khi cac cong tham chieu cua P1 da dat (G1-G4)."""
    g = json.load(open(os.path.join(C.P1_DEV_DIR, '..', 'gates.json'), encoding='utf-8'))
    if not g.get('all_pass'):
        raise SystemExit('TU CHOI: cong tham chieu P1 chua dat')
    return {k: g[k]['pass'] for k in ('G1', 'G2', 'G3', 'G4')}


def stage_analyze(split):
    gates = _p1_gates_ok()
    path = os.path.join(C.OUT_DIR, f'p2_{split}.json')
    if split == 'test':
        C.require_frozen_src()
        if os.path.exists(path):
            raise SystemExit('TU CHOI: p2_test.json da ton tai — tap kiem chi doc MOT lan')
    res = {'split': split, 'fingerprint': C.fingerprint(), 'p2_data_fingerprint': C.data_fingerprint(), **C.git_info(),
           'p1_gates': gates, 'h_f_chinh': C.H_F_MAIN,
           'note': ('DOC PHAT TRIEN — du bao ngoai nep tren R1 dev cua P1; chi kiem ma, KHONG ket luan' if split == 'dev'
                    else 'KET LUAN P2 tren tap kiem moi Ha Noi (chay mot lan)'),
           'theo_h_f': {}}
    for h in C.H_F_P2:
        dev, info_d = D.table('dev', h)
        if split == 'dev':
            r = A.evaluate_with_without_forced(dev, dev, oof=True)
            info_t = info_d
        else:
            test, info_t = D.table('test', h)
            r = A.evaluate_with_without_forced(dev, test)
        res['theo_h_f']['inf' if math.isinf(h) else '%g' % h] = {'dev': info_d, 'test': info_t, **r}
    m = res['theo_h_f']['%g' % C.H_F_MAIN]
    res['ket_luan_chinh'] = m['chinh_khong_cuong_buc']['ket_luan']
    res['lech_ket_luan_cuong_buc'] = m['lech_ket_luan']
    _json(path, res)
    for d in ('dis', 'chg'):
        k = res['ket_luan_chinh'][d]
        q = m['chinh_khong_cuong_buc'][d]
        print(f"  {d}: P2-A {k['P2A']} | P2-B {k['P2B']} | P2-C {k['P2C']} "
              f"(AUC SoC {q['Q2_3'].get('AUC_G0', float('nan')):.3f}; giam RMSE nho G1 "
              f"{q['Q2_2_vung_chan'].get('rmse_drop_G1', float('nan')):.2f})")
    print(f"  lech khi them cuong_buc: {res['lech_ket_luan_cuong_buc']} -> {os.path.relpath(path, C.ROOT)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=('gen_states', 'reference', 'analyze'))
    ap.add_argument('--split', choices=('dev', 'test'), default='dev')
    a = ap.parse_args()
    {'gen_states': D.gen_states, 'reference': D.run_reference, 'analyze': lambda: stage_analyze(a.split)}[a.stage]()


if __name__ == '__main__':
    main()
