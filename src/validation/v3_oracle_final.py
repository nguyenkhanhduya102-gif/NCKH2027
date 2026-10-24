"""Phan tich buoc 1 v3 — O2B0 vs projection_only v2. VIET TRUOC KHI CO DU LIEU O2B0."""
import json
import os
import subprocess

import numpy as np

from src.experiments.v3_oracle import OUT, PROTOCOL, ROOT, protocol_fp, rec_path
from src.validation import exp2_v2_protocol as P2

KINDS = ('O2B0', 'ref_projection_only_v2')


def holm(ps):
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i]))
        adj[i] = run
    return adj.tolist()


def collect():
    recs = {k: {} for k in KINDS}
    for k in KINDS:
        for s in PROTOCOL['seeds']:
            p = rec_path(k, s)
            if not os.path.exists(p):
                raise SystemExit(f'TU CHOI: thieu {p}')
            r = json.load(open(p, encoding='utf-8'))
            if r['protocol_fp'] != protocol_fp():
                raise SystemExit(f'TU CHOI: dau tay giao thuc khac o {p}')
            if r['src_dirty']:
                raise SystemExit(f'TU CHOI: src_dirty o {p}')
            if k == 'ref_projection_only_v2' and not r.get('trung_tung_bit_chi_phi_v2'):
                raise SystemExit(f'TU CHOI: doi chung khong trung tung bit o {p}')
            if [d['day'] for d in r['per_day']] != PROTOCOL['days']:
                raise SystemExit(f'TU CHOI: ngay danh gia khac giao thuc o {p}')
            recs[k][s] = r
    hashes = sorted({r['git_hash'] for r in recs['O2B0'].values()})
    if len(hashes) > 1:
        diff = subprocess.run(['git', 'diff', hashes[0], hashes[-1], '--', 'src'], cwd=ROOT,
                              capture_output=True, text=True).stdout
        if diff.strip():
            raise SystemExit(f'TU CHOI: O2B0 nhieu git hash {hashes} va src khac nhau')
    return recs, hashes


def mean_day(r, k):
    return float(np.mean([d[k] for d in r['per_day']]))


def main():
    recs, hashes = collect()
    S = PROTOCOL['seeds']
    val = {k: {m: np.array([mean_day(recs[k][s], m) for s in S]) for m in
               ('unmet_kWh', 'v_raw', 'v_raw_steps', 'proj_frac', 'p_phys_excess_kWh_raw', 'total_cost_adj')}
           for k in KINDS}
    fam = {}
    for name, m in (('delta_u', 'unmet_kWh'), ('delta_v_raw', 'v_raw')):
        fam[name] = P2.paired_test(val['O2B0'][m] - val['ref_projection_only_v2'][m], 'two-sided')
    adj = holm([fam['delta_u']['p_raw'], fam['delta_v_raw']['p_raw']])
    fam['delta_u']['p_holm'], fam['delta_v_raw']['p_holm'] = adj
    noninf = bool(fam['delta_u']['ci95'][1] <= PROTOCOL['noninferiority_u_kwh'])
    desc = {}
    for m in ('v_raw_steps', 'proj_frac', 'p_phys_excess_kWh_raw', 'total_cost_adj'):
        desc[m] = P2.paired_test(val['O2B0'][m] - val['ref_projection_only_v2'][m], 'two-sided')
        desc[m].pop('p_raw')
    levels = {k: {m: float(np.mean(v)) for m, v in val[k].items()} for k in KINDS}
    st1 = bool(fam['delta_v_raw']['p_holm'] < 0.05 and fam['delta_v_raw']['mean'] < 0 and noninf)
    st2 = bool(fam['delta_u']['p_holm'] < 0.05 and fam['delta_u']['mean'] < 0)
    v_ok_svc_bad = bool(fam['delta_v_raw']['p_holm'] < 0.05 and fam['delta_v_raw']['mean'] < 0 and not noninf)
    if st1:
        concl = 'thong tin kha thi hoan hao giup policy chu dong' + (' va cai thien dich vu' if st2 else '') \
                + ' -> sang buoc 2 (O1 oracle)'
    elif v_ok_svc_bad:
        concl = 'chu dong hon nhung dich vu co the kem (khong dat khong kem) -> cho nhom quyet'
    else:
        concl = 'chua co bang chung loi ich cua thong tin kha thi o can tren -> DUNG H3a'
    out = {'protocol_fp': protocol_fp(), 'git_hashes_O2B0': hashes, 'family': fam, 'noninferiority_u': noninf,
           'descriptive': desc, 'levels_mean': levels, 'statement_1': st1, 'statement_2': st2, 'conclusion': concl}
    p = os.path.join(OUT, 'v3_oracle_final.json')
    json.dump(out, open(p, 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=float)
    for n, f in fam.items():
        print(f"  {n}: tb {f['mean']:+.3f} CI95 [{f['ci95'][0]:+.3f}; {f['ci95'][1]:+.3f}] p_holm {f['p_holm']:.4f}")
    print('  khong kem dich vu:', noninf)
    print('  =>', concl)


if __name__ == '__main__':
    main()
