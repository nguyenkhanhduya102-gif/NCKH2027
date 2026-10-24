"""Chon O1 o cong 4 tu sang loc co nhieu — VIET TRUOC KHI CO DU LIEU. Khong p-value."""
import json
import os

import numpy as np

from src.experiments.v3_o1_sensor import OUT, PROTOCOL, offline_gate, protocol_fp, rec_path

SEL = os.path.join(OUT, 'selection_O1.json')


def load(cell, s):
    p = rec_path(cell, s)
    if not os.path.exists(p):
        raise SystemExit(f'TU CHOI: thieu {p}')
    r = json.load(open(p, encoding='utf-8'))
    if r['protocol_fp'] != protocol_fp() or r['src_dirty']:
        raise SystemExit(f'TU CHOI: dau tay/src_dirty o {p}')
    if [d['day'] for d in r['per_day']] != PROTOCOL['days']:
        raise SystemExit(f'TU CHOI: ngay khac giao thuc o {p}')
    return r


def choose(vals, cands):
    rule = PROTOCOL['rule']
    o0 = vals['O0']
    table = {}
    for c in cands:
        du = vals[c]['unmet_kWh'] - o0['unmet_kWh']
        dv = vals[c]['v_raw'] - o0['v_raw']
        dp = vals[c]['proj_frac'] - o0['proj_frac']
        dc = vals[c]['total_cost_adj'] - o0['total_cost_adj']
        ok1, ok2 = bool(du.mean() <= rule['svc_mean_delta_u_max']), bool((dv < 0).sum() >= rule['min_seeds_vraw_down'])
        table[c] = {'delta_u': du.tolist(), 'delta_u_mean': float(du.mean()), 'delta_v_raw': dv.tolist(),
                    'delta_v_raw_median': float(np.median(dv)), 'delta_proj_frac': dp.tolist(),
                    'delta_cost_mean': float(dc.mean()), 'dk1_dich_vu': ok1, 'dk2_huong': ok2, 'dat': ok1 and ok2}
    ok = [c for c in rule['simplicity'] if c in table and table[c]['dat']]
    if not ok:
        return None, table
    best = min(table[c]['delta_v_raw_median'] for c in ok)
    tie = rule['tie_frac_of_O0_vraw'] * float(o0['v_raw'].mean())
    tied = [c for c in ok if table[c]['delta_v_raw_median'] - best < tie]
    if len(tied) == 1:
        return tied[0], table
    simplest = tied[0]
    return simplest, table


def main():
    cands, gate_hash = offline_gate()
    S = PROTOCOL['seeds']
    vals = {c: {m: np.array([np.mean([d[m] for d in load(c, s)['per_day']]) for s in S])
                for m in ('unmet_kWh', 'v_raw', 'proj_frac', 'total_cost_adj')} for c in ['O0'] + cands}
    chosen, table = choose(vals, cands)
    out = {'protocol_fp': protocol_fp(), 'offline_gate_hash': gate_hash, 'O1': chosen, 'per_candidate': table,
           'muc_O0': {m: float(v.mean()) for m, v in vals['O0'].items()},
           'B1_kappa': 'CHUA_SANG_LOC (H3b sau)', 'b1_threshold': 'empirical_p95 (cong 1: NIS RuleBased-A 0,893)'}
    tmp = SEL + '.tmp'
    json.dump(out, open(tmp, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    os.replace(tmp, SEL)
    for c, t in table.items():
        print(f"  {c}: Delta u tb {t['delta_u_mean']:+.3f}, Delta v_raw trung vi {t['delta_v_raw_median']:+.3f} "
              f"({sum(x < 0 for x in t['delta_v_raw'])}/5 giam), chi phi {t['delta_cost_mean']:+.0f} -> dat {t['dat']}")
    print('  => O1 chon:', chosen)


if __name__ == '__main__':
    main()
