"""Quy tac chon O1 o buoc 2 — VIET TRUOC KHI CO DU LIEU SANG LOC. Khong p-value."""
import json
import os

import numpy as np

from src.experiments.v3_o1_oracle import OUT, PROTOCOL, SELECTION, protocol_fp, rec_path


def load(cell, s):
    p = rec_path('screen', cell, s)
    if not os.path.exists(p):
        raise SystemExit(f'TU CHOI: thieu {p}')
    r = json.load(open(p, encoding='utf-8'))
    if r['protocol_fp'] != protocol_fp() or r['src_dirty']:
        raise SystemExit(f'TU CHOI: dau tay/src_dirty o {p}')
    if [d['day'] for d in r['per_day']] != PROTOCOL['screen_days']:
        raise SystemExit(f'TU CHOI: ngay khac giao thuc o {p}')
    return r


def mean_day(r, k):
    return float(np.mean([d[k] for d in r['per_day']]))


def select(vals):
    """Vals[cell][metric] = mang theo seed tuning (cung thu tu). Tra ve (chosen, bang)."""
    rule = PROTOCOL['select_rule']
    o0 = vals['O0']
    table = {}
    for c in ('O1a', 'O1b', 'O1c'):
        du = vals[c]['unmet_kWh'] - o0['unmet_kWh']
        dv = vals[c]['v_raw'] - o0['v_raw']
        dc = vals[c]['total_cost_adj'] - o0['total_cost_adj']
        ok1 = bool(du.mean() <= rule['svc_mean_delta_u_max'])
        ok2 = bool((dv < 0).sum() >= rule['min_seeds_vraw_down'])
        table[c] = {'delta_u_mean': float(du.mean()), 'delta_v_raw_median': float(np.median(dv)),
                    'delta_v_raw_values': dv.tolist(), 'seeds_vraw_down': int((dv < 0).sum()),
                    'delta_cost_mean': float(dc.mean()), 'dat_dich_vu': ok1, 'dat_huong': ok2,
                    'dat': ok1 and ok2, 'duoc_chon': c in PROTOCOL['selectable']}
    cand = [c for c in PROTOCOL['selectable'] if table[c]['dat']]
    if not cand:
        return None, table
    if len(cand) == 1:
        return cand[0], table
    tie = rule['tie_frac_of_O0_vraw'] * float(o0['v_raw'].mean())
    a, b = table['O1a']['delta_v_raw_median'], table['O1b']['delta_v_raw_median']
    if abs(a - b) < tie:
        return 'O1a', table
    return ('O1a' if a < b else 'O1b'), table


def main():
    S = PROTOCOL['screen_seeds']
    vals = {c: {m: np.array([mean_day(load(c, s), m) for s in S]) for m in ('unmet_kWh', 'v_raw', 'total_cost_adj')}
            for c in PROTOCOL['screen_cells']}
    chosen, table = select(vals)
    out = {'protocol_fp': protocol_fp(), 'chosen': chosen, 'bang': table,
           'muc_O0': {m: float(v.mean()) for m, v in vals['O0'].items()}}
    tmp = SELECTION + '.tmp'
    json.dump(out, open(tmp, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    os.replace(tmp, SELECTION)
    for c, t in table.items():
        print(f"  {c}: Delta u tb {t['delta_u_mean']:+.3f}, Delta v_raw trung vi {t['delta_v_raw_median']:+.3f} "
              f"({t['seeds_vraw_down']}/5 giam), chi phi {t['delta_cost_mean']:+.0f} -> dat {t['dat']}"
              f"{'' if t['duoc_chon'] else ' (chi chan doan)'}")
    print('  => chon:', chosen)


if __name__ == '__main__':
    main()
