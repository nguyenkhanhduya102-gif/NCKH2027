
import json
import math
import os
import time

import numpy as np

from phys.p1_sop.reference import r1_power

from . import calib as K
from . import config as C

OUT = os.path.join(C.OUT_DIR, 'r1_check.json')
CACHE = os.path.join(C.OUT_DIR, 'r1_cache.npz')
H_F = 1000.0
DET_GUARDS = ('UA', 'K0', 'K1', 'K2', 'oracle')
RL_GUARDS = ('UA', 'K1', 'oracle', 'K0', 'K2')
R1_DIR = {'dis': 'dis', 'chg': 'chg'}


def cells():
    for sc in C.SCENARIOS:
        for c in C.DET_CONTROLLERS:
            for g in DET_GUARDS:
                yield sc, c, g, None, os.path.join(C.OUT_DIR, 'test', sc, f'{c}_{g}')
        for g in RL_GUARDS:
            for s in C.RL_SEEDS:
                yield sc, 'rl', g, s, os.path.join(C.OUT_DIR, 'test_rl', sc, f'rl_{g}_seed{s}')


def snap_rows(log):
    """Chi so dong nhat ky ung voi tung anh chup (cung ngay, step = snap_row)."""
    key = {(int(d), int(st)): i for i, (d, st) in enumerate(zip(log['day'], log['step']))}
    return np.array([key[(int(d), int(r))] for d, r in zip(log['snap_day'], log['snap_row'])], dtype=int)


def main():
    if os.path.exists(OUT):
        raise SystemExit(f'TU CHOI: {OUT} da ton tai')
    cache = dict(np.load(CACHE, allow_pickle=True))['c'].item() if os.path.exists(CACHE) else {}
    res, t0, n_r1 = {}, time.time(), 0
    for sc, c, g, s, base in cells():
        if not os.path.exists(base + '.npz'):
            continue
        log = dict(np.load(base + '.npz'))
        scale = float(C.SCENARIOS[sc].get('hx_area_scale', 1.0))
        rows = snap_rows(log)
        out = {}
        for d in C.DIRS:
            sub = {k: np.asarray(log[k])[rows] for k in ('a_final', 'load', f'S_{d}', 'day')}
            sub[f'S_{d}'] = sub[f'S_{d}']
            m = K.bind_mask(sub, d) & K.commanded(sub, d)
            idx = np.where(m)[0]
            p_r1 = np.full(rows.size, np.nan)
            for j in idx:
                ck = (sc, c, g, s, d, int(j))
                if ck not in cache:
                    cache[ck] = scale * float(r1_power(log['snap_H'][j], log['snap_mel'][j], R1_DIR[d], H_F)['P_true'])
                    n_r1 += 1
                p_r1[j] = cache[ck]
            cmd = K.command_power(sub, d)
            inf_r1 = cmd[idx] > p_r1[idx] + C.EPS_P[d]
            inf_pl = cmd[idx] > sub[f'S_{d}'][idx] + C.EPS_P[d]
            dev = sub[f'S_{d}'][idx] - p_r1[idx]
            out[d] = {'n_anh_chup': int(idx.size),
                      'khong_kha_thi_R1': float(inf_r1.mean()) if idx.size else math.nan,
                      'khong_kha_thi_p1dir': float(inf_pl.mean()) if idx.size else math.nan,
                      'lech_p1dir_tru_R1_trung_vi_kW': float(np.median(dev)) if idx.size else math.nan,
                      'lech_p1dir_tru_R1_p95_kW': float(np.quantile(dev, 0.95)) if idx.size else math.nan}
        res.setdefault(sc, {}).setdefault(c, {})[g if s is None else f'{g}_seed{s}'] = out
        if n_r1 and n_r1 % 500 < 60:
            np.savez_compressed(CACHE, c=np.array(cache, dtype=object))
            print(f'  {sc} {c} {g} {s}: {n_r1} lan R1 ({time.time() - t0:.0f} s)', flush=True)
    np.savez_compressed(CACHE, c=np.array(cache, dtype=object))
    summ = {}
    for sc in res:
        for c in res[sc]:
            for gk in (DET_GUARDS if c != 'rl' else RL_GUARDS):
                vals = [v for k, v in res[sc][c].items() if k == gk or k.startswith(gk + '_seed')]
                if not vals:
                    continue
                summ.setdefault(sc, {}).setdefault(c, {})[gk] = {
                    d: {'khong_kha_thi_R1_TB': float(np.nanmean([v[d]['khong_kha_thi_R1'] for v in vals])),
                        'khong_kha_thi_p1dir_TB': float(np.nanmean([v[d]['khong_kha_thi_p1dir'] for v in vals])),
                        'n_anh_chup': int(sum(v[d]['n_anh_chup'] for v in vals))} for d in C.DIRS}
    json.dump({'mo_ta': __doc__.strip().splitlines()[0], 'h_f': H_F, 'tom_tat': summ, 'chi_tiet': res, 'so_lan_R1': n_r1, 'giay': time.time() - t0},
              open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=lambda v: None if isinstance(v, float) and math.isnan(v) else str(v))
    print(json.dumps(summ, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
