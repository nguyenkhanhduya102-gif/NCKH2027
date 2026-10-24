
import glob
import json
import math
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, 'results', 'phys', 'P4')
METRICS = ('v_raw', 'unmet_kWh', 'p_phys_excess_kWh_tol', 'proj_frac', 'total_cost_adj')
G_METRICS = ('v_raw', 'unmet_kWh')
N_BOOT = 2000
BOOT_SEED = 20261017
STEPS = {
    'O1': [('a->b', 'bo dac trung (O1a -> O1b = + 2 dac trung lich su)', 'O1a_oracle', 'O1b_twin_Gthat'),
           ('b->c', 'sai so do trong quan sat (twin -> cam bien + UKF)', 'O1b_twin_Gthat', 'O1b_cb_Gthat'),
           ('c->d', 'lan can dung bien uoc luong', 'O1b_cb_Gthat', 'O1B0')],
    'O0': [('b->c', 'sai so do trong quan sat (twin -> cam bien + UKF)', 'v2_projection_only', 'O0_cb_Gthat'),
           ('c->d', 'lan can dung bien uoc luong', 'O0_cb_Gthat', 'O0B0')],
}
TOTAL = {'O1': ('O1a_oracle', 'O1B0'), 'O0': ('v2_projection_only', 'O0B0')}
REFS = {'moc_projection_only_v2': 'v2_projection_only', 'moc_O0B0': 'O0B0'}
O1_CELLS = ('O1a_oracle', 'O1b_twin_Gthat', 'O1b_cb_Gthat', 'O1B0')


def boot_mean(x, n_boot=N_BOOT, seed=BOOT_SEED):
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    b = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n_boot)]
    return float(x.mean()), [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))]


def gap_ratio(o0, o1, o2, n_boot=N_BOOT, seed=BOOT_SEED):
    """G = (mean O0 - mean O1) / (mean O0 - mean O2), CI95 bootstrap ghep cap theo seed (cung cach src/validation/v3_o1_final.py)."""
    o0, o1, o2 = (np.asarray(v, dtype=float) for v in (o0, o1, o2))
    den = o0.mean() - o2.mean()
    g = float((o0.mean() - o1.mean()) / den) if abs(den) > 1e-12 else math.nan
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(o0), len(o0))
        d = o0[i].mean() - o2[i].mean()
        if abs(d) > 1e-12:
            bs.append((o0[i].mean() - o1[i].mean()) / d)
    ci = [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))] if bs else [math.nan, math.nan]
    diff = o2 - o0
    _m, dci = boot_mean(diff, n_boot, seed)
    return {'G': g, 'ci95': ci, 'bao': bool(dci[1] < 0)}


def analyse(series):
    """Series[o][metric] = mang theo seed (cung thu tu seed 0-19)."""
    out = {'muc': {c: {m: boot_mean(v[m]) for m in METRICS if m in v} for c, v in series.items()}, 'buoc': {}, 'G': {},
           'ty_phan': {}}
    for chain, steps in STEPS.items():
        out['buoc'][chain] = {}
        for key, what, a, b in steps:
            if a in series and b in series:
                out['buoc'][chain][key] = {'yeu_to': what, 'tu': a, 'den': b,
                                           **{m: boot_mean(series[b][m] - series[a][m]) for m in METRICS
                                              if m in series[a] and m in series[b]}}
        a0, d0 = TOTAL[chain]
        if a0 in series and d0 in series:
            tot = {m: float(np.mean(series[d0][m] - series[a0][m])) for m in G_METRICS}
            out['ty_phan'][chain] = {m: {k: (v[m][0] / tot[m] if abs(tot[m]) > 1e-12 else math.nan)
                                         for k, v in out['buoc'][chain].items() if m in v} for m in G_METRICS}
            out['ty_phan'][chain]['tong'] = tot
    for rname, rc in REFS.items():
        if rc not in series or 'O2B0' not in series:
            continue
        out['G'][rname] = {c: {m: gap_ratio(series[rc][m], series[c][m], series['O2B0'][m]) for m in G_METRICS}
                           for c in O1_CELLS if c in series}
    return out


def diag_summary(jsonl_paths, soc_min=0.05, near=0.02):
    rows = []
    for p in jsonl_paths:
        with open(p, encoding='utf-8') as fp:
            rows += [json.loads(l) for l in fp if l.strip()]
    if not rows:
        return {'n_buoc_thieu_lanh': 0}
    lc = np.array([r['dis_max_lan_can'] if r['dis_max_lan_can'] is not None else np.nan for r in rows])
    th = np.array([r['dis_max_that'] for r in rows])
    sh = np.array([r['soc_hat'] if r['soc_hat'] is not None else np.nan for r in rows])
    tighter = lc < th - 1e-9
    near_min = sh < soc_min + near
    return {'n_buoc_thieu_lanh': len(rows), 'unmet_kWh_buoc': float(np.sum([r['unmet_kW'] for r in rows]) * 120 / 3600),
            'ty_le_lan_can_chat_hon_that': float(np.nanmean(tighter)),
            'ty_le_SoC_hat_sat_soc_min': float(np.nanmean(near_min)) if np.isfinite(sh).any() else None,
            'ty_le_ca_hai': float(np.nanmean(tighter & near_min)) if np.isfinite(sh).any() else None,
            'unmet_khi_lan_can_chat_hon_kWh': float(np.sum([r['unmet_kW'] for r, t in zip(rows, tighter) if t]) * 120 / 3600)}


def load_series():
    from src.validation.v3_main_final import _series
    from src.experiments import v3_main as M, v3_oracle as S1, v3_o1_oracle as S2
    from src.experiments import v3_explore as X
    seeds = list(range(20))
    s = {'v2_projection_only': _series([S1.rec_path('ref_projection_only_v2', k) for k in seeds], S1.protocol_fp()),
         'O2B0': _series([S1.rec_path('O2B0', k) for k in seeds], S1.protocol_fp()),
         'O1a_oracle': _series([S2.rec_path('main', 'O1a', k) for k in seeds], S2.protocol_fp()),
         'O0B0': _series([M.rec_path('exp2', f'O0B0_seed{k}') for k in seeds], M.protocol_fp()),
         'O1B0': _series([M.rec_path('exp2', f'O1B0_seed{k}') for k in seeds], M.protocol_fp())}
    for cell in X.PROTOCOL['cells']:
        s[cell] = _series([X.rec_path(f'{cell}_seed{k}') for k in seeds], X.protocol_fp())
    return s, X


def main():
    series, X = load_series()
    res = analyse(series)
    res['chan_doan'] = {c: diag_summary(sorted(glob.glob(os.path.join(X.OUT, 'diag_unmet', f'{c}_seed*.jsonl'))))
                        for c in list(X.PROTOCOL['cells']) + ['exp2_O0B0', 'exp2_O1B0']}
    res['nhan'] = 'THAM DO, hau nghiem — chi Appendix/Thao luan; khong doi ket luan Exp2 v3; mo ta, khong p-value'
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, 'p4.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('Ghi results/phys/P4/p4.json')


if __name__ == '__main__':
    main()
