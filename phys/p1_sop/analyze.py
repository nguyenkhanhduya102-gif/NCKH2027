"""Chi so va tieu chi doc cua P1 (de xuat muc 5-6) — viet va kiem tren du lieu TONG HOP truoc khi co du lieu that."""
import math

import numpy as np

from . import config as C

GROUP_KEYS = ('phase', 'branch')


def add_bind(rows):
    for r in rows:
        r['bind'] = bool(r['P_pred'] < C.BIND_FACTOR * C.P_MAX[r['direction']])
    return rows


def rel_errors(rows, pred_key='P_pred'):
    e = [(r[pred_key] - r['P_true']) / r['P_true'] for r in rows if r['P_true'] >= C.EPS_P[r['direction']]]
    return np.asarray(e, dtype=float)


def metrics(rows, pred_key='P_pred'):
    e = rel_errors(rows, pred_key)
    over_eps = [r[pred_key] - r['P_true'] > C.EPS_P[r['direction']] for r in rows]
    abs_kw = np.asarray([r[pred_key] - r['P_true'] for r in rows], dtype=float)
    small = [r for r in rows if r['P_true'] < C.EPS_P[r['direction']]]
    out = {'n': len(rows), 'n_rel': int(e.size), 'n_P_true_lt_eps': len(small)}
    if e.size:
        out.update(median_e=float(np.median(e)), median_abs_e=float(np.median(np.abs(e))),
                   p90_abs_e=float(np.quantile(np.abs(e), 0.9)), p95_e=float(np.quantile(e, 0.95)),
                   frac_over=float(np.mean(e > 0)))
    if rows:
        out.update(frac_over_eps=float(np.mean(over_eps)), median_err_kW=float(np.median(abs_kw)),
                   p95_err_kW=float(np.quantile(abs_kw, 0.95)))
    return out


def group_of(r):
    return '|'.join(str(r[k]) for k in GROUP_KEYS)


def by_group(rows):
    g = {}
    for r in rows:
        g.setdefault(group_of(r), []).append(r)
    return dict(sorted(g.items()))


def bootstrap_ci(rows, stat, n_boot=C.N_BOOT, seed=C.BOOT_SEED, level=0.95):
    """Lay lai CO HOAN LAI cac khoi (tai, ngay) — giu tuong quan giua cac anh chup trong cung ngay (nhu v3_gate*)."""
    blocks = {}
    for r in rows:
        blocks.setdefault((r['load'], r['day']), []).append(r)
    keys = list(blocks)
    if len(keys) < 2:
        return [math.nan, math.nan]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(keys), len(keys))
        sample = [r for i in pick for r in blocks[keys[i]]]
        v = stat(sample)
        if v is not None and np.isfinite(v):
            vals.append(v)
    if not vals:
        return [math.nan, math.nan]
    a = (1 - level) / 2
    return [float(np.quantile(vals, a)), float(np.quantile(vals, 1 - a))]


def _stat(name, pred_key='P_pred'):
    def f(rows):
        e = rel_errors(rows, pred_key)
        if not e.size:
            return None
        return {'median_abs_e': np.median(np.abs(e)), 'p90_abs_e': np.quantile(np.abs(e), 0.9),
                'median_e': np.median(e)}[name]
    return f


def fit_ua_star(dev_rows, h_f):
    """UA* (kW/K) = trung vi P_true / dT tren tap phat trien, ca hai chieu gop (mot hang so cho moi trang thai)."""
    ok = [r for r in dev_rows if r['h_f'] == h_f and r['dT'] > 0.1 and r['P_true'] >= C.EPS_P[r['direction']]]
    if not ok:
        return math.nan
    return float(np.median([r['P_true'] / r['dT'] for r in ok]))


def apply_ua_star(rows, ua_star):
    for r in rows:
        r['P_star'] = ua_star * r['dT']
    return rows


def h_f_star(rows_bind):
    """H_f lam trung vi P_pred / P_true = 1 (noi suy tuyen tinh theo u = 1/h_f; u = 0 la Dirichlet)."""
    tab = {}
    for h in C.H_F_GRID:
        rr = [r for r in rows_bind if r['h_f'] == h and r['P_true'] >= C.EPS_P[r['direction']]]
        if rr:
            tab[h] = float(np.median([r['P_pred'] / r['P_true'] for r in rr]))
    pts = sorted(((0.0 if math.isinf(h) else 1.0 / h), v) for h, v in tab.items())
    if not pts:
        return math.nan, tab
    u, v = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
    if v[0] > 1.0:
        return math.nan, tab
    if v[-1] < 1.0:
        return -1.0, tab
    i = int(np.argmax(v >= 1.0))
    us = float(np.interp(1.0, v[i - 1:i + 1], u[i - 1:i + 1])) if i > 0 else u[0]
    return (float('inf') if us == 0.0 else 1.0 / us), tab


def _groups_rule(rows, pred_key, rule, keyfn=None):
    keyfn = keyfn or group_of
    g = {}
    for r in rows:
        g.setdefault(keyfn(r), []).append(r)
    res, judged = {}, []
    for k, rr in sorted(g.items()):
        m = metrics(rr, pred_key)
        if m['n_rel'] < C.MIN_GROUP_N:
            res[k] = dict(m, verdict='khong_du_mau')
            continue
        ok = rule(m)
        res[k] = dict(m, verdict='dat' if ok else 'khong_dat')
        judged.append(ok)
    overall = ('khong_ket_luan' if not judged else ('dat' if all(judged) else 'khong_dat'))
    return overall, res


def _q1_rule(m):
    return m['median_abs_e'] <= C.Q1_MED and m['p90_abs_e'] <= C.Q1_P90


def q1_layer(dev_rows, rows, keyfn, critical, ua_by_dir=None):
    """Mot lop Q1. `ua_by_dir` None: MOT hang UA* khop tren phat trien (moi trang thai, moi h_f mot hang)."""
    by_h = {}
    for h in C.H_F_GRID:
        rr = [dict(r) for r in rows if r['h_f'] == h]
        if ua_by_dir is None:
            ua = fit_ua_star(dev_rows, h)
            apply_ua_star(rr, ua)
            info = {'UA_star_kW_K': ua, 'UA_star_per_area_W_m2K': ua * 1000.0 / C.A_TOTAL}
        else:
            ua = ua_by_dir[_hkey(h)]
            for r in rr:
                r['P_star'] = ua[r['direction']] * r['dT']
            info = {'UA_by_dir_kW_K': dict(ua),
                    'UA_by_dir_per_area_W_m2K': {d: v * 1000.0 / C.A_TOTAL for d, v in ua.items()}}
        verdict, groups = _groups_rule(rr, 'P_star', _q1_rule, keyfn)
        cov = coverage(rr, critical)
        if not cov['du_mau']:
            verdict = 'khong_ket_luan'
        by_h[_hkey(h)] = {**info, 'verdict': verdict, 'critical_coverage': cov, 'groups': groups,
                          'ci_median_abs_e': bootstrap_ci(rr, _stat('median_abs_e', 'P_star')),
                          'ci_p90_abs_e': bootstrap_ci(rr, _stat('p90_abs_e', 'P_star'))}
    return {'verdict_h_f_ref': by_h[_hkey(C.H_F_REF)]['verdict'], 'verdict_h_f_inf': by_h['inf']['verdict'], 'by_h_f': by_h}


def fit_ua_by_dir(dev_rows):
    """Hai hang UA (kW/K) cho Q1-b: trung vi P_true / dT tren VUNG TRAN CHAN cua phat trien, rieng tung chieu va tung h_f."""
    add_bind(dev_rows)
    out = {}
    for h in C.H_F_GRID:
        out[_hkey(h)] = {}
        for d in ('dis', 'chg'):
            v = [r['P_true'] / r['dT'] for r in dev_rows if r['bind'] and r['h_f'] == h and r['direction'] == d
                 and r['dT'] > 0.1 and r['P_true'] >= C.EPS_P[d]]
            out[_hkey(h)][d] = float(np.median(v)) if v else math.nan
    return out


def combine(a, b):
    """Quy tac gop Q1 (Duy 15/10): dat <=> ca hai lop dat; mot lop truot -> truot; con lai (co lop khong ket luan) ->."""
    if 'khong_dat' in (a, b):
        return 'khong_dat'
    if a == b == 'dat':
        return 'dat'
    return 'khong_ket_luan'


def evaluate(dev_rows, test_rows, ua_by_dir=None):
    """Ket luan Q1-Q3 tren TAP KIEM. dev_rows chi dung de khop hang so."""
    add_bind(dev_rows); add_bind(test_rows)
    bind = [r for r in test_rows if r['bind']]
    out = {'n_test': len(test_rows), 'n_bind': len(bind)}
    ua_b = ua_by_dir if ua_by_dir is not None else fit_ua_by_dir(dev_rows)

    old_p = q1_layer(dev_rows, bind, group_of, CRITICAL_A)
    qa = q1_layer(dev_rows, test_rows, group_of, CRITICAL_A)
    qb = q1_layer(dev_rows, bind, group_b, CRITICAL_B, ua_by_dir=ua_b)
    v_ref = combine(qa['verdict_h_f_ref'], qb['verdict_h_f_ref'])
    v_inf = combine(qa['verdict_h_f_inf'], qb['verdict_h_f_inf'])
    note = ('dat o h_f = %g nhung KHONG dat o h_f = inf (gioi han dan nhiet): tro mang lam P gan ty le dT hon — '
            'phai ghi ro trong bai' % C.H_F_REF) if (v_ref == 'dat' and v_inf == 'khong_dat') else ''
    out['Q1'] = {'verdict': v_ref, 'verdict_h_f_ref': v_ref, 'verdict_h_f_inf': v_inf, 'note': note,
                 'UA_by_dir_source': 'khoa_truoc' if ua_by_dir is not None else 'khop_tu_dev_rows',
                 'bang': {'giao_thuc_cu': {k: old_p[k] for k in ('verdict_h_f_ref', 'verdict_h_f_inf')},
                          'Q1a': {k: qa[k] for k in ('verdict_h_f_ref', 'verdict_h_f_inf')},
                          'Q1b': {k: qb[k] for k in ('verdict_h_f_ref', 'verdict_h_f_inf')}},
                 'giao_thuc_cu': old_p, 'Q1a_moi_trang_thai': qa, 'Q1b_vung_tran_chan': qb}

    rr = [r for r in bind if math.isinf(r['h_f'])]
    v_safe, g_safe = _groups_rule(rr, 'P_pred', lambda m: m['median_e'] <= C.Q2_MED_SAFE)
    hs, tab = h_f_star(bind)
    lo = C.H_F_CREDIBLE_MIN
    credible = (not math.isnan(hs)) and hs >= lo
    out['Q2'] = {'safe_verdict': v_safe, 'safe_groups': g_safe, 'ci_median_e_inf': bootstrap_ci(rr, _stat('median_e')),
                 'h_f_star': (None if math.isnan(hs) else ('<%g' % lo if hs < 0 else hs)),
                 'ratio_median_pred_over_true': {_hkey(h): v for h, v in tab.items()},
                 'credible_verdict': 'dat' if credible else 'khong_dat', 'credible_threshold': lo,
                 'boi_canh_chay_tang_W_m2K': [360, 900],
                 'nominal_metrics_by_h_f': {_hkey(h): metrics([r for r in bind if r['h_f'] == h]) for h in C.H_F_GRID}}

    rr = [r for r in bind if r['h_f'] == C.H_F_REF]
    frac = float(np.mean([r['P_pred'] - r['P_true'] > C.EPS_P[r['direction']] for r in rr])) if rr else math.nan
    out['Q3'] = {'frac_over_eps': frac, 'verdict': ('khong_ket_luan' if not rr else
                                                     ('dat' if frac <= C.Q3_FRAC else 'khong_dat')),
                 'ci_frac_over_eps': bootstrap_ci(rr, lambda s: float(np.mean(
                     [r['P_pred'] - r['P_true'] > C.EPS_P[r['direction']] for r in s])) if s else None),
                 'groups': {g: metrics(v) for g, v in by_group(rr).items()}}
    out['reading'] = reading(out)
    return out


def reading(out):
    """Cach viet vao bai (muc 6 de xuat)."""
    q1, q2s, q2c = out['Q1']['verdict'], out['Q2']['safe_verdict'], out['Q2']['credible_verdict']
    note = (' | ' + out['Q1']['note']) if out['Q1'].get('note') else ''
    if q1 == 'khong_ket_luan':
        return 'khong ket luan: nhom then chot thieu mau o Q1-a hoac Q1-b — bao Duy'
    if q1 == 'dat' and q2s == 'dat' and q2c == 'dat':
        return 'cong thuc du dung' + note
    if q1 == 'dat':
        return 'dang dung (UA theo chieu), hang so danh dinh sai: viet lai gioi han voi he so do duoc; P2/P3 dung UA theo chieu' + note
    return 'UA gop khong du: viet lai gioi han; P2/P3 dung R1 lam SoP that — bao Duy truoc khi sang P2'


CRITICAL_A = {'mat_pha|tan': lambda r: r['phase'] == 'mat_pha' and r['branch'] == 'tan',
              'mat_pha|dong': lambda r: r['phase'] == 'mat_pha' and r['branch'] == 'dong',
              'long|*': lambda r: r['phase'] == 'long'}
CRITICAL_B = {f'{d}|{ph}|{fc}': (lambda r, d=d, ph=ph, fc=fc: r['direction'] == d and r['phase'] == ph
                                 and r['front_class'] == fc)
              for d, ph in (('dis', 'long'), ('chg', 'ran')) for fc in ('gan', 'xa')}


def group_b(r):
    return f"{r['direction']}|{r['phase']}|{r['front_class']}"


def coverage(rows, critical):
    n = {k: int(sum(1 for r in rows if f(r) and r['P_true'] >= C.EPS_P[r['direction']])) for k, f in critical.items()}
    return {'n_rel': n, 'du_mau': all(v >= C.MIN_GROUP_N for v in n.values())}


FORCED_POLICY = 'cuong_buc'


def evaluate_with_without_forced(dev_rows, test_rows, ua_lock=None):
    """Dieu kien Duy 15/10 (dk 2): ket qua CO va KHONG CO chinh sach cuong_buc; ket luan CHINH = khong co (ca khop hang so."""
    keep = lambda rows: [dict(r) for r in rows if r.get('policy') != FORCED_POLICY]
    lk = ua_lock or {}
    main = evaluate(keep(dev_rows), keep(test_rows), lk.get('khong_cuong_buc'))
    alt = evaluate([dict(r) for r in dev_rows], [dict(r) for r in test_rows], lk.get('co_cuong_buc'))
    keys = (('Q1', 'verdict_h_f_ref'), ('Q1', 'verdict_h_f_inf'), ('Q2', 'safe_verdict'), ('Q2', 'credible_verdict'),
            ('Q3', 'verdict'))
    diff = [f'{a}.{b}' for a, b in keys if main[a][b] != alt[a][b]]
    for layer in ('giao_thuc_cu', 'Q1a_moi_trang_thai', 'Q1b_vung_tran_chan'):
        for b in ('verdict_h_f_ref', 'verdict_h_f_inf'):
            if main['Q1'][layer][b] != alt['Q1'][layer][b]:
                diff.append(f'Q1.{layer}.{b}')
    return {'chinh_khong_cuong_buc': main, 'phu_co_cuong_buc': alt, 'lech_ket_luan': diff,
            'reading': main['reading'] + (f' | LUU Y: ket luan doi khi them cuong_buc ({diff})' if diff else '')}


def _hkey(h):
    return 'inf' if math.isinf(h) else '%g' % h
