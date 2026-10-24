"""Chi so va tieu chi P2 (de xuat muc 4-5, — viet va kiem tren du lieu TONG HOP truoc khi co du lieu kiem."""
import math

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from . import config as C


def cols_of(groups):
    return [c for g in groups for c in C.GROUPS[g]]


def X_of(rows, cols):
    return np.array([[r[c] for c in cols] for r in rows], dtype=float)


def day_key(r):
    return f"{r['load']}|{r['day']}"


def _groups(rows):
    keys = sorted({day_key(r) for r in rows})
    idx = {k: i for i, k in enumerate(keys)}
    return np.array([idx[day_key(r)] for r in rows])


def _model(params, classifier=False):
    cls = HistGradientBoostingClassifier if classifier else HistGradientBoostingRegressor
    return cls(random_state=C.MODEL_SEED, **params)


def _cv_pred(rows, cols, params, classifier=False):
    """Du bao ngoai nep tren `rows` (GroupKFold theo ngay)."""
    X, g = X_of(rows, cols), _groups(rows)
    y = np.array([r['chan'] if classifier else r['SoP'] for r in rows], dtype=float)
    out = np.full(len(rows), np.nan)
    k = min(C.CV_FOLDS, len(set(g)))
    for tr, te in GroupKFold(n_splits=k).split(X, y, g):
        if classifier and len(set(y[tr])) < 2:
            out[te] = float(y[tr][0])
            continue
        m = _model(params, classifier).fit(X[tr], y[tr])
        out[te] = m.predict_proba(X[te])[:, 1] if classifier else m.predict(X[te])
    return out


def select_params(dev_rows, cols, classifier=False):
    """Chon cau hinh trong HGB_GRID bang kiem cheo nhom theo ngay tren PHAT TRIEN (RMSE hoac -AUC), roi KHOA."""
    best, best_s = C.HGB_GRID[0], math.inf
    y = np.array([r['chan'] if classifier else r['SoP'] for r in dev_rows], dtype=float)
    for p in C.HGB_GRID:
        pr = _cv_pred(dev_rows, cols, p, classifier)
        if classifier:
            s = -roc_auc_score(y, pr) if len(set(y)) == 2 else math.inf
        else:
            s = float(np.sqrt(np.mean((pr - y) ** 2)))
        if s < best_s:
            best, best_s = p, s
    return best


def predict(dev_rows, test_rows, cols, classifier=False, oof=False):
    """Du bao cho test_rows. oof=True (doc phat trien): test_rows chinh la dev_rows, dung du bao ngoai nep."""
    p = select_params(dev_rows, cols, classifier)
    if oof:
        return _cv_pred(dev_rows, cols, p, classifier), p
    y = np.array([r['chan'] if classifier else r['SoP'] for r in dev_rows], dtype=float)
    if classifier and len(set(y)) < 2:
        return np.full(len(test_rows), float(y[0])), p
    m = _model(p, classifier).fit(X_of(dev_rows, cols), y)
    X = X_of(test_rows, cols)
    return (m.predict_proba(X)[:, 1] if classifier else m.predict(X)), p


def bin_median_pred(dev_rows, test_rows):
    """Tham chieu phi tham so chi dung SoC: trung vi SoP theo khoang SoC (khoang trong -> trung vi chung)."""
    e = np.array(C.SOC_EDGES)
    allmed = float(np.median([r['SoP'] for r in dev_rows]))
    med = {}
    for i in range(len(e) - 1):
        v = [r['SoP'] for r in dev_rows if e[i] <= r['soc'] < e[i + 1] or (i == len(e) - 2 and r['soc'] == e[-1])]
        med[i] = float(np.median(v)) if v else allmed
    return np.array([med.get(int(np.clip(np.searchsorted(e, r['soc'], side='right') - 1, 0, len(e) - 2)), allmed)
                     for r in test_rows])


def err_metrics(rows, pred):
    y = np.array([r['SoP'] for r in rows])
    eps = np.array([C.EPS_P[r['direction']] for r in rows])
    e = pred - y
    ae = np.abs(e)
    rel = ae / np.maximum(np.abs(y), 1e-9)
    ss = float(np.sum((y - y.mean()) ** 2))
    return {'n': len(rows), 'rmse_kW': float(np.sqrt(np.mean(e ** 2))), 'p90_abs_kW': float(np.quantile(ae, 0.9)),
            'frac_over_eps': float(np.mean(ae > eps)), 'med_rel': float(np.median(rel)), 'p90_rel': float(np.quantile(rel, 0.9)),
            'R2_bao_kem': (1.0 - float(np.sum(e ** 2)) / ss) if ss > 0 else math.nan}


def boot(rows, fn, n_boot=C.N_BOOT, seed=C.BOOT_SEED):
    """CI95 bootstrap theo KHOI NGAY. fn(chi so dong) -> so."""
    keys = sorted({day_key(r) for r in rows})
    if len(keys) < 2:
        return [math.nan, math.nan]
    blocks = {k: [] for k in keys}
    for i, r in enumerate(rows):
        blocks[day_key(r)].append(i)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([blocks[keys[j]] for j in rng.integers(0, len(keys), len(keys))]).astype(int)
        v = fn(idx)
        if v is not None and np.isfinite(v):
            vals.append(v)
    return [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))] if vals else [math.nan, math.nan]


def by_soc_bin(rows):
    e = C.SOC_EDGES
    out = []
    for i in range(len(e) - 1):
        rr = [r for r in rows if e[i] <= r['soc'] < e[i + 1] or (i == len(e) - 2 and r['soc'] == e[-1])]
        b = {'soc_lo': e[i], 'soc_hi': e[i + 1], 'n': len(rr)}
        if len(rr) < C.MIN_BIN_N:
            b['verdict'] = 'khong_du_mau'
        if rr:
            v = np.array([r['SoP'] for r in rr])
            p10, p90 = np.quantile(v, [0.1, 0.9])
            b.update(median_kW=float(np.median(v)), iqr_kW=float(np.subtract(*np.quantile(v, [0.75, 0.25]))),
                     p90_over_p10=float(p90 / p10) if p10 > 0 else math.nan,
                     max_over_min=float(v.max() / v.min()) if v.min() > 0 else math.nan,
                     frac_chan=float(np.mean([r['chan'] for r in rr])))
        out.append(b)
    return out


def decompose(dev_rows, test_rows, oof=False):
    seq = [C.GROUP_ORDER[:k] for k in range(1, len(C.GROUP_ORDER) + 1)]
    preds, params = {}, {}
    for gs in seq:
        preds['+'.join(gs)], params['+'.join(gs)] = predict(dev_rows, test_rows, cols_of(gs), oof=oof)
    full = C.GROUP_ORDER
    for g in full:
        rest = tuple(x for x in full if x != g)
        preds[f'bo_{g}'], params[f'bo_{g}'] = predict(dev_rows, test_rows, cols_of(rest), oof=oof)
    preds['G0_trung_vi_khoang'] = bin_median_pred(dev_rows, test_rows) if not oof else bin_median_pred(dev_rows, dev_rows)
    met = {k: err_metrics(test_rows, v) for k, v in preds.items()}
    y = np.array([r['SoP'] for r in test_rows])

    def rmse(p, idx):
        return float(np.sqrt(np.mean((p[idx] - y[idx]) ** 2)))
    k0, k1, k2, kf = 'G0', 'G0+G1', 'G0+G1+G2', '+'.join(full)
    drop_g1 = 1.0 - met[k1]['rmse_kW'] / met[k0]['rmse_kW'] if met[k0]['rmse_kW'] > 0 else math.nan
    extra = 1.0 - met[kf]['rmse_kW'] / met[k2]['rmse_kW'] if met[k2]['rmse_kW'] > 0 else math.nan
    ci_drop = boot(test_rows, lambda i: 1.0 - rmse(preds[k1], i) / rmse(preds[k0], i) if rmse(preds[k0], i) > 0 else None)
    ci_extra = boot(test_rows, lambda i: 1.0 - rmse(preds[kf], i) / rmse(preds[k2], i) if rmse(preds[k2], i) > 0 else None)
    eps = C.EPS_P[test_rows[0]['direction']] if test_rows else math.nan
    p2a = (met[k0]['p90_abs_kW'] > eps) and (drop_g1 >= C.P2A_RMSE_DROP) and (ci_drop[0] > 0)
    extra_kW = met[k2]['rmse_kW'] - met[kf]['rmse_kW']
    ci_extra_kW = boot(test_rows, lambda i: rmse(preds[k2], i) - rmse(preds[kf], i))
    p2b = (met[k2]['med_rel'] <= C.P2B_REL_MED and met[k2]['p90_rel'] <= C.P2B_REL_P90 and extra_kW < eps)
    return {'n': len(test_rows), 'metrics': met, 'params': params,
            'rmse_drop_G1': drop_g1, 'ci_rmse_drop_G1': ci_drop, 'extra_G3_G5_kW': extra_kW, 'ci_extra_G3_G5_kW': ci_extra_kW,
            'eps_P_kW': eps, 'extra_drop_G3_G5_bao_kem': extra, 'ci_extra_drop_G3_G5_bao_kem': ci_extra,
            'P2A': 'dat' if p2a else 'khong_dat', 'P2B': 'dat' if p2b else 'khong_dat'}


def _auc_block(dev_rows, test_rows, target, oof=False):
    """AUC ngoai mau cua SoC, SoC+G1, G0..G5 cho nhan `target(r)` (bool). Mot lop -> None."""
    y = np.array([target(r) for r in test_rows], dtype=float)
    out = {'n': len(test_rows), 'frac': float(y.mean()) if len(y) else math.nan}
    if len(set(y)) < 2:
        return out, None
    dv = [dict(r, chan=bool(target(r))) for r in dev_rows]
    ts = [dict(r, chan=bool(target(r))) for r in test_rows]
    for k, gs in {'G0': ('G0',), 'G0+G1': ('G0', 'G1'), 'G0..G5': C.GROUP_ORDER}.items():
        p, prm = predict(dv, ts, cols_of(gs), classifier=True, oof=oof)
        out[f'AUC_{k}'] = float(roc_auc_score(y, p))
        out[f'ci_AUC_{k}'] = boot(ts, lambda i, p=p: roc_auc_score(y[i], p[i]) if len(set(y[i])) == 2 else None)
        out[f'params_{k}'] = prm
    out['dAUC_G1_bao_kem'] = out['AUC_G0+G1'] - out['AUC_G0']
    return out, out['AUC_G0']


def classify(dev_rows, test_rows, oof=False):
    """P2-C: tran THAT chan (SoP R1 < P_max). Tieu chi KHONG doi. Kem chi so MO TA 'lan can chan' (P_pred < P_max)."""
    out, auc0 = _auc_block(dev_rows, test_rows, lambda r: r['chan'], oof)
    out['frac_chan'] = out.pop('frac')
    if auc0 is None:
        out.update(P2C='khong_xac_dinh', ghi_chu='khong co su kien SoP < P_max (hoac moi trang thai deu chan)')
    else:
        out['P2C'] = 'dat' if auc0 <= C.P2C_AUC_MAX else 'khong_dat'
        out['doc'] = ('SoC KHONG bao truoc duoc luc tran chan' if auc0 <= C.P2C_AUC_MAX
                      else 'SoC bao truoc duoc phan lon luc tran chan')
    lc, _ = _auc_block(dev_rows, test_rows, lambda r: r['P_pred'] < C.P_MAX[r['direction']], oof)
    out['mo_ta_lan_can_chan'] = {'dinh_nghia': 'P_pred (UA danh dinh) < P_max — khi lan can v1-v3 thuc su ap tran', **lc}
    return out


def evaluate(dev_rows, test_rows, oof=False):
    out = {}
    for d in ('dis', 'chg'):
        dv = [r for r in dev_rows if r['direction'] == d]
        ts = [r for r in test_rows if r['direction'] == d]
        dvb, tsb = [r for r in dv if r['bind']], [r for r in ts if r['bind']]
        out[d] = {'Q2_1_moi_trang_thai': by_soc_bin(ts), 'Q2_1_vung_chan': by_soc_bin(tsb),
                  'Q2_2_vung_chan': decompose(dvb, tsb, oof) if len(tsb) >= C.MIN_BIN_N and len(dvb) >= C.MIN_BIN_N
                  else {'n': len(tsb), 'P2A': 'khong_ket_luan', 'P2B': 'khong_ket_luan'},
                  'Q2_2_moi_trang_thai_boi_canh': decompose(dv, ts, oof),
                  'Q2_3': classify(dv, ts, oof)}
    out['ket_luan'] = {d: {k: out[d]['Q2_2_vung_chan'][k] for k in ('P2A', 'P2B')} | {'P2C': out[d]['Q2_3']['P2C']}
                       for d in ('dis', 'chg')}
    return out


def evaluate_with_without_forced(dev_rows, test_rows, oof=False):
    keep = lambda rows: [r for r in rows if r['policy'] != C.FORCED_POLICY]
    main = evaluate(keep(dev_rows), keep(test_rows), oof)
    alt = evaluate(dev_rows, test_rows, oof)
    diff = [f'{d}.{k}' for d in ('dis', 'chg') for k in ('P2A', 'P2B', 'P2C')
            if main['ket_luan'][d][k] != alt['ket_luan'][d][k]]
    return {'chinh_khong_cuong_buc': main, 'phu_co_cuong_buc': alt, 'lech_ket_luan': diff}
