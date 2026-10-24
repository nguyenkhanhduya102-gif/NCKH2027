"""DU BAO GIAI DOAN 2: hoi quy phan vi va phan loai co trong so."""
import json
import os
import warnings

import numpy as np
from sklearn.linear_model import QuantileRegressor, LogisticRegression

from src.evaluate import RESULTS_DIR, BASE_CONFIG
from src.validation.forecast_dev import load_data, dev_days, features, ahead

OUT = os.path.join(RESULTS_DIR, 'forecast_dev')
H_RISK = 24
N_FOLD = 5
FALSE_ALARM_CAP = 0.20
Q_HIGH = 0.9


def day_sample(loads, T, wd, d, P):
    """Mot mau = quyet dinh tai 00:00 ngay d. X nhan qua, y = nang luong qua tai H gio tiep."""
    x = features(loads, T, wd, d, 0)
    idx = [ahead(d, 0, k) for k in range(1, H_RISK + 1)]
    fut = np.array([loads[a, b] for a, b in idx if a < 365])
    return x, float(np.maximum(fut - P, 0.0).sum()), float(fut.max())


def build_day_set(days, loads, T, wd, P):
    X, E, pk = [], [], []
    for d in days:
        if d + 1 >= 365:
            continue
        x, e, p = day_sample(loads, T, wd, d, P)
        X.append(x); E.append(e); pk.append(p)
    return np.array(X), np.array(E), np.array(pk)


def metrics(E_true, warn, pred_peak=None, true_peak=None):
    ov = E_true > 0
    tp = int((ov & warn).sum()); fn = int((ov & ~warn).sum())
    fp = int((~ov & warn).sum()); tn = int((~ov & ~warn).sum())
    out = {
        'E_bo_sot': float(E_true[~warn].sum() / max(len(E_true), 1)),
        'recall': tp / max(tp + fn, 1),
        'bao_dong_gia': fp / max(fp + tn, 1),
        'n_duong': tp + fn, 'n_ngay': len(E_true),
    }
    if pred_peak is not None:
        out['MAE_dinh'] = float(np.abs(pred_peak - true_peak).mean())
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    loads, T, wd = load_data()
    days, excl = dev_days()
    P = BASE_CONFIG['P_chiller_max']
    X, E, PK = build_day_set(days, loads, T, wd, P)
    folds = np.array_split(np.arange(len(days)), N_FOLD)

    print('=' * 100)
    print(f'DU BAO GIAI DOAN 2 — chan troi rui ro {H_RISK} gio, tran {P:.0f} kW')
    print(f'{len(days)} ngay phat trien (loai {len(excl)} ngay danh gia + tuning), '
          f'{int((E > 0).sum())} ngay qua tai')
    print(f'Blocked CV {N_FOLD} khoi lien tuc | tran bao dong gia DA KHAI BAO = {FALSE_ALARM_CAP}')
    print('=' * 100)

    acc = {k: {'E_bo_sot': [], 'recall': [], 'bao_dong_gia': [], 'n_duong': 0, 'n_ngay': 0}
           for k in ('persistence 24h', 'persistence 168h',
                     f'phan vi q={Q_HIGH}', 'phan loai co trong so')}

    for fi, te_idx in enumerate(folds):
        tr_idx = np.setdiff1d(np.arange(len(days)), te_idx)
        Xtr, Etr = X[tr_idx], E[tr_idx]
        Xte, Ete, PKte = X[te_idx], E[te_idx], PK[te_idx]
        dte = days[te_idx]

        for name, lag in (('persistence 24h', 1), ('persistence 168h', 7)):
            warn = np.array([np.maximum(loads[d - lag] - P, 0).sum() > 0 for d in dte])
            m = metrics(Ete, warn)
            for k in ('E_bo_sot', 'recall', 'bao_dong_gia'):
                acc[name][k].append(m[k])
            acc[name]['n_duong'] += m['n_duong']; acc[name]['n_ngay'] += m['n_ngay']

        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            qr = QuantileRegressor(quantile=Q_HIGH, alpha=1e-3, solver='highs').fit(Xtr, Etr)
        warn = qr.predict(Xte) > 0
        m = metrics(Ete, warn)
        nm = f'phan vi q={Q_HIGH}'
        for k in ('E_bo_sot', 'recall', 'bao_dong_gia'):
            acc[nm][k].append(m[k])
        acc[nm]['n_duong'] += m['n_duong']; acc[nm]['n_ngay'] += m['n_ngay']

        ytr = (Etr > 0).astype(int)
        nm = 'phan loai co trong so'
        if ytr.sum() >= 2 and (1 - ytr).sum() >= 2:
            clf = LogisticRegression(class_weight='balanced', max_iter=2000,
                                     C=1.0).fit(Xtr, ytr)
            ptr = clf.predict_proba(Xtr)[:, 1]
            best_thr, best_rec = 0.5, -1.0
            for thr in np.linspace(0.05, 0.95, 91):
                w = ptr > thr
                mm = metrics(Etr, w)
                if mm['bao_dong_gia'] <= FALSE_ALARM_CAP and mm['recall'] > best_rec:
                    best_rec, best_thr = mm['recall'], thr
            warn = clf.predict_proba(Xte)[:, 1] > best_thr
            m = metrics(Ete, warn)
            for k in ('E_bo_sot', 'recall', 'bao_dong_gia'):
                acc[nm][k].append(m[k])
            acc[nm]['n_duong'] += m['n_duong']; acc[nm]['n_ngay'] += m['n_ngay']

    print(f"\n{'mo hinh':24s} {'E bo sot':>10} {'recall':>8} {'bao dong gia':>13} {'duong':>7}")
    rows = []
    for name, a in acc.items():
        if not a['recall']:
            continue
        r = {'name': name, 'E_bo_sot': float(np.mean(a['E_bo_sot'])),
             'recall': float(np.mean(a['recall'])),
             'bao_dong_gia': float(np.mean(a['bao_dong_gia'])),
             'n_duong': a['n_duong'], 'n_ngay': a['n_ngay']}
        rows.append(r)
        print(f"{name:24s} {r['E_bo_sot']:10.2f} {r['recall']:8.2f} "
              f"{r['bao_dong_gia']:13.2f} {r['n_duong']:7d}")

    print(f"\n{'=' * 100}")
    ok = [r for r in rows if r['bao_dong_gia'] <= FALSE_ALARM_CAP]
    print(f"Bao dong gia <= {FALSE_ALARM_CAP}: {len(ok)}/{len(rows)} mo hinh")
    best = None
    if ok:
        mx = max(r['recall'] for r in ok)
        cand = [r for r in ok if r['recall'] >= mx - 1e-12]
        best = min(cand, key=lambda r: r['E_bo_sot'])
        print(f"Recall cao nhat = {mx:.2f} -> chon '{best['name']}' "
              f"(E bo sot {best['E_bo_sot']:.2f} kWh/ngay)")
        pers = next((r for r in rows if r['name'] == 'persistence 24h'), None)
        if pers and best['name'] != 'persistence 24h':
            print(f"So voi persistence 24h: recall {pers['recall']:.2f} -> {best['recall']:.2f}, "
                  f"E bo sot {pers['E_bo_sot']:.2f} -> {best['E_bo_sot']:.2f}")
        elif pers and best['name'] == 'persistence 24h':
            print("=> KHONG mo hinh nao vuot persistence 24h. Theo ke hoach: KHONG them forecast.")
    else:
        print("=> Khong mo hinh nao dat tran bao dong gia.")
    with open(os.path.join(OUT, 'forecast_dev2.json'), 'w', encoding='utf-8') as f:
        json.dump({'H_risk': H_RISK, 'n_fold': N_FOLD, 'false_alarm_cap': FALSE_ALARM_CAP,
                   'q_high': Q_HIGH, 'results': rows, 'chosen': best}, f, indent=2, default=float)
    print(f"\nDa luu -> {os.path.join(OUT, 'forecast_dev2.json')}")


if __name__ == '__main__':
    main()
