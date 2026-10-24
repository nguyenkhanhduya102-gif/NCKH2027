"""PHAT TRIEN MO HINH DU BAO TAI — quy trinh."""
import csv
import json
import os

import numpy as np

from src.evaluate import EVAL_DAYS, SERVICE_TUNING_DAYS, RESULTS_DIR, BASE_CONFIG
from src.environment.price_load import generate_cooling_loads, generate_price_load_data

OUT = os.path.join(RESULTS_DIR, 'forecast_dev')
HORIZON_H = 14
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EPLUS_RAW = os.path.join(_ROOT, 'data', 'eplus', '_run', 'hotel_large', 'hanoi', 'eplusout.csv')
T_COL = 'Environment:Site Outdoor Air Drybulb Temperature [C](Hourly)'


def load_data():
    """Tai lanh (365, 24), nhiet do ngoai (365, 24), thu trong tuan (365,)."""
    loads, _ = generate_cooling_loads('hanoi', n_days=365)
    _p, _l, wd = generate_price_load_data(n_days=365)
    with open(EPLUS_RAW, newline='', encoding='utf-8', errors='replace') as f:
        rd = csv.reader(f)
        hdr = next(rd)
        j = hdr.index(T_COL)
        T = np.array([float(r[j]) for r in rd if len(r) > j])
    return loads, T[:8760].reshape(365, 24), np.asarray(wd, dtype=int)


def dev_days():
    """Tap phat trien: loai HOAN TOAN ngay danh gia va ngay tuning trong so."""
    excl = set(EVAL_DAYS) | set(SERVICE_TUNING_DAYS)
    return np.array([d for d in range(7, 364) if d not in excl]), excl


def ridge_fit(X, y, lam=10.0):
    Xb = np.column_stack([X, np.ones(len(X))])
    return np.linalg.solve(Xb.T @ Xb + lam * np.eye(Xb.shape[1]), Xb.T @ y)


def features(loads, T, wd, d, h):
    """Dac trung NHAN QUA tai (ngay d, gio h) — chi du lieu den HET gio h, khong co tuong lai."""
    ang = 2 * np.pi * h / 24.0
    doy = 2 * np.pi * d / 365.0
    return [
        loads[d - 1, h],
        loads[d - 7, h],
        loads[d, h],
        loads[d - 1].max(),
        T[d, h],
        T[d - 1, h],
        T[d - 1].max(),
        np.sin(ang), np.cos(ang), np.sin(doy), np.cos(doy),
        1.0 if wd[d] == 6 else 0.0,
    ]


def ahead(d, h, k):
    """Toa do (ngay, gio) cua thoi diem h + k gio sau."""
    return d + (h + k) // 24, (h + k) % 24


def build(days, loads, T, wd, lead):
    X, y = [], []
    for d in days:
        for h in range(24):
            dd, hh = ahead(d, h, lead)
            if dd >= 365:
                continue
            X.append(features(loads, T, wd, d, h))
            y.append(loads[dd, hh])
    return np.array(X), np.array(y)


def score(name, pred, days, loads, P):
    """Cham bang dung nhiem vu dieu khien. `pred(d, h, k)` = du bao tai o h + k gio sau."""
    errs, ov_t_list, ov_p_list, miss_E, peak_err = [], [], [], [], []
    for d in days:
        if d + 1 >= 365:
            continue
        yhat = np.array([pred(d, 0, k) for k in range(1, HORIZON_H + 1)])
        idx = [ahead(d, 0, k) for k in range(1, HORIZON_H + 1)]
        ytrue = np.array([loads[a, b] for a, b in idx])
        errs.append(yhat - ytrue)
        ov_t = float(np.maximum(ytrue - P, 0).sum())
        ov_p = float(np.maximum(yhat - P, 0).sum())
        ov_t_list.append(ov_t > 0)
        ov_p_list.append(ov_p > 0)
        if ov_t > 0:
            miss_E.append(max(0.0, ov_t - ov_p))
        peak_err.append(yhat.max() - ytrue.max())
    e = np.concatenate(errs)
    ot, op = np.array(ov_t_list), np.array(ov_p_list)
    tp, fn = int((ot & op).sum()), int((ot & ~op).sum())
    fp, tn = int((~ot & op).sum()), int((~ot & ~op).sum())
    return {
        'name': name,
        'MAE': float(np.abs(e).mean()), 'RMSE': float(np.sqrt((e ** 2).mean())),
        'recall_qua_tai': tp / max(tp + fn, 1),
        'bao_dong_gia': fp / max(fp + tn, 1),
        'E_qua_tai_bo_sot_kWh': float(np.mean(miss_E)) if miss_E else 0.0,
        'MAE_dinh_tai': float(np.abs(peak_err).mean()),
        'n_ngay_qua_tai': tp + fn, 'n_ngay': len(ot),
    }


def main():
    os.makedirs(OUT, exist_ok=True)
    loads, T, wd = load_data()
    days, excl = dev_days()
    P = BASE_CONFIG['P_chiller_max']
    cut = int(0.7 * len(days))
    tr, te = days[:cut], days[cut:]
    print('=' * 100)
    print(f'PHAT TRIEN DU BAO TAI — chan troi {HORIZON_H} gio, tran chiller {P:.0f} kW')
    print(f'Tap phat trien {len(days)} ngay (da loai {len(excl)} ngay danh gia + tuning): '
          f'huan luyen {len(tr)}, kiem tra {len(te)} — chia theo THOI GIAN')
    print('=' * 100)

    W = {k: ridge_fit(*build(tr, loads, T, wd, k)) for k in range(1, HORIZON_H + 1)}

    def reg(d, h, k):
        x = np.array([features(loads, T, wd, d, h) + [1.0]])
        return float(x @ W[k])

    models = {
        'persistence 24h': lambda d, h, k: float(loads[ahead(d, h, k)[0] - 1, ahead(d, h, k)[1]]),
        'persistence 168h': lambda d, h, k: float(loads[ahead(d, h, k)[0] - 7, ahead(d, h, k)[1]]),
        'hoi quy nhan qua': reg,
    }
    rows = [score(n, f, te, loads, P) for n, f in models.items()]
    print(f"\n{'mo hinh':20s} {'MAE':>7} {'RMSE':>7} {'recall':>7} {'bao dong gia':>13} "
          f"{'E bo sot':>10} {'MAE dinh':>9}")
    for r in rows:
        print(f"{r['name']:20s} {r['MAE']:7.1f} {r['RMSE']:7.1f} {r['recall_qua_tai']:7.2f} "
              f"{r['bao_dong_gia']:13.2f} {r['E_qua_tai_bo_sot_kWh']:10.1f} "
              f"{r['MAE_dinh_tai']:9.1f}")
    print(f"\n  tap kiem tra: {rows[0]['n_ngay']} ngay, trong do {rows[0]['n_ngay_qua_tai']} "
          f"ngay co qua tai")
    with open(os.path.join(OUT, 'forecast_dev.json'), 'w', encoding='utf-8') as f:
        json.dump({'horizon_h': HORIZON_H, 'n_dev_days': len(days), 'n_train': len(tr),
                   'n_test': len(te), 'excluded': sorted(excl), 'results': rows},
                  f, indent=2, default=float)
    print(f"\nDa luu -> {os.path.join(OUT, 'forecast_dev.json')}")


if __name__ == '__main__':
    main()
