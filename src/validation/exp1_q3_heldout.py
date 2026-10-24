"""EXP1 Q3 — XAC NHAN NGOAI MAU: sai khac da do trung thuc co mang THONG TIN TANG THEM."""
import json
import os

import numpy as np

from src.experiments.exp1_residual import collect, OUT_DIR, BLOCK

HELD_OUT_DAYS = [46, 74, 105, 150, 166, 227, 258, 319]
SEED = 1000
N_BOOT = 2000


def ecdf_transform(train, test):
    """Dua `test` ve thang phan vi theo ECDF cua `train` (khong ro ri thu hang)."""
    xs = np.sort(np.asarray(train, dtype=float))
    q = np.searchsorted(xs, np.asarray(test, dtype=float), side='right') / max(len(xs), 1)
    return q


def fit_predict(Xtr, ytr, Xte):
    A = np.column_stack([Xtr, np.ones(len(Xtr))])
    beta, *_ = np.linalg.lstsq(A, ytr, rcond=None)
    return np.column_stack([Xte, np.ones(len(Xte))]) @ beta


def main():
    print(__doc__.split('===========================')[0].strip())
    print("\nTHIET KE DA DONG BANG (xem docstring). Bat dau thu thap du lieu MOI...\n")

    rows = [r for r in collect('reduced', HELD_OUT_DAYS, seed=SEED)
            if np.isfinite(r['dSoC_model2'])]
    eps = sorted({r['ep'] for r in rows})
    print(f"n = {len(rows)} buoc | {len(eps)} episode: {', '.join(eps)}")

    d = np.array([r['d'] for r in rows])
    clip = np.array([r['clip'] for r in rows])
    absa = np.array([r['abs_a'] for r in rows])
    y = np.array([r['dSoC_model2'] for r in rows])
    ep = np.array([r['ep'] for r in rows])

    pred_base, pred_ext, y_out, ep_out = [], [], [], []
    per_fold = []
    for e in eps:
        te, tr = (ep == e), (ep != e)
        if tr.sum() < 100 or te.sum() < 30:
            continue
        cols = {}
        for name, v in (('d', d), ('clip', clip), ('absa', absa), ('y', y)):
            cols[name] = (ecdf_transform(v[tr], v[tr]), ecdf_transform(v[tr], v[te]))
        Xb_tr = np.column_stack([cols['clip'][0], cols['absa'][0]])
        Xb_te = np.column_stack([cols['clip'][1], cols['absa'][1]])
        Xe_tr = np.column_stack([Xb_tr, cols['d'][0]])
        Xe_te = np.column_stack([Xb_te, cols['d'][1]])
        pb = fit_predict(Xb_tr, cols['y'][0], Xb_te)
        pe = fit_predict(Xe_tr, cols['y'][0], Xe_te)
        yt = cols['y'][1]
        ss = np.sum((yt - yt.mean()) ** 2)
        r2b = 1 - np.sum((yt - pb) ** 2) / ss if ss > 0 else np.nan
        r2e = 1 - np.sum((yt - pe) ** 2) / ss if ss > 0 else np.nan
        per_fold.append((e, int(te.sum()), r2b, r2e))
        pred_base.append(pb); pred_ext.append(pe); y_out.append(yt); ep_out.append(ep[te])

    pb = np.concatenate(pred_base); pe = np.concatenate(pred_ext)
    yo = np.concatenate(y_out); eo = np.concatenate(ep_out)

    def r2(pred, idx=None):
        i = slice(None) if idx is None else idx
        yy = yo[i]
        ss = np.sum((yy - yy.mean()) ** 2)
        return 1 - np.sum((yy - pred[i]) ** 2) / ss if ss > 0 else np.nan

    r2_b, r2_e = r2(pb), r2(pe)
    print(f"\n{'episode giu lai':>18} {'n':>6} {'R2 nen':>9} {'R2 mo rong':>12} {'dR2':>9}")
    for e, n, a, b in per_fold:
        print(f"{e:>18} {n:6d} {a:9.3f} {b:12.3f} {b-a:+9.3f}")
    print(f"{'GOP':>18} {len(yo):6d} {r2_b:9.3f} {r2_e:12.3f} {r2_e-r2_b:+9.3f}")

    rng = np.random.default_rng(0)
    n = len(yo)
    starts = np.array([i for i in range(n - BLOCK) if eo[i] == eo[i + BLOCK - 1]])
    n_blocks = max(1, n // BLOCK)
    vals = []
    for _ in range(N_BOOT):
        s = rng.choice(starts, size=n_blocks, replace=True)
        idx = (s[:, None] + np.arange(BLOCK)[None, :]).ravel()
        vals.append(r2(pe, idx) - r2(pb, idx))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    ok = bool(r2_e - r2_b > 0 and lo > 0)
    print(f"\ndR2 = {r2_e - r2_b:+.4f}   CI95 block bootstrap [{lo:+.4f}, {hi:+.4f}]")
    print(f"Tieu chi (dat truoc khi chay): dR2 > 0 VA can duoi CI95 > 0  ->  "
          f"{'XAC NHAN Q3' if ok else 'CHUA XAC NHAN Q3'}")

    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, 'exp1_q3_heldout.json')
    with open(path, 'w') as f:
        json.dump({'days': HELD_OUT_DAYS, 'seed': SEED, 'n': int(n),
                   'per_fold': [{'episode': e, 'n': n_, 'r2_base': a, 'r2_ext': b}
                                for e, n_, a, b in per_fold],
                   'r2_base': float(r2_b), 'r2_ext': float(r2_e),
                   'delta_r2': float(r2_e - r2_b), 'ci95': [float(lo), float(hi)],
                   'confirmed': ok}, f, indent=2, default=float)
    print(f"Da luu -> {path}")


if __name__ == '__main__':
    main()
