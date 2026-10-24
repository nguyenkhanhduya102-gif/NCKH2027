"""Du lieu P2: chon ngay tap kiem MOI, sinh trang thai + R1 bang NGUYEN ma P1, trich dac trung theo nhom G0-G5."""
import gzip
import json
import os
import time

import numpy as np

from src.digital_twin.pcm_model import PCMModel
from src.evaluate import EVAL_DAYS, SERVICE_TUNING_DAYS

from phys.p1_sop import config as P1
from phys.p1_sop.reference import delta_T, r1_power

from . import config as C


def days_test():
    excl = set(EVAL_DAYS) | set(SERVICE_TUNING_DAYS)
    pool = [d for d in range(365) if d not in excl]
    rng = np.random.default_rng(np.random.SeedSequence([C.TEST_DAY_SEED, 2]))
    return sorted(int(d) for d in rng.choice(pool, size=C.N_DAYS_TEST, replace=False))


def _load_json(path):
    if os.path.exists(path):
        return json.load(open(path, encoding='utf-8'))
    with gzip.open(path + '.gz', 'rt', encoding='utf-8') as fp:
        return json.load(fp)


def load_split(split):
    """Tra ve (meta trang thai, H, T, melting, reference) cho 'dev' (cua P1) hoac 'test' (cua P2)."""
    d = C.P1_DEV_DIR if split == 'dev' else os.path.join(C.OUT_DIR, 'test')
    meta = _load_json(os.path.join(d, 'states.json'))
    ref = _load_json(os.path.join(d, 'reference.json'))
    z = np.load(os.path.join(d, 'states.npz'))
    if split == 'dev':
        meta['_data_check'] = P1.check_data_fp(meta, 'P1 states dev')
        ref['_data_check'] = P1.check_data_fp(ref, 'P1 reference dev')
    else:
        for x, w in ((meta, 'states'), (ref, 'reference')):
            if x.get('p2_data_fingerprint') != C.data_fingerprint():
                raise SystemExit(f"TU CHOI: {w} tap kiem P2 co dau tay du lieu {x.get('p2_data_fingerprint')} != {C.data_fingerprint()}")
    return meta, z['H'], z['T'], z['melting'], ref


def gen_states():
    from phys.p1_sop.states import rollout
    g = C.require_frozen_src()
    out = os.path.join(C.OUT_DIR, 'test')
    os.makedirs(out, exist_ok=True)
    days, t0 = days_test(), time.time()
    allrec, Hs, Ts, Ms = [], [], [], []
    for p in P1.POLICIES:
        recs, H, T, M = rollout(p, C.LOAD_TEST, days)
        allrec += recs; Hs.append(H); Ts.append(T); Ms.append(M)
        print(f'  {C.LOAD_TEST} {p:14s} {len(recs):5d} anh chup ({time.time() - t0:.0f} s)', flush=True)
    for i, r in enumerate(allrec):
        r['state_id'] = i
    np.savez_compressed(os.path.join(out, 'states.npz'), H=np.concatenate(Hs), T=np.concatenate(Ts), melting=np.concatenate(Ms))
    json.dump({'split': 'p2_test', 'load': C.LOAD_TEST, 'days': days, 'policies': list(P1.POLICIES), 'n_states': len(allrec),
               'p2_data_fingerprint': C.data_fingerprint(), 'p1_data_fingerprint': P1.data_fingerprint(), **g, 'records': allrec},
              open(os.path.join(out, 'states.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(f'Ghi {len(allrec)} trang thai -> results/phys/P2/test')


def run_reference():
    g = C.require_frozen_src()
    meta, H, T, M, _ = None, None, None, None, None
    d = os.path.join(C.OUT_DIR, 'test')
    meta = json.load(open(os.path.join(d, 'states.json'), encoding='utf-8'))
    if meta['p2_data_fingerprint'] != C.data_fingerprint():
        raise SystemExit('TU CHOI: trang thai tap kiem P2 sinh voi dau tay du lieu khac')
    z = np.load(os.path.join(d, 'states.npz'))
    H, T, M = z['H'], z['T'], z['melting']
    rows, t0 = [], time.time()
    for i, rec in enumerate(meta['records']):
        for direction in ('dis', 'chg'):
            dT = delta_T(T[i], direction)
            pp = rec['P_pred_dis'] if direction == 'dis' else rec['P_pred_chg']
            for h in C.H_F_P2:
                r = r1_power(H[i], M[i], direction, h)
                rows.append({'state_id': rec['state_id'], 'policy': rec['policy'], 'load': rec['load'], 'day': rec['day'],
                             'direction': direction, 'h_f': h, 'dT': dT, 'P_pred': pp, 'P_true': r['P_true'],
                             'g4': r['g4_imbalance']})
        if (i + 1) % 100 == 0:
            print(f'  {i + 1}/{len(meta["records"])} trang thai ({time.time() - t0:.0f} s)', flush=True)
    json.dump({'split': 'p2_test', 'p2_data_fingerprint': C.data_fingerprint(), **g, 'rows': rows},
              open(os.path.join(d, 'reference.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(f'Ghi {len(rows)} dong -> results/phys/P2/test/reference.json')


_PCM = PCMModel(length=P1.CELL, n_nodes=P1.N_COARSE, material='water')


def state_features(rec, H30, T30, mel30):
    mel = np.asarray(mel30, dtype=bool)
    f = _PCM._get_phase_fraction(np.asarray(H30, dtype=float), np.where(mel, _PCM.T_melt, _PCM.T_freeze))
    mushy = (f > 0.0) & (f < 1.0)
    xf = rec.get('front_mm', float('nan'))
    xf = float('nan') if xf is None else float(xf)
    return {'soc': float(rec['soc']), 'T_hx': float(np.mean(T30[:P1.N_HX])), 'T_wall': float(T30[0]),
            'f_wall': float(f[0]), 'f_hx': float(np.mean(f[:P1.N_HX])), 'n_mushy': int(mushy.sum()),
            'n_mushy_hx': int(mushy[:P1.N_HX].sum()), 'front_mm_f': (xf if np.isfinite(xf) else -1.0),
            'front_nan': float(not np.isfinite(xf)), 'front_gan': float(rec.get('front_class') == 'gan'),
            'melt_frac_hx': float(np.mean(mel[:P1.N_HX])), 'hours_since_rev': float(min(rec['hours_since_rev'], 99.0)),
            'last_dir': float(rec['last_dir'])}


def table(split, h_f=C.H_F_MAIN):
    """Bang dong = (trang thai, chieu) o mot h_f: dac trung + SoP (R1) + co lop (b) + co SoP < P_max."""
    meta, H, T, M, ref = load_split(split)
    recs = meta['records']
    feats = [state_features(r, H[i], T[i], M[i]) for i, r in enumerate(recs)]
    out = []
    for r in ref['rows']:
        if r['h_f'] != h_f:
            continue
        s = recs[r['state_id']]
        d = r['direction']
        out.append({**feats[r['state_id']], 'state_id': r['state_id'], 'policy': s['policy'], 'load': s['load'],
                    'day': s['day'], 'direction': d, 'SoP': float(r['P_true']), 'P_pred': float(r['P_pred']),
                    'bind': bool(r['P_pred'] < C.BIND_FACTOR * C.P_MAX[d]), 'chan': bool(r['P_true'] < C.P_MAX[d])})
    return out, {'split': split, 'h_f': h_f, 'states_check': meta.get('_data_check'), 'n_rows': len(out)}
