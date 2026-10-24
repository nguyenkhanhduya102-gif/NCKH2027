"""THI NGHIEM 1 — kiem chung SAI KHAC DA DO TRUNG THUC (multi-fidelity discrepancy)."""
import os
import sys
import json
import argparse

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.environment.pcm_env import PCMStorageEnv
from src.agents.env_config import make_train_env_config
from src.surrogates.residual import mushiness

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))), 'results')
OUT_DIR = os.path.join(RESULTS_DIR, 'exp1_residual')

AUC_MIN = 0.90
RHO_STATE_MIN = 0.50
RHO_STATE_CI_MIN = 0.30
RHO_CLIP_MAX = 0.30
RHO_PARTIAL_MIN = 0.40
LAG_STEPS = (0, 1, 5, 15, 30)
BLOCK = 60


def excitation_policy(rng):
    state = {'phase': 0, 'left': 0, 'amp': 0.0}

    def act(env, obs, info):
        if state['left'] <= 0:
            state['left'] = int(rng.integers(15, 90))
            state['amp'] = float(rng.uniform(0.3, 1.0)) * (1 if state['phase'] else -1)
            state['phase'] = 1 - state['phase']
        state['left'] -= 1
        return state['amp']
    return act


def classify(f_nodes, tol=0.02):
    """DONG NHAT (solid/liquid) vs CO MAT PHA. Nguong theo phan pha trung binh cua ca o."""
    mf = float(np.mean(f_nodes))
    if mf <= tol:
        return 'solid'
    if mf >= 1.0 - tol:
        return 'liquid'
    return 'front'


def collect(residual_source, days, seed=0, model2=None):
    """Thu thap mau PHU CA BA CHE DO."""
    cfg = make_train_env_config(physics_weight=1.0, safety_projection=False,
                                domain_randomization=False)
    cfg['residual_source'] = residual_source
    if model2 is not None:
        cfg['residual_model'] = model2
    cfg['frame_stack'] = 1

    runs = [(d, 'random', excitation_policy(np.random.default_rng(seed + d)), f'rand{d}')
            for d in days]
    runs += [(days[0], 0.02, lambda *_: -1.0, 'cycle_charge'),
             (days[0], 0.98, lambda *_: 1.0, 'cycle_discharge')]

    rows = []
    for day, soc0, policy, ep in runs:
        env = PCMStorageEnv(config=dict(cfg))
        obs, info = env.reset(seed=day, options={'day': day, 'SoC_init': soc0})
        done = False
        while not done:
            f_before = env.pcm.phase_fraction.copy()
            a = policy(env, obs, info)
            obs, _r, term, trunc, info = env.step(np.array([a]))
            done = term or trunc
            res = info.get('residual')
            if res is None:
                continue
            P_dir = env.P_discharge_max if a > 0 else env.P_charge_max
            clip = max(0.0, abs(a) * P_dir - env.last_P_thermal) / max(P_dir, 1e-9)
            rows.append({
                'ep': ep, 'day': day,
                'mean_f': float(np.mean(f_before)),
                'm_bar': float(np.mean(mushiness(f_before))),
                'g_mushy': float(np.mean((f_before > 1e-3) & (f_before < 1 - 1e-3))),
                'regime': classify(f_before),
                'd': abs(float(res['r_hat'])),
                'lam_eff': float(res['lam_eff']),
                'abs_a': abs(float(a)),
                'clip': float(clip),
                'dSoC_model2': (float(abs(info['SoC'] - res['SoC_model2']))
                                if np.isfinite(res.get('SoC_model2', np.nan)) else float('nan')),
            })
    return rows


def auc(pos, neg):
    """AUC = P(d_front > d_pure), tinh bang thong ke hang Mann-Whitney."""
    from scipy import stats as sps
    if not len(pos) or not len(neg):
        return float('nan')
    u = sps.mannwhitneyu(pos, neg, alternative='greater').statistic
    return float(u / (len(pos) * len(neg)))


def cliffs_delta(pos, neg):
    return float(2.0 * auc(pos, neg) - 1.0)


def block_ci(rows, fn, n_boot=2000, block=BLOCK, seed=0, alpha=5.0):
    """Moving block bootstrap trong pham vi tung episode."""
    rng = np.random.default_rng(seed)
    ep = np.array([r['ep'] for r in rows])
    n = len(rows)
    starts = np.array([i for i in range(n - block) if ep[i] == ep[i + block - 1]])
    if starts.size == 0:
        return (float('nan'), float('nan'))
    n_blocks = max(1, n // block)
    vals = []
    for _ in range(n_boot):
        s = rng.choice(starts, size=n_blocks, replace=True)
        idx = (s[:, None] + np.arange(block)[None, :]).ravel()
        v = fn([rows[i] for i in idx])
        if np.isfinite(v):
            vals.append(v)
    if not vals:
        return (float('nan'), float('nan'))
    return (float(np.percentile(vals, alpha / 2)), float(np.percentile(vals, 100 - alpha / 2)))


def analyse(rows, label):
    from scipy import stats as sps
    if not rows:
        return {'label': label, 'error': 'khong co du lieu'}

    d = np.array([r['d'] for r in rows])
    reg = np.array([r['regime'] for r in rows])
    ep = np.array([r['ep'] for r in rows])
    clip = np.array([r['clip'] for r in rows])
    absa = np.array([r['abs_a'] for r in rows])
    dsoc = np.array([r['dSoC_model2'] for r in rows])

    front, pure = d[reg == 'front'], d[np.isin(reg, ('solid', 'liquid'))]
    a1 = auc(front, pure)
    delta = cliffs_delta(front, pure)
    a1_ci = block_ci(rows, lambda rs: auc(
        np.array([r['d'] for r in rs if r['regime'] == 'front']),
        np.array([r['d'] for r in rs if r['regime'] in ('solid', 'liquid')])))

    lags = {}
    if np.isfinite(dsoc).any():
        for h in LAG_STEPS:
            ok = np.array([i for i in range(len(rows) - h) if ep[i] == ep[i + h]])
            if ok.size > 10:
                lags[h] = float(sps.spearmanr(d[ok], dsoc[ok + h])[0])
    rho_state = lags.get(0, float('nan'))
    rho_state_ci = block_ci(rows, lambda rs: float(sps.spearmanr(
        [r['d'] for r in rs], [r['dSoC_model2'] for r in rs])[0])) if lags else (float('nan'),) * 2

    rho_clip = float(sps.spearmanr(clip, d)[0]) if np.std(clip) > 1e-12 else 0.0
    rho_absa = float(sps.spearmanr(absa, d)[0]) if np.std(absa) > 1e-12 else 0.0

    def partial(x, y, controls):
        """Tuong quan rieng phan tren HANG: hoi quy tuyen tinh hang cua x va y theo controls."""
        rk = lambda v: sps.rankdata(v)
        Z = np.column_stack([rk(c) for c in controls] + [np.ones(len(x))])
        rx = rk(x) - Z @ np.linalg.lstsq(Z, rk(x), rcond=None)[0]
        ry = rk(y) - Z @ np.linalg.lstsq(Z, rk(y), rcond=None)[0]
        if np.std(rx) < 1e-12 or np.std(ry) < 1e-12:
            return float('nan')
        return float(np.corrcoef(rx, ry)[0, 1])

    rho_partial = partial(d, dsoc, [clip, absa]) if np.isfinite(dsoc).any() else float('nan')

    applicable = bool(np.isfinite(dsoc).any())

    q1 = bool(np.isfinite(a1) and a1 >= AUC_MIN)
    q2 = bool(np.isfinite(rho_state) and rho_state >= RHO_STATE_MIN
              and np.isfinite(rho_state_ci[0]) and rho_state_ci[0] > RHO_STATE_CI_MIN)
    if not applicable:
        q3_status = 'n/a'
    elif abs(rho_clip) < RHO_CLIP_MAX and np.isfinite(rho_partial) and rho_partial >= RHO_PARTIAL_MIN:
        q3_status = 'pass'
    elif np.isfinite(rho_partial) and rho_partial >= RHO_PARTIAL_MIN:
        q3_status = 'inconclusive'
    else:
        q3_status = 'fail'
    q3 = q3_status == 'pass'

    return {
        'label': label, 'n_samples': int(d.size),
        'n_by_regime': {str(k): int((reg == k).sum()) for k in sorted(set(reg))},
        'median_by_regime': {str(k): float(np.median(d[reg == k])) for k in sorted(set(reg))},
        'Q1_auc_front_vs_pure': a1, 'Q1_auc_ci95': list(a1_ci), 'Q1_cliffs_delta': delta,
        'Q2_rho_state_error': rho_state, 'Q2_rho_ci95': list(rho_state_ci), 'Q2_lags': lags,
        'Q3_rho_clip': rho_clip, 'Q3_rho_abs_action': rho_absa,
        'Q3_rho_partial_given_clip_and_action': rho_partial,
        'Q2_Q3_applicable': applicable,
        'Q1_pass': q1, 'Q2_pass': (q2 if applicable else None),
        'Q3_status': q3_status, 'Q3_pass': (q3 if applicable else None),
        'pass': bool(q1 and q2 and q3) if applicable else None,
        'verdict': (
            (f"KHONG AP DUNG Q2/Q3 (khong co mo hinh thu hai) — Q1 "
             f"{'DAT' if q1 else 'KHONG DAT'}, rho(clip) = {rho_clip:+.3f}")
            if not applicable else
            'DAT' if (q1 and q2 and q3) else
            ('Q1/Q2 DAT, Q3 CHUA KET LUAN — can xac nhan ngoai mau'
             if (q1 and q2 and q3_status == 'inconclusive') else 'KHONG DAT')),
    }


def main():
    ap = argparse.ArgumentParser(description='Thi nghiem 1: sai khac da do trung thuc')
    ap.add_argument('--days', type=int, nargs='+', default=[7, 20, 141, 233])
    ap.add_argument('--with-lstm', action='store_true')
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    print('=' * 84)
    print('THI NGHIEM 1 — SAI KHAC DA DO TRUNG THUC, DIEU BIEN THEO TRANG THAI PHA')
    print('=' * 84)
    print(f'Nguong: AUC >= {AUC_MIN} | rho(state) >= {RHO_STATE_MIN} (can duoi CI95 > {RHO_STATE_CI_MIN})'
          f' | |rho(clip)| < {RHO_CLIP_MAX} | rho rieng phan >= {RHO_PARTIAL_MIN}\n')

    out = {'days': args.days,
           'criteria': {'auc_min': AUC_MIN, 'rho_state_min': RHO_STATE_MIN,
                        'rho_state_ci_min': RHO_STATE_CI_MIN, 'rho_clip_max': RHO_CLIP_MAX,
                        'rho_partial_min': RHO_PARTIAL_MIN, 'block': BLOCK},
           'sources': {}}

    sources = [('reduced', 'ReducedTwin — sai khac da do trung thuc'),
               ('command', 'Lenh vs thuc te (doi chung, dinh nghia cu)')]
    if args.with_lstm:
        from src.agents.surrogate_rl_agent import SurrogateRLAgent
        sa = SurrogateRLAgent(kind='lstm', n_collect_episodes=6, fit_iters=1500)
        sa.build_surrogate(verbose=True)
        sources.insert(1, ('surrogate', 'LSTM du lieu-thuan'))
        lstm_model = sa.surrogate
    else:
        lstm_model = None

    for kind, label in sources:
        print(f'--- Nguon: {label}')
        rows = collect(kind, args.days, model2=(lstm_model if kind == 'surrogate' else None))
        res = analyse(rows, label)
        out['sources'][kind] = res
        print(f"    n = {res['n_samples']} buoc | che do: {res['n_by_regime']}")
        print(f"    median theo che do: "
              + ", ".join(f"{k}={v:.4f}" for k, v in res['median_by_regime'].items()))
        print(f"    Q1 AUC(front vs pure) = {res['Q1_auc_front_vs_pure']:.3f} "
              f"CI95 [{res['Q1_auc_ci95'][0]:.3f}, {res['Q1_auc_ci95'][1]:.3f}] "
              f"| Cliff delta {res['Q1_cliffs_delta']:+.3f}   {'OK' if res['Q1_pass'] else 'X'}")
        if not res['Q2_Q3_applicable']:
            print("    Q2, Q3 KHONG AP DUNG: nguon nay khong co mo hinh thu hai nen khong co "
                  "sai so trang thai de doi chieu.")
            print(f"    Q3 rho(clip)={res['Q3_rho_clip']:+.3f}, "
                  f"rho(|a|)={res['Q3_rho_abs_action']:+.3f}   [tinh duoc, khong can mo hinh 2]")
        else:
            print(f"    Q2 rho(d, |dSoC|)     = {res['Q2_rho_state_error']:.3f} "
                  f"CI95 [{res['Q2_rho_ci95'][0]:.3f}, {res['Q2_rho_ci95'][1]:.3f}] "
                  f"| tre: {', '.join(f'h={h}:{v:+.2f}' for h, v in res['Q2_lags'].items())}"
                  f"   {'OK' if res['Q2_pass'] else 'X'}")
            print(f"    Q3 rho(clip)={res['Q3_rho_clip']:+.3f}, "
                  f"rho(|a|)={res['Q3_rho_abs_action']:+.3f}, "
                  f"rieng phan={res['Q3_rho_partial_given_clip_and_action']:+.3f}"
                  f"   [{res['Q3_status']}]")
        print(f"    => {res['verdict']}\n")

    path = os.path.join(OUT_DIR, 'exp1_residual.json')
    with open(path, 'w') as f:
        json.dump(out, f, indent=2, default=float)
    print(f'Da luu -> {path}')


if __name__ == '__main__':
    main()
