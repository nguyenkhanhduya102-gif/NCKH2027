"""Cong 3 v3 — O1 (do qua cam bien + UKF) co bo sung thong tin ngoai O0 khong."""
import json
import os
import subprocess
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from src.evaluate import EVAL_DAYS, SERVICE_TUNING_DAYS, make_env, make_model_policy, make_mpc_policy, make_rulebased_policy
from src.estimation.estimator import PhaseStateEstimator, nominal_from_env
from src.estimation.sensors import SensorSuite
from src.validation.v3_gate1_estimator import load_rrep

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, 'results', 'v3', 'offline', 'offline_gate.json')
DAY_STRIDE = 8
FIT_FRAC = 0.6
CELLS = ('rl_thuan', 'projection_only', 'pcrl_full')
CKPT_SEEDS = (0, 1, 2, 3, 4)
V1_DIR = os.path.join(ROOT, 'results', 'exp2_ablation')
V2_DIR = os.path.join(ROOT, 'results', 'v2', 'exp2_ablation')
SETS = ('O0', 'O1a', 'O1b', 'O1c')
MIN_MUSHY_GAIN = 0.20
NODES = (0, 3, 5)


def day_split():
    allowed = [d for d in range(365) if d not in EVAL_DAYS and d not in SERVICE_TUNING_DAYS]
    pool = allowed[::DAY_STRIDE]
    k = int(round(FIT_FRAC * len(pool)))
    return pool[:k], pool[k:]


def policies(split):
    """Sinh TUNG chinh sach mot (nap checkpoint khi can, giai phong sau khi dung) — tranh nap 15 agent SAC cung luc (~300 MB moi."""
    import gc
    from src.agents.pcrl_agent import PCRLAgent
    yield ('RuleBased', make_rulebased_policy(), False) if split == 'fit' else ('MPC', make_mpc_policy(), False)
    base, ver = (V1_DIR, 'v1') if split == 'fit' else (V2_DIR, 'v2')
    for c in CELLS:
        for s in CKPT_SEEDS:
            d = os.path.join(base, f'{c}_seed{s}')
            cfg = PCRLAgent.load_train_config(os.path.join(d, 'model.zip')) or {}
            ag = PCRLAgent(algorithm=cfg.get('algorithm', 'SAC'), physics_weight=cfg.get('physics_weight', 0.0),
                           safety_projection=bool(cfg.get('safety_projection', c != 'rl_thuan')), version=ver)
            ag.load(os.path.join(d, 'model.zip'), os.path.join(d, 'vec_normalize.pkl'))
            try:
                ag.model.replay_buffer = None
            except Exception:
                pass
            yield (f'{ver}_{c}_s{s}', make_model_policy(ag.model, ag.vec_env), ag.safety_projection)
            del ag
            gc.collect()


def rollout(pname, act, safety, days, pidx, rrep):
    env = make_env(safety=safety)
    nom = nominal_from_env(env)
    rows = []
    for day in days:
        rng = np.random.default_rng(np.random.SeedSequence([day, 0x50C]))
        obs, info = env.reset(seed=day, options={'day': day, 'SoC_init': float(rng.uniform(0.05, 0.95))})
        sens = SensorSuite(int(np.random.SeedSequence([pidx, day]).generate_state(1)[0]))
        est = PhaseStateEstimator(nom, sensor_nodes=tuple(sens.nodes), R_diag=sens.nominal_R_diag(0.0) + rrep,
                                  cfg={'meas_model': 'interp'})
        est.reset(0.5)
        y = sens.read_pcm(env.pcm.T[list(sens.nodes)])
        est.observe(y)
        done = False
        while not done:
            a = float(np.clip(act(env, obs, info), -1, 1))
            qc, qd = env.Q_charge_J, env.Q_discharge_J
            obs, _, te, tr, info = env.step(np.array([a]))
            done = te or tr
            P = ((env.Q_discharge_J - qd) - (env.Q_charge_J - qc)) / env.dt / 1000.0
            y = sens.read_pcm(env.pcm.T[list(sens.nodes)])
            est.step(y, sens.read_power(P), env.dt)
            f = est.features()
            raw = env._compute_raw_obs()
            o0 = [f['SoC'], f['T_avg'], y[0], raw[3], raw[4], raw[5], raw[6], raw[7], raw[8],
                  sens.read_zone(env.zone.T_zone) - env.zone.T_set, f['m_bar'], raw[11]]
            Ts = y[[list(sens.nodes).index(n) for n in NODES]]
            o1a = [Ts[0], Ts[1], Ts[2], Ts[1] - Ts[0], Ts[2] - Ts[1]]
            o1b = [float(env._o1_dir), env._o1_since * env.dt / 3600.0]
            o1c = [f['P_phys_dis'] / env.P_discharge_max, f['P_phys_chg'] / env.P_charge_max]
            dis, chg, cold = env._projection_limits()
            a_lo, a_hi = (0.0 if cold else -min(1.0, chg)), min(1.0, dis)
            fr = env.pcm.phase_fraction[:env.n_hx]
            rows.append(o0 + o1a + o1b + o1c + [env.P_phys_max('discharge'), env.P_phys_max('charge'), a_lo, a_hi,
                                                float(np.any((fr > 0) & (fr < 1)))])
    return np.array(rows)


COLS = {'O0': slice(0, 12), 'O1a': slice(0, 17), 'O1b': slice(0, 19), 'O1c': slice(0, 21)}
Y = {'P_dis': 21, 'P_chg': 22, 'a_lo': 23, 'a_hi': 24}
MUSHY = 25


def metrics(pred, true, mushy, pmax=None):
    e = pred - true
    out = {'R2': float(1 - np.sum(e ** 2) / max(np.sum((true - true.mean()) ** 2), 1e-12)),
           'MAE': float(np.mean(np.abs(e))), 'RMSE': float(np.sqrt(np.mean(e ** 2))),
           'RMSE_mat_pha': float(np.sqrt(np.mean(e[mushy] ** 2))) if mushy.any() else None}
    if pmax is not None:
        out['ty_le_qua_cao'] = float(np.mean(pred > true + 0.01 * pmax))
        out['P95_vuot_tran'] = float(np.percentile(np.maximum(0.0, pred - true), 95))
    return out


def main():
    git = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(['git', 'status', '--porcelain', '--', 'src'], cwd=ROOT, capture_output=True,
                                text=True).stdout.strip())
    fit_days, hold_days = day_split()
    rrep = load_rrep()
    t0 = time.time()
    data = {}
    for split, days in (('fit', fit_days), ('hold', hold_days)):
        parts = []
        for i, (name, act, safety) in enumerate(policies(split)):
            parts.append(rollout(name, act, safety, days, i + (0 if split == 'fit' else 100), rrep))
            print(f'  {split} {name}: {len(parts[-1])} buoc ({time.time() - t0:.0f}s)', flush=True)
        data[split] = np.vstack(parts)
    Xf, Xh = data['fit'], data['hold']
    mushy = Xh[:, MUSHY] > 0.5
    pmax = {'P_dis': 230.0, 'P_chg': 195.0}
    res = {'git_hash': git, 'src_dirty': dirty, 'ngay_khop': fit_days, 'ngay_giu_ngoai': hold_days,
           'so_buoc': {'khop': len(Xf), 'giu_ngoai': len(Xh)}, 'ty_le_buoc_mat_pha_giu_ngoai': float(mushy.mean()), 'bo': {}}
    preds = {}
    for st in SETS:
        res['bo'][st] = {}
        for tgt, col in Y.items():
            m = HistGradientBoostingRegressor(random_state=0).fit(Xf[:, COLS[st]], Xf[:, col])
            p = m.predict(Xh[:, COLS[st]])
            preds[(st, tgt)] = p
            res['bo'][st][tgt] = metrics(p, Xh[:, col], mushy, pmax.get(tgt))
        lo, hi = preds[(st, 'a_lo')], preds[(st, 'a_hi')]
        res['bo'][st]['coverage_bien'] = float(np.mean((lo >= Xh[:, Y['a_lo']] - 1e-9) & (hi <= Xh[:, Y['a_hi']] + 1e-9)))
    base = res['bo']['O0']
    gate = {}
    for st in ('O1a', 'O1b', 'O1c'):
        b = res['bo'][st]
        rm0 = np.mean([base[c]['RMSE_mat_pha'] for c in ('P_dis', 'P_chg')])
        rm1 = np.mean([b[c]['RMSE_mat_pha'] for c in ('P_dis', 'P_chg')])
        c1 = bool(rm1 <= (1 - MIN_MUSHY_GAIN) * rm0)
        c2 = all(b[c]['ty_le_qua_cao'] <= base[c]['ty_le_qua_cao'] for c in ('P_dis', 'P_chg'))
        c3 = all(b[c]['P95_vuot_tran'] <= base[c]['P95_vuot_tran'] for c in ('P_dis', 'P_chg'))
        gate[st] = {'giam_RMSE_mat_pha': float(1 - rm1 / rm0), 'dk1': c1, 'dk2': bool(c2), 'dk3': bool(c3),
                    'pass': bool(c1 and c2 and c3)}
        print(f"  {st}: RMSE mat pha giam {gate[st]['giam_RMSE_mat_pha'] * 100:.1f} % | qua cao khong tang {c2} | "
              f"P95 khong xau {c3} -> {'QUA' if gate[st]['pass'] else 'truot'}", flush=True)
    res['cong'] = gate
    res['O1_pass'] = [s for s in ('O1a', 'O1b', 'O1c') if gate[s]['pass']]
    res['thoi_gian_s'] = round(time.time() - t0)
    print('CONG 3: ung vien qua =', res['O1_pass'] or 'KHONG -> dung H3a')
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
