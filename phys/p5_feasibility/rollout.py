
import json
import math
import os

import numpy as np

from . import calib as K
from . import config as C

LOG_KEYS = ('day', 'step', 'T_hx', 'T_hx_hat', 'S_dis', 'S_chg', 'Shat_dis', 'Shat_chg', 'a_cmd', 'a_final', 'load',
            'P_del_dis', 'P_del_chg', 'Pbar_dis', 'Pbar_chg')


def guard_overrides(guard, q=None, aci=None):
    """Khoa config lan can (giao dien de xuat cho va src/ muc 7). q: {d: kW | None}; None o mot chieu = chieu do dung L-UA."""
    if guard == 'UA':
        return {}
    if guard == 'tang':
        return {'guard_mode': 'tang'}
    if guard == 'oracle':
        return {'guard_mode': 'oracle'}
    if guard in ('K0', 'K1'):
        return {'guard_mode': 'sop', 'guard_q': {d: (None if q is None or q.get(d) is None else float(q[d])) for d in C.DIRS}}
    if guard == 'K2':
        return {'guard_mode': 'sop', 'guard_aci': aci}
    raise ValueError(guard)


def overrides(scenario, guard, q=None, aci=None, base=None, plant=True):
    ov = dict(base) if base else {'obs_sensor': C.DET_OBS_SENSOR, 'sensor_class': 'A'}
    ov.update({k: v for k, v in C.SCENARIOS[scenario].items() if k != 'load_scenario'})
    if plant:
        ov.update(plant_ua='p1_dir', plant_hf=C.PLANT_HF, step_log=True)
    ov.update(guard_overrides(guard, q, aci))
    return ov


def load_scenario(scenario):
    return C.SCENARIOS[scenario].get('load_scenario', C.LOAD)


P5_ENV_KEYS = ('guard_mode', 'guard_q', 'guard_aci', 'plant_ua', 'plant_hf', 'step_log', 'hx_area_scale', 'guard_source',
               'diag_unmet', 'diag_unmet_path')


def rl_dir(rl_cell, seed):
    """'UA' = O1bB0 cua Exp2 v3 (L-UA); 'K1' / 'oracle' = O1b huan luyen lai voi lan can P5 (results/v3/p5)."""
    if rl_cell == 'UA':
        return C.RL_CKPT.format(seed=seed)
    return os.path.join(C.RL_OUT_DIR, f'O1b_{rl_cell}_seed{seed}')


def make_policy(ctrl, rl_seed=None, rl_cell='UA'):
    """(act_fn, base_overrides | None, giu_tham_chieu). RL: base = env_config_eval cua checkpoint, BO moi khoa lan can / plant / chan doan."""
    from src import evaluate as EV
    if ctrl == 'rulebased':
        return EV.make_rulebased_policy(), None, None
    if ctrl == 'spreading':
        return EV.make_rulebased_spreading_policy(), None, None
    if ctrl == 'mpc':
        return EV.make_mpc_policy(), None, None
    if ctrl == 'rl':
        from stable_baselines3 import SAC
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
        from src.environment.pcm_env import PCMStorageEnv
        d = rl_dir(rl_cell, rl_seed)
        cfg = json.load(open(os.path.join(d, 'model.config.json'), encoding='utf-8'))['env_config_eval']
        model = SAC.load(os.path.join(d, 'model.zip'))
        try:
            model.replay_buffer = None
        except Exception:
            pass
        vn = VecNormalize.load(os.path.join(d, 'vec_normalize.pkl'), DummyVecEnv([lambda: PCMStorageEnv(cfg)]))
        vn.training, vn.norm_reward = False, False
        base = {k: v for k, v in cfg.items() if k not in ('load_scenario', 'price_scenario', 'safety_projection') + P5_ENV_KEYS}
        return EV.make_model_policy(model, vn), base, (model, vn)
    raise ValueError(ctrl)


class StepLogger:
    """Boc act_fn. Truoc buoc: trang thai that / uoc luong, tran plant va tran uoc luong (cung cong thuc), tai. Sau buoc (lan goi ke hoac."""

    def __init__(self, act, day, snap_every=None):
        self.act, self.day = act, int(day)
        self.rows, self._open = [], None
        self.snap_every = snap_every
        self.snaps = {'snap_row': [], 'snap_H': [], 'snap_mel': []}

    def _close(self, env):
        if self._open is None:
            return
        r = self._open
        r['P_del_dis'] = (env.Q_discharge_J - r.pop('_qd')) / env.dt / 1000.0
        r['P_del_chg'] = (env.Q_charge_J - r.pop('_qc')) / env.dt / 1000.0
        sl = getattr(env, 'last_step_log', None)
        for k in ('a_final', 'Pbar_dis', 'Pbar_chg'):
            r[k] = float(sl[k]) if sl and sl.get(k) is not None else math.nan
        if sl:
            for k in ('S_dis', 'S_chg', 'P_del_dis', 'P_del_chg', 'load'):
                r[k] = float(sl[k])
        self.rows.append(r)
        self._open = None

    def __call__(self, env, obs, info):
        self._close(env)
        s = float(env.hx_area_scale)
        T = float(np.mean(env.pcm.T[:env.n_hx]))
        est = getattr(env, '_est', None)
        Th = float(est.features()['T_hx']) if est is not None and env.obs_sensor else math.nan
        if self.snap_every and env.step_count % self.snap_every == 0:
            self.snaps['snap_row'].append(len(self.rows))
            self.snaps['snap_H'].append(env.pcm.H.copy())
            self.snaps['snap_mel'].append(env.pcm.hysteresis.melting.copy())
        r = {'day': self.day, 'step': int(env.step_count), 'T_hx': T, 'T_hx_hat': Th,
             'load': float(env.loads[env.day_idx, min(env.hour_idx, 23)]), '_qd': env.Q_discharge_J, '_qc': env.Q_charge_J}
        for d in C.DIRS:
            r[f'S_{d}'] = float(K.ceiling(T, d, s))
            r[f'Shat_{d}'] = float(K.ceiling(Th, d, s)) if math.isfinite(Th) else math.nan
        a = self.act(env, obs, info)
        r['a_cmd'] = float(a)
        self._open = r
        return a

    def finish(self, env):
        self._close(env)
        out = {k: np.array([r[k] for r in self.rows]) for k in LOG_KEYS}
        if self.snap_every:
            out['snap_day'] = np.full(len(self.snaps['snap_row']), self.day)
            out.update({k: np.array(v) for k, v in self.snaps.items()})
        return out


def _check_patched(env, ov):
    if ov.get('plant_ua') and getattr(env, 'plant_ua', None) != ov['plant_ua']:
        raise SystemExit("TU CHOI: env chua co tuy chon plant_ua (src/ chua va muc 7) — se chay nham plant UA danh dinh")
    if ov.get('guard_mode') and getattr(env, 'guard_mode', None) != ov['guard_mode']:
        raise SystemExit("TU CHOI: env chua co tuy chon guard_mode (src/ chua va muc 7)")


def run_days(ctrl, scenario, guard, days, q=None, aci_scores=None, rl_seed=None, plant=True, snap_every=None, rl_cell='UA'):
    """Tra ve (aggregate cua evaluate, per_day, nhat ky gop, trang thai ACI cuoi). ACI noi qua cac ngay: alpha_t cuoi ngay -> dau ngay sau."""
    from src.evaluate import aggregate, make_env, run_episode
    act, base, keep = make_policy(ctrl, rl_seed, rl_cell)
    aci_state = None
    per_day, logs = [], []
    for day in days:
        aci = None
        if guard == 'K2':
            aci = {'alpha': C.ALPHA, 'gamma': C.ACI_GAMMA, 'scores': {d: list(map(float, aci_scores[d])) for d in C.DIRS},
                   'alpha_t': aci_state}
        ov = overrides(scenario, guard, q, aci, base, plant)
        env = make_env(safety=True, load_scenario=load_scenario(scenario), overrides=ov)
        _check_patched(env, ov)
        lg = StepLogger(act, day, snap_every)
        _traj, m = run_episode(env, day, lg)
        logs.append(lg.finish(env))
        if guard == 'K2':
            aci_state = dict(env.guard_aci_state)
        m['day'] = day
        per_day.append(m)
        del env
    del keep
    return aggregate(per_day), per_day, K.concat(logs), aci_state
