
import hashlib
import json
import math
import os
import sys

ROOT_SRC = os.path.abspath(sys.argv[1])
OUT = sys.argv[2]
NEW = '--new' in sys.argv
EVAL = '--eval' in sys.argv
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT_SRC, REPO]
for m in [m for m in sys.modules if m == 'src' or m.startswith('src.')]:
    del sys.modules[m]

import numpy as np
import src
from src.agents.env_config import make_train_env_config
from src.environment.pcm_env import ACTION_DEADBAND, PCMStorageEnv
from src.evaluate import make_mpc_policy, make_rulebased_policy
from src.experiments.exp1_residual import excitation_policy

assert os.path.dirname(os.path.dirname(os.path.abspath(src.__file__))) == ROOT_SRC, src.__file__
DAYS = (7, 141, 195)


def policy(name):
    if name == 'rulebased':
        return make_rulebased_policy()
    if name == 'excitation':
        return excitation_policy(np.random.default_rng(0))
    if name == 'mpc':
        return make_mpc_policy()
    raise ValueError(name)


def run(cfg, pol_name, days=DAYS, hook=None, per_step=None, post=None):
    """SHA-256 cua obs, reward, info (unmet, cost, action), H cuoi, v_raw. hook(env) sau khoi tao; per_step(env, ...) truoc/sau buoc."""
    env = PCMStorageEnv(cfg)
    if hook:
        hook(env)
    pol = policy(pol_name)
    h = hashlib.sha256()
    for d in days:
        obs, info = env.reset(seed=d, options={'day': d})
        h.update(np.asarray(obs, dtype=np.float64).tobytes())
        done = False
        while not done:
            a = float(np.clip(pol(env, obs, info), -1, 1))
            pre = per_step(env, 'pre') if per_step else None
            obs, r, term, trunc, info = env.step(np.array([a], dtype=np.float32))
            done = bool(term or trunc)
            if per_step:
                per_step(env, 'post', pre)
            h.update(np.asarray(obs, dtype=np.float64).tobytes())
            h.update(np.float64(r).tobytes())
            for k in ('unmet', 'cost', 'action'):
                if k in info:
                    h.update(np.float64(info[k]).tobytes())
        h.update(np.asarray(env.pcm.H, dtype=np.float64).tobytes())
        h.update(np.float64(env.v_raw).tobytes())
    if post:
        post(env)
    return h.hexdigest()


def base(**kw):
    load = kw.pop('load', 'hanoi')
    return make_train_env_config(domain_randomization=kw.pop('dr', False), safety_projection=True, load_scenario=load, **kw)


SENS = dict(obs_sensor='O1b', sensor_class='A')
res = {}
res['A_mac_dinh_rulebased'] = run(base(), 'rulebased')
res['A_mac_dinh_excitation'] = run(base(), 'excitation')
res['A_mac_dinh_DR'] = run(base(dr=True), 'rulebased')
res['B_cam_bien_O0'] = run(base(obs_sensor='O0', sensor_class='A'), 'rulebased')
res['B_cam_bien_O1b'] = run(base(**SENS), 'rulebased')
res['B_cam_bien_O1b_excitation'] = run(base(**SENS), 'excitation')
res['B_oracle_O1a'] = run(base(obs_oracle='O1a'), 'rulebased')
res['B_qua_tai_O1b'] = run(base(load='hanoi_overload_130', **SENS), 'rulebased')
res['P4_guard_that_O1b'] = run(base(guard_source='true', **SENS), 'rulebased')
_tmp = os.path.join(os.path.dirname(os.path.abspath(OUT)), '_diag_tmp.jsonl')
if os.path.exists(_tmp):
    os.remove(_tmp)
res['P4_diag_O1b_qua_tai'] = run(base(load='hanoi_overload_130', diag_unmet=True, diag_unmet_path=_tmp, **SENS), 'rulebased')
res['P4_diag_so_dong'] = sum(1 for _ in open(_tmp, encoding='utf-8')) if os.path.exists(_tmp) else 0
res['MPC_O0'] = run(base(obs_sensor='O0', sensor_class='A'), 'mpc', days=(141, 195))

if EVAL:
    from src.evaluate import EVAL_DAYS, evaluate_method, make_model_policy
    from stable_baselines3 import SAC
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    d = os.path.join(REPO, 'results', 'v3', 'exp2', 'O1B0_seed0')
    cfg = json.load(open(os.path.join(d, 'model.config.json'), encoding='utf-8'))['env_config_eval']
    model = SAC.load(os.path.join(d, 'model.zip'))
    vn = VecNormalize.load(os.path.join(d, 'vec_normalize.pkl'), DummyVecEnv([lambda: PCMStorageEnv(cfg)]))
    vn.training, vn.norm_reward = False, False
    ov = {k: v for k, v in cfg.items() if k not in ('load_scenario', 'price_scenario', 'safety_projection')}
    out = evaluate_method(make_model_policy(model, vn), safety=cfg.get('safety_projection', True), days=EVAL_DAYS, overrides=ov)
    res['E_O1B0_seed0_28_ngay'] = hashlib.sha256(json.dumps(out[0] if isinstance(out, tuple) else out, sort_keys=True, default=str)
                                                   .encode()).hexdigest()

if NEW:
    from phys.p5_feasibility import calib as K
    from phys.p5_feasibility import config as C5
    from phys.p5_feasibility import rollout as R5
    chk = {}

    res['N1_step_log_O1b'] = run(base(step_log=True, **SENS), 'rulebased')
    def nominal_guard(env):
        env._ua_guard = {'dis': env._est.nom['UA_hx_W_K'], 'chg': env._est.nom['UA_hx_W_K']}
    res['N2_sop_q0_UA_danh_dinh'] = run(base(guard_mode='sop', guard_q={'dis': 0.0, 'chg': 0.0}, **SENS), 'rulebased', hook=nominal_guard)
    chk['N1_trung_B_O1b'] = res['N1_step_log_O1b'] == res['B_cam_bien_O1b']
    chk['N2_trung_B_O1b'] = res['N2_sop_q0_UA_danh_dinh'] == res['B_cam_bien_O1b']

    bad = {'n': 0, 'steps': 0}
    def n3(env, phase, pre=None):
        if phase == 'pre':
            return env.projection_bounds(env._projection_limits())
        bad['steps'] += 1
        bad['n'] += int(not np.array_equal(np.asarray(pre, dtype=float), np.asarray(env.last_proj_bounds, dtype=float)))
    run(base(guard_mode='oracle', plant_ua='p1_dir', step_log=True, **SENS), 'rulebased', per_step=n3)
    chk['N3_oracle_bien_that'] = bad['n'] == 0 and bad['steps'] == 2160
    res['N3_so_buoc_lech'] = bad['n']

    for sc, s in (('S1', 1.0), ('S2b', 0.35)):
        st = {'bad_dis': 0, 'bad_cap': 0, 'bad_chg': 0, 'n_dis': 0, 'n_cap_chan': 0}
        def n4(env, phase, pre=None, s=s, st=st):
            if phase == 'pre':
                T = float(np.mean(env.pcm.T[:env.n_hx]))
                return {'cap': float(K.ceiling(T, 'dis', s)), 'capc': float(K.ceiling(T, 'chg', s))}
            sl = env.last_step_log
            st['bad_cap'] += int(abs(sl['S_dis'] - pre['cap']) > 1e-9 * max(1, pre['cap']) or abs(sl['S_chg'] - pre['capc']) > 1e-9 * max(1, pre['capc']))
            a = sl['a_final']
            if a > ACTION_DEADBAND:
                st['n_dis'] += 1
                exp = min(a * env.P_discharge_max, sl['S_dis'], sl['load'])
                st['bad_dis'] += int(sl['P_del_dis'] != exp)
                st['n_cap_chan'] += int(sl['S_dis'] < min(a * env.P_discharge_max, sl['load']))
            if a < -ACTION_DEADBAND:
                st['bad_chg'] += int(sl['P_del_chg'] > sl['S_chg'] + 1e-12)
        ov = R5.overrides(sc, 'tang')
        ov.pop('obs_sensor'); ov.pop('sensor_class')
        run(base(obs_sensor='O0', sensor_class='A', **ov), 'rulebased', per_step=n4)
        res[f'N4_{sc}'] = st
        chk[f'N4_{sc}_dispatch_dung_p1_dir'] = st['bad_dis'] == 0 and st['bad_cap'] == 0 and st['bad_chg'] == 0 and st['n_dis'] > 0
    chk['N4_S2b_tran_co_chan'] = res['N4_S2b']['n_cap_chan'] > 0

    rng = np.random.default_rng(5)
    scores = {'dis': rng.normal(0.0, 8.0, 400).tolist(), 'chg': rng.normal(0.0, 8.0, 400).tolist()}
    trace = []
    def n5(env, phase, pre=None):
        if phase == 'pre':
            return None
        sl = env.last_step_log
        trace.append((dict(sl), dict(env.guard_aci_state)))
    cfg5 = base(guard_mode='sop', plant_ua='p1_dir', step_log=True, guard_aci={'alpha': 0.05, 'gamma': 0.005, 'scores': scores, 'alpha_t': None},
                obs_sensor='O0', sensor_class='A', hx_area_scale=0.35)
    run(cfg5, 'rulebased', per_step=n5)
    ref = K.ACI(scores, alpha=0.05, gamma=0.005)
    ok_q, ok_a, ok_v, n_upd = True, True, True, 0
    for sl, at in trace:
        for d in ('dis', 'chg'):
            ok_q &= sl[f'q_{d}'] == ref.q(d)
        log1 = {k: np.array([sl[k]]) for k in ('a_final', 'load', 'P_del_dis', 'P_del_chg')}
        for d in ('dis', 'chg'):
            mv = bool(K.measured_violation(log1, d)[0])
            if sl[f'v_{d}'] is not None:
                ok_v &= (mv == sl[f'v_{d}'])
                ref.update(d, sl[f'v_{d}'])
                n_upd += 1
            else:
                ok_v &= not mv
        ok_a &= (at == ref.alpha_t)
    chk['N5_ACI_q_trung_calib'] = bool(ok_q)
    chk['N5_ACI_alpha_t_trung_calib'] = bool(ok_a) and n_upd > 0
    chk['N5_co_vi_pham_trung_measured_violation'] = bool(ok_v)
    res['N5_so_cap_nhat'] = n_upd

    def capture(store, key):
        def f(env, phase, pre=None):
            if phase == 'pre':
                return dict(env._est.features())
            sl = env.last_step_log
            store.append((pre, dict(sl), env))
        return f
    t6 = []
    run(base(guard_mode='tang', plant_ua='p1_dir', step_log=True, obs_sensor='O0', sensor_class='A'), 'rulebased', per_step=capture(t6, 'tang'))
    ok6 = True
    for f, sl, env in t6:
        exp_c = env.P_charge_max * min(1.0, max(0.0, 1.0 + (0.6 - 1.0) * f['SoC'] / 0.8))
        ok6 &= abs(sl['Pbar_chg'] - exp_c) < 1e-9 and sl['Pbar_dis'] <= env.P_discharge_max and abs(sl['Pbar_dis'] - env.P_discharge_max) < 1e-9
    chk['N6_tang'] = bool(ok6)
    t7 = []
    run(base(guard_mode='sop', guard_q={'dis': 7.5, 'chg': None}, plant_ua='p1_dir', step_log=True, obs_sensor='O0', sensor_class='A'),
        'rulebased', per_step=capture(t7, 'sop'))
    ok7 = True
    for f, sl, env in t7:
        exp_d = max(0.0, env._ua_guard['dis'] / 1000.0 * max(0.0, env._est.nom['T_return'] - f['T_hx']) - 7.5)
        ok7 &= sl['Pbar_dis'] == exp_d and sl['Pbar_chg'] == f['P_phys_chg'] and sl['q_dis'] == 7.5 and sl['q_chg'] is None
    chk['N7_sop_q_va_None'] = bool(ok7)

    try:
        _agg, _pd, lg, _ = R5.run_days('rulebased', 'S2b', 'K1', [C5.days_cal()[0]], q={'dis': 5.0, 'chg': None})
        m = np.isfinite(lg['Pbar_dis']) & (lg['Pbar_dis'] > 1e-6)
        chk['N8_rollout_chay_duoc'] = bool(np.all(np.isfinite(lg['a_final'])))
        chk['N8_Shat_tru_Pbar_bang_q'] = bool(np.allclose((lg['Shat_dis'] - lg['Pbar_dis'])[m], 5.0, atol=1e-9))
        res['N8_so_buoc'] = int(len(lg['step']))
    except SystemExit as e:
        chk['N8_rollout_chay_duoc'] = False
        res['N8_loi'] = str(e)

    def raises(cfg):
        try:
            PCMStorageEnv(cfg)
            return False
        except ValueError:
            return True
    chk['N9_plant_ua_sai'] = raises(base(plant_ua='abc'))
    chk['N9_sop_khong_cam_bien'] = raises(base(guard_mode='sop'))
    chk['N9_aci_khong_sop'] = raises(base(guard_mode='tang', guard_aci={'alpha': 0.05, 'gamma': 0.005, 'scores': scores}, **SENS))
    chk['N9_guard_mode_va_guard_source'] = raises(base(guard_mode='oracle', guard_source='true', **SENS))
    res['KIEM_RIENG_CAY_MOI'] = chk
    res['KIEM_RIENG_TAT_CA_DAT'] = all(chk.values())

json.dump(res, open(OUT, 'w', encoding='utf-8'), indent=1, default=str)
print(json.dumps(res, indent=1, default=str))
