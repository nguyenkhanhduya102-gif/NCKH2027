import os
import sys
import json
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.environment.pcm_env import PCMStorageEnv
from src.environment.price_load import EVAL_SCENARIOS, describe_scenarios
from src.environment.tariff import PRICE_SCENARIOS, tou_period
from src.agents.mpc_agent import MPCController
from src.stats import summarize, compare_methods, improvement_pct

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')

EVAL_DAYS = [7, 20, 21, 38, 52, 66, 80, 98, 104, 112, 127, 141, 158, 172,
             189, 195, 203, 219, 233, 250, 264, 280, 293, 294, 311, 325, 341, 355]
SERVICE_TUNING_DAYS = [
    163, 150, 170, 166, 139, 133, 155, 197,
    263, 248, 134, 153,
]

EVAL_T_INIT = -5.0
EVAL_SOC_INIT = 0.10
REP_DAY = 141

BASE_CONFIG = {
    'dt': 120.0, 'episode_hours': 24,
    'n_modules': 47, 'module_volume': 0.27,
    'P_max': 230.0,
    'P_discharge_max': 230.0,
    'P_charge_max': 195.0,
    'P_chiller_max': 650.0,

    'COP_direct': 2.96, 'COP_charge': 2.17,
    'chiller_ice_capacity_factor': 0.70, 'plant_topology': 'dedicated_ice',
    'pcm_nodes': 30,
    'cell_thickness': 0.025,
    'h_eff': 30000.0,
    'floor_area': 11345.0, 'ua_per_area': 0.96, 'mass_per_area': 120e3,
    'w_int': 20.0, 'w_unmet': 5.0,
    'service_supervisor': True,
    'material': 'water', 'physics_weight': 0.1, 'frame_stack': 8,
    'residual_source': 'reduced',
}
def _no_tes_chiller(margin=1.01):
    """Cong suat chiller cua he KHONG TES: dinh nam THUC + bien nho, suy tu du lieu."""
    from src.environment.price_load import generate_cooling_loads
    loads, _ = generate_cooling_loads('hanoi', n_days=365)
    return float(np.ceil(loads.max() * margin))


P_CHILLER_NO_TES = _no_tes_chiller()

NO_TES_OVERRIDES = {'P_chiller_max': P_CHILLER_NO_TES}
from src.environment.pcm_env import ACTION_DEADBAND
UNMET_TOL_KWH = 0.5

STEPS_PER_HOUR = int(3600 / BASE_CONFIG['dt'])

METRIC_DIRECTION = {
    'total_cost_adj': 'lower',
    'total_cost': 'lower', 'soc_value_change': 'higher', 'peak_grid': 'lower', 'co2_kg': 'lower',
    'comfort_degree_hours': 'lower', 'unmet_kWh': 'lower',
    'soc_out_of_bounds': 'lower',
    'soc_oob_hours': 'lower', 'soc_oob_max_depth': 'lower', 'soc_oob_integral': 'lower',
    'soc_min_reached': 'higher',
    'unmet_peak_kW': 'lower', 'unmet_hours': 'lower',
    'peak_grid_while_charging': 'lower', 'P_charge_max_used': 'lower',
    'night_grid_mean': 'lower', 'peak_grid_hour': 'lower',
    'tes_violations': 'lower', 'physics_violations': 'lower',
    'energy_balance_rel': 'lower', 'eta_TES': 'higher',
    **{f'p_phys_excess_{q}_{t}{d}': 'lower'
       for q in ('steps', 'kWh') for t in ('raw', 'proj') for d in ('', '_dis', '_chg')},
    **{f'p_phys_excess_max_{t}_{d}': 'lower' for t in ('raw', 'proj') for d in ('dis', 'chg')},
    'v_raw': 'lower', 'v_raw_steps': 'lower',
}


def make_env(safety=False, price_scenario='tou_evn', load_scenario='hanoi',
             overrides=None):
    cfg = dict(BASE_CONFIG)
    cfg['safety_projection'] = safety
    cfg['price_scenario'] = price_scenario
    cfg['load_scenario'] = load_scenario
    if overrides:
        cfg.update(overrides)
    return PCMStorageEnv(config=cfg)


def make_baseline_policy():
    return lambda env, obs, info: 0.0


def make_touonly_policy():
    """TOU-only: xa/nap CHI theo gia. Baseline CHAN DOAN — dung de chi ra xung dot giua dich gia va."""
    def act(env, obs, info):
        cfg = PRICE_SCENARIOS[env.price_scenario]
        if cfg['kind'] == 'tou':
            hour = env.step_count / env.steps_per_hour - float(cfg.get('shift', 0))
            period = tou_period(hour, weekday=env.weekday)
            if period == 'offpeak':
                return -1.0
            if period == 'peak':
                return 1.0
        else:
            i = min(env.step_count, env.max_steps - 1)
            price = env.prices[env.day_idx, i]
            day_prices = env.prices[env.day_idx]
            if price <= np.quantile(day_prices, 0.25):
                return -1.0
            if price >= np.quantile(day_prices, 0.75):
                return 1.0
        return 0.0
    return act


def make_rulebased_policy():
    """RuleBased = TOU + gioi han cong suat chiller."""
    tou = make_touonly_policy()
    def act(env, obs, info):
        h = min(env.hour_idx, 23)
        load = float(env.loads[env.day_idx, h])
        required = max(0.0, load - env.P_chiller_max)
        if required > 0:
            return min(1.0, max(ACTION_DEADBAND * 1.1, required / max(env.P_discharge_max, 1e-9)))
        return tou(env, obs, info)
    return act


def make_rulebased_spreading_policy(soc_target=None, charge_end_h=6.0):
    """RuleBased-Spreading: nhu RuleBased nhung TRAI PHANG cong suat nap."""
    tou = make_touonly_policy()

    def act(env, obs, info):
        h_now = env.step_count / env.steps_per_hour
        load = float(env.loads[env.day_idx, min(env.hour_idx, 23)])
        required = max(0.0, load - env.P_chiller_max)
        if required > 0:
            return min(1.0, max(ACTION_DEADBAND * 1.1,
                                required / max(env.P_discharge_max, 1e-9)))
        period = tou_period(h_now, weekday=env.weekday)
        if period == 'offpeak' and h_now < charge_end_h:
            soc = float(1.0 - np.mean(env.pcm.phase_fraction))
            target = env.soc_max if soc_target is None else float(soc_target)
            E_lat = env._band_energy_J() / 3.6e6
            deficit = max(0.0, target - soc) * E_lat
            t_rem = max(charge_end_h - h_now, env.dt / 3600.0)
            p_req = deficit / t_rem
            if p_req <= 0:
                return 0.0
            return -min(1.0, max(ACTION_DEADBAND * 1.1,
                                 p_req / max(env.P_charge_max, 1e-9)))
        return tou(env, obs, info)
    return act


def make_bangbang_policy():
    """Giu ten cu cho tuong thich; tro toi RuleBased (baseline cong bang)."""
    return make_rulebased_policy()


MPC_BLOCK_MIN = 30.0
MPC_HORIZON_H = 24.0


def _mpc_forecast(env, block_min=MPC_BLOCK_MIN, horizon_h=MPC_HORIZON_H):
    """Du bao gia va tai theo block, CUON SANG NGAY KE dung thu trong tuan."""
    n_blocks = int(round(horizon_h * 60.0 / block_min))
    per_hour = int(round(60.0 / block_min))
    start = int(round(env.step_count / env.steps_per_hour * per_hour))
    prices, loads = [], []
    for k in range(n_blocks):
        b = start + k
        day = (env.day_idx + b // (24 * per_hour)) % len(env.loads)
        bb = b % (24 * per_hour)
        hour = bb // per_hour
        step_idx = min(int(bb * env.steps_per_hour / per_hour), env.prices.shape[1] - 1)
        prices.append(float(env.prices[day, step_idx]))
        loads.append(float(env.loads[day, hour]))
    return np.asarray(prices), np.asarray(loads)


def make_mpc_policy(block_min=MPC_BLOCK_MIN, horizon_h=MPC_HORIZON_H):
    """MPC with perfect foresight — oracle. Moi tham so NHAN DANG TU ENV, khong hard-code."""
    from src.agents.mpc_agent import identify_tes_model
    cache = {'mpc': None, 'key': None, 'block': None, 'action': 0.0}

    def act(env, obs, info):
        key = (env.pcm_volume, env.P_charge_max, env.P_discharge_max, env.P_chiller_max,
               env.COP_direct, env.COP_charge, env.plant_topology, env.h_eff, env.hx_area_scale)
        if cache['key'] != key:
            model = identify_tes_model(env)
            model['soc_value_per_unit'] = float(getattr(env, 'soc_value_per_unit', 0.0))
            cache['mpc'] = MPCController(model, block_min=block_min, horizon_h=horizon_h)
            cache['key'], cache['block'] = key, None
        cache['mpc'].m['soc_value_per_unit'] = float(getattr(env, 'soc_value_per_unit', 0.0))

        per_hour = int(round(60.0 / block_min))
        b = int(env.step_count / env.steps_per_hour * per_hour)
        if cache['block'] != b:
            fp, fl = _mpc_forecast(env, block_min, horizon_h)
            cache['action'] = cache['mpc'].plan(fp, fl, info['SoC'])
            cache['block'] = b
        return cache['action']
    return act


def make_model_policy(model, vecnorm=None):
    def act(env, obs, info):
        o = vecnorm.normalize_obs(obs) if vecnorm is not None else obs
        a, _ = model.predict(o, deterministic=True)
        return float(np.asarray(a).ravel()[0])
    return act


def load_sb3(algo, model_path, vecnorm_path, env_factory=None):
    if not os.path.exists(model_path):
        return None, None
    from stable_baselines3 import PPO, SAC
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    cls = PPO if algo == 'PPO' else SAC
    try:
        model = cls.load(model_path)
    except Exception as e:
        print(f"  [!] Khong tai duoc {os.path.basename(model_path)}: {e}")
        return None, None

    expected = make_env().observation_space.shape
    got = tuple(model.observation_space.shape)
    if got != expected:
        print(f"  [!] {os.path.basename(model_path)} co obs {got} != {expected} cua "
              f"moi truong v2 -> BO QUA. Model nay huan luyen tren moi truong cu, "
              f"can train lai.")
        return None, None

    vn = None
    if vecnorm_path and os.path.exists(vecnorm_path):
        try:
            factory = env_factory or (lambda: make_env())
            vn = VecNormalize.load(vecnorm_path, DummyVecEnv([factory]))
            vn.training = False
            vn.norm_reward = False
        except Exception:
            vn = None
    return model, vn


def load_principal_model():
    for algo, mname, log in [('SAC', 'pcrl_model.zip', 'pcrl_logs'),
                             ('PPO', 'pcrl_model.zip', 'pcrl_logs'),
                             ('SAC', 'pcrl_model_sac.zip', 'pcrl_logs_sac')]:
        model, vn = load_sb3(algo, os.path.join(RESULTS_DIR, mname),
                             os.path.join(RESULTS_DIR, log, 'vec_normalize.pkl'))
        if model is not None:
            return model, vn, algo, os.path.join(RESULTS_DIR, mname)
    return None, None, None, None


def run_episode(env, day, act_fn, t_init=EVAL_T_INIT, soc_init=EVAL_SOC_INIT):
    obs, info = env.reset(seed=day, options={'day': day, 'T_init': t_init, 'SoC_init': soc_init})
    keys = ['hour', 'SoC', 'T_avg', 'T_zone', 'action', 'step_cost',
            'grid_power', 'phys_cum', 'comfort', 'unmet']
    traj = {k: [] for k in keys}
    done, step = False, 0
    while not done:
        a = float(np.clip(act_fn(env, obs, info), -1.0, 1.0))
        obs, _r, term, trunc, info = env.step(np.array([a]))
        done = term or trunc
        traj['hour'].append(step / STEPS_PER_HOUR)
        traj['SoC'].append(info['SoC'])
        traj['T_avg'].append(info['T_avg'])
        traj['T_zone'].append(info['T_zone'])
        traj['action'].append(a)
        traj['step_cost'].append(info['step_cost'])
        traj['grid_power'].append(info['grid_power'])
        traj['phys_cum'].append(info['physics_violations'])
        traj['comfort'].append(info['comfort_excess'])
        traj['unmet'].append(info.get('unmet', 0.0))
        step += 1
    return traj, env.episode_metrics()


def evaluate_method(act_fn, safety=False, days=None, price_scenario='tou_evn',
                    load_scenario='hanoi', rep_day=REP_DAY, overrides=None):
    days = days or EVAL_DAYS
    per_day, rep_traj = [], None
    for day in days:
        env = make_env(safety=safety, price_scenario=price_scenario,
                       load_scenario=load_scenario, overrides=overrides)
        traj, m = run_episode(env, day, act_fn)
        m['day'] = day
        per_day.append(m)
        if day == rep_day:
            rep_traj = traj
    agg = aggregate(per_day)
    return per_day, agg, rep_traj


def evaluate_no_tes(days=None, price_scenario='tou_evn', load_scenario='hanoi', rep_day=REP_DAY):
    """He KHONG TES — luon kem `NO_TES_OVERRIDES`. Moi script phai goi ham nay, khong tu ghep."""
    return evaluate_method(make_baseline_policy(), safety=False, days=days,
                           price_scenario=price_scenario, load_scenario=load_scenario,
                           rep_day=rep_day, overrides=NO_TES_OVERRIDES)


def aggregate(per_day):
    agg = {}
    for key in METRIC_DIRECTION:
        vals = [m.get(key, float('nan')) for m in per_day]
        agg[key] = summarize(vals)
    agg['avg_SoC'] = summarize([m['avg_SoC'] for m in per_day])
    agg['action_std'] = summarize([m['action_std'] for m in per_day])
    for k in ('a_raw_std', 'a_eff_std', 'proj_frac', 'proj_mean_abs', 'proj_max_abs'):
        if k in per_day[0]:
            agg[k] = summarize([m[k] for m in per_day])
    for k in ('n_nucleation_self', 'n_nucleation_neighbor', 'T_nuc', 'T_freeze_used'):
        if k in per_day[0]:
            agg[k] = summarize([m[k] for m in per_day])
    return agg


DEFAULT_SAFETY = {'PureRL': False, 'RL+LSTM': True, 'PCRL': True}


def safety_from_checkpoint(name, model_path):
    """Doc safety_projection tu <model>.config.json. Thieu -> canh bao + mac dinh."""
    from src.agents.pcrl_agent import PCRLAgent
    cfg = PCRLAgent.load_train_config(model_path)
    if cfg is None:
        print(f"  [!] {name}: khong co {os.path.basename(PCRLAgent.config_path(model_path))} "
              f"-> model cu, dung mac dinh safety={DEFAULT_SAFETY[name]}. NEN TRAIN LAI.")
        return DEFAULT_SAFETY[name], None
    safety = bool(cfg.get('safety_projection', DEFAULT_SAFETY[name]))
    if safety != DEFAULT_SAFETY[name]:
        print(f"  [!] {name}: checkpoint huan luyen voi safety={safety}, khac dinh nghia chot "
              f"{DEFAULT_SAFETY[name]} -> DANH GIA THEO CHECKPOINT ({safety}) de cong bang.")
    print(f"  {name}: safety={safety} | lam={cfg.get('physics_weight')} | algo={cfg.get('algorithm')} "
          f"| seed={cfg.get('seed')} | git={cfg.get('git')} | {cfg.get('saved_at')}")
    return safety, cfg


def collect_methods():
    methods = [
        ('No-TES', make_baseline_policy(), False, {'P_chiller_max': P_CHILLER_NO_TES}),
        ('RuleBased', make_rulebased_policy(), False, None),
        ('RuleBased-Spr', make_rulebased_spreading_policy(), False, None),
        ('MPC', make_mpc_policy(), False, None),
    ]
    rl_model, rl_vn = load_sb3('SAC', os.path.join(RESULTS_DIR, 'rl_model.zip'),
                               os.path.join(RESULTS_DIR, 'rl_logs', 'vec_normalize.pkl'))
    if rl_model is None:
        rl_model, rl_vn = load_sb3('PPO', os.path.join(RESULTS_DIR, 'rl_model.zip'),
                                   os.path.join(RESULTS_DIR, 'rl_logs', 'vec_normalize.pkl'))
    if rl_model is not None:
        sf, _ = safety_from_checkpoint('PureRL', os.path.join(RESULTS_DIR, 'rl_model.zip'))
        methods.append(('PureRL', make_model_policy(rl_model, rl_vn), sf, None))
    else:
        print("  [!] Chua co rl_model.zip -> bo qua PureRL (chay: python -m src.train --mode train_rl)")

    sur_model, sur_vn = load_sb3('SAC', os.path.join(RESULTS_DIR, 'surrogate_rl_model.zip'),
                                 os.path.join(RESULTS_DIR, 'surrogate_rl_logs', 'vec_normalize.pkl'))
    if sur_model is not None:
        sf, _ = safety_from_checkpoint('RL+LSTM', os.path.join(RESULTS_DIR, 'surrogate_rl_model.zip'))
        methods.append(('RL+LSTM', make_model_policy(sur_model, sur_vn), sf, None))
    else:
        print("  [!] Chua co surrogate_rl_model.zip -> bo qua baseline RL+LSTM")

    pcrl_model, pcrl_vn, pcrl_algo, pcrl_path = load_principal_model()
    if pcrl_model is not None:
        sf, _ = safety_from_checkpoint('PCRL', pcrl_path)
        methods.append(('PCRL', make_model_policy(pcrl_model, pcrl_vn), sf, None))
        print(f"  PCRL dung thuat toan: {pcrl_algo}")
    else:
        print("  [!] Chua co pcrl_model.zip -> bo qua PCRL")
    return methods


def print_table(summary, scenario_name):
    print(f"\n--- Kich ban: {scenario_name} ---")
    hdr = (f"{'phuong phap':12s} | {'chi phi quy doi (VND)':>21s} | {'hoa don':>9s} | {'dinh (kW)':>10s} | "
           f"{'unmet kWh':>9s} | {'eta_TES':>8s} | {'tien nghi':>9s} | {'phys':>7s}")
    print(hdr)
    print('-' * len(hdr))
    for name, agg in summary.items():
        c, p = agg['total_cost_adj'], agg['peak_grid']
        e, cf, u = agg['eta_TES'], agg['comfort_degree_hours'], agg['unmet_kWh']
        warn = ' !' if u['mean'] > UNMET_TOL_KWH else ''
        print(f"{name:12s} | {c['mean']:12.0f} +-{c['std']:7.0f} | {agg['total_cost']['mean']:9.0f} | {p['mean']:10.2f} | "
              f"{u['mean']:9.2f}{warn} | {e['mean']:8.3f} | {cf['mean']:9.3f} | "
              f"{agg['physics_violations']['mean']:7.3f}")


def main():
    ap = argparse.ArgumentParser(description='Danh gia hop nhat cac bo dieu khien PCM-TES')
    ap.add_argument('--scenarios', default='train',
                    help="'train' | 'all' | ten kich ban trong EVAL_SCENARIOS")
    ap.add_argument('--days', type=int, default=0, help='So ngay danh gia (0 = mac dinh)')
    args = ap.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    days = EVAL_DAYS[:args.days] if args.days else EVAL_DAYS

    if args.scenarios == 'all':
        scenarios = EVAL_SCENARIOS
    elif args.scenarios == 'train':
        scenarios = [EVAL_SCENARIOS[0]]
    else:
        scenarios = [s for s in EVAL_SCENARIOS if s[0] == args.scenarios]
        if not scenarios:
            raise SystemExit(f"Khong co kich ban '{args.scenarios}'")

    print(f"Danh gia tren {len(days)} ngay trai deu ca nam: {days}")
    methods = collect_methods()

    out = {'eval_days': days, 'config': BASE_CONFIG,
           'scenario_table': describe_scenarios(), 'scenarios': {}}
    dashboard = {}

    for sc_name, price_sc, load_sc in scenarios:
        summary, per_day_by_method = {}, {}
        for name, act_fn, safety, ov in methods:
            per_day, agg, rep = evaluate_method(
                act_fn, safety=safety, days=days,
                price_scenario=price_sc, load_scenario=load_sc, overrides=ov)
            summary[name] = agg
            per_day_by_method[name] = per_day
            if sc_name == 'train':
                dashboard[f'{name}_data'] = rep

        base = summary.get('Baseline')
        if base:
            for name, agg in summary.items():
                agg['saving_pct'] = improvement_pct(agg['total_cost_adj']['mean'],
                                                    base['total_cost_adj']['mean'])
                agg['saving_bill_pct'] = improvement_pct(agg['total_cost']['mean'],
                                                         base['total_cost']['mean'])
                agg['peak_cut_pct'] = improvement_pct(agg['peak_grid']['mean'],
                                                      base['peak_grid']['mean'])

        tests = {}
        if 'PCRL' in per_day_by_method:
            for key in ('total_cost_adj', 'total_cost', 'peak_grid', 'comfort_degree_hours', 'eta_TES'):
                vals = {n: [m.get(key, float('nan')) for m in pd]
                        for n, pd in per_day_by_method.items()}
                tests[key] = compare_methods(vals, key, reference='PCRL')

        out['scenarios'][sc_name] = {
            'price_scenario': price_sc, 'load_scenario': load_sc,
            'in_distribution': sc_name == 'train',
            'results': summary,
            'per_day': {n: pd for n, pd in per_day_by_method.items()},
            'wilcoxon': tests,
        }
        print_table(summary, f'{sc_name} (gia={price_sc}, tai={load_sc})')

    with open(os.path.join(RESULTS_DIR, 'summary.json'), 'w') as f:
        json.dump(out, f, indent=2, default=float)

    if dashboard:
        env = make_env()
        env.reset(seed=REP_DAY, options={'day': REP_DAY, 'T_init': EVAL_T_INIT, 'SoC_init': EVAL_SOC_INIT})
        np.savez(os.path.join(RESULTS_DIR, 'dashboard_data.npz'),
                 prices=env.prices[REP_DAY], loads=env.loads[REP_DAY],
                 **{k: np.array(v, dtype=object) for k, v in dashboard.items()})
        train_sum = out['scenarios'].get('train', {}).get('results', {})
        dash = {'summary': {m: {'total_cost_adj': a['total_cost_adj']['mean'],
                                'total_cost': a['total_cost']['mean'],
                                'peak': a['peak_grid']['mean'],
                                'eta_TES': a['eta_TES']['mean'],
                                'comfort_Kh': a['comfort_degree_hours']['mean'],
                                'avg_SoC': a['avg_SoC']['mean'],
                                'saving_pct': a.get('saving_pct', 0.0)}
                            for m, a in train_sum.items()},
                'prices': env.prices[REP_DAY].tolist(),
                'loads': env.loads[REP_DAY].tolist()}
        with open(os.path.join(RESULTS_DIR, 'dashboard_summary.json'), 'w') as f:
            json.dump(dash, f, indent=2)

    print(f"\nDa luu: summary.json (+ dashboard) -> {RESULTS_DIR}")


if __name__ == '__main__':
    main()
