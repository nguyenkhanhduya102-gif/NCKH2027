"""V3 — chay CHINH THUC Exp2 / Exp3 / Exp4 (thiet ke THU GON: H3b dung o cong 3b — MANIFEST_V3 muc 4."""
import argparse
import datetime
import gc
import hashlib
import json
import os
import subprocess

from src.evaluate import EVAL_DAYS, evaluate_method, make_model_policy

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, 'results', 'v3')
SELECTION = os.path.join(OUT, 'selection.json')
FROZEN_TAG = 'pcrl-v3-frozen'
H_NOM = 30000.0
U_TANK_NOM = 1.0 / (0.075 / 0.025 + 0.17)

PROTOCOL = {
    'giao_thuc': 'GIAO_THUC_EXP2/3/4_V3 + MANIFEST muc 4 (thu gon: H3b dung o cong 3b)', 'date': '2026-10-13',
    'sensor_class': 'A', 'safety_projection': True, 'physics_weight': 0.0, 'learning_code': 'v2', 'algorithm': 'SAC',
    'n_envs': 4, 'timesteps': 200000, 'days': list(EVAL_DAYS),
    'exp2_seeds': list(range(20)),
    'exp3_seeds': list(range(10)), 'exp3_budgets': [12500, 25000, 50000, 100000],
    'exp4_conditions': {
        'nominal': {},
        'h_eff_x0.5': {'h_eff': H_NOM * 0.5, 'sensor_nominal_h_eff': H_NOM},
        'h_eff_x2': {'h_eff': H_NOM * 2.0, 'sensor_nominal_h_eff': H_NOM},
        'U_tank_x0.5': {'U_tank': U_TANK_NOM * 0.5, 'sensor_nominal_U_tank': U_TANK_NOM},
        'U_tank_x1.5': {'U_tank': U_TANK_NOM * 1.5, 'sensor_nominal_U_tank': U_TANK_NOM},
        'noise_x3': {'sensor_cfg': {'sigma_scale': 3.0}},
        'bias_hx_+0.5K': {'sensor_cfg': {'hx_bias_add': 0.5}},
        'bias_hx_-0.5K': {'sensor_cfg': {'hx_bias_add': -0.5}},
        'dropout_3h_peak': {'sensor_dropout': [17.0, 20.0]},
        'load_110': {'load_scenario': 'hanoi_load_110'},
        'overload_130': {'load_scenario': 'hanoi_overload_130'},
    },
}
KEEP = ('day', 'unmet_kWh', 'v_raw', 'v_raw_steps', 'proj_frac', 'p_phys_excess_kWh_raw', 'p_phys_excess_kWh_tol',
        'p_phys_excess_steps_tol', 'p_phys_excess_kWh_tol_discharge', 'p_phys_excess_kWh_tol_charge',
        'soc_oob_integral', 'total_cost_adj', 'SoC_end')
REQUIRED = ('unmet_kWh', 'v_raw', 'p_phys_excess_kWh_tol', 'soc_oob_integral', 'total_cost_adj')


def protocol_fp():
    return hashlib.sha256(json.dumps(PROTOCOL, sort_keys=True).encode()).hexdigest()[:16]


def _git(*a):
    return subprocess.run(['git', *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def git_state():
    return {'git_hash': _git('rev-parse', '--short', 'HEAD'), 'src_dirty': bool(_git('status', '--porcelain', '--', 'src'))}


def check_frozen():
    if git_state()['src_dirty']:
        raise SystemExit('TU CHOI: src/ co thay doi chua commit')
    if not _git('tag', '-l', FROZEN_TAG):
        raise SystemExit(f'TU CHOI: chua co tag {FROZEN_TAG} (cong 5)')
    if _git('diff', FROZEN_TAG, 'HEAD', '--', 'src'):
        raise SystemExit(f'TU CHOI: git diff {FROZEN_TAG} HEAD -- src khong rong')


def selection():
    if not os.path.exists(SELECTION):
        raise SystemExit(f'TU CHOI: thieu {SELECTION}')
    raw = open(SELECTION, 'rb').read()
    sel = json.loads(raw.decode('utf-8'))
    if sel.get('O1') is None:
        raise SystemExit('selection.json: O1 = null -> H3a dung, khong chay Exp2 nhanh O1')
    return sel, hashlib.sha256(raw.replace(b'\r\n', b'\n')).hexdigest()[:16]


def cells(sel):
    return {'O0B0': {'obs_sensor': 'O0', 'sensor_class': PROTOCOL['sensor_class']},
            'O1B0': {'obs_sensor': sel['O1'], 'sensor_class': PROTOCOL['sensor_class']}}


def rec_path(exp, name):
    return os.path.join(OUT, exp, 'records', f'{name}.json')


def have(exp, name):
    p = rec_path(exp, name)
    if not os.path.exists(p):
        return False
    try:
        r = json.load(open(p, encoding='utf-8'))
    except Exception:
        return False
    if r.get('protocol_fp') != protocol_fp():
        raise SystemExit(f'TU CHOI: {p} co dau tay giao thuc khac')
    return True


def save(exp, name, per_day, extra):
    pd_ = [{k: m[k] for k in KEEP if k in m} for m in per_day]
    for m in pd_:
        for k in REQUIRED:
            if m.get(k) is None or m[k] != m[k]:
                raise SystemExit(f'DUNG: thieu/NaN {k} o {exp} {name} ngay {m.get("day")}')
    p = rec_path(exp, name)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    rec = {'name': name, 'protocol_fp': protocol_fp(), 'pcrl_version': 'v3', **git_state(),
           'saved_at': datetime.datetime.now().isoformat(timespec='seconds'), 'per_day': pd_, **extra}
    tmp = p + '.tmp'
    json.dump(rec, open(tmp, 'w', encoding='utf-8'), ensure_ascii=False, default=float)
    os.replace(tmp, p)


def _release(ag):
    try:
        ag.model.replay_buffer = None
    except Exception:
        pass
    del ag
    gc.collect()


def train_eval(exp, cell, ov, seed, timesteps, dry, model_dir, sel_hash):
    from src.agents.pcrl_agent import PCRLAgent
    ag = PCRLAgent(algorithm='SAC', physics_weight=0.0, safety_projection=True, w_ls=0.0, version='v2', env_overrides=ov)
    ag.train(total_timesteps=timesteps, n_envs=PROTOCOL['n_envs'], eval_freq=0, seed=seed, log_dir=model_dir,
             model_save_path=os.path.join(model_dir, 'model'), progress_bar=False)
    days = PROTOCOL['days'][:1] if dry else PROTOCOL['days']
    pd_, _, _ = evaluate_method(make_model_policy(ag.model, ag.vec_env), safety=True, overrides=ov, days=days)
    if dry:
        print('  chay thu xong:', {k: pd_[0][k] for k in REQUIRED}, flush=True)
    else:
        save(exp, f'{cell}_seed{seed}' if exp == 'exp2' else f'{cell}_b{timesteps}_seed{seed}', pd_,
             {'cell': cell, 'seed': seed, 'timesteps': timesteps, 'overrides': ov, 'selection_hash': sel_hash})
    _release(ag)


def run_exp2(sel, sel_hash, dry, seeds):
    for s in seeds:
        for cell, ov in cells(sel).items():
            name = f'{cell}_seed{s}'
            if not dry and have('exp2', name):
                print(f'  exp2 {name}: DA CO', flush=True)
                continue
            print(f'  exp2 {name} ...', flush=True)
            d = os.path.join(OUT, 'exp2', 'dry' if dry else '', name)
            train_eval('exp2', cell, ov, s, 2000 if dry else PROTOCOL['timesteps'], dry, d, sel_hash)


def run_exp3(sel, sel_hash, dry, seeds):
    for cell, ov in cells(sel).items():
        name = f'{cell}_reuse200k_seed0'
        if dry or have('exp3', name):
            continue
        print(f'  exp3 {name} ...', flush=True)
        d = os.path.join(OUT, 'exp3', name)
        from src.agents.pcrl_agent import PCRLAgent
        ag = PCRLAgent(algorithm='SAC', physics_weight=0.0, safety_projection=True, w_ls=0.0, version='v2', env_overrides=ov)
        ag.train(total_timesteps=PROTOCOL['timesteps'], n_envs=PROTOCOL['n_envs'], eval_freq=0, seed=0, log_dir=d,
                 model_save_path=os.path.join(d, 'model'), progress_bar=False)
        pd_, _, _ = evaluate_method(make_model_policy(ag.model, ag.vec_env), safety=True, overrides=ov, days=PROTOCOL['days'])
        ref = json.load(open(rec_path('exp2', f'{cell}_seed0'), encoding='utf-8'))
        same = [m['total_cost_adj'] for m in pd_] == [m['total_cost_adj'] for m in ref['per_day']]
        save('exp3', name, pd_, {'cell': cell, 'trung_exp2': same, 'selection_hash': sel_hash})
        _release(ag)
        if not same:
            raise SystemExit(f'DUNG: phep kiem dung lai {cell} KHONG trung Exp2 v3 -> phai huan luyen du 200k cho Exp3')
    for b in PROTOCOL['exp3_budgets']:
        for s in seeds:
            for cell, ov in cells(sel).items():
                name = f'{cell}_b{b}_seed{s}'
                if not dry and have('exp3', name):
                    print(f'  exp3 {name}: DA CO', flush=True)
                    continue
                print(f'  exp3 {name} ...', flush=True)
                d = os.path.join(OUT, 'exp3', 'dry' if dry else '', name)
                train_eval('exp3', cell, ov, s, 2000 if dry else b, dry, d, sel_hash)


def run_exp4(sel, sel_hash, dry, seeds):
    from src.agents.pcrl_agent import PCRLAgent
    for cell, ov in cells(sel).items():
        for s in seeds:
            d = os.path.join(OUT, 'exp2', 'dry' if dry else '', f'{cell}_seed{s}')
            ag = None
            for cond, cov in PROTOCOL['exp4_conditions'].items():
                name = f'{cond}__{cell}_seed{s}'
                if not dry and have('exp4', name):
                    continue
                if ag is None:
                    ag = PCRLAgent(algorithm='SAC', physics_weight=0.0, safety_projection=True, version='v2', env_overrides=ov)
                    ag.load(os.path.join(d, 'model.zip'), os.path.join(d, 'vec_normalize.pkl'))
                    ag.model.replay_buffer = None
                    pol = make_model_policy(ag.model, ag.vec_env)
                o = dict(ov, **{k: v for k, v in cov.items() if k != 'load_scenario'})
                if 'sensor_cfg' in cov:
                    o['sensor_cfg'] = dict(cov['sensor_cfg'])
                load = cov.get('load_scenario', 'hanoi')
                days = PROTOCOL['days'][:1] if dry else PROTOCOL['days']
                print(f'  exp4 {name} ...', flush=True)
                pd_, _, _ = evaluate_method(pol, safety=True, overrides=o, load_scenario=load, days=days)
                if dry:
                    print('  chay thu xong:', {k: pd_[0][k] for k in REQUIRED}, flush=True)
                    break
                save('exp4', name, pd_, {'cell': cell, 'seed': s, 'condition': cond, 'overrides': cov,
                                         'selection_hash': sel_hash})
            if ag is not None:
                _release(ag)
            if dry:
                return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('exp', choices=['exp2', 'exp3', 'exp4'])
    ap.add_argument('--dry', action='store_true')
    ap.add_argument('--seeds', type=int, nargs='*')
    a = ap.parse_args()
    sel, sel_hash = selection()
    if not a.dry:
        check_frozen()
        if a.seeds:
            raise SystemExit('TU CHOI: seed khac giao thuc (chi --dry moi duoc doi)')
    seeds = a.seeds or (PROTOCOL['exp3_seeds'] if a.exp == 'exp3' else PROTOCOL['exp2_seeds'])
    {'exp2': run_exp2, 'exp3': run_exp3, 'exp4': run_exp4}[a.exp](sel, sel_hash, a.dry, seeds)


if __name__ == '__main__':
    main()
