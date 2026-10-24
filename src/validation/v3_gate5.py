"""Cong 5 v3 — A6 rut gon truoc khi dong bang (MANIFEST_V3 muc 1, thiet ke thu gon)."""
import hashlib
import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, 'results', 'v3', 'gate5_a6.json')


def h(path):
    return hashlib.sha256(open(path, 'rb').read().replace(b'\r\n', b'\n')).hexdigest()[:16]


def k1():
    from src.agents.pcrl_agent import PCRLAgent
    from src.evaluate import evaluate_method, make_model_policy
    d = os.path.join(ROOT, 'results/v2/exp2_ablation/projection_only_seed9/')
    ag = PCRLAgent(algorithm='SAC', physics_weight=0.0, safety_projection=True, version='v2')
    ag.load(d + 'model.zip', d + 'vec_normalize.pkl')
    pd_, _, _ = evaluate_method(make_model_policy(ag.model, ag.vec_env), safety=True)
    rec = json.load(open(os.path.join(ROOT, 'results/v2/exp2_ablation/records/01_projection_only_seed9.json'), encoding='utf-8'))
    return [m['total_cost_adj'] for m in pd_] == rec['per_day_cost']


def k2(o1):
    from src.agents.pcrl_agent import PCRLAgent
    from src.evaluate import EVAL_DAYS, evaluate_method, make_model_policy
    out = []
    for rep in range(2):
        ov = {'obs_sensor': o1, 'sensor_class': 'A'}
        ag = PCRLAgent(algorithm='SAC', physics_weight=0.0, safety_projection=True, w_ls=0.0, version='v2', env_overrides=ov)
        d = os.path.join(ROOT, 'results', 'v3', 'gate5_tmp', f'rep{rep}')
        ag.train(total_timesteps=3000, n_envs=4, eval_freq=0, seed=0, log_dir=d, model_save_path=os.path.join(d, 'model'),
                 progress_bar=False)
        pd_, _, _ = evaluate_method(make_model_policy(ag.model, ag.vec_env), safety=True, overrides=ov, days=EVAL_DAYS[:2])
        out.append([m['total_cost_adj'] for m in pd_])
    return out[0] == out[1], out


def k4():
    from src.validation.v3_main_final import analyse_exp2, analyse_exp3
    r = np.random.default_rng(0)
    v0 = {'unmet_kWh': np.abs(r.normal(.4, .4, 20)), 'p_phys_excess_kWh_tol': np.abs(r.normal(.05, .05, 20)),
          'soc_oob_integral': np.abs(r.normal(.2, .1, 20)), 'v_raw': r.normal(5, 2, 20)}
    v2 = {k: v * 0.2 for k, v in v0.items()}
    good = analyse_exp2({k: v * 0.2 + r.normal(0, .01, 20) for k, v in v0.items()}, v0, v2)[2]
    null = analyse_exp2({k: v + r.normal(0, .01, 20) for k, v in v0.items()}, v0, v2)[2]
    b = [12500, 25000, 50000, 100000, 200000]
    mk = lambda f: {'unmet_kWh': np.array([[f * (1.6 - .3 * i) + r.normal(0, .02) for i in range(5)] for _ in range(10)]),
                    'v_raw': np.array([[f * 10 * (1.6 - .3 * i) + r.normal(0, .05) for i in range(5)] for _ in range(10)]),
                    'p_phys_excess_kWh_tol': np.zeros((10, 5))}
    fast = analyse_exp3(b, {'O0B0': mk(1.0), 'O1B0': mk(0.4)})[4]
    same = analyse_exp3(b, {'O0B0': mk(1.0), 'O1B0': mk(1.0)})[4]
    return bool(good and not null and fast and not same)


def run(*args):
    p = subprocess.run([sys.executable, '-m', *args], cwd=ROOT, capture_output=True, text=True,
                       env=dict(os.environ, PYTHONIOENCODING='utf-8'))
    return p.returncode == 0, p.stdout + ' --- stderr (cuoi) --- ' + p.stderr[-400:]


def main():
    git = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(['git', 'status', '--porcelain', '--', 'src'], cwd=ROOT, capture_output=True,
                                text=True).stdout.strip())
    selO1 = json.load(open(os.path.join(ROOT, 'results/v3/o1_sensor/selection_O1.json'), encoding='utf-8'))
    o1 = selO1['O1']
    res = {'git_hash': git, 'src_dirty': dirty}
    res['K1_mac_dinh_trung_v2'] = k1()
    print('K1', res['K1_mac_dinh_trung_v2'], flush=True)
    ok2, costs = k2(o1)
    res['K2_tat_dinh'] = {'pass': ok2, 'chi_phi': costs}
    print('K2', ok2, flush=True)
    ok3, log3 = run('src.validation.v3_gate2_leak')
    res['K3_cong2'] = {'pass': ok3 and 'CONG 2: DAT' in log3, 'log': log3}
    print('K3', res['K3_cong2']['pass'], flush=True)
    res['K4_phan_tich_tong_hop'] = k4()
    print('K4', res['K4_phan_tich_tong_hop'], flush=True)
    sel = {'protocol': 'MANIFEST_V3 muc 3-4 (thu gon); DE_XUAT_SUA_V3_03c', 'O1': o1, 'B1_kappa': None,
           'B1_ly_do': 'cong 3b truot (innovation_gate.json: I1 AUC 0,313) -> dung H3b',
           'b1_threshold': None, 'offline_gate_hash': h(os.path.join(ROOT, 'results/v3/offline/offline_gate.json')),
           'innovation_gate_hash': h(os.path.join(ROOT, 'results/v3/offline/innovation_gate.json')),
           'selection_O1_hash': h(os.path.join(ROOT, 'results/v3/o1_sensor/selection_O1.json')),
           'estimator_tests_hash': h(os.path.join(ROOT, 'results/v3/offline/estimator_tests.json')), 'git': git, 'src_dirty': dirty}
    json.dump(sel, open(os.path.join(ROOT, 'results', 'v3', 'selection.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    k5 = {e: run('src.experiments.v3_main', e, '--dry', '--seeds', '0') for e in ('exp2', 'exp3', 'exp4')}
    res['K5_dry'] = {e: {'pass': v[0] and 'chay thu xong' in v[1].split('--- stderr')[0], 'ma_thoat_0': v[0], 'log': v[1]}
                     for e, v in k5.items()}
    print('K5', {e: v['pass'] for e, v in res['K5_dry'].items()}, flush=True)
    res['cong5_pass'] = bool(res['K1_mac_dinh_trung_v2'] and ok2 and res['K3_cong2']['pass'] and res['K4_phan_tich_tong_hop']
                             and all(v['pass'] for v in res['K5_dry'].values()) and not dirty)
    json.dump(res, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=str)
    print('CONG 5:', 'DAT' if res['cong5_pass'] else 'TRUOT')


if __name__ == '__main__':
    main()
