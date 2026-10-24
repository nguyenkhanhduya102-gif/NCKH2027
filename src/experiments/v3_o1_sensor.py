"""V3 buoc 4 — sang loc O1 CO NHIEU (cong 4,;; Duy duyet toan bo buoc 4, 12/10)."""
import argparse
import datetime
import gc
import hashlib
import json
import os

from src.evaluate import SERVICE_TUNING_DAYS, evaluate_method, make_model_policy
from src.experiments.v3_oracle import git_state, REQUIRED

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, 'results', 'v3', 'o1_sensor')
OFFLINE_GATE = os.path.join(ROOT, 'results', 'v3', 'offline', 'offline_gate.json')

PROTOCOL = {
    'giao_thuc': 'GIAO_THUC_TUNING_V3 muc 1-3; DE_XUAT_SUA_V3_03b muc 4', 'date': '2026-10-12',
    'sensor_class': 'A', 'seeds': [101, 102, 103, 104, 105], 'days': list(SERVICE_TUNING_DAYS),
    'safety_projection': True, 'physics_weight': 0.0, 'pcrl_version': 'v2', 'algorithm': 'SAC',
    'timesteps': 200000, 'n_envs': 4,
    'rule': {'svc_mean_delta_u_max': 0.25, 'min_seeds_vraw_down': 4, 'tie_frac_of_O0_vraw': 0.05,
             'simplicity': ['O1a', 'O1b', 'O1c']},
}


def protocol_fp():
    return hashlib.sha256(json.dumps(PROTOCOL, sort_keys=True).encode()).hexdigest()[:16]


def offline_gate():
    if not os.path.exists(OFFLINE_GATE):
        raise SystemExit(f'TU CHOI: thieu {OFFLINE_GATE} — chay cong 3 truoc')
    raw = open(OFFLINE_GATE, 'rb').read()
    g = json.loads(raw.decode('utf-8'))
    if g.get('src_dirty'):
        raise SystemExit('TU CHOI: offline_gate.json chay voi src ban')
    return g['O1_pass'], hashlib.sha256(raw.replace(b'\r\n', b'\n')).hexdigest()[:16]


def rec_path(cell, seed):
    return os.path.join(OUT, 'records', f'{cell}_seed{seed}.json')


def have(cell, seed):
    p = rec_path(cell, seed)
    if not os.path.exists(p):
        return False
    try:
        r = json.load(open(p, encoding='utf-8'))
    except Exception:
        return False
    if r.get('protocol_fp') != protocol_fp():
        raise SystemExit(f'TU CHOI: {p} co dau tay giao thuc khac')
    return True


def run(cell, seed, timesteps, dry, gate_hash):
    from src.agents.pcrl_agent import PCRLAgent
    ov = {'obs_sensor': cell, 'sensor_class': PROTOCOL['sensor_class']}
    ag = PCRLAgent(algorithm='SAC', physics_weight=0.0, safety_projection=True, w_ls=0.0, version='v2', env_overrides=ov)
    log_dir = os.path.join(OUT, 'dry' if dry else '', f'{cell}_seed{seed}')
    ag.train(total_timesteps=timesteps, n_envs=PROTOCOL['n_envs'], eval_freq=0, seed=seed,
             log_dir=log_dir, model_save_path=os.path.join(log_dir, 'model'), progress_bar=False)
    days = PROTOCOL['days'][:1] if dry else PROTOCOL['days']
    pd_, _agg, _ = evaluate_method(make_model_policy(ag.model, ag.vec_env), safety=True, overrides=ov, days=days)
    keep = ('day', 'unmet_kWh', 'v_raw', 'v_raw_steps', 'proj_frac', 'p_phys_excess_kWh_raw', 'p_phys_excess_kWh_tol',
            'p_phys_excess_steps_tol', 'total_cost_adj', 'soc_oob_integral', 'SoC_end')
    per_day = [{k: m[k] for k in keep if k in m} for m in pd_]
    if dry:
        print('  chay thu xong:', {k: per_day[0][k] for k in REQUIRED}, flush=True)
    else:
        for m in per_day:
            for k in REQUIRED:
                if m.get(k) is None or m[k] != m[k]:
                    raise SystemExit(f'DUNG: thieu/NaN {k} o {cell} seed {seed}')
        p = rec_path(cell, seed)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        rec = {'cell': cell, 'seed': seed, 'protocol_fp': protocol_fp(), 'offline_gate_hash': gate_hash, **git_state(),
               'saved_at': datetime.datetime.now().isoformat(timespec='seconds'), 'per_day': per_day}
        tmp = p + '.tmp'
        json.dump(rec, open(tmp, 'w', encoding='utf-8'), ensure_ascii=False, default=float)
        os.replace(tmp, p)
    try:
        ag.model.replay_buffer = None
    except Exception:
        pass
    del ag
    gc.collect()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, nargs='*')
    ap.add_argument('--timesteps', type=int, default=PROTOCOL['timesteps'])
    ap.add_argument('--dry', action='store_true')
    a = ap.parse_args()
    passed, gate_hash = offline_gate()
    if not a.dry:
        if git_state()['src_dirty']:
            raise SystemExit('TU CHOI: src/ co thay doi chua commit')
        if a.timesteps != PROTOCOL['timesteps'] or a.seeds:
            raise SystemExit('TU CHOI: timesteps/seed khac giao thuc (chi --dry moi duoc doi)')
    if not passed:
        print('Cong 3: khong ung vien O1 nao qua -> DUNG H3a, khong sang loc.')
        return
    cells = ['O0'] + passed
    for s in (a.seeds or PROTOCOL['seeds']):
        for c in cells:
            if not a.dry and have(c, s):
                print(f'  {c} seed {s}: DA CO', flush=True)
                continue
            print(f'  {c} seed {s} ...', flush=True)
            run(c, s, a.timesteps, a.dry, gate_hash)
            print(f'  {c} seed {s}: xong', flush=True)


if __name__ == '__main__':
    main()
