"""V3 buoc 1 — o ORACLE O2B0 va doi chung `projection_only` v2."""
import argparse
import datetime
import gc
import hashlib
import json
import os
import subprocess

from src.evaluate import evaluate_method, make_model_policy, EVAL_DAYS
from src.validation import exp2_v2_protocol as P2

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, 'results', 'v3', 'oracle')
V2_DIR = os.path.join(ROOT, 'results', 'v2', 'exp2_ablation')

PROTOCOL = {
    'de_xuat': 'DE_XUAT_SUA_V3_03 muc 3', 'date': '2026-10-11',
    'cell': 'O2B0', 'obs_oracle': 'bounds', 'safety_projection': True, 'physics_weight': 0.0,
    'pcrl_version': 'v2', 'algorithm': 'SAC', 'timesteps': 200000, 'n_envs': 4,
    'seeds': list(range(20)), 'days': list(EVAL_DAYS), 'ref_cell': 'projection_only (v2, o 01)',
    'family': ['delta_u', 'delta_v_raw'], 'alternative': 'two-sided', 'multiplicity': 'holm',
    'noninferiority_u_kwh': 0.25,
}
REQUIRED = ('unmet_kWh', 'v_raw', 'total_cost_adj')


def protocol_fp():
    return hashlib.sha256(json.dumps(PROTOCOL, sort_keys=True).encode()).hexdigest()[:16]


def git_state():
    run = lambda *a: subprocess.run(['git', *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return {'git_hash': run('rev-parse', '--short', 'HEAD'), 'src_dirty': bool(run('status', '--porcelain', '--', 'src'))}


def rec_path(kind, seed):
    return os.path.join(OUT, 'records', f'{kind}_seed{seed}.json')


def save(kind, seed, per_day, extra):
    p = rec_path(kind, seed)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    for m in per_day:
        for k in REQUIRED:
            v = m.get(k)
            if v is None or v != v:
                raise SystemExit(f'DUNG: thieu/NaN {k} o {kind} seed {seed} ngay {m.get("day")}')
    rec = {'kind': kind, 'seed': seed, 'protocol_fp': protocol_fp(), **git_state(),
           'saved_at': datetime.datetime.now().isoformat(timespec='seconds'), 'per_day': per_day, **extra}
    tmp = p + '.tmp'
    json.dump(rec, open(tmp, 'w', encoding='utf-8'), ensure_ascii=False, default=float)
    os.replace(tmp, p)


def have(kind, seed):
    p = rec_path(kind, seed)
    if not os.path.exists(p):
        return False
    try:
        r = json.load(open(p, encoding='utf-8'))
    except Exception:
        return False
    if r.get('protocol_fp') != protocol_fp():
        raise SystemExit(f'TU CHOI: {p} co dau tay giao thuc khac')
    return True


def _clean(pd_):
    keep = ('day', 'unmet_kWh', 'v_raw', 'v_raw_steps', 'proj_frac', 'p_phys_excess_kWh_raw',
            'p_phys_excess_kWh_proj', 'total_cost_adj', 'soc_oob_integral', 'SoC_end')
    return [{k: m[k] for k in keep if k in m} for m in pd_]


def run_ref(seeds):
    from src.agents.pcrl_agent import PCRLAgent
    for s in seeds:
        if have('ref_projection_only_v2', s):
            print(f'  ref seed {s}: DA CO', flush=True)
            continue
        d = os.path.join(V2_DIR, f'projection_only_seed{s}')
        ag = PCRLAgent(algorithm='SAC', physics_weight=0.0, safety_projection=True, version='v2')
        ag.load(os.path.join(d, 'model.zip'), os.path.join(d, 'vec_normalize.pkl'))
        pd_, _agg, _ = evaluate_method(make_model_policy(ag.model, ag.vec_env), safety=True)
        v2 = json.load(open(os.path.join(V2_DIR, 'records', f'01_projection_only_seed{s}.json'), encoding='utf-8'))
        mine = [m['total_cost_adj'] for m in pd_]
        if mine != v2['per_day_cost']:
            raise SystemExit(f'DUNG: checkpoint projection_only v2 seed {s} KHONG trung tung bit chi phi v2')
        save('ref_projection_only_v2', s, _clean(pd_), {'trung_tung_bit_chi_phi_v2': True})
        print(f'  ref seed {s}: trung tung bit, ghi', flush=True)
        del ag
        gc.collect()


def run_train(seeds, timesteps, dry):
    from src.agents.pcrl_agent import PCRLAgent
    ov = {'obs_oracle': PROTOCOL['obs_oracle']}
    for s in seeds:
        if not dry and have('O2B0', s):
            print(f'  O2B0 seed {s}: DA CO', flush=True)
            continue
        print(f'  O2B0 seed {s} ...', flush=True)
        ag = PCRLAgent(algorithm='SAC', physics_weight=0.0, safety_projection=True, w_ls=0.0,
                       version='v2', env_overrides=ov)
        log_dir = os.path.join(OUT, 'dry' if dry else '', f'O2B0_seed{s}')
        ag.train(total_timesteps=timesteps, n_envs=PROTOCOL['n_envs'], eval_freq=0, seed=s,
                 log_dir=log_dir, model_save_path=os.path.join(log_dir, 'model'), progress_bar=False)
        pd_, _agg, _ = evaluate_method(make_model_policy(ag.model, ag.vec_env), safety=True, overrides=ov,
                                       days=EVAL_DAYS[:2] if dry else None)
        if dry:
            print('  chay thu xong:', {k: pd_[0][k] for k in REQUIRED}, flush=True)
        else:
            save('O2B0', s, _clean(pd_), {'timesteps': timesteps})
            print(f'  O2B0 seed {s}: ghi', flush=True)
        try:
            ag.model.replay_buffer = None
        except Exception:
            pass
        del ag
        gc.collect()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ref', action='store_true')
    ap.add_argument('--train', action='store_true')
    ap.add_argument('--seeds', type=int, nargs='*', default=PROTOCOL['seeds'])
    ap.add_argument('--timesteps', type=int, default=PROTOCOL['timesteps'])
    ap.add_argument('--dry', action='store_true')
    a = ap.parse_args()
    if not a.dry:
        g = git_state()
        if g['src_dirty']:
            raise SystemExit('TU CHOI: src/ co thay doi chua commit')
        if a.timesteps != PROTOCOL['timesteps'] or sorted(a.seeds) != sorted(set(a.seeds)) \
                or any(s not in PROTOCOL['seeds'] for s in a.seeds):
            raise SystemExit('TU CHOI: timesteps/seed khac giao thuc (chi --dry moi duoc doi)')
    if a.ref:
        run_ref(a.seeds)
    if a.train:
        run_train(a.seeds, a.timesteps, a.dry)


if __name__ == '__main__':
    main()
