"""V3 buoc 2 — O1 oracle."""
import argparse
import datetime
import gc
import hashlib
import json
import os

from src.evaluate import EVAL_DAYS, SERVICE_TUNING_DAYS, evaluate_method, make_model_policy
from src.experiments.v3_oracle import git_state, REQUIRED

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, 'results', 'v3', 'o1_oracle')
SELECTION = os.path.join(OUT, 'selection_o1.json')

PROTOCOL = {
    'de_xuat': 'DE_XUAT_SUA_V3_03b muc 1-3', 'date': '2026-10-11',
    'screen_cells': {'O0': None, 'O1a': 'O1a', 'O1b': 'O1b', 'O1c': 'O1c'},
    'selectable': ['O1a', 'O1b'], 'diagnostic_only': ['O1c'], 'o1_nodes': [0, 3, 5],
    'screen_seeds': [101, 102, 103, 104, 105], 'screen_days': list(SERVICE_TUNING_DAYS),
    'main_seeds': list(range(20)), 'main_days': list(EVAL_DAYS),
    'safety_projection': True, 'physics_weight': 0.0, 'pcrl_version': 'v2', 'algorithm': 'SAC',
    'timesteps': 200000, 'n_envs': 4,
    'select_rule': {'svc_mean_delta_u_max': 0.25, 'min_seeds_vraw_down': 4, 'tie_frac_of_O0_vraw': 0.05,
                    'tie_break': ['simpler (O1a)', 'cost']},
    'main_family': ['delta_u', 'delta_v_raw'], 'alternative': 'two-sided', 'multiplicity': 'holm',
    'noninferiority_u_kwh': 0.25,
}


def protocol_fp():
    return hashlib.sha256(json.dumps(PROTOCOL, sort_keys=True).encode()).hexdigest()[:16]


def rec_path(phase, cell, seed):
    return os.path.join(OUT, 'records', f'{phase}_{cell}_seed{seed}.json')


def have(phase, cell, seed):
    p = rec_path(phase, cell, seed)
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


def save(phase, cell, seed, per_day, extra):
    for m in per_day:
        for k in REQUIRED:
            v = m.get(k)
            if v is None or v != v:
                raise SystemExit(f'DUNG: thieu/NaN {k} o {phase} {cell} seed {seed} ngay {m.get("day")}')
    p = rec_path(phase, cell, seed)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    rec = {'phase': phase, 'cell': cell, 'seed': seed, 'protocol_fp': protocol_fp(), **git_state(),
           'saved_at': datetime.datetime.now().isoformat(timespec='seconds'), 'per_day': per_day, **extra}
    tmp = p + '.tmp'
    json.dump(rec, open(tmp, 'w', encoding='utf-8'), ensure_ascii=False, default=float)
    os.replace(tmp, p)


def train_eval(phase, cell, obs_oracle, seed, days, timesteps, dry):
    from src.agents.pcrl_agent import PCRLAgent
    ov = {'obs_oracle': obs_oracle} if obs_oracle else {}
    ag = PCRLAgent(algorithm='SAC', physics_weight=0.0, safety_projection=True, w_ls=0.0,
                   version='v2', env_overrides=ov)
    log_dir = os.path.join(OUT, 'dry' if dry else '', f'{phase}_{cell}_seed{seed}')
    ag.train(total_timesteps=timesteps, n_envs=PROTOCOL['n_envs'], eval_freq=0, seed=seed,
             log_dir=log_dir, model_save_path=os.path.join(log_dir, 'model'), progress_bar=False)
    pd_, _agg, _ = evaluate_method(make_model_policy(ag.model, ag.vec_env), safety=True,
                                   overrides=ov or None, days=days[:2] if dry else days)
    if dry:
        print('  chay thu xong:', {k: pd_[0][k] for k in REQUIRED}, flush=True)
    else:
        save(phase, cell, seed, _clean(pd_), {'obs_oracle': obs_oracle, 'timesteps': timesteps})
    try:
        ag.model.replay_buffer = None
    except Exception:
        pass
    del ag
    gc.collect()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--screen', action='store_true')
    ap.add_argument('--main', action='store_true')
    ap.add_argument('--seeds', type=int, nargs='*')
    ap.add_argument('--timesteps', type=int, default=PROTOCOL['timesteps'])
    ap.add_argument('--dry', action='store_true')
    a = ap.parse_args()
    if not a.dry:
        if git_state()['src_dirty']:
            raise SystemExit('TU CHOI: src/ co thay doi chua commit')
        if a.timesteps != PROTOCOL['timesteps'] or a.seeds:
            raise SystemExit('TU CHOI: timesteps/seed khac giao thuc (chi --dry moi duoc doi)')
    if a.screen:
        seeds = a.seeds or PROTOCOL['screen_seeds']
        for s in seeds:
            for cell, oo in PROTOCOL['screen_cells'].items():
                if not a.dry and have('screen', cell, s):
                    print(f'  screen {cell} seed {s}: DA CO', flush=True)
                    continue
                print(f'  screen {cell} seed {s} ...', flush=True)
                train_eval('screen', cell, oo, s, PROTOCOL['screen_days'], a.timesteps, a.dry)
                print(f'  screen {cell} seed {s}: xong', flush=True)
    if a.main:
        if not os.path.exists(SELECTION):
            raise SystemExit(f'TU CHOI: thieu {SELECTION} — chay python -m src.validation.v3_o1_select')
        sel = json.load(open(SELECTION, encoding='utf-8'))
        if sel['protocol_fp'] != protocol_fp():
            raise SystemExit('TU CHOI: selection_o1.json khac dau tay giao thuc')
        cell = sel['chosen']
        if cell is None:
            print('  Khong ung vien nao dat -> dung buoc 2 (khong chay chinh thuc).')
            return
        for s in (a.seeds or PROTOCOL['main_seeds']):
            if not a.dry and have('main', cell, s):
                print(f'  main {cell} seed {s}: DA CO', flush=True)
                continue
            print(f'  main {cell} seed {s} ...', flush=True)
            train_eval('main', cell, cell, s, PROTOCOL['main_days'], a.timesteps, a.dry)
            print(f'  main {cell} seed {s}: xong', flush=True)


if __name__ == '__main__':
    main()
