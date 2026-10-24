"""P4 (THAM DO, hau nghiem;. Ban chinh thuc tu phys/p4_gap/v3_explore_draft.py."""
import argparse
import datetime
import hashlib
import json
import os

from src.evaluate import EVAL_DAYS, evaluate_method, make_model_policy
from src.experiments import v3_main as M

ROOT = M.ROOT
OUT = os.path.join(ROOT, 'results', 'v3', 'explore')
EXPLORE_TAG = 'pcrl-v3-explore'
PROTOCOL = {
    'giao_thuc': 'docs/phys/P4_phan_ra_khoang_chenh.md (THAM DO, hau nghiem)', 'date': '2026-10-17',
    'sensor_class': 'A', 'safety_projection': True, 'physics_weight': 0.0, 'learning_code': 'v2', 'algorithm': 'SAC',
    'n_envs': 4, 'timesteps': 200000, 'days': list(EVAL_DAYS), 'seeds': list(range(20)),
    'cells': {
        'O1b_twin_Gthat': {'obs_oracle': 'O1b'},
        'O1b_cb_Gthat': {'obs_sensor': 'O1b', 'sensor_class': 'A', 'guard_source': 'true'},
        'O0_cb_Gthat': {'obs_sensor': 'O0', 'sensor_class': 'A', 'guard_source': 'true'},
    },
    'exp2_cells_diag': ['O0B0', 'O1B0'],
}


def protocol_fp():
    return hashlib.sha256(json.dumps(PROTOCOL, sort_keys=True).encode()).hexdigest()[:16]


def check_explore():
    if M.git_state()['src_dirty']:
        raise SystemExit('TU CHOI: src/ co thay doi chua commit')
    if not M._git('tag', '-l', EXPLORE_TAG):
        raise SystemExit(f'TU CHOI: chua co tag {EXPLORE_TAG}')
    if M._git('diff', EXPLORE_TAG, 'HEAD', '--', 'src'):
        raise SystemExit(f'TU CHOI: git diff {EXPLORE_TAG} HEAD -- src khong rong')


def rec_path(name):
    return os.path.join(OUT, 'records', f'{name}.json')


def diag_path(name):
    return os.path.join(OUT, 'diag_unmet', f'{name}.jsonl')


def have(name):
    p = rec_path(name)
    if not os.path.exists(p):
        return False
    r = json.load(open(p, encoding='utf-8'))
    if r.get('protocol_fp') != protocol_fp():
        raise SystemExit(f'TU CHOI: {p} co dau tay giao thuc khac')
    return True


def save(name, per_day, extra):
    pd_ = [{k: m[k] for k in M.KEEP if k in m} for m in per_day]
    for m in pd_:
        for k in M.REQUIRED:
            if m.get(k) is None or m[k] != m[k]:
                raise SystemExit(f'DUNG: thieu/NaN {k} o {name} ngay {m.get("day")}')
    p = rec_path(name)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    rec = {'name': name, 'protocol_fp': protocol_fp(), 'pcrl_version': 'v3-explore', **M.git_state(),
           'saved_at': datetime.datetime.now().isoformat(timespec='seconds'), 'per_day': pd_, **extra}
    tmp = p + '.tmp'
    json.dump(rec, open(tmp, 'w', encoding='utf-8'), ensure_ascii=False, default=float)
    os.replace(tmp, p)


def _diag_ov(ov, name):
    p = diag_path(name)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    if os.path.exists(p):
        os.remove(p)
    return dict(ov, diag_unmet=True, diag_unmet_path=p)


def run_train(dry):
    from src.agents.pcrl_agent import PCRLAgent
    for s in PROTOCOL['seeds']:
        for cell, ov in PROTOCOL['cells'].items():
            name = f'{cell}_seed{s}'
            if not dry and have(name):
                print(f'  {name}: DA CO', flush=True)
                continue
            d = os.path.join(OUT, 'dry' if dry else '', name)
            print(f'  {name} ...', flush=True)
            ag = PCRLAgent(algorithm='SAC', physics_weight=0.0, safety_projection=True, w_ls=0.0, version='v2', env_overrides=ov)
            ag.train(total_timesteps=2000 if dry else PROTOCOL['timesteps'], n_envs=PROTOCOL['n_envs'], eval_freq=0, seed=s,
                     log_dir=d, model_save_path=os.path.join(d, 'model'), progress_bar=False)
            days = PROTOCOL['days'][:1] if dry else PROTOCOL['days']
            pd_, _, _ = evaluate_method(make_model_policy(ag.model, ag.vec_env), safety=True, overrides=_diag_ov(ov, name), days=days)
            if dry:
                print('  chay thu xong:', {k: pd_[0][k] for k in M.REQUIRED}, flush=True)
                M._release(ag)
                return
            save(name, pd_, {'cell': cell, 'seed': s, 'overrides': ov})
            M._release(ag)


def run_diag_exp2():
    """Danh gia lai checkpoint Exp2 v3 voi diag_unmet. Chi so dieu khien phai TRUNG ban ghi Exp2 (cung env, co chi ghi chep)."""
    from src.agents.pcrl_agent import PCRLAgent
    sel, _h = M.selection()
    for cell, ov in M.cells(sel).items():
        for s in PROTOCOL['seeds']:
            name = f'exp2_{cell}_seed{s}'
            if have(name):
                continue
            d = os.path.join(M.OUT, 'exp2', f'{cell}_seed{s}')
            ag = PCRLAgent(algorithm='SAC', physics_weight=0.0, safety_projection=True, version='v2', env_overrides=ov)
            ag.load(os.path.join(d, 'model.zip'), os.path.join(d, 'vec_normalize.pkl'))
            ag.model.replay_buffer = None
            pd_, _, _ = evaluate_method(make_model_policy(ag.model, ag.vec_env), safety=True, overrides=_diag_ov(ov, name),
                                        days=PROTOCOL['days'])
            ref = json.load(open(M.rec_path('exp2', f'{cell}_seed{s}'), encoding='utf-8'))['per_day']
            same = all(abs(a['total_cost_adj'] - b['total_cost_adj']) == 0.0 and a['unmet_kWh'] == b['unmet_kWh']
                       for a, b in zip(pd_, ref))
            if not same:
                raise SystemExit(f'DUNG: {name} danh gia lai voi diag_unmet KHONG trung ban ghi Exp2 tung bit')
            save(name, pd_, {'cell': cell, 'seed': s, 'overrides': ov, 'trung_exp2_tung_bit': True})
            M._release(ag)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['train', 'diag_exp2'])
    ap.add_argument('--dry', action='store_true')
    a = ap.parse_args()
    if not a.dry:
        check_explore()
    {'train': lambda: run_train(a.dry), 'diag_exp2': run_diag_exp2}[a.stage]()


if __name__ == '__main__':
    main()
