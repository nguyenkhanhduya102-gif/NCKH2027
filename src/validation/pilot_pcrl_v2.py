"""PILOT PCRL v2 — buoc 4 cua."""
import argparse
import datetime
import hashlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.agents.pcrl_agent import PCRLAgent, release_agent
from src.evaluate import (SERVICE_TUNING_DAYS, UNMET_TOL_KWH, RESULTS_DIR,
                          evaluate_method, make_model_policy, load_sb3)
from src.experiments.exp2_ablation import CELLS, CELL_CODE, _git_state
from src.validation.tune_service_weights import TUNING_SEEDS

OUT_DIR = os.path.join(RESULTS_DIR, 'pcrl_v2', 'pilot')
TIMESTEPS = 200000
LAM = 0.1
REPEAT = ('pcrl_full', TUNING_SEEDS[0])

DAY_METRICS = ('unmet_kWh', 'tes_violations', 'soc_out_of_bounds', 'action_std',
               'Q_charge_kWh', 'Q_discharge_kWh', 'total_cost_adj',
               'proj_frac', 'proj_mean_abs', 'a_raw_std', 'a_eff_std')


def params_hash(model):
    h = hashlib.sha256()
    for k, v in sorted(model.policy.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def params_finite(model):
    return all(bool(np.isfinite(v.detach().cpu().numpy()).all())
               for v in model.policy.state_dict().values())


def buffer_diagnostics(agent):
    """Tieu chi 5, doc TRUC TIEP tu replay — phai goi TRUOC `release_agent`."""
    buf = agent.model.replay_buffer
    n = buf.buffer_size if buf.full else buf.pos
    act = buf.actions[:n, :, 0]
    lo, hi = buf.a_lo[:n], buf.a_hi[:n]
    projected = ((hi < 1.0) & (act == hi)) | ((lo > -1.0) & (act == lo))
    lam_now = buf.current_lambda()
    recomputed = (buf.r_base[:n] - lam_now * buf.penalty_raw[:n]).astype(np.float32)
    relabeled = recomputed != buf.rewards[:n]
    cur = agent.callbacks.get('curriculum')
    lam_levels = sorted({w for _, w in cur.history}) if cur is not None else []
    return {
        'n_transitions': int(act.size),
        'n_projected': int(projected.sum()),
        'frac_projected': float(projected.mean()),
        'relabel_actions': bool(buf.relabel_actions),
        'lam_now': float(lam_now),
        'n_lam_levels_applied': len(lam_levels),
        'frac_penalty_raw_gt0': float((buf.penalty_raw[:n] > 0).mean()),
        'n_reward_relabeled': int(relabeled.sum()),
        'frac_reward_relabeled': float(relabeled.mean()),
    }


def checkpoint_roundtrip(log_dir, safety, days, per_day_mem):
    """Tieu chi 1: checkpoint doc lai qua `load_sb3` phai cho DUNG ket qua cua model trong bo nho."""
    model, vn = load_sb3('SAC', os.path.join(log_dir, 'model.zip'),
                         os.path.join(log_dir, 'vec_normalize.pkl'))
    if model is None:
        return {'pass': False, 'reason': 'load_sb3 tra None'}
    pd_, _agg, _ = evaluate_method(make_model_policy(model, vn), safety=safety, days=days[:1])
    a, b = pd_[0]['total_cost_adj'], per_day_mem[0]['total_cost_adj']
    return {'pass': a == b, 'cost_loaded': a, 'cost_memory': b}


def run_one(name, reward_on, projection_on, seed, timesteps, days, out_dir, tag=''):
    agent = PCRLAgent(algorithm='SAC', physics_weight=LAM if reward_on else 0.0,
                      safety_projection=projection_on, w_ls=0.0, version='v2')
    log_dir = os.path.join(out_dir, f'{name}_seed{seed}{tag}')
    agent.train(total_timesteps=timesteps, n_envs=4, eval_freq=0, seed=seed,
                log_dir=log_dir, model_save_path=os.path.join(log_dir, 'model'),
                progress_bar=False)
    diag = buffer_diagnostics(agent)
    finite = params_finite(agent.model)
    phash = params_hash(agent.model)
    pd_, _agg, _ = evaluate_method(make_model_policy(agent.model, agent.vec_env),
                                   safety=projection_on, days=days)
    per_day = [{k: float(m[k]) for k in DAY_METRICS if k in m} | {'day': int(m['day'])}
               for m in pd_]
    rt = checkpoint_roundtrip(log_dir, projection_on, days, pd_)
    release_agent(agent)
    return {'cell': name, 'code': CELL_CODE[name], 'seed': seed, 'tag': tag,
            'reward_on': reward_on, 'projection_on': projection_on,
            'params_finite': finite, 'params_hash': phash, 'roundtrip': rt,
            'buffer': diag, 'per_day': per_day}


def fingerprint(args, days):
    git, dirty = _git_state()
    return {'git': git, 'src_dirty': dirty, 'version': 'v2', 'timesteps': args.timesteps,
            'lam': LAM, 'days': list(days), 'seeds': list(args.seeds),
            'unmet_tol_kWh': UNMET_TOL_KWH}


def record_path(out_dir, name, seed, tag=''):
    return os.path.join(out_dir, 'records', f'{CELL_CODE[name]}_{name}_seed{seed}{tag}.json')


def load_record(path, fp):
    if not os.path.exists(path):
        return None
    with open(path, encoding='utf-8') as f:
        rec = json.load(f)
    if rec.get('fingerprint') != fp:
        raise SystemExit(f'\n[resume] TU CHOI TRON: {path} khac dau tay.\n'
                         f'  cu:  {rec.get("fingerprint")}\n  moi: {fp}')
    return rec


def save_record(path, rec):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(rec, f, indent=2, default=float)
    os.replace(tmp, path)


def judge(recs, repeat_rec, n_expected):
    """Cham bay tieu chi. Khong co tham so tu do: moi nguong lay tu."""
    main = [r for r in recs if not r['tag']]
    g = {}
    g['1_trained_finite_readable'] = {
        'pass': len(main) == n_expected and all(r['params_finite'] and r['roundtrip']['pass']
                                                for r in main),
        'n_done': len(main), 'n_expected': n_expected}

    full = [r for r in main if r['cell'] == 'pcrl_full']
    over = [(r['seed'], d['day'], d['unmet_kWh']) for r in full for d in r['per_day']
            if d['unmet_kWh'] > UNMET_TOL_KWH]
    g['2_pcrl_full_service'] = {'pass': bool(full) and not over, 'violations': over,
                                'n_day_seed': sum(len(r['per_day']) for r in full)}

    proj = [r for r in main if r['projection_on']]
    tes = {f"{r['code']}_s{r['seed']}": sum(d['tes_violations'] for d in r['per_day'])
           for r in proj}
    g['3_projection_tes_zero'] = {'pass': bool(proj) and all(v == 0 for v in tes.values()),
                                  'tes_violations': tes}

    idle = {}
    for r in main:
        qc = sum(d['Q_charge_kWh'] for d in r['per_day'])
        qd = sum(d['Q_discharge_kWh'] for d in r['per_day'])
        std = float(np.mean([d['action_std'] for d in r['per_day']]))
        idle[f"{r['code']}_s{r['seed']}"] = {'Q_charge_kWh': qc, 'Q_discharge_kWh': qd,
                                             'action_std': std,
                                             'ok': qc > 0 and qd > 0 and std > 0}
    g['4_no_idle_collapse'] = {'pass': bool(idle) and all(v['ok'] for v in idle.values()),
                               'per_checkpoint': idle,
                               'note': 'nguong khoa la action_std > 0; quy uoc du an dung 0,05 de '
                                       'canh bao idle — xem cot action_std'}

    rep = {}
    for r in main:
        b = r['buffer']
        k = f"{r['code']}_s{r['seed']}"
        if r['projection_on']:
            rep[k + '_projected'] = b['relabel_actions'] and b['n_projected'] > 0
        if r['reward_on']:
            rep[k + '_relabeled'] = (b['n_lam_levels_applied'] > 2
                                     and b['n_reward_relabeled'] > 0
                                     and b['frac_penalty_raw_gt0'] > 0)
    g['5_replay_mechanisms_active'] = {'pass': bool(rep) and all(rep.values()), 'checks': rep,
                                       'buffer': {f"{r['code']}_s{r['seed']}": r['buffer']
                                                  for r in main}}

    base = next((r for r in main if (r['cell'], r['seed']) == REPEAT), None)
    if base is None or repeat_rec is None:
        g['6_reproducible'] = {'pass': False, 'reason': 'thieu lan chay goc hoac lan lap'}
    else:
        same_p = base['params_hash'] == repeat_rec['params_hash']
        same_d = base['per_day'] == repeat_rec['per_day']
        g['6_reproducible'] = {'pass': same_p and same_d, 'params_hash_equal': same_p,
                               'per_day_equal': same_d, 'cell_seed': list(REPEAT)}

    desc = {}
    for r in main:
        pdays = r['per_day']
        desc[f"{r['code']}_s{r['seed']}"] = {
            k: float(np.mean([d[k] for d in pdays])) for k in
            ('total_cost_adj', 'unmet_kWh', 'proj_frac', 'proj_mean_abs') if k in pdays[0]}
    g['7_descriptive_only'] = {'pass': True, 'values': desc,
                               'note': 'MO TA — khong dung de sua tiep v2 (NHAT_KY 76)'}
    g['GATE_PASS'] = all(v['pass'] for v in g.values() if isinstance(v, dict))
    return g


def main():
    ap = argparse.ArgumentParser(description='Pilot PCRL v2 — cong ky thuat (NHAT_KY 76)')
    ap.add_argument('--timesteps', type=int, default=TIMESTEPS)
    ap.add_argument('--seeds', type=int, nargs='+', default=list(TUNING_SEEDS))
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--dry-run', action='store_true',
                    help='6 000 buoc, 1 seed, 2 ngay, ghi ra --out (mac dinh thu muc tam). '
                         'Chi de kiem duong ong; ket qua KHONG co gia tri.')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    days = list(SERVICE_TUNING_DAYS)
    out_dir = args.out or OUT_DIR
    if args.dry_run:
        args.timesteps, args.seeds, days = 6000, args.seeds[:1], days[:2]
        if args.out is None:
            raise SystemExit('--dry-run can --out tro toi thu muc tam (khong ghi vao results/).')
    fp = fingerprint(args, days)
    if fp['src_dirty'] and not args.dry_run:
        raise SystemExit('TU CHOI: src/ co thay doi chua commit. Commit truoc khi chay pilot.')

    print('=' * 76)
    print(f"PILOT PCRL v2 | {args.timesteps} buoc | seed {args.seeds} | {len(days)} ngay tuning"
          f" | git {fp['git']}{' (DRY-RUN)' if args.dry_run else ''}")
    print('=' * 76)

    jobs = [(n, r, p, s, '') for s in args.seeds for n, r, p, _ in CELLS]
    if REPEAT[1] in args.seeds:
        n, r, p, _ = next(c for c in CELLS if c[0] == REPEAT[0])
        jobs.append((n, r, p, REPEAT[1], '_repeat'))

    recs, repeat_rec = [], None
    for name, reward_on, projection_on, seed, tag in jobs:
        path = record_path(out_dir, name, seed, tag)
        rec = load_record(path, fp) if args.resume else None
        if rec is None:
            t0 = datetime.datetime.now()
            print(f"  [{CELL_CODE[name]} {name}] seed {seed}{tag} ...", flush=True)
            rec = run_one(name, reward_on, projection_on, seed, args.timesteps, days,
                          out_dir, tag)
            rec.update({'fingerprint': fp,
                        'saved_at': datetime.datetime.now().isoformat(timespec='seconds'),
                        'minutes': (datetime.datetime.now() - t0).total_seconds() / 60})
            save_record(path, rec)
        else:
            print(f"  [{CELL_CODE[name]} {name}] seed {seed}{tag}: DA CO -> bo qua")
        if tag:
            repeat_rec = rec
        else:
            recs.append(rec)

    gate = judge(recs, repeat_rec, n_expected=len(CELLS) * len(args.seeds))
    gate['fingerprint'] = fp
    with open(os.path.join(out_dir, 'pilot_gate.json'), 'w', encoding='utf-8') as f:
        json.dump(gate, f, indent=2, default=float, ensure_ascii=False)
    print()
    for k, v in gate.items():
        if isinstance(v, dict) and 'pass' in v:
            print(f"{'PASS' if v['pass'] else 'FAIL'}  {k}")
    print('CONG DAT — duoc dong bang v2' if gate['GATE_PASS']
          else 'CONG TRUOT — KHONG dong bang v2, bao cao lai cho nhom')
    return 0 if gate['GATE_PASS'] else 1


if __name__ == '__main__':
    sys.exit(main())
