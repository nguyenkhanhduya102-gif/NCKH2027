"""EXP3 — DUONG CONG HIEU QUA DU LIEU. Viet lai 2026-10-03 theo dac ta da dong bang."""
import argparse
import datetime
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.agents.pcrl_agent import PCRLAgent, release_agent
from src.agents.surrogate_rl_agent import SurrogateRLAgent
from src.evaluate import evaluate_method, make_model_policy, evaluate_no_tes, REP_DAY
from src.experiments.exp2_ablation import _git_state
from src.experiments.versioning import add_version_args, results_root, tag_fingerprint
from src.stats import improvement_pct
from src.validation import exp3_protocol as PROTO
from src.validation import exp3_v2_protocol as P3V2
from src.validation import exp2_v2_protocol as P2

OUT_DIR = PROTO.OUT
RECORD_DIR = os.path.join(OUT_DIR, 'records')

METRICS = (['total_cost_adj', 'comfort_degree_hours', 'physics_violations', 'unmet_kWh',
            'unmet_hours', 'soc_out_of_bounds', 'soc_oob_max_depth', 'soc_oob_integral',
            'eta_TES', 'avg_SoC', 'action_std']
           + list(PROTO.PROJECTION_DIAGNOSTICS))


def protocol_fingerprint():
    return {
        'budgets': list(PROTO.BUDGETS), 'n_seed': PROTO.N_SEED,
        'branches': sorted(PROTO.BRANCHES),
        'eval_days': list(PROTO.EVAL_DAYS_EXP3),
        'primary_outcome': PROTO.PRIMARY_OUTCOME, 'aulc_axis': PROTO.AULC_AXIS,
        'reference_branch': PROTO.REFERENCE_BRANCH, 'target_branch': PROTO.TARGET_BRANCH,
        'anchor_fraction': PROTO.ANCHOR_FRACTION,
        'collect_fraction': PROTO.COLLECT_FRACTION,
        'n_collect_episodes_max': PROTO.N_COLLECT_EPISODES_MAX,
        'p_value_method': PROTO.P_VALUE_METHOD, 'alternative': PROTO.ALTERNATIVE,
        'ci_interval': PROTO.CI_INTERVAL,
        'metrics': list(METRICS),
        'contrasts': {k: list(v) for k, v in PROTO.CONTRASTS.items()},
        'primary_family': list(PROTO.PRIMARY_FAMILY),
        'curriculum': PROTO.CURRICULUM_DECISION,
    }


def run_fingerprint(branch, budget, lam, algorithm, version='v1'):
    from src.evaluate import BASE_CONFIG
    from src.agents.env_config import ALGO_DEFAULTS
    env_keys = ('n_modules', 'P_discharge_max', 'P_charge_max', 'P_chiller_max',
                'COP_direct', 'COP_charge', 'floor_area', 'plant_topology', 'material',
                'w_int', 'w_unmet', 'service_supervisor')
    git, dirty = _git_state()
    collect, rl = PROTO.split_budget(branch, budget)
    fp = tag_fingerprint({'git': git, 'src_dirty': dirty,
            'branch': branch, 'budget': budget, 'lam': lam, 'algorithm': algorithm,
            'collect_samples': collect, 'rl_steps': rl,
            'env': {k: BASE_CONFIG.get(k) for k in env_keys},
            'algo_defaults': ALGO_DEFAULTS,
            'protocol': protocol_fingerprint()}, version)
    if version == 'v2':
        fp['protocol_v2'] = P3V2.protocol_fingerprint()
    return fp


FP_KEYS = ('git', 'src_dirty', 'branch', 'budget', 'lam', 'algorithm',
           'collect_samples', 'rl_steps', 'env', 'algo_defaults', 'protocol',
           'pcrl_version', 'protocol_v2')


def record_path(branch, budget, seed):
    return os.path.join(RECORD_DIR, f'{branch}_b{budget}_s{seed}.json')


def load_record(branch, budget, seed, fp):
    p = record_path(branch, budget, seed)
    if not os.path.exists(p):
        return None
    with open(p, encoding='utf-8') as f:
        rec = json.load(f)
    if not rec.get('complete'):
        print(f"      [resume] ban ghi DO DANG -> chay lai")
        return None
    old = rec.get('fingerprint', {})
    diff = [k for k in FP_KEYS if old.get(k) != fp.get(k)]
    if diff:
        raise SystemExit(
            f"\n[resume] TU CHOI TRON KET QUA: {p}\n"
            f"  lech o cac khoa: {diff}\n"
            f"  Hai diem huan luyen boi hai phien ban khac nhau KHONG nam tren cung mot duong "
            f"cong.\n  Xoa {RECORD_DIR} de chay lai tu dau, hoac quay ve dung git hash cu.")
    return rec


def save_record(branch, budget, seed, fp, agg, per_day, saving, base_cost, used,
                lambda_history=None):
    p = record_path(branch, budget, seed)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump({
            'branch': branch, 'budget': budget, 'seed': seed,
            'twin_samples_used': used, 'days': list(PROTO.EVAL_DAYS_EXP3),
            'fingerprint': fp, 'complete': True,
            'saved_at': datetime.datetime.now().isoformat(timespec='seconds'),
            'baseline_cost': base_cost, 'saving_pct': saving,
            'lambda_history': lambda_history,
            'agg': agg, 'per_day': per_day,
        }, f, indent=2, default=float)
    os.replace(tmp, p)


def train_branch(branch, budget, seed, lam, algorithm, version='v1'):
    """Mot lan huan luyen. Ke toan mau theo `PROTO.split_budget` — tong LUON bang `budget`."""
    collect, rl_steps = PROTO.split_budget(branch, budget)
    if branch == 'surrogate':
        if version != 'v1':
            raise SystemExit('Exp3 v2: nhanh surrogate chua co quyet dinh giao thuc va chua '
                             'kiem thu v2 voi nguon LSTM. Dung --only-branches de bo qua.')
        n_ep = collect // PROTO.STEPS_PER_EPISODE
        agent = SurrogateRLAgent(algorithm=algorithm, physics_weight=lam,
                                 kind='lstm', n_collect_episodes=n_ep,
                                 safety_projection=True, seed=seed)
        agent.build_surrogate(verbose=False)
    else:
        agent = PCRLAgent(algorithm=algorithm,
                          physics_weight=lam if branch in ('pcrl', 'reward_only') else 0.0,
                          safety_projection=(branch == 'pcrl'), w_ls=0.0, version=version)
    log_dir = os.path.join(OUT_DIR, f'{branch}_b{budget}_s{seed}')
    agent.train(total_timesteps=rl_steps, n_envs=4, eval_freq=0, seed=seed,
                log_dir=log_dir, model_save_path=os.path.join(log_dir, 'model'),
                progress_bar=False)
    cur = agent.callbacks.get('curriculum') if hasattr(agent, 'callbacks') else None
    lam_hist = list(cur.history) if cur is not None and getattr(cur, 'history', None) else None
    return agent, collect + rl_steps, lam_hist


def main():
    ap = argparse.ArgumentParser(description='Exp3 — hieu qua du lieu (chi THU THAP)')
    ap.add_argument('--only-branches', nargs='+', default=None, choices=sorted(PROTO.BRANCHES))
    ap.add_argument('--only-budgets', nargs='+', type=int, default=None)
    ap.add_argument('--only-seeds', nargs='+', type=int, default=None)
    ap.add_argument('--lam', type=float, default=0.1)
    ap.add_argument('--algorithm', default='SAC', choices=['SAC', 'PPO'])
    ap.add_argument('--resume', action='store_true',
                    help='bo qua ban ghi da xong CHI KHI dau tay khop hoan toan')
    ap.add_argument('--dry-run', action='store_true',
                    help='1 nhanh x ngan sach nho nhat x 1 seed, 2 ngay; ghi records_dryrun/')
    ap.add_argument('--reuse-check', action='store_true',
                    help='(chi v2) chay DUNG ba phep kiem dung lai cua giao thuc Exp3 v2: pcrl 200k s0, '
                         'reward_only 200k s0, pure_rl 12 500 s0 -> reuse_checks/')
    add_version_args(ap)
    args = ap.parse_args()
    v2 = args.pcrl_version == 'v2'

    global RECORD_DIR, OUT_DIR
    OUT_DIR = os.path.join(results_root(args.pcrl_version, args.results_root),
                           os.path.basename(PROTO.OUT))
    RECORD_DIR = os.path.join(OUT_DIR, 'records')
    if v2:
        branches = args.only_branches or list(P3V2.BRANCHES_TRAIN)
        budgets = args.only_budgets or list(P3V2.BUDGETS_TRAIN)
        seeds = args.only_seeds if args.only_seeds is not None else list(P3V2.SEEDS)
        if not args.reuse_check and not args.dry_run:
            lech = ([b for b in branches if b not in P3V2.BRANCHES_TRAIN]
                    + [g for g in budgets if g not in P3V2.BUDGETS_TRAIN]
                    + [x for x in seeds if x not in P3V2.SEEDS])
            if lech or (not args.results_root and (args.lam != P3V2.LAM or args.algorithm != 'SAC')):
                raise SystemExit(f'Exp3 v2 lech giao thuc (NHAT_KY 109): {lech} | lam {args.lam} '
                                 f'| {args.algorithm}')
    else:
        if args.reuse_check:
            raise SystemExit('--reuse-check chi dung voi --pcrl-version v2.')
        branches = args.only_branches or list(PROTO.BRANCHES)
        budgets = args.only_budgets or list(PROTO.BUDGETS)
        seeds = args.only_seeds if args.only_seeds is not None else list(range(PROTO.N_SEED))
    days = list(PROTO.EVAL_DAYS_EXP3)
    rep_day = REP_DAY
    if args.dry_run:
        RECORD_DIR = os.path.join(OUT_DIR, 'records_dryrun')
        branches, budgets, seeds = ['pcrl', 'reward_only'], [budgets[0]], [0]
        days, rep_day = days[:2], days[0]

    bad = [b for b in budgets if b not in PROTO.BUDGETS]
    if bad:
        raise SystemExit(f"Ngan sach {bad} khong nam trong dac ta {PROTO.BUDGETS}. "
                         f"Them ngan sach moi = doi thi nghiem, phai sua giao thuc truoc.")

    jobs = [(seed, branch, budget) for seed in seeds for branch in branches for budget in budgets]
    if args.reuse_check:
        RECORD_DIR = os.path.join(OUT_DIR, 'reuse_checks')
        jobs = [(s_, b_, g_) for b_, g_, s_ in P3V2.REUSE_CHECKS + (P3V2.PURE_RL_CHECK,)]

    os.makedirs(RECORD_DIR, exist_ok=True)
    print('=' * 94)
    print('EXP3 — HIEU QUA DU LIEU' + ('  [DRY-RUN]' if args.dry_run else '')
          + f' | PCRL {args.pcrl_version} -> {OUT_DIR}')
    print(f"  cau hoi: {PROTO.PRIMARY_QUESTION}")
    print(f"  dai luong chinh: {PROTO.PRIMARY_OUTCOME} ghep cap theo seed "
          f"({PROTO.TARGET_BRANCH} - {PROTO.REFERENCE_BRANCH})")
    print(f"  {len(branches)} nhanh x {len(budgets)} ngan sach x {len(seeds)} seed "
          f"= {len(branches) * len(budgets) * len(seeds)} lan huan luyen | {len(days)} ngay eval")
    if not args.dry_run:
        steps, hours = PROTO.budget_hours(len(seeds), tuple(branches), tuple(budgets))
        print(f"  {steps:,} buoc -> ~{hours:.1f} h (UOC TINH, khong phai chac chan)")
    print('=' * 94)

    print('\nNo-TES (mau so chung)...')
    _pd, base_agg, _r = evaluate_no_tes(days=days, rep_day=rep_day)
    base_cost = base_agg['total_cost_adj']['mean']
    print(f"  chi phi co so = {base_cost:,.0f}\n")

    done = skipped = 0
    for seed, branch, budget in jobs:
        fp = run_fingerprint(branch, budget, args.lam, args.algorithm,
                             args.pcrl_version)
        if args.resume and load_record(branch, budget, seed, fp) is not None:
            skipped += 1
            continue
        t0 = datetime.datetime.now()
        agent, used, lam_hist = train_branch(branch, budget, seed, args.lam,
                                             args.algorithm, args.pcrl_version)
        policy = make_model_policy(agent.model, agent.vec_env)
        per_day, agg, _r2 = evaluate_method(
            policy, safety=agent.safety_projection,
            days=days, rep_day=rep_day)
        saving = improvement_pct(agg['total_cost_adj']['mean'], base_cost)
        if v2:
            P2.require_day_metrics(per_day, where=f'{branch} b{budget} s{seed}')
            slim = P2.day_record(per_day)
        else:
            slim = [{'day': m['day'], **{k: m.get(k) for k in METRICS}} for m in per_day]
        save_record(branch, budget, seed, fp,
                    {k: agg.get(k) for k in METRICS if k in agg}, slim,
                    saving, base_cost, used, lam_hist)
        del policy
        release_agent(agent)
        del agent
        done += 1
        dt = (datetime.datetime.now() - t0).total_seconds()
        pf = agg.get('proj_frac', {}).get('mean', 0.0)
        ar = agg.get('a_raw_std', {}).get('mean', 0.0)
        ae = agg.get('a_eff_std', {}).get('mean', 0.0)
        print(f"  seed {seed:2d} {branch:11s} b={budget:7,d} (twin {used:7,d})  "
              f"tiet kiem {saving:+6.2f} %  a_raw {ar:.3f}/a_eff {ae:.3f}  "
              f"chieu {pf:5.1%}  ({dt / 60:.1f} ph)", flush=True)

    print(f"\nXong: {done} ban ghi moi, {skipped} bo qua (dau tay khop). -> {RECORD_DIR}")
    print("Script nay KHONG phan tich. Phan tich: python -m src.validation.exp3_final")


if __name__ == '__main__':
    main()
