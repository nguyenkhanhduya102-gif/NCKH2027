"""EXP3 RECHECK — bo sung hai chi so bi thieu, KHONG huan luyen lai."""
import argparse
import datetime
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.evaluate import (evaluate_method, make_model_policy, load_sb3,
                          safety_from_checkpoint, RESULTS_DIR, REP_DAY)
from src.experiments.exp2_ablation import _git_state
from src.validation.exp3_protocol import BUDGETS, N_SEED, BRANCHES

OUT = os.path.join(RESULTS_DIR, 'exp3_data_efficiency')
RECHECK_DIR = os.path.join(OUT, 'recheck')
SRC_RECORD_DIR = os.path.join(OUT, 'records')
BR = ['pcrl', 'surrogate', 'reward_only', 'pure_rl']
SEEDS = list(range(N_SEED))

NEW_METRICS = ['unmet_peak_kW', 'tes_violations']
OLD_METRICS = ['total_cost_adj', 'comfort_degree_hours', 'physics_violations', 'unmet_kWh',
               'unmet_hours', 'soc_out_of_bounds', 'soc_oob_max_depth', 'soc_oob_integral',
               'eta_TES', 'avg_SoC', 'action_std',
               'a_raw_std', 'a_eff_std', 'proj_frac', 'proj_mean_abs', 'proj_max_abs']
METRICS = OLD_METRICS + NEW_METRICS

BRANCH_SAFETY = {'pcrl': True, 'surrogate': True, 'reward_only': False, 'pure_rl': False}


def ckpt_dir(branch, budget, seed):
    return os.path.join(OUT, f'{branch}_b{budget}_s{seed}')


def record_path(branch, budget, seed):
    return os.path.join(RECHECK_DIR, f'{branch}_b{budget}_s{seed}.json')


def fingerprint():
    git, dirty = _git_state()
    return {'git': git, 'src_dirty': dirty, 'metrics': METRICS,
            'budgets': list(BUDGETS), 'n_seed': N_SEED, 'kind': 'exp3_recheck'}


def save_record(branch, budget, seed, fp, agg, per_day):
    p = record_path(branch, budget, seed)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump({'branch': branch, 'budget': budget, 'seed': seed,
                   'fingerprint': fp, 'complete': True,
                   'saved_at': datetime.datetime.now().isoformat(timespec='seconds'),
                   'agg': agg, 'per_day': per_day}, f, indent=2, default=float)
    os.replace(tmp, p)


def load_record(branch, budget, seed, fp):
    p = record_path(branch, budget, seed)
    if not os.path.exists(p):
        return None
    with open(p, encoding='utf-8') as f:
        r = json.load(f)
    if not r.get('complete'):
        return None
    diff = [k for k in fp if r.get('fingerprint', {}).get(k) != fp[k]]
    if diff:
        raise SystemExit(f"\n[resume] TU CHOI TRON: {p}\n  lech o: {diff}\n"
                         f"  Xoa {RECHECK_DIR} de chay lai tu dau.")
    return r


def eval_one(branch, budget, seed, days):
    d = ckpt_dir(branch, budget, seed)
    mz = os.path.join(d, 'model.zip')
    model, vecnorm = load_sb3('SAC', mz, os.path.join(d, 'vec_normalize.pkl'))
    if model is None:
        raise SystemExit(f"Khong tai duoc {mz}")
    safety, _ = safety_from_checkpoint('PCRL', mz)
    if safety != BRANCH_SAFETY[branch]:
        raise SystemExit(f"CHIEU KHONG KHOP o {branch} b={budget} s={seed}: checkpoint "
                         f"{safety}, dinh nghia nhanh {BRANCH_SAFETY[branch]}")
    per_day, agg, _t = evaluate_method(make_model_policy(model, vecnorm), safety=safety,
                                       days=days, rep_day=REP_DAY)
    slim = [{'day': m['day'], **{k: m.get(k) for k in METRICS}} for m in per_day]
    return {k: agg[k] for k in METRICS if k in agg}, slim


def verify(n, days):
    """DIEU KIEN 4: cac chi so CU phai khop CHINH XAC truoc khi chay toan bo."""
    src = {}
    for f in glob.glob(os.path.join(SRC_RECORD_DIR, '*.json')):
        r = json.load(open(f, encoding='utf-8'))
        src[(r['branch'], r['budget'], r['seed'])] = r
    keys = [(b, x, s) for b in BR for x in BUDGETS for s in SEEDS][:n]
    print(f"KIEM DOI CHIEU tren {len(keys)} checkpoint dau — {len(OLD_METRICS)} chi so cu "
          f"phai khop CHINH XAC\n")
    bad = 0
    for b, x, s in keys:
        agg, _pd = eval_one(b, x, s, days)
        old = src[(b, x, s)]['agg']
        lech = []
        for k in OLD_METRICS:
            if k not in old or k not in agg:
                continue
            a, c = old[k]['mean'], agg[k]['mean']
            if abs(a - c) > 1e-12 * max(1.0, abs(a)):
                lech.append(f"{k}: {a:.10g} -> {c:.10g}")
        mark = 'KHOP' if not lech else 'LECH'
        bad += bool(lech)
        print(f"  {b:12s} b={x:>7,} s={s}  {mark}" + ('' if not lech else '  ' + '; '.join(lech)))
        print(f"      moi: unmet_peak_kW {agg['unmet_peak_kW']['mean']:8.3f} | "
              f"tes_violations {agg['tes_violations']['mean']:8.3f}")
    if bad:
        raise SystemExit(f"\n{bad}/{len(keys)} checkpoint LECH o chi so cu -> KHONG chay toan bo. "
                         f"Danh gia lai khong tai lap duoc thi ket qua recheck vo nghia.")
    print(f"\n{len(keys)}/{len(keys)} khop chinh xac -> du dieu kien chay toan bo 200 checkpoint.")


def main():
    ap = argparse.ArgumentParser(description='Exp3 recheck — bo sung 2 chi so, KHONG huan luyen')
    ap.add_argument('--verify', type=int, default=0, help='kiem N checkpoint dau roi dung')
    ap.add_argument('--resume', action='store_true')
    args = ap.parse_args()

    from src.validation.exp3_protocol import EVAL_DAYS_EXP3
    days = list(EVAL_DAYS_EXP3)

    if args.verify:
        verify(args.verify, days)
        return

    os.makedirs(RECHECK_DIR, exist_ok=True)
    fp = fingerprint()
    keys = [(b, x, s) for b in BR for x in BUDGETS for s in SEEDS]
    print('=' * 86)
    print(f'EXP3 RECHECK — {len(keys)} checkpoint x {len(days)} ngay, KHONG huan luyen lai')
    print(f'  bo sung: {NEW_METRICS}')
    print(f'  ghi vao TEP RIENG: {RECHECK_DIR}')
    print('=' * 86)
    done = skipped = 0
    for b, x, s in keys:
        if args.resume and load_record(b, x, s, fp) is not None:
            skipped += 1
            continue
        t0 = datetime.datetime.now()
        agg, per_day = eval_one(b, x, s, days)
        save_record(b, x, s, fp, agg, per_day)
        done += 1
        dt = (datetime.datetime.now() - t0).total_seconds()
        print(f"  {b:12s} b={x:>7,} s={s}  unmet_peak {agg['unmet_peak_kW']['mean']:7.2f} kW | "
              f"tes_viol {agg['tes_violations']['mean']:7.2f} | ({dt:.0f} s)", flush=True)
    print(f"\nXong: {done} moi, {skipped} bo qua. -> {RECHECK_DIR}")
    print("Ghep bang (branch, budget, seed) trong `exp3_final.py`.")


if __name__ == '__main__':
    main()
