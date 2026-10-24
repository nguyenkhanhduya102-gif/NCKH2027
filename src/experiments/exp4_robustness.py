"""EXP4 — BEN VUNG NGOAI PHAN BO (OOD). Viet lai 2026-10-03 theo dac ta da dong bang."""
import argparse
import datetime
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.evaluate import (EVAL_DAYS, REP_DAY, evaluate_method, make_model_policy,
                          safety_from_checkpoint, load_sb3, RESULTS_DIR)
from src.experiments.exp2_ablation import _git_state
from src.experiments.versioning import (add_version_args, results_root, tag_fingerprint,
                                        checkpoint_version)
from src.validation import exp4_protocol as PROTO
from src.validation import exp4_v2_protocol as P4V2
from src.validation import exp2_v2_protocol as P2

OUT_DIR = PROTO.OUT
RECORD_DIR = os.path.join(OUT_DIR, 'records')
PCRL_VERSION = 'v1'
EXP2_DIR = os.path.join(RESULTS_DIR, 'exp2_ablation')
NOMINAL_SOURCE = PROTO.NOMINAL_SOURCE

GROUPS = {'P': PROTO.GROUP_P, 'L': PROTO.GROUP_L,
          'OVERLOAD': PROTO.GROUP_OVERLOAD, 'N': PROTO.GROUP_N}

METRICS = (['unmet_kWh', 'unmet_hours', 'unmet_peak_kW']
           + ['soc_out_of_bounds', 'soc_oob_hours', 'soc_oob_max_depth', 'soc_oob_integral',
              'soc_min_reached']
           + ['total_cost_adj', 'comfort_degree_hours', 'eta_TES', 'physics_violations',
              'avg_SoC', 'action_std']
           + list(PROTO.NUCLEATION_COUNTERS))


def checkpoint_fingerprint(path):
    """SHA-256 cua model.zip. Dung noi dung tep, khong dung mtime: OneDrive dong bo lai se doi."""
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()[:16]


def protocol_fingerprint():
    """Cac hang so DA DONG BANG cua giao thuc. Doi mot trong nhung thu nay la doi thi nghiem."""
    return {
        'primary_outcome': PROTO.PRIMARY_OUTCOME,
        'eval_days': list(PROTO.EVAL_DAYS_EXP4),
        'n_seed': PROTO.N_SEED,
        'cells': PROTO.CELLS,
        'unmet_tol_kWh': PROTO.UNMET_TOL_KWH,
        'p_value_method': PROTO.P_VALUE_METHOD,
        'ci_method': PROTO.CI_METHOD, 'ci_interval': PROTO.CI_INTERVAL,
        'n_bootstrap': PROTO.N_BOOTSTRAP, 'bootstrap_seed': PROTO.BOOTSTRAP_SEED,
        'alternative': PROTO.ALTERNATIVE,
        'primary_family': list(PROTO.PRIMARY_FAMILY), 'multiplicity': PROTO.MULTIPLICITY,
        'conditions': {g: [c[0] for c in items] for g, items in GROUPS.items()},
        'metrics': list(METRICS),
    }


def run_fingerprint(cond_name, overrides, ckpt_fp):
    git, dirty = _git_state()
    fp = tag_fingerprint({'git': git, 'src_dirty': dirty,
            'condition': cond_name, 'overrides': overrides,
            'checkpoint': ckpt_fp, 'protocol': protocol_fingerprint()}, PCRL_VERSION)
    if PCRL_VERSION == 'v2':
        fp['protocol_v2'] = P4V2.protocol_fingerprint()
    return fp


FP_KEYS = ('git', 'src_dirty', 'condition', 'overrides', 'checkpoint', 'protocol',
           'pcrl_version', 'protocol_v2')


def record_path(cond_name, cell, seed):
    code = [c for c, n in PROTO.CELLS.items() if n == cell][0]
    return os.path.join(RECORD_DIR, f'{cond_name}__{code}_{cell}_seed{seed}.json')


def load_record(cond_name, cell, seed, fp):
    p = record_path(cond_name, cell, seed)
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
            f"  Xoa {RECORD_DIR} de chay lai tu dau, hoac quay ve dung git hash cu.")
    return rec


def save_record(cond_name, cell, seed, fp, agg, per_day):
    p = record_path(cond_name, cell, seed)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump({
            'condition': cond_name, 'cell': cell,
            'code': [c for c, n in PROTO.CELLS.items() if n == cell][0],
            'seed': seed, 'days': list(PROTO.EVAL_DAYS_EXP4),
            'fingerprint': fp, 'complete': True,
            'saved_at': datetime.datetime.now().isoformat(timespec='seconds'),
            'agg': agg, 'per_day': per_day,
        }, f, indent=2, default=float)
    os.replace(tmp, p)


def checkpoint_dir(cell, seed):
    return os.path.join(EXP2_DIR, f'{cell}_seed{seed}')


def preflight(seeds):
    """Phai co DU 4 x len(seeds) checkpoint truoc khi chay bat ky dieu kien nao."""
    print(f"Kiem {4 * len(seeds)} checkpoint...")
    missing, fps = [], {}
    for cell in PROTO.CELLS.values():
        for seed in seeds:
            d = checkpoint_dir(cell, seed)
            mz, vn = os.path.join(d, 'model.zip'), os.path.join(d, 'vec_normalize.pkl')
            if not (os.path.exists(mz) and os.path.exists(vn)):
                missing.append(os.path.relpath(d, RESULTS_DIR))
            else:
                got = checkpoint_version(mz)
                if got != PCRL_VERSION:
                    raise SystemExit(f"\n{mz}\n  la checkpoint PCRL {got}, nhung dang chay "
                                     f"Exp4 {PCRL_VERSION}. Khong bao gio tron v1 voi v2.")
                fps[(cell, seed)] = checkpoint_fingerprint(mz)
    if missing:
        raise SystemExit(f"\nTHIEU {len(missing)} checkpoint:\n  " + '\n  '.join(missing[:12])
                         + f"\nExp4 KHONG huan luyen lai (dac ta: retrain_per_scenario=False). "
                           f"Phai co du checkpoint cua Exp2 truoc.")
    print(f"  du {len(fps)} checkpoint, dau tay noi dung da tinh.")
    return fps


def check_nominal_source(seeds):
    """Nominal cua `unmet` BAT BUOC lay tu 80 record Exp2 cu — kiem co day du tu bay gio."""
    src = NOMINAL_SOURCE
    need = {(n, s) for n in PROTO.CELLS.values() for s in seeds}
    have = set()
    if os.path.isdir(src):
        for fn in os.listdir(src):
            if not fn.endswith('.json'):
                continue
            with open(os.path.join(src, fn), encoding='utf-8') as f:
                r = json.load(f)
            if r.get('complete') and r.get('agg', {}).get('unmet_kWh', {}).get('mean') is not None:
                have.add((r['cell'], r['seed']))
    miss = need - have
    if miss:
        raise SystemExit(f"\nNGUON NOMINAL thieu {len(miss)} ban ghi trong {src}\n"
                         f"  thieu: {sorted(miss)[:10]}\n"
                         f"  Dac ta khoa nominal cua `unmet` o 80 record Exp2; khong duoc thay "
                         f"bang service_recheck.json (chi 12 seed).")
    print(f"  nguon nominal: {len(have)} ban ghi co `agg.unmet_kWh.mean` — du.")


def eval_one(cell, seed, overrides, days, rep_day):
    """Mot (o, seed, dieu kien). Goi `evaluate_method()` cua evaluate.py — KHONG tu viet vong."""
    d = checkpoint_dir(cell, seed)
    mz = os.path.join(d, 'model.zip')
    algo = 'SAC'
    model, vecnorm = load_sb3(algo, mz, os.path.join(d, 'vec_normalize.pkl'))
    if model is None:
        raise SystemExit(f"Khong tai duoc {mz}")
    safety, _ = safety_from_checkpoint('PCRL', mz)
    ov = dict(overrides)
    load_scenario = ov.pop('load_scenario', 'hanoi')
    price_scenario = ov.pop('price_scenario', 'tou_evn')
    per_day, agg, _traj = evaluate_method(
        make_model_policy(model, vecnorm), safety=safety, days=days,
        price_scenario=price_scenario, load_scenario=load_scenario,
        rep_day=rep_day, overrides=ov or None)
    if PCRL_VERSION == 'v2':
        P2.require_day_metrics(per_day, where=f'{cell} seed {seed} {overrides}')
        slim = P2.day_record(per_day)
    else:
        slim = [{'day': m['day'], **{k: m.get(k) for k in METRICS}} for m in per_day]
    return {k: agg.get(k) for k in METRICS if k in agg}, slim


def main():
    ap = argparse.ArgumentParser(description='Exp4 — ben vung OOD (chi THU THAP)')
    ap.add_argument('--groups', nargs='+', default=['P', 'L', 'OVERLOAD'],
                    choices=sorted(GROUPS))
    ap.add_argument('--only-seeds', nargs='+', type=int, default=None)
    ap.add_argument('--only-cells', nargs='+', default=None, choices=sorted(PROTO.CELLS))
    ap.add_argument('--resume', action='store_true',
                    help='bo qua ban ghi da xong CHI KHI dau tay khop hoan toan')
    ap.add_argument('--dry-run', action='store_true',
                    help='1 o x 1 seed x 2 ngay moi dieu kien; ghi vao records_dryrun/')
    add_version_args(ap)
    args = ap.parse_args()

    global RECORD_DIR, OUT_DIR, PCRL_VERSION, EXP2_DIR, NOMINAL_SOURCE
    root = results_root(args.pcrl_version, args.results_root)
    PCRL_VERSION = args.pcrl_version
    OUT_DIR = os.path.join(root, os.path.basename(PROTO.OUT))
    RECORD_DIR = os.path.join(OUT_DIR, 'records')
    EXP2_DIR = os.path.join(root, 'exp2_ablation')
    NOMINAL_SOURCE = os.path.join(EXP2_DIR, os.path.basename(PROTO.NOMINAL_SOURCE))
    seeds = args.only_seeds if args.only_seeds is not None else list(range(PROTO.N_SEED))
    cells = ([PROTO.CELLS[c] for c in args.only_cells] if args.only_cells
             else list(PROTO.CELLS.values()))
    days = list(PROTO.EVAL_DAYS_EXP4)
    rep_day = REP_DAY
    if args.dry_run:
        RECORD_DIR = os.path.join(OUT_DIR, 'records_dryrun')
        seeds, cells, days = [0], [PROTO.CELLS['11']], days[:2]
        rep_day = days[0]

    os.makedirs(RECORD_DIR, exist_ok=True)
    print('=' * 94)
    print('EXP4 — BEN VUNG OOD' + ('  [DRY-RUN]' if args.dry_run else '')
          + f' | PCRL {PCRL_VERSION} -> {OUT_DIR}')
    print(f"  cau hoi: {PROTO.PRIMARY_QUESTION}")
    print(f"  ket cuc chinh: {PROTO.PRIMARY_OUTCOME} | {len(days)} ngay | "
          f"{len(cells)} o x {len(seeds)} seed | huan luyen lai: "
          f"{PROTO.RETRAIN_PER_SCENARIO}")
    print('=' * 94)

    ckpt_fps = preflight(seeds)
    if not args.dry_run:
        check_nominal_source(seeds)

    conds = [c for g in args.groups for c in GROUPS[g]]
    print(f"\n{len(conds)} dieu kien: {[c[0] for c in conds]}")
    print(f"Uoc tinh {len(conds) * len(cells) * len(seeds) * len(days) * PROTO.SEC_PER_EPISODE / 3600:.1f} h "
          f"(UOC TINH thuc nghiem, khong phai chac chan)\n")

    done = skipped = 0
    for cond_name, overrides in conds:
        print(f"--- {cond_name}  {overrides} ---")
        for cell in cells:
            for seed in seeds:
                fp = run_fingerprint(cond_name, overrides, ckpt_fps[(cell, seed)])
                if args.resume and load_record(cond_name, cell, seed, fp) is not None:
                    skipped += 1
                    continue
                t0 = datetime.datetime.now()
                agg, per_day = eval_one(cell, seed, overrides, days, rep_day)
                save_record(cond_name, cell, seed, fp, agg, per_day)
                done += 1
                dt = (datetime.datetime.now() - t0).total_seconds()
                u = agg.get('unmet_kWh', {})
                print(f"    {cell:16s} seed {seed:2d}  unmet {u.get('mean', float('nan')):7.3f} "
                      f"kWh/ngay  self {agg.get('n_nucleation_self', {}).get('mean', 0):5.1f}  "
                      f"({dt:.0f} s)")
    print(f"\nXong: {done} ban ghi moi, {skipped} bo qua (dau tay khop). -> {RECORD_DIR}")
    print("Script nay KHONG phan tich. Phan tich: python -m src.validation.exp4_final")


if __name__ == '__main__':
    main()
