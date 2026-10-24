"""A6 — CHAY THU TOAN TUYEN GD0 -> GD3 o quy mo nho."""
import argparse
import glob
import json
import math
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR = os.path.join(ROOT, 'results', 'a6')
LOG_DIR = os.path.join(OUT_DIR, 'logs')

N_DAYS = 3
TIMESTEPS = 20000
SEED = 0

STAGES = [
    ('gd0', 'GD0 — PINN theo tung giai doan',
     [sys.executable, '-m', 'src.validate_pinn_staged', '--quick', '--seeds', '0',
      '--out', 'a6_validation_pinn_staged.json']),
    ('gd1', 'GD1 — 5 cau hinh x 1 kich ban x 1 seed',
     [sys.executable, '-m', 'src.experiments.run_stage1', '--timesteps', str(TIMESTEPS),
      '--seeds', '1', '--scenarios', 'train', '--days', str(N_DAYS)]),
    ('exp1', 'GD2 #1 — sai khac da do trung thuc',
     [sys.executable, '-m', 'src.experiments.exp1_residual', '--days', '7', '20', '141']),
    ('exp2', 'GD2 #2 — ablation 2x2 (bon nhanh, cung seed)',
     [sys.executable, '-m', 'src.experiments.exp2_ablation', '--timesteps', str(TIMESTEPS),
      '--seeds', '1', '--days', str(N_DAYS)]),
    ('exp3', 'GD2 #3 — duong cong hieu qua du lieu',
     [sys.executable, '-m', 'src.experiments.exp3_data_efficiency', '--budgets', str(TIMESTEPS),
      '--seeds', '1', '--days', str(N_DAYS)]),
    ('exp4', 'GD2 #4 — ben vung / sim-to-real',
     [sys.executable, '-m', 'src.experiments.exp4_robustness', '--days', str(N_DAYS)]),
    ('gd3a', 'GD3 — nghiem giai tich Stefan/Neumann',
     [sys.executable, '-m', 'src.validate_stefan']),
    ('gd3b', 'GD3 — chuyen giao 1D -> 3D',
     [sys.executable, '-m', 'src.evaluate_transfer', '--days', str(N_DAYS)]),
]


def _safe(text):
    """Console Windows la cp1258: in thang noi dung log se lam CHINH run_a6 vo (do 23/09)."""
    enc = sys.stdout.encoding or 'utf-8'
    return text.encode(enc, errors='replace').decode(enc, errors='replace')


def v2_stages(data_root):
    common = ['--pcrl-version', 'v2', '--results-root', data_root]
    return [
        ('exp2', 'GD2 #2 — ablation 2x2, PCRL v2 (bon nhanh, cung seed)',
         [sys.executable, '-m', 'src.experiments.exp2_ablation', '--timesteps', str(TIMESTEPS),
          '--seeds', '1', '--days', str(N_DAYS)] + common),
        ('exp2f', 'GD2 #2 — phan tich cuoi Exp2 v2, che do smoke (NHAT_KY 93)',
         [sys.executable, '-m', 'src.validation.exp2_v2_final', '--smoke', '--records',
          os.path.join(data_root, 'exp2_ablation', 'records')]),
        ('exp3', 'GD2 #3 — hieu qua du lieu, PCRL v2 (dry-run cua script)',
         [sys.executable, '-m', 'src.experiments.exp3_data_efficiency', '--dry-run'] + common),
        ('exp4', 'GD2 #4 — ben vung OOD, PCRL v2 (dry-run, doc checkpoint exp2 o tren)',
         [sys.executable, '-m', 'src.experiments.exp4_robustness', '--dry-run'] + common),
    ]


def run_stage(key, title, cmd):
    print(f"\n{'=' * 84}\n[{key}] {title}\n{'=' * 84}", flush=True)
    log = os.path.join(LOG_DIR, f'{key}.log')
    t0 = time.time()
    with open(log, 'w', encoding='utf-8', errors='replace') as fp:
        p = subprocess.run(cmd, cwd=ROOT, stdout=fp, stderr=subprocess.STDOUT)
    dt = time.time() - t0
    tail = ''
    with open(log, encoding='utf-8', errors='replace') as fp:
        lines = fp.read().splitlines()
    tail = '\n'.join(lines[-12:])
    ok = p.returncode == 0
    print(_safe(f"{'DAT' if ok else 'HONG'} | exit {p.returncode} | {dt / 60:.1f} phut | {log}"))
    if not ok:
        print(_safe('--- 12 dong cuoi ---\n' + tail))
    return {'key': key, 'ok': ok, 'returncode': p.returncode, 'minutes': dt / 60, 'log': log}


def find_nan(obj, path=''):
    """Moi NaN/Inf trong ket qua JSON — tieu chi 1."""
    bad = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            bad += find_nan(v, f'{path}.{k}')
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad += find_nan(v, f'{path}[{i}]')
    elif isinstance(obj, float) and not math.isfinite(obj):
        bad.append(path)
    return bad


def check_checkpoints(base=None, version=None):
    """Tieu chi 2 + 3: moi checkpoint .zip phai co .config.json kem seed va git hash."""
    print(f"\n{'=' * 84}\nKIEM TRA CHECKPOINT (tieu chi 2, 3)\n{'=' * 84}")
    base = base or os.path.join(ROOT, 'results')
    zips = [p for p in glob.glob(os.path.join(base, '**', '*.zip'), recursive=True)
            if '_archive' not in p]
    rows, ok_all = [], True
    for z in zips:
        cfg_path = z[:-4] + '.config.json'
        if not os.path.exists(cfg_path):
            rows.append((z, 'THIEU config.json')); ok_all = False; continue
        cfg = json.load(open(cfg_path, encoding='utf-8'))
        miss = [k for k in ('seed', 'git', 'env_config_eval', 'total_timesteps')
                if cfg.get(k) in (None, {})]
        if miss:
            rows.append((z, f'THIEU khoa {miss}')); ok_all = False
        elif version and cfg.get('pcrl_version', 'v1') != version:
            rows.append((z, f"pcrl_version = {cfg.get('pcrl_version', 'v1')} != {version}"))
            ok_all = False
        else:
            rows.append((z, f"seed={cfg['seed']} git={cfg['git']} "
                            f"buoc={cfg['total_timesteps']}"))
    for z, msg in rows:
        print(f"  {os.path.relpath(z, ROOT):58s} {msg}")
    if not zips:
        print("  (khong tim thay checkpoint nao)"); ok_all = False
    return ok_all, len(zips)


BENIGN_NAN = (('eta_TES',),
              ('wilcoxon',),
              ('sources.command', 'Q2'),
              ('sources.command', 'Q3'),
              ('per_day', '.ovl_'))


def _is_benign(path):
    low = path.lower()
    return any(all(tok.lower() in low for tok in rule) for rule in BENIGN_NAN)


def v2_json_targets(data_root):
    """Exp3/Exp4 ban viet lai chi ghi ban ghi tung lan chay (phan tich nam o *_final.py)."""
    t = {'exp2': os.path.join(data_root, 'exp2_ablation', 'exp2_ablation.json')}
    for name, sub in (('exp3', 'exp3_data_efficiency'), ('exp4', 'exp4_robustness')):
        recs = sorted(glob.glob(os.path.join(data_root, sub, 'records_dryrun', '*.json')))
        for i, r in enumerate(recs):
            t[f'{name}_{i}'] = r
        if not recs:
            t[name] = os.path.join(data_root, sub, 'records_dryrun', '(khong co ban ghi)')
    return t


def check_json_outputs(targets=None):
    """Tieu chi 1 (NaN) + 6 (script thong ke doc duoc ket qua ghep cap)."""
    print(f"\n{'=' * 84}\nKIEM TRA KET QUA JSON (tieu chi 1, 5, 6)\n{'=' * 84}")
    targets = targets or {
        'stage1': os.path.join(ROOT, 'results', 'stage1', 'stage1_summary.json'),
        'exp1': os.path.join(ROOT, 'results', 'exp1_residual', 'exp1_residual.json'),
        'exp2': os.path.join(ROOT, 'results', 'exp2_ablation', 'exp2_ablation.json'),
        'exp3': os.path.join(ROOT, 'results', 'exp3_data_efficiency',
                             'exp3_data_efficiency.json'),
        'exp4': os.path.join(ROOT, 'results', 'exp4_robustness', 'exp4_robustness.json'),
    }
    ok_all = True
    for name, path in targets.items():
        if not os.path.exists(path):
            print(f"  {name:8s} THIEU FILE {os.path.relpath(path, ROOT)}"); ok_all = False; continue
        data = json.load(open(path, encoding='utf-8'))
        allnan = find_nan(data)
        benign = [p for p in allnan if _is_benign(p)]
        nans = [p for p in allnan if not _is_benign(p)]
        wil = [p for p in _walk_keys(data) if 'wilcoxon' in p.lower()]
        flag = 'DAT' if not nans else f'{len(nans)} NaN'
        if nans:
            ok_all = False
        print(f"  {name:8s} {flag:12s} Wilcoxon/ghep cap: {len(wil):3d} truong"
              f"{f' | {len(benign)} NaN hop le (xem BENIGN_NAN)' if benign else ''}")
        for p in nans[:6]:
            print(f"      NaN tai {p}")
    return ok_all


def _walk_keys(obj, path=''):
    if isinstance(obj, dict):
        out = []
        for k, v in obj.items():
            out.append(f'{path}.{k}')
            out += _walk_keys(v, f'{path}.{k}')
        return out
    return []


def check_reproducible(version='v1', out_dir=None):
    """Tieu chi 7: cung seed -> cung ket qua. Huan luyen 2 lan o ngan sach rat nho va so."""
    print(f"\n{'=' * 84}\nKIEM TRA TAI LAP (tieu chi 7)\n{'=' * 84}")
    from src.agents.pcrl_agent import PCRLAgent
    from src.evaluate import EVAL_DAYS, evaluate_method, make_model_policy
    costs = []
    for rep in (1, 2):
        agent = PCRLAgent(algorithm='SAC', physics_weight=0.1, safety_projection=True, w_ls=0.0,
                          version=version)
        log_dir = os.path.join(out_dir or OUT_DIR, f'repro_{rep}')
        agent.train(total_timesteps=3000, n_envs=2, eval_freq=0, seed=SEED, log_dir=log_dir,
                    model_save_path=os.path.join(log_dir, 'model'), progress_bar=False)
        pol = make_model_policy(agent.model, agent.vec_env)
        _pd, agg, _ = evaluate_method(pol, safety=True, days=EVAL_DAYS[:N_DAYS])
        costs.append(agg['total_cost_adj']['mean'])
        print(f"  lan {rep}: chi phi tb = {costs[-1]:,.3f} VND/ngay")
    same = abs(costs[0] - costs[1]) < 1e-6
    print(f"  chenh lech = {abs(costs[0] - costs[1]):.6g} -> {'TAI LAP DUOC' if same else 'KHONG TAI LAP'}")
    return same


def main():
    ap = argparse.ArgumentParser(description='A6 — chay thu toan tuyen quy mo nho')
    ap.add_argument('--only', nargs='+', default=None,
                    help='Chi chay cac chang nay (vd: gd1 exp2)')
    ap.add_argument('--skip-repro', action='store_true')
    ap.add_argument('--pcrl-version', dest='pcrl_version', default='v1', choices=('v1', 'v2'))
    args = ap.parse_args()

    global OUT_DIR, LOG_DIR
    data_root = None
    if args.pcrl_version == 'v2':
        OUT_DIR = os.path.join(ROOT, 'results', 'v2', 'a6')
        LOG_DIR = os.path.join(OUT_DIR, 'logs')
        data_root = os.path.join(OUT_DIR, 'data')
        all_stages = v2_stages(data_root)
    else:
        all_stages = STAGES
    os.makedirs(LOG_DIR, exist_ok=True)
    stages = [s for s in all_stages if not args.only or s[0] in args.only]

    from src.evaluate import EVAL_DAYS
    from src.environment.price_load import generate_price_load_data
    _p, _l, wd = generate_price_load_data(n_days=365)
    days = EVAL_DAYS[:N_DAYS]
    kinds = [int(wd[d]) for d in days]
    print(f"Tap ngay A6: {days} | thu trong tuan {kinds} "
          f"(0=T2 ... 6=CN) -> co ngay thuong: {any(k < 6 for k in kinds)}, "
          f"co Chu nhat: {6 in kinds}")
    assert any(k < 6 for k in kinds) and 6 in kinds, 'Tap ngay A6 thieu ngay thuong hoac Chu nhat'

    t0 = time.time()
    results = [run_stage(*s) for s in stages]
    if args.pcrl_version == 'v2':
        ck_ok, n_ck = check_checkpoints(data_root, version='v2')
        js_ok = check_json_outputs(v2_json_targets(data_root))
    else:
        ck_ok, n_ck = check_checkpoints()
        js_ok = check_json_outputs()
    rp_ok = True if args.skip_repro else check_reproducible(args.pcrl_version, OUT_DIR)

    print(f"\n{'=' * 84}\nTONG KET A6\n{'=' * 84}")
    for r in results:
        print(f"  {r['key']:6s} {'DAT' if r['ok'] else 'HONG':5s} {r['minutes']:6.1f} phut")
    print(f"  {'ckpt':6s} {'DAT' if ck_ok else 'HONG':5s} ({n_ck} checkpoint)")
    print(f"  {'json':6s} {'DAT' if js_ok else 'HONG':5s}")
    print(f"  {'repro':6s} {'DAT' if rp_ok else 'HONG':5s}")
    all_ok = all(r['ok'] for r in results) and ck_ok and js_ok and rp_ok
    print(f"\nA6 {'DAT — co the tao tag va bat dau Pha B' if all_ok else 'CHUA DAT — sua roi chay lai'}"
          f" | tong {(time.time() - t0) / 60:.1f} phut")
    summary = {'pcrl_version': args.pcrl_version,
               'stages': results, 'checkpoints_ok': ck_ok, 'n_checkpoints': n_ck,
               'json_ok': js_ok, 'reproducible': rp_ok, 'all_ok': all_ok,
               'days': days, 'timesteps': TIMESTEPS, 'seed': SEED}
    with open(os.path.join(OUT_DIR, 'a6_summary.json'), 'w', encoding='utf-8') as fp:
        json.dump(summary, fp, indent=2, ensure_ascii=False)
    return 0 if all_ok else 1


if __name__ == '__main__':
    sys.exit(main())
