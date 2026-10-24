import os
import sys
import json
import argparse

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.agents.pcrl_agent import PCRLAgent, release_agent
from src.evaluate import (EVAL_DAYS, evaluate_method, make_model_policy,
                          evaluate_no_tes, aggregate)
from src.stats import (summarize, wilcoxon_paired, improvement_pct,
                       holm_adjust, n_needed_for_power)
from src.experiments.versioning import add_version_args, results_root, tag_fingerprint
from src.validation import exp2_v2_protocol as P2

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))), 'results')
OUT_DIR = os.path.join(RESULTS_DIR, 'exp2_ablation')

CELLS = [
    ('rl_thuan',        False, False, 'RL thuan (khong co che nao)'),
    ('reward_only',     True,  False, 'Chi rang buoc mem (reward shaping)'),
    ('projection_only', False, True,  'Chi rang buoc cung (safety projection)'),
    ('pcrl_full',       True,  True,  'PCRL day du (ca hai co che)'),
]

CELL_CODE = {name: f'{int(r)}{int(p)}' for name, r, p, _ in CELLS}
CODE_CELL = {v: k for k, v in CELL_CODE.items()}
RECORD_DIR_NAME = 'records'

MCID_PP = 0.5
PRIMARY_CONTRAST = 'main_reward'
PILOT_SEEDS = 20
SEED_MIN, SEED_PLAN, SEED_MAX = 8, 10, 20
POWER_SIM_MAX = 60


def _git_state():
    """(hash cua HEAD, src/ co thay doi chua commit khong)."""
    import subprocess
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    try:
        h = subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'],
                                    cwd=root, stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None, None
    try:
        dirty = bool(subprocess.check_output(['git', 'status', '--porcelain', '--', 'src'],
                                             cwd=root, stderr=subprocess.DEVNULL).decode().strip())
    except Exception:
        dirty = None
    return h, dirty


def run_fingerprint(args, days):
    """Nhung gi PHAI giong nhau thi cac ban ghi moi tron duoc voi nhau."""
    from src.evaluate import BASE_CONFIG
    from src.agents.env_config import ALGO_DEFAULTS
    env_keys = ('n_modules', 'P_discharge_max', 'P_charge_max', 'P_chiller_max',
                'COP_direct', 'COP_charge', 'floor_area', 'plant_topology', 'material')
    h, dirty = _git_state()
    fp = tag_fingerprint({
        'git': h, 'src_dirty': dirty,
        'timesteps': args.timesteps, 'lam': args.lam, 'algorithm': args.algorithm,
        'days': list(days), 'pilot': bool(args.pilot),
        'env': {k: BASE_CONFIG.get(k) for k in env_keys},
        'algo_defaults': ALGO_DEFAULTS,
    }, args.pcrl_version)
    if args.pcrl_version == 'v2':
        fp['protocol'] = P2.protocol_fingerprint()
    return fp


def record_path(cell, seed):
    return os.path.join(OUT_DIR, RECORD_DIR_NAME, f'{CELL_CODE[cell]}_{cell}_seed{seed}.json')


ALGO_KEYS = ('timesteps', 'lam', 'algorithm', 'days', 'pilot', 'env', 'algo_defaults',
             'pcrl_version', 'protocol')


def load_record(cell, seed, fp, accept_git_change=False):
    """Doc ban ghi da hoan chinh; tra ve None neu thieu/do dang. Bao loi neu KHAC cau hinh."""
    p = record_path(cell, seed)
    if not os.path.exists(p):
        return None
    with open(p, encoding='utf-8') as f:
        rec = json.load(f)
    if not rec.get('complete'):
        print(f"    [resume] {cell} seed {seed}: ban ghi DO DANG -> chay lai")
        return None
    old = rec.get('fingerprint', {})
    if old != fp:
        diff = [k for k in set(old) | set(fp) if old.get(k) != fp.get(k)]
        if accept_git_change and all(old.get(k) == fp.get(k) for k in ALGO_KEYS):
            print(f"    [resume] {cell} seed {seed}: khac git ({old.get('git')} -> {fp.get('git')}) "
                  f"nhung MOI khoa thuat toan giong nhau -> chap nhan theo --accept-git-change")
            rec['_git_accepted'] = old.get('git')
            return rec
        raise SystemExit(
            f"\n[resume] TU CHOI TRON KET QUA: {p}\n"
            f"  ban ghi cu khac cau hinh o cac khoa: {sorted(diff)}\n"
            f"  cu:  {({k: old.get(k) for k in sorted(diff)})}\n"
            f"  moi: {({k: fp.get(k) for k in sorted(diff)})}\n"
            f"  Hai seed huan luyen boi hai phien ban khac nhau KHONG ghep cap duoc.\n"
            f"  Xoa thu muc {os.path.join(OUT_DIR, RECORD_DIR_NAME)} de chay lai tu dau, "
            f"hoac quay ve dung git hash cu.")
    return rec


def save_record(cell, seed, fp, agg, per_day, base_cost, saving, per_day_full=None):
    """Ghi NGAY sau moi (o, seed) — khong doi het mot o (yeu cau."""
    import datetime
    p = record_path(cell, seed)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump({
            'cell': cell, 'code': CELL_CODE[cell], 'seed': seed,
            'fingerprint': fp, 'complete': True,
            'saved_at': datetime.datetime.now().isoformat(timespec='seconds'),
            'baseline_cost': base_cost, 'saving_pct': saving,
            'agg': agg, 'per_day_cost': per_day,
            'per_day': per_day_full,
        }, f, indent=2, default=float)
    os.replace(tmp, p)


def train_cell(name, reward_on, projection_on, lam, timesteps, seed, algorithm, version='v1'):
    agent = PCRLAgent(
        algorithm=algorithm,
        physics_weight=lam if reward_on else 0.0,
        safety_projection=projection_on,
        w_ls=0.0, version=version)
    log_dir = os.path.join(OUT_DIR, f'{name}_seed{seed}')
    agent.train(total_timesteps=timesteps, n_envs=4, eval_freq=0, seed=seed,
                log_dir=log_dir, model_save_path=os.path.join(log_dir, 'model'),
                progress_bar=False)
    return agent


def main():
    ap = argparse.ArgumentParser(description='Thi nghiem 2: ablation kep 2x2')
    ap.add_argument('--timesteps', type=int, default=200000)
    ap.add_argument('--seeds', type=int, default=10,
                    help='So hat giong moi o. Chuan moi (phan tich luc kiem dinh 23/09): toi '
                         'thieu 8, ngan sach du kien 10. n = 5 KHONG THE dat p < 0,05 voi '
                         'Wilcoxon ghep cap hai phia (p_min = 0,0625).')
    ap.add_argument('--lam', type=float, default=0.1, help='lambda_0')
    ap.add_argument('--algorithm', default='SAC', choices=['SAC', 'PPO'])
    ap.add_argument('--days', type=int, default=0)
    ap.add_argument('--pilot', action='store_true',
                    help=f'Che do PILOT: {PILOT_SEEDS} seed (0-{PILOT_SEEDS-1}), CHI uoc '
                         'luong phuong sai cua ba contrast. KHONG ket luan hieu qua, KHONG '
                         'cong bo p-value. Xuat SD + phan bo da tru trung binh + so seed can.')
    ap.add_argument('--cells', nargs='+', default=None, metavar='MA',
                    help='Chi chay cac o nay, theo MA O: 00 = rl_thuan, 10 = reward_only, '
                         '01 = projection_only, 11 = pcrl_full (cung nhan ca ten day du). '
                         'Mac dinh: ca bon o. Dung de chia nho lan chay tren may it RAM.')
    ap.add_argument('--only-seeds', nargs='+', type=int, default=None, metavar='N',
                    help='Chi chay cac seed nay. Mac dinh: tat ca. Nen chay XEN KE THEO SEED '
                         '(du bon o cua seed 0 roi moi sang seed 1) vi contrast ghep cap chi '
                         'tinh duoc khi du bon o cua cung mot seed.')
    ap.add_argument('--accept-git-change', action='store_true',
                    help='Cho phep tron ban ghi khac git hash NEU moi khoa thuat toan (so buoc, '
                         'lam, thuat toan, tap ngay, cau hinh env) van y nguyen. Dung khi doi '
                         'GIAO THUC (vd nang so seed pilot) chu KHONG phai doi thuat toan.')
    add_version_args(ap)
    ap.add_argument('--resume', action='store_true',
                    help='Bo qua cac (o, seed) DA CO ban ghi hoan chinh. Tu choi tron ket qua '
                         'khac git hash hoac khac cau hinh.')
    args = ap.parse_args()
    if args.pilot:
        args.seeds = PILOT_SEEDS
    global OUT_DIR
    OUT_DIR = os.path.join(results_root(args.pcrl_version, args.results_root), 'exp2_ablation')
    if args.pcrl_version == 'v2' and not args.results_root:
        want = {'timesteps': P2.TIMESTEPS, 'lam': P2.LAM, 'seeds': P2.N_SEED,
                'days': 0, 'algorithm': 'SAC', 'pilot': False}
        got = {'timesteps': args.timesteps, 'lam': args.lam, 'seeds': args.seeds,
               'days': args.days, 'algorithm': args.algorithm, 'pilot': args.pilot}
        lech = {k: (got[k], want[k]) for k in want if got[k] != want[k]}
        if lech:
            raise SystemExit(f'Exp2 v2 lech giao thuc (NHAT_KY 93): {lech} (nhan, can)')

    if args.cells:
        chosen = set()
        for c in args.cells:
            if c in CODE_CELL:
                chosen.add(CODE_CELL[c])
            elif c in CELL_CODE:
                chosen.add(c)
            else:
                raise SystemExit(
                    f"[--cells] khong nhan ra '{c}'. Ma o hop le: "
                    + ', '.join(f'{CELL_CODE[n]} = {n}' for n, _, _, _ in CELLS))
        args.cell_list = [n for n, _, _, _ in CELLS if n in chosen]
    else:
        args.cell_list = [n for n, _, _, _ in CELLS]
    args.seed_list = (sorted(set(args.only_seeds)) if args.only_seeds
                      else list(range(args.seeds)))
    bad = [s for s in args.seed_list if not 0 <= s < args.seeds]
    if bad:
        raise SystemExit(f"[--only-seeds] ngoai mien 0..{args.seeds - 1}: {bad}")

    os.makedirs(OUT_DIR, exist_ok=True)
    days = EVAL_DAYS[:args.days] if args.days else EVAL_DAYS

    print('=' * 76)
    print('THI NGHIEM 2 - ABLATION KEP 2x2 (de cuong muc 7, GD2 #2)'
          f' | PCRL {args.pcrl_version} -> {OUT_DIR}')
    print('=' * 76)
    print(f'{args.algorithm} | {args.timesteps} buoc | {args.seeds} seed/o | '
          f'lambda_0 = {args.lam} | {len(days)} ngay danh gia\n')

    _pd, base_agg, _ = evaluate_no_tes(days=days)
    base_per_day = _pd
    base_cost = base_agg['total_cost_adj']['mean']
    print(f"Baseline (khong tru lanh): {base_cost:.0f} VND/ngay\n")

    fp = run_fingerprint(args, days)
    out = {'config': vars(args), 'fingerprint': fp, 'baseline': base_agg, 'cells': {}}
    per_day_cost = {}
    cell_by_name = {n: (r, p, d) for n, r, p, d in CELLS}

    recs = {}
    for seed in args.seed_list:
        for name in args.cell_list:
            reward_on, projection_on, _desc = cell_by_name[name]
            if args.resume:
                rec = load_record(name, seed, fp, args.accept_git_change)
                if rec is not None:
                    print(f"  [{CELL_CODE[name]} {name}] seed {seed}: DA CO -> bo qua", flush=True)
                    recs[(name, seed)] = rec
                    continue
            print(f"  [{CELL_CODE[name]} {name}] seed {seed} ...", flush=True)
            agent = train_cell(name, reward_on, projection_on, args.lam,
                               args.timesteps, seed, args.algorithm, args.pcrl_version)
            policy = make_model_policy(agent.model, agent.vec_env)
            pd_, agg, _rep = evaluate_method(policy, safety=projection_on, days=days)
            P2.require_day_metrics(pd_, where=f'{name} seed {seed}')
            per_day = [m['total_cost_adj'] for m in pd_]
            saving = improvement_pct(agg['total_cost_adj']['mean'], base_cost)
            save_record(name, seed, fp, agg, per_day, base_cost, saving, P2.day_record(pd_))
            recs[(name, seed)] = {'agg': agg, 'per_day_cost': per_day, 'saving_pct': saving}
            del policy
            release_agent(agent)
            del agent

    for name, reward_on, projection_on, desc in CELLS:
        rows = []
        for seed in range(args.seeds):
            r = recs.get((name, seed))
            if r is None:
                try:
                    r = load_record(name, seed, fp, args.accept_git_change)
                except SystemExit:
                    raise
            if r is not None:
                rows.append((seed, r))
        if not rows:
            continue
        cell = {'desc': desc, 'reward_on': reward_on, 'projection_on': projection_on,
                'code': CELL_CODE[name], 'seeds_done': [s for s, _ in rows], 'per_seed': {}}
        aggs = [r['agg'] for _, r in rows]
        for key in ('total_cost', 'peak_grid', 'eta_TES', 'comfort_degree_hours',
                    'physics_violations', 'tes_violations'):
            cell['per_seed'][key] = summarize([a[key]['mean'] for a in aggs])
        sav_by_seed = [r['saving_pct'] for _, r in rows]
        cell['saving_pct'] = summarize(sav_by_seed)
        cell['saving_pct_per_seed'] = sav_by_seed
        cell['saving_pct_by_seed'] = {str(s): r['saving_pct'] for s, r in rows}
        out['cells'][name] = cell
        per_day_cost[name] = list(np.mean(
            np.array([r['per_day_cost'] for _, r in rows]), axis=0))
        print(f"  [{CELL_CODE[name]}] {name}: {len(rows)} seed {cell['seeds_done']} | "
              f"tiet kiem {cell['saving_pct']['mean']:+.2f} +- {cell['saving_pct']['std']:.2f} %")

    complete_seeds = sorted(s for s in range(args.seeds)
                            if all(str(s) in out['cells'].get(n, {}).get('saving_pct_by_seed', {})
                                   for n, _, _, _ in CELLS))
    out['complete_seeds'] = complete_seeds
    missing = [(CELL_CODE[n], s) for n, _, _, _ in CELLS for s in range(args.seeds)
               if str(s) not in out['cells'].get(n, {}).get('saving_pct_by_seed', {})]
    out['missing'] = missing
    print(f"\nSeed co DU bon o (ghep cap duoc): {complete_seeds}")
    if missing:
        print(f"Con thieu {len(missing)} ban ghi (ma_o, seed): {missing}")
        print("  -> chay tiep cac lenh con lai roi chay lai voi --resume de tong hop.")
    if len(out['cells']) < len(CELLS) or not complete_seeds:
        path = os.path.join(OUT_DIR, 'exp2_ablation.json')
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(out, f, indent=2, default=float)
        print(f"\nCHUA DU bon o -> chua tinh contrast. Da luu tien do -> {path}")
        return

    def sav(n):
        return out['cells'][n]['saving_pct']['mean']

    out['contributions'] = {
        'reward_alone': sav('reward_only') - sav('rl_thuan'),
        'projection_alone': sav('projection_only') - sav('rl_thuan'),
        'both': sav('pcrl_full') - sav('rl_thuan'),
        'interaction': (sav('pcrl_full') - sav('rl_thuan')
                        - (sav('reward_only') - sav('rl_thuan'))
                        - (sav('projection_only') - sav('rl_thuan'))),
        'note': ('interaction > 0 nghia la hai co che BO TRO nhau (tong hop lon '
                 'hon tong cac phan rieng le) - day chinh la luan diem "hai co '
                 'che mem/cung SONG SONG" o muc 6.2.4. interaction ~ 0 nghia la '
                 'chung doc lap; < 0 nghia la chung chong lan chuc nang.'),
    }

    S = {n: out['cells'][n]['saving_pct_by_seed'] for n in out['cells']}
    n_seed = len(complete_seeds)
    contrasts = {}
    if n_seed >= 1 and len(S) == 4:
        pick = lambda n: np.array([S[n][str(sd)] for sd in complete_seeds])
        a = pick('pcrl_full')
        b = pick('reward_only')
        c = pick('projection_only')
        d = pick('rl_thuan')
        contrasts = {
            'main_reward': (a + b) / 2 - (c + d) / 2,
            'main_projection': (a + c) / 2 - (b + d) / 2,
            'interaction': a - b - c + d,
        }

    out['contrasts_by_seed'] = {
        'n_seed': n_seed,
        'seeds': complete_seeds,
        'don_vi': 'seed',
        'giai_thich': 'Moi contrast tinh tren TUNG seed (bon o ghep cap theo seed), roi kiem dinh '
                      'cac gia tri do so voi 0. SD cua contrast tuong tac la so lieu pilot de chot '
                      'ngan sach seed — khong duoc gia dinh bang 2*sigma.',
    }
    out['contrasts_by_seed'].update({
        'mcid_pp': MCID_PP, 'primary_contrast': PRIMARY_CONTRAST,
        'seed_min': SEED_MIN, 'seed_plan': SEED_PLAN, 'seed_max': SEED_MAX,
        'power_sim_max': POWER_SIM_MAX,
    })
    for cname, vals in contrasts.items():
        entry = dict(summarize(list(vals)))
        sd = entry.get('std', float('nan'))
        entry['sd'] = sd
        entry['centered'] = [float(v - np.mean(vals)) for v in vals]
        n_req, pw = n_needed_for_power(sd, MCID_PP, n_max=POWER_SIM_MAX)
        entry['n_seed_can_cho_MCID'] = n_req
        entry['luc_tai_n_do'] = float(pw) if np.isfinite(pw) else None
        if args.pilot:
            entry['wilcoxon_vs_0'] = None
            entry['ghi_chu'] = ('PILOT: chi uoc luong phuong sai. Khong ket luan hieu qua, '
                                'khong cong bo p-value tu 6 seed.')
        else:
            entry['wilcoxon_vs_0'] = wilcoxon_paired(list(vals), [0.0] * len(vals))
        out['contrasts_by_seed'][cname] = entry

    if not args.pilot and contrasts:
        family = {k: out['contrasts_by_seed'][k].get('wilcoxon_vs_0', {}).get('p_value')
                  for k in contrasts if k != PRIMARY_CONTRAST}
        for k, padj in holm_adjust(family).items():
            out['contrasts_by_seed'][k]['p_holm'] = padj
        _p = out['contrasts_by_seed'][PRIMARY_CONTRAST].get('wilcoxon_vs_0', {}).get('p_value')
        out['contrasts_by_seed'][PRIMARY_CONTRAST]['p_holm'] = (
            float(_p) if _p is not None and np.isfinite(_p) else None)
        out['contrasts_by_seed']['ghi_chu_holm'] = (
            f"'{PRIMARY_CONTRAST}' la contrast CHINH, chi dinh TRUOC khi chay -> khong hieu chinh. "
            f"Hai contrast con lai thuoc mot ho va da hieu chinh Holm.")

    out['wilcoxon_day'] = {
        'don_vi': 'ngay',
        'canh_bao': 'Bien thien THEO NGAY cua chi phi da gop trung binh cac seed. KHONG phai kiem '
                    'dinh theo seed; khong dung de ket luan ve dong gop cua hai co che.'}
    for name in ('rl_thuan', 'reward_only', 'projection_only'):
        if name in per_day_cost and 'pcrl_full' in per_day_cost:
            out['wilcoxon_day'][f'pcrl_full_vs_{name}'] = wilcoxon_paired(
                per_day_cost['pcrl_full'], per_day_cost[name], alternative='less')

    path = os.path.join(OUT_DIR, 'exp2_ablation.json')
    with open(path, 'w') as f:
        json.dump(out, f, indent=2, default=float)

    print('-' * 76)
    if not args.pilot:
        print(f"Dong gop rieng cua reward shaping : {out['contributions']['reward_alone']:+.2f} %")
        print(f"Dong gop rieng cua projection     : {out['contributions']['projection_alone']:+.2f} %")
        print(f"Ca hai (PCRL day du)              : {out['contributions']['both']:+.2f} %")
        print(f"Tuong tac giua hai co che         : {out['contributions']['interaction']:+.2f} %")
        print('-' * 76)
    if args.pilot:
        print(f"PILOT {n_seed} SEED — CHI uoc luong phuong sai. Khong ket luan hieu qua.")
        print(f"MCID da chot = {MCID_PP} d.p.t. | contrast chinh = {PRIMARY_CONTRAST}")
        print(f"  {'contrast':18s} {'SD':>8s} {'n can':>7s} {'luc tai n do':>13s}")
        for cname in ('main_reward', 'main_projection', 'interaction'):
            e = out['contrasts_by_seed'].get(cname)
            if e:
                n_req = e['n_seed_can_cho_MCID']
                star = ' *' if cname == PRIMARY_CONTRAST else ''
                print(f"  {cname:18s} {e['sd']:8.3f} "
                      f"{(str(n_req) if n_req else f'>{POWER_SIM_MAX}'):>7s} "
                      f"{e['luc_tai_n_do']:13.2f}{star}")
        print(f"  (* = contrast chinh; nguong toi thieu {SEED_MIN}, du kien {SEED_PLAN}, "
              f"toi da {SEED_MAX})")
        print("  KHONG in gia tri trung binh cua contrast o che do pilot — chi SD va phan bo da "
              "tru trung binh nam trong JSON.")
    else:
        print(f"CONTRAST THEO SEED (n = {n_seed}) — don vi kiem dinh dung:")
        for cname in ('main_reward', 'main_projection', 'interaction'):
            e = out['contrasts_by_seed'].get(cname)
            if e:
                star = ' *' if cname == PRIMARY_CONTRAST else ''
                print(f"  {cname:16s} {e['mean']:+7.3f} +- {e['std']:6.3f} "
                      f"CI95 [{e['ci95_low']:+.3f}, {e['ci95_high']:+.3f}] "
                      f"p = {e['wilcoxon_vs_0']['p_value']} "
                      f"p_holm = {e.get('p_holm')}{star}")
        print(f"  (* = contrast chinh, khong hieu chinh Holm; hai cai con lai da hieu chinh)")
    print(f"\nDa luu -> {path}")


if __name__ == '__main__':
    main()
