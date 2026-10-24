"""CHON w_int va w_unmet tren TAP TUNING RIENG — quy tac."""
import argparse
import itertools
import json
import os

import numpy as np

from src.agents.pcrl_agent import PCRLAgent, release_agent
from src.evaluate import (SERVICE_TUNING_DAYS, UNMET_TOL_KWH, RESULTS_DIR,
                          make_env, run_episode, make_model_policy)

OUT_DIR = os.path.join(RESULTS_DIR, 'service_tuning')

W_INT_GRID = (0.0, 1.0, 5.0, 20.0, 100.0)
W_UNMET_GRID = (0.0, 5.0, 20.0, 100.0)
TIE_REL = 0.02
TUNING_SEEDS = (101, 102, 103)


def tuning_fingerprint(args, days):
    """Nhung gi PHAI giong nhau thi hai tep ket qua moi tron duoc."""
    from src.experiments.exp2_ablation import _git_state
    from src.evaluate import BASE_CONFIG
    from src.agents.env_config import ALGO_DEFAULTS
    h, dirty = _git_state()
    hw = ('n_modules', 'P_discharge_max', 'P_charge_max', 'P_chiller_max',
          'COP_direct', 'COP_charge', 'floor_area', 'plant_topology', 'material')
    return {
        'git': h, 'src_dirty': dirty,
        'tuning_days': list(days), 'tuning_seeds': list(args.seeds),
        'timesteps': args.timesteps,
        'w_int_grid': list(W_INT_GRID), 'w_unmet_grid': list(W_UNMET_GRID),
        'service_supervisor': True,
        'hardware': {k: BASE_CONFIG.get(k) for k in hw},
        'algo_defaults': ALGO_DEFAULTS,
        'rule': 'lexicographic: dich vu -> E_gap -> chi phi -> trong so nho nhat',
        'tie_rel': TIE_REL, 'unmet_tol_kWh': UNMET_TOL_KWH,
    }


ALGO_KEYS = ('tuning_days', 'tuning_seeds', 'timesteps',
             'service_supervisor', 'hardware', 'unmet_tol_kWh', 'algo_defaults')


def load_cached(path, fp, accept_git_change=False):
    """Doc tep da co; None neu chua co. Bao loi neu LECH bat ky khoa thuat toan nao."""
    if not os.path.exists(path):
        return None
    r = json.load(open(path, encoding='utf-8'))
    old = r.get('fingerprint')
    if old is None:
        raise SystemExit(
            f"\n[resume] TU CHOI: {path} khong co fingerprint (tep cua ban cu).\n"
            f"  Xoa thu muc {OUT_DIR} de chay lai tu dau.")
    diff = [k for k in ALGO_KEYS if old.get(k) != fp.get(k)]
    if diff:
        raise SystemExit(
            f"\n[resume] TU CHOI TRON KET QUA: {path}\n"
            f"  lech o cac khoa THUAT TOAN: {diff}\n"
            f"  cu:  {dict((k, old.get(k)) for k in diff)}\n"
            f"  moi: {dict((k, fp.get(k)) for k in diff)}\n"
            f"  Xoa thu muc {OUT_DIR} de chay lai tu dau.")
    if fp.get('src_dirty'):
        raise SystemExit(
            f"\n[resume] TU CHOI: src/ dang co thay doi CHUA COMMIT (src_dirty = True).\n"
            f"  Commit ma nguon truoc khi chay tuning dai, de fingerprint mo ta dung code.")
    if old.get('git') != fp.get('git') or old.get('src_dirty') != fp.get('src_dirty'):
        if not accept_git_change:
            raise SystemExit(
                f"\n[resume] TU CHOI TRON KET QUA: {path}\n"
                f"  git: {old.get('git')} -> {fp.get('git')} | "
                f"src_dirty: {old.get('src_dirty')} -> {fp.get('src_dirty')}\n"
                f"  Neu THAT SU chi doi giao thuc, chay lai voi --accept-git-change.")
        print(f"  [resume] {os.path.basename(path)}: khac git ({old.get('git')} -> "
              f"{fp.get('git')}) nhung moi khoa thuat toan y nguyen -> chap nhan theo co")
    return r


def eval_on_tuning(agent, safety, days, overrides=None):
    """Danh gia PHAI dung DUNG cau hinh env da huan luyen."""
    pol = make_model_policy(agent.model, agent.vec_env)
    rows = []
    for d in days:
        _traj, m = run_episode(make_env(safety=safety, overrides=overrides), d, pol)
        rows.append(m)
    u = np.array([m['unmet_kWh'] for m in rows])
    return {
        'E_unmet_mean': float(u.mean()), 'E_unmet_max': float(u.max()),
        'days_over_tol': int((u > UNMET_TOL_KWH).sum()),
        'P_unmet_max': float(max(m['unmet_peak_kW'] for m in rows)),
        'E_gap_mean': float(np.mean([m['E_gap_kWh'] for m in rows])),
        'P_gap_max': float(max(m['P_gap_max'] for m in rows)),
        'E_int_actual_mean': float(np.mean([m['E_int_actual_kWh'] for m in rows])),
        'P_int_actual_max': float(max(m['P_int_actual_max'] for m in rows)),
        'N_gap': int(sum(m['n_gap'] for m in rows)),
        'N_intervention_actual': int(sum(m['n_intervention_actual'] for m in rows)),
        'total_cost_adj': float(np.mean([m['total_cost_adj'] for m in rows])),
        'soc_out_of_bounds': int(sum(m['soc_out_of_bounds'] for m in rows)),
    }


def main():
    ap = argparse.ArgumentParser(description='Chon trong so dich vu tren tap tuning rieng')
    ap.add_argument('--timesteps', type=int, default=200000)
    ap.add_argument('--seeds', type=int, nargs='+', default=list(TUNING_SEEDS),
                    help='Seed TUNING rieng (mac dinh 101-103), KHONG trung seed Exp2 (0-11)')
    ap.add_argument('--days', type=int, default=0, help='Chi N ngay dau cua tap tuning (0 = du 12)')
    ap.add_argument('--only-config', nargs=2, type=float, default=None,
                    metavar=('W_INT', 'W_UNMET'),
                    help='Chi chay DUNG mot cap trong so, vd --only-config 1 0. Dung de chia nho '
                         'lan chay: moi cap ~1 gio, ket qua luu ngay nen di chuyen hay may ngu '
                         'giua chung deu khong mat viec. Buoc CHON chi chay khi du ca 20 cau hinh.')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--accept-git-change', action='store_true',
                    help='Cho phep tron ket qua khac git hash NEU moi khoa thuat toan y nguyen. '
                         'Mac dinh TU CHOI moi sai khac, ke ca git.')
    args = ap.parse_args()
    days = SERVICE_TUNING_DAYS[:args.days] if args.days else SERVICE_TUNING_DAYS
    os.makedirs(OUT_DIR, exist_ok=True)

    print('=' * 100)
    print(f'CHON TRONG SO DICH VU — o 00 (RL THUAN), {len(days)} ngay tuning, '
          f'{len(args.seeds)} seed, {args.timesteps} buoc')
    print(f'Ngay tuning: {days}')
    print(f'Nguong dich vu: {UNMET_TOL_KWH} kWh/ngay')
    print('=' * 100)

    fp = tuning_fingerprint(args, days)
    full_grid = list(itertools.product(W_INT_GRID, W_UNMET_GRID))
    if args.only_config:
        wi, wu = args.only_config
        grid = [(a_, b_) for a_, b_ in full_grid if a_ == wi and b_ == wu]
        if not grid:
            raise SystemExit(f'[--only-config] ({wi:g}, {wu:g}) khong nam trong luoi da dong bang '
                             f'W_INT {W_INT_GRID} x W_UNMET {W_UNMET_GRID}')
    else:
        grid = full_grid
    print(f'Luoi {len(grid)} cau hinh x {len(args.seeds)} seed = {len(grid)*len(args.seeds)} lan train\n')
    hdr = (f"{'w_int':>6} {'w_unmet':>8} {'E_unmet':>9} {'ngay>tol':>9} {'E_gap':>9} "
           f"{'E_int thuc':>10} {'N_gap':>5} {'N_int':>6} {'chi phi':>12} {'soc_oob':>8}")
    print(hdr)

    results = []
    for w_int, w_unmet in grid:
        tag = f'wi{w_int:g}_wu{w_unmet:g}'
        path = os.path.join(OUT_DIR, f'{tag}.json')
        if args.resume:
            r = load_cached(path, fp, args.accept_git_change)
            if r is not None:
                print(f"{w_int:6g} {w_unmet:8g} {'(da co)':>9}")
                results.append(r)
                continue
        per_seed = []
        for seed in args.seeds:
            env_ov = {'w_int': w_int, 'w_unmet': w_unmet, 'service_supervisor': True}
            agent = PCRLAgent(algorithm='SAC', physics_weight=0.0, safety_projection=False,
                              w_ls=0.0, env_overrides=env_ov)
            log_dir = os.path.join(OUT_DIR, f'{tag}_seed{seed}')
            agent.train(total_timesteps=args.timesteps, n_envs=4, eval_freq=0, seed=seed,
                        log_dir=log_dir, model_save_path=os.path.join(log_dir, 'model'),
                        progress_bar=False)
            per_seed.append(eval_on_tuning(agent, safety=False, days=days,
                                           overrides=env_ov))
            release_agent(agent)
            del agent
        r = {'w_int': w_int, 'w_unmet': w_unmet, 'seeds': args.seeds,
             'fingerprint': fp, 'per_seed': per_seed}
        for k in per_seed[0]:
            r[k] = float(np.mean([p[k] for p in per_seed]))
        r['days_over_tol_total'] = int(sum(p['days_over_tol'] for p in per_seed))
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(r, f, indent=2, default=float)
        results.append(r)
        print(f"{w_int:6g} {w_unmet:8g} {r['E_unmet_mean']:9.3f} "
              f"{r['days_over_tol_total']:>4d}/{len(days)*len(args.seeds):<4d} "
              f"{r['E_gap_mean']:9.3f} {r['E_int_actual_mean']:10.3f} {r['N_gap']:5.0f} {r['N_intervention_actual']:6.0f} "
              f"{r['total_cost_adj']:12,.0f} {r['soc_out_of_bounds']:8.0f}", flush=True)

    results = []
    for wi, wu in full_grid:
        pth = os.path.join(OUT_DIR, f'wi{wi:g}_wu{wu:g}.json')
        if os.path.exists(pth):
            results.append(json.load(open(pth, encoding='utf-8')))
    print('\n' + '=' * 100)
    print(f'Da co {len(results)}/{len(full_grid)} cau hinh.')
    if len(results) < len(full_grid):
        miss = [f'({wi:g},{wu:g})' for wi, wu in full_grid
                if not os.path.exists(os.path.join(OUT_DIR, f'wi{wi:g}_wu{wu:g}.json'))]
        print('Con thieu: ' + ', '.join(miss))
        print('=> CHUA chon trong so. Chay not cac cau hinh con lai roi chay lai de tong hop.')
        return

    ok = [r for r in results if r['days_over_tol_total'] == 0]
    print(f'1. Dat dich vu (khong ngay nao > {UNMET_TOL_KWH} kWh): {len(ok)}/{len(results)} cau hinh')
    if not ok:
        print('   => KHONG cau hinh nao dat. Phai mo rong luoi trong so hoac xem lai supervisor.')
        best = None
    else:
        e_min = min(r['E_gap_mean'] for r in ok)
        step2 = [r for r in ok if r['E_gap_mean'] <= e_min * (1 + TIE_REL) + 1e-12]
        print(f'2. E_gap nho nhat = {e_min:.4f} kWh -> {len(step2)} cau hinh trong nguong {TIE_REL:.0%}')
        c_min = min(r['total_cost_adj'] for r in step2)
        step3 = [r for r in step2 if r['total_cost_adj'] <= c_min * (1 + TIE_REL)]
        print(f'3. Chi phi thap nhat = {c_min:,.0f} -> {len(step3)} cau hinh')
        best = min(step3, key=lambda r: (r['w_int'] + r['w_unmet']))
        print(f'4. Cap trong so nho nhat -> w_int = {best["w_int"]:g}, w_unmet = {best["w_unmet"]:g}')
        print(f'\n=> CHOT: w_int = {best["w_int"]:g}, w_unmet = {best["w_unmet"]:g}')

    with open(os.path.join(OUT_DIR, 'tuning_summary.json'), 'w', encoding='utf-8') as f:
        json.dump({'days': days, 'grid': grid, 'fingerprint': fp,
                   'results': results, 'chosen': best,
                   'rule': 'lexicographic: dich vu -> E_gap -> chi phi -> trong so nho nhat'},
                  f, indent=2, default=float)
    print(f"\nDa luu -> {os.path.join(OUT_DIR, 'tuning_summary.json')}")


if __name__ == '__main__':
    main()
