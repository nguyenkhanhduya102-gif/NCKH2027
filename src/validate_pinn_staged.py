import os
import sys
import json
import argparse

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.pinn.staged_stefan import (
    make_physics, train_0a, train_0b, train_0c, train_0d,
    eval_field_0a, eval_field_0b, eval_field_0c_0d, rmse_vs,
    fdm_heat1d, fdm_heat_2region, _tau_of_t,
)
from src.digital_twin.pcm_model import PCMModel
from src.stats import summarize

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
PINN_DIR = os.path.join(RESULTS_DIR, 'pinn')

PASS_CRITERIA = {
    'rmse_T_vs_neumann_max': 0.25,
    'front_mean_err_pct_max': 2.0,
    'energy_balance_excess_max': 0.05,
}


def run_twin(p, n_nodes=800, DT=1.0, U_AMB=1e5, sample_times=None):
    model = PCMModel(length=p.L, n_nodes=n_nodes, T_init=p.T_init,
                     T_amb=p.T_wall, U_amb=U_AMB, material='water')
    sample_times = set(sample_times or [])
    fields, fronts, times = [], [], []
    for step in range(1, int(p.t_end / DT) + 1):
        model.step(np.zeros(model.n_nodes), DT)
        t = step * DT
        if t in sample_times:
            f = model.phase_fraction
            if np.max(f) >= 0.5 and np.min(f) <= 0.5:
                x_front = float(np.interp(0.5, f[::-1], model.x[::-1]))
                fronts.append(p.L - x_front)
            else:
                fronts.append(0.0)
            fields.append(model.T.copy())
            times.append(t)
    return np.array(times), np.array(fronts), np.array(fields), np.array(model.x)


def eval_times(p, n=24, t_min=0.0):
    return np.linspace(t_min + 1e-3, p.t_end, n)


def eval_grid(nx=401):
    return np.linspace(0.0, 1.0, nx)


def energy_balance_error(p, nets, t_min=7.0, n_t=80, n_x=201):
    from src.pinn.staged_stefan import eval_field_0c_0d as _ev, _tau_of_t as _tau

    u = np.linspace(0.0, 1.0, n_t)
    ts = t_min + (p.t_end - t_min) * u ** 2
    x_n = np.linspace(0.0, 1.0, n_x)
    x_m = x_n * p.L
    dx = x_m[1] - x_m[0]

    def _imbalance(T_field, s_m):
        cp = np.where(T_field < p.T_melt, p.cp_s, p.cp_l)
        rho = np.where(T_field < p.T_melt, p.rho_s, p.rho_l)
        E = np.sum(rho * cp * T_field, axis=1) * dx + p.rho_l * p.L_lat * (p.L - s_m)
        dE = E - E[0]
        k = np.where(T_field[:, -1] < p.T_melt, p.k_s, p.k_l)
        q_wall = -k * (T_field[:, -1] - T_field[:, -2]) / dx
        E_out = np.concatenate([[0.0], np.cumsum(0.5 * (q_wall[1:] + q_wall[:-1])
                                                 * np.diff(ts))])
        denom = max(float(np.max(np.abs(E_out))), 1e-9)
        return float(np.max(np.abs(dE + E_out))) / denom, dE, E_out

    T_pinn, s_n = _ev(p, nets, x_n, _tau(p, ts))
    err_pinn, dE, E_out = _imbalance(T_pinn, s_n * p.L)

    T_exact = np.stack([p.T_neumann(x_m, t) for t in ts], axis=0)
    err_exact, _dE_e, _Eo_e = _imbalance(T_exact, p.front(ts))

    return {'energy_balance_rel': err_pinn,
            'energy_balance_rel_analytic': err_exact,
            'energy_balance_excess': err_pinn - err_exact,
            'E_change_J_per_m2': float(dE[-1]),
            'E_through_wall_J_per_m2': float(E_out[-1])}


def front_series(eval_t, front_pinn, front_an, front_twin=None):
    out = {'t_s': [float(t) for t in eval_t],
           'front_pinn_m': [float(v) for v in front_pinn],
           'front_neumann_m': [float(v) for v in front_an]}
    if front_twin is not None:
        out['front_twin_m'] = [float(v) for v in front_twin]
    return out


def run_0a(p, args, seed):
    n_iters = 1000 if args.quick else 5000
    n_coll = 400 if args.quick else (args.n_coll or 800)
    nets, hist = train_0a(p, n_coll=n_coll, n_iters=n_iters, seed=seed, verbose=False)

    x_fdm, times, snaps = fdm_heat1d(p)
    eval_t = eval_times(p, n=14)
    tau_eval = _tau_of_t(p, eval_t)
    x_n = eval_grid()
    rmse_all = []
    with np.errstate(all='ignore'):
        for i, tau in enumerate(tau_eval):
            T_p = eval_field_0a(p, nets['T'], x_n, [tau])[0]
            T_fdm = np.interp(x_n * p.L, x_fdm, snaps[min(i, len(snaps) - 1)])
            rmse_all.append(rmse_vs(T_p, T_fdm))
    return {'RMSE_T_max_vs_fdm': float(np.max(rmse_all)),
            'RMSE_T_avg_vs_fdm': float(np.mean(rmse_all)),
            'n_iters': n_iters, 'n_coll': n_coll}


def run_0b(p, args, seed):
    n_iters = 1000 if args.quick else 5000
    n_coll = 400 if args.quick else (args.n_coll or 800)
    s0 = p.s_max / 2.0
    nets, hist = train_0b(p, s0, n_coll=n_coll, n_iters=n_iters, seed=seed, verbose=False)

    t_ref, snaps, xs_l, xs_s = fdm_heat_2region(p, s0)
    eval_t = eval_times(p, n=14)
    tau_eval = _tau_of_t(p, eval_t)
    x_n = eval_grid()
    rmse_all = []
    for i, tau in enumerate(tau_eval):
        T_p = eval_field_0b(p, nets, x_n, [tau], s0)[0]
        idx = min(int(i * len(snaps) / len(tau_eval)), len(snaps) - 1)
        T_l, T_s = snaps[idx]
        T_ref = np.concatenate([np.interp(x_n[:len(xs_l)] * p.L, xs_l, T_l),
                                np.interp(x_n[len(xs_l):] * p.L, xs_s, T_s)])
        rmse_all.append(rmse_vs(T_p, T_ref))
    return {'interface_x_m': float(p.L - s0),
            'RMSE_T_max_vs_fdm': float(np.max(rmse_all)),
            'RMSE_T_avg_vs_fdm': float(np.mean(rmse_all)),
            'n_coll': n_coll}


def _eval_moving(p, nets, args, tag):
    t_min = 7.0
    eval_t = eval_times(p, n=24, t_min=t_min)
    tau_eval = _tau_of_t(p, eval_t)
    x_n = eval_grid()
    T_p, s_n_p = eval_field_0c_0d(p, nets, x_n, tau_eval)
    x_m = x_n * p.L

    T_ref = np.stack([p.T_neumann(x_m, t) for t in eval_t], axis=0)
    rmse_by_t = np.sqrt(np.mean((T_p - T_ref) ** 2, axis=1))
    front_an = p.front(eval_t)
    front_pinn = s_n_p * p.L
    err_front = np.abs(front_pinn - front_an) / (front_an + 1e-12) * 100.0

    m = {'RMSE_T_avg_vs_Neumann': float(np.mean(rmse_by_t)),
         'RMSE_T_max_vs_Neumann': float(np.max(rmse_by_t)),
         'front_max_err_pct': float(np.max(err_front)),
         'front_mean_err_pct': float(np.mean(err_front)),
         'front_end_m': float(front_pinn[-1]),
         'front_an_end_m': float(front_an[-1])}
    m.update(energy_balance_error(p, nets, t_min=t_min))

    front_twin = None
    if args.twin:
        t_tw, s_tw, T_tw, xs_tw = run_twin(p, sample_times=set(int(t) for t in eval_t))
        rmse_tw, err_front_tw = [], []
        min_front = 3.0 * p.L / 800.0
        for i, t in enumerate(eval_t):
            rmse_tw.append(rmse_vs(T_p[i], np.interp(x_m, xs_tw, T_tw[i])))
            if i < len(s_tw) and s_tw[i] > min_front:
                err_front_tw.append(abs(front_pinn[i] - s_tw[i]) / (s_tw[i] + 1e-12) * 100.0)
        m['RMSE_T_avg_vs_twin'] = float(np.mean(rmse_tw))
        if err_front_tw:
            m['front_max_err_pct_vs_twin'] = float(np.max(err_front_tw))
            m['front_mean_err_pct_vs_twin'] = float(np.mean(err_front_tw))
        front_twin = s_tw

    m['_front_series'] = front_series(eval_t, front_pinn, front_an, front_twin)
    return m


def run_0c(p, args, seed):
    n_iters = 1500 if args.quick else 5000
    n_coll = 400 if args.quick else (args.n_coll or 800)
    nets, _hist = train_0c(p, n_coll=n_coll, n_iters=n_iters, seed=seed, verbose=False)
    m = _eval_moving(p, nets, args, '0C')
    m['n_coll'] = n_coll
    return m


def run_0d(p, args, seed):
    n_iters = 1200 if args.quick else 6000
    n_warmup = 800 if args.quick else 3000
    n_coll = 400 if args.quick else (args.n_coll or 800)
    nets, _hist = train_0d(p, n_coll=n_coll, n_iters=n_iters, n_warmup=n_warmup,
                           w_stefan=args.w_stefan, t_min=args.t_min, seed=seed,
                           verbose=False)
    m = _eval_moving(p, nets, args, '0D')
    m.update({'n_coll': n_coll, 'w_stefan': args.w_stefan, 't_min': args.t_min})
    return m


RUNNERS = {'0a': run_0a, '0b': run_0b, '0c': run_0c, '0d': run_0d}


def aggregate_seeds(per_seed):
    keys = [k for k in per_seed[0] if not k.startswith('_')
            and isinstance(per_seed[0][k], (int, float))]
    return {k: summarize([s[k] for s in per_seed]) for k in keys}


def check_pass(agg):
    checks = {}
    if 'RMSE_T_avg_vs_Neumann' in agg:
        checks['rmse_T'] = agg['RMSE_T_avg_vs_Neumann']['mean'] <= PASS_CRITERIA['rmse_T_vs_neumann_max']
    if 'front_mean_err_pct' in agg:
        checks['front'] = agg['front_mean_err_pct']['mean'] <= PASS_CRITERIA['front_mean_err_pct_max']
    if 'energy_balance_excess' in agg:
        checks['energy_balance'] = (agg['energy_balance_excess']['mean']
                                    <= PASS_CRITERIA['energy_balance_excess_max'])
    return {'checks': checks, 'pass': bool(checks) and all(checks.values())}


def run_convergence(p, args):
    print('\n--- Hoi tu theo do phan giai (0D, so diem collocation) ---')
    rows = []
    for n_coll in args.resolutions:
        args.n_coll = n_coll
        per_seed = [run_0d(p, args, s) for s in args.seeds]
        agg = aggregate_seeds(per_seed)
        rows.append({'n_coll': n_coll,
                     'RMSE_T_avg_vs_Neumann': agg['RMSE_T_avg_vs_Neumann'],
                     'front_mean_err_pct': agg['front_mean_err_pct']})
        print(f"  n_coll = {n_coll:5d} | RMSE_T = "
              f"{agg['RMSE_T_avg_vs_Neumann']['mean']:.4f} +- "
              f"{agg['RMSE_T_avg_vs_Neumann']['std']:.4f} K | front err = "
              f"{agg['front_mean_err_pct']['mean']:.3f} %")

    xs = np.log(np.array([r['n_coll'] for r in rows], dtype=float))
    ys = np.log(np.array([max(r['RMSE_T_avg_vs_Neumann']['mean'], 1e-12) for r in rows]))
    slope = float(np.polyfit(xs, ys, 1)[0]) if len(rows) > 1 else float('nan')
    print(f"  -> bac hoi tu quan sat duoc (do doc log-log): {slope:.3f}")
    return {'rows': rows, 'observed_order': slope}


def run_sensitivity(p, args):
    print('\n--- Khao sat do nhay (0D) ---')
    out = {}
    base_n, base_w, base_t = args.n_coll, args.w_stefan, args.t_min

    for name, values, attr in [('n_coll', [400, 800, 1600], 'n_coll'),
                               ('w_stefan', [0.3, 1.0, 3.0], 'w_stefan'),
                               ('t_min', [3.0, 7.0, 15.0], 't_min')]:
        rows = []
        for v in values:
            setattr(args, attr, v)
            per_seed = [run_0d(p, args, s) for s in args.seeds]
            agg = aggregate_seeds(per_seed)
            rows.append({attr: v,
                         'RMSE_T_avg_vs_Neumann': agg['RMSE_T_avg_vs_Neumann'],
                         'front_mean_err_pct': agg['front_mean_err_pct'],
                         'energy_balance_rel': agg.get('energy_balance_rel')})
            print(f"  {attr} = {v:<8} RMSE_T = "
                  f"{agg['RMSE_T_avg_vs_Neumann']['mean']:.4f} K | front err = "
                  f"{agg['front_mean_err_pct']['mean']:.3f} %")
        out[name] = rows
        args.n_coll, args.w_stefan, args.t_min = base_n, base_w, base_t
    return out


def main():
    ap = argparse.ArgumentParser(
        description='Giai doan 0: kiem chung PINN tren bai toan Stefan')
    ap.add_argument('--stage', default='all', choices=['0a', '0b', '0c', '0d', 'all'])
    ap.add_argument('--quick', action='store_true', help='Smoke test (it vong lap)')
    ap.add_argument('--no-twin', action='store_true', help='Bo qua so sanh voi twin FDM')
    ap.add_argument('--seeds', type=int, nargs='+', default=[0],
                    help='Cac hat giong. De cuong muc 6.5 yeu cau >= 5 cho ket qua cong bo.')
    ap.add_argument('--n-coll', dest='n_coll', type=int, default=None)
    ap.add_argument('--w-stefan', dest='w_stefan', type=float, default=1.0)
    ap.add_argument('--t-min', dest='t_min', type=float, default=7.0)
    ap.add_argument('--convergence', action='store_true',
                    help='Quet do phan giai (hoi tu theo n_coll)')
    ap.add_argument('--resolutions', type=int, nargs='+', default=[200, 400, 800, 1600])
    ap.add_argument('--sensitivity', action='store_true',
                    help='Khao sat do nhay n_coll / w_stefan / t_min')
    ap.add_argument('--out', default='validation_pinn_staged.json')
    args = ap.parse_args()
    args.twin = not args.no_twin

    p = make_physics()
    os.makedirs(PINN_DIR, exist_ok=True)

    print('=' * 76)
    print('GIAI DOAN 0 - KIEM CHUNG PINN BAI TOAN STEFAN')
    print('=' * 76)
    print(f'  alpha_s={p.alpha_s:.3e} | alpha_l={p.alpha_l:.3e} | St={p.St:.4f} | '
          f'lambda={p.lam:.4f} | s_max={p.s_max:.4f} m')
    print(f'  seed: {args.seeds} | tieu chi DAT: {PASS_CRITERIA}\n')

    out = {'params': {'L': p.L, 'T_init': p.T_init, 'T_wall': p.T_wall,
                      't_end': p.t_end, 'St': p.St, 'lambda': p.lam,
                      's_max': p.s_max},
           'criteria': PASS_CRITERIA, 'seeds': args.seeds, 'stages': {}}

    stages = ['0a', '0b', '0c', '0d'] if args.stage == 'all' else [args.stage]
    for st in stages:
        print(f'########## STAGE {st.upper()} ##########')
        per_seed = []
        for seed in args.seeds:
            m = RUNNERS[st](p, args, seed)
            per_seed.append(m)
            print(f"  seed {seed}: " + ' | '.join(
                f"{k} = {v:.4f}" for k, v in m.items()
                if not k.startswith('_') and isinstance(v, float)
                and ('RMSE' in k or 'front_mean' in k or 'energy_balance_excess' == k)))
        agg = aggregate_seeds(per_seed)
        entry = {'aggregate': agg, 'per_seed': [
            {k: v for k, v in s.items() if not k.startswith('_')} for s in per_seed]}
        if '_front_series' in per_seed[0]:
            entry['front_series_seed0'] = per_seed[0]['_front_series']
        if st in ('0c', '0d'):
            entry.update(check_pass(agg))
            print(f"  => {'DAT' if entry['pass'] else 'KHONG DAT'}  {entry['checks']}")
        out['stages'][st] = entry
        print()

    if args.convergence:
        out['convergence'] = run_convergence(p, args)
    if args.sensitivity:
        out['sensitivity'] = run_sensitivity(p, args)

    path = os.path.join(PINN_DIR, args.out)
    with open(path, 'w') as f:
        json.dump(out, f, indent=2, default=float)
    print(f'Da luu -> {path}')

    if '0d' in out['stages']:
        ok = out['stages']['0d'].get('pass')
        print(f"\nKET LUAN GIAI DOAN 0: {'DAT' if ok else 'KHONG DAT'}")
        if not ok:
            print("  Phuong an du phong (da co san, de cuong muc 7 chi dinh): dung")
            print("  mo hinh first-principle rut gon lam nguon residual thay PINN")
            print("  -> src/surrogates/reduced.py (mac dinh cua moi truong).")


if __name__ == '__main__':
    main()
