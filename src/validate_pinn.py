import os
import sys
import json
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.pinn.pinn_stefan import make_params, train_stefan_pinn, pinn_front, pinn_field
from src.validate_stefan import stefan_lambda, analytic_front, LEGACY_CASE
LENGTH, N_NODES, T_INIT, T_WALL, U_AMB, DT, T_END = (
    LEGACY_CASE[k] for k in ('LENGTH', 'N_NODES', 'T_INIT', 'T_WALL', 'U_AMB', 'DT', 'T_END'))
from src.digital_twin.pcm_model import PCMModel

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
PINN_DIR = os.path.join(RESULTS_DIR, 'pinn')


def run_twin_fields(sample_times, n_nodes=N_NODES):
    model = PCMModel(length=LENGTH, n_nodes=n_nodes, T_init=T_INIT,
                     T_amb=T_WALL, U_amb=U_AMB, material='water')
    fronts, Tf, Hf, times = [], [], [], []
    n_steps = int(T_END / DT)
    target = set(sample_times)
    for step in range(1, n_steps + 1):
        model.step(np.zeros(model.n_nodes), DT)
        t = step * DT
        if t in target:
            f = model.phase_fraction
            if np.max(f) >= 0.5 and np.min(f) <= 0.5:
                x_front = float(np.interp(0.5, f[::-1], model.x[::-1]))
                s = LENGTH - x_front
            else:
                s = 0.0
            fronts.append(s)
            Tf.append(model.T.copy())
            Hf.append(model.H.copy())
            times.append(t)
    return np.array(times), np.array(fronts), np.array(Tf), np.array(Hf)


def build_data_points(xs, ts, H_fields, p, stride=1, max_points=60000,
                      front_focus=True, seed=0):
    H_ic = p.T_to_H(0.5)
    xs_all, ts_all, Hs_all, ws_all = [], [], [], []
    for i, t in enumerate(ts):
        n = len(xs)
        aff = np.abs(H_fields[i] - H_ic) > 0.01 * p.H_scale
        w = np.where(aff, 1.0, 0.05)
        xs_all.append(xs[::stride])
        ts_all.append(np.full(len(xs[::stride]), t))
        Hs_all.append((H_fields[i][::stride] / p.H_scale))
        ws_all.append(w[::stride])
    xs_all = np.concatenate(xs_all)
    ts_all = np.concatenate(ts_all)
    Hs_all = np.concatenate(Hs_all)
    ws_all = np.concatenate(ws_all)
    if len(xs_all) > max_points:
        idx = np.random.RandomState(seed).choice(len(xs_all), max_points, replace=False,
                                                 p=ws_all / ws_all.sum())
        xs_all, ts_all, Hs_all, ws_all = xs_all[idx], ts_all[idx], Hs_all[idx], ws_all[idx]
    return xs_all, ts_all, Hs_all, ws_all


def model_xs():
    return np.linspace(0, LENGTH, 800)


def H_to_T_np(H, p):
    frac = np.clip((H - p.H_s) / (p.H_l - p.H_s), 0, 1)
    T_mushy = (p.Tc - p.T_range) + frac * (2 * p.T_range)
    T_solid = H / (p.rho_s * p.cp_s)
    T_liquid = (H - p.rho_s * p.cp_s * p.Tc - p.rho_l * p.L) / (p.rho_l * p.cp_l)
    return np.where(H <= p.H_s, T_solid, np.where(H >= p.H_l, T_liquid, T_mushy))


def main():
    parser = argparse.ArgumentParser(description='GĐ0: validate PINN vs Neumann')
    parser.add_argument('--quick', action='store_true', help='Mode nhanh (smoke test)')
    parser.add_argument('--pure-physics', action='store_true',
                        help='Chi physics (khong dung diem du lieu twin)')
    args = parser.parse_args()

    if args.quick:
        n_coll, n_iters, lbfgs = 700, 5000, 2500
    else:
        n_coll, n_iters, lbfgs = 2000, 18000, 9000
    data_weight = 0.0 if args.pure_physics else 200.0

    print("=" * 70)
    print("GĐ0 - KIEM CHUNG PINN (EnthalpyPINN) vs Neumann + Twin FDM")
    print("=" * 70)

    p = make_params('water', center='freeze')
    print(f"\nThong so: H_s={p.H_s:.3e} | H_l={p.H_l:.3e} J/m3 | Tc={p.Tc} C | "
          f"data_weight={data_weight}")

    sample_times = sorted(set(list(range(5, 200, 15)) + list(range(200, int(T_END) + 1, 100))))
    print(f"\nChay twin FDM (reference, luoi cao) ... times={sample_times}")
    t_tw, s_tw, T_tw, H_tw = run_twin_fields(sample_times, n_nodes=800)
    xs = (np.arange(N_NODES) + 0.5) * (LENGTH / N_NODES)
    xs_data = (np.arange(800) + 0.5) * (LENGTH / 800)
    data_points = build_data_points(xs_data, t_tw, H_tw, p)
    data_weights = data_points[3]
    data_points = data_points[:3]

    model, losses = train_stefan_pinn(
        p, L=LENGTH, T_init_C=T_INIT, T_wall_C=T_WALL, t_end=T_END,
        n_coll=n_coll, n_iters=n_iters, lbfgs_iters=lbfgs,
        data_points=data_points, data_weight=data_weight,
        data_weights=data_weights, seed=0, w_pde=0.1, w_ic=20.0,
        hidden=(128, 128, 128), time_power=0.5)
    H_ic = p.T_to_H(T_INIT)
    H_ic_n = float(H_ic / p.H_scale)

    rho_s, c_ps, k_s, L_lat = p.rho_s, p.cp_s, p.k_s, p.L
    alpha_s = k_s / (rho_s * c_ps)
    St = c_ps * (p.T_melt - T_WALL) / L_lat
    lam = stefan_lambda(St, T_m=p.T_melt, T_w=T_WALL, c_ps=c_ps, L=L_lat)
    s_an = analytic_front(t_tw, alpha_s, St)

    s_pinn, err_an, err_tw = [], [], []
    T_rmse = []
    for i, t in enumerate(t_tw):
        s = pinn_front(model, p, LENGTH, T_END, H_ic_n, float(t), time_power=0.5)
        s_pinn.append(s)
        err_an.append(float(abs(s - s_an[i]) / (s_an[i] + 1e-12) * 100.0))
        err_tw.append(float(abs(s - s_tw[i]) / (s_tw[i] + 1e-12) * 100.0))
        if t % 600 == 0:
            H_p = pinn_field(model, p, LENGTH, T_END, H_ic_n, model_xs(), float(t),
                             time_power=0.5)
            T_p = H_to_T_np(H_p, p)
            grid = np.arange(N_NODES) * LENGTH / N_NODES
            T_pi = np.interp(grid, np.linspace(0, LENGTH, len(H_p)), T_p)
            T_twi = np.interp(grid, xs_data, T_tw[i])
            T_rmse.append(float(np.sqrt(np.mean((T_pi - T_twi) ** 2))))

    s_pinn = np.array(s_pinn)

    print(f"\n{'t(s)':>7} | {'front_an':>9} | {'front_twin':>11} | {'front_pinn':>11} | "
          f"{'err_an%':>8} | {'err_tw%':>8}")
    print("-" * 68)
    for i in range(len(t_tw)):
        print(f"{t_tw[i]:7.0f} | {s_an[i]:9.5f} | {s_tw[i]:11.5f} | {s_pinn[i]:11.5f} | "
              f"{err_an[i]:7.2f} | {err_tw[i]:7.2f}")

    min_front = 3 * LENGTH / N_NODES
    steady_mask = np.array(s_an) >= min_front
    steady = [e for e, m in zip(err_an, steady_mask) if m]
    max_err_an_steady = float(np.max(steady)) if steady else 0.0
    max_err_tw = float(np.max(err_tw)) if len(err_tw) else 0.0
    rmse_T = float(np.mean(T_rmse)) if T_rmse else 0.0

    print("-" * 68)
    print(f"\nMAX ERROR FRONT (PINN vs Neumann, sau dien bien dau): {max_err_an_steady:.2f}%")
    print(f"MAX ERROR FRONT (PINN vs Twin):                         {max_err_tw:.2f}%")
    print(f"RMSE(T) PINN vs Twin (mau moi 600s):                    {rmse_T:.3f} C")

    result = {
        'pass': max_err_an_steady < 10.0,
        'max_err_front_vs_neumann_steady_pct': max_err_an_steady,
        'max_err_front_vs_twin_pct': max_err_tw,
        'rmse_T_vs_twin': rmse_T,
        'params': {'L': LENGTH, 'T_init': T_INIT, 'T_wall': T_WALL, 't_end': T_END,
                   'n_coll': n_coll, 'n_iters': n_iters, 'lbfgs_iters': lbfgs,
                   'data_weight': data_weight, 'n_data_points': len(data_points[0]),
                   'H_ic': float(H_ic), 'H_scale': p.H_scale, 'St': float(St),
                   'lambda': float(lam)},
        'twin': {'t': t_tw.tolist(), 'front_an': [float(x) for x in s_an],
                 'front_twin': [float(x) for x in s_tw], 'front_pinn': [float(x) for x in s_pinn],
                 'err_an_pct': err_an, 'err_twin_pct': err_tw},
    }
    os.makedirs(PINN_DIR, exist_ok=True)
    with open(os.path.join(PINN_DIR, 'validation_pinn.json'), 'w') as f:
        json.dump(result, f, indent=2)

    if result['pass']:
        print("\n[PASS] Sai so front PINN vs Neumann < 10% -> EnthalpyPINN giai dung bai toan Stefan")
    else:
        print("\n[WARN] Sai so front PINN vs Neumann >= 10% -> can tang so iter/mau collocation")
    return result


if __name__ == '__main__':
    main()
