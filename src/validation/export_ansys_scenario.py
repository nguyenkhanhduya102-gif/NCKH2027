"""Xuat ca verification Fluent <-> twin."""
import os
import json
import argparse
import numpy as np

from .fluent_case import (LENGTH, N_NODES, T_INIT, T_WALL, U_AMB, DT, T_END, MARKS, HEIGHT,
                          DEPTH, RUNS, THRESH, twin_reference)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR = os.path.join(ROOT, 'results', 'validation_fluent')

SCENARIO = {
    'name': 'fluent2d_unit_cell_verification',
    'purpose': 'verification twin 1D <-> Fluent enthalpy-porosity, cung bai toan (1D dung trong 2D)',
    'domain': {'length_m': LENGTH, 'height_m': HEIGHT, 'depth_planar_m': DEPTH,
               'mesh': '100 x 8 quad (kiem hoi tu luoi: 200 x 8)'},
    'material_fluent': {'density_kg_m3': 1000.0, 'cp_piecewise': [[200, 2100], [272.65, 2100], [273.65, 4180], [400, 4180]],
                        'k_piecewise': [[200, 2.2], [272.65, 2.2], [273.65, 0.6], [400, 0.6]],
                        'melting_heat_J_kg': 334000.0, 'solidus_K': 272.65, 'liquidus_K': 273.65,
                        'viscosity_kg_ms': 1.003e-3, 'mushy_zone_parameter': 1e6},
    'boundary': {'wall_hx (x=L)': f'Temperature {T_WALL + 273.15} K',
                 'sym_left (x=0)': 'Heat Flux 0', 'top/bottom': 'Heat Flux 0'},
    'initial': {'T_K': T_INIT + 273.15, 'phase': 'liquid'},
    'solver': {'transient_formulation': 'Second Order Implicit', 'energy_scheme': 'Second Order Upwind',
               'energy_urf': 0.9, 'gravity': False, 'dt_s': DT, 't_end_s': T_END,
               'max_iter_per_step': 30, 'residual_energy': 1e-8},
    'export': {'marks_s': list(MARKS), 'files': 'ansys2d_t<t>.csv (X, Y, Static Temperature, Liquid Fraction; Node)',
               'heat_rate': 'wall_hx_heat_rate.out (Total Heat Transfer Rate @ wall_hx, moi buoc)'},
    'runs': RUNS,
    'thresholds': THRESH,
    'twin_reference': {'n_nodes': N_NODES, 'dt_s': DT, 'U_amb': U_AMB, 'hysteresis': 'mac dinh (T_nuc = 0 C)'},
}


def write_pseudo_fluent(snaps, out_dir, n_y=9, noise_K=0.0, seed=0):
    """Ghi bo gia-Fluent: moi moc mot CSV header kieu Fluent, n_y hang node theo y."""
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    ys = np.linspace(0.0, HEIGHT, n_y)
    for t, s in snaps.items():
        rows = []
        k = 1
        for y in ys:
            for x, T, f in zip(s['x'], s['T_C'], s['f']):
                rows.append([k, x, y, T + 273.15 + rng.normal(0, noise_K), f])
                k += 1
        np.savetxt(os.path.join(out_dir, f'ansys2d_t{int(t)}.csv'), np.array(rows),
                   delimiter=',', fmt=['%d', '%.8e', '%.8e', '%.6f', '%.6f'],
                   header='nodenumber,x-coordinate,y-coordinate,static temperature,liquid fraction',
                   comments='')
    from .fluent_case import domain_enthalpy_J
    ts = np.array(sorted(snaps))
    Es = np.array([domain_enthalpy_J(snaps[t]) for t in ts])
    s0 = snaps[ts[0]]
    E0 = domain_enthalpy_J(dict(x=s0['x'], T_C=np.full_like(s0['x'], T_INIT), f=np.ones_like(s0['x'])))
    t_fine = np.arange(DT, T_END + DT / 2, DT)
    E_fine = np.interp(np.sqrt(np.r_[0.0, t_fine]), np.sqrt(np.r_[0.0, ts]), np.r_[E0, Es])
    q = np.diff(E_fine) / DT / DEPTH
    with open(os.path.join(out_dir, 'wall_hx_heat_rate.out'), 'w') as fp:
        fp.write('"Flux Report"\n"Time Step" "wall_hx-heat-rate" "flow-time"\n')
        for i, (t, qq) in enumerate(zip(t_fine, q), 1):
            fp.write(f'{i} {qq:.6e} {t:.4f}\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pseudo-fluent', default=None, help='thu muc de ghi bo gia-Fluent tu twin')
    ap.add_argument('--noise', type=float, default=0.0, help='nhieu K them vao T cua bo gia-Fluent')
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, 'scenario.json'), 'w', encoding='utf-8') as fp:
        json.dump(SCENARIO, fp, indent=2, ensure_ascii=False)

    snaps = twin_reference()
    rows = [[t, x, T, f] for t, s in snaps.items() for x, T, f in zip(s['x'], s['T_C'], s['f'])]
    np.savetxt(os.path.join(OUT_DIR, 'twin_profile.csv'), np.array(rows), delimiter=',',
               fmt=['%.2f', '%.8e', '%.6f', '%.6f'],
               header='time_s,x_m,temperature_C,liquid_fraction', comments='')
    print(f"Da luu {OUT_DIR}/scenario.json, twin_profile.csv ({len(snaps)} moc)")

    if args.pseudo_fluent:
        write_pseudo_fluent(snaps, args.pseudo_fluent, noise_K=args.noise)
        print(f"Da ghi bo gia-Fluent: {args.pseudo_fluent} (ansys2d_t*.csv x{len(snaps)}, wall_hx_heat_rate.out)")


if __name__ == '__main__':
    main()
