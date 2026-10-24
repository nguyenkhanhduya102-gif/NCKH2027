import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.digital_twin.pcm_model_3d import PCMModel3D

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                       'results', 'validation_stefan')

SCENARIO_3D = {
    'name': 'stefan_3d_cube_water_ice',
    'problem': 'dong dac trong khoi vuong - giam sat 3D voi ANSYS',
    'domain': {'shape': [12, 12, 12], 'volume_m3': 0.1, 'side_m': 0.1},
    'material': 'water',
    'initial': {'T_init_C': 1.0, 'phase': 'liquid'},
    'boundary': {
        'face_x_minus': {'T_left_C': -6.0,
                         'note': 'mat lanh T=-6C (Dirichlet theo truc x)'},
        'others': 'adiabatic',
    },
    'solver': {'dt_s': 1.0, 't_end_s': 4000.0, 'substep_stable': True},
    'source': {'Q_source_W_m3': 0.0, 'note': '0 cho bai toan dong dac thuan'},
    'reference': {'note': 'so sanh voi snapshot ANSYS 3D cung kich thuoc'},
}


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    shape = SCENARIO_3D['domain']['shape']
    volume = SCENARIO_3D['domain']['volume_m3']
    side = volume ** (1.0 / 3.0)
    dx = side / shape[0]
    model = PCMModel3D(shape=shape, dx=dx, dt=SCENARIO_3D['solver']['dt_s'],
                       T_init_C=SCENARIO_3D['initial']['T_init_C'])

    t_end = SCENARIO_3D['solver']['t_end_s']
    snap_times = [600, 1200, 2000, 3000, 4000]

    n_x = model.shape[0]
    xs = (np.arange(n_x) + 0.5) * model.dx - side / 2.0

    rows = []
    for step in range(1, int(t_end) + 1):
        model.step(T_left_C=SCENARIO_3D['boundary']['face_x_minus']['T_left_C'],
                   n_sub=1)
        if step in snap_times:
            mid = model.shape[1] // 2, model.shape[2] // 2
            T_line = model.T[:, mid[0], mid[1]]
            f_line = model.hyst.compute_liquid_fraction(T_line - 273.15)
            for i in range(n_x):
                rows.append([step, round(xs[i], 6), round(float(T_line[i] - 273.15), 4),
                             round(float(f_line[i]), 4)])

    with open(os.path.join(OUT_DIR, 'scenario_3d.json'), 'w', encoding='utf-8') as fp:
        json.dump(SCENARIO_3D, fp, indent=2, ensure_ascii=False)

    np.savetxt(os.path.join(OUT_DIR, 'python_profile_3d.csv'), np.array(rows),
               delimiter=',', fmt='%.6f',
               header='time_s,x_m,temperature_C,liquid_fraction', comments='')

    print(f"Scenario: {SCENARIO_3D['name']} | shape {model.shape} | side {side:.4f} m | "
          f"dx {dx:.5f} m | snapshots: {snap_times} s")
    print(f"Da luu: {OUT_DIR}/scenario_3d.json, python_profile_3d.csv")


if __name__ == '__main__':
    main()
