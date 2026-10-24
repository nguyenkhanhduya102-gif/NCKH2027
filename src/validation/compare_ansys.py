"""Verification twin 1D <-> Fluent 2D, viet lai 2026-09-16."""
import os
import json
import argparse
import numpy as np

from .fluent_case import (LENGTH, DT, T_END, T_NEUMANN_VALID, RUNS, THRESH, RHO_FLUENT,
                          list_snapshots, read_fluent_snapshot, collapse_y, read_heat_rate,
                          front_from_wall, domain_enthalpy_J, twin_reference)
from ..validate_stefan import stefan_lambda_two_phase
from ..digital_twin.pcm_model import PCMModel

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(ROOT, 'data', 'ansys')
OUT_DIR = os.path.join(ROOT, 'results', 'validation_fluent')


def compare_run(run_dir, twin, rho=RHO_FLUENT, label=None):
    label = label or os.path.basename(os.path.normpath(run_dir))
    snaps = list_snapshots(run_dir)
    if not snaps:
        raise SystemExit(f"Khong co ansys2d_t*.csv trong {run_dir}")

    m = PCMModel(length=LENGTH, n_nodes=10, T_init=1.0, T_amb=-5.0, U_amb=1e5, material='water')
    lam = stefan_lambda_two_phase(m)
    a_s = m.k_s / (m.rho_s * m.cp_s)

    rows, profiles = [], {}
    E_ref = None
    for t, path in snaps.items():
        prof = collapse_y(read_fluent_snapshot(path))
        profiles[t] = prof
        if E_ref is None:
            prof0 = dict(x=prof['x'], T_C=np.full_like(prof['x'], 1.0), f=np.ones_like(prof['x']))
            E_ref = domain_enthalpy_J(prof0, rho=rho)
        s_fl = front_from_wall(prof['x'], prof['f'])
        row = dict(t=t, front_fluent_mm=s_fl * 1e3, y_T_std_max=float(prof['T_std_y'].max()),
                   y_f_std_max=float(prof['f_std_y'].max()), n_y=prof['n_y'],
                   dH_fluent_J=domain_enthalpy_J(prof, rho=rho) - E_ref)
        if t in twin:
            tw = twin[t]
            s_tw = front_from_wall(tw['x'], tw['f'], x_wall=tw['x_wall'])
            T_tw = np.interp(prof['x'], tw['x'], tw['T_C'])
            f_tw = np.interp(prof['x'], tw['x'], tw['f'])
            row.update(front_twin_mm=s_tw * 1e3,
                       front_err_mm=(s_fl - s_tw) * 1e3,
                       front_err_pct=(s_fl - s_tw) / s_tw * 100 if s_tw > 0 else float('nan'),
                       rmse_T_C=float(np.sqrt(np.mean((prof['T_C'] - T_tw) ** 2))),
                       max_dT_C=float(np.max(np.abs(prof['T_C'] - T_tw))),
                       rmse_f=float(np.sqrt(np.mean((prof['f'] - f_tw) ** 2))))
        s_an = 2 * lam * np.sqrt(a_s * t)
        row.update(front_neumann_mm=s_an * 1e3, neumann_valid=t <= T_NEUMANN_VALID,
                   fluent_vs_neumann_pct=(s_fl - s_an) / s_an * 100)
        rows.append(row)

    hr = read_heat_rate(run_dir)
    if hr is not None:
        t_q, q = hr
        dt_q = np.diff(np.r_[0.0, t_q])
        E_wall = np.cumsum(q * dt_q)
        for row in rows:
            Ew = float(np.interp(row['t'], np.r_[0.0, t_q], np.r_[0.0, E_wall]))
            row['E_wall_J'] = Ew
            row['imbalance_pct'] = abs(abs(Ew) - abs(row['dH_fluent_J'])) / max(abs(row['dH_fluent_J']), 1e-9) * 100
    else:
        for row in rows:
            row['E_wall_J'] = float('nan'); row['imbalance_pct'] = float('nan')

    return dict(run=label, dir=run_dir, rows=rows, thresholds=THRESH, rho=rho)


def print_report(rep):
    r = rep['rows']
    print("\n" + "=" * 100)
    print(f"RUN {rep['run']}  ({rep['dir']})   rho_fluent = {rep['rho']}")
    print("=" * 100)
    print("  (front twin do tu tuong hieu dung L - dx/2; xem fluent_case.front_from_wall)")
    print(f"{'t(s)':>6} {'front Fl':>9} {'front tw':>9} {'lech mm':>8} {'lech %':>7} {'RMSE T':>7} "
          f"{'max|dT|':>8} {'RMSE f':>7} {'std_y T':>8} {'imbal %':>8} {'Neumann':>8} {'Fl-Ne %':>8}")
    for x in r:
        g = lambda k, f='{:8.3f}': (f.format(x[k]) if k in x and np.isfinite(x[k]) else ' ' * 8)
        print(f"{x['t']:6.0f} {x['front_fluent_mm']:9.3f} {g('front_twin_mm','{:9.3f}')} "
              f"{g('front_err_mm')} {g('front_err_pct','{:7.2f}')} {g('rmse_T_C','{:7.3f}')} "
              f"{g('max_dT_C')} {g('rmse_f','{:7.4f}')} {x['y_T_std_max']:8.1e} {g('imbalance_pct')} "
              f"{x['front_neumann_mm']:8.3f} {x['fluent_vs_neumann_pct']:+8.2f}"
              f"{'' if x['neumann_valid'] else '  (Neumann het hop le)'}")
    th = rep['thresholds']
    valid = [x for x in r if 'front_err_pct' in x]
    imb = np.array([x['imbalance_pct'] for x in r], dtype=float)
    if valid:
        print(f"\nNguong tham chieu (khong phai co PASS): |front| < {th['front_pct']} %, RMSE T < {th['rmse_T_C']} C, "
              f"imbalance < {th['imbalance_pct']} %")
        print(f"  |front lech| max = {max(abs(x['front_err_pct']) for x in valid):.2f} %  |  "
              f"RMSE T max = {max(x['rmse_T_C'] for x in valid):.3f} C  |  "
              f"imbalance max = {(np.nanmax(imb) if np.isfinite(imb).any() else float('nan')):.2f} %  |  "
              f"std theo y max = {max(x['y_T_std_max'] for x in r):.1e} K (n_y = {r[0]['n_y']})")


def cross_runs(reports):
    """Dt05 / mush5 / rho917 so voi main tai 200 va 1800 s (front Fluent vs Fluent)."""
    if 'main' not in reports:
        return {}
    main = {x['t']: x['front_fluent_mm'] for x in reports['main']['rows']}
    out = {}
    for name in ('dt05', 'grid200', 'mush5', 'rho917'):
        if name not in reports:
            continue
        other = {x['t']: x['front_fluent_mm'] for x in reports[name]['rows']}
        d = {t: (other[t] - main[t]) / main[t] * 100 for t in (200.0, 1800.0) if t in main and t in other}
        out[name] = d
    if out:
        print("\n" + "=" * 100 + "\nSO GIUA CAC RUN (front Fluent vs run main)\n" + "=" * 100)
        for name, d in out.items():
            s = "  ".join(f"t={int(t)}: {v:+.2f} %" for t, v in d.items())
            note = {'dt05': f"time-step independence, nguong < {THRESH['dt_indep_pct']} %",
                    'grid200': "hoi tu luoi, nguong < 1 %",
                    'mush5': "thuan dan nhiet neu ~ 0", 'rho917': "du doan muc 2.1: ~ +4,3 %"}[name]
            print(f"  {name:7s} {s}   [{note}]")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', choices=list(RUNS), help='ten run trong data/ansys/')
    ap.add_argument('--dir', action='append', help='thu muc chua ansys2d_t*.csv (lap lai duoc; ten thu muc = ten run)')
    ap.add_argument('--all', action='store_true', help='chay ca 4 run co san trong data/ansys/')
    ap.add_argument('--rho', type=float, default=None, help='density Fluent (mac dinh theo run)')
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    twin = twin_reference()
    reports = {}
    targets = []
    for d in (args.dir or []):
        name = os.path.basename(os.path.normpath(d))
        targets.append((name, d, args.rho or RUNS.get(name, {}).get('rho', RHO_FLUENT)))
    if args.run:
        targets.append((args.run, os.path.join(DATA_DIR, args.run), args.rho or RUNS[args.run]['rho']))
    if args.all:
        for name, cfg in RUNS.items():
            d = os.path.join(DATA_DIR, name)
            if os.path.isdir(d) and list_snapshots(d):
                targets.append((name, d, cfg['rho']))
    if not targets:
        ap.error("chi dinh --run, --dir hoac --all")

    for name, d, rho in targets:
        rep = compare_run(d, twin, rho=rho, label=name)
        print_report(rep)
        reports[name] = rep
        od = os.path.join(OUT_DIR, name)
        os.makedirs(od, exist_ok=True)
        with open(os.path.join(od, 'compare.json'), 'w', encoding='utf-8') as fp:
            json.dump(rep, fp, indent=2, ensure_ascii=False, default=float)
    cr = cross_runs(reports)
    if cr:
        with open(os.path.join(OUT_DIR, 'cross_runs.json'), 'w', encoding='utf-8') as fp:
            json.dump(cr, fp, indent=2)
    print(f"\nDa luu vao {OUT_DIR}/")


if __name__ == '__main__':
    main()
