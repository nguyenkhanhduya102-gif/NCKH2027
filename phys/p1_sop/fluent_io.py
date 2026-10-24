"""R3 — doc Fluent 2D (run `main` co san + ba run P1 moi, va doi chieu voi R1."""
import glob
import math
import os
import re

import numpy as np

from src.validation.fluent_case import HEIGHT, collapse_y, domain_enthalpy_J, read_fluent_snapshot

from . import config as C
from .reference import _new_fine_model, _robin_U

DT_FLUENT = 0.25
INF = float('inf')
RUNS = {
    'main':    dict(sub='main', names='time', t_end=1800.0, T0=1.0, switch=None,
                    bc=lambda t: ('chg', INF)),
    'p1_melt': dict(sub=os.path.join('p1', 'p1_melt'), names='step', t_end=3600.0, T0=-5.0, switch=None,
                    bc=lambda t: ('dis', INF)),
    'p1_rev':  dict(sub=os.path.join('p1', 'p1_rev'), names='step', t_end=3600.0, T0=1.0, switch=900.0,
                    bc=lambda t: ('chg', INF) if t < 900.0 else ('dis', INF)),
    'p1_conv': dict(sub=os.path.join('p1', 'p1_conv'), names='step', t_end=3600.0, T0=1.0, switch=None,
                    bc=lambda t: ('chg', C.H_F_REF)),
}


def run_dir(name, base=C.FLUENT_DIR):
    """Huong dan ghi data/ansys/p1/<run>/; Duy dat o data/ansys/<run>/ (15/10) — nhan ca hai, uu tien cho co du lieu."""
    d = os.path.join(base, RUNS[name]['sub'])
    flat = os.path.join(base, os.path.basename(RUNS[name]['sub']))
    return d if os.path.isdir(d) or not os.path.isdir(flat) else flat


def available(name, base=C.FLUENT_DIR):
    d = run_dir(name, base)
    return os.path.isdir(d) and os.path.exists(os.path.join(d, 'wall_hx_heat_rate.out'))


def list_snapshots(name, base=C.FLUENT_DIR):
    d = run_dir(name, base)
    out = {}
    for p in glob.glob(os.path.join(d, 'ansys2d_t*')):
        b = os.path.basename(p)
        if RUNS[name]['names'] == 'time':
            m = re.fullmatch(r'ansys2d_t([0-9.]+)\.csv', b)
            if m:
                out[float(m.group(1))] = p
        else:
            nums = re.findall(r'(\d+)', b[:-4] if b.lower().endswith('.csv') else b)
            if nums:
                out[round(int(nums[-1]) * DT_FLUENT, 6)] = p
    return dict(sorted(out.items()))


def read_report(path):
    """File .out cua Fluent: dong header co ngoac ('Time Step' '<ten>' 'flow-time'), sau do ba cot so."""
    names, rows = None, []
    with open(path, 'r', encoding='utf-8', errors='replace') as fp:
        for line in fp:
            s = line.strip()
            if s.startswith('('):
                names = [n.lower() for n in re.findall(r'"([^"]*)"', s)]
                continue
            if not s or s.startswith('"'):
                continue
            try:
                rows.append([float(v) for v in re.split(r'[,\s]+', s)])
            except ValueError:
                continue
    a = np.array(rows)
    if names and len(names) == a.shape[1]:
        jt = next(j for j, n in enumerate(names) if 'time' in n and 'step' not in n)
        jv = next(j for j, n in enumerate(names) if j != jt and 'step' not in n)
    else:
        jt, jv = a.shape[1] - 1, 1
    keep = a[:, jt] > 0
    return a[keep, jt], a[keep, jv]


def t_hx_profile(prof):
    xs = np.linspace(C.CELL - C.N_HX * C.CELL / C.N_COARSE, C.CELL, 401)
    order = np.argsort(prof['x'])
    Ti = np.interp(xs, prof['x'][order], prof['T_C'][order])
    return float(np.trapz(Ti, xs) / (xs[-1] - xs[0]))


def _window_mean(t, q, t0, width=C.DT_CTRL):
    m = (t > t0 + 1e-9) & (t <= t0 + width + 1e-9)
    need = int(round(width / DT_FLUENT))
    if m.sum() < need - 1:
        return None
    return float(np.mean(q[m]))


def to_kw(q_W_per_m_depth, direction):
    """Heat rate Fluent (W tren 1 m chieu sau, vao mien duong) -> kW ca be, duong theo chieu."""
    s = 1.0 if direction == 'dis' else -1.0
    return s * q_W_per_m_depth / HEIGHT * C.A_TOTAL / 1000.0


def p_pred_from_Thx(Th, direction):
    dT = (C.T_RETURN - Th) if direction == 'dis' else (Th - C.T_CHILLER)
    return C.UA_HX * max(0.0, dT) / 1000.0


def fluent_windows(name, base=C.FLUENT_DIR, t_min=C.G1_T_MIN):
    """Moi anh chup -> mot dong: t, chieu, h_f, T_hx, P_pred, P_fluent."""
    cfg = RUNS[name]
    t, q = read_report(os.path.join(run_dir(name, base), 'wall_hx_heat_rate.out'))
    rows = []
    for tk, path in list_snapshots(name, base).items():
        if tk < t_min or tk + C.DT_CTRL > cfg['t_end'] + 1e-9:
            continue
        if cfg['switch'] is not None and tk < cfg['switch'] <= tk + C.DT_CTRL:
            continue
        direction, h_f = cfg['bc'](tk)
        qm = _window_mean(t, q, tk)
        if qm is None:
            continue
        prof = collapse_y(read_fluent_snapshot(path))
        Th = t_hx_profile(prof)
        rows.append({'run': name, 't': tk, 'direction': direction, 'h_f': h_f, 'T_hx': Th,
                     'P_pred': p_pred_from_Thx(Th, direction), 'P_fluent': to_kw(qm, direction),
                     'T_std_y_max': float(np.max(prof['T_std_y']))})
    return rows


def fluent_energy_balance(name, base=C.FLUENT_DIR):
    """|int q dt - dH| / max(|dH|, int|q| dt) tai anh chup cuoi (nhu muc 5.2 v1; mau so them int|q| cho p1_rev)."""
    cfg = RUNS[name]
    t, q = read_report(os.path.join(run_dir(name, base), 'wall_hx_heat_rate.out'))
    snaps = list_snapshots(name, base)
    t_last = max(snaps)
    m = t <= t_last + 1e-9
    E_wall = float(np.sum(q[m]) * DT_FLUENT)
    E_abs = float(np.sum(np.abs(q[m])) * DT_FLUENT)
    prof_end = collapse_y(read_fluent_snapshot(snaps[t_last]))
    x = prof_end['x']
    f0 = np.ones_like(x) if cfg['T0'] > 0.5 else np.zeros_like(x)
    H0 = domain_enthalpy_J({'x': x, 'T_C': np.full_like(x, cfg['T0']), 'f': f0})
    dH = domain_enthalpy_J(prof_end) - H0
    return {'run': name, 't_last': t_last, 'E_wall_J': E_wall, 'dH_J': dH,
            'imbalance': abs(E_wall - dH) / max(abs(dH), E_abs, 1e-12)}


def r1_continuous(name, n_fine=C.N_FINE, dt=DT_FLUENT, t_end=None):
    """R1 tu dieu kien dau dong nhat cua run, bien theo RUNS[name]['bc'](t). Tra ve (t_grid, P_kW_theo_chieu_moi_buoc."""
    cfg = RUNS[name]
    t_end = cfg['t_end'] if t_end is None else t_end
    direction, h_f = cfg['bc'](0.0)
    m = _new_fine_model(n_fine, C.T_HTF[direction])
    m.T_init = cfg['T0']
    m._init_grid()
    n = int(round(t_end / dt))
    zero = np.zeros(n_fine)
    ts, qs = np.empty(n), np.empty(n)
    E_prev = m.get_total_energy()
    for i in range(n):
        tt = i * dt
        direction, h_f = cfg['bc'](tt)
        m.T_amb = C.T_HTF[direction]
        k_w = m.k_s + float(m.phase_fraction[-1]) * (m.k_l - m.k_s)
        m.U_amb = _robin_U(h_f, k_w, m.dx)
        m.step(zero, dt)
        E = m.get_total_energy()
        ts[i], qs[i] = tt + dt, (E - E_prev) / dt
        E_prev = E
    return ts, qs


def r1_windows(name, t_list, n_fine=C.N_FINE):
    ts, qs = r1_continuous(name, n_fine=n_fine)
    out = {}
    for tk in t_list:
        direction, _h = RUNS[name]['bc'](tk)
        qm = _window_mean(ts, qs, tk)
        if qm is not None:
            out[tk] = to_kw(qm * HEIGHT, direction)
    return out


def gate_g1(name='main', base=C.FLUENT_DIR):
    rows = fluent_windows(name, base)
    r1 = r1_windows(name, [r['t'] for r in rows])
    rel = [abs(r1[r['t']] - r['P_fluent']) / abs(r['P_fluent']) for r in rows if r['t'] in r1]
    med = float(np.median(rel)) if rel else math.nan
    return {'run': name, 'n': len(rel), 'median_rel': med, 'max_rel': float(np.max(rel)) if rel else math.nan,
            'pass': bool(rel) and med <= C.G1_TOL,
            'rows': [dict(r, P_R1=r1.get(r['t'])) for r in rows]}
