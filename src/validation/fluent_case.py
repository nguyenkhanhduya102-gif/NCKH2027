"""Dinh nghia MOT ca verification Fluent <-> twin 1D, dung chung."""
import os
import re
import glob
import numpy as np

from ..validate_stefan import (LENGTH, N_NODES, T_INIT, T_WALL, U_AMB, DT, T_END,
                               T_NEUMANN_VALID, MARKS)

HEIGHT = 0.010
DEPTH = 1.0
RHO_FLUENT = 1000.0
L_FUSION = 334000.0
CP_SOLID, CP_LIQUID = 2100.0, 4180.0
T_SOLIDUS, T_LIQUIDUS = -0.5, 0.5

RUNS = {
    'main':   dict(dt=0.25, a_mush=1e6, rho=1000.0, purpose='so lieu verification chinh'),
    'dt05':   dict(dt=0.5,  a_mush=1e6, rho=1000.0, purpose='time-step independence (< 1 % front @200, 1800 s)'),
    'mush5':  dict(dt=0.25, a_mush=1e5, rho=1000.0, purpose='chung minh thuan dan nhiet'),
    'rho917': dict(dt=0.25, a_mush=1e6, rho=917.0,  purpose='kiem du doan +4,3 % front cua muc 2.1'),
    'grid200': dict(dt=0.25, a_mush=1e6, rho=1000.0, purpose='hoi tu luoi: 200 x 8 o (main la 100 x 8)'),
}

THRESH = dict(front_pct=5.0, rmse_T_C=1.0, imbalance_pct=1.0, dt_indep_pct=1.0)


_COLS = {
    'x': ('x-coordinate', 'x_coordinate', 'xcoordinate', 'x coordinate', 'x-coord'),
    'y': ('y-coordinate', 'y_coordinate', 'ycoordinate', 'y coordinate', 'y-coord'),
    'T': ('static temperature', 'static-temperature', 'temperature'),
    'f': ('liquid fraction', 'liquid-fraction', 'liquid_fraction', 'liquidfraction'),
}


def _match_columns(header):
    names = [h.strip().strip('"').lower() for h in header.split(',')]
    idx = {}
    for key, cands in _COLS.items():
        for j, n in enumerate(names):
            if any(c in n for c in cands):
                idx[key] = j
                break
        if key not in idx:
            raise ValueError(f"Khong tim thay cot '{key}' trong header: {names}")
    return idx


def read_fluent_snapshot(path):
    """Tra ve dict x, y, T_C, f (mang 1D theo node)."""
    with open(path, 'r', encoding='utf-8', errors='replace') as fp:
        header = fp.readline()
    idx = _match_columns(header)
    d = np.genfromtxt(path, delimiter=',', skip_header=1)
    if d.ndim == 1:
        d = d[None, :]
    T = d[:, idx['T']]
    if np.nanmedian(T) > 150.0:
        T = T - 273.15
    return dict(x=d[:, idx['x']], y=d[:, idx['y']], T_C=T, f=d[:, idx['f']])


def collapse_y(snap, ndigits=7):
    """Gop theo x: trung binh theo y + do lech theo y (nghiem 1D thi lech ~ 0)."""
    xr = np.round(snap['x'], ndigits)
    xs = np.unique(xr)
    T_mean = np.array([snap['T_C'][xr == x].mean() for x in xs])
    f_mean = np.array([snap['f'][xr == x].mean() for x in xs])
    T_std = np.array([snap['T_C'][xr == x].std() for x in xs])
    f_std = np.array([snap['f'][xr == x].std() for x in xs])
    return dict(x=xs, T_C=T_mean, f=f_mean, T_std_y=T_std, f_std_y=f_std,
                n_y=int(np.round(len(xr) / max(len(xs), 1))))


def list_snapshots(run_dir):
    out = {}
    for p in glob.glob(os.path.join(run_dir, 'ansys2d_t*.csv')):
        m = re.search(r'ansys2d_t([0-9.]+)\.csv$', os.path.basename(p))
        if m:
            out[float(m.group(1))] = p
    return dict(sorted(out.items()))


def read_heat_rate(run_dir):
    """Doc wall_hx_heat_rate.out -> (t, q_W). Bo qua dong header/quote; tu nhan cot thoi gian."""
    p = os.path.join(run_dir, 'wall_hx_heat_rate.out')
    if not os.path.exists(p):
        return None
    rows = []
    with open(p, 'r', encoding='utf-8', errors='replace') as fp:
        for line in fp:
            s = line.strip()
            if not s or s.startswith('"') or s.startswith('('):
                continue
            try:
                rows.append([float(v) for v in re.split(r'[,\s]+', s)])
            except ValueError:
                continue
    if not rows:
        return None
    a = np.array(rows)
    best, best_score = None, -1
    for j in range(a.shape[1]):
        c = a[:, j]
        if np.all(np.diff(c) >= 0) and c[-1] > 0:
            score = -abs(np.log(c[-1] / T_END)) if c[-1] > 0 else -9
            if score > best_score:
                best, best_score = j, score
    if best is None:
        return None
    t = a[:, best]
    others = [j for j in range(a.shape[1]) if j != best]
    q_col = None
    for j in others:
        c = a[:, j]
        if not np.allclose(c, np.round(c)):
            q_col = j
            break
    if q_col is None:
        q_col = others[-1]
    return t, a[:, q_col]


def front_from_wall(x, f, f_crit=0.5, x_wall=LENGTH):
    """Vi tri mat phan pha (f = 0,5) tinh tu tuong lanh, theo m."""
    d = x_wall - np.asarray(x)
    order = np.argsort(d)
    ds, fs = d[order], np.asarray(f)[order]
    if fs.min() > f_crit or fs.max() < f_crit:
        return float('nan')
    i = int(np.argmax(fs >= f_crit))
    if i == 0:
        return float(ds[0])
    return float(np.interp(f_crit, [fs[i - 1], fs[i]], [ds[i - 1], ds[i]]))


def enthalpy_fluent(T_C, f, rho=RHO_FLUENT):
    """Enthalpy the tich (J/m3) theo dung vat lieu khai trong Fluent: Cp piecewise."""
    T = np.asarray(T_C, dtype=float)
    def cp(Tv):
        return np.interp(Tv, [T_SOLIDUS, T_LIQUIDUS], [CP_SOLID, CP_LIQUID],
                         left=CP_SOLID, right=CP_LIQUID)
    sens = np.zeros_like(T)
    for i, Ti in enumerate(T):
        grid = np.linspace(0.0, Ti, 41)
        sens[i] = np.trapz(cp(grid), grid)
    return rho * (sens + L_FUSION * np.asarray(f))


def domain_enthalpy_J(prof, rho=RHO_FLUENT):
    """Tong enthalpy mien 2D (J) tu profile da gop theo x: tich phan hinh thang theo x, nhan HEIGHT*DEPTH."""
    H = enthalpy_fluent(prof['T_C'], prof['f'], rho=rho)
    order = np.argsort(prof['x'])
    return float(np.trapz(H[order], prof['x'][order]) * HEIGHT * DEPTH)


def twin_reference(dt=DT, n_nodes=N_NODES, marks=MARKS):
    """Chay twin dung ca; tra ve dict t -> (x, T, f) va front(t)."""
    from ..digital_twin.pcm_model import PCMModel
    m = PCMModel(length=LENGTH, n_nodes=n_nodes, T_init=T_INIT, T_amb=T_WALL,
                 U_amb=U_AMB, material='water')
    snaps, t = {}, 0.0
    marks = sorted(marks)
    n_steps = int(round(T_END / dt))
    for _ in range(n_steps):
        m.step(np.zeros(n_nodes), dt)
        t += dt
        for mk in marks:
            if abs(t - mk) < dt / 2:
                snaps[float(mk)] = dict(x=m.x.copy(), T_C=m.T.copy(), f=m.phase_fraction.copy(),
                                        E_J=float(np.sum(m.H) * m.dx) * HEIGHT * DEPTH,
                                        x_wall=LENGTH - m.dx / 2)
    return snaps
