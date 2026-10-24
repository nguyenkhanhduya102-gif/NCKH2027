
import math

import numpy as np

from . import config as C


def ceiling(T_hx, d, s=1.0):
    """Tran plant p1_dir / tran uoc luong cung cong thuc: s * UA_dir,d * max(0, dT_d(T_hx)), kW."""
    T_hx = np.asarray(T_hx, dtype=float)
    dT = (C.T_RETURN - T_hx) if d == 'dis' else (T_hx - C.T_CHILLER)
    return s * C.UA_DIR[d] * np.maximum(0.0, dT)


def conformal_q(e, alpha):
    """Gia tri thu ceil((n+1)(1-alpha)) cua e da sap tang; vuot n -> max(e); alpha >= 1 -> min(e); n = 0 -> nan."""
    e = np.sort(np.asarray(e, dtype=float))
    n = e.size
    if n == 0:
        return math.nan
    if alpha >= 1.0:
        return float(e[0])
    k = math.ceil((n + 1) * (1.0 - alpha))
    return float(e[min(max(k, 1), n) - 1])


def bind_mask(log, d):
    return np.asarray(log[f'S_{d}'], dtype=float) < C.BIND_FACTOR * C.P_MAX[d]


def scores(log, d):
    """Diem hieu chuan chieu d = cac buoc VUNG CHAN CO LENH theo chieu d (ngoai vung chet) — sua 19/10: ban dau lay moi buoc vung."""
    m = bind_mask(log, d) & commanded(log, d)
    return (np.asarray(log[f'Shat_{d}'], dtype=float) - np.asarray(log[f'S_{d}'], dtype=float))[m], np.asarray(log['day'])[m]


def concat(logs):
    return {k: np.concatenate([np.asarray(l[k]) for l in logs]) for k in logs[0]}


def calibrate(log, alpha=C.ALPHA):
    """{d: q, n, n_ngay, du_mau} tren mot nhat ky (co the da gop nhieu ngay)."""
    out = {}
    for d in C.DIRS:
        e, days = scores(log, d)
        nd = int(np.unique(days).size)
        out[d] = {'q': conformal_q(e, alpha), 'n': int(e.size), 'n_ngay': nd,
                  'du_mau': bool(e.size >= C.N_MIN_BIND and nd >= C.N_MIN_DAYS)}
    return out


def resolve_q(own, pooled=None):
    """Quy tac muc 11: xa thieu mau -> them ngay (ngoai ham nay); nap thieu mau -> gop moi bo dieu khien; van thieu -> None (= dung L-UA cho chieu do)."""
    q, src = {}, {}
    for d in C.DIRS:
        if own[d]['du_mau']:
            q[d], src[d] = own[d]['q'], 'rieng'
        elif d == 'chg' and pooled is not None and pooled[d]['du_mau']:
            q[d], src[d] = pooled[d]['q'], 'gop_bo_dieu_khien'
        else:
            q[d], src[d] = None, 'khong_du_mau'
    return q, src


def k1_iterate(run_fn, q0, alpha=C.ALPHA, tol=C.K1_TOL_KW, max_iter=C.K1_MAX_ITER):
    """K1: q(0) = q0; vong k chay `run_fn(q(k))` -> nhat ky -> q(k+1). Dung khi |q(k+1) - q(k)| < tol o ca hai chieu hoac sau max_iter vong."""
    chain = [{'q': dict(q0)}]
    q = dict(q0)
    for k in range(max_iter):
        cal = calibrate(run_fn(q), alpha)
        q_new = {d: (cal[d]['q'] if cal[d]['du_mau'] else q[d]) for d in C.DIRS}
        delta = {d: abs(q_new[d] - q[d]) if (q_new[d] is not None and q[d] is not None) else 0.0 for d in C.DIRS}
        chain.append({'q': dict(q_new), 'hieu_chuan': cal, 'delta': delta})
        q = q_new
        if all(v < tol for v in delta.values()):
            return q, {'chuoi': chain, 'hoi_tu': True, 'so_vong': k + 1}
    return q, {'chuoi': chain, 'hoi_tu': False, 'so_vong': max_iter}


class ACI:
    """Conformal thich nghi (Gibbs & Candes 2021), ban tham chieu cho `guard_aci` trong env (env phai trung TUNG BIT)."""

    def __init__(self, score_sets, alpha=C.ALPHA, gamma=C.ACI_GAMMA, alpha_t=None):
        self.e = {d: np.sort(np.asarray(score_sets[d], dtype=float)) for d in C.DIRS}
        self.alpha, self.gamma = float(alpha), float(gamma)
        self.alpha_t = dict(alpha_t) if alpha_t else {d: self.alpha for d in C.DIRS}

    def q(self, d):
        a = self.alpha_t[d]
        e = self.e[d]
        if a <= 0.0:
            return float(e[-1])
        return conformal_q(e, a)

    def update(self, d, violated):
        self.alpha_t[d] = self.alpha_t[d] + self.gamma * (self.alpha - float(bool(violated)))


def commanded(log, d):
    a = np.asarray(log['a_final'], dtype=float)
    return a > C.ACTION_DEADBAND if d == 'dis' else a < -C.ACTION_DEADBAND


def command_power(log, d):
    a = np.asarray(log['a_final'], dtype=float)
    if d == 'dis':
        return np.minimum(np.maximum(a, 0.0) * C.P_MAX['dis'], np.asarray(log['load'], dtype=float))
    return np.maximum(-a, 0.0) * C.P_MAX['chg']


def infeasible(log, d, eps=None):
    """Co tung buoc: lenh theo chieu d vuot tran THAT qua eps_P."""
    eps = C.EPS_P[d] if eps is None else eps
    return commanded(log, d) & (command_power(log, d) > np.asarray(log[f'S_{d}'], dtype=float) + eps)


def infeasible_rate(log, d):
    """Mau so = buoc vung chan co lenh theo chieu d; tu so = buoc trong do lenh vuot S_d + eps_P."""
    m = bind_mask(log, d) & commanded(log, d)
    return float(np.mean(infeasible(log, d)[m])) if m.any() else math.nan, int(m.sum())


def measured_violation(log, d, eps=None):
    """Tin hieu DO DUOC cua K2: lenh (da cat theo tai) - cong suat thuc cap > eps_P, o buoc co lenh theo chieu d."""
    eps = C.EPS_P[d] if eps is None else eps
    return commanded(log, d) & (command_power(log, d) - np.asarray(log[f'P_del_{d}'], dtype=float) > eps)


def coverage_miss(log, q, d):
    """P(e > q) tren moi buoc vung chan."""
    e, _ = scores(log, d)
    return float(np.mean(e > q)) if e.size else math.nan


def overblock(log, d, dt_h=120.0 / 3600.0):
    """Chan thua o vung chan: max(0, min(S, P_max) - min(Pbar, P_max)); TB kW va kWh/ngay."""
    m = bind_mask(log, d)
    S = np.minimum(np.asarray(log[f'S_{d}'], dtype=float), C.P_MAX[d])
    Pb = np.minimum(np.asarray(log[f'Pbar_{d}'], dtype=float), C.P_MAX[d])
    x = np.maximum(0.0, S - Pb)
    n_days = max(1, int(np.unique(np.asarray(log['day'])).size))
    return {'TB_kW_vung_chan': float(np.mean(x[m])) if m.any() else math.nan,
            'kWh_ngay': float(np.sum(x[m]) * dt_h / n_days), 'n_vung_chan': int(m.sum())}
