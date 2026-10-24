"""Cong suat du bao (UA gop) va cong suat THUC (R1, R2) tu mot trang thai 30 nut cua twin env."""
import math

import numpy as np

from src.digital_twin.pcm_model import PCMModel
from src.digital_twin.pcm_model_3d import PCMModel3D

from . import config as C


def t_hx(T30):
    return float(np.mean(np.asarray(T30, dtype=float)[:C.N_HX]))


def p_pred(T30, direction):
    """Tran vat ly cua lan can v1-v3: UA_hx * max(0, dT(T_hx)) (pcm_env.P_phys_max)."""
    Th = t_hx(T30)
    dT = (C.T_RETURN - Th) if direction == 'dis' else (Th - C.T_CHILLER)
    return C.UA_HX * max(0.0, dT) / 1000.0


def delta_T(T30, direction):
    Th = t_hx(T30)
    return max(0.0, (C.T_RETURN - Th) if direction == 'dis' else (Th - C.T_CHILLER))


def _robin_U(h_f, k_wall_node, dx):
    """Do dan tu tam nut cuoi toi HTF: tro mang 1/h_f noi tiep tro nua o dx/(2k)."""
    r = dx / (2.0 * k_wall_node)
    if math.isfinite(h_f):
        r += 1.0 / h_f
    return 1.0 / r


class MeteredPCM(PCMModel):
    """PCMModel + dem nhiet qua mat tam (cong G4). Khong doi vat ly: chi ghi lai F_wall cua lan Picard vua giai va."""

    def _init_grid(self):
        super()._init_grid()
        self.E_wall = 0.0
        self._pend = 0.0

    def _picard_step(self, Q, dt):
        out = super()._picard_step(Q, dt)
        self._pend = self.U_amb * (self.T_amb - out[0][-1]) * dt
        return out

    def _commit(self, T_new, H_new, Tc):
        super()._commit(T_new, H_new, Tc)
        self.E_wall += self._pend


def _new_fine_model(n_fine, T_htf):
    return MeteredPCM(length=C.CELL, n_nodes=n_fine, T_init=0.0, T_amb=T_htf, U_amb=0.0, material='water')


def load_fine_state(m, H30, melting30):
    """Anh xa 30 nut -> n_fine nut, BAO TOAN NANG LUONG DUNG TUYET DOI (hang so tung khuc), DAO TRUC (tam o nut cuoi)."""
    n = m.n_nodes
    r = n // C.N_COARSE
    if r * C.N_COARSE != n:
        raise ValueError(f'n_fine={n} phai la boi cua {C.N_COARSE}')
    H = np.repeat(np.asarray(H30, dtype=float)[::-1], r)
    mel = np.repeat(np.asarray(melting30, dtype=bool)[::-1], r)
    m.hysteresis.reset(n)
    m.hysteresis.melting = mel.copy()
    m.hysteresis.update_from_H(H, m._band_enthalpy)
    m.hysteresis.reset_counters()
    Tc = m.hysteresis.center()
    m.H = H.copy()
    m.phase_fraction = m._get_phase_fraction(H, Tc)
    m.T = m._H_to_T(H, Tc)
    m.H_init = m.H.copy()
    m.E_wall = 0.0
    return m


def r1_power(H30, melting30, direction, h_f, n_fine=C.N_FINE, schedule=C.DT_SCHEDULE, return_trace=False):
    """Cong suat thuc trung binh trong mot buoc dieu khien, kW (duong theo chieu)."""
    m = load_fine_state(_new_fine_model(n_fine, C.T_HTF[direction]), H30, melting30)
    E0 = m.get_total_energy()
    sign = 1.0 if direction == 'dis' else -1.0
    zero = np.zeros(n_fine)
    trace, flags = [], {'substep_unresolved': 0, 'maxprinciple': 0, 'substeps16': 0}
    E_prev, t = E0, 0.0
    for dt in schedule:
        k_w = m.k_s + float(m.phase_fraction[-1]) * (m.k_l - m.k_s)
        m.U_amb = _robin_U(h_f, k_w, m.dx)
        m.step(zero, dt)
        flags['substep_unresolved'] += int(m.substep_unresolved)
        flags['maxprinciple'] += int(m.maxprinciple_violated)
        flags['substeps16'] += int(m.substeps_used > 1)
        t += dt
        if return_trace:
            E = m.get_total_energy()
            trace.append((t, sign * (E - E_prev) / dt * C.A_TOTAL / 1000.0))
            E_prev = E
    t_tot = float(sum(schedule))
    dE = m.get_total_energy() - E0
    P = sign * dE / t_tot * C.A_TOTAL / 1000.0
    g4 = abs(dE - m.E_wall) / max(abs(dE), 1e-12)
    out = {'P_true': P, 'flags': flags, 'g4_imbalance': float(g4),
           'q_end_W_m2': float(sign * m.U_amb * (m.T_amb - m.T[-1]))}
    if return_trace:
        out['trace'] = trace
    return out


def r2_eligible(H30, melting30):
    """R2 khong co hysteresis (mot dai [-0,5; +0,5] C = nhanh `melting` cua 1D). Chi so sanh khi MOI nut tho hoac."""
    m1 = _new_fine_model(C.N_COARSE, 0.0)
    mel = np.asarray(melting30, dtype=bool)
    f = m1._get_phase_fraction(np.asarray(H30, dtype=float), np.where(mel, m1.T_melt, m1.T_freeze))
    pure = (f <= 0.0) | (f >= 1.0)
    return bool(np.all(pure | mel))


def r2_power(T30, direction, n_fine=C.N_FINE_3D):
    """PCMModel3D shape (n_fine + 1, 1, 1): n_fine o PCM + 1 o 'bo dieu nhiet' sat tam giu T_htf (T_right_C)."""
    dx = C.CELL / n_fine
    m = PCMModel3D(shape=(n_fine + 1, 1, 1), dx=dx, dt=C.DT_CTRL, density=1000.0, c_liquid=4180.0,
                   c_solid=2100.0, k_liquid=0.6, k_solid=2.2, L_fusion=334000.0,
                   T_melt_C=0.0, T_freeze_C=-0.5, T_init_C=0.0)
    r = n_fine // C.N_COARSE
    T = np.empty(n_fine + 1)
    T[:n_fine] = np.repeat(np.asarray(T30, dtype=float)[::-1], r)
    T[n_fine] = C.T_HTF[direction]
    m.T = (T + 273.15).reshape(m.shape)
    m.energy = m._enthalpy(m.T)
    m.liquid_fraction = m._liquid_fraction_from_H(m.energy)
    E0 = float(np.sum(m.energy[:n_fine])) * dx
    m.step(T_right_C=C.T_HTF[direction])
    E1 = float(np.sum(m.energy[:n_fine])) * dx
    sign = 1.0 if direction == 'dis' else -1.0
    return {'P_true': sign * (E1 - E0) / C.DT_CTRL * C.A_TOTAL / 1000.0, 'n_sub': m._stable_substeps()}
