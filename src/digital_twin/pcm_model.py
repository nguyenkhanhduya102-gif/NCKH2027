import numpy as np
from scipy.linalg import solve_banded
from .hysteresis import HysteresisModel


class PCMModel:

    PICARD_ITERS = 3
    SUBSTEP_JUMP_TOL = 0.05
    SUBSTEP_N = 16
    MAXPRINCIPLE_MARGIN = 1.0

    def __init__(self,
                 length=0.1,
                 n_nodes=50,
                 T_init=-5.0,
                 T_amb=25.0,
                 U_amb=0.5,
                 material='water'):
        self.length = length
        self.n_nodes = n_nodes
        self.dx = length / n_nodes
        
        self.T_amb = T_amb
        self.U_amb = U_amb
        
        self.T_init = T_init
        self.H_init = None
        
        self._set_material(material)

        self.hysteresis = HysteresisModel(
            T_melt=self.T_melt,
            T_freeze=self.T_freeze,
            mode='nucleation' if material == 'water' else 'branch',
        )

        self._init_grid()
        
    def _set_material(self, material):
        if material == 'water':
            self.rho_s = 917.0
            self.rho_l = 1000.0
            self.cp_s = 2100.0
            self.cp_l = 4180.0
            self.k_s = 2.2
            self.k_l = 0.6
            self.L = 334000.0
            self.T_melt = 0.0
            self.T_freeze = -0.5
            self.T_range = 0.5
        elif material == 'paraffin':
            self.rho_s = 860.0
            self.rho_l = 780.0
            self.cp_s = 2000.0
            self.cp_l = 2200.0
            self.k_s = 0.24
            self.k_l = 0.15 * 3.0
            self.L = 180000.0
            self.T_melt = 25.0
            self.T_freeze = 23.0
            self.T_range = 2.0
        else:
            raise ValueError(f"Unknown material: {material}")
        
        self.H_solid = self.rho_s * self.cp_s * (self.T_melt - self.T_range)
        self.H_liquid_start = self.rho_s * self.cp_s * self.T_melt + self.rho_l * self.L
        self.H_liquid_end = self.rho_l * self.cp_l * (self.T_melt + self.T_range) + self.rho_l * self.L + self.rho_s * self.cp_s * self.T_melt
        
    def _init_grid(self):
        self.hysteresis.reset(self.n_nodes)
        self.x = (np.arange(self.n_nodes) + 0.5) * self.dx
        self.T = np.full(self.n_nodes, self.T_init)
        Tc = self.hysteresis.center()
        self.H = self._T_to_H(self.T, Tc=Tc)
        self.hysteresis.update_from_H(self.H, self._band_enthalpy)
        Tc = self.hysteresis.center()
        self.phase_fraction = self._get_phase_fraction(self.H, Tc=Tc)
        self.T = self._H_to_T(self.H, Tc=Tc)
        self.H_init = self.H.copy()
        
    def _liquid_offset(self):
        return self.rho_s * self.cp_s * self.T_melt + self.rho_l * self.L

    def _band_enthalpy(self, Tc):
        dT = self.T_range
        Tc = np.asarray(Tc, dtype=float)
        H_s = self.rho_s * self.cp_s * (Tc - dT)
        H_l = self.rho_l * self.cp_l * (Tc + dT) + self._liquid_offset()
        return H_s, H_l

    def _center(self, Tc=None):
        if Tc is None:
            return np.full(self.n_nodes, self.T_melt)
        return np.asarray(Tc, dtype=float)

    def _T_to_H(self, T, Tc=None, phase_fraction=None):
        T = np.asarray(T, dtype=float)
        Tc = self._center(Tc)
        dT = self.T_range
        H_s, H_l = self._band_enthalpy(Tc)

        if phase_fraction is not None:
            f = np.clip(phase_fraction, 0, 1)
        else:
            f = np.clip((T - (Tc - dT)) / (2 * dT), 0, 1)

        H_solid = self.rho_s * self.cp_s * T
        H_liquid = self.rho_l * self.cp_l * T + self._liquid_offset()
        H_mushy = H_s + f * (H_l - H_s)

        return np.where(T < Tc - dT, H_solid,
               np.where(T > Tc + dT, H_liquid, H_mushy))

    def _H_to_T(self, H, Tc=None):
        H = np.asarray(H, dtype=float)
        Tc = self._center(Tc)
        dT = self.T_range
        H_s, H_l = self._band_enthalpy(Tc)

        T_solid = H / (self.rho_s * self.cp_s)
        T_liquid = (H - self._liquid_offset()) / (self.rho_l * self.cp_l)
        frac = np.divide(H - H_s, H_l - H_s, out=np.zeros_like(H), where=(H_l - H_s) != 0)
        T_mushy = (Tc - dT) + np.clip(frac, 0, 1) * 2 * dT

        return np.where(H <= H_s, T_solid,
               np.where(H >= H_l, T_liquid, T_mushy))

    def _get_phase_fraction(self, H, Tc=None):
        H = np.asarray(H, dtype=float)
        Tc = self._center(Tc)
        H_s, H_l = self._band_enthalpy(Tc)
        frac = np.divide(H - H_s, H_l - H_s, out=np.zeros_like(H), where=(H_l - H_s) != 0)
        return np.clip(frac, 0.0, 1.0)

    def _thermal_conductivity(self, f):
        return self.k_s + f * (self.k_l - self.k_s)

    def _apparent_heat_capacity(self, T, Tc=None):
        T = np.asarray(T, dtype=float)
        Tc = self._center(Tc)
        dT = self.T_range
        H_s, H_l = self._band_enthalpy(Tc)
        c_mushy = (H_l - H_s) / (2 * dT)

        c = np.where(T < Tc - dT, self.rho_s * self.cp_s,
            np.where(T > Tc + dT, self.rho_l * self.cp_l, c_mushy))
        return c.astype(float)

    def _picard_step(self, Q, dt):
        """Mot buoc thoi gian dt bang Picard PICARD_ITERS vong, KHONG ghi vao trang."""
        n = self.n_nodes
        dx = self.dx
        T_old = self.T.copy()
        H_old = self.H.copy()
        beta = dt / (dx * dx)
        Tc = self.hysteresis.center()

        T_new = T_old.copy()
        H_new = H_old.copy()
        T_hist = [T_new.copy()]
        jump_T = jump_H = 0.0
        for _it in range(self.PICARD_ITERS):
            T_prev, H_prev = T_new.copy(), H_new.copy()
            f = self._get_phase_fraction(H_new, Tc)
            k = self._thermal_conductivity(f)
            kface = 0.5 * (k[:-1] + k[1:])
            c_app = self._apparent_heat_capacity(T_new, Tc)

            kL = np.zeros(n)
            kR = np.zeros(n)
            kL[1:] = kface
            kR[:-1] = kface

            diag = c_app + beta * (kL + kR)
            sup = -beta * kR
            sub = -beta * kL
            rhs = c_app * T_old + Q * dt
            diag[-1] += self.U_amb * dt / dx
            rhs[-1] += self.U_amb * self.T_amb * dt / dx

            ab = np.zeros((3, n))
            ab[0, 1:] = sup[:-1]
            ab[1, :] = diag
            ab[2, :-1] = sub[1:]
            T_new = solve_banded((1, 1), ab, rhs)

            F = np.zeros(n + 1)
            F[1:n] = kface * (T_new[1:] - T_new[:-1]) / dx
            F[0] = 0.0
            F[n] = self.U_amb * (self.T_amb - T_new[-1])
            H_new = H_old + dt * ((F[1:] - F[:-1]) / dx + Q)

            T_hist.append(T_new.copy())
            jump_T = float(np.max(np.abs(T_new - T_prev)))
            jump_H = float(np.max(np.abs(H_new - H_prev))) / (self.rho_l * self.L)

        cycle2 = False
        if len(T_hist) >= 3:
            d2 = float(np.max(np.abs(T_hist[-1] - T_hist[-3])))
            cycle2 = (d2 < 0.1 * jump_T) and (jump_T > self.SUBSTEP_JUMP_TOL)

        return T_new, H_new, Tc, jump_T, jump_H, cycle2

    def _violates_max_principle(self, T_new, Q, dt, T_ref=None):
        """Nguyen ly cuc dai cho phuong trinh nhiet co nguon: nghiem sau dt phai."""
        T_ref = self.T if T_ref is None else T_ref
        cp_min = min(self.rho_s * self.cp_s, self.rho_l * self.cp_l)
        dT_src = float(np.max(np.abs(Q))) * dt / cp_min
        lo = min(float(np.min(T_ref)), self.T_amb) - dT_src - self.MAXPRINCIPLE_MARGIN
        hi = max(float(np.max(T_ref)), self.T_amb) + dT_src + self.MAXPRINCIPLE_MARGIN
        return bool(np.min(T_new) < lo or np.max(T_new) > hi)

    def _commit(self, T_new, H_new, Tc):
        """Ghi nghiem mot buoc vao trang thai va cap nhat co hysteresis."""
        H_old = self.H
        self.H = H_new
        self.phase_fraction = self._get_phase_fraction(H_new, Tc)
        self.T = self._H_to_T(H_new, Tc)
        self.hysteresis.update_from_H(H_new, self._band_enthalpy, dH=H_new - H_old)

    def step(self, Q_source, dt, T_boundary=None, h_htc=None):
        """Tien mot buoc dt. Buoc ngoai (cua env) luon la dt; ben trong co the."""
        Q = np.atleast_1d(Q_source).astype(float)
        if Q.shape[0] == 1:
            Q = np.full(self.n_nodes, Q[0])

        T_new, H_new, Tc, jT, jH, cyc2 = self._picard_step(Q, dt)
        self.picard_cycle2 = cyc2
        self.substep_unresolved = False
        self.maxprinciple_violated = self._violates_max_principle(
            self._H_to_T(H_new, Tc), Q, dt)

        needs_substep = ((jT > self.SUBSTEP_JUMP_TOL) or (jH > self.SUBSTEP_JUMP_TOL)
                         or cyc2 or self.maxprinciple_violated)
        if not needs_substep:
            self._commit(T_new, H_new, Tc)
            self.picard_jump, self.picard_jump_H = jT, jH
            self.substeps_used = 1
        else:
            T_ref0 = self.T.copy()
            dt_sub = dt / self.SUBSTEP_N
            worst_T = worst_H = 0.0
            for _ in range(self.SUBSTEP_N):
                T_s, H_s, Tc_s, jT_s, jH_s, _c = self._picard_step(Q, dt_sub)
                self._commit(T_s, H_s, Tc_s)
                worst_T, worst_H = max(worst_T, jT_s), max(worst_H, jH_s)
            self.picard_jump, self.picard_jump_H = worst_T, worst_H
            self.substeps_used = self.SUBSTEP_N
            self.substep_unresolved = (worst_T > self.SUBSTEP_JUMP_TOL
                                       or worst_H > self.SUBSTEP_JUMP_TOL
                                       or self._violates_max_principle(self.T, Q, dt,
                                                                       T_ref=T_ref0))

        SoC = 1.0 - np.mean(self.phase_fraction)
        return self.T.copy(), SoC
    
    def reset(self, T_init=None):
        if T_init is not None:
            self.T_init = T_init
        self._init_grid()
        return self.T.copy(), 1.0 - np.mean(self.phase_fraction)
    
    def get_total_energy(self):
        return np.sum(self.H) * self.dx
    
    def get_energy_balance(self, Q_source, dt, Q_loss=0):
        E_old = self.get_total_energy()
        Q_in = np.sum(Q_source) * self.dx * dt - Q_loss
        dE_expected = Q_in
        dE_actual = 0
        return dE_expected, dE_actual
