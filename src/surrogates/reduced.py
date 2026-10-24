import numpy as np


class ReducedTwin:

    name = 'reduced'

    def __init__(self, twin, freeze_hysteresis=True, constant_k=True,
                 explicit=True, coarsen=5):
        self.twin = twin
        self.freeze_hysteresis = freeze_hysteresis
        self.constant_k = constant_k
        self.explicit = explicit

        self.n = twin.n_nodes
        self.dx = twin.dx
        self.coarsen = max(1, int(coarsen))
        self.n_coarse = max(2, int(np.ceil(self.n / self.coarsen)))
        self.dx_coarse = self.dx * self.n / self.n_coarse
        self._blocks = np.array_split(np.arange(self.n), self.n_coarse)
        self.rho_s, self.rho_l = twin.rho_s, twin.rho_l
        self.cp_s, self.cp_l = twin.cp_s, twin.cp_l
        self.k_s, self.k_l = twin.k_s, twin.k_l
        self.L = twin.L
        self.T_melt, self.T_range = twin.T_melt, twin.T_range
        self.k_mean = 0.5 * (self.k_s + self.k_l)

    def _band(self):
        Tc, dT = self.T_melt, self.T_range
        H_s = self.rho_s * self.cp_s * (Tc - dT)
        H_l = (self.rho_s * self.cp_s * Tc + self.rho_l * self.L
               + self.rho_l * self.cp_l * (Tc + dT))
        return H_s, H_l

    def H_to_T(self, H):
        H = np.asarray(H, dtype=float)
        Tc, dT = self.T_melt, self.T_range
        H_s, H_l = self._band()
        T_solid = H / (self.rho_s * self.cp_s)
        T_liquid = (H - self.rho_s * self.cp_s * Tc - self.rho_l * self.L) / (self.rho_l * self.cp_l)
        frac = np.clip((H - H_s) / (H_l - H_s), 0.0, 1.0)
        T_mushy = (Tc - dT) + frac * 2 * dT
        return np.where(H <= H_s, T_solid, np.where(H >= H_l, T_liquid, T_mushy))

    def phase_fraction(self, H):
        H_s, H_l = self._band()
        return np.clip((np.asarray(H, dtype=float) - H_s) / (H_l - H_s), 0.0, 1.0)

    def conductivity(self, f):
        f = np.asarray(f, dtype=float)
        if self.constant_k:
            return np.full(f.shape, self.k_mean)
        return self.k_s + f * (self.k_l - self.k_s)

    def restrict(self, H_fine):
        H_fine = np.asarray(H_fine, dtype=float)
        return np.array([H_fine[b].mean() for b in self._blocks])

    def prolong(self, H_coarse):
        out = np.empty(self.n, dtype=float)
        for i, b in enumerate(self._blocks):
            out[b] = H_coarse[i]
        return out

    def predict(self, H_now, Q_source, dt, U_amb=None, T_amb=None):
        """Du doan MOT buoc dt tu trang thai H_now cua twin. Tra ve H (luoi min)."""
        U_amb = self.twin.U_amb if U_amb is None else U_amb
        T_amb = self.twin.T_amb if T_amb is None else T_amb

        H_fine = np.asarray(H_now, dtype=float)
        Q = np.atleast_1d(np.asarray(Q_source, dtype=float))
        if Q.shape[0] == 1:
            Q = np.full(self.n, Q[0])

        H = self.restrict(H_fine)
        Qc = self.restrict(Q)
        n, dx = self.n_coarse, self.dx_coarse

        T = self.H_to_T(H)
        k = self.conductivity(self.phase_fraction(H))
        kface = 0.5 * (k[:-1] + k[1:])

        F = np.zeros(n + 1)
        F[1:n] = kface * (T[1:] - T[:-1]) / dx
        F[0] = 0.0
        F[n] = U_amb * (T_amb - T[-1])

        if self.explicit:
            H_next = H + dt * ((F[1:] - F[:-1]) / dx + Qc)
        else:
            H_mid = H + 0.5 * dt * ((F[1:] - F[:-1]) / dx + Qc)
            T_mid = self.H_to_T(H_mid)
            F2 = np.zeros(n + 1)
            F2[1:n] = kface * (T_mid[1:] - T_mid[:-1]) / dx
            F2[n] = U_amb * (T_amb - T_mid[-1])
            H_next = H + dt * ((F2[1:] - F2[:-1]) / dx + Qc)

        return self.prolong(H_next)

    def describe(self):
        return {
            'name': self.name,
            'freeze_hysteresis': self.freeze_hysteresis,
            'constant_k': self.constant_k,
            'explicit': self.explicit,
            'n_nodes': self.n,
            'n_coarse': self.n_coarse,
            'coarsen': self.coarsen,
        }


class ReducedTwin3D:

    name = 'reduced3d'

    def __init__(self, adapter):
        self.adapter = adapter
        m = adapter.model3d
        self.shape = m.shape
        self.dx3 = m.dx
        self.rho = m.density
        self.cp_s, self.cp_l = m.c_solid, m.c_liquid
        self.k_mean = 0.5 * (m.k_solid + m.k_liquid)
        self.L = m.L
        self.T_melt = m.T_melt_C
        self.T_range = max(abs(m.T_melt_C - m.T_freeze_C), 0.1)

    def _band(self):
        Tc, dT = self.T_melt, self.T_range
        H_s = self.rho * self.cp_s * (Tc - dT)
        H_l = self.rho * self.cp_s * Tc + self.rho * self.L + self.rho * self.cp_l * (Tc + dT)
        return H_s, H_l

    def H_to_T(self, H):
        H = np.asarray(H, dtype=float)
        Tc, dT = self.T_melt, self.T_range
        H_s, H_l = self._band()
        T_solid = H / (self.rho * self.cp_s)
        T_liquid = (H - self.rho * self.cp_s * Tc - self.rho * self.L) / (self.rho * self.cp_l)
        frac = np.clip((H - H_s) / (H_l - H_s), 0.0, 1.0)
        T_mushy = (Tc - dT) + frac * 2 * dT
        return np.where(H <= H_s, T_solid, np.where(H >= H_l, T_liquid, T_mushy))

    def predict(self, H_now, Q_source, dt):
        H = np.asarray(H_now, dtype=float).reshape(self.shape).copy()
        Q = np.asarray(Q_source, dtype=float)
        Q = np.full(self.shape, float(Q)) if Q.ndim == 0 or Q.size == 1 else Q.reshape(self.shape)

        T = self.H_to_T(H)
        lap = np.zeros_like(T)
        for ax in (0, 1, 2):
            q_hi = self.k_mean * (np.roll(T, -1, axis=ax) - T) / self.dx3
            q_lo = self.k_mean * (T - np.roll(T, 1, axis=ax)) / self.dx3
            sl_hi = [slice(None)] * 3; sl_hi[ax] = -1
            sl_lo = [slice(None)] * 3; sl_lo[ax] = 0
            q_hi[tuple(sl_hi)] = 0.0
            q_lo[tuple(sl_lo)] = 0.0
            lap += (q_hi - q_lo) / self.dx3
        return (H + dt * (lap + Q)).ravel()

    def describe(self):
        return {'name': self.name, 'shape': self.shape,
                'freeze_hysteresis': True, 'constant_k': True, 'explicit': True}
