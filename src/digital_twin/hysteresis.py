import numpy as np


class HysteresisModel:
    """Tre nhiet chuyen pha. Giu mot co `melting` cho tung nut."""

    def __init__(self, T_melt=0.0, T_freeze=-0.5, mode='nucleation'):
        self.T_melt = T_melt
        self.T_freeze = T_freeze
        self.mode = mode
        self.melting = np.zeros(0, dtype=bool)
        self.reset_counters()

    def reset_counters(self):
        """Bo dem KET TINH. Dem SO LAN CHUYEN TRANG THAI cua tung nut."""
        self.n_nucleation_self = 0
        self.n_nucleation_neighbor = 0

    def reset(self, n_nodes):
        self.melting = np.zeros(n_nodes, dtype=bool)
        self.reset_counters()

    def center(self):
        if self.melting.size == 0:
            return np.array([self.T_melt])
        return np.where(self.melting, self.T_melt, self.T_freeze)

    def update(self, dH, phase_fraction=None, dH_tol=1.0e3):
        dH = np.asarray(dH, dtype=float)
        if self.melting.size != dH.size:
            self.melting = np.zeros(dH.size, dtype=bool)
        m = self.melting.copy()
        m[dH > dH_tol] = True
        m[dH < -dH_tol] = False
        self.melting = m

    def update_from_H(self, H, band_enthalpy, dH=None):
        """H : enthalpy the tich hien tai (J/m3), moi nut."""
        if self.mode == 'branch':
            if dH is None:
                return
            return self.update(dH)

        H = np.asarray(H, dtype=float)
        n = H.size
        if self.melting.size != n:
            self.melting = np.zeros(n, dtype=bool)
        _, H_l_eq = band_enthalpy(np.full(n, self.T_melt))
        _, H_l_sc = band_enthalpy(np.full(n, self.T_freeze))

        m = self.melting.copy()
        m[m & (H >= H_l_eq)] = False
        flip_self = ~m & (H < H_l_sc)
        self.n_nucleation_self += int(flip_self.sum())
        m[flip_self] = True

        has_ice = m & (H < H_l_eq)
        neighbor_ice = np.zeros(n, dtype=bool)
        neighbor_ice[1:] |= has_ice[:-1]
        neighbor_ice[:-1] |= has_ice[1:]
        flip_nb = ~m & (H < H_l_eq) & neighbor_ice
        self.n_nucleation_neighbor += int(flip_nb.sum())
        m[flip_nb] = True
        self.melting = m

    def compute_liquid_fraction(self, T_C, band=None):
        T_C = np.asarray(T_C, dtype=float)
        if band is None:
            band = max(abs(self.T_melt - self.T_freeze), 0.1)
        lo = self.T_freeze - band
        hi = self.T_melt + band
        if hi - lo <= 0:
            return np.where(T_C > self.T_melt, 1.0, 0.0)
        f = (T_C - lo) / (hi - lo)
        return np.clip(f, 0.0, 1.0)

    def get_hysteresis_state(self):
        return self.melting.copy()
