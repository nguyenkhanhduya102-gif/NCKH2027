"""Mo hinh enthalpy rut gon tich phan Backward Euler."""
import numpy as np


class ReducedModelBE:

    NEWTON_MAX = 40
    NEWTON_TOL = 1e-10

    def __init__(self, material, n_nodes, cell_thickness, n_hx, pcm_volume,
                 U_tank, tank_area_outer, T_amb, coarsen=5):
        self.m = material
        self.n_fine = int(n_nodes)
        self.coarsen = int(coarsen)
        self.n = int(np.ceil(self.n_fine / self.coarsen))
        self._blocks = np.array_split(np.arange(self.n_fine), self.n)
        self.dx = cell_thickness / self.n
        self.n_hx = int(n_hx)
        self.pcm_volume = float(pcm_volume)
        self.vol_hx = self.pcm_volume * self.n_hx / self.n_fine
        self.U_tank, self.A_outer, self.T_amb = float(U_tank), float(tank_area_outer), float(T_amb)
        w = np.zeros(self.n)
        for i, b in enumerate(self._blocks):
            w[i] = np.sum(b < self.n_hx) / len(b)
        self.hx_block_frac = w
        self.hx_weight = w * np.array([len(b) for b in self._blocks]) / self.n_hx
        self.rhoL = self.m['rho_l'] * self.m['L']
        self.melting = np.zeros(self.n, dtype=bool)

    @classmethod
    def from_config(cls, cfg):
        """Cfg: dict cau hinh DANH DINH (khong phai doi tuong env)."""
        return cls(cfg['material'], cfg['n_nodes'], cfg['cell_thickness'], cfg['n_hx'],
                   cfg['pcm_volume'], cfg['U_tank'], cfg['tank_area_outer'], cfg['T_amb'],
                   cfg.get('coarsen', 5))

    def center(self, melting=None):
        mt = self.melting if melting is None else melting
        return np.where(mt, self.m['T_melt'], self.m['T_freeze'])

    def _tc(self, H, melting):
        Tc = self.center(melting)
        return Tc[:, None] if np.ndim(H) == 2 else Tc

    def _offset(self):
        return self.m['rho_s'] * self.m['cp_s'] * self.m['T_melt'] + self.rhoL

    def band(self, Tc):
        dT = self.m['T_range']
        H_s = self.m['rho_s'] * self.m['cp_s'] * (Tc - dT)
        H_l = self.m['rho_l'] * self.m['cp_l'] * (Tc + dT) + self._offset()
        return H_s, H_l

    def H_to_T(self, H, melting=None):
        H = np.asarray(H, dtype=float)
        Tc = self._tc(H, melting)
        dT = self.m['T_range']
        H_s, H_l = self.band(Tc)
        T_s = H / (self.m['rho_s'] * self.m['cp_s'])
        T_l = (H - self._offset()) / (self.m['rho_l'] * self.m['cp_l'])
        T_m = (Tc - dT) + np.clip((H - H_s) / (H_l - H_s), 0.0, 1.0) * 2 * dT
        return np.where(H <= H_s, T_s, np.where(H >= H_l, T_l, T_m))

    def T_to_H(self, T, melting=None, f=None):
        T = np.asarray(T, dtype=float)
        Tc = self.center(melting)
        dT = self.m['T_range']
        H_s, H_l = self.band(Tc)
        ff = np.clip((T - (Tc - dT)) / (2 * dT), 0, 1) if f is None else np.clip(f, 0, 1)
        return np.where(T < Tc - dT, self.m['rho_s'] * self.m['cp_s'] * T,
               np.where(T > Tc + dT, self.m['rho_l'] * self.m['cp_l'] * T + self._offset(),
                        H_s + ff * (H_l - H_s)))

    def dTdH(self, H, melting=None):
        H = np.asarray(H, dtype=float)
        Tc = self._tc(H, melting)
        H_s, H_l = self.band(Tc)
        return np.where(H <= H_s, 1.0 / (self.m['rho_s'] * self.m['cp_s']),
               np.where(H >= H_l, 1.0 / (self.m['rho_l'] * self.m['cp_l']),
                        2 * self.m['T_range'] / (H_l - H_s)))

    def phase_fraction(self, H, melting=None):
        H = np.asarray(H, dtype=float)
        H_s, H_l = self.band(self._tc(H, melting))
        return np.clip((H - H_s) / (H_l - H_s), 0.0, 1.0)

    def H_limits(self, T_lo, T_hi):
        """Mien enthalpy kha di ung voi [T_lo, T_hi] (E2)."""
        return float(self.m['rho_s'] * self.m['cp_s'] * T_lo), \
            float(self.m['rho_l'] * self.m['cp_l'] * T_hi + self._offset())

    def source(self, H, P_kW, melting=None):
        """Q (W/m3) theo khoi: HX (P > 0 xa = PCM nhan nhiet) + xung quanh (tuong minh)."""
        T_mean = np.mean(self.H_to_T(H, melting), axis=0)
        q_amb = self.U_tank * self.A_outer * (self.T_amb - T_mean) / max(self.pcm_volume, 1e-12)
        q_hx = P_kW * 1000.0 / max(self.vol_hx, 1e-12)
        frac = self.hx_block_frac[:, None] if np.ndim(H) == 2 else self.hx_block_frac
        return q_hx * frac + q_amb

    def step(self, H_n, P_kW, dt, melting=None):
        """Mot buoc dt. Tra ve (H_new, n_newton, |R|_cuoi chuan hoa). Khong doi co hysteresis."""
        H, it, nr = self.step_batch(np.asarray(H_n, dtype=float)[:, None], P_kW, dt, melting)
        return H[:, 0], it, float(nr[0])

    def step_batch(self, H_n, P_kW, dt, melting=None):
        """Nhu `step` cho N cot (vd 2n+1 diem sigma) cung luc, dung chung co hysteresis."""
        H_n = np.asarray(H_n, dtype=float)
        mt = self.melting if melting is None else melting
        n, N = H_n.shape
        f = self.phase_fraction(H_n, mt)
        k = self.m['k_s'] + f * (self.m['k_l'] - self.m['k_s'])
        kf = 0.5 * (k[:-1] + k[1:]) / (self.dx * self.dx)
        Q = self.source(H_n, P_kW, mt)

        def resid(H):
            T = self.H_to_T(H, mt)
            flux = kf * (T[1:] - T[:-1])
            div = np.zeros_like(H)
            div[:-1] += flux
            div[1:] -= flux
            return H - H_n - dt * (div + Q)

        A = np.zeros((N, n, n))
        kfT = kf.T
        i = np.arange(n - 1)
        A[:, i, i] -= kfT
        A[:, i, i + 1] += kfT
        A[:, i + 1, i + 1] -= kfT
        A[:, i + 1, i] += kfT
        I = np.eye(n)[None]

        H = H_n.copy()
        R = resid(H)
        nr = np.max(np.abs(R), axis=0) / self.rhoL
        it = 0
        while np.any(nr > self.NEWTON_TOL) and it < self.NEWTON_MAX:
            it += 1
            g = self.dTdH(H, mt).T
            J = I - dt * A * g[:, None, :]
            d = np.linalg.solve(J, -R.T[:, :, None])[:, :, 0].T
            s = np.ones(N)
            active = nr > self.NEWTON_TOL
            while True:
                H_try = H + s[None, :] * d * active[None, :]
                R_try = resid(H_try)
                nr_try = np.max(np.abs(R_try), axis=0) / self.rhoL
                bad = active & (nr_try >= nr) & (s >= 1e-6)
                if not np.any(bad):
                    break
                s[bad] *= 0.5
            H, R, nr = H_try, R_try, nr_try
        return H, it, nr

    def update_hysteresis(self, H, melting=None):
        H = np.asarray(H, dtype=float)
        m = (self.melting if melting is None else melting).copy()
        _, H_l_eq = self.band(np.full(self.n, self.m['T_melt']))
        _, H_l_sc = self.band(np.full(self.n, self.m['T_freeze']))
        m[m & (H >= H_l_eq)] = False
        m[~m & (H < H_l_sc)] = True
        has_ice = m & (H < H_l_eq)
        nb = np.zeros(self.n, dtype=bool)
        nb[1:] |= has_ice[:-1]
        nb[:-1] |= has_ice[1:]
        m[~m & (H < H_l_eq) & nb] = True
        return m

    def init_state(self, soc, melting_if_ice=True):
        """H ban dau dong nhat theo SoC (SoC = 1 - f trung binh) — chi dung lam tien nghiem."""
        mt = np.full(self.n, bool(melting_if_ice and soc > 0))
        H = self.T_to_H(np.full(self.n, self.m['T_melt']), mt, f=np.full(self.n, 1.0 - soc))
        return H, mt


def material_constants(material='water'):
    """Hang so vat lieu DANH DINH, lay tu twin moi dung (khong tu trang thai plant)."""
    from src.digital_twin.pcm_model import PCMModel
    p = PCMModel(n_nodes=2, material=material)
    return {k: float(getattr(p, k)) for k in
            ('rho_s', 'rho_l', 'cp_s', 'cp_l', 'k_s', 'k_l', 'L', 'T_melt', 'T_freeze', 'T_range')}
