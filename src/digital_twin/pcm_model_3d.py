
from __future__ import annotations

import numpy as np

from .hysteresis import HysteresisModel


class PCMModel3D:

    def __init__(
        self,
        shape: tuple[int, int, int],
        dx: float = 0.0025,
        dt: float = 1.0,
        density: float = 1000.0,
        c_liquid: float = 4182.0,
        c_solid: float = 2050.0,
        k_liquid: float = 0.6,
        k_solid: float = 2.2,
        L_fusion: float = 334000.0,
        T_melt_C: float = 0.0,
        T_freeze_C: float = -0.5,
        T_init_C: float = 5.0,
        h_conv: float = 20.0,
    ):
        self.shape = shape
        self.nx, self.ny, self.nz = shape
        self.dx = dx
        self.dt = dt
        self.density = density
        self.c_liquid = c_liquid
        self.c_solid = c_solid
        self.k_liquid = k_liquid
        self.k_solid = k_solid
        self.L = L_fusion
        self.T_melt_C = T_melt_C
        self.T_freeze_C = T_freeze_C
        self.T_init_C = T_init_C
        self.h_conv = h_conv

        self.hyst = HysteresisModel(T_melt=self.T_melt_C, T_freeze=self.T_freeze_C)

        self.vol_cell = dx * dx * dx
        n_cells = self.nx * self.ny * self.nz
        self.mass = density * self.vol_cell
        self.total_capacity = self.mass * n_cells * L_fusion

        self.reset()

    def reset(self, T_init_C: float | None = None) -> None:
        if T_init_C is None:
            T_init_C = self.T_init_C
        self.T = np.full(self.shape, T_init_C + 273.15, dtype=float)
        self.energy = self._enthalpy(self.T)
        self.liquid_fraction = self._liquid_fraction_from_H(self.energy)
        self.sensible = self.mass * self.c_liquid * self.T
        self.time = 0.0
        self.steps = 0

    @property
    def _band_half(self) -> float:
        return max(abs(self.T_melt_C - self.T_freeze_C), 0.1)

    def _band_H(self):
        Tc, dT = self.T_melt_C, self._band_half
        H_s = self.density * self.c_solid * (Tc - dT)
        H_l = (self.density * self.c_solid * Tc + self.density * self.L
               + self.density * self.c_liquid * (Tc + dT))
        return H_s, H_l

    def _enthalpy(self, T_K: np.ndarray) -> np.ndarray:
        T = np.asarray(T_K, dtype=float) - 273.15
        Tc, dT = self.T_melt_C, self._band_half
        H_s, H_l = self._band_H()
        f = np.clip((T - (Tc - dT)) / (2 * dT), 0.0, 1.0)
        H_solid = self.density * self.c_solid * T
        H_liquid = (self.density * self.c_liquid * T
                    + self.density * self.c_solid * Tc + self.density * self.L)
        H_mushy = H_s + f * (H_l - H_s)
        return np.where(T < Tc - dT, H_solid, np.where(T > Tc + dT, H_liquid, H_mushy))

    def _temperature_from_H(self, H: np.ndarray) -> np.ndarray:
        H = np.asarray(H, dtype=float)
        Tc, dT = self.T_melt_C, self._band_half
        H_s, H_l = self._band_H()
        T_solid = H / (self.density * self.c_solid)
        T_liquid = (H - self.density * self.c_solid * Tc
                    - self.density * self.L) / (self.density * self.c_liquid)
        frac = np.clip((H - H_s) / (H_l - H_s), 0.0, 1.0)
        T_mushy = (Tc - dT) + frac * 2 * dT
        T_C = np.where(H <= H_s, T_solid, np.where(H >= H_l, T_liquid, T_mushy))
        return T_C + 273.15

    def _liquid_fraction_from_H(self, H: np.ndarray) -> np.ndarray:
        H_s, H_l = self._band_H()
        return np.clip((np.asarray(H, dtype=float) - H_s) / (H_l - H_s), 0.0, 1.0)

    def _conductivity(self, T_K: np.ndarray) -> np.ndarray:
        T = T_K - 273.15
        liq = self.hyst.compute_liquid_fraction(T)
        k = self.k_solid + liq * (self.k_liquid - self.k_solid)
        return k

    def _cp_eff(self, T_K: np.ndarray) -> np.ndarray:
        T_C = T_K - 273.15
        cp = np.where(T_C > self.T_melt_C, self.c_liquid, self.c_solid)
        band = max(abs(self.T_melt_C - self.T_freeze_C), 0.1)
        near = (T_C >= self.T_freeze_C - band) & (T_C <= self.T_melt_C + band)
        span = 2 * band
        latent_cp = np.where(near, self.L / span, 0.0)
        return cp + latent_cp

    def _laplacian(self, T: np.ndarray, k: np.ndarray) -> np.ndarray:
        lap = np.zeros_like(T)
        dx = self.dx
        for ax in (0, 1, 2):
            k_hi = 0.5 * (k + np.roll(k, -1, axis=ax))
            k_lo = 0.5 * (k + np.roll(k, 1, axis=ax))
            grad_hi = (np.roll(T, -1, axis=ax) - T) / dx
            grad_lo = (T - np.roll(T, 1, axis=ax)) / dx
            q_hi = k_hi * grad_hi
            q_lo = k_lo * grad_lo
            sl_hi = [slice(None)] * T.ndim
            sl_hi[ax] = -1
            sl_lo = [slice(None)] * T.ndim
            sl_lo[ax] = 0
            q_hi[tuple(sl_hi)] = 0.0
            q_lo[tuple(sl_lo)] = 0.0
            lap += (q_hi - q_lo) / dx
        return lap

    def _stable_substeps(self) -> int:
        k_max = max(self.k_liquid, self.k_solid)
        c_min = min(self.c_liquid, self.c_solid)
        fo_max = (k_max * self.dt) / (self.density * c_min * self.dx**2)
        n = int(np.ceil(fo_max / 0.25))
        return max(n, 1)

    def _step_explicit(self, dt: float, T_left_C, T_right_C, T_wall_all,
                       Q_source: np.ndarray | None = None) -> None:
        T = self.T.copy()
        k = self._conductivity(T)

        H = self.energy + dt * self._laplacian(T, k)
        if Q_source is not None:
            H = H + Q_source * dt
        self.energy = H
        T = self._temperature_from_H(H)

        if T_left_C is not None:
            T[0, :, :] = T_left_C + 273.15
        if T_right_C is not None:
            T[-1, :, :] = T_right_C + 273.15
        if T_wall_all is not None:
            if T_wall_all[0] is not None:
                T[0, :, :] = T_wall_all[0]
            if T_wall_all[1] is not None:
                T[-1, :, :] = T_wall_all[1]
            if T_wall_all[2] is not None:
                T[:, 0, :] = T_wall_all[2]
            if T_wall_all[3] is not None:
                T[:, -1, :] = T_wall_all[3]
            if T_wall_all[4] is not None:
                T[:, :, 0] = T_wall_all[4]
            if T_wall_all[5] is not None:
                T[:, :, -1] = T_wall_all[5]

        if T_left_C is not None or T_right_C is not None or T_wall_all is not None:
            self.energy = self._enthalpy(T)

        self.T = T
        self.liquid_fraction = self._liquid_fraction_from_H(self.energy)

    def step(self, T_left_C: float = None, T_right_C: float = None,
             T_wall_all: np.ndarray | None = None, n_sub: int | None = None,
             Q_source: np.ndarray | None = None) -> None:
        if n_sub is None:
            n_sub = self._stable_substeps()
        dt_sub = self.dt / n_sub

        for _ in range(n_sub):
            self._step_explicit(dt_sub, T_left_C, T_right_C, T_wall_all, Q_source)
            self.steps += 1
            self.time += dt_sub

    def get_stored_energy(self) -> float:
        return float(np.sum(self._enthalpy(self.T) - self._enthalpy(np.full(self.shape, 273.15))))

    def compute_avg_temperature(self) -> float:
        return float(np.mean(self.T - 273.15))

    @property
    def soc(self) -> float:
        liq = self.hyst.compute_liquid_fraction(self.T - 273.15)
        return float(np.mean(1.0 - liq))
