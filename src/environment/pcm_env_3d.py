import numpy as np

from ..digital_twin.pcm_model_3d import PCMModel3D
from ..digital_twin.hysteresis import HysteresisModel
from ..surrogates.reduced import ReducedTwin3D
from ..surrogates import PhysicsResidual, CommandResidual
from .pcm_env import PCMStorageEnv, _material_setpoints


class PCM3DAdapter:

    def __init__(self, shape, dx, dt, material, T_init, T_amb, U_amb):
        props = _MATERIAL_3D[material]
        self.model3d = PCMModel3D(
            shape=shape, dx=dx, dt=dt,
            density=props['rho'], c_liquid=props['cp_l'], c_solid=props['cp_s'],
            k_liquid=props['k_l'], k_solid=props['k_s'], L_fusion=props['L'],
            T_melt_C=props['T_melt'], T_freeze_C=props['T_freeze'], T_init_C=T_init,
        )
        self.shape = shape
        self.n_nodes = int(np.prod(shape))
        self.cell_size = dx
        self.dx = dx / (shape[1] * shape[2])
        self.T_amb = T_amb
        self.U_amb = U_amb
        self.T_init = T_init

        self.rho_s = self.rho_l = props['rho']
        self.cp_s, self.cp_l = props['cp_s'], props['cp_l']
        self.k_s, self.k_l = props['k_s'], props['k_l']
        self.L = props['L']
        self.T_melt, self.T_freeze = props['T_melt'], props['T_freeze']
        self.T_range = max(abs(props['T_melt'] - props['T_freeze']), 0.1)
        self.hysteresis = HysteresisModel(T_melt=self.T_melt, T_freeze=self.T_freeze)
        self.hysteresis.reset(self.n_nodes)

        Lx, Ly, Lz = [s * dx for s in shape]
        self.dims = (Lx, Ly, Lz)
        self.A_hx = Ly * Lz
        self.volume = Lx * Ly * Lz
        self.A_surface = 0.0

    @property
    def T(self):
        return (self.model3d.T - 273.15).ravel()

    @property
    def H(self):
        return self.model3d.energy.ravel()

    @property
    def phase_fraction(self):
        return self.model3d.liquid_fraction.ravel()

    @property
    def x(self):
        return np.arange(self.n_nodes) * self.dx

    def _band_enthalpy(self, Tc=None):
        H_s, H_l = self.model3d._band_H()
        return np.full(self.n_nodes, H_s), np.full(self.n_nodes, H_l)

    def step(self, Q_source, dt):
        Q = np.asarray(Q_source, dtype=float)
        Q = (np.full(self.shape, float(Q)) if Q.size == 1
             else Q.reshape(self.shape))
        self.model3d.dt = dt
        self.model3d.step(Q_source=Q)
        f = self.phase_fraction
        return self.T.copy(), 1.0 - float(np.mean(f))

    def reset(self, T_init=None):
        if T_init is not None:
            self.T_init = T_init
        self.model3d.reset(T_init_C=self.T_init)
        self.hysteresis.reset(self.n_nodes)
        return self.T.copy(), 1.0 - float(np.mean(self.phase_fraction))


_MATERIAL_3D = {
    'water': dict(rho=1000.0, cp_s=2100.0, cp_l=4180.0, k_s=2.2, k_l=0.6,
                  L=334000.0, T_melt=0.0, T_freeze=-0.5),
    'paraffin': dict(rho=820.0, cp_s=2000.0, cp_l=2200.0, k_s=0.24, k_l=0.45,
                     L=180000.0, T_melt=25.0, T_freeze=23.0),
}


class PCMStorageEnv3D(PCMStorageEnv):

    def __init__(self, config=None):
        config = dict(config or {})
        self._cell_thickness = config.get('cell_thickness',
                                          config.get('pcm_length', 0.025))
        self._patch = float(config.get('patch_size', 0.10))
        nx = int(config.get('nx', 5))
        d = self._cell_thickness / nx
        n_lat = max(2, int(round(self._patch / d)))
        self._shape3d = tuple(config.get('shape', (nx, n_lat, n_lat)))
        self._dx3 = d
        super().__init__(config)

    def _build_twin(self, config):
        return PCM3DAdapter(
            shape=self._shape3d, dx=self._dx3, dt=self.dt, material=self.material,
            T_init=self.T_init_default, T_amb=config.get('T_amb', 25.0),
            U_amb=0.0)

    def _hx_geometry(self):
        nx, ny, nz = self._shape3d
        n_layer = max(1, int(round(self.hx_fraction * nx)))
        mask = np.zeros(self._shape3d, dtype=bool)
        mask[:n_layer, :, :] = True
        return mask.ravel(), self.pcm_volume * n_layer / nx

    def _build_residual(self, config):
        kind = self.residual_source
        if kind == 'none':
            return None
        if kind == 'command':
            return CommandResidual(self.pcm, self.E_char,
                                   lam_base=self.physics_weight,
                                   eps_base=config.get('eps_physics', 0.05))
        model2 = config.get('residual_model') or ReducedTwin3D(self.pcm)
        return PhysicsResidual(self.pcm, model2, self.E_char,
                               lam_base=self.physics_weight,
                               k_mushy=config.get('k_mushy', 3.0),
                               k_hyst=config.get('k_hyst', 1.0),
                               eps_base=config.get('eps_physics', 0.05))
