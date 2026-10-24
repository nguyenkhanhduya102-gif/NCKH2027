"""Bo uoc luong trang thai pha: mo hinh rut gon Backward Euler + square-root UKF (cong 1)."""
import numpy as np

from .reduced_be import ReducedModelBE, material_constants
from .srukf import SquareRootUKF

DEFAULT_FILTER = {
    'sigma_model': 2e-4,
    'prior_std': 0.3,
    'sigma_bias_walk': 1e-5,
    'T_lo': None, 'T_hi': None,
    'meas_model': 'interp',
}

NOMINAL_KEYS = ('material', 'n_nodes', 'cell_thickness', 'n_hx', 'pcm_volume', 'U_tank',
                'tank_area_outer', 'T_amb', 'UA_hx_W_K', 'T_return', 'T_chiller', 'P_max')


def nominal_from_env(env):
    """Rut tham so DANH DINH tinh (khong phai trang thai) tu env vua dung, TRUOC reset."""
    vol_hx = env.pcm_volume * env.n_hx / env.pcm_nodes
    return {
        'material': material_constants(env.material),
        'n_nodes': env.pcm_nodes, 'cell_thickness': env.cell_thickness, 'n_hx': env.n_hx,
        'pcm_volume': env.pcm_volume, 'U_tank': env.U_tank,
        'tank_area_outer': env.tank_area_outer, 'T_amb': float(env.pcm.T_amb),
        'UA_hx_W_K': env._h_eff_nom * vol_hx * env.hx_area_scale,
        'T_return': env.T_return, 'T_chiller': env.T_chiller, 'P_max': env.P_max,
    }


class PhaseStateEstimator:

    def __init__(self, nominal, sensor_nodes=(0, 3, 5, 15, 29), R_diag=None, cfg=None, bias_std=None):
        missing = [k for k in NOMINAL_KEYS if k not in nominal]
        if missing:
            raise KeyError(f'nominal thieu: {missing}')
        self.nom = dict(nominal)
        self.cfg = dict(DEFAULT_FILTER, **(cfg or {}))
        self.model = ReducedModelBE.from_config(self.nom)
        self.rhoL = self.model.rhoL
        n = self.model.n
        self.sensor_nodes = np.array(sensor_nodes, dtype=int)
        self.blocks_of_sensor = self.sensor_nodes // self.model.coarsen
        self.m_dim = len(sensor_nodes)
        self.W = interp_weights(self.sensor_nodes, self.model) if self.cfg['meas_model'] == 'interp'             else block_weights(self.sensor_nodes, self.model)
        self.sqrt_R = np.diag(np.sqrt(np.asarray(R_diag, dtype=float))) if R_diag is not None \
            else np.eye(self.m_dim) * 0.1
        T_lo = self.cfg['T_lo'] if self.cfg['T_lo'] is not None else self.nom['T_chiller'] - 2.0
        T_hi = self.cfg['T_hi'] if self.cfg['T_hi'] is not None else self.nom['T_return'] + 2.0
        H_lo, H_hi = self.model.H_limits(T_lo, T_hi)
        self.h_lo, self.h_hi = H_lo / self.rhoL, H_hi / self.rhoL
        self.bias_std = None if bias_std is None else np.asarray(bias_std, dtype=float)
        self.n_h = n
        self.n_b = 0 if self.bias_std is None else self.m_dim
        self.ukf = SquareRootUKF(n + self.n_b)
        self.n_clip = 0
        self.last_innov = None

    def reset(self, soc_prior=0.5):
        H, mt = self.model.init_state(soc_prior)
        self.model.melting = mt
        x0 = np.concatenate([H / self.rhoL, np.zeros(self.n_b)])
        sd0 = np.concatenate([np.full(self.n_h, self.cfg['prior_std']),
                              self.bias_std if self.n_b else np.zeros(0)])
        self.ukf.init(x0, np.diag(sd0))
        self.n_clip = 0
        self.last_innov = None

    def _f(self, P_kW, dt):
        mt = self.model.melting.copy()
        nh = self.n_h

        def f(X):
            out = X.copy()
            out[:nh] = self.model.step_batch(X[:nh] * self.rhoL, P_kW, dt, mt)[0] / self.rhoL
            return out
        return f

    def _h(self):
        mt = self.model.melting.copy()
        W = self.W
        nh, nb = self.n_h, self.n_b

        def h(X):
            T = W @ self.model.H_to_T(X[:nh] * self.rhoL, mt)
            return T + X[nh:nh + nb] if nb else T
        return h

    def _sqrt_Q(self, P_kW, dt, mpe_P=0.054):
        sd_P = abs(P_kW) * mpe_P / np.sqrt(3.0) * 1000.0 / max(self.model.vol_hx, 1e-12)
        sd = np.sqrt(self.cfg['sigma_model'] ** 2
                     + (sd_P * dt / self.rhoL * self.model.hx_block_frac) ** 2)
        return np.diag(np.concatenate([sd, np.full(self.n_b, self.cfg['sigma_bias_walk'])]))

    def observe(self, y_T):
        """Chi cap nhat do (khong du doan) — dung o dau episode voi so do ban dau. Them 12/10 cho buoc 4 (env)."""
        innov = self.ukf.update(np.asarray(y_T, dtype=float), self._h(), self.sqrt_R, batch=True)
        x = self.ukf.x
        xc = x.copy()
        xc[:self.n_h] = np.clip(x[:self.n_h], self.h_lo, self.h_hi)
        if np.any(xc != x):
            self.n_clip += 1
            self.ukf.x = xc
        self.model.melting = self.model.update_hysteresis(self.ukf.x[:self.n_h] * self.rhoL)
        self.last_innov = innov
        return innov

    def step(self, y_T, P_meas_kW, dt):
        """Mot buoc: du doan voi P do duoc; cap nhat neu co so do (y_T = None -> mat do)."""
        self.ukf.predict(self._f(P_meas_kW, dt), self._sqrt_Q(P_meas_kW, dt), batch=True)
        innov = None
        if y_T is not None:
            innov = self.ukf.update(np.asarray(y_T, dtype=float), self._h(), self.sqrt_R, batch=True)
        x = self.ukf.x
        xc = x.copy()
        xc[:self.n_h] = np.clip(x[:self.n_h], self.h_lo, self.h_hi)
        if np.any(xc != x):
            self.n_clip += 1
            self.ukf.x = xc
        self.model.melting = self.model.update_hysteresis(self.ukf.x[:self.n_h] * self.rhoL)
        self.last_innov = innov
        return innov

    def H_hat(self):
        return self.ukf.x[:self.n_h] * self.rhoL

    def bias_hat(self):
        return self.ukf.x[self.n_h:].copy()

    def features(self):
        return _features(self.model, self.H_hat(), self.nom)


def _features(model, H, nom):
    mt = model.melting
    f = model.phase_fraction(H, mt)
    T = model.H_to_T(H, mt)
    T_hx = float(np.dot(model.hx_weight, T))
    ua = nom['UA_hx_W_K'] / 1000.0
    return {
        'SoC': float(1.0 - np.mean(f)),
        'T_avg': float(np.mean(T)),
        'm_bar': float(np.mean(4.0 * f * (1.0 - f))),
        'T_hx': T_hx,
        'P_phys_dis': ua * max(0.0, nom['T_return'] - T_hx),
        'P_phys_chg': ua * max(0.0, T_hx - nom['T_chiller']),
        'melting': mt.copy(),
    }


def block_weights(sensor_nodes, model):
    """Ma tran W gan ca khoi: cam bien o nut i doc nhiet do khoi chua nut i."""
    W = np.zeros((len(sensor_nodes), model.n))
    for i, x in enumerate(np.asarray(sensor_nodes, dtype=int)):
        W[i, x // model.coarsen] = 1.0
    return W


def interp_weights(sensor_nodes, model):
    """Ma tran W (m x n_khoi): T_cam_bien = W @ T_khoi, noi suy tuyen tinh giua tam khoi (chi so nut)."""
    centers = np.array([b.mean() for b in model._blocks])
    W = np.zeros((len(sensor_nodes), model.n))
    for i, x in enumerate(np.asarray(sensor_nodes, dtype=float)):
        if x <= centers[0]:
            W[i, 0] = 1.0
        elif x >= centers[-1]:
            W[i, -1] = 1.0
        else:
            j = int(np.searchsorted(centers, x) - 1)
            w = (x - centers[j]) / (centers[j + 1] - centers[j])
            W[i, j], W[i, j + 1] = 1.0 - w, w
    return W


class OpenLoopModel:
    """Doi chung 'mo hinh ho' cua E4/E5: CUNG mo hinh rut gon Backward Euler."""

    def __init__(self, nominal):
        self.nom = dict(nominal)
        self.model = ReducedModelBE.from_config(self.nom)

    def reset(self, soc_prior=0.5):
        self.H, mt = self.model.init_state(soc_prior)
        self.model.melting = mt

    def step(self, y_T, P_meas_kW, dt):
        self.H = self.model.step(self.H, P_meas_kW, dt)[0]
        self.model.melting = self.model.update_hysteresis(self.H)
        return None

    def features(self):
        return _features(self.model, self.H, self.nom)
