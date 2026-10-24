"""Bo cam bien mo phong."""
import numpy as np

PT100_CLASS = {'A': (0.15, 0.002), 'B': (0.30, 0.005)}

DEFAULT_SENSORS = {
    'pcm_nodes': (0, 3, 5, 15, 29),
    'pcm_class': 'A',
    'sigma_T': 0.02,
    'resolution': 0.01,
    'mpe_P': 0.054,
    'sigma_P_rel': 0.005,
    'zone_class': 'B',
    'hx_nodes': (0, 3, 5),
    'hx_bias_add': 0.0,
    'sigma_scale': 1.0,
}


def pt100_tolerance(T, cls):
    a, b = PT100_CLASS[cls]
    return a + b * np.abs(T)


class SensorSuite:

    def __init__(self, seed, cfg=None):
        self.cfg = dict(DEFAULT_SENSORS, **(cfg or {}))
        self.nodes = np.array(self.cfg['pcm_nodes'], dtype=int)
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), 0x5E45]))
        self.u_T = rng.uniform(-1.0, 1.0, self.nodes.size)
        self.b_P = rng.uniform(-self.cfg['mpe_P'], self.cfg['mpe_P'])
        self.u_zone = rng.uniform(-1.0, 1.0)
        self.rng = np.random.default_rng(np.random.SeedSequence([int(seed), 0x5E46]))

    def _quant(self, x):
        r = self.cfg['resolution']
        return np.round(np.asarray(x) / r) * r if r > 0 else np.asarray(x)

    def read_pcm(self, T_true_nodes):
        """T_true_nodes: nhiet do that tai `pcm_nodes` (do lop goi cap)."""
        T = np.asarray(T_true_nodes, dtype=float)
        y = T + self.u_T * pt100_tolerance(T, self.cfg['pcm_class']) \
            + self.rng.normal(0.0, self.cfg['sigma_T'] * self.cfg['sigma_scale'], T.size)
        if self.cfg['hx_bias_add']:
            y = y + self.cfg['hx_bias_add'] * np.isin(self.nodes, self.cfg['hx_nodes'])
        return self._quant(y)

    def read_power(self, P_true_kW):
        P = float(P_true_kW)
        return P * (1.0 + self.b_P) + self.rng.normal(0.0, self.cfg['sigma_P_rel'] * abs(P))

    def read_zone(self, T_zone_true):
        T = float(T_zone_true)
        y = T + self.u_zone * pt100_tolerance(T, self.cfg['zone_class']) \
            + self.rng.normal(0.0, self.cfg['sigma_T'])
        return float(self._quant(y))

    def nominal_bias_std(self, T_ref):
        """Do lech chuan tien nghiem cua bias moi Pt100: dung_sai/sqrt(3) (bias deu trong +-dung sai)."""
        return pt100_tolerance(np.full(self.nodes.size, T_ref), self.cfg['pcm_class']) / np.sqrt(3.0)

    def nominal_R_random(self):
        """Phan NGAU NHIEN cua phuong sai do (khi bias da la trang thai): sigma^2 + luong tu^2/12."""
        r = self.cfg['resolution']
        return np.full(self.nodes.size, self.cfg['sigma_T'] ** 2 + r * r / 12.0)

    def nominal_R_diag(self, T_ref):
        """Phuong sai do DANH DINH cho UKF: (dung_sai/sqrt(3))^2 + sigma^2 + luong tu^2/12."""
        tol = pt100_tolerance(np.full(self.nodes.size, T_ref), self.cfg['pcm_class'])
        r = self.cfg['resolution']
        return (tol / np.sqrt(3.0)) ** 2 + self.cfg['sigma_T'] ** 2 + r * r / 12.0
