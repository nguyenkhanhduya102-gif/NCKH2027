import numpy as np


class PINNSurrogate:

    name = 'pinn'
    supports_control = False

    def __init__(self, nets, physics, twin):
        self.nets = nets
        self.p = physics
        self.twin = twin
        self.n = twin.n_nodes
        self.x_n = np.clip(twin.x / physics.L, 0.0, 1.0)

    def predict_T_field(self, t):
        from ..pinn.staged_stefan import eval_field_0c_0d, _tau_of_t
        tau = _tau_of_t(self.p, np.atleast_1d(float(t)))
        T, _s_n = eval_field_0c_0d(self.p, self.nets, self.x_n, tau)
        return T[0]

    def predict_field(self, t):
        T = self.predict_T_field(t)
        return self.twin._T_to_H(T, Tc=np.full(self.n, self.twin.T_melt))

    def predict_front(self, t):
        from ..pinn.staged_stefan import eval_field_0c_0d, _tau_of_t
        tau = _tau_of_t(self.p, np.atleast_1d(float(t)))
        _T, s_n = eval_field_0c_0d(self.p, self.nets, self.x_n, tau)
        return float(s_n[0] * self.p.L)

    def predict(self, H_now, Q_source, dt, t_now=None):
        Q = np.atleast_1d(np.asarray(Q_source, dtype=float))
        self.last_call_out_of_scope = bool(np.any(np.abs(Q) > 1e-9))
        if t_now is None:
            raise ValueError(
                "PINNSurrogate.predict can t_now (thoi diem tuyet doi) vi PINN "
                "tham so hoa theo thoi gian, khong theo trang thai.")
        return self.predict_field(t_now + dt)

    def describe(self):
        return {'name': self.name, 'supports_control': self.supports_control,
                'physics_informed': True, 'n_nodes': self.n}
