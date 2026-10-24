import copy

import numpy as np


class EnsembleSurrogate:

    name = 'ensemble'

    def __init__(self, members, sigma_threshold=None):
        if not members:
            raise ValueError("Ensemble phai co it nhat mot thanh vien.")
        self.members = list(members)
        self.sigma_threshold = sigma_threshold

    def __len__(self):
        return len(self.members)

    def predict(self, H_now, Q_source, dt):
        preds = [np.asarray(m.predict(H_now, Q_source, dt), dtype=float)
                 for m in self.members]
        return np.mean(preds, axis=0)

    def predict_with_uncertainty(self, H_now, Q_source, dt):
        preds = np.stack([np.asarray(m.predict(H_now, Q_source, dt), dtype=float)
                          for m in self.members], axis=0)
        return preds.mean(axis=0), preds.var(axis=0)

    def sigma2_scalar(self, H_now, Q_source, dt, E_char, dx):
        _mean, var = self.predict_with_uncertainty(H_now, Q_source, dt)
        sigma_total = float(np.sum(np.sqrt(var)) * dx)
        return (sigma_total / max(E_char, 1e-9)) ** 2

    def calibrate(self, samples, quantile=0.9):
        s = np.asarray(samples, dtype=float)
        s = s[np.isfinite(s)]
        if s.size == 0:
            return None
        self.sigma_threshold = float(np.quantile(s, quantile))
        return self.sigma_threshold

    def is_out_of_confidence(self, sigma2):
        if self.sigma_threshold is None:
            return False
        return bool(sigma2 > self.sigma_threshold)

    def describe(self):
        return {'name': self.name, 'n_members': len(self.members),
                'sigma_threshold': self.sigma_threshold,
                'members': [getattr(m, 'name', type(m).__name__) for m in self.members]}


def make_reduced_ensemble(twin, n_members=5, k_spread=0.15, L_spread=0.05,
                          range_spread=0.30, seed=0):
    from .reduced import ReducedTwin

    rng = np.random.RandomState(seed)
    members = []
    for i in range(n_members):
        t = copy.copy(twin)
        if i > 0:
            t.k_s = twin.k_s * (1 + rng.uniform(-k_spread, k_spread))
            t.k_l = twin.k_l * (1 + rng.uniform(-k_spread, k_spread))
            t.L = twin.L * (1 + rng.uniform(-L_spread, L_spread))
            t.T_range = max(twin.T_range * (1 + rng.uniform(-range_spread, range_spread)), 0.05)
        m = ReducedTwin(t)
        m.name = f'reduced_{i}'
        members.append(m)
    return EnsembleSurrogate(members)
