"""Square-root UKF (Van der Merwe & Wan 2001), dang tong quat."""
import numpy as np
from scipy.linalg import solve_triangular


def _cholupdate(S, v, sign=1.0):
    """Cap nhat hang 1 cho S tam giac duoi: S S^T + sign v v^T. Tra ve (S_moi, ok)."""
    S = S.copy()
    v = np.asarray(v, dtype=float).copy()
    n = v.size
    for k in range(n):
        r2 = S[k, k] ** 2 + sign * v[k] ** 2
        if r2 <= 0.0 or not np.isfinite(r2):
            return S, False
        r = np.sqrt(r2)
        c, s = r / S[k, k], v[k] / S[k, k]
        S[k, k] = r
        if k + 1 < n:
            S[k + 1:, k] = (S[k + 1:, k] + sign * s * v[k + 1:]) / c
            v[k + 1:] = c * v[k + 1:] - s * S[k + 1:, k]
    return S, True


def _qr_lower(M):
    """Tra ve S tam giac duoi voi S S^T = M M^T (M: n x m, m >= n)."""
    R = np.linalg.qr(M.T, mode='r')
    S = R.T
    sgn = np.sign(np.diag(S))
    sgn[sgn == 0] = 1.0
    return S * sgn[None, :]


class SquareRootUKF:

    def __init__(self, n_x, eig_floor=1e-12):
        self.n = int(n_x)
        n = self.n
        self.gamma = np.sqrt(n)
        self.Wm = np.full(2 * n + 1, 1.0 / (2 * n)); self.Wm[0] = 0.0
        self.Wc = np.full(2 * n + 1, 1.0 / (2 * n)); self.Wc[0] = 2.0
        self.eig_floor = eig_floor
        self.n_fallback = 0
        self.x = np.zeros(n)
        self.S = np.eye(n)

    def init(self, x0, S0):
        self.x = np.asarray(x0, dtype=float).copy()
        self.S = np.asarray(S0, dtype=float).copy()

    def P(self):
        return self.S @ self.S.T

    def _sigma(self):
        G = self.gamma * self.S
        return np.hstack([self.x[:, None], self.x[:, None] + G, self.x[:, None] - G])

    def _sqrt_cov(self, X, mean, sqrt_noise):
        n = X.shape[0]
        D = X - mean[:, None]
        M = np.hstack([np.sqrt(self.Wc[1:])[None, :] * D[:, 1:], sqrt_noise])
        S = _qr_lower(M)
        S, ok = _cholupdate(S, np.sqrt(self.Wc[0]) * D[:, 0], +1.0)
        if not ok:
            S = self._repair(D @ np.diag(self.Wc) @ D.T + sqrt_noise @ sqrt_noise.T)
        return S

    def _repair(self, P):
        self.n_fallback += 1
        P = 0.5 * (P + P.T)
        w, V = np.linalg.eigh(P)
        w = np.maximum(w, self.eig_floor)
        return np.linalg.cholesky((V * w) @ V.T)

    def predict(self, f, sqrt_Q, batch=False):
        """Batch=True: f nhan ma tran diem sigma (n, 2n+1) va tra ve cung kich thuoc."""
        X = self._sigma()
        Xp = f(X) if batch else np.column_stack([f(X[:, i]) for i in range(X.shape[1])])
        xm = Xp @ self.Wm
        self.S = self._sqrt_cov(Xp, xm, sqrt_Q)
        self.x = xm
        return xm

    def update(self, y, h, sqrt_R, batch=False):
        """Tra ve dict innovation: e, Sy (can bac hai S_inn), d2."""
        X = self._sigma()
        Y = h(X) if batch else np.column_stack([h(X[:, i]) for i in range(X.shape[1])])
        ym = Y @ self.Wm
        Sy = self._sqrt_cov(Y, ym, sqrt_R)
        Dx = X - self.x[:, None]
        Dy = Y - ym[:, None]
        Pxy = (Dx * self.Wc[None, :]) @ Dy.T
        tmp = solve_triangular(Sy, Pxy.T, lower=True)
        K = solve_triangular(Sy.T, tmp, lower=False).T
        e = np.asarray(y, dtype=float) - ym
        self.x = self.x + K @ e
        U = K @ Sy
        S = self.S
        ok = True
        for j in range(U.shape[1]):
            S, ok = _cholupdate(S, U[:, j], -1.0)
            if not ok:
                break
        if not ok:
            S = self._repair(self.S @ self.S.T - U @ U.T)
        self.S = S
        z = solve_triangular(Sy, e, lower=True)
        return {'e': e, 'Sy': Sy, 'd2': float(z @ z), 'y_hat': ym}
