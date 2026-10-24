import numpy as np


def mushiness(phase_fraction):
    f = np.clip(np.asarray(phase_fraction, dtype=float), 0.0, 1.0)
    return 4.0 * f * (1.0 - f)


def phase_regime(phase_fraction, tol=1e-3):
    f = np.clip(np.asarray(phase_fraction, dtype=float), 0.0, 1.0)
    out = np.full(f.shape, 'mushy', dtype=object)
    out[f <= tol] = 'solid'
    out[f >= 1.0 - tol] = 'liquid'
    return out


class PhysicsResidual:

    def __init__(self, twin, model2, E_char,
                 lam_base=1.0, k_mushy=3.0, k_hyst=1.0,
                 eps_base=0.05):
        self.twin = twin
        self.model2 = model2
        self.E_char = float(E_char)
        self.lam_base = float(lam_base)
        self.k_mushy = float(k_mushy)
        self.k_hyst = float(k_hyst)
        self.eps_base = float(eps_base)

    def adapt_factor(self, phase_fraction):
        f = np.clip(np.asarray(phase_fraction, dtype=float), 0.0, 1.0)
        m_bar = float(np.mean(mushiness(f)))
        g_mushy = float(np.mean((f > 1e-3) & (f < 1.0 - 1e-3)))
        return 1.0 + self.k_mushy * m_bar + self.k_hyst * g_mushy, m_bar, g_mushy

    def lam_of_phi(self, phase_fraction, lam_base=None):
        base = self.lam_base if lam_base is None else float(lam_base)
        fac, _, _ = self.adapt_factor(phase_fraction)
        return base * fac

    def eps_of_phi(self, phase_fraction):
        fac, _, _ = self.adapt_factor(phase_fraction)
        return self.eps_base * fac

    def compute(self, H_before, H_after_twin, Q_source, dt,
                phase_fraction_before=None, lam_base=None, E_commanded=None):
        H_before = np.asarray(H_before, dtype=float)
        H_after_twin = np.asarray(H_after_twin, dtype=float)

        H_pred = self.model2.predict(H_before, Q_source, dt)
        r_nodes = H_after_twin - np.asarray(H_pred, dtype=float)

        domain = self.twin.dx * np.size(r_nodes)
        r_total = float(np.sqrt(np.mean(r_nodes ** 2)) * domain)
        r_signed = float(np.sum(r_nodes) * self.twin.dx)
        r_hat = r_total / max(self.E_char, 1e-9)

        if phase_fraction_before is None:
            phase_fraction_before = self.twin.phase_fraction
        fac, m_bar, g_mushy = self.adapt_factor(phase_fraction_before)
        base = self.lam_base if lam_base is None else float(lam_base)
        lam_eff = base * fac

        soc_model2 = float('nan')
        if hasattr(self.model2, 'phase_fraction'):
            try:
                soc_model2 = 1.0 - float(np.mean(self.model2.phase_fraction(H_pred)))
            except Exception:
                pass

        return {
            'r_nodes': r_nodes,
            'r_total': r_total,
            'r_signed': r_signed,
            'r_hat': r_hat,
            'SoC_model2': soc_model2,
            'penalty': lam_eff * r_hat ** 2,
            'lam_eff': lam_eff,
            'eps_eff': self.eps_base * fac,
            'm_bar': m_bar,
            'g_mushy': g_mushy,
        }


class CommandResidual:

    name = 'command'

    def __init__(self, twin, E_char, lam_base=1.0, eps_base=0.05, **_kw):
        self.twin = twin
        self.E_char = float(E_char)
        self.lam_base = float(lam_base)
        self.eps_base = float(eps_base)

    def adapt_factor(self, phase_fraction):
        return 1.0, 0.0, 0.0

    def lam_of_phi(self, phase_fraction, lam_base=None):
        return self.lam_base if lam_base is None else float(lam_base)

    def eps_of_phi(self, phase_fraction):
        return self.eps_base

    def compute(self, H_before, H_after_twin, Q_source, dt,
                phase_fraction_before=None, lam_base=None, E_commanded=None):
        """Dinh nghia CU (doi chung): lech giua nang luong THUC vao/ra be va nang luong DUOC LENH."""
        if E_commanded is None:
            raise ValueError(
                'CommandResidual can E_commanded (J/m2). Khong truyen thi r_total chi la dE_actual '
                'va doi chung mat y nghia — xem NHAT_KY muc B2.')
        dE_actual = float(np.sum(H_after_twin - H_before) * self.twin.dx)
        r_total = dE_actual - float(E_commanded)
        r_hat = r_total / max(self.E_char, 1e-9)
        base = self.lam_base if lam_base is None else float(lam_base)
        return {
            'r_nodes': np.zeros_like(np.asarray(H_before, dtype=float)),
            'r_total': r_total, 'r_signed': r_total, 'r_hat': r_hat,
            'penalty': base * r_hat ** 2,
            'lam_eff': base, 'eps_eff': self.eps_base,
            'm_bar': 0.0, 'g_mushy': 0.0,
        }
