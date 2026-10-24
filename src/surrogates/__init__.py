from .reduced import ReducedTwin
from .residual import (PhysicsResidual, CommandResidual, mushiness, phase_regime)
from .ensemble import EnsembleSurrogate, make_reduced_ensemble

__all__ = [
    'ReducedTwin', 'PhysicsResidual', 'CommandResidual', 'mushiness',
    'phase_regime', 'EnsembleSurrogate', 'make_reduced_ensemble',
    'DataDrivenSurrogate', 'collect_transitions', 'PINNSurrogate',
    'make_residual_source',
]


def __getattr__(name):
    if name in ('DataDrivenSurrogate', 'collect_transitions'):
        from . import data_driven
        return getattr(data_driven, name)
    if name == 'PINNSurrogate':
        from .pinn_surrogate import PINNSurrogate
        return PINNSurrogate
    raise AttributeError(name)


def make_residual_source(kind, twin, E_char, lam_base=1.0, eps_base=0.05,
                         k_mushy=3.0, k_hyst=1.0, model2=None, **kwargs):
    if kind == 'none':
        return None
    if kind == 'command':
        return CommandResidual(twin, E_char, lam_base=lam_base, eps_base=eps_base)

    if model2 is None:
        if kind == 'reduced':
            model2 = ReducedTwin(twin)
        elif kind == 'ensemble':
            model2 = make_reduced_ensemble(twin, **kwargs)
        else:
            raise ValueError(f"nguon residual '{kind}' can truyen model2 da san sang.")

    return PhysicsResidual(twin, model2, E_char, lam_base=lam_base,
                           k_mushy=k_mushy, k_hyst=k_hyst, eps_base=eps_base)
