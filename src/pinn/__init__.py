from .staged_stefan import (make_physics, Physics, train_0a, train_0b, train_0c,
                            train_0d, eval_field_0a, eval_field_0b,
                            eval_field_0c_0d, rmse_vs)

__all__ = [
    'make_physics', 'Physics',
    'train_0a', 'train_0b', 'train_0c', 'train_0d',
    'eval_field_0a', 'eval_field_0b', 'eval_field_0c_0d', 'rmse_vs',
    'EnthalpyPINN', 'EnthalpyParams', 'train_stefan_pinn',
]


def __getattr__(name):
    if name in ('EnthalpyPINN', 'EnthalpyParams', 'train_stefan_pinn',
                'pinn_front', 'pinn_field', 'make_params'):
        from . import pinn_stefan
        return getattr(pinn_stefan, name)
    raise AttributeError(name)
