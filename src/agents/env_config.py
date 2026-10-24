
BASE_ENV = {
    'dt': 120.0,
    'episode_hours': 24,
    'n_modules': 47, 'module_volume': 0.27,
    'P_max': 230.0,
    'P_discharge_max': 230.0,
    'P_charge_max': 195.0,
    'P_chiller_max': 650.0,
    'COP_direct': 2.96,
    'COP_charge': 2.17,
    'chiller_ice_capacity_factor': 0.70,
    'plant_topology': 'dedicated_ice',
    'pcm_nodes': 30,
    'cell_thickness': 0.025,
    'h_eff': 30000.0,
    'w_int': 20.0, 'w_unmet': 5.0, 'service_supervisor': True,
    'material': 'water',
    'floor_area': 11345.0,
    'ua_per_area': 0.96,
    'mass_per_area': 120e3,
    'frame_stack': 8,
    'price_scenario': 'tou_evn',
    'load_scenario': 'hanoi',
    'residual_source': 'reduced',
    'w_e': 1.0, 'w_c': 8.0, 'w_sw': 0.05, 'w_ls': 0.0,
    'soc_init': 'random',
}


def make_train_env_config(physics_weight=0.0, safety_projection=False,
                          domain_randomization=True, **overrides):
    cfg = dict(BASE_ENV)
    cfg.update({
        'physics_weight': physics_weight,
        'safety_projection': safety_projection,
        'domain_randomization': domain_randomization,
    })
    cfg.update(overrides)
    return cfg


ALGO_DEFAULTS = {
    'SAC': {
        'learning_rate': 3e-4, 'buffer_size': 200000, 'batch_size': 256,
        'tau': 0.005, 'gamma': 0.9982, 'ent_coef': 'auto',
        'learning_starts': 5000, 'train_freq': 1, 'gradient_steps': 1,
        'verbose': 1,
    },
    'PPO': {
        'learning_rate': 3e-4, 'n_steps': 2048, 'batch_size': 64, 'n_epochs': 10,
        'gamma': 0.9982, 'gae_lambda': 0.95, 'clip_range': 0.2, 'ent_coef': 0.01,
        'verbose': 1,
    },
}
