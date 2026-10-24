import numpy as np

from .tariff import (
    PRICE_SCENARIOS, generate_price_profile, grid_emission_profile,
    price_spread,
)

_LOAD_CACHE = {}

LOAD_SCENARIOS = {
    'hanoi': dict(city='hanoi', scale=1.0,
                  desc='Ha Noi (mien Bac, co mua dong) - kich ban huan luyen'),
    'danang': dict(city='danang', scale=1.0,
                   desc='OOD: Da Nang (mien Trung)'),
    'hcm': dict(city='hcm', scale=1.0,
                desc='OOD: TP.HCM (mien Nam, nong quanh nam)'),
    'hanoi_load_110': dict(city='hanoi', scale=1.10,
                           desc='OOD kha thi: bien do tai x1,10 (dinh 843 kW < 880 kW)'),
    'hanoi_overload_130': dict(city='hanoi', scale=1.30,
                               desc='QUA TAI x1,30 (dinh 996 kW > 880 kW): phep thu suy giam dich vu'),
    'hanoi_load_low': dict(city='hanoi', scale=0.7,
                           desc='OOD: bien do tai x0,7 (sai lech quy mo cong trinh / phu tai)'),
}

EVAL_SCENARIOS = [
    ('train',      'tou_evn',          'hanoi'),
    ('ood_flat',   'tou_flat',         'hanoi'),
    ('ood_sharp',  'tou_sharp',        'hanoi'),
    ('ood_shift',  'tou_shifted',      'danang'),
    ('ood_hcm',    'tou_evn',          'hcm'),
    ('ood_load_110', 'tou_evn',        'hanoi_load_110'),
]

OVERLOAD_SCENARIOS = [
    ('overload_130', 'tou_evn', 'hanoi_overload_130'),
]


def describe_scenarios():
    rows = []
    for name, pr, ld in EVAL_SCENARIOS:
        rows.append({
            'scenario': name,
            'price': pr, 'price_desc': PRICE_SCENARIOS[pr]['desc'],
            'load': ld, 'load_desc': LOAD_SCENARIOS[ld]['desc'],
            'in_distribution': name == 'train',
        })
    return rows


def generate_cooling_loads(load_scenario='hanoi', n_days=365, seed=42):
    if load_scenario not in LOAD_SCENARIOS:
        raise ValueError(f"Kich ban tai khong biet: {load_scenario}. "
                         f"Co: {sorted(LOAD_SCENARIOS)}")
    cfg = LOAD_SCENARIOS[load_scenario]
    key = (load_scenario, seed)
    if key not in _LOAD_CACHE:
        from .cooling_load_eplus import load_cooling_profile
        loads, meta = load_cooling_profile(city=cfg['city'], seed=seed,
                                           target_peak_kw=None)
        _LOAD_CACHE[key] = (loads, meta)
    loads, meta = _LOAD_CACHE[key]
    scale = float(cfg.get('scale', 1.0))
    if scale != 1.0:
        loads = loads * scale
    meta = dict(meta, load_scenario=load_scenario, load_scale=scale)
    meta['weekdays'] = np.asarray(meta['weekdays'])[:n_days].copy()
    return loads[:n_days].copy(), meta


def generate_price_load_data(n_days=30, seed=42, price_scenario='tou_evn',
                             load_scenario='hanoi', samples_per_hour=1):
    loads, meta = generate_cooling_loads(load_scenario, n_days=n_days, seed=seed)
    weekdays = np.asarray(meta['weekdays'], dtype=int)
    rng = np.random.RandomState(seed)
    n_price_steps = 24 * int(samples_per_hour)
    prices = np.array([
        generate_price_profile(price_scenario, n_price_steps, weekday=int(weekdays[d]),
                               rng=rng, samples_per_hour=samples_per_hour)
        for d in range(n_days)
    ])
    return prices, loads, weekdays


def generate_full_scenario(n_days=30, seed=42, price_scenario='tou_evn',
                           load_scenario='hanoi'):
    prices, loads, weekdays = generate_price_load_data(
        n_days=n_days, seed=seed,
        price_scenario=price_scenario, load_scenario=load_scenario)
    emissions = np.array([grid_emission_profile(24, weekday=int(weekdays[d]))
                          for d in range(n_days)])
    _l, load_meta = generate_cooling_loads(load_scenario, n_days=1, seed=seed)
    meta = {
        'price_scenario': price_scenario,
        'price_desc': PRICE_SCENARIOS[price_scenario]['desc'],
        'price_spread': price_spread(prices[0]),
        'load_scenario': load_scenario,
        'load_source': load_meta.get('source'),
        'weekday_source': load_meta.get('weekday_source'),
    }
    return {'prices': prices, 'loads': loads, 'emissions': emissions,
            'weekdays': weekdays, 'meta': meta}


if __name__ == '__main__':
    for name, pr, ld in EVAL_SCENARIOS:
        d = generate_full_scenario(n_days=3, price_scenario=pr, load_scenario=ld)
        print(f"{name:10s} | gia {d['prices'][0].min():6.0f}-{d['prices'][0].max():6.0f} "
              f"(spread {d['meta']['price_spread']:.2f}x) | "
              f"tai {d['loads'][0].min():5.2f}-{d['loads'][0].max():5.2f} kW | "
              f"nguon tai: {d['meta']['load_source']} | thu: {d['meta']['weekday_source']}")
