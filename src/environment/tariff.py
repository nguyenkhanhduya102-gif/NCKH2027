import numpy as np


TOU_PEAK_PERIODS = ((17.5, 22.5),)
TOU_OFFPEAK_PERIODS = ((0.0, 6.0),)

TOU_PRICE_OFFPEAK = 1918.0
TOU_PRICE_NORMAL = 3152.0
TOU_PRICE_PEAK = 5422.0


GRID_EF_BASE = 0.6592


def tou_period(hour, weekday=0):
    h = float(hour) % 24.0
    if any(start <= h < end for start, end in TOU_OFFPEAK_PERIODS):
        return 'offpeak'
    if weekday != 6 and any(start <= h < end for start, end in TOU_PEAK_PERIODS):
        return 'peak'
    return 'normal'


def generate_tou_profile(n_hours=24, weekday=0, rng=None,
                         peak=TOU_PRICE_PEAK, normal=TOU_PRICE_NORMAL,
                         offpeak=TOU_PRICE_OFFPEAK, noise_pct=0.0,
                         samples_per_hour=1):
    rng = rng or np.random
    levels = {'peak': peak, 'normal': normal, 'offpeak': offpeak}
    times = np.arange(n_hours, dtype=float) / float(samples_per_hour)
    prices = np.array([levels[tou_period(t, weekday)] for t in times],
                      dtype=float)
    if noise_pct > 0:
        prices = prices * (1.0 + rng.normal(0, noise_pct, n_hours))
    return np.maximum(prices, offpeak * 0.5)


def grid_emission_profile(n_hours=24, weekday=0, samples_per_hour=1):
    """He so phat thai theo tung buoc — HANG SO trong ngay."""
    return np.full(int(n_hours), GRID_EF_BASE, dtype=float)


PRICE_SCENARIOS = {
    'tou_evn': dict(kind='tou', peak=TOU_PRICE_PEAK, normal=TOU_PRICE_NORMAL,
                    offpeak=TOU_PRICE_OFFPEAK, shift=0,
                    desc='TOU EVN chuan (kinh doanh, <6kV, QD 1279) - kich ban huan luyen'),
    'tou_flat': dict(kind='tou', peak=3815.0, normal=TOU_PRICE_NORMAL, offpeak=2654.0, shift=0,
                     desc='OOD: chenh lech gia bi nen (peak/offpeak ~1.44x)'),
    'tou_sharp': dict(kind='tou', peak=7975.0, normal=TOU_PRICE_NORMAL, offpeak=1719.0, shift=0,
                      desc='OOD: chenh lech gia gian rong (peak/offpeak ~4.64x)'),
    'tou_shifted': dict(kind='tou', peak=TOU_PRICE_PEAK, normal=TOU_PRICE_NORMAL,
                        offpeak=TOU_PRICE_OFFPEAK, shift=2,
                        desc='OOD: khung gio cao diem dich muon 2 gio'),
}


def generate_price_profile(scenario='tou_evn', n_hours=24, weekday=0, rng=None,
                           samples_per_hour=1):
    if scenario not in PRICE_SCENARIOS:
        raise ValueError(f"Kich ban gia khong biet: {scenario}. "
                         f"Co: {sorted(PRICE_SCENARIOS)}")
    cfg = PRICE_SCENARIOS[scenario]
    if cfg['kind'] != 'tou':
        raise ValueError(f"Chi con kich ban kieu 'tou'; '{scenario}' co kind='{cfg['kind']}' "
                         f"(KE_HOACH 1.8 da xoa bieu gia bac thang sinh hoat).")
    prices = generate_tou_profile(n_hours, weekday=weekday, rng=rng,
                                  peak=cfg['peak'], normal=cfg['normal'],
                                  offpeak=cfg['offpeak'],
                                  samples_per_hour=samples_per_hour)
    shift = int(cfg.get('shift', 0))
    if shift:
        prices = np.roll(prices, shift * int(samples_per_hour))
    return prices


def price_spread(prices):
    prices = np.asarray(prices, dtype=float)
    return float(np.max(prices) / max(np.min(prices), 1e-9))
