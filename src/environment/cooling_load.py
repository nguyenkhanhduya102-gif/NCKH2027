import os
import datetime as _dt
import numpy as np


DEFAULT_FLOOR_AREA = 550.0
CEILING_HEIGHT = 3.0
ACH = 0.5
RHO_CP_AIR = 1200.0
U_AVG = 1.2
THERMAL_MASS_PER_AREA = 165000.0
SETPOINT = 22.0
OCCUPIED_HOURS = (7, 19)
TARGET_PEAK_KW = 10.0
TARGET_MIN_KW = 0.75

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

CITY_KEYS = {
    'hanoi': ('hanoi', 'noi.bai'),
    'danang': ('da.nang', 'danang'),
    'hcm': ('ho.chi.minh', 'tan.son.nhat'),
}


def _find_epw(city='hanoi'):
    keys = CITY_KEYS.get(city, CITY_KEYS['hanoi'])
    for cand in [os.path.join(_PROJECT_ROOT, 'data', 'epw', f'{city}.epw')]:
        if os.path.exists(cand):
            return cand
    for root, _dirs, files in os.walk(os.path.join(_PROJECT_ROOT, 'data')):
        for f in files:
            if f.lower().endswith('.epw') and any(k in f.lower() for k in keys):
                return os.path.join(root, f)
    return None


def _parse_epw(path):
    dry_bulb = np.full(8760, np.nan)
    solar = np.zeros(8760)
    months = np.zeros(8760, dtype=int)
    days = np.zeros(8760, dtype=int)
    hours = np.zeros(8760, dtype=int)
    with open(path, 'r', errors='replace') as f:
        for line in f:
            if not line.strip():
                continue
            parts = line.strip().split(',')
            if len(parts) < 14:
                continue
            try:
                year, mon, day, hour = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
            except ValueError:
                continue
            if not (1 <= mon <= 12 and 1 <= day <= 31 and 1 <= hour <= 24):
                continue
            try:
                tdb = float(parts[6])
                ghi = float(parts[13])
            except ValueError:
                continue
            idx = (mon, day, hour)
            doy = _dt.date(year, mon, day).timetuple().tm_yday
            pos = (doy - 1) * 24 + (hour - 1)
            if pos >= 8760:
                continue
            dry_bulb[pos] = tdb
            solar[pos] = ghi
            months[pos] = mon
            days[pos] = day
            hours[pos] = hour
    if np.isnan(dry_bulb).all():
        raise ValueError(f"Khong doc duoc du lieu EPW: {path}")

    for pos in range(8760):
        if months[pos] == 0:
            d = _dayofyear_from_index(pos)
            months[pos] = d.month
            days[pos] = d.day
            hours[pos] = pos % 24 + 1

    dry_bulb = np.nan_to_num(dry_bulb, nan=np.nanmean(dry_bulb))
    return dry_bulb, solar, months, days, hours


def _dayofyear_from_index(i):
    doy = i // 24
    return _dt.date(2001, 1, 1) + _dt.timedelta(days=doy)


def _occupancy(month, day, hour):
    wd = _dt.date(2001, month, day).weekday()
    if wd >= 5:
        return 0.0
    if 7 <= hour < 19:
        return 1.0
    return 0.0


def _internal_gains(occ):
    people = 0.05 * DEFAULT_FLOOR_AREA * 80.0
    equip = 9.0 * DEFAULT_FLOOR_AREA
    light = 6.0 * DEFAULT_FLOOR_AREA
    return (people + equip + light) * occ


def _solar_gains(ghi):
    win_area = 50.0
    g_value = 0.35
    return win_area * g_value * ghi


def _rc_load_365d(dry_bulb, solar, months, days, hours, floor_area):
    A = floor_area
    V = A * CEILING_HEIGHT
    H_tr = U_AVG * A * 1.0
    q_ve = ACH * V / 3600.0
    H_ve = RHO_CP_AIR * q_ve
    H_tot = H_tr + H_ve
    C_m = THERMAL_MASS_PER_AREA * A
    dt_s = 3600.0

    n_days = 365
    load = np.zeros((n_days, 24))
    T_m = SETPOINT

    for i in range(n_days * 24):
        m, d, h = months[i], days[i], hours[i]
        doy = (i // 24) + 1
        occ = _occupancy(m, d, h)
        gains = _internal_gains(occ) + _solar_gains(solar[i])
        tamb = dry_bulb[i]

        if occ > 0 and 7 <= h < 19:
            q_cool = max(0.0, H_tot * (T_m - SETPOINT) + gains)
            T_m = SETPOINT
        else:
            q_cool = 0.0
            T_m = T_m + dt_s / C_m * (H_tot * (tamb - T_m) + gains)
        load[doy - 1, h - 1] = q_cool

    return load


def _scale_to_target(load_W, target_peak_kw=TARGET_PEAK_KW, target_min_kw=TARGET_MIN_KW):
    load_kw = load_W / 1000.0
    peak = float(np.percentile(load_kw, 99.5))
    if peak <= 0:
        scale = 1.0
    else:
        scale = target_peak_kw / peak
    load_kw = load_kw * scale
    return np.maximum(load_kw, target_min_kw)


def _synthetic_fallback(seed, floor_area):
    rng = np.random.RandomState(seed)
    base = 5.0
    peak_ratio = 2.0
    n_days = 365
    load = np.zeros((n_days, 24))
    for d in range(n_days):
        seasonal = 0.85 + 0.3 * np.sin(2 * np.pi * (d - 60) / 365.0)
        for h in range(24):
            if 9 <= h < 17:
                load[d, h] = base * peak_ratio * seasonal
            elif 17 <= h < 20:
                load[d, h] = base * (peak_ratio * 0.6) * seasonal
            elif 20 <= h < 22:
                load[d, h] = base * 0.4
            else:
                load[d, h] = base * 0.15
    noise = rng.normal(0, base * 0.05, load.shape)
    return np.maximum(load + noise, 0.1)


def generate_cooling_load_365d(seed=42, floor_area=DEFAULT_FLOOR_AREA,
                               city='hanoi', target_peak_kw=TARGET_PEAK_KW, **kwargs):
    epw = _find_epw(city)
    if epw is not None:
        dry_bulb, solar, months, days, hours = _parse_epw(epw)
        load_W = _rc_load_365d(dry_bulb, solar, months, days, hours, floor_area)
        load = _scale_to_target(load_W, target_peak_kw=target_peak_kw)
    else:
        load = _synthetic_fallback(seed, floor_area)

    rng = np.random.RandomState(seed)
    noise = rng.normal(0, 0.15, load.shape)
    load = np.maximum(load + noise, 0.1)
    return load


def generate_cooling_load_profile(n_hours=24, **kwargs):
    return generate_cooling_load_365d(**kwargs)[0, :n_hours]


if __name__ == '__main__':
    loads = generate_cooling_load_365d(seed=42)
    print(f"Cooling load (365x24): shape={loads.shape}, "
          f"peak={loads.max():.2f} kW, min={loads.min():.2f} kW, "
          f"mean day0={loads[0].mean():.2f} kW")
