import os
import numpy as np

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_EPLUS_DIR = os.path.join(_PROJECT_ROOT, 'data', 'eplus')

_EPLUS_COLUMN_HINTS = [
    'Zone Ideal Loads Supply Air Total Cooling Rate',
    'Zone Air System Sensible Cooling Rate',
    'Cooling Coil Total Cooling Rate',
    'DistrictCooling:Facility',
]


def _candidate_files(city):
    names = [f'{city}.csv', f'{city}_cooling.csv', f'{city}_hourly.csv']
    return [os.path.join(_EPLUS_DIR, n) for n in names]


def find_eplus_csv(city='hanoi'):
    for p in _candidate_files(city):
        if os.path.exists(p):
            return p
    if os.path.isdir(_EPLUS_DIR):
        for f in sorted(os.listdir(_EPLUS_DIR)):
            if f.lower().endswith('.csv') and city.lower() in f.lower():
                return os.path.join(_EPLUS_DIR, f)
    return None


def _pick_cooling_column(header):
    lowered = [h.strip().lower() for h in header]
    for hint in _EPLUS_COLUMN_HINTS:
        h = hint.lower()
        for i, col in enumerate(lowered):
            if h in col:
                return i
    for i, col in enumerate(lowered):
        if 'cooling' in col and 'rate' in col:
            return i
    return None


def _pick_weekday_column(header):
    for i, col in enumerate(header):
        if col.strip().lower().startswith('weekday'):
            return i
    return None


def assumed_weekdays(n_days=365):
    """Ngam dinh cu: ngay 0 = thu Hai. CHI dung khi nguon tai khong ghi thu."""
    return np.arange(n_days) % 7


def parse_eplus_csv(path, target_peak_kw=None):
    with open(path, 'r', errors='replace') as f:
        header = f.readline().strip().split(',')
        col = _pick_cooling_column(header)
        if col is None:
            raise ValueError(
                f"Khong tim thay cot cong suat lam mat trong {path}. "
                f"Header: {header[:8]}...")
        wcol = _pick_weekday_column(header)
        vals, wds = [], []
        for line in f:
            parts = line.strip().split(',')
            if len(parts) <= col:
                continue
            try:
                v = float(parts[col])
                w = int(parts[wcol]) if wcol is not None and len(parts) > wcol else -1
            except ValueError:
                continue
            vals.append(v)
            wds.append(w)

    arr = np.asarray(vals, dtype=float)
    if arr.size < 8760:
        raise ValueError(f"CSV E+ chi co {arr.size} gio, can >= 8760: {path}")
    arr = arr[:8760] / 1000.0
    loads = arr.reshape(365, 24)

    if wcol is not None:
        wd_hourly = np.asarray(wds[:8760], dtype=int).reshape(365, 24)
        if (wd_hourly < 0).any() or (wd_hourly != wd_hourly[:, :1]).any():
            raise ValueError(f"Cot Weekday khong nhat quan trong ngay: {path}")
        weekdays, wd_source = wd_hourly[:, 0].copy(), 'eplus_csv'
    else:
        weekdays, wd_source = assumed_weekdays(365), 'assumed_monday'
        print(f"  [!] {os.path.basename(path)} khong co cot Weekday -> ngam dinh ngay 0 = thu Hai. "
              f"Chay: python -m src.build_eplus_dataset --postprocess-only")

    meta = {'source': 'energyplus', 'file': os.path.basename(path),
            'column': header[col].strip(),
            'weekdays': weekdays, 'weekday_source': wd_source,
            'raw_peak_kW': float(loads.max()),
            'raw_annual_kWh': float(loads.sum())}
    if target_peak_kw is not None:
        peak = float(np.percentile(loads, 99.5))
        if peak > 0:
            scale = target_peak_kw / peak
            loads = loads * scale
            meta['scaled_to_peak_kW'] = target_peak_kw
            meta['scale_factor'] = float(scale)
    return np.maximum(loads, 0.0), meta


def load_cooling_profile(city='hanoi', seed=42, target_peak_kw=None,
                         prefer='eplus', floor_area=550.0):
    if prefer == 'eplus':
        path = find_eplus_csv(city)
        if path is not None:
            try:
                return parse_eplus_csv(path, target_peak_kw=target_peak_kw)
            except (ValueError, OSError) as e:
                print(f"  [!] Doc CSV E+ that bai ({e}); roi ve mo hinh RC.")

    from .cooling_load import generate_cooling_load_365d
    loads = generate_cooling_load_365d(seed=seed, floor_area=floor_area,
                                       city=city, target_peak_kw=target_peak_kw)
    meta = {'source': 'rc_iso13790', 'city': city,
            'weekdays': np.arange(365) % 7, 'weekday_source': 'rc_calendar_2001',
            'note': 'Chua co ket qua EnergyPlus -> dung mo hinh RC 1R1C (ISO 13790).'}
    return loads, meta
