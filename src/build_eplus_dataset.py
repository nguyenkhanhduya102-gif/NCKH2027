import argparse
import datetime
import os
import re
import shutil
import subprocess
import sys
import tempfile

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
EPLUS_DIR = os.path.join(DATA_DIR, 'eplus')
IDF_OUT_DIR = os.path.join(EPLUS_DIR, '_idf')
RUN_OUT_DIR = os.path.join(EPLUS_DIR, '_run')

def _find_eplus_home():
    """Tim EnergyPlus: bien moi truong -> trong thu muc du an -> o C:. Tra ve None neu khong co."""
    cands = []
    if os.environ.get('ENERGYPLUS_HOME'):
        cands.append(os.environ['ENERGYPLUS_HOME'])
    cands.append(os.path.join(PROJECT_ROOT, 'EnergyPlusV26-1-0'))
    cands.append(r'C:\EnergyPlusV26-1-0')
    for d in cands:
        if os.path.exists(os.path.join(d, 'energyplus.exe')):
            return d
    return cands[-1]


EPLUS_HOME = _find_eplus_home()
EPLUS_EXE = os.path.join(EPLUS_HOME, 'energyplus.exe')
READVARS_EXE = os.path.join(EPLUS_HOME, 'PostProcess', 'ReadVarsESO.exe')


def _proto(name):
    return os.path.join(EPLUS_HOME, 'ExampleFiles', name + '.idf')


AUTOSIZE = {'Chiller:Electric:EIR': ['Reference Capacity']}

BUILDINGS = {
    'hotel_large': dict(
        idf='ASHRAE901_HotelLarge_STD2019_Denver', vn_schedules=False, autosize=AUTOSIZE,
        cooling_sizing_factor=1.25,
        desc='Khach san lon: 24/7, dinh tai buoi toi, TRAM CHILLER NUOC LANH trung tam '
             '(3 chiller, 33 dan nuoc lanh) — case chinh, chot 2026-09-22'),
    'office_small': dict(
        idf='ASHRAE901_OfficeSmall_STD2019_Denver', vn_schedules=True, autosize=None,
        desc='Van phong nho: DX rooftop, dong cua 18h30 — case CU, chi 6,2 % tai trong '
             'khung cao diem QD 963; giu de doi chieu'),
}
DEFAULT_BUILDING = 'hotel_large'

CITIES = {
    'hanoi': 'VNM_NVN_Hanoi',
    'danang': 'VNM_CVN_Da.Nang',
    'hcm': 'VNM_SVN_Ho.Chi.Minh',
}

DESIGN_DAY_KEYS = ('Ann Htg 99.6% Condns DB', 'Ann Clg .4% Condns DB=>MWB')

COOLING_COL_KEY = 'cooling coil total cooling rate'

VN_SCHEDULES = {
    'BLDG_OCC_SCH': """    BLDG_OCC_SCH,            !- Name
    Fraction,                !- Schedule Type Limits Name
    Through: 12/31,
    For: Weekdays,
    Until: 7:00,0.0,
    Until: 7:30,0.05,
    Until: 8:00,0.30,
    Until: 12:00,1.0,
    Until: 13:30,0.35,
    Until: 17:30,1.0,
    Until: 18:30,0.25,
    Until: 22:00,0.05,
    Until: 24:00,0.0,
    For: AllOtherDays,
    Until: 24:00,0.0;
""",
    'BLDG_LIGHT_SCH': """    BLDG_LIGHT_SCH,          !- Name
    Fraction,                !- Schedule Type Limits Name
    Through: 12/31,
    For: Weekdays,
    Until: 7:00,0.05,
    Until: 7:30,0.20,
    Until: 8:00,0.40,
    Until: 12:00,0.90,
    Until: 13:30,0.50,
    Until: 17:30,0.90,
    Until: 18:30,0.40,
    Until: 22:00,0.15,
    Until: 24:00,0.05,
    For: AllOtherDays,
    Until: 24:00,0.05;
""",
    'BLDG_EQUIP_SCH': """    BLDG_EQUIP_SCH,          !- Name
    Fraction,                !- Schedule Type Limits Name
    Through: 12/31,
    For: Weekdays,
    Until: 7:00,0.20,
    Until: 8:00,0.45,
    Until: 12:00,0.95,
    Until: 13:30,0.60,
    Until: 17:30,0.95,
    Until: 18:30,0.45,
    Until: 22:00,0.25,
    Until: 24:00,0.20,
    For: AllOtherDays,
    Until: 24:00,0.20;
""",
    'HVACOperationSchd': """    HVACOperationSchd,       !- Name
    on/off,                  !- Schedule Type Limits Name
    Through: 12/31,
    For: Weekdays SummerDesignDay,
    Until: 07:00,0.0,
    Until: 18:30,1.0,
    Until: 24:00,0.0,
    For: AllOtherDays,
    Until: 24:00,0.0;
""",
    'CLGSETP_SCH_NO_OPTIMUM': """    CLGSETP_SCH_NO_OPTIMUM,  !- Name
    Temperature,             !- Schedule Type Limits Name
    Through: 12/31,
    For: Weekdays,
    Until: 7:00,29.44,
    Until: 18:30,23.89,
    Until: 24:00,29.44,
    For: SummerDesignDay,
    Until: 24:00,23.89,
    For: AllOtherDays,
    Until: 24:00,29.44;
""",
    'HTGSETP_SCH_NO_OPTIMUM': """    HTGSETP_SCH_NO_OPTIMUM,  !- Name
    Temperature,             !- Schedule Type Limits Name
    Through: 12/31,
    For: Weekdays,
    Until: 7:00,15.56,
    Until: 18:30,21.11,
    Until: 24:00,15.56,
    For: WinterDesignDay,
    Until: 24:00,21.11,
    For: AllOtherDays,
    Until: 24:00,15.56;
""",
    'INFIL_QUARTER_ON_SCH': """    INFIL_QUARTER_ON_SCH,    !- Name
    fraction,                !- Schedule Type Limits Name
    Through: 12/31,
    For: Weekdays SummerDesignDay,
    Until: 07:00,1.0,
    Until: 18:30,0.25,
    Until: 24:00,1.0,
    For: AllOtherDays,
    Until: 24:00,1.0;
""",
}

RUN_PERIOD_FULL_YEAR = """  RunPeriod,
    Full Year,               !- Name
    1,                       !- Begin Month
    1,                       !- Begin Day of Month
    ,                        !- Begin Year
    12,                      !- End Month
    31,                      !- End Day of Month
    ,                        !- End Year
    Monday,                  !- Day of Week for Start Day  (KE_HOACH 0.10: tuong minh; truoc de trong -> E+ lay Chu nhat)
    No,                      !- Use Weather File Holidays and Special Days
    No,                      !- Use Weather File Daylight Saving Period
    No,                      !- Apply Weekend Holiday Rule
    Yes,                     !- Use Weather File Rain Indicators
    Yes;                     !- Use Weather File Snow Indicators
"""

OUTPUT_VARS = """
!-   ===========  BIEN XUAT CHO DE TAI PCRL-PCM  ===========

Output:Variable,*,Cooling Coil Total Cooling Rate,Hourly;
Output:Variable,*,Site Outdoor Air Drybulb Temperature,Hourly;
Output:Variable,*,Zone Air Temperature,Hourly;
"""

RVI_VARIABLES = [
    'Cooling Coil Total Cooling Rate',
    'Site Outdoor Air Drybulb Temperature',
    'Zone Air Temperature',
]


def _strip_comment(line):
    return line.split('!')[0]


WEEKDAY_NAMES = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']

REMOVE_CLASSES = ('RunPeriodControl:DaylightSavingTime', 'RunPeriodControl:SpecialDays')


def find_blocks(lines, class_name):
    prefix = class_name.lower() + ','
    spans = []
    i = 0
    while i < len(lines):
        if _strip_comment(lines[i]).strip().lower().startswith(prefix):
            j = i
            while j < len(lines) and ';' not in _strip_comment(lines[j]):
                j += 1
            spans.append((i, min(j, len(lines) - 1)))
            i = j + 1
        else:
            i += 1
    return spans


def replace_blocks(lines, class_name, new_text):
    spans = find_blocks(lines, class_name)
    if not spans:
        raise ValueError(f"Khong tim thay doi tuong '{class_name}' trong IDF.")
    out = list(lines)
    for k, (start, end) in enumerate(reversed(spans)):
        is_first = (k == len(spans) - 1)
        repl = new_text.splitlines(keepends=True) if (is_first and new_text) else []
        out[start:end + 1] = repl
    return out


def find_object_blocks(lines, class_name):
    """Nhu find_blocks nhung CHI lay khai bao doi tuong that."""
    return [(s, e) for s, e in find_blocks(lines, class_name) if '!-' not in lines[s]]


def autosize_fields(lines, mapping):
    """Dat cac truong kich co ve Autosize."""
    out, log = list(lines), []
    for cls, fields in mapping.items():
        for start, end in reversed(find_object_blocks(out, cls)):
            for i in range(start, end + 1):
                m = re.match(r'(\s*)([^,;!]*?)\s*([,;])(\s*!-\s*)(.*)', out[i])
                if not m:
                    continue
                label, value = m.group(5), m.group(2)
                if not any(f.lower() in label.lower() for f in fields):
                    continue
                if value.strip().lower() in ('autosize', ''):
                    continue
                out[i] = f"{m.group(1)}Autosize{m.group(3)}{m.group(4)}{label}\n"
                log.append(f"{cls}: {label.split('{')[0].strip()} {value} -> Autosize")
    return out, log


def set_cooling_sizing_factor(lines, factor):
    """Doi 'Cooling Sizing Factor' trong Sizing:Parameters."""
    spans = find_object_blocks(lines, 'Sizing:Parameters')
    if not spans:
        raise ValueError('Khong tim thay Sizing:Parameters trong IDF.')
    out = list(lines)
    start, end = spans[0]
    for i in range(start, end + 1):
        m = re.match(r'(\s*)([^,;!]*?)\s*([,;])(\s*!-\s*)(.*Cooling Sizing Factor.*)', out[i])
        if m:
            out[i] = f"{m.group(1)}{factor},{m.group(4)}{m.group(5)}\n"
            return out, f"Cooling Sizing Factor {m.group(2)} -> {factor}"
    raise ValueError('Khong thay truong Cooling Sizing Factor.')


def remove_blocks(lines, class_name):
    out = list(lines)
    for start, end in reversed(find_blocks(lines, class_name)):
        del out[start:end + 1]
    return out


def replace_schedule(lines, name, new_body):
    target = name.lower() + ','
    for i, line in enumerate(lines):
        if _strip_comment(line).strip().lower().startswith(target):
            j = i
            while j < len(lines) and ';' not in _strip_comment(lines[j]):
                j += 1
            out = list(lines)
            out[i:j + 1] = new_body.splitlines(keepends=True)
            return out
    raise ValueError(f"Khong tim thay schedule '{name}' trong IDF.")


def apply_vn_schedules(lines):
    for name, body in VN_SCHEDULES.items():
        lines = replace_schedule(lines, name, body)
    return lines


def extract_ddy_blocks(ddy_path):
    with open(ddy_path, 'r', errors='replace') as f:
        lines = f.readlines()

    loc_spans = find_blocks(lines, 'Site:Location')
    if not loc_spans:
        raise ValueError(f"Khong co Site:Location trong {ddy_path}")
    start, end = loc_spans[0]
    site_location = ''.join(lines[start:end + 1])

    design_days = []
    for start, end in find_blocks(lines, 'SizingPeriod:DesignDay'):
        block = ''.join(lines[start:end + 1])
        if any(key in block for key in DESIGN_DAY_KEYS):
            design_days.append(block)
    if len(design_days) != 2:
        raise ValueError(
            f"Can dung 2 design day {DESIGN_DAY_KEYS}, tim thay {len(design_days)} "
            f"trong {os.path.basename(ddy_path)}")
    return site_location, ''.join(design_days)


def epw_monthly_stats(epw_path):
    sums = [0.0] * 12
    counts = [0] * 12
    with open(epw_path, 'r', errors='replace') as f:
        for line in f:
            parts = line.split(',')
            if len(parts) < 14:
                continue
            try:
                month = int(parts[1])
                tdb = float(parts[6])
            except ValueError:
                continue
            if not 1 <= month <= 12 or tdb <= -99:
                continue
            sums[month - 1] += tdb
            counts[month - 1] += 1

    if min(counts) == 0:
        raise ValueError(f"EPW thieu du lieu thang: {epw_path}")
    monthly = [s / c for s, c in zip(sums, counts)]
    annual = sum(sums) / sum(counts)
    return monthly, annual, max(monthly) - min(monthly)


def build_idf(city, epw_path, ddy_path, out_path, building=DEFAULT_BUILDING):
    spec = BUILDINGS[building]
    with open(_proto(spec['idf']), 'r', errors='replace') as f:
        lines = f.readlines()

    site_location, design_days = extract_ddy_blocks(ddy_path)
    monthly, annual, max_diff = epw_monthly_stats(epw_path)

    lines = replace_blocks(lines, 'Site:Location', site_location)
    lines = replace_blocks(lines, 'SizingPeriod:DesignDay', design_days)
    lines = replace_blocks(lines, 'RunPeriod', RUN_PERIOD_FULL_YEAR)

    ground = '  Site:GroundTemperature:FCfactorMethod,' + \
             ','.join(f'{t:.1f}' for t in monthly) + ';\n'
    lines = replace_blocks(lines, 'Site:GroundTemperature:FCfactorMethod', ground)

    mains = (f"  Site:WaterMainsTemperature,\n"
             f"    Correlation,             !- Calculation Method\n"
             f"    ,                        !- Temperature Schedule Name\n"
             f"    {annual:.2f},                   !- Annual Average Outdoor Air Temperature {{C}}\n"
             f"    {max_diff:.1f};                   !- Maximum Difference In Monthly Average Outdoor Air Temperatures {{deltaC}}\n")
    lines = replace_blocks(lines, 'Site:WaterMainsTemperature', mains)
    for cls in REMOVE_CLASSES:
        lines = remove_blocks(lines, cls)
    if spec['vn_schedules']:
        lines = apply_vn_schedules(lines)
    if spec.get('autosize'):
        lines, log = autosize_fields(lines, spec['autosize'])
        for entry in log:
            print(f"  [SIZE] {entry}")
        if not log:
            raise ValueError("Khong co truong nao duoc dat ve Autosize — kiem tra lai AUTOSIZE/IDF.")
    if spec.get('cooling_sizing_factor'):
        lines, entry = set_cooling_sizing_factor(lines, spec['cooling_sizing_factor'])
        print(f"  [SIZE] {entry}")

    text = ''.join(lines) + OUTPUT_VARS
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w') as f:
        f.write(text)

    rvi = 'eplusout.eso\neplusout.csv\n' + '\n'.join(RVI_VARIABLES) + '\n0\n'
    with open(os.path.splitext(out_path)[0] + '.rvi', 'w') as f:
        f.write(rvi)

    print(f"  [IDF] {os.path.basename(out_path)}  "
         f"T_nam={annual:.1f}C, dat={monthly[0]:.1f}..{max(monthly):.1f}C")
    return out_path


def run_energyplus(city, idf_path, epw_path, building=DEFAULT_BUILDING):
    out_dir = os.path.join(RUN_OUT_DIR, building, city)
    os.makedirs(out_dir, exist_ok=True)
    for name in os.listdir(out_dir):
        path = os.path.join(out_dir, name)
        if os.path.isfile(path):
            try:
                os.remove(path)
            except OSError:
                pass

    cmd = [EPLUS_EXE, '-w', epw_path, '-d', out_dir, idf_path]
    print(f"  [RUN] {city} ...", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True)

    err_path = os.path.join(out_dir, 'eplusout.err')
    full = ''
    if os.path.exists(err_path):
        with open(err_path, 'r', errors='replace') as f:
            full = f.read()
    tail = full[-2000:]
    if 'EnergyPlus Completed Successfully' not in tail:
        print(proc.stdout[-2000:])
        raise RuntimeError(
            f"E+ that bai cho {city} (exit={proc.returncode}). "
            f"Xem {err_path}\n--- cuoi file .err ---\n{tail[-1200:]}")

    n_severe = full.count('** Severe  **')
    n_warn = full.count('** Warning **')
    print(f"  [RUN] {city} xong (severe={n_severe}, warning={n_warn})")
    check_unmet_hours(out_dir, city)
    eso_to_csv(out_dir)
    return out_dir


def eso_to_csv(out_dir):
    tmp = tempfile.mkdtemp(prefix='eplus_rv_')
    try:
        shutil.copy(os.path.join(out_dir, 'eplusout.eso'),
                    os.path.join(tmp, 'eplusout.eso'))
        with open(os.path.join(tmp, 'extract.rvi'), 'w') as f:
            f.write('eplusout.eso\neplusout.csv\n'
                    + '\n'.join(RVI_VARIABLES) + '\n0\n')

        proc = subprocess.run([READVARS_EXE, 'extract.rvi', 'unlimited'],
                              cwd=tmp, capture_output=True, text=True)
        src = os.path.join(tmp, 'eplusout.csv')
        if not os.path.exists(src):
            raise RuntimeError(f"ReadVarsESO that bai: {proc.stdout[-1000:]}")
        shutil.copy(src, os.path.join(out_dir, 'eplusout.csv'))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


UNMET_LIMIT_H = 300.0


def check_unmet_hours(run_dir, city, limit=UNMET_LIMIT_H):
    """Bay E+ so 7: thiet bi thieu cong suat thi E+ van chay, severe = 0, nhung."""
    tbl = os.path.join(run_dir, 'eplustbl.csv')
    if not os.path.exists(tbl):
        print(f"  [!] {city}: khong co eplustbl.csv -> khong kiem tra duoc gio thieu lanh")
        return None
    with open(tbl, 'r', errors='replace') as f:
        for line in f:
            if 'Time Setpoint Not Met During Occupied Cooling' in line:
                try:
                    hours = float(line.rstrip('\n').split(',')[-1])
                except ValueError:
                    return None
                flag = 'OK' if hours < limit else 'VUOT NGUONG'
                print(f"  [UNMET] {city}: thieu lanh {hours:.1f} h/nam (nguong {limit:.0f} h) -> {flag}")
                if hours >= limit:
                    print(f"          -> tai trich ra bi chan tran, KHONG dung duoc. Mo them Autosize.")
                return hours
    return None


def read_run_start(run_dir):
    """Ngay bat dau (date) cua RunPeriod ma E+ THUC SU dung, doc tu eplusout.eio."""
    eio = os.path.join(run_dir, 'eplusout.eio')
    if not os.path.exists(eio):
        raise FileNotFoundError(f"Khong thay {eio} -> khong biet thu cua ngay dau, khong xuat CSV.")
    with open(eio, 'r', errors='replace') as f:
        for line in f:
            m = re.match(r'Environment,([^,]*),WeatherFileRunPeriod,(\d{2})/(\d{2})/(\d{4}),[^,]*,(\w+),', line)
            if m:
                start = datetime.date(int(m.group(4)), int(m.group(2)), int(m.group(3)))
                wd_name = m.group(5).capitalize()
                if WEEKDAY_NAMES[start.weekday()] != wd_name:
                    raise ValueError(f"eio: {start} la {WEEKDAY_NAMES[start.weekday()]} nhung E+ ghi {wd_name}")
                return start, wd_name
    raise ValueError(f"Khong thay dong 'Environment,...,WeatherFileRunPeriod' trong {eio}")


def postprocess(city, run_dir, building=DEFAULT_BUILDING):
    src = os.path.join(run_dir, 'eplusout.csv')
    if not os.path.exists(src):
        raise FileNotFoundError(f"Khong thay {src} (E+ chay thieu co -r?)")
    start, wd_name = read_run_start(run_dir)

    with open(src, 'r', errors='replace') as f:
        header = f.readline().rstrip('\n').split(',')
        cols = [i for i, h in enumerate(header) if COOLING_COL_KEY in h.lower()]
        if not cols:
            raise ValueError(f"Khong tim thay cot lam mat trong {src}")

        stamps, totals = [], []
        for line in f:
            parts = line.rstrip('\n').split(',')
            if len(parts) <= max(cols):
                continue
            try:
                total = sum(float(parts[i]) for i in cols)
            except ValueError:
                continue
            stamps.append(parts[0].strip())
            totals.append(total)

    n = len(totals)
    if n < 8760:
        raise ValueError(f"{city}: chi co {n} gio, can >= 8760. "
                         f"Kiem tra lai RunPeriod trong IDF.")
    stamps, totals = stamps[:8760], totals[:8760]

    os.makedirs(EPLUS_DIR, exist_ok=True)
    dst = os.path.join(EPLUS_DIR, f'{city}.csv')
    with open(dst, 'w') as f:
        f.write(f'Date/Time,Building Total Cooling Coil Rate [W](Hourly),'
                f'Weekday (0=Mon; start {start} {wd_name}; building={building}; coils={len(cols)})\n')
        for i, (stamp, val) in enumerate(zip(stamps, totals)):
            wd = (start + datetime.timedelta(days=i // 24)).weekday()
            f.write(f'{stamp},{val:.2f},{wd}\n')

    peak = max(totals) / 1000.0
    mean = sum(totals) / len(totals) / 1000.0
    annual_kwh = sum(totals) / 1000.0
    print(f"  [CSV] {city}.csv  [{building}] {len(cols)} coil, {n} gio -> 8760  "
          f"dinh={peak:.1f} kW, tb={mean:.2f} kW, nam={annual_kwh:.0f} kWh | ngay 0 = {wd_name} {start}")
    return dst


def find_weather(city):
    key = CITIES[city].lower()
    epw = ddy = None
    for root, _dirs, files in os.walk(DATA_DIR):
        for name in files:
            low = name.lower()
            if key not in low:
                continue
            if low.endswith('.epw'):
                epw = os.path.join(root, name)
            elif low.endswith('.ddy'):
                ddy = os.path.join(root, name)
    if epw is None or ddy is None:
        raise FileNotFoundError(
            f"Thieu file thoi tiet cho '{city}' (can ca .epw va .ddy, "
            f"tu khoa '{CITIES[city]}') trong {DATA_DIR}")
    return epw, ddy


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--city', choices=list(CITIES), default=None,
                    help='Chi lam mot thanh pho (mac dinh: ca 3)')
    ap.add_argument('--skip-run', action='store_true',
                    help='Chi va IDF, khong goi EnergyPlus')
    ap.add_argument('--postprocess-only', action='store_true',
                    help='Chi tai tao data/eplus/<city>.csv tu _run/<building>/<city> da co')
    ap.add_argument('--building', choices=list(BUILDINGS), default=DEFAULT_BUILDING,
                    help=f'Mau cong trinh (mac dinh: {DEFAULT_BUILDING})')
    args = ap.parse_args()

    cities = [args.city] if args.city else list(CITIES)
    bld = args.building
    print(f"Cong trinh: {bld} — {BUILDINGS[bld]['desc']}")
    if args.postprocess_only:
        for city in cities:
            print(f"\n=== {city} (postprocess) ===")
            postprocess(city, os.path.join(RUN_OUT_DIR, bld, city), building=bld)
        return

    if not os.path.exists(EPLUS_EXE):
        sys.exit(f"Khong thay EnergyPlus tai {EPLUS_EXE}")
    if not os.path.exists(_proto(BUILDINGS[bld]['idf'])):
        sys.exit(f"Khong thay IDF prototype tai {_proto(BUILDINGS[bld]['idf'])}")

    for city in cities:
        print(f"\n=== {city} ===")
        epw, ddy = find_weather(city)
        print(f"  [EPW] {os.path.basename(epw)}")
        idf = build_idf(city, epw, ddy,
                        os.path.join(IDF_OUT_DIR, bld, f'{city}.idf'), building=bld)
        if args.skip_run:
            continue
        run_dir = run_energyplus(city, idf, epw, building=bld)
        postprocess(city, run_dir, building=bld)

    print("\nXong. Kiem tra: python -c \"from src.environment.cooling_load_eplus "
          "import load_cooling_profile as L; print(L('hanoi')[1])\"")


if __name__ == '__main__':
    main()
