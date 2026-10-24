"""Xem README."""
import argparse
import csv
import os
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.build_eplus_dataset import (EPLUS_EXE, READVARS_EXE, IDF_OUT_DIR, RUN_OUT_DIR, find_weather,
                                     find_object_blocks, replace_blocks, replace_schedule)
from src.validation.extract_zone_model import read_table, col, RHO_CP_AIR

WARMUP_END = '7/07'
PERIOD_START, PERIOD_END = (7, 1), (7, 21)
FREE_START_DAY = 8

RUN_PERIOD = """  RunPeriod,
    FreeFloat,               !- Name
    7,                       !- Begin Month
    1,                       !- Begin Day of Month
    ,                        !- Begin Year
    7,                       !- End Month
    21,                      !- End Day of Month
    ,                        !- End Year
    Monday,                  !- Day of Week for Start Day
    No, No, No, Yes, Yes;
"""

PROCESS_ZONES = ('LAUNDRY_FLR_1', 'KITCHEN_FLR_6')
GAIN_CLASSES = ('Lights', 'ElectricEquipment', 'GasEquipment', 'People', 'OtherEquipment')
GAIN_FIELD_KEYS = ('Level', 'Watts per', 'Number of People', 'People per', 'Area per Person', 'Power per')


def zero_process_gains(lines):
    out, n = list(lines), 0
    for cls in GAIN_CLASSES:
        for start, end in reversed(find_object_blocks(out, cls)):
            zone = out[start + 2].split('!-')[0].strip().rstrip(',;').upper()
            if zone not in PROCESS_ZONES:
                continue
            for i in range(start + 3, end + 1):
                m = re.match(r'(\s*)([^,;!]*?)\s*([,;])(\s*!-\s*)(.*)', out[i])
                if m and any(k.lower() in m.group(5).lower() for k in GAIN_FIELD_KEYS):
                    try:
                        float(m.group(2))
                    except ValueError:
                        continue
                    out[i] = f"{m.group(1)}0{m.group(3)}{m.group(4)}{m.group(5)}\n"
            n += 1
    return out, n

OUTPUTS = [
    'Zone Mean Air Temperature',
    'Zone Total Internal Total Heating Rate',
    'Enclosure Windows Total Transmitted Solar Radiation Rate',
    'Site Outdoor Air Drybulb Temperature',
    'Zone Air System Sensible Cooling Rate',
    'Zone Air System Sensible Heating Rate',
]


def two_stage(name, type_limits, before, after):
    return (f"    {name},  !- Name\n    {type_limits},  !- Schedule Type Limits Name\n"
            f"    Through: {WARMUP_END},\n    For: AllDays,\n    Until: 24:00,{before},\n"
            f"    Through: 12/31,\n    For: AllDays,\n    Until: 24:00,{after};\n")


def build(city):
    src = os.path.join(IDF_OUT_DIR, 'hotel_large', f'{city}.idf')
    lines = open(src, errors='replace').readlines()
    lines = replace_blocks(lines, 'RunPeriod', RUN_PERIOD)
    lines = replace_schedule(lines, 'Dual Zone Control Type Sched', two_stage('Dual Zone Control Type Sched', 'Control Type', 4, 0))
    lines = replace_schedule(lines, 'HVACOperationSchd', two_stage('HVACOperationSchd', 'On/Off', 1.0, 0.0))
    lines = replace_schedule(lines, 'Occ_Guestroom_Vent_Ctrl_20min', two_stage('Occ_Guestroom_Vent_Ctrl_20min', 'Fraction', 1, 0))
    lines = replace_schedule(lines, 'VAC_GUESTROOM_VENTILATION_SCHEDULE', two_stage('VAC_GUESTROOM_VENTILATION_SCHEDULE', 'Fraction', 1, 0))
    lines = replace_schedule(lines, 'Hours_of_operation', two_stage('Hours_of_operation', 'On/Off', 1.0, 0.0))
    lines, n_zeroed = zero_process_gains(lines)
    print(f"  [FF] noi sinh vung quy trinh dat = 0: {n_zeroed} doi tuong")
    text = ''.join(l for l in lines if not l.strip().lower().startswith('output:variable,'))
    text += '\nOutput:VariableDictionary,IDF;\n' + ''.join(f'Output:Variable,*,{v},Hourly;\n' for v in OUTPUTS)
    out = os.path.join(IDF_OUT_DIR, 'hotel_large', f'{city}_freefloat.idf')
    open(out, 'w').write(text)
    return out


def run(city, idf):
    epw, _ = find_weather(city)
    out_dir = os.path.join(RUN_OUT_DIR, 'hotel_large', f'{city}_freefloat')
    os.makedirs(out_dir, exist_ok=True)
    proc = subprocess.run([EPLUS_EXE, '-w', epw, '-d', out_dir, idf], capture_output=True, text=True)
    err = open(os.path.join(out_dir, 'eplusout.err'), errors='replace').read()
    if 'EnergyPlus Completed Successfully' not in err[-2000:]:
        raise RuntimeError(f"E+ that bai:\n{err[-1500:]}")
    print(f"  [RUN] free-float {city}: severe={err.count('** Severe  **')}, warning={err.count('** Warning **')}")
    tmp = tempfile.mkdtemp(prefix='ff_rv_')
    try:
        shutil.copy(os.path.join(out_dir, 'eplusout.eso'), os.path.join(tmp, 'eplusout.eso'))
        open(os.path.join(tmp, 'x.rvi'), 'w').write('eplusout.eso\neplusout.csv\n' + '\n'.join(OUTPUTS) + '\n0\n')
        subprocess.run([READVARS_EXE, 'x.rvi', 'unlimited'], cwd=tmp, capture_output=True, text=True)
        shutil.copy(os.path.join(tmp, 'eplusout.csv'), os.path.join(out_dir, 'eplusout.csv'))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return out_dir


def load_zones(city):
    tbl = os.path.join(RUN_OUT_DIR, 'hotel_large', city, 'eplustbl.csv')
    h, rows = read_table(tbl, 'Zone Summary', 'Multipliers')
    ia, im, ic = col(h, 'Area [m2]'), col(h, 'Multipliers'), col(h, 'Conditioned')
    z = {}
    for r in rows:
        n = r[1].strip().upper()
        try:
            if n and r[ic].strip().upper().startswith('Y'):
                z[n] = (float(r[ia]), float(r[im]))
        except ValueError:
            pass
    return z


def identify(city, out_dir):
    zones = load_zones(city)
    with open(os.path.join(out_dir, 'eplusout.csv'), errors='replace') as f:
        rd = csv.reader(f)
        header = next(rd)
        data = np.array([[float(x) if x.strip() else np.nan for x in row[1:]] for row in rd if len(row) == len(header)])
        stamps = None
    hdr = [h.strip() for h in header[1:]]

    def cols(var):
        out = {}
        for i, h in enumerate(hdr):
            if var.lower() in h.lower():
                zname = h.split(':')[0].strip().upper()
                out[zname] = i
        return out

    T = cols('Zone Mean Air Temperature')
    Qi = cols('Zone Total Internal Total Heating Rate')
    Qs = cols('Enclosure Windows Total Transmitted Solar Radiation Rate')
    Qc = cols('Zone Air System Sensible Cooling Rate')
    Qh = cols('Zone Air System Sensible Heating Rate')
    Tout = next(i for i, h in enumerate(hdr) if 'Outdoor Air Drybulb' in h)

    n = data.shape[0]
    hours = np.arange(n)
    free = hours >= (FREE_START_DAY - 1) * 24
    names = [z for z in T if z in zones and z not in PROCESS_ZONES]
    w = np.array([zones[z][0] * zones[z][1] for z in names])
    A = w.sum()
    Tz = np.stack([data[:, T[z]] for z in names], 1)
    T_agg = (Tz * w).sum(1) / A
    mult = np.array([zones[z][1] for z in names])
    def series(cmap, z):
        return data[:, cmap[z]] if z in cmap else np.zeros(n)
    Q_int = np.stack([series(Qi, z) for z in names], 1) @ mult
    Q_sol = np.stack([series(Qs, z) for z in names], 1) @ mult
    hvac = (np.stack([series(Qc, z) for z in names], 1) @ mult
            + np.stack([series(Qh, z) for z in names], 1) @ mult)
    T_o = data[:, Tout]

    print(f"\n== free-float {city}: {n} gio, {len(names)} vung, A x mult = {A:,.0f} m2 ==")
    print(f"  HVAC trong ky free-float: max {hvac[free].max()/1000:.2f} kW (phai ~0) | "
          f"trong ky khoi dong: max {hvac[~free].max()/1000:.0f} kW")
    print(f"  T vung gop ky free-float: {T_agg[free].min():.1f} .. {T_agg[free].max():.1f} C | "
          f"T ngoai: {T_o[free].min():.1f} .. {T_o[free].max():.1f} C")
    print(f"  Q_int tb {Q_int[free].mean()/1000:.0f} kW | Q_sol tb {Q_sol[free].mean()/1000:.0f} kW")

    from scipy.optimize import least_squares
    idx = np.where(free)[0]
    T0, dt = T_agg[idx[0]], 3600.0
    Qi_, Qs_, To_, Tm_ = Q_int[idx], Q_sol[idx], T_o[idx], T_agg[idx]

    def simulate(C, UA, f_sol):
        T = np.empty(len(idx)); T[0] = T0
        for k in range(len(idx) - 1):
            T[k + 1] = T[k] + dt / C * (Qi_[k] + f_sol * Qs_[k] - UA * (T[k] - To_[k]))
        return T

    def resid(p):
        return simulate(np.exp(p[0]) * 1e6, np.exp(p[1]) * 1e3, p[2]) - Tm_

    sol = least_squares(resid, [np.log(500.0), np.log(10.0), 0.5],
                        bounds=([np.log(10.0), np.log(0.5), 0.0], [np.log(1e5), np.log(200.0), 1.5]))
    C, UA, f_sol = np.exp(sol.x[0]) * 1e6, np.exp(sol.x[1]) * 1e3, sol.x[2]
    tau = C / UA
    T_sim = simulate(C, UA, f_sol)
    rmse = float(np.sqrt(np.mean((T_sim - Tm_) ** 2)))
    r2 = 1 - np.sum((T_sim - Tm_) ** 2) / np.sum((Tm_ - Tm_.mean()) ** 2)
    print(f"\n  KHOP (mo phong quy dao): C_eff = {C/1e6:.0f} MJ/K ({C/A/1e3:.0f} kJ/(m2 K)) | "
          f"UA_fit = {UA/1000:.2f} kW/K ({UA/A:.3f} W/(m2 K)) | tau = {tau/3600:.1f} h | f_sol = {f_sol:.2f} | "
          f"RMSE {rmse:.2f} K | R2 {r2:.3f}")
    UA_env = 10.9e3
    sol2 = least_squares(lambda p: simulate(np.exp(p[0]) * 1e6, UA_env, p[1]) - Tm_,
                         [np.log(500.0), 0.5], bounds=([np.log(10.0), 0.0], [np.log(1e5), 1.5]))
    C2, f2 = np.exp(sol2.x[0]) * 1e6, sol2.x[1]
    T2 = simulate(C2, UA_env, f2)
    print(f"  KHOP co dinh UA = 10,9 kW/K (tu vo): C_eff = {C2/1e6:.0f} MJ/K ({C2/A/1e3:.0f} kJ/(m2 K)) | "
          f"tau = {C2/UA_env/3600:.1f} h | f_sol = {f2:.2f} | RMSE {np.sqrt(np.mean((T2-Tm_)**2)):.2f} K")
    def hp(x):
        k = np.ones(24) / 24.0
        trend = np.convolve(x, k, mode='same')
        return (x - trend)[12:-12]
    Tm_d, To_d, Qi_d, Qs_d = hp(Tm_), hp(To_), hp(Qi_), hp(Qs_)

    def sim_d(C, f):
        T = np.zeros(len(Tm_d)); T[0] = Tm_d[0]
        for k in range(len(T) - 1):
            T[k + 1] = T[k] + dt / C * (Qi_d[k] + f * Qs_d[k] - UA_env * (T[k] - To_d[k]))
        return T
    sol3 = least_squares(lambda p: sim_d(np.exp(p[0]) * 1e6, p[1]) - Tm_d,
                         [np.log(300.0), 0.3], bounds=([np.log(5.0), 0.0], [np.log(1e5), 1.5]))
    C3, f3 = np.exp(sol3.x[0]) * 1e6, sol3.x[1]
    T3 = sim_d(C3, f3)
    print(f"  KHOP CHU KY NGAY (loc 24 h, UA = 10,9): C_m = {C3/1e6:.0f} MJ/K ({C3/A/1e3:.0f} kJ/(m2 K)) | "
          f"tau = {C3/UA_env/3600:.1f} h | f_sol = {f3:.2f} | RMSE {np.sqrt(np.mean((T3-Tm_d)**2)):.2f} K "
          f"| bien do T ngay: {Tm_d.std()*2**0.5:.2f} K")
    print(f"  ISO 13790 C_m/A_f: nhe 80 | trung binh 165 | nang 260 | rat nang 370 kJ/(m2 K)")
    C_day = C3
    b = a = None
    return dict(C=C, UA=UA, tau=tau, f_sol=f_sol, r2=r2, A=A, T_agg=T_agg, T_out=T_o, free=free,
                Q_int=Q_int, Q_sol=Q_sol)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--city', default='hanoi')
    ap.add_argument('--skip-run', action='store_true')
    args = ap.parse_args()
    idf = build(args.city)
    print(f"  [IDF] {os.path.basename(idf)}")
    out_dir = os.path.join(RUN_OUT_DIR, 'hotel_large', f'{args.city}_freefloat')
    if not args.skip_run:
        out_dir = run(args.city, idf)
    identify(args.city, out_dir)


if __name__ == '__main__':
    main()
