"""Tu ket qua E+ HotelLarge."""
import argparse
import csv
import os
import re

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RUN_DIR = os.path.join(PROJECT_ROOT, 'data', 'eplus', '_run', 'hotel_large')
IDF_DIR = os.path.join(PROJECT_ROOT, 'data', 'eplus', '_idf', 'hotel_large')
RHO_CP_AIR = 1.2 * 1006.0


def read_table(path, start_marker, header_key):
    """Doc bang CSV cua E+ bat dau sau dong start_marker; tra ve (header, rows)."""
    rows, header, on = [], None, False
    with open(path, 'r', errors='replace') as f:
        for line in f:
            s = line.rstrip('\n')
            if not on:
                if s.startswith(start_marker):
                    on = True
                continue
            parts = next(csv.reader([s]))
            if header is None:
                if header_key in s:
                    header = parts
                continue
            if len(parts) < 3 or (parts[0] == '' and parts[1] == ''):
                if rows:
                    break
                continue
            rows.append(parts)
    return header, rows


def col(header, key):
    for i, h in enumerate(header):
        if key.lower() in h.lower():
            return i
    raise KeyError(f"{key} not in {header}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--city', default='hanoi')
    args = ap.parse_args()
    tbl = os.path.join(RUN_DIR, args.city, 'eplustbl.csv')
    idf = os.path.join(IDF_DIR, f'{args.city}.idf')

    h, rows = read_table(tbl, 'Zone Summary', 'Multipliers')
    ia, iv, im, ic = col(h, 'Area [m2]'), col(h, 'Volume'), col(h, 'Multipliers'), col(h, 'Conditioned')
    zones = {}
    for r in rows:
        name = r[1].strip()
        if not name or name.lower().startswith(('total', 'conditioned', 'unconditioned')):
            continue
        try:
            zones[name] = dict(area=float(r[ia]), vol=float(r[iv]), mult=float(r[im]),
                               cond=r[ic].strip().upper().startswith('Y'))
        except ValueError:
            continue
    cond = {k: v for k, v in zones.items() if v['cond']}
    A_floor = sum(z['area'] * z['mult'] for z in cond.values())
    V_zone = sum(z['vol'] * z['mult'] for z in cond.values())
    print(f"== Zone Summary ({args.city}) ==")
    print(f"  zone: {len(zones)} (dieu hoa: {len(cond)}) | dien tich dieu hoa x multiplier: {A_floor:,.0f} m2 "
          f"| the tich: {V_zone:,.0f} m3")
    print("  multiplier > 1: " + ", ".join(f"{k}×{int(z['mult'])}" for k, z in zones.items() if z['mult'] > 1))

    h, rows = read_table(tbl, 'Opaque Exterior', 'U-Factor')
    iu, iA, ig, icons = col(h, 'U-Factor with Film'), col(h, 'Gross Area'), col(h, 'Net Area'), col(h, 'Construction')
    izone = None
    for i, x in enumerate(h):
        if 'zone' in x.lower():
            izone = i
    UA = {'wall': 0.0, 'roof': 0.0, 'floor_ground': 0.0, 'other': 0.0, 'interior_skip': 0.0}
    area = {k: 0.0 for k in UA}
    ext_area_zone = {}
    for r in rows:
        try:
            u, a = float(r[iu]), float(r[ig])
        except ValueError:
            continue
        cons = r[icons].upper()
        zname = r[izone].strip() if izone is not None else ''
        if 'INT_WALL' in cons or 'INT_FLOOR' in cons or 'CEILING' in cons or 'INTERIOR' in cons:
            k = 'interior_skip'
        elif 'ROOF' in cons:
            k = 'roof'
        elif 'CFACTOR' in cons or 'FFACTOR' in cons or 'SLAB' in cons or 'GROUND' in cons:
            k = 'floor_ground'
        elif 'EXT_WALL' in cons or 'EXTERIOR' in cons:
            k = 'wall'
        else:
            k = 'other'
        UA[k] += u * a
        area[k] += a
        if k in ('wall', 'roof'):
            ext_area_zone[zname.upper()] = ext_area_zone.get(zname.upper(), 0.0) + a

    h, rows = read_table(tbl, 'Exterior Fenestration', 'Glass U-Factor')
    iu, iA = col(h, 'Glass U-Factor'), col(h, 'Area of Multiplied Openings')
    UA_win, A_win = 0.0, 0.0
    for r in rows:
        try:
            u, a = float(r[iu]), float(r[iA])
        except ValueError:
            continue
        if r[1].strip().lower().startswith('total') or r[1].strip() == '':
            continue
        UA_win += u * a
        A_win += a
    print("\n== Envelope (E+ da nhan multiplier) ==")
    for k in ('wall', 'roof', 'floor_ground', 'other', 'interior_skip'):
        print(f"  {k:13s} A = {area[k]:8.0f} m2 | UA = {UA[k]/1000:7.2f} kW/K")
    print(f"  {'window':13s} A = {A_win:8.0f} m2 | UA = {UA_win/1000:7.2f} kW/K")
    UA_env = UA['wall'] + UA['roof'] + UA_win
    print(f"  UA_env (tuong + mai + kinh, KHONG gom san/dat) = {UA_env/1000:.2f} kW/K "
          f"-> {UA_env/A_floor:.3f} W/(m2 san K)")
    print(f"  san/dat rieng: UA = {UA['floor_ground']/1000:.2f} kW/K (dieu kien bien la nhiet do dat, khong phai ngoai troi)")

    text = open(idf, errors='replace').read()
    infil = re.findall(r'ZoneInfiltration:DesignFlowRate,\s*\n(.*?);', text, flags=re.S)
    m3s_infil = 0.0
    for blk in infil:
        f = [x.split('!')[0].strip().rstrip(',;') for x in blk.split('\n')]
        zname = f[1].upper()
        z = next((v for k, v in zones.items() if k.upper() == zname), None)
        mult = z['mult'] if z else 1.0
        method = f[3].lower()
        try:
            if 'flow/zone' in method:
                q = float(f[4]) * mult
            elif 'flow/area' in method:
                q = float(f[5]) * (z['area'] if z else 0.0) * mult
            elif 'exterior' in method:
                q = float(f[6]) * ext_area_zone.get(zname, 0.0)
            elif 'airchanges' in method:
                q = float(f[7]) * (z['vol'] if z else 0.0) / 3600.0 * mult
            else:
                q = 0.0
        except (ValueError, IndexError):
            q = 0.0
        m3s_infil += q
    oa = re.findall(r'DesignSpecification:OutdoorAir,\s*\n(.*?);', text, flags=re.S)
    print(f"\n== Khong khi ==")
    print(f"  ZoneInfiltration objects: {len(infil)} -> xam nhap thiet ke {m3s_infil:.2f} m3/s "
          f"-> UA_infil = {m3s_infil*RHO_CP_AIR/1000:.2f} kW/K (lich INFIL_QUARTER_ON: x0,25 khi HVAC chay "
          f"-> {0.25*m3s_infil*RHO_CP_AIR/1000:.2f} kW/K; khach san 24/7 nen gan nhu luon x0,25)")
    print(f"  DesignSpecification:OutdoorAir: {len(oa)} — thong gio co khi qua DOAS/AHU co thu hoi nhiet; "
          f"UA_vent phai lay tu luu luong OA thuc te x (1 - hieu suat HR), xem buoc 1b")

    print("\n== Tong ket cho mo hinh vung tuong duong ==")
    print(f"  A_floor = {A_floor:,.0f} m2 | UA_env = {UA_env/1000:.2f} kW/K | UA_infil(thiet ke) ~ {m3s_infil*RHO_CP_AIR/1000:.2f} kW/K")
    ua_pa = (UA_env + 0.25 * m3s_infil * RHO_CP_AIR) / A_floor
    print(f"  ua_per_area (vo + xam nhap x0,25, CHUA gom thong gio OA) = {ua_pa:.3f} W/(m2 K)   [reward.py hien: 0,9]")
    print("  C_z,eff = tau * UA_eff — CHUA CO tau: can chay free-float (2.4-ter buoc 1b).")


if __name__ == '__main__':
    main()
