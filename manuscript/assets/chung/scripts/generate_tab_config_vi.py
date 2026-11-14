"""Bảng A.1 (trước: B3) — cấu hình thiết bị, mô hình nhiệt và môi trường dùng cho Exp2 (tab:config)."""
import hashlib
import json
import sys
from pathlib import Path

LANG = 'en' if '--lang' in sys.argv and sys.argv[sys.argv.index('--lang') + 1] == 'en' else 'vi'
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from src.evaluate import BASE_CONFIG, NO_TES_OVERRIDES, EVAL_DAYS, EVAL_SOC_INIT, make_env
from src.digital_twin.pcm_model import PCMModel

PART = Path(__file__).resolve().parents[1]
OUT = PART / 'tables' / f'tab_config_{LANG}.tex'
PROV = PART / 'provenance' / 'tab_config_vi_provenance.json'


def T(vi, en):
    return en if LANG == 'en' else vi


def vn(x, nd=0):
    s = f'{x:,.{nd}f}'.replace(',', '\\,')
    if LANG == 'vi':
        s = s.replace('.', '{,}')
    return s.replace('-', '−')


def main():
    c = BASE_CONFIG
    m = PCMModel(material=c['material'])
    env = make_env(safety=True)
    vol = c['n_modules'] * c['module_volume']
    rows = [
        (T('Trạm lạnh', 'Cooling plant'), None, None),
        (T('Chiller nền hệ có TES', 'Base chiller, system with TES'), f"{vn(c['P_chiller_max'])}~kW$_{{\\mathrm{{th}}}}$", '$\\mathrm{COP}_{\\mathrm{dir}}$ = ' + vn(c['COP_direct'], 2)),
        (T('Chiller hệ quy chiếu không TES', 'Chiller, reference system without TES'), f"{vn(NO_TES_OVERRIDES['P_chiller_max'])}~kW$_{{\\mathrm{{th}}}}$", T('cùng mức dịch vụ', 'same service level')),
        (T('Nhánh làm đá (sau derating)', 'Ice-making branch (after derating)'), f"{vn(c['P_charge_max'])}~kW$_{{\\mathrm{{th}}}}$",
         '$\\mathrm{COP}_{\\mathrm{chg}}$ = ' + vn(c['COP_charge'], 2) + f"; derating {vn(c['chiller_ice_capacity_factor'], 2)}"),
        (T('Công suất xả cực đại', 'Maximum discharge power'), f"{vn(c['P_discharge_max'])}~kW$_{{\\mathrm{{th}}}}$", T('trần thiết bị', 'equipment limit')),
        (T('Bể lưu trữ năng lượng nhiệt bằng nước đá', 'Ice thermal energy storage'), None, None),
        (T('Số mô-đun × thể tích', 'Modules × volume'), f"{c['n_modules']} × {vn(c['module_volume'], 2)}~m$^3$", f"{T('tổng', 'total')} {vn(vol, 2)}~m$^3$"),
        (T('Dải SoC vận hành', 'Operating SoC range'), f"[{vn(env.soc_min, 2)}{T(';', ',')} {vn(env.soc_max, 2)}]", f"{T('SoC đầu đánh giá', 'initial SoC in evaluation')} {vn(EVAL_SOC_INIT, 2)}"),
        (T('Nhiệt độ nước hồi / môi chất nạp', 'Return water / charging coolant temperature'), f"{vn(env.T_return, 0)} / {vn(env.T_chiller, 0)}~°C", ''),
        ('$h_{\\mathrm{eff}}$', f"{vn(c['h_eff'])}~W/(m$^3$K)",
         f"{T('theo thể tích vùng HX', 'per HX-zone volume')}; $UA_{{\\mathrm{{hx}}}}$ = {vn(env.UA_hx() / 1000, 2)}~kW/K"),
        (T('Cách nhiệt vỏ bể', 'Tank insulation'), f"$U$ = {vn(env.U_tank, 2)}~W/(m$^2$K); {vn(env.tank_area_outer, 1)}~m$^2$",
         f"{T('nhiệt độ môi trường', 'ambient temperature')} {vn(env.pcm.T_amb, 0)}~°C"),
        (T('Mô hình nhiệt', 'Thermal model'), None, None),
        (T('Ô đơn vị 1D', '1D unit cell'), f"{vn(c['cell_thickness'] * 1000)}~mm, {c['pcm_nodes']} {T('nút', 'nodes')}", f"{T('vùng HX', 'HX zone')} {env.n_hx} {T('nút', 'nodes')}"),
        ('$\\rho_s$ / $\\rho_l$', f"{vn(m.rho_s)} / {vn(m.rho_l)}~kg/m$^3$", T('đá / nước', 'ice / water')),
        ('$c_s$ / $c_l$', f"{vn(m.cp_s)} / {vn(m.cp_l)}~J/(kg\\,K)", ''),
        ('$k_s$ / $k_l$', f"{vn(m.k_s, 1)} / {vn(m.k_l, 1)}~W/(m\\,K)", ''),
        ('$L$', f"{vn(m.L / 1000)}~kJ/kg", ''),
        ('$T_m$ / $T_f$ / $\\Delta T_r$', f"{vn(m.T_melt, 1)} / {vn(m.T_freeze, 1)}~°C / {vn(m.T_range, 1)}~K", T('$\\Delta T_r$: nửa bề rộng dải chuyển pha', '$\\Delta T_r$: half-width of the phase-change range')),
        ('$E_{\\mathrm{char}}$', f"{vn(env.E_char / 1e6, 2)}~MJ/m$^2$", T('nhiệt ẩn vùng HX', 'latent heat of HX zone')),
        (T('Môi trường RL', 'RL environment'), None, None),
        (T('Bước thời gian', 'Time step'), f"{vn(c['dt'])}~s", f"episode {c['episode_hours']}~h = {int(c['episode_hours'] * 3600 / c['dt'])} {T('bước', 'steps')}"),
        (T('Quan sát', 'Observation'), f"12 × {c['frame_stack']} = {12 * c['frame_stack']} (O0); 19 × {c['frame_stack']} = {19 * c['frame_stack']} (O1b)", T('không dự báo tải', 'no load forecast')),
        (T('Mô hình vùng 1R1C', '1R1C zone model'), f"{vn(c['floor_area'])}~m$^2$", f"$UA/A$ = {vn(c['ua_per_area'], 2)}~W/(m$^2$K); $C/A$ = {vn(c['mass_per_area'] / 1000)}~kJ/(m$^2$K)"),
        (T('Ngày đánh giá', 'Evaluation days'), f"{len(EVAL_DAYS)}", T('24 ngày T2--T7 và 4 Chủ nhật', '24 Mon--Sat and 4 Sundays')),
    ]
    L = [r'\begin{table}[htbp]', r'\centering',
         T(r'\caption{Cấu hình thiết bị, mô hình nhiệt và môi trường dùng chung cho mọi phương pháp. '
           r'Siêu tham số học ở \cref{tab:hyperparameters}.}',
           r'\caption{Equipment, thermal-model and environment configuration shared by all methods. '
           r'Learning hyperparameters are given in \cref{tab:hyperparameters}.}'),
         r'\label{tab:config}', r'\small', r'\begin{tabular}{@{}>{\raggedright\arraybackslash}p{0.30\textwidth}>{\raggedright\arraybackslash}p{0.29\textwidth}>{\raggedright\arraybackslash}p{0.35\textwidth}@{}}', r'\toprule',
         T(r'Đại lượng & Giá trị & Ghi chú \\', r'Quantity & Value & Note \\'), r'\midrule']
    for name, val, note in rows:
        if val is None:
            L.append(f'\\multicolumn{{3}}{{@{{}}l}}{{\\textit{{{name}}}}} \\\\')
        else:
            L.append(f'{name} & {val} & {note} \\\\')
    L += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    OUT.write_text('\n'.join(L) + '\n', encoding='utf-8')
    if LANG == 'en':
        print(OUT)
        return
    src = ['src/agents/env_config.py', 'src/evaluate.py', 'src/digital_twin/pcm_model.py',
           'src/environment/pcm_env.py']
    PROV.write_text(json.dumps({'base_config': {k: str(v) for k, v in c.items()},
                                'source_sha256': {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
                                                  for p in src}}, ensure_ascii=False, indent=2),
                    encoding='utf-8')
    print(OUT)


if __name__ == '__main__':
    main()
