"""Hình H1 (BẢN NHÁP 4, bài mới): kiến trúc theo TẦNG, sơ đồ khối quan sát, chi tiết SAC/UKF/lan can, vật lý xả/nạp (JES)."""
import sys
sys.dont_write_bytecode = True
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

sys.stdout.reconfigure(encoding='utf-8')
PART = Path(__file__).resolve().parents[1]
LANG = 'en' if '--lang' in sys.argv and sys.argv[sys.argv.index('--lang') + 1] == 'en' else 'vi'
if '--lang' in sys.argv:
    i = sys.argv.index('--lang')
    del sys.argv[i:i + 2]
OUT = PART / 'diagrams' / f'fig_h1_kien_truc_{LANG}.pdf'
EN = {
    'tấm': 'plate', 'đo': 'measured', 'ngoại sinh': 'exogenous', 'hồi tiếp': 'feedback', 'O1b: vùng HX': 'O1b: HX',
    'QUAN SÁT $o_t$': 'OBSERVATION $o_t$', '× 8 khung\nO0: 96 | O1b: 152': '× 8 frames\nO0: 96 | O1b: 152',
    'VecNormalize\nμ, σ trực tuyến': 'VecNormalize\nonline μ, σ', 'BỘ ĐIỀU\nKHIỂN': 'CONTROL-\nLERS', 'luật': 'rules',
    '$Q_{\\phi_1}, Q_{\\phi_2}$; đích $Q_{\\bar\\phi_i}$': '$Q_{\\phi_1}, Q_{\\phi_2}$; target $Q_{\\bar\\phi_i}$',
    'entropy: α tự chỉnh': 'entropy: auto-tuned α', 'ƯỚC LƯỢNG\nTRẠNG THÁI': 'STATE\nESTIMATION', 'CẢM BIẾN': 'SENSORS',
    'nút 0, 3, 5, 15, 29': 'nodes 0, 3, 5, 15, 29', 'đồng hồ năng lượng': 'energy meter', 'nội suy': 'direct',
    'trực tiếp': 'interp.', 'dự báo': 'predict', 'cập nhật': 'update', 'mô hình pha rút gọn': 'reduced phase model',
    'lan can theo\nbất định': 'uncertainty-\naware guard', 'LỚP KHẢ THI\nTHEO SoP ★': 'FEASIBILITY\nLAYER (SoP) ★',
    'hiệu chuẩn': 'conformal', 'conformal': 'calibration', '(ngoại tuyến,': '(offline,', 'cùng khí hậu)': 'same climate)',
    '$-\\,q_d$,  $d$: xả, nạp': '$-\\,q_d$,  $d$: dis., chg.', '$\\Pi_{\\mathcal{A}}$: chiếu lên': '$\\Pi_{\\mathcal{A}}$: project onto',
    'biên: SoC, $\\bar P_d$': 'bounds: SoC, $\\bar P_d$', 'supervisor\ndịch vụ': 'service\nsupervisor',
    'NGÂN HÀNG ĐÁ\n+ HOTELLARGE': 'ICE BANK\n+ HOTELLARGE', 'Twin enthalpy 1D: $H$, $f$': '1D enthalpy twin: $H$, $f$',
    '30 nút · lặp Picard · mặt pha': '30 nodes · Picard · phase front',
    'trễ nhiệt · tạo mầm ($T_{\\mathrm{nuc}}$)': 'hysteresis · nucleation ($T_{\\mathrm{nuc}}$)', 'trạng thái': 'state',
    '(a) xả': '(a) discharge', 'mặt pha': 'front', 'vùng HX: $T_{hx} > 3{,}98$ °C': 'HX zone: $T_{hx} > 3.98$ °C',
    '$\\Rightarrow P_{\\mathrm{phys}} < P_{\\max}^{\\mathrm{dis}}$: trần chặn': '$\\Rightarrow P_{\\mathrm{phys}} < P_{\\max}^{\\mathrm{dis}}$: ceiling binds',
    '(b) nạp': '(b) charge', 'vùng HX: $T_{hx} < -2{,}44$ °C': 'HX zone: $T_{hx} < -2.44$ °C',
    'trần thật không chặn': 'true ceiling does not bind', '$\\Rightarrow$ lớp khả thi giữ biên an toàn': '$\\Rightarrow$ layer keeps a safe margin',
    'E+ Hà Nội': 'E+ Hanoi', '$P_{\\mathrm{grid}}$ → chi phí, $u$': '$P_{\\mathrm{grid}}$ → cost, $u$',
    '$a_t^{\\mathrm{raw}}$ của mọi bộ điều khiển': '$a_t^{\\mathrm{raw}}$ from any controller',
    'đo: $T$, $Q_{\\mathrm{TES}}$': 'measured: $T$, $Q_{\\mathrm{TES}}$', 'đủ xác định trần': 'sufficient to set the ceiling',
    '★ đóng góp phương pháp': '★ methodological contribution', 'nước': 'water', 'đá': 'ice', 'năng lượng': 'energy',
    'tín hiệu, thông tin': 'signal, information', 'tùy chọn, chưa cài': 'option, unused',
}
VI_CHARS = set('ăâđêôơưàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ')
MISSING = set()


def tr(s):
    if LANG == 'vi' or not isinstance(s, str):
        return s
    out = EN.get(s, s)
    if any(ch in VI_CHARS for ch in out.lower()):
        MISSING.add(s)
    return out
W, H = 180.0, 192.0
MM = 1 / 25.4
FS, FSS = 8.0, 7.0
C = {
    'purple': '#7052A0', 'purple_bg': '#F3EFF9', 'green': '#3E8C5A', 'green_bg': '#EDF7F0',
    'orange': '#DF9227', 'orange_bg': '#FFF5E7', 'cyan': '#14A6B7', 'cyan_bg': '#EAF9FA',
    'blue': '#137CB3', 'blue_bg': '#EAF5FB', 'brown': '#95663A', 'brown_bg': '#F7F0E8',
    'red': '#D65A48', 'red_bg': '#FBEDEB', 'gray': '#5E6B75', 'gray_bg': '#F3F5F6', 'ink': '#17212B',
    'ice': '#9CC9E8', 'water': '#E6F3FB', 'mushy': '#C3DDEF', 'plate': '#7D8A94',
}
SOLID, DASH, DOT = '-', (0, (4.0, 2.2)), (0, (1.0, 1.6))
YT0, YT1 = 64.0, 182.0
RES = {'✗': C['red'], '–': C['gray'], '✓': C['green']}


def frame(ax, x, y0, w, y1, color):
    ax.add_patch(FancyBboxPatch((x, y0), w, y1 - y0, boxstyle='round,pad=0,rounding_size=1.8', fc='#FCFDFE', ec=color,
                                lw=1.0, ls=(0, (5, 2.5)), zorder=0))


def header(ax, x, y, w, num, title, color, h=9.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.2', fc=color, ec=color, zorder=1))
    ax.text(x + 1.8, y + h / 2, num, fontsize=9, color='white', fontweight='bold', va='center', zorder=2)
    ax.text(x + (8.0 if len(num) > 1 else 5.8), y + h / 2, tr(title), fontsize=FS, color='white', fontweight='bold',
            va='center', linespacing=1.15, zorder=2)


def panel(ax, x, w, num, title, color, y0=YT0, y1=YT1):
    frame(ax, x, y0, w, y1, color)
    header(ax, x + 1.2, y1 - 11.0, w - 2.4, num, title, color)


def rbox(ax, x, y, w, h, fc, ec, ls='-', z=3, lw=0.9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.2', fc=fc, ec=ec, lw=lw, ls=ls,
                                zorder=z))


def text(ax, x, y, s, color=None, fs=FS, ha='left', va='center', bold=False, z=6, **kw):
    ax.text(x, y, tr(s), fontsize=fs, color=color or C['ink'], ha=ha, va=va, linespacing=1.15, zorder=z,
            fontweight='bold' if bold else 'normal', **kw)


def path(ax, pts, color, ls=DASH, lw=1.1):
    """Đường gấp khúc vuông góc, viền trắng ở chỗ giao, mũi tên ở đoạn cuối."""
    for (x1, y1), (x2, y2) in zip(pts[:-1], pts[1:]):
        assert x1 == x2 or y1 == y2, pts
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color='white', lw=lw + 2.2, zorder=4.8, solid_capstyle='butt')
    ax.plot(xs, ys, color=color, lw=lw, ls=ls, zorder=5, solid_capstyle='butt', dash_capstyle='butt')
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle='-|>', mutation_scale=8, lw=0.8, color=color,
                                 shrinkA=0, shrinkB=0, zorder=6))


def tag(ax, x, y, s, color, ha='center', fs=FS):
    ax.text(x, y, tr(s), fontsize=fs, color=color, ha=ha, va='center', zorder=7, linespacing=1.15,
            bbox=dict(boxstyle='round,pad=0.12', fc='white', ec='none'))


def badge(ax, x, y, n, res):
    ax.add_patch(Circle((x, y), 1.9, fc=C['ink'], ec='white', lw=0.6, zorder=8))
    ax.text(x, y - 0.05, str(n), fontsize=7.5, color='white', fontweight='bold', ha='center', va='center', zorder=9)
    ax.add_patch(Circle((x + 3.8, y), 1.7, fc='white', ec=RES[res], lw=0.7, zorder=8))
    ax.text(x + 3.8, y - 0.05, res, fontsize=7.5, color=RES[res], fontweight='bold', ha='center', va='center', zorder=9)


def neural_net(ax, cx, cy):
    layers = [(-7, 4), (0, 5), (7, 2)]
    pts = {dx: ([(cx + dx, cy + y) for y in np.linspace(-4.5, 4.5, n)] if n > 2
                else [(cx + dx, cy - 1.8), (cx + dx, cy + 1.8)]) for dx, n in layers}
    for (d1, _), (d2, _) in zip(layers[:-1], layers[1:]):
        for p in pts[d1]:
            for q in pts[d2]:
                ax.plot([p[0], q[0]], [p[1], q[1]], color='#BBAAD8', lw=0.5, zorder=3.5)
    for dx, _ in layers:
        for p in pts[dx]:
            ax.add_patch(Circle(p, 0.95, fc='#8E78C0', ec='white', lw=0.5, zorder=3.6))


def pcm_cell(ax, x0, y0, w, h, mode):
    """Mặt cắt ô bể cạnh tấm (định tính). 'xa': vùng HX đã tan; 'nap': vùng HX đông. Trả x giữa vùng mặt pha."""
    pw, n, nhx = 2.6, 30, 6
    sx = x0 + pw
    dx = (w - pw) / n
    near, far = ('water', 'ice') if mode == 'xa' else ('ice', 'water')
    ax.add_patch(Rectangle((x0, y0 - 1.0), pw, h + 2.0, fc=C['plate'], ec='none', zorder=3))
    for i in range(n):
        fc = C[near] if i < 10 else (C['mushy'] if i < 14 else C[far])
        ax.add_patch(Rectangle((sx + i * dx, y0), dx, h, fc=fc, ec='white', lw=0.5, zorder=3))
    ax.add_patch(Rectangle((sx + 10 * dx, y0), 4 * dx, h, fc='none', ec=C['blue'], lw=0, hatch='////', zorder=3.5))
    ax.add_patch(Rectangle((sx, y0), nhx * dx, h, fc='none', ec=C['red'], lw=1.3, zorder=4))
    for k in (0, 3, 5, 15, 29):
        ax.add_patch(Circle((sx + (k + 0.5) * dx, y0 + 2.2), 0.6, fc=C['orange'], ec=C['ink'], lw=0.5, zorder=5))
    lab = {'water': ('nước', C['gray']), 'ice': ('đá', C['ink'])}
    text(ax, sx + 3.0 * dx, y0 + h - 3.3, lab[near][0], lab[near][1], fs=FSS, ha='center')
    text(ax, sx + 22 * dx, y0 + h - 3.3, lab[far][0], lab[far][1], fs=FSS, ha='center')
    text(ax, x0 + pw / 2, y0 + h / 2, 'tấm', 'white', fs=FSS, ha='center', rotation=90)
    return sx + 12 * dx


GROUPS = [('UKF', C['blue_bg'], C['blue'], ['SoC', '$\\bar T$', '$\\bar m$']),
          ('đo', C['orange_bg'], C['orange'], ['$T_0$', '$T_z - T_{set}$']),
          ('ngoại sinh', C['gray_bg'], C['gray'], ['$\\sin\\omega t$', '$\\cos\\omega t$', '$c_t$',
                                                    '$Q_{load}/P_{max}$', '$(\\bar c - c_t)/\\bar c$']),
          ('hồi tiếp', C['purple_bg'], C['purple'], ['$a_{t-1}$', '$u_{t-1}/P_{max}$']),
          ('O1b: vùng HX', C['cyan_bg'], C['cyan'], ['$T_0$', '$T_3$', '$T_5$', '$T_3 - T_0$', '$T_5 - T_3$', '$d$',
                                                   '$\\Delta t_d$'])]


def obs_band(ax):
    frame(ax, 2, 23, 122, 60, C['blue'])
    header(ax, 60.0, 52.6, 62.8, '2b', 'QUAN SÁT $o_t$', C['blue'], h=6.4)
    cw, gap, x, yc, ch = 3.6, 1.6, 45.0, 43.0, 3.4
    spans = {}
    for name, fc, ec, labs in GROUPS:
        if name.startswith('O1b'):
            x += 1.2
        x_start = x
        for lab in labs:
            ax.add_patch(Rectangle((x, yc), cw, ch, fc=fc, ec=ec, lw=0.6, zorder=4))
            text(ax, x + cw / 2, yc - 0.8, lab, ha='center', va='top', rotation=90)
            x += cw
        spans[name] = (x_start, x)
        if name.startswith('O1b'):
            text(ax, x_start, yc + ch + 2.0, name, ec, fs=FSS, ha='left')
        else:
            text(ax, (x_start + x) / 2, yc + ch + 2.0, name, ec, fs=FSS, ha='center')
        x += gap
    x0, x1 = spans['UKF'][0], spans['hồi tiếp'][1]
    ax.plot([x0, x0, x1, x1], [25.8, 24.8, 24.8, 25.8], color=C['ink'], lw=0.6, zorder=4)
    text(ax, (x0 + x1) / 2, 26.6, 'O0: 12', fs=FSS, ha='center')
    o0, o1 = spans['O1b: vùng HX']
    ax.plot([o0, o0, o1, o1], [25.8, 24.8, 24.8, 25.8], color=C['cyan'], lw=0.6, zorder=4)
    text(ax, (o0 + o1) / 2, 26.6, '+7 → O1b: 19', C['cyan'], fs=FSS, ha='center')
    badge(ax, o1 - 5.6, yc + ch + 2.0, 4, '✓')

    for i in range(7, -1, -1):
        dx = i * 1.3
        ax.add_patch(Rectangle((24.0 + dx, 30.0 + dx), 9.0, 11.0, fc='white' if i else C['blue_bg'], ec=C['blue'],
                               lw=0.6, zorder=4 + (7 - i) * 0.01))
    text(ax, 28.5, 35.5, '$t$', ha='center', z=5)
    text(ax, 24.0 + 9.1 * 1.3 + 4.5, 30.0 + 9.1 * 1.3 + 5.5 + 0.4, '', fs=FSS)
    text(ax, 39.7, 50.5, '$t-7$', fs=FSS, ha='center')
    text(ax, 33.0, 26.4, '× 8 khung\nO0: 96 | O1b: 152', fs=FSS, ha='center')
    rbox(ax, 3.4, 29.0, 19.2, 15.0, C['blue_bg'], C['blue'])
    text(ax, 13.0, 39.5, '$(x - \\mu)/\\sigma$', ha='center')
    text(ax, 13.0, 33.3, 'VecNormalize\nμ, σ trực tuyến', C['gray'], fs=FSS, ha='center')
    path(ax, [(45.0, 37.0), (34.5, 37.0)], C['blue'])
    path(ax, [(24.0, 37.0), (22.6, 37.0)], C['blue'])
    return spans


def main():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'mathtext.fontset': 'dejavusans',
                         'hatch.linewidth': 0.5, 'hatch.color': C['blue'], 'lines.linewidth': 0.8})
    fig = plt.figure(figsize=(W * MM, H * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis('off')

    spans = obs_band(ax)

    panel(ax, 2, 38, '1', 'BỘ ĐIỀU\nKHIỂN', C['purple'])
    rbox(ax, 5, 153, 15.5, 11, C['gray_bg'], C['gray'])
    text(ax, 12.75, 158.5, 'luật', ha='center')
    rbox(ax, 21.5, 153, 15.5, 11, C['gray_bg'], C['gray'])
    text(ax, 29.25, 158.5, 'MPC', ha='center')
    rbox(ax, 3.5, 66, 35, 82.5, '#FBFAFD', C['purple'], ls=DASH)
    text(ax, 21, 145.0, 'RL: SAC', bold=True, ha='center', color=C['purple'])
    rbox(ax, 6, 128, 30, 12, 'white', C['purple'])
    text(ax, 21, 135.6, '$\\mathcal{D}$: $(o_t, a_t^{\\mathrm{raw}}, r_t, o_{t+1})$', ha='center')
    text(ax, 21, 130.6, 'replay', C['gray'], fs=FSS, ha='center')
    rbox(ax, 6, 106, 30, 15, C['purple_bg'], C['purple'])
    text(ax, 21, 116.6, '$Q_{\\phi_1}, Q_{\\phi_2}$; đích $Q_{\\bar\\phi_i}$', ha='center')
    text(ax, 21, 110.4, '$\\bar\\phi \\leftarrow \\tau\\phi + (1-\\tau)\\bar\\phi$', ha='center')
    rbox(ax, 6, 68, 30, 31, C['purple_bg'], C['purple'])
    text(ax, 21, 95.6, 'actor $\\pi_\\theta$', bold=True, ha='center')
    neural_net(ax, 21, 88.0)
    text(ax, 21, 79.6, '$\\mathcal{N}(\\mu_\\theta, \\sigma_\\theta) \\rightarrow \\tanh$', ha='center')
    text(ax, 21, 74.6, '$a_t^{\\mathrm{raw}} \\in [-1, 1]$', ha='center')
    text(ax, 21, 70.4, 'entropy: α tự chỉnh', C['gray'], fs=FSS, ha='center')
    path(ax, [(21, 128), (21, 121)], C['purple'])
    path(ax, [(21, 106), (21, 99)], C['purple'])
    tag(ax, 26.0, 102.5, '$\\nabla_\\theta$', C['purple'])
    badge(ax, 7.6, 124.5, 2, '✗')
    path(ax, [(12.0, 44.0), (12.0, 68.0)], C['blue'])
    tag(ax, 12.0, 62.0, '$o_t$', C['blue'])
    for xb in (12.75, 29.25):
        ax.plot([xb, xb, 41.6], [164, 167.5, 167.5], color=C['purple'], lw=1.1, ls=DASH, zorder=5)
    ax.add_patch(Circle((41.6, 167.5), 0.8, fc=C['purple'], ec='none', zorder=6))

    panel(ax, 44, 42, '2a', 'ƯỚC LƯỢNG\nTRẠNG THÁI', C['blue'])
    rbox(ax, 47, 148, 36, 20, C['orange_bg'], C['orange'])
    text(ax, 65, 164.0, 'CẢM BIẾN', bold=True, fs=FSS, ha='center')
    text(ax, 65, 159.8, 'Pt100 × 5', fs=FSS, ha='center')
    text(ax, 65, 155.8, 'nút 0, 3, 5, 15, 29', fs=FSS, ha='center')
    text(ax, 65, 151.2, 'đồng hồ năng lượng', fs=FSS, ha='center')
    rbox(ax, 69, 126, 14, 18, 'white', C['blue'])
    text(ax, 76, 140.0, 'nội suy', fs=FSS, ha='center')
    text(ax, 76, 136.2, 'trực tiếp', fs=FSS, ha='center')
    text(ax, 76, 130.6, '$\\hat T_{hx}$', ha='center')
    path(ax, [(76, 148), (76, 144)], C['orange'])
    rbox(ax, 47, 78, 36, 44, C['blue_bg'], C['blue'])
    text(ax, 60.5, 118.4, 'UKF', bold=True, ha='center')
    rbox(ax, 49, 103, 14, 10, 'white', C['blue'], z=4)
    text(ax, 56, 109.6, 'dự báo', fs=FSS, ha='center')
    text(ax, 56, 105.6, '$Q_{\\mathrm{TES}}$', ha='center')
    rbox(ax, 65, 103, 14, 10, 'white', C['blue'], z=4)
    text(ax, 72, 109.6, 'cập nhật', fs=FSS, ha='center')
    text(ax, 72, 105.6, '$T$ (Pt100)', fs=FSS, ha='center')
    path(ax, [(63, 108), (65, 108)], C['blue'], lw=0.8)
    path(ax, [(72, 103), (72, 100.5), (56, 100.5), (56, 103)], C['blue'], lw=0.8)
    text(ax, 65, 96.6, 'mô hình pha rút gọn', C['gray'], fs=FSS, ha='center')
    bx, bw, by, bh = 50.0, 5.0, 86.0, 6.0
    for j in range(6):
        ax.add_patch(Rectangle((bx + j * bw, by), bw, bh, fc=C['ice'] if j < 2 else C['water'], ec=C['blue'], lw=0.6,
                               zorder=4))
        text(ax, bx + (j + 0.5) * bw, by - 2.0, str(j), C['gray'], fs=FSS, ha='center')
    ax.add_patch(Rectangle((bx, by), bw, bh, fc='none', ec=C['red'], lw=1.3, zorder=5))
    for blk, off in ((0, 0.28), (0, 0.72), (1, 0.5), (3, 0.5), (5, 0.5)):
        ax.add_patch(Circle((bx + (blk + off) * bw, by + bh / 2), 0.6, fc=C['orange'], ec=C['ink'], lw=0.5, zorder=6))
    path(ax, [(56, 148), (56, 113)], C['orange'])
    path(ax, [(67, 148), (67, 113)], C['orange'])
    rbox(ax, 63, 65, 20, 10.5, 'white', C['gray'], ls=DOT)
    text(ax, 73, 70.2, 'lan can theo\nbất định', C['gray'], fs=FSS, ha='center')
    badge(ax, 64.9, 75.5, 3, '–')
    path(ax, [(78, 78), (78, 75.5)], C['gray'], ls=DOT)
    ux = (spans['UKF'][0] + spans['UKF'][1]) / 2
    path(ax, [(ux, 78), (ux, 50.0)], C['blue'])
    tag(ax, ux + 4.6, 72.0, '$\\hat{x}_t$', C['blue'])

    panel(ax, 90, 34, '3', 'LỚP KHẢ THI\nTHEO SoP ★', C['red'])
    rbox(ax, 93, 142, 28, 16, 'white', C['red'], ls=DASH)
    text(ax, 107, 154.8, 'hiệu chuẩn', fs=FSS, ha='center')
    text(ax, 107, 151.2, 'conformal', fs=FSS, ha='center')
    text(ax, 107, 147.6, '(ngoại tuyến,', C['gray'], fs=FSS, ha='center')
    text(ax, 107, 144.2, 'cùng khí hậu)', C['gray'], fs=FSS, ha='center')
    rbox(ax, 93, 122, 28, 15, C['red_bg'], C['red'])
    text(ax, 107, 132.4, '$\\bar P_d = UA^*_d\\,\\Delta T(\\hat T_{hx})$', ha='center')
    text(ax, 107, 126.2, '$-\\,q_d$,  $d$: xả, nạp', ha='center')
    path(ax, [(107, 142), (107, 137)], C['red'])
    tag(ax, 112.0, 139.6, '$q_d$', C['red'])
    rbox(ax, 93, 99, 28, 17, C['red_bg'], C['red'])
    text(ax, 107, 112.8, '$\\Pi_{\\mathcal{A}}$: chiếu lên', ha='center')
    text(ax, 107, 107.8, '$[a_{lo}, a_{hi}]$', ha='center')
    text(ax, 107, 102.4, 'biên: SoC, $\\bar P_d$', ha='center')
    path(ax, [(107, 122), (107, 116)], C['red'])
    rbox(ax, 93, 79, 28, 13, C['orange_bg'], C['orange'])
    text(ax, 107, 85.5, 'supervisor\ndịch vụ', ha='center')
    path(ax, [(107, 99), (107, 92)], C['red'])
    tag(ax, 113.5, 95.5, '$a_t^{\\mathrm{SoC}}$', C['red'])
    path(ax, [(83, 131), (93, 131)], C['blue'])
    path(ax, [(83, 106), (93, 106)], C['blue'])
    tag(ax, 88.6, 108.6, 'SoC', C['blue'], fs=FSS)
    path(ax, [(83, 70), (87, 70), (87, 102), (93, 102)], C['gray'], ls=DOT)

    panel(ax, 127, 51, '4', 'NGÂN HÀNG ĐÁ\n+ HOTELLARGE', C['cyan'], y0=23.0)
    cx, cw = 129.5, 46.5
    rbox(ax, cx, 155.5, cw, 14.0, C['blue_bg'], C['blue'])
    text(ax, cx + cw / 2, 166.3, 'Twin enthalpy 1D: $H$, $f$', bold=True, ha='center')
    text(ax, cx + cw / 2, 162.2, '30 nút · lặp Picard · mặt pha', fs=FSS, ha='center')
    text(ax, cx + cw / 2, 158.3, 'trễ nhiệt · tạo mầm ($T_{\\mathrm{nuc}}$)', ha='center')
    path(ax, [(165.0, 155.5), (165.0, 148.0)], C['blue'])
    tag(ax, 170.2, 152.0, 'trạng thái', C['blue'], fs=FSS)
    xm = pcm_cell(ax, cx, 138.0, cw, 10.0, 'xa')
    text(ax, cx, 151.6, '(a) xả', bold=True)
    text(ax, xm + (6.0 if LANG == 'en' else 0.0), 151.6, 'mặt pha', C['blue'], fs=FSS, ha='center')
    text(ax, cx, 134.4, 'vùng HX: $T_{hx} > 3{,}98$ °C', C['red'])
    text(ax, cx, 130.6, '$\\Rightarrow P_{\\mathrm{phys}} < P_{\\max}^{\\mathrm{dis}}$: trần chặn')
    xm = pcm_cell(ax, cx, 111.0, cw, 10.0, 'nap')
    text(ax, cx, 124.6, '(b) nạp', bold=True)
    text(ax, xm + (6.0 if LANG == 'en' else 0.0), 124.6, 'mặt pha', C['blue'], fs=FSS, ha='center')
    text(ax, cx, 107.4, 'vùng HX: $T_{hx} < -2{,}44$ °C', C['red'])
    text(ax, cx, 103.6, 'trần thật không chặn')
    text(ax, cx, 99.8, '$\\Rightarrow$ lớp khả thi giữ biên an toàn')
    rbox(ax, 129.5, 80, 22, 11, 'white', C['cyan'])
    text(ax, 140.5, 85.5, '$P_{\\max}^{\\mathrm{chg}}$ 195 kW', ha='center')
    rbox(ax, 154.0, 80, 22, 11, 'white', C['blue'])
    text(ax, 165.0, 85.5, '$P_{\\max}^{\\mathrm{dis}}$ 230 kW', ha='center')
    path(ax, [(140.5, 91.0), (140.5, 94.0), (177.3, 94.0), (177.3, 162.5), (176.0, 162.5)], C['blue'], ls=SOLID)
    ax.plot([176.0, 177.3, 177.3], [85.5, 85.5, 94.0], color=C['blue'], lw=1.1, zorder=5)
    ax.add_patch(Circle((177.3, 94.0), 0.7, fc=C['blue'], ec='none', zorder=6))
    tag(ax, 160.0, 94.0, '$Q_{\\mathrm{TES}}$', C['blue'])
    rbox(ax, 129.5, 52, 17, 12, C['brown_bg'], C['brown'])
    text(ax, 138.0, 60.0, '$Q_{\\mathrm{load}}$', ha='center')
    text(ax, 138.0, 55.2, 'E+ Hà Nội', C['gray'], fs=FSS, ha='center')
    rbox(ax, 148.5, 52, 15, 12, C['orange_bg'], C['orange'])
    text(ax, 156.0, 60.0, '$c_t$', ha='center')
    text(ax, 156.0, 55.2, 'TOU EVN', C['gray'], fs=FSS, ha='center')
    rbox(ax, 129.5, 30, 46.5, 10, C['blue_bg'], C['blue'])
    text(ax, 152.75, 35.0, '$P_{\\mathrm{grid}}$ → chi phí, $u$', ha='center')
    path(ax, [(138, 52), (138, 40)], C['brown'], ls=SOLID)
    path(ax, [(156, 52), (156, 40)], C['orange'])
    path(ax, [(170, 80), (170, 40)], C['blue'], ls=SOLID)

    path(ax, [(36, 84), (41.6, 84), (41.6, 185.5), (88.3, 185.5), (88.3, 113), (93, 113)], C['purple'])
    tag(ax, 65, 185.5, '$a_t^{\\mathrm{raw}}$ của mọi bộ điều khiển', C['purple'])
    path(ax, [(107, 80), (107, 70), (165, 70), (165, 80)], C['orange'])
    path(ax, [(140.5, 70), (140.5, 80)], C['orange'])
    tag(ax, 116.0, 70, '$a_t^{\\mathrm{eff}}$', C['orange'])
    path(ax, [(cx, 162.5), (83, 162.5)], C['orange'])
    tag(ax, 107, 165.9, 'đo: $T$, $Q_{\\mathrm{TES}}$', C['orange'])
    o1 = spans['O1b: vùng HX'][1]
    path(ax, [(cx, 141.0), (125.6, 141.0), (125.6, 45.0), (o1, 45.0)], C["green"])
    tag(ax, 124.6, 62.0, 'đủ xác định trần', C['green'], ha='right', fs=FSS)
    path(ax, [(cx, 112.0), (121, 112.0)], C["green"])

    rbox(ax, 2, 3, 176, 16, C['orange_bg'], C['orange'], z=1, lw=1.0)
    ax.text(95, 11.0, '$r_t = -[\\,w_e\\hat e_t + w_e\\hat s_t + w_c\\hat c_t + w_{sw}(\\Delta a_t^{\\mathrm{eff}}/2)^2'
            ' + w_{int}\\hat P_{gap}^{\\,2} + w_{unmet}\\hat P_{unmet}^{\\,2}\\,] - \\lambda\\,\\hat r_t^{\\,2}$',
            fontsize=FS, color=C['ink'], ha='center', va='center', zorder=2)
    badge(ax, 8.5, 11.0, 1, '✗')
    path(ax, [(4.0, 19.0), (4.0, 21.0), (0.9, 21.0), (0.9, 134.0), (6.0, 134.0)], C['gray'])
    tag(ax, 3.2, 26.0, '$r_t$', C['gray'], ha='left')
    path(ax, [(152.75, 30), (152.75, 19)], C['blue'])

    ly = 189.0
    for x, ls, lab in ((92.0, SOLID, 'năng lượng'), (114.5, DASH, 'tín hiệu, thông tin'),
                       (147.5, DOT, 'tùy chọn, chưa cài')):
        ax.plot([x, x + 6.0], [ly, ly], color=C['ink'], lw=1.0, ls=ls, solid_capstyle='butt')
        text(ax, x + 7.2, ly, lab, fs=FSS)
    text(ax, 2.0, ly, '★ đóng góp phương pháp', C['red'], fs=FSS)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, facecolor='white')
    if len(sys.argv) > 1:
        fig.savefig(Path(sys.argv[1]) / f'fig_h1_kien_truc_{LANG}.png', dpi=220, facecolor='white')
    plt.close(fig)
    if MISSING:
        raise SystemExit(f'Thiếu bản dịch EN: {sorted(MISSING)}')
    print('Viết', OUT)


if __name__ == '__main__':
    main()
