"""Sơ đồ lớp khả thi theo SoP và thiết kế P5 (bài JES, Mục 3.4), thay phần chữ mô tả luồng hiệu chuẩn K0/K1/K2 và danh sách cấu hình P5."""
import sys
sys.dont_write_bytecode = True
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.stdout.reconfigure(encoding='utf-8')
LANG = 'en' if '--lang' in sys.argv and sys.argv[sys.argv.index('--lang') + 1] == 'en' else 'vi'
if '--lang' in sys.argv:
    i = sys.argv.index('--lang')
    del sys.argv[i:i + 2]
VL = Path(__file__).resolve().parents[1]
OUT = VL / 'diagrams' / f'fig_lop_kha_thi_so_do_{LANG}.pdf'


def L(vi, en):
    return en if LANG == 'en' else vi


W, H = 180.0, 121.0
DYG = 0.0
MM = 1 / 25.4
FS, FSS = 7.6, 6.8
C = {'purple': '#7052A0', 'purple_bg': '#F3EFF9', 'green': '#3E8C5A', 'green_bg': '#EDF7F0',
     'orange': '#DF9227', 'orange_bg': '#FFF5E7', 'blue': '#137CB3', 'blue_bg': '#EAF5FB',
     'red': '#D65A48', 'red_bg': '#FBEDEB', 'gray': '#5E6B75', 'gray_bg': '#F3F5F6', 'ink': '#17212B'}
DASH = (0, (4.0, 2.2))

plt.rcParams.update({'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans', 'font.size': FS,
                     'pdf.fonttype': 42})


def box(ax, x, y, w, h, text, ec, fc, fs=FS, bold=False, ha='center'):
    y += DYG
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.2', fc=fc, ec=ec, lw=0.8, zorder=2))
    tx = x + w / 2 if ha == 'center' else x + 1.6
    ax.text(tx, y + h / 2, text, fontsize=fs, color=C['ink'], ha=ha, va='center', linespacing=1.25,
            fontweight='bold' if bold else 'normal', zorder=3)


def panel(ax, x, y, w, h, title, color):
    y += DYG
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.8', fc='#FCFDFE', ec=color,
                                lw=0.9, zorder=0))
    ax.add_patch(FancyBboxPatch((x, y + h - 6.2), w, 6.2, boxstyle='round,pad=0,rounding_size=1.2', fc=color, ec=color,
                                zorder=1))
    ax.text(x + 2.0, y + h - 3.1, title, fontsize=FS, color='white', fontweight='bold', va='center', zorder=2)


def arrow(ax, p, q, color=None, dashed=False, rad=0.0, label=None, lpos=0.5, loff=(0, 1.6), lha='center'):
    color = color or C['ink']
    p, q = (p[0], p[1] + DYG), (q[0], q[1] + DYG)
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=7, lw=0.8, color=color,
                                 linestyle=DASH if dashed else '-', connectionstyle=f'arc3,rad={rad}',
                                 shrinkA=0, shrinkB=0, zorder=4))
    if label:
        lx = p[0] + (q[0] - p[0]) * lpos + loff[0]
        ly = p[1] + (q[1] - p[1]) * lpos + loff[1]
        ax.text(lx, ly, label, fontsize=FSS, color=color, ha=lha, va='center', zorder=5,
                bbox=dict(fc='white', ec='none', pad=0.3))


def main():
    global DYG
    fig = plt.figure(figsize=(W * MM, H * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis('off')

    DYG = 9.0
    panel(ax, 2, 46, 60, 64, L('HIỆU CHUẨN NGOẠI TUYẾN', 'OFFLINE CALIBRATION'), C['purple'])
    box(ax, 6, 92, 52, 9.5, L('28 ngày hiệu chuẩn Hà Nội\n(riêng, cùng khí hậu)', '28 calibration days, Hanoi\n(separate, same climate)'),
        C['purple'], C['purple_bg'])
    box(ax, 6, 78, 52, 9.5, L('điểm $i$: bước trong vùng trần chặn\ncó lệnh theo chiều $d$',
                              'points $i$: binding-region steps\nwith a command in direction $d$'), C['purple'], C['purple_bg'])
    box(ax, 6, 66, 52, 7.5, r'$e_i=\hat S_{d,i}-S_{d,i}$', C['purple'], C['purple_bg'])
    box(ax, 6, 50, 52, 11, L(r'$q_d=e_{(k)}$,  $k=\lceil(n+1)(1-\alpha)\rceil$' + '\n' + r'$\alpha=5\,\%$ (phân vị conformal)',
                             r'$q_d=e_{(k)}$,  $k=\lceil(n+1)(1-\alpha)\rceil$' + '\n' + r'$\alpha=5\,\%$ (conformal quantile)'),
        C['purple'], C['purple_bg'])
    for y0, y1 in ((92, 87.5), (78, 73.5), (66, 61)):
        arrow(ax, (32, y0), (32, y1), C['purple'])

    panel(ax, 66, 46, 112, 64, L('TRỰC TUYẾN, MỖI BƯỚC 120 s', 'ONLINE, EVERY 120 s STEP'), C['green'])
    box(ax, 70, 88, 30, 13, L('5 Pt100\n(nút 0, 3, 5, 15, 29)\n+ đồng hồ năng lượng', '5 Pt100\n(nodes 0, 3, 5, 15, 29)\n+ energy meter'),
        C['green'], C['green_bg'], fs=FSS)
    box(ax, 108, 88, 22, 13, L('E1: UKF\n6 khối', 'E1: UKF\n6 blocks'), C['green'], C['green_bg'])
    box(ax, 138, 88, 37, 13, r'$\hat S_d=s\,UA^{\mathrm{eff}}_d\,\Delta T_d(\hat T_{\mathrm{hx}})$' + '\n' +
        L(r'$UA^{\mathrm{eff}}_d$ khóa từ P1', r'$UA^{\mathrm{eff}}_d$ locked from P1'), C['green'], C['green_bg'])
    arrow(ax, (100, 94.5), (108, 94.5), C['green'])
    arrow(ax, (130, 94.5), (138, 94.5), C['green'], label=r'$\hat T_{\mathrm{hx}}$', loff=(0, 2.6))
    box(ax, 138, 68, 37, 10, r'$\bar P_d=\max\left(0,\,\hat S_d-q_d\right)$', C['orange'], C['orange_bg'], bold=True)
    arrow(ax, (166, 88), (166, 78), C['green'])
    box(ax, 98, 66, 32, 14, L('Lan can: kẹp $a^{\\mathrm{raw}}_t$\nvào $[a^{\\mathrm{lo}}_t,a^{\\mathrm{hi}}_t]$\ntheo SoC và $\\bar P_d$',
                              'Guardrail: clip $a^{\\mathrm{raw}}_t$\nto $[a^{\\mathrm{lo}}_t,a^{\\mathrm{hi}}_t]$\nfrom SoC and $\\bar P_d$'),
        C['orange'], C['orange_bg'])
    arrow(ax, (138, 73), (130, 73), C['orange'])
    box(ax, 70, 68, 22, 10, L('Bộ điều\nkhiển', 'Controller'), C['gray'], C['gray_bg'])
    arrow(ax, (92, 73), (98, 73), C['gray'], label=r'$a^{\mathrm{raw}}_t$', loff=(0, 2.6))
    box(ax, 98, 49, 77, 11, L(r'Đối tượng $\mathcal{P}_{\mathrm{dir}}$: trần thật $s\,UA^{\mathrm{eff}}_d\,\Delta T_d(T_{\mathrm{hx}})$, $T_{\mathrm{hx}}$ thật',
                              r'Plant $\mathcal{P}_{\mathrm{dir}}$: true ceiling $s\,UA^{\mathrm{eff}}_d\,\Delta T_d(T_{\mathrm{hx}})$, true $T_{\mathrm{hx}}$'),
        C['blue'], C['blue_bg'])
    arrow(ax, (114, 66), (114, 60), C['orange'], label='$a_t$', loff=(2.8, 0))
    ax.plot([98, 68, 68], [54.5 + DYG, 54.5 + DYG, 94.5 + DYG], color=C['blue'], lw=0.8, ls=DASH, zorder=4)
    arrow(ax, (68, 94.5), (70, 94.5), C['blue'])
    ax.text(68, 61 + DYG, L('đo', 'measure'), fontsize=FSS, color=C['blue'], ha='center', va='center', rotation=90,
            bbox=dict(fc='white', ec='none', pad=0.3), zorder=5)
    ax.plot([58, 63.5, 63.5, 146], [55.5 + DYG, 55.5 + DYG, 84 + DYG, 84 + DYG], color=C['purple'], lw=0.8, zorder=4)
    arrow(ax, (146, 84), (146, 78), C['purple'])
    ax.text(105, 84 + DYG, '$q_d$', fontsize=FSS, color=C['purple'], ha='center', va='center',
            bbox=dict(fc='white', ec='none', pad=0.4), zorder=5)

    DYG = 0.0
    yk = 31.5
    panel(ax, 2, 30, 176, 21, L('BA CÁCH HIỆU CHUẨN ĐỊNH TRƯỚC', 'THREE PRE-SPECIFIED CALIBRATION SCHEMES'), C['purple'])
    arrow(ax, (32, 51), (32, 59), C['purple'], label=L('cách tính $q_d$', 'how $q_d$ is set'), lpos=0.25, loff=(1.6, 0), lha='left')
    arrow(ax, (150, 58), (150, 51), C['blue'], label=L('trạng thái đã đi qua (K1), vi phạm (K2)', 'visited states (K1), violations (K2)'),
          lpos=0.714, loff=(-1.6, 0), lha='right')
    box(ax, 4, yk, 54, 11.5, L('K0: một lần cho mỗi kịch bản,\ntrên quỹ đạo của RuleBased',
                             'K0: once per scenario,\non RuleBased trajectories'), C['purple'], 'white', fs=FSS)
    box(ax, 62, yk, 56, 11.5, L('K1: theo bộ điều khiển; chạy với $q$ hiện tại,\nhiệu chuẩn lại trên trạng thái đã đi qua,\nlặp tới $|\\Delta q|<1$ kW (tối đa 3 vòng)',
                              'K1: per controller; run with the current $q$,\nrecalibrate on the visited states,\nrepeat until $|\\Delta q|<1$ kW (at most 3 rounds)'),
        C['purple'], 'white', fs=FSS)
    box(ax, 122, yk, 54, 11.5, L('K2: cập nhật $\\alpha^{d}_t$ trực tuyến theo vi phạm\n$P^{d}_t>P^{d,\\mathrm{del}}_t+\\varepsilon_P$ (ACI, $\\gamma_{\\mathrm{ACI}}=0{,}005$);\nchỉ thăm dò',
                               'K2: update $\\alpha^{d}_t$ online from violations\n$P^{d}_t>P^{d,\\mathrm{del}}_t+\\varepsilon_P$ (ACI, $\\gamma_{\\mathrm{ACI}}=0.005$);\nexploratory only'),
        C['purple'], 'white', fs=FSS)

    arrow(ax, (90, 30), (90, 25), C['blue'], label=L('đánh giá vòng kín', 'closed-loop evaluation'), loff=(1.6, 0), lha='left')
    panel(ax, 2, 2, 176, 23, L('ĐÁNH GIÁ P5: 28 NGÀY KIỂM TRA HÀ NỘI, CHIỀU XẢ', 'P5 EVALUATION: 28 HANOI TEST DAYS, DISCHARGE DIRECTION'),
          C['blue'])
    box(ax, 4, 4, 52, 13, L('6 lan can: L-UA ($UA$ danh định) · L-Tang\n(trần cố định theo SoC) · L-K0 · L-K1 · L-K2\n· L-oracle (trần thật, cận trên)',
                            '6 guardrails: L-UA (nominal $UA$) · L-Tang\n(fixed, SoC-based) · L-K0 · L-K1 · L-K2\n· L-oracle (true ceiling, upper bound)'),
        C['blue'], C['blue_bg'], fs=FSS)
    box(ax, 59, 4, 32, 13, L('4 bộ điều khiển: RuleBased\n· RuleBased-Spr · MPC\n· RL (quan sát O1b)', '4 controllers: RuleBased\n· RuleBased-Spr · MPC\n· RL (observation O1b)'),
        C['blue'], C['blue_bg'], fs=FSS)
    box(ax, 94, 4, 45, 13, L('4 kịch bản: S1 dịch tải thường\n· S2a $s=0{,}5$ · S2b $s=0{,}35$\n· S3 tải 130 %',
                             '4 scenarios: S1 nominal shifting\n· S2a $s=0.5$ · S2b $s=0.35$\n· S3 130 % load'), C['blue'], C['blue_bg'], fs=FSS)
    box(ax, 142, 4, 34, 13, L('$\\rho_{\\mathrm{inf}}$, $E_{\\mathrm{over}}$\nkiểm tra ngoài bằng R1', '$\\rho_{\\mathrm{inf}}$, $E_{\\mathrm{over}}$\nexternal check with R1'),
        C['blue'], 'white', fs=FSS, bold=False)
    arrow(ax, (139, 10.5), (142, 10.5), C['blue'])
    for xm in (57.5, 92.5):
        ax.text(xm, 10.5, '×', fontsize=9, color=C['blue'], ha='center', va='center', fontweight='bold')

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT)
    if len(sys.argv) > 1:
        fig.savefig(Path(sys.argv[1]) / f'{OUT.stem}.png', dpi=220)
    print('Đã ghi', OUT)


if __name__ == '__main__':
    main()
