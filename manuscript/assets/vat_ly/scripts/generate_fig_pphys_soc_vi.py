"""HINH fig:pphys-soc (Appendix D bai JES) — tran cong suat kha thi theo SoC, do doc QUY DAO VAN HANH THAT."""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

LANG = 'en' if '--lang' in sys.argv and sys.argv[sys.argv.index('--lang') + 1] == 'en' else 'vi'
HERE = os.path.dirname(os.path.abspath(__file__))
VL = os.path.abspath(os.path.join(HERE, '..'))
ROOT = os.path.abspath(os.path.join(VL, '..', '..', '..'))
sys.path.insert(0, ROOT)

OUT_PDF = os.path.join(VL, 'plots', f'fig_pphys_soc_{LANG}.pdf')
OUT_DATA = os.path.join(VL, 'provenance', 'fig_pphys_soc_vi_data.json')
OUT_CAP = os.path.join(VL, 'captions', f'fig_pphys_soc_{LANG}_caption.tex')

BLUE, ORANGE, MUTED, AXIS, INK, INK2 = '#2a78d6', '#eb6834', '#898781', '#c3c2b7', '#0b0b0b', '#52514e'
SOC_LO, SOC_HI = 0.05, 0.95
MM = 1 / 25.4


def L(vi, en):
    return en if LANG == 'en' else vi


def dec(s):
    return s if LANG == 'en' else s.replace('.', ',')


def thu_thap():
    """Chay mot ngay voi RuleBased tren twin day du, ghi P_phys CA HAI chieu moi buoc."""
    from src.evaluate import make_env, make_rulebased_policy, REP_DAY, EVAL_T_INIT, EVAL_SOC_INIT
    day = REP_DAY
    env = make_env(safety=False)
    obs, info = env.reset(seed=day, options={'day': day, 'T_init': EVAL_T_INIT, 'SoC_init': EVAL_SOC_INIT})
    pol = make_rulebased_policy()
    soc, p_dis, p_chg, act, t_hx = [], [], [], [], []
    done = False
    while not done:
        a = float(np.clip(pol(env, obs, info), -1.0, 1.0))
        idx, _ = env._hx_geometry()
        soc.append(1.0 - float(np.mean(env.pcm.phase_fraction)))
        p_dis.append(env.P_phys_max('discharge'))
        p_chg.append(env.P_phys_max('charge'))
        t_hx.append(float(np.mean(env.pcm.T[idx])))
        act.append(a)
        obs, _r, te, tr, info = env.step(np.array([a]))
        done = te or tr
    return dict(soc=soc, p_dis=p_dis, p_chg=p_chg, act=act, t_hx=t_hx, day=day)


def dai_trong_o(soc, y, width=0.02):
    s, v = np.asarray(soc), np.asarray(y)
    o = np.argsort(s)
    s, v = s[o], v[o]
    out = []
    for lo in np.arange(s.min(), s.max(), width):
        m = (s >= lo) & (s < lo + width)
        if m.sum() >= 2:
            out.append((float(lo), float(v[m].max() - v[m].min()), int(m.sum())))
    return out


def ve(d):
    soc = np.asarray(d['soc'])
    p_dis = np.asarray(d['p_dis'])
    p_chg = np.asarray(d['p_chg'])
    act = np.asarray(d['act'])
    nap = act < -1e-9
    xa = act > 1e-9

    plt.rcParams.update({
        'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white',
        'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans', 'font.size': 8,
        'axes.labelsize': 8, 'axes.titlesize': 8, 'axes.titleweight': 'bold', 'pdf.fonttype': 42,
        'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
        'axes.edgecolor': AXIS, 'axes.linewidth': 0.6,
        'xtick.color': MUTED, 'ytick.color': MUTED, 'text.color': INK,
        'axes.labelcolor': INK2, 'grid.color': AXIS, 'grid.linewidth': 0.4,
        'axes.grid': True, 'axes.axisbelow': True, 'legend.frameon': False,
        'savefig.dpi': 600, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
    })
    fig, axes = plt.subplots(1, 2, figsize=(180 * MM, 68 * MM), constrained_layout=True)
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: dec(f'{v:g}'))

    for k, (ax, y, dinh_muc, ten, nhan_y) in enumerate((
            (axes[0], p_dis, 230.0, L('(a) Trần công suất XẢ', '(a) Discharge power ceiling'),
             L('$P_{\\mathrm{phys}}$ xả (kW)', '$P_{\\mathrm{phys}}$, discharge (kW)')),
            (axes[1], p_chg, 195.0, L('(b) Trần công suất NẠP', '(b) Charge power ceiling'),
             L('$P_{\\mathrm{phys}}$ nạp (kW)', '$P_{\\mathrm{phys}}$, charge (kW)')))):
        ax.axvspan(0, SOC_LO, color=MUTED, alpha=0.13, lw=0, zorder=0)
        ax.axvspan(SOC_HI, 1.0, color=MUTED, alpha=0.13, lw=0, zorder=0)
        ax.scatter(soc[nap], y[nap], s=7, color=ORANGE, linewidths=0, alpha=0.75,
                   zorder=3, label=L('bước đang NẠP', 'charging step'))
        ax.scatter(soc[xa], y[xa], s=7, color=BLUE, linewidths=0, alpha=0.75,
                   zorder=3, label=L('bước đang XẢ', 'discharging step'))
        ax.axhline(dinh_muc, color=INK2, lw=0.9, ls=(0, (4, 2)), zorder=2)
        ax.annotate(L(f'định mức {dinh_muc:.0f} kW', f'rated {dinh_muc:.0f} kW'), (0.015, dinh_muc),
                    xytext=(0, 0.35), textcoords='offset fontsize', color=INK2, fontsize=7, ha='left')
        sp = dai_trong_o(soc, y)
        if sp:
            worst = max(sp, key=lambda x: x[1])
            m = (soc >= worst[0]) & (soc < worst[0] + 0.02)
            ax.plot([worst[0] + 0.01] * 2, [y[m].min(), y[m].max()], color='#4a3aa7',
                    lw=2.2, solid_capstyle='butt', zorder=4)
            trai = k == 1
            ax.annotate(L(f'cùng SoC,\nchênh {worst[1]:.0f} kW', f'same SoC,\n{worst[1]:.0f} kW apart'),
                        (worst[0] + (-0.005 if trai else 0.025), float(np.mean([y[m].min(), y[m].max()]))),
                        color='#4a3aa7', fontsize=7, va='center', ha='right' if trai else 'left',
                        fontweight='medium')
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        ax.set_xlim(0, 1)
        ax.set_ylim(bottom=0)
        ax.xaxis.set_major_formatter(fmt)
        ax.set_xlabel(L('Trạng thái tích trữ SoC (–)', 'State of charge SoC (–)'))
        ax.set_ylabel(nhan_y)
        ax.set_title(ten, loc='left', color=INK, pad=5)
        y0, y1 = ax.get_ylim()
        ax.set_ylim(y0, y1)
        ax.grid(False, axis='y')
        for t in ax.get_yticks():
            if y0 <= t <= y1 and abs(t - dinh_muc) > 10:
                ax.axhline(t, color=plt.rcParams['grid.color'], lw=plt.rcParams['grid.linewidth'], zorder=0.5)
    h, lab = axes[0].get_legend_handles_labels()
    h.append(Patch(facecolor=MUTED, alpha=0.13, lw=0))
    lab.append(L('ngoài dải SoC $[0{,}05;\\,0{,}95]$', 'outside SoC range $[0.05,\\,0.95]$'))
    axes[0].legend(h, lab, loc='upper left', bbox_to_anchor=(0.06, 1.0), handletextpad=0.4, labelspacing=0.25, fontsize=7)

    os.makedirs(os.path.dirname(OUT_PDF), exist_ok=True)
    fig.savefig(OUT_PDF)
    if prev := os.environ.get('FIG_PREVIEW'):
        fig.savefig(prev, dpi=150)
    plt.close(fig)
    return {'dai_xa': dai_trong_o(soc, p_dis), 'dai_nap': dai_trong_o(soc, p_chg)}


CAP_VI = r"""% Chen trong tai lieu da nap graphicx; manuscript/preamble.tex da dat graphicspath.
\begin{figure}[htbp]
  \centering
  \includegraphics[width=\textwidth]{fig_pphys_soc_vi.pdf}
  \caption{Trần công suất truyền nhiệt khả thi $P_{\mathrm{phys}}$ theo SoC, đo dọc một
  quỹ đạo vận hành thật (bộ điều khiển theo luật, ngày @DAY@, @N@ bước 120~s) chứ không
  phải quét tĩnh. (a) chiều xả, $\Delta T=T_{\mathrm{return}}-T_{\mathrm{hx}}$;
  (b) chiều nạp, $\Delta T=T_{\mathrm{hx}}-T_{\mathrm{chiller}}$. Màu phân biệt bước đang
  nạp và bước đang xả, nên sự tách đôi là tách theo \emph{lịch sử} nhiệt, không phải theo
  thiết kế thí nghiệm. Đường nét đứt là định mức thiết bị; vùng xám là ngoài dải vận hành
  $\mathrm{SoC}\in[0{,}05;0{,}95]$. Thanh dọc đánh dấu khoảng SoC rộng 0,02 có chênh lệch lớn
  nhất, @GX@~kW; trung vị chênh lệch trong một khoảng SoC là @MX@~kW, trên @BX@ khoảng.
  Hai chiều có cùng các giá trị này vì trong twin cả hai trần dùng chung $UA$ và $T_{\mathrm{hx}}$,
  nên tổng $P_{\mathrm{phys}}$ của hai chiều bằng $UA\,(T_{\mathrm{return}}-T_{\mathrm{chiller}})$, không đổi.
  Vì vậy SoC tổng không xác định duy nhất công suất khả thi, và mọi mô hình nội rút
  $P_{\mathrm{phys}}$ về hàm của riêng SoC đều sai có hệ thống.}
  \label{fig:pphys-soc}
\end{figure}

% Du lieu va ma nguon: generate_fig_pphys_soc_vi.py, provenance/fig_pphys_soc_vi_data.json.
% Day la mo phong twin day du, khong phai ket qua policy hay kiem chung CFD.
"""

CAP_EN = r"""% Insert in a document that loads graphicx; manuscript/preamble.tex sets graphicspath.
\begin{figure}[htbp]
  \centering
  \includegraphics[width=\textwidth]{fig_pphys_soc_en.pdf}
  \caption{Feasible heat-transfer power ceiling $P_{\mathrm{phys}}$ versus SoC, recorded along an
  actual operating trajectory (rule-based controller, day @DAY@, @N@ steps of 120~s) rather than a
  static sweep. (a) Discharge, $\Delta T=T_{\mathrm{return}}-T_{\mathrm{hx}}$;
  (b) charge, $\Delta T=T_{\mathrm{hx}}-T_{\mathrm{chiller}}$. Colour separates charging and
  discharging steps, so the split follows the thermal \emph{history}, not an experimental design.
  Dashed line: equipment rating; grey band: outside the operating range
  $\mathrm{SoC}\in[0.05,0.95]$. The vertical bar marks the 0.02-wide SoC bin with the largest
  spread, @GX@~kW; the median spread within a SoC bin is @MX@~kW, over @BX@ bins. Both directions
  share these values because in the twin both ceilings use the same $UA$ and $T_{\mathrm{hx}}$, so the
  sum of the two $P_{\mathrm{phys}}$ equals $UA\,(T_{\mathrm{return}}-T_{\mathrm{chiller}})$, which is constant.
  Total SoC therefore does not uniquely determine the feasible power, and any internal model that
  reduces $P_{\mathrm{phys}}$ to a function of SoC alone is systematically wrong.}
  \label{fig:pphys-soc}
\end{figure}

% Data and code: generate_fig_pphys_soc_vi.py (--lang en), provenance/fig_pphys_soc_vi_data.json.
% Full-twin simulation, not a policy result or CFD validation.
"""


def main():
    if '--mo-phong' in sys.argv:
        d = thu_thap()
    else:
        d = json.load(open(OUT_DATA, encoding='utf-8'))['traj']
    sp = ve(d)
    dx = [x[1] for x in sp['dai_xa']]
    dn = [x[1] for x in sp['dai_nap']]
    meta = {
        'day': d['day'], 'n_steps': len(d['soc']),
        'dai_xa_kW': {'median': float(np.median(dx)), 'max': float(max(dx)), 'n_bin': len(dx)},
        'dai_nap_kW': {'median': float(np.median(dn)), 'max': float(max(dn)), 'n_bin': len(dn)},
        'nguon': 'src/environment/pcm_env.py: PCMStorageEnv.P_phys_max',
    }
    if '--mo-phong' in sys.argv:
        json.dump({'meta': meta, 'traj': d}, open(OUT_DATA, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

    cap = L(CAP_VI, CAP_EN)
    for the, gt in (('@DAY@', f"{d['day']}"), ('@N@', f"{len(d['soc'])}"),
                    ('@GX@', f"{meta['dai_xa_kW']['max']:.0f}"),
                    ('@GN@', f"{meta['dai_nap_kW']['max']:.0f}"),
                    ('@MX@', f"{meta['dai_xa_kW']['median']:.0f}"),
                    ('@MN@', f"{meta['dai_nap_kW']['median']:.0f}"),
                    ('@BX@', f"{meta['dai_xa_kW']['n_bin']}"),
                    ('@BN@', f"{meta['dai_nap_kW']['n_bin']}")):
        cap = cap.replace(the, gt)
    open(OUT_CAP, 'w', encoding='utf-8').write(cap)
    print('->', os.path.normpath(OUT_PDF))
    print('->', os.path.normpath(OUT_CAP))


if __name__ == '__main__':
    main()
