"""HINH CHO TRUC VAT LY cua bai v1."""
import glob
import json
import os
import statistics as st

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from src.evaluate import RESULTS_DIR

FIG = os.path.join(RESULTS_DIR, 'physics_figures')
BLUE, ORANGE, AQUA, VIOLET = '#2a78d6', '#eb6834', '#1baf7a', '#4a3aa7'
INK, INK2, MUTED, AXIS, SURFACE = '#0b0b0b', '#52514e', '#898781', '#c3c2b7', '#fcfcfb'
MM = 1 / 25.4
NL = chr(10)
W2 = 190 * MM


def style():
    plt.rcParams.update({
        'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
        'font.family': 'DejaVu Sans', 'font.size': 7.5,
        'axes.labelsize': 7.5, 'axes.titlesize': 8.5, 'axes.titleweight': 'bold',
        'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
        'axes.edgecolor': AXIS, 'axes.linewidth': 0.6,
        'xtick.color': MUTED, 'ytick.color': MUTED,
        'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
        'text.color': INK, 'axes.labelcolor': INK2,
        'grid.color': AXIS, 'grid.linewidth': 0.4, 'grid.alpha': 0.5,
        'axes.grid': True, 'axes.axisbelow': True,
        'legend.frameon': False, 'lines.linewidth': 1.6, 'lines.markersize': 4.5,
        'savefig.dpi': 600, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
    })


def tidy(ax, xlab=None, ylab=None, title=None, grid='y'):
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.grid(axis=grid, linestyle='-')
    ax.grid(axis='x' if grid == 'y' else 'y', visible=False)
    if grid == 'both':
        ax.grid(True, linestyle='-')
    if xlab:
        ax.set_xlabel(xlab)
    if ylab:
        ax.set_ylabel(ylab)
    if title:
        ax.set_title(title, loc='left', color=INK, pad=6)


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(FIG, f'{name}.{ext}'))
    plt.close(fig)
    print(f"  {name}.png + .pdf")


def p1():
    d = json.load(open(os.path.join(RESULTS_DIR, 'pcm_model_comparison',
                                    'compare_pcm_models.json'), encoding='utf-8'))
    ref = d['reference']
    soc = np.asarray(ref['soc'])
    thx = np.asarray(ref['t_hx'])
    p1_ = np.asarray(ref['p_phys'])
    p4 = np.asarray(d['soc_only']['p_phys_pred'])
    p2 = np.asarray(d['dH_sign']['traj']['p_phys'])
    p3 = np.asarray(d['no_hysteresis']['traj']['p_phys'])

    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.5), constrained_layout=True)

    ax = axes[0]
    k = np.arange(len(soc))
    sc = ax.scatter(soc, thx, c=k, cmap='viridis', s=3.0, linewidths=0, zorder=3)
    cb = fig.colorbar(sc, ax=ax, pad=0.02, fraction=0.045)
    cb.set_label('thời điểm trong ngày (bước)', fontsize=6.5, color=INK2)
    cb.ax.tick_params(labelsize=6, color=MUTED)
    cb.outline.set_edgecolor(AXIS)
    order = np.argsort(soc)
    s_s, t_s = soc[order], thx[order]
    best, lo_b = 0.0, None
    for lo in np.arange(s_s.min(), s_s.max(), 0.02):
        m = (s_s >= lo) & (s_s < lo + 0.02)
        if m.sum() >= 2 and (t_s[m].max() - t_s[m].min()) > best:
            best, lo_b = t_s[m].max() - t_s[m].min(), lo
    if lo_b is not None:
        m = (s_s >= lo_b) & (s_s < lo_b + 0.02)
        ax.plot([lo_b + 0.01] * 2, [t_s[m].min(), t_s[m].max()], color=ORANGE, lw=2.0,
                solid_capstyle='butt', zorder=4)
        ax.annotate(f'cùng SoC,\nchênh {best:.1f} K', (lo_b + 0.025, np.mean(t_s[m])),
                    color=ORANGE, fontsize=6.8, va='center', fontweight='medium')
    tidy(ax, 'Trạng thái tích trữ SoC (–)', 'Nhiệt độ vùng trao đổi nhiệt $T_{hx}$ (°C)',
         'a  Cùng SoC, nhiều $T_{hx}$', grid='both')

    ax = axes[1]
    ax.plot(k, p1_, color=BLUE, lw=1.4, label='twin đầy đủ (chuẩn)', zorder=3)
    ax.plot(k, p4, color=ORANGE, lw=1.4, ls=(0, (4, 2)), label='hàm của riêng SoC', zorder=3)
    ax.annotate('twin đầy đủ', (len(k) - 1, p1_[-1]), xytext=(-0.4, 0.4),
                textcoords='offset fontsize', ha='right', color=BLUE, fontsize=6.8)
    ax.annotate('hàm của riêng SoC', (len(k) - 1, p4[-1]), xytext=(-0.4, -0.6),
                textcoords='offset fontsize', ha='right', color=ORANGE, fontsize=6.8)
    tidy(ax, 'Bước trong ngày', 'Trần công suất trao đổi nhiệt (kW)',
         'b  Mô hình rút gọn dự báo sai')

    ax = axes[2]
    f = os.path.join(RESULTS_DIR, 'pcm_model_comparison', 'compare_pcm_models_sweep.json')
    if os.path.exists(f):
        sw = json.load(open(f, encoding='utf-8'))
        combos = sw['to_hop']
        errs = [([c['soc_only']['rel_rmse_pct'] for c in combos],
                 'riêng SoC' + NL + '(mô hình nội MPC)', ORANGE),
                ([c['dH_sign']['rel_rmse_pct'] for c in combos], 'theo dấu $dH$', AQUA),
                ([c['no_hysteresis']['rel_rmse_pct'] for c in combos], 'bỏ trễ nhiệt', VIOLET)]
        n = len(combos)
        ylab = 'RMSE tương đối trần công suất (%)'
        title = f'c  Sai số trên {n} tổ hợp'
    else:
        errs = [(list(100 * np.abs(p4 - p1_) / np.mean(np.abs(p1_))),
                 'riêng SoC' + NL + '(mô hình nội MPC)', ORANGE),
                (list(100 * np.abs(p2 - p1_) / np.mean(np.abs(p1_))), 'theo dấu $dH$', AQUA),
                (list(100 * np.abs(p3 - p1_) / np.mean(np.abs(p1_))), 'bỏ trễ nhiệt', VIOLET)]
        ylab = '|sai số| tương đối (%)'
        title = 'c  Sai số của mô hình rút gọn'

    pos = np.arange(len(errs))
    bp = ax.boxplot([e for e, _l, _c in errs], positions=pos, widths=0.46, vert=True,
                    showfliers=False, patch_artist=True, zorder=3)
    for patch, (_e, _l, c) in zip(bp['boxes'], errs):
        patch.set_facecolor(c)
        patch.set_alpha(0.72)
        patch.set_linewidth(0)
    for el in ('medians', 'whiskers', 'caps'):
        for ln in bp[el]:
            ln.set_color(INK2)
            ln.set_linewidth(0.9)
    rng = np.random.default_rng(0)
    for i, (e, _l, c) in enumerate(errs):
        e = np.asarray(e, float)
        ax.scatter(i + rng.uniform(-0.13, 0.13, e.size), e, s=2.4, color=INK2,
                   alpha=0.45, linewidths=0, zorder=4)
    for i, (e, _l, c) in enumerate(errs):
        e = np.asarray(e, float)
        tv = f'{np.median(e):.2f}'.replace('.', ',')
        ax.annotate(f'trung vị{NL}{tv} %', (i, e.max()),
                    xytext=(0, 0.75), textcoords='offset fontsize', ha='center',
                    va='bottom', color=c, fontsize=6.4, fontweight='medium')
    ax.set_yscale('symlog', linthresh=0.01)
    ax.set_yticks([0, 0.01, 0.1, 1, 10, 100])
    ax.set_yticklabels(['0', '0,01', '0,1', '1', '10', '100'])
    ax.set_ylim(bottom=-0.002, top=600)
    ax.set_xticks(pos, [l for _e, l, _c in errs], fontsize=6.0)
    tidy(ax, None, ylab, title)
    save(fig, 'P1_history_dependence')


def p2():
    recs = []
    for f in glob.glob(os.path.join(RESULTS_DIR, 'sweep_deterministic', 'records', '*.json')):
        recs.append(json.load(open(f, encoding='utf-8')))
    if not recs:
        print("  [bo qua P2] chua co ban ghi quet tat dinh")
        return
    COL = {'RuleBased': BLUE, 'RuleBased-Spreading': AQUA, 'MPC': ORANGE, 'Idle': VIOLET}
    MK = {'RuleBased': 'o', 'RuleBased-Spreading': 's', 'MPC': '^', 'Idle': 'D'}

    def viol(r):
        return r['agg'].get('tes_violations', {}).get('mean', float('nan'))

    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.7), constrained_layout=True)

    ax = axes[0]
    for ctrl in COL:
        rs = [r for r in recs if r['controller'] == ctrl]
        if not rs:
            continue
        ax.scatter([viol(r) for r in rs], [r['saving_pct'] for r in rs], s=24, marker=MK[ctrl],
                   color=COL[ctrl], linewidths=0, alpha=0.8, zorder=3)
    ax.annotate('mỗi điểm = một (bộ điều khiển × điều kiện vật lý); ký hiệu như chú giải panel b',
                (0.0, -0.26), xycoords='axes fraction', ha='left', va='top',
                color=MUTED, fontsize=6.0)
    ax.axhline(0, color=MUTED, lw=0.7, zorder=1)
    ax.margins(x=0.26)
    ax.set_xlim(left=-14)
    tidy(ax, 'Vi phạm trần truyền nhiệt (lần/ngày)', 'Tiết kiệm so với không TES (%)',
         'a  Rẻ hơn nhờ vi phạm nhiều hơn', grid='both')

    ax = axes[1]
    conds = ['nominal', 'h_eff_x0.5', 'h_eff_x2', 'load_110', 'overload_130']
    lab = ['danh định', '$h_{eff}$ ×0,5', '$h_{eff}$ ×2', 'tải ×1,1', 'tải ×1,3']
    xs = np.arange(len(conds))
    for x in xs:
        ax.axvline(x, color=AXIS, lw=0.5, alpha=0.6, zorder=1)
    for j, ctrl in enumerate(COL):
        y = []
        for c in conds:
            r = [x for x in recs if x['controller'] == ctrl and x['condition'] == c]
            y.append(viol(r[0]) if r else np.nan)
        if np.all(np.isnan(y)):
            continue
        off = (j - 1.5) * 0.14
        ax.scatter(xs + off, y, s=30, marker=MK[ctrl], color=COL[ctrl], linewidths=0,
                   zorder=3, label=ctrl)
    ax.set_xticks(xs, lab, fontsize=6.4)
    ax.set_xlim(-0.5, len(conds) - 0.5)
    ax.legend(loc='upper center', ncol=2, handlelength=1.0, borderpad=0.2,
              labelspacing=0.25, columnspacing=1.0, handletextpad=0.4, fontsize=6.4)
    ax.margins(y=0.30)
    ax.set_ylim(bottom=-9)
    tidy(ax, None, 'Vi phạm trần truyền nhiệt (lần/ngày)', 'b  Các trục CÓ hiệu lực')
    ax.annotate('Trục $T_{nuc}$ bị bỏ khỏi hình: biên độ đúng 0,00 trên cả 6 mức — tham số TRƠ'
                + NL +
                'trong chế độ vận hành này, KHÔNG phải bộ điều khiển bền vững (NHẬT KÝ 77)',
                (0.0, -0.26), xycoords='axes fraction', fontsize=6.0, color=MUTED,
                va='top', ha='left')
    save(fig, 'P2_controller_tradeoff')


def p3():
    f = os.path.join(RESULTS_DIR, 'exp4_robustness', 'exp4_final.json')
    if not os.path.exists(f):
        print("  [bo qua P3] chua co exp4_final.json")
        return
    d = json.load(open(f, encoding='utf-8')).get('nhom_N')
    if not d:
        print("  [bo qua P3] exp4_final.json chua co nhom N")
        return
    T = [0.0, -0.5, -1.0, -1.5, -2.0, -2.5]
    CONDS = [f'T_nuc_{t:+.1f}'.replace('.', 'p') for t in T]
    CELLS = {'rl_thuan': ('RL thuần', BLUE), 'reward_only': ('Phạt mềm', ORANGE),
             'projection_only': ('Chiếu cứng', AQUA), 'pcrl_full': ('Cả hai', VIOLET)}
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.5), constrained_layout=True)
    for ax, key, ylab, title in (
            (axes[0], 'n_nucleation_self', 'Tự kết tinh (lần/ngày)', 'a  Cơ chế ĐỔI mạnh'),
            (axes[1], 'n_nucleation_neighbor', 'Gieo mầm từ nút kề (lần/ngày)',
             'b  và chuyển sang gieo mầm'),
            (axes[2], 'unmet_kWh', 'Thiếu lạnh (kWh/ngày)', 'c  nhưng điều khiển KHÔNG đổi')):
        ends = []
        for cell, (lab, col) in CELLS.items():
            y = [d.get(f'{c}|{cell}|{key}') for c in CONDS]
            if any(v is None for v in y):
                continue
            ax.plot(T, y, 'o-', color=col, label=lab, zorder=3)
            ends.append([y[-1], lab, col])
        rng = (max(e[0] for e in ends) - min(e[0] for e in ends)) or 1.0
        ends.sort(key=lambda e: e[0])
        for i in range(1, len(ends)):
            if ends[i][0] - ends[i - 1][0] < 0.135 * rng:
                ends[i][0] = ends[i - 1][0] + 0.135 * rng
        for yv, lab, col in ends:
            ax.annotate(lab, (T[-1], yv), xytext=(0.35, 0), textcoords='offset fontsize',
                        va='center', color=col, fontsize=6.6, fontweight='medium')
        ax.invert_xaxis()
        ax.margins(x=0.30)
        if key == 'unmet_kWh':
            ax.set_ylim(bottom=0.0)
        tidy(ax, 'Ngưỡng tạo mầm $T_{nuc}$ (°C)', ylab, title)
    save(fig, 'P3_tnuc_sensitivity')


def p4():
    f = os.path.join(RESULTS_DIR, 'a5_nist_anchor', 'a5_nist_anchor.json')
    if not os.path.exists(f):
        print("  [bo qua P4] chua co a5_nist_anchor.json")
        return
    d = json.load(open(f, encoding='utf-8'))
    C = d['cases']
    names = ['danh_dinh_0', 'NIST_-1.6', 'NIST_-2.3', 'NIST_-2.6']
    tn = [0.0, -1.6, -2.3, -2.6]
    fig, axes = plt.subplots(1, 2, figsize=(W2 * 0.72, 2.5), constrained_layout=True)

    ax = axes[0]
    for suff, lab, col, mk in (('tu_0pct', 'bể TAN HẾT (NIST 20/10)', BLUE, 'o'),
                               ('tu_36pct', 'bể CÒN ĐÁ (NIST 25/10)', ORANGE, 's')):
        y = [C[f'twin_{n}_{suff}']['analysis']['supercool_max_K'] for n in names]
        ax.plot(tn, y, mk + '-', color=col, label=lab, zorder=3)
        ax.annotate(lab, (tn[-1], y[-1]), xytext=(0.35, 0), textcoords='offset fontsize',
                    va='center', color=col, fontsize=6.6, fontweight='medium')
    ax.set_xlim(0.25, -3.05)
    ax.margins(y=0.22)
    ax.set_ylim(bottom=-0.13)
    ax.annotate('Ở cấu hình danh định $T_{nuc}=0$: tạo mầm vẫn xảy ra, nhưng ĐÚNG tại 0 °C\n'
                '— nên không tồn tại cửa sổ quá lạnh nào. Đúng theo cấu tạo, không phải mô hình sai.',
                (0.0, -0.30), xycoords='axes fraction', va='top', ha='left',
                color=MUTED, fontsize=6.0)
    tidy(ax, 'Ngưỡng tạo mầm $T_{nuc}$ (°C)', 'Độ sâu quá lạnh (K)',
         'a  Quá lạnh chỉ khi bể tan hết')

    ax = axes[1]
    w = 0.36
    xs = np.arange(len(names))
    for i, (suff, lab, col) in enumerate((('tu_0pct', 'bể TAN HẾT', BLUE),
                                          ('tu_36pct', 'bể CÒN ĐÁ (= 0 ở mọi mức)', ORANGE))):
        y = [C[f'twin_{n}_{suff}']['analysis']['n_self_total'] for n in names]
        ax.bar(xs + (i - 0.5) * w, y, w * 0.88, color=col, linewidth=0, label=lab, zorder=3)
    ax.set_xticks(xs, [f'{t:+.1f}'.replace('+0.0', '0,0').replace('-', '−') for t in tn],
                  fontsize=6.8)
    ax.legend(loc='upper left', handlelength=1.2, borderpad=0.2, labelspacing=0.25)
    tidy(ax, 'Ngưỡng tạo mầm $T_{nuc}$ (°C)', 'Số lần TỰ kết tinh',
         'b  Còn đá thì không cần tự kết tinh')
    save(fig, 'P4_nist_anchor')


def main():
    style()
    print(f"Ve hinh truc vat ly -> {FIG}")
    p1()
    p2()
    p3()
    p4()


if __name__ == '__main__':
    main()
