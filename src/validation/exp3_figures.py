"""HINH CHO EXP3 — ve theo DUNG thu tu lexicographic (chot."""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from src.evaluate import RESULTS_DIR

OUT = os.path.join(RESULTS_DIR, 'exp3_data_efficiency')
FIG = os.path.join(OUT, 'figures')
SRC = os.path.join(OUT, 'exp3_final.json')

BR = ['pcrl', 'surrogate', 'reward_only', 'pure_rl']
LABEL = {'pcrl': 'PCRL (physics + projection)', 'surrogate': 'LSTM surrogate + projection',
         'reward_only': 'Physics penalty only', 'pure_rl': 'Plain RL'}
SHORT = {'pcrl': 'PCRL', 'surrogate': 'LSTM+proj', 'reward_only': 'Physics only',
         'pure_rl': 'Plain RL'}
COLOR = {'pcrl': '#2a78d6', 'surrogate': '#eb6834',
         'reward_only': '#1baf7a', 'pure_rl': '#4a3aa7'}
PROJ = ('pcrl', 'surrogate')

INK = '#0b0b0b'
INK2 = '#52514e'
MUTED = '#898781'
AXIS = '#c3c2b7'
SURFACE = '#fcfcfb'

MM = 1 / 25.4
W2 = 190 * MM


def bl(v):
    """Nhan ngan sach. 12 500 phai doc la '12.5k' — `v // 1000` lam mat phan thap phan va."""
    k = v / 1000.0
    return f'{k:g}k'


def shared_legend(fig, branches=BR):
    """Legend DUNG CHUNG cho ca hinh, dat DUOI — khong bao gio dat trong panel, vi o do no."""
    h = [plt.Line2D([], [], color=COLOR[b], lw=1.8, marker='o', markersize=4)
         for b in branches]
    fig.legend(h, [LABEL[b] for b in branches], loc='outside lower center',
               ncol=len(branches), handlelength=1.4, borderpad=0.2, columnspacing=1.6)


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


def tidy(ax, xlab=None, ylab=None, title=None, grid_axis='y'):
    """Luoi va truc THU VE: hairline, lien net (khong dashed), bo gai tren/phai."""
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.grid(axis=grid_axis, linestyle='-')
    ax.grid(axis='x' if grid_axis == 'y' else 'y', visible=False)
    if xlab:
        ax.set_xlabel(xlab)
    if ylab:
        ax.set_ylabel(ylab)
    if title:
        ax.set_title(title, loc='left', color=INK, pad=6)


def direct_label(ax, x, y, text, color, dx=0.08, va='center', ha='left', size=6.8):
    """QUY TAC RELIEF: nhan truc tiep — bat buoc voi 4 series, va bat buoc cho slot aqua."""
    ax.annotate(text, (x, y), xytext=(dx, 0), textcoords='offset fontsize',
                color=color, fontsize=size, va=va, ha=ha, fontweight='medium',
                clip_on=False)


def load():
    with open(SRC, encoding='utf-8') as f:
        return json.load(f)


def budgets(d):
    return sorted({int(k.split('|')[1]) for k in d['buoc1_dich_vu']})


def fig1(d, B):
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.45), constrained_layout=True)
    x = np.arange(len(B))

    ax = axes[0]
    for b in BR:
        y = [d['buoc1_dich_vu'][f'{b}|{v}']['median'] for v in B]
        ax.plot(x, y, 'o-', color=COLOR[b], label=LABEL[b], zorder=3)
    ax.axhline(0.5, color=MUTED, lw=0.8, zorder=1)
    ax.annotate('service threshold 0.5 kWh/day', (len(B) - 1, 0.5), xytext=(-0.2, 0.35),
                textcoords='offset fontsize', color=MUTED, fontsize=6.5, ha='right')
    direct_label(ax, 0.05, d['buoc1_dich_vu'][f'pcrl|{B[0]}']['median'], 'PCRL',
                 COLOR['pcrl'], dx=0.3, va='bottom')
    direct_label(ax, 0.05, d['buoc1_dich_vu'][f'surrogate|{B[0]}']['median'], 'LSTM+proj',
                 COLOR['surrogate'], dx=0.3, va='bottom')
    direct_label(ax, 2.1, 0.0, 'no projection (both at 0)', COLOR['reward_only'],
                 dx=0, va='bottom')
    ax.set_ylim(-0.08, None)
    tidy(ax, 'Twin interaction budget (steps)', 'Unmet cooling, median (kWh/day)',
         'a  Service level')
    ax.set_xticks(x, [bl(v) for v in B])

    ax = axes[1]
    w = 0.2
    for i, b in enumerate(BR):
        y = [d['buoc1_dich_vu'][f'{b}|{v}']['reliability'] * 100 for v in B]
        ax.bar(x + (i - 1.5) * w, y, w * 0.86, color=COLOR[b], label=LABEL[b],
               linewidth=0, zorder=3)
    tidy(ax, 'Twin interaction budget (steps)', 'Runs meeting threshold (%)',
         'b  Service reliability')
    ax.set_xticks(x, [bl(v) for v in B])
    ax.set_ylim(0, 108)

    ax = axes[2]
    m = [d['buoc1_contrast_dich_vu'][str(v)]['mean'] for v in B]
    lo = [d['buoc1_contrast_dich_vu'][str(v)]['ci95'][0] for v in B]
    hi = [d['buoc1_contrast_dich_vu'][str(v)]['ci95'][1] for v in B]
    ax.axhline(0, color=AXIS, lw=0.8, zorder=1)
    ax.errorbar(x, m, yerr=[np.array(m) - np.array(lo), np.array(hi) - np.array(m)],
                fmt='o-', color=COLOR['pcrl'], ecolor=COLOR['pcrl'], elinewidth=1.2,
                capsize=2.5, zorder=3)
    for i, v in enumerate(B):
        if lo[i] > 0:
            ax.annotate('*', (x[i], hi[i]), xytext=(0, 0.25), textcoords='offset fontsize',
                        ha='center', color=INK2, fontsize=9)
    tidy(ax, 'Twin interaction budget (steps)',
         'Δ unmet, PCRL − physics only (kWh/day)', 'c  Effect of projection on service')
    ax.set_xticks(x, [bl(v) for v in B])
    ax.annotate('* CI95 excludes 0\n(descriptive, raw p)', (0.98, 0.94), xycoords='axes fraction',
                ha='right', va='top', color=MUTED, fontsize=6.3)

    shared_legend(fig)
    save(fig, 'fig1_service')


def fig2(d, B):
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.55), constrained_layout=True)
    x = np.arange(len(B))

    ax = axes[0]
    for b in BR:
        y = [d['buoc2_kha_thi'][f'{b}|{v}']['soc_oob_integral'] for v in B]
        ax.plot(x, y, 'o-', color=COLOR[b], label=LABEL[b], zorder=3)
    direct_label(ax, len(B) - 1, d['buoc2_kha_thi'][f'pure_rl|{B[-1]}']['soc_oob_integral'],
                 'Plain RL', COLOR['pure_rl'], dx=-0.4, ha='right', va='bottom')
    direct_label(ax, len(B) - 1, d['buoc2_kha_thi'][f'reward_only|{B[-1]}']['soc_oob_integral'],
                 'Physics only', COLOR['reward_only'], dx=-0.4, ha='right', va='top')
    direct_label(ax, 0.85, 0.0, 'with projection: 78–400× lower', COLOR['pcrl'],
                 dx=0, va='bottom', size=6.5)
    ax.set_ylim(-0.055, None)
    tidy(ax, 'Twin interaction budget (steps)', 'SoC out-of-bounds integral',
         'a  SoC feasibility')
    ax.set_xticks(x, [bl(v) for v in B])

    ax = axes[1]
    w = 0.2
    for i, b in enumerate(BR):
        y = [d['buoc2_kha_thi'][f'{b}|{v}']['tes_violations_median'] for v in B]
        ax.bar(x + (i - 1.5) * w, y, w * 0.86, color=COLOR[b], label=LABEL[b],
               linewidth=0, zorder=3)
    top = max(d['buoc2_kha_thi'][f'{b}|{v}']['tes_violations_median']
              for b in BR for v in B)
    ax.set_ylim(0, top * 1.32)
    ax.annotate('both projection branches: 0 at every budget\n(100/100 checkpoints)',
                (0.5, 0.99), xycoords='axes fraction', ha='center', va='top',
                color=INK2, fontsize=6.5)
    tidy(ax, 'Twin interaction budget (steps)', 'Ceiling violations (per day)',
         'b  Heat-transfer feasibility')
    ax.set_xticks(x, [bl(v) for v in B])

    ax = axes[2]
    m = [d['buoc2_contrast_tes'][str(v)]['mean'] for v in B]
    lo = [d['buoc2_contrast_tes'][str(v)]['ci95'][0] for v in B]
    hi = [d['buoc2_contrast_tes'][str(v)]['ci95'][1] for v in B]
    ax.axhline(0, color=AXIS, lw=0.8, zorder=1)
    ax.errorbar(x, m, yerr=[np.array(m) - np.array(lo), np.array(hi) - np.array(m)],
                fmt='o-', color=COLOR['pcrl'], ecolor=COLOR['pcrl'], elinewidth=1.2,
                capsize=2.5, zorder=3)
    tidy(ax, 'Twin interaction budget (steps)',
         'Δ violations (per day)', 'c  Effect of projection on ceiling')
    ax.set_xticks(x, [bl(v) for v in B])
    ax.annotate('CI95 excludes 0 at every budget\n(descriptive, raw p)',
                (0.5, 0.04), xycoords='axes fraction', ha='center', va='bottom',
                color=MUTED, fontsize=6.3)

    shared_legend(fig)
    save(fig, 'fig2_feasibility')


def fig3(d, B):
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.45), constrained_layout=True)
    x = np.arange(len(B))
    g = d['buoc3_policy_tu_hoc']['theo_ngan_sach']

    ax = axes[0]
    for b in PROJ:
        raw = [g[f'{b}|{v}']['a_raw_std'] for v in B]
        eff = [g[f'{b}|{v}']['a_eff_std'] for v in B]
        ax.plot(x, raw, 'o-', color=COLOR[b], zorder=3)
        ax.plot(x, eff, 'o--', color=COLOR[b], alpha=0.55, zorder=3)
    direct_label(ax, len(B) - 1, g[f'pcrl|{B[-1]}']['a_raw_std'], 'proposed', COLOR['pcrl'],
                 dx=-0.4, ha='right', va='bottom')
    direct_label(ax, len(B) - 1, g[f'pcrl|{B[-1]}']['a_eff_std'], 'executed', COLOR['pcrl'],
                 dx=-0.4, ha='right', va='top')
    tidy(ax, 'Twin interaction budget (steps)', 'Action spread (SD)',
         'a  Proposed vs executed action')
    ax.annotate('solid: proposed by policy\ndashed: executed after projection',
                (0.03, 0.97), xycoords='axes fraction', va='top', color=MUTED, fontsize=6.3)
    ax.set_xticks(x, [bl(v) for v in B])

    ax = axes[1]
    for b in PROJ:
        y = [g[f'{b}|{v}']['proj_frac'] * 100 for v in B]
        ax.plot(x, y, 'o-', color=COLOR[b], label=LABEL[b], zorder=3)
        direct_label(ax, len(B) - 1, y[-1], SHORT[b], COLOR[b], dx=-0.4, ha='right',
                     va='bottom' if b == 'pcrl' else 'top')
    tidy(ax, 'Twin interaction budget (steps)', 'Steps clipped by projection (%)',
         'b  Intervention rate')
    ax.margins(x=0.06)
    ax.set_xticks(x, [bl(v) for v in B])
    ax.set_ylim(0, None)

    ax = axes[2]
    for b in PROJ:
        y = [g[f'{b}|{v}']['proj_mean_abs'] for v in B]
        ax.plot(x, y, 'o-', color=COLOR[b], zorder=3)
        direct_label(ax, len(B) - 1, y[-1], SHORT[b], COLOR[b], dx=-0.4, ha='right',
                     va='bottom' if b == 'pcrl' else 'top')
    tidy(ax, 'Twin interaction budget (steps)', 'Mean |proposed − executed|',
         'c  Intervention magnitude rises')
    ax.margins(x=0.06)
    ax.set_xticks(x, [bl(v) for v in B])
    t = d['buoc3_policy_tu_hoc']['xu_huong']['pcrl|proj_mean_abs']
    ax.annotate(f"PCRL 12.5k→200k: {t['mean']:+.3f}\nCI95 [{t['ci95'][0]:+.3f}, "
                f"{t['ci95'][1]:+.3f}], falls in {t['n_decrease']}/10 seeds",
                (0.03, 0.95), xycoords='axes fraction', va='top', color=INK2, fontsize=6.3)
    shared_legend(fig, PROJ)
    save(fig, 'fig3_policy')


def fig4(d, B):
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.55), constrained_layout=True)
    x = np.arange(len(B))
    ref = d['buoc4_kinh_te']['reference_marks']
    curve = d['buoc4_kinh_te']['curve']

    ax = axes[0]
    ax.axhline(ref['idle_pct'], color=MUTED, lw=0.8, zorder=1)
    for i, b in enumerate(BR):
        y = np.array([curve[str(v)][b]['mean'] for v in B])
        sd = np.array([curve[str(v)][b]['sd'] for v in B])
        xo = x + (i - 1.5) * 0.11
        ax.errorbar(xo, y, yerr=sd, fmt='o-', color=COLOR[b], ecolor=COLOR[b],
                    elinewidth=0.9, capsize=1.8, label=LABEL[b], zorder=3)
        if not curve[str(B[0])][b]['eligible']:
            ax.annotate('†', (xo[0], y[0]), xytext=(-0.85, -0.2),
                        textcoords='offset fontsize', color=INK2, fontsize=9)
    tidy(ax, 'Twin interaction budget (steps)', 'Cost saving vs no-TES (%)',
         'a  Learning curve')
    ax.set_xticks(x, [bl(v) for v in B])
    ax.annotate('† median unmet above threshold:\nnot eligible for economic ranking',
                (0.03, 0.05), xycoords='axes fraction', va='bottom', color=MUTED, fontsize=6.3)

    ax = axes[1]
    a = d['buoc4_kinh_te']['aulc']
    yv = [a[b]['mean'] for b in BR]
    ev = [a[b]['sd'] / np.sqrt(10) for b in BR]
    ax.axhline(0, color=AXIS, lw=0.8, zorder=1)
    ax.axhline(ref['idle_pct'], color=MUTED, lw=0.8, ls=(0, (4, 3)), zorder=1)
    ax.bar(np.arange(4), yv, 0.55, yerr=ev, color=[COLOR[b] for b in BR], linewidth=0,
           error_kw=dict(ecolor=INK2, elinewidth=0.9, capsize=2.5), zorder=3)
    ax.annotate('do-nothing', (3.45, ref['idle_pct']), ha='right', va='bottom',
                color=MUTED, fontsize=6.3)
    tidy(ax, None, 'AULC of cost saving (%)', 'b  Data efficiency (± SE)')
    ax.set_xticks(np.arange(4), [SHORT[b] for b in BR], rotation=22, ha='right',
                  rotation_mode='anchor')

    ax = axes[2]
    con = d['buoc4_kinh_te']['contrasts']
    names = ['D_source', 'D_projection', 'vs_pure_rl']
    disp = ['Physics vs LSTM\n(primary)', 'Projection on/off\n(primary)',
            'Full vs plain RL\n(secondary, exploratory)']
    yy = np.arange(len(names))[::-1]
    ax.axvline(0, color=AXIS, lw=0.8, zorder=1)
    for yi, n in zip(yy, names):
        c = con[n]
        lo, hi = c['ci95']
        col = COLOR['pcrl'] if n in ('D_source', 'D_projection') else MUTED
        ax.plot([lo, hi], [yi, yi], color=col, lw=1.6, solid_capstyle='round', zorder=3)
        ax.plot([c['mean']], [yi], 'o', color=col, zorder=4)
        tag = (f"Holm p = {c['p_holm']:.2f}" if 'p_holm' in c
               else f"raw p = {c['p_raw']:.4f}")
        ax.annotate(tag, (hi, yi), xytext=(0.4, 0), textcoords='offset fontsize',
                    va='center', color=INK2, fontsize=6.3)
    ax.set_yticks(yy, disp)
    ax.set_ylim(-0.6, len(names) - 0.4)
    tidy(ax, 'Δ AULC (percentage points)', None, 'c  Paired contrasts',
         grid_axis='x')
    ax.margins(x=0.22)
    shared_legend(fig)
    save(fig, 'fig4_economics')


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    for ext in ('png', 'pdf'):
        p = os.path.join(FIG, f'{name}.{ext}')
        fig.savefig(p)
    plt.close(fig)
    print(f"  {name}.png + .pdf")


def main():
    style()
    d = load()
    B = budgets(d)
    print(f"Ve 4 hinh theo thu tu LEXICOGRAPHIC -> {FIG}")
    fig1(d, B)
    fig2(d, B)
    fig3(d, B)
    fig4(d, B)
    print("\nThu tu trong phan Results PHAI theo dung thu tu nay: dich vu -> kha thi -> "
          "policy -> kinh te.")


if __name__ == '__main__':
    main()
