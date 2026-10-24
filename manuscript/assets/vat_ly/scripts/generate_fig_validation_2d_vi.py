"""Recompute the 12 Fluent-main comparisons and produce a paper figure."""
import hashlib
import json
import os
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import ScalarFormatter
import numpy as np

LANG = 'en' if '--lang' in sys.argv and sys.argv[sys.argv.index('--lang')+1] == 'en' else 'vi'
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from src.validation.fluent_case import (twin_reference, list_snapshots, collapse_y,
    read_fluent_snapshot, front_from_wall, T_NEUMANN_VALID, LENGTH, N_NODES, DT, T_INIT, T_WALL)
from src.validation.compare_ansys import compare_run
from src.validate_stefan import stefan_lambda_two_phase
from src.digital_twin.pcm_model import PCMModel

RUN = ROOT / 'data/ansys/main'
OUT = ROOT / f'manuscript/assets/vat_ly/plots/fig_validation_2d_{LANG}.pdf'
DATA = ROOT / 'manuscript/assets/vat_ly/provenance/fig_validation_2d_vi_data.json'


def L(vi, en):
    return en if LANG == 'en' else vi


def dec(s):
    return s if LANG == 'en' else s.replace('.', ',')


def time_axis(ax):
    ax.set_xscale('log')
    ax.set_xlim(22, 2100)
    ax.set_xticks([25, 100, 300, 900, 1800])
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.minorticks_off()
    ax.set_xlabel('$t$ (s)')


def main():
    paths = list_snapshots(str(RUN))
    assert len(paths) == 12, 'Expected the complete 12-snapshot Fluent main case'
    twin = twin_reference()
    report = compare_run(str(RUN), twin, label='main')
    rows = report['rows']
    t = np.array([r['t'] for r in rows])
    front = np.abs([r['front_err_pct'] for r in rows])
    rmse = np.array([r['rmse_T_C'] for r in rows])
    imbalance = np.array([r['imbalance_pct'] for r in rows])
    assert np.isfinite(np.r_[front, rmse, imbalance]).all()
    old = json.loads((ROOT / 'results/validation_fluent/main/compare.json').read_text(encoding='utf-8'))
    assert [r['t'] for r in old['rows']] == t.tolist()
    for new, previous in zip(rows, old['rows']):
        for key in ['front_twin_mm', 'front_fluent_mm', 'front_err_pct', 'rmse_T_C', 'imbalance_pct']:
            assert np.isclose(new[key], previous[key], rtol=1e-6, atol=1e-8), (new['t'], key)
    valid = [r for r in rows if r['neumann_valid']]
    stats = {
        'front_abs_mean_pct': float(front.mean()), 'front_abs_max_pct': float(front.max()),
        'temperature_rmse_mean_C': float(rmse.mean()), 'temperature_rmse_max_C': float(rmse.max()),
        'fluent_energy_imbalance_max_pct': float(imbalance.max()),
        'twin_neumann_front_abs_mean_pct': float(np.mean([
            abs(r['front_twin_mm']/r['front_neumann_mm']-1)*100 for r in valid])),
        'neumann_valid_to_s': T_NEUMANN_VALID,
    }
    selected = [25., 200., 600., 1800.]
    profiles = {tt: collapse_y(read_fluent_snapshot(paths[tt])) for tt in selected}

    RL_N, RL_DT = 30, 120.0
    rl_marks = [RL_DT*k for k in range(1, int(round(t.max()/RL_DT))+1)]
    rl = twin_reference(dt=RL_DT, n_nodes=RL_N, marks=rl_marks)
    rl_t = np.array(rl_marks)
    rl_front = np.array([front_from_wall(rl[m]['x'], rl[m]['f'], x_wall=rl[m]['x_wall'])*1000
                         for m in rl_marks])
    fluent_front = {r['t']: r['front_fluent_mm'] for r in rows}
    rl_rows = []
    for m, fr in zip(rl_marks, rl_front):
        if m not in fluent_front:
            continue
        fl = collapse_y(read_fluent_snapshot(paths[m]))
        T_i = np.interp(fl['x'], rl[m]['x'], rl[m]['T_C'])
        rl_rows.append({'t': m, 'front_rl_mm': float(fr), 'front_fluent_mm': fluent_front[m],
                        'front_err_pct': float(100*abs(fluent_front[m]-fr)/fr),
                        'front_err_mm': float(abs(fluent_front[m]-fr)),
                        'rmse_T_C': float(np.sqrt(np.mean((T_i-fl['T_C'])**2)))})
    assert [r['t'] for r in rl_rows] == [600., 1200., 1800.]
    stats.update(rl_config={'N_nodes': RL_N, 'dt_s': RL_DT, 'half_cell_mm': LENGTH/RL_N/2*1000,
                            'rows': rl_rows,
                            'front_abs_max_pct': max(r['front_err_pct'] for r in rl_rows),
                            'front_abs_max_mm': max(r['front_err_mm'] for r in rl_rows),
                            'temperature_rmse_max_C': max(r['rmse_T_C'] for r in rl_rows)})
    inputs = list(paths.values()) + [str(RUN/'wall_hx_heat_rate.out')]
    sources = ['src/validation/fluent_case.py', 'src/validation/compare_ansys.py',
               'src/validate_stefan.py', 'src/digital_twin/pcm_model.py',
               'src/digital_twin/hysteresis.py']
    inputs += [str(ROOT/p) for p in sources]
    report.update(summary=stats, source_sha256={
        str(Path(p).relative_to(ROOT)): hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in inputs},
        convention={
            'front': 'f_liquid=0.5; distance from each solver cold wall',
            'fluent_wall_m': LENGTH, 'twin_effective_wall_m': LENGTH-LENGTH/N_NODES/2,
            'temperature': 'same physical x; Fluent averaged across y; twin interpolated at Fluent x',
            'energy': 'Fluent wall heat integral versus Fluent domain enthalpy change; not twin energy residual',
            'N_nodes': N_NODES, 'dt_s': DT, 'T_init_C': T_INIT, 'T_wall_C': T_WALL,
        }, profiles={str(tt): {'fluent': profiles[tt], 'twin': twin[tt]} for tt in selected})
    if LANG == 'vi':
        DATA.write_text(json.dumps(report, ensure_ascii=False, indent=2,
            default=lambda obj: obj.tolist() if isinstance(obj, np.ndarray) else float(obj)), encoding='utf-8')

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42,
                         'font.size': 8, 'axes.titlesize': 9, 'axes.linewidth': .6,
                         'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5})
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.25))
    fig.subplots_adjust(left=.10, right=.98, top=.94, bottom=.11, hspace=.48, wspace=.30)
    for ax in axes.flat:
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(alpha=.2, lw=.5)
        ax.tick_params(width=.6, length=3)
    ax = axes[0, 0]
    ax.plot(t, [r['front_twin_mm'] for r in rows], color='#0072B2', lw=1.5,
            label=L('Twin 1D (100 nút, 0,25 s)', '1D twin (100 nodes, 0.25 s)'))
    ok = np.isfinite(rl_front) & (rl_front > 0)
    ax.plot(rl_t[ok], rl_front[ok], color='#009E73', ls='none', marker='s', ms=3.2,
            mfc='white', mew=.9, label=L('Twin 1D cấu hình RL (30 nút, 120 s)', '1D twin, RL setting (30 nodes, 120 s)'))
    ax.plot(t, [r['front_fluent_mm'] for r in rows], color='#D55E00', ls='none',
            marker='o', ms=4, mfc='none', mew=.9, label='Fluent 2D')
    model = PCMModel(material='water')
    alpha = model.k_s/(model.rho_s*model.cp_s)
    lam = stefan_lambda_two_phase(model)
    ta = np.geomspace(25, T_NEUMANN_VALID, 160)
    ax.plot(ta, 2*lam*np.sqrt(alpha*ta)*1000, color='.25', ls='--', lw=1.2,
            label=r'Neumann ($t\leq240$ s)')
    time_axis(ax)
    ax.set(ylabel='$s(t)$ (mm)', ylim=(0, 12))
    ax.legend(frameon=False, loc='upper left', fontsize=7)

    ax = axes[0, 1]
    colors = ['#0072B2', '#D55E00', '#009E73', '#7C5194']
    styles = ['-', '--', '-.', ':']
    handles = []
    for tt, color, style in zip(selected, colors, styles):
        tw, fl = twin[tt], profiles[tt]
        ax.plot(tw['x']*1000, tw['T_C'], color=color, ls=style, lw=1.2)
        ax.plot(fl['x']*1000, fl['T_C'], ls='none', color=color, marker='o',
                ms=2.7, mfc='none', mew=.7, markevery=8)
        handles.append(Line2D([0], [0], color=color, ls=style, label=f'{int(tt)} s'))
    ax.set(xlim=(0, 25), ylim=(-5.4, 1.6), xticks=[0, 5, 10, 15, 20, 25],
           xlabel='$x$ (mm)', ylabel='$T$ (°C)')
    ax.legend(handles=handles, loc='lower left', frameon=False, fontsize=7.2, ncol=2,
              columnspacing=.8, handlelength=2.0)
    ax.text(.04, .60, L('Đường: twin 1D; ○: Fluent 2D', 'Lines: 1D twin; ○: Fluent 2D'), transform=ax.transAxes, fontsize=7)

    ax = axes[1, 0]
    ax.plot(t, front, color='#0072B2', marker='o', ms=3, lw=1.2,
            label=L('Sai số mặt pha |εs| (100 nút)', 'Front error |εs| (100 nodes)'))
    ax.plot(t, imbalance, color='#D55E00', ls='--', marker='s', ms=3, mfc='white',
            lw=1.2, label=L('Mất cân bằng năng lượng (Fluent)', 'Energy imbalance (Fluent)'))
    ax.plot([r['t'] for r in rl_rows], [r['front_err_pct'] for r in rl_rows], color='#009E73',
            ls='none', marker='s', ms=3.6, mfc='white', mew=.9,
            label=L('Sai số mặt pha, cấu hình RL', 'Front error, RL setting'))
    time_axis(ax)
    ax.set_yscale('log')
    ax.set(ylabel=L('Sai số (%, thang log)', 'Error (%, log scale)'), ylim=(.008, 300))
    ax.set_yticks([.01, .1, 1, 5, 10])
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: dec(f'{v:g}')))
    ax.axhline(5, color='.55', lw=.7, ls=':')
    ax.text(.03, 5.6, L('ngưỡng 5 %', '5 % threshold'), transform=ax.get_yaxis_transform(), va='bottom', fontsize=7, color='.4', ha='left')
    ax.legend(frameon=False, loc='upper left', fontsize=7.0)

    ax = axes[1, 1]
    ax.plot(t, rmse, color='#0072B2', marker='o', ms=3, lw=1.2, label=L('100 nút, 0,25 s', '100 nodes, 0.25 s'))
    ax.plot([r['t'] for r in rl_rows], [r['rmse_T_C'] for r in rl_rows], color='#009E73',
            ls='none', marker='s', ms=3.6, mfc='white', mew=.9, label=L('Cấu hình RL', 'RL setting'))
    ax.legend(frameon=False, loc='lower left', fontsize=7.0)
    time_axis(ax)
    ax.set(ylabel=L('RMSE nhiệt độ (°C)', 'Temperature RMSE (°C)'), ylim=(0, .14))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: dec(f'{v:.2f}')))
    ax.text(.96, .90, dec(f"Max = {rmse.max():.3f} °C"),
            transform=ax.transAxes, ha='right', fontsize=8)
    for ax, title in zip(axes.flat, L(['(a) Vị trí mặt pha', '(b) Phân bố nhiệt độ',
                                      '(c) Mặt pha và cân bằng năng lượng', '(d) Sai số nhiệt độ'],
                                     ['(a) Phase-front position', '(b) Temperature profile',
                                      '(c) Front error and energy balance', '(d) Temperature error'])):
        ax.set_title(title, loc='left', weight='bold', pad=8)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches='tight', facecolor='white')
    if preview := os.environ.get('FIG_PREVIEW'):
        fig.savefig(preview, dpi=170, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(OUT.name)
    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    main()
