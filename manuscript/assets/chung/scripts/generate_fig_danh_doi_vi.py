"""Hình đánh đổi kinh tế duy nhất của bài (Phụ lục E mục 9;: tiết kiệm × khả thi × dịch vụ, mọi bộ điều khiển và tầng."""
import sys
sys.dont_write_bytecode = True
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding='utf-8')
PART = Path(__file__).resolve().parents[1]
ROOT = PART.parents[2]
LANG = 'vi'
if '--lang' in sys.argv:
    i = sys.argv.index('--lang')
    LANG = sys.argv[i + 1]
    del sys.argv[i:i + 2]
EN = LANG == 'en'
NAME = f'fig_danh_doi_{LANG}'
P_MT = 'results/main_table/main_table.json'
P_PX = 'results/pphys_excess/pphys_excess.json'
P_E1 = 'results/exp2_ablation/exp2_final.json'
P_E2 = 'results/v2/exp2_ablation/exp2_v2_final.json'
P_E3 = 'results/v3/exp2/v3_exp2_final.json'
V2R = 'results/v2/exp2_ablation/records/{code}_{cell}_seed{s}.json'
V3R = {'O0B0': 'results/v3/exp2/records/O0B0_seed{s}.json', 'O1B0': 'results/v3/exp2/records/O1B0_seed{s}.json',
       'O1a': 'results/v3/o1_oracle/records/main_O1a_seed{s}.json', 'O2': 'results/v3/oracle/records/O2B0_seed{s}.json'}
V3LEV = {'O0B0': 'O0B0', 'O1B0': 'O1B0', 'O1a': 'O1a_oracle', 'O2': 'O2B0_oracle'}
SEEDS = list(range(20))


def load(rel):
    return json.loads((ROOT / rel).read_text(encoding='utf-8'))


MT, PX, E1, E2, E3 = (load(p) for p in (P_MT, P_PX, P_E1, P_E2, P_E3))
C0 = MT['meta']['baseline_cost_no_tes']
used = [P_MT, P_PX, P_E1, P_E2, P_E3]
pts = []

for name in ('RuleBased', 'RuleBased-Spr', 'MPC'):
    r = MT['rows'][name]
    pts.append((name, 'tất định', r['saving_pct'], PX['methods'][name]['p_phys_excess_kWh_raw']['mean'], r['unmet_kWh']))
r = MT['rows']['RL+LSTM']
pts.append(('RL+LSTM', 'v1', r['saving_pct']['mean'], PX['methods']['RL+LSTM']['p_phys_excess_kWh_raw']['mean'],
            r['unmet_kWh']['mean']))
V1 = [('rl_thuan', '00 RL co so', 'RL thuần'), ('reward_only', '10 Chi phat mem', 'v1 phạt mềm'),
      ('projection_only', '01 Chi chieu cung', 'v1 chiếu cứng'), ('pcrl_full', '11 PCRL day du', 'v1 PCRL')]
for cell, px, lab in V1:
    c = E1['cells'][cell]
    pts.append((lab, 'v1', c['saving_pct_mean'], PX['methods'][px]['p_phys_excess_kWh_raw']['mean'], c['unmet_kWh_mean']))
assert abs(MT['rows']['PCRL']['saving_pct']['mean'] - E1['cells']['pcrl_full']['saving_pct_mean']) < 1e-9

CODES = {'rl_thuan': '00', 'reward_only': '10', 'projection_only': '01', 'pcrl_full': '11'}
for cell, lab in (('reward_only', 'v2 phạt mềm'), ('projection_only', 'v2 chiếu cứng'), ('pcrl_full', 'v2 PCRL'),
                  ('rl_thuan', None)):
    raw, cost = [], []
    for s in SEEDS:
        p = V2R.format(code=CODES[cell], cell=cell, s=s)
        rr = load(p)
        used.append(p)
        raw.append(np.mean([d['p_phys_excess_kWh_raw'] for d in rr['per_day']]))
        cost.append(np.mean([d['total_cost_adj'] for d in rr['per_day']]))
    sav = E2['4_kinh_te']['tiet_kiem_theo_o'][cell]['mean']
    np.testing.assert_allclose(100 * (C0 - np.mean(cost)) / C0, sav, rtol=1e-6)
    if lab is None:
        assert abs(sav - E1['cells']['rl_thuan']['saving_pct_mean']) < 1e-9
        continue
    pts.append((lab, 'v2', sav, float(np.mean(raw)), float(np.mean(E2['1_dich_vu']['cells'][cell]['u_theo_seed']))))

V3 = [('O0B0', 'v3 O0 (cảm biến)'), ('O1B0', 'v3 O1b (cảm biến)'), ('O1a', 'v3 O1a (oracle)'), ('O2', 'v3 O2 (oracle)')]
for k, lab in V3:
    raw, cost, u = [], [], []
    for s in SEEDS:
        p = V3R[k].format(s=s)
        rr = load(p)
        assert not rr.get('src_dirty')
        used.append(p)
        raw.append(np.mean([d['p_phys_excess_kWh_raw'] for d in rr['per_day']]))
        cost.append(np.mean([d['total_cost_adj'] for d in rr['per_day']]))
        u.append(np.mean([d['unmet_kWh'] for d in rr['per_day']]))
    lev = E3['levels'][V3LEV[k]]
    np.testing.assert_allclose([np.mean(cost), np.mean(u)], [lev['total_cost_adj'], lev['unmet_kWh']], rtol=1e-12)
    pts.append((lab, 'v3', 100 * (C0 - np.mean(cost)) / C0, float(np.mean(raw)), float(np.mean(u))))

INK, MUTED, GRID = '#222222', '#666666', '#E6E6E6'
MK = {'tất định': 's', 'v1': 'o', 'v2': '^', 'v3': 'D'}
PT_EN = {'RL thuần': 'plain RL', 'v1 phạt mềm': 'v1 soft penalty', 'v1 chiếu cứng': 'v1 hard projection',
         'v2 phạt mềm': 'v2 soft penalty', 'v2 chiếu cứng': 'v2 hard projection',
         'v3 O0 (cảm biến)': 'v3 O0 (sensors)', 'v3 O1b (cảm biến)': 'v3 O1b (sensors)'}


def L(vi, en):
    return en if EN else vi


def dec(v):
    s = f'{v:g}'
    return (s if EN else s.replace('.', ',')).replace('-', '−')


plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7.5, 'axes.labelsize': 7.5, 'xtick.labelsize': 7,
                     'ytick.labelsize': 7, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED,
                     'ytick.color': MUTED, 'text.color': INK, 'pdf.fonttype': 42, 'axes.linewidth': 0.6,
                     'mathtext.fontset': 'dejavusans'})
fig, ax = plt.subplots(figsize=(180 / 25.4, 92 / 25.4))
fig.subplots_adjust(left=0.105, right=0.86, top=0.97, bottom=0.13)
cmap = plt.get_cmap('Oranges')
umax = max(p[4] for p in pts)
norm = matplotlib.colors.Normalize(0, umax)
OFF = {'RuleBased': (6, 3), 'RuleBased-Spr': (-6, -6), 'MPC': (-6, 2), 'RL+LSTM': (22, 13), 'RL thuần': (8, -8),
       'v1 phạt mềm': (8, 8), 'v1 chiếu cứng': (8, -8), 'v1 PCRL': (10, 0), 'v2 phạt mềm': (-8, 8),
       'v2 chiếu cứng': (8, 8), 'v2 PCRL': (22, 1), 'v3 O0 (cảm biến)': (8, -15), 'v3 O1b (cảm biến)': (-8, 0),
       'v3 O1a (oracle)': (-8, 6), 'v3 O2 (oracle)': (-8, 6)}
for lab, tier, x, y, u in pts:
    ax.scatter(x, y, s=46, marker=MK[tier], c=[cmap(norm(u))], edgecolors=INK, linewidths=0.6, zorder=3)
    dx, dy = OFF.get(lab, (5, 2))
    ax.annotate(PT_EN.get(lab, lab) if EN else lab, (x, y), xytext=(dx, dy), textcoords='offset points', fontsize=7, ha='left' if dx > 0 else 'right',
                va='center', color=INK, bbox=dict(fc='white', ec='none', pad=0.6, alpha=0.85),
                arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.5, shrinkA=0, shrinkB=3))
ax.set_yscale('log')
ax.set_xlim(-4.0, 8.4)
ax.axvline(0, color=MUTED, lw=0.6)
ax.set_xlabel(L('Tiết kiệm chi phí so với không có bể (%)', 'Cost savings relative to no storage (%)'))
ax.set_ylabel(L('Lệnh thô vượt trần $UA$ danh định của twin\n(kWh/ngày, thang log)',
                'Raw commands above the twin nominal-$UA$\nceiling (kWh/day, log scale)'))
ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: dec(v)))
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: dec(v)))
ax.spines[['top', 'right']].set_visible(False)
ax.grid(color=GRID, lw=0.6, which='major')
ax.set_axisbelow(True)
cax = fig.add_axes([0.885, 0.42, 0.018, 0.5])
cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
cb.solids.set_rasterized(False)
cb.set_label(L('Thiếu lạnh $u$ (kWh/ngày)', 'Unmet cooling $u$ (kWh/day)'), fontsize=7)
cb.ax.tick_params(labelsize=7)
cb.ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: dec(v)))
h = [plt.Line2D([], [], ls='', marker=MK[t], ms=6, mfc='white', mec=INK, label=lab)
     for t, lab in L((('tất định', 'bộ tất định'), ('v1', 'v1: hàm thưởng'), ('v2', 'v2: tích hợp'), ('v3', 'v3: quan sát')),
                     (('tất định', 'deterministic'), ('v1', 'v1: reward'), ('v2', 'v2: integration'), ('v3', 'v3: observation')))]
ax.legend(handles=h, loc='lower right', frameon=False, fontsize=7)

(PART / 'plots').mkdir(exist_ok=True)
fig.savefig(PART / 'plots' / f'{NAME}.pdf')
if len(sys.argv) > 1:
    fig.savefig(Path(sys.argv[1]) / f'{NAME}.png', dpi=220)
plt.close(fig)

if EN:
    cap_en = (
        r'\caption{Trade-off between savings, feasibility and service for every controller (28 evaluation days, Hanoi; '
        r'learning agents: mean of 20 seeds, RL+LSTM 10 seeds). Horizontal axis: cost savings relative to no storage. '
        r'Vertical axis (log): energy of raw commands, before the guard, above the twin ceiling (nominal $UA$, true $T_{hx}$). '
        r'Colour: unmet cooling. Rule-based controllers and MPC save the most but their commands exceed the ceiling; hard '
        r'projection guards (v1--v3) cut the excess by orders of magnitude at the cost of savings. O1a, O2: oracles, '
        r'reference only. The plain-RL cell of v2 equals v1 and is drawn once. Descriptive, no test.}')
    (PART / 'captions').mkdir(exist_ok=True)
    (PART / 'captions' / f'{NAME}_caption.tex').write_text(cap_en + '\n', encoding='utf-8')
    print('Viết', NAME)
    raise SystemExit
cap = (
    r'\caption{Đánh đổi giữa tiết kiệm, khả thi và dịch vụ của mọi bộ điều khiển (28 ngày đánh giá, Hà Nội; tác tử học: trung '
    r'bình 20 seed, RL+LSTM 10 seed). Trục ngang: tiết kiệm chi phí so với không có bể. Trục dọc (log): năng lượng lệnh thô, '
    r'trước lan can, vượt trần của twin ($UA$ danh định, $T_{hx}$ thật). Màu: thiếu lạnh. Bộ theo luật và MPC tiết kiệm nhiều '
    r'nhất nhưng lệnh vượt trần; lan can chiếu cứng (v1--v3) giảm phần vượt nhiều bậc, đổi lại mất tiết kiệm. O1a, O2: '
    r'oracle, chỉ làm mốc. Ô RL thuần của v2 trùng v1, vẽ một lần. Mô tả, không phép kiểm.}')
(PART / 'captions').mkdir(exist_ok=True)
(PART / 'captions' / f'{NAME}_caption.tex').write_text(cap + '\n', encoding='utf-8')
prov = {'hinh': f'manuscript/assets/chung/plots/{NAME}.pdf', 'script': 'manuscript/assets/chung/scripts/generate_fig_danh_doi_vi.py',
        'sinh_luc': datetime.now().isoformat(timespec='seconds'), 'C_NoTES': C0,
        'diem': [{'nhan': l, 'tang': t, 'tiet_kiem_pct': x, 'raw_kWh_ngay': y, 'u_kWh_ngay': u} for l, t, x, y, u in pts],
        'nguon': {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in sorted(set(used))},
        'kiem': ['PCRL main_table = exp2_final', 'tiết kiệm v2 tính lại từ records khớp exp2_v2_final (so với No-TES)',
                 'v2 rl_thuan = v1 (D1)', 'chi phí, u v3 khớp levels của v3_exp2_final'],
        'ghi_chu': 'bang_v2_2_exp2 ghi "tiết kiệm so với RuleBased" nhưng số là so với No-TES (đã kiểm ở đây)'}
(PART / 'provenance' / f'{NAME}.json').write_text(json.dumps(prov, ensure_ascii=False, indent=1), encoding='utf-8')
for p in pts:
    print(f'{p[0]:22s} {p[1]:9s} tk {p[2]:+.2f} %  raw {p[3]:8.2f}  u {p[4]:.3f}')
print('Viết', NAME)
